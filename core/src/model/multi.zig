//! Four-rank execution: per-rank setup, peer access, the placement report and
//! the host-DRAM expert tier (I-014).
//!
//! This file is the plumbing the forward pass lands on. It brings up one
//! context and three streams per rank (compute, comms, prefetch), enables peer
//! access between every ordered pair of ranks and *counts* the pairs that
//! cannot reach each other instead of failing on them, sizes the placement from
//! rank's **measured** free VRAM rather than the datasheet, and owns the expert
//! tier: the expert slabs that do not fit stay in pinned host memory, and the
//! ones that do fit are an LRU hot set that a router result fetches into
//! asynchronously.
//!
//! Two tiers, one slab per tier, is the whole trick: a fetched cold slab swaps
//! with a displaced hot slab, so `device + host == slab_count` always holds and
//! no expert's bytes are ever lost. `SwapSet` is the bookkeeping and is pure,
//! so the swap protocol is tested without a GPU; `ExpertTier` is the same
//! protocol driving real pinned and device memory.
//!
//! The forward pass itself is `Forward`: four ranks, one graph, every rank
//! running the same layer sequence on its own card and exchanging the slices
//! its shard does not hold. The call order is the one the plumbing was built
//! for: `Ranks.bringUp(options)` -> `Ranks.announcePlacement` -> per layer
//! `ExpertTier.planLayer(selected, moves)` on the router result ->
//! `ExpertTier.prefetch(moves, ..., layer)` on the rank's `prefetch` stream ->
//! `ExpertTier.waitReady()` before the expert products.
//!
//! What is split is `mem/placement.zig`'s decision, not a new one: attention,
//! the indexer, the router and the hyper-connection mixer are replicated;
//! the dense projections are tensor parallel over their output rows; the
//! experts are expert parallel over consecutive shards. The tiny fixture runs
//! the same policy with its own counts (4 layers, 4 experts, hidden 128), which
//! is what makes the gate possible on four 16 GB cards.
//!
//! Experts are **gathered** per owner, not summed across ranks: 10 selected
//! expert outputs of 5,120 B each is 51.2 KB/token against ~5.1 KB for one
//! reduction - 10x the bytes, ~839 MB per layer per 16K chunk in production.
//! That is the honest cost of not having a reduction kernel. I-030 registers
//! the kernel, the fused all-reduce and the ordering contract; the gather stays
//! behind a flag as the reference path.
//!
//! **Why the tensor split is column parallel and gathered, not row parallel
//! and reduced: bandwidth.** At the measured 7.2 GB/s PCIe (M-001, cold tier,
//! near the Gen4 x4 link rate) one gathered boundary sends 3/4 of an activation
//! per rank - 3,840 B for a 2,560-wide bf16 stream - against 7,680 B for a ring
//! all-reduce of the same boundary. Over 48 layers that is ~230 KB/token/rank
//! gathered (~32 us at 7.2 GB/s) against ~369-737 KB/token/rank reduced
//! (~51-102 us), for the same activations. The price is redundant compute: a
//! row-parallel follow-on projection cannot be split, so it runs on every rank.
//! Only one such projection exists in this graph, the shared expert's down
//! projection, and at tensor-core rates 3 extra copies of it cost ~53 ms per
//! 48-layer 16K chunk (indicative, two lanes hold the GPUs) against ~629 ms of
//! PCIe saved per chunk. At the *measured* FFMA shared-expert rate the redundant
//! copy costs ~1.3 s per chunk and would flip the decision, which is why moving
//! that block off FFMA is a registered lever (plan.md 7c, L6) rather than a
//! detail.
//!
//! A second property, recorded because it is useful to a bisect: every slice is
//! a complete dot product over the full contraction, so a gathered result is
//! numerically the single-device result. That is a consequence of the choice,
//! not its reason.
//!
//! `src/c_api.zig` imports this file from its `test` block, so `zig build test`
//! runs these tests and `tools/gate.sh` fails on them.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const exec = @import("exec.zig");
const fixtures = @import("../ref/fixtures.zig");
const generate = @import("generate.zig");
const kernel = @import("../hw/kernel.zig");
const load = @import("load.zig");
const placement = @import("../mem/placement.zig");
const slab_address = @import("slab_address.zig");
const tiny_check = @import("tiny_check.zig");
const fetch = @import("../kernels/fetch.zig");
const generated_cubins = @import("generated_cubins");

const assert = std.debug.assert;

/// Ranks the engine runs on: one per GPU, straight from the placement.
pub const rank_count: u32 = placement.rank_count;

/// The one address type this file's tier is indexed by. Re-exported so a
/// caller that holds a tier says `multi.SlabAddress` and a call that wants a
/// tier address cannot be handed a shard-numbered `u32`.
pub const SlabAddress = slab_address.SlabAddress;

/// A slot index that does not exist.
pub const no_slot: u32 = std.math.maxInt(u32);

/// A route number a slab has never been selected at (I-087).
pub const no_route: u32 = std.math.maxInt(u32);

/// How many bytes one expert slab holds, from the placement's geometry.
pub const slab_bytes: u64 = placement.expertSlabBytes();

/// What the engine may do with the experts a rank cannot hold.
pub const Options = struct {
    /// `--no-dram-tier`: refuse to start instead of moving cold experts to host
    /// memory. The tier is what makes this checkpoint fit, so refusing is the
    /// honest response to "do not touch host RAM".
    dram_tier_enabled: bool = true,
    /// `--expert-hot-slabs=N`: expert slabs to keep on the device; 0 sizes them
    /// from the measured free VRAM.
    hot_slab_count: u32 = 0,
    /// `--context-tokens=N`: context the KV arena is sized for.
    context_tokens: u32 = placement.max_context_tokens,
};

pub const OptionError = error{
    unknown_argument,
    argument_value_missing,
    argument_value_invalid,
};

/// Parses the engine's own flags out of an argument list. Positional arguments
/// belong to the caller and are ignored here.
pub fn parseOptions(arguments: []const []const u8) OptionError!Options {
    assert(arguments.len < 4096);
    assert(placement.max_context_tokens > 0);

    var options = Options{};
    for (arguments) |argument| {
        if (std.mem.eql(u8, argument, "--no-dram-tier")) {
            options.dram_tier_enabled = false;
        } else if (std.mem.startsWith(u8, argument, "--expert-hot-slabs=")) {
            options.hot_slab_count = try parseCount(
                argument,
                "--expert-hot-slabs=".len,
            );
        } else if (std.mem.startsWith(u8, argument, "--context-tokens=")) {
            options.context_tokens = try parseCount(
                argument,
                "--context-tokens=".len,
            );
        } else if (std.mem.startsWith(u8, argument, "--")) {
            // A flag this engine does not know is a caller bug, not a default.
            return OptionError.unknown_argument;
        } else {
            // Positional: not ours.
        }
    }
    assert(options.context_tokens > 0);
    return options;
}

/// Parses the positive decimal value that follows `prefix_bytes` in `argument`.
fn parseCount(argument: []const u8, prefix_bytes: u32) OptionError!u32 {
    assert(prefix_bytes > 0);
    assert(argument.len >= prefix_bytes);

    const text = argument[prefix_bytes..];
    if (text.len == 0) {
        return OptionError.argument_value_missing;
    } else {
        assert(text.len > 0);
    }
    const value = std.fmt.parseInt(u32, text, 10) catch {
        return OptionError.argument_value_invalid;
    };
    if (value == 0) {
        return OptionError.argument_value_invalid;
    } else {
        assert(value > 0);
    }
    return value;
}

/// Bytes of one embedded cubin, by table index.
fn cubinBytes(index: u32) []const u8 {
    assert(index < generated_cubins.cubins.len);
    assert(@sizeOf(generated_cubins.Cubin) > 0);

    const entry = generated_cubins.cubins[index];
    const bytes = entry.bytes[0..entry.length];
    assert(bytes.len > 0);
    return bytes;
}

/// The shard-local index of a router expert id, or null when another rank owns
/// it. Because the shards are consecutive, this needs no communication.
pub fn expertInShard(rank_index: u32, expert: u32) ?u32 {
    assert(rank_index < rank_count);
    assert(expert < placement.experts_total);

    const first = rank_index * placement.experts_per_rank;
    if (expert < first) {
        return null;
    } else if (expert >= first + placement.experts_per_rank) {
        return null;
    } else {
        const local = expert - first;
        assert(local < placement.experts_per_rank);
        return local;
    }
}

/// One rank's driver resources.
pub const Rank = struct {
    index: u32,
    device: cuda_driver.Device,
    context: cuda_context.Context,
    /// The stream the model graph runs on.
    compute: cuda_context.Stream,
    /// The stream peer copies and MoE dispatch and combine run on, so a
    /// reduction never queues behind the previous layer's kernels.
    comms: cuda_context.Stream,
    /// The stream the expert tier prefetches on.
    prefetch: cuda_context.Stream,
    /// Whether this rank may read each peer's memory in place.
    reachable: [rank_count]bool,
    /// One loaded cubin per entry of the embedded table.
    modules: [generated_cubins.cubins.len]kernel.Module,
    /// Free device bytes the driver reported once the context was retained.
    free_bytes: u64,

    pub fn init(devices: []const cuda_driver.Device, index: u32) !Rank {
        assert(index < devices.len);
        assert(index < rank_count);

        var rank: Rank = undefined;
        rank.index = index;
        rank.device = devices[index];
        rank.context = try cuda_context.Context.retain(&devices[index]);
        try rank.context.set_current();
        rank.compute = try cuda_context.Stream.create();
        rank.comms = try cuda_context.Stream.create();
        rank.prefetch = try cuda_context.Stream.create();
        rank.reachable = [_]bool{false} ** rank_count;
        // Measured, not assumed: another tenant's context may already hold part
        // of this card, and the placement has to see the bytes that are left.
        rank.free_bytes = try rank.context.free_bytes();
        for (&rank.modules, 0..) |*module, cubin_index| {
            const index_in_table: u32 = @intCast(cubin_index);
            module.* = try kernel.Module.load(cubinBytes(index_in_table));
        }
        assert(rank.modules.len == generated_cubins.cubins.len);
        return rank;
    }

    pub fn deinit(rank: *Rank) void {
        assert(rank.index < rank_count);
        assert(rank.modules.len > 0);

        rank.context.set_current() catch |err| {
            std.log.err(
                "rank {d}: cannot make its context current to tear down: {s}",
                .{ rank.index, @errorName(err) },
            );
            return;
        };
        for (&rank.modules) |*module| {
            module.unload();
        }
        rank.prefetch.destroy();
        rank.comms.destroy();
        rank.compute.destroy();
        rank.context.release();
    }
};

/// Enables peer access for every ordered pair of ranks and returns how many
/// pairs could not be connected.
///
/// A pair that cannot reach each other is a *loud* fallback, not a failure: the
/// engine stages that pair's traffic through host memory and reports the count,
/// because one slow pair is better than no engine and a silent one is worse
/// than both.
pub fn enablePeerAccess(ranks: []Rank) u32 {
    assert(ranks.len > 0);
    assert(ranks.len <= rank_count);

    var fallbacks: u32 = 0;
    for (ranks) |*from| {
        for (ranks) |*to| {
            if (from.index == to.index) {
                // Every rank trivially reaches its own memory.
            } else {
                fallbacks += connectPair(from, to);
            }
        }
    }
    assert(fallbacks <= ranks.len * (ranks.len - 1));
    return fallbacks;
}

/// Connects one ordered pair, returning 1 when it needs host staging.
fn connectPair(from: *Rank, to: *Rank) u32 {
    assert(from.index != to.index);
    assert(to.index < rank_count);

    const can_reach = cuda_driver.can_access_peer(
        from.device.handle,
        to.device.handle,
    ) catch |err| {
        std.log.err(
            "rank {d} cannot query peer access to rank {d}: {s}",
            .{ from.index, to.index, @errorName(err) },
        );
        return 1;
    };
    if (can_reach) {
        from.context.enable_peer_access(&to.context) catch |err| {
            std.log.err(
                "rank {d} cannot enable peer access to rank {d}: {s}",
                .{ from.index, to.index, @errorName(err) },
            );
            return 1;
        };
        from.reachable[to.index] = true;
        assert(from.reachable[to.index]);
        return 0;
    } else {
        std.log.warn(
            "P2P unavailable rank {d} -> rank {d}: staging that pair " ++
                "through host memory",
            .{ from.index, to.index },
        );
        return 1;
    }
}

/// How big an expert slab is and how many of them one rank owns.
pub const SlabGeometry = struct {
    slab_count: u32,
    slab_bytes: u64,
    /// Page rounded: what one arena slot occupies.
    slab_stride_bytes: u64,
    /// Experts of one layer this deployment owns, which is also the stride of
    /// the slab address table: a slab is `layer * experts_per_rank + expert`,
    /// so this divisor recovers the layer a slab belongs to (I-087's route
    /// window is per layer). One is the default so a geometry written for a
    /// flat address table stays valid; every caller that builds one from the
    /// plan's `owners` sets it.
    experts_per_rank: u32 = 1,

    /// The checkpoint's geometry: every layer, this rank's 128 experts.
    pub fn checkpoint() SlabGeometry {
        const geometry = SlabGeometry{
            .slab_count = placement.expert_slabs_per_rank,
            .slab_bytes = placement.expertSlabBytes(),
            .slab_stride_bytes = placement.expertSlabStrideBytes(),
            .experts_per_rank = placement.experts_per_rank,
        };
        assert(geometry.slab_count > 0);
        assert(geometry.slab_stride_bytes >= geometry.slab_bytes);
        return geometry;
    }

    /// Layers this geometry's address table covers.
    pub fn layerCount(geometry: SlabGeometry) u32 {
        assert(geometry.experts_per_rank > 0);
        assert(geometry.slab_count >= geometry.experts_per_rank);
        return geometry.slab_count / geometry.experts_per_rank;
    }
};

/// One planned move of the tier: fetch `fetch_slab` from `host_slot` into
/// `device_slot`, after writing what that slot held back into the same host
/// slot. `displaced_slab` is `SlabAddress.none` when the device slot was
/// still free.
pub const Move = struct {
    fetch_slab: SlabAddress,
    host_slot: u32,
    device_slot: u32,
    displaced_slab: SlabAddress,
    /// The fetch lane `prefetch` carried this move on: which stream issued the
    /// copies and whose `landed` event says they are done. Set by `prefetch`,
    /// not by `planLayer` — planning says *what* moves, the pipeline says
    /// *who* carries it — and the caller that wants to wait for this slab
    /// reads it here. `no_lane` means "not issued yet".
    lane: u8 = no_lane,
    /// The lane's bounce this move was assembled in, and whose `landed` event
    /// the compute stream must wait for. One lane owns `bounces_per_lane`
    /// bounces, so the host can refill the next one while a copy still reads
    /// the last. `no_bounce` means "not issued yet".
    slot: u8 = no_bounce,
};

/// Where a cold slab's bytes come from when the tier keeps no pinned copy:
/// the checkpoint mapping, assembled into the tier's rotating bounce by the
/// caller. The tier must not know what a slab image is - `weights/shard.zig`
/// owns that layout - so the assembly is one callback, called once per fetched
/// slab, with the tier's own slab buffer as the destination.
///
/// A tier whose `source` is set has `host_slot_count == 0`: nothing is kept in
/// this process's pinned memory, so the cold side's resident set is the page
/// cache's and a 48-layer walk costs RAM only for the slabs it is reading.
pub const SlabSource = struct {
    user: *anyopaque,
    /// Fills `image[0..slab_bytes]` with `address`'s checkpoint bytes.
    fill: *const fn (
        user: *anyopaque,
        address: SlabAddress,
        image: []u8,
    ) anyerror!void,
};

/// `INFERNO_PINNED_SLABS`: how many cold slab images the tier keeps pinned in
/// host DRAM as a cache.
///
/// **Zero - the default - is the mapping-backed tier**, which is what every
/// number before this arm was measured on: a cold slab is assembled out of the
/// checkpoint's page cache into a lane bounce on *every* fetch, and the copy
/// engine then reads that bounce into VRAM. A nonzero count allocates that many
/// slab strides of pinned, device-mapped host memory **once** and fills each
/// slot from the mapping on first use, so a slab the tier fetches a second time
/// is assembled once and copied thereafter - and the fetch that hits does no
/// host work at all.
///
/// An input that is not a number, or past `pinned_slabs_max`, is a refusal: an
/// input that silently falls back to a default is a measurement of the default.
pub const pinned_slabs_max: u32 = 24_000;

pub fn pinnedSlabCount() !u32 {
    const text = std.posix.getenv("INFERNO_PINNED_SLABS") orelse return 0;
    const value = std.fmt.parseInt(u32, text, 10) catch
        return error.PinnedSlabsInvalid;
    if (value > pinned_slabs_max) {
        return error.PinnedSlabsInvalid;
    } else {
        assert(value <= pinned_slabs_max);
    }
    return value;
}

/// One cache access: the slot that now holds `address`, and whether this access
/// had to fill it.
pub const PinnedAcquire = struct {
    slot: u32,
    filled: bool,
};

/// The cold side's pinned per-slab cache: one **device-mapped** host
/// allocation of `slot_count` slab strides, an LRU over the slots, and the
/// checkpoint mapping as its backing store.
///
/// **Why this exists, in the tier's own numbers.** A mapping-backed tier
/// assembles every fetched slab out of the checkpoint's page cache into a lane
/// bounce (`assemble_ns`) and then has the copy engine read that bounce into
/// VRAM. Measured at a 16,384-token chunk (`INFERNO_FETCH_AUDIT`, this box):
/// 17,631 moves, 6.887 s of assembly and 0.35 s of bounce wait per forward =
/// **420 us/token of host work** behind a 1,523 us/token wall, at a 0 % pool
/// hit rate. The bytes are the same bytes every forward, so the assembly is
/// paid again for them: this cache is what makes the second fetch free.
///
/// **It is one allocation, filled from the mapping on first use**, so the slab
/// it hands the transport is a stable, pinned, device-addressable image: the
/// copy no longer needs a bounce (`deviceBytes` is the UVA alias, which is what
/// an in-place read would use), and a hit needs no host work at all.
///
/// The LRU is over slots, not over bytes: an evicted slot's slab is dropped and
/// re-assembled if it is next selected, exactly as a mapping-backed fetch would
/// have done. A slot is refilled only after the copy that last read it landed
/// (`awaitSlot`), which is the same rule the tier's host slots carry.
///
/// **Measured, and the verdict is in `prefetch`'s source comment.** Two arms at
/// a 16,384-token chunk, same ids, same flags, 6 samples + 12 warmup:
///
/// | arm | pinned | hits | median | t/s |
/// |---|---:|---:|---:|---:|
/// | default, page cache warm (56 GB) | 0 | - | 25,012.1 ms | 655 |
/// | default, page cache cold (10 GB) | 0 | - | **40,267.7 ms** | **407** |
/// | this cache | 49.8 GB | 88.2 % | **26,645.4 ms** | **615** |
/// | this cache, 11.1 GB | 0.0 % | 0.0 % | 39,263.6 ms | 417 |
///
/// So it is **not a speed-up against a warm page cache** - the page cache holds
/// the same bytes in the same DRAM and its `misses` are cheaper, because the
/// 22 MB bounce ring the assembly writes into stays in L3 while a 49.8 GB slot
/// array does not - and it **is a 1.51x fix when the page cache cannot hold the
/// tier**, which is the regime a box reading the tier once per chunk is in
/// (40.3 -> 26.6 s on identical bytes). What it buys is determinism: the tier's
/// residency stops depending on how much of a 132 GB checkpoint the kernel
/// happens to be caching. `INFERNO_PINNED_SLABS=0` - the default - is the
/// mapping-backed tier.
pub const PinnedColdCache = struct {
    buffer: cuda_context.MappedHostBuffer,
    geometry: SlabGeometry,
    slot_count: u32,
    source: SlabSource,
    /// slab address -> cache slot, `no_slot` when the slab is not cached.
    slot_of_slab: []u32,
    /// cache slot -> slab address, `SlabAddress.none` when the slot has never
    /// been used.
    slab_of_slot: []SlabAddress,
    /// LRU chain over the used slots: `previous` towards the most recently used
    /// slot, `next` towards the eviction candidate.
    previous: []u32,
    next: []u32,
    head: u32,
    tail: u32,
    /// Slots used so far. A slot below it has been filled at least once; the
    /// slots above it are untouched and are taken before anything is evicted,
    /// so a cache that is not yet full never evicts.
    used: u32,
    hits: u64,
    misses: u64,
    evictions: u64,
    /// Host wall time spent filling slots, summed over misses.
    fill_ns: u64,
    /// Per slot: the last copy that read these bytes, recorded on the lane that
    /// issued it, and whether that copy has since been waited for. A slot may be
    /// refilled only once its last reader landed.
    copied: []cuda_context.Event,
    clean: []bool,

    pub fn init(
        allocator: std.mem.Allocator,
        geometry: SlabGeometry,
        slot_count: u32,
        source: SlabSource,
    ) !PinnedColdCache {
        assert(geometry.slab_count > 0);
        assert(geometry.slab_stride_bytes > 0);
        assert(geometry.slab_bytes > 0);
        assert(slot_count > 0);
        assert(slot_count <= pinned_slabs_max);

        const arena_bytes = @as(u64, slot_count) * geometry.slab_stride_bytes;
        var cache: PinnedColdCache = undefined;
        cache.buffer = try cuda_context.MappedHostBuffer.allocate(arena_bytes);
        errdefer cache.buffer.free();
        cache.geometry = geometry;
        cache.slot_count = slot_count;
        cache.source = source;
        cache.slot_of_slab = try allocator.alloc(u32, geometry.slab_count);
        errdefer allocator.free(cache.slot_of_slab);
        cache.slab_of_slot = try allocator.alloc(SlabAddress, slot_count);
        errdefer allocator.free(cache.slab_of_slot);
        cache.previous = try allocator.alloc(u32, slot_count);
        errdefer allocator.free(cache.previous);
        cache.next = try allocator.alloc(u32, slot_count);
        errdefer allocator.free(cache.next);
        cache.clean = try allocator.alloc(bool, slot_count);
        errdefer allocator.free(cache.clean);
        cache.copied = try allocator.alloc(cuda_context.Event, slot_count);
        errdefer allocator.free(cache.copied);
        @memset(cache.slot_of_slab, no_slot);
        @memset(cache.slab_of_slot, SlabAddress.none);
        @memset(cache.previous, no_slot);
        @memset(cache.next, no_slot);
        @memset(cache.clean, true);
        cache.head = no_slot;
        cache.tail = no_slot;
        cache.used = 0;
        cache.hits = 0;
        cache.misses = 0;
        cache.evictions = 0;
        cache.fill_ns = 0;
        var ready: u32 = 0;
        errdefer {
            while (ready > 0) {
                ready -= 1;
                cache.copied[ready].destroy();
            }
        }
        while (ready < slot_count) : (ready += 1) {
            cache.copied[ready] = try cuda_context.Event.create();
        }
        assert(cache.buffer.bytes == arena_bytes);
        return cache;
    }

    pub fn deinit(cache: *PinnedColdCache, allocator: std.mem.Allocator) void {
        assert(cache.slot_count > 0);
        assert(cache.copied.len == cache.slot_count);

        for (cache.copied) |*event| event.destroy();
        allocator.free(cache.copied);
        allocator.free(cache.clean);
        allocator.free(cache.next);
        allocator.free(cache.previous);
        allocator.free(cache.slab_of_slot);
        allocator.free(cache.slot_of_slab);
        cache.buffer.free();
    }

    /// Pinned host bytes the cache holds: its whole arena, not the resident
    /// part, because every slot is allocated and pinned for the tier's life.
    pub fn bytes(cache: *const PinnedColdCache) u64 {
        assert(cache.slot_count > 0);
        assert(cache.buffer.bytes > 0);
        return cache.buffer.bytes;
    }

    /// Hits over accesses since init. Zero accesses is a zero rate, not a
    /// division by nothing.
    pub fn hitRate(cache: *const PinnedColdCache) f64 {
        assert(cache.hits + cache.misses >= cache.hits);
        const total = cache.hits + cache.misses;
        if (total == 0) {
            assert(cache.hits == 0);
            return 0.0;
        } else {
            assert(total > 0);
        }
        return @as(f64, @floatFromInt(cache.hits)) /
            @as(f64, @floatFromInt(total));
    }

    /// The checkpoint bytes of one slot, as the CPU sees them.
    pub fn hostBytes(cache: *PinnedColdCache, slot: u32) []u8 {
        assert(slot < cache.slot_count);
        assert(cache.geometry.slab_bytes <= cache.geometry.slab_stride_bytes);

        const offset = @as(u64, slot) * cache.geometry.slab_stride_bytes;
        const arena = cache.buffer.slice();
        assert(offset + cache.geometry.slab_bytes <= arena.len);
        return arena[@intCast(offset)..][0..cache.geometry.slab_bytes];
    }

    /// One slot as the copy engine reads it: pinned, and the source of a fetch's
    /// H2D.
    pub fn pinned(cache: *const PinnedColdCache, slot: u32) cuda_context.PinnedHostBuffer {
        assert(slot < cache.slot_count);
        assert(cache.geometry.slab_bytes > 0);

        const offset: usize = @intCast(
            @as(u64, slot) * cache.geometry.slab_stride_bytes,
        );
        assert(@as(u64, offset) + cache.geometry.slab_bytes <= cache.buffer.bytes);
        return .{
            .pointer = cache.buffer.pointer + offset,
            .bytes = cache.geometry.slab_bytes,
        };
    }

    /// One slot as a **kernel** reads it: the UVA alias of the same pinned
    /// bytes, so an expert product can read a cached slab in place instead of
    /// through a VRAM copy.
    pub fn deviceBytes(cache: *const PinnedColdCache, slot: u32) cuda_context.DeviceBuffer {
        assert(slot < cache.slot_count);
        assert(cache.geometry.slab_bytes > 0);

        const offset: usize = @intCast(
            @as(u64, slot) * cache.geometry.slab_stride_bytes,
        );
        assert(@as(u64, offset) + cache.geometry.slab_bytes <= cache.buffer.bytes);
        return .{
            .pointer = @intFromPtr(cache.buffer.device_pointer) + offset,
            .bytes = cache.geometry.slab_bytes,
        };
    }

    /// Records, on the lane that queued it, that a copy is now reading this
    /// slot. `awaitSlot` is the other half: the host may not refill the slot
    /// until that copy landed.
    pub fn noteCopy(
        cache: *PinnedColdCache,
        slot: u32,
        lane: *const cuda_context.Stream,
    ) !void {
        assert(slot < cache.slot_count);
        assert(@intFromPtr(lane.handle) != 0);

        try cache.copied[slot].record(lane);
        cache.clean[slot] = false;
        assert(!cache.clean[slot]);
    }

    /// Blocks the host until the copy that last read `slot` landed. A slot
    /// nobody has copied from yet has nothing to wait for, which is the common
    /// case for a cache that is still filling.
    pub fn awaitSlot(cache: *PinnedColdCache, slot: u32) !void {
        assert(slot < cache.slot_count);
        assert(cache.clean.len == cache.slot_count);

        if (cache.clean[slot]) {
            assert(slot < cache.slot_count);
            return;
        } else {
            assert(!cache.clean[slot]);
        }
        try cache.copied[slot].synchronize();
        cache.clean[slot] = true;
        assert(cache.clean[slot]);
    }

    /// The slot holding `address`, filling it from the mapping on a miss. The
    /// returned slot's bytes are the address's checkpoint image until something
    /// else is fetched into it, so a caller that hands them to a copy must call
    /// `noteCopy` before the host can reach this function again.
    pub fn acquire(cache: *PinnedColdCache, address: SlabAddress) !PinnedAcquire {
        assert(address.inside(cache.geometry.slab_count));
        assert(cache.slot_count > 0);
        assert(cache.slot_of_slab.len == cache.geometry.slab_count);

        const held = cache.slot_of_slab[address.index()];
        if (held != no_slot) {
            assert(held < cache.slot_count);
            assert(cache.slab_of_slot[held] == address);
            cache.touch(held);
            cache.hits += 1;
            return .{ .slot = held, .filled = false };
        } else {
            assert(held == no_slot);
        }
        const slot = cache.takeSlot();
        // Rule: a slot is refilled only after the copy that last read it
        // landed. The victim of an LRU walk was read long ago in the steady
        // state, so this is a no-op there and a real wait only when the cache
        // is smaller than the working set.
        try cache.awaitSlot(slot);
        var timer = std.time.Timer.start() catch
            return SwapError.bookkeeping_inconsistent;
        try cache.source.fill(cache.source.user, address, cache.hostBytes(slot));
        cache.fill_ns += timer.read();
        const displaced = cache.slab_of_slot[slot];
        if (displaced != SlabAddress.none) {
            assert(cache.slot_of_slab[displaced.index()] == slot);
            cache.slot_of_slab[displaced.index()] = no_slot;
            cache.evictions += 1;
            cache.unlink(slot);
        } else {
            assert(cache.used <= cache.slot_count);
        }
        cache.slab_of_slot[slot] = address;
        cache.slot_of_slab[address.index()] = slot;
        cache.pushHead(slot);
        cache.misses += 1;
        assert(cache.slab_of_slot[slot] == address);
        return .{ .slot = slot, .filled = true };
    }

    /// The slot one miss fills: an untouched slot first, so a cache that is not
    /// yet full never evicts, and the LRU tail once every slot has been used.
    fn takeSlot(cache: *PinnedColdCache) u32 {
        assert(cache.slot_count > 0);
        assert(cache.used <= cache.slot_count);

        if (cache.used < cache.slot_count) {
            const slot = cache.used;
            cache.used += 1;
            assert(slot < cache.slot_count);
            return slot;
        } else {
            assert(cache.used == cache.slot_count);
        }
        assert(cache.tail != no_slot);
        assert(cache.tail < cache.slot_count);
        return cache.tail;
    }

    /// Moves a used slot to the most recently used end of the chain.
    fn touch(cache: *PinnedColdCache, slot: u32) void {
        assert(slot < cache.slot_count);
        assert(cache.slab_of_slot[slot] != SlabAddress.none);

        cache.unlink(slot);
        cache.pushHead(slot);
        assert(cache.head == slot);
    }

    /// Pushes an unchained slot onto the most recently used end.
    fn pushHead(cache: *PinnedColdCache, slot: u32) void {
        assert(slot < cache.slot_count);
        assert(cache.next[slot] == no_slot);

        cache.previous[slot] = no_slot;
        cache.next[slot] = cache.head;
        if (cache.head != no_slot) {
            assert(cache.head < cache.slot_count);
            cache.previous[cache.head] = slot;
        } else {
            assert(cache.head == no_slot);
            cache.tail = slot;
        }
        cache.head = slot;
        assert(cache.head == slot);
    }

    /// Removes a chained slot from the LRU list.
    fn unlink(cache: *PinnedColdCache, slot: u32) void {
        assert(slot < cache.slot_count);
        assert(cache.head != no_slot);

        const before = cache.previous[slot];
        const after = cache.next[slot];
        if (before != no_slot) {
            assert(before < cache.slot_count);
            cache.next[before] = after;
        } else {
            assert(cache.head == slot);
            cache.head = after;
        }
        if (after != no_slot) {
            assert(after < cache.slot_count);
            cache.previous[after] = before;
        } else {
            assert(cache.tail == slot);
            cache.tail = before;
        }
        cache.previous[slot] = no_slot;
        cache.next[slot] = no_slot;
        assert(cache.next[slot] == no_slot);
    }
};

pub const SwapError = error{
    slab_out_of_range,
    slot_out_of_range,
    slab_already_placed,
    slot_occupied,
    slab_not_loaded,
    tier_not_populated,
    move_buffer_too_small,
    bookkeeping_inconsistent,
};

/// Which slab sits where, across the device hot set and the pinned host tier.
///
/// The invariant is that every slab this rank owns is in exactly one tier, so
/// the host arena never mirrors the whole shard and no expert is ever dropped.
pub const SwapSet = struct {
    geometry: SlabGeometry,
    /// slab -> device slot.
    device_slot_of_slab: []u32,
    /// device slot -> slab.
    slab_of_device_slot: []SlabAddress,
    /// slab -> host slot.
    host_slot_of_slab: []u32,
    /// host slot -> slab.
    slab_of_host_slot: []SlabAddress,
    /// LRU chain over the evictable device slots: `previous` towards the most
    /// recently used slot, `next` towards the eviction candidate.
    previous: []u32,
    next: []u32,
    head: u32,
    tail: u32,
    device_resident: u32,
    host_resident: u32,
    planned_moves: u64,
    /// Leading device slots that are fixed: a slab `admit`ted there is read in
    /// place and is never evicted. The slots after them are the fetch pool.
    /// Zero in the owning mode, where every device slot is evictable.
    hot_slot_count: u32,
    /// Pinned host slots that hold the cold slabs. Zero in the whole-model
    /// shape, where a cold slab is assembled from the checkpoint mapping and
    /// nothing is kept in this process's pinned memory.
    host_slot_count: u32,
    /// The **route window** (I-087): how many of a layer's most recent routes
    /// a slab must have been selected in to count as `inWindow`. Zero is the
    /// policy off - pure LRU, which is the control every measurement compares
    /// against - and `enableWindow` is the only way to set it.
    window_routes: u32,
    /// Per slab: the route this slab was last selected in, as a **sweep**
    /// number - one per `planLayer` call, so a sweep counts tokens in a decode
    /// forward and chunks in a prefill, times the layer count. `no_route` if
    /// the slab was never selected.
    route_of_slab: []u32,
    /// Routes planned so far, one per `planLayer` call.
    sweep: u32,
    /// How many sweeps `window_routes` routes of one layer span:
    /// `window_routes * layerCount`. A slab is in the window while its mark is
    /// inside that many sweeps of the current one, which is the last
    /// `window_routes` routes of **its own layer** up to the at-most-one-token
    /// skew a layer-major walk gives (the same route is reached by no other
    /// layer's sweeps, and adjacent layers' routes are within one layer count).
    window_span: u32,
    /// Evictions that landed on a slab the window still references, and ones
    /// that landed outside it. The first is what the policy exists to avoid:
    /// it is nonzero only when every resident pool slot is inside the window
    /// (`window_victim_fallbacks` counts those, and LRU then decides).
    window_evictions_in: u64,
    window_evictions_out: u64,
    window_victim_fallbacks: u64,
    /// Chain slots examined while choosing a victim, so the policy's own cost
    /// is a number rather than an assumption.
    window_probes: u64,
    /// Pool slots reached by `planLayer` while their slab was resident (a hit)
    /// and top-level slabs planned into the pool (a miss). `hits + misses` is
    /// the route's own slab count, which is what makes the hit rate derivable
    /// from the counters rather than inferred from the wall time.
    pool_hits: u64,
    pool_misses: u64,

    pub fn init(
        allocator: std.mem.Allocator,
        geometry: SlabGeometry,
        device_slot_count: u32,
        host_slot_count: u32,
    ) std.mem.Allocator.Error!SwapSet {
        assert(geometry.slab_count > 0);
        assert(device_slot_count + host_slot_count == geometry.slab_count);

        return initHot(
            allocator,
            geometry,
            device_slot_count,
            host_slot_count,
            0,
        );
    }

    /// `init` with `hot_slot_count` fixed device slots. The invariant is
    /// `hot + host == slab_count`: a slab is either permanently on the device
    /// (hot), permanently in pinned host memory, or cold and fetched into one
    /// of the remaining `device_slot_count - hot` pool slots. The pool slots
    /// are extra capacity, not a tier of their own, so they do not appear in
    /// that sum while empty.
    pub fn initHot(
        allocator: std.mem.Allocator,
        geometry: SlabGeometry,
        device_slot_count: u32,
        host_slot_count: u32,
        hot_slot_count: u32,
    ) std.mem.Allocator.Error!SwapSet {
        assert(geometry.slab_count > 0);
        assert(hot_slot_count <= device_slot_count);
        // Every slab is in at most one place, and the pool has at least one
        // slot. `host_slot_count == 0` is the whole-model shape: the hot
        // prefix is the arena's and every other address is assembled from the
        // checkpoint mapping on demand, so those addresses are in no tier here
        // and the sum is short of the slab count by design.
        assert(hot_slot_count + host_slot_count <= geometry.slab_count);
        if (hot_slot_count == 0) {
            // The owning mode: every device slot is a tier slot.
            assert(device_slot_count + host_slot_count <= geometry.slab_count);
            assert(device_slot_count > 0);
        } else {
            assert(device_slot_count > hot_slot_count);
        }

        var set: SwapSet = undefined;
        set.geometry = geometry;
        set.hot_slot_count = hot_slot_count;
        set.host_slot_count = host_slot_count;
        set.window_routes = 0;
        set.window_evictions_in = 0;
        set.window_evictions_out = 0;
        set.window_victim_fallbacks = 0;
        set.window_probes = 0;
        set.pool_hits = 0;
        set.pool_misses = 0;
        set.sweep = 0;
        set.window_span = 0;
        set.route_of_slab = try allocator.alloc(u32, geometry.slab_count);
        @memset(set.route_of_slab, no_route);
        set.device_slot_of_slab = try allocator.alloc(u32, geometry.slab_count);
        set.host_slot_of_slab = try allocator.alloc(u32, geometry.slab_count);
        set.slab_of_device_slot = try allocator.alloc(SlabAddress, device_slot_count);
        set.slab_of_host_slot = try allocator.alloc(SlabAddress, host_slot_count);
        set.previous = try allocator.alloc(u32, device_slot_count);
        set.next = try allocator.alloc(u32, device_slot_count);
        @memset(set.device_slot_of_slab, no_slot);
        @memset(set.host_slot_of_slab, no_slot);
        @memset(set.slab_of_device_slot, SlabAddress.none);
        @memset(set.slab_of_host_slot, SlabAddress.none);
        @memset(set.previous, no_slot);
        @memset(set.next, no_slot);
        set.head = no_slot;
        set.tail = no_slot;
        set.device_resident = 0;
        set.host_resident = 0;
        set.planned_moves = 0;
        assert(set.device_resident == 0);
        return set;
    }

    pub fn deinit(set: *SwapSet, allocator: std.mem.Allocator) void {
        assert(set.geometry.slab_count > 0);
        assert(set.next.len > 0);

        allocator.free(set.next);
        allocator.free(set.previous);
        allocator.free(set.slab_of_host_slot);
        allocator.free(set.slab_of_device_slot);
        allocator.free(set.host_slot_of_slab);
        allocator.free(set.device_slot_of_slab);
        allocator.free(set.route_of_slab);
    }

    /// Turns the route window on (I-087): on eviction, a pool slot whose slab
    /// no recent route of that slab's layer references is preferred over the
    /// least recently used one. `routes == 0` leaves pure LRU, which is what
    /// `init` starts in, so every existing caller and test is unchanged.
    pub fn enableWindow(set: *SwapSet, routes: u32) void {
        assert(set.geometry.experts_per_rank > 0);
        assert(set.route_of_slab.len == set.geometry.slab_count);
        assert(routes <= window_routes_max);
        assert(routes * set.geometry.layerCount() <= no_route - 1);

        // A geometry with one expert per layer has one slab in every route of
        // every layer, so a window spares nothing there: a flat address table
        // keeps pure LRU and says so, rather than paying for a chain walk that
        // cannot change a decision.
        set.window_routes = if (set.geometry.experts_per_rank > 1) routes else 0;
        set.window_span = set.window_routes * set.geometry.layerCount();
        assert(set.window_routes == 0 or set.window_span > 0);
    }

    /// Whether a recent route of the slab's own layer references it. Always
    /// false with the window off, which is what keeps the control path pure
    /// LRU.
    pub fn inWindow(set: *const SwapSet, address: SlabAddress) bool {
        assert(address.inside(set.geometry.slab_count));
        assert(set.route_of_slab.len == set.geometry.slab_count);

        const slab = address.index();
        if (set.window_routes == 0) {
            return false;
        } else {
            assert(set.window_routes > 0);
        }
        const mark = set.route_of_slab[slab];
        if (mark == no_route) {
            return false;
        } else {
            assert(mark != no_route);
        }
        assert(mark <= set.sweep);
        return set.sweep - mark < set.window_span;
    }

    /// Records that `address` already sits in device slot `slot`, as the loader
    /// leaves the hot part of the shard.
    pub fn admit(set: *SwapSet, address: SlabAddress, slot: u32) SwapError!void {
        assert(set.geometry.slab_count > 0);
        assert(set.slab_of_device_slot.len > 0);

        const slab = address.index();
        if (slab >= set.geometry.slab_count) {
            return SwapError.slab_out_of_range;
        } else if (slot >= set.slab_of_device_slot.len) {
            return SwapError.slot_out_of_range;
        } else if (set.device_slot_of_slab[slab] != no_slot) {
            return SwapError.slab_already_placed;
        } else if (set.slab_of_device_slot[slot] != SlabAddress.none) {
            return SwapError.slot_occupied;
        } else {
            assert(set.slab_of_device_slot[slot] == SlabAddress.none);
        }
        set.device_slot_of_slab[slab] = slot;
        set.slab_of_device_slot[slot] = address;
        set.host_slot_of_slab[slab] = no_slot;
        if (slot >= set.hot_slot_count) {
            // A fetch-pool slot joins the eviction chain; a hot slot is read
            // in place and never evicted, so it has no chain position.
            set.pushHead(slot);
        } else {
            assert(slot < set.hot_slot_count);
        }
        set.device_resident += 1;
        assert(set.slab_of_device_slot[slot] == address);
    }

    /// Records that `address` already sits in pinned host slot `slot`.
    pub fn stage(set: *SwapSet, address: SlabAddress, slot: u32) SwapError!void {
        assert(set.geometry.slab_count > 0);
        assert(set.slab_of_host_slot.len > 0);

        const slab = address.index();
        if (slab >= set.geometry.slab_count) {
            return SwapError.slab_out_of_range;
        } else if (slot >= set.slab_of_host_slot.len) {
            return SwapError.slot_out_of_range;
        } else if (set.host_slot_of_slab[slab] != no_slot) {
            return SwapError.slab_already_placed;
        } else if (set.slab_of_host_slot[slot] != SlabAddress.none) {
            return SwapError.slot_occupied;
        } else {
            assert(set.slab_of_host_slot[slot] == SlabAddress.none);
        }
        set.host_slot_of_slab[slab] = slot;
        set.slab_of_host_slot[slot] = address;
        set.device_slot_of_slab[slab] = no_slot;
        set.host_resident += 1;
        assert(set.slab_of_host_slot[slot] == address);
    }

    /// Plans the moves one routing result needs: every selected slab this rank
    /// owns that is cold is fetched from its host slot into the least recently
    /// used device slot, whose occupant is written back first. Resident slabs
    /// are only touched, so the LRU order follows the routing, not the clock.
    pub fn planLayer(
        set: *SwapSet,
        selected: []const SlabAddress,
        moves: []Move,
    ) SwapError!u32 {
        assert(set.geometry.slab_count > 0);
        assert(moves.len > 0);

        // One call is one route of one layer (I-087): the sweep advances here
        // and every selected slab is marked with it **before** any victim is
        // chosen, so this route's own slabs cannot be evicted by this route.
        // With the window off all of this is skipped and the order is exactly
        // the LRU order it was.
        if (set.window_routes > 0) {
            set.beginRoute(selected);
        } else {
            assert(set.window_routes == 0);
        }

        var count: u32 = 0;
        for (selected) |address| {
            const slab = address.index();
            if (slab >= set.geometry.slab_count) {
                return SwapError.slab_out_of_range;
            } else {
                assert(slab < set.geometry.slab_count);
            }
            if (set.device_slot_of_slab[slab] != no_slot) {
                if (set.device_slot_of_slab[slab] >= set.hot_slot_count) {
                    set.pool_hits += 1;
                } else {
                    assert(set.device_slot_of_slab[slab] < set.hot_slot_count);
                }
                set.touch(set.device_slot_of_slab[slab]);
            } else {
                if (count >= moves.len) {
                    return SwapError.move_buffer_too_small;
                } else {
                    assert(count < moves.len);
                }
                moves[count] = try set.planFetch(address);
                count += 1;
                set.pool_misses += 1;
            }
        }
        assert(count <= moves.len);
        return count;
    }

    /// Opens one route: advances the sweep and marks every slab the route
    /// selected with it. The caller's selection is one layer's routing, which
    /// is why one sweep number per route is enough to answer "did the last k
    /// routes of this slab's layer reference it" - see `window_span`.
    fn beginRoute(set: *SwapSet, selected: []const SlabAddress) void {
        assert(set.window_routes > 0);
        assert(set.window_span > 0);
        assert(set.sweep < no_route - 1);

        set.sweep += 1;
        for (selected) |address| {
            const slab = address.index();
            assert(slab < set.geometry.slab_count);
            set.route_of_slab[slab] = set.sweep;
        }
    }

    /// Reserves a device slot for one cold slab and describes the swap.
    fn planFetch(set: *SwapSet, address: SlabAddress) SwapError!Move {
        const slab = address.index();
        assert(slab < set.geometry.slab_count);
        assert(set.device_slot_of_slab[slab] == no_slot);

        const host_slot = set.host_slot_of_slab[slab];
        if (host_slot == no_slot) {
            // A pinned tier holds every cold slab, so no host slot there is a
            // lost slab. A tier with no host slots holds none of them: the
            // slab's bytes are the checkpoint mapping's and the fetch
            // assembles them without a host slot to leave behind.
            if (set.host_slot_count > 0) {
                return SwapError.slab_not_loaded;
            } else {
                assert(set.host_slot_count == 0);
            }
        } else {
            assert(host_slot < set.slab_of_host_slot.len);
        }

        // A free pool slot costs no writeback. Only when the pool is full is
        // the least recently used fetched slab evicted; hot slots are never in
        // the chain, so an arena slab cannot be displaced.
        if (set.hot_slot_count > 0 and set.freePoolSlot() != null) {
            const free = set.freePoolSlot().?;
            set.device_slot_of_slab[slab] = free;
            set.slab_of_device_slot[free] = address;
            set.host_slot_of_slab[slab] = no_slot;
            if (host_slot == no_slot) {
                // Mapping-backed: the slab was in no host slot, so no host
                // slot empties and the host count does not move.
                assert(set.host_slot_count == 0);
            } else {
                set.slab_of_host_slot[host_slot] = SlabAddress.none;
                // The cold slab is now on the device; its host slot is free
                // until the next eviction reuses it. The pools of placed slabs
                // still add up: one slab left the host tier for a device slot.
                set.host_resident -= 1;
            }
            set.device_resident += 1;
            set.pushHead(free);
            set.planned_moves += 1;
            assert(set.slab_of_device_slot[free] == address);
            return .{
                .fetch_slab = address,
                .host_slot = host_slot,
                .device_slot = free,
                .displaced_slab = SlabAddress.none,
            };
        } else {
            // Owning mode with an empty device tier, or an arena tier whose
            // pool is full and has no victim.
            if (set.tail == no_slot) {
                return SwapError.tier_not_populated;
            } else {
                assert(set.tail < set.slab_of_device_slot.len);
            }
        }
        const device_slot = set.victimSlot();
        const displaced = set.slab_of_device_slot[device_slot];
        assert(displaced != SlabAddress.none);
        set.unlink(device_slot);
        // The victim takes the host slot the fetched slab leaves: the tiers
        // exchange one slab, so neither total ever changes.
        set.device_slot_of_slab[displaced.index()] = no_slot;
        if (host_slot == no_slot) {
            // Mapping-backed: the victim is written nowhere. Its bytes are the
            // checkpoint's, so it is assembled again if it is next selected -
            // which is what keeps the cold side out of this process's RAM.
            assert(set.host_slot_count == 0);
            set.host_slot_of_slab[displaced.index()] = no_slot;
        } else {
            set.host_slot_of_slab[displaced.index()] = host_slot;
            set.slab_of_host_slot[host_slot] = displaced;
        }
        set.device_slot_of_slab[slab] = device_slot;
        set.slab_of_device_slot[device_slot] = address;
        set.host_slot_of_slab[slab] = no_slot;
        set.pushHead(device_slot);
        set.planned_moves += 1;
        assert(set.slab_of_device_slot[device_slot] == address);
        assert(host_slot == no_slot or
            set.slab_of_host_slot[host_slot] == displaced);
        return .{
            .fetch_slab = address,
            .host_slot = host_slot,
            .device_slot = device_slot,
            .displaced_slab = displaced,
        };
    }

    /// The pool slot this fetch evicts. **The route window is this function**
    /// (I-087): with the window on, the chain is walked from its eviction end
    /// towards the most recently used slot and the first slot whose slab no
    /// recent route of that slab's layer references wins, so a slab the
    /// current window still needs is passed over in favour of one it does not.
    /// A slab inside the window can still be evicted when the pool is entirely
    /// inside it - then LRU decides, as before, and the fallback counter says
    /// so.
    fn victimSlot(set: *SwapSet) u32 {
        assert(set.tail < set.slab_of_device_slot.len);
        assert(set.slab_of_device_slot[set.tail] != SlabAddress.none);

        if (set.window_routes == 0) {
            return set.tail;
        } else {
            assert(set.window_routes > 0);
        }
        var cursor = set.tail;
        while (cursor != no_slot) {
            assert(cursor >= set.hot_slot_count);
            assert(cursor < set.slab_of_device_slot.len);
            const slab = set.slab_of_device_slot[cursor];
            assert(slab != SlabAddress.none);
            set.window_probes += 1;
            if (!set.inWindow(slab)) {
                set.window_evictions_out += 1;
                return cursor;
            } else {
                assert(set.inWindow(slab));
                cursor = set.previous[cursor];
            }
        }
        set.window_victim_fallbacks += 1;
        set.window_evictions_in += 1;
        return set.tail;
    }

    /// An unoccupied fetch-pool slot, or null when the pool is full.
    fn freePoolSlot(set: *const SwapSet) ?u32 {
        assert(set.hot_slot_count <= set.slab_of_device_slot.len);

        var slot = set.hot_slot_count;
        while (slot < set.slab_of_device_slot.len) : (slot += 1) {
            if (set.slab_of_device_slot[slot] == SlabAddress.none) {
                return slot;
            } else {
                assert(set.slab_of_device_slot[slot] != SlabAddress.none);
            }
        }
        return null;
    }

    /// Moves a fetch-pool slot to the most recently used end of the chain. A
    /// hot slot is always resident and has no chain position, so touching it
    /// is a no-op.
    fn touch(set: *SwapSet, slot: u32) void {
        assert(slot < set.slab_of_device_slot.len);
        assert(set.slab_of_device_slot[slot] != SlabAddress.none);

        if (slot >= set.hot_slot_count) {
            set.unlink(slot);
            set.pushHead(slot);
            assert(set.head == slot);
        } else {
            assert(slot < set.hot_slot_count);
        }
    }

    /// Pushes an unchained device slot onto the most recently used end.
    fn pushHead(set: *SwapSet, slot: u32) void {
        assert(slot < set.next.len);
        assert(set.next[slot] == no_slot);

        set.previous[slot] = no_slot;
        set.next[slot] = set.head;
        if (set.head != no_slot) {
            set.previous[set.head] = slot;
        } else {
            set.tail = slot;
        }
        set.head = slot;
        assert(set.head == slot);
    }

    /// Removes a chained device slot from the LRU list.
    fn unlink(set: *SwapSet, slot: u32) void {
        assert(slot < set.next.len);
        assert(set.head != no_slot);

        const before = set.previous[slot];
        const after = set.next[slot];
        if (before != no_slot) {
            set.next[before] = after;
        } else {
            assert(set.head == slot);
            set.head = after;
        }
        if (after != no_slot) {
            set.previous[after] = before;
        } else {
            assert(set.tail == slot);
            set.tail = before;
        }
        set.previous[slot] = no_slot;
        set.next[slot] = no_slot;
        assert(set.next[slot] == no_slot);
    }

    /// Checks the two-tier invariant: every slab is in exactly one tier, the
    /// reverse maps agree, and the LRU chain holds exactly the resident slots.
    pub fn verify(set: *const SwapSet) SwapError!void {
        assert(set.geometry.slab_count > 0);
        assert(set.slab_of_host_slot.len == set.host_slot_count);

        var device_count: u32 = 0;
        var host_count: u32 = 0;
        for (0..set.geometry.slab_count) |index| {
            const slab: u32 = @intCast(index);
            const device_slot = set.device_slot_of_slab[slab];
            const host_slot = set.host_slot_of_slab[slab];
            if (device_slot != no_slot) {
                if (host_slot != no_slot) {
                    return SwapError.bookkeeping_inconsistent;
                } else {
                    assert(host_slot == no_slot);
                }
                if (set.slab_of_device_slot[device_slot].index() != slab) {
                    return SwapError.bookkeeping_inconsistent;
                } else {
                    assert(set.slab_of_device_slot[device_slot].index() == slab);
                }
                device_count += 1;
            } else if (host_slot != no_slot) {
                if (set.slab_of_host_slot[host_slot].index() != slab) {
                    return SwapError.bookkeeping_inconsistent;
                } else {
                    assert(set.slab_of_host_slot[host_slot].index() == slab);
                }
                host_count += 1;
            } else if (set.host_slot_count > 0) {
                // In a pinned tier a slab nobody holds has lost its bytes. A
                // mapping-backed tier holds none of the cold side: those
                // addresses are the checkpoint's.
                return SwapError.bookkeeping_inconsistent;
            } else {
                assert(set.host_slot_count == 0);
            }
        }
        if (device_count != set.device_resident) {
            return SwapError.bookkeeping_inconsistent;
        } else if (host_count != set.host_resident) {
            return SwapError.bookkeeping_inconsistent;
        } else {
            assert(device_count == set.device_resident);
        }
        try set.verifyWindow();
        try set.verifyChain();
    }

    /// The window's own invariant: a slab's route number is one this layer has
    /// actually planned, so a stale mark can never read as `inWindow`.
    fn verifyWindow(set: *const SwapSet) SwapError!void {
        assert(set.route_of_slab.len == set.geometry.slab_count);

        for (set.route_of_slab) |mark| {
            if (mark == no_route) {
                assert(set.sweep >= 0);
            } else if (mark > set.sweep) {
                return SwapError.bookkeeping_inconsistent;
            } else {
                assert(mark <= set.sweep);
            }
        }
    }

    /// Walks the LRU chain: it must be a simple list of the resident pool
    /// slots, and the hot slots must not be on it.
    fn verifyChain(set: *const SwapSet) SwapError!void {
        assert(set.previous.len == set.next.len);
        assert(set.previous.len > 0);

        var walked: u32 = 0;
        var cursor = set.tail;
        while (cursor != no_slot) {
            if (walked >= set.slab_of_device_slot.len) {
                return SwapError.bookkeeping_inconsistent;
            } else {
                assert(walked < set.slab_of_device_slot.len);
            }
            if (cursor < set.hot_slot_count) {
                return SwapError.bookkeeping_inconsistent;
            } else {
                assert(cursor >= set.hot_slot_count);
            }
            if (set.slab_of_device_slot[cursor] == SlabAddress.none) {
                return SwapError.bookkeeping_inconsistent;
            } else {
                assert(set.slab_of_device_slot[cursor] != SlabAddress.none);
            }
            walked += 1;
            cursor = set.previous[cursor];
        }
        if (walked != set.device_resident - set.hot_slot_count) {
            return SwapError.bookkeeping_inconsistent;
        } else {
            assert(walked == set.device_resident - set.hot_slot_count);
        }
    }

    /// Device slots that hold a slab.
    pub fn deviceSlotsInUse(set: *const SwapSet) u32 {
        assert(set.geometry.slab_count > 0);
        assert(set.device_resident <= set.slab_of_device_slot.len);

        return set.device_resident;
    }

    /// Host slots that hold a slab.
    pub fn hostSlotsInUse(set: *const SwapSet) u32 {
        assert(set.geometry.slab_count > 0);
        assert(set.host_resident <= set.slab_of_host_slot.len);

        return set.host_resident;
    }
};

pub const TierError = SwapError || cuda_context.DriverError;

/// The comms bench has to leave a readable report behind.
pub const ReportError = error{report_not_written};

/// Who moves a fetched slab's bytes into VRAM. See `ExpertTier.transport`.
pub const Transport = enum {
    /// `cuMemcpyHtoDAsync` per move, on the lane's copy stream.
    copy_engine,
    /// `slab_fetch_one`, on the lane's compute stream: same bytes, same
    /// ordering event, moved by the SMs instead of the copy engine.
    sm_kernel,
};

/// Fetch lanes: independent pinned bounces, each with its own copy stream and
/// its own completion event. A swap writes the displaced slab into the host
/// slot the fetched slab is leaving, so the fetched bytes have to be read out
/// somewhere first; one bounce per lane lets the CPU refill one while three
/// device copies are still reading theirs.
///
/// **Four is measured, not chosen.** One stream reaches 2.74 GB/s on this box
/// and four reach 6.56 GB/s (I-002's cold-copy probe); the Gen4 x4 link itself
/// is 7.9 GB/s, so a fifth lane has nothing left to win and costs another
/// 2.6 MB of pinned memory.
pub const lane_count: usize = 4;

/// Pinned bounces one lane owns. Two, so the host can assemble the next slab
/// of a decode batch while the previous copy on the same lane is still reading
/// its bounce: the host then waits only for the copy **two** moves back, which
/// had a whole other assembly to finish. One bounce per lane made that wait a
/// host stall — measured as 42 of the tier's 84 ms/token of `prepare` on the
/// decode path. Prefill's batches reuse a bounce every `2 * lane_count` moves,
/// so this changes nothing there (measured: `prepare` 40.2 -> 39.4 ms/token).
pub const bounces_per_lane: usize = 2;

/// The lane a move that `prefetch` has not carried yet reports.
pub const no_lane: u8 = 0xff;

/// The bounce a move that `prefetch` has not carried yet reports.
pub const no_bounce: u8 = 0xff;

/// `prefetch`'s `layer` for a caller that is not a layer walk - the
/// synchronous probe and the tier's own tests. Such a batch is timed into the
/// forward's totals and into no layer's row, because there is no layer.
pub const no_layer: u32 = std.math.maxInt(u32);

/// One layer's fetch during one forward: the timeline of the chain that decides
/// how much of it the device could not hide.
///
/// The five points the chain is made of, in the order they happen:
///
/// 1. **the ids are known** - `prefetch` is entered, which on the forward's path
///    is the host the moment after the router's readback returned (the
///    provider's LRU planning pass, at most one route wide, is inside the
///    offset);
/// 2. **assembly** - `assemble_ns`, the host memcpy of the slab images
///    (`SlabSource.fill` for a mapping-backed tier);
/// 3. **the first copy is issued** - `first_copy_ns`, measured from (1);
/// 4. **the first copy lands** - the lane's `landed` event;
/// 5. **the consuming kernel starts** - the compute stream's `need` event.
///
/// `span_ns = precopy_ns + copy_ns` and `exposed_ns = host_exposed_ns +
/// copy_exposed_ns` both close by construction: `precopy` is the bounding
/// lane's `[begin, its first copy]` and `copy` its `[first copy, end]`, while
/// `host_exposed` is the part of `exposed` the compute stream spent waiting for
/// a lane that had **no copy queued yet** and `copy_exposed` the part it spent
/// waiting inside a copy that was already on the wire. That split is the whole
/// question this table exists to answer: host time in the exposed term is
/// removable by moving the host out of the loop, transport time is not.
pub const LayerFetch = struct {
    /// `prefetch` calls this layer's fetch took, and slabs it fetched.
    requests: u32 = 0,
    moves: u32 = 0,
    /// Host ns from the ids being known to this layer's first copy being
    /// queued. The first request's, not the last's: it is the one the device
    /// waits for.
    first_copy_ns: u64 = 0,
    /// Host ns spent assembling and queueing this layer's moves.
    assemble_ns: u64 = 0,
    issue_ns: u64 = 0,
    /// Device ns, on the lane that bounded each batch: its span and the span's
    /// two halves.
    span_ns: u64 = 0,
    precopy_ns: u64 = 0,
    copy_ns: u64 = 0,
    /// Device ns the compute stream spent waiting for this layer's fetch, and
    /// the split of that wait into "the lane had nothing queued" and "the
    /// lane was copying".
    exposed_ns: u64 = 0,
    host_exposed_ns: u64 = 0,
    copy_exposed_ns: u64 = 0,
};

/// Layers a per-forward fetch timeline covers: the model's own count, added to
/// at `beginFetchAttribution`.
pub const layer_fetch_rows: usize = placement.layer_count;

/// Layers `printLayerTimeline` prints: enough to name the tail of a 48-layer
/// walk without burying the two lines that matter.
const layers_timeline_printed: u64 = 8;

/// One layer's row of the fetch timeline, as `printLayerTimeline` prints it.
/// Free of the tier so the director stays inside the project's 70-line rule.
fn printLayerFetchRow(layer: u32, row: LayerFetch) void {
    assert(layer < layer_fetch_rows);
    assert(row.requests > 0);

    std.debug.print(
        "  layer {d}: {d} moves in {d} batches, host {d} us to the first copy " ++
            "(of which assembly {d}, issue {d}); span {d} us = precopy {d} + copy {d}; " ++
            "exposed {d} = host {d} + copy {d}\n",
        .{
            layer,
            row.moves,
            row.requests,
            row.first_copy_ns / 1000,
            row.assemble_ns / 1000,
            row.issue_ns / 1000,
            row.span_ns / 1000,
            row.precopy_ns / 1000,
            row.copy_ns / 1000,
            row.exposed_ns / 1000,
            row.host_exposed_ns / 1000,
            row.copy_exposed_ns / 1000,
        },
    );
}

/// One lane's pinned bounces, copy stream and completion events.
///
/// The events have two readers and one meaning: `landed[slot]` is recorded on
/// `stream` immediately after every H2D that read `bounces[slot]`, so (a) the
/// **host** may refill that bounce once it completed, and (b) the **compute
/// stream** may read the device slot that copy wrote once it completed. One
/// event serves both because the copy is the only reader of the bounce and the
/// only writer of the slot. It is re-recorded per copy; a wait captures the
/// record in effect when the wait was enqueued (`cuStreamWaitEvent`), which is
/// why the compute stream waits for *its* slab and not for a later copy on the
/// same lane.
const FetchLane = struct {
    /// **Device-mapped**, not merely pinned: the host assembles a slab into a
    /// bounce and then either the copy engine or a kernel moves it, and a
    /// kernel can only read host memory the driver has mapped for it
    /// (`cuda_context.MappedHostBuffer`). The copy engine reads the same bytes
    /// through `.pinned()`, so one allocation serves both transports and the
    /// arm cannot change the assembly.
    bounces: [bounces_per_lane]cuda_context.MappedHostBuffer,
    stream: cuda_context.Stream,
    /// Whether `deinit` destroys `stream`: lane 0 may be the caller's queue
    /// (`initOn`/`initOnArena` take one), the rest are the tier's.
    owns_stream: bool,
    landed: [bounces_per_lane]cuda_context.Event,
};

/// One fetch-pool device slot's read marker: the compute stream's position
/// after the most recent product that read the slot, and whether that record
/// exists. `prefetch` waits this event before it overwrites the slot
/// (`RefillOrder.slot_read`); a slot with no record has never been read on the
/// compute stream, so it has no reader to wait for.
const SlotRead = struct {
    event: cuda_context.Event,
    armed: bool,
};

/// What `prefetch` must wait before a move's copies may touch its device slot.
/// This is the ownership decision itself, in one place and testable: the lane
/// wait that `prefetch` enqueues is chosen by it and nowhere else.
pub const RefillOrder = enum {
    /// The slot was free (`displaced_slab == SlabAddress.none`): it holds no bytes and
    /// has no queued reader, so there is nothing to wait for.
    free_slot,
    /// The slot's last reader is marked: wait that event, and only that event.
    slot_read,
    /// The slot held a slab but has no read marker: it was populated outside a
    /// provider batch (the synchronous `fetchAndWait`/probe paths). Fall back
    /// to the global compute fence for this move only. The pipelined forward
    /// never takes this branch.
    compute_fence,
};

/// Batches whose device-side timing is in flight. The host runs at most a few
/// batches ahead of the copy engines (it assembles each slab before queueing
/// it), so eight is far more than the lookahead and an entry drains within a
/// batch or two.
const fetch_timing_slots: usize = 8;

/// One batch's fetch timing, read from event timestamps rather than a host
/// clock: `lane_begin` and `lane_end` per lane around that lane's copies of
/// the batch, and `need` on the compute stream when it reaches the batch's
/// first product. The published numbers are `span = max(lane_end -
/// lane_begin)` over the lanes the batch used, `exposed = max(lane_end -
/// need, 0)` on the lane that bounded it, and `overlapped = span - exposed`.
///
/// **Per lane, not one `begin` for the batch.** The previous instrument had a
/// single `begin` on lane 0 and relied on the global compute fence to order
/// every lane's first copy after it. With the refill narrowed to per-slot
/// markers that order no longer exists: lane 1 can finish its copy while lane
/// 0 is still draining the previous batch, so a shared begin produces a
/// negative elapsed. Each lane's span is therefore measured on its own stream.
const FetchTiming = struct {
    live: bool,
    /// Recorded on each lane's own stream at the top of its first move, before
    /// the host assembles that move: `lane_end - lane_begin` is the lane's
    /// span, and `lane_copy_begin - lane_begin` the part before its first copy.
    lane_begin: [lane_count]cuda_context.Event,
    lane_end: [lane_count]cuda_context.Event,
    need: cuda_context.Event,
    /// Per lane: recorded just before that lane's **first** copy of this batch,
    /// so the published span splits into the time the lane spent waiting for
    /// the host to queue it or for its slot's last reader (`precopy`) and the
    /// time its copies took (`copy`). Per ring entry and not per lane, because
    /// one lane event would be re-recorded by a later batch before the drain
    /// read it.
    lane_copy_begin: [lane_count]cuda_context.Event,
    need_set: bool,
    /// Bit per lane: lanes this batch issued a copy on. `lane_end` is only
    /// recorded for them, and a mask rather than a count because the lanes a
    /// batch uses are not necessarily `0 .. n` (`prefetch` hands out lanes
    /// round-robin across batches, not from zero each time).
    lanes_used: u8,
    /// The layer this batch's route belonged to (`no_layer` off a layer walk),
    /// so the batch's span can be added to that layer's row of the timeline.
    layer: u32,
    /// Host ns from `prefetch` being entered to this batch's first copy being
    /// queued: the assembly that has to happen before the link can start.
    first_copy_ns: u64,
};

/// The route window's widest allowed `k`. The pool's own working set bounds
/// the useful value (k = 8 needs 1,510 slabs, k = 16 needs 2,343-2,823 against
/// a 1,950-slot pool), so anything past this is a caller that meant a different
/// knob.
pub const window_routes_max: u32 = 64;

/// `INFERNO_POOL_WINDOW`: how many of a layer's most recent routes a slab must
/// have been selected in to be spared eviction (I-087).
///
/// **The default is 0 - pure recency - because that is what the measurement
/// found.** A slab inside the window is by definition more recently selected
/// than any slab outside it, so on a chain ordered by selection recency the
/// window's criterion *is* the LRU order: the eviction walk picks the tail
/// whenever any out-of-window slab is resident, and falls back to the tail when
/// every pool slot is inside the window, where nothing can be spared. Measured
/// on prompt A's 32-step decode burst, k=8 and k=0 plan the same fetch: 3,941
/// cold slabs per burst, 340.5 MB/token, on both. The knob stays because the
/// counters below are how that equivalence is re-checked on another workload,
/// and a value that is not a number, or is past `window_routes_max`, is a
/// refusal: an input that silently falls back to a default is a measurement of
/// the default.
pub const window_routes_default: u32 = 0;

fn poolWindowRoutes() !u32 {
    const text = std.posix.getenv("INFERNO_POOL_WINDOW") orelse
        return window_routes_default;
    const value = std.fmt.parseInt(u32, text, 10) catch
        return error.PoolWindowInvalid;
    if (value > window_routes_max) {
        return error.PoolWindowInvalid;
    } else {
        assert(value <= window_routes_max);
    }
    return value;
}

/// One forward's route-window counters (I-087), all read from the swap set so
/// they are the policy's own arithmetic and not a reconstruction.
/// `evictions_in_window + evictions_out_of_window` is every eviction the
/// forward planned, and `hits + misses` is every slab its routes named.
pub const PoolWindow = struct {
    routes: u32,
    hits: u64,
    misses: u64,
    evictions_in_window: u64,
    evictions_out_of_window: u64,
    fallbacks: u64,
    probes: u64,

    /// Hits over selections, zero when the forward selected nothing.
    pub fn hitRate(self: PoolWindow) f64 {
        const total = self.hits + self.misses;
        if (total == 0) {
            assert(self.hits == 0);
            return 0.0;
        } else {
            assert(total > 0);
        }
        return @as(f64, @floatFromInt(self.hits)) /
            @as(f64, @floatFromInt(total));
    }
};

/// One rank's host-DRAM expert tier: cold slabs in pinned host memory, hot
/// slabs in one contiguous device arena, and the swap protocol that moves a
/// slab between them on the prefetch stream.
///
/// A batch of moves is one token's routing on this rank, not its whole cold
/// set: the router keeps `top_k_total = 10` of the 512 experts in every one of
/// the 48 layers (`kernels/moe.zig`), so a rank fetches ~120 slabs for one
/// token (48 layers x 10 / 4 ranks) while its cold set is 1 645 slabs at 256 K
/// context. Sizing a move buffer for the cold set sizes it for the wrong
/// quantity.
pub const ExpertTier = struct {
    geometry: SlabGeometry,
    /// Who moves a slab from its bounce into its VRAM slot. `copy_engine` is a
    /// `cuMemcpyHtoDAsync` per move; `sm_kernel` is `slab_fetch_one`, the same
    /// bytes on the same stream by the same event but moved by the SMs.
    ///
    /// **A measurement arm, not a preference.** The kernel measured 6.64 GB/s
    /// against the engine's 7.16 on this link, so on a free card it loses 7 %;
    /// it can only win if the copy engines are the contended resource and the
    /// SMs are idle. `INFERNO_FETCH_TRANSPORT=kernel` selects it.
    transport: Transport = .copy_engine,
    /// The `fetch` cubin, loaded only for the `sm_kernel` transport.
    fetch_kernels: ?fetch.Kernels = null,
    device_slot_count: u32,
    host_slot_count: u32,
    hot_slot_count: u32,
    host: cuda_context.PinnedHostBuffer,
    /// The load arena's hot-slab region: `hot_slot_count` slots the loader
    /// filled, read in place. Empty in the owning mode.
    hot: cuda_context.DeviceBuffer,
    /// The fetch pool for cold slabs: `device_slot_count - hot_slot_count`
    /// slots, owned when the tier allocated it and borrowed when it is the
    /// workspace beside a load arena.
    pool: cuda_context.DeviceBuffer,
    /// Whether `deinit` frees `pool`. The hot region belongs to the load
    /// arena either way.
    owns_device: bool,
    /// The fetch pipeline: `bounces_per_lane` pinned bounces, one copy stream
    /// and that many completion events per lane (`FetchLane`). Lane 0 is the
    /// stream the caller handed in; the rest are the tier's.
    lanes: [lane_count]FetchLane,
    /// The **fallback** for a slot that held a slab but has no `slot_read`
    /// marker (see `RefillOrder.compute_fence`): recorded on the compute stream
    /// by every `prefetch` before any of that batch's copies are queued, and
    /// waited by a lane before such a move's first copy. It is stage 30's rule
    /// in its old global form - *no slot is rewritten until every product
    /// queued before now has completed* - kept only for the paths that populate
    /// slots outside a provider batch. The pipelined forward waits the per-slot
    /// markers instead.
    compute_fence: cuda_context.Event,
    /// Per fetch-pool device slot, indexed by `slot - hot_slot_count`: the
    /// compute-stream event that last read the slot (`SlotRead`). This is
    /// I-044's invariant in its actual scope - *a slot may be refilled only
    /// after the compute stream has finished reading that slot* - and it is the
    /// primary ordering for `prefetch`; `compute_fence` above is the fallback.
    /// Hot arena slots are absent: they are never overwritten.
    slot_read: []SlotRead,
    /// Per host slot, only when the tier is pinned-host-slot backed rather than
    /// mapping backed: the event recording the last writeback queued into it,
    /// and whether the host has since waited for that event. I-044's rule — *a
    /// host slot is read into a bounce only after every copy the tier queued
    /// into it has completed* — is these two arrays plus the wait in
    /// `prefetch`, and it holds per slot, not per stream, because the next move
    /// may read a slot another lane wrote.
    host_written: []cuda_context.Event,
    host_clean: []bool,
    swap: SwapSet,
    /// Bytes fetched from host memory since init.
    fetch_bytes: u64,
    /// Bytes written back to host memory since init.
    writeback_bytes: u64,
    /// Non-null when a cold slab's bytes are assembled from the checkpoint
    /// mapping instead of copied out of the pinned host tier. Then
    /// `host_slot_count` is zero and `host` is empty.
    source: ?SlabSource,
    /// The pinned per-slab cache of cold slab images (`INFERNO_PINNED_SLABS`),
    /// when the deployment has one. A fetch then copies out of the cached slot
    /// instead of a bounce assembled from the mapping, so there is no bounce
    /// wait and no assembly memcpy on a hit, and the assembly happens once per
    /// slab instead of once per fetch. Null is the mapping-backed tier, which is
    /// the default and what every number before this arm was measured on.
    cache: ?PinnedColdCache,
    /// Cold slabs assembled from the mapping since init, and the CPU wall time
    /// those assemblies took. Reported, never gated: it is the decode-critical
    /// cost of the shape (one 12-record memcpy per cold slab).
    assembled_fetches: u64,
    assemble_ns: u64,
    /// Device time the fetch pipeline was in flight, the part of it the compute
    /// stream waited for, and the difference (fetch hidden behind compute).
    /// Each batch contributes `[first copy start, last copy landed]` from event
    /// timestamps on the fetch lanes, and its exposed tail from the moment the
    /// compute stream reached its first product. Batches whose timing could not
    /// be read are counted, not guessed at (`fetch_timings_dropped`).
    fetch_span_ns: u64,
    fetch_exposed_ns: u64,
    fetch_overlapped_ns: u64,
    fetch_batches_timed: u64,
    fetch_timings_dropped: u64,
    /// The span's own decomposition on the lane that bounded each batch: the
    /// part before that lane's first copy started (`fetch_precopy_ns`, the lane
    /// waiting for the host to queue it or for its slot's last reader) and the
    /// copies themselves (`fetch_copy_ns`).
    /// `precopy + copy == span` by construction, which is what makes the
    /// attribution a table rather than an estimate.
    fetch_precopy_ns: u64,
    fetch_copy_ns: u64,
    /// Per lane: copies issued, batches that used it, and the span that lane
    /// contributed (`begin -> its last copy`), summed over batches. A lane with
    /// no batches is idle: that is the lane-utilisation column.
    lane_moves: [lane_count]u64,
    lane_batches: [lane_count]u64,
    lane_span_ns: [lane_count]u64,
    /// Per layer, this forward's fetch timeline; see `LayerFetch`. Reset by
    /// `beginFetchAttribution` and printed by `printLayerTimeline`, which is
    /// the only reader: it exists to answer *which* layer's chain is exposed,
    /// which the forward's totals cannot say.
    layers: [layer_fetch_rows]LayerFetch,
    /// `assemble_ns` at the last `beginFetchAttribution`, so the printed
    /// assembly term is one forward's and not the process's.
    attribution_mark: u64,
    /// `fetch_span_ns` and `fetch_batches_timed` at the last
    /// `beginFetchAttribution`. Unlike the per-move terms these two are not
    /// zeroed there, because `loaded.zig` reports one forward by differencing
    /// them; so the print differences them too. Printing a cumulative span
    /// beside a per-forward precopy/copy is how a reader divided a whole
    /// chunk's span by one forward's batch count.
    attribution_span_mark: u64,
    attribution_batch_mark: u64,
    /// Host wall time, summed over moves: blocked on a bounce's previous copy
    /// (`bounce_wait_ns`), assembling the slab out of the mapping
    /// (`assemble_ns`), and issuing the copy plus its events (`issue_ns`).
    /// Their sum against the provider's `prepare_ns` says whether the host or
    /// the copy engine owns the gap between batches.
    bounce_wait_ns: u64,
    issue_ns: u64,
    /// Host wall time blocked in `awaitHostSlot`: a host slot is readable only
    /// after the writeback queued into it landed, and that block is neither the
    /// bounce wait above nor the assembly copy, so it needs its own term or it
    /// disappears into "other".
    host_slot_wait_ns: u64,
    /// Moves issued since `beginFetchAttribution`.
    attribution_moves: u64,
    /// Moves in batches whose timing entry existed: the denominator of the
    /// per-move attribution. It can be smaller than `attribution_moves` when
    /// the timing ring is full, and printing both makes that coverage gap
    /// visible instead of silently biasing the per-move numbers.
    timed_moves: u64,
    /// `fetch_timings_dropped` at the last `beginFetchAttribution`, so the
    /// print reports one forward's drops rather than the process's.
    attribution_drop_mark: u64,
    /// Moves since `beginFetchAttribution` that took the `compute_fence`
    /// fallback instead of waiting a per-slot marker. Zero on the pipelined
    /// forward's steady state; the synchronous `fetchAndWait` and
    /// `tierSlabProbe` paths can make it nonzero, and the attribution prints
    /// it so a silent fallback cannot hide.
    fence_refills: u64,
    /// I-087's policy counters at the last `beginFetchAttribution`, so the
    /// printed eviction table is one forward's and not the process's.
    window_marks: PoolWindow,
    /// The timing ring (`FetchTiming`) and the batch whose `need` has not been
    /// recorded yet.
    fetch_timings: [fetch_timing_slots]FetchTiming,
    open_timing: u8,

    pub fn init(
        allocator: std.mem.Allocator,
        geometry: SlabGeometry,
        device_slot_count: u32,
        host_slot_count: u32,
    ) !ExpertTier {
        return initOn(
            allocator,
            geometry,
            device_slot_count,
            host_slot_count,
            null,
        );
    }

    /// `init` on a queue the caller already owns: the engine runs the tier on
    /// the rank's dedicated `prefetch` stream, so a fetch never queues behind
    /// that rank's compute and the tier does not create a second queue.
    pub fn initOn(
        allocator: std.mem.Allocator,
        geometry: SlabGeometry,
        device_slot_count: u32,
        host_slot_count: u32,
        stream: ?*cuda_context.Stream,
    ) !ExpertTier {
        assert(device_slot_count > 0);
        assert(host_slot_count > 0);
        assert(device_slot_count + host_slot_count == geometry.slab_count);

        const device_bytes = @as(u64, device_slot_count) *
            geometry.slab_stride_bytes;
        const host_bytes = @as(u64, host_slot_count) *
            geometry.slab_stride_bytes;
        var tier: ExpertTier = undefined;
        tier.geometry = geometry;
        tier.device_slot_count = device_slot_count;
        tier.host_slot_count = host_slot_count;
        tier.hot_slot_count = 0;
        tier.owns_device = true;
        tier.hot = .{ .pointer = 0, .bytes = 0 };
        tier.pool = try cuda_context.DeviceBuffer.allocate(device_bytes);
        errdefer tier.pool.free();
        tier.host = try cuda_context.PinnedHostBuffer.allocate(host_bytes);
        errdefer tier.host.free();
        try tier.initPipeline(stream, host_slot_count);
        errdefer tier.deinitPipeline();
        tier.source = null;
        tier.swap = try SwapSet.init(
            allocator,
            geometry,
            device_slot_count,
            host_slot_count,
        );
        tier.swap.enableWindow(try poolWindowRoutes());
        tier.window_marks = tier.poolWindow();
        assert(tier.pool.bytes >= device_bytes);
        return tier;
    }

    /// The borrowed-arena mode: `hot` is the load arena's hot-slab region (the
    /// loader already wrote slabs `0 .. hot_slot_count` into it) and `pool` is
    /// the small fetch region beside it. The tier allocates no device memory:
    /// hot slabs are read where the load put them, and cold slabs are fetched
    /// into `pool` from the pinned host tier.
    ///
    /// The slab ids are dense: `0 .. hot_slot_count` are hot, the rest are
    /// cold and their host slots are `slab - hot_slot_count`. That is the
    /// all-512 single-device deployment of one layer, not the rank-sharded
    /// one; the caller names the geometry.
    pub fn initOnArena(
        allocator: std.mem.Allocator,
        geometry: SlabGeometry,
        hot: cuda_context.DeviceBuffer,
        pool: cuda_context.DeviceBuffer,
        hot_slot_count: u32,
        host_slot_count: u32,
        stream: ?*cuda_context.Stream,
        source: ?SlabSource,
        pinned_slabs: u32,
    ) !ExpertTier {
        assert(geometry.slab_count > 0);
        assert(hot_slot_count > 0);
        assert(hot_slot_count + host_slot_count <= geometry.slab_count);
        assert(hot.bytes >= @as(u64, hot_slot_count) *
            geometry.slab_stride_bytes);
        if (source != null) {
            // A mapping-backed tier keeps no cold slab: the two would be two
            // sources for the same bytes, and the pinned one would be invisible
            // in every number this file reports.
            assert(host_slot_count == 0);
        } else {
            assert(host_slot_count > 0);
        }
        assert(pool.bytes >= geometry.slab_stride_bytes);
        if (pinned_slabs > 0) {
            // A pinned cache is filled from the mapping and from nowhere else:
            // it is the cold side's own store, so there is no host slot for it
            // to be a second source of.
            assert(source != null);
            assert(host_slot_count == 0);
            assert(pinned_slabs <= pinned_slabs_max);
        } else {
            assert(pinned_slabs == 0);
        }

        const pool_slots: u32 = @intCast(pool.bytes /
            geometry.slab_stride_bytes);
        assert(pool_slots > 0);
        const device_slot_count = hot_slot_count + pool_slots;
        const host_bytes = @as(u64, host_slot_count) *
            geometry.slab_stride_bytes;
        var tier: ExpertTier = undefined;
        tier.geometry = geometry;
        tier.device_slot_count = device_slot_count;
        tier.host_slot_count = host_slot_count;
        tier.hot_slot_count = hot_slot_count;
        tier.owns_device = false;
        tier.hot = hot;
        tier.pool = pool;
        // A mapping-backed tier allocates no pinned arena: `host` stays empty
        // and the two `hostSlot*` accessors assert on a zero-slot tier, so a
        // host read is a loud error rather than a read of nothing.
        tier.host = if (host_bytes == 0)
            cuda_context.PinnedHostBuffer{
                .pointer = @ptrFromInt(@alignOf(u64)),
                .bytes = 0,
            }
        else
            try cuda_context.PinnedHostBuffer.allocate(host_bytes);
        errdefer if (host_bytes > 0) tier.host.free();
        try tier.initPipeline(stream, host_slot_count);
        errdefer tier.deinitPipeline();
        tier.source = source;
        tier.swap = try SwapSet.initHot(
            allocator,
            geometry,
            device_slot_count,
            host_slot_count,
            hot_slot_count,
        );
        tier.swap.enableWindow(try poolWindowRoutes());
        tier.window_marks = tier.poolWindow();
        if (pinned_slabs > 0) {
            assert(tier.cache == null);
            assert(host_slot_count == 0);
            tier.cache = try PinnedColdCache.init(
                allocator,
                geometry,
                pinned_slabs,
                source.?,
            );
        } else {
            assert(tier.cache == null);
        }
        // The arena's slabs are admitted by the caller, which is the only
        // place that knows how a slab address maps onto the loader's slot
        // order (`admitArena`): a whole-model address space is layer-major over
        // every expert, the arena is layer-major over this rank's shard, and
        // the two are not the same order for a deployment that owns all 512.
        assert(tier.swap.deviceSlotsInUse() == 0);
        return tier;
    }

    /// Admits one slab the loader already wrote into the arena: `address` is
    /// the tier's own address, `arena_slot` the index the walk gave it. No copy
    /// is made - the bytes are read in place - which is the property that makes
    /// the hot side free.
    pub fn admitArena(
        tier: *ExpertTier,
        address: SlabAddress,
        arena_slot: u32,
    ) SwapError!void {
        assert(address.inside(tier.geometry.slab_count));
        assert(arena_slot < tier.hot_slot_count);

        try tier.swap.admit(address, arena_slot);
        assert(tier.swap.device_slot_of_slab[address.index()] == arena_slot);
    }

    /// Brings up the fetch pipeline: one bounce, one copy stream and one
    /// completion event per lane, the compute fence every batch waits on, the
    /// per-host-slot writeback events, and the timing ring. `given` becomes
    /// lane 0's stream (the caller's queue) and is not destroyed by
    /// `deinitPipeline`; lanes 1.. are the tier's.
    ///
    /// The counters are zeroed here rather than in each constructor: they are
    /// the pipeline's, and a second spelling of "start at zero" is how one of
    /// them ends up uninitialized.
    fn initPipeline(
        tier: *ExpertTier,
        given: ?*cuda_context.Stream,
        host_slot_count: u32,
    ) !void {
        assert(tier.geometry.slab_stride_bytes > 0);
        assert(tier.geometry.slab_bytes > 0);
        assert(lane_count > 1);

        // The transport and its kernels start unset, and **these cannot come
        // from the field defaults on the struct**: both constructors build a
        // tier as `var tier: ExpertTier = undefined` and then assign field by
        // field, and a default belongs to a struct literal, not to that. Left
        // unset, the `?fetch.Kernels` tag reads as `Some` out of the poison
        // pattern and `deinit` unloads module handle `0xaaaaaaaaaaaaaaaa`,
        // which is a SIGSEGV inside `cuModuleUnload` after the last sample and
        // before the report — the `perfbench` teardown crash.
        tier.transport = .copy_engine;
        tier.fetch_kernels = null;
        assert(tier.transport == .copy_engine);
        assert(tier.fetch_kernels == null);
        // Same reason: a tier built as `undefined` reads as `Some` here, and an
        // unset cache tag would have `deinit` free an allocation nobody made.
        tier.cache = null;

        tier.fetch_bytes = 0;
        tier.writeback_bytes = 0;
        tier.assembled_fetches = 0;
        tier.assemble_ns = 0;
        tier.fetch_span_ns = 0;
        tier.fetch_exposed_ns = 0;
        tier.fetch_overlapped_ns = 0;
        tier.fetch_batches_timed = 0;
        tier.fetch_timings_dropped = 0;
        tier.fetch_precopy_ns = 0;
        tier.fetch_copy_ns = 0;
        tier.layers = [_]LayerFetch{.{}} ** layer_fetch_rows;
        tier.lane_moves = @splat(0);
        tier.lane_batches = @splat(0);
        tier.lane_span_ns = @splat(0);
        tier.bounce_wait_ns = 0;
        tier.issue_ns = 0;
        tier.host_slot_wait_ns = 0;
        tier.attribution_mark = 0;
        tier.attribution_span_mark = 0;
        tier.attribution_batch_mark = 0;
        tier.attribution_moves = 0;
        tier.timed_moves = 0;
        tier.attribution_drop_mark = 0;
        tier.fence_refills = 0;
        tier.open_timing = fetch_timing_slots;
        tier.compute_fence = try cuda_context.Event.create();
        errdefer tier.compute_fence.destroy();
        // One read marker per fetch-pool slot: the primary refill ordering.
        // A hot arena slot is never overwritten, so it needs none.
        const pool_slots: usize = tier.device_slot_count - tier.hot_slot_count;
        assert(pool_slots > 0);
        tier.slot_read = try std.heap.page_allocator.alloc(SlotRead, pool_slots);
        errdefer std.heap.page_allocator.free(tier.slot_read);
        var read_ready: usize = 0;
        errdefer {
            while (read_ready > 0) {
                read_ready -= 1;
                tier.slot_read[read_ready].event.destroy();
            }
        }
        while (read_ready < pool_slots) : (read_ready += 1) {
            tier.slot_read[read_ready] = .{
                .event = try cuda_context.Event.create(),
                .armed = false,
            };
        }
        var lane_ready: usize = 0;
        errdefer tier.deinitLanes(lane_ready);
        while (lane_ready < lane_count) : (lane_ready += 1) {
            const lane = &tier.lanes[lane_ready];
            lane.owns_stream = !(lane_ready == 0 and given != null);
            lane.stream = if (lane_ready == 0 and given != null)
                given.?.*
            else
                try cuda_context.Stream.create();
            errdefer if (lane.owns_stream) lane.stream.destroy();
            var event_ready: usize = 0;
            errdefer {
                while (event_ready > 0) {
                    event_ready -= 1;
                    lane.landed[event_ready].destroy();
                }
            }
            while (event_ready < bounces_per_lane) : (event_ready += 1) {
                lane.landed[event_ready] = try cuda_context.Event.create();
            }
            var bounce_ready: usize = 0;
            errdefer {
                while (bounce_ready > 0) {
                    bounce_ready -= 1;
                    lane.bounces[bounce_ready].free();
                }
            }
            while (bounce_ready < bounces_per_lane) : (bounce_ready += 1) {
                lane.bounces[bounce_ready] = try cuda_context.MappedHostBuffer.allocate(
                    tier.geometry.slab_stride_bytes,
                );
            }
        }
        // The transport arm: the fallback is the copy engine, which is what
        // every number before this was measured on.
        const transport_env = std.posix.getenv("INFERNO_FETCH_TRANSPORT");
        if (transport_env) |value| {
            if (std.mem.eql(u8, value, "kernel")) {
                tier.transport = .sm_kernel;
                const image = fetch.cubinBytes() catch
                    return SwapError.slab_not_loaded;
                tier.fetch_kernels = fetch.Kernels.init(image) catch
                    return SwapError.bookkeeping_inconsistent;
                std.debug.print(
                    "fetch transport: kernel (slab_fetch_one, {d} blocks of {d} " ++
                        "threads per slab), copy engine unused\n",
                    .{ fetch.blocks_per_item, fetch.fetch_threads },
                );
            } else {
                assert(tier.transport == .copy_engine);
            }
        } else {
            assert(tier.transport == .copy_engine);
        }
        var timing_ready: usize = 0;
        errdefer tier.deinitTimings(timing_ready);
        while (timing_ready < fetch_timing_slots) : (timing_ready += 1) {
            const timing = &tier.fetch_timings[timing_ready];
            timing.live = false;
            timing.need_set = false;
            timing.lanes_used = 0;
            timing.need = try cuda_context.Event.create();
            errdefer timing.need.destroy();
            var lane_begin_ready: usize = 0;
            errdefer {
                while (lane_begin_ready > 0) {
                    lane_begin_ready -= 1;
                    timing.lane_begin[lane_begin_ready].destroy();
                }
            }
            while (lane_begin_ready < lane_count) : (lane_begin_ready += 1) {
                timing.lane_begin[lane_begin_ready] = try cuda_context.Event.create();
            }
            var begin_ready: usize = 0;
            errdefer {
                while (begin_ready > 0) {
                    begin_ready -= 1;
                    timing.lane_copy_begin[begin_ready].destroy();
                }
            }
            while (begin_ready < lane_count) : (begin_ready += 1) {
                timing.lane_copy_begin[begin_ready] = try cuda_context.Event.create();
            }
            var ends_ready: usize = 0;
            errdefer {
                var ends = ends_ready;
                while (ends > 0) {
                    ends -= 1;
                    timing.lane_end[ends].destroy();
                }
            }
            while (ends_ready < lane_count) : (ends_ready += 1) {
                timing.lane_end[ends_ready] = try cuda_context.Event.create();
            }
        }
        // Only a pinned-host-slot tier orders host slots: a mapping-backed one
        // has none, so both arrays are zero-length and the branches that use
        // them are dead by construction. They are allocated either way, so
        // `deinitPipeline` frees one shape.
        tier.host_written = try std.heap.page_allocator.alloc(
            cuda_context.Event,
            host_slot_count,
        );
        errdefer std.heap.page_allocator.free(tier.host_written);
        var written_ready: usize = 0;
        errdefer tier.deinitHostWatch(written_ready);
        while (written_ready < host_slot_count) : (written_ready += 1) {
            tier.host_written[written_ready] = try cuda_context.Event.create();
        }
        tier.host_clean = try std.heap.page_allocator.alloc(
            bool,
            host_slot_count,
        );
        errdefer std.heap.page_allocator.free(tier.host_clean);
        @memset(tier.host_clean, true);
        assert(tier.lanes.len == lane_count);
    }

    fn deinitPipeline(tier: *ExpertTier) void {
        assert(tier.lanes.len == lane_count);

        for (tier.slot_read) |*read| {
            read.event.destroy();
        }
        std.heap.page_allocator.free(tier.slot_read);
        tier.deinitHostWatch(tier.host_written.len);
        std.heap.page_allocator.free(tier.host_clean);
        std.heap.page_allocator.free(tier.host_written);
        tier.deinitTimings(fetch_timing_slots);
        tier.deinitLanes(lane_count);
        tier.compute_fence.destroy();
    }

    /// Frees the first `count` lanes: events, bounces, and the streams the tier
    /// created (lane 0's may be the caller's).
    fn deinitLanes(tier: *ExpertTier, count: usize) void {
        assert(count <= lane_count);

        var index = count;
        while (index > 0) {
            index -= 1;
            const lane = &tier.lanes[index];
            var slot = bounces_per_lane;
            while (slot > 0) {
                slot -= 1;
                lane.bounces[slot].free();
                lane.landed[slot].destroy();
            }
            if (lane.owns_stream) {
                lane.stream.destroy();
            } else {
                assert(!lane.owns_stream);
            }
        }
    }

    /// Frees the first `count` host-slot writeback events.
    fn deinitHostWatch(tier: *ExpertTier, count: usize) void {
        assert(count <= tier.host_written.len);

        var index = count;
        while (index > 0) {
            index -= 1;
            tier.host_written[index].destroy();
        }
    }

    /// Frees the first `count` timing-ring entries.
    fn deinitTimings(tier: *ExpertTier, count: usize) void {
        assert(count <= fetch_timing_slots);

        var index = count;
        while (index > 0) {
            index -= 1;
            const timing = &tier.fetch_timings[index];
            for (&timing.lane_end) |*event| {
                event.destroy();
            }
            for (&timing.lane_copy_begin) |*event| {
                event.destroy();
            }
            for (&timing.lane_begin) |*event| {
                event.destroy();
            }
            timing.need.destroy();
        }
    }

    pub fn deinit(tier: *ExpertTier, allocator: std.mem.Allocator) void {
        assert(tier.pool.bytes >= tier.geometry.slab_stride_bytes);
        // The kernels and the transport are set together, in `initPipeline`,
        // and this is the assertion that makes an unwritten pair loud: a
        // `?Kernels` tag read out of the poison pattern used to reach
        // `cuModuleUnload` with `0xaaaaaaaaaaaaaaaa` and take the process down
        // inside the driver, after the measurement and before its report.
        assert((tier.transport == .sm_kernel) == (tier.fetch_kernels != null));

        tier.swap.deinit(allocator);
        tier.deinitPipeline();
        if (tier.cache) |*cache| {
            cache.deinit(allocator);
            tier.cache = null;
        } else {
            assert(tier.cache == null);
        }
        if (tier.fetch_kernels) |*kernels| {
            kernels.deinit();
            tier.fetch_kernels = null;
        } else {
            assert(tier.transport == .copy_engine);
        }
        if (tier.host.bytes > 0) {
            tier.host.free();
        } else {
            assert(tier.host_slot_count == 0);
        }
        if (tier.owns_device) {
            tier.pool.free();
        } else {
            // The pool is the caller's workspace and the hot region is the
            // load arena: neither is the tier's to free.
            assert(!tier.owns_device);
        }
    }

    /// The slab resident in a device slot, if any. The forward resolves the
    /// weights it computes from here, so an unfetched slab is an error at the
    /// product, not a silently stale matrix.
    pub fn residentSlot(tier: *const ExpertTier, address: SlabAddress) ?u32 {
        assert(address.inside(tier.geometry.slab_count));
        assert(tier.swap.device_slot_of_slab.len == tier.geometry.slab_count);

        const slot = tier.swap.device_slot_of_slab[address.index()];
        if (slot == no_slot) {
            return null;
        } else {
            assert(slot < tier.device_slot_count);
            return slot;
        }
    }

    /// The bytes of one device slot, for the expert products to read.
    pub fn slotBuffer(
        tier: *const ExpertTier,
        slot: u32,
    ) cuda_context.DeviceBuffer {
        assert(slot < tier.device_slot_count);
        assert(tier.geometry.slab_bytes > 0);
        return tier.deviceSlot(slot);
    }

    /// Records, on the **compute** stream, the position after the products
    /// that read `slot`. A later `prefetch` that overwrites this slot waits
    /// this event (`RefillOrder.slot_read`) instead of the global fence, which
    /// is I-044's invariant at its actual scope: only the slot being refilled
    /// has to be idle, not the whole compute queue.
    ///
    /// The caller must call this once per batch, after every product of the
    /// batch is queued and before the next `prepare` can plan an eviction. A
    /// hot arena slot is refused: it is never overwritten, so it has no marker.
    /// Re-recording is the normal case - the slot's next reader moves its
    /// marker forward - and an already enqueued lane wait keeps the record it
    /// captured when it was queued (`cuStreamWaitEvent`).
    pub fn noteSlotRead(
        tier: *ExpertTier,
        slot: u32,
        compute: *const cuda_context.Stream,
    ) TierError!void {
        assert(slot >= tier.hot_slot_count);
        assert(slot < tier.device_slot_count);
        assert(tier.slot_read.len == tier.device_slot_count - tier.hot_slot_count);
        assert(@intFromPtr(compute.handle) != 0);

        const read = &tier.slot_read[slot - tier.hot_slot_count];
        try read.event.record(compute);
        read.armed = true;
        assert(read.armed);
    }

    /// The wait a refill of `move`'s device slot must enqueue before its first
    /// copy. A displaced address of `SlabAddress.none` means the slot held
    /// nothing; an armed marker means the slot's last reader is named; a
    /// displaced slot with no marker was populated outside a provider batch and
    /// keeps the old fence.
    pub fn refillOrder(
        tier: *const ExpertTier,
        displaced: SlabAddress,
        device_slot: u32,
    ) RefillOrder {
        assert(device_slot >= tier.hot_slot_count);
        assert(device_slot < tier.device_slot_count);
        assert(tier.slot_read.len == tier.device_slot_count - tier.hot_slot_count);

        if (displaced == SlabAddress.none) {
            return .free_slot;
        } else {
            assert(displaced.inside(tier.geometry.slab_count));
        }
        const read = &tier.slot_read[device_slot - tier.hot_slot_count];
        if (read.armed) {
            return .slot_read;
        } else {
            assert(!read.armed);
            return .compute_fence;
        }
    }

    /// The read marker of one fetch-pool slot. Only meaningful when
    /// `refillOrder` says `.slot_read`.
    pub fn slotReadEvent(
        tier: *const ExpertTier,
        device_slot: u32,
    ) *const cuda_context.Event {
        assert(device_slot >= tier.hot_slot_count);
        assert(device_slot < tier.device_slot_count);
        assert(tier.slot_read.len == tier.device_slot_count - tier.hot_slot_count);

        return &tier.slot_read[device_slot - tier.hot_slot_count].event;
    }

    /// The device arena a slot lives in.
    fn deviceSlot(
        tier: *const ExpertTier,
        slot: u32,
    ) cuda_context.DeviceBuffer {
        assert(slot < tier.device_slot_count);
        assert(tier.geometry.slab_bytes <= tier.geometry.slab_stride_bytes);

        if (slot < tier.hot_slot_count) {
            assert(tier.hot.bytes >= @as(u64, tier.hot_slot_count) *
                tier.geometry.slab_stride_bytes);
            return .{
                .pointer = tier.hot.pointer +
                    slot * tier.geometry.slab_stride_bytes,
                .bytes = tier.geometry.slab_bytes,
            };
        } else {
            const pool_slot = slot - tier.hot_slot_count;
            assert(tier.pool.bytes >= @as(u64, pool_slot + 1) *
                tier.geometry.slab_stride_bytes);
            return .{
                .pointer = tier.pool.pointer +
                    pool_slot * tier.geometry.slab_stride_bytes,
                .bytes = tier.geometry.slab_bytes,
            };
        }
    }

    /// Byte offset of one host slot in its arena.
    fn hostOffset(tier: *const ExpertTier, slot: u32) u64 {
        assert(slot < tier.host_slot_count);
        assert(tier.geometry.slab_stride_bytes > 0);

        const offset = @as(u64, slot) * tier.geometry.slab_stride_bytes;
        assert(offset + tier.geometry.slab_bytes <= tier.host.bytes);
        return offset;
    }

    /// The pinned host memory a slot lives in.
    fn hostSlot(
        tier: *const ExpertTier,
        slot: u32,
    ) cuda_context.PinnedHostBuffer {
        assert(slot < tier.host_slot_count);
        assert(tier.geometry.slab_bytes <= tier.host.bytes);

        return .{
            .pointer = tier.host.pointer + tier.hostOffset(slot),
            .bytes = tier.geometry.slab_bytes,
        };
    }

    /// The pinned bytes of one host slot, as the CPU sees them.
    fn hostSlotBytes(tier: *const ExpertTier, slot: u32) []const u8 {
        assert(slot < tier.host_slot_count);
        assert(tier.geometry.slab_bytes <= tier.host.bytes);

        const offset = tier.hostOffset(slot);
        return tier.host.slice()[offset .. offset + tier.geometry.slab_bytes];
    }

    /// Copies one hot slab's checkpoint bytes into the device arena. The loader
    /// calls this once per slab that fits.
    pub fn uploadHotSlab(
        tier: *ExpertTier,
        address: SlabAddress,
        device_slot: u32,
        bytes: []const u8,
    ) TierError!void {
        assert(bytes.len > 0);
        // The tier's own slab, not the planned table's: the checkpoint ships
        // 2,764,884 B against the design's 2,611,212 B, and the planned
        // constant silently rejected every real slab at the first staging.
        assert(bytes.len <= tier.geometry.slab_bytes);

        const staged = try cuda_context.PinnedHostBuffer.allocate(
            std.mem.alignForward(u64, bytes.len, placement.page_bytes),
        );
        defer staged.free();
        @memcpy(staged.slice()[0..bytes.len], bytes);
        const target = tier.deviceSlot(device_slot);
        try tier.lanes[0].stream.copy_h_to_d(&target, &staged, bytes.len);
        // The staging buffer must outlive the copy.
        try tier.lanes[0].stream.synchronize();
        try tier.swap.admit(address, device_slot);
        assert(tier.swap.deviceSlotsInUse() > 0);
    }

    /// Copies one cold slab's checkpoint bytes into its pinned host slot.
    pub fn stageColdSlab(
        tier: *ExpertTier,
        address: SlabAddress,
        host_slot: u32,
        bytes: []const u8,
    ) TierError!void {
        assert(bytes.len > 0);
        assert(bytes.len <= tier.geometry.slab_bytes);

        const offset = tier.hostOffset(host_slot);
        const arena = tier.host.slice();
        if (offset + bytes.len > arena.len) {
            return SwapError.slot_out_of_range;
        } else {
            assert(offset + bytes.len <= arena.len);
        }
        @memcpy(arena[offset .. offset + bytes.len], bytes);
        try tier.swap.stage(address, host_slot);
        assert(tier.swap.hostSlotsInUse() > 0);
    }

    /// Plans the moves one layer's routing result needs.
    pub fn planLayer(
        tier: *ExpertTier,
        selected: []const SlabAddress,
        moves: []Move,
    ) SwapError!u32 {
        assert(tier.geometry.slab_count > 0);
        assert(moves.len > 0);

        const count = try tier.swap.planLayer(selected, moves);
        assert(count <= moves.len);
        // The caller reuses one move buffer per layer, so the lane and bounce a
        // previous batch wrote must be cleared here: `prefetch` refuses a
        // pre-set field, because the pipeline owns both.
        for (moves[0..count]) |*move| {
            move.lane = no_lane;
            move.slot = no_bounce;
        }
        return count;
    }

    /// Issues one batch's planned moves on the fetch lanes: the fetched slab is
    /// read into its lane's pinned bounce, the displaced slab is written into
    /// the host slot the fetch leaves, and the bounce is copied into the freed
    /// device slot. Order within a move matters: the victim is written back
    /// only after the bounce holds the fetched bytes.
    ///
    /// **Ownership ledger.** Each move belongs to lane `index % lane_count`
    /// and to that lane's bounce `(index / lane_count) % bounces_per_lane`:
    /// the lane's stream issues the writeback and the H2D, and that bounce's
    /// `landed` event records their completion. `Move.lane` and `Move.slot`
    /// are written here so the caller can wait for exactly the slab it is
    /// about to multiply.
    ///
    /// **The hazard, in one sentence:** a device slot must never be overwritten
    /// while any queued read of it is in flight. The readers are not just this
    /// batch: the compute stream's products read the slab a fetch put there,
    /// and a lane's writeback reads the victim it evicts. The ownership table
    /// for a device slot is therefore:
    ///
    /// | slot | writer | readers | reader completion waited by |
    /// |---|---|---|---|
    /// | fetch pool, being filled | H2D, lane L | compute products, any lane | `landed[L]` (compute) |
    /// | fetch pool, being evicted | writeback D2H + H2D, lane L | compute products, any lane | `slot_read[slot]` (lane L) |
    /// | fetch pool, free | H2D, lane L | none | nothing (`RefillOrder.free_slot`) |
    /// | hot arena | loader, once | compute products, any lane | never rewritten |
    ///
    /// **Ordering, stated as the three rules this function enforces.**
    ///
    /// 1. *A bounce is refilled only after the copy that read it completed*
    ///    (I-044, per lane). The host blocks on `landed[slot]` before the CPU
    ///    writes `bounces[slot]`; no other lane can touch this bounce. With two
    ///    bounces per lane the wait is for the copy two moves back, not for the
    ///    immediately preceding one, so the assembly of a batch's second slab
    ///    on a lane overlaps the first slab's copy instead of serialising
    ///    behind it.
    /// 2. *A host slot is read into a bounce only after every copy the tier
    ///    queued into it has completed* (I-044, per slot). With several lanes
    ///    the previous writer of a host slot may be a different stream, so the
    ///    wait is on `host_written[slot]` — recorded on whichever lane queued
    ///    the writeback — and it is a *host* wait, because the read it protects
    ///    is the CPU's. The LRU can hand a batch its own victim (move 0 evicts
    ///    Y to make room for X, move 1 fetches Y back), which is why the event
    ///    is per slot and not per stream: measured as expert 265 reading expert
    ///    314's slab before this rule existed.
    /// 3. *No device slot is rewritten until the products that last read it
    ///    have completed* (I-044, per slot; it replaces stage 30's global
    ///    `cuStreamSynchronize`). The marker is `slot_read[slot]`: the provider
    ///    that queues a batch's products records it on the compute stream after
    ///    the last product that reads the slot (`ExpertTier.noteSlotRead`), and
    ///    the lane that overwrites the slot waits that event before it queues
    ///    the writeback and the H2D. A wait captures the record in effect when
    ///    it is enqueued, so the slot's next reader may move the marker without
    ///    disturbing a copy already waiting on the old one. This is narrower
    ///    than the global fence that preceded it: in prefill the host plans a
    ///    layer ahead of the device, so the fence made every lane wait for the
    ///    whole queue while this waits only for the slot's own last reader.
    ///
    /// **Two exceptions, named rather than assumed away.** A free slot needs no
    /// wait: it holds nothing, and a planned fetch owns it. A displaced slot
    /// with no armed marker was populated outside a provider batch - the
    /// synchronous `fetchAndWait`/`tierSlabProbe` paths, which synchronize
    /// around their fetch - and falls back to `compute_fence`, the old global
    /// wait, for that move only. The pipelined forward never takes that branch:
    /// every product batch marks its fetch-pool slots before the next `prepare`
    /// can plan an eviction.
    ///
    /// **Why the narrowing (measured, 448-token chunk, 2026-12-02).** Before
    /// it, per token: 20.9 cold slabs = 57.7 MB in 11.3 batches of 1.85 moves,
    /// across a span of 28.6 ms. That span split, on the lane that bounded each
    /// batch, into **22.5 ms before the lane's first copy** and **6.1 ms of
    /// copies** - and the global fence was the whole of the first term. The
    /// copies themselves run at ~9.5 GB/s (the link's rate; `--scenario copy`
    /// measures 7.1 GB/s for one 2.76 MB transfer), so the achieved
    /// `bytes / span` of 2.0 GB/s is *not* a transport rate and must not be
    /// read as one.
    ///
    /// Depth could not buy that time back: mean copies in flight was 0.86 of
    /// the 8 this pipeline can hold, and a deeper queue only moved the fence
    /// later, because the fence was recorded when the host *planned*, not when
    /// the copy was needed. The fix is scope, not depth: the per-slot marker
    /// above lets a copy start as soon as the slot's own last reader finished,
    /// which with this pool's reuse distance is far behind the queue head.
    ///
    /// A move whose `lane` or `slot` is already set is refused: both are the
    /// pipeline's to assign, and a caller that pre-set one would make the
    /// ledger lie.
    ///
    /// `layer` names the layer the route belongs to so the batch's span can be
    /// added to that layer's row of the per-forward timeline (`LayerFetch`).
    /// `no_layer` is a caller outside a layer walk; its batches are timed into
    /// the forward's totals and into no row.
    pub fn prefetch(
        tier: *ExpertTier,
        moves: []Move,
        compute: *const cuda_context.Stream,
        layer: u32,
    ) TierError!void {
        assert(moves.len > 0);
        assert(tier.geometry.slab_bytes > 0);
        assert(@intFromPtr(compute.handle) != 0);
        assert(layer == no_layer or layer < layer_fetch_rows);

        // The fallback fence, for a displaced slot whose read marker is not
        // armed (see `RefillOrder.compute_fence`): everything the compute
        // stream has queued so far is that slot's potential readership. The
        // forward's per-slot waits below use their own markers, so this record
        // costs one event and orders nothing in the common path.
        try tier.compute_fence.record(compute);
        // The timeline's first point: the ids are already on the host here, so
        // this is the instant the fetch became plannable. Everything the layer
        // pays from it to its first copy is host work the link cannot start
        // under.
        const requested = std.time.nanoTimestamp();
        const row: ?*LayerFetch = if (layer == no_layer)
            null
        else
            &tier.layers[layer];
        const timing = tier.beginTiming(layer);
        if (timing != null) {
            tier.timed_moves += moves.len;
        }
        if (row) |layer_row| {
            layer_row.requests += 1;
            layer_row.moves += @intCast(moves.len);
        } else {
            assert(layer == no_layer);
        }
        for (moves, 0..) |*move, index| {
            const lane_index: usize = index % lane_count;
            const slot_index: usize = (index / lane_count) % bounces_per_lane;
            const lane = &tier.lanes[lane_index];
            if (move.lane != no_lane or move.slot != no_bounce) {
                return SwapError.bookkeeping_inconsistent;
            } else {
                assert(move.lane == no_lane and move.slot == no_bounce);
            }
            move.lane = @intCast(lane_index);
            move.slot = @intCast(slot_index);
            tier.lane_moves[lane_index] += 1;
            tier.attribution_moves += 1;
            // The lane's own span begins here, before the host assembles its
            // first move. It is per lane and not one batch event on lane 0:
            // with the per-slot refill, a lane may finish while another is
            // still draining, so a shared begin would not precede its end.
            if (index < lane_count) {
                if (timing) |entry| {
                    try entry.lane_begin[lane_index].record(&lane.stream);
                }
            } else {
                assert(index >= lane_count);
            }
            // Rule 1: this bounce is free only once the copy that read it
            // completed. It is also the host's forward progress: with four
            // lanes and two bounces the CPU is always assembling a bounce whose
            // last reader completed a whole batch of moves ago.
            //
            // A tier with a pinned cache does not touch the bounce at all - its
            // copy reads the cached slot - so it has nothing to wait for here,
            // and the wait is the term the cache removes.
            var host = std.time.Timer.start() catch
                return SwapError.bookkeeping_inconsistent;
            if (tier.cache == null) {
                try lane.landed[slot_index].synchronize();
                tier.bounce_wait_ns += host.lap();
            } else {
                assert(tier.cache != null);
            }
            // Rule 3, per slot: wait this slot's own last reader, on the lane
            // that is about to overwrite it. It is enqueued before the
            // writeback (which reads the victim) and before the H2D (which
            // overwrites it), and before `lane_copy_begin`, so the attribution's
            // `precopy` term carries the wait instead of hiding it in `copy`.
            switch (tier.refillOrder(move.displaced_slab, move.device_slot)) {
                .free_slot => {},
                .slot_read => try lane.stream.wait_event(
                    tier.slotReadEvent(move.device_slot),
                ),
                .compute_fence => {
                    tier.fence_refills += 1;
                    try lane.stream.wait_event(&tier.compute_fence);
                },
            }
            const bounce = cuda_context.PinnedHostBuffer{
                .pointer = lane.bounces[slot_index].pointer,
                .bytes = tier.geometry.slab_bytes,
            };
            // **The one place the copy's source is chosen.** A tier with a
            // pinned cache copies out of the cached slot: filled from the
            // mapping on a miss, already resident on a hit. Nothing is
            // assembled into the bounce then, so the bounce wait above, the
            // per-fetch assembly memcpy and its third DDR4 touch are all gone,
            // and a hit costs the host one array probe.
            //
            // **There is deliberately no in-place variant here.** Reading the
            // cached slab where it lies - the pool slot's own device alias, no
            // copy at all - was built and measured at a 16,384-token chunk and
            // it is a dead end: **255.7 s of host block for one forward against
            // 24.95 s**, 15,606 us/token against 1,523 (10.2x; five consecutive
            // forwards of the same arm ran 257.8-287.5 s). The reason is the
            // access pattern, not the cache: the Phase 0 probe read a slab
            // *sequentially, coalesced, 1024 blocks* and got 6.68 GB/s, while
            // the expert tile **gathers 128-byte rows** scattered across those
            // 2.77 MB, and each gather pays the full link round trip with no DMA
            // engine batching them - 48.6 GB of them per forward at an achieved
            // **0.19 GB/s**, 35x below the probe. Bulk copy is what PCIe is
            // good at; random access is not. The arithmetic says the same thing
            // from the other end: at the tile's ~320 FLOP per weight byte a
            // 6.68 GB/s link caps it at ~2 TF against the 19.4 TF it reaches
            // from HBM. Two more prices, both measured: the read lands *inside*
            // the product kernel, so the 449 us/token of link time it costs has
            // no compute to hide under (the copy path overlaps 76-88 % of it),
            // and a 49.8 GB pin starves a 62 GB box's page cache. The pinned
            // cache is a **staging** structure - it is what makes the bytes
            // resident and repeatable - and it is never a read path.
            var origin = bounce;
            var cache_slot: u32 = no_slot;
            if (tier.cache) |*cache| {
                const filled_before = cache.fill_ns;
                const acquired = cache.acquire(move.fetch_slab) catch
                    return SwapError.slab_not_loaded;
                const filled_ns = cache.fill_ns - filled_before;
                origin = cache.pinned(acquired.slot);
                cache_slot = acquired.slot;
                if (filled_ns > 0) {
                    tier.assemble_ns += filled_ns;
                    if (row) |layer_row| layer_row.assemble_ns += filled_ns;
                    tier.assembled_fetches += 1;
                    assert(tier.assembled_fetches > 0);
                } else {
                    assert(acquired.filled == false);
                }
            } else if (tier.source) |source| {
                const image = lane.bounces[slot_index].slice()[0..tier.geometry.slab_bytes];
                // Mapping-backed: the cold slab is assembled out of the
                // checkpoint's pages. This is the one CPU memcpy of the fetch
                // and its cost is reported (`assemble_ns`), because it, not the
                // PCIe copy, is what a cold-heavy decode step pays.
                var timer = std.time.Timer.start() catch
                    return SwapError.bookkeeping_inconsistent;
                source.fill(source.user, move.fetch_slab, image) catch
                    return SwapError.slab_not_loaded;
                const assembled = timer.read();
                tier.assemble_ns += assembled;
                if (row) |layer_row| layer_row.assemble_ns += assembled;
                tier.assembled_fetches += 1;
                assert(tier.assembled_fetches > 0);
            } else {
                const image = lane.bounces[slot_index].slice()[0..tier.geometry.slab_bytes];
                // Rule 2: the pinned host slot is readable by the CPU only
                // after the last writeback queued into it completed.
                try tier.awaitHostSlot(move.host_slot);
                @memcpy(image, tier.hostSlotBytes(move.host_slot));
            }
            // The lane's first copy of this batch, recorded **after** the host
            // has assembled the bounce: everything between this event and
            // `lane_end` is the lane copying, everything before it is the lane
            // waiting for the host or for the slot's last reader. Recording it
            // before the assembly (as it was when the global fence separated
            // the two) would count the host's memcpy as copy time now that the
            // lane is no longer blocked ahead of it.
            if (index < lane_count) {
                if (timing) |entry| {
                    try entry.lane_copy_begin[lane_index].record(&lane.stream);
                }
            } else {
                assert(index >= lane_count);
            }
            host.reset();
            if (move.displaced_slab == SlabAddress.none) {
                // A slot that was never used holds nothing to write back.
            } else if (move.host_slot == no_slot) {
                // Mapping-backed and evicting: the victim's bytes are the
                // checkpoint's, so it is dropped rather than written anywhere.
                assert(tier.source != null);
            } else {
                const victim = tier.deviceSlot(move.device_slot);
                const destination = tier.hostSlot(move.host_slot);
                try lane.stream.copy_d_to_h(
                    &destination,
                    &victim,
                    tier.geometry.slab_bytes,
                );
                try tier.noteHostWrite(move.host_slot, lane);
                tier.writeback_bytes += tier.geometry.slab_bytes;
            }
            const destination = tier.deviceSlot(move.device_slot);
            // **The one place the transport is chosen.** Both arms copy the same
            // bytes from the same source into the same slot on the same lane
            // stream and are ordered by the same `landed` event below, so the
            // comparison is of the mover and of nothing else.
            switch (tier.transport) {
                .copy_engine => try lane.stream.copy_h_to_d(
                    &destination,
                    &origin,
                    tier.geometry.slab_bytes,
                ),
                .sm_kernel => fetch.launchSlabFetchOne(
                    &(tier.fetch_kernels orelse
                        return SwapError.bookkeeping_inconsistent),
                    &lane.stream,
                    if (cache_slot != no_slot)
                        tier.cache.?.deviceBytes(cache_slot).pointer
                    else
                        @intFromPtr(lane.bounces[slot_index].device_pointer),
                    destination.pointer,
                    tier.geometry.slab_bytes,
                    fetch.blocks_per_item,
                ) catch return SwapError.bookkeeping_inconsistent,
            }
            // The cached slot's bytes are now on the wire: the host may not
            // refill it until this lane's read of it landed.
            if (cache_slot != no_slot) {
                try tier.cache.?.noteCopy(cache_slot, &lane.stream);
            } else {
                assert(cache_slot == no_slot);
            }
            // The timeline's third point: this batch's first copy is now on the
            // wire. Everything between `requested` and here - the bounce wait,
            // the slot's reader, the assembly, the queueing - is host work the
            // fetch paid before the link could carry a byte.
            if (index == 0) {
                if (timing) |entry| {
                    entry.first_copy_ns = @as(
                        u64,
                        @intCast(std.time.nanoTimestamp() - requested),
                    );
                }
                if (row) |layer_row| {
                    if (layer_row.first_copy_ns == 0) {
                        layer_row.first_copy_ns = @as(
                            u64,
                            @intCast(std.time.nanoTimestamp() - requested),
                        );
                    } else {
                        assert(layer_row.first_copy_ns > 0);
                    }
                }
            } else {
                assert(index > 0);
            }
            // Recorded on the lane's own stream, after the copy that read the
            // bounce: the host may refill it and the compute stream may read
            // the slot once this completes.
            try lane.landed[slot_index].record(&lane.stream);
            const issued = host.lap();
            tier.issue_ns += issued;
            if (row) |layer_row| layer_row.issue_ns += issued;
            tier.fetch_bytes += tier.geometry.slab_bytes;
        }
        if (timing) |entry| {
            // One end event per used lane, after that lane's last copy of this
            // batch. `lanes_used` is the mask the drain reads them for.
            const used: usize = @min(moves.len, lane_count);
            var mask: u8 = 0;
            var lane_index: usize = 0;
            while (lane_index < used) : (lane_index += 1) {
                try entry.lane_end[lane_index].record(&tier.lanes[lane_index].stream);
                mask |= @as(u8, 1) << @intCast(lane_index);
                tier.lane_batches[lane_index] += 1;
            }
            entry.lanes_used = mask;
            assert(entry.lanes_used != 0);
        }
        assert(tier.fetch_bytes > 0);
    }

    /// Blocks the CPU until the last writeback queued into `host_slot`
    /// completed. A mapping-backed tier has no host slots and never reaches
    /// this; a tier whose `host_clean[slot]` is already true has nothing to
    /// wait for, which is the common case (one writeback per eviction).
    fn awaitHostSlot(tier: *ExpertTier, host_slot: u32) TierError!void {
        assert(host_slot != no_slot or tier.host_slot_count == 0);
        assert(tier.host_clean.len == tier.host_slot_count);

        if (tier.host_slot_count == 0) {
            // Mapping-backed: the bytes come from the checkpoint mapping, not
            // from a host slot, and the move's `host_slot` is `no_slot`.
            assert(host_slot == no_slot);
            return;
        } else {
            assert(host_slot < tier.host_slot_count);
        }
        if (tier.host_clean[host_slot]) {
            return;
        } else {
            assert(!tier.host_clean[host_slot]);
        }
        var timer = std.time.Timer.start() catch {
            try tier.host_written[host_slot].synchronize();
            tier.host_clean[host_slot] = true;
            return;
        };
        try tier.host_written[host_slot].synchronize();
        tier.host_slot_wait_ns += timer.read();
        tier.host_clean[host_slot] = true;
        assert(tier.host_clean[host_slot]);
    }

    /// Records, on the lane that queued it, that a writeback into `host_slot`
    /// is now in flight. `awaitHostSlot` is the other half.
    fn noteHostWrite(tier: *ExpertTier, host_slot: u32, lane: *const FetchLane) TierError!void {
        assert(tier.host_clean.len == tier.host_slot_count);
        assert(@intFromPtr(lane.stream.handle) != 0);

        if (tier.host_slot_count == 0) {
            assert(host_slot == no_slot);
            return;
        } else {
            assert(host_slot < tier.host_slot_count);
        }
        try tier.host_written[host_slot].record(&lane.stream);
        tier.host_clean[host_slot] = false;
        assert(!tier.host_clean[host_slot]);
    }

    /// Pinned host bytes this tier holds: its host arena plus one bounce per
    /// lane. Zero host slots means the cold side is the checkpoint mapping's,
    /// and this is the whole of what the tier itself pins.
    pub fn hostAllocatedBytes(tier: *const ExpertTier) u64 {
        assert(tier.geometry.slab_stride_bytes > 0);
        assert(tier.lanes.len == lane_count);

        return tier.host.bytes +
            @as(u64, lane_count) * bounces_per_lane *
                tier.geometry.slab_stride_bytes;
    }

    /// The synchronous form: fence on lane 0's own stream, fetch, then block
    /// until every copy landed. A test or a probe that wants the bytes rather
    /// than a pipeline uses this; the forward never does.
    pub fn fetchAndWait(tier: *ExpertTier, moves: []Move) TierError!void {
        assert(moves.len > 0);
        assert(tier.geometry.slab_bytes > 0);

        try tier.prefetch(moves, &tier.lanes[0].stream, no_layer);
        try tier.waitReady();
    }

    /// Blocks until every copy `prefetch` issued is on the device. The
    /// pipelined forward never calls this — it waits per slab, on the compute
    /// stream, through `Move.lane` — so this is the synchronous form for the
    /// probe and for tests.
    pub fn waitReady(tier: *const ExpertTier) TierError!void {
        assert(tier.geometry.slab_bytes > 0);
        assert(tier.fetch_bytes > 0);

        for (&tier.lanes) |*lane| {
            for (&lane.landed) |*event| {
                try event.synchronize();
            }
        }
        assert(tier.fetch_bytes > 0);
    }

    /// The compute stream's position when it reaches the batch's first product:
    /// record it here, exactly once per batch, **before** the wait for that
    /// slab. `exposed` is measured from this event, so it must sit on the
    /// compute stream ahead of the first wait and behind the shared expert —
    /// everything the fetch can legitimately hide behind.
    pub fn recordNeed(tier: *ExpertTier, compute: *const cuda_context.Stream) TierError!void {
        assert(@intFromPtr(compute.handle) != 0);
        assert(tier.open_timing <= fetch_timing_slots);

        if (tier.open_timing == fetch_timing_slots) {
            // The batch's timing was dropped (no ring entry); nothing to mark.
            return;
        } else {
            assert(tier.open_timing < fetch_timing_slots);
        }
        const timing = &tier.fetch_timings[tier.open_timing];
        if (timing.live and !timing.need_set) {
            try timing.need.record(compute);
            timing.need_set = true;
            assert(timing.need_set);
        } else {
            assert(!timing.live or timing.need_set);
        }
    }

    /// Starts a timing entry for the batch about to be issued, draining the
    /// ring first. Returns null when every entry is still in flight: the batch
    /// is fetched anyway and counted as unmeasured, because a dropped
    /// measurement must not become a dropped fetch.
    fn beginTiming(tier: *ExpertTier, layer: u32) ?*FetchTiming {
        assert(tier.fetch_timings.len == fetch_timing_slots);
        assert(layer == no_layer or layer < layer_fetch_rows);

        tier.drainTimings() catch |err| {
            std.log.warn("tier: fetch timing drain: {s}", .{@errorName(err)});
        };
        for (&tier.fetch_timings, 0..) |*timing, index| {
            if (!timing.live) {
                timing.live = true;
                timing.need_set = false;
                timing.lanes_used = 0;
                timing.layer = layer;
                timing.first_copy_ns = 0;
                tier.open_timing = @intCast(index);
                return timing;
            } else {
                assert(timing.live);
            }
        }
        tier.fetch_timings_dropped += 1;
        tier.open_timing = fetch_timing_slots;
        return null;
    }

    /// Adds every completed timing entry to the published counters and frees
    /// it. An entry is complete when its lane ends and its `need` (or, for a
    /// batch that never reached a product, its lane ends alone) are done.
    fn drainTimings(tier: *ExpertTier) TierError!void {
        assert(tier.fetch_timings.len == fetch_timing_slots);

        for (&tier.fetch_timings) |*timing| {
            if (timing.live) {
                try tier.drainTiming(timing);
            } else {
                assert(!timing.live);
            }
        }
    }

    fn drainTiming(tier: *ExpertTier, timing: *FetchTiming) TierError!void {
        assert(timing.live);
        assert(timing.lanes_used <= (1 << lane_count) - 1);

        if (timing.lanes_used == 0) {
            // Nothing was issued under this entry: it cannot be measured, and
            // it must not hold a ring slot.
            timing.live = false;
            return;
        } else {
            assert(timing.lanes_used > 0);
        }
        var lanes: usize = 0;
        while (lanes < lane_count) : (lanes += 1) {
            if (timing.lanes_used & (@as(u8, 1) << @intCast(lanes)) == 0) {
                continue;
            } else {
                assert(timing.lanes_used & (@as(u8, 1) << @intCast(lanes)) != 0);
            }
            if (!try timing.lane_end[lanes].completed()) {
                return;
            } else {
                assert(try timing.lane_end[lanes].completed());
            }
            if (!try timing.lane_copy_begin[lanes].completed()) {
                return;
            } else {
                assert(try timing.lane_copy_begin[lanes].completed());
            }
        }
        if (timing.need_set and !try timing.need.completed()) {
            return;
        } else {
            assert(!timing.need_set or try timing.need.completed());
        }
        var end_ns: u64 = 0;
        var bound_lane: usize = 0;
        var have_lane = false;
        lanes = 0;
        while (lanes < lane_count) : (lanes += 1) {
            if (timing.lanes_used & (@as(u8, 1) << @intCast(lanes)) == 0) {
                continue;
            } else {
                assert(timing.lanes_used & (@as(u8, 1) << @intCast(lanes)) != 0);
            }
            // Per lane, on that lane's own stream: both events are recorded
            // there and `lane_end` is always after `lane_begin`.
            const elapsed = try cuda_context.Event.elapsed_nanoseconds(
                &timing.lane_begin[lanes],
                &timing.lane_end[lanes],
            );
            tier.lane_span_ns[lanes] += elapsed;
            if (!have_lane or elapsed > end_ns) {
                end_ns = elapsed;
                bound_lane = lanes;
                have_lane = true;
            } else {
                assert(have_lane and elapsed <= end_ns);
            }
        }
        assert(have_lane);
        // The span's own split, on the lane that bounded the batch: the lane's
        // copies are `first copy -> last copy`, and everything before its first
        // copy is the lane waiting for the host to hand it one.
        var copy_ns: u64 = 0;
        if (end_ns > 0) {
            const queued = try cuda_context.Event.elapsed_nanoseconds(
                &timing.lane_begin[bound_lane],
                &timing.lane_copy_begin[bound_lane],
            );
            const pre = @min(queued, end_ns);
            tier.fetch_precopy_ns += pre;
            copy_ns = end_ns - pre;
        } else {
            assert(end_ns == 0);
        }
        tier.fetch_copy_ns += copy_ns;
        var exposed_ns: u64 = end_ns;
        // The exposure's own split, in the same device clock: the compute
        // stream arrives at the batch's first product at `need`, and from there
        // the wait is either on a lane that has **no copy queued yet** (the
        // host, and everything the lane is waiting for behind it) or on a copy
        // already on the wire (the transport). Both are fractions of `end_ns`
        // measured from `lane_begin`, so the two add to `exposed_ns` by
        // construction rather than by estimate.
        var host_exposed_ns: u64 = 0;
        if (timing.need_set) {
            // `need` is on the compute stream and the lane begin on a fetch
            // lane; with the refill narrowed, either may come first, so the
            // difference is read signed. A non-positive difference means the
            // compute stream reached the batch's first product before this
            // lane's span began, and the whole span was exposed.
            const need_from_begin = try cuda_context.Event.elapsed_nanoseconds_signed(
                &timing.lane_begin[bound_lane],
                &timing.need,
            );
            if (need_from_begin > 0) {
                const need_ns: u64 = @intCast(need_from_begin);
                exposed_ns = if (end_ns > need_ns) end_ns - need_ns else 0;
                if (copy_ns == 0) {
                    // No copy was queued at all: the whole wait is the host's.
                    host_exposed_ns = exposed_ns;
                } else {
                    const queued = end_ns - copy_ns;
                    host_exposed_ns = if (queued > need_ns) queued - need_ns else 0;
                }
            } else {
                assert(need_from_begin <= 0);
            }
        } else {
            // No product was ever marked (the synchronous `waitReady` path):
            // the whole span was exposed.
            assert(!timing.need_set);
            host_exposed_ns = exposed_ns;
        }
        assert(host_exposed_ns <= exposed_ns);
        tier.fetch_span_ns += end_ns;
        tier.fetch_exposed_ns += exposed_ns;
        tier.fetch_overlapped_ns += end_ns - exposed_ns;
        tier.fetch_batches_timed += 1;
        if (timing.layer != no_layer) {
            assert(timing.layer < layer_fetch_rows);
            const row = &tier.layers[timing.layer];
            row.span_ns += end_ns;
            row.precopy_ns += end_ns - copy_ns;
            row.copy_ns += copy_ns;
            row.exposed_ns += exposed_ns;
            row.host_exposed_ns += host_exposed_ns;
            row.copy_exposed_ns += exposed_ns - host_exposed_ns;
        } else {
            assert(timing.layer == no_layer);
        }
        timing.live = false;
        if (tier.open_timing < fetch_timing_slots and
            &tier.fetch_timings[tier.open_timing] == timing)
        {
            tier.open_timing = fetch_timing_slots;
        } else {
            assert(tier.open_timing == fetch_timing_slots or
                &tier.fetch_timings[tier.open_timing] != timing);
        }
        assert(tier.fetch_exposed_ns <= tier.fetch_span_ns);
    }

    /// Drains the timing ring after a forward, so the report's counters include
    /// every batch the walk issued. Called when the compute stream has already
    /// synchronised (the forward's last host copy), so everything is complete.
    pub fn settleFetchTimings(tier: *ExpertTier) TierError!void {
        assert(tier.fetch_timings.len == fetch_timing_slots);

        try tier.drainTimings();
        for (&tier.fetch_timings) |*timing| {
            if (timing.live) {
                // Not complete yet: count it as unmeasured rather than let it
                // leak into the next forward's counters.
                timing.live = false;
                tier.fetch_timings_dropped += 1;
            } else {
                assert(!timing.live);
            }
        }
        assert(tier.fetch_exposed_ns <= tier.fetch_span_ns);
    }

    /// Zeroes the attribution counters and marks the cumulative totals, so
    /// `printFetchAttribution` reports one forward rather than the process.
    pub fn beginFetchAttribution(tier: *ExpertTier) void {
        assert(tier.lanes.len == lane_count);

        tier.fetch_precopy_ns = 0;
        tier.fetch_copy_ns = 0;
        tier.layers = [_]LayerFetch{.{}} ** layer_fetch_rows;
        tier.lane_moves = @splat(0);
        tier.lane_batches = @splat(0);
        tier.lane_span_ns = @splat(0);
        tier.bounce_wait_ns = 0;
        tier.issue_ns = 0;
        tier.host_slot_wait_ns = 0;
        tier.attribution_moves = 0;
        tier.timed_moves = 0;
        tier.attribution_drop_mark = tier.fetch_timings_dropped;
        tier.fence_refills = 0;
        tier.attribution_mark = tier.assemble_ns;
        tier.attribution_span_mark = tier.fetch_span_ns;
        tier.attribution_batch_mark = tier.fetch_batches_timed;
        tier.window_marks = tier.poolWindow();
    }

    /// The route window's counters since init, read from the swap set.
    pub fn poolWindow(tier: *const ExpertTier) PoolWindow {
        assert(tier.swap.route_of_slab.len == tier.geometry.slab_count);
        assert(tier.swap.window_routes <= window_routes_max);

        return .{
            .routes = tier.swap.window_routes,
            .hits = tier.swap.pool_hits,
            .misses = tier.swap.pool_misses,
            .evictions_in_window = tier.swap.window_evictions_in,
            .evictions_out_of_window = tier.swap.window_evictions_out,
            .fallbacks = tier.swap.window_victim_fallbacks,
            .probes = tier.swap.window_probes,
        };
    }

    /// This forward's route-window counters: the cumulative ones differenced
    /// against the marks `beginFetchAttribution` left.
    pub fn forwardPoolWindow(tier: *const ExpertTier) PoolWindow {
        const now = tier.poolWindow();
        const marks = tier.window_marks;
        assert(now.hits >= marks.hits);
        assert(now.misses >= marks.misses);
        assert(now.evictions_in_window >= marks.evictions_in_window);
        assert(now.evictions_out_of_window >= marks.evictions_out_of_window);
        assert(now.fallbacks >= marks.fallbacks);
        assert(now.probes >= marks.probes);

        return .{
            .routes = now.routes,
            .hits = now.hits - marks.hits,
            .misses = now.misses - marks.misses,
            .evictions_in_window = now.evictions_in_window -
                marks.evictions_in_window,
            .evictions_out_of_window = now.evictions_out_of_window -
                marks.evictions_out_of_window,
            .fallbacks = now.fallbacks - marks.fallbacks,
            .probes = now.probes - marks.probes,
        };
    }

    /// One forward's fetch attribution: the per-move terms the counters are
    /// zeroed for at `beginFetchAttribution`, and the two cumulative totals
    /// differenced against the marks it left. Every field is this forward's,
    /// which is what makes `span / batches` a valid per-batch average.
    pub fn forwardFetchAttribution(tier: *const ExpertTier) FetchAttribution {
        assert(tier.lanes.len == lane_count);
        assert(tier.fetch_span_ns >= tier.attribution_span_mark);
        assert(tier.fetch_batches_timed >= tier.attribution_batch_mark);
        assert(tier.assemble_ns >= tier.attribution_mark);
        assert(tier.fetch_timings_dropped >= tier.attribution_drop_mark);

        return .{
            .moves = tier.attribution_moves,
            .timed_moves = tier.timed_moves,
            .dropped_batches = tier.fetch_timings_dropped -
                tier.attribution_drop_mark,
            .batches = tier.fetch_batches_timed - tier.attribution_batch_mark,
            .span_ns = tier.fetch_span_ns - tier.attribution_span_mark,
            .precopy_ns = tier.fetch_precopy_ns,
            .copy_ns = tier.fetch_copy_ns,
            .bounce_wait_ns = tier.bounce_wait_ns,
            .host_slot_wait_ns = tier.host_slot_wait_ns,
            .assemble_ns = tier.assemble_ns - tier.attribution_mark,
            .issue_ns = tier.issue_ns,
            .fence_refills = tier.fence_refills,
            .lane_moves = tier.lane_moves,
            .lane_span_ns = tier.lane_span_ns,
            .lane_batches = tier.lane_batches,
        };
    }

    /// One line per forward with the fetch span split into the terms the lane
    /// that closed the batch spent it on, and the host's own wall time for the
    /// same moves. `INFERNO_FETCH_AUDIT=1` only: the numbers it prints are the
    /// ones `fetch_span_ns` is the sum of, so a table built from them closes by
    /// construction, and the attribution costs nothing when nobody asked.
    pub fn printFetchAttribution(tier: *const ExpertTier) void {
        assert(tier.lanes.len == lane_count);

        if (std.posix.getenv("INFERNO_FETCH_AUDIT") == null) {
            return;
        } else {
            assert(tier.lanes.len == lane_count);
        }
        const attr = tier.forwardFetchAttribution();
        // `span` is one measured interval per batch and `precopy`/`copy` are
        // its two halves, so the split closes exactly. Print the check rather
        // than assert it: a report that cannot be read is worse than one that
        // names its own arithmetic.
        const closes = attr.closes();
        std.debug.print(
            "fetch: {d} moves ({d} timed, {d} dropped batches) in {d} batches, span {d} us = precopy {d} + copy {d} (closes {s}); host: bounce wait {d} + host slot wait {d} + assemble {d} + issue {d} us, fence fallbacks {d}; lane moves [{d} {d} {d} {d}], lane span us [{d} {d} {d} {d}], lane batches [{d} {d} {d} {d}]\n",
            .{
                attr.moves,
                attr.timed_moves,
                attr.dropped_batches,
                attr.batches,
                attr.span_ns / 1000,
                attr.precopy_ns / 1000,
                attr.copy_ns / 1000,
                if (closes) "yes" else "NO",
                attr.bounce_wait_ns / 1000,
                attr.host_slot_wait_ns / 1000,
                attr.assemble_ns / 1000,
                attr.issue_ns / 1000,
                attr.fence_refills,
                attr.lane_moves[0],
                attr.lane_moves[1],
                attr.lane_moves[2],
                attr.lane_moves[3],
                attr.lane_span_ns[0] / 1000,
                attr.lane_span_ns[1] / 1000,
                attr.lane_span_ns[2] / 1000,
                attr.lane_span_ns[3] / 1000,
                attr.lane_batches[0],
                attr.lane_batches[1],
                attr.lane_batches[2],
                attr.lane_batches[3],
            },
        );
        const window = tier.forwardPoolWindow();
        std.debug.print(
            "pool window: k={d}, {d} hits of {d} selections ({d:.1} %), evictions {d} out of window + {d} in window ({d} whole-pool fallbacks), {d} chain probes\n",
            .{
                window.routes,
                window.hits,
                window.hits + window.misses,
                window.hitRate() * 100.0,
                window.evictions_out_of_window,
                window.evictions_in_window,
                window.fallbacks,
                window.probes,
            },
        );
        // The pinned cache's own line: cumulative since init, not per forward,
        // because the cache is the one structure in the tier that outlives a
        // forward - that is the whole point of it - and a per-forward view of a
        // cumulative store would read as a 100 % hit rate on every forward.
        if (tier.cache) |cache| {
            std.debug.print(
                "pinned cache: {d} slots x {d} B = {d} B, {d} hits of {d} accesses ({d:.1} %), " ++
                    "{d} fills ({d} evictions) taking {d} us of host assembly\n",
                .{
                    cache.slot_count,
                    cache.geometry.slab_stride_bytes,
                    cache.bytes(),
                    cache.hits,
                    cache.hits + cache.misses,
                    cache.hitRate() * 100.0,
                    cache.misses,
                    cache.evictions,
                    cache.fill_ns / 1000,
                },
            );
        } else {
            assert(tier.cache == null);
        }
        tier.printLayerTimeline();
    }

    /// Prints this forward's per-layer fetch timeline: the layers whose fetch
    /// the device could least hide, largest exposure first, then the split of
    /// the exposed term into host and transport.
    ///
    /// Both closures are arithmetic on measured intervals, not estimates:
    /// `span = precopy + copy` per batch and `exposed = host + copy` per batch
    /// (see `LayerFetch`), so the totals below add up by construction. It costs
    /// nothing unless `INFERNO_FETCH_AUDIT` asked for it, and it prints nothing
    /// for a forward whose every batch went to `no_layer`.
    pub fn printLayerTimeline(tier: *const ExpertTier) void {
        assert(tier.layers.len == layer_fetch_rows);
        assert(layer_fetch_rows > 0);

        var total = LayerFetch{};
        var rows: u32 = 0;
        var min_first: u64 = std.math.maxInt(u64);
        var max_first: u64 = 0;
        for (tier.layers) |row| {
            if (row.requests == 0) continue;
            rows += 1;
            total.requests += row.requests;
            total.moves += row.moves;
            total.first_copy_ns += row.first_copy_ns;
            total.assemble_ns += row.assemble_ns;
            total.issue_ns += row.issue_ns;
            total.span_ns += row.span_ns;
            total.precopy_ns += row.precopy_ns;
            total.copy_ns += row.copy_ns;
            total.exposed_ns += row.exposed_ns;
            total.host_exposed_ns += row.host_exposed_ns;
            total.copy_exposed_ns += row.copy_exposed_ns;
            min_first = @min(min_first, row.first_copy_ns);
            max_first = @max(max_first, row.first_copy_ns);
        }
        if (rows == 0) return;
        std.debug.print(
            "layer fetch timeline: {d} layers, {d} moves, exposed first:\n",
            .{ rows, total.moves },
        );
        // Selection over the layers printed, one pass per row: the table is
        // read by a person deciding where the exposure is, so it is ordered by
        // the quantity the decision is about and not by layer index. `shown` is
        // one bit per layer because the model's count fits a word.
        assert(layer_fetch_rows <= 64);
        const layers: u32 = @intCast(layer_fetch_rows);
        var shown: u64 = 0;
        var printed: u64 = 0;
        while (printed < layers_timeline_printed) : (printed += 1) {
            var best: u32 = layers;
            var best_ns: u64 = 0;
            var layer: u32 = 0;
            while (layer < layers) : (layer += 1) {
                if (shown & (@as(u64, 1) << @intCast(layer)) != 0) continue;
                const row = tier.layers[layer];
                if (row.requests == 0 or row.exposed_ns == 0) continue;
                if (best != layers and row.exposed_ns <= best_ns) continue;
                best = layer;
                best_ns = row.exposed_ns;
            }
            if (best == layers) break;
            shown |= @as(u64, 1) << @intCast(best);
            printLayerFetchRow(best, tier.layers[best]);
        }
        std.debug.print(
            "layer fetch total: span {d} us = precopy {d} + copy {d}; exposed {d} = " ++
                "host {d} (no copy queued) + copy {d} (on the wire); assembly {d} us, " ++
                "issue {d} us; first copy {d} us after the ids [min {d}, max {d}]\n",
            .{
                total.span_ns / 1000,
                total.precopy_ns / 1000,
                total.copy_ns / 1000,
                total.exposed_ns / 1000,
                total.host_exposed_ns / 1000,
                total.copy_exposed_ns / 1000,
                total.assemble_ns / 1000,
                total.issue_ns / 1000,
                total.first_copy_ns / rows / 1000,
                min_first / 1000,
                max_first / 1000,
            },
        );
        assert(total.exposed_ns ==
            total.host_exposed_ns + total.copy_exposed_ns);
        assert(total.span_ns == total.precopy_ns + total.copy_ns);
    }
};

/// One forward's fetch numbers, all of them that forward's: the counters
/// `beginFetchAttribution` zeroes plus the cumulative totals it marks.
/// `span_ns` is the sum over batches of `[the bounding lane's first copy, its
/// last copy]`, and `precopy_ns`/`copy_ns` are that same interval's two halves
/// (see `drainTiming`), so `closes()` holds for every forward that timed a
/// batch and holds trivially for one that timed none.
pub const FetchAttribution = struct {
    moves: u64,
    timed_moves: u64,
    dropped_batches: u64,
    batches: u64,
    span_ns: u64,
    precopy_ns: u64,
    copy_ns: u64,
    bounce_wait_ns: u64,
    host_slot_wait_ns: u64,
    assemble_ns: u64,
    issue_ns: u64,
    fence_refills: u64,
    lane_moves: [lane_count]u64,
    lane_span_ns: [lane_count]u64,
    lane_batches: [lane_count]u64,

    /// `span = precopy + copy` per batch, therefore per forward.
    pub fn closes(self: FetchAttribution) bool {
        return self.precopy_ns + self.copy_ns == self.span_ns;
    }

    /// The span per batch, in nanoseconds: zero when no batch was timed.
    pub fn spanPerBatch(self: FetchAttribution) u64 {
        if (self.batches == 0) {
            assert(self.span_ns == 0);
            return 0;
        } else {
            assert(self.batches > 0);
        }
        return self.span_ns / self.batches;
    }
};

/// The four ranks, the placement they were sized from and the peer links the
/// driver could not establish.
pub const Ranks = struct {
    ranks: [rank_count]Rank,
    plan: placement.Placement,
    peer_fallbacks: u32,
    options: Options,

    /// Brings every rank up, connects the peers and sizes the placement from
    /// the free VRAM the driver reports for each of them.
    pub fn bringUp(options: Options) !Ranks {
        assert(options.context_tokens > 0);
        assert(rank_count > 0);

        var devices: [cuda_driver.device_count_max]cuda_driver.Device =
            undefined;
        const device_count = try cuda_driver.query_devices(devices[0..]);
        if (device_count < rank_count) {
            std.log.err(
                "the engine needs {d} GPUs and the driver reports {d}",
                .{ rank_count, device_count },
            );
            return error.not_enough_devices;
        } else {
            assert(device_count >= rank_count);
        }

        var ranks: Ranks = undefined;
        ranks.options = options;
        for (&ranks.ranks, 0..) |*rank, index| {
            rank.* = try Rank.init(devices[0..device_count], @intCast(index));
        }
        ranks.peer_fallbacks = enablePeerAccess(ranks.ranks[0..]);
        ranks.plan = try placement.plan(queriesFor(ranks.ranks[0..], options));
        assert(ranks.plan.ranks.len == rank_count);
        return ranks;
    }

    pub fn deinit(ranks: *Ranks) void {
        assert(ranks.ranks.len == rank_count);
        assert(ranks.plan.ranks.len == rank_count);

        for (&ranks.ranks) |*rank| {
            rank.deinit();
        }
    }

    /// Prints the placement report and refuses to start if a rank would exceed
    /// its measured VRAM, or if cold experts have no tier to live in.
    pub fn announcePlacement(ranks: *const Ranks, writer: anytype) !void {
        assert(ranks.ranks.len == rank_count);
        assert(ranks.options.context_tokens > 0);

        var names: [rank_count][]const u8 = .{ "", "", "", "" };
        for (&ranks.ranks, 0..) |*rank, index| {
            names[index] = rank.device.name_slice();
        }
        try writer.print(
            "peer access: {d} links to host staging\n",
            .{ranks.peer_fallbacks},
        );
        try placement.render(&ranks.plan, .{
            .device_names = names,
            .dram_tier_enabled = ranks.options.dram_tier_enabled,
        }, writer);
        ranks.verify() catch |err| {
            try writer.print("refusing to start: {s}\n", .{@errorName(err)});
            return err;
        };
        assert(ranks.plan.ranks.len == rank_count);
    }

    /// The refusal gate: every rank under its measured VRAM, and a tier where
    /// there are cold experts.
    pub fn verify(ranks: *const Ranks) placement.PlacementError!void {
        assert(ranks.ranks.len == rank_count);
        assert(ranks.plan.weights_bytes_per_rank > 0);

        try placement.verify(&ranks.plan, ranks.options.dram_tier_enabled);
        assert(ranks.peer_fallbacks <= rank_count * (rank_count - 1));
    }
};

/// One placement query per rank, each with that rank's measured free VRAM.
fn queriesFor(
    ranks: []const Rank,
    options: Options,
) [rank_count]placement.RankQuery {
    assert(ranks.len == rank_count);
    assert(options.context_tokens > 0);

    var queries: [rank_count]placement.RankQuery = undefined;
    for (ranks, 0..) |*rank, index| {
        queries[index] = .{
            .vram_bytes = rank.free_bytes,
            .context_tokens = options.context_tokens,
            .hot_slab_count = options.hot_slab_count,
        };
    }
    assert(queries.len == rank_count);
    return queries;
}

// --- the four-rank forward ---------------------------------------------------

const empty_buffer = cuda_context.DeviceBuffer{ .pointer = 0, .bytes = 0 };

/// A device allocation rounded to the driver's granularity: every slice buffer
/// here is smaller than a page at fixture shapes.
fn allocateDevice(bytes: u64) !cuda_context.DeviceBuffer {
    assert(bytes > 0);
    assert(placement.page_bytes > 0);

    return cuda_context.DeviceBuffer.allocate(
        std.mem.alignForward(u64, bytes, placement.page_bytes),
    );
}

/// A device sub-range as its own buffer, with the bounds checked.
fn view(
    buffer: *const cuda_context.DeviceBuffer,
    offset: u64,
    bytes: u64,
) cuda_context.DeviceBuffer {
    assert(bytes > 0);
    assert(buffer.pointer != 0);
    assert(offset + bytes <= buffer.bytes);

    return .{ .pointer = buffer.pointer + offset, .bytes = bytes };
}

/// One expert's bytes in the tier: `gate_up` then `down`, each f32 in the
/// loader's own layout, so a slab is a byte range and not a re-interpretation.
pub const ExpertGeometry = struct {
    gate_up_bytes: u64,
    down_bytes: u64,
    slab_bytes: u64,
    slab_stride_bytes: u64,

    pub fn derive(config: fixtures.RefConfig) ExpertGeometry {
        assert(config.hidden_size > 0);
        assert(config.moe_intermediate_size > 0);

        const hidden: u64 = config.hidden_size;
        const intermediate: u64 = config.moe_intermediate_size;
        const gate_up_bytes = 2 * intermediate * hidden * 4;
        const down_bytes = hidden * intermediate * 4;
        const expert_bytes = gate_up_bytes + down_bytes;
        return .{
            .gate_up_bytes = gate_up_bytes,
            .down_bytes = down_bytes,
            .slab_bytes = expert_bytes,
            .slab_stride_bytes = std.mem.alignForward(
                u64,
                expert_bytes,
                placement.page_bytes,
            ),
        };
    }
};

/// `mem/placement.zig`'s sharding policy instantiated on the fixture's counts.
///
/// The production table is the same policy at 48 layers and 512 experts; this
/// file never re-decides which component is replicated, tensor parallel or
/// expert parallel, only how many rows and experts the fixture's shapes give
/// each rank. Tensors are split over their output rows and experts into
/// consecutive shards, exactly as the production table does.
pub const Shard = struct {
    experts_per_rank: u32,
    dense_rows: u32,
    shared_rows: u32,
    head_rows: u32,
    layer_count: u32,

    /// Returns an error rather than a ragged split: a fixture whose counts do
    /// not divide over the ranks cannot run this policy, and a remainder would
    /// silently leave part of the model on no rank.
    pub fn derive(config: fixtures.RefConfig, ranks: u32) !Shard {
        assert(config.num_hidden_layers > 0);
        assert(ranks > 1);

        if (config.num_experts % ranks != 0 or
            config.hidden_size % ranks != 0 or
            config.shared_expert_intermediate_size % ranks != 0 or
            config.vocab_size % ranks != 0)
        {
            return error.shard_not_divisible;
        }
        const experts_per_rank = config.num_experts / ranks;
        if (experts_per_rank == 0) {
            return error.shard_not_divisible;
        }
        return .{
            .experts_per_rank = experts_per_rank,
            .dense_rows = config.hidden_size / ranks,
            .shared_rows = config.shared_expert_intermediate_size / ranks,
            .head_rows = config.vocab_size / ranks,
            .layer_count = config.num_hidden_layers,
        };
    }

    /// Expert slabs one rank owns: its shard in every layer.
    pub fn expertSlabs(self: Shard) u32 {
        assert(self.layer_count > 0);
        assert(self.experts_per_rank > 0);
        return self.layer_count * self.experts_per_rank;
    }

    /// First expert id of `rank`'s consecutive shard.
    pub fn expertFirst(self: Shard, rank: u32) u32 {
        assert(rank < rank_count);
        assert(self.experts_per_rank > 0);

        const first = rank * self.experts_per_rank;
        assert(first + self.experts_per_rank <= placement.experts_total);
        return first;
    }

    /// Whether `expert` is in `rank`'s shard.
    pub fn ownsExpert(self: Shard, rank: u32, expert: u32) bool {
        assert(rank < rank_count);
        assert(expert < placement.experts_total);

        const first = self.expertFirst(rank);
        return expert >= first and expert < first + self.experts_per_rank;
    }

    /// First output row of `rank`'s dense slice.
    pub fn denseFirst(self: Shard, rank: u32) u32 {
        assert(rank < rank_count);
        assert(self.dense_rows > 0);
        return rank * self.dense_rows;
    }

    /// First shared-expert intermediate column of `rank`'s slice.
    pub fn sharedFirst(self: Shard, rank: u32) u32 {
        assert(rank < rank_count);
        assert(self.shared_rows > 0);
        return rank * self.shared_rows;
    }

    /// First vocabulary row of `rank`'s `lm_head` slice.
    pub fn headFirst(self: Shard, rank: u32) u32 {
        assert(rank < rank_count);
        assert(self.head_rows > 0);
        return rank * self.head_rows;
    }
};

/// How the tier splits this fixture's slabs between device and host.
///
/// The production split is `placement.place`'s answer from measured VRAM. The
/// fixture's slabs are 48 KiB, so both tiers are exercised explicitly instead
/// of letting the measured card hold all four of them and never fetch.
pub const TierSplit = struct {
    device_slabs: u32,
    host_slabs: u32,
};

/// One rank's exchange scratch: what the graph writes its slice into, and the
/// weight shard the shared expert's two projections read.
const Slices = struct {
    dense: cuda_context.DeviceBuffer = empty_buffer,
    shared_gate_up: cuda_context.DeviceBuffer = empty_buffer,
    shared_act: cuda_context.DeviceBuffer = empty_buffer,
    head: cuda_context.DeviceBuffer = empty_buffer,
    shared_weight: [fixtures.layers_max]load.Matrix = undefined,
    shared_weight_count: u32 = 0,

    fn free(self: *Slices) void {
        assert(self.shared_weight_count <= fixtures.layers_max);
        assert(@sizeOf(load.Matrix) > 0);

        for (self.shared_weight[0..self.shared_weight_count]) |matrix| {
            if (matrix.data.pointer != 0) {
                matrix.data.free();
            } else {
                assert(matrix.data.pointer == 0);
            }
        }
        if (self.head.pointer != 0) {
            self.head.free();
        }
        if (self.shared_act.pointer != 0) {
            self.shared_act.free();
        }
        if (self.shared_gate_up.pointer != 0) {
            self.shared_gate_up.free();
        }
        if (self.dense.pointer != 0) {
            self.dense.free();
        }
        self.* = Slices{};
    }
};

/// One rank thread's hook state: which forward it serves and which rank it is.
const Hook = struct {
    forward: *Forward,
    rank: u32,
};

/// A host barrier for the four rank threads.
///
/// Every gather must run after **all** ranks have queued their slice, because
/// a peer copy reads the other ranks' device memory. The wait carries a
/// timeout: a rank that failed early would otherwise deadlock the gate instead
/// of failing it, and a barrier timeout is fatal to the run either way (the
/// arrived count is not restored, so no later boundary can pass).
const Barrier = struct {
    mutex: std.Thread.Mutex = .{},
    condition: std.Thread.Condition = .{},
    parties: u32,
    arrived: u32 = 0,
    generation: u32 = 0,
    timeout_ns: u64 = 30 * std.time.ns_per_s,

    fn init(parties: u32) Barrier {
        assert(parties > 0);
        assert(parties <= placement.rank_count);
        return .{ .parties = parties };
    }

    fn wait(self: *Barrier) !void {
        assert(self.parties > 0);
        assert(self.arrived < self.parties);

        self.mutex.lock();
        defer self.mutex.unlock();
        const generation = self.generation;
        self.arrived += 1;
        if (self.arrived == self.parties) {
            self.arrived = 0;
            self.generation +%= 1;
            self.condition.broadcast();
        } else {
            while (self.generation == generation) {
                self.condition.timedWait(&self.mutex, self.timeout_ns) catch |err| switch (err) {
                    error.Timeout => return error.barrier_timeout,
                };
            }
        }
        assert(self.arrived < self.parties);
    }
};

/// One rank's thread body: its ids and whatever it failed with.
const RankRun = struct {
    forward: *Forward,
    rank: u32,
    prompt: []const i64,
    count: u32,
    out: []i64,
    failure: ?anyerror = null,
};

/// The four-rank graph: one `exec.Model` per card, the exchange slices the
/// tensor split needs, one host-DRAM tier per rank, and the hooks that turn a
/// peer copy into a gathered activation.
///
/// Threads: one per rank, each with its own primary context current. No two
/// threads touch the same rank's fields: `models[rank]`, `slices[rank]`,
/// `tiers[rank]` and `moves[rank]` are single-writer by construction.
pub const Forward = struct {
    allocator: std.mem.Allocator,
    options: Options,
    config: fixtures.RefConfig,
    shard: Shard,
    geometry: ExpertGeometry,
    tier_split: TierSplit,
    ranks: Ranks = undefined,
    ranks_ready: bool = false,
    models: [rank_count]exec.Model = undefined,
    model_count: u32 = 0,
    slices: [rank_count]Slices = undefined,
    slice_count: u32 = 0,
    tiers: [rank_count]ExpertTier = undefined,
    tier_count: u32 = 0,
    hooks: [rank_count]Hook = undefined,
    moves: [rank_count][placement.experts_per_rank]Move = undefined,
    slab_scratch: [rank_count][placement.experts_per_rank]SlabAddress = undefined,
    barrier: Barrier,
    /// Test only: skip the peers' slices, to prove the exchange is load-bearing.
    sabotage: bool = false,
    placement_report: [32 * 1024]u8 = undefined,
    placement_report_len: usize = 0,

    /// Brings the four ranks up, prints the placement, builds one model per
    /// rank and stages each rank's expert shard into its tier.
    pub fn init(
        allocator: std.mem.Allocator,
        options: Options,
        split: TierSplit,
    ) !*Forward {
        assert(options.context_tokens > 0);
        assert(rank_count == placement.rank_count);

        const config = try fixtures.load_config(allocator);
        const shard = try Shard.derive(config, rank_count);
        if (shard.experts_per_rank > placement.experts_per_rank) {
            return error.shard_too_large;
        }
        if (split.device_slabs == 0 or split.host_slabs == 0) {
            return error.tier_split_mismatch;
        }
        if (split.device_slabs + split.host_slabs != shard.expertSlabs()) {
            return error.tier_split_mismatch;
        }

        const self = try allocator.create(Forward);
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .options = options,
            .config = config,
            .shard = shard,
            .geometry = ExpertGeometry.derive(config),
            .tier_split = split,
            .barrier = Barrier.init(rank_count),
        };
        self.ranks = try Ranks.bringUp(options);
        self.ranks_ready = true;
        errdefer self.release();

        try self.announce();
        for (0..rank_count) |index| {
            const rank: u32 = @intCast(index);
            // The storage is the rank's slot in this heap-allocated forward,
            // so the model's interior pointers are established at their final
            // address (I-032).
            try self.models[rank].initOnDevice(allocator, rank);
            self.model_count += 1;
        }
        for (0..rank_count) |index| {
            const rank: u32 = @intCast(index);
            try self.ranks.ranks[rank].context.set_current();
            try self.allocateSlices(rank);
            self.slice_count += 1;
        }
        for (0..rank_count) |index| {
            const rank: u32 = @intCast(index);
            try self.buildTier(rank);
            self.tier_count += 1;
        }
        for (0..rank_count) |index| {
            const rank: u32 = @intCast(index);
            self.buildCluster(rank);
        }
        assert(self.model_count == rank_count);
        assert(self.tier_count == rank_count);
        assert(self.slice_count == rank_count);
        return self;
    }

    pub fn deinit(self: *Forward) void {
        assert(self.allocator.vtable != undefined);
        assert(self.model_count <= rank_count);
        self.release();
        self.allocator.destroy(self);
    }

    /// The placement report `announce` rendered.
    pub fn placementReport(self: *const Forward) []const u8 {
        assert(self.placement_report_len > 0);
        assert(self.placement_report_len <= self.placement_report.len);
        return self.placement_report[0..self.placement_report_len];
    }

    /// Prints and verifies the placement, keeping the text for the gate.
    fn announce(self: *Forward) !void {
        assert(self.ranks_ready);
        assert(self.placement_report.len > 0);

        var stream = std.io.fixedBufferStream(self.placement_report[0..]);
        try self.ranks.announcePlacement(stream.writer());
        self.placement_report_len = stream.getWritten().len;
        assert(self.placement_report_len > 0);
    }

    /// Allocates one rank's exchange slices and copies its shared-expert
    /// weight shard out of the loaded checkpoint.
    fn allocateSlices(self: *Forward, rank: u32) !void {
        assert(rank < rank_count);
        assert(self.slice_count == rank);

        const tokens: u64 = exec.tokens_max;
        const hidden = self.config.hidden_size;
        const shared = self.config.shared_expert_intermediate_size;
        const rows = self.shard.shared_rows;
        const first = self.shard.sharedFirst(rank);

        var slices = Slices{};
        errdefer slices.free();
        slices.dense = try allocateDevice(tokens * self.shard.dense_rows * 4);
        slices.shared_gate_up = try allocateDevice(tokens * 2 * rows * 4);
        slices.shared_act = try allocateDevice(tokens * rows * 4);
        slices.head = try allocateDevice(tokens * self.shard.head_rows * 4);

        const model = &self.models[rank];
        const row_bytes: u64 = @as(u64, rows) * hidden * 4;
        for (0..self.shard.layer_count) |layer_index| {
            const layer: u32 = @intCast(layer_index);
            const source = model.weights.fixture.layers[layer].moe.shared_gate_up;
            const data = try allocateDevice(2 * row_bytes);
            slices.shared_weight[layer_index] = .{
                .data = data,
                .rows = 2 * rows,
                .cols = hidden,
            };
            slices.shared_weight_count += 1;
            // The gate rows then the up rows of the same intermediate
            // columns: the layout `moe_silu_mul` reads as one `[rows][2n]`.
            const gate_source = view(
                &source.data,
                @as(u64, first) * hidden * 4,
                row_bytes,
            );
            const up_source = view(
                &source.data,
                @as(u64, shared + first) * hidden * 4,
                row_bytes,
            );
            const gate_target = view(&data, 0, row_bytes);
            const up_target = view(&data, row_bytes, row_bytes);
            try model.ple.stream.copy_d_to_d(&gate_target, &gate_source, row_bytes);
            try model.ple.stream.copy_d_to_d(&up_target, &up_source, row_bytes);
            try model.ple.stream.synchronize();
        }
        self.slices[rank] = slices;
    }

    /// Builds one rank's expert tier and stages its shard into it: the first
    /// `device_slabs` slabs on the card, the rest pinned in host memory.
    fn buildTier(self: *Forward, rank: u32) !void {
        assert(rank < rank_count);
        assert(self.tier_count == rank);

        const context = &self.ranks.ranks[rank].context;
        try context.set_current();
        const geometry = SlabGeometry{
            .slab_count = self.shard.expertSlabs(),
            .slab_bytes = self.geometry.slab_bytes,
            .slab_stride_bytes = self.geometry.slab_stride_bytes,
            .experts_per_rank = self.shard.experts_per_rank,
        };
        var tier = try ExpertTier.initOn(
            self.allocator,
            geometry,
            self.tier_split.device_slabs,
            self.tier_split.host_slabs,
            &self.ranks.ranks[rank].prefetch,
        );
        errdefer tier.deinit(self.allocator);

        const slab = try self.allocator.alloc(u8, self.geometry.slab_bytes);
        defer self.allocator.free(slab);
        const model = &self.models[rank];
        var device_slot: u32 = 0;
        var host_slot: u32 = 0;
        for (0..self.shard.layer_count) |layer_index| {
            const layer: u32 = @intCast(layer_index);
            const weights = &model.weights.fixture.layers[layer].moe;
            var local: u32 = 0;
            while (local < self.shard.experts_per_rank) : (local += 1) {
                const expert = self.shard.expertFirst(rank) + local;
                assert(expert < self.config.num_experts);
                try model.state.downloadRaw(
                    &weights.expert_gate_up[expert].data,
                    slab[0..self.geometry.gate_up_bytes],
                );
                try model.state.downloadRaw(
                    &weights.expert_down[expert].data,
                    slab[self.geometry.gate_up_bytes..self.geometry.slab_bytes],
                );
                const address = SlabAddress.layerMajor(
                    layer,
                    local,
                    self.shard.experts_per_rank,
                );
                if (device_slot < self.tier_split.device_slabs) {
                    try tier.uploadHotSlab(address, device_slot, slab);
                    device_slot += 1;
                } else {
                    try tier.stageColdSlab(address, host_slot, slab);
                    host_slot += 1;
                }
            }
        }
        try tier.swap.verify();
        assert(device_slot == self.tier_split.device_slabs);
        assert(host_slot == self.tier_split.host_slabs);
        self.tiers[rank] = tier;
    }

    /// Points one rank's model at its slices and hooks.
    fn buildCluster(self: *Forward, rank: u32) void {
        assert(rank < rank_count);
        assert(self.tier_count == rank_count);
        assert(self.config.num_experts_per_tok > 0);

        const shard = self.shard;
        self.hooks[rank] = .{ .forward = self, .rank = rank };
        const slices = &self.slices[rank];
        self.models[rank].cluster = .{
            .user = @ptrCast(&self.hooks[rank]),
            .dense_first = shard.denseFirst(rank),
            .dense_rows = shard.dense_rows,
            .shared_first = shard.sharedFirst(rank),
            .shared_rows = shard.shared_rows,
            .shared_gate_up = slices.shared_weight[0..self.shard.layer_count],
            .head_first = shard.headFirst(rank),
            .head_rows = shard.head_rows,
            .expert_first = shard.expertFirst(rank),
            .expert_count = shard.experts_per_rank,
            .dense_slice = slices.dense,
            .shared_gate_up_slice = slices.shared_gate_up,
            .shared_act_slice = slices.shared_act,
            .head_slice = slices.head,
            .gather_dense = gatherDense,
            .gather_shared = gatherShared,
            .gather_head = gatherHead,
            .prepare_experts = prepareExperts,
            .expert_weights = expertWeights,
            .gather_experts = gatherExperts,
        };

        // `Forward` is the other struct in this tree that stores an interior
        // pointer: every cluster's `user` names this forward's own hook slot.
        // It is heap-allocated and returned by pointer, so the address cannot
        // move; the assertion makes a future by-value return fail on the first
        // run instead of resolving through a dead frame.
        assert(inRange(self, &self.hooks[rank]));
        assert(inRange(self, self.models[rank].cluster.?.user));
    }

    /// Runs `count` greedy steps on every rank, concurrently, and returns each
    /// rank's ids. Every rank runs the same graph and must produce the same
    /// ids; the hooks are what make that a cross-device result rather than four
    /// copies of one.
    pub fn greedy(
        self: *Forward,
        prompt: []const i64,
        count: u32,
        out: [rank_count][]i64,
    ) !void {
        assert(prompt.len > 0);
        assert(count > 0);
        for (out) |row| {
            assert(row.len >= count);
        }

        var runs: [rank_count]RankRun = undefined;
        var threads: [rank_count]std.Thread = undefined;
        for (&runs, 0..) |*run, index| {
            run.* = .{
                .forward = self,
                .rank = @intCast(index),
                .prompt = prompt,
                .count = count,
                .out = out[index],
            };
        }
        var started: u32 = 0;
        while (started < rank_count) : (started += 1) {
            threads[started] = std.Thread.spawn(
                .{},
                runRank,
                .{&runs[started]},
            ) catch |err| {
                var joined: u32 = 0;
                while (joined < started) : (joined += 1) {
                    threads[joined].join();
                }
                return err;
            };
        }
        for (threads) |thread| {
            thread.join();
        }
        for (runs) |run| {
            if (run.failure) |err| {
                return err;
            } else {
                assert(run.failure == null);
            }
        }
        assert(started == rank_count);
    }

    /// One rank's thread body.
    fn runOne(self: *Forward, run: *RankRun) !void {
        assert(run.rank < rank_count);
        assert(run.out.len >= run.count);

        try self.ranks.ranks[run.rank].context.set_current();
        try generate.greedy(
            &self.models[run.rank],
            run.prompt,
            run.count,
            run.out,
            .cached,
        );
    }

    /// Releases every rank in reverse construction order.
    fn release(self: *Forward) void {
        assert(self.allocator.vtable != undefined);
        assert(self.tier_count <= rank_count);

        if (self.ranks_ready) {
            var index: u32 = 0;
            while (index < rank_count) : (index += 1) {
                const rank = index;
                self.ranks.ranks[rank].context.set_current() catch |err| {
                    std.log.err(
                        "rank {d}: cannot make its context current to tear down: {s}",
                        .{ rank, @errorName(err) },
                    );
                    continue;
                };
                if (rank < self.model_count) {
                    self.models[rank].deinit();
                } else {
                    assert(rank >= self.model_count);
                }
                if (rank < self.slice_count) {
                    self.slices[rank].free();
                } else {
                    assert(rank >= self.slice_count);
                }
                if (rank < self.tier_count) {
                    self.tiers[rank].deinit(self.allocator);
                } else {
                    assert(rank >= self.tier_count);
                }
            }
            self.ranks.deinit();
        } else {
            assert(!self.ranks_ready);
        }
        self.placement_report_len = 0;
    }
};

// --- hook implementations ----------------------------------------------------

/// Whether `pointer` addresses storage inside this heap-allocated forward.
fn inRange(self: *const Forward, pointer: anytype) bool {
    assert(@intFromPtr(self) != 0);
    assert(@sizeOf(Forward) > 0);

    const start = @intFromPtr(self);
    const address = @intFromPtr(pointer);
    return address >= start and address < start + @sizeOf(Forward);
}

fn castHook(user: *anyopaque) *Hook {
    assert(@intFromPtr(user) != 0);
    assert(@alignOf(Hook) > 1);
    return @ptrCast(@alignCast(user));
}

fn runRank(run: *RankRun) void {
    assert(run.forward.model_count == rank_count);
    assert(run.rank < rank_count);
    run.forward.runOne(run) catch |err| {
        run.failure = err;
    };
}

/// Whether this rank's own slice is complete, then every rank's is.
fn reachBoundary(f: *Forward, rank: u32) !void {
    assert(rank < rank_count);
    assert(f.model_count == rank_count);

    try f.models[rank].ple.stream.synchronize();
    try f.barrier.wait();
}

/// Copies every rank's disjoint row slice into `target`'s column band.
///
/// A peer copy runs on this rank's `comms` stream and reads the peer's buffer
/// directly, so the peer must have finished writing it (the barrier above) and
/// this rank must have peer access to it (checked here, not assumed).
fn gatherSlices(
    f: *Forward,
    rank: u32,
    target: *const cuda_context.DeviceBuffer,
    sources: []const cuda_context.DeviceBuffer,
    tokens: u32,
    columns: u32,
    slice_columns: u32,
) !void {
    assert(rank < rank_count);
    assert(sources.len == rank_count);
    assert(tokens > 0);
    assert(slice_columns * rank_count == columns);

    const column_bytes: u64 = @as(u64, slice_columns) * 4;
    const row_bytes: u64 = @as(u64, columns) * 4;
    const context = &f.ranks.ranks[rank].context;
    const stream = &f.ranks.ranks[rank].comms;
    for (0..rank_count) |peer_index| {
        const peer: u32 = @intCast(peer_index);
        if (f.sabotage and peer != rank) {
            continue;
        } else if (peer != rank) {
            assert(f.ranks.ranks[rank].reachable[peer]);
        } else {
            assert(peer == rank);
        }
        if (sources[peer].bytes < @as(u64, tokens) * column_bytes) {
            return error.slice_too_small;
        } else {
            assert(sources[peer].bytes >= @as(u64, tokens) * column_bytes);
        }
        for (0..tokens) |token_index| {
            const token: u64 = @intCast(token_index);
            const source = view(
                &sources[peer],
                token * column_bytes,
                column_bytes,
            );
            const destination = view(
                target,
                token * row_bytes + @as(u64, peer) * column_bytes,
                column_bytes,
            );
            if (peer == rank) {
                try stream.copy_d_to_d(&destination, &source, column_bytes);
            } else {
                try stream.copy_peer(
                    &destination,
                    context,
                    &source,
                    &f.ranks.ranks[peer].context,
                    column_bytes,
                );
            }
        }
    }
    try stream.synchronize();
}

fn gatherDense(
    user: *anyopaque,
    target: *const cuda_context.DeviceBuffer,
    tokens: u32,
    columns: u32,
) anyerror!void {
    const hook = castHook(user);
    const f = hook.forward;
    assert(tokens > 0);
    assert(columns > 0);
    try reachBoundary(f, hook.rank);
    var sources: [rank_count]cuda_context.DeviceBuffer = undefined;
    for (&sources, 0..) |*source, index| {
        source.* = f.slices[index].dense;
    }
    try gatherSlices(
        f,
        hook.rank,
        target,
        sources[0..],
        tokens,
        columns,
        f.shard.dense_rows,
    );
}

fn gatherShared(
    user: *anyopaque,
    target: *const cuda_context.DeviceBuffer,
    tokens: u32,
    columns: u32,
) anyerror!void {
    const hook = castHook(user);
    const f = hook.forward;
    assert(tokens > 0);
    assert(columns > 0);
    try reachBoundary(f, hook.rank);
    var sources: [rank_count]cuda_context.DeviceBuffer = undefined;
    for (&sources, 0..) |*source, index| {
        source.* = f.slices[index].shared_act;
    }
    try gatherSlices(
        f,
        hook.rank,
        target,
        sources[0..],
        tokens,
        columns,
        f.shard.shared_rows,
    );
}

fn gatherHead(
    user: *anyopaque,
    target: *const cuda_context.DeviceBuffer,
    tokens: u32,
    columns: u32,
) anyerror!void {
    const hook = castHook(user);
    const f = hook.forward;
    assert(tokens > 0);
    assert(columns > 0);
    try reachBoundary(f, hook.rank);
    var sources: [rank_count]cuda_context.DeviceBuffer = undefined;
    for (&sources, 0..) |*source, index| {
        source.* = f.slices[index].head;
    }
    try gatherSlices(
        f,
        hook.rank,
        target,
        sources[0..],
        tokens,
        columns,
        f.shard.head_rows,
    );
}

/// Gathers every rank's expert range of `moe_expert_out` into `target`. The
/// ranges are consecutive, so one copy per peer carries a whole shard.
fn gatherExperts(
    user: *anyopaque,
    target: *const cuda_context.DeviceBuffer,
    tokens: u32,
    hidden: u32,
) anyerror!void {
    const hook = castHook(user);
    const f = hook.forward;
    const rank = hook.rank;
    assert(tokens > 0);
    assert(hidden > 0);

    try reachBoundary(f, rank);
    const per_rank = f.shard.experts_per_rank;
    const slot_bytes: u64 = @as(u64, per_rank) * tokens * hidden * 4;
    const context = &f.ranks.ranks[rank].context;
    const stream = &f.ranks.ranks[rank].comms;
    for (0..rank_count) |peer_index| {
        const peer: u32 = @intCast(peer_index);
        if (f.sabotage and peer != rank) {
            continue;
        } else if (peer != rank) {
            assert(f.ranks.ranks[rank].reachable[peer]);
        } else {
            assert(peer == rank);
        }
        const offset: u64 = @as(u64, peer) * per_rank * tokens * hidden * 4;
        const source = view(
            &f.models[peer].state.moe_expert_out.raw,
            offset,
            slot_bytes,
        );
        const destination = view(target, offset, slot_bytes);
        if (peer == rank) {
            try stream.copy_d_to_d(&destination, &source, slot_bytes);
        } else {
            try stream.copy_peer(
                &destination,
                context,
                &source,
                &f.ranks.ranks[peer].context,
                slot_bytes,
            );
        }
    }
    try stream.synchronize();
}

/// Fetches the selected experts of this rank's shard, on the rank's prefetch
/// stream, before the layer's expert products read their slots.
fn prepareExperts(
    user: *anyopaque,
    layer: u32,
    selected: []const u32,
) anyerror!void {
    const hook = castHook(user);
    const f = hook.forward;
    const rank = hook.rank;
    assert(layer < f.shard.layer_count);
    assert(selected.len > 0);

    // A slot the previous layer's products may still be reading must not be
    // overwritten: the prefetch stream is independent of the compute stream.
    try f.models[rank].ple.stream.synchronize();
    const scratch = f.slab_scratch[rank][0..];
    var count: u32 = 0;
    for (selected) |expert| {
        if (f.shard.ownsExpert(rank, expert)) {
            const local = expert - f.shard.expertFirst(rank);
            if (count >= scratch.len) {
                return error.selection_too_large;
            } else {
                assert(count < scratch.len);
            }
            scratch[count] = SlabAddress.layerMajor(
                layer,
                local,
                f.shard.experts_per_rank,
            );
            count += 1;
        } else {
            assert(!f.shard.ownsExpert(rank, expert));
        }
    }
    if (count == 0) {
        return;
    } else {
        assert(count > 0);
    }
    const moves = f.moves[rank][0..];
    const planned = try f.tiers[rank].planLayer(scratch[0..count], moves);
    if (planned == 0) {
        return;
    } else {
        assert(planned > 0);
    }
    try f.tiers[rank].fetchAndWait(moves[0..planned]);
}

/// The weights of one selected expert this rank owns, from the tier's slot.
fn expertWeights(
    user: *anyopaque,
    layer: u32,
    expert: u32,
) anyerror!exec.ExpertSlice {
    const hook = castHook(user);
    const f = hook.forward;
    const rank = hook.rank;
    assert(layer < f.shard.layer_count);
    assert(expert < f.config.num_experts);

    if (!f.shard.ownsExpert(rank, expert)) {
        return error.expert_not_owned;
    } else {
        assert(f.shard.ownsExpert(rank, expert));
    }
    const local = expert - f.shard.expertFirst(rank);
    const address = SlabAddress.layerMajor(layer, local, f.shard.experts_per_rank);
    const slot = f.tiers[rank].residentSlot(address) orelse
        return error.expert_not_resident;
    const arena = f.tiers[rank].slotBuffer(slot);
    const hidden = f.config.hidden_size;
    const intermediate = f.config.moe_intermediate_size;
    return .{
        .gate_up = .{
            .data = view(&arena, 0, f.geometry.gate_up_bytes),
            .rows = 2 * intermediate,
            .cols = hidden,
        },
        .down = .{
            .data = view(&arena, f.geometry.gate_up_bytes, f.geometry.down_bytes),
            .rows = hidden,
            .cols = intermediate,
        },
    };
}

// --- comms bench -------------------------------------------------------------

/// Repetitions per ordered pair: the issue asks for a median of 6.
pub const comms_repetitions: usize = 6;

/// What this harness asserts about a single copy: a copy slower than this is a
/// link that does not work, not one that is slow.
pub const comms_liveness_us: f64 = 10_000.0;

/// The issue's per-token bound: one token's activation across four stage
/// boundaries.
pub const token_comms_bound_us: f64 = 1_500.0;

/// Stage boundaries one token crosses: four ranks in a ring, one hop each.
pub const token_stages: u32 = 4;

/// Bytes one token's activation occupies per boundary: hidden 2560 in bf16.
pub const token_activation_bytes: u64 = 5_120;

/// Payloads the bench copies: one token's BF16 hidden state (2 560 values) and
/// one MiB, a prefill chunk's worth of dispatch traffic.
pub const comms_payload_bytes = [_]u64{ token_activation_bytes, 1_048_576 };

/// Where the report is written, relative to the build root and to the
/// repository root (the gate may run from either).
const comms_report_paths = [_][]const u8{
    "../bench/comm.json",
    "bench/comm.json",
};

/// One ordered pair's peer-copy latency, in microseconds.
pub const PairLatency = struct {
    from: u32,
    to: u32,
    median_us: f64,
    max_us: f64,
};

/// One token's four stage boundaries: the ring's per-hop medians and the sum
/// the issue's bound is stated over.
pub const TokenChain = struct {
    hops: [token_stages]PairLatency,
    total_us: f64,
    bytes_total: u64,
    within_bound: bool,
};

/// Measures the per-token chain the 1.5 ms bound is about: four stage
/// boundaries, one 5,120 B activation copy per hop, four ranks in a ring.
///
/// The hops are issued and waited one at a time, which is the conservative
/// reading of a pipeline boundary: each stage's compute cannot start before the
/// previous stage's activation arrived. The total is the sum of the per-hop
/// medians, so a figure that fits means no boundary serialised.
fn measureTokenChain(
    ranks: *Ranks,
    scratch: []const cuda_context.DeviceBuffer,
) !TokenChain {
    assert(ranks.ranks.len == rank_count);
    assert(scratch.len == rank_count);
    assert(token_stages == rank_count);
    assert(token_activation_bytes <= scratch[0].bytes);

    const staged = try cuda_context.PinnedHostBuffer.allocate(
        std.mem.alignForward(u64, token_activation_bytes, placement.page_bytes),
    );
    defer staged.free();

    var chain = TokenChain{
        .hops = undefined,
        .total_us = 0.0,
        .bytes_total = 0,
        .within_bound = false,
    };
    for (0..token_stages) |index| {
        const from: u32 = @intCast(index);
        const to: u32 = (from + 1) % rank_count;
        chain.hops[index] = try measurePeerCopy(
            &ranks.ranks[from],
            &ranks.ranks[to],
            token_activation_bytes,
            &scratch[from],
            &scratch[to],
            &staged,
        );
        chain.total_us += chain.hops[index].median_us;
        chain.bytes_total += token_activation_bytes;
    }
    chain.within_bound = chain.total_us <= token_comms_bound_us;
    assert(chain.total_us >= 0.0);
    assert(chain.bytes_total == token_stages * token_activation_bytes);
    return chain;
}

/// How many ordered pairs could be measured: every pair that can reach.
pub fn reachablePairCount(ranks: *const Ranks) u32 {
    assert(ranks.ranks.len == rank_count);
    assert(rank_count > 1);

    var count: u32 = 0;
    for (&ranks.ranks) |*from| {
        for (&ranks.ranks) |*to| {
            if (from.index != to.index and from.reachable[to.index]) {
                count += 1;
            }
        }
    }
    assert(count <= rank_count * (rank_count - 1));
    return count;
}

/// Times one ordered peer copy `comms_repetitions` times on the source rank's
/// comms stream, then reads the copy back to prove the bytes arrived.
fn measurePeerCopy(
    from: *Rank,
    to: *Rank,
    bytes: u64,
    source: *const cuda_context.DeviceBuffer,
    destination: *const cuda_context.DeviceBuffer,
    staged: *const cuda_context.PinnedHostBuffer,
) !PairLatency {
    assert(from.index != to.index);
    assert(bytes > 0);
    assert(bytes <= source.bytes);
    assert(bytes <= destination.bytes);

    const length: usize = @intCast(bytes);
    // One pattern byte per source rank, so a stale copy is a visible mismatch.
    const pattern: u8 = @intCast(0x40 + from.index);
    try from.context.set_current();
    @memset(staged.slice()[0..length], pattern);
    try from.comms.copy_h_to_d(source, staged, bytes);
    try from.comms.synchronize();

    const start = try cuda_context.Event.create();
    defer start.destroy();
    const end = try cuda_context.Event.create();
    defer end.destroy();

    var samples: [comms_repetitions]f64 = undefined;
    for (&samples) |*sample| {
        try start.record(&from.comms);
        try from.comms.copy_peer(
            destination,
            &to.context,
            source,
            &from.context,
            bytes,
        );
        try end.record(&from.comms);
        try from.comms.synchronize();
        const nanos = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
        sample.* = @as(f64, @floatFromInt(nanos)) / std.time.ns_per_us;
    }

    // The copies just timed have to have moved the bytes to the peer's card.
    try to.context.set_current();
    try to.compute.copy_d_to_h(staged, destination, bytes);
    try to.compute.synchronize();
    if (equalPattern(staged.slice()[0..length], pattern)) {
        assert(staged.bytes >= bytes);
    } else {
        std.log.err(
            "rank {d} to rank {d}: {d} bytes did not arrive",
            .{ from.index, to.index, bytes },
        );
        return error.peer_copy_mismatch;
    }

    std.mem.sort(f64, samples[0..], {}, std.sort.asc(f64));
    const middle = comms_repetitions / 2;
    assert(samples[middle] >= samples[0]);
    return .{
        .from = from.index,
        .to = to.index,
        .median_us = (samples[middle - 1] + samples[middle]) / 2.0,
        .max_us = samples[comms_repetitions - 1],
    };
}

/// Measures every reachable ordered pair at one payload size, writes them as a
/// JSON array and returns the slowest copy it saw, in microseconds.
fn writePayloadLatency(
    ranks: *Ranks,
    bytes: u64,
    scratch: []const cuda_context.DeviceBuffer,
    writer: anytype,
) !f64 {
    assert(bytes > 0);
    assert(scratch.len == rank_count);
    assert(bytes <= scratch[0].bytes);

    const staged_bytes = std.mem.alignForward(
        u64,
        bytes,
        placement.page_bytes,
    );
    const staged = try cuda_context.PinnedHostBuffer.allocate(staged_bytes);
    defer staged.free();

    try writer.print(
        "    {{\n      \"bytes\": {d},\n      \"pairs\": [\n",
        .{bytes},
    );
    var slowest_us: f64 = 0.0;
    var first = true;
    for (&ranks.ranks) |*from| {
        for (&ranks.ranks) |*to| {
            if (from.index == to.index) {
                // A rank copies to its peers, not to itself.
            } else if (!from.reachable[to.index]) {
                std.log.warn(
                    "bench: rank {d} cannot reach rank {d}, not measured",
                    .{ from.index, to.index },
                );
            } else {
                const pair = try measurePeerCopy(
                    from,
                    to,
                    bytes,
                    &scratch[from.index],
                    &scratch[to.index],
                    &staged,
                );
                if (first) {
                    // The separator goes before every pair but the first.
                } else {
                    try writer.writeAll(",\n");
                }
                first = false;
                try writer.print(
                    "        {{\"from\": {d}, \"to\": {d}, " ++
                        "\"median_us\": {d:.3}, \"max_us\": {d:.3}}}",
                    .{ pair.from, pair.to, pair.median_us, pair.max_us },
                );
                if (pair.max_us > slowest_us) {
                    slowest_us = pair.max_us;
                } else {
                    assert(pair.max_us <= slowest_us);
                }
            }
        }
    }
    try writer.writeAll("\n      ]\n    }");
    assert(!first);
    return slowest_us;
}

/// Measures the peer-copy matrix the forward pass's dispatch and combine will
/// ride on, writes it as JSON and returns the slowest copy, in microseconds.
///
/// One peer copy is all this measures per ordered pair; the per-token block
/// below sums the four stage boundaries at the production activation size. It
/// is **indicative**: two other lanes hold GPUs, so the figure carries its
/// contention in the report and must be re-taken on a quiet box before it is
/// quoted. The fused dense all-reduce and the MoE combine all-reduce are not
/// measured because they are not implemented: this tree gathers disjoint slices
/// for bandwidth reasons and the reduction kernel is I-030.
pub const CommsResult = struct {
    slowest_us: f64,
    token: TokenChain,
};

pub fn writeCommsBench(ranks: *Ranks, writer: anytype) !CommsResult {
    assert(ranks.ranks.len == rank_count);
    assert(comms_payload_bytes.len > 0);
    assert(comms_report_paths.len > 0);

    const scratch_bytes = comms_payload_bytes[comms_payload_bytes.len - 1];
    var scratch: [rank_count]cuda_context.DeviceBuffer = undefined;
    for (&ranks.ranks) |*rank| {
        try rank.context.set_current();
        scratch[rank.index] = try cuda_context.DeviceBuffer.allocate(
            scratch_bytes,
        );
    }
    defer freeScratch(ranks, scratch[0..]);

    try writer.writeAll(
        "{\n  \"harness\": \"core/src/model/multi.zig comms bench\",\n" ++
            "  \"measured\": \"peer copy per ordered pair, through the hw " ++
            "layer, on the source rank's comms stream\",\n",
    );
    try writer.print(
        "  \"repetitions\": {d},\n  \"measured_pairs\": {d},\n",
        .{ comms_repetitions, reachablePairCount(ranks) },
    );
    try writer.writeAll("  \"payloads\": [\n");
    var slowest_us: f64 = 0.0;
    for (comms_payload_bytes, 0..) |bytes, index| {
        if (index > 0) {
            try writer.writeAll(",\n");
        }
        const payload_slowest = try writePayloadLatency(
            ranks,
            bytes,
            scratch[0..],
            writer,
        );
        if (payload_slowest > slowest_us) {
            slowest_us = payload_slowest;
        }
    }
    const chain = try measureTokenChain(ranks, scratch[0..]);
    try writer.print(
        "\n  ],\n  \"liveness_bound_ms\": {d:.1},\n" ++
            "  \"liveness_ok\": {s},\n" ++
            "  \"per_token\": {{\n" ++
            "    \"topology\": \"ring: one activation copy per stage " ++
            "boundary, four ranks\",\n" ++
            "    \"contention\": \"indicative: measured while other lanes " ++
            "may hold the GPUs; re-take on a quiet box before quoting\",\n" ++
            "    \"stages\": {d},\n" ++
            "    \"activation_bytes\": {d},\n" ++
            "    \"total_bytes\": {d},\n" ++
            "    \"hops\": [\n",
        .{
            comms_liveness_us / 1_000.0,
            if (slowest_us <= comms_liveness_us) "true" else "false",
            token_stages,
            token_activation_bytes,
            chain.bytes_total,
        },
    );
    for (&chain.hops, 0..) |*hop, index| {
        if (index > 0) {
            try writer.writeAll(",\n");
        }
        try writer.print(
            "      {{\"from\": {d}, \"to\": {d}, \"median_us\": {d:.3}, " ++
                "\"max_us\": {d:.3}}}",
            .{ hop.from, hop.to, hop.median_us, hop.max_us },
        );
    }
    // `liveness_ok` is a link check and `within_bound` is the issue's gate.
    // The two are separate keys because a working link can still be slow, and
    // `not_measured` keeps the two reductions this tree does not have visible
    // instead of renaming the gather into them.
    try writer.print(
        "\n    ],\n" ++
            "    \"total_median_us\": {d:.3},\n" ++
            "    \"bound_us\": {d:.1},\n" ++
            "    \"within_bound\": {s}\n" ++
            "  }},\n" ++
            "  \"not_measured\": [\n" ++
            "    \"fused dense all-reduce: not implemented, this tree " ++
            "gathers disjoint slices for bandwidth reasons and the " ++
            "reduction kernel is I-030\",\n" ++
            "    \"MoE combine all-reduce: not implemented, this tree " ++
            "gathers per-expert outputs and the reduction kernel is " ++
            "I-030\"\n" ++
            "  ]\n}}\n",
        .{
            chain.total_us,
            token_comms_bound_us,
            if (chain.within_bound) "true" else "false",
        },
    );
    assert(slowest_us >= 0.0);
    assert(chain.total_us >= 0.0);
    return .{ .slowest_us = slowest_us, .token = chain };
}

/// Frees the bench scratch, each buffer in the context that owns it.
fn freeScratch(ranks: *Ranks, scratch: []const cuda_context.DeviceBuffer) void {
    assert(scratch.len == rank_count);
    assert(ranks.ranks.len == rank_count);

    for (&ranks.ranks) |*rank| {
        rank.context.set_current() catch |err| {
            std.log.err(
                "rank {d}: cannot free the bench scratch: {s}",
                .{ rank.index, @errorName(err) },
            );
            continue;
        };
        scratch[rank.index].free();
    }
}

/// Writes the bench report to the first of `paths` it can create, so it lands
/// in `bench/comm.json` from either working directory.
///
/// Fatal on failure: a report no path accepted means the gate would go green
/// with no numbers on disk, so this returns an error instead of printing the
/// document and hoping someone reads the scrollback. `paths` is a parameter
/// rather than `comms_report_paths` itself so a test can hand it a list nothing
/// can be created under.
fn writeCommsReport(
    report: []const u8,
    paths: []const []const u8,
) ReportError!void {
    assert(report.len > 0);
    assert(paths.len > 0);

    for (paths) |path| {
        const file = std.fs.cwd().createFile(path, .{}) catch |err| {
            std.log.warn(
                "cannot create {s}: {s}",
                .{ path, @errorName(err) },
            );
            continue;
        };
        defer file.close();
        file.writeAll(report) catch |err| {
            std.log.warn("cannot write {s}: {s}", .{ path, @errorName(err) });
            return ReportError.report_not_written;
        };
        std.debug.print("wrote {s} ({d} bytes)\n", .{ path, report.len });
        return;
    }
    // Warn, not err: a log line cannot fail a build, and the error below is
    // what does. An `err` line here would also fail the test that proves this
    // failure is fatal.
    std.log.warn(
        "the comms report reached none of {d} paths, first {s}",
        .{ paths.len, paths[0] },
    );
    return ReportError.report_not_written;
}

// --- the dense tensor-parallel all-reduce, measured before it is built (I-097) --

/// Payloads one layer's dense all-reduce moves per rank: the row-parallel
/// block's 2,560-wide hidden activation in bf16 (5,120 B) and the 7,680 B the
/// plan's §7e comparison names for the same reduction.
pub const allreduce_payload_bytes = [_]u64{ 5_120, 7_680 };

/// One payload's all-reduce latency, both ways of issuing it: the copies of
/// every peer's buffer queued back to back behind **one** fence, and the naive
/// form that waits after each hop.
pub const AllReduceLatency = struct {
    bytes: u64,
    batched_us: f64,
    naive_us: f64,

    /// What `layers` layers of this cost per token, in microseconds.
    pub fn perToken(self: AllReduceLatency, layers: u32) f64 {
        assert(layers > 0);
        assert(self.batched_us > 0.0);
        return self.batched_us * @as(f64, @floatFromInt(layers));
    }
};

/// Layers one token crosses: the model's 48 decoder blocks.
pub const allreduce_layers: u32 = placement.layer_count;

/// Proves a peer copy of this all-reduce's size actually moves bytes, once and
/// before any timing: rank 0's pattern has to land on rank 1's card, so a
/// silently dropped copy cannot read as a fast one.
fn verifyAllReduceLiveness(
    ranks: *Ranks,
    scratch: []const cuda_context.DeviceBuffer,
    bytes: u64,
) !void {
    assert(ranks.ranks.len == rank_count);
    assert(bytes > 0);
    assert(bytes <= scratch[0].bytes);

    const from = &ranks.ranks[0];
    try from.context.set_current();
    const staged = try cuda_context.PinnedHostBuffer.allocate(
        std.mem.alignForward(u64, bytes, placement.page_bytes),
    );
    defer staged.free();
    const pattern: u8 = 0x5a;
    const length: usize = @intCast(bytes);
    @memset(staged.slice()[0..length], pattern);
    try from.comms.copy_h_to_d(&scratch[0], &staged, bytes);
    try from.comms.synchronize();
    try from.comms.copy_peer(
        &scratch[1],
        &ranks.ranks[1].context,
        &scratch[0],
        &from.context,
        bytes,
    );
    try from.comms.synchronize();
    try ranks.ranks[1].context.set_current();
    try ranks.ranks[1].compute.copy_d_to_h(&staged, &scratch[1], bytes);
    try ranks.ranks[1].compute.synchronize();
    if (equalPattern(staged.slice()[0..length], pattern)) {
        assert(staged.bytes >= bytes);
    } else {
        std.log.err("the all-reduce's peer copy moved no bytes", .{});
        return error.peer_copy_mismatch;
    }
    try from.context.set_current();
}

/// One all-reduce issue form's median latency, in microseconds: every peer's
/// copy queued back to back behind **one** fence, or — the naive form — a fence
/// after each hop, so the host round-trips land between the copies.
fn timePeerCopies(
    ranks: *Ranks,
    scratch: []const cuda_context.DeviceBuffer,
    bytes: u64,
    fence_per_hop: bool,
) !f64 {
    assert(ranks.ranks.len == rank_count);
    assert(bytes > 0);
    assert(comms_repetitions > 0);

    const from = &ranks.ranks[0];
    try from.context.set_current();
    const start = try cuda_context.Event.create();
    defer start.destroy();
    const end = try cuda_context.Event.create();
    defer end.destroy();

    var samples: [comms_repetitions]f64 = undefined;
    for (&samples) |*sample| {
        try start.record(&from.comms);
        for (1..rank_count) |peer| {
            const to = &ranks.ranks[peer];
            try from.comms.copy_peer(
                &scratch[peer],
                &to.context,
                &scratch[0],
                &from.context,
                bytes,
            );
            if (fence_per_hop) try from.comms.synchronize();
        }
        try end.record(&from.comms);
        try from.comms.synchronize();
        const nanos = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
        sample.* = @as(f64, @floatFromInt(nanos)) / std.time.ns_per_us;
    }
    const median = medianUs(samples[0..]);
    assert(median > 0.0);
    return median;
}

/// Measures one layer's dense all-reduce at `bytes` per rank, in the two forms
/// the design doc contrasts: `batched` issues every peer copy on this rank's
/// comms stream and waits **once**, `naive` waits after each hop.
///
/// **What this measures, exactly:** the peer-movement phase — every other
/// rank's contribution arriving in this rank's buffer — which is the part the
/// design's "~50 us of bandwidth against 1-1.5 ms of latency" prediction is
/// about, from **one** rank's stream. A real all-reduce has all four ranks
/// issuing at once, so four times this traffic shares the same x16 (4 x 4) PCIe
/// complex; the number is a per-rank lower bound, not a whole-cluster one. The
/// elementwise reduction that follows is a kernel this tree does not have
/// (I-030), so it is *not* folded in: it is one launch over 2,560 f32 values,
/// i.e. a few microseconds against the numbers below.
pub fn measureAllReduce(
    ranks: *Ranks,
    scratch: []const cuda_context.DeviceBuffer,
    bytes: u64,
) !AllReduceLatency {
    assert(ranks.ranks.len == rank_count);
    assert(scratch.len == rank_count);
    assert(bytes > 0);

    try verifyAllReduceLiveness(ranks, scratch, bytes);
    const batched_us = try timePeerCopies(ranks, scratch, bytes, false);
    const naive_us = try timePeerCopies(ranks, scratch, bytes, true);
    assert(batched_us > 0.0);
    assert(naive_us > 0.0);
    return .{
        .bytes = bytes,
        .batched_us = batched_us,
        .naive_us = naive_us,
    };
}

/// The median of `samples`, sorted in place: what one number can say about a
/// latency the event timer quantises to a few microseconds.
fn medianUs(samples: []f64) f64 {
    assert(samples.len > 0);

    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const middle = samples.len / 2;
    assert(samples[middle] >= samples[0]);
    return samples[middle];
}

/// Index of the first id where two greedy runs differ, or null when they agree.
/// Diagnostic only: the gate is the committed golden ids.
fn firstIdDifference(left: []const i64, right: []const i64) ?usize {
    assert(left.len == right.len);
    assert(left.len > 0);

    for (left, right, 0..) |a, b, index| {
        if (a != b) {
            return index;
        } else {
            assert(a == b);
        }
    }
    return null;
}

// --- tests ------------------------------------------------------------------

test "parseOptions reads the flags the spec names" {
    const defaults = try parseOptions(&.{});
    try std.testing.expect(defaults.dram_tier_enabled);
    try std.testing.expectEqual(@as(u32, 0), defaults.hot_slab_count);
    try std.testing.expectEqual(
        placement.max_context_tokens,
        defaults.context_tokens,
    );

    const tuned = try parseOptions(&.{
        "--no-dram-tier",
        "--expert-hot-slabs=4000",
        "--context-tokens=8192",
        "prompt.txt",
    });
    try std.testing.expect(!tuned.dram_tier_enabled);
    try std.testing.expectEqual(@as(u32, 4_000), tuned.hot_slab_count);
    try std.testing.expectEqual(@as(u32, 8_192), tuned.context_tokens);
}

test "parseOptions refuses flags and values it cannot honour" {
    try std.testing.expectError(
        OptionError.unknown_argument,
        parseOptions(&.{"--dram-tier=maybe"}),
    );
    try std.testing.expectError(
        OptionError.argument_value_missing,
        parseOptions(&.{"--expert-hot-slabs="}),
    );
    // A hot set of zero slabs is a tier refusal, not a silent default.
    try std.testing.expectError(
        OptionError.argument_value_invalid,
        parseOptions(&.{"--expert-hot-slabs=0"}),
    );
    try std.testing.expectError(
        OptionError.argument_value_invalid,
        parseOptions(&.{"--context-tokens=lots"}),
    );
}

test "a comms report no path accepts is an error, not a printed document" {
    // The gate reads bench/comm.json; a run that could not write one has to
    // fail here instead of scrolling the numbers past the operator.
    try std.testing.expectError(
        ReportError.report_not_written,
        writeCommsReport("{}\n", &.{"no-such-dir/comm.json"}),
    );
    // The control: the same report does land when a path exists.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const directory = try tmp.dir.realpathAlloc(std.testing.allocator, ".");
    defer std.testing.allocator.free(directory);
    const path = try std.fs.path.join(
        std.testing.allocator,
        &.{ directory, "comm.json" },
    );
    defer std.testing.allocator.free(path);
    try writeCommsReport("{}\n", &.{path});
    const written = try tmp.dir.statFile("comm.json");
    try std.testing.expectEqual(@as(u64, 3), written.size);
}

test "the shard's 6,144 slabs are one bijection and invert back" {
    try std.testing.expectEqual(
        @as(u32, 6_144),
        placement.expert_slabs_per_rank,
    );
    const owners = placement.experts_per_rank;
    try std.testing.expectEqual(
        @as(u32, 0),
        SlabAddress.layerMajor(0, 0, owners).index(),
    );
    try std.testing.expectEqual(
        @as(u32, 127),
        SlabAddress.layerMajor(0, 127, owners).index(),
    );
    try std.testing.expectEqual(
        @as(u32, 128),
        SlabAddress.layerMajor(1, 0, owners).index(),
    );
    try std.testing.expectEqual(
        @as(u32, 6_143),
        SlabAddress.layerMajor(47, 127, owners).index(),
    );

    var slab: u32 = 0;
    while (slab < placement.expert_slabs_per_rank) : (slab += 1) {
        const address = SlabAddress.layerMajor(slab / owners, slab % owners, owners);
        try std.testing.expectEqual(slab, address.index());
        try std.testing.expectEqual(slab / owners, address.layerOf(owners));
        try std.testing.expectEqual(slab % owners, address.expertOf(owners));
    }
}

test "the router's expert ids map onto consecutive shards without comms" {
    // Rank 0 owns 0..127, rank 3 owns 384..511, and nothing is in two shards.
    try std.testing.expectEqual(@as(?u32, 0), expertInShard(0, 0));
    try std.testing.expectEqual(@as(?u32, 127), expertInShard(0, 127));
    try std.testing.expectEqual(@as(?u32, null), expertInShard(0, 128));
    try std.testing.expectEqual(@as(?u32, 0), expertInShard(3, 384));
    try std.testing.expectEqual(@as(?u32, 127), expertInShard(3, 511));

    var owners: [placement.experts_total]u32 = [_]u32{0} **
        placement.experts_total;
    var expert: u32 = 0;
    while (expert < placement.experts_total) : (expert += 1) {
        var rank_index: u32 = 0;
        while (rank_index < rank_count) : (rank_index += 1) {
            if (expertInShard(rank_index, expert) != null) {
                owners[expert] += 1;
            } else {
                assert(expertInShard(rank_index, expert) == null);
            }
        }
    }
    for (owners) |count| {
        try std.testing.expectEqual(@as(u32, 1), count);
    }
}

/// A test's arena slot as an address.
///
/// The pure tests name slabs by their plan slot, and that number is what the
/// flat address the bijection gives for it - `layerMajor(slot, 0, 1)` - is
/// equal to. Using the real constructor here is the point: the bare `u32` this
/// replaces could not be told apart from a shard-numbered slab id, which is the
/// defect the type exists to prevent.
fn testAddress(slot: u32) SlabAddress {
    return SlabAddress.layerMajor(slot, 0, 1);
}

/// A tier of `slab_count` slabs split into two halves, for the pure tests.
/// A pinned-tier swap set for the route-window tests: nine slabs of three
/// experts each (three layers), two admitted hot and seven staged into the host
/// tier, with a three-slot fetch pool beside them. k=2 is two routes of a
/// layer, and one route of a layer is one sweep, so the window spans six.
fn testWindowSet(allocator: std.mem.Allocator) !SwapSet {
    assert(@intFromPtr(allocator.ptr) != 0);
    return SwapSet.initHot(allocator, .{
        .slab_count = 9,
        .slab_bytes = 4096,
        .slab_stride_bytes = 4096,
        .experts_per_rank = 3,
    }, 5, 7, 2);
}

fn testSwapSet(
    allocator: std.mem.Allocator,
    slab_count: u32,
    device_slots: u32,
    host_slots: u32,
) !SwapSet {
    assert(slab_count == device_slots + host_slots);
    assert(slab_count > 0);

    return SwapSet.init(allocator, .{
        .slab_count = slab_count,
        .slab_bytes = 4096,
        .slab_stride_bytes = 4096,
    }, device_slots, host_slots);
}

test "the route window marks what each route selected and counts its hits" {
    var set = try testWindowSet(std.testing.allocator);
    defer set.deinit(std.testing.allocator);
    set.enableWindow(2);
    try std.testing.expectEqual(@as(u32, 2), set.window_routes);
    try std.testing.expectEqual(@as(u32, 6), set.window_span);

    try set.admit(testAddress(0), 0);
    try set.admit(testAddress(1), 1);
    // The seven cold slabs the host tier holds: 2 .. 8.
    for (2..9) |slab| {
        try set.stage(testAddress(@intCast(slab)), @intCast(slab - 2));
    }
    try set.verify();

    var moves: [8]Move = undefined;
    const fetched = try set.planLayer(&.{testAddress(2)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), fetched);
    try std.testing.expectEqual(@as(u32, 1), set.sweep);
    try std.testing.expectEqual(@as(u32, 1), set.route_of_slab[2]);
    // The slab this route selected is in the window; one it did not is not.
    try std.testing.expect(set.inWindow(testAddress(2)));
    try std.testing.expect(!set.inWindow(testAddress(3)));
    try std.testing.expectEqual(@as(u64, 1), set.pool_misses);
    try std.testing.expectEqual(@as(u64, 0), set.pool_hits);

    // A second route over the same slab is a pool hit, and re-marks it.
    const resident = try set.planLayer(&.{testAddress(2)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 0), resident);
    try std.testing.expectEqual(@as(u32, 2), set.sweep);
    try std.testing.expectEqual(@as(u32, 2), set.route_of_slab[2]);
    try std.testing.expectEqual(@as(u64, 1), set.pool_hits);
    try std.testing.expectEqual(@as(u64, 1), set.pool_misses);

    // The window is finite: eight sweeps later the mark has fallen out of it.
    // A hot slab's route advances the sweep without marking anything, because
    // a hot slot is read in place and has no chain position.
    for (0..8) |_| {
        _ = try set.planLayer(&.{testAddress(1)}, moves[0..]);
    }
    try std.testing.expectEqual(@as(u32, 10), set.sweep);
    try std.testing.expect(!set.inWindow(testAddress(2)));
    try set.verify();
}

test "the window's victim is the LRU tail whenever an out-of-window slab exists" {
    var set = try testWindowSet(std.testing.allocator);
    defer set.deinit(std.testing.allocator);
    set.enableWindow(2);

    try set.admit(testAddress(0), 0);
    try set.admit(testAddress(1), 1);
    for (2..9) |slab| {
        try set.stage(testAddress(@intCast(slab)), @intCast(slab - 2));
    }
    var moves: [8]Move = undefined;
    // Three routes fill the pool: slabs 6, 7 and 8 in slots 2, 3 and 4, with 6
    // the least recently selected and therefore the eviction end.
    _ = try set.planLayer(&.{testAddress(6)}, moves[0..]);
    _ = try set.planLayer(&.{testAddress(7)}, moves[0..]);
    _ = try set.planLayer(&.{testAddress(8)}, moves[0..]);
    try std.testing.expectEqual(
        @as(u32, 6),
        set.slab_of_device_slot[set.tail].index(),
    );
    // Two hot slabs read in place and three pool slots now holding slabs.
    try std.testing.expectEqual(@as(u32, 5), set.deviceSlotsInUse());

    // Every resident slab is inside the window, so nothing can be spared: the
    // walk covers the whole chain, says so, and LRU decides.
    const inside = try set.planLayer(&.{testAddress(5)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), inside);
    try std.testing.expectEqual(@as(u32, 6), moves[0].displaced_slab.index());
    try std.testing.expectEqual(@as(u64, 1), set.window_victim_fallbacks);
    try std.testing.expectEqual(@as(u64, 1), set.window_evictions_in);
    try std.testing.expectEqual(@as(u64, 0), set.window_evictions_out);
    try std.testing.expectEqual(@as(u64, 3), set.window_probes);
    try set.verify();

    // Eight sweeps later the resident set is out of the window, and the walk
    // stops on its first probe: the tail, which is LRU's own choice.
    for (0..8) |_| {
        _ = try set.planLayer(&.{testAddress(0)}, moves[0..]);
    }
    try std.testing.expect(!set.inWindow(set.slab_of_device_slot[set.tail]));
    const probes_before = set.window_probes;
    const outside = try set.planLayer(&.{testAddress(2)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), outside);
    try std.testing.expectEqual(@as(u64, probes_before + 1), set.window_probes);
    try std.testing.expectEqual(@as(u64, 1), set.window_evictions_out);
    try std.testing.expectEqual(@as(u64, 1), set.window_victim_fallbacks);
    try set.verify();
}

test "the swap set keeps every slab in exactly one tier" {
    var set = try testSwapSet(std.testing.allocator, 6, 4, 2);
    defer set.deinit(std.testing.allocator);

    try set.admit(testAddress(0), 0);
    try set.admit(testAddress(1), 1);
    try set.admit(testAddress(2), 2);
    try set.admit(testAddress(3), 3);
    try set.stage(testAddress(4), 0);
    try set.stage(testAddress(5), 1);
    try set.verify();
    try std.testing.expectEqual(@as(u32, 4), set.deviceSlotsInUse());
    try std.testing.expectEqual(@as(u32, 2), set.hostSlotsInUse());
    // Slot 3 was admitted last, so it is the most recently used; slot 0 is the
    // eviction candidate.
    try std.testing.expectEqual(@as(u32, 3), set.head);
    try std.testing.expectEqual(@as(u32, 0), set.tail);
}

test "an arena tier keeps hot slots in place and fetches cold slabs into a pool" {
    var set = try SwapSet.initHot(std.testing.allocator, .{
        .slab_count = 6,
        .slab_bytes = 4096,
        .slab_stride_bytes = 4096,
    }, 4, 4, 2);
    defer set.deinit(std.testing.allocator);

    // Slabs 0 and 1 are the loader's hot slabs; 2..5 are cold. The pool is
    // slots 2 and 3, so two fetches need no writeback at all.
    try set.admit(testAddress(0), 0);
    try set.admit(testAddress(1), 1);
    try set.stage(testAddress(2), 0);
    try set.stage(testAddress(3), 1);
    try set.stage(testAddress(4), 2);
    try set.stage(testAddress(5), 3);
    try set.verify();

    var moves: [8]Move = undefined;
    const planned = try set.planLayer(&.{ testAddress(2), testAddress(3) }, moves[0..]);
    try std.testing.expectEqual(@as(u32, 2), planned);
    try std.testing.expectEqual(SlabAddress.none, moves[0].displaced_slab);
    try std.testing.expectEqual(SlabAddress.none, moves[1].displaced_slab);
    try std.testing.expectEqual(@as(u32, 2), moves[0].device_slot);
    try std.testing.expectEqual(@as(u32, 3), moves[1].device_slot);
    try set.verify();
    // The hot slots were never touched: slab 0 is still read in place.
    try std.testing.expectEqual(@as(u32, 0), set.device_slot_of_slab[0]);
    try std.testing.expectEqual(@as(u32, 1), set.device_slot_of_slab[1]);
    // One more fetch: the pool is full, so slab 2 (the LRU) is evicted into
    // the host slot slab 4 leaves.
    const one = try set.planLayer(&.{testAddress(4)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), one);
    try std.testing.expectEqual(@as(u32, 2), moves[0].displaced_slab.index());
    try std.testing.expectEqual(@as(u32, 2), moves[0].host_slot);
    try set.verify();
    try std.testing.expectEqual(@as(u32, 2), set.host_slot_of_slab[2]);
    try std.testing.expectEqual(@as(u32, 2), set.device_slot_of_slab[4]);
    try std.testing.expectEqual(no_slot, set.host_slot_of_slab[4]);
}

test "a cold slab evicts the least recently used slot and swaps its host slot" {
    var set = try testSwapSet(std.testing.allocator, 6, 4, 2);
    defer set.deinit(std.testing.allocator);

    try set.admit(testAddress(0), 0);
    try set.admit(testAddress(1), 1);
    try set.admit(testAddress(2), 2);
    try set.admit(testAddress(3), 3);
    try set.stage(testAddress(4), 0);
    try set.stage(testAddress(5), 1);

    var moves: [8]Move = undefined;
    // Slab 1 is used, so slab 0 becomes the eviction candidate.
    const touched = try set.planLayer(&.{testAddress(1)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 0), touched);
    // Slab 4 is cold: it takes slot 0 and slab 0 takes host slot 0.
    const fetched = try set.planLayer(&.{testAddress(4)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), fetched);
    try std.testing.expectEqual(@as(u32, 4), moves[0].fetch_slab.index());
    try std.testing.expectEqual(@as(u32, 0), moves[0].device_slot);
    try std.testing.expectEqual(@as(u32, 0), moves[0].host_slot);
    try std.testing.expectEqual(@as(u32, 0), moves[0].displaced_slab.index());
    try set.verify();

    // Slab 1 was touched last, so slot 2 (slab 2) is next.
    const second = try set.planLayer(&.{testAddress(5)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), second);
    try std.testing.expectEqual(@as(u32, 2), moves[0].device_slot);
    try std.testing.expectEqual(@as(u32, 1), moves[0].host_slot);
    try std.testing.expectEqual(@as(u32, 2), moves[0].displaced_slab.index());
    try set.verify();
    try std.testing.expectEqual(@as(u32, 4), set.deviceSlotsInUse());
    try std.testing.expectEqual(@as(u32, 2), set.hostSlotsInUse());
    try std.testing.expectEqual(@as(u64, 2), set.planned_moves);
}

test "a resident slab is touched, never fetched twice in one result" {
    var set = try testSwapSet(std.testing.allocator, 4, 2, 2);
    defer set.deinit(std.testing.allocator);

    try set.admit(testAddress(0), 0);
    try set.admit(testAddress(1), 1);
    try set.stage(testAddress(2), 0);
    try set.stage(testAddress(3), 1);

    var moves: [8]Move = undefined;
    // Two tokens in the same batch may select the same expert once each; only
    // the first selection costs a fetch.
    const planned = try set.planLayer(&.{ testAddress(0), testAddress(2), testAddress(2), testAddress(0) }, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), planned);
    try std.testing.expectEqual(@as(u32, 2), moves[0].fetch_slab.index());
    try std.testing.expectEqual(@as(u32, 1), moves[0].displaced_slab.index());
    try set.verify();
}

test "a slab nobody loaded is refused instead of fetched from nowhere" {
    var set = try testSwapSet(std.testing.allocator, 4, 2, 2);
    defer set.deinit(std.testing.allocator);

    try set.admit(testAddress(0), 0);
    try set.admit(testAddress(1), 1);
    try set.stage(testAddress(2), 0);
    // Slab 3 is in neither tier: the loader has not run for it yet.
    var moves: [4]Move = undefined;
    try std.testing.expectError(
        SwapError.slab_not_loaded,
        set.planLayer(&.{testAddress(3)}, moves[0..]),
    );
    try std.testing.expectError(
        SwapError.bookkeeping_inconsistent,
        set.verify(),
    );
    // Once it has bytes, the same selection swaps it in.
    try set.stage(testAddress(3), 1);
    try set.verify();
    try std.testing.expectEqual(
        @as(u32, 1),
        try set.planLayer(&.{testAddress(3)}, moves[0..]),
    );
}

test "a move buffer that cannot hold the plan is an error, not a truncation" {
    var set = try testSwapSet(std.testing.allocator, 6, 3, 3);
    defer set.deinit(std.testing.allocator);

    try set.admit(testAddress(0), 0);
    try set.admit(testAddress(1), 1);
    try set.admit(testAddress(2), 2);
    try set.stage(testAddress(3), 0);
    try set.stage(testAddress(4), 1);
    try set.stage(testAddress(5), 2);

    var one_move: [1]Move = undefined;
    try std.testing.expectError(
        SwapError.move_buffer_too_small,
        set.planLayer(&.{ testAddress(3), testAddress(4) }, one_move[0..]),
    );
    // Zero is not a valid slab id, but 6144 is past the end of the shard.
    try std.testing.expectError(
        SwapError.slab_out_of_range,
        set.planLayer(&.{testAddress(6)}, one_move[0..]),
    );
}

test "a slot may hold one slab and a slab one slot" {
    var set = try testSwapSet(std.testing.allocator, 4, 2, 2);
    defer set.deinit(std.testing.allocator);

    try set.admit(testAddress(0), 0);
    try std.testing.expectError(SwapError.slot_occupied, set.admit(testAddress(1), 0));
    try std.testing.expectError(SwapError.slab_already_placed, set.admit(testAddress(0), 1));
    try std.testing.expectError(SwapError.slot_out_of_range, set.admit(testAddress(1), 2));
    try set.admit(testAddress(1), 1);
    try set.stage(testAddress(2), 0);
    try std.testing.expectError(SwapError.slot_occupied, set.stage(testAddress(3), 0));
    try std.testing.expectError(SwapError.slab_already_placed, set.stage(testAddress(2), 1));
    try set.stage(testAddress(3), 1);
    try set.verify();
}

test "an empty hot set cannot fetch at all" {
    var set = try SwapSet.init(std.testing.allocator, .{
        .slab_count = 2,
        .slab_bytes = 4096,
        .slab_stride_bytes = 4096,
    }, 1, 1);
    defer set.deinit(std.testing.allocator);

    try set.stage(testAddress(0), 0);
    var moves: [2]Move = undefined;
    // The device half is empty, so there is no victim to displace.
    try std.testing.expectError(
        SwapError.tier_not_populated,
        set.planLayer(&.{testAddress(0)}, moves[0..]),
    );
}

test "four ranks come up, report their placement and stay under VRAM" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < rank_count) {
        // A machine with fewer cards is a configuration, not a defect.
        return error.SkipZigTest;
    } else {
        assert(device_count >= rank_count);
    }

    const options = Options{ .context_tokens = 8_192 };
    var ranks = try Ranks.bringUp(options);
    defer ranks.deinit();

    var buffer: [8192]u8 = undefined;
    var stream = std.io.fixedBufferStream(buffer[0..]);
    try ranks.announcePlacement(stream.writer());
    const text = stream.getWritten();

    // Non-vacuity: every rank is named and holds its own 128 experts.
    for (&ranks.ranks, 0..) |*rank, index| {
        try std.testing.expect(rank.device.name_slice().len > 0);
        try std.testing.expect(rank.free_bytes > 0);
        var line: [96]u8 = undefined;
        const expected = try std.fmt.bufPrint(
            line[0..],
            "  rank {d} ",
            .{index},
        );
        try std.testing.expect(std.mem.indexOf(u8, text, expected) != null);
    }
    try std.testing.expect(
        std.mem.indexOf(u8, text, "128 consecutive of 512") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "dram tier enabled") != null,
    );
    // Every rank's plan fits the free memory that rank actually reported.
    for (&ranks.plan.ranks) |*rank| {
        try std.testing.expect(rank.device_bytes <= rank.vram_bytes);
    }
    // This machine's four cards are inside one bifurcated slot and the modified
    // driver enables peer access, so no pair may need host staging.
    try std.testing.expectEqual(@as(u32, 0), ranks.peer_fallbacks);
    for (&ranks.ranks) |*rank| {
        var peer: u32 = 0;
        while (peer < rank_count) : (peer += 1) {
            if (peer == rank.index) {
                try std.testing.expect(!rank.reachable[peer]);
            } else {
                try std.testing.expect(rank.reachable[peer]);
            }
        }
    }
    try std.testing.expect(
        std.mem.indexOf(u8, text, "refusing to start") == null,
    );
}

test "the tier moves a cold slab to the device and writes the victim back" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < 1) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= 1);
    }

    const context = try cuda_context.Context.retain(&devices[0]);
    defer context.release();
    try context.set_current();

    // Four slabs, two on the device and two in pinned host memory: the smallest
    // tier that can perform a swap.
    const geometry = SlabGeometry{
        .slab_count = 4,
        .slab_bytes = slab_bytes,
        .slab_stride_bytes = placement.expertSlabStrideBytes(),
    };
    var tier = try ExpertTier.init(std.testing.allocator, geometry, 2, 2);
    defer tier.deinit(std.testing.allocator);

    try tier.uploadHotSlab(testAddress(0), 0, slabPattern(0xa0));
    try tier.uploadHotSlab(testAddress(1), 1, slabPattern(0xb1));
    try tier.stageColdSlab(testAddress(2), 0, slabPattern(0xc2));
    try tier.stageColdSlab(testAddress(3), 1, slabPattern(0xd3));
    try tier.swap.verify();

    // Selecting slab 2 evicts the least recently used slab 0 into host slot 0.
    var moves: [4]Move = undefined;
    const planned = try tier.planLayer(&.{testAddress(2)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), planned);
    try std.testing.expectEqual(@as(u32, 0), moves[0].displaced_slab.index());
    try tier.fetchAndWait(moves[0..planned]);
    try std.testing.expectEqual(slab_bytes, tier.fetch_bytes);
    try std.testing.expectEqual(slab_bytes, tier.writeback_bytes);

    // The device slot now holds slab 2's bytes and host slot 0 holds slab 0's.
    const fetched = try readDeviceSlot(&tier, moves[0].device_slot);
    defer std.testing.allocator.free(fetched);
    try std.testing.expect(equalPattern(fetched, 0xc2));
    const displaced = tier.hostSlotBytes(moves[0].host_slot);
    try std.testing.expect(equalPattern(displaced, 0xa0));
    try tier.swap.verify();
    try std.testing.expectEqual(@as(u32, 2), tier.swap.deviceSlotsInUse());
    try std.testing.expectEqual(@as(u32, 2), tier.swap.hostSlotsInUse());
}

test "a refill waits its own slot's read marker, not the global fence" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < 1) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= 1);
    }

    const context = try cuda_context.Context.retain(&devices[0]);
    defer context.release();
    try context.set_current();

    const geometry = SlabGeometry{
        .slab_count = 4,
        .slab_bytes = slab_bytes,
        .slab_stride_bytes = placement.expertSlabStrideBytes(),
    };
    var tier = try ExpertTier.init(std.testing.allocator, geometry, 2, 2);
    defer tier.deinit(std.testing.allocator);

    try tier.uploadHotSlab(testAddress(0), 0, slabPattern(0xa0));
    try tier.uploadHotSlab(testAddress(1), 1, slabPattern(0xb1));
    try tier.stageColdSlab(testAddress(2), 0, slabPattern(0xc2));
    try tier.stageColdSlab(testAddress(3), 1, slabPattern(0xd3));
    try tier.swap.verify();

    // The compute stream the products run on, distinct from every fetch lane.
    const compute = try cuda_context.Stream.create();
    defer compute.destroy();

    // One move: the LRU tail is slab 0 in its device slot. Nothing has read
    // that slot on the compute stream, so the refill takes the named fallback.
    var moves: [4]Move = undefined;
    const planned = try tier.planLayer(&.{testAddress(2)}, moves[0..]);
    try std.testing.expectEqual(@as(u32, 1), planned);
    try std.testing.expectEqual(@as(u32, 0), moves[0].displaced_slab.index());
    try std.testing.expectEqual(
        RefillOrder.compute_fence,
        tier.refillOrder(moves[0].displaced_slab, moves[0].device_slot),
    );

    // The read marker names that slot's reader; the refill now waits it alone.
    try tier.noteSlotRead(moves[0].device_slot, &compute);
    try std.testing.expectEqual(
        RefillOrder.slot_read,
        tier.refillOrder(moves[0].displaced_slab, moves[0].device_slot),
    );
    // A free slot has no reader at all, whatever markers exist elsewhere.
    try std.testing.expectEqual(
        RefillOrder.free_slot,
        tier.refillOrder(SlabAddress.none, moves[0].device_slot),
    );

    // The move still lands its bytes and writes its victim back: the marker
    // changes *which* wait is enqueued, not the copy itself.
    try tier.fetchAndWait(moves[0..planned]);
    const fetched = try readDeviceSlot(&tier, moves[0].device_slot);
    defer std.testing.allocator.free(fetched);
    try std.testing.expect(equalPattern(fetched, 0xc2));
    try std.testing.expect(equalPattern(tier.hostSlotBytes(moves[0].host_slot), 0xa0));
    try tier.swap.verify();
}

test "the fetch attribution reports one forward, not the process" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < 1) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= 1);
    }

    const context = try cuda_context.Context.retain(&devices[0]);
    defer context.release();
    try context.set_current();

    // Two device slots, four host slots: two batches of two cold slabs can run
    // as two separate forwards, the second through the host slots the first
    // left free.
    const geometry = SlabGeometry{
        .slab_count = 6,
        .slab_bytes = slab_bytes,
        .slab_stride_bytes = placement.expertSlabStrideBytes(),
    };
    var tier = try ExpertTier.init(std.testing.allocator, geometry, 2, 4);
    defer tier.deinit(std.testing.allocator);

    try tier.uploadHotSlab(testAddress(0), 0, slabPattern(0xa0));
    try tier.uploadHotSlab(testAddress(1), 1, slabPattern(0xb1));
    try tier.stageColdSlab(testAddress(2), 0, slabPattern(0xc2));
    try tier.stageColdSlab(testAddress(3), 1, slabPattern(0xd3));
    try tier.stageColdSlab(testAddress(4), 2, slabPattern(0xe4));
    try tier.stageColdSlab(testAddress(5), 3, slabPattern(0xf5));
    try tier.swap.verify();

    const compute = try cuda_context.Stream.create();
    defer compute.destroy();

    // Forward one: one batch of two moves, published before the next forward
    // begins (the order `loaded.zig` uses).
    var moves: [4]Move = undefined;
    tier.beginFetchAttribution();
    const first_planned = try tier.planLayer(&.{ testAddress(2), testAddress(3) }, moves[0..]);
    try std.testing.expectEqual(@as(u32, 2), first_planned);
    try tier.prefetch(moves[0..first_planned], &compute, no_layer);
    try tier.waitReady();
    try tier.settleFetchTimings();
    const first = tier.forwardFetchAttribution();
    try std.testing.expectEqual(@as(u64, 2), first.moves);
    try std.testing.expectEqual(@as(u64, 2), first.timed_moves);
    try std.testing.expectEqual(@as(u64, 1), first.batches);
    try std.testing.expect(first.span_ns > 0);
    try std.testing.expect(first.closes());
    // The first report has no mark to subtract, so it is the cumulative total.
    try std.testing.expectEqual(tier.fetch_span_ns, first.span_ns);
    var moved: u64 = 0;
    for (first.lane_moves) |count| moved += count;
    try std.testing.expectEqual(@as(u64, 2), moved);

    // Forward two: the two cold slabs still staged in host slots 2 and 3,
    // fetched through the device slots the first forward filled.
    tier.beginFetchAttribution();
    const second_planned = try tier.planLayer(&.{ testAddress(4), testAddress(5) }, moves[0..]);
    try std.testing.expectEqual(@as(u32, 2), second_planned);
    try tier.prefetch(moves[0..second_planned], &compute, no_layer);
    try tier.waitReady();
    try tier.settleFetchTimings();
    const second = tier.forwardFetchAttribution();
    try std.testing.expectEqual(@as(u64, 2), second.moves);
    try std.testing.expectEqual(@as(u64, 1), second.batches);
    try std.testing.expect(second.span_ns > 0);
    try std.testing.expect(second.closes());
    try std.testing.expectEqual(second.span_ns, second.spanPerBatch());
    // The regression this guards: a cumulative span beside per-forward terms
    // makes the second report as large as the process's total and `span /
    // batches` a whole-chunk average over one forward's batches.
    try std.testing.expect(second.span_ns < tier.fetch_span_ns);
    try std.testing.expectEqual(
        tier.fetch_span_ns,
        first.span_ns + second.span_ns,
    );
    try std.testing.expectEqual(
        tier.fetch_batches_timed,
        first.batches + second.batches,
    );
}

test "a two-move batch fetches both slabs, not the last one twice" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < 1) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= 1);
    }

    const context = try cuda_context.Context.retain(&devices[0]);
    defer context.release();
    try context.set_current();

    // Two hot slabs and two cold ones: the smallest tier that can plan a batch
    // of two moves, which is what a layer's routing produces at steady state.
    const geometry = SlabGeometry{
        .slab_count = 4,
        .slab_bytes = slab_bytes,
        .slab_stride_bytes = placement.expertSlabStrideBytes(),
    };
    var tier = try ExpertTier.init(std.testing.allocator, geometry, 2, 2);
    defer tier.deinit(std.testing.allocator);

    try tier.uploadHotSlab(testAddress(0), 0, slabPattern(0xa0));
    try tier.uploadHotSlab(testAddress(1), 1, slabPattern(0xb1));
    try tier.stageColdSlab(testAddress(2), 0, slabPattern(0xc2));
    try tier.stageColdSlab(testAddress(3), 1, slabPattern(0xd3));
    try tier.swap.verify();

    // Both selected slabs are cold, so each one plans its own move.
    var moves: [4]Move = undefined;
    const planned = try tier.planLayer(&.{ testAddress(2), testAddress(3) }, moves[0..]);
    try std.testing.expectEqual(@as(u32, 2), planned);
    try std.testing.expectEqual(@as(u32, 2), moves[0].fetch_slab.index());
    try std.testing.expectEqual(@as(u32, 3), moves[1].fetch_slab.index());
    try tier.fetchAndWait(moves[0..planned]);
    try std.testing.expectEqual(2 * slab_bytes, tier.fetch_bytes);
    try std.testing.expectEqual(2 * slab_bytes, tier.writeback_bytes);

    // Each move landed its own bytes. Sharing one staging slab across the two
    // device copies leaves both device slots holding the last fetched slab, so
    // the first assertion is what fails when the rotation regresses.
    const first = try readDeviceSlot(&tier, moves[0].device_slot);
    defer std.testing.allocator.free(first);
    try std.testing.expect(equalPattern(first, 0xc2));
    const second = try readDeviceSlot(&tier, moves[1].device_slot);
    defer std.testing.allocator.free(second);
    try std.testing.expect(equalPattern(second, 0xd3));
    try std.testing.expect(!std.mem.eql(u8, first, second));

    // The victims went to the host slots the fetched slabs left.
    const first_victim = tier.hostSlotBytes(moves[0].host_slot);
    try std.testing.expect(equalPattern(first_victim, 0xa0));
    const second_victim = tier.hostSlotBytes(moves[1].host_slot);
    try std.testing.expect(equalPattern(second_victim, 0xb1));
    try tier.swap.verify();
    try std.testing.expectEqual(@as(u32, 2), tier.swap.deviceSlotsInUse());
    try std.testing.expectEqual(@as(u32, 2), tier.swap.hostSlotsInUse());
}

test "a batch wider than the lanes refills a bounce only after its copy" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < 1) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= 1);
    }

    const context = try cuda_context.Context.retain(&devices[0]);
    defer context.release();
    try context.set_current();

    // Five residents and five cold slabs, so one batch selects all five cold
    // ones and plans five moves: one per lane, plus a second move on lane 0.
    // That second move is the one double buffering is for — it must be
    // assembled in the lane's *other* bounce while the first copy still reads
    // the first. A slot assignment that repeats the first bounce would
    // overwrite slab 5's image with slab 9's before the copy, and this test's
    // byte check is what names it.
    const geometry = SlabGeometry{
        .slab_count = 10,
        .slab_bytes = slab_bytes,
        .slab_stride_bytes = placement.expertSlabStrideBytes(),
    };
    var tier = try ExpertTier.init(std.testing.allocator, geometry, 5, 5);
    defer tier.deinit(std.testing.allocator);

    for (0..5) |slot| {
        try tier.uploadHotSlab(
            testAddress(@intCast(slot)),
            @intCast(slot),
            slabPattern(0x11 + @as(u8, @intCast(slot))),
        );
    }
    const patterns = [5]u8{ 0xa0, 0xb1, 0xc2, 0xd3, 0xe4 };
    for (patterns, 0..) |pattern, host_slot| {
        try tier.stageColdSlab(
            testAddress(@intCast(5 + host_slot)),
            @intCast(host_slot),
            slabPattern(pattern),
        );
    }
    try tier.swap.verify();

    var moves: [8]Move = undefined;
    const planned = try tier.planLayer(&.{ testAddress(5), testAddress(6), testAddress(7), testAddress(8), testAddress(9) }, moves[0..]);
    try std.testing.expectEqual(@as(u32, 5), planned);
    try tier.fetchAndWait(moves[0..planned]);
    try std.testing.expectEqual(5 * slab_bytes, tier.fetch_bytes);
    try std.testing.expectEqual(5 * slab_bytes, tier.writeback_bytes);

    // Lane ownership and the two-bounce rotation, named before the bytes are
    // read: move 4 is lane 0's second move and must use its second bounce.
    for (moves[0..planned], 0..) |move, index| {
        try std.testing.expectEqual(@as(u8, @intCast(index % lane_count)), move.lane);
        try std.testing.expectEqual(
            @as(u8, @intCast((index / lane_count) % bounces_per_lane)),
            move.slot,
        );
    }
    try std.testing.expectEqual(@as(u8, 1), moves[4].slot);

    // Every device slot holds the slab its own move fetched, never a bounce
    // neighbour's bytes.
    for (moves[0..planned], 0..) |move, index| {
        const bytes = try readDeviceSlot(&tier, move.device_slot);
        defer std.testing.allocator.free(bytes);
        try std.testing.expect(equalPattern(bytes, patterns[index]));
    }
}

test "a batch that plans its own victim reads the writeback it queued" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < 1) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= 1);
    }

    const context = try cuda_context.Context.retain(&devices[0]);
    defer context.release();
    try context.set_current();

    // I-044's own case, now across lanes: `{3, 0}` makes move 0 fetch slab 3
    // (host slot 0) and write its victim, slab 0, into that same host slot;
    // move 1 then fetches slab 0 **from the slot move 0 is still writing**, on
    // a different lane. The refill must see the finished writeback (slab 0's
    // pattern), never slab 3's bytes or a mixture of the two.
    const geometry = SlabGeometry{
        .slab_count = 6,
        .slab_bytes = slab_bytes,
        .slab_stride_bytes = placement.expertSlabStrideBytes(),
    };
    var tier = try ExpertTier.init(std.testing.allocator, geometry, 3, 3);
    defer tier.deinit(std.testing.allocator);

    try tier.uploadHotSlab(testAddress(0), 0, slabPattern(0xa0));
    try tier.uploadHotSlab(testAddress(1), 1, slabPattern(0xb1));
    try tier.uploadHotSlab(testAddress(2), 2, slabPattern(0xc2));
    try tier.stageColdSlab(testAddress(3), 0, slabPattern(0xd3));
    try tier.stageColdSlab(testAddress(4), 1, slabPattern(0xe4));
    try tier.stageColdSlab(testAddress(5), 2, slabPattern(0xf5));
    try tier.swap.verify();

    var moves: [4]Move = undefined;
    const planned = try tier.planLayer(&.{ testAddress(3), testAddress(0) }, moves[0..]);
    try std.testing.expectEqual(@as(u32, 2), planned);
    // Move 0 evicts slab 0 into host slot 0; move 1 fetches slab 0 from it.
    try std.testing.expectEqual(@as(u32, 0), moves[0].displaced_slab.index());
    try std.testing.expectEqual(@as(u32, 0), moves[1].fetch_slab.index());
    try std.testing.expectEqual(moves[0].host_slot, moves[1].host_slot);
    // `planLayer` clears the lane (the pipeline owns that field); `prefetch`
    // assigns it, and these two moves must land on different lanes for the
    // cross-lane part of the invariant to be exercised at all.
    try std.testing.expectEqual(no_lane, moves[0].lane);

    try tier.fetchAndWait(moves[0..planned]);

    try std.testing.expect(moves[0].lane != moves[1].lane);
    try std.testing.expectEqual(@as(u8, 0), moves[0].lane);
    try std.testing.expectEqual(@as(u8, 1), moves[1].lane);
    try std.testing.expectEqual(@as(u8, 0), moves[0].slot);
    try std.testing.expectEqual(@as(u8, 0), moves[1].slot);

    // Move 1's slot must hold slab 0's original bytes, not slab 3's.
    const refetched = try readDeviceSlot(&tier, moves[1].device_slot);
    defer std.testing.allocator.free(refetched);
    // Move 0's slot holds slab 3, the slab it fetched.
    const first = try readDeviceSlot(&tier, moves[0].device_slot);
    defer std.testing.allocator.free(first);
    try std.testing.expect(equalPattern(refetched, 0xa0));
    try std.testing.expect(equalPattern(first, 0xd3));
    try std.testing.expectEqual(2 * slab_bytes, tier.fetch_bytes);
    try std.testing.expectEqual(2 * slab_bytes, tier.writeback_bytes);
}

test "four ranks copy to each other and the matrix lands in bench/comm.json" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < rank_count) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= rank_count);
    }

    var ranks = try Ranks.bringUp(.{ .context_tokens = 8_192 });
    defer ranks.deinit();

    var buffer: [64 * 1024]u8 = undefined;
    var stream = std.io.fixedBufferStream(buffer[0..]);
    const result = try writeCommsBench(&ranks, stream.writer());
    const text = stream.getWritten();

    // The number is printed before the assertions, so a refusal shows it.
    std.debug.print(
        "comms bench: slowest peer copy {d:.1} us, {d} payload sizes, " ++
            "per-token chain {d:.3} us over {d} boundaries (bound {d:.0} us, " ++
            "indicative under contention)\n",
        .{
            result.slowest_us,
            comms_payload_bytes.len,
            result.token.total_us,
            token_stages,
            token_comms_bound_us,
        },
    );

    // Non-vacuity: an ordered pair was measured and its bytes verified.
    try std.testing.expect(std.mem.indexOf(u8, text, "\"median_us\"") != null);
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"from\": 0, \"to\": 1") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"liveness_ok\": true") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"liveness_bound_ms\": 10.0") != null,
    );
    // The issue's gate: four boundaries, one activation each, under 1.5 ms.
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"per_token\": {") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"stages\": 4") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"activation_bytes\": 5120") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"total_bytes\": 20480") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"within_bound\": true") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"bound_us\": 1500.0") != null,
    );
    // Not a quiet-box figure: the contention travels with the number.
    try std.testing.expect(
        std.mem.indexOf(u8, text, "indicative: measured while other lanes") !=
            null,
    );
    try std.testing.expect(result.token.within_bound);
    try std.testing.expect(result.token.total_us > 0.0);
    try std.testing.expect(result.token.bytes_total == 20_480);
    // The total is a sum of real hops, not a constant: it can never be smaller
    // than its slowest hop's median.
    for (&result.token.hops) |*hop| {
        try std.testing.expect(result.token.total_us >= hop.median_us);
    }
    try std.testing.expect(
        std.mem.indexOf(u8, text, "\"not_measured\": [") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "per-token comms total") == null,
    );
    try std.testing.expect(result.slowest_us <= comms_liveness_us);
    try writeCommsReport(text, comms_report_paths[0..]);
}

test "one layer's batched all-reduce is measured before any dense TP path is built" {
    // I-097 item 3. The design predicts ~50 us of bandwidth and 1-1.5 ms of
    // latency for one dense all-reduce per layer, and that number is what
    // decides whether 48 layers of dense TP are affordable at all. So it is
    // measured here, on this box, in both issuing forms, before a single line
    // of the collective is written.
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < rank_count) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= rank_count);
    }

    var ranks = try Ranks.bringUp(.{ .context_tokens = 8_192 });
    defer ranks.deinit();

    // A device allocation is whole pages, so the buffer is the page-rounded
    // payload while every copy moves exactly `bytes` of it.
    const scratch_bytes = std.mem.alignForward(
        u64,
        allreduce_payload_bytes[allreduce_payload_bytes.len - 1],
        placement.page_bytes,
    );
    var scratch: [rank_count]cuda_context.DeviceBuffer = undefined;
    for (&ranks.ranks) |*rank| {
        try rank.context.set_current();
        scratch[rank.index] = try cuda_context.DeviceBuffer.allocate(scratch_bytes);
    }
    defer freeScratch(&ranks, scratch[0..]);

    for (allreduce_payload_bytes) |bytes| {
        const measured = try measureAllReduce(&ranks, scratch[0..], bytes);
        std.debug.print(
            "dense all-reduce: {d} B/rank x {d} ranks, batched {d:.1} us, " ++
                "naive {d:.1} us; x{d} layers = {d:.0} us/token batched, " ++
                "{d:.0} us/token naive\n",
            .{
                measured.bytes,
                rank_count,
                measured.batched_us,
                measured.naive_us,
                allreduce_layers,
                measured.perToken(allreduce_layers),
                measured.naive_us * @as(f64, @floatFromInt(allreduce_layers)),
            },
        );
        // Non-vacuity: a copy of this size was timed, and the batch is a real
        // measurement rather than a zero. The comparison below is reported, not
        // gated: which form is faster is a fact about this box, not a contract.
        try std.testing.expectEqual(bytes, measured.bytes);
        try std.testing.expect(measured.batched_us > 0.0);
        try std.testing.expect(measured.naive_us >= measured.batched_us);
        try std.testing.expect(measured.perToken(allreduce_layers) > 0.0);
        // The 1.5 ms/token comms budget the design commits to: one batched
        // all-reduce per layer over 48 layers has to leave room for everything
        // else, so a per-token figure above it is the lever being unaffordable.
        try std.testing.expect(
            measured.perToken(allreduce_layers) <= token_comms_bound_us or
                bytes != token_activation_bytes,
        );
    }
}

test "a fixture whose counts do not divide over the ranks is refused" {
    const allocator = std.testing.allocator;
    var config = try fixtures.load_config(allocator);
    const whole = try Shard.derive(config, rank_count);
    try std.testing.expectEqual(
        config.num_experts / rank_count,
        whole.experts_per_rank,
    );
    try std.testing.expectEqual(
        @as(u32, 4) * whole.experts_per_rank,
        whole.expertSlabs(),
    );
    // Non-vacuity: one count that does not divide is an error, not a ragged
    // split that leaves a remainder on no rank.
    config.vocab_size += 1;
    try std.testing.expectError(
        error.shard_not_divisible,
        Shard.derive(config, rank_count),
    );
    config.vocab_size -= 1;
    config.num_experts = rank_count - 1;
    try std.testing.expectError(
        error.shard_not_divisible,
        Shard.derive(config, rank_count),
    );
}

test "four ranks run the tiny forward and reproduce the single-device greedy ids" {
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const queried = cuda_driver.query_devices(devices[0..]);
    const device_count = queried catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (device_count < rank_count) {
        return error.SkipZigTest;
    } else {
        assert(device_count >= rank_count);
    }

    const allocator = std.testing.allocator;
    var golden = try tiny_check.Golden.open(allocator);
    defer golden.close();
    const tokens = tiny_check.greedy_tokens;
    try std.testing.expectEqual(@as(u32, 16), tokens);

    // One device slot and three host slabs per rank: the ownership barrier is
    // exercised by the forward itself, not only by the synthetic slab tests.
    var forward = try Forward.init(
        allocator,
        .{ .context_tokens = 8_192 },
        .{ .device_slabs = 1, .host_slabs = 3 },
    );
    defer forward.deinit();

    // The placement report is part of the forward path: every rank is named
    // with its production shard before a single kernel runs.
    const report = forward.placementReport();
    for (0..rank_count) |index| {
        var line: [96]u8 = undefined;
        const expected = try std.fmt.bufPrint(line[0..], "  rank {d} ", .{index});
        try std.testing.expect(std.mem.indexOf(u8, report, expected) != null);
    }
    try std.testing.expect(
        std.mem.indexOf(u8, report, "128 consecutive of 512") != null,
    );

    var ids: [rank_count][tokens]i64 = undefined;
    var rows: [rank_count][]i64 = undefined;
    for (&rows, 0..) |*row, index| {
        row.* = ids[index][0..];
    }
    try forward.greedy(golden.prompt, tokens, rows);

    // 1. The committed ids, on every rank.
    for (rows) |row| {
        try std.testing.expectEqualSlices(i64, golden.ids[0..tokens], row);
    }
    // 2. Printed diagnostic, not a gate: whether the four ranks agree with
    // each other. The pass/fail criterion is the golden ids above; agreement
    // only localises a fault to one rank's exchange.
    for (rows[1..], 1..) |row, index| {
        if (!std.mem.eql(i64, rows[0], row)) {
            std.debug.print(
                "DIAG rank {d} disagrees with rank 0: first difference at {d}\n",
                .{ index, firstIdDifference(rows[0], row) orelse tokens },
            );
        }
    }
    // 3. The expert tier fed the graph: the cold slabs its router selected
    // were fetched and the victims written back.
    var fetched: u64 = 0;
    var written_back: u64 = 0;
    for (&forward.tiers) |*tier| {
        fetched += tier.fetch_bytes;
        written_back += tier.writeback_bytes;
    }
    try std.testing.expect(fetched > 0);

    // 4. The tier's own half, deterministically: a slab that is cold now is
    // fetched on the prefetch stream and is resident afterwards.
    try forward.ranks.ranks[0].context.set_current();
    var cold: ?SlabAddress = null;
    var slot_index: u32 = 0;
    while (slot_index < forward.shard.expertSlabs()) : (slot_index += 1) {
        // The fixture tier's arena *is* the shard, so the plan's slab index is
        // the address it names: the bijection is the shard's divisor.
        const address = SlabAddress.layerMajor(
            slot_index / forward.shard.experts_per_rank,
            slot_index % forward.shard.experts_per_rank,
            forward.shard.experts_per_rank,
        );
        try std.testing.expectEqual(slot_index, address.index());
        if (forward.tiers[0].residentSlot(address) == null) {
            cold = address;
            break;
        } else {
            assert(forward.tiers[0].residentSlot(address) != null);
        }
    }
    const wanted = cold orelse return error.no_cold_slab;
    var moves: [placement.experts_per_rank]Move = undefined;
    const planned = try forward.tiers[0].planLayer(&.{wanted}, moves[0..]);
    try std.testing.expect(planned >= 1);
    const before = forward.tiers[0].fetch_bytes;
    try forward.tiers[0].fetchAndWait(moves[0..planned]);
    try std.testing.expect(forward.tiers[0].residentSlot(wanted) != null);
    try std.testing.expect(forward.tiers[0].fetch_bytes > before);

    // The gate's evidence, printed before anything else runs.
    std.debug.print(
        "multi-rank greedy (4 ranks, 1 hot + 3 host slabs each):\n",
        .{},
    );
    for (ids, 0..) |row, index| {
        std.debug.print("  rank {d}:", .{index});
        for (row) |id| {
            std.debug.print(" {d}", .{id});
        }
        std.debug.print("\n", .{});
    }
    std.debug.print(
        "  golden first {d} ids equal on every rank; tier: {d} B fetched, " ++
            "{d} B written back over {d} ranks\n",
        .{tokens} ++ .{ fetched, written_back, rank_count },
    );

    // 5. Non-vacuity: the exchange is load-bearing. With the peers' slices
    // skipped, every rank keeps only its own rows, so its argmax can only name
    // an id inside its own vocabulary band and no rank reaches the golden.
    for (&rows, 0..) |*row, index| {
        row.* = ids[index][0..];
    }
    forward.sabotage = true;
    try forward.greedy(golden.prompt, tokens, rows);
    forward.sabotage = false;
    var diverged = false;
    for (rows) |row| {
        if (!std.mem.eql(i64, row, golden.ids[0..tokens])) {
            diverged = true;
        } else {
            assert(std.mem.eql(i64, row, golden.ids[0..tokens]));
        }
    }
    try std.testing.expect(diverged);
    std.debug.print("  sabotaged (peers' slices skipped):", .{});
    for (rows) |row| {
        std.debug.print(" [{d} {d} ...]", .{ row[0], row[1] });
    }
    std.debug.print("\n", .{});
}

/// A slab-sized buffer filled with one byte value, for the round-trip test.
var slab_pattern: [slab_bytes]u8 = undefined;

fn slabPattern(value: u8) []const u8 {
    assert(slab_pattern.len > 0);
    assert(value != 0);

    @memset(slab_pattern[0..], value);
    return slab_pattern[0..];
}

fn equalPattern(bytes: []const u8, value: u8) bool {
    assert(bytes.len > 0);
    assert(value != 0);

    for (bytes) |sample| {
        if (sample == value) {
            // The rest of the slab must agree with its first byte.
        } else {
            return false;
        }
    }
    return true;
}

fn readDeviceSlot(tier: *const ExpertTier, device_slot: u32) ![]u8 {
    assert(device_slot < tier.device_slot_count);
    assert(tier.geometry.slab_bytes > 0);

    const staged = try cuda_context.PinnedHostBuffer.allocate(
        tier.geometry.slab_stride_bytes,
    );
    defer staged.free();
    const source = tier.deviceSlot(device_slot);
    try tier.lanes[0].stream.copy_d_to_h(&staged, &source, tier.geometry.slab_bytes);
    try tier.lanes[0].stream.synchronize();
    const bytes = try std.testing.allocator.alloc(u8, tier.geometry.slab_bytes);
    @memcpy(bytes, staged.slice()[0..tier.geometry.slab_bytes]);
    assert(bytes.len == tier.geometry.slab_bytes);
    return bytes;
}
