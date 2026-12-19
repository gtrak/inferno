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
//! **The forward is not here.** This file used to carry a second one,
//! `multi.Forward`: a four-rank walk of the tiny fixture, written to prove the
//! plumbing before `model/loaded.zig` existed and thereafter reachable only
//! from its own test (fan-in 1, 694 lines). Two forwards meant two spellings of
//! the expert tier's address space, and the fixture's walk was one of the two
//! numberings that produced defect `43953a5`. It is deleted; the production
//! walk is `loaded.Model` driving `exec.Model`, and what is left here is the
//! tier it fetches through. The call order the plumbing serves is unchanged:
//! per layer `ExpertTier.planLayer(selected, moves)` on the router result ->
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
    /// the compute stream must wait for. One lane owns `bounce_count`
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
    /// Called **after** `fill` has put those bytes somewhere this process keeps
    /// them (the pinned arena's slot), so the pages it read are no longer the
    /// only copy and their source may release them.
    ///
    /// **Why this exists, in the arena's own first measurement.** The arena
    /// holds *assembled copies of extents the page cache already holds*, so both
    /// copies occupy RAM and the kernel evicts cache pages at random: 8 GiB of
    /// arena at a 262 k forward cost `Cached` 8.6 GB and NVMe reads 38.7 -> 53.3
    /// GB, which turned a 5x exposed-fetch win into a 3 % wall loss. Releasing
    /// the source pages after the assembly makes the arena memory-**neutral** -
    /// the same RAM, holding assembled copies instead of raw ones.
    ///
    /// Null is "the source keeps its own pages": the bounce path, and every
    /// deployment with no arena at all (`INFERNO_RESIDENT_GIB=0`), where
    /// nothing calls this.
    release: ?*const fn (user: *anyopaque, address: SlabAddress) void = null,
};

/// `INFERNO_ARENA_RELEASE=on`: whether an assembled arena slab hands the pages
/// it was read from back to the kernel.
///
/// **Off by default, because it was measured and it loses.** The reasoning that
/// produced it is sound - the arena holds assembled copies of extents the page
/// cache also holds, so both occupy RAM - and the mechanism does what it says:
/// at 8 GiB of arena (775 of the tier's 6,144 slabs a rank) the arm went from
/// 53.3 GB of NVMe reads to **1,644.7 GB** and failed outright, because 87 % of
/// the pages dropped come back on the next forward and there is no level left to
/// serve them but the SSD. The page cache was not wasted RAM; it was the level
/// holding 58 GB of a 68 GB tier. Release is right only for an arena that covers
/// the working set, and this box cannot hold one beside KV, state and the dense
/// path, so the switch keeps the mechanism without making a default nobody chose.
pub fn arenaReleaseEnabled() bool {
    const text = std.posix.getenv("INFERNO_ARENA_RELEASE") orelse return false;
    return std.mem.eql(u8, text, "on");
}

/// `INFERNO_TIER_RESIDENT=on`: size the pinned arena to **cover this rank's
/// whole tier** out of the host RAM the box has, instead of from a GiB knob.
///
/// This is the operationally honest form of the arena. A partial arena loses
/// (measured: 8 GiB cuts exposed fetch 5x and costs 3 % of the wall, because it
/// displaces page-cache pages it then re-reads), and a *covering* arena is a
/// different mechanism: every slab of the tier lives in pinned DRAM, the
/// checkpoint's pages are never read twice, and the release below is correct
/// rather than destructive. The tier is 17.0 GB a rank, 68.0 GB over four; the
/// box has 62 GB of RAM, so a covering arena is a **budget question the box
/// answers**, and the answer is printed.
///
/// A covering arena that does not fit is a refusal, never a silent partial: a
/// partial arena is the mechanism that was measured to lose.
pub fn tierResidentEnabled() bool {
    const text = std.posix.getenv("INFERNO_TIER_RESIDENT") orelse return false;
    return std.mem.eql(u8, text, "on");
}

/// GiB a covering arena needs for `ranks` ranks of `slab_count` slabs: rounded
/// **up**, because a budget that floors to one slab short is a partial arena.
pub fn coveringArenaGib(ranks: u32, slab_count: u32, stride_bytes: u64) u64 {
    assert(ranks > 0);
    assert(slab_count > 0);
    assert(stride_bytes > 0);

    const total = @as(u64, ranks) * @as(u64, slab_count) * stride_bytes;
    const gibs = (total + gib_bytes - 1) / gib_bytes;
    assert(gibs > 0);
    return gibs;
}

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

/// `INFERNO_RESIDENT_GIB`: the pinned DRAM arena, in **GiB of this process's
/// host DRAM**, zero (off) by default.
///
/// It is the same arena `INFERNO_PINNED_SLABS` sizes, stated in the unit an
/// operator budgets in: the box has 62 GB of DDR4 for four ranks and a 132 GB
/// checkpoint mapping whose page cache the arena competes with, so the number
/// that has to be chosen is a byte budget and not a slab count. Deriving the
/// count is where a hand conversion goes wrong - a slab stride is 2,613,248 B, so
/// 37 GiB over four ranks is 3,800 slabs a rank and not the 15,201 a division of
/// the whole budget would suggest - so the derivation is here, once, and it
/// prints what it derived.
///
/// **The budget is the process's, divided by the ranks in it**, because the
/// ranks are threads in one process on one box: a per-rank GiB would be four
/// times the number the operator typed. The division is deliberate and it is
/// the one thing about this flag a reader could get wrong, so
/// `residentSlabsFor` takes it as an argument and the load line prints both
/// sides.
pub const resident_gib_max: u64 = 60;
pub const gib_bytes: u64 = 1 << 30;

pub fn residentGibRequest() error{ResidentGibInvalid}!u64 {
    const text = std.posix.getenv("INFERNO_RESIDENT_GIB") orelse return 0;
    const value = std.fmt.parseInt(u64, text, 10) catch
        return error.ResidentGibInvalid;
    if (value > resident_gib_max) {
        return error.ResidentGibInvalid;
    } else {
        assert(value <= resident_gib_max);
    }
    return value;
}

/// Slabs one rank's share of a **per-process** GiB budget buys: the budget
/// divided by the ranks, floored to whole slab strides, clamped to the tier's
/// own slab count (an arena wider than the tier can only hold the tier) and to
/// `pinned_slabs_max`.
///
/// A nonzero budget that floors to zero slabs is a refusal and not a silent
/// zero: an arena nobody got is a measurement of no arena, reported as one.
pub fn residentSlabsFor(
    gib: u64,
    ranks: u32,
    stride_bytes: u64,
    slab_count: u32,
) error{ResidentGibTooSmall}!u32 {
    assert(stride_bytes > 0);
    assert(ranks > 0);
    assert(slab_count > 0);

    if (gib == 0) {
        return 0;
    } else {
        assert(gib > 0);
    }
    const per_rank_bytes = (gib * gib_bytes) / ranks;
    const slots = per_rank_bytes / stride_bytes;
    if (slots == 0) {
        return error.ResidentGibTooSmall;
    } else {
        assert(slots > 0);
    }
    const tier_bound = @min(slab_count, pinned_slabs_max);
    const bounded = @min(slots, @as(u64, tier_bound));
    assert(bounded > 0 and bounded <= tier_bound);
    return @intCast(bounded);
}

/// Workers one rank's slab assembler runs, and the ceiling on them.
///
/// `SlabSource.fill` is twelve independent extent copies per slab with no
/// dependency between slabs, so the unit of parallelism is the **slab** and
/// never one slab's twelve records: a slab is 2.77 MB (~1 ms), where splitting
/// its records would cost more in dispatch than it saves. Four ranks run
/// concurrently in this process on a 12-core box, so the per-rank count is the
/// cores divided by the ranks; a deployment that separated the ranks would want
/// a different number and must change this constant rather than add a knob.
pub const slab_fill_workers_max: u32 = 4;
pub const slab_fill_workers: u32 = 3;

/// `INFERNO_SLAB_FILL_WORKERS`: how many assembler workers this rank runs, 0
/// meaning "assemble on the calling thread". Unset is the shipped
/// `slab_fill_workers`; the flag exists so the concurrent assembler and the
/// serial one can be measured on the same tree, because a speed-up nobody
/// isolated is a speed-up nobody can attribute. A count past
/// `slab_fill_workers_max` is a refusal.
pub fn slabFillWorkerRequest() error{SlabFillWorkersInvalid}!u32 {
    const text = std.posix.getenv("INFERNO_SLAB_FILL_WORKERS") orelse
        return slab_fill_workers;
    const value = std.fmt.parseInt(u32, text, 10) catch
        return error.SlabFillWorkersInvalid;
    if (value > slab_fill_workers_max) {
        return error.SlabFillWorkersInvalid;
    } else {
        assert(value <= slab_fill_workers_max);
    }
    return value;
}
/// Slabs one fill window reserves before it dispatches: bounded so the pool's
/// scratch is a fixed array rather than an allocation, and wide enough to cover
/// a stream's 64-slab issue and a demand batch in one window.
pub const slab_fill_batch_max: u32 = 64;

/// One cache access: the slot that now holds `address`, and whether this access
/// had to fill it.
pub const PinnedAcquire = struct {
    slot: u32,
    filled: bool,
};

/// One slot a fill window has taken but not yet published: `acquire`'s work
/// split into the part that must be serial (choosing and clearing the victim,
/// waiting for its last reader) and the part that may run on any thread (the
/// assembly memcpy). See `PinnedColdCache.reserve`.
pub const PinnedReservation = struct {
    slot: u32,
    /// What the slot held before this reservation, `SlabAddress.none` if it was
    /// untouched. Kept so a failed fill can put it back.`
    displaced: SlabAddress,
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
    /// **Plain pinned host memory, not a UVA device mapping.** The tier's
    /// assembled images are read by the copy engine through `pinned()`, which
    /// takes the *host* pointer, so the device mapping bought nothing this
    /// structure uses - and it cost the one thing it cannot: a UVA mapping
    /// consumes the card's mapping aperture, and a covering DRAM tier is 9.5 GB
    /// a rank on a 16 GB card. Measured: with `MappedHostBuffer` a 38 GiB arena
    /// loaded and then refused a device call on its first forward.
    buffer: cuda_context.PinnedHostBuffer,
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
        cache.buffer = try cuda_context.PinnedHostBuffer.allocate(arena_bytes);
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
        assert(offset + cache.geometry.slab_bytes <= cache.buffer.bytes);
        const arena = cache.buffer.pointer[0..@intCast(cache.buffer.bytes)];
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

        const held = cache.hold(address);
        if (held != no_slot) {
            return .{ .slot = held, .filled = false };
        } else {
            assert(held == no_slot);
        }
        const reservation = try cache.reserve(address);
        var timer = std.time.Timer.start() catch
            return SwapError.bookkeeping_inconsistent;
        cache.fillReserved(reservation, address) catch |err| {
            cache.release(reservation);
            return err;
        };
        cache.fill_ns += timer.read();
        cache.commit(reservation, address);
        assert(cache.slab_of_slot[reservation.slot] == address);
        return .{ .slot = reservation.slot, .filled = true };
    }

    /// The slot holding `address` and `no_slot` otherwise, **without** counting
    /// an access: a fill window asks whether it has work to do, and that
    /// question is not a hit. If it counted, every slab would be probed twice
    /// per move (once here, once by the copy's `acquire`) and a fully resident
    /// arena would report a rate against a doubled denominator.
    fn peek(cache: *PinnedColdCache, address: SlabAddress) u32 {
        assert(address.inside(cache.geometry.slab_count));
        assert(cache.slot_of_slab.len == cache.geometry.slab_count);

        const held = cache.slot_of_slab[address.index()];
        if (held == no_slot) {
            return no_slot;
        } else {
            assert(held < cache.slot_count);
        }
        assert(cache.slab_of_slot[held] == address);
        return held;
    }

    /// The slot holding `address` and `no_slot` otherwise, touching it as an
    /// access. One hit is one access, which is what `hitRate` divides.
    fn hold(cache: *PinnedColdCache, address: SlabAddress) u32 {
        assert(address.inside(cache.geometry.slab_count));
        assert(cache.slot_of_slab.len == cache.geometry.slab_count);

        const held = cache.slot_of_slab[address.index()];
        if (held == no_slot) {
            return no_slot;
        } else {
            assert(held < cache.slot_count);
        }
        assert(cache.slab_of_slot[held] == address);
        cache.touch(held);
        cache.hits += 1;
        return held;
    }

    /// Takes the slot `address` will be filled into and clears its old
    /// occupant, or returns null when the address is already resident.
    ///
    /// The serial half of a fill: the victim choice is an LRU decision over the
    /// chain and the wait is for the copy that last read the slot, and neither
    /// may run beside another reservation. The assembly itself is not here - it
    /// is `fillReserved`, which may run on any thread - and a reservation is
    /// invisible to `slot_of_slab` until it is committed, so a fill window that
    /// fails part-way leaves no half-published slot.
    pub fn reserve(
        cache: *PinnedColdCache,
        address: SlabAddress,
    ) !PinnedReservation {
        assert(address.inside(cache.geometry.slab_count));
        assert(cache.slot_count > 0);

        // The caller has established the address is not resident (`hold`
        // returns `no_slot`); reserving over a resident slot would drop a live
        // mapping and leave the slab counted twice.
        assert(cache.slot_of_slab[address.index()] == no_slot);
        const slot = cache.takeSlot();
        // Rule: a slot is refilled only after the copy that last read it
        // landed. The victim of an LRU walk was read long ago in the steady
        // state, so this is a no-op there and a real wait only when the cache
        // is smaller than the working set.
        try cache.awaitSlot(slot);
        const displaced = cache.slab_of_slot[slot];
        if (displaced != SlabAddress.none) {
            assert(cache.slot_of_slab[displaced.index()] == slot);
            cache.slot_of_slab[displaced.index()] = no_slot;
            cache.evictions += 1;
            cache.unlink(slot);
        } else {
            assert(cache.used <= cache.slot_count);
        }
        cache.slab_of_slot[slot] = SlabAddress.none;
        assert(cache.slab_of_slot[slot] == SlabAddress.none);
        return .{ .slot = slot, .displaced = displaced };
    }

    /// Assembles `address` into a reserved slot's bytes. Usable from any thread:
    /// the destination is this reservation's own slot and the source is the
    /// checkpoint mapping, which is read-only.
    pub fn fillReserved(
        cache: *PinnedColdCache,
        reservation: PinnedReservation,
        address: SlabAddress,
    ) !void {
        assert(address.inside(cache.geometry.slab_count));
        assert(reservation.slot < cache.slot_count);

        assert(cache.slab_of_slot[reservation.slot] == SlabAddress.none);
        try cache.source.fill(
            cache.source.user,
            address,
            cache.hostBytes(reservation.slot),
        );
        // The arena now holds this slab's bytes, so the pages the assembler
        // read are a second copy: the source drops them here, while they are
        // the pages this thread just touched. An eviction does **not** re-advise
        // - a slab that leaves the arena is read again from wherever the source
        // put it, and that is the fault-back the release is buying.
        if (cache.source.release) |drop| drop(cache.source.user, address);
    }

    /// Publishes a filled reservation: the address is resident from here and the
    /// slot is the most recently used one.
    pub fn commit(
        cache: *PinnedColdCache,
        reservation: PinnedReservation,
        address: SlabAddress,
    ) void {
        assert(address.inside(cache.geometry.slab_count));
        assert(reservation.slot < cache.slot_count);

        assert(cache.slab_of_slot[reservation.slot] == SlabAddress.none);
        assert(cache.slot_of_slab[address.index()] == no_slot);
        cache.slab_of_slot[reservation.slot] = address;
        cache.slot_of_slab[address.index()] = reservation.slot;
        cache.pushHead(reservation.slot);
        cache.misses += 1;
        assert(cache.slab_of_slot[reservation.slot] == address);
    }

    /// Undoes a reservation whose fill failed: the displaced slab is resident
    /// again where it was, and a slot taken for the first time is returned to
    /// the untouched region so the next fill uses it rather than leaking it.
    /// Only a failed assembly reaches this, and a failed assembly fails the
    /// forward.
    fn release(cache: *PinnedColdCache, reservation: PinnedReservation) void {
        assert(reservation.slot < cache.slot_count);
        assert(cache.slab_of_slot[reservation.slot] == SlabAddress.none);

        if (reservation.displaced != SlabAddress.none) {
            assert(cache.slot_of_slab[reservation.displaced.index()] == no_slot);
            cache.slab_of_slot[reservation.slot] = reservation.displaced;
            cache.slot_of_slab[reservation.displaced.index()] = reservation.slot;
            cache.pushHead(reservation.slot);
            cache.evictions -= 1;
        } else if (cache.used > 0 and cache.used - 1 == reservation.slot) {
            cache.used -= 1;
        } else {
            assert(cache.used == cache.slot_count);
        }
    }

    /// Fills every one of `addresses` that is not resident, **assembling them
    /// concurrently across slabs** when a pool is running and serially when it
    /// is not.
    ///
    /// This is the difference between paying the assembly once per slab and
    /// paying it once per slab per walk: the reservation is serial (one LRU
    /// decision each, in caller order), the fill is not, and the commit is in
    /// reservation order so the hit rate a caller then observes is independent
    /// of which worker finished first.
    ///
    /// Windows are `slab_fill_batch_max` wide and a window is fully committed
    /// before the next reserves, so no slot is ever reserved twice in one call.
    /// An address repeated inside a window is skipped the second time: the
    /// second reservation would take a second slot for one slab.
    pub fn prefill(
        cache: *PinnedColdCache,
        addresses: []const SlabAddress,
        pool: ?*SlabFillPool,
    ) !void {
        assert(cache.slot_count > 0);
        assert(addresses.len <= std.math.maxInt(u32));

        // A window never reserves more slabs than the cache has slots: past
        // that point `takeSlot` would be asked for a victim from an empty chain,
        // because every slot is already reserved and unchained by this window.
        // A batch wider than the arena therefore takes several windows, each of
        // which evicts the last.
        const window_max: usize = @min(slab_fill_batch_max, cache.slot_count);
        assert(window_max > 0);
        var window: usize = 0;
        while (window < addresses.len) {
            const remaining = addresses.len - window;
            const width: usize = @min(remaining, window_max);
            assert(width > 0);
            try cache.prefillWindow(addresses[window..][0..width], pool);
            window += width;
        }
        assert(window == addresses.len);
    }

    /// One window: reserve serially, fill (concurrently when a pool is running),
    /// commit in reservation order. `reservations[i]` is the slot `pending[i]`
    /// is assembled into, which is why the two arrays are kept side by side - a
    /// slot number is not an address, and reading one as the other is how a slab
    /// gets filled with another expert's weights.
    fn prefillWindow(
        cache: *PinnedColdCache,
        addresses: []const SlabAddress,
        pool: ?*SlabFillPool,
    ) !void {
        assert(addresses.len > 0);
        assert(addresses.len <= slab_fill_batch_max);

        var pending: [slab_fill_batch_max]SlabAddress = undefined;
        var reservations: [slab_fill_batch_max]PinnedReservation = undefined;
        var width: u32 = 0;
        for (addresses, 0..) |address, index| {
            assert(address.inside(cache.geometry.slab_count));
            if (repeatedBefore(addresses[0..index], address)) continue;
            if (cache.peek(address) != no_slot) continue;
            const reservation = try cache.reserve(address);
            assert(width < slab_fill_batch_max);
            pending[width] = address;
            reservations[width] = reservation;
            width += 1;
        }
        if (width == 0) return;
        assert(width <= slab_fill_batch_max);
        var timer = std.time.Timer.start() catch
            return SwapError.bookkeeping_inconsistent;
        if (pool) |slab_pool| {
            slab_pool.fill(cache, pending[0..width], reservations[0..width]) catch |err| {
                cache.fill_ns += timer.read();
                cache.releaseAll(reservations[0..width]);
                return err;
            };
        } else {
            var at: u32 = 0;
            while (at < width) : (at += 1) {
                cache.fillReserved(reservations[at], pending[at]) catch |err| {
                    while (at < width) : (at += 1) {
                        cache.release(reservations[at]);
                    }
                    cache.fill_ns += timer.read();
                    return err;
                };
            }
        }
        cache.fill_ns += timer.read();
        var committed: u32 = 0;
        while (committed < width) : (committed += 1) {
            cache.commit(reservations[committed], pending[committed]);
        }
        assert(committed == width);
    }

    /// Releases a window's reservations after a failed fill, in reverse order so
    /// a slot taken from the untouched region is given back last.
    fn releaseAll(cache: *PinnedColdCache, reservations: []const PinnedReservation) void {
        assert(reservations.len > 0);
        assert(reservations.len <= slab_fill_batch_max);

        var at = reservations.len;
        while (at > 0) {
            at -= 1;
            cache.release(reservations[at]);
        }
    }

    /// Whether `address` already appears in `earlier`: a duplicate inside one
    /// window would take a second slot for one slab and leak the first.
    fn repeatedBefore(earlier: []const SlabAddress, address: SlabAddress) bool {
        assert(earlier.len <= slab_fill_batch_max);
        assert(address != SlabAddress.none);

        for (earlier) |seen| {
            if (seen.index() == address.index()) return true;
        }
        return false;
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

/// The slab assembler's worker pool: fixed threads, one fill window at a time,
/// every worker taking slabs from a shared cursor.
///
/// **What it is for.** `SlabSource.fill` runs at 2.84 GB/s on one thread, and a
/// streamed walk's assembly is 86 % of its forward (`stream-regime-b.md` §3).
/// The work is twelve independent extent copies per slab with no dependency
/// between slabs, so one thread is leaving eleven of this box's twelve cores
/// idle. This pool is the eleven, applied at the only granularity that scales:
/// whole slabs, so each job is a ~1 ms memcpy of 2.77 MB.
///
/// **Why it cannot deadlock against the fill path.** The GPU-facing half of a
/// fill - choosing the victim and waiting for the copy that last read the slot
/// (`PinnedColdCache.reserve`) - runs on the **dispatching** thread and has
/// already finished for every slot in the window before a worker is woken. A
/// worker therefore only ever runs the host memcpy, never waits on a copy, and
/// so cannot be blocked on a job queued behind it. The dispatching thread waits
/// only for workers that are already filling.
///
/// **Bounded by construction:** a window is at most `slab_fill_batch_max`
/// slabs, the job tables are fixed arrays in this struct, and nothing is
/// allocated after `create`.
pub const SlabFillPool = struct {
    workers: [slab_fill_workers_max]std.Thread = undefined,
    worker_count: u32,
    mutex: std.Thread.Mutex = .{},
    start: std.Thread.Condition = .{},
    done: std.Thread.Condition = .{},
    epoch: u64 = 0,
    finished: u32 = 0,
    stopped: bool = false,
    /// The next job's index: shared, so a slow slab does not idle the others.
    cursor: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    /// Fills that failed. A window with any failure is reported to the
    /// dispatcher as one error after every worker has left the window, so a
    /// partial window is never published.
    failures: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    /// The window being filled: `pending[i]` is assembled into slot `slots[i]`.
    /// Written by the dispatching thread before the epoch is published.
    pending: [slab_fill_batch_max]SlabAddress =
        [_]SlabAddress{SlabAddress.none} ** slab_fill_batch_max,
    slots: [slab_fill_batch_max]u32 = [_]u32{no_slot} ** slab_fill_batch_max,
    width: u32 = 0,
    /// The cache this window belongs to, for the duration of one `fill` call.
    /// The pool is heap allocated and outlived by the cache, which is the
    /// order `ExpertTier.deinit` destroys them in.
    cache: ?*PinnedColdCache = null,

    /// Starts `worker_count` workers. Heap allocated, because the workers hold a
    /// pointer to it: a pool that moved would leave them writing to freed
    /// memory.
    pub fn create(
        allocator: std.mem.Allocator,
        worker_count: u32,
    ) !*SlabFillPool {
        assert(worker_count > 0);
        assert(worker_count <= slab_fill_workers_max);

        const pool = try allocator.create(SlabFillPool);
        errdefer allocator.destroy(pool);
        pool.* = .{ .worker_count = 0 };
        while (pool.worker_count < worker_count) {
            pool.workers[pool.worker_count] = try std.Thread.spawn(
                .{},
                worker,
                .{pool},
            );
            pool.worker_count += 1;
        }
        assert(pool.worker_count == worker_count);
        return pool;
    }

    pub fn destroy(pool: *SlabFillPool, allocator: std.mem.Allocator) void {
        assert(pool.worker_count > 0);
        assert(pool.stopped == false);

        const count = pool.worker_count;
        pool.mutex.lock();
        pool.stopped = true;
        pool.start.broadcast();
        pool.mutex.unlock();
        for (pool.workers[0..count]) |handle| {
            handle.join();
        }
        allocator.destroy(pool);
    }

    /// Assembles a window: `pending[i]` into `reservations[i]`'s slot, on up to
    /// `worker_count` threads. Returns after every job has been attempted, and
    /// returns an error if any of them failed - never a half-filled window that
    /// the caller would publish as resident.
    pub fn fill(
        pool: *SlabFillPool,
        cache: *PinnedColdCache,
        pending: []const SlabAddress,
        reservations: []const PinnedReservation,
    ) !void {
        assert(pending.len > 0);
        assert(pending.len == reservations.len);
        assert(pending.len <= slab_fill_batch_max);

        if (pending.len == 1) {
            // One slab is not worth three wakeups: the dispatching thread's own
            // memcpy is the whole of it.
            return cache.fillReserved(reservations[0], pending[0]);
        } else {
            assert(pending.len > 1);
        }
        pool.mutex.lock();
        var at: usize = 0;
        while (at < pending.len) : (at += 1) {
            pool.pending[at] = pending[at];
            pool.slots[at] = reservations[at].slot;
        }
        pool.width = @intCast(pending.len);
        pool.cache = cache;
        pool.cursor.store(0, .monotonic);
        pool.failures.store(0, .monotonic);
        pool.finished = 0;
        pool.epoch +%= 1;
        pool.start.broadcast();
        while (pool.finished < pool.worker_count) {
            pool.done.wait(&pool.mutex);
        }
        const failed = pool.failures.load(.monotonic);
        pool.cache = null;
        pool.width = 0;
        pool.mutex.unlock();
        if (failed > 0) {
            return SwapError.slab_not_loaded;
        } else {
            assert(failed == 0);
        }
    }

    /// One worker: waits for a window, fills from the shared cursor until it is
    /// empty, then reports itself finished. It holds the mutex only around the
    /// two condition variables' own state, never across a fill.
    ///
    /// `seen` is the epoch **this** worker has already taken, and it is a local
    /// for a reason: a worker that compared the published epoch against a fresh
    /// read of it treated a window published before it reached the wait as one
    /// it had already served, slept through the broadcast, and never counted
    /// itself `finished`. That is the quad-rank deadlock of 2026-12-12, and it
    /// is deterministic in `a fill window assembles concurrently`: `create`
    /// spawns the workers and returns, then `fill` bumps `epoch` to 1 and
    /// broadcasts while the workers are still starting, so none of them sees
    /// the wake-up - `fill` waits on `done` for three completions, all three
    /// workers wait on `start` for an epoch that already happened, and the
    /// process sits on two futexes with no device busy and no CPU time burned.
    /// `GatherPool` in `kernels/ple.zig` has the same protocol with the same
    /// local; this is that shape.
    fn worker(pool: *SlabFillPool) void {
        assert(pool.worker_count > 0);
        assert(pool.width <= slab_fill_batch_max);

        var seen: u64 = 0;
        while (true) {
            pool.mutex.lock();
            while (!pool.stopped and pool.epoch == seen) {
                pool.start.wait(&pool.mutex);
            }
            const stopped = pool.stopped;
            seen = pool.epoch;
            pool.mutex.unlock();
            if (stopped) return;
            fillWindow(pool);
            pool.mutex.lock();
            pool.finished += 1;
            pool.done.signal();
            pool.mutex.unlock();
        }
    }

    /// The shared-cursor loop: each worker claims the next index and assembles
    /// that slab, so eleven workers on a window of eleven slabs do eleven
    /// memcpys at once rather than one each per round.
    fn fillWindow(pool: *SlabFillPool) void {
        assert(pool.width > 0);
        assert(pool.cache != null);

        const cache = pool.cache.?;
        const width = pool.width;
        assert(width <= slab_fill_batch_max);
        while (true) {
            const index = pool.cursor.fetchAdd(1, .monotonic);
            if (index >= width) return;
            assert(index < slab_fill_batch_max);
            const address = pool.pending[index];
            const reservation = PinnedReservation{
                .slot = pool.slots[index],
                .displaced = SlabAddress.none,
            };
            cache.fillReserved(reservation, address) catch {
                _ = pool.failures.fetchAdd(1, .monotonic);
            };
        }
    }
};

/// Chain slots a mass eviction examines before it takes the LRU tail. A pool is
/// thousands of slots, so an unbounded walk would be a scan per eviction; the
/// bound keeps the policy's host cost inside a batch's own budget, and the
/// fallback is the recency decision rather than a wrong one.
pub const weight_probe_default: u32 = 512;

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
    /// **Measured route mass per slab** (`INFERNO_EVICT_POLICY=mass`), or empty
    /// for pure recency. A pin is capacity and a weight is a *choice*: the pool
    /// stays the same size, and the victim is the least recently used resident
    /// slab that the measurement says is worth less than the one being fetched.
    weight: []const u32,
    /// Chain slots a mass eviction may examine before it gives up and takes the
    /// tail: the policy's cost is bounded by construction, not by luck.
    weight_probe_max: u32,
    /// Evictions that displaced a slab of lower measured mass, and those that
    /// found none in the probe window and took the LRU tail instead.
    mass_evictions: u64,
    mass_fallbacks: u64,
    /// Chain slots examined by the mass walk, so its cost is a number rather
    /// than an assumption.
    mass_probes: u64,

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
        set.weight = &.{};
        set.weight_probe_max = weight_probe_default;
        set.mass_evictions = 0;
        set.mass_fallbacks = 0;
        set.mass_probes = 0;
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

    /// Installs a measured route mass per slab: the pool keeps its size and its
    /// chain, and only the **choice** of victim changes (`victimSlot`). An empty
    /// slice is the recency policy this tree has always run.
    pub fn setWeights(set: *SwapSet, weight: []const u32) void {
        assert(set.geometry.slab_count > 0);
        assert(weight.len == 0 or weight.len == set.geometry.slab_count);

        set.weight = weight;
        assert(set.weight.len == 0 or set.weight.len == set.geometry.slab_count);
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
        // The incoming slab's measured mass, or zero when no weights are
        // installed: `victimSlot` takes the recency path then and never reads it.
        const incoming = if (set.weight.len == 0) 0 else set.weight[slab];
        const device_slot = set.victimSlot(incoming);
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
    /// The pool slot a fetch displaces. **Capacity is not the variable here**:
    /// the pool holds what it holds, and this decides which slab leaves it.
    ///
    /// With no weights it is the LRU tail (and I-087's route window, when that
    /// is switched on). With measured route mass it is the least recently used
    /// resident slab whose mass is **below `incoming`'s**: a slab the router
    /// keeps selecting is never displaced for one it rarely selects, and a rare
    /// slab preferred over a popular one is exactly the thrash a flat routing
    /// distribution produces. The walk is bounded by `weight_probe_max`; a fetch
    /// that finds no cheaper victim within the window takes the LRU tail, which
    /// is the recency decision unchanged.
    fn victimSlot(set: *SwapSet, incoming: u32) u32 {
        assert(set.tail < set.slab_of_device_slot.len);
        assert(set.slab_of_device_slot[set.tail] != SlabAddress.none);

        if (set.weight.len > 0) {
            assert(set.weight.len == set.geometry.slab_count);
            return set.massVictim(incoming);
        } else {
            assert(set.weight.len == 0);
        }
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

    /// `victimSlot`'s mass policy: the least recently used resident slab the
    /// measurement ranks below `incoming`.
    fn massVictim(set: *SwapSet, incoming: u32) u32 {
        assert(set.weight.len == set.geometry.slab_count);
        assert(set.tail >= set.hot_slot_count);

        var cursor = set.tail;
        var probes: u32 = 0;
        while (cursor != no_slot and probes < set.weight_probe_max) : (probes += 1) {
            assert(cursor >= set.hot_slot_count);
            assert(cursor < set.slab_of_device_slot.len);
            const slab = set.slab_of_device_slot[cursor];
            assert(slab != SlabAddress.none);
            const mass = set.weight[slab.index()];
            if (mass < incoming) {
                set.mass_probes += probes + 1;
                set.mass_evictions += 1;
                return cursor;
            } else {
                assert(mass >= incoming);
                cursor = set.previous[cursor];
            }
        }
        set.mass_probes += probes;
        set.mass_fallbacks += 1;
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
///
/// This is the **shipped** depth (`ExpertTier.bounce_count` defaults to it) and
/// it is what a ring of one batch needs: `lane_count * bounces_per_lane` = 8
/// copies in flight is already past the 4 lanes' own 6.56 GB/s ceiling. A
/// deeper ring is a deeper *lookahead* (see `prefetchRingDepth`) and needs more
/// bounces, because the host may not refill a bounce until the copy that read it
/// landed (`prefetch`'s Rule 1) — the bounce count, not the slot count, is what
/// caps how far ahead the copy engine can be queued.
pub const bounces_per_lane: usize = 2;

/// Pinned bounces one lane may own when the prefetch ring asks for a deeper
/// lookahead: `prefetch_ring_depth_max / lane_count`. A bounce is one slab of
/// pinned host memory (2.76 MB on this checkpoint), so the two derived rungs
/// cost 16 bounces a lane = 177 MB pinned for a 64-slab ring and 32 a lane =
/// 353 MB for a 128-slab one, across the four lanes. **The ring's depth is
/// bought in host RAM, not in VRAM**: the destinations are pool slots the walk
/// already owns, and what the depth adds is staging to fill them from.
pub const bounces_per_lane_max: usize = 32;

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
    ///
    /// `tier.bounce_count` entries, allocated at init: the shipped 2, or the
    /// prefetch ring's deeper lookahead
    /// (`lane_count * bounce_count` copies in flight).
    bounces: []cuda_context.MappedHostBuffer,
    stream: cuda_context.Stream,
    /// Whether `deinit` destroys `stream`: lane 0 may be the caller's queue
    /// (`initOn`/`initOnArena` take one), the rest are the tier's.
    owns_stream: bool,
    landed: []cuda_context.Event,
};

/// One fetch-pool device slot's read state: whether the compute stream has
/// read the slot since the last refill (its marker is armed on the tier's one
/// `read_marker`), and whether it has ever been written. `prefetch` waits the
/// marker before it overwrites an armed slot (`RefillOrder.slot_read`); a slot
/// with no record has never been read on the compute stream, so it has no
/// reader to wait for.
const SlotRead = struct {
    armed: bool,
    /// Whether `prefetch` has ever written into this slot. A stream's ring
    /// comes round again every walk, so `displaced_slab == none` stops being a
    /// proof that the slot holds nothing: on the second walk the ring's first
    /// slots still hold the previous walk's last slabs, and they may still have
    /// queued readers. `written` is what `refillOrder` reads there instead.
    written: bool,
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

/// `INFERNO_EVICT_POLICY`: which resident slab a fetch displaces.
///
/// `mass` (**the default from 2026-12-14**) is `SwapSet.setWeights`'s measured
/// rule: the least recently used resident slab whose route mass is below the
/// fetched slab's - the peer engine's own placement rule (`expert_source.cpp`:
/// "the expert profile, hottest first", placed by rank under a budget). It is a
/// *choice* inside the same pool - the capacity a rank holds does not move -
/// which is what makes it a policy rather than a knob.
///
/// **Why the default moved.** The same tree, shape, pool and routing measured
/// **1,842** cold fetches under `mass` and **8,073** under `recency` in one
/// night, which is 22.32 GB against 5.58 GB over the link and **910 ms of wall**
/// (10,059.9 against ~9,150). The losses were never attributable: the ledger's
/// shipped numbers were all taken on `mass` ("the flag every challenger must
/// use"), and every arm that omitted it silently ran a different engine. A
/// miss count that doubles on a policy the operator cannot see is not a
/// property of the hardware, and it is not a number anyone can reproduce.
///
/// The weight array is the named offline profile when `INFERNO_ROUTE_PROFILE`
/// gives one and this process's own route counts otherwise.
///
/// `recency` remains the A/B arm ("every number before this arm").
pub const EvictionPolicy = enum { recency, mass };

/// The one reader of `INFERNO_EVICT_POLICY`. A malformed value is a refusal: an
/// input that silently falls back to a default is a measurement of the default.
pub fn evictionPolicy() !EvictionPolicy {
    const text = std.posix.getenv("INFERNO_EVICT_POLICY") orelse return .mass;
    if (std.mem.eql(u8, text, "recency")) {
        return .recency;
    } else if (std.mem.eql(u8, text, "mass")) {
        return .mass;
    } else {
        return error.EvictionPolicyInvalid;
    }
}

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

/// `INFERNO_PREFETCH_RING`: the expert-blob prefetch ring's depth in **slab
/// slots**, i.e. how many slabs of the walk's own route may be in flight or
/// landed ahead of the batch the compute stream is on.
///
/// **Why depth and not capacity.** The fetch is asked for a batch at a time
/// (`capacity` = min(pool, top_k) = 10 experts), so the copy engine has work
/// only for the batch the walk is about to multiply: at the 262,144-context arm
/// the wall stage's 1.94 s slice was 1.52 s of waiting on one rank's expert
/// copies, and the walk's own lap on that rank (1.69 s) is that fetch. Basalt's
/// engine answers the same shape by *not* depending on residency past
/// `kDeepRingTokens` and streaming whole expert blobs through a 256/384-slot
/// ring; the ring, not the pool, is what keeps their copy engine busy
/// (`src/models/qwen4exp/prefill/common.hpp`, their own comment: *"the copy
/// engine stops until the layer's experts start, and their walk then waits for
/// the layer's last copies"*).
///
/// **Derived from the chunk, not pinned.** Theirs is 256 below `kDeepRingTokens`
/// and 384 from it on; ours starts two rungs lower (64 and 128) because the
/// wire here is 6.56 GB/s over one bifurcated x16 and the lookahead has to be
/// earned, not borrowed. `exact` is the measurement arm: the depth-vs-wait-vs-
/// t/s curve is how the derivation below gets replaced by a measured knee.
/// Unset or `off` is the shipped path, byte for byte.
pub const PrefetchRing = union(enum) {
    /// No ring: `prefetch` is the batch-at-a-time pipeline it has always been.
    off,
    /// The depth derived from the chunk (`prefetchRingDepth`).
    derived,
    /// An exact depth, in slabs: the measurement arm.
    exact: u32,
};

/// The widest ring this tier can carry: `lane_count * bounces_per_lane_max`,
/// which is every bounce it can allocate. A deeper ring is not a bigger depth,
/// it is a different pipeline (a second copy stream per lane).
pub const prefetch_ring_depth_max: u32 =
    @as(u32, @intCast(lane_count * bounces_per_lane_max));

/// The chunk from which a layer's attention half outlasts what a three-batch
/// ring can hold: basalt's own `kDeepRingTokens`, kept as the rung boundary so
/// the two engines' derivations can be compared at the same place.
pub const deep_ring_tokens: u32 = 16_384;

/// The depth `derived` asks for: 64 slabs below `deep_ring_tokens`, 128 from it
/// on. Two rungs, because that is the shape a derivation has to have before a
/// measurement replaces it - and because 64 is 2.5 batches of one token's route
/// while 128 is 12.8, i.e. the deeper rung is the one a long chunk's layer can
/// actually use.
pub fn prefetchRingDepth(request: PrefetchRing, chunk_tokens: u32) u32 {
    assert(chunk_tokens > 0);

    const depth: u32 = switch (request) {
        .off => 0,
        .derived => if (chunk_tokens >= deep_ring_tokens)
            @as(u32, 128)
        else
            @as(u32, 64),
        .exact => |slabs| slabs,
    };
    assert(depth <= prefetch_ring_depth_max);
    return depth;
}

/// The one reader of `INFERNO_PREFETCH_RING`. A malformed value is a refusal,
/// never a silent default: an input that falls back to a default is a
/// measurement of the default.
pub fn prefetchRingRequest() error{PrefetchRingInvalid}!PrefetchRing {
    const text = std.posix.getenv("INFERNO_PREFETCH_RING") orelse
        return .off;
    if (std.mem.eql(u8, text, "off")) {
        return .off;
    } else if (std.mem.eql(u8, text, "derived")) {
        return .derived;
    } else {
        assert(!std.mem.eql(u8, text, "derived"));
    }
    const value = std.fmt.parseInt(u32, text, 10) catch
        return error.PrefetchRingInvalid;
    if (value == 0 or value > prefetch_ring_depth_max) {
        return error.PrefetchRingInvalid;
    } else {
        assert(value > 0 and value <= prefetch_ring_depth_max);
    }
    return .{ .exact = value };
}

/// `INFERNO_EXPERT_STREAM=on`: **the whole tier streams, deterministically,
/// every walk, with no residency policy at all.**
///
/// **The measurement this exists for.** A 16,384-token chunk routes every one of
/// a rank's experts in every one of its layers, so the working set of one walk
/// is the entire expert tier per rank (~17.6 GB) - and a working set that *is*
/// the tier leaves a cache nothing to hold. That is why hot/pool/LRU/mass
/// eviction all measured inside their own noise, and why the demand path's
/// fetch count is not a property of the workload: at 262,144 context a rank
/// fetched **12,752 slabs in one 4,096-walk forward, twice the tier**, because
/// whatever the pool evicted was needed again before the tier came round.
///
/// **What this is instead.** Fixed order (layer, then expert), every slab of the
/// rank's tier copied once per walk, into one deterministic ring of every device
/// slot the tier owns - hot region included - and consumed in the walk's own
/// route order, which is ascending expert index (`planRoutedPairs` groups a
/// layer's pairs that way). The slot a slab lands in is arithmetic
/// (`streamSlot`), the slab a slot displaces is arithmetic (`streamDisplaced`),
/// and the copies are issued a fixed window ahead of the walk (`streamAhead`).
/// **There is no victim, no hit, no miss, no hot set and no pool sizing left on
/// the path**, which is the point: those were the four things measured at
/// +/-0.5 %, and they are removed rather than improved.
///
/// **What it costs and what it must prove.** It moves strictly more bytes than a
/// demand path that keeps part of the tier resident - 17.6 GB per walk against
/// whatever the demand path's residency saved - so it can only win if the copies
/// stay behind the compute, i.e. if `fetch_exposed_ns` goes to zero. Byte
/// identity is the gate: a stream changes *when* a slab arrives, never what it
/// holds, so `ROW-DIGEST` must be unchanged with this on.
///
/// **Executed on 2026-12-10, byte-identical, and refused by its own assembler.**
/// The stream runs: `host/tests/real_determinism` reproduces `ROW-DIGEST`
/// `fcb9ded94cf95932` at chunk 4,096 and `3817c4a7752d9132` at 16,384 with this
/// on, so a stream does change only *when* a slab arrives. Three defects stood
/// in the way of that first run, all of them a ledger written for one supply
/// mechanism and read by two: the window assertion above (a gap fill legally
/// reaches past the window), the walk restart (which re-issued over the
/// previous walk's stale entries) and `TierProvider.deinit` (which freed the
/// table a stream allocates only when `ring_depth > 0`).
///
/// **What it actually costs is the host, not the link.** A streamed walk sets
/// `host_slot = no_slot` on every move, so every slab is re-assembled from the
/// checkpoint mapping by `SlabSource.fill` (twelve memcpys and a padding fill)
/// on *every* walk instead of once per cold slab. Measured at chunk 4,096,
/// 24,576 slabs = **68.0 GB per walk** (`INFERNO_FETCH_AUDIT=1`):
///
/// ```text
/// layer fetch total: span 25.48 s = precopy 1.22 + copy 24.25
///                    exposed 0.62 s (the copy on the wire; 2.2 % of the forward)
///                    assembly 23.90 s, issue 0.13 s;  forward 27.84 s
/// ```
///
/// **Assembly is 86 % of the forward at 2.84 GB/s, and the copy is hidden behind
/// it.** So the mechanism trades a fetch term that is already overlapped (9.4 %
/// of the wall at 262 k, 6.76 GB/s, exposed 1.84 s) for a host term four times
/// its size that the pipeline cannot hide, because it is the same host thread
/// that has to keep the walks fed. Per rank in a layer split that is 17.0 GB a
/// walk = ~6 s of assembly; at walk 4,096 a chunk is four such walks.
///
/// The consequence is measurable and it is why this is still off: at 262,144
/// context in a layer split the streamed arm cannot finish a forward - the cold
/// prefix and first warm-up exceed the layer split's 30 s rendezvous
/// (`collective.zig`'s `timeout_ns`) and return `error.stage_timeout`, which
/// `perfbench` reports as a refused forward. Nothing asserts; the walk is simply
/// slower than the pipeline's own watchdog.
///
/// **What a stream would need to pay** is an assembly-free source for the whole
/// tier: the pinned host cold cache (`tier.cache`, `INFERNO_COLD_CACHE`) makes
/// `prefetch` copy from pinned memory instead of the mapping, and it is the only
/// path that removes the memcpy. It needs 17.0 GB per rank resident, which does
/// not fit beside the 262 k state carve on this box (60 GB of DRAM for four
/// ranks), so it would have to be partial - and then assembly is paid only for
/// the part off it. Until that exists the demand path's pool is the assembler,
/// and the stream moves strictly more bytes than it on three of the four ranks.
///
///
/// Unset or `off` is the shipped path, byte for byte; a malformed value is a
/// refusal, never a silent default.
pub fn streamRequest() error{ExpertStreamInvalid}!bool {
    const text = std.posix.getenv("INFERNO_EXPERT_STREAM") orelse return false;
    if (std.mem.eql(u8, text, "on")) {
        return true;
    } else if (std.mem.eql(u8, text, "off")) {
        return false;
    } else {
        return error.ExpertStreamInvalid;
    }
}

/// Slabs of lookahead a stream keeps in flight: how far the copy engine may run
/// ahead of the walk's own route.
///
/// **Derived, not tuned.** A walk consumes one batch of `min(pool, top_k)` = 10
/// experts per MoE batch, and a batch of a 4,096-token walk is ~31 ms of device
/// time while its 10 copies are ~4.2 ms of wire, so a window of two batches
/// would already leave the copies one batch of compute to land in. 64 slabs is
/// six batches: with the wire at 6.62 GB/s a full window is 27 ms, i.e. under
/// one batch, so the copies are never the term the walk waits on as long as the
/// host refills the window once per batch. It is the window and not the depth of
/// the ring that decides this - the ring itself is the whole device tier, so its
/// reuse distance is thousands of slabs and never binds.
pub const stream_window_slabs: u32 = 64;

/// Pinned bounces a lane owns in a stream: enough for the window to be in flight
/// with a gap, so a bounce is reused strictly after the walk has asked for the
/// slab it last carried (`prefetch`'s Rule 1 and the per-slab wait in
/// `loaded.zig`'s `awaitPending`). A bounce is reused every
/// `lane_count * bounce` copies, which is `1.5 * stream_window_slabs`.
pub fn streamBounceCount() usize {
    const in_flight = @as(usize, stream_window_slabs) * 3 / 2;
    const per_lane = (in_flight + lane_count - 1) / lane_count;
    const bounces = if (per_lane < bounces_per_lane)
        bounces_per_lane
    else
        per_lane;
    assert(bounces >= bounces_per_lane);
    return @min(bounces, bounces_per_lane_max);
}

/// The ring position of a slab: **the slab's own index modulo the ring's
/// width.** Pure arithmetic, and that is the point - the position a streamed
/// slab lands in is not a decision, so it cannot be tuned, measured as a policy
/// or invalidated by the next change.
pub fn streamSlotOf(slab: u32, stream_slots: u32) u32 {
    assert(stream_slots > 0);
    assert(slab != std.math.maxInt(u32));

    const slot = slab % stream_slots;
    assert(slot < stream_slots);
    return slot;
}

/// The slab a stream's copy of `slab` displaces: the one `stream_slots`
/// positions before it in the walk's order (layer, then expert), or
/// `SlabAddress.none` on the ring's first pass. `owners` is the tier's experts
/// per layer, which is the divisor its address space is numbered by.
pub fn streamDisplacedOf(slab: u32, stream_slots: u32, owners: u32) SlabAddress {
    assert(stream_slots > 0);
    assert(owners > 0);
    assert(slab != std.math.maxInt(u32));

    if (slab < stream_slots) {
        return SlabAddress.none;
    } else {
        assert(slab >= stream_slots);
    }
    const previous = slab - stream_slots;
    // Rebuilt through the type's one constructor rather than an integer cast:
    // the tier's space is layer-major over the experts this rank owns, so the
    // index `stream_slots` back is that (layer, expert) pair.
    const displaced = SlabAddress.layerMajor(previous / owners, previous % owners, owners);
    assert(displaced.index() == previous);
    return displaced;
}

/// Pinned bounces a lane must own to carry a ring of `ring_depth` slabs: the
/// host may not refill a bounce until the copy that read it landed
/// (`prefetch`'s Rule 1), so the bounce count - not the slot count - is what
/// caps how far ahead of the walk the copies can be queued.
///
/// `ring_depth == 0` is the shipped two bounces a lane (eight copies in
/// flight), which is what every number before the ring was measured on.
pub fn bounceCountFor(ring_depth: u32) usize {
    assert(ring_depth <= prefetch_ring_depth_max);

    if (ring_depth == 0) return bounces_per_lane;
    const needed = (@as(usize, ring_depth) + lane_count - 1) / lane_count;
    const bounces = if (needed < bounces_per_lane) bounces_per_lane else needed;
    assert(bounces >= bounces_per_lane);
    return @min(bounces, bounces_per_lane_max);
}

/// One forward's route-window counters (I-087), all read from the swap set so
/// they are the policy's own arithmetic and not a reconstruction.
/// `evictions_in_window + evictions_out_of_window` is every eviction the
/// forward planned, and `hits + misses` is every slab its routes named.
/// The arena's cumulative counters at one instant. `forwardCache` differences
/// the live ones against these, which is how a cumulative store reports one
/// forward's hit rate.
pub const CacheMarks = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    fill_ns: u64 = 0,
};

/// One forward's view of the pinned DRAM arena: hits and misses differenced
/// against the marks `beginFetchAttribution` left, and the fill time it paid.
///
/// Cumulative counters are the wrong shape for the question the arena answers -
/// "is the tier resident yet" - because a store that outlives the forward reads
/// as a 100 % hit rate from the second chunk on whether or not it is working.
/// Per forward, the hit rate is the residency and the fill time is the price of
/// the first touch, and a curve over chunks is both of them in order.
pub const CacheWindow = struct {
    slots: u32,
    stride_bytes: u64,
    arena_bytes: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    fill_ns: u64,

    pub fn hitRate(self: CacheWindow) f64 {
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
    /// Whether this tier is a **stream** (`INFERNO_EXPERT_STREAM`): every slab
    /// of the rank's tier is copied every walk, in fixed (layer, expert) order,
    /// into one deterministic ring of device slots. Nothing on the path decides
    /// residency - not `SwapSet.planLayer`, not a victim, not a hot set - and
    /// `residentSlot` answers from the ring arithmetic instead of the swap set.
    stream: bool,
    /// Slots in that ring: **every** device slot the tier owns, the load
    /// arena's hot region included, because in a stream the hot region is ring
    /// space and not a resident set. Zero when `stream` is false, which is the
    /// shipped path.
    stream_slots: u32,
    /// Copies `prefetch` has carried since init, so the lane and bounce
    /// assignment is a **global** rotation: a bounce is reused only after every
    /// other (lane, bounce) pair, which is what keeps a stream's per-slab wait
    /// ahead of its own bounce's next refill.
    copies_carried: u64,
    /// The fetch pipeline: `bounce_count` pinned bounces, one copy stream
    /// and that many completion events per lane (`FetchLane`). Lane 0 is the
    /// stream the caller handed in; the rest are the tier's.
    lanes: [lane_count]FetchLane,
    /// Pinned bounces each lane owns: `bounces_per_lane` (the shipped depth, 8
    /// copies in flight across the lanes) or the prefetch ring's deeper
    /// lookahead. `prefetchRingDepth` / `bounceCountFor` are the only readers
    /// that set it, and `lane_count * bounce_count` is the most copies the
    /// pipeline can have queued at once.
    bounce_count: usize,
    /// The **fallback** for a slot that held a slab but has no `slot_read`
    /// marker (see `RefillOrder.compute_fence`): recorded on the compute stream
    /// by every `prefetch` before any of that batch's copies are queued, and
    /// waited by a lane before such a move's first copy. It is stage 30's rule
    /// in its old global form - *no slot is rewritten until every product
    /// queued before now has completed* - kept only for the paths that populate
    /// slots outside a provider batch. The pipelined forward waits the per-slot
    /// markers instead.
    compute_fence: cuda_context.Event,
    /// The one event that marks the compute stream's position after every
    /// product batch that read one or more fetch-pool slots (`noteSlotReads`).
    /// Every slot a batch read shares the same last-reader position, so one
    /// record arms them all and `prefetch` waits this event before overwriting
    /// an armed slot. This is I-044's invariant in its actual scope - *a slot
    /// may be refilled only after the compute stream has finished reading that
    /// slot* - and it is the primary ordering for `prefetch`; `compute_fence`
    /// above is the fallback. Hot arena slots are never armed: they are never
    /// overwritten.
    read_marker: cuda_context.Event,
    /// Per fetch-pool device slot, indexed by `slot - hot_slot_count`: whether
    /// that slot is armed on `read_marker` (`SlotRead`). A read marker records
    /// stream position, not per-slot state, so the event itself is shared.
    slot_read: []SlotRead,
    /// Recordings made on `read_marker` since init: one per read batch, except
    /// the probe/test entry points. Kept so a test can assert a batch arms all
    /// its slots with one record instead of one record per slot.
    slot_read_records: u64,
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
    /// The threads that assemble a fill window's slabs concurrently, when the
    /// deployment also has a pinned cache to assemble them into. Null means
    /// every fill runs on the caller, which is the path that existed before the
    /// pool and stays the fallback when a thread cannot be started.
    fill_pool: ?*SlabFillPool,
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
    /// The arena's counters at the last `beginFetchAttribution`: `forwardCache`
    /// differences them, so the hit rate a report quotes is one forward's.
    cache_marks: CacheMarks,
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
        // The owning mode is the probes' and the tests': it is never a stream.
        // A stream's ring is the tier a *deployment* owns, and its device slots
        // are the load arena's hot region plus the pool beside it.
        tier.stream = false;
        tier.stream_slots = 0;
        tier.copies_carried = 0;
        tier.hot = .{ .pointer = 0, .bytes = 0 };
        tier.pool = try cuda_context.DeviceBuffer.allocate(device_bytes);
        errdefer tier.pool.free();
        tier.host = try cuda_context.PinnedHostBuffer.allocate(host_bytes);
        errdefer tier.host.free();
        try tier.initPipeline(stream, host_slot_count, bounces_per_lane, false);
        errdefer tier.deinitPipeline();
        tier.source = null;
        tier.cache = null;
        tier.fill_pool = null;
        tier.swap = try SwapSet.init(
            allocator,
            geometry,
            device_slot_count,
            host_slot_count,
        );
        tier.swap.enableWindow(try poolWindowRoutes());
        tier.window_marks = tier.poolWindow();
        tier.cache_marks = .{};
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
    ///
    /// `streaming` is `INFERNO_EXPERT_STREAM`: the hot region stops being a
    /// resident set and becomes the first slots of one deterministic ring, so
    /// the caller must not admit the arena's slabs (`admitArena`) and must load
    /// every slab whose bytes are the checkpoint's. A stream and a prefetch ring
    /// are two answers to one question - what supplies the walk - and asking for
    /// both is refused by the caller rather than silently preferring one.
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
        ring_depth: u32,
        streaming: bool,
    ) !ExpertTier {
        assert(geometry.slab_count > 0);
        assert(ring_depth <= prefetch_ring_depth_max);
        assert(!streaming or ring_depth == 0);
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
        // The ring is every device slot the tier owns, because a stream has no
        // resident set to leave out of it: the hot region's slots are ring
        // positions in the same rotation as the pool's (see `streamSlot`).
        tier.stream = streaming;
        tier.stream_slots = if (streaming) device_slot_count else 0;
        tier.copies_carried = 0;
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
        const bounce_count = if (streaming)
            streamBounceCount()
        else
            bounceCountFor(ring_depth);
        try tier.initPipeline(stream, host_slot_count, bounce_count, streaming);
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
        tier.cache_marks = .{};
        if (pinned_slabs > 0) {
            assert(tier.cache == null);
            assert(host_slot_count == 0);
            tier.cache = try PinnedColdCache.init(
                allocator,
                geometry,
                pinned_slabs,
                source.?,
            );
            // The assembler's workers. A pool that cannot be started is not a
            // refusal: the cache's own `prefill` fills serially when there is
            // no pool, which is the path every number before this one took, so
            // a box out of threads loses the speed-up and not the forwards.
            // `INFERNO_SLAB_FILL_WORKERS=0` asks for that path on purpose.
            const workers = try slabFillWorkerRequest();
            if (workers == 0) {
                assert(tier.fill_pool == null);
            } else {
                tier.fill_pool = SlabFillPool.create(
                    allocator,
                    workers,
                ) catch |err| blk: {
                    std.log.warn(
                        "tier: slab fill pool unavailable ({s}); assembling serially",
                        .{@errorName(err)},
                    );
                    break :blk null;
                };
            }
        } else {
            assert(tier.cache == null);
            assert(tier.fill_pool == null);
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
        bounce_count: usize,
        streaming: bool,
    ) !void {
        assert(tier.geometry.slab_stride_bytes > 0);
        assert(tier.geometry.slab_bytes > 0);
        assert(lane_count > 1);
        assert(bounce_count >= bounces_per_lane);
        assert(bounce_count <= bounces_per_lane_max);

        tier.bounce_count = bounce_count;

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
        // And the assembler pool for the same reason: `initOnArena` reads this
        // tag before it decides whether to create one, and a tier built as
        // `undefined` asserts on poison (`initOn`, which never has a pool, sets
        // it at its own call site).
        tier.fill_pool = null;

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
        // One read marker event for every fetch-pool slot: a batch's products
        // are queued together, so all slots that batch read share one last
        // reader position and one `cuEventRecord` arms them. A hot arena slot
        // is never overwritten, so it needs no state - **unless the tier is a
        // stream**, whose ring covers the hot region too and therefore carries
        // one entry per device slot (`slotReadIndex`).
        tier.read_marker = try cuda_context.Event.create();
        errdefer tier.read_marker.destroy();
        tier.slot_read_records = 0;
        const pool_slots: usize = tier.device_slot_count - tier.hot_slot_count;
        assert(pool_slots > 0);
        const marker_slots: usize = if (streaming)
            tier.device_slot_count
        else
            pool_slots;
        tier.slot_read = try std.heap.page_allocator.alloc(SlotRead, marker_slots);
        errdefer std.heap.page_allocator.free(tier.slot_read);
        for (tier.slot_read) |*read| {
            read.* = .{ .armed = false, .written = false };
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
            lane.landed = try std.heap.page_allocator.alloc(
                cuda_context.Event,
                bounce_count,
            );
            lane.bounces = try std.heap.page_allocator.alloc(
                cuda_context.MappedHostBuffer,
                bounce_count,
            );
            var event_ready: usize = 0;
            errdefer {
                while (event_ready > 0) {
                    event_ready -= 1;
                    lane.landed[event_ready].destroy();
                }
            }
            while (event_ready < bounce_count) : (event_ready += 1) {
                lane.landed[event_ready] = try cuda_context.Event.create();
            }
            var bounce_ready: usize = 0;
            errdefer {
                while (bounce_ready > 0) {
                    bounce_ready -= 1;
                    lane.bounces[bounce_ready].free();
                }
            }
            while (bounce_ready < bounce_count) : (bounce_ready += 1) {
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
                // A pinned cold cache has no device alias (it is plain pinned
                // memory, see `PinnedColdCache.buffer`), so the kernel transport
                // would have no source pointer for a cache hit. Refused here,
                // before a forward can reach it.
                if (tier.cache != null) return SwapError.bookkeeping_inconsistent;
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

        std.heap.page_allocator.free(tier.slot_read);
        tier.deinitHostWatch(tier.host_written.len);
        std.heap.page_allocator.free(tier.host_clean);
        std.heap.page_allocator.free(tier.host_written);
        tier.deinitTimings(fetch_timing_slots);
        tier.deinitLanes(lane_count);
        tier.compute_fence.destroy();
        tier.read_marker.destroy();
    }

    /// Frees the first `count` lanes: events, bounces, and the streams the tier
    /// created (lane 0's may be the caller's).
    fn deinitLanes(tier: *ExpertTier, count: usize) void {
        assert(count <= lane_count);

        var index = count;
        while (index > 0) {
            index -= 1;
            const lane = &tier.lanes[index];
            var slot = tier.bounce_count;
            while (slot > 0) {
                slot -= 1;
                lane.bounces[slot].free();
                lane.landed[slot].destroy();
            }
            std.heap.page_allocator.free(lane.landed);
            std.heap.page_allocator.free(lane.bounces);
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
        // The pool first: its workers write into the cache's slots, so the
        // threads must be joined before the arena they write to is freed.
        if (tier.fill_pool) |pool| {
            pool.destroy(allocator);
            tier.fill_pool = null;
        } else {
            assert(tier.fill_pool == null);
        }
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

        // **A stream has no residency to look up**: every slab of the tier is
        // always in its own ring slot, and which slot that is, is arithmetic.
        // The swap set is not consulted at all, which is what makes the hot set,
        // the pool and the LRU absent from this path rather than bypassed.
        if (tier.stream) {
            return streamSlot(tier, address);
        } else {
            assert(tier.stream_slots == 0);
        }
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

    /// Records, on the **compute** stream, one marker after the products that
    /// read every slot in `slots`, and arms each of those slots on it. A later
    /// `prefetch` that overwrites any armed slot waits this marker
    /// (`RefillOrder.slot_read`) instead of the global fence, which is I-044's
    /// invariant at its actual scope: only the slots being refilled have to be
    /// idle, not the whole compute queue.
    ///
    /// **One record serves every slot the batch read.** The batch's products
    /// are queued together and the next `prepare` cannot plan an eviction until
    /// this call returns, so all those slots share the same last-reader
    /// position; recording one event instead of one per slot turns a routed
    /// layer's 9-10 `cuEventRecord` calls into one. Re-recording is the normal
    /// case - a later reader moves `read_marker` forward - and an already
    /// enqueued lane wait keeps the record it captured when it was queued
    /// (`cuStreamWaitEvent`). A hot arena slot is refused: it is never
    /// overwritten, so it has no marker.
    pub fn noteSlotReads(
        tier: *ExpertTier,
        slots: []const u32,
        compute: *const cuda_context.Stream,
    ) TierError!void {
        assert(slots.len > 0);
        assert(@intFromPtr(compute.handle) != 0);
        for (slots) |slot| {
            assert(tier.stream or slot >= tier.hot_slot_count);
            assert(slot < tier.device_slot_count);
            assert(slotReadIndex(tier, slot) < tier.slot_read.len);
        }

        try tier.read_marker.record(compute);
        tier.slot_read_records += 1;
        for (slots) |slot| {
            const read = &tier.slot_read[slotReadIndex(tier, slot)];
            read.armed = true;
            assert(read.armed);
        }
    }

    /// `noteSlotReads` for one slot: still one record, so the single-slot call
    /// sites and tests keep the same rule.
    pub fn noteSlotRead(
        tier: *ExpertTier,
        slot: u32,
        compute: *const cuda_context.Stream,
    ) TierError!void {
        const one = [_]u32{slot};
        try tier.noteSlotReads(&one, compute);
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
        assert(tier.stream or device_slot >= tier.hot_slot_count);
        assert(device_slot < tier.device_slot_count);

        if (tier.stream) {
            // **A stream's ring is not a fresh pool.** Its slots are reused
            // every `stream_slots` slabs, and the second walk's first slots
            // still hold the first walk's last slabs, so `displaced_slab` is not
            // a proof of emptiness. The slot's own state is: an armed marker is
            // its last reader, a written slot with no marker is one the
            // synchronous paths filled, and an unwritten slot is free.
            const read = &tier.slot_read[slotReadIndex(tier, device_slot)];
            if (read.armed) {
                return .slot_read;
            } else if (read.written) {
                assert(!read.armed);
                return .compute_fence;
            } else {
                assert(!read.written);
                return .free_slot;
            }
        } else {
            assert(!tier.stream);
        }
        if (displaced == SlabAddress.none) {
            return .free_slot;
        } else {
            assert(displaced.inside(tier.geometry.slab_count));
        }
        const read = &tier.slot_read[slotReadIndex(tier, device_slot)];
        if (read.armed) {
            return .slot_read;
        } else {
            assert(!read.armed);
            return .compute_fence;
        }
    }

    /// Records that `prefetch` has written into a device slot, so a **stream**'s
    /// next pass over it orders against that pass's readers instead of treating
    /// it as free (`refillOrder`).
    pub fn noteSlotWritten(tier: *ExpertTier, device_slot: u32) void {
        assert(device_slot < tier.device_slot_count);
        assert(tier.slot_read.len > 0);

        tier.slot_read[slotReadIndex(tier, device_slot)].written = true;
        assert(tier.slot_read[slotReadIndex(tier, device_slot)].written);
    }

    /// The read marker for an armed fetch-pool slot. Only meaningful when
    /// `refillOrder` says `.slot_read`; every armed slot shares `read_marker`.
    pub fn slotReadEvent(
        tier: *const ExpertTier,
        device_slot: u32,
    ) *const cuda_context.Event {
        assert(tier.stream or device_slot >= tier.hot_slot_count);
        assert(device_slot < tier.device_slot_count);
        assert(tier.slot_read[slotReadIndex(tier, device_slot)].armed);

        return &tier.read_marker;
    }

    /// The `slot_read` entry of a device slot. A stream overwrites the load
    /// arena's hot region as well as the pool, so its markers are one per device
    /// slot; the shipped path's are one per pool slot and a hot slot has none.
    fn slotReadIndex(tier: *const ExpertTier, slot: u32) u32 {
        assert(slot < tier.device_slot_count);
        assert(tier.slot_read.len > 0);
        if (tier.stream) {
            assert(tier.slot_read.len == tier.device_slot_count);
            return slot;
        } else {
            assert(tier.slot_read.len ==
                tier.device_slot_count - tier.hot_slot_count);
            assert(slot >= tier.hot_slot_count);
            return slot - tier.hot_slot_count;
        }
    }

    /// Moves after which the lane and bounce assignment repeats: every
    /// (lane, bounce) pair is used once per period, so no bounce is refilled
    /// while a move inside the same period still owns it.
    pub fn lane_bounce_period(tier: *const ExpertTier) u64 {
        assert(tier.bounce_count > 0);
        assert(lane_count > 0);
        return @as(u64, lane_count) * @as(u64, tier.bounce_count);
    }

    /// The device slot a stream puts `address` in: **the slab's own index,
    /// modulo the ring's width.** The tier's address space is layer-major over
    /// the experts the rank owns (`layer * experts_per_rank + expert`), so
    /// ascending slab index *is* the fixed (layer, expert) order the stream is
    /// defined by, and the ring position follows from it with no table, no
    /// search and no policy.
    pub fn streamSlot(tier: *const ExpertTier, address: SlabAddress) u32 {
        assert(tier.stream);
        assert(tier.stream_slots > 0);
        assert(address.inside(tier.geometry.slab_count));

        const slot = streamSlotOf(address.index(), tier.stream_slots);
        assert(slot < tier.device_slot_count);
        return slot;
    }

    /// The slab a stream's copy of `address` displaces: the one `stream_slots`
    /// positions before it in the walk's order, or `SlabAddress.none` on the
    /// ring's first pass. Purely arithmetic, so which slot a fetch overwrites is
    /// not a decision anything can tune.
    pub fn streamDisplaced(tier: *const ExpertTier, address: SlabAddress) SlabAddress {
        assert(tier.stream);
        assert(tier.stream_slots > 0);
        assert(address.inside(tier.geometry.slab_count));

        const owners = tier.geometry.experts_per_rank;
        assert(owners > 0);
        const displaced = streamDisplacedOf(
            address.index(),
            tier.stream_slots,
            owners,
        );
        assert(displaced == SlabAddress.none or
            displaced.inside(tier.geometry.slab_count));
        return displaced;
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
    /// **Ownership ledger.** Each move belongs to lane `n % lane_count` and to
    /// that lane's bounce `(n / lane_count) % bounce_count`, where `n` is the
    /// move's position in the tier's **lifetime** copy count
    /// (`copies_carried`), not in its batch: the lane's stream issues the
    /// writeback and the H2D, and that bounce's `landed` event records their
    /// completion. `Move.lane` and `Move.slot` are written here so the caller
    /// can wait for exactly the slab it is about to multiply.
    ///
    /// **Why the rotation is global.** A stream issues copies far ahead of the
    /// walk, and its per-slab wait (`loaded.zig`'s `awaitPending`) waits the
    /// bounce that carried the slab. A per-batch rotation would hand the same
    /// (lane, bounce) to a slab ten positions apart, so a refill could land
    /// before the walk had even asked for the previous occupant and the wait
    /// would then be for the *newer* copy - correct, but a stall of a whole
    /// window. A global rotation makes a bounce's reuse distance
    /// `lane_count * bounce_count` moves, which is wider than the window by
    /// construction (`streamBounceCount`), so the walk's wait is always enqueued
    /// against the copy it asked for.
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
    /// Assembles every slab this batch will copy into the pinned arena, before
    /// the batch's copies are issued. `moves` is walked in windows of
    /// `slab_fill_batch_max` because the address scratch is a fixed array: the
    /// batch a stream issues is 64 slabs and a demand batch is one route step,
    /// so a window covers both and a caller with more simply takes more
    /// windows.
    ///
    /// The fill time and the number of slabs assembled are charged to the tier
    /// and to this layer, exactly where the issue loop's own misses used to
    /// charge them, so `assemble_ns` and the layer table mean the same thing
    /// whichever half paid it.
    fn prefillCache(
        tier: *ExpertTier,
        moves: []const Move,
        row: ?*LayerFetch,
    ) TierError!void {
        assert(moves.len > 0);
        assert(tier.cache != null);

        const cache = &tier.cache.?;
        const fill_before = cache.fill_ns;
        const misses_before = cache.misses;
        var addresses: [slab_fill_batch_max]SlabAddress = undefined;
        var window: usize = 0;
        while (window < moves.len) {
            const width: usize = @min(moves.len - window, slab_fill_batch_max);
            assert(width > 0);
            for (moves[window..][0..width], 0..) |move, at| {
                addresses[at] = move.fetch_slab;
            }
            cache.prefill(addresses[0..width], tier.fill_pool) catch
                return SwapError.slab_not_loaded;
            window += width;
        }
        assert(window == moves.len);
        const filled_ns = cache.fill_ns - fill_before;
        if (filled_ns > 0) {
            tier.assemble_ns += filled_ns;
            if (row) |layer_row| layer_row.assemble_ns += filled_ns;
        } else {
            assert(filled_ns == 0);
        }
        const assembled = cache.misses - misses_before;
        tier.assembled_fetches += assembled;
    }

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
        // **The pinned cache's fills are issued before any copy, and on every
        // core.** A batch's misses are host memcpys out of the checkpoint
        // mapping with no dependency on each other, so paying them one at a
        // time in the issue loop below is what made a streamed walk 23.90 s of
        // assembly against 24.25 s of copy (`stream-regime-b.md` §3). They are
        // paid here instead: reserve serially, assemble concurrently, then let
        // the loop below find every slab resident, so its `acquire` is a hit
        // and costs the host one array probe.
        //
        // The cost of that ordering is stated rather than hidden: the batch's
        // first copy now waits for the whole window's assembly instead of one
        // slab's. It is a fact of the first chunk only, because a slab already
        // assembled into the arena is filled once and never again.
        if (tier.cache != null) {
            try tier.prefillCache(moves, row);
        } else {
            assert(tier.cache == null);
        }
        for (moves, 0..) |*move, index| {
            // **A stream rotates its lanes globally; the shipped paths rotate
            // per call.** One batch never has more moves than the pipeline can
            // carry, so the per-call rotation is right where the caller issues a
            // batch at a time - and it is left exactly as it was, because every
            // number before the stream was measured with it. A stream issues
            // thousands of copies through the same handful of lanes, so its
            // rotation has to be over the tier's whole copy count or a bounce
            // would be reused ten moves later, inside the walk's own window.
            const position: usize = if (tier.stream)
                @intCast((tier.copies_carried + index) % tier.lane_bounce_period())
            else
                index;
            const lane_index: usize = position % lane_count;
            const slot_index: usize = (position / lane_count) % tier.bounce_count;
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
            // The slot now holds a copy: a stream's next pass over it has to
            // order against this pass's readers rather than call it free.
            tier.noteSlotWritten(move.device_slot);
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
                .sm_kernel => {
                    // A cached slot is plain pinned memory now, so it has no
                    // device alias to read: the kernel transport serves the
                    // mapping-backed bounce only, and `init` refuses the
                    // combination rather than reaching a pointer that would not
                    // exist.
                    assert(cache_slot == no_slot);
                    fetch.launchSlabFetchOne(
                        &(tier.fetch_kernels orelse
                            return SwapError.bookkeeping_inconsistent),
                        &lane.stream,
                        @intFromPtr(lane.bounces[slot_index].device_pointer),
                        destination.pointer,
                        tier.geometry.slab_bytes,
                        fetch.blocks_per_item,
                    ) catch return SwapError.bookkeeping_inconsistent;
                },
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
        tier.copies_carried += moves.len;
        assert(tier.copies_carried > 0);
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
            @as(u64, lane_count) * @as(u64, tier.bounce_count) *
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
            for (lane.landed) |*event| {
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

        // **Every outstanding entry shares this one `need`**, not just the most
        // recent one: each of them was issued before the host queued the
        // products the compute stream is now reaching, so each one's exposure is
        // measured from the same instant. With the batch-at-a-time pipeline
        // exactly one entry is ever in that state, which is why this loop is the
        // single-entry version it replaced on that path; with the prefetch ring
        // several of a layer's tranches can be outstanding at once, and an entry
        // left unmarked would be reported by `drainTiming` as *fully exposed* -
        // the fallback for a batch that never reached a product - which would
        // turn the ring's advantage into a number against it.
        for (&tier.fetch_timings) |*timing| {
            if (timing.live and !timing.need_set) {
                try timing.need.record(compute);
                timing.need_set = true;
                assert(timing.need_set);
            } else {
                assert(!timing.live or timing.need_set);
            }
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
        if (tier.cache) |cache| {
            tier.cache_marks = .{
                .hits = cache.hits,
                .misses = cache.misses,
                .evictions = cache.evictions,
                .fill_ns = cache.fill_ns,
            };
        } else {
            assert(tier.cache == null);
            tier.cache_marks = .{};
        }
    }

    /// This forward's arena counters, or null when the deployment has no arena.
    pub fn forwardCache(tier: *const ExpertTier) ?CacheWindow {
        assert(tier.fill_pool == null or tier.cache != null);

        const cache = if (tier.cache) |*store| store else return null;
        const marks = tier.cache_marks;
        assert(cache.hits >= marks.hits);
        assert(cache.misses >= marks.misses);
        assert(cache.evictions >= marks.evictions);
        assert(cache.fill_ns >= marks.fill_ns);
        return .{
            .slots = cache.slot_count,
            .stride_bytes = cache.geometry.slab_stride_bytes,
            .arena_bytes = cache.bytes(),
            .hits = cache.hits - marks.hits,
            .misses = cache.misses - marks.misses,
            .evictions = cache.evictions - marks.evictions,
            .fill_ns = cache.fill_ns - marks.fill_ns,
        };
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
        // The reserve is read once, before the plan is sized: the driver and the
        // CUDA runtime allocate beside every rank, so no rank may plan past
        // `free - reserve` (`placement.vram_reserve_default_mib`).
        const reserve_bytes = try placement.vramReserveBytes();
        ranks.plan = try placement.plan(queriesFor(
            ranks.ranks[0..],
            options,
            reserve_bytes,
        ));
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

/// One placement query per rank, each with that rank's measured free VRAM and
/// the bytes of it the plan may not spend.
fn queriesFor(
    ranks: []const Rank,
    options: Options,
    reserve_bytes: u64,
) [rank_count]placement.RankQuery {
    assert(ranks.len == rank_count);
    assert(options.context_tokens > 0);

    var queries: [rank_count]placement.RankQuery = undefined;
    for (ranks, 0..) |*rank, index| {
        queries[index] = .{
            .vram_bytes = rank.free_bytes,
            .reserve_bytes = reserve_bytes,
            .context_tokens = options.context_tokens,
            .hot_slab_count = options.hot_slab_count,
        };
    }
    assert(queries.len == rank_count);
    return queries;
}

// --- the comms bench ---------------------------------------------------------

const empty_buffer = cuda_context.DeviceBuffer{ .pointer = 0, .bytes = 0 };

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

test "the mass policy displaces a cheaper resident slab, not the tail" {
    // Six slabs, one pinned hot and five device slots: the pool is full after
    // four fetches, so the fifth decides the victim. The tier is mapping-backed
    // (`host_slot_count == 0`), which is the shape `openTier` builds.
    var set = try SwapSet.initHot(std.testing.allocator, .{
        .slab_count = 6,
        .slab_bytes = 4096,
        .slab_stride_bytes = 4096,
    }, 5, 0, 1);
    defer set.deinit(std.testing.allocator);
    try set.admit(testAddress(5), 0);
    // Slab 2 is the one fetched longest ago and it is **popular** (mass 500);
    // slab 1 is the cheap-and-used one the policy should give up, and slab 4 is
    // the slab being fetched.
    const weight = [_]u32{ 0, 10, 500, 40, 400, 7 };
    set.setWeights(weight[0..]);
    var moves: [1]Move = undefined;
    _ = try set.planLayer(&.{testAddress(2)}, moves[0..]);
    _ = try set.planLayer(&.{testAddress(3)}, moves[0..]);
    _ = try set.planLayer(&.{testAddress(1)}, moves[0..]);
    _ = try set.planLayer(&.{testAddress(0)}, moves[0..]);
    try set.verify();
    // Fetching slab 4 must skip the LRU tail (slab 2, measured popular) and the
    // next oldest (slab 3) - and in fact it gives up slab 3, the first resident
    // slab the profile ranks below the one arriving.
    _ = try set.planLayer(&.{testAddress(4)}, moves[0..]);
    try std.testing.expectEqual(@as(u64, 1), set.mass_evictions);
    try std.testing.expect(set.device_slot_of_slab[4] != no_slot);
    try std.testing.expect(set.device_slot_of_slab[3] == no_slot);
    try std.testing.expect(set.device_slot_of_slab[2] != no_slot);
    try set.verify();

    // Without weights the same shape takes the LRU tail: slab 0 stays and slab
    // 2, fetched longest ago, leaves. The recency policy never reads a mass.
    var plain = try SwapSet.initHot(std.testing.allocator, .{
        .slab_count = 6,
        .slab_bytes = 4096,
        .slab_stride_bytes = 4096,
    }, 5, 0, 1);
    defer plain.deinit(std.testing.allocator);
    try plain.admit(testAddress(5), 0);
    _ = try plain.planLayer(&.{testAddress(2)}, moves[0..]);
    _ = try plain.planLayer(&.{testAddress(3)}, moves[0..]);
    _ = try plain.planLayer(&.{testAddress(1)}, moves[0..]);
    _ = try plain.planLayer(&.{testAddress(0)}, moves[0..]);
    _ = try plain.planLayer(&.{testAddress(4)}, moves[0..]);
    try std.testing.expectEqual(@as(u64, 0), plain.mass_evictions);
    try std.testing.expect(plain.device_slot_of_slab[0] != no_slot);
    try std.testing.expect(plain.device_slot_of_slab[2] == no_slot);
    try plain.verify();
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

test "the ring's depth is derived from the chunk, and its bounces from the depth" {
    // The shipped path: off is zero slabs and the two bounces a lane every
    // number before the ring was measured on.
    try std.testing.expectEqual(@as(u32, 0), prefetchRingDepth(.off, 16_384));
    try std.testing.expectEqual(bounces_per_lane, bounceCountFor(0));
    try std.testing.expectEqual(@as(usize, 8), lane_count * bounceCountFor(0));

    // The derivation is a step at the deep rung, and it is the chunk that
    // decides it: a 4,096-token chunk gets the shallow ring even when the plan
    // is sized for 262,144 tokens of context, because the lookahead a layer
    // needs is a function of the chunk the walk runs, not of `past`.
    try std.testing.expectEqual(@as(u32, 64), prefetchRingDepth(.derived, 4_096));
    try std.testing.expectEqual(@as(u32, 64), prefetchRingDepth(.derived, 8_192));
    try std.testing.expectEqual(@as(u32, 128), prefetchRingDepth(.derived, deep_ring_tokens));
    try std.testing.expectEqual(@as(u32, 128), prefetchRingDepth(.derived, 32_768));

    // A depth the pipeline can actually carry: `lane_count` bounces a lane per
    // `lane_count` slabs of window, never fewer than the shipped two, and the
    // widest is every bounce the tier can allocate.
    try std.testing.expectEqual(@as(usize, 16), bounceCountFor(64));
    try std.testing.expectEqual(@as(usize, 32), bounceCountFor(128));
    try std.testing.expectEqual(@as(usize, 32), bounceCountFor(prefetch_ring_depth_max));
    try std.testing.expectEqual(
        @as(u32, @intCast(lane_count * bounces_per_lane_max)),
        prefetch_ring_depth_max,
    );
    // 8 slabs is one batch of one token's route: still the shipped two bounces,
    // because the ring does not shrink the pipeline it replaces.
    try std.testing.expectEqual(bounces_per_lane, bounceCountFor(8));

    // The measurement arm names an exact depth, and the derivation is only one
    // of the three shapes: a pin and a derivation must stay distinguishable or
    // the curve's x axis is a label rather than a measurement.
    try std.testing.expectEqual(@as(u32, 96), prefetchRingDepth(.{ .exact = 96 }, 4_096));
}

test "a stream's ring position is the slab's index, and its victim is arithmetic" {
    // The four properties the streaming path rests on, GPU-free because they are
    // arithmetic and not a policy: the fixed order is the slab's own index, so
    // position is index modulo the ring, and the victim is the slab the ring
    // came round from.
    const owners: u32 = 512;
    const ring: u32 = 3_900;
    const slab_count = 12 * owners;

    // 1. Every slab of a walk lands in exactly one ring slot, and the slots are
    //    filled in ascending order - which is (layer, then expert), the order
    //    the walk reads them in.
    var ordinal: u32 = 0;
    while (ordinal < slab_count) : (ordinal += 1) {
        const slot = streamSlotOf(ordinal, ring);
        try std.testing.expectEqual(ordinal % ring, slot);
        try std.testing.expect(slot < ring);
        // The walk's order is the ring's order: consecutive slabs of a layer
        // are consecutive ring positions until the ring comes round.
        const next = streamSlotOf(ordinal + 1, ring);
        if (ordinal + 1 < slab_count) {
            try std.testing.expectEqual((slot + 1) % ring, next);
        }
    }

    // 2. The first pass through the ring displaces nothing; every later slab
    //    displaces the one the ring came round from, and that slab is a real
    //    address of this tier (the reconstruction through `layerMajor`).
    try std.testing.expectEqual(SlabAddress.none, streamDisplacedOf(0, ring, owners));
    try std.testing.expectEqual(SlabAddress.none, streamDisplacedOf(ring - 1, ring, owners));
    try std.testing.expectEqual(@as(u32, 0), streamDisplacedOf(ring, ring, owners).index());
    const late = 11 * owners + 511;
    try std.testing.expectEqual(
        late - ring,
        streamDisplacedOf(late, ring, owners).index(),
    );
    try std.testing.expect(streamDisplacedOf(late, ring, owners).inside(slab_count));
    // The displaced address decodes back to the (layer, expert) pair the index
    // names: the stream's order and the tier's addressing are one numbering.
    const displaced = streamDisplacedOf(late, ring, owners);
    try std.testing.expectEqual((late - ring) / owners, displaced.layerOf(owners));
    try std.testing.expectEqual((late - ring) % owners, displaced.expertOf(owners));

    // 3. The window has to fit inside the ring twice over, or a slot would be
    //    refilled before the walk had read what it held.
    try std.testing.expect(stream_window_slabs < ring);
    try std.testing.expect(ring > 2 * stream_window_slabs);

    // 4. The bounce rotation is wider than the window, which is what keeps a
    //    walk's per-slab wait on the copy it asked for rather than on a later
    //    one that reused the same bounce.
    const bounces = streamBounceCount();
    try std.testing.expect(bounces >= bounces_per_lane);
    try std.testing.expect(bounces <= bounces_per_lane_max);
    const period = lane_count * bounces;
    try std.testing.expect(period > stream_window_slabs);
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

test "one read marker arms every slot a batch read" {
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

    const compute = try cuda_context.Stream.create();
    defer compute.destroy();

    // Both pool slots have no record yet: a displaced slot takes the fence.
    try std.testing.expectEqual(
        RefillOrder.compute_fence,
        tier.refillOrder(testAddress(0), 0),
    );
    try std.testing.expectEqual(
        RefillOrder.compute_fence,
        tier.refillOrder(testAddress(1), 1),
    );

    // Arming one slot records once and leaves the other slot unarmed.
    const before = tier.slot_read_records;
    try tier.noteSlotRead(0, &compute);
    try std.testing.expectEqual(before + 1, tier.slot_read_records);
    try std.testing.expectEqual(
        RefillOrder.slot_read,
        tier.refillOrder(testAddress(0), 0),
    );
    try std.testing.expectEqual(
        RefillOrder.compute_fence,
        tier.refillOrder(testAddress(1), 1),
    );

    // A batch that read two slots arms both with one more record, and both
    // wait the same marker event.
    const batch = [_]u32{ 0, 1 };
    try tier.noteSlotReads(&batch, &compute);
    try std.testing.expectEqual(before + 2, tier.slot_read_records);
    try std.testing.expectEqual(
        RefillOrder.slot_read,
        tier.refillOrder(testAddress(0), 0),
    );
    try std.testing.expectEqual(
        RefillOrder.slot_read,
        tier.refillOrder(testAddress(1), 1),
    );
    try std.testing.expect(tier.slotReadEvent(0) == tier.slotReadEvent(1));
    // A free slot still holds nothing and waits nothing.
    try std.testing.expectEqual(
        RefillOrder.free_slot,
        tier.refillOrder(SlabAddress.none, 0),
    );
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
            @as(u8, @intCast((index / lane_count) % tier.bounce_count)),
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

/// A fill source that writes one byte value per address and counts its calls:
/// the cache tests need to know that a hit assembled nothing, which is a
/// counter and not an inference from the wall.
///
/// The counters are atomic because **one slab is filled per worker thread** and
/// a window runs on `slab_fill_workers` of them: a plain `+= 1` here lost a fill's
/// increment in one run in six of `a fill window assembles concurrently`, which
/// reads as a window that assembled seven slabs of eight - a harness defect that
/// accuses the pool of the opposite of what it does.
const FillCounter = struct {
    fills: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    last: std.atomic.Value(u32) = std.atomic.Value(u32).init(no_slot),

    fn fill(user: *anyopaque, address: SlabAddress, image: []u8) anyerror!void {
        assert(@intFromPtr(user) != 0);
        assert(image.len > 0);

        const self: *FillCounter = @ptrCast(@alignCast(user));
        _ = self.fills.fetchAdd(1, .monotonic);
        self.last.store(address.index(), .monotonic);
        @memset(image, slabFillValue(address));
    }

    fn source(self: *FillCounter) SlabSource {
        assert(@intFromPtr(self) != 0);
        return .{ .user = @ptrCast(self), .fill = fill };
    }
};

/// The byte one slab's image is filled with: distinct per address, so a slot
/// holding another slab's bytes reads as a wrong byte and not as a plausible
/// one.
fn slabFillValue(address: SlabAddress) u8 {
    assert(address != SlabAddress.none);
    return @intCast(@as(u32, 1) + address.index());
}

fn testCacheGeometry() SlabGeometry {
    return .{
        .slab_count = 8,
        .slab_bytes = 4096,
        .slab_stride_bytes = 4096,
        .experts_per_rank = 4,
    };
}

test "a covering arena is sized from the tier, and rounds up" {
    // Every number here is derived from the stride and the tier. The two this test carried by hand
    // - 64 GiB, and a 2,768,384 B stride in the prose - were arithmetic no version of this code
    // produced: `placement`'s slab constants have given 2,613,248 B since `expertSlabBytes`
    // existed (`git log -S` on any of the six constants is empty after `4cb52b3f`, the WIP commit
    // the expectations arrived in), so the test was red from the day it landed and nothing ran it.
    const stride = placement.expertSlabStrideBytes();
    const tier_slabs = placement.expert_slabs_per_rank;
    const ranks = placement.rank_count;
    const total = @as(u64, ranks) * tier_slabs * stride;
    const covering = coveringArenaGib(ranks, tier_slabs, stride);
    // It covers the bytes it is sized from - a budget one GiB short is a partial arena, which is
    // the mechanism the 8 GiB arm measured as a wall loss - and it rounds up, not further.
    try std.testing.expect(covering * gib_bytes >= total);
    try std.testing.expect((covering - 1) * gib_bytes < total);
    // One rank over the same slab count rounds up on its own terms, so the one-rank GiB count is
    // not a quarter of the four-rank one.
    const single_slabs = @as(u64, tier_slabs) * stride;
    const single = coveringArenaGib(1, tier_slabs, stride);
    try std.testing.expect(single * gib_bytes >= single_slabs);
    try std.testing.expect((single - 1) * gib_bytes < single_slabs);
    // **The whole tier covered in host DRAM sits exactly on the budget cap**, which is why the
    // refusal path exists: there is no headroom over `resident_gib_max` for the covering arena,
    // and any growth in the stride (a per-16 scale, say) puts it past the cap and into a refusal.
    try std.testing.expect(covering <= resident_gib_max);
    try std.testing.expect(covering + 1 > resident_gib_max);
}

test "a GiB arena becomes slabs per rank, clamped to the tier" {
    // 37 GiB over four ranks is how many whole slabs a rank, by the same division `residentSlabsFor`
    // makes - not a number to type in. The "3,587 whole 2,768,384 B slabs" this test used to assert
    // was against a stride this code has never had.
    const stride = placement.expertSlabStrideBytes();
    const tier_slabs = placement.expert_slabs_per_rank;
    const ranks = placement.rank_count;
    const per_rank_bytes = (@as(u64, 37) * gib_bytes) / ranks;
    const expected = @as(u32, @intCast(per_rank_bytes / stride));
    try std.testing.expect(expected > 0);
    try std.testing.expectEqual(expected, try residentSlabsFor(37, ranks, stride, tier_slabs));
    // A whole slab past the budget would be memory the operator did not ask for, so the derivation
    // has to land between the last whole slab and the next one.
    try std.testing.expect(@as(u64, expected) * stride <= per_rank_bytes);
    try std.testing.expect((@as(u64, expected) + 1) * stride > per_rank_bytes);
    // An arena wider than the tier holds the tier, and the clamp is not vacuous: the budget really
    // is wider than the tier. (Asserted, because a clamp that is only clamped because the budget
    // was already narrower tests nothing.)
    try std.testing.expect((@as(u64, 60) * gib_bytes) / stride > tier_slabs);
    try std.testing.expectEqual(
        tier_slabs,
        try residentSlabsFor(60, 1, stride, tier_slabs),
    );
    // Zero is off: no allocation, no behaviour change.
    try std.testing.expectEqual(@as(u32, 0), try residentSlabsFor(0, ranks, stride, tier_slabs));
    // A budget under one slab a rank is a refusal, never a silent zero arena.
    try std.testing.expectError(
        error.ResidentGibTooSmall,
        residentSlabsFor(1, ranks, gib_bytes, tier_slabs),
    );
}

test "the pinned arena assembles a slab once, serves it, and evicts the LRU one" {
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

    var counter = FillCounter{};
    const geometry = testCacheGeometry();
    var cache = try PinnedColdCache.init(
        std.testing.allocator,
        geometry,
        2,
        counter.source(),
    );
    defer cache.deinit(std.testing.allocator);

    // A miss assembles; the second access to the same slab is a hit and
    // assembles nothing at all - the property the whole arena exists for.
    const first = try cache.acquire(testAddress(0));
    try std.testing.expect(first.filled);
    try std.testing.expectEqual(@as(u32, 1), counter.fills.load(.monotonic));
    try std.testing.expect(equalPattern(cache.hostBytes(first.slot), slabFillValue(testAddress(0))));
    const again = try cache.acquire(testAddress(0));
    try std.testing.expect(!again.filled);
    try std.testing.expectEqual(first.slot, again.slot);
    try std.testing.expectEqual(@as(u32, 1), counter.fills.load(.monotonic));

    // Fill the second slot, then a third slab has to evict: the victim is the
    // LRU tail, which is slab 0 after slab 1 was touched.
    _ = try cache.acquire(testAddress(1));
    try std.testing.expectEqual(@as(u32, 2), counter.fills.load(.monotonic));
    const third = try cache.acquire(testAddress(2));
    try std.testing.expect(third.filled);
    try std.testing.expectEqual(@as(u32, 1), cache.evictions);
    try std.testing.expectEqual(@as(u32, 3), counter.fills.load(.monotonic));
    try std.testing.expect(equalPattern(cache.hostBytes(third.slot), slabFillValue(testAddress(2))));
    try std.testing.expectEqual(no_slot, cache.slot_of_slab[testAddress(0).index()]);
    try std.testing.expectEqual(@as(u64, 1), cache.hits);
    try std.testing.expectEqual(@as(u64, 3), cache.misses);
    try std.testing.expect(cache.fill_ns > 0);
}

test "a fill window assembles concurrently and publishes only whole slabs" {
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

    var counter = FillCounter{};
    const geometry = testCacheGeometry();
    var cache = try PinnedColdCache.init(
        std.testing.allocator,
        geometry,
        8,
        counter.source(),
    );
    defer cache.deinit(std.testing.allocator);
    const pool = try SlabFillPool.create(std.testing.allocator, slab_fill_workers);
    defer pool.destroy(std.testing.allocator);

    // The whole tier in one window, on the pool: eight slabs assembled on the
    // workers and committed after every one of them landed.
    var wanted: [8]SlabAddress = undefined;
    for (&wanted, 0..) |*address, at| address.* = testAddress(@intCast(at));
    try cache.prefill(&wanted, pool);
    try std.testing.expectEqual(@as(u32, 8), counter.fills.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 8), cache.misses);
    try std.testing.expectEqual(@as(u64, 0), cache.hits);

    // **Every resident slot holds its own address's bytes.** A window that
    // committed a slot before its fill landed, or paired one slab's bytes with
    // another's address, reads here as a wrong byte value.
    var checked: u32 = 0;
    for (wanted) |address| {
        const slot = cache.slot_of_slab[address.index()];
        try std.testing.expect(slot != no_slot);
        try std.testing.expect(equalPattern(
            cache.hostBytes(slot),
            slabFillValue(address),
        ));
        checked += 1;
    }
    try std.testing.expectEqual(@as(u32, 8), checked);

    // The same window again assembles nothing: this is the second walk over one
    // chunk, which is the case the arena is built for. The window's own probe
    // is not an access (see `peek`), so the counters stay where they were and
    // the *copies* that follow report the hits.
    const fills_before = counter.fills.load(.monotonic);
    const misses_before = cache.misses;
    try cache.prefill(&wanted, pool);
    try std.testing.expectEqual(fills_before, counter.fills.load(.monotonic));
    try std.testing.expectEqual(misses_before, cache.misses);
    const served = try cache.acquire(testAddress(3));
    try std.testing.expect(!served.filled);
    try std.testing.expectEqual(@as(u32, 1), cache.hits);
}
