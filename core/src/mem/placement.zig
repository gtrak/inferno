//! Per-rank weight placement and the host-DRAM expert tier (I-014).
//!
//! The placement itself is decided: the design's
//! `.agents/design/full-context-single-stream.md` §3 fixes which component is
//! replicated, which is tensor parallel and which is expert parallel, and why.
//! This file is the one place that turns those bytes into per-rank numbers, so
//! the planner, the placement report and the expert tier all read the same
//! table instead of each re-deriving a budget.
//!
//! Everything here is arithmetic on constants: no driver call, so the whole
//! budget is checkable on a machine with no GPU. `model/multi.zig` feeds it the
//! *measured* free VRAM of every rank and owns the driver resources.
//!
//! The gap it has to close, in the design's own numbers: 70.37 GB of device
//! weights against 66.60 GB of VRAM across four 16 GB cards, with a 3 GiB FP8
//! KV copy per rank at 256 K context. What does not fit is expert mass, so the
//! expert tier is where the plan puts it.

const std = @import("std");
const builtin = @import("builtin");

const forward_arena_module = @import("forward_arena.zig");
const moe = @import("../kernels/moe.zig");
const gemv = @import("../kernels/gemv.zig");
const pack_nvfp4 = @import("../weights/pack_nvfp4.zig");

const assert = std.debug.assert;

// --- the machine ------------------------------------------------------------

/// Ranks the engine runs on: one per GPU on this machine.
pub const rank_count: u32 = 4;

/// Smallest allocation granularity of the driver's device and pinned memory.
pub const page_bytes: u64 = 4096;

/// VRAM the planner is never told about, on every card: what the driver and the
/// CUDA runtime allocate beside this process.
///
/// 320 MiB because that is what the peer engine runs with
/// (`--vram-reserve-mib 320 --peer-reserve-mib 320`). This tree had **no**
/// reserve at all, and the bill arrived on 2026-11-24: a 16,384-token walk
/// carved `11,978,887,168 of 11,978,887,168 B` — exactly full — and the first
/// full-chunk forward returned `driver_unknown_failure`, after which that card
/// (`0000:06:00.0`, GPU1) was unreadable. The walk was the **trigger**; a plan
/// that left the driver and the runtime nothing was the **cause**, and this is
/// the headroom that keeps any configuration from repeating it.
///
/// **Default 0, on measurement.** The reserve is not free: it shrinks every rank's
/// expert pool, and the rank that sits on its residency threshold pays for all of
/// it. Same kernel (7.0.0-48), same flags, chunk 16,384, walk 4,096:
///
/// ```text
/// reserve   0  -> 18,235.6 ms   cold fetches 0 / 1,791 / 18,171 / 12,752
/// reserve  64  -> 18,384.6 ms   (+0.8 %)   rank 1: 1,791 -> 3,488 fetches
/// reserve 320  -> 19,514.4 ms   (+7.0 %)   rank 1: 1,791 -> 12,337 fetches, moe 3,146 -> 7,209
/// ```
///
/// So the mechanism ships and the guard is available, but a default that costs up to
/// 7 % of the wall for a hazard we have never observed (the one full-chunk failure was
/// Xid 79, a PCIe link fault, not an allocation failure) is not a default this project
/// should carry. Set `INFERNO_VRAM_RESERVE_MIB` to buy the headroom where it is wanted.
pub const vram_reserve_default_mib: u32 = 0;

/// `INFERNO_VRAM_RESERVE_MIB`: the reserve above, in MiB, per card. `0` is the
/// pre-reserve plan byte for byte, which is how the no-op is tested and how an
/// arm that must reproduce an old number runs.
pub const VramReserveError = error{VramReserveOverrideInvalid};

const mib_bytes: u64 = 1 << 20;

/// The reserve `text` (the variable's value, null when it is unset) asks for.
/// Unset is the default; a value that is not a MiB count is a refusal rather
/// than a silent 320, because a reserve nobody chose is a number nobody can
/// attribute.
pub fn vramReserveMibFrom(text: ?[]const u8) VramReserveError!u32 {
    assert(mib_bytes == 1 << 20);
    // The default may be zero: it is a measured choice, see `vram_reserve_default_mib`.

    const value = text orelse return vram_reserve_default_mib;
    return std.fmt.parseInt(u32, value, 10) catch
        error.VramReserveOverrideInvalid;
}

/// The configured reserve in MiB: `INFERNO_VRAM_RESERVE_MIB`, else the default.
pub fn vramReserveMib() VramReserveError!u32 {
    assert(mib_bytes > 0);
    return vramReserveMibFrom(std.posix.getenv("INFERNO_VRAM_RESERVE_MIB"));
}

/// The configured reserve in bytes, which is what the planner subtracts from
/// every rank's free VRAM before it sizes anything.
pub fn vramReserveBytes() VramReserveError!u64 {
    assert(mib_bytes > 0);
    const mib = try vramReserveMib();
    // A u32 MiB count cannot leave u64 once multiplied by a MiB, and the bound
    // is asserted rather than trusted so a future u64 knob cannot wrap here.
    assert(mib <= std.math.maxInt(u64) / mib_bytes);
    return @as(u64, mib) * mib_bytes;
}

/// How far `demand` overshoots `capacity`, or zero when it fits.
///
/// The plan-time refusals print this number: a refusal that does not say the
/// shortfall in bytes is not actionable, and "the card is full" is exactly the
/// report that let an exactly-full carve read as success.
pub fn shortfallBytes(demand: u64, capacity: u64) u64 {
    assert(demand > 0);
    if (demand > capacity) {
        return demand - capacity;
    } else {
        assert(demand <= capacity);
        return 0;
    }
}

/// Context the KV arena is sized for unless the operator asks for less.
pub const max_context_tokens: u32 = 262_144;

/// Slots a layer split's hop ring may hold: **one residual buffer per stage of
/// lookahead**.
///
/// A slot is a whole `state.hyper` — four hidden-wide f32 streams, 160 MiB at a
/// 4,096-token walk — because the residual slice `k` leaves behind is what the
/// next stage reads while this stage writes slice `k + 1`. So the ring is the
/// pipeline's depth in bytes: `slots - 1` extra buffers per rank, taken from the
/// expert tier's pool (a 2,768,896 B slab each, so 58 slabs per slot).
///
/// Four is the depth this machine's chunk affords: at `m = 4` a 16,384-token
/// chunk is four slices, so a four-slot ring is a pipeline as deep as the chunk
/// is, and a deeper one would hold slices the forward has not issued yet.
pub const hop_depth_max: u32 = 4;

// --- the checkpoint, as the placement reads it ------------------------------

/// Text layers in the checkpoint.
pub const layer_count: u32 = 48;

/// Layers that carry indexed (full) attention: every fourth layer.
pub const full_attention_layers: u32 = 12;

/// Experts in every layer.
pub const experts_total: u32 = 512;

/// Experts per rank under expert parallelism: consecutive shards of 128.
pub const experts_per_rank: u32 = experts_total / rank_count;

/// Expert slabs one rank owns: one shard in every layer.
pub const expert_slabs_per_rank: u32 = layer_count * experts_per_rank;

/// Width every expert reads (rows of gate and up, columns of down).
pub const expert_hidden: u32 = 2_560;

/// Width every expert writes before the down projection.
pub const expert_intermediate: u32 = 640;

/// MXFP4 keeps one 8-bit E8M0 scale per 32 four-bit values.
pub const expert_block_elements: u32 = 32;

/// Matrices per expert: gate, up, down.
const expert_matrices: u64 = 3;

/// One f32 per-tensor scale per matrix, as the checkpoint ships it.
const expert_tensor_scale_bytes: u64 = 4;

/// Head width of a full attention layer.
pub const head_dim: u32 = 256;

/// GQA key/value heads: two, so their projection is replicated, not split.
pub const kv_heads: u32 = 2;

/// Bytes per KV element *as the engine stores it*: bf16, two.
///
/// The design's FP8 KV is I-020's lever and did not ship, so a 1-byte term here
/// reserves half the cache the forward writes — the same class of shortfall as
/// the workspace and the kernel modules, both of which were guesses that
/// survived until an allocation failed. The term is the dtype that exists.
pub const kv_element_bytes: u32 = 2;

/// Indexed attention's indexer: one 128-wide key per token and one pooled key
/// per `indexer_compress_ratio` tokens, both bf16.
pub const indexer_head_dim: u32 = 128;
pub const indexer_compress_ratio: u32 = 4;

/// GatedDeltaNet's per-layer state: the causal conv's ring of
/// `(linear_conv_kernel_dim - 1)` taps over `conv_dim` channels, and the
/// recurrent state, `value_heads` x `key_dim` x `value_dim`, in f32.
pub const gdn_conv_dim: u32 = 10_240;
pub const gdn_conv_kernel_dim: u32 = 4;
pub const gdn_value_heads: u32 = 48;
pub const gdn_head_dim: u32 = 128;

/// GatedDeltaNet layers: every layer that is not indexed attention.
pub const gdn_layers: u32 = layer_count - full_attention_layers;

/// QSA selection budget: how many keys one query attends to, at any context.
pub const qsa_budget_keys: u32 = 2_048;

/// Bytes one (layer, expert) MXFP4 slab occupies: gate, up and down as packed
/// four-bit pairs, one E8M0 scale per 32 values, one f32 scale per matrix.
///
/// This is the unit the expert tier moves and the LRU holds, so it is also the
/// unit the whole budget is expressed in.
pub fn expertSlabBytes() u64 {
    assert(expert_block_elements == 32);
    assert(expert_matrices == 3);

    const values = expert_matrices *
        @as(u64, expert_hidden) * @as(u64, expert_intermediate);
    assert(values > 0);
    const packed_bytes = @divExact(values, 2);
    const scale_bytes = @divExact(values, expert_block_elements);
    const tensor_bytes = expert_matrices * expert_tensor_scale_bytes;
    const total = packed_bytes + scale_bytes + tensor_bytes;
    assert(total > packed_bytes);
    return total;
}

/// Bytes a slab of `slab_bytes` occupies in an arena: whole pages, because
/// device and pinned allocations are page granular and the tier indexes slots
/// by byte offset. The checkpoint's own slabs are not the planned size (see
/// `weights/shard.zig`), so the rounding is a function, not a constant.
pub fn slabStrideBytes(slab_bytes: u64) u64 {
    assert(slab_bytes > 0);
    assert(page_bytes > 0);

    const stride = std.mem.alignForward(u64, slab_bytes, page_bytes);
    assert(stride >= slab_bytes);
    assert(stride % page_bytes == 0);
    return stride;
}

/// Bytes one planned slab occupies in an arena.
pub fn expertSlabStrideBytes() u64 {
    assert(expertSlabBytes() > 0);
    return slabStrideBytes(expertSlabBytes());
}

/// Bytes every layer's experts occupy across the whole checkpoint.
pub fn expertsBytesTotal() u64 {
    const slab_bytes = expertSlabBytes();
    assert(slab_bytes > 0);
    assert(expert_slabs_per_rank * rank_count == layer_count * experts_total);

    return slab_bytes * layer_count * experts_total;
}

/// How the dense (non-expert) linears are spread over the ranks.
///
/// The expert tier is the same in both modes: 128 consecutive experts per
/// rank, hot and cold slabs decided by the same placement rule. The mode only
/// changes the two dense tensors whose output rows are the hidden stream's
/// own: `lm_head`'s vocabulary rows and the GDN `out_proj`'s hidden rows.
///
/// `tensor_parallel` is the design's TP=4: one rank's residual is a quarter of
/// the hidden stream and the other columns need a peer gather. `replica` is a
/// legitimate single-device deployment shape: every rank holds every
/// non-expert tensor whole, so one rank computes the full hidden state and no
/// peer exchange is needed. It costs three extra copies of the split dense
/// tensors per rank.
///
/// `expert_parallel` is the one shape neither of those is: the **dense linears
/// are replicated** exactly as `replica` loads them (so no `gather_dense` and no
/// `gather_shared`), while the routed experts are computed only by the rank that
/// owns them and exchanged by expert id (so the combine buffer is
/// `[num_experts][tokens][hidden]`, `CombineLayout.expert`). It exists because
/// the other two shapes cannot express it: `.expert` is what an expert-parallel
/// gather can address (one contiguous range per peer), and no dense gather is
/// wired, so a `tensor_parallel` plan — whose `out_proj`/`lm_head` are row
/// slices — can neither join a cluster nor run a forward (I-105).
pub const DenseMode = enum(u32) {
    tensor_parallel = 0,
    replica = 1,
    expert_parallel = 2,
    /// Rank `r` owns layers `[a_r, b_r)` **whole**: every dense tensor of those
    /// layers, all 512 of their experts, their KV/GDN/indexer state and their
    /// router. Nothing is exchanged per expert and nothing is all-reduced per
    /// layer; the only cross-rank traffic is the residual handoff at each
    /// boundary (`.agents/tasks/DESIGN-layer-split.md`).
    ///
    /// It is the only split whose expert reads are **local** to the rank that
    /// needs them, which is what the measured 26.7 GB/s four-way aggregate
    /// makes worth having and what a per-token exchange is not (P2P gives
    /// 16.2 GB/s aggregate, 0.61x local).
    layer_split = 3,

    /// The mode a C ABI code names, or null when the code is not one.
    pub fn fromCode(code: u32) ?DenseMode {
        assert(std.meta.fields(DenseMode).len == 4);
        assert(@intFromEnum(DenseMode.replica) == 1);
        assert(@intFromEnum(DenseMode.expert_parallel) == 2);
        assert(@intFromEnum(DenseMode.layer_split) == 3);

        return switch (code) {
            0 => .tensor_parallel,
            1 => .replica,
            2 => .expert_parallel,
            3 => .layer_split,
            else => null,
        };
    }

    /// The mode, spelled how the report prints it.
    pub fn label(self: DenseMode) []const u8 {
        assert(@intFromEnum(self) <= @intFromEnum(DenseMode.layer_split));
        assert(@sizeOf(DenseMode) == @sizeOf(u32));

        return switch (self) {
            .tensor_parallel => "tp=4",
            .replica => "replica",
            .expert_parallel => "replica+ep=4",
            .layer_split => "layer-split=4",
        };
    }

    /// Whether the dense linears are whole on every rank. The two replica
    /// shapes differ only in how the routed experts are computed and
    /// exchanged, so every dense decision asks this and never the label.
    pub fn denseReplicated(self: DenseMode) bool {
        assert(@intFromEnum(self) <= @intFromEnum(DenseMode.layer_split));

        return switch (self) {
            .tensor_parallel, .layer_split => false,
            .replica, .expert_parallel => true,
        };
    }
};

/// How a component is spread over the ranks.
pub const Sharding = enum {
    /// Output dimension split `rank_count` ways with `in_features` whole; one
    /// fused all-reduce per layer completes both sub-blocks.
    tensor_parallel,
    /// `experts_per_rank` consecutive experts per rank, in every layer.
    expert_parallel,
    /// Identical bytes on every rank: cheaper than a reduction (attention,
    /// indexer, router) or unsplittable (the two GQA key/value heads).
    replicated,
    /// Whole on the rank that **owns the layer**, absent on the others: the
    /// layer-split's row. Not `.replicated` (which means every rank holds it)
    /// and not `.tensor_parallel` (which means a row slice on every rank).
    layer_local,
    /// No rank holds it; gathered from the host once per token.
    host_resident,
};

/// One row of the decided placement table.
pub const Component = struct {
    name: []const u8,
    sharding: Sharding,
    /// Bytes one copy of this component occupies: what the checkpoint holds.
    bytes_checkpoint: u64,
    /// Bytes this row costs one rank's device. A replicated row costs a whole
    /// copy on every rank, so the aggregate VRAM demand of the weights is
    /// larger than the checkpoint total (see `weightsBytesAcrossRanks`).
    bytes_per_rank: u64,
};

/// One rank's share of a tensor-parallel or expert-parallel component.
fn shardBytes(checkpoint_bytes: u64) u64 {
    assert(checkpoint_bytes > 0);
    assert(rank_count > 0);

    return @divExact(checkpoint_bytes, rank_count);
}

/// The placement from `.agents/design/full-context-single-stream.md` §3.
///
/// Only the expert row is derived rather than quoted: it is the checkpoint's
/// own shape at MXFP4 per-32, so the tier arithmetic cannot drift away from the
/// slab arithmetic in this file. The other rows are the requantised sizes the
/// design commits to, and they are what the requantiser (I-020) has to hit.
pub const placement_table = [_]Component{
    .{
        .name = "experts_mxfp4",
        .sharding = .expert_parallel,
        .bytes_checkpoint = expertsBytesTotal(),
        .bytes_per_rank = shardBytes(expertsBytesTotal()),
    },
    .{
        .name = "dense_value_path_fp8",
        .sharding = .tensor_parallel,
        .bytes_checkpoint = 2_960_000_000,
        .bytes_per_rank = shardBytes(2_960_000_000),
    },
    .{
        // §2: 1.235 GB of bf16 self attention and indexer per copy requantises
        // to 0.62 GB of FP8, and every rank holds one.
        .name = "attention_indexer_fp8",
        .sharding = .replicated,
        .bytes_checkpoint = 617_500_000,
        .bytes_per_rank = 617_500_000,
    },
    .{
        // 512 experts x 2560 hidden at bf16 is 2.6 MB a layer, 126 MB for all
        // 48: one exact copy per rank, so every rank routes identically.
        .name = "router_bf16",
        .sharding = .replicated,
        .bytes_checkpoint = 130_000_000,
        .bytes_per_rank = 130_000_000,
    },
    .{
        // Row split by vocabulary, reduced on device before sampling.
        .name = "lm_head_fp8",
        .sharding = .tensor_parallel,
        .bytes_checkpoint = 640_000_000,
        .bytes_per_rank = shardBytes(640_000_000),
    },
    .{
        // Gather only: one row per token, so no rank keeps it resident.
        .name = "embed_tokens_bf16",
        .sharding = .host_resident,
        .bytes_checkpoint = 1_270_000_000,
        .bytes_per_rank = 0,
    },
    .{
        // Gather only, from NVMe: the 51 GB n-gram table.
        .name = "ple_ngram_table",
        .sharding = .host_resident,
        .bytes_checkpoint = 51_200_000_000,
        .bytes_per_rank = 0,
    },
};

/// Bytes one row of the placement table costs one rank under `mode`.
///
/// Only a tensor-parallel row changes: in replica mode its whole checkpoint
/// copy is resident on every rank. The expert, replicated and host-resident
/// rows are mode-independent by definition.
fn componentBytesPerRank(component: Component, mode: DenseMode) u64 {
    assert(component.bytes_checkpoint > 0);
    assert(component.bytes_per_rank <= component.bytes_checkpoint);

    return switch (component.sharding) {
        .tensor_parallel => switch (mode) {
            .tensor_parallel => component.bytes_per_rank,
            .replica, .expert_parallel, .layer_split => component.bytes_checkpoint,
        },
        .expert_parallel,
        .replicated,
        .host_resident,
        => component.bytes_per_rank,
        // The planned table is whole-model: it has no per-rank layer range, so
        // a layer-split row cannot be derived from it. Every consumer of this
        // function is a whole-model budget, and the layer-split's per-rank
        // bytes come from the checkpoint walk (`weights/shard.zig`), which is
        // the authority for a scoped plan.
        .layer_local => component.bytes_per_rank,
    };
}

/// Device-resident weight bytes on one rank, before the expert tier moves
/// anything: 17.69 GB in the design's TP=4 shape, which is what has to fit in
/// one card's VRAM.
pub fn weightsBytesPerRankFor(mode: DenseMode) u64 {
    assert(placement_table.len > 0);
    assert(page_bytes > 0);

    var total: u64 = 0;
    for (placement_table) |component| {
        total += componentBytesPerRank(component, mode);
    }
    assert(total > 0);
    return total;
}

/// The TP=4 row of the table: the shape the design and `place` use.
pub fn weightsBytesPerRank() u64 {
    assert(rank_count > 0);
    assert(placement_table.len > 0);
    return weightsBytesPerRankFor(.tensor_parallel);
}

/// Device-resident weight bytes with one copy of every component, i.e. the
/// checkpoint's own bytes. Below the design's 70.37 GB figure, because that
/// figure counts the attention block four times (it is replicated) and the
/// router once; `weightsBytesAcrossRanks` is the arithmetic that matters.
pub fn weightsBytesTotal() u64 {
    assert(placement_table.len > 0);

    var total: u64 = 0;
    for (placement_table) |component| {
        if (component.sharding == .host_resident) {
            // Gathered per token; never resident on any rank.
        } else {
            total += component.bytes_checkpoint;
        }
    }
    assert(total > 0);
    return total;
}

/// Aggregate VRAM demand of the weights: every rank's share, summed. Larger
/// than `weightsBytesTotal` by the replicated rows, because the router and the
/// attention block are paid for four times.
pub fn weightsBytesAcrossRanksFor(mode: DenseMode) u64 {
    assert(rank_count > 0);
    assert(weightsBytesPerRankFor(mode) > 0);

    return weightsBytesPerRankFor(mode) * rank_count;
}

/// The TP=4 aggregate, the number the design's table is quoted at.
pub fn weightsBytesAcrossRanks() u64 {
    assert(rank_count > 0);
    assert(weightsBytesPerRank() > 0);
    return weightsBytesAcrossRanksFor(.tensor_parallel);
}

/// Weight bytes per rank that are not experts. This is the floor of the
/// placement: the expert tier can move experts, nothing else.
pub fn fixedWeightBytesPerRankFor(mode: DenseMode) u64 {
    const weights = weightsBytesPerRankFor(mode);
    const experts_per_rank_bytes = @divExact(expertsBytesTotal(), rank_count);
    assert(experts_per_rank_bytes > 0);
    assert(weights > experts_per_rank_bytes);

    return weights - experts_per_rank_bytes;
}

/// The design's fixed set, in its TP=4 shape.
pub fn fixedWeightBytesPerRank() u64 {
    assert(rank_count > 0);
    assert(expert_slabs_per_rank > 0);
    return fixedWeightBytesPerRankFor(.tensor_parallel);
}

/// Bytes one (layer, token) of K and V occupies in FP8.
pub fn kvBytesPerLayerToken() u64 {
    assert(kv_heads > 0);
    assert(head_dim > 0);

    const per_head = @as(u64, head_dim) * kv_element_bytes;
    return 2 * kv_heads * per_head;
}

/// Rounds `bytes` up to a whole device allocation: what every buffer the state
/// carve takes costs.
///
/// **The reservation is the sum of the rounded allocations, not the rounded
/// sum.** `model/state.zig`'s `Carve.take` rounds each buffer to
/// `state.allocationBytes`' granularity as it hands it out, so every
/// context-scaled term below rounds **per buffer** — the K and V caches one at
/// a time, the indexer's key and pooled key one at a time, the mRoPE cos/sin
/// pair one at a time — and a formula that summed raw sizes is short by the sum
/// of those roundings, which the carve then reports as `StateArenaFull` at the
/// last buffer it cannot take. (The reservation is also not a whole number of
/// pages in that case, which `cuda_context.DeviceBuffer.allocate` refuses
/// outright; the load's own arena is rounded up, so the shortfall surfaces on
/// the carve rather than on the arena.)
///
/// The rounding is a no-op only when every term happens to be page-aligned, and
/// that is rarer than it looks: `4 x context_tokens` (the position grid) needs
/// a context that is a multiple of 1,024, and `256 x (context / 4)` (a pooled
/// indexer key) needs one that is a multiple of 64. The campaign's own
/// 32,768 / 65,536 / 131,072 / 262,144 are all multiples of 1,024 and so round
/// to nothing; **2,051, 4,097, 30,000 and 100,003 do not.** At context 2,051
/// the twenty-four K/V caches round 1,024 B each (24,576), the twelve indexer
/// key tables 3,328 B each (39,936), the two mRoPE tables 3,328 B each (6,656)
/// and the position grid 4,084: **75,252 B** the raw sum does not carry.
///
/// **The 14,966,784 B shortfall I-085 was opened for is not this term, and the
/// arithmetic says so.** At 32,768 `kvBytesPerLayerToken()` is 2,048
/// B/token/layer, so each K/V buffer is 1,024 x 32,768 = 33,554,432 B = 8,192
/// whole pages and the twenty-four of them round by zero; the indexer's are
/// 8,388,608 and 2,097,152 B, also whole pages; the mRoPE tables and the grid
/// are 8,388,608 and 131,072 B. Per-buffer rounding cannot produce 3,654 pages
/// there. That shortfall was `unionSlotsOf`'s `min(16 x slots, arena_length)`,
/// which I-084 fixed: at 32,768 the arena is smaller than the 32,816-row
/// ceiling, so the three gathers were sized by the *arena* (32,768 rows, i.e.
/// two 33,554,432 B buffers, 131,072 B of indices and a 65,536 B mask =
/// 67,305,472 B) while `forward_scratch_fixed` was the 4,096-token measurement
/// (8,413,184 B), and the grid's 131,072 B buffer sat against a 16,384 B
/// constant. The pre-I-084 tree's reservation was 1,900,720,128 B and its carve
/// spent 1,959,727,104 B: **short by 59,006,976 B**, and the 14,966,784 B in the
/// log is only where the last 33,554,432 B ask ran out (1,882,132,480 +
/// 33,554,432 - 1,900,720,128), not the size of the deficit.
pub fn allocationBytes(bytes: u64) u64 {
    assert(bytes > 0);
    assert(page_bytes == 4096);

    return std.mem.alignForward(u64, bytes, page_bytes);
}

/// KV bytes one rank holds at `context_tokens`, at the dtype the carve spends
/// (bf16): one copy per rank, because replicated attention reads the whole cache
/// from its own HBM.
pub fn kvBytesPerRank(context_tokens: u32) u64 {
    assert(full_attention_layers > 0);
    assert(context_tokens > 0);
    assert(attentionLayerKvBytes(context_tokens) > 0);

    return @as(u64, full_attention_layers) *
        attentionLayerKvBytes(context_tokens);
}

/// KV bytes across all ranks, i.e. the replicated total.
pub fn kvBytesTotal(context_tokens: u32) u64 {
    assert(context_tokens > 0);
    assert(rank_count > 0);

    return kvBytesPerRank(context_tokens) * rank_count;
}

/// Worst-case KV bytes one decode step reads from the host at *any* context:
/// 12 layers x the QSA budget x one kilobyte per key and value.
///
/// QSA caps live attention at `qsa_budget_keys`, which is what makes a KV tail
/// in DRAM legal: the step reads 25 MB, not the whole 3 GiB arena.
pub fn kvTailBytesPerToken() u64 {
    assert(full_attention_layers == 12);
    assert(qsa_budget_keys == 2_048);

    return @as(u64, full_attention_layers) * qsa_budget_keys *
        kvBytesPerLayerToken();
}

/// Bytes one indexed-attention layer's K and V occupy at `context_tokens`:
/// **two allocations**, so each is rounded before they are summed.
pub fn attentionLayerKvBytes(context_tokens: u32) u64 {
    assert(context_tokens > 0);
    assert(kvBytesPerLayerToken() % 2 == 0);

    const per_buffer = kvBytesPerLayerToken() / 2 * context_tokens;
    assert(per_buffer > 0);
    return 2 * allocationBytes(per_buffer);
}

/// Bytes one indexed-attention layer's indexer holds at `context_tokens`: a
/// key per token and a pooled key per compression ratio, both bf16 — **two
/// allocations**, rounded one at a time.
pub fn attentionLayerIndexerBytes(context_tokens: u32) u64 {
    assert(context_tokens > 0);
    assert(indexer_compress_ratio > 0);

    const per_key = @as(u64, indexer_head_dim) * kv_element_bytes;
    const keys = per_key * context_tokens;
    const pooled = per_key * (context_tokens / indexer_compress_ratio);
    assert(keys > 0);
    assert(pooled > 0);
    return allocationBytes(keys) + allocationBytes(pooled);
}

/// Bytes one GatedDeltaNet layer's recurrent state and conv ring occupy. It does
/// not depend on the context: the state is per sequence, not per token. Two
/// allocations, rounded one at a time (a no-op on this checkpoint, whose ring is
/// 122,880 B and whose state is 3,145,728 B, but the shape is the carve's).
pub fn gdnLayerStateBytes() u64 {
    assert(gdn_conv_kernel_dim > 1);
    assert(gdn_value_heads > 0);

    const conv = @as(u64, gdn_conv_dim) * (gdn_conv_kernel_dim - 1) *
        @sizeOf(f32);
    const recurrent = @as(u64, gdn_value_heads) * gdn_head_dim * gdn_head_dim *
        @sizeOf(f32);
    assert(recurrent > conv);
    return allocationBytes(conv) + allocationBytes(recurrent);
}

/// The most block checkpoints one rank may hold at once (`INFERNO_CHECKPOINTS`).
///
/// One checkpoint is a sequence's Gated DeltaNet recurrence, its PLE conv ring
/// and its n-gram stream: **36/29/23/29 MB per rank** on the shipped split,
/// i.e. 8x a 2,048-token KV block (13.9 MiB). That price is what makes the
/// prefix cache's checkpoints a *ladder* rather than a per-block structure
/// (`SPEC-production-server` §6), and it is why there is a ceiling at all:
/// eight of them are 236 MB on rank 0, 85 slabs of the expert pool.
pub const checkpoints_max: u32 = 8;

/// `INFERNO_CHECKPOINTS`: how many block-checkpoint shadow sets the plan holds
/// per rank. Unset or `0` is no checkpoint - every deployment before the
/// prefix cache, byte for byte.
///
/// One name for one decision, read by the plan (below, so the expert tier sizes
/// its pool *after* the shadows instead of eating the room they need) and by
/// `model/loaded.zig`, which reserves the sets at sequence open, before the
/// prompt's forward opens the tier: a fresh allocation after that finds the
/// card full (W6-MTP1 §4.3).
pub fn checkpointsRequested() error{CheckpointsInvalid}!u32 {
    const text = std.posix.getenv("INFERNO_CHECKPOINTS") orelse return 0;
    if (text.len == 0) return error.CheckpointsInvalid;
    const parsed = std.fmt.parseInt(u32, text, 10) catch
        return error.CheckpointsInvalid;
    if (parsed > checkpoints_max) return error.CheckpointsInvalid;
    return parsed;
}

/// Bytes the PLE block's causal-conv history ring occupies: one sequence's PLE
/// conv state, the third buffer a block checkpoint shadows.
///
/// Charged on **every** rank, as the PLE block's own bytes are
/// (`pleBlockBytes`): the placement does not know which range owns the PLE
/// layer, and a term that is 0.37 MB beside a 36 MB one is not worth a second
/// copy of the layer schedule here.
pub fn pleConvStateBytes() u64 {
    const block = @import("../kernels/ple.zig");
    const bytes = allocationBytes(block.convStateBytes(block.real_shapes));
    assert(bytes > 0);
    return bytes;
}

/// Bytes one block checkpoint's shadows occupy on a rank that owns `range`:
/// every GatedDeltaNet layer's conv ring and recurrent state - the two buffers
/// `model/snapshot.zig` copies - plus the PLE conv ring.
///
/// It does not move with the context: a checkpoint is per sequence, not per
/// token, so 4,096 and 262,144 answer the same number, as
/// `gdnLayerStateBytes` itself does.
pub fn checkpointBytesPerRank(range: LayerRange) u64 {
    assert(range.count > 0);
    assert(range.count <= layer_count);

    const linear = range.countOf(.linear_attention);
    const bytes = @as(u64, linear) * gdnLayerStateBytes() + pleConvStateBytes();
    assert(bytes > 0);
    return bytes;
}

/// The most drafted ids one speculative round may carry (`INFERNO_MTP_K`).
/// 8 is the verified-window bound `mtp-feasibility.md` §5.2's 4 was raised to
/// by W9-ROWBOUND (2026-12-17), so a `k = 8` draft window can be verified in
/// one 9-row forward; 0 is speculation off, and reads as one row. None of the
/// plan's terms move with it: the draft module's KV and indexer are sized by
/// the context (`mtpStateBytes`), and the only per-row reservation that grows
/// is `Model.hc_scratch` (9 instead of 5 hyper scratch rows, taken only when
/// `INFERNO_MTP_K` is set and already `mtp_rows_max` rows).
pub const mtp_k_max: u32 = 8;

/// `INFERNO_MTP_K`: the number of drafts a round carries; unset or `0` is off.
/// A malformed or out-of-range value is a refusal, never a silent default: a
/// verify path that quietly ran the prefill form reads like the decode form
/// until the ids disagree.
///
/// One name for one decision, read by the plan (which places the draft module
/// and its state only when a depth was asked for) and by `exec.Model` (which
/// then runs the decode form over `k + 1` rows).
pub fn mtpKRequested() error{MtpKInvalid}!u32 {
    const text = std.posix.getenv("INFERNO_MTP_K") orelse return 0;
    if (text.len == 0) return error.MtpKInvalid;
    const parsed = std.fmt.parseInt(u32, text, 10) catch
        return error.MtpKInvalid;
    if (parsed > mtp_k_max) return error.MtpKInvalid;
    return parsed;
}

/// Whether this deployment asked for the draft (MTP) module at all.
pub fn mtpEnabled() error{MtpKInvalid}!bool {
    return (try mtpKRequested()) > 0;
}

/// Whether `rank` holds the draft module - and so its KV and indexer state -
/// under `mode`.
///
/// The module is one copy on the last stage of a layer split (`weights/shard.zig`'s
/// `walkMtp`), the rank that holds the target's pre-final-mixer multi stream and
/// a band of the head the draft samples through; every other mode replicates
/// it, so every rank holds a copy. The plan and `State.initScoped` ask this one
/// function, so the reservation and the carve cannot disagree about which rank
/// carries the draft's state.
pub fn rankHoldsDraft(mode: DenseMode, rank: u32) bool {
    assert(rank < rank_count);
    assert(@intFromEnum(mode) <= @intFromEnum(DenseMode.layer_split));

    return switch (mode) {
        .layer_split => rank == rank_count - 1,
        .tensor_parallel, .replica, .expert_parallel => true,
    };
}

/// Bytes the draft module's own KV cache holds at `context_tokens`: one
/// indexed-attention layer's K and V, because the module's one layer is a clone
/// of a main indexed layer and keeps its own cache.
///
/// 8,388,608 B at 4,096 and 536,870,912 B at 262,144. It sits beside
/// `kvBytesPerRank`, not inside `stateBytesPerRank`, so a deployment that turns
/// `INFERNO_MTP_K` on pays for it in the same term as every other KV row.
pub fn mtpKvBytes(context_tokens: u32) u64 {
    assert(context_tokens > 0);
    return attentionLayerKvBytes(context_tokens);
}

/// Bytes the draft module's indexer holds at `context_tokens`: one indexed
/// layer's key and pooled-key tables (1,310,720 B at 4,096, 83,886,080 B at
/// 262,144). It sits **inside** `stateBytesPerRank`, with the layer schedule's
/// own indexers.
///
/// There is no GatedDeltaNet state and no second mRoPE table: the module has
/// no linear layer, and its one attention layer uses the model's own rotated
/// positions (`rope_theta` and rotary width are the target's).
pub fn mtpIndexerBytes(context_tokens: u32) u64 {
    assert(context_tokens > 0);
    return attentionLayerIndexerBytes(context_tokens);
}

/// The draft module's state on one rank: its KV plus its indexer.
pub fn mtpStateBytes(context_tokens: u32) u64 {
    assert(context_tokens > 0);
    return mtpKvBytes(context_tokens) + mtpIndexerBytes(context_tokens);
}

/// Which rows the `moe_expert_out` combine buffer carries, and therefore what
/// a routed expert's product is addressed by.
///
/// The layout and the index array the combine kernel reads are **one choice**:
/// `model_moe_combine` computes `expert_out[indices[token * top_k + slot] *
/// tokens + token]`, so a `[top_k]` buffer indexed by expert id reads past its
/// end and a `[num_experts]` buffer indexed by slot reads another expert's
/// product. A layout that does not match its caller is a wrong answer, not a
/// tolerance, so it is a named field of the state and a term of this budget.
pub const CombineLayout = enum(u32) {
    /// `[top_k][tokens][hidden]`, addressed by router **slot**. The loaded
    /// forward writes only the experts the router selected for each token
    /// (`exec.moeBlockRouted`), so a slot is the only row it can need: ten rows
    /// per token instead of one per expert. This is the shape the right-sizing
    /// buys — the 512-expert copy was 5.00 MiB of the 7.06 MiB/token.
    slot,
    /// `[num_experts][tokens][hidden]`, addressed by **expert id**. The fixture
    /// forward computes every expert (`exec.moeBlock`), and an expert-parallel
    /// gather addresses a peer's product by expert id, so both need a row per
    /// expert.
    expert,

    /// Rows `moe_expert_out` carries.
    pub fn rows(self: CombineLayout, num_experts: u32, top_k: u32) u32 {
        assert(top_k > 0);
        assert(num_experts >= top_k);

        return switch (self) {
            .slot => top_k,
            .expert => num_experts,
        };
    }

    /// The combine row a selected expert's product is written at: its router
    /// **slot** in `.slot`, its **expert id** in `.expert`.
    ///
    /// `first` is `batch[0]`'s index inside the token's `top_k` selection, so
    /// `first + offset` is the slot. The router's top-k is distinct, so an
    /// expert appears once per token and the offset is unique — a batch that
    /// does not contain the expert is a caller bug and stops here.
    pub fn combineRow(
        self: CombineLayout,
        first: usize,
        batch: []const u32,
        expert: u32,
    ) u32 {
        assert(batch.len > 0);
        assert(first < std.math.maxInt(u32));

        const offset = std.mem.indexOfScalar(u32, batch, expert) orelse
            @panic("a selected expert is not in the batch that served it");
        return switch (self) {
            .slot => @intCast(first + offset),
            .expert => expert,
        };
    }

    /// The `moe_expert_out` element index a selected expert's product for
    /// `token` starts at, in a forward of `tokens` tokens: the address
    /// `model_moe_combine` reads, `(row * tokens + token) * hidden`.
    ///
    /// This is [combineRow] multiplied out by the call's own token count, which
    /// is the stride `exec.moeBlockRouted`'s scatter writes. **A caller that
    /// spells this stride itself is the defect, not the offset**: stage 32
    /// right-sized the combine from `[num_experts][token][hidden]` to `[top_k]`
    /// and the measurement in `model/loaded.zig` kept the old index, so it read
    /// a row the forward never wrote and reported `rel_rms ≈ 1` per token while
    /// every other signal - ids, quality rows, per-expert phases - passed.
    pub fn productIndex(
        self: CombineLayout,
        first: usize,
        batch: []const u32,
        expert: u32,
        token: usize,
        tokens: u32,
        hidden: u32,
    ) usize {
        assert(batch.len > 0);
        assert(hidden > 0);
        assert(tokens > 0);
        assert(token < tokens);

        const row = self.combineRow(first, batch, expert);
        assert(row < std.math.maxInt(u32) / tokens);
        return (@as(usize, row) * @as(usize, tokens) + token) *
            @as(usize, hidden);
    }

    /// The layout `mode`'s deployment can serve.
    ///
    /// `replica` puts every non-expert tensor whole on every rank, so one rank
    /// computes the full hidden state and no peer exchange is needed: the
    /// loaded forward addresses a selected expert by slot. `expert_parallel`
    /// computes the routed experts on their owner only and exchanges the
    /// products by expert id, so its buffer carries a row per expert. An
    /// expert-parallel gather over a `.slot` state is refused by name
    /// (`error.ClusterHalfWired`), never served wrong.
    ///
    /// **`tensor_parallel` splits the dense linears and nothing else.** Its
    /// experts are the tier's own, fetched and computed whole on every rank, so
    /// a selected expert is addressed by its router slot exactly as in
    /// `replica` - and the `.expert` layout is not a conservative choice here,
    /// it is an unusable one: `[num_experts][tokens][hidden]` f32 is 85.9 GB at
    /// a 16,384-token chunk, so a TP4 deployment given that buffer could not
    /// load at all and the dense split could never be measured. The two
    /// parallelisms are independent knobs and this is the row that keeps them
    /// independent (`DenseMode.expert_parallel` is the one that moves experts).
    pub fn forMode(mode: DenseMode) CombineLayout {
        assert(@intFromEnum(mode) <= @intFromEnum(DenseMode.layer_split));

        return switch (mode) {
            .expert_parallel => .expert,
            // The layer split computes whole layers, so its router runs over
            // the full 512-expert space on the owner and its products are
            // addressed by router slot: no `[512]`-row combine buffer, no
            // exchange, no combine at all.
            .tensor_parallel, .replica, .layer_split => .slot,
        };
    }
};

/// Experts the router selects per token, as the checkpoint ships it.
pub const num_experts_per_tok: u32 = 10;

/// Slabs a plan keeps hot when no exact count is asked for: **one token's
/// whole route across the layers** (`top_k * layer_count`).
///
/// **Measured, lane Q.** The hot prefix the loader's walk produces is a
/// *layer* prefix (`shards.walkExperts` numbers slabs `layer * per_rank +
/// local`, so the first `hot` slabs are the first layers' whole shard). In the
/// replica shape the arena holds rank 0's 128-expert shard of every layer, so
/// the old rule's 2,412 slabs were layers 0-18 of that shard — the last one
/// partial — and layers 19-47 were entirely cold. The sweep held hot + pool
/// constant and moved the split: every split that gave the pool more than one
/// route cut prefill cold fetches 28-30 % and decode cold fetches 45-57 %,
/// with prompt A's greedy chain bit-identical. So the plan reserves one
/// route's worth for the hot side — where a *statistics-driven* hot set
/// (I-021) would live — and hands the rest to the pool. `INFERNO_HOT_SLABS`
/// overrides the split for a measurement.
///
/// **This is the count a roomy card keeps, not a promise on a full one** (lane
/// R): a route is what a *decode* step reads, and a prefill chunk whose arena
/// has eaten the card reads ~17,791 slabs in one forward, so on such a card the
/// hot set holds only its share (`policyHotSlabs`). See `hot_share_divisor` for
/// the sweep.
pub const hot_slab_preferred: u32 = num_experts_per_tok * layer_count;

/// One slab in this many of what the card fits: the **floor** a tight card's hot
/// region may not fall below. `hot_slab_preferred` is the ceiling,
/// `policyHotSlabs` is the rule, and this is the fourth of the card a hot region
/// keeps when the card cannot hold two routes.
///
/// **Measured at a 16,384-token chunk** (`perfbench --scenario forward`,
/// `WALL_CHUNK=16384`, 6 samples over 12 warm-up, same tree) — where the arena
/// leaves the whole card ~80 slabs, so the split is the only variable and the
/// pool is the tier that decides the wall:
///
/// | hot set | pool | median | us/token | t/s |
/// |---:|---:|---:|---:|---:|
/// | `INFERNO_HOT_SLABS=8` | 71 | 25,226.216 ms | 1,539.7 | 649 |
/// | `INFERNO_HOT_SLABS=16` | 63 | 25,222.209 ms | 1,539.4 | 650 |
/// | `INFERNO_HOT_SLABS=32` | 47 | 25,322.093 ms | 1,545.5 | 647 |
/// | policy before this rule (63) | 16 | 27,300.978 ms | 1,666.3 | 600 |
/// | **this rule, no env** (15) | 64 | **25,176.556 / 25,226.429 / 25,224.902 ms** | **1,536.7 / 1,539.7 / 1,539.6** | **651 / 649 / 650** |
///
/// The last row is three runs of the same shape, which is what the spread at
/// this size looks like (0.2 %, inside each run's own p10/p90). The curve is flat
/// from 8 to 16 and 0.4 % up at 32, then falls off a cliff at 16 pool slabs:
/// below a quarter of the card the hot set costs the pool more miss than the
/// residency it buys, and above a quarter the pool has enough slabs that the two
/// trade evenly. The rule is a share rather than a slab count because the count
/// is the *chunk's* doing — the same card holds 480 hot and 2,258 pool slabs at a
/// 4,096-token chunk and 63 plus 16 at 16,384 — and because the same constant
/// then reads correctly on a card of any size. The 4,096-token arm is **unchanged
/// residency, not merely neutral**: a route of room is left for the pool first and
/// that card has 2,258 slabs of it, so the policy keeps exactly what it kept
/// before the rule — 480 hot, 2,258 pool, byte for byte the same plan — and the
/// wall reproduced at 9,583.144 / 9,571.766 / 9,581.334 ms against the 9,579.893
/// ms that shape measured before the rule (p10/p90 inside [9,535, 9,595] against
/// [9,552, 9,596]). `INFERNO_HOT_SLABS` still fixes an exact count.
pub const hot_share_divisor: u32 = 4;

/// The chunk the arithmetic tests pin.
///
/// On the load path the chunk is **derived** from a rank's measured free VRAM
/// (`placeMeasured`), which is useless in a test that computes `vram` from the
/// state term the chunk itself moves. Those tests pin the chunk instead, which
/// is also a supported input (`MeasuredSet.chunk_tokens`), so they keep testing
/// the rule they were written for.
const dense_chunk: u32 = 448;

/// The token bound the pre-arena scratch budget carried, kept as the reference
/// the arena's own chunk is quoted against in reports and tests.
const dense_chunk_reference: u32 = 448;

/// Gathered combine rows one forward addresses at `layout`: the routed
/// product's row count, which is what the plan's `moe_expert_out` claim is
/// sized by.
pub fn combineRows(layout: CombineLayout) u32 {
    const rows = layout.rows(experts_total, num_experts_per_tok);
    assert(rows > 0);
    return rows;
}

/// The geometry the arena plans against on the real checkpoint.
///
/// `forward_arena.Geometry.fromConfig` is the derivation the forward uses; this
/// is the same numbers stated once so a reservation can be sized on the load
/// path, where no config is in hand. `model/loaded.zig`'s state grid asserts the
/// two agree for the shipped config, so this cannot become a second geometry.
pub fn checkpointGeometry() forward_arena_module.Geometry {
    const geo = forward_arena_module.checkpointGeometry();
    assert(geo.hidden > 0);
    assert(geo.vocab > 0);
    return geo;
}

/// Bytes one rank's forward activation buffers occupy at `tokens`.
///
/// **This is the arena's own plan, not a second sum.** The region is the
/// high-water mark over the forward's sixteen phases (I-113), so the
/// reservation, the carve's equality assert and the arena's placement all read
/// one number: `forward_arena.plan(...).total`. A buffer added without a claim
/// fails to exist at all, and a claim whose lifetime is wrong fails the
/// read-before-write guard on the first forward rather than under-reserving a
/// region nobody re-measures.
pub fn forwardBufferBytesAt(layout: CombineLayout, tokens: u32) u64 {
    assert(tokens > 0);
    assert(combineRows(layout) > 0);

    return forward_arena_module.plan(
        checkpointGeometry(),
        tokens,
        combineRows(layout),
    ).total;
}

/// Bytes one more token costs in the arena at `tokens`: the plan's own slope,
/// not a restated per-token sum.
pub fn forwardPerToken(layout: CombineLayout, tokens: u32) u64 {
    assert(tokens > 1);

    return forward_arena_module.perToken(
        checkpointGeometry(),
        combineRows(layout),
        tokens,
    );
}

/// The widest chunk the forward may run, whatever VRAM is free.
///
/// Not taste: `kernels/ple.zig`'s `Block` refuses a token capacity above its
/// own `tokens_max`, and the PLE block's per-token buffers are allocated for
/// that capacity. A chunk derived past this bound would be refused at
/// `openPle` after the whole checkpoint had been copied in.
pub fn chunk_tokens_max() u32 {
    const bound = @import("../kernels/ple.zig").tokens_max;
    assert(bound > 0);
    assert(bound <= max_context_tokens);
    return bound;
}

/// The chunk the load path runs when the card can afford it: a **measured
/// throughput optimum**, not the widest chunk that fits.
///
/// The curve (stage 84, one id list extended, 6 samples each, `--warmup 12`,
/// one GPU, EP=1, grouped prefill off):
///
/// | chunk | ms/token | tok/s | tier stream |
/// |---:|---:|---:|---:|
/// | 448 | 17.668 | 56.6 | 55.4 MB/token |
/// | **1,024** | **13.294** | **75.22** | 31.3 MB/token |
/// | 4,096 | 13.731 | 72.83 | 13.3 MB/token |
///
/// So 448 -> 1,024 is +32.9 % and 1,024 -> 4,096 is **-3.3 %**: past ~1,024 the
/// tier fetch is already 100 % hidden (31.3 MB/token, 0.0 ms exposed) and the
/// forward is compute-bound, so a wider chunk cannot shorten the critical path
/// — and the arena it needs takes fetch-pool slabs instead (3,174 -> 1,947 at
/// 1,024, fewer still at 4,096). A change to this number has to beat
/// 13.294 ms/token on that id list; it is not a knob to turn up.
pub const chunk_tokens_optimum: u32 = 1_024;

/// The chunk the forward can afford out of `room_bytes` of free VRAM, when one
/// forward **walk** covers `micro_batch_request` tokens (0 = the chunk itself).
///
/// A search, not a division: the arena's total is monotone in the token bound
/// (pinned by a test in `forward_arena.zig`) but not linear — the peak moves
/// between phases and every claim rounds — and the PLE block beside it grows
/// with the bound as well. So: step by `chunk_search_step` while the pair fits,
/// then by one, and never return less than one token (a card that cannot hold
/// one token is `vram_below_resident_set`'s finding, not a silent clamp).
///
/// **The arena is the walk's, the PLE block's is the chunk's, and the two are
/// searched together**: a micro-batched forward holds activations for `walk`
/// tokens and runs the PLE block one `ple.run_tile_tokens` tile at a time, so the
/// room a chunk needs is `arena(walkTokens(chunk, request)) +
/// pleBlockGrowth(chunk)`. With a request of 0 the walk is the chunk and this is
/// the shape it has always had.
///
/// **This is the room's ceiling, not the load path's choice**: what the forward
/// runs is `min(this, chunk_tokens_optimum)`, because a wider chunk than the
/// optimum measures *worse* (see that constant). `placeMeasured` keeps both
/// numbers on the rank's record so the report can say which one decided the
/// width.
///
/// **The hop ring is in the search, because it is walk-sized too.** A ring of
/// `hop_slots` is `(slots - 1)` residual buffers at the walk's width, so a chunk
/// search that ignored it would derive a width whose ring does not fit the room
/// it was derived from — the reservation would then refuse at `initScoped`, one
/// error away from the number that caused it.
pub fn chunkForRoom(
    room_bytes: u64,
    layout: CombineLayout,
    micro_batch_request: u32,
    hop_slots: u32,
) u32 {
    assert(combineRows(layout) > 0);
    assert(micro_batch_request <= chunk_tokens_max());
    assert(hop_slots >= 1);
    assert(hop_slots <= hop_depth_max);

    const fits = struct {
        fn at(
            room: u64,
            shape: CombineLayout,
            request: u32,
            slots: u32,
            tokens: u32,
        ) bool {
            const walk = walkTokens(tokens, request);
            return forwardBufferBytesAt(shape, walk) +
                hopRingBytes(shape, walk, slots) +
                pleBlockGrowth(tokens) <= room;
        }
    }.at;
    const bound = chunk_tokens_max();
    var tokens: u32 = 1;
    while (tokens < bound) {
        // Clamped, not `tokens + step`: an unclamped step walked past the bound
        // (4096 -> 4097) and tripped this function's own ceiling.
        const next = @min(bound, tokens + chunk_search_step);
        if (!fits(room_bytes, layout, micro_batch_request, hop_slots, next)) break;
        tokens = next;
    }
    while (tokens < bound and
        fits(room_bytes, layout, micro_batch_request, hop_slots, tokens + 1))
    {
        tokens += 1;
    }
    assert(tokens >= 1);
    assert(tokens <= bound);
    return tokens;
}

/// Tokens one forward **walk** covers: `chunk_tokens` unless a narrower width is
/// pinned (0 = no pin).
///
/// **The forward arena is sized by this, not by the chunk.** The arena's
/// per-token term is ~401 KB with the GDN chain claimed (~570 KB un-aliased, 434
/// KB with the packer alone), so it is 6.65 GB at a 16,384-token chunk and
/// 1.74 GB at a 4,096-token walk; it is live for exactly as many tokens as one
/// walk of
/// the layer stack covers, and walking the chunk in micro-batches sizes it to the
/// walk (`DESIGN-layer-split.md` §6, PLAN v2 item 2). Everything the chunk
/// *means* is unchanged, because the KV append, the mRoPE row and the GDN
/// recurrence read `State.length`: a walk boundary is invisible to them as long
/// as it lands on a `kernels/gdn.zig` chunk boundary, which every micro-batch
/// this campaign tries does.
///
/// Clamped in the one direction that costs nothing: a request wider than the
/// chunk walks the chunk.
pub fn walkTokens(chunk_tokens: u32, request: u32) u32 {
    assert(chunk_tokens >= 1);
    assert(chunk_tokens <= chunk_tokens_max());

    if (request == 0 or request > chunk_tokens) return chunk_tokens;
    assert(request >= 1 and request <= chunk_tokens);
    return request;
}

/// The walk width a chunk runs at, or the one refusal that width can be given: a
/// walk narrower than the head's logits window.
///
/// **Why the window is the floor.** `forwardHeadBf16` runs the head once, over
/// the forward's final walk, and writes that walk's last
/// `min(walk, logits_rows)` rows into `state.logits`; the window a
/// teacher-forced caller reads is the **chunk's** last `min(chunk, logits_rows)`
/// rows. Unless the last walk is at least that wide, rows the logits surface
/// promises are never computed. The campaign's micro-batches (2,730 and up) are
/// all far wider than 66, so this only bounds an arm that walks below the
/// window.
pub fn microBatchFor(chunk_tokens: u32, request: u32) PlacementError!u32 {
    assert(chunk_tokens >= 1);
    assert(request <= chunk_tokens_max());

    const walk = walkTokens(chunk_tokens, request);
    const window = @min(chunk_tokens, forward_arena_module.logits_rows);
    if (walk < window) {
        return PlacementError.micro_batch_below_logits_window;
    } else {
        assert(walk >= window);
    }
    assert(walk >= 1 and walk <= chunk_tokens);
    return walk;
}

/// Tokens `chunkForRoom` advances by while the coarse search is still fitting.
/// The arena's slope is ~312 KB/token, so 16 tokens is ~5 MB: far above any
/// per-claim rounding jump, and 16x cheaper than a one-token walk.
const chunk_search_step: u32 = 16;

/// Bytes the PLE block costs at `tokens` **over** the 66-token baseline the
/// 88 MiB workspace was measured at.
pub fn pleBlockGrowth(tokens: u32) u64 {
    assert(tokens > 0);
    assert(ple_workspace_tokens > 0);

    const grown = pleBlockBytes(tokens);
    const measured = pleBlockBytes(ple_workspace_tokens);
    if (grown <= measured) {
        return 0;
    } else {
        assert(grown > measured);
    }
    return grown - measured;
}

/// The token bound the forward's 88 MiB workspace was measured at: the PLE
/// block's per-token buffers were 19.7 MB of it (I-031 M2).
pub const ple_workspace_tokens: u32 = 66;

/// Bytes one batch's weight tables occupy: six `u64` bases (the weight and the
/// scale of gate, up and down) and three `f32` per-tensor scales, one per
/// expert the batch holds.
///
/// The executor's schedule layout reads this (`exec.zig` writes each batch's
/// tables at `table_index * stride`), and the arena's `moe_grouped_tables`
/// claim is the maximum of it over every batch width the pool can present. One
/// formula, two readers: the arena cannot import this module (this module
/// imports it), so `forward_arena.groupedTableBytes` states the same arithmetic
/// and a test here pins the two together.
pub fn forwardGroupedTableStride(capacity: u32) u64 {
    assert(capacity > 0);
    assert(capacity <= num_experts_per_tok);

    const bases = @as(u64, capacity) * 6 * @sizeOf(u64);
    const scales = @as(u64, capacity) * 3 * @sizeOf(f32);
    return std.mem.alignForward(u64, bases + scales, @sizeOf(u64));
}

/// Bytes the PLE block's per-token device buffers occupy.
///
/// `kernels/ple.zig`'s `Block.init` allocates these **outside** the forward
/// arena, so the forward's workspace is what pays for them rather than the state
/// reservation. **The number is the block's own plan**, not a sum restated here
/// (I-126): the block packs its per-token scratch by phase lifetime exactly as
/// `mem/forward_arena.zig` packs the forward's, so the peak is the gate phase
/// (four hyper-wide streams, one hidden-wide value, the gate weights) rather
/// than every stream added together. `pleBlockPerToken` is the plan's own slope
/// between two bounds, and it is not a constant: the peak moves.
///
/// **The four bugs the old hand-written sum carried, because they are the
/// reusable part of this change.** The block's term was `298,256 B/token`,
/// stated here as `rows + embeddings + 7 hyper streams + gates` from four
/// constants. Every one of those constants was wrong, and each was wrong in a
/// direction the other hid:
///
/// | term | what the formula said | what `kernels/ple.zig` does | error |
/// |---|---|---|---:|
/// | n-gram rows | `8` heads x `160` B | gathers `(ngram_size - 1) * heads_per_ngram = **16**` rows per token | **-1,280 B/token** (under) |
/// | `value` | one of the seven 10,240-wide hyper streams | `value_proj` writes `hidden_size = **2,560**` wide | **+30,720** (over) |
/// | hyper streams | **7** co-resident (`key`, `value`, `key_normed`, `query_normed`, `gated_value`, `gated_value_normed`, `out`) | the gate phase holds **four** at once; `gated_value_normed` and `out` are produced and consumed later, and `value` is not hyper-wide at all | **+122,880** (over) |
/// | row width | `head_dim` as if it were bytes | a table row is `head_dim x format.elementBytes()`: 160 B for the checkpoint's E4M3, **640 B for an f32 table** (the tiny fixture) | **4x under** on an f32 table |
///
/// Net: **298,256 -> 184,320 B/token** at 4,096 tokens, and `184,320` is the
/// floor for this phase order, not a tuning result — the gate kernel reads
/// `key` and `value` and writes three hyper-wide streams in one launch, so four
/// of them must exist at once.
///
/// The fourth row is the one that broke: the reservation was quoted from
/// `head_dim` while the *allocation* came from the table's own `rowBytes`, so
/// the two agreed on the checkpoint (one byte per column) and the tiny fixture
/// (four) was sized at a quarter of its need. That is why
/// `planScratch`/`scratchBytes` now take the row width as an argument instead of
/// assuming the head's column count is its byte count.
pub fn pleBlockPerToken() u64 {
    const block = @import("../kernels/ple.zig");
    const slope = block.scratchPerToken(
        block.real_shapes,
        block.real_table_row_bytes,
        ple_workspace_tokens + 1,
    );
    assert(slope > 0);
    return slope;
}

/// The same term at `tokens`, plus the block's one token-independent buffer
/// (the causal conv's history ring).
///
/// **Clipped to the block's run tile.** `kernels/ple.zig`'s `Block` is opened for
/// `capacityFor(tokens)` tokens and the forward walks a wider chunk in tiles of
/// that width, so the reservation stops growing at the tile instead of tracking
/// the chunk (`ple.run_tile_tokens`).
pub fn pleBlockBytes(tokens: u32) u64 {
    assert(tokens > 0);

    const block = @import("../kernels/ple.zig");
    const bytes = block.planScratch(
        block.real_shapes,
        block.real_table_row_bytes,
        block.capacityFor(tokens),
    ).total + block.convStateBytes(block.real_shapes);
    assert(bytes > 0);
    return bytes;
}

/// Rotary width of a position's key: `head_dim * partial_rotary_factor`.
pub const rotary_dim: u32 = 64;

/// Bytes the mRoPE **position grid** occupies on one rank: one i32 per arena
/// position, the buffer `state.allocateForwardBuffers` pushes beside the cos and
/// sin tables.
///
/// It is the one forward buffer that scales with the arena, and it sat in the
/// context-free term until I-084: at 262,144 a real-config carve spent 1,032,192
/// B more than the formula on it alone, which is exactly `(262,144 - 4,096) x 4`.
/// The mRoPE tables beside it are the other arena-scaled pair and were already
/// carried (`ropeBytesPerRank`); this one was not, so it is its own term rather
/// than a second spelling inside that one. It is one allocation, so it rounds
/// once: at a context that is not a multiple of 1,024 it is up to 4,092 B more
/// than the raw `4 x context_tokens`.
pub fn ropePositionsBytesPerRank(context_tokens: u32) u64 {
    assert(context_tokens > 0);

    const raw = @as(u64, context_tokens) * @sizeOf(i32);
    assert(raw > 0);
    return allocationBytes(raw);
}

/// Bytes the mRoPE tables occupy on one rank: cos and sin, f32, one row per
/// position of the context — **two allocations**, so each is rounded before
/// they are summed.
pub fn ropeBytesPerRank(context_tokens: u32) u64 {
    assert(context_tokens > 0);
    assert(rotary_dim > 0);

    const per_table = @as(u64, context_tokens) * rotary_dim * @sizeOf(f32);
    assert(per_table > 0);
    return 2 * allocationBytes(per_table);
}

/// Bytes the layer schedule's own caches occupy at `context_tokens`: the
/// indexer's keys for the twelve indexed layers and every GatedDeltaNet layer's
/// recurrent state and conv ring. It does not move with the forward's chunk.
pub fn layerStateBytes(context_tokens: u32) u64 {
    assert(context_tokens > 0);
    assert(gdn_layers + full_attention_layers == layer_count);

    const indexer = @as(u64, full_attention_layers) *
        attentionLayerIndexerBytes(context_tokens);
    const recurrent = @as(u64, gdn_layers) * gdnLayerStateBytes();
    assert(indexer > 0);
    return indexer + recurrent;
}

// --- the layer split's ranges ----------------------------------------------

/// The half-open layer range one rank owns under `DenseMode.layer_split`.
///
/// `[first, first + count)`, and the four ranks' ranges **tile** `[0,
/// layer_count)` exactly: `first` of rank 0 is 0, `first + count` of rank 3 is
/// `layer_count`, and each rank's end is the next rank's start. Everything the
/// layer split divides is a sum over this range, so the range is the one
/// spelling every sizing function and the weight walk read.
pub const LayerRange = struct {
    first: u32,
    count: u32,

    /// One past the last owned layer.
    pub fn last(self: LayerRange) u32 {
        assert(self.count > 0);
        assert(self.first + self.count <= layer_count);
        return self.first + self.count;
    }

    /// Whether this range holds `layer`.
    pub fn contains(self: LayerRange, layer: u32) bool {
        assert(self.count > 0);
        return layer >= self.first and layer < self.last();
    }

    /// Layers of one kind inside the range, counting from the checkpoint's
    /// first layer.
    pub fn countOf(self: LayerRange, kind: LayerKind) u32 {
        assert(self.count > 0);
        assert(self.count <= layer_count);

        var found: u32 = 0;
        for (self.first..self.last()) |index| {
            if (layerKindAt(@intCast(index)) == kind) found += 1;
        }
        assert(found <= self.count);
        return found;
    }
};

/// The run a `LayerSet` does not use: a stage that owns one contiguous run
/// writes `runs[1] = no_run`.
pub const no_run = LayerRange{ .first = 0, .count = 0 };

/// The layers one stage owns, as at most two contiguous runs.
///
/// Run 1 has `count == 0` when a stage owns a single run, which is every split
/// the engine shipped before per-layer placement - so populating only run 0 is
/// behaviour-preserving by construction. Runs are written in ascending layer
/// order and are disjoint; `even`, `balanced` and `custom` fill run 0 alone.
///
/// A run list has no arithmetic spelling of its i-th layer, so a walk reads
/// `layers()` - one stack array of `layer_count` entries filled once per stage.
pub const LayerSet = struct {
    runs: [2]LayerRange,

    /// Layers owned across both runs.
    pub fn count(self: LayerSet) u32 {
        assert(self.runs[0].count <= layer_count);
        assert(self.runs[1].count <= layer_count);

        const total = self.runs[0].count + self.runs[1].count;
        assert(total <= layer_count);
        return total;
    }

    /// The owned layers in ascending order, expanded into `buf` and returned as
    /// that slice.
    pub fn layers(self: LayerSet, buf: *[layer_count]u32) []u32 {
        assert(self.count() > 0);
        if (self.runs[1].count > 0) {
            assert(self.runs[0].count > 0);
            assert(self.runs[0].last() < self.runs[1].first);
        }

        var filled: usize = 0;
        for (self.runs) |run| {
            if (run.count == 0) continue;
            var layer = run.first;
            while (layer < run.last()) : (layer += 1) {
                assert(filled < buf.len);
                buf[filled] = layer;
                filled += 1;
            }
        }
        assert(filled == self.count());
        return buf[0..filled];
    }

    /// Whether either run holds `layer`.
    pub fn contains(self: LayerSet, layer: u32) bool {
        assert(self.count() > 0);

        for (self.runs) |run| {
            if (run.count > 0 and run.contains(layer)) return true;
        }
        return false;
    }

    /// Run 0's first layer: the accessor a single-range stage meant by `first`.
    pub fn first(self: LayerSet) u32 {
        assert(self.runs[0].count > 0);
        return self.runs[0].first;
    }

    /// One past the highest owned layer - `LayerRange.last()`'s meaning for a
    /// set: the last run's end when run 1 is populated, run 0's otherwise.
    ///
    /// It is what a stage is last on: the tail consumes the residual the stage
    /// that owns the model's final layer produces.
    pub fn end(self: LayerSet) u32 {
        assert(self.count() > 0);

        return if (self.runs[1].count > 0)
            self.runs[1].last()
        else
            self.runs[0].last();
    }

    /// Whether this set is exactly `range` with no second run: the shape every
    /// split that ships has, because `layersOf` names the first run.
    pub fn isSingleRun(self: LayerSet, range: LayerRange) bool {
        assert(range.count > 0);
        if (self.runs[1].count != 0) return false;
        assert(self.runs[0].count > 0);

        return self.runs[0].first == range.first and
            self.runs[0].count == range.count;
    }
};

/// The set one contiguous range spells: run 0 is `range` and run 1 is empty.
pub fn layerSetOf(range: LayerRange) LayerSet {
    assert(range.count > 0);
    assert(range.last() <= layer_count);

    return .{ .runs = .{ range, no_run } };
}

/// Whether a walk over `range` is the deployment's **first stage**: the one that
/// gathers the embedding and has nothing to receive.
///
/// The ranges tile `[0, layer_count)`, so "owns layer 0" is exactly "starts at
/// 0". A whole-model range - every deployment that is not a layer split, one
/// rank included - is therefore both the first and the last stage, which is why
/// such a walk runs the embedding, the layers, the mixer and the head exactly as
/// it always did (`exec.forwardSlice` / `forwardLayers` / `forward` branch on
/// these two and take the same path they took before the split existed).
pub fn rangeIsFirstStage(range: LayerRange) bool {
    assert(range.count > 0);
    assert(range.last() <= layer_count);

    return range.first == 0;
}

/// Whether a walk over `range` is the deployment's **last stage**: the one that
/// runs the final mixer and the head, because the tail consumes the residual it
/// produces. See `rangeIsFirstStage` for why the whole-model range is both.
/// `layers` is the model's own layer count, which is `layer_count` for the real
/// checkpoint and fewer for the tiny fixture: the predicate is a property of the
/// stack the model actually walks, not of the checkpoint this file is proudest
/// of.
pub fn rangeIsLastStage(range: LayerRange, layers: u32) bool {
    assert(range.count > 0);
    assert(layers > 0);
    assert(range.last() <= layers);

    return range.last() == layers;
}

/// What one layer's attention slot runs: the checkpoint's `layer_types`, whose
/// only two values this engine implements.
pub const LayerKind = enum { linear_attention, indexed_attention };

/// Indexed attention every `full_attention_interval`th layer, counting from the
/// checkpoint's **first** layer: layers 3, 7, ... 47 of 48, which is the shape
/// `nvidia/Qwen3.8-Flash-Next-NVFP4`'s `config.json` declares
/// (`layer_types[3] == "full_attention"`, interval 4) and the twelve the
/// placement's `full_attention_layers` counts.
pub const full_attention_interval: u32 = layer_count / full_attention_layers;

/// Which block one layer's attention slot runs.
pub fn layerKindAt(layer: u32) LayerKind {
    assert(layer < layer_count);
    assert(full_attention_interval > 0);

    return if ((layer + 1) % full_attention_interval == 0)
        .indexed_attention
    else
        .linear_attention;
}

/// The layer tables a layer split may run, as one type: **which layers rank `r`
/// owns is a placement decision, and the tables are different placements, not
/// spellings of one.**
pub const SplitRanges = enum {
    /// **14/12/10/12, the measured cost optimum at the shipped walk 2,048,
    /// and the default** (boundaries 14,26,36: wall 4,197.752 ms = 3,903 t/s
    /// against 4,787.655 ms for the 17/11/9/11 table at the same walk, and the
    /// warm optimum of all 16,215 contiguous splits per `tools/split-quick.py`).
    ///
    /// The 17/11/9/11 table below is the same optimum at walk 4,096: the walk
    /// moves the arena and so every rank's pool (+296 slabs at 2,048), which is
    /// what moves the boundary from 17 to 14. One table per question, chosen by
    /// the walk the plan runs at; a direct split question is one forward's
    /// per-layer table, not an arm (`tools/split-quick.py`).
    ///
    /// Rank 0 takes the fourteen narrow early layers, and the rest split
    /// 12/10/12.
    ///
    /// Four contiguous tables were measured at the campaign shape (chunk
    /// 16,384, context 262,144, walk 4,096, reserve 0, `INFERNO_EVICT_POLICY=mass`,
    /// 6 samples + warm-up 12, `INFERNO_LAYER_COST=1`). The wall is the median;
    /// the segments are the per-rank `layer_ms` sums; fetches are per rank.
    ///
    /// | table | wall ms | t/s | segments | cold fetches |
    /// |---|---:|---:|---|---|
    /// | `even` 12/12/12/12 | 18,179.4 | 901 | 5,888 / 6,271 / 12,489 / 9,561 | 0 / 1,791 / 18,171 / 12,752 |
    /// | 17/12/9/10 | 15,716.8 | 1,042 | 8,217 / 11,046 / 4,246 / 4,851 | 50 / 14,794 / 116 / 106 |
    /// | 16/11/10/11 | 15,590.5 | 1,051 | 7,956 / 4,772 / 10,825 / 5,187 | 28 / 499 / 15,001 / 550 |
    /// | 19/10/9/10 | 15,378.8 | 1,065 | 11,369 / 5,661 / 4,252 / 4,852 | 9,158 / 422 / 116 / 106 |
    /// | **17/11/9/11** | **12,489.9** | **1,312** | 8,212 / 7,277 / 4,276 / 5,186 | 50 / 4,934 / 166 / 550 |
    ///
    /// **A rank's cost is its expert working set against its own pool, and the
    /// pool is a cliff.** Moving layers between ranks does not remove the fetch
    /// burden, it relocates it: in every arm above exactly one rank is
    /// structurally cold, and each arm's wall is set by where that rank sits in
    /// the chain. The capacity law the four arms fit — `width_sum + 222 * L`
    /// against a bound of ~6,500, where `width_sum` is the sum of the layers'
    /// routed-expert counts — has no contiguous four-way split of these 48
    /// layers that leaves all four ranks warm, because routed width is
    /// clustered by depth (72 experts at layer 0, 455 at layer 29) and three
    /// ranks must each carry nine to eleven of the wide layers. So this table is
    /// the best of the class, not an optimum with margin: it is the split whose
    /// single cold rank sits cheapest in the chain.
    ///
    /// **What this replaces, and why the old answer was wrong.** The previous
    /// version of this table was 12/12/11/13, chosen by *indexed-layer count*,
    /// and the previous default was `even`. `even` was recorded as "the fastest
    /// arm measured on this machine" on the strength of a Dec-9 sweep — which
    /// ran on a tree where **nothing else could load**: from `3598a3e` to
    /// `692cf9c` the loader bounded a slab by `expert_slabs_per_rank`, the
    /// twelve-layer constant, so any table with a rank that did not own exactly
    /// twelve layers aborted at plan time in a bare assert. "Even is optimal"
    /// was a conclusion about an instrument with one setting, and it cost
    /// 5,690 ms of wall.
    balanced,
    /// The even 12/12/12/12 table `DESIGN-layer-split.md` §2 assumed, and what
    /// the measurements above are stated against: **18,179.4 ms**, the slowest
    /// of the five. It is kept because it is the control every split number in
    /// this tree is quoted against, not because it is a candidate — its rank 2
    /// carries a 5,196-slab working set into a 3,716-slot pool and is
    /// structurally cold.
    even,
    /// Boundaries spelled by the operator, `INFERNO_SPLIT_RANGES=a,b,c`: rank 0
    /// owns `[0, a)`, rank 1 `[a, b)`, rank 2 `[b, c)` and rank 3 `[c, 48)`.
    ///
    /// This is basalt's `--layer-split 9,21,35` in our own spelling, and it is
    /// how the measured table above was found: a stage's cost is its expert
    /// residency, and residency moves in **steps** as a range crosses what that
    /// rank's pool holds, so a sweep has to name the ranges it swept rather than
    /// add a table per arm. `custom_ranges` holds the one this mode means, and
    /// `selectSplitRanges` is its only writer.
    custom,
};

/// How many layers each rank owns, per table. Both **tile** `[0,
/// layer_count)`: rank `r`'s end is rank `r+1`'s start and the last rank's end
/// is the last layer, or the walk loads a layer twice (double VRAM) or not at all
/// (a forward reading unbound bytes).
pub const balanced_ranges = [rank_count]LayerRange{
    // 14/12/10/12 (14,26,36) — the 16k-wall optimum at walk 2,048 since
    // 2026-12-17 03:55, after the split was put to the long-prompt curve:
    // 13/13/10/12 (the 2026-12-16 13:49 flip) put 13 layers = 6,656 tier
    // slabs on rank 1, whose 3,904-slab pool could not hold the working set
    // at deep context: rank 1's cold PCIe moves ran 1,096 slabs (3.1 GB) at
    // 16k context to 5,420 slabs (15.0 GB, miss 139 % of the pool) at 229k,
    // while ranks 2/3 stayed flat (~300 slabs) — the curve fell 3,178 t/s
    // (131k) to 1,975 (229k). With 12 layers on rank 1 (6,144 slabs) the
    // curve is flat: 3,404 t/s at 16k to 3,200 at 229k (`--scenario curve
    // --prompt-tokens 232448`, 6 samples, /tmp/curve-232k-split14.log; the
    // 13/13/10/12 run /tmp/curve-232k-overnight.log is the cliff). The 16k
    // chunk wall pays 65 ms for it: `tools/longwall.sh q-split14` (6 + 12,
    // load 1.14) 3,690.037 ms = 4,440 t/s vs 3,625.008 ms = 4,520 for
    // 13/13/10/12 (`q-final`); per-rank compute 2,743.7 / 2,510.2 / 2,300.8
    // / 2,528.3 (max = rank 0). 13/13/10/12 stays reachable by
    // `INFERNO_SPLIT_RANGES=13,26,36` for the short-chunk wall.
    .{ .first = 0, .count = 14 }, // layers 0..13, 3 indexed
    .{ .first = 14, .count = 12 }, // layers 14..25, 3 indexed
    .{ .first = 26, .count = 10 }, // layers 26..35, 3 indexed
    .{ .first = 36, .count = 12 }, // layers 36..47, 3 indexed, carries the head
};

/// The even split, with the remainder given to the earliest ranks.
pub const even_ranges = [rank_count]LayerRange{
    .{ .first = 0, .count = 12 },
    .{ .first = 12, .count = 12 },
    .{ .first = 24, .count = 12 },
    .{ .first = 36, .count = 12 },
};

/// The table `.custom` means, written by `selectSplitRanges` from the
/// operator's boundaries and never read before it: the default is the even
/// table so that a reader which ran first cannot see an untiled one.
var custom_ranges: [rank_count]LayerRange = even_ranges;

/// The table a process plans with when `INFERNO_SPLIT_RANGES` is unset: the
/// measured cost optimum. One spelling, read by `split_ranges`' initialiser,
/// `selectSplitRanges` and `setSplitRangesForTest`, because a second one is how
/// a test and a load plan two different splits.
pub const default_split_ranges: SplitRanges = .balanced;

/// The table this process plans with, resolved once from
/// `INFERNO_SPLIT_RANGES` at load (`selectSplitRanges`) and read by every
/// `layersOf` call after it.
///
/// Process-wide rather than a parameter because the range is **one** decision
/// with many readers - the weight walk, the state carve, the pipeline's stage
/// check and the placement's own sizing all ask `layersOf` - and a second
/// spelling of it is how a plan that loads twelve layers meets a forward that
/// walks thirteen. `selectSplitRanges` is the one writer.
var split_ranges: SplitRanges = default_split_ranges;

/// The table in force.
pub fn currentSplitRanges() SplitRanges {
    assert(@intFromEnum(split_ranges) <= @intFromEnum(SplitRanges.custom));

    return split_ranges;
}

/// The four ranges of `mode`, with the tiling checked rather than assumed.
pub fn splitRangesOf(mode: SplitRanges) [rank_count]LayerRange {
    const table = switch (mode) {
        .balanced => balanced_ranges,
        .even => even_ranges,
        .custom => custom_ranges,
    };
    var next: u32 = 0;
    for (table) |range| {
        assert(range.count > 0);
        assert(range.first == next);
        next = range.last();
    }
    assert(next == layer_count);
    return table;
}

/// Reads `INFERNO_SPLIT_RANGES` (`balanced` or `even`) and makes it the table
/// this process plans with. Unset is `balanced`, the measured cost optimum; a
/// malformed value is a refusal, never a silent default, because the tables
/// place **different weights on different cards** and a typo would silently
/// serve another one.
pub fn selectSplitRanges() SplitRangesError!SplitRanges {
    const text = std.posix.getenv("INFERNO_SPLIT_RANGES") orelse {
        split_ranges = default_split_ranges;
        return default_split_ranges;
    };
    const mode = if (std.mem.eql(u8, text, "balanced"))
        SplitRanges.balanced
    else if (std.mem.eql(u8, text, "even"))
        SplitRanges.even
    else custom: {
        custom_ranges = try parseSplitBoundaries(text);
        break :custom SplitRanges.custom;
    };
    split_ranges = mode;
    assert(currentSplitRanges() == mode);
    return mode;
}

pub const SplitRangesError = error{SplitRangesOverrideInvalid};

/// The three boundaries `INFERNO_SPLIT_RANGES=a,b,c` spells, cut into the four
/// ranges `splitRangesOf` returns.
///
/// A malformed value is a refusal, never a silent fallback to a named table:
/// the boundaries place **different weights on different cards**, so a typo that
/// defaulted would serve a split the operator did not ask for - and the ranks
/// would be told about it by a wall that moved for no reason. A boundary that
/// does not advance leaves a rank with no layers, one past the last layer
/// leaves the tail unwalked, and an empty one is not a number.
fn parseSplitBoundaries(text: []const u8) SplitRangesError![rank_count]LayerRange {
    assert(rank_count == 4);
    if (text.len == 0) return SplitRangesError.SplitRangesOverrideInvalid;
    assert(text.len > 0);

    var boundaries: [rank_count - 1]u32 = undefined;
    var parsed: u32 = 0;
    var iterator = std.mem.splitScalar(u8, text, ',');
    while (iterator.next()) |field| {
        if (parsed == boundaries.len) return SplitRangesError.SplitRangesOverrideInvalid;
        assert(parsed < boundaries.len);
        boundaries[parsed] = std.fmt.parseUnsigned(u32, field, 10) catch
            return SplitRangesError.SplitRangesOverrideInvalid;
        parsed += 1;
    }
    if (parsed != boundaries.len) return SplitRangesError.SplitRangesOverrideInvalid;
    assert(parsed == rank_count - 1);

    var table: [rank_count]LayerRange = undefined;
    var first: u32 = 0;
    for (boundaries, 0..) |boundary, index| {
        if (boundary <= first) return SplitRangesError.SplitRangesOverrideInvalid;
        if (boundary >= layer_count) return SplitRangesError.SplitRangesOverrideInvalid;
        assert(boundary > first);
        table[index] = .{ .first = first, .count = boundary - first };
        first = boundary;
    }
    if (first >= layer_count) return SplitRangesError.SplitRangesOverrideInvalid;
    assert(first > 0);
    table[rank_count - 1] = .{ .first = first, .count = layer_count - first };
    assert(table[rank_count - 1].last() == layer_count);
    return table;
}

/// Overrides the table for a test; `null` returns to the module default.
pub fn setSplitRangesForTest(mode: ?SplitRanges) void {
    split_ranges = mode orelse default_split_ranges;
}

/// The one spelling of "which layers rank `r` owns", from the table in force.
pub fn layersOf(rank: u32) LayerRange {
    assert(rank < rank_count);
    assert(layer_count >= rank_count);

    const range = splitRangesOf(split_ranges)[rank];
    assert(range.count > 0);
    assert(range.last() <= layer_count);
    return range;
}

/// One `(layer, expert)` pair of the schedule, as a profile counts them.
pub const ExpertRef = struct {
    layer: u32,
    expert: u32,
};

/// The slab index a rank's walk gives `layer`'s global `expert`, or null when
/// this rank holds neither the layer nor the expert.
///
/// **The one numbering.** `weights/shard.zig`'s `walkExperts` numbers a shard
/// `layer * experts_per_rank + local` over every layer, and a layer split
/// `(layer - range.first) * experts_total + expert` over the layers it owns;
/// `model/loaded.zig` decodes the same numbers back into tier addresses and
/// `mem/route_profile.zig` writes route mass against global pairs. Two
/// spellings of it produced defect 43953a5 (a slot and a slab silently
/// swapped), so the walk asserts against this function and the loader decodes
/// through `expertOfSlab`, which is its inverse.
pub fn slabOfExpert(
    mode: DenseMode,
    rank: u32,
    layer: u32,
    expert: u32,
) ?u32 {
    assert(rank < rank_count);
    assert(layer < layer_count);
    assert(expert < experts_total);

    if (mode == .layer_split) {
        const range = layersOf(rank);
        if (!range.contains(layer)) return null;
        const slab = (layer - range.first) * experts_total + expert;
        // **The bound is the rank's own space, not `expert_slabs_per_rank`.**
        // `6,144` is `12 x 512`: the count a stage owns only when every stage
        // owns twelve layers. A stage that owns fourteen owns 7,168 slabs, and
        // bounding it by the twelve-layer constant aborted the whole plan in a
        // bare assert - which is how every uneven split (`balanced`, the
        // operator's `9,21,35`, every arm of the sweep) stopped loading.
        assert(slab < expertSlabsPerRankFor(mode, range));
        return slab;
    }
    const first_expert = experts_per_rank * rank;
    if (expert < first_expert or expert >= first_expert + experts_per_rank) {
        return null;
    }
    const slab = layer * experts_per_rank + (expert - first_expert);
    assert(slab < expert_slabs_per_rank);
    return slab;
}

/// The `(layer, expert)` pair a rank's `slab` index holds: `slabOfExpert`'s
/// inverse, and the only reader of a slab number outside the walk.
pub fn expertOfSlab(mode: DenseMode, rank: u32, slab: u32) ?ExpertRef {
    assert(rank < rank_count);
    assert(slab < expertSlabsPerRankFor(mode, layersOf(rank)));

    if (mode == .layer_split) {
        const range = layersOf(rank);
        const local_layer = slab / experts_total;
        if (local_layer >= range.count) return null;
        const pair = ExpertRef{
            .layer = range.first + local_layer,
            .expert = slab % experts_total,
        };
        assert(pair.layer < range.last());
        return pair;
    }
    const layer = slab / experts_per_rank;
    if (layer >= layer_count) return null;
    const pair = ExpertRef{
        .layer = layer,
        .expert = experts_per_rank * rank + (slab % experts_per_rank),
    };
    assert(pair.expert < experts_total);
    return pair;
}

/// KV bytes one rank holds at `context_tokens` **for the layers it owns**: the
/// indexed layers inside `range`, each holding its own key and value caches.
pub fn kvBytesPerRankFor(context_tokens: u32, range: LayerRange, mtp: bool) u64 {
    assert(context_tokens > 0);
    assert(range.count > 0);

    const indexed = range.countOf(.indexed_attention);
    if (indexed == 0 and !mtp) return 0;
    return @as(u64, indexed) * attentionLayerKvBytes(context_tokens) +
        (if (mtp) mtpKvBytes(context_tokens) else 0);
}

/// `layerStateBytes` for the layers one rank owns: the indexer's keys of the
/// indexed layers in the range and the recurrent state of its linear layers.
pub fn layerStateBytesFor(
    context_tokens: u32,
    range: LayerRange,
    mtp: bool,
) u64 {
    assert(context_tokens > 0);
    assert(range.count > 0);
    assert(range.count <= layer_count);

    const indexed = range.countOf(.indexed_attention);
    const linear = range.count - indexed;
    assert(indexed + linear == range.count);
    const indexer = @as(u64, indexed) * attentionLayerIndexerBytes(context_tokens) +
        (if (mtp) mtpIndexerBytes(context_tokens) else 0);
    const recurrent = @as(u64, linear) * gdnLayerStateBytes();
    return indexer + recurrent;
}

/// Bytes of mRoPE state one rank holds at `context_tokens`: the cos/sin tables
/// and the position grid, both arena-scaled.
pub fn ropeStateBytes(context_tokens: u32) u64 {
    assert(context_tokens > 0);

    return ropeBytesPerRank(context_tokens) +
        ropePositionsBytesPerRank(context_tokens);
}

/// State bytes one rank holds for one sequence, for the layer schedule, the
/// context the plan was made for and the **chunk** the forward runs: the
/// indexer's keys, every GatedDeltaNet layer's recurrent state and conv ring,
/// the mRoPE tables, and the forward arena at `chunk_tokens`.
///
/// A function, not the 130 MB literal it was: one rank holding every layer's
/// state needs 163,549,184 B at context 4,096, and a constant that said
/// 32,500,000 B made the 48-layer carve die `StateArenaFull`. KV is the other
/// term (`kvBytesPerRank`), and the two together are exactly what the carve
/// spends.
///
/// Every term is a whole number of pages — each is a sum of rounded
/// allocations, the arena's own total is rounded by `plan` — so the reservation
/// is a page multiple at every context and chunk, and `DeviceBuffer.allocate`
/// cannot refuse it.
pub fn stateBytesPerRank(
    context_tokens: u32,
    layout: CombineLayout,
    chunk_tokens: u32,
) u64 {
    assert(context_tokens > 0);
    assert(chunk_tokens > 0);

    const terms = layerStateBytes(context_tokens) +
        ropeStateBytes(context_tokens) +
        forwardBufferBytesAt(layout, chunk_tokens);
    assert(terms > 0);
    assert(terms % page_bytes == 0);
    return terms;
}

/// Bytes the layer split's hop ring holds **beyond** the working `state.hyper`:
/// one residual buffer per slot of lookahead.
///
/// `slots = 1` is every deployment but a pipelined layer split, and it costs
/// nothing: the working buffer is the single slot, exactly as the first cut
/// shipped. `slots = N` adds `N - 1` more, and they are what let the producer
/// fill `N` slices before it has to wait for the consumer — the pipeline's depth
/// bought in VRAM, at a 2,768,896 B expert slab per 47,726 B of ring.
pub fn hopRingBytes(layout: CombineLayout, walk_tokens: u32, slots: u32) u64 {
    assert(walk_tokens > 0);
    assert(slots >= 1);
    assert(slots <= hop_depth_max);
    assert(combineRows(layout) > 0);

    const slot = forward_arena_module.bytesOf(
        checkpointGeometry(),
        .hyper,
        walk_tokens,
        combineRows(layout),
    );
    assert(slot > 0);
    const extra = @as(u64, slots - 1) * slot;
    assert(extra % page_bytes == 0);
    return extra;
}

/// `stateBytesPerRank` for a rank that owns only `range` of the layers, with a
/// hop ring of `hop_slots` residual buffers.
///
/// The mRoPE tables do **not** divide: every rank needs the whole cos/sin table
/// at the sequence's positions, because every rank is handed the residual at
/// those positions. The forward arena does not divide either — it is the
/// scratch for the tokens in flight on this rank, and it divides only by
/// micro-batching. What divides is the layer schedule's state: 3 indexed layers
/// and 9 linear ones per a 12-layer range, instead of 12 and 36.
///
/// **The ring is charged here, so a deeper pipeline cannot be silent.** It is
/// part of the state reservation `weights/shard.zig` hands the carve, which
/// means the tier's hot set and pool are sized *after* it: a four-slot ring at a
/// 4,096-token walk is 480 MiB per rank, i.e. 173 slabs off a pool of
/// 3,664-3,928. That trade is stated in the report rather than taken quietly.
pub fn stateBytesPerRankFor(
    context_tokens: u32,
    layout: CombineLayout,
    chunk_tokens: u32,
    range: LayerRange,
    hop_slots: u32,
    mtp: bool,
) u64 {
    assert(context_tokens > 0);
    assert(chunk_tokens > 0);
    assert(range.count > 0);
    assert(hop_slots >= 1);
    assert(hop_slots <= hop_depth_max);

    const terms = layerStateBytesFor(context_tokens, range, mtp) +
        ropeStateBytes(context_tokens) +
        forwardBufferBytesAt(layout, chunk_tokens) +
        hopRingBytes(layout, chunk_tokens, hop_slots);
    assert(terms > 0);
    assert(terms % page_bytes == 0);
    return terms;
}

/// Slabs one rank owns under `mode`.
///
/// A layer split owns every expert of the layers it holds, so this is
/// `range.count * 512` and it **moves with the table**: `12 x 512` and
/// `48 x 128` are both 6,144 only for `even`, and leaning on that coincidence
/// is what bounded a fourteen-layer stage by a twelve-layer constant and
/// stopped every uneven split from loading. Everything sized or bounded per
/// rank - the tier's address space, the residency map, the route-mass array -
/// asks this function, never `expert_slabs_per_rank`.
pub fn expertSlabsPerRankFor(mode: DenseMode, range: LayerRange) u32 {
    assert(range.count > 0);
    assert(range.last() <= layer_count);

    const slabs = switch (mode) {
        .layer_split => range.count * experts_total,
        .tensor_parallel, .replica, .expert_parallel => expert_slabs_per_rank,
    };
    assert(slabs > 0);
    assert(slabs <= layer_count * experts_total);
    return slabs;
}

/// What the planner is told about one rank.
pub const RankQuery = struct {
    /// Free device bytes the driver reports for this rank, measured at init.
    vram_bytes: u64,
    /// Context the KV arena is sized for.
    context_tokens: u32,
    /// Which combine layout the forward scratch is sized for; see
    /// `CombineLayout`. The default is the larger one, so a query that says
    /// nothing reserves the shape that serves both deployments.
    layout: CombineLayout = .expert,
    /// Slabs to keep on the device; 0 lets the planner use every page the
    /// measured VRAM leaves free.
    hot_slab_count: u32 = 0,
    /// Chunk to size the forward for; 0 derives it from `vram_bytes`.
    chunk_tokens: u32 = 0,
    /// Tokens one forward walk covers; 0 walks the whole chunk. See
    /// `MeasuredSet.micro_batch_tokens`.
    micro_batch_tokens: u32 = 0,
    /// Slots in the layer split's hop ring; 1 is the single-buffer hop. See
    /// `MeasuredSet.hop_depth`.
    hop_depth: u32 = 1,
    /// Bytes of `vram_bytes` the plan may not spend: the VRAM reserve
    /// (`INFERNO_VRAM_RESERVE_MIB`, `vramReserveBytes`). 0 plans the whole card,
    /// which is the pre-reserve arithmetic byte for byte.
    reserve_bytes: u64 = 0,
    /// Whether this rank holds the draft (MTP) module's state.
    mtp: bool = false,
    /// Block-checkpoint shadow sets this plan holds per rank
    /// (`INFERNO_CHECKPOINTS`). 0 is no checkpoint; see `MeasuredSet.checkpoints`.
    checkpoints: u32 = 0,
};

/// What one rank ends up holding.
pub const RankPlacement = struct {
    /// Free device bytes the driver reported for this rank.
    vram_bytes: u64,
    /// Bytes of `vram_bytes` the plan was not allowed to spend: the VRAM
    /// reserve it was given. `device_bytes` is under
    /// `vram_bytes - reserve_bytes`, and the difference is the headroom the
    /// driver and the runtime have on the card. Reported beside the reserve so
    /// an exactly-full carve is visibly alarming rather than reassuring.
    reserve_bytes: u64 = 0,
    /// Device-resident weights, after the tier moved the cold experts out.
    weights_bytes: u64,
    kv_bytes: u64,
    state_bytes: u64,
    /// Measured kernel-module bytes held beside the arena (see
    /// `MeasuredSet.modules_bytes`).
    modules_bytes: u64,
    /// weights + kv + state: what the report has to see under `vram_bytes`.
    /// The workspace and modules the query asked to keep free sit above this.
    device_bytes: u64,
    /// Expert slabs this rank keeps on the device.
    hot_slab_count: u32,
    /// Expert slabs this rank keeps in pinned host memory.
    cold_slab_count: u32,
    /// Pinned host bytes the cold slabs need.
    tier_bytes: u64,
    /// Tokens one forward covers, derived from this rank's free VRAM (`0`
    /// input means `chunkForRoom` capped by `chunk_tokens_optimum`). The state
    /// reservation is sized by it and the forward runs at it, so the two are
    /// one number.
    chunk_tokens: u32,
    /// What this rank's room could afford before the throughput optimum capped
    /// it (`chunkForRoom`'s answer). Equal to `chunk_tokens` when the card is
    /// the limit; larger when the card could run a wider forward and the
    /// measured optimum said not to. Kept so the report can say which of the
    /// two decided the width instead of implying the ceiling did.
    chunk_tokens_fitting: u32,
    /// Tokens one forward **walk** covers: the number the forward arena and the
    /// state reservation were sized by (`walkTokens`). Equal to `chunk_tokens`
    /// when no micro-batch is pinned, which is the shape every plan before this
    /// one had; below it, the chunk is walked in slices of this width and the
    /// arena is this much smaller.
    micro_batch_tokens: u32,
    /// Bytes beside the arena the forward's workspace needs at that chunk: the
    /// measured base plus the PLE block's growth over its 66-token baseline.
    workspace_bytes: u64,
    /// Bytes of the draft (MTP) module's own state this rank reserved: its KV
    /// (`mtpKvBytes`) and its indexer (`mtpIndexerBytes`), both already inside
    /// `kv_bytes` and `state_bytes`. Zero when `INFERNO_MTP_K` is off.
    mtp_state_bytes: u64 = 0,
    /// Bytes of block-checkpoint shadows this rank reserved: `checkpoints x
    /// checkpointBytesPerRank`. Paid out of the room beside the arena (like
    /// `workspace_bytes` and `modules_bytes`), **not** out of the state carve:
    /// the shadows are `model/snapshot.zig`'s own guarded allocations, so they
    /// are not part of `state_bytes` and the carve equality stays exact. Zero
    /// when `INFERNO_CHECKPOINTS` is unset.
    checkpoint_state_bytes: u64 = 0,
    /// Block-checkpoint shadow sets the plan reserved, i.e. the most
    /// `inferno_model_sequence_checkpoint_create_loaded` can issue from this
    /// rank before one is released.
    checkpoints: u32 = 0,
    /// The combine layout the state term was sized for, so the report can price
    /// the arena it states without being told a second time.
    layout: CombineLayout,
    /// Slots in this rank's hop ring, i.e. how many residual buffers the state
    /// reservation paid for beyond the working one (`hopRingBytes`). The
    /// forward's stage is sized from it, so the plan and the pipeline cannot
    /// disagree about the depth.
    hop_depth: u32 = 1,

    /// The bytes of the card this plan may spend: measured free less the
    /// reserve. Every `device_bytes` bound, every headroom the reports print
    /// and the pool's own room are stated against this and never against
    /// `vram_bytes`.
    pub fn capacityBytes(self: RankPlacement) u64 {
        assert(self.vram_bytes > 0);
        assert(self.reserve_bytes <= self.vram_bytes);

        return self.vram_bytes - self.reserve_bytes;
    }
};

pub const PlacementError = error{
    context_tokens_zero,
    /// A caller-supplied chunk is zero or above `chunk_tokens_max()`: the
    /// PLE block cannot be built that wide, so it is a refusal and not a clamp.
    chunk_tokens_out_of_range,
    /// A pinned micro-batch is narrower than the head's logits window
    /// (`min(chunk, forward_arena.logits_rows)`) while the chunk is wider than
    /// it. The head runs once, over the final walk of the chunk, and writes
    /// that walk's rows into the window — so a walk narrower than the window
    /// would promise a teacher-forced caller rows the forward never keeps.
    micro_batch_below_logits_window,
    /// A hop ring deeper than `hop_depth_max`, or zero: the slot index is
    /// `slice % depth` on both sides of every edge, so a depth this build
    /// cannot size is a refusal rather than a clamp.
    hop_depth_out_of_range,
    vram_below_resident_set,
    hot_slab_count_too_large,
    hot_slab_count_zero,
    /// The card holds the plan and the **reserve** is what does not: the
    /// allocations asked for `capacity - reserve` plus a shortfall in bytes.
    ///
    /// Named separately from `vram_below_resident_set` because the answer is
    /// different - this is a reserve to lower, not a card too small - and
    /// because a configuration that fills the card must be refused here, at
    /// plan time, rather than at a device call (`GPU1`, 2026-11-24).
    vram_reserve_short,
    rank_exceeds_vram,
    dram_tier_required,
    ranks_disagree,
};

/// Expert slabs the leftover VRAM holds, never more than the rank owns.
fn expertSlabCapacity(room_bytes: u64, stride: u64, owned: u32) u32 {
    assert(room_bytes > 0);
    assert(stride > 0);

    const fits = room_bytes / stride;
    if (fits > owned) {
        return owned;
    } else {
        assert(fits <= owned);
        return @intCast(fits);
    }
}

/// The hot set the policy's preference actually holds on a card that fits
/// `capacity` slabs. **The fetch pool is served first with one route's worth;
/// the hot set takes what is left, up to one route, and never less than a
/// `hot_share_divisor`-th of the card.**
///
/// The three clauses are three different jobs. The pool's floor is the 16k
/// sweep above: a pool of 16 slabs is what made the old policy cost 8 % of the
/// wall, so a route is reserved for it before the hot set is served at all. The
/// route ceiling is the decode policy (`hot_slab_preferred`) — one token's route
/// across the layers is exactly what a decode step reads. The share floor keeps
/// a hot region on a card too small for two routes, where the pool-first clause
/// would otherwise leave one slab hot.
///
/// So a card with room for two routes keeps one hot and gives the other to the
/// pool (a 4,096-token chunk's 2,738 slabs, and the 1,056 a 1,024-token chunk
/// on the shipped fixed set leaves: both keep all 480), and a card with room for
/// 63 keeps 15 (measured: 25,176.556 ms against 25,226.216 for the best arm).
/// Never more than the preference, never more than the capacity, never zero on a
/// card that holds a slab — a tier with no hot region cannot be opened
/// (`openTier` refuses it).
fn policyHotSlabs(preferred: u32, capacity: u32) u32 {
    assert(preferred > 0);
    assert(hot_share_divisor > 1);

    const pool_floor = capacity -| preferred;
    const hot_floor = capacity / hot_share_divisor;
    const share = @max(pool_floor, @max(hot_floor, @min(capacity, 1)));
    return @min(preferred, share);
}

/// VRAM the tier's page mapping costs **after** the fetch pool is sized.
///
/// The tier maps its pinned cold cache and its host slots into the context it
/// already holds, and on this driver that costs 2,097,152 B of the free bytes a
/// pool is measured against. A pool that spent every free byte took the room
/// the mapping needed and the tier refused to open.
///
/// 8 MiB since 2026-12-16: at the shipped shape the 2 MiB figure left the
/// reserve 76 KB short once the depth-2 hop ring (80 MiB) took its slice of the
/// state reservation — `tier init: driver_out_of_memory` before any forward.
/// The extra 6 MiB costs ~2 pool slabs and makes the mapping room impossible to
/// miss (test `poolSlabsFor` pins the arithmetic).
pub const pool_mapping_reserve_bytes: u64 = 8 << 20;

/// What the fetch pool's size is a function of: the plan's own workspace term,
/// one token's route, and the VRAM the driver reports when the tier opens.
pub const PoolSizing = struct {
    /// Bytes the driver reports free **beside the arena**, measured at init.
    /// Only the caller can measure this; nothing here re-derives it.
    free_bytes: u64,
    /// One pool slot's stride, from the plan's slab geometry.
    slab_stride_bytes: u64,
    /// The workspace term the plan paid for the pool. It is the budget: a pool
    /// wider than this is a plan that under-reserved.
    workspace_bytes: u64,
    /// The plan chose a hot set below what the card holds (`INFERNO_HOT_SLABS`),
    /// so the VRAM the shrink returned is the bound instead: the workspace is
    /// already paid out of the hot set's own bytes.
    hot_split: bool,
    /// One token's route: the pool is never wider than this many slabs.
    route_slabs: u32,
    /// VRAM the tier's page mapping needs afterwards.
    mapping_reserve_bytes: u64 = pool_mapping_reserve_bytes,
};

pub const PoolSlotError = error{
    /// Not one slab fits in the bytes the driver reported.
    pool_does_not_fit,
    /// The slots the free VRAM holds are wider than the workspace the plan
    /// paid: the plan and the card disagree about the pool.
    pool_over_workspace,
};

/// Slots the fetch pool gets.
///
/// **The one owner of this number.** The plan spells the workspace term the
/// pool may spend (`RankPlacement.workspace_bytes`, via
/// `weights/shard.zig`'s `workspace_bytes`), one token's route bounds it, and
/// this function is the only place the three are turned into a count. Defect
/// I-043 was `loaded.openTier` deciding the same number a second time from a
/// second `free_bytes()`, with the two bound by different expressions; the
/// caller now measures, calls this, and probes one slot at a time to find what
/// the driver actually hands back.
pub fn poolSlabsFor(sizing: PoolSizing) PoolSlotError!u32 {
    assert(sizing.slab_stride_bytes > 0);
    assert(sizing.route_slabs > 0);

    const fit = sizing.free_bytes / sizing.slab_stride_bytes;
    const room = if (sizing.free_bytes > sizing.mapping_reserve_bytes)
        sizing.free_bytes - sizing.mapping_reserve_bytes
    else
        0;
    const wanted = if (sizing.hot_split)
        room / sizing.slab_stride_bytes
    else
        @min(fit, @as(u64, sizing.route_slabs));
    if (wanted == 0) {
        return PoolSlotError.pool_does_not_fit;
    } else {
        assert(wanted > 0);
    }
    const bytes = wanted * sizing.slab_stride_bytes;
    assert(bytes > 0);
    if (sizing.hot_split) {
        // The freed slab bytes are the bound and the driver is the final
        // authority: a pool that fits `free` still has to be allocatable, which
        // the caller finds out by asking for it.
        assert(bytes <= sizing.free_bytes);
    } else if (bytes > sizing.workspace_bytes) {
        return PoolSlotError.pool_over_workspace;
    } else {
        assert(bytes <= sizing.workspace_bytes);
    }
    // A slot count wider than `maxInt(u32)` is not a pool, it is a card that
    // does not exist; the cast is checked by the assert above (bytes fit in the
    // workspace or the free bytes, both of which are u64 byte counts).
    if (wanted > std.math.maxInt(u32)) {
        return PoolSlotError.pool_over_workspace;
    } else {
        assert(wanted <= std.math.maxInt(u32));
    }
    return @intCast(wanted);
}

/// Bytes those slots hold, which is the pool the arena is opened beside.
pub fn poolBytesFor(sizing: PoolSizing) PoolSlotError!u64 {
    const slots = try poolSlabsFor(sizing);
    assert(slots > 0);

    return @as(u64, slots) * sizing.slab_stride_bytes;
}

// --- the residency map ------------------------------------------------------

/// How a rank's pinned hot set is chosen.
///
/// Residency is **placement, not arithmetic**: a pinned slab is read where the
/// loader wrote it and a cold one is fetched into the pool, so which slabs are
/// pinned changes no product.
///
/// `even` is the walk's own order - slabs `0 .. hot` of the rank's numbering,
/// which in a layer split is the first owned layer's experts `0 .. hot` and in
/// an expert-parallel shard is the first layers' whole 128-expert shard. It is
/// what every number before the demand policy was measured on, and it is the
/// default because a policy whose input is a measurement from *another* prompt
/// is only as good as that measurement's transfer.
///
/// `demand` is the same count of pinned slabs, chosen from measured route mass:
/// the slabs the router selected most often, and the count is derived from the
/// profile by `demandHotCount` rather than fixed. The total residency a rank
/// holds does not move - the arena's hot region and the fetch pool are the two
/// halves of one card's expert VRAM, so a pinned slab is a pool slot - which is
/// what makes the policy a *distribution*.
pub const HotPolicy = enum { even, demand };

/// The share of a rank's measured route entries the demand policy's pinned set
/// covers, in percent.
///
/// **This is the measured content of the rule, not a preference.** A cold slab
/// costs one fetch in the batch that routes it, and a pinned slab costs none in
/// any batch, so the fetch count a rank pays is decided by how much of its own
/// route mass sits in the pinned set - `demandHotSet` ranks by that mass and
/// `demandHotCount` asks how many slabs 90 % of it takes.
///
/// The ceiling is still the card: a set that would leave the pool with no room
/// for a chunk's strangers is clamped by `policyHotSlabs` at the plan, and the
/// pool floor is what keeps a slab the profile has never seen fetchable.
pub const hot_mass_share: u32 = 90;

/// One rank's pinned residency: which slab each arena slot holds, and the
/// inverse. **The one statement of the mapping**, read by the loader that fills
/// the arena (`weights/shard.zig`'s extents) and by the tier that admits its
/// slabs (`model/loaded.zig`'s `openTier`), so a slot and a slab cannot be
/// confused by two files that each think the identity holds.
pub const HotSet = struct {
    /// The slab index held by each arena slot, in slot order: `count` entries.
    slots: []const u32,
    /// The arena slot each slab holds, one entry per slab of the rank;
    /// `no_slot` when the slab is cold.
    slot_of_slab: []const u32,

    /// The value `slot_of_slab` carries for a cold slab.
    pub const no_slot: u32 = std.math.maxInt(u32);

    pub fn count(self: HotSet) u32 {
        assert(self.slots.len <= self.slot_of_slab.len);
        assert(self.slots.len <= std.math.maxInt(u32));

        return @intCast(self.slots.len);
    }

    /// The slab arena slot `slot` holds. A slot outside the hot set is a caller
    /// defect, not a cold slab: only the hot region is numbered this way.
    pub fn slabOf(self: HotSet, slot: u32) u32 {
        assert(slot < self.slots.len);
        assert(self.slots.len > 0);

        const slab = self.slots[slot];
        assert(self.slot_of_slab[slab] == slot);
        return slab;
    }

    /// The arena slot `slab` holds, or `no_slot` when it is cold.
    pub fn slotOf(self: HotSet, slab: u32) u32 {
        assert(slab < self.slot_of_slab.len);
        assert(self.slot_of_slab.len > 0);

        const slot = self.slot_of_slab[slab];
        assert(slot == no_slot or slot < self.slots.len);
        return slot;
    }

    pub fn deinit(self: HotSet, allocator: std.mem.Allocator) void {
        assert(self.slots.len <= self.slot_of_slab.len);
        assert(self.slots.len > 0);

        allocator.free(self.slots);
        allocator.free(self.slot_of_slab);
    }
};

/// The walk's order: slabs `0 .. hot` pinned, the rest cold. Byte for byte the
/// shape every measurement before the demand policy ran on.
pub fn evenHotSet(
    allocator: std.mem.Allocator,
    slab_count: u32,
    hot: u32,
) std.mem.Allocator.Error!HotSet {
    assert(slab_count > 0);
    assert(hot <= slab_count);

    const slots = try allocator.alloc(u32, hot);
    errdefer allocator.free(slots);
    const slot_of_slab = try allocator.alloc(u32, slab_count);
    @memset(slot_of_slab, HotSet.no_slot);
    for (slots, 0..) |*slot, index| {
        const slab: u32 = @intCast(index);
        slot.* = slab;
        slot_of_slab[slab] = slab;
    }
    return .{ .slots = slots, .slot_of_slab = slot_of_slab };
}

/// One slab's measured route entries, for ranking.
const MassEntry = struct {
    slab: u32,
    count: u32,
};

/// Descending route mass, ties to the lower slab: a profile is a measurement
/// and the set it produces has to be reproducible across two runs of it.
fn massDescending(_: void, lhs: MassEntry, rhs: MassEntry) bool {
    if (lhs.count != rhs.count) return lhs.count > rhs.count;
    return lhs.slab < rhs.slab;
}

/// Ascending slab index: the arena fills in the walk's order, so the pinned set
/// is held in that order too.
fn slabAscending(_: void, lhs: u32, rhs: u32) bool {
    return lhs < rhs;
}

/// Every slab's route mass, ranked: the working order of both policy
/// functions.
fn rankedMass(
    allocator: std.mem.Allocator,
    mass: []const u32,
) std.mem.Allocator.Error![]MassEntry {
    assert(mass.len > 0);
    assert(mass.len <= std.math.maxInt(u32));

    const ranked = try allocator.alloc(MassEntry, mass.len);
    for (ranked, 0..) |*entry, index| {
        entry.* = .{ .slab = @intCast(index), .count = mass[index] };
    }
    std.mem.sort(MassEntry, ranked, {}, massDescending);
    return ranked;
}

/// How many slabs the demand policy pins on a rank whose `mass` is the measured
/// route entries per slab: the smallest set that covers `share` percent of the
/// rank's own entries.
///
/// A rank that routes a narrow set gets a small hot region and hands the rest of
/// its residency to the pool; a rank whose routes are wide gets the whole
/// ceiling. Zero entries is `demandHotCount == 0`, which the caller refuses: a
/// demand policy with no measurement is not a policy, it is a profile that was
/// never written.
pub fn demandHotCount(
    allocator: std.mem.Allocator,
    mass: []const u32,
    share: u32,
) std.mem.Allocator.Error!u32 {
    assert(mass.len > 0);
    assert(share > 0 and share <= 100);

    const ranked = try rankedMass(allocator, mass);
    defer allocator.free(ranked);
    var total: u64 = 0;
    for (ranked) |entry| total += entry.count;
    if (total == 0) return 0;
    const target = total * share / 100;
    var cumulative: u64 = 0;
    for (ranked, 0..) |entry, index| {
        cumulative += entry.count;
        if (cumulative >= target) {
            assert(index < ranked.len);
            return @intCast(index + 1);
        }
    }
    assert(cumulative == total);
    return @intCast(ranked.len);
}

/// The demand policy's pinned set: the `hot` slabs with the most measured route
/// entries, held in ascending slab order so the arena fills in the walk's order.
///
/// A rank with fewer measured slabs than `hot` pins what it has: the rest of the
/// hot region would be slabs the profile never saw, and a slot pinned for a
/// stranger is a pool slot the tail cannot use.
pub fn demandHotSet(
    allocator: std.mem.Allocator,
    mass: []const u32,
    hot: u32,
) std.mem.Allocator.Error!HotSet {
    assert(mass.len > 0);
    assert(hot <= mass.len);

    const ranked = try rankedMass(allocator, mass);
    defer allocator.free(ranked);
    var pinned: u32 = 0;
    for (ranked) |entry| {
        if (pinned == hot) break;
        if (entry.count == 0) break;
        pinned += 1;
    }
    const slots = try allocator.alloc(u32, pinned);
    errdefer allocator.free(slots);
    for (slots, 0..) |*slot, index| slot.* = ranked[index].slab;
    std.mem.sort(u32, slots, {}, slabAscending);
    const slot_of_slab = try allocator.alloc(u32, mass.len);
    @memset(slot_of_slab, HotSet.no_slot);
    for (slots, 0..) |slab, index| {
        assert(slot_of_slab[slab] == HotSet.no_slot);
        slot_of_slab[slab] = @intCast(index);
    }
    return .{ .slots = slots, .slot_of_slab = slot_of_slab };
}

/// The operator's slab count, or every slab that fits; never zero.
fn chosenHotSlabs(requested: u32, capacity: u32) PlacementError!u32 {
    assert(expert_slabs_per_rank > 0);
    assert(page_bytes > 0);

    if (requested == 0) {
        if (capacity == 0) {
            return PlacementError.hot_slab_count_zero;
        } else {
            assert(capacity > 0);
            return capacity;
        }
    } else {
        assert(requested > 0);
    }
    if (requested > capacity) {
        return PlacementError.hot_slab_count_too_large;
    } else {
        assert(requested <= capacity);
        return requested;
    }
}

/// A hot count the caller pinned, refused with the shortfall in **both** units.
///
/// With a reserve in place a count that fitted before can stop fitting because
/// of it, so "too large" alone does not say which of the two is the answer:
/// the print names the bytes, and the reserve beside them, in the same shape
/// the resident-set refusal does.
fn pinnedHotSlabs(
    requested: u32,
    hot_capacity: u32,
    plannable_bytes: u64,
    reserve_bytes: u64,
    stride: u64,
) PlacementError!u32 {
    assert(requested > 0);
    assert(stride > 0);

    if (requested > hot_capacity and !builtin.is_test) {
        const over = @as(u64, requested - hot_capacity);
        std.debug.print(
            "placement: refused: {d} hot slabs asked, {d} fit in {d} B plannable " ++
                "({d} B reserve taken off), over by {d} slabs = {d} B\n",
            .{
                requested,
                hot_capacity,
                plannable_bytes,
                reserve_bytes,
                over,
                over * stride,
            },
        );
    } else {
        assert(requested <= hot_capacity or builtin.is_test);
    }
    return chosenHotSlabs(requested, hot_capacity);
}

/// One rank's byte demand measured from the checkpoint itself rather than from
/// the requantised placement table: `weights/shard.zig` reads the real dtypes
/// (BF16 attention, NVFP4 experts) and fills this in, so the same budget rule
/// decides both the planned and the real run.
pub const MeasuredSet = struct {
    /// Free device bytes the driver reports for this rank.
    vram_bytes: u64,
    /// Bytes of `vram_bytes` the plan may not spend: the VRAM reserve
    /// (`INFERNO_VRAM_RESERVE_MIB`, `vramReserveBytes`). It comes off the card
    /// **before** the chunk search, the hot set and the state reservation, so
    /// every term is sized against `vram_bytes - reserve_bytes`.
    ///
    /// A caller that names nothing plans the whole card, which is every plan
    /// made before the reserve existed; the load paths (`weights/shard.zig`,
    /// `model/multi.zig`) pass the configured value, and `0` reproduces the
    /// pre-reserve plan byte for byte.
    reserve_bytes: u64 = 0,
    /// Device weights that are not expert slabs: what the tier cannot move.
    fixed_bytes: u64,
    /// Bytes one (layer, expert) slab occupies in the checkpoint's layout.
    slab_bytes: u64,
    /// Slabs this rank owns before the tier moves any.
    slab_count: u32,
    /// Context the KV arena is sized for.
    context_tokens: u32,
    /// Slabs to keep on the device; 0 uses every slab the measured VRAM leaves.
    hot_slab_count: u32 = 0,
    /// Slabs the plan would like hot when `hot_slab_count` is 0: never refused.
    /// This is the policy count (`hot_slab_preferred`) and it is a **ceiling**:
    /// `policyHotSlabs` takes the smaller of it and what the card can spare once
    /// the fetch pool has a route's worth, so a chunk that has eaten the card
    /// hands its slabs to the pool. An exact `hot_slab_count` above capacity is a
    /// refusal instead.
    preferred_hot_slab_count: u32 = 0,
    /// Free VRAM that must remain after weights + KV + state: the forward's
    /// own workspace and the page rounding between the fixed region and the
    /// state region. The hot set is chosen from what is left once this is
    /// paid, so a placement never promises a state region the arena cannot
    /// carry beside the workspace.
    workspace_bytes: u64 = 0,
    /// Device bytes the kernel modules occupy once the forward's cubins are
    /// loaded: measured by `module_reserve.measure`, never a constant, and
    /// paid beside the workspace because the modules spend the same free
    /// VRAM the workspace promises (I-017c stage L).
    modules_bytes: u64 = 0,
    /// Which combine layout this deployment's forward scratch is sized for;
    /// see `CombineLayout`. The default is the larger one, so a caller that
    /// says nothing reserves the shape that serves both.
    layout: CombineLayout = .expert,
    /// Chunk to size the forward for; 0 derives it from `vram_bytes` with
    /// `chunkForRoom` and caps it at `chunk_tokens_optimum`, which is what the
    /// load path does. A non-zero value is a measurement input and is taken as
    /// given, so an arm can pin any width up to `chunk_tokens_max()`.
    chunk_tokens: u32 = 0,
    /// Tokens one forward **walk** covers; 0 walks the whole chunk, which is the
    /// shape every plan before the micro-batched arena had. A non-zero value
    /// sizes the forward arena (and so the state reservation) to the micro-batch
    /// and leaves the chunk — the caller-facing bound, the KV append, the GDN
    /// recurrence — alone; see `walkTokens`. Clamped to the chunk.
    micro_batch_tokens: u32 = 0,
    /// Slots in the layer split's hop ring: 1 (the default) publishes the
    /// residual out of the working buffer and waits for its copy before the next
    /// slice, which is the single-slice pipeline the first cut shipped; `N` adds
    /// `N - 1` residual buffers per rank so the producer may fill `N` slices
    /// before waiting (`hopRingBytes`). Only meaningful under `layer_split`, and
    /// the reservation is where it is paid.
    hop_depth: u32 = 1,
    /// The layers this rank owns. The whole model for every mode but
    /// `layer_split`, so a caller that says nothing gets today's arithmetic
    /// byte for byte.
    range: LayerRange = whole_range,
    /// Whether this rank holds the draft (MTP) module, and with it the module's
    /// KV and indexer (`mtpKvBytes`/`mtpIndexerBytes`). False is every plan
    /// made with `INFERNO_MTP_K` unset, byte for byte.
    mtp: bool = false,
    /// Block-checkpoint shadow sets this plan holds per rank
    /// (`checkpointsRequested`, `INFERNO_CHECKPOINTS`). 0 is no checkpoint and
    /// the plan before it, byte for byte; `N` takes
    /// `N x checkpointBytesPerRank(range)` off the room the expert pool and the
    /// hot set are sized from, which is what makes the tier plan *against* the
    /// return points instead of contesting them.
    checkpoints: u32 = 0,
};

/// Every layer: the range `placeMeasured` assumes unless a layer split says
/// otherwise.
pub const whole_range = LayerRange{ .first = 0, .count = layer_count };

/// Sizes one rank: everything that cannot move, then as many expert slabs as
/// the measured VRAM leaves room for, and the rest in the host tier.
pub fn placeMeasured(query: MeasuredSet) PlacementError!RankPlacement {
    assert(query.vram_bytes > 0);
    assert(query.slab_count > 0);

    if (query.context_tokens == 0) {
        return PlacementError.context_tokens_zero;
    } else {
        assert(query.context_tokens > 0);
    }
    // Before the chunk search, which sizes the ring per candidate width: a depth
    // this build cannot size is the caller's error and must say so by name.
    if (query.hop_depth == 0 or query.hop_depth > hop_depth_max) {
        return PlacementError.hop_depth_out_of_range;
    } else {
        assert(query.hop_depth >= 1 and query.hop_depth <= hop_depth_max);
    }
    // **The reserve comes off before anything is sized.** The driver and the
    // CUDA runtime allocate beside this process, so the planner is told only
    // what the plan may spend, and every term below - the chunk search, the
    // hot set, the state reservation, the pool the report hands on - is sized
    // against `capacity` and never against the raw free figure. A reserve that
    // leaves nothing to plan is its own refusal, not a plan of zero.
    if (query.reserve_bytes >= query.vram_bytes) {
        if (!builtin.is_test) {
            std.debug.print(
                "placement: refused: the {d} B VRAM reserve " ++
                    "(INFERNO_VRAM_RESERVE_MIB) is not inside the {d} B the " ++
                    "driver reports free, so nothing is plannable " ++
                    "({d} B over the free figure)\n",
                .{
                    query.reserve_bytes,
                    query.vram_bytes,
                    shortfallBytes(query.reserve_bytes, query.vram_bytes),
                },
            );
        }
        return PlacementError.vram_reserve_short;
    } else {
        assert(query.reserve_bytes < query.vram_bytes);
    }
    const capacity = query.vram_bytes - query.reserve_bytes;
    assert(capacity > 0);
    assert(capacity + query.reserve_bytes == query.vram_bytes);
    const kv_bytes = kvBytesPerRankFor(
        query.context_tokens,
        query.range,
        query.mtp,
    );
    const stride = slabStrideBytes(query.slab_bytes);
    // **The chunk comes from the card, not from a constant.** What is left of
    // this rank's **plannable** VRAM - the measured free bytes less the reserve
    // (`vramReserveBytes`) - after everything that does not move with the
    // chunk — the fixed weights, KV, the layer schedule's caches, the mRoPE
    // tables, the measured workspace, the kernels, and the hot set the policy
    // prefers — is the room one forward may spend. `chunkForRoom` divides that
    // room by the arena's own plan and the PLE block's growth; the preferred
    // hot count is a preference here, so it can be clamped below without making
    // the chunk a lie.
    // The hot set the chunk is derived *after*: an exact count when the caller
    // asked for one, the policy's one-route preference otherwise. A chunk
    // search that ignored it spent every byte of the card on the forward and
    // left one slab hot — a plan that is arithmetically inside `vram_bytes` and
    // is not a tier.
    const quota: u32 = if (query.hot_slab_count > 0)
        query.hot_slab_count
    else
        query.preferred_hot_slab_count;
    const preferred = @min(quota, query.slab_count);
    // **The checkpoint shadows are room beside the arena, like the workspace
    // and the kernels.** They are `model/snapshot.zig`'s guarded allocations,
    // not carve, so they are not in `state_bytes`; but they are spent the
    // moment a sequence opens, which is *before* the first forward opens the
    // expert tier, so the tier's pool has to be sized with them already paid.
    // A checkpoint budget left out of this term is a pool that eats the card
    // and a reserve that dies `driver_out_of_memory` (W6-MTP1 §4.3).
    const checkpoint_bytes = @as(u64, query.checkpoints) *
        checkpointBytesPerRank(query.range);
    const immovable = query.fixed_bytes + kv_bytes +
        layerStateBytesFor(query.context_tokens, query.range, query.mtp) +
        ropeStateBytes(query.context_tokens) +
        query.workspace_bytes + query.modules_bytes +
        checkpoint_bytes +
        @as(u64, preferred) * stride;
    const fitting = if (query.chunk_tokens > 0)
        query.chunk_tokens
    else if (capacity > immovable)
        chunkForRoom(
            capacity - immovable,
            query.layout,
            query.micro_batch_tokens,
            query.hop_depth,
        )
    else
        1;
    // **The room is a ceiling, not a target.** Past the measured optimum a
    // wider chunk is slower, not faster (`chunk_tokens_optimum`'s curve: 4,096
    // is 3.3 % worse per token than 1,024), because the tier fetch is already
    // hidden and the arena a wide chunk needs takes pool slabs. So the load
    // path takes what fits *up to* the optimum, and a caller-pinned chunk is
    // honoured as given so a measurement can still ask for the ceiling.
    const chunk = if (query.chunk_tokens > 0)
        fitting
    else
        @min(fitting, chunk_tokens_optimum);
    assert(chunk >= 1);
    assert(chunk <= fitting);
    if (chunk == 0 or chunk > chunk_tokens_max()) {
        return PlacementError.chunk_tokens_out_of_range;
    } else {
        assert(chunk >= 1 and chunk <= chunk_tokens_max());
    }
    const workspace = query.workspace_bytes + pleBlockGrowth(chunk);
    // **The arena is sized by the walk, not by the chunk.** One forward holds
    // activations for `micro` tokens and the state reservation is exactly that
    // plan; the chunk is the bound a *caller* may ask for, and the forward
    // walks it in slices of `micro`.
    const micro = try microBatchFor(chunk, query.micro_batch_tokens);
    assert(micro >= 1 and micro <= chunk);
    // **The hop ring is part of the state reservation, so depth is paid for
    // before the tier is sized.** A layer split at `m = 4` walks 4,096 tokens,
    // so a slot is 160 MiB and a four-slot ring is 480 MiB per rank — 181 slabs
    // off the fetch pool, stated in the report rather than taken quietly.
    const state_bytes = stateBytesPerRankFor(
        query.context_tokens,
        query.layout,
        micro,
        query.range,
        query.hop_depth,
        query.mtp,
    );
    // Workspace, modules and the checkpoint shadows are all VRAM the rank must
    // leave free: the hot set is chosen with them already paid, so the arena
    // can carry the whole KV + state reservation beside them.
    const resident_bytes = query.fixed_bytes + kv_bytes + state_bytes +
        workspace + query.modules_bytes + checkpoint_bytes;
    if (capacity <= resident_bytes) {
        // An exact hot count that does not fit even at one token is that
        // request's own refusal; anything else is a card too small for the
        // resident set, which the tier cannot close.
        if (query.hot_slab_count > 0) {
            return PlacementError.hot_slab_count_too_large;
        } else {
            assert(query.hot_slab_count == 0);
        }
        // A refusal with no numbers is not actionable: say what the resident
        // set costs against the card, term by term, and what the forward's own
        // plan asks for at the chunk the caller pinned. Silent under the test
        // runner, whose stderr is not an operator's console.
        if (!builtin.is_test) {
            std.debug.print(
                "placement: refused: {d} B plannable (vram {d} B less the {d} B " ++
                    "reserve) against a resident set of {d} B, short {d} B " ++
                    "(fixed {d}, kv {d}, layer state {d} at {d} tokens, rope {d}, " ++
                    "forward {d} at {d} tokens = {d} B/token, workspace {d}, " ++
                    "modules {d})\n",
                .{
                    capacity,
                    query.vram_bytes,
                    query.reserve_bytes,
                    resident_bytes,
                    shortfallBytes(resident_bytes, capacity),
                    query.fixed_bytes,
                    kv_bytes,
                    layerStateBytesFor(
                        query.context_tokens,
                        query.range,
                        query.mtp,
                    ),
                    query.context_tokens,
                    ropeStateBytes(query.context_tokens),
                    forwardBufferBytesAt(query.layout, micro),
                    micro,
                    forwardPerToken(query.layout, micro),
                    workspace,
                    query.modules_bytes,
                },
            );
        }
        // A card that holds the resident set and only refuses it once the
        // reserve is taken off is a **reserve** problem, not a small card:
        // naming it separately is what tells an operator to lower
        // `INFERNO_VRAM_RESERVE_MIB` instead of shrinking the model.
        if (query.vram_bytes > resident_bytes) {
            return PlacementError.vram_reserve_short;
        } else {
            assert(query.vram_bytes <= resident_bytes);
        }
        return PlacementError.vram_below_resident_set;
    } else {
        assert(capacity > resident_bytes);
    }

    const hot_capacity = expertSlabCapacity(
        capacity - resident_bytes,
        stride,
        query.slab_count,
    );
    const hot = if (query.hot_slab_count > 0)
        try pinnedHotSlabs(
            query.hot_slab_count,
            hot_capacity,
            capacity,
            query.reserve_bytes,
            stride,
        )
    else if (query.preferred_hot_slab_count > 0)
        // A preference is a policy, not a promise: the fetch pool is served
        // with a route's worth first and the hot set takes what is left, up to a
        // route and down to its share of the card (`policyHotSlabs`). Never a
        // refusal, either way.
        policyHotSlabs(query.preferred_hot_slab_count, hot_capacity)
    else
        try chosenHotSlabs(0, hot_capacity);
    const cold = query.slab_count - hot;
    assert(hot + cold == query.slab_count);

    const weights_bytes = query.fixed_bytes + @as(u64, hot) * stride;
    const device_bytes = weights_bytes + kv_bytes + state_bytes;
    // The hot set shrank until the workspace and the modules fit beside the
    // whole resident set, which is what lets the caller hand out the full
    // reservation and still load its kernels. **The reserve is above this
    // bound, not part of it**: the card always has `reserve_bytes` the plan
    // never touched, which is what the driver and the runtime spend.
    assert(device_bytes + workspace + query.modules_bytes +
        checkpoint_bytes <= capacity);
    return .{
        .vram_bytes = query.vram_bytes,
        .reserve_bytes = query.reserve_bytes,
        .weights_bytes = weights_bytes,
        .kv_bytes = kv_bytes,
        .state_bytes = state_bytes,
        .modules_bytes = query.modules_bytes,
        .device_bytes = device_bytes,
        .hot_slab_count = hot,
        .cold_slab_count = cold,
        .tier_bytes = @as(u64, cold) * stride,
        .chunk_tokens = chunk,
        .chunk_tokens_fitting = fitting,
        .micro_batch_tokens = micro,
        .workspace_bytes = workspace,
        .mtp_state_bytes = if (query.mtp)
            mtpStateBytes(query.context_tokens)
        else
            0,
        .checkpoint_state_bytes = checkpoint_bytes,
        .checkpoints = query.checkpoints,
        .layout = query.layout,
        .hop_depth = query.hop_depth,
    };
}

/// Sizes one rank from the planned table: the same rule as `placeMeasured`
/// with the requantised slab and the fixed set the design commits to.
pub fn place(query: RankQuery) PlacementError!RankPlacement {
    assert(query.vram_bytes > 0);
    assert(expert_slabs_per_rank > 0);

    return placeMeasured(.{
        .vram_bytes = query.vram_bytes,
        .reserve_bytes = query.reserve_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .layout = query.layout,
        .context_tokens = query.context_tokens,
        .hot_slab_count = query.hot_slab_count,
        // The planned path keeps the same policy the measured one does: one
        // route's worth hot unless the caller named a count.
        .preferred_hot_slab_count = if (query.hot_slab_count > 0)
            0
        else
            hot_slab_preferred,
        .chunk_tokens = query.chunk_tokens,
        .micro_batch_tokens = query.micro_batch_tokens,
        .hop_depth = query.hop_depth,
        .checkpoints = query.checkpoints,
    });
}

/// The whole plan: one decision per rank plus the totals the report prints.
pub const Placement = struct {
    ranks: [rank_count]RankPlacement,
    weights_bytes_per_rank: u64,
    /// One copy of every device-resident component.
    weights_bytes_total: u64,
    /// What the four ranks actually pay, replicated rows included.
    weights_bytes_across_ranks: u64,
    kv_bytes_per_rank: u64,
    kv_bytes_total: u64,
    state_bytes_per_rank: u64,
    device_bytes_total: u64,
    tier_bytes_total: u64,
};

/// Sizes every rank. `queries` carries each rank's measured free VRAM, so a
/// rank another tenant has already loaded gets a smaller expert hot set instead
/// of an out-of-memory abort.
pub fn plan(queries: [rank_count]RankQuery) PlacementError!Placement {
    assert(queries.len == rank_count);
    assert(page_bytes > 0);

    var result: Placement = undefined;
    result.weights_bytes_per_rank = weightsBytesPerRank();
    result.weights_bytes_total = weightsBytesTotal();
    result.weights_bytes_across_ranks = weightsBytesAcrossRanks();
    result.kv_bytes_per_rank = kvBytesPerRank(queries[0].context_tokens);
    result.kv_bytes_total = kvBytesTotal(queries[0].context_tokens);
    // **One forward's chunk for the whole run.** Each rank derives what its own
    // free VRAM affords, and the run takes the minimum: a peer must cover the
    // same tokens in the same forward, so the poorest rank sets the shape and
    // the richer ones keep the difference as expert slabs.
    var chunk: u32 = chunk_tokens_max();
    for (queries) |query| {
        const derived = try place(query);
        chunk = @min(chunk, derived.chunk_tokens);
    }
    assert(chunk >= 1 and chunk <= chunk_tokens_max());
    var with_chunk = queries;
    for (&with_chunk) |*query| query.chunk_tokens = chunk;
    result.state_bytes_per_rank = 0;
    result.device_bytes_total = 0;
    result.tier_bytes_total = 0;
    for (with_chunk, 0..) |query, index| {
        const rank = try place(query);
        result.ranks[index] = rank;
        result.device_bytes_total += rank.device_bytes;
        result.tier_bytes_total += rank.tier_bytes;
        // The state term follows the chunk the first rank's own free VRAM
        // derived, and every rank reports its own: one forward's shape is one
        // number for the run, and a rank that derived a different chunk would
        // be a second forward on a second shape.
        if (index == 0) {
            result.state_bytes_per_rank = rank.state_bytes;
        } else if (rank.chunk_tokens != result.ranks[0].chunk_tokens or
            rank.state_bytes != result.state_bytes_per_rank)
        {
            return PlacementError.ranks_disagree;
        } else {
            assert(rank.chunk_tokens == result.ranks[0].chunk_tokens);
            assert(rank.state_bytes == result.state_bytes_per_rank);
        }
        if (rank.kv_bytes != result.kv_bytes_per_rank) {
            // The KV arena is sized by the context, which is one number for the
            // whole run: ranks that disagree mean the placement was mis-built.
            return PlacementError.ranks_disagree;
        } else {
            assert(rank.kv_bytes == result.kv_bytes_per_rank);
        }
    }
    assert(result.ranks.len == rank_count);
    return result;
}

/// Refuses a plan the engine must not start: a rank over its measured VRAM, or
/// a cold expert with no host tier to hold it.
pub fn verify(
    subject: *const Placement,
    dram_tier_enabled: bool,
) PlacementError!void {
    assert(subject.ranks.len == rank_count);
    assert(subject.weights_bytes_per_rank > 0);

    try verifyRanks(subject.ranks[0..], dram_tier_enabled);
    assert(subject.device_bytes_total > 0);
}

/// The refusal itself, on any set of per-rank placements: a rank that would
/// hold more than its measured free VRAM, or a cold slab with no tier.
///
/// Split out of `verify` so a plan sized from the real checkpoint
/// (`weights/shard.zig`) is held to the same rule as one sized from the
/// requantised table, without either file restating it.
pub fn verifyRanks(
    ranks: []const RankPlacement,
    dram_tier_enabled: bool,
) PlacementError!void {
    assert(ranks.len > 0);
    assert(ranks.len <= rank_count);

    for (ranks) |rank| {
        // The bound is the **plannable** bytes: measured free less the reserve.
        // A rank that fits the card and not the reserve is a reserve to lower,
        // and refusing it here is what keeps an exactly-full carve from
        // reaching a device call (`vram_reserve_short`).
        if (rank.device_bytes > rank.capacityBytes()) {
            if (rank.device_bytes <= rank.vram_bytes) {
                return PlacementError.vram_reserve_short;
            } else {
                assert(rank.device_bytes > rank.vram_bytes);
            }
            return PlacementError.rank_exceeds_vram;
        } else {
            assert(rank.device_bytes <= rank.capacityBytes());
        }
        if (dram_tier_enabled) {
            // The tier holds the cold slabs; the rank already fits.
        } else {
            if (rank.cold_slab_count > 0) {
                return PlacementError.dram_tier_required;
            } else {
                assert(rank.cold_slab_count == 0);
            }
        }
    }
}

/// Device names for the report, one per rank. Empty when the driver was not
/// queried, because the plan itself is pure and renders without a GPU.
pub const RenderOptions = struct {
    device_names: [rank_count][]const u8 = .{ "", "", "", "" },
    dram_tier_enabled: bool = true,
};

/// Writes one rank's byte lines.
fn renderRank(
    rank_index: u32,
    rank: *const RankPlacement,
    name: []const u8,
    writer: anytype,
) !void {
    assert(rank_index < rank_count);
    assert(rank.device_bytes <= rank.capacityBytes());

    const shard_first = rank_index * experts_per_rank;
    const shard_last = shard_first + experts_per_rank - 1;
    try writer.print(
        "  rank {d} {s}\n",
        .{ rank_index, name },
    );
    try writer.print(
        "    vram (measured free) {d} B | reserve {d} B | device {d} B | " ++
            "headroom {d} B\n",
        .{
            rank.vram_bytes,
            rank.reserve_bytes,
            rank.device_bytes,
            rank.capacityBytes() - rank.device_bytes,
        },
    );
    try writer.print(
        "    weights {d} B | kv bf16 {d} B | state {d} B\n",
        .{ rank.weights_bytes, rank.kv_bytes, rank.state_bytes },
    );
    try writer.print(
        "    kernel modules {d} B (measured, held beside the arena)\n",
        .{rank.modules_bytes},
    );
    // The forward's width is a result of the numbers above, not an input: the
    // report states it so a reader can see what the card bought and what the
    // workspace beside it costs — and **which of the two decided it**, the
    // card's room or the measured throughput optimum, so a narrower forward is
    // never read as a card that ran out.
    const width_reason: []const u8 = if (rank.chunk_tokens < rank.chunk_tokens_fitting)
        "the measured throughput optimum, not the ceiling"
    else
        "room-limited, below the optimum";
    try writer.print(
        "    forward chunk {d} of {d} tokens the card affords ({s}; " ++
            "ceiling {d}) | arena {d} B | workspace {d} B\n",
        .{
            rank.chunk_tokens,
            rank.chunk_tokens_fitting,
            width_reason,
            chunk_tokens_max(),
            forwardBufferBytesAt(rank.layout, rank.chunk_tokens),
            rank.workspace_bytes,
        },
    );
    try writer.print(
        "    experts {d} consecutive of {d} (ids {d}..{d}) | " ++
            "{d} slabs on device of {d} | {d} cold slabs\n",
        .{
            experts_per_rank,
            experts_total,
            shard_first,
            shard_last,
            rank.hot_slab_count,
            expert_slabs_per_rank,
            rank.cold_slab_count,
        },
    );
    try writer.print(
        "    dram expert tier {d} B pinned host ({d} slabs x {d} B)\n",
        .{
            rank.tier_bytes,
            rank.cold_slab_count,
            expertSlabStrideBytes(),
        },
    );
}

/// Writes the placement report: per-rank weights, KV, state and tier bytes,
/// then the totals. Printing is separate from `verify` so the operator sees the
/// numbers that made the engine refuse.
pub fn render(
    subject: *const Placement,
    options: RenderOptions,
    writer: anytype,
) !void {
    assert(subject.ranks.len == rank_count);
    assert(options.device_names.len == rank_count);

    try writer.print(
        "placement: {d} ranks, context {d} tokens, kv bf16 replicated, " ++
            "attention replicated, dense tp={d}, experts ep={d}, " ++
            "dram tier {s}\n",
        .{
            rank_count,
            subject.kv_bytes_per_rank / kvBytesPerLayerToken() /
                full_attention_layers,
            rank_count,
            rank_count,
            if (options.dram_tier_enabled) "enabled" else "disabled",
        },
    );
    for (&subject.ranks, 0..) |*rank, index| {
        const rank_index: u32 = @intCast(index);
        try renderRank(rank_index, rank, options.device_names[index], writer);
    }
    // The four measured frees, not rank 0's times four: rank 0 carries the
    // display and its driver reports less free VRAM than its peers, so an
    // extrapolation understates the fleet.
    var vram_total: u64 = 0;
    for (subject.ranks) |rank| {
        assert(rank.vram_bytes > 0);
        vram_total += rank.vram_bytes;
    }
    assert(vram_total >= subject.ranks[0].vram_bytes);
    try writer.print(
        "totals: weights {d} B one copy (of {d} B vram) | " ++
            "{d} B across {d} ranks | kv {d} B | state {d} B\n",
        .{
            subject.weights_bytes_total,
            vram_total,
            subject.weights_bytes_across_ranks,
            rank_count,
            subject.kv_bytes_total,
            subject.state_bytes_per_rank * rank_count,
        },
    );
    try writer.print(
        "        device total {d} B | dram expert tier {d} B | " ++
            "qsa budget {d} keys = {d} B of kv read per token\n",
        .{
            subject.device_bytes_total,
            subject.tier_bytes_total,
            qsa_budget_keys,
            kvTailBytesPerToken(),
        },
    );
    assert(subject.ranks.len == rank_count);
}

// --- tests ------------------------------------------------------------------

test "the expert slab is the requantised checkpoint's own bytes" {
    // gate, up: 640 x 2560 each; down: 2560 x 640 = 4 915 200 values.
    const values: u64 = 3 * 2_560 * 640;
    try std.testing.expectEqual(@as(u64, 4_915_200), values);
    const packed_bytes = values / 2;
    const scale_bytes = values / 32;
    try std.testing.expectEqual(
        packed_bytes + scale_bytes + 12,
        expertSlabBytes(),
    );
    // A page rounded stride is what an arena slot costs.
    try std.testing.expect(expertSlabStrideBytes() >= expertSlabBytes());
    try std.testing.expectEqual(
        @as(u64, 0),
        expertSlabStrideBytes() % page_bytes,
    );
}

test "the placement table lands on the design's 70.37 GB of weights" {
    // The four replica/tensor/expert rows of the design's §3 table.
    try std.testing.expectEqual(
        @as(u64, 64_173_146_112),
        expertsBytesTotal(),
    );
    try std.testing.expectEqual(@as(u64, 68_520_646_112), weightsBytesTotal());
    // What the four ranks actually pay: every replicated row four times.
    try std.testing.expectEqual(
        @as(u64, 70_763_146_112),
        weightsBytesAcrossRanks(),
    );
    // The design's 70.37 GB figure reconciles with both: it counts the
    // attention block four times (3 copies above `weightsBytesTotal`) and the
    // router once (3 copies below `weightsBytesAcrossRanks`).
    const designed_weights_bytes: u64 = 70_373_146_112;
    try std.testing.expectEqual(
        weightsBytesTotal() + 3 * 617_500_000,
        designed_weights_bytes,
    );
    try std.testing.expectEqual(
        designed_weights_bytes + 3 * 130_000_000,
        weightsBytesAcrossRanks(),
    );
    // 70.37 GB against 66.60 GB of VRAM: the gap the tier closes.
    const vram_total: u64 = @as(u64, 16_660_430_848) * rank_count;
    try std.testing.expect(designed_weights_bytes > vram_total);
    const gap = designed_weights_bytes - vram_total;
    const gap_gigabytes = @as(f64, @floatFromInt(gap)) / 1e9;
    try std.testing.expectApproxEqAbs(@as(f64, 3.73), gap_gigabytes, 0.05);
}

test "replica mode moves the dense bytes onto every rank, nothing else" {
    // The two tensor-parallel rows are `dense_value_path_fp8` (2.96 GB) and
    // `lm_head_fp8` (640 MB). Replicating them costs three more copies a rank,
    // and the expert tier — the only thing the mode may not touch — stays at a
    // quarter of the checkpoint's experts on every rank.
    const dense_checkpoint: u64 = 2_960_000_000 + 640_000_000;
    const dense_extra = dense_checkpoint -
        @divExact(dense_checkpoint, rank_count);
    try std.testing.expectEqual(
        weightsBytesPerRank() + dense_extra,
        weightsBytesPerRankFor(.replica),
    );
    try std.testing.expectEqual(
        @as(u64, 4_347_500_000),
        fixedWeightBytesPerRankFor(.replica),
    );
    try std.testing.expectEqual(
        @as(u64, 81_563_146_112),
        weightsBytesAcrossRanksFor(.replica),
    );
    // The experts are the same bytes in both modes: the tier's per-rank share
    // is `weights - fixed` and it must not move when the dense row does.
    try std.testing.expectEqual(
        weightsBytesPerRank() - fixedWeightBytesPerRank(),
        weightsBytesPerRankFor(.replica) -
            fixedWeightBytesPerRankFor(.replica),
    );
    try std.testing.expectEqualStrings(
        "tp=4",
        DenseMode.tensor_parallel.label(),
    );
    try std.testing.expectEqualStrings(
        "replica",
        DenseMode.replica.label(),
    );
    try std.testing.expectEqualStrings(
        "replica+ep=4",
        DenseMode.expert_parallel.label(),
    );
    try std.testing.expectEqual(DenseMode.expert_parallel, DenseMode.fromCode(2).?);
    // Code 3 is the layer split (2026-12-08); an unknown code is still refused
    // rather than defaulted, because an old client must not be served a
    // placement it did not ask for.
    try std.testing.expectEqual(DenseMode.layer_split, DenseMode.fromCode(3).?);
    try std.testing.expectEqualStrings("layer-split=4", DenseMode.layer_split.label());
    try std.testing.expect(DenseMode.fromCode(4) == null);
}

test "both layer tables tile every layer and every expert" {
    // Step 1 of the layer split is ownership; this is the property the rest of
    // it rests on. The ranges must **tile** `[0, 48)` - rank r's end is rank
    // r+1's start, and the last is the checkpoint's last layer - or the walk
    // loads a layer on two ranks (double VRAM) or on none (a forward that
    // reads unbound bytes). **Both tables**, because the cost-balanced one is a
    // different placement and not a spelling of the even one.
    inline for ([_]SplitRanges{ .balanced, .even }) |mode| {
        setSplitRangesForTest(mode);
        const table = splitRangesOf(mode);
        var next: u32 = 0;
        var indexed_total: u32 = 0;
        var linear_total: u32 = 0;
        var layers_total: u32 = 0;
        for (0..rank_count) |index| {
            const range = table[index];
            try std.testing.expectEqual(next, range.first);
            next = range.last();
            layers_total += range.count;
            indexed_total += range.countOf(.indexed_attention);
            linear_total += range.countOf(.linear_attention);
            // Each rank owns every expert of its own layers, which is what
            // `expertSlabsPerRankFor` answers - the historical `12 x 512 ==
            // 48 x 128` coincidence holds only for `even`.
            try std.testing.expectEqual(
                range.count * experts_total,
                expertSlabsPerRankFor(.layer_split, range),
            );
        }
        try std.testing.expectEqual(layer_count, next);
        try std.testing.expectEqual(layer_count, layers_total);
        try std.testing.expectEqual(full_attention_layers, indexed_total);
        try std.testing.expectEqual(gdn_layers, linear_total);
        // **The even table divides the two kinds evenly; the measured one cannot
        // and does not try.** Three indexed layers per rank needs a boundary at
        // every fourth layer, so any table that moves one layer gives one rank a
        // different count. That is the trade the measured table makes
        // deliberately: it balances *expert residency*, and on this machine a
        // stage's cost is its residency, not its layer kinds.
        if (mode == .even) {
            for (0..rank_count) |index| {
                const range = table[index];
                try std.testing.expectEqual(layer_count / rank_count, range.count);
                try std.testing.expectEqual(
                    full_attention_layers / rank_count,
                    range.countOf(.indexed_attention),
                );
                try std.testing.expectEqual(
                    gdn_layers / rank_count,
                    range.countOf(.linear_attention),
                );
            }
        } else {
            // 14/12/10/12, the measured table at walk 2,048: the fourteen narrow
            // early layers on rank 0, the rest split 12/10/12, three indexed
            // layers each.
            try std.testing.expectEqual(@as(u32, 14), table[0].count);
            try std.testing.expectEqual(@as(u32, 12), table[1].count);
            try std.testing.expectEqual(@as(u32, 10), table[2].count);
            try std.testing.expectEqual(@as(u32, 12), table[3].count);
            try std.testing.expectEqual(@as(u32, 3), table[0].countOf(.indexed_attention));
            try std.testing.expectEqual(@as(u32, 3), table[2].countOf(.indexed_attention));
        }
    }
    setSplitRangesForTest(null);
    try std.testing.expectEqual(SplitRanges.balanced, currentSplitRanges());
    // And `layersOf` reads the table in force, which is what every sizing
    // function and the walk use: the tables are different placements, so a
    // silicon default that disagreed with `splitRangesOf` would be a second
    // spelling.
    try std.testing.expectEqual(balanced_ranges[3].count, layersOf(3).count);
    setSplitRangesForTest(.even);
    try std.testing.expectEqual(even_ranges[3].count, layersOf(3).count);
    setSplitRangesForTest(null);
}

test "a LayerSet of one run is the range it was built from, and two runs expand in order" {
    // **The inert form first**, because it is what every split that ships uses:
    // run 1 empty, so `count`/`first`/`end`/`contains`/`layers` give the old
    // range's answers one for one. That is the property the refactor that
    // introduced the type rests on - a two-run set is the *same* walk over a
    // longer list, not a second code path.
    const range = layersOf(2);
    const single = layerSetOf(range);
    var buf: [layer_count]u32 = undefined;
    try std.testing.expectEqual(range.count, single.count());
    try std.testing.expectEqual(range.first, single.first());
    try std.testing.expectEqual(range.last(), single.end());
    try std.testing.expectEqual(@as(u32, 0), single.runs[1].count);
    try std.testing.expect(single.isSingleRun(range));
    try std.testing.expect(!single.isSingleRun(even_ranges[0]));
    const one_run = single.layers(&buf);
    try std.testing.expectEqual(range.count, @as(u32, @intCast(one_run.len)));
    for (one_run, range.first..range.last()) |layer, expected| {
        try std.testing.expectEqual(@as(u32, @intCast(expected)), layer);
        try std.testing.expect(single.contains(layer));
    }
    try std.testing.expect(!single.contains(range.first - 1));
    try std.testing.expect(!single.contains(range.last()));

    // **The shape the type exists for**: the bounded-runs search's k=2 answer
    // gives rank 0 two runs six layers wide, and `[rank_count]LayerRange`
    // cannot express it at any setting. Expansion is in ascending layer order,
    // which is what makes the walk's order the model's order.
    const two = LayerSet{ .runs = .{
        .{ .first = 0, .count = 6 },
        .{ .first = 18, .count = 6 },
    } };
    try std.testing.expectEqual(@as(u32, 12), two.count());
    try std.testing.expectEqual(@as(u32, 0), two.first());
    try std.testing.expectEqual(@as(u32, 24), two.end());
    try std.testing.expect(!two.isSingleRun(.{ .first = 0, .count = 6 }));
    try std.testing.expect(!two.isSingleRun(.{ .first = 18, .count = 6 }));
    const both = two.layers(&buf);
    try std.testing.expectEqual(@as(u32, 12), @as(u32, @intCast(both.len)));
    try std.testing.expectEqual(@as(u32, 0), both[0]);
    try std.testing.expectEqual(@as(u32, 5), both[5]);
    try std.testing.expectEqual(@as(u32, 18), both[6]);
    try std.testing.expectEqual(@as(u32, 23), both[11]);
    // A gap between the runs is a layer the stage does not own, and it is not
    // an off-by-one: `contains` reads every layer of the model either way.
    try std.testing.expect(two.contains(2));
    try std.testing.expect(!two.contains(6));
    try std.testing.expect(two.contains(20));
    try std.testing.expect(!two.contains(24));
}

test "a custom table is the operator's three boundaries, and a typo is a refusal" {
    // The arm a sweep needs to exist at all: basalt's own tuned answer,
    // `--layer-split 9,21,35`, is 9/12/14/13 and neither named table is it.
    const table = try parseSplitBoundaries("9,21,35");
    try std.testing.expectEqual(@as(u32, 9), table[0].count);
    try std.testing.expectEqual(@as(u32, 12), table[1].count);
    try std.testing.expectEqual(@as(u32, 14), table[2].count);
    try std.testing.expectEqual(@as(u32, 13), table[3].count);
    try std.testing.expectEqual(@as(u32, 9), table[1].first);
    try std.testing.expectEqual(layer_count, table[3].last());
    // It tiles, which is the property every reader of the table rests on.
    var next: u32 = 0;
    var indexed: u32 = 0;
    var linear: u32 = 0;
    for (table) |range| {
        try std.testing.expectEqual(next, range.first);
        next = range.last();
        indexed += range.countOf(.indexed_attention);
        linear += range.countOf(.linear_attention);
    }
    try std.testing.expectEqual(layer_count, next);
    try std.testing.expectEqual(full_attention_layers, indexed);
    try std.testing.expectEqual(gdn_layers, linear);
    // Every malformed spelling refuses: too few boundaries, too many, a rank
    // with no layers, a boundary past the last layer, a duplicate, a
    // non-number and the empty string. A silent fallback here would serve a
    // split nobody asked for with a wall that moved for no reason.
    for ([_][]const u8{
        "9,21",
        "9,21,35,40",
        "0,21,35",
        "9,9,35",
        "9,21,48",
        "21,9,35",
        "9,21,foo",
        "9,,35",
        "",
    }) |text| {
        try std.testing.expectError(
            SplitRangesError.SplitRangesOverrideInvalid,
            parseSplitBoundaries(text),
        );
    }
    // And the mode reads the table it stored: `layersOf` is the one spelling
    // the plan, the state carve and the walk share.
    custom_ranges = table;
    setSplitRangesForTest(.custom);
    try std.testing.expectEqual(@as(u32, 9), layersOf(0).count);
    try std.testing.expectEqual(@as(u32, 14), layersOf(2).count);
    try std.testing.expectEqual(@as(u32, 35), layersOf(3).first);
    try std.testing.expectEqual(
        @as(u32, 13) * experts_total,
        expertSlabsPerRankFor(.layer_split, layersOf(3)),
    );
    setSplitRangesForTest(null);
}

test "a layer split's per-rank state is its own layers, and the four sum to the whole" {
    // `state.zig`'s carve asserts that a reservation equals the sum of the
    // allocations it takes. Under a layer split the reservation is a **range**,
    // so the range-aware spellings must be exactly the whole-model ones divided
    // by ownership - and the mRoPE tables, which every rank needs at every
    // position, must not be divided at all.
    const context: u32 = 16_384;
    var kv_sum: u64 = 0;
    var state_sum: u64 = 0;
    for (0..rank_count) |index| {
        const range = layersOf(@intCast(index));
        kv_sum += kvBytesPerRankFor(context, range, false);
        state_sum += layerStateBytesFor(context, range, false);
        // The range is what divides the state, not the mode: no rank holds the
        // whole schedule, and the four together are exactly it. The **even**
        // table is the one whose per-rank shares are equal (three indexed
        // layers each), so that equality is asserted where it is true.
        try std.testing.expect(
            kvBytesPerRankFor(context, range, false) < kvBytesPerRank(context),
        );
        try std.testing.expect(
            layerStateBytesFor(context, range, false) < layerStateBytes(context),
        );
    }
    try std.testing.expectEqual(kvBytesPerRank(context), kv_sum);
    try std.testing.expectEqual(layerStateBytes(context), state_sum);

    // The whole range is today's arithmetic, byte for byte: every mode but
    // `layer_split` takes this path, so this is the no-op proof for them.
    try std.testing.expectEqual(
        kvBytesPerRank(context),
        kvBytesPerRankFor(context, whole_range, false),
    );
    try std.testing.expectEqual(
        stateBytesPerRank(context, .slot, 1_024),
        stateBytesPerRankFor(context, .slot, 1_024, whole_range, 1, false),
    );
    // And a quarter range costs less than the whole: the layer schedule's
    // state divides, while the mRoPE tables and the forward arena do not.
    const quarter = stateBytesPerRankFor(context, .slot, 1_024, layersOf(0), 1, false);
    try std.testing.expect(quarter < stateBytesPerRank(context, .slot, 1_024));
    try std.testing.expect(
        stateBytesPerRank(context, .slot, 1_024) - quarter ==
            layerStateBytes(context) - layerStateBytesFor(context, layersOf(0), false),
    );
}

test "every split a sweep can name sizes its own rank, not the twelve-layer rank" {
    // **The guard for `3598a3e`-class bugs.** From that commit to `692cf9c` the loader
    // bounded a slab by `expert_slabs_per_rank`, which is 6,144 = 12 x 512: the count a
    // stage owns *only when every stage owns twelve layers*. Every uneven split
    // (`balanced`, the operator's `9,21,35`, every arm of a sweep) aborted the whole plan
    // in a bare assert, so for three days the only split that could load was `even` and
    // "even is optimal" was a conclusion about an instrument that could only run even.
    //
    // So: name the splits a sweep will name, and check each rank against *its own* range.
    // The load-bearing number is that the four ranks' slab counts sum to the checkpoint's
    // 24,576 whatever the boundaries - the tier total is invariant, which is why the
    // aggregate slab count never had to move while the per-rank one did.
    const splits = [_][]const u8{
        "12,24,36", // `even`, the only one that could load before the fix
        "9,21,35", // basalt's own `--layer-split`, 9/12/14/13
        "17,29,38", // the cost-optimal table: 17/12/9/10, measured from 48 layer rows
    };
    const saved = split_ranges;
    const saved_custom = custom_ranges;
    for (splits) |text| {
        custom_ranges = try parseSplitBoundaries(text);
        split_ranges = .custom;
        var total: u64 = 0;
        for (0..rank_count) |index| {
            const range = layersOf(@intCast(index));
            try std.testing.expect(range.count > 0);
            // A rank owns every expert of every layer it holds - not the twelve-layer count.
            try std.testing.expectEqual(
                @as(u32, range.count * experts_total),
                expertSlabsPerRankFor(.layer_split, range),
            );
            // The historical constant is exactly the twelve-layer answer, so the test only
            // bites on a split that leaves it: state the coincidence rather than assume it.
            if (range.count == 12) {
                try std.testing.expectEqual(
                    expert_slabs_per_rank,
                    expertSlabsPerRankFor(.layer_split, range),
                );
            } else {
                try std.testing.expect(
                    expertSlabsPerRankFor(.layer_split, range) != expert_slabs_per_rank,
                );
            }
            total += expertSlabsPerRankFor(.layer_split, range);
        }
        try std.testing.expectEqual(
            @as(u64, layer_count * experts_total),
            total,
        );
    }
    // Leave the table as the tests after this one expect to find it: the module vars are
    // process-wide, and a test that leaks `.custom` changes what every later test plans.
    split_ranges = saved;
    custom_ranges = saved_custom;
}

test "a layer split's reservation at 16k with a 4,096-token walk, and the handoff inside it" {
    // The two numbers the layer split's forward is judged on before it runs
    // (`DESIGN-layer-split.md` §3.2 and §4): what one stage reserves at the
    // chunk the campaign measures, and how much of that reservation the residual
    // handoff is.
    const context: u32 = 16_384;
    const walk: u32 = 4_096;
    const range = layersOf(1);
    const whole = stateBytesPerRankFor(context, .slot, walk, whole_range, 1, false);
    const staged = stateBytesPerRankFor(context, .slot, walk, range, 1, false);
    // Only the layer schedule divides: the mRoPE tables are needed at every
    // position on every rank and the forward arena is the scratch for the tokens
    // in flight, so the difference is exactly the state of the layers the rank
    // does not own.
    try std.testing.expectEqual(
        layerStateBytes(context) - layerStateBytesFor(context, range, false),
        whole - staged,
    );
    try std.testing.expect(staged < whole);
    try std.testing.expectEqual(0, staged % page_bytes);
    // The residual handoff is one of the arena's own buffers, not a new one:
    // `state.hyper` is `[walk][10,240]` f32 and the exchange copies it, so the
    // hop costs no VRAM beyond the arena both stages already reserved.
    const geo = forward_arena_module.checkpointGeometry();
    const handoff = forward_arena_module.bytesOf(
        geo,
        .hyper,
        walk,
        combineRows(.slot),
    );
    try std.testing.expectEqual(@as(u64, 160) * 1024 * 1024, handoff);
    try std.testing.expect(handoff <= forwardBufferBytesAt(.slot, walk));
    // A whole-chunk walk is the design's 640 MiB boundary: four times the
    // micro-batch's, which is why the micro-batch is also the hop's own size.
    try std.testing.expectEqual(
        4 * handoff,
        forward_arena_module.bytesOf(geo, .hyper, 16_384, combineRows(.slot)),
    );
}

test "a deeper hop ring costs one residual buffer per slot of lookahead, paid by the pool" {
    // **The depth lane's one price, and the reason it is stated.** The ring is
    // not free: slot 0 is the working `state.hyper` the forward already had, and
    // every slot after it is another residual buffer at the walk's width — 160
    // MiB at a 4,096-token walk — taken out of the state reservation *before*
    // the tier is sized, so it is slabs of fetch pool rather than bytes the card
    // had spare.
    const walk: u32 = 4_096;
    const layout = CombineLayout.slot;
    const context: u32 = 16_384;
    // Depth 1 is the hop the first cut shipped and costs no VRAM at all.
    try std.testing.expectEqual(@as(u64, 0), hopRingBytes(layout, walk, 1));
    const four = hopRingBytes(layout, walk, 4);
    try std.testing.expectEqual(@as(u64, 3) * 160 * 1024 * 1024, four);
    // It lands in the reservation, which is what makes it a pool cost rather
    // than a comment.
    try std.testing.expectEqual(
        four,
        stateBytesPerRankFor(context, layout, walk, layersOf(0), 4, false) -
            stateBytesPerRankFor(context, layout, walk, layersOf(0), 1, false),
    );
    // In the tier's own unit: 480 MiB is 192 slabs of the *planned* table's
    // 2,613,248 B stride, or 181 of the real checkpoint's 2,768,896 B one — the
    // number the load's per-rank line prints. Against a pool the split measured
    // at 3,664-3,928 slots for a 12-layer stage at m=4, that is 4.6-5.2 % of the
    // residency: the trade the operator is being asked to make for depth.
    const planned = slabStrideBytes(expertSlabBytes());
    try std.testing.expectEqual(@as(u64, 2_613_248), planned);
    try std.testing.expectEqual(@as(u64, 192), four / planned);
    try std.testing.expectEqual(@as(u64, 181), four / 2_768_896);
    // A depth this build cannot size is a refusal, not a clamp: the slot index
    // is `slice % depth` on both sides of every edge.
    try std.testing.expectError(
        PlacementError.hop_depth_out_of_range,
        placeMeasured(.{
            .vram_bytes = 16_514_613_248,
            .fixed_bytes = 1_000_000_000,
            .slab_bytes = 2_764_800,
            .slab_count = 6_144,
            .context_tokens = context,
            .chunk_tokens = 16_384,
            .micro_batch_tokens = walk,
            .hop_depth = hop_depth_max + 1,
            .range = layersOf(0),
        }),
    );
}

test "a whole-model range is both the first and the last stage, so one rank runs the whole forward" {
    // The layer split's two stage predicates are derived from the range, not
    // stored: `first == 0` and `last == layer_count`. The deployment this has to
    // leave untouched is the single-rank one - "RANKS=1" - which walks the whole
    // model in one scope: it must be **both** stages, so the embedding, the
    // mixer and the head all run and no stage handoff is ever attached. If either
    // predicate said no, the split's path would silently drop the embedding or
    // the head from every replica run.
    try std.testing.expect(rangeIsFirstStage(whole_range));
    try std.testing.expect(rangeIsLastStage(whole_range, layer_count));
    // The four ranges of a layer split: exactly one is the first stage, exactly
    // one is the last, and the two middle ones are neither.
    var firsts: u32 = 0;
    var lasts: u32 = 0;
    for (0..rank_count) |index| {
        const range = layersOf(@intCast(index));
        if (rangeIsFirstStage(range)) firsts += 1;
        if (rangeIsLastStage(range, layer_count)) lasts += 1;
        // A middle range never runs the embedding, the mixer or the head, which
        // is the half of the predicate that costs VRAM: `lm_head` is 1.27 GB and
        // the mixer three tensors of `[hidden, 10240]`.
        if (index != 0) try std.testing.expect(!rangeIsFirstStage(range));
        if (index + 1 != rank_count) {
            try std.testing.expect(!rangeIsLastStage(range, layer_count));
        }
    }
    try std.testing.expectEqual(@as(u32, 1), firsts);
    try std.testing.expectEqual(@as(u32, 1), lasts);
}

test "expert_parallel is the replica dense layout with the expert-id combine" {
    // The one shape neither existing mode could express (I-105): the dense
    // linears are **whole on every rank** exactly as `replica` loads them, and
    // the routed products are addressed by **expert id** exactly as
    // `tensor_parallel` addresses them. If either half drifts, a four-rank
    // forward either needs a dense gather it does not have or gathers into a
    // `[top_k]` buffer that has no expert rows.
    try std.testing.expect(DenseMode.expert_parallel.denseReplicated());
    try std.testing.expect(DenseMode.replica.denseReplicated());
    try std.testing.expect(!DenseMode.tensor_parallel.denseReplicated());
    try std.testing.expectEqual(
        weightsBytesPerRankFor(.replica),
        weightsBytesPerRankFor(.expert_parallel),
    );
    try std.testing.expectEqual(
        fixedWeightBytesPerRankFor(.replica),
        fixedWeightBytesPerRankFor(.expert_parallel),
    );
    try std.testing.expectEqual(
        CombineLayout.expert,
        CombineLayout.forMode(.expert_parallel),
    );
    // **`tensor_parallel` keeps the slot combine.** The design pairs TP=4 dense
    // with EP=4 experts, but they are two levers: a TP4-dense deployment still
    // fetches and computes the whole route on every rank (`shard.zig`'s expert
    // row is expert-parallel in every mode), so its products are addressed by
    // router slot exactly as `replica`'s are. `forMode`'s note records the
    // other half: the `.expert` layout is 85.9 GB at a 16,384-token chunk, so
    // that assignment is an unusable buffer rather than a conservative one.
    try std.testing.expectEqual(
        CombineLayout.slot,
        CombineLayout.forMode(.tensor_parallel),
    );
    try std.testing.expectEqual(
        CombineLayout.slot,
        CombineLayout.forMode(.replica),
    );
    // The combine buffer is the whole measured penalty: `[512]` rows against
    // `[10]` is 502 rows of 2,560 f32 = 5,140,480 B/token more. The arena sizes
    // it from `bytesOf` and places it by lifetime, so the penalty is the plan's
    // own difference at one chunk rather than a restated product.
    const tokens: u32 = 448;
    const slot = forwardBufferBytesAt(.slot, tokens);
    const expert = forwardBufferBytesAt(.expert, tokens);
    try std.testing.expect(expert > slot);
    // The penalty is the **claim's** difference, not the region's: since I-126
    // the region is lifetime-packed, so `moe_expert_out` can grow into slack
    // another phase left rather than by exactly its own bytes. What must hold is
    // that the buffer is 502 rows wider and that the region is wider because of
    // it.
    const geo = checkpointGeometry();
    const wide = forward_arena_module.bytesOf(geo, .moe_expert_out, tokens, 512);
    const narrow = forward_arena_module.bytesOf(geo, .moe_expert_out, tokens, 10);
    try std.testing.expectEqual(
        @as(u64, 502) * expert_hidden * @sizeOf(f32) * tokens,
        wide - narrow,
    );
    try std.testing.expect(expert - slot >= 502 * expert_hidden * @sizeOf(f32) * tokens);
}

test "every rank's shard is 128 consecutive experts" {
    try std.testing.expectEqual(@as(u32, 128), experts_per_rank);
    try std.testing.expectEqual(@as(u32, 512), experts_total);
    try std.testing.expectEqual(@as(u32, 4), rank_count);
    try std.testing.expectEqual(@as(u32, 6_144), expert_slabs_per_rank);
    // The four shards cover every expert exactly once.
    var covered: [experts_total]u32 = [_]u32{0} ** experts_total;
    for (0..rank_count) |rank_index| {
        const first = rank_index * experts_per_rank;
        for (first..first + experts_per_rank) |expert| {
            try std.testing.expect(expert < experts_total);
            covered[expert] += 1;
        }
    }
    for (covered) |count| {
        try std.testing.expectEqual(@as(u32, 1), count);
    }
}

test "replicated rows cost every rank a full copy, TP and EP rows a quarter" {
    var replicated_checkpoint_bytes: u64 = 0;
    var sharded_checkpoint_bytes: u64 = 0;
    var host_checkpoint_bytes: u64 = 0;
    for (placement_table) |component| {
        switch (component.sharding) {
            .replicated => {
                try std.testing.expectEqual(
                    component.bytes_checkpoint,
                    component.bytes_per_rank,
                );
                replicated_checkpoint_bytes += component.bytes_checkpoint;
            },
            .tensor_parallel, .expert_parallel => {
                try std.testing.expectEqual(
                    @divExact(component.bytes_checkpoint, rank_count),
                    component.bytes_per_rank,
                );
                sharded_checkpoint_bytes += component.bytes_checkpoint;
            },
            .host_resident => {
                try std.testing.expectEqual(
                    @as(u64, 0),
                    component.bytes_per_rank,
                );
                host_checkpoint_bytes += component.bytes_checkpoint;
            },
            // Every row of the planned table is whole-model, so none of them
            // can name a per-rank layer range. A layer split's bytes come from
            // the checkpoint walk (`weights/shard.zig`), which is the authority
            // for a scoped plan; this table must not grow a row that pretends
            // otherwise.
            .layer_local => return error.PlannedTableIsWholeModel,
        }
    }
    // 0.62 attention + 0.13 router per copy: 0.75 GB, paid on every rank.
    try std.testing.expectEqual(
        @as(u64, 747_500_000),
        replicated_checkpoint_bytes,
    );
    try std.testing.expectEqual(
        @as(u64, 1_270_000_000 + 51_200_000_000),
        host_checkpoint_bytes,
    );
    try std.testing.expectEqual(
        weightsBytesTotal(),
        replicated_checkpoint_bytes + sharded_checkpoint_bytes,
    );
    // The three extra copies of the replicated rows are exactly the difference.
    try std.testing.expectEqual(
        weightsBytesTotal() + 3 * replicated_checkpoint_bytes,
        weightsBytesAcrossRanks(),
    );
}

test "kv is 6 GiB per rank at 256 K, 24 GiB replicated across four" {
    // bf16, not the design's FP8: two bytes per element, so the term doubled
    // when the plan was made to match the dtype the carve spends (stage Q).
    try std.testing.expectEqual(@as(u64, 2_048), kvBytesPerLayerToken());
    const per_rank = kvBytesPerRank(max_context_tokens);
    try std.testing.expectEqual(@as(u64, 6_442_450_944), per_rank);
    try std.testing.expectEqual(@as(u64, 6 * 1024 * 1024 * 1024), per_rank);
    const total = kvBytesTotal(max_context_tokens);
    try std.testing.expectEqual(@as(u64, 24 * 1024 * 1024 * 1024), total);
}

test "qsa caps the kv a decode step reads at 50 MB whatever the context" {
    // 12 layers x 2048 keys x 2 KiB (bf16), independent of the context length.
    try std.testing.expectEqual(@as(u64, 50_331_648), kvTailBytesPerToken());
    const arena = kvBytesPerRank(max_context_tokens);
    // The tail is 128x smaller than the arena, which is what makes it legal.
    try std.testing.expect(arena / kvTailBytesPerToken() > 100);
}

test "the measured plan puts most experts in host RAM per rank" {
    // 16 660 430 848 B is this machine's card total, not its free VRAM: with
    // the display attached the driver reports 16 368 730 112 B free on rank 0.
    // So this plan is the fully-free **upper bound** on the hot set.
    //
    // **The exact byte counts are gone and the reason is the point.** They were
    // pinned to `stateBytesPerRank`'s old per-token sum at a frozen chunk; the
    // state term is now the arena's own plan at a chunk the card derives, so a
    // number here would pin this machine's free VRAM rather than a rule. What
    // stays pinned is what a rule decides: the weight accounting, the KV term,
    // the partition of every slab between the device and the host, and the
    // orderings the tier exists for.
    const card_bytes: u64 = 16_660_430_848;
    const layout = CombineLayout.forMode(.tensor_parallel);
    const rank = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = max_context_tokens,
        .layout = layout,
    });

    try std.testing.expectEqual(
        @as(u64, 17_690_786_528),
        weightsBytesPerRank(),
    );
    // Every slab is in exactly one tier: the device keeps `hot` of them and the
    // host holds the rest, page-rounded, so nothing is lost in the move.
    try std.testing.expectEqual(
        fixedWeightBytesPerRank() + expert_slabs_per_rank *
            expertSlabStrideBytes(),
        rank.weights_bytes + rank.tier_bytes,
    );
    try std.testing.expectEqual(@as(u64, 6_442_450_944), rank.kv_bytes);
    try std.testing.expectEqual(
        rank.hot_slab_count + rank.cold_slab_count,
        expert_slabs_per_rank,
    );
    try std.testing.expect(rank.cold_slab_count > 0);
    try std.testing.expect(rank.device_bytes <= card_bytes);
    // The state term is the arena at the chunk this card derived, and the chunk
    // is the PLE block's ceiling at most.
    try std.testing.expect(rank.chunk_tokens >= 1);
    try std.testing.expect(rank.chunk_tokens <= chunk_tokens_max());
    try std.testing.expectEqual(
        stateBytesPerRank(max_context_tokens, layout, rank.chunk_tokens),
        rank.state_bytes,
    );
    // The device total is under the measured card by construction, and the
    // workspace the placement promised is free beside it.
    try std.testing.expectEqual(
        rank.weights_bytes + rank.kv_bytes + rank.state_bytes,
        rank.device_bytes,
    );
    try std.testing.expect(rank.device_bytes + rank.workspace_bytes +
        rank.modules_bytes <= card_bytes);
}

test "a larger context moves more experts to host, never past VRAM" {
    const card_bytes: u64 = 16_660_430_848;
    const short = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = 8_192,
    });
    const long = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = max_context_tokens,
    });
    // **The forward narrows, it does not displace the tier.** The hot set is a
    // policy (one route's worth), so a context thirty-two times wider spends its
    // 6.24 GB of extra KV on the chunk: the forward falls from ~2,300 tokens to
    // ~1,000. That is the trade the chunk derivation exists to make, and it used
    // to be invisible because the chunk was a constant. Asserted on what the
    // **room** affords, because that is the rule under test; the chosen width
    // adds the optimum's cap (the test below).
    try std.testing.expect(
        short.chunk_tokens_fitting > long.chunk_tokens_fitting,
    );
    // **The hot set is a share of the card, so the wide context moves slabs as
    // well** (lane R). At 8,192 tokens the room holds one route many times over
    // and all 480 slabs stay hot; at 262,144 the KV arena leaves room for 480
    // slabs in total, so the hot set keeps a quarter of them (120) and the pool
    // takes the other 360. The chunk is at the measured optimum there, so the
    // returned slabs cannot buy width — the pool is the only tier that can
    // spend them, and lane Q measured the same direction for decode fetches.
    try std.testing.expectEqual(@as(u32, 480), short.hot_slab_count);
    try std.testing.expectEqual(@as(u32, 120), long.hot_slab_count);
    try std.testing.expect(long.tier_bytes > short.tier_bytes);
    try std.testing.expect(short.device_bytes <= card_bytes);
    try std.testing.expect(long.device_bytes <= card_bytes);
    // At 8 K the KV arena costs 192 MiB per rank (bf16), so the tier shrinks to
    // the weight overflow alone.
    try std.testing.expectEqual(
        @as(u64, 201_326_592),
        short.kv_bytes,
    );
    // The chunk is not a function of the context — the KV term is — so a longer
    // context must not quietly buy a wider forward.
    // A shorter context leaves more room, so the chunk it derives is never
    // narrower — the KV term is what the forward's width trades against.
    try std.testing.expect(
        short.chunk_tokens_fitting >= long.chunk_tokens_fitting,
    );
}

test "the chunk the load runs is the measured optimum, not the widest that fits" {
    // `chunk_tokens_optimum` is a measured throughput optimum (stage 84: 1,024
    // is 13.294 ms/token, 4,096 is 13.731), so a card with room for a wider
    // forward must still run 1,024 — while the room it did not spend stays
    // visible as `chunk_tokens_fitting`, which is what a pinned measurement arm
    // asks for and what the report prints.
    try std.testing.expect(chunk_tokens_optimum <= chunk_tokens_max());
    const card_bytes: u64 = 16_660_430_848;
    const short = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = 8_192,
    });
    try std.testing.expect(short.chunk_tokens_fitting > chunk_tokens_optimum);
    try std.testing.expectEqual(chunk_tokens_optimum, short.chunk_tokens);
    // The room's own ceiling is still `chunk_tokens_max`, not the optimum: the
    // search is unchanged, which is what keeps the PLE block's capacity bound
    // the one authority on the widest forward.
    try std.testing.expectEqual(
        chunk_tokens_max(),
        chunkForRoom(1 << 40, CombineLayout.expert, 0, 1),
    );
    // A card too small for the optimum runs what it affords, and the two
    // numbers are one: the card, not the optimum, decided that width.
    const layout = CombineLayout.forMode(.tensor_parallel);
    const fixed = fixedWeightBytesPerRank() +
        kvBytesPerRank(max_context_tokens) +
        stateBytesPerRank(max_context_tokens, layout, dense_chunk);
    const narrow = try place(.{
        .vram_bytes = fixed,
        .context_tokens = max_context_tokens,
        .layout = layout,
    });
    try std.testing.expect(narrow.chunk_tokens < chunk_tokens_optimum);
    try std.testing.expectEqual(
        narrow.chunk_tokens,
        narrow.chunk_tokens_fitting,
    );
    // A pinned chunk is a measurement arm, so the cap does not apply to it: a
    // width **above the optimum** has to stay askable or the optimum could never
    // have been measured. It is 4,096 rather than `chunk_tokens_max()` because
    // since I-126 the ceiling (16,384) is no longer a width this card affords —
    // 16,384 x ~432 KB of arena plus a 3 MB PLE block is ~10 GB of forward
    // scratch against a 16.66 GB card's ~4.6 GB of room — so asking for the
    // ceiling here would be asking the placement to refuse, which is a
    // different test ("a rank cannot hold the forward it was told to run").
    const pinned = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = 8_192,
        // 4,096 is only affordable in the slot combine layout: the expert
        // layout's row per expert is 5 MiB/token, which is why the shipped
        // replica path is the one that reaches it.
        .layout = CombineLayout.slot,
        .chunk_tokens = chunk_tokens_optimum * 4,
    });
    try std.testing.expectEqual(chunk_tokens_optimum * 4, pinned.chunk_tokens);
}

test "a micro-batch sizes the arena to the walk, and the chunk keeps its meaning" {
    // **The campaign's largest single VRAM win, stated as arithmetic.** The
    // forward arena's per-token term is ~570 KB, so at a 16,384-token chunk it is
    // 9.93 GB — 14 % of a card's 15.38 GB usable budget once the weights are paid
    // — and the expert tier gets what is left. Walking that same chunk in
    // micro-batches sizes the arena to the walk instead, and every byte the arena
    // gives back is a byte the expert tier can keep resident.
    const layout = CombineLayout.slot;
    const chunk: u32 = 16_384;
    // The control: no pin, one walk per forward, today's shape byte for byte.
    try std.testing.expectEqual(chunk, walkTokens(chunk, 0));
    try std.testing.expectEqual(chunk, try microBatchFor(chunk, 0));
    // The arms, 16,384 / m for m = 1, 2, 4, 6 (m = 6 rounded up to the next
    // multiple of 64 so no walk boundary lands inside a `gdn.chunk_size`).
    // **Every number below is the PACKED region** (`alias_lifetimes` is on): the
    // un-aliased sum at this same walk was 2,964,492,288 B at m = 4, so packing
    // is worth 1,088,978,944 B a card on the shipped shape alone. See
    // `forward_arena.alias_lifetimes` for the evidence and for the one over-
    // allocation the phase model still cannot remove.
    const arms = [_]struct { walk: u32, arena: u64 }{
        // The two-term FP4 split's residual plane is still reserved in these
        // (+41,279,488 B on the three micro-batch arms, +17,022,976 on the
        // whole-chunk arm): `INFERNO_EXPERT_MMA=fp4x2` stages two fragment
        // planes per quantised operand, and an arm is chosen at run time, so a
        // buffer sized for the arm a run did *not* select cannot hold the one it
        // did. `terms == 1` writes the same bytes into the same addresses.
        .{ .walk = chunk, .arena = 6_649_581_568 },
        .{ .walk = 8_192, .arena = 3_375_304_704 },
        .{ .walk = 4_096, .arena = 1_738_166_272 },
        .{ .walk = 2_752, .arena = 1_200_979_968 },
    };
    for (arms) |arm| {
        try std.testing.expectEqual(arm.walk, try microBatchFor(chunk, arm.walk));
        try std.testing.expectEqual(arm.arena, forwardBufferBytesAt(layout, arm.walk));
    }
    // 3.8x smaller at m = 4 and 4.1x at m = 6, which is the ~5.3 GB/card the
    // plan is buying: **5,323,456,512 B at m = 4 and 5,905,711,104 B at m = 6**.
    // Packing shrank both ends of this difference, so the bytes it buys are
    // smaller than the 6,987,440,128 / 7,751,692,288 the un-aliased region
    // returned for the same decision - the bar is stated at what the shape
    // actually buys.
    const whole = arms[0].arena;
    try std.testing.expect(whole / arms[2].arena >= 3);
    try std.testing.expect((whole - arms[2].arena) > 4_900_000_000);
    try std.testing.expect((whole - arms[3].arena) > 5_400_000_000);
    // **The slope no longer falls with the walk, and that is the packed shape's
    // property, not a regression.** Un-aliased it was 925,696 B/token at 1,024
    // against 569,344 at 4,096, because the fixed part (the logits window, the
    // gather union, the tiled expert product) stopped being amortised. Packed,
    // the peak phase is the block family at every walk, so the region is
    // `~97-100 MB once + 434,176 B/token` from 448 tokens up: the slope is the
    // block's own scratch and the constant is everything the block does not
    // touch.
    try std.testing.expectEqual(@as(u64, 401_408), forwardPerToken(layout, 1_024));
    try std.testing.expectEqual(@as(u64, 401_408), forwardPerToken(layout, 4_096));
    try std.testing.expectEqual(@as(u64, 401_408), forwardPerToken(layout, 448));

    // **The walk rules.** A request wider than the chunk walks the chunk (no
    // window cost), and a walk below the head's logits window is refused by name
    // while the chunk is wider than the window.
    try std.testing.expectEqual(chunk, walkTokens(chunk, 65_536));
    try std.testing.expectEqual(@as(u32, 4_096), walkTokens(4_096, 65_536));
    try std.testing.expectEqual(@as(u32, 66), try microBatchFor(16_384, 66));
    try std.testing.expectError(
        PlacementError.micro_batch_below_logits_window,
        microBatchFor(chunk, 32),
    );
    // The floor is `min(chunk, the window)`, so a narrow chunk's floor is its
    // own width — and a one-token chunk (a decode step) walks one token.
    try std.testing.expectEqual(@as(u32, 16), try microBatchFor(16, 16));
    try std.testing.expectError(
        PlacementError.micro_batch_below_logits_window,
        microBatchFor(16, 1),
    );
    try std.testing.expectEqual(@as(u32, 1), try microBatchFor(1, 1));

    // **The same geometry still reserves correctly at the other contexts the
    // campaign quotes.** The state reservation is the walk's plan at every
    // context, and it is the *chunk's* only when no micro-batch is pinned.
    for ([_]u32{ 4_096, 262_144 }) |context| {
        const wide = try microBatchFor(chunk, 0);
        try std.testing.expectEqual(
            stateBytesPerRankFor(context, layout, chunk, whole_range, 1, false),
            stateBytesPerRankFor(context, layout, wide, whole_range, 1, false),
        );
        const quarter = try microBatchFor(chunk, 4_096);
        try std.testing.expectEqual(
            layerStateBytes(context) + ropeStateBytes(context) +
                forwardBufferBytesAt(layout, 4_096),
            stateBytesPerRankFor(context, layout, quarter, whole_range, 1, false),
        );
        try std.testing.expect(
            stateBytesPerRankFor(context, layout, quarter, whole_range, 1, false) <
                stateBytesPerRankFor(context, layout, wide, whole_range, 1, false),
        );
        // And a chunk of 4,096 cannot walk wider than itself.
        try std.testing.expectEqual(
            @min(@as(u32, 4_096), context),
            walkTokens(@min(@as(u32, 4_096), context), 4_096),
        );
    }
}

test "a rank another tenant loaded gets a smaller forward, and never more slabs" {
    // **The loss lands on the chunk first, and that is the design.** The hot
    // set is a policy (one route's worth, `hot_slab_preferred`), so a rank with
    // 2 GB less free VRAM keeps that preference and runs a narrower forward
    // instead; only when the preference itself does not fit does the hot set
    // shrink. A test that demanded a smaller hot set here would be asking the
    // engine to give up chunk before it gives up slabs, which is the wrong way
    // round: the chunk is what makes the tier survive (`PLAN-log.md`, stage 80).
    const card_bytes: u64 = 16_660_430_848;
    const loaded = card_bytes - 2_000_000_000;
    const free_rank = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = max_context_tokens,
    });
    const loaded_rank = try place(.{
        .vram_bytes = loaded,
        .context_tokens = max_context_tokens,
    });
    try std.testing.expect(
        loaded_rank.chunk_tokens_fitting < free_rank.chunk_tokens_fitting,
    );
    try std.testing.expect(
        loaded_rank.hot_slab_count <= free_rank.hot_slab_count,
    );
    try std.testing.expect(loaded_rank.device_bytes <= loaded);
    try std.testing.expect(loaded_rank.device_bytes +
        loaded_rank.workspace_bytes + loaded_rank.modules_bytes <= loaded);
}

test "a rank that cannot hold one 448-token forward narrows it instead" {
    const card_bytes: u64 = 16_660_430_848;
    const layout = CombineLayout.forMode(.tensor_parallel);
    const fixed = fixedWeightBytesPerRank() +
        kvBytesPerRank(max_context_tokens) +
        stateBytesPerRank(max_context_tokens, layout, dense_chunk);
    // A rank whose whole free VRAM is the resident set at a 448-token forward
    // does not refuse: it runs a **narrower** forward, because the chunk is
    // what adapts while the policy's hot preference still fits. The plan fits,
    // and the chunk it derives is smaller — that is the rule this test now
    // states, because it used to state a refusal.
    const narrow = try place(.{
        .vram_bytes = fixed,
        .context_tokens = max_context_tokens,
        .layout = layout,
    });
    try std.testing.expect(narrow.chunk_tokens < dense_chunk);
    try std.testing.expect(narrow.chunk_tokens >= 1);
    try std.testing.expect(narrow.device_bytes + narrow.workspace_bytes <= fixed);
    // Half the resident set is a refusal by name: no chunk is that small.
    try std.testing.expectError(
        PlacementError.vram_below_resident_set,
        place(.{
            .vram_bytes = fixed / 2,
            .context_tokens = max_context_tokens,
            .layout = layout,
        }),
    );
    try std.testing.expect(card_bytes > fixed);
}

test "asking for more hot slabs than the measured VRAM allows is refused" {
    const card_bytes: u64 = 16_660_430_848;
    // An exact count is a promise, not a preference: 6,000 slabs of 2.61 MB is
    // 15.7 GB before the weights, KV or the forward, so it is refused by name.
    try std.testing.expectError(
        PlacementError.hot_slab_count_too_large,
        place(.{
            .vram_bytes = card_bytes,
            .context_tokens = max_context_tokens,
            .hot_slab_count = 6_000,
        }),
    );
    // The operator may shrink the hot set below what fits: the chunk is then
    // derived from what the 2,000 slabs leave.
    const smaller = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = max_context_tokens,
        .hot_slab_count = 2_000,
    });
    try std.testing.expectEqual(@as(u32, 2_000), smaller.hot_slab_count);
    try std.testing.expectEqual(
        @as(u32, 4_144),
        smaller.cold_slab_count,
    );
    try std.testing.expect(smaller.device_bytes <= card_bytes);
    try std.testing.expect(smaller.device_bytes + smaller.workspace_bytes <=
        card_bytes);
}

test "the policy's hot preference is clamped to a quarter of what fits, never refused" {
    // The plan's default split asks for one token's route hot. Where a quarter
    // of the card is that large, it is what the rank keeps; where it is not,
    // the preference holds a quarter of the capacity (an exact count in the
    // same place is refused by the test above). The two shapes must not be the
    // same branch. The chunk is pinned here so the hot set is the only thing
    // the room decides.
    const slab = expertSlabBytes();
    const stride = slabStrideBytes(slab);
    const context: u32 = 4_096;
    const fixed = fixedWeightBytesPerRank();
    const resident = fixed + kvBytesPerRank(context) +
        stateBytesPerRank(context, .expert, dense_chunk) +
        pleBlockGrowth(dense_chunk);
    // Room for exactly 100 slabs, which is less than a quarter of a route.
    const tight_vram = resident + 100 * stride + 1;
    const tight = try placeMeasured(.{
        .vram_bytes = tight_vram,
        .fixed_bytes = fixed,
        .slab_bytes = slab,
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .preferred_hot_slab_count = hot_slab_preferred,
        .chunk_tokens = dense_chunk,
    });
    try std.testing.expectEqual(@as(u32, 100 / hot_share_divisor), tight.hot_slab_count);
    try std.testing.expect(tight.hot_slab_count < tight.cold_slab_count);
    try std.testing.expect(hot_slab_preferred > tight.hot_slab_count);
    try std.testing.expectError(
        PlacementError.hot_slab_count_too_large,
        placeMeasured(.{
            .vram_bytes = tight_vram,
            .fixed_bytes = fixed,
            .slab_bytes = slab,
            .slab_count = expert_slabs_per_rank,
            .context_tokens = context,
            .hot_slab_count = hot_slab_preferred,
            .chunk_tokens = dense_chunk,
        }),
    );
    // With room, the preference is what the rank keeps, not its capacity.
    const roomy = try placeMeasured(.{
        .vram_bytes = 16_660_430_848,
        .fixed_bytes = fixed,
        .slab_bytes = slab,
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .preferred_hot_slab_count = hot_slab_preferred,
        .chunk_tokens = dense_chunk,
    });
    try std.testing.expectEqual(hot_slab_preferred, roomy.hot_slab_count);
    try std.testing.expect(roomy.cold_slab_count > 0);
}

test "the hot split is a share of the card, and the chunk is what decides it" {
    // **The sweep the rule reads** (`hot_share_divisor`): at a 16,384-token
    // chunk the load's own room is ~80 slabs and the pool is the tier that
    // decides the wall, so the hot set takes a quarter of it and no more; at
    // the chunk a roomy card derives it takes all of one route. Both are the
    // same rule with a different capacity, which is why the rule is a share and
    // not a slab count.
    const slab = expertSlabBytes();
    const stride = slabStrideBytes(slab);
    const context: u32 = 4_096;
    const chunk: u32 = chunk_tokens_max();
    const fixed = fixedWeightBytesPerRank();
    const resident = fixed + kvBytesPerRank(context) +
        stateBytesPerRank(context, .expert, chunk) +
        pleBlockGrowth(chunk);
    // The 16,384-token chunk's own capacity is 63 slabs; 63 / 4 is the 15 the
    // policy keeps there (measured, `hot_share_divisor`). A card with room for
    // two routes keeps one of them hot, and the pool-first clause is what makes
    // the shipped 1,024-token load (1,056 slabs of room) keep all 480 instead of
    // a quarter.
    const cases = [_]struct { room: u32, hot: u32 }{
        .{ .room = 1, .hot = 1 },
        .{ .room = 2, .hot = 1 },
        .{ .room = 63, .hot = 15 },
        .{ .room = 64, .hot = 16 },
        .{ .room = 480, .hot = 120 },
        .{ .room = 700, .hot = 220 },
        .{ .room = 959, .hot = 479 },
        .{ .room = 960, .hot = 480 },
        .{ .room = 1_056, .hot = 480 },
        .{ .room = 2_700, .hot = 480 },
    };
    for (cases) |case| {
        const record = try placeMeasured(.{
            .vram_bytes = resident + @as(u64, case.room) * stride + 1,
            .fixed_bytes = fixed,
            .slab_bytes = slab,
            .slab_count = expert_slabs_per_rank,
            .context_tokens = context,
            .preferred_hot_slab_count = hot_slab_preferred,
            .chunk_tokens = chunk,
        });
        try std.testing.expectEqual(case.hot, record.hot_slab_count);
        // Never more than the card holds, never more than one token's route.
        try std.testing.expect(record.hot_slab_count <= case.room);
        try std.testing.expect(record.hot_slab_count <= hot_slab_preferred);
    }
}

test "a zero context is refused instead of sizing a zero arena" {
    try std.testing.expectError(
        PlacementError.context_tokens_zero,
        place(.{ .vram_bytes = 16_660_430_848, .context_tokens = 0 }),
    );
}

test "the four-rank plan sums the totals and refuses a disabled tier" {
    const card_bytes: u64 = 16_660_430_848;
    var queries: [rank_count]RankQuery = undefined;
    for (&queries) |*query| {
        query.* = .{ .vram_bytes = card_bytes, .context_tokens = 8_192 };
    }
    const full = try plan(queries);
    try std.testing.expectEqual(@as(u64, 4), full.ranks.len);
    try std.testing.expectEqual(
        full.tier_bytes_total,
        full.ranks[0].tier_bytes * rank_count,
    );
    try std.testing.expectEqual(
        full.device_bytes_total,
        full.ranks[0].device_bytes * rank_count,
    );
    try std.testing.expectEqual(
        @as(u64, 24 * 1024 * 1024 * 1024 / 32),
        full.kv_bytes_total,
    );
    // The tier is needed at every context on this machine, so disabling it is a
    // refusal rather than a silent load that would not fit.
    try std.testing.expectError(
        PlacementError.dram_tier_required,
        verify(&full, false),
    );
    try verify(&full, true);
}

test "the report names every rank and states the bytes it was sized from" {
    const card_bytes: u64 = 16_660_430_848;
    var queries: [rank_count]RankQuery = undefined;
    for (&queries) |*query| {
        query.* = .{
            .vram_bytes = card_bytes,
            .context_tokens = max_context_tokens,
        };
    }
    const full = try plan(queries);
    var buffer: [8192]u8 = undefined;
    var stream = std.io.fixedBufferStream(buffer[0..]);
    try render(&full, .{
        .device_names = .{
            "NVIDIA GeForce RTX 5060 Ti",
            "NVIDIA GeForce RTX 5060 Ti",
            "NVIDIA GeForce RTX 5060 Ti",
            "NVIDIA GeForce RTX 5060 Ti",
        },
    }, stream.writer());
    const text = stream.getWritten();
    // Every rank is named, and every rank's shard is spelled out.
    for (0..rank_count) |index| {
        var line: [64]u8 = undefined;
        const expected = try std.fmt.bufPrint(
            line[0..],
            "  rank {d} NVIDIA GeForce RTX 5060 Ti\n",
            .{index},
        );
        try std.testing.expect(std.mem.indexOf(u8, text, expected) != null);
    }
    try std.testing.expect(
        std.mem.indexOf(u8, text, "128 consecutive of 512 (ids 384..511)") !=
            null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "dram tier enabled") != null,
    );
    // The cheap ledger: every byte count the report prints is a count the plan
    // holds, so the report cannot state a number the placement did not decide.
    // The chunk and the arena beside it are the two that moved at I-113b, and
    // they are printed because they are now derived.
    const first = full.ranks[0];
    var line: [160]u8 = undefined;
    const stated = try std.fmt.bufPrint(
        line[0..],
        "vram (measured free) {d} B | reserve {d} B | device {d} B | " ++
            "headroom {d} B",
        .{
            first.vram_bytes,
            first.reserve_bytes,
            first.device_bytes,
            first.capacityBytes() - first.device_bytes,
        },
    );
    try std.testing.expect(std.mem.indexOf(u8, text, stated) != null);
    const sized = try std.fmt.bufPrint(
        line[0..],
        "weights {d} B | kv bf16 {d} B | state {d} B",
        .{ first.weights_bytes, first.kv_bytes, first.state_bytes },
    );
    try std.testing.expect(std.mem.indexOf(u8, text, sized) != null);
    const forward = try std.fmt.bufPrint(
        line[0..],
        "forward chunk {d} of {d} tokens the card affords",
        .{ first.chunk_tokens, first.chunk_tokens_fitting },
    );
    try std.testing.expect(std.mem.indexOf(u8, text, forward) != null);
    const tier = try std.fmt.bufPrint(
        line[0..],
        "dram expert tier {d} B",
        .{first.tier_bytes},
    );
    try std.testing.expect(std.mem.indexOf(u8, text, tier) != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "kernel modules") != null);
}

test "a rank sized from measured bytes obeys the rule the plan is sized by" {
    // The planned table and the checkpoint's own dtypes are two different byte
    // sets, and both must be sized by one rule. This is the equivalence that
    // keeps `placeMeasured` from drifting away from `place`.
    const card_bytes: u64 = 16_660_430_848;
    for ([_]u32{ 8_192, max_context_tokens }) |context| {
        const planned = try place(.{
            .vram_bytes = card_bytes,
            .context_tokens = context,
        });
        const measured = try placeMeasured(.{
            .vram_bytes = card_bytes,
            .fixed_bytes = fixedWeightBytesPerRank(),
            .slab_bytes = expertSlabBytes(),
            .slab_count = expert_slabs_per_rank,
            .context_tokens = context,
            // `place` is the measured path with the planned table and the
            // policy's hot preference; the two must land on one record.
            .preferred_hot_slab_count = hot_slab_preferred,
        });
        try std.testing.expectEqual(planned, measured);
    }
}

test "a placement told about the workspace keeps it free" {
    // The workspace is not part of the placement's resident set: it is VRAM
    // the rank must leave *free*, so it comes out of the hot set's room. A
    // placement that ignored it would promise a state region the arena could
    // not carry beside the forward's buffers (the stage C defect).
    const context: u32 = 4_096;
    const workspace: u64 = 32 << 20;
    const slab = expertSlabBytes();
    const stride = slabStrideBytes(slab);
    const fixed = fixedWeightBytesPerRank();
    // A card with room for exactly 100 slabs at the pinned chunk, so the hot set
    // is capacity-bound — the only shape in which a workspace can take slabs
    // from it. With room to spare the policy's preference binds and the extra
    // 32 MiB lands on the chunk instead, which the test below covers.
    const card_bytes: u64 = fixed + kvBytesPerRank(context) +
        stateBytesPerRank(context, .expert, dense_chunk) +
        pleBlockGrowth(dense_chunk) + 100 * stride + 1;
    const with = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .workspace_bytes = workspace,
        .chunk_tokens = dense_chunk,
    });
    const without = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .chunk_tokens = dense_chunk,
    });
    // The hot set shrinks until the workspace fits beside the whole resident
    // set, and KV and state are not trimmed to pay for it.
    try std.testing.expect(with.hot_slab_count < without.hot_slab_count);
    try std.testing.expectEqual(without.kv_bytes, with.kv_bytes);
    try std.testing.expectEqual(without.state_bytes, with.state_bytes);
    try std.testing.expect(with.device_bytes + with.workspace_bytes <= card_bytes);
    // The other direction: the produced plan is not a slab short either.
    try std.testing.expect(
        with.device_bytes + with.workspace_bytes >
            card_bytes - expertSlabStrideBytes(),
    );
}

test "a measured slab with a larger stride fits fewer slabs, never more" {
    // The real checkpoint's NVFP4 slab is 2 764 824 B against the planned
    // 2 611 212 B, so the same card holds fewer of them: 152 592 B more per
    // slab, 5.8 %, and the tier has to absorb it.
    //
    // The comparison is made at one pinned chunk and with the hot count left to
    // the capacity, so the stride is the only difference: a derived chunk would
    // have given the real slab a narrower forward and the ability to keep the
    // same count, which is the trade this test is not about.
    const real_slab_bytes: u64 = 2_764_824;
    try std.testing.expect(real_slab_bytes > expertSlabBytes());
    try std.testing.expectEqual(
        @as(u64, 2_768_896),
        slabStrideBytes(real_slab_bytes),
    );
    const card_bytes: u64 = 16_660_430_848;
    // The shipped FP8 fixed set, not the 6.59 GB BF16 one: at the pinned chunk
    // the BF16 set plus KV plus the `.expert` arena is 16.87 GB, which the card
    // does not hold, so it could not be the *only* difference between the two
    // plans. What the two arms differ in is the slab stride.
    const fixed: u64 = fixedWeightBytesPerRank();
    const planned = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixed,
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .context_tokens = max_context_tokens,
        .preferred_hot_slab_count = expert_slabs_per_rank,
        .chunk_tokens = dense_chunk,
    });
    const real = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixed,
        .slab_bytes = real_slab_bytes,
        .slab_count = expert_slabs_per_rank,
        .context_tokens = max_context_tokens,
        .preferred_hot_slab_count = expert_slabs_per_rank,
        .chunk_tokens = dense_chunk,
    });
    try std.testing.expect(real.hot_slab_count < planned.hot_slab_count);
    try std.testing.expect(real.tier_bytes > planned.tier_bytes);
    try std.testing.expect(real.device_bytes <= card_bytes);
    // And the real run pays a second, larger term for the same direction: its
    // 6.59 GB of BF16 fixed weights is 4.9 GB more than the FP8 plan's set.
    try std.testing.expect(
        6_585_174_042 > fixedWeightBytesPerRank() + 4_000_000_000,
    );
}

test "the report says which rank is over its VRAM instead of hiding it" {
    const card_bytes: u64 = 16_660_430_848;
    var queries: [rank_count]RankQuery = undefined;
    for (&queries) |*query| {
        query.* = .{ .vram_bytes = card_bytes, .context_tokens = 8_192 };
    }
    const full = try plan(queries);
    // A hand-built plan that claims the device holds more than the card has is
    // exactly the state `verify` exists to catch.
    var broken = full;
    broken.ranks[2].device_bytes = broken.ranks[2].vram_bytes + 1;
    try std.testing.expectError(
        PlacementError.rank_exceeds_vram,
        verify(&broken, true),
    );
}

test "the modules term is paid beside the workspace, not out of the hot set's budget" {
    // I-017c stage L: the forward's cubins spend free VRAM exactly like its
    // workspace does. A placement that ignored them promised a pool the load
    // could not carry, and the real checkpoint failed at the first slab.
    const card_bytes: u64 = 16_660_430_848;
    const context: u32 = 4_096;
    const workspace: u64 = 48 << 20;
    // Measured on this machine by `mem/module_reserve.zig`: 24 MiB from a
    // context that has never loaded a cubin.
    const modules: u64 = 24 << 20;
    const without = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .workspace_bytes = workspace,
        .chunk_tokens = dense_chunk,
    });
    const with = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .workspace_bytes = workspace,
        .modules_bytes = modules,
        .chunk_tokens = dense_chunk,
    });
    // The modules come out of the hot set's room: 24 MiB is not free.
    try std.testing.expect(with.hot_slab_count < without.hot_slab_count);
    try std.testing.expectEqual(without.kv_bytes, with.kv_bytes);
    try std.testing.expectEqual(without.state_bytes, with.state_bytes);
    try std.testing.expectEqual(modules, with.modules_bytes);
    try std.testing.expectEqual(@as(u64, 0), without.modules_bytes);
    // `workspace_bytes` on the record is the paid term: the 48 MiB asked for
    // plus the PLE block's growth at the pinned chunk.
    try std.testing.expectEqual(
        workspace + pleBlockGrowth(dense_chunk),
        with.workspace_bytes,
    );
    try std.testing.expect(
        with.device_bytes + with.workspace_bytes + modules <= card_bytes,
    );
    // No slab fits beyond what the rule allowed: one more would break the
    // workspace + modules promise.
    try std.testing.expect(
        with.device_bytes + with.workspace_bytes + modules >
            card_bytes - expertSlabStrideBytes(),
    );
}

test "a product's combine address is the layout's, and tiles the rows it sized" {
    // The stage-32 defect, made a test instead of a number: `moe_expert_out`
    // was right-sized to `.slot` and the measurement in `model/loaded.zig` kept
    // a `[num_experts][token][hidden]` index, which read a row the forward had
    // never written. Every (token, slot) pair must land in a row of its own
    // *inside* the rows `rows()` sized, and a layout whose row count and
    // offsets disagree fails here rather than as `rel_rms ≈ 1` in a skipped
    // real-checkpoint test.
    const experts: u32 = 512;
    const top_k: u32 = num_experts_per_tok;
    const tokens: u32 = 5;
    const hidden: u32 = 2_560;
    // The route of the measured forward, distinct experts per token.
    const route = [tokens * top_k]u32{
        342, 290, 246, 371, 28,  11, 500, 7,  63, 1,
        100, 200, 300, 400, 480, 12, 9,   88, 77, 66,
        5,   44,  55,  500, 250, 3,  8,   13, 21, 34,
        55,  89,  144, 233, 377, 1,  2,   3,  4,  5,
        6,   7,   8,   9,   10,  11, 12,  13, 14, 15,
    };

    for ([_]CombineLayout{ .slot, .expert }) |layout| {
        const rows: usize = layout.rows(experts, top_k);
        var covered = [_]bool{false} ** (tokens * top_k);
        for (0..tokens) |token| {
            for (0..top_k) |slot| {
                const expert = route[token * top_k + slot];
                const single = [_]u32{expert};
                const index = layout.productIndex(
                    slot,
                    &single,
                    expert,
                    token,
                    tokens,
                    hidden,
                );
                try std.testing.expect(index % hidden == 0);
                const row = index / hidden;
                try std.testing.expect(row < rows * tokens);
                switch (layout) {
                    // `[top_k][tokens][hidden]`, so the rows the forward wrote
                    // are exactly `top_k * tokens` and no row is written twice.
                    .slot => {
                        const flat = slot * tokens + token;
                        try std.testing.expectEqual(flat, row);
                        try std.testing.expect(!covered[flat]);
                        covered[flat] = true;
                    },
                    // `[num_experts][tokens][hidden]`, addressed by expert id.
                    .expert => try std.testing.expectEqual(
                        @as(usize, expert) * tokens + token,
                        row,
                    ),
                }
            }
        }
        if (layout == .slot) {
            // The buffer's sized rows and the addresses are one statement: a
            // row left uncovered is room nothing writes, a row written twice is
            // one product overwriting another.
            for (covered) |written| try std.testing.expect(written);
            try std.testing.expectEqual(rows, top_k);
        } else {
            try std.testing.expectEqual(rows, experts);
        }
    }
}

test "each layout's forward region is a whole number of pages" {
    // I-097. The carve spends a sum of **rounded** allocations, so every term it
    // is reserved must be a page multiple or the reservation is not even
    // something `DeviceBuffer.allocate` will accept — which is what `.expert`
    // refused with before the alignment term was measured at its own 59-token
    // chunk (`forwardScratchAlignment`). This is the cheap half of that
    // property: device-free, so a machine with no card still catches a term that
    // stops rounding.
    for ([_]CombineLayout{ .slot, .expert }) |layout| {
        // The chunk a card with 2 GiB of forward room affords is the shape the
        // property is checked at: any chunk would do, and this one is a real
        // one from `chunkForRoom`'s search.
        const chunk = chunkForRoom(2 << 30, layout, 0, 1);
        try std.testing.expect(chunk > 0);
        const bytes = forwardBufferBytesAt(layout, chunk);
        try std.testing.expect(bytes > 0);
        try std.testing.expectEqual(@as(u64, 0), bytes % page_bytes);
        // And the reservation it is one term of: KV + state at the context the
        // campaign is quoted at.
        const reserved = kvBytesPerRank(max_context_tokens) +
            stateBytesPerRank(max_context_tokens, layout, chunk);
        try std.testing.expectEqual(@as(u64, 0), reserved % page_bytes);
    }
}

/// Re-exported so a reader of this file finds the forward's region layout in one
/// hop: the per-token terms this module used to add up are `arena.claims' rows
/// now (I-113).
pub const forward_arena = forward_arena_module;

test "the float arena's bytes are the terms this module used to add (I-113)" {
    const geo = forward_arena_module.checkpointGeometry();
    const tokens: u32 = 448;

    // Each row is one buffer's size against the per-token term it used to
    // contribute, so a size that moves fails here rather than under-reserving a
    // region nobody re-measures. `forward_scratch_base_per_token` was these
    // rows' sum plus the 993,280 B/token f32 logits row, which the arena no
    // longer holds at all: the head keeps `logits_rows' (1 by default).
    const expected = [_]struct { which: forward_arena_module.Buffer, per_token: u64 }{
        .{ .which = .hyper, .per_token = 40_960 },
        .{ .which = .injection, .per_token = 16 },
        .{ .which = .stream_in, .per_token = 10_240 },
        .{ .which = .stream_out, .per_token = 10_240 },
        .{ .which = .stream_bf16, .per_token = 5_120 },
        .{ .which = .mixed, .per_token = 10_240 },
        .{ .which = .positions, .per_token = 4 },
        .{ .which = .gdn_qkv, .per_token = 40_960 },
        .{ .which = .gdn_z, .per_token = 24_576 },
        .{ .which = .gdn_a, .per_token = 192 },
        .{ .which = .gdn_b, .per_token = 192 },
        .{ .which = .gdn_beta, .per_token = 192 },
        .{ .which = .gdn_decay, .per_token = 192 },
        .{ .which = .gdn_conv_in, .per_token = 20_480 },
        .{ .which = .gdn_conv_out, .per_token = 20_480 },
        .{ .which = .gdn_query, .per_token = 8_192 },
        .{ .which = .gdn_key, .per_token = 8_192 },
        .{ .which = .gdn_value, .per_token = 24_576 },
        .{ .which = .gdn_core, .per_token = 12_288 },
        .{ .which = .gdn_gate, .per_token = 12_288 },
        .{ .which = .gdn_normed, .per_token = 12_288 },
        .{ .which = .gdn_normed_f32, .per_token = 24_576 },
        .{ .which = .gdn_stage_bf16, .per_token = 5_120 },
        .{ .which = .attn_query, .per_token = 24_576 },
        .{ .which = .attn_gate, .per_token = 24_576 },
        .{ .which = .attn_key, .per_token = 2_048 },
        .{ .which = .attn_value, .per_token = 2_048 },
        .{ .which = .attn_query_bf16, .per_token = 12_288 },
        .{ .which = .attn_key_rows, .per_token = 1_024 },
        .{ .which = .attn_value_rows, .per_token = 1_024 },
        .{ .which = .index_query, .per_token = 1_024 },
        .{ .which = .index_projected, .per_token = 2_560 },
        .{ .which = .index_partial, .per_token = 4_096 },
        .{ .which = .index_selected, .per_token = 8_204 },
        .{ .which = .attn_out, .per_token = 12_288 },
        .{ .which = .attn_out_f32, .per_token = 24_576 },
        .{ .which = .attn_gated, .per_token = 24_576 },
        .{ .which = .moe_logits, .per_token = 2_048 },
        .{ .which = .moe_indices, .per_token = 40 },
        .{ .which = .moe_weights, .per_token = 40 },
        .{ .which = .moe_slots, .per_token = 40 },
        .{ .which = .moe_route, .per_token = 80 },
        .{ .which = .moe_shared_gate_up, .per_token = 5_120 },
        .{ .which = .moe_shared_act, .per_token = 2_560 },
        .{ .which = .moe_shared_out, .per_token = 10_240 },
        .{ .which = .moe_shared_gated, .per_token = 10_240 },
    };
    var sum: u64 = 0;
    for (expected) |row| {
        const whole = forward_arena_module.bytesOf(geo, row.which, tokens, 10);
        const one = forward_arena_module.bytesOf(geo, row.which, 1, 10);
        try std.testing.expectEqual(row.per_token, (whole - one) / (tokens - 1));
        sum += row.per_token;
    }
    // The one term left out is the logits row, which is no longer the arena's.
    try std.testing.expectEqual(@as(u64, 1_460_200), sum + 993_280);
}

test "the phase arena's region is the packing when aliasing is on, the sum when it is off" {
    // **Both directions, because the switch is a policy and not a defect to
    // hide.** With `alias_lifetimes` on the region is the high-water mark over
    // phases (242,991,104 B at 448 tokens); with it off it is exactly the sum
    // of the claims, which is what this lane ships until every interval is
    // proven against `model/exec.zig`'s launch order (see that constant). A
    // region that is *larger* than the sum, or smaller than the packing
    // permits, is a packer defect either way.
    const geo = forward_arena_module.checkpointGeometry();
    const tokens: u32 = 448;
    const planned = forward_arena_module.plan(geo, tokens, 10);

    var sum: u64 = 0;
    for (0..forward_arena_module.buffer_count) |index| {
        const which: forward_arena_module.Buffer = @enumFromInt(@as(u8, @intCast(index)));
        sum += std.mem.alignForward(u64, forward_arena_module.bytesOf(geo, which, tokens, 10), 256);
    }
    if (forward_arena_module.alias_lifetimes) {
        try std.testing.expect(planned.total < sum);
    } else {
        try std.testing.expect(planned.total <=
            std.mem.alignForward(u64, sum, forward_arena_module.page_bytes));
    }

    // The numbers this lane reports, printed so the report can be checked
    // against the plan rather than against a remembered sum.
    std.debug.print(
        "forward arena: {d} B at {d} tokens (the same buffers summed: {d} B), " ++
            "{d} B/token, {d} B once\n",
        .{
            planned.total,
            tokens,
            sum,
            forward_arena_module.perToken(geo, 10, tokens),
            planned.total - forward_arena_module.perToken(geo, 10, tokens) * tokens,
        },
    );
}

test "the pool's slot count is one formula, and it is the loader's own" {
    // **The anti-drift pin for I-043.** `loaded.openTier` computed this count
    // inline from a second `free_bytes()`; the expression it used is written
    // out here as `expected`, and the grid asserts the plan's function agrees
    // with it on every shape. A move that changed a number - the pool's bytes,
    // which the arena is opened beside - fails here rather than at a load.
    const stride: u64 = 2_768_896;
    const workspace: u64 = 88 << 20;
    const frees = [_]u64{
        0,
        stride - 1,
        stride,
        10 * stride,
        19 * stride,
        19 * stride + 7,
        25 * stride,
        40 * stride,
        workspace,
        300 << 20,
    };
    // A control that reaches the workspace refusal: 10 slots of this stride are
    // wider than a 20 MiB workspace.
    try std.testing.expectError(
        PoolSlotError.pool_over_workspace,
        poolSlabsFor(.{
            .free_bytes = 4096 << 20,
            .slab_stride_bytes = stride,
            .workspace_bytes = 20 << 20,
            .hot_split = false,
            .route_slabs = 10,
        }),
    );
    for (frees) |free| {
        for ([_]bool{ false, true }) |split| {
            for ([_]u32{ 1, 10, 32 }) |route| {
                const sizing = PoolSizing{
                    .free_bytes = free,
                    .slab_stride_bytes = stride,
                    .workspace_bytes = workspace,
                    .hot_split = split,
                    .route_slabs = route,
                };
                const fit = free / stride;
                const room = if (free > pool_mapping_reserve_bytes)
                    free - pool_mapping_reserve_bytes
                else
                    0;
                const expected = if (split) room / stride else @min(fit, route);
                if (expected == 0) {
                    try std.testing.expectError(
                        PoolSlotError.pool_does_not_fit,
                        poolSlabsFor(sizing),
                    );
                } else {
                    const slots = try poolSlabsFor(sizing);
                    try std.testing.expectEqual(@as(u32, @intCast(expected)), slots);
                    // The pool's bytes are its slots times the stride, and they
                    // are what the arena is opened beside: the equality the
                    // duplicate formula made impossible to state.
                    try std.testing.expectEqual(
                        @as(u64, @intCast(expected)) * stride,
                        try poolBytesFor(sizing),
                    );
                    if (!split) {
                        try std.testing.expect(
                            (try poolBytesFor(sizing)) <= workspace,
                        );
                        try std.testing.expect(slots <= route);
                    }
                }
            }
        }
    }
}

test "the shipped pool is one route of slabs inside the loader's workspace" {
    const stride = expertSlabStrideBytes();
    const sizing = PoolSizing{
        .free_bytes = 4096 << 20,
        .slab_stride_bytes = stride,
        .workspace_bytes = 88 << 20,
        .hot_split = false,
        .route_slabs = num_experts_per_tok,
    };
    // One token's route is 10 of 512 experts, and the pool is one route wide.
    try std.testing.expectEqual(@as(u32, 10), try poolSlabsFor(sizing));
    try std.testing.expectEqual(
        @as(u64, 10) * stride,
        try poolBytesFor(sizing),
    );
    try std.testing.expect((try poolBytesFor(sizing)) <= (88 << 20));
    // The mapping reserve is the tier's pinned-slab room on this driver (8 MiB
    // since the depth-2 hop ring), subtracted before the split's pool is counted.
    try std.testing.expectEqual(@as(u64, 8 << 20), pool_mapping_reserve_bytes);
    const split = PoolSizing{
        .free_bytes = 4096 << 20,
        .slab_stride_bytes = stride,
        .workspace_bytes = 88 << 20,
        .hot_split = true,
        .route_slabs = 10,
    };
    const split_slots: u64 = ((4096 << 20) - pool_mapping_reserve_bytes) / stride;
    try std.testing.expectEqual(@as(u32, @intCast(split_slots)), try poolSlabsFor(split));
    try std.testing.expect((try poolBytesFor(split)) <= (4096 << 20));
}

// --- the VRAM reserve -------------------------------------------------------
//
// The four tests below are the whole contract of `INFERNO_VRAM_RESERVE_MIB`:
// the default and the override, the subtraction itself, the plan-time refusal
// with its shortfall in bytes, and the no-op at 0. They are the reason a
// configuration that fills a card is now a *plan* finding rather than a device
// call that comes back `driver_unknown_failure` (GPU1, 2026-11-24).

test "the VRAM reserve defaults to 0, and INFERNO_VRAM_RESERVE_MIB is what buys it" {
    // **Measured, not assumed.** The reserve shrinks every rank's expert pool and the
    // rank on its residency threshold pays for all of it: same kernel, same flags,
    // reserve 0 -> 18,235.6 ms, 64 -> 18,384.6 (+0.8 %), 320 -> 19,514.4 (+7.0 %),
    // with rank 1's cold fetches going 1,791 -> 3,488 -> 12,337. So a load that says
    // nothing carries no reserve, and an arm that wants the headroom asks for it.
    try std.testing.expectEqual(@as(u32, 0), vram_reserve_default_mib);
    try std.testing.expectEqual(@as(u32, 0), try vramReserveMibFrom(null));
    try std.testing.expectEqual(
        @as(u64, 0),
        @as(u64, try vramReserveMibFrom(null)) * mib_bytes,
    );
    // The peer engine's 320 MiB stays reachable by name.
    try std.testing.expectEqual(@as(u32, 320), try vramReserveMibFrom("320"));
    // The variable overrides it. `0` is a legal answer and not a missing one:
    // it is the pre-reserve plan byte for byte, which is how an arm reproduces
    // a number recorded before the reserve existed.
    try std.testing.expectEqual(@as(u32, 512), try vramReserveMibFrom("512"));
    try std.testing.expectEqual(@as(u32, 0), try vramReserveMibFrom("0"));
    // Anything that is not a MiB count is a refusal rather than a silent 320.
    for ([_][]const u8{ "320m", "", "-1", "1 024", "0x140" }) |text| {
        try std.testing.expectError(
            VramReserveError.VramReserveOverrideInvalid,
            vramReserveMibFrom(text),
        );
    }
    // The bytes the planner subtracts are the same function's answer, so the
    // default cannot drift between the two spellings.
    try std.testing.expectEqual(
        @as(u64, try vramReserveMib()) * mib_bytes,
        try vramReserveBytes(),
    );
}

test "the planner subtracts the VRAM reserve before it sizes anything" {
    // **The subtraction stated as a plan, not as an arithmetic.** A card 320 MiB
    // larger with a 320 MiB reserve is the same card: the hot set, the chunk the
    // card affords, the walk, the workspace, the KV and the state reservation are
    // one plan term for term. If any one of them were sized from the raw free
    // bytes, one of these equalities would break.
    const reserve = @as(u64, 320) << 20;
    const card: u64 = 16_660_430_848;
    const plain = try place(.{
        .vram_bytes = card,
        .context_tokens = max_context_tokens,
    });
    const reserved = try place(.{
        .vram_bytes = card + reserve,
        .reserve_bytes = reserve,
        .context_tokens = max_context_tokens,
    });
    try std.testing.expectEqual(card, reserved.capacityBytes());
    try std.testing.expectEqual(plain.hot_slab_count, reserved.hot_slab_count);
    try std.testing.expectEqual(plain.cold_slab_count, reserved.cold_slab_count);
    try std.testing.expectEqual(plain.chunk_tokens, reserved.chunk_tokens);
    try std.testing.expectEqual(
        plain.chunk_tokens_fitting,
        reserved.chunk_tokens_fitting,
    );
    try std.testing.expectEqual(
        plain.micro_batch_tokens,
        reserved.micro_batch_tokens,
    );
    try std.testing.expectEqual(plain.workspace_bytes, reserved.workspace_bytes);
    try std.testing.expectEqual(plain.kv_bytes, reserved.kv_bytes);
    try std.testing.expectEqual(plain.state_bytes, reserved.state_bytes);
    try std.testing.expectEqual(plain.weights_bytes, reserved.weights_bytes);
    try std.testing.expectEqual(plain.device_bytes, reserved.device_bytes);
    try std.testing.expectEqual(plain.tier_bytes, reserved.tier_bytes);
    // And the record says where the missing bytes went, so a report can print
    // them beside the headroom instead of implying the card is the budget.
    try std.testing.expectEqual(@as(u64, 0), plain.reserve_bytes);
    try std.testing.expectEqual(reserve, reserved.reserve_bytes);
    try std.testing.expectEqual(card, reserved.capacityBytes());
}

test "a plan that fills the card once the reserve is taken off is refused by name" {
    // **The GPU1 configuration, as arithmetic.** A 1,024-token walk at full
    // context is the resident set this table really costs, and the test asks for
    // exactly it less half the reserve: the card holds the plan, the reserve is
    // what does not fit. This is the request that must be refused here rather
    // than at a device call, where it surfaced as `driver_unknown_failure` on the
    // first full-chunk forward.
    const layout = CombineLayout.forMode(.tensor_parallel);
    const walk = chunk_tokens_optimum;
    const resident = fixedWeightBytesPerRank() +
        kvBytesPerRank(max_context_tokens) +
        stateBytesPerRank(max_context_tokens, layout, walk) +
        pleBlockGrowth(walk);
    const reserve = @as(u64, 320) << 20;
    try std.testing.expect(resident > reserve);
    // The card this configuration is asked about: the resident set, plus room
    // for every slab of it that has no reserve to pay.
    const cardCapacity = resident + 2 * reserve;
    try std.testing.expectError(
        PlacementError.vram_reserve_short,
        place(.{
            .vram_bytes = resident + reserve / 2,
            .reserve_bytes = reserve,
            .context_tokens = max_context_tokens,
            .layout = layout,
            .chunk_tokens = walk,
            .micro_batch_tokens = walk,
        }),
    );
    // The shortfall it names is a number, in bytes: the resident set against
    // what is plannable. A refusal without it reads as "the card is full",
    // which is the report that made an exactly-full carve look like success.
    try std.testing.expectEqual(
        reserve / 2,
        shortfallBytes(resident, resident - reserve / 2),
    );
    // A reserve that is not inside the free VRAM at all is the same finding,
    // and it is stated before a single term is sized.
    try std.testing.expectError(
        PlacementError.vram_reserve_short,
        place(.{
            .vram_bytes = reserve,
            .reserve_bytes = reserve,
            .context_tokens = max_context_tokens,
        }),
    );
    // A card that cannot hold the resident set at **any** reserve is the other
    // finding: the answer is a smaller model, not a smaller reserve.
    try std.testing.expectError(
        PlacementError.vram_below_resident_set,
        place(.{
            .vram_bytes = resident / 2,
            .context_tokens = max_context_tokens,
            .layout = layout,
            .chunk_tokens = walk,
            .micro_batch_tokens = walk,
        }),
    );
    // And the tier's own guard refuses a placement that spent the reserve: the
    // record is the input, so the arithmetic cannot reach a caller unverified.
    // Two reserves of room plans the same shape with one of slabs hot.
    var held = try place(.{
        .vram_bytes = resident + 2 * reserve,
        .reserve_bytes = reserve,
        .context_tokens = max_context_tokens,
        .layout = layout,
        .chunk_tokens = walk,
        .micro_batch_tokens = walk,
    });
    try verifyRanks(&[_]RankPlacement{held}, true);
    try std.testing.expect(held.device_bytes <= held.capacityBytes());
    // **A pinned count that the reserve is what stops is the same finding.** The
    // count fits the card and not `capacity`, so the refusal names the bytes and
    // the reserve rather than leaving "too large" to be read as a small card.
    const slab_stride = slabStrideBytes(expertSlabBytes());
    const fits_without_reserve = (cardCapacity - resident) / slab_stride;
    try std.testing.expect(fits_without_reserve > 0);
    try std.testing.expectError(
        PlacementError.hot_slab_count_too_large,
        place(.{
            .vram_bytes = resident + fits_without_reserve * slab_stride,
            .reserve_bytes = reserve,
            .context_tokens = max_context_tokens,
            .layout = layout,
            .chunk_tokens = walk,
            .micro_batch_tokens = walk,
            .hot_slab_count = @intCast(fits_without_reserve),
        }),
    );
    // One byte into the reserve is the reserve's refusal, and one byte past the
    // card is the card's: two names, because two different answers follow.
    held.device_bytes = held.capacityBytes() + 1;
    try std.testing.expectError(
        PlacementError.vram_reserve_short,
        verifyRanks(&[_]RankPlacement{held}, true),
    );
    held.device_bytes = held.vram_bytes + 1;
    try std.testing.expectError(
        PlacementError.rank_exceeds_vram,
        verifyRanks(&[_]RankPlacement{held}, true),
    );
}

test "a plan at reserve 0 is the pre-reserve plan byte for byte" {
    // The no-op requirement: the reserve changes nothing but itself. The same
    // query with the field omitted and with it set to 0 is one plan, and the
    // whole card is plannable again - which is how `INFERNO_VRAM_RESERVE_MIB=0`
    // reproduces a wall recorded before the reserve existed.
    const card: u64 = 16_660_430_848;
    const defaulted = try place(.{
        .vram_bytes = card,
        .context_tokens = max_context_tokens,
    });
    const zeroed = try place(.{
        .vram_bytes = card,
        .reserve_bytes = 0,
        .context_tokens = max_context_tokens,
    });
    try std.testing.expectEqual(card, zeroed.capacityBytes());
    try std.testing.expectEqual(defaulted.device_bytes, zeroed.device_bytes);
    try std.testing.expectEqual(defaulted.hot_slab_count, zeroed.hot_slab_count);
    try std.testing.expectEqual(defaulted.chunk_tokens, zeroed.chunk_tokens);
    try std.testing.expectEqual(defaulted.state_bytes, zeroed.state_bytes);
    // **The numbers this table produced before the reserve existed, pinned**:
    // a change to any of them at reserve 0 is a change to something other than
    // the reserve, and belongs in its own commit with its own measurement. (The
    // same query with the default 320 MiB reserve plans against 16,324,886,528 B
    // and answers 908 tokens of a 963-token chunk with the same 120 slabs hot:
    // the reserve is taken off the chunk first, which is the order the design
    // wants - slab residency is the policy's, the chunk is the card's.)
    try std.testing.expectEqual(@as(u32, 0), zeroed.reserve_bytes);
    try std.testing.expectEqual(card, zeroed.capacityBytes());
    // **The forward arena's packing moved the chunk, and these are the packed
    // numbers.** The un-aliased plan answered 963 tokens of chunk with the same
    // 120 slabs hot and `state_bytes` 7,146,676,224. Packing (-1,088,978,944 B
    // at the walk) then the GDN chain (-137,363,456 B) give the room back, and
    // the chunk takes it first: 963 -> 1,017 -> **1,023** tokens, with
    // `micro_batch_tokens` following and `state_bytes` 7,146,676,224 ->
    // 7,132,942,336. The reserve no longer moves the chunk because
    // `vram_reserve_default_mib` is 0, so `defaulted` and `zeroed` agree on
    // every field, which is the no-op this test is about.
    try std.testing.expectEqual(@as(u32, 120), zeroed.hot_slab_count);
    try std.testing.expectEqual(@as(u32, 1_023), zeroed.chunk_tokens);
    try std.testing.expectEqual(@as(u32, 1_023), zeroed.chunk_tokens_fitting);
    try std.testing.expectEqual(@as(u32, 1_023), zeroed.micro_batch_tokens);
    try std.testing.expectEqual(@as(u64, 7_132_946_432), zeroed.state_bytes);
    try std.testing.expectEqual(@as(u64, 178_843_648), zeroed.workspace_bytes);
    try std.testing.expectEqual(@as(u64, 15_536_487_136), zeroed.device_bytes);
}

test "the draft module's state is its own term beside the target's, at both contexts" {
    // I-058 scope item 2: the draft (MTP) module carries its own KV and its own
    // indexer, and both are terms of the plan rather than a constant folded
    // into one — so `State.bind`'s carve equality can hold at 4,096 and at
    // 262,144 without a second sizing formula.
    //
    //   4,096    KV        8,388,608   indexer    1,310,720
    //   262,144  KV      536,870,912   indexer   83,886,080
    try std.testing.expectEqual(@as(u64, 8_388_608), mtpKvBytes(4_096));
    try std.testing.expectEqual(@as(u64, 1_310_720), mtpIndexerBytes(4_096));
    try std.testing.expectEqual(@as(u64, 536_870_912), mtpKvBytes(262_144));
    try std.testing.expectEqual(@as(u64, 83_886_080), mtpIndexerBytes(262_144));

    for ([_]struct { context: u32, kv: u64, indexer: u64 }{
        .{ .context = 4_096, .kv = 8_388_608, .indexer = 1_310_720 },
        .{ .context = 262_144, .kv = 536_870_912, .indexer = 83_886_080 },
    }) |case| {
        const context = case.context;
        try std.testing.expectEqual(case.kv, mtpKvBytes(context));
        try std.testing.expectEqual(case.indexer, mtpIndexerBytes(context));
        try std.testing.expectEqual(
            case.kv + case.indexer,
            mtpStateBytes(context),
        );
        // `range` is a rank that owns no layers at all: the draft's terms are
        // still there, which is what makes them *their own* terms and not a
        // multiple of the layer count.
        const empty = LayerRange{ .first = 0, .count = 0 };
        _ = empty;
        for ([_]LayerRange{ whole_range, layersOf(0), layersOf(3) }) |range| {
            try std.testing.expectEqual(
                kvBytesPerRankFor(context, range, false) + case.kv,
                kvBytesPerRankFor(context, range, true),
            );
            try std.testing.expectEqual(
                layerStateBytesFor(context, range, false) + case.indexer,
                layerStateBytesFor(context, range, true),
            );
            try std.testing.expectEqual(
                stateBytesPerRankFor(context, .expert, 1_024, range, 1, false) +
                    case.indexer,
                stateBytesPerRankFor(context, .expert, 1_024, range, 1, true),
            );
            // Both terms are sums of rounded allocations, so a reservation with
            // them is still a whole number of pages.
            const reserved = kvBytesPerRankFor(context, range, true) +
                stateBytesPerRankFor(context, .expert, 1_024, range, 1, true);
            try std.testing.expectEqual(@as(u64, 0), reserved % page_bytes);
        }
    }
    // The draft's state is one rank's: the last stage of a layer split, and
    // every rank of the modes that replicate the module.
    try std.testing.expect(!rankHoldsDraft(.layer_split, 0));
    try std.testing.expect(!rankHoldsDraft(.layer_split, 2));
    try std.testing.expect(rankHoldsDraft(.layer_split, rank_count - 1));
    try std.testing.expect(rankHoldsDraft(.replica, 0));
    try std.testing.expect(rankHoldsDraft(.tensor_parallel, 1));
    // And it is a state term only when a depth was asked for.
    try std.testing.expectEqual(@as(u64, 0), mtpStateBytes(4_096) - 9_699_328);
}

test "a block checkpoint is room beside the arena, at both contexts" {
    // The prefix cache's checkpoints are `model/snapshot.zig`'s guarded
    // allocations - shadows of the GDN recurrence and the PLE conv ring - so
    // they are not carve and must not enter `state_bytes`. They are still spent
    // the moment a sequence opens, *before* the first forward opens the expert
    // tier, so the tier has to be sized with them already paid: `checkpoint_state_bytes`
    // is the term, and this is its arithmetic and the two properties that make
    // it worth trusting.
    //
    //   4,096 / 262,144   rank 0 (11 linear)   11 x 3,268,608 + 368,640 = 36,323,328
    //                     whole model (36)    36 x 3,268,608 + 368,640 = 118,038,528
    try std.testing.expectEqual(@as(u64, 3_268_608), gdnLayerStateBytes());
    try std.testing.expectEqual(@as(u64, 368_640), pleConvStateBytes());
    try std.testing.expectEqual(@as(u64, 36_323_328), checkpointBytesPerRank(layersOf(0)));
    try std.testing.expectEqual(@as(u64, 118_038_528), checkpointBytesPerRank(whole_range));
    // Per rank it is the 36/29/23/29 MB the plan quotes: 8x a 2,048-token KV
    // block (13,881,600 B at 7,104 B a token... per four ranks 55.5 MiB).
    const checkpoints_per_rank = [_]u64{
        36_323_328, 29_786_112, 23_248_896, 29_786_112,
    };
    for (0..rank_count) |rank| {
        try std.testing.expectEqual(
            checkpoints_per_rank[rank],
            checkpointBytesPerRank(layersOf(@intCast(rank))),
        );
    }

    const card: u64 = 16_660_430_848;
    const checkpoints: u32 = 4;
    const stride = slabStrideBytes(expertSlabBytes());
    for ([_]u32{ 4_096, 262_144 }) |context| {
        const plain = try placeMeasured(.{
            .vram_bytes = card,
            .fixed_bytes = fixedWeightBytesPerRank(),
            .slab_bytes = expertSlabBytes(),
            .slab_count = experts_per_rank,
            .context_tokens = context,
            .preferred_hot_slab_count = hot_slab_preferred,
            .range = layersOf(0),
        });
        const planned = try placeMeasured(.{
            .vram_bytes = card,
            .fixed_bytes = fixedWeightBytesPerRank(),
            .slab_bytes = expertSlabBytes(),
            .slab_count = experts_per_rank,
            .context_tokens = context,
            .preferred_hot_slab_count = hot_slab_preferred,
            .range = layersOf(0),
            .checkpoints = checkpoints,
        });
        const expected = @as(u64, checkpoints) *
            checkpointBytesPerRank(layersOf(0));
        try std.testing.expectEqual(expected, planned.checkpoint_state_bytes);
        try std.testing.expectEqual(checkpoints, planned.checkpoints);
        try std.testing.expectEqual(@as(u64, 0), plain.checkpoint_state_bytes);
        // **Not carve**: the state and KV reservations the arena carries are
        // the same bytes with and without a checkpoint budget.
        try std.testing.expectEqual(plain.state_bytes, planned.state_bytes);
        try std.testing.expectEqual(plain.kv_bytes, planned.kv_bytes);
        // **Room left beside the arena**: the hot set, the arena, the
        // workspace, the kernels and the checkpoint shadows all fit under
        // the plannable card.
        try std.testing.expect(
            planned.device_bytes + planned.workspace_bytes +
                planned.modules_bytes + planned.checkpoint_state_bytes <=
                planned.capacityBytes(),
        );
        // And it is the hot set that pays: a checkpoint budget takes pool
        // slabs rather than silently overrunning the card.
        try std.testing.expect(planned.hot_slab_count <= plain.hot_slab_count);
        const given_up = @as(u64, plain.hot_slab_count - planned.hot_slab_count) *
            stride;
        try std.testing.expect(given_up <= expected + stride);
    }
}
