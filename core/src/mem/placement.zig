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

/// Context the KV arena is sized for unless the operator asks for less.
pub const max_context_tokens: u32 = 262_144;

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

    /// The mode a C ABI code names, or null when the code is not one.
    pub fn fromCode(code: u32) ?DenseMode {
        assert(std.meta.fields(DenseMode).len == 3);
        assert(@intFromEnum(DenseMode.replica) == 1);
        assert(@intFromEnum(DenseMode.expert_parallel) == 2);

        return switch (code) {
            0 => .tensor_parallel,
            1 => .replica,
            2 => .expert_parallel,
            else => null,
        };
    }

    /// The mode, spelled how the report prints it.
    pub fn label(self: DenseMode) []const u8 {
        assert(@intFromEnum(self) <= @intFromEnum(DenseMode.expert_parallel));
        assert(@sizeOf(DenseMode) == @sizeOf(u32));

        return switch (self) {
            .tensor_parallel => "tp=4",
            .replica => "replica",
            .expert_parallel => "replica+ep=4",
        };
    }

    /// Whether the dense linears are whole on every rank. The two replica
    /// shapes differ only in how the routed experts are computed and
    /// exchanged, so every dense decision asks this and never the label.
    pub fn denseReplicated(self: DenseMode) bool {
        assert(@intFromEnum(self) <= @intFromEnum(DenseMode.expert_parallel));

        return switch (self) {
            .tensor_parallel => false,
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
            .replica, .expert_parallel => component.bytes_checkpoint,
        },
        .expert_parallel,
        .replicated,
        .host_resident,
        => component.bytes_per_rank,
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
    /// loaded forward addresses a selected expert by slot. `tensor_parallel`
    /// and `expert_parallel` compute the routed experts on their owner only
    /// and exchange the products by expert id. An expert-parallel gather over
    /// a `.slot` state is refused by name (`error.ClusterHalfWired`), never
    /// served wrong.
    pub fn forMode(mode: DenseMode) CombineLayout {
        assert(@intFromEnum(mode) <= @intFromEnum(DenseMode.expert_parallel));

        return switch (mode) {
            .tensor_parallel, .expert_parallel => .expert,
            .replica => .slot,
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
pub const hot_slab_preferred: u32 = num_experts_per_tok * layer_count;

/// The reservation the 66-token bound already spent: 488,628,224 B at
/// 7.06 MiB/token. It is the reference `fitsBudget` divides, so the open-time
/// print can show how many tokens of the new per-token term those bytes would
/// have carried, beside what the plan's chunk actually costs.
pub const forward_scratch_budget: u64 = 488_628_224;

/// Bytes one token of forward scratch costs after the right-sizing, **without**
/// the combine buffer (which `forwardScratchPerToken` adds from the layout).
///
/// **Measured, not derived**: `model/state.zig`'s carve asserts the total of
/// what it allocated equals `forwardBufferBytes(layout)`, so a buffer added
/// without a term here fails at the first load instead of under-reserving the
/// region. What one token is: every per-token activation (hyper, the GDN and
/// attention activations, the routed gate/up/act scratch, the 2,048-wide router
/// logits), plus one **full-vocabulary f32 logits row**, 248,320 x 4 = 993,280 B,
/// which is 58 % of the term on its own.
///
/// The two shapes that were right-sized: the combine buffer was
/// `num_experts x hidden x 4` = 5,242,880 B/token against `top_k`'s 102,400, and
/// the bf16 head row was a row per token when one row is staging, not a result.
///
/// One later addition, and it is tiny: the routed MoE's pair plan (`moe_route`,
/// two `u32` rows per (token, slot) pair, the gather and the scatter the
/// row-batched GEMV reads) is 2 x 10 x 4 = **80 B/token**.
///
/// **One term left it (I-076 step 3).** The routed MoE's gate/up product and
/// its `silu` activation were 7,680 B/token here; the grouped W4A4 prefill path
/// sizes them by one **batch** of gathered rows instead, so they are
/// `forwardGroupedRowBytes`'s term now and the constant dropped by exactly that
/// 7,680 B. Counting them twice would have reserved 3,440,640 B more than the
/// carve spends, which the carve's equality assert caught at the first load.
pub const forward_scratch_base_per_token: u64 = 1_460_200;

/// Bytes one token of forward scratch costs at `layout`'s combine shape.
pub fn forwardScratchPerToken(layout: CombineLayout) u64 {
    assert(forward_scratch_base_per_token > 0);
    assert(expert_hidden > 0);

    const rows = layout.rows(experts_total, num_experts_per_tok);
    return forward_scratch_base_per_token +
        @as(u64, rows) * expert_hidden * @sizeOf(f32);
}

/// Bytes `rows` gathered rows' FP4 activation fragments occupy for a
/// `width`-wide contraction: `pack_nvfp4.activationFragmentWords`, the layout
/// `moe_quantize_gathered` writes and `moe_grouped_gemm_inplace` reads.
pub fn groupedFragmentBytes(rows: u32, width: u32) u64 {
    assert(rows > 0 and rows % moe.mma_rows == 0);
    assert(width > 0);

    const padded = std.mem.alignForward(u32, width, moe.nvfp4_k);
    return pack_nvfp4.activationFragmentWords(rows, padded) * @sizeOf(u32);
}

/// Bytes the same rows' FP4 block scales occupy.
pub fn groupedScaleBytes(rows: u32, width: u32) u64 {
    assert(rows > 0 and rows % moe.mma_rows == 0);
    assert(width > 0);

    const padded = std.mem.alignForward(u32, width, moe.nvfp4_k);
    return pack_nvfp4.activationScaleWords(rows, padded) * @sizeOf(u32);
}

/// Bytes one gathered row of the grouped MMA's scratch costs.
///
/// The engine's W4A4 prefill path keeps four f32 products and two quantised
/// operands per gathered row: the `[row][gate | up]` product, its `silu`
/// activation, the down projection in gathered order, and the two stages'
/// activation fragments and scales. Per row the fragments are `width / 2`
/// bytes and the scales `width / 8`, which is what the 16-row tile's
/// `activationFragmentWords`/`activationScaleWords` divide out to.
pub fn forwardGroupedRowBytes() u64 {
    assert(expert_hidden % moe.mma_rows == 0);
    assert(expert_intermediate % moe.mma_rows == 0);

    const products = @as(u64, 2 * expert_intermediate + expert_intermediate +
        expert_hidden) * @sizeOf(f32);
    return products + operandBytes(expert_hidden) + operandBytes(expert_intermediate);
}

/// Bytes one gathered row's fragment and scale words occupy for `width`.
fn operandBytes(width: u32) u64 {
    assert(width > 0);
    assert(width % moe.mma_rows == 0);

    const rows = moe.mma_rows;
    const bytes = groupedFragmentBytes(rows, width) + groupedScaleBytes(rows, width);
    assert(bytes % rows == 0);
    return bytes / rows;
}

/// Gathered rows one batch of the grouped MMA covers at `tokens`: the routed
/// expert path's own bound (`moe.batchRowsUpper`), because the slab tier holds
/// `top_k` experts at a time and the batch's row space is reused.
pub fn forwardGroupedRows(tokens: u32) u32 {
    assert(tokens > 0);

    return moe.batchRowsUpper(tokens, num_experts_per_tok, num_experts_per_tok);
}

/// Gathered rows one layer's grouped schedule spans at `tokens`: every batch's
/// padded rows, one after another, in the order the batches run.
pub fn forwardGroupedScheduleRows(tokens: u32) u32 {
    assert(tokens > 0);

    return moe.rowsUpper(tokens, num_experts_per_tok, experts_total);
}

/// Row tiles one layer's grouped schedule holds.
pub fn forwardGroupedScheduleTiles(tokens: u32) u32 {
    const rows = forwardGroupedScheduleRows(tokens);
    assert(rows % moe.mma_rows == 0);

    return rows / moe.mma_rows;
}

/// Bytes the grouped MMA's per-batch scratch occupies at `tokens`.
pub fn forwardGroupedBytes(tokens: u32) u64 {
    assert(forwardGroupedRows(tokens) > 0);

    return @as(u64, forwardGroupedRows(tokens)) * forwardGroupedRowBytes();
}

/// Bytes one layer's grouped schedule occupies: the gather and the combine
/// destination per gathered row, and three words per row tile.
pub fn forwardGroupedScheduleBytes(tokens: u32) u64 {
    assert(forwardGroupedScheduleRows(tokens) > 0);
    assert(forwardGroupedScheduleTiles(tokens) > 0);

    return (@as(u64, forwardGroupedScheduleRows(tokens)) * 2 +
        @as(u64, forwardGroupedScheduleTiles(tokens)) * 3) * @sizeOf(u32);
}

/// Bytes one batch's weight tables occupy: six `u64` bases (the weight and the
/// scale of gate, up and down) and three `f32` per-tensor scales, one per
/// expert the batch holds.
///
/// The tables are keyed by the expert's **slot in this batch**, because the
/// slab tier's device slot for an expert moves with every eviction, so a group
/// is `capacity` entries wide and there is one group per batch.
pub fn forwardGroupedTableStride(capacity: u32) u64 {
    assert(capacity > 0);
    assert(capacity <= num_experts_per_tok);

    const bases = @as(u64, capacity) * 6 * @sizeOf(u64);
    const scales = @as(u64, capacity) * 3 * @sizeOf(f32);
    return std.mem.alignForward(u64, bases + scales, @sizeOf(u64));
}

/// Bytes the per-batch weight tables occupy, over **every** batch width the
/// pool can present: a narrower pool makes the batches more numerous as well as
/// shallower, so the bound is the maximum of the two effects rather than the
/// value at `num_experts_per_tok`.
pub fn forwardGroupedTableBytes() u64 {
    assert(experts_total > 0);
    assert(num_experts_per_tok > 0);

    var bytes: u64 = 0;
    var capacity: u32 = 1;
    while (capacity <= num_experts_per_tok) : (capacity += 1) {
        const batches = (experts_total + capacity - 1) / capacity;
        bytes = @max(bytes, @as(u64, batches) * forwardGroupedTableStride(capacity));
    }
    assert(bytes > 0);
    return bytes;
}

/// Bytes the grouped decode GEMV's group table occupies: one `F32Group` record
/// per expert for each of gate, up and down. The record size is `kernels/
/// gemv.zig`'s `f32_group_bytes`, which is asserted equal to the CUDA struct's
/// `sizeof` on both sides of the ABI, so the plan cannot drift from the kernel.
pub fn forwardGemvGroupBytes() u64 {
    assert(num_experts_per_tok > 0);
    assert(gemv.f32_group_bytes > 0);

    return @as(u64, 3) * num_experts_per_tok * gemv.f32_group_bytes;
}

/// Bytes of forward scratch that do not scale with the token bound: one bf16
/// head row (staging, not a result), the argmax cells, the selected-slot query
/// gathers, the two hit tables, the routed MoE's weight tables, the n-gram id
/// stream and the mRoPE position grid.
///
/// **The gathers are sized for a union (I-083), and for the worst one (I-084).**
/// `gathered_key`, `gathered_value` and `gather_index` hold
/// `attention.unionSlotsOf` rows instead of one row's `slots`, because past 2,051
/// visible tokens a prefill batch shares the union of its rows' selections, and
/// `selection_mask` is the per-row bitmap over that union — a buffer that did not
/// exist before. That count is now a **constant**, `16 x slots`:
///
/// | buffer | was (I-082) | is | raw growth |
/// |---|---|---:|---:|
/// | `gathered_key` | 2,051 x 512 x 2 = 2,100,224 | 32,816 x 512 x 2 = 33,603,584 | 31,503,360 |
/// | `gathered_value` | same | same | 31,503,360 |
/// | `gather_index` | 2,051 x 4 = 8,204 | 32,816 x 4 = 131,264 | 123,060 |
/// | `selection_mask` | - | 16 x ceil(32,816/32) x 4 = 65,664 | 65,664 |
/// | | | | **63,195,444** |
///
/// The page rounding on those four moves from 4,084 B to 7,872 B (index 135,168,
/// mask 69,632), so the gathers' exact rise from the I-082 constant is
/// 63,199,232 B: 4,743,168 -> 67,138,400 before one correction.
///
/// **That correction is `rope_positions`.** The old constant carried the
/// position grid's 16,384 B at the 4,096-token context it was measured at —
/// that is what the probe shows: adding the grid as its own term overshoots the
/// 4,096 carve by exactly 16,384 B. The grid scales with the **arena**, so it is
/// now itemised there (`ropePositionsBytesPerRank`, inside `stateBytesPerRank`)
/// and comes out here, which is what makes both contexts reproduce exactly.
/// So: 67,138,400 - 16,384 = **67,922,228**.
///
/// **Why the arena is not the bound (I-083's defect, I-084's fix).** A union holds
/// at most `prefill_mma_rows` rows' lists, and the indexer caps each list at
/// `slots` = `budget + ratio - 1` = 2,051 entries — the saturation I-081 measured
/// at `visible > 2051` — so no batch can need more than `16 x 2,051 = 32,816`
/// rows at **any** context. Sizing them by `min(16 x slots, arena_length)` instead
/// grew the three gathers with the context while this constant stood still: at
/// 262,144 a real-config carve spent 60,030,976 B more than the formula
/// (58,998,784 B of union gather at 32,816 rows plus 1,032,192 B of
/// `rope_positions`, which is context-scaled and now has its own term), i.e. 22
/// fewer expert slabs than the 256 K rows promise, and `State.bind`'s carve
/// equality refused the region at the user's own target context. Measured after
/// the cap and the grid's term, the carve reproduces this term byte for byte at
/// **both** 4,096 and 262,144.
pub const forward_scratch_fixed: u64 = 67_922_228;

/// The indexer's streaming score band, per token: `score_group_blocks` f32
/// values, `kernels/attention.zig`'s `indexerScoreBytes`.
pub const forward_scores_per_token: u64 = 131_072;

/// Tokens at which the score band caps: it holds `min(tokens, 256)` rows.
pub const forward_scores_tokens_max: u32 = 256;

/// Bytes the indexer's streaming score band occupies at `tokens`.
pub fn forwardScoresBytes(tokens: u32) u64 {
    assert(tokens > 0);
    assert(forward_scores_per_token > 0);

    const rows = @min(tokens, forward_scores_tokens_max);
    assert(rows > 0);
    return @as(u64, rows) * forward_scores_per_token;
}

/// Bytes `push`'s per-buffer 4096 rounding adds at `layout`'s chunk.
///
/// Each of the forward's buffers is rounded up to a whole page, so the region is
/// the sum of the rounded sizes rather than the rounded sum. It is the one term
/// a formula cannot produce, so it is **measured** — once per layout, at the
/// chunk that layout runs — and the carve's equality assert is what keeps it
/// honest.
pub fn forwardScratchAlignment(layout: CombineLayout) u64 {
    assert(forward_scratch_fixed > 0);

    return switch (layout) {
        // Measured on the loaded single-rank forward at 448 tokens: the carve
        // spent 741,761,024 B against the formula's 741,747,200 B. The routed
        // MoE's pair-plan buffer (`moe_route`, 35,840 B at this chunk) added its
        // own 4,096-rounding - the load was 1,024 B short at the old term, and
        // 36,864 B of real growth against the raw 35,840 B is exactly that.
        //
        // Re-measured at I-076 step 3, whose seven grouped buffers re-round:
        // the carve spent 830,939,136 B against the formula's 830,914,848 B,
        // so 24,288 B (+9,440).
        //
        // I-083's union buffers move this term by -6,132: at a 4,096-token arena
        // the gathers were 4,194,304 B each (exactly 1,024 pages, up from
        // 2,101,248 B at 513 pages), `gather_index` 16,384 B (4 pages, up from
        // 12,288) and `selection_mask` 8,192 B, which is already two pages. So
        // the buffer set rounds *better* than the 2,051-row one it replaced:
        // 4,198,400 B of rounded growth against 4,204,532 B of raw growth
        // (`forward_scratch_fixed`).
        //
        // I-084 caps the union count at `16 x slots`, so it no longer follows the
        // arena: the gathers are 33,603,584 B each (8,204 pages exactly),
        // `gather_index` 131,264 B (33 pages, 135,168) and `selection_mask`
        // 65,664 B (17 pages, 69,632). The per-buffer rounding rises 3,788 B, so
        // 18,156 -> 26,028. The carve's equality assert is what a wrong value
        // fails on, and it reproduces the carve exactly at 4,096 **and** at
        // 262,144.
        //
        // +2,896 at I-096: the grouped decode GEMV's group table is 1,200 B of
        // raw `F32Group` records, which `push` rounds to one page.
        .slot => 28_924,
        // Measured against the exact buffer table at 70 tokens, the bound this
        // layout's own bytes fit; `moe_route` is 80 B/token here too, which
        // rounds 5,600 B to 8,192 (+2,592).
        //
        // -6,132 for I-083's union buffers, the same term the `.slot` layout
        // takes: they are the same buffers either way, and +3,788 for I-084's
        // capped 32,816-row ones.
        //
        // **+7,100 at I-097, and it is the term that made `.expert` unwritable.**
        // The 50,348 above was measured at **70 tokens**, which is the chunk this
        // layout carried before I-084 capped the union gather at `16 x slots` and
        // I-096 added the grouped decode GEMV's group table; its own chunk is now
        // `fitsBudget`'s **59**, and the per-token buffers round differently at a
        // different token count (`moe_expert_out` alone is 512 rows x 59 tokens
        // against 512 x 70, and every per-token buffer rounds on its own).
        // Measured against the exact buffer table at 59 tokens, the terms above
        // sum to 486,227,864 B and the carve spends **486,285,312 B**, so the
        // reservation was 7,100 B short at *every* context and, at 1,092 B past a
        // whole page, was not an allocation `DeviceBuffer.allocate` would even
        // accept. That is the `StateArenaFull` I-085 recorded for this plan.
        .expert => 57_448,
    };
}

/// Tokens one forward covers at `layout`, and the reason the two layouts differ.
///
/// **The single-rank deployment's chunk is the plan's input; the bytes are its
/// output.** 448 tokens x 10 router picks over ~350 distinct experts per layer
/// is 12.8 tokens per expert, inside the 8-16 band the grouped NVFP4 tiles want,
/// against 1.9 at the old 66-token bound. It was 66 while one token cost 7.06
/// MiB — 5.00 MiB of that a `[512 experts][token][hidden]` combine buffer of
/// which the loaded forward writes ten rows; I-051 right-sized it and the bf16
/// head staging row, so one token is now 1.50 MiB.
///
/// **The expert-parallel deployment's chunk is still derived from the budget**,
/// because it keeps the `[num_experts]` combine shape: 5.1 MiB more per token
/// buys it 59 tokens of the same 488.6 MB, not 448. That is the cost of the
/// expert-id addressing its gather needs, and it is why this is a decision per
/// layout rather than one number.
pub fn prefillChunkTokens(layout: CombineLayout) u32 {
    assert(prefill_slot_chunk_tokens > 0);
    assert(forwardScratchPerToken(layout) > 0);

    const bound: u32 = switch (layout) {
        .slot => prefill_slot_chunk_tokens,
        .expert => fitsBudget(layout),
    };
    assert(bound > 0);
    assert(bound <= max_context_tokens);
    return bound;
}

/// The single-rank chunk the plan asks for; see `prefillChunkTokens`.
pub const prefill_slot_chunk_tokens: u32 = 448;

/// How many tokens `forward_scratch_budget` carries at `layout`. The other
/// direction of the same arithmetic, so the open-time print can show both.
pub fn fitsBudget(layout: CombineLayout) u32 {
    assert(forward_scratch_budget > forward_scratch_fixed);
    assert(forwardScratchPerToken(layout) > 0);

    var tokens: u32 = 1;
    while (tokens < max_context_tokens and
        forwardBufferBytesAt(layout, tokens + 1) <= forward_scratch_budget)
    {
        tokens += 1;
    }
    assert(tokens >= 1);
    assert(forwardBufferBytesAt(layout, tokens) <= forward_scratch_budget);
    return tokens;
}

/// Bytes one rank's forward activation buffers occupy at `tokens`.
///
/// The terms `model/state.zig`'s carve spends: every per-token activation, the
/// indexer's score band at its own cap, the token-independent buffers, and the
/// per-buffer page rounding. It does not depend on the context; the mRoPE tables
/// beside it do.
pub fn forwardBufferBytesAt(layout: CombineLayout, tokens: u32) u64 {
    assert(tokens > 0);
    assert(layout.rows(experts_total, num_experts_per_tok) > 0);

    return forwardScratchPerToken(layout) * @as(u64, tokens) +
        forward_scratch_fixed + forwardScoresBytes(tokens) +
        forwardScratchAlignment(layout) + forwardGroupedBytes(tokens) +
        forwardGroupedScheduleBytes(tokens) + forwardGroupedTableBytes() +
        forwardGemvGroupBytes();
}

/// Bytes one rank's forward activation buffers occupy at `layout`'s chunk.
pub fn forwardBufferBytes(layout: CombineLayout) u64 {
    return forwardBufferBytesAt(layout, prefillChunkTokens(layout));
}

/// Bytes the PLE block's per-token device buffers occupy.
///
/// `kernels/ple.zig`'s `Block.init` allocates these **outside** the arena, so
/// the forward's workspace is what pays for them rather than the state
/// reservation. They scale with the token bound like every other per-token
/// activation — one gathered n-gram row per head, the f32 embedding gather, and
/// seven 10,240-wide hyper-stream buffers — so a bound raised here needs the
/// difference in workspace. At the 66-token bound they were 19.7 MB of the
/// workspace's 88 MB; a chunk that ignored this term died as
/// `openPle: driver_out_of_memory` on the first 286-token load.
pub fn pleBlockPerToken() u64 {
    assert(ple_ngram_heads > 0);
    assert(ple_embed_dim > 0);
    assert(ple_hyper > 0);

    const rows = @as(u64, ple_ngram_heads) * ple_table_row_bytes;
    const embeddings = @as(u64, ple_embed_dim) * @sizeOf(f32);
    const hyper_streams = ple_hyper_streams * @as(u64, ple_hyper) * @sizeOf(f32);
    const gates = @as(u64, ple_hc_count) * @sizeOf(f32);
    return rows + embeddings + hyper_streams + gates;
}

/// The same term at `tokens`, plus the block's one token-independent buffer
/// (the causal conv's history ring).
pub fn pleBlockBytes(tokens: u32) u64 {
    assert(tokens > 0);
    assert(pleBlockPerToken() > 0);

    return @as(u64, tokens) * pleBlockPerToken() +
        @as(u64, ple_hyper) * ple_conv_state_len * @sizeOf(f32);
}

/// N-gram heads per token the PLE gathers a row for.
const ple_ngram_heads: u32 = 8;
/// Hyper-connection streams: one gate value per stream, per token.
const ple_hc_count: u32 = 4;
/// Width of the checkpoint's n-gram table rows: one F8_E4M3 byte per column.
const ple_table_row_bytes: u64 = 160;
/// The PLE embedding's width.
const ple_embed_dim: u32 = 2_560;
/// The hyper-stream width every other PLE buffer is: `hc_count x hidden`.
const ple_hyper: u32 = 10_240;
/// PLE buffers that are one hyper-stream wide: key, value, key_normed,
/// query_normed, gated_value, gated_value_normed and out.
const ple_hyper_streams: u64 = 7;
/// Taps the PLE's depthwise conv keeps of its history:
/// `(ple_conv_kernel_size - 1) * dilation`, the checkpoint shipping 4 and 1.
const ple_conv_state_len: u64 = 3;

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

/// State bytes one rank holds for one sequence, for the layer schedule and the
/// context the plan was made for: the indexer's keys, every GatedDeltaNet
/// layer's recurrent state and conv ring, and the forward activation buffers.
///
/// A function, not the 130 MB literal it was: one rank holding every layer's
/// state needs 163,549,184 B at context 4,096, and a constant that said
/// 32,500,000 B made the 48-layer carve die `StateArenaFull`. KV is the other
/// term (`kvBytesPerRank`), and the two together are exactly what the carve
/// spends.
pub fn stateBytesPerRank(context_tokens: u32, layout: CombineLayout) u64 {
    assert(context_tokens > 0);
    assert(gdn_layers + full_attention_layers == layer_count);

    const indexer = @as(u64, full_attention_layers) *
        attentionLayerIndexerBytes(context_tokens);
    const recurrent = @as(u64, gdn_layers) * gdnLayerStateBytes();
    assert(indexer > 0);
    // The forward buffers and the mRoPE tables are the scope-independent part:
    // `state.zig` asserts its carve spends exactly these terms. The mRoPE part
    // is two terms, because the position grid is arena-scaled and the cos/sin
    // tables are too; the grid was missing until I-084. Every term above is a
    // whole number of pages because each one is a sum of rounded allocations,
    // so the reservation is a page multiple at *every* context and the arena
    // allocation cannot refuse it.
    const terms = indexer + recurrent + ropeBytesPerRank(context_tokens) +
        ropePositionsBytesPerRank(context_tokens) +
        forwardBufferBytes(layout);
    assert(terms > 0);
    return terms;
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
};

/// What one rank ends up holding.
pub const RankPlacement = struct {
    vram_bytes: u64,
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
};

pub const PlacementError = error{
    context_tokens_zero,
    vram_below_resident_set,
    hot_slab_count_too_large,
    hot_slab_count_zero,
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

/// One rank's byte demand measured from the checkpoint itself rather than from
/// the requantised placement table: `weights/shard.zig` reads the real dtypes
/// (BF16 attention, NVFP4 experts) and fills this in, so the same budget rule
/// decides both the planned and the real run.
pub const MeasuredSet = struct {
    /// Free device bytes the driver reports for this rank.
    vram_bytes: u64,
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
    /// Slabs the plan would like hot when `hot_slab_count` is 0: clamped to
    /// what the measured VRAM holds, never refused. This is the policy count
    /// (`hot_slab_preferred`); an exact `hot_slab_count` above capacity is a
    /// refusal, a preference above capacity is a clamp.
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
};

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
    const kv_bytes = kvBytesPerRank(query.context_tokens);
    const state_bytes = stateBytesPerRank(query.context_tokens, query.layout);
    // Workspace and modules are both VRAM the rank must leave free: the hot
    // set is chosen with them already paid, so the arena can carry the whole
    // KV + state reservation beside them.
    const resident_bytes = query.fixed_bytes + kv_bytes + state_bytes +
        query.workspace_bytes + query.modules_bytes;
    if (query.vram_bytes <= resident_bytes) {
        // No expert slab fits at all, so the tier cannot close the gap.
        return PlacementError.vram_below_resident_set;
    } else {
        assert(query.vram_bytes > resident_bytes);
    }

    const stride = slabStrideBytes(query.slab_bytes);
    const capacity = expertSlabCapacity(
        query.vram_bytes - resident_bytes,
        stride,
        query.slab_count,
    );
    const hot = if (query.hot_slab_count > 0)
        try chosenHotSlabs(query.hot_slab_count, capacity)
    else if (query.preferred_hot_slab_count > 0)
        // A preference is a policy, not a promise: a plan too small for one
        // route's worth keeps what fits instead of refusing the load.
        @min(query.preferred_hot_slab_count, capacity)
    else
        try chosenHotSlabs(0, capacity);
    const cold = query.slab_count - hot;
    assert(hot + cold == query.slab_count);

    const weights_bytes = query.fixed_bytes + @as(u64, hot) * stride;
    const device_bytes = weights_bytes + kv_bytes + state_bytes;
    // The hot set shrank until the workspace and the modules fit beside the
    // whole resident set, which is what lets the caller hand out the full
    // reservation and still load its kernels.
    assert(device_bytes + query.workspace_bytes + query.modules_bytes <=
        query.vram_bytes);
    return .{
        .vram_bytes = query.vram_bytes,
        .weights_bytes = weights_bytes,
        .kv_bytes = kv_bytes,
        .state_bytes = state_bytes,
        .modules_bytes = query.modules_bytes,
        .device_bytes = device_bytes,
        .hot_slab_count = hot,
        .cold_slab_count = cold,
        .tier_bytes = @as(u64, cold) * stride,
    };
}

/// Sizes one rank from the planned table: the same rule as `placeMeasured`
/// with the requantised slab and the fixed set the design commits to.
pub fn place(query: RankQuery) PlacementError!RankPlacement {
    assert(query.vram_bytes > 0);
    assert(expert_slabs_per_rank > 0);

    return placeMeasured(.{
        .vram_bytes = query.vram_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .layout = query.layout,
        .context_tokens = query.context_tokens,
        .hot_slab_count = query.hot_slab_count,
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
    result.state_bytes_per_rank =
        stateBytesPerRank(queries[0].context_tokens, queries[0].layout);
    result.device_bytes_total = 0;
    result.tier_bytes_total = 0;
    for (queries, 0..) |query, index| {
        const rank = try place(query);
        result.ranks[index] = rank;
        result.device_bytes_total += rank.device_bytes;
        result.tier_bytes_total += rank.tier_bytes;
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
        if (rank.device_bytes > rank.vram_bytes) {
            return PlacementError.rank_exceeds_vram;
        } else {
            assert(rank.device_bytes <= rank.vram_bytes);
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
    assert(rank.device_bytes <= rank.vram_bytes);

    const shard_first = rank_index * experts_per_rank;
    const shard_last = shard_first + experts_per_rank - 1;
    try writer.print(
        "  rank {d} {s}\n",
        .{ rank_index, name },
    );
    try writer.print(
        "    vram (measured free) {d} B | device {d} B | headroom {d} B\n",
        .{
            rank.vram_bytes,
            rank.device_bytes,
            rank.vram_bytes - rank.device_bytes,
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
    try std.testing.expect(DenseMode.fromCode(3) == null);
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
    try std.testing.expectEqual(
        CombineLayout.expert,
        CombineLayout.forMode(.tensor_parallel),
    );
    try std.testing.expectEqual(
        CombineLayout.slot,
        CombineLayout.forMode(.replica),
    );
    // The combine buffer is the whole measured penalty: `[512]` rows against
    // `[10]` is what takes the forward chunk from 448 tokens to 59.
    try std.testing.expectEqual(
        @as(u32, 448),
        prefillChunkTokens(.slot),
    );
    try std.testing.expectEqual(
        @as(u32, 59),
        prefillChunkTokens(.expert),
    );
    try std.testing.expectEqual(
        forwardScratchPerToken(.slot) +
            502 * expert_hidden * @sizeOf(f32),
        forwardScratchPerToken(.expert),
    );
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

test "the measured plan puts 8.79 GB of experts in host RAM per rank" {
    // 16 660 430 848 B is this machine's card total, not its free VRAM: with
    // the display attached the driver reports 16 368 730 112 B free on rank 0.
    // So this plan is the fully-free **upper bound** on the hot set (4 499
    // slabs / 4.30 GB in host RAM); the measured plan is 4 388 hot / 4.589 GB.
    const card_bytes: u64 = 16_660_430_848;
    const rank = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = max_context_tokens,
    });

    // Weights per rank 17.69 GB + 6 GiB KV + 1.63 GiB of state does not fit in
    // 16.66 GB, so the tier holds the difference as whole expert slabs, and the
    // device keeps 2,611. Recomputed at stage Q, when the state term became a
    // function of the layer schedule and the KV term its real dtype, again
    // at I-031 M2, when the forward bound rose from 5 to 66 tokens for
    // natural-text quality (+447,606,784 B of state, 171 fewer hot slabs), and
    // at I-076 step 3, whose grouped-MMA scratch left the per-token term and
    // costs +2,478,004 B of state at this context (+36.2 MB at 448 tokens):
    // 1,742,237,696 -> 1,744,715,700, one fewer hot slab (2,612 -> 2,611).
    //
    // I-083 moved it the other way, and *not* by the 4,198,400 B the gathers
    // grew. This plan's layout is the expert-parallel one, whose chunk is
    // `fitsBudget`: 70 -> 67 tokens of the same forward budget, so 3 x 6,703,080
    // B of per-token scratch left the term while 4,198,400 B of gather entered
    // it, and the state at 256 K fell 2,635,892 B (1,744,715,700 ->
    // I-083 added the union gather and sized it by the arena; I-084 capped it at
    // `16 x slots` (a constant) and itemised `rope_positions`, so the term is
    // context-free again. This plan's layout is the expert-parallel one, whose
    // chunk is `fitsBudget`: 67 -> 59 tokens of the same forward budget, so
    // 8 x 6,703,080 B of per-token scratch left the term while 63,199,232 B of
    // capped gather entered it, and the state at 256 K rose 3,763,460 B
    // (1,742,079,808 -> 1,745,843,268). That is more than one planned slab stride
    // (2,613,248), so one slab leaves the device: 2,612 -> 2,611 hot, 3,532 ->
    // 3,533 cold, and the tier gains that slab (9,229,991,936 -> 9,232,605,184).
    try std.testing.expectEqual(
        @as(u64, 17_690_786_528),
        weightsBytesPerRank(),
    );
    try std.testing.expectEqual(@as(u64, 8_470_690_528), rank.weights_bytes);
    // Every slab is in exactly one tier: the device keeps `hot` of them and the
    // host holds the rest, page-rounded, so nothing is lost in the move.
    try std.testing.expectEqual(
        fixedWeightBytesPerRank() + expert_slabs_per_rank *
            expertSlabStrideBytes(),
        rank.weights_bytes + rank.tier_bytes,
    );
    try std.testing.expectEqual(@as(u64, 6_442_450_944), rank.kv_bytes);
    // +8,192 B at the routed MoE's pair-plan buffer's page rounding (I-053
    // lane AF batching): the state term carries it at every context.
    // +3,763,460 B net at I-084, which is the capped union gather's +63,199,232 B
    // *less* the eight 6,703,080 B per-token chunks the expert-parallel bound gave
    // up to pay for it (67 -> 59 tokens; see the derivation above).
    // +4,096 B at I-096: the grouped decode GEMV's 1,200-byte group table plus
    // its page rounding, which soaks a further 2,896 B of alignment term.
    // +7,100 B at I-097: `forwardScratchAlignment(.expert)`, measured at this
    // layout's own 59-token chunk instead of the 70-token one I-083 left behind.
    // Too small a slab stride to move the hot count (2,613,248 B).
    try std.testing.expectEqual(@as(u64, 1_745_854_464), rank.state_bytes);
    try std.testing.expect(rank.device_bytes <= card_bytes);
    try std.testing.expectEqual(
        @as(u32, 2_611),
        rank.hot_slab_count,
    );
    try std.testing.expectEqual(@as(u32, 3_533), rank.cold_slab_count);
    // 3 533 slabs x 2 613 248 B = 9.2326 GB: the host tier at 256 K.
    try std.testing.expectEqual(@as(u64, 9_232_605_184), rank.tier_bytes);
    const tier_gigabytes = @as(f64, @floatFromInt(rank.tier_bytes)) / 1e9;
    try std.testing.expectApproxEqAbs(@as(f64, 9.23), tier_gigabytes, 0.01);
    // The device total is under the measured card by construction.
    try std.testing.expectEqual(
        rank.weights_bytes + rank.kv_bytes + rank.state_bytes,
        rank.device_bytes,
    );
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
    try std.testing.expect(short.cold_slab_count < long.cold_slab_count);
    try std.testing.expect(short.tier_bytes < long.tier_bytes);
    try std.testing.expect(short.device_bytes <= card_bytes);
    try std.testing.expect(long.device_bytes <= card_bytes);
    // At 8 K the KV arena costs 192 MiB per rank (bf16), so the tier shrinks to
    // the weight overflow alone.
    try std.testing.expectEqual(
        @as(u64, 201_326_592),
        short.kv_bytes,
    );
}

test "a rank another tenant loaded gets a smaller hot set" {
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
        loaded_rank.hot_slab_count < free_rank.hot_slab_count,
    );
    try std.testing.expect(loaded_rank.tier_bytes > free_rank.tier_bytes);
    try std.testing.expect(loaded_rank.device_bytes <= loaded);
}

test "a rank with no room for one slab is refused, not degraded" {
    const card_bytes: u64 = 16_660_430_848;
    const fixed = fixedWeightBytesPerRank() +
        kvBytesPerRank(max_context_tokens) +
        stateBytesPerRank(max_context_tokens, .expert);
    try std.testing.expectError(
        PlacementError.vram_below_resident_set,
        place(.{ .vram_bytes = fixed, .context_tokens = max_context_tokens }),
    );
    try std.testing.expectError(
        PlacementError.vram_below_resident_set,
        place(.{
            .vram_bytes = fixed / 2,
            .context_tokens = max_context_tokens,
        }),
    );
    // Just enough for the resident set but not for a whole 2.5 MiB slab.
    try std.testing.expectError(
        PlacementError.hot_slab_count_zero,
        place(.{
            .vram_bytes = fixed + 1024,
            .context_tokens = max_context_tokens,
        }),
    );
    try std.testing.expect(card_bytes > fixed);
}

test "asking for more hot slabs than the measured VRAM allows is refused" {
    const card_bytes: u64 = 16_660_430_848;
    try std.testing.expectError(
        PlacementError.hot_slab_count_too_large,
        place(.{
            .vram_bytes = card_bytes,
            .context_tokens = max_context_tokens,
            .hot_slab_count = 6_000,
        }),
    );
    // The operator may shrink the hot set below what fits.
    const smaller = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = max_context_tokens,
        .hot_slab_count = 2_000,
    });
    try std.testing.expectEqual(@as(u32, 2_000), smaller.hot_slab_count);
    try std.testing.expectEqual(@as(u32, 4_144), smaller.cold_slab_count);
    try std.testing.expect(smaller.device_bytes <= card_bytes);
}

test "the policy's hot preference is clamped to what fits, never refused" {
    // The plan's default split asks for one token's route hot. Where that
    // fits, it is what the rank keeps; where it does not, the preference
    // clamps to the capacity (an exact count in the same place is refused by
    // the test above). The two shapes must not be the same branch.
    const slab = expertSlabBytes();
    const stride = slabStrideBytes(slab);
    const context: u32 = 4_096;
    const fixed = fixedWeightBytesPerRank();
    const resident = fixed + kvBytesPerRank(context) +
        stateBytesPerRank(context, .expert);
    // Room for exactly 100 slabs, which is less than one route's worth.
    const tight_vram = resident + 100 * stride + 1;
    const tight = try placeMeasured(.{
        .vram_bytes = tight_vram,
        .fixed_bytes = fixed,
        .slab_bytes = slab,
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .preferred_hot_slab_count = hot_slab_preferred,
    });
    try std.testing.expectEqual(@as(u32, 100), tight.hot_slab_count);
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
    });
    try std.testing.expectEqual(hot_slab_preferred, roomy.hot_slab_count);
    try std.testing.expect(roomy.cold_slab_count > 0);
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
    try std.testing.expect(
        std.mem.indexOf(u8, text, "2611 slabs on device of 6144") != null,
    );
    try std.testing.expect(
        std.mem.indexOf(u8, text, "66641723392 B") != null,
    );
    // The host tier at 256 K, after I-084 moved one slab back to the host:
    // 3,533 x 2,613,248 B (9,232,605,184) across the four ranks' own copies.
    try std.testing.expect(
        std.mem.indexOf(u8, text, "36930420736 B") != null,
    );
    try std.testing.expect(std.mem.indexOf(u8, text, "50331648 B") != null);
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
        });
        try std.testing.expectEqual(planned, measured);
    }
}

test "a placement told about the workspace keeps it free" {
    // The workspace is not part of the placement's resident set: it is VRAM
    // the rank must leave *free*, so it comes out of the hot set's room. A
    // placement that ignored it would promise a state region the arena could
    // not carry beside the forward's buffers (the stage C defect).
    const card_bytes: u64 = 16_660_430_848;
    const context: u32 = 4_096;
    const workspace: u64 = 32 << 20;
    const without = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
    });
    const with = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .workspace_bytes = workspace,
    });
    // The hot set shrinks until the workspace fits beside the whole resident
    // set, and KV and state are not trimmed to pay for it.
    try std.testing.expect(with.hot_slab_count < without.hot_slab_count);
    try std.testing.expectEqual(without.kv_bytes, with.kv_bytes);
    try std.testing.expectEqual(without.state_bytes, with.state_bytes);
    try std.testing.expect(with.device_bytes + workspace <= card_bytes);
    try std.testing.expect(
        with.device_bytes + workspace >
            card_bytes - expertSlabStrideBytes(),
    );
}

test "a measured slab with a larger stride fits fewer slabs, never more" {
    // The real checkpoint's NVFP4 slab is 2 764 824 B against the planned
    // 2 611 212 B, so the same card holds fewer of them: 152 592 B more per
    // slab, 5.8 %, and the tier has to absorb it.
    const card_bytes: u64 = 16_660_430_848;
    const real_slab_bytes: u64 = 2_764_824;
    try std.testing.expect(real_slab_bytes > expertSlabBytes());
    const planned = try place(.{
        .vram_bytes = card_bytes,
        .context_tokens = max_context_tokens,
    });
    const real = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = 6_585_174_042,
        .slab_bytes = real_slab_bytes,
        .slab_count = expert_slabs_per_rank,
        .context_tokens = max_context_tokens,
    });
    try std.testing.expectEqual(
        @as(u64, 2_768_896),
        slabStrideBytes(real_slab_bytes),
    );
    try std.testing.expect(real.hot_slab_count < planned.hot_slab_count);
    try std.testing.expect(real.tier_bytes > planned.tier_bytes);
    try std.testing.expect(real.device_bytes <= card_bytes);
    // 6.59 GB of BF16 fixed weights against the FP8 plan's 4.29 GB.
    try std.testing.expect(
        6_585_174_042 > fixedWeightBytesPerRank() + 2_000_000_000,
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
    });
    const with = try placeMeasured(.{
        .vram_bytes = card_bytes,
        .fixed_bytes = fixedWeightBytesPerRank(),
        .slab_bytes = expertSlabBytes(),
        .slab_count = expert_slabs_per_rank,
        .context_tokens = context,
        .workspace_bytes = workspace,
        .modules_bytes = modules,
    });
    // The modules come out of the hot set's room: 24 MiB is not free.
    try std.testing.expect(with.hot_slab_count < without.hot_slab_count);
    try std.testing.expectEqual(without.kv_bytes, with.kv_bytes);
    try std.testing.expectEqual(without.state_bytes, with.state_bytes);
    try std.testing.expectEqual(modules, with.modules_bytes);
    try std.testing.expectEqual(@as(u64, 0), without.modules_bytes);
    try std.testing.expect(
        with.device_bytes + workspace + modules <= card_bytes,
    );
    // No slab fits beyond what the rule allowed: one more would break the
    // workspace + modules promise.
    try std.testing.expect(
        with.device_bytes + workspace + modules >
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
        const bytes = forwardBufferBytes(layout);
        try std.testing.expect(bytes > 0);
        try std.testing.expectEqual(@as(u64, 0), bytes % page_bytes);
        // And the reservation it is one term of: KV + state at the context the
        // campaign is quoted at.
        const reserved = kvBytesPerRank(max_context_tokens) +
            stateBytesPerRank(max_context_tokens, layout);
        try std.testing.expectEqual(@as(u64, 0), reserved % page_bytes);
    }
}

/// Re-exported so a reader of this file finds the forward's region layout in one
/// hop: the per-token terms this module used to add up are `arena.claims' rows
/// now (I-113).
pub const forward_arena = forward_arena_module;

test "the float arena's bytes are the terms this module used to add (I-113)" {
    const geo = forward_arena_module.testGeometry();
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
        .{ .which = .attn_key_bf16, .per_token = 1_024 },
        .{ .which = .attn_value_bf16, .per_token = 1_024 },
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

test "the phase arena packs the forward region below its own sum (I-113)" {
    const geo = forward_arena_module.testGeometry();
    const tokens: u32 = 448;
    const planned = forward_arena_module.plan(geo, tokens, 10);

    var sum: u64 = 0;
    for (0..forward_arena_module.buffer_count) |index| {
        const which: forward_arena_module.Buffer = @enumFromInt(@as(u8, @intCast(index)));
        sum += std.mem.alignForward(u64, forward_arena_module.bytesOf(geo, which, tokens, 10), 256);
    }
    try std.testing.expect(planned.total < sum);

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
