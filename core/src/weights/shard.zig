//! Shard-aware weight loading: which of the checkpoint's tensors each rank
//! opens, and the byte refusal that stops a run which would not fit.
//!
//! `mem/placement.zig` owns the sharding *decision* and the byte *rule*;
//! `weights/manifest.zig` owns the typed checkpoint, file by file. This file is
//! the one place that applies the decision to the real tensors and then holds
//! the result to the rule, per rank, before a byte is copied.
//!
//! Two things it deliberately does **not** do, and one thing it does that the
//! tiny fixture path could not:
//!
//! * it does not re-decide what is replicated, tensor parallel or expert
//!   parallel — `shardingFor` maps the manifest's roles onto
//!   `placement.Sharding`, one row per role, and each row's comment is the
//!   reason;
//! * it does not load the whole checkpoint on every rank: a rank opens its own
//!   expert shard, its own rows of the projections that are tensor parallel,
//!   and one whole copy of what is replicated;
//! * it refuses a plan whose per-rank device set exceeds that rank's
//!   **measured** free VRAM, through the same `placement.verifyRanks` the
//!   planned table is held to.
//!
//! The numbers come from the checkpoint's own dtypes, not from the requantised
//! plan. Only the routed experts are NVFP4 (U8 pairs, one F8_E4M3 scale per 16
//! values, two f32 scales per matrix); attention, GDN, the hyper-connections,
//! the router, the shared expert, `embed_tokens` and `lm_head` are BF16. The
//! shipped expert slab is therefore 2 764 824 B against the 2 611 212 B
//! `placement.expertSlabBytes()` budgets for at per-32 (I-020) — 5.8 % more,
//! which the host tier has to absorb. `plan` reports both, so the difference is
//! visible rather than assumed.
//!
//! `lm_head` and the GDN `out_proj` are split over **output rows** in the
//! design's TP=4, so each rank's slice is a contiguous run of rows in its file:
//! the shard a rank opens is a byte range, not a repack. In **replica mode**
//! (`placement.DenseMode.replica`) those two rows are emitted whole on every
//! rank instead, so one rank's hidden state is complete; the expert tier is
//! identical in both modes. The shared expert is **replicated whole**: its
//! three projections and its gate are copied to every rank and computed whole
//! there, which is the thing that makes one rank's activation enough and avoids
//! a peer gather. The whole shared expert is 471,859,200 B a rank over 48
//! layers; making the walk load it whole instead of 160-column slices costs
//! 235,929,600 B, which is 85 expert slabs of VRAM. `model/exec.zig` already
//! accepts the redundant compute for the same reason, and the alternative
//! reversal (sliced plus a peer gather) is recorded there.
//!
//! `embed_tokens` and the 51.2 GB n-gram table are **host-resident**: both are
//! gather-only, one row per token, so they stay in the read-only mapping and
//! cost no rank any VRAM. The MTP head and the vision tower are not loaded at
//! all; they are counted and reported as deferred.
//!
//! The rules this file is built to (plan.md §8) hold the same way they do in
//! `kernels/`: the GPU work goes through `hw/api.zig`, never the raw driver, so
//! the CUDA mass stays inside `hw/`.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const dense_fp8 = @import("dense_fp8.zig");
const dense_int8 = @import("dense_int8.zig");
const hyper_hc8 = @import("hyper_hc8.zig");
const manifest = @import("manifest.zig");
const module_reserve = @import("../mem/module_reserve.zig");
const placement = @import("../mem/placement.zig");
const route_profile = @import("../mem/route_profile.zig");
const safetensors = @import("safetensors.zig");
const testing_alloc = @import("../testing_alloc.zig");

const assert = std.debug.assert;

/// Ranks the engine runs on: one per GPU, straight from the placement.
pub const rank_count: u32 = placement.rank_count;

/// Free VRAM the arena must leave for the forward's workspace. `planRank`
/// hands it to the placement, so the hot set shrinks until the workspace fits
/// beside the whole KV + state reservation; it is never taken out of the
/// reservation.
///
/// **It was 52 MiB because 48 MiB did not survive the driver's own allocation
/// granularity, and it is 88 MiB because the 66-token bound outgrew it.**
/// Each term below is measured with `cuMemGetInfo` before and after the
/// allocation that spends it:
///
/// * the fetch pool, capped by `num_experts_per_tok` at 10 slabs, requests
///   27,688,960 B of the shipped stride and costs 29,360,128 B at the
///   driver's 2 MiB granularity (measured: free drops by 14 pages);
/// * mapping the tier's pinned host slab (384 cold experts, 1.06 GB) costs
///   2,097,152 B of device free VRAM;
/// * the routed block's device staging is bf16 `2 * 640 * 2560` gate/up,
///   6,553,600 B -> 8,388,608 B, and `2560 * 640` down, 3,276,800 B ->
///   4,194,304 B: 12,582,912 B;
/// * the loaded model's own small chunks (probe head scratch, widened GDN
///   parameters, the shared gate logit) cost 6,932,192 B with a quarter
///   vocabulary head bound and 8,275,680 B with the whole head (replica
///   mode), because `cuMemAlloc(4096)` already costs a 2 MiB page.
///
/// The replica-mode sum at five tokens was 52,315,872 B, which 52 MiB covered
/// with 2,210,080 B to spare. The old 48 MiB figure fit only because the
/// arena's floor division happened to leave 2.28 MB unclaimed in the
/// tensor-parallel plan; the replica plan's remainder is 0.1 MB and the last
/// staging buffer failed to allocate; a remainder is not a reservation.
///
/// **I-031 M2 measured the 66-token bound and moved it to 88 MiB.** The PLE
/// block's per-token device buffers grow from 1.3 MB at five tokens to 17.6 MB
/// at 66 (+16.3 MB), all of it allocated from this same free VRAM before the
/// pool is sized. The load then measured **1,638,400 B** free at the pool —
/// less than one expert's 9,830,400 B staging. Keeping the staging plus a full
/// ten-slot route (27,688,960 B) needs 35,880,960 B more than that, so the
/// term rounds up to 88 MiB. A recomputation from a measured shortfall, not a
/// loosening.
///
/// Every term is measured or derived from the checkpoint's own shape; none is
/// a slab count.
pub const workspace_bytes: u64 = 88 << 20;

/// Free VRAM the forward needs beside the arena at `chunk` tokens.
///
/// `workspace_bytes` is measured at a 66-token forward and already carries the
/// PLE block's per-token buffers (`ple.Block.init` allocates them outside the
/// arena). A larger chunk grows them by `placement.pleBlockGrowth`, and a
/// workspace that ignored the growth died as `openPle: driver_out_of_memory` on
/// the first 286-token load — the far-end allocation failure this file's own
/// docstring warns about three times. The chunk itself is derived from each
/// rank's measured free VRAM by `placement.placeMeasured`, which pays this term
/// inside its own search.
pub fn workspaceBytes(chunk_tokens: u32) u64 {
    assert(workspace_bytes > 0);
    assert(chunk_tokens > 0);

    return workspace_bytes + placement.pleBlockGrowth(chunk_tokens);
}

/// A slab id that is not an expert slab.
pub const no_slab: u32 = std.math.maxInt(u32);

/// Alignment of one tensor inside a rank's device arena. The checkpoint's own
/// layout is 8-byte aligned; 16 keeps a vectorised kernel's loads aligned
/// without padding the arena measurably.
pub const alignment_bytes: u64 = 16;

/// Bytes one staged read moves from the mapping to the device.
pub const read_chunk_bytes: u64 = 1 << 26;

/// Bytes of one sampled extent read back from the device and compared.
const verify_window_bytes: u64 = 4_096;

/// One extent in this many is read back, plus the last one. The read-back is a
/// sample because the alternative is 65 GB of device-to-host traffic; the
/// sample is pinned to the extents' head and tail, where a slot-arithmetic
/// error would show first.
const verify_stride: usize = 512;

pub const ShardError = error{
    shard_not_divisible,
    slab_layout_mismatch,
    bad_weight_scale,
    tensor_bytes_disagree,
    rank_bytes_disagree,
    extent_out_of_order,
    staging_too_small,
    /// `INFERNO_HOP_DEPTH` is not a slot count this build can size: zero, a
    /// non-number, or above `placement.hop_depth_max`.
    HopDepthOverrideInvalid,
    /// `INFERNO_HOT_POLICY` names a policy this build does not have, or asks
    /// for the demand policy beside `INFERNO_HOT_SLABS` (two owners of one
    /// number), or names no profile at all.
    HotPolicyInvalid,
    /// `INFERNO_HOT_SLABS` is not a number: a malformed value is a refusal and
    /// never a silent default.
    HotSlabOverrideInvalid,
    /// `INFERNO_HOT_SLABS` names an exact hot set **above one token's route**
    /// (`placement.hot_slab_preferred`), which is the ceiling `policyHotSlabs`
    /// already clamps the policy to. A refusal, never a clamp: the count is a
    /// measurement input, so an arm this plan will not run is named rather than
    /// silently turned into a different one. See `hotRequestAboveRoute`.
    HotSlabOverrideAboveRoute,
    /// The profile a demand policy was pointed at is from another deployment:
    /// it routes a layer or an expert this plan does not give this rank. Two
    /// ranks' profiles are not interchangeable, so this is a refusal.
    RouteProfileMismatch,
    /// The profile records fewer routed slabs than the hot set the card wants.
    /// A hot slot pinned for a slab the measurement never saw is a pool slot
    /// the tail cannot use, so the plan refuses rather than guessing.
    RouteProfileTooSparse,
    /// `INFERNO_MTP_K` is not a depth this build has: a malformed or
    /// out-of-range value is a refusal, never a silent default.
    MtpKInvalid,
    /// `INFERNO_CHECKPOINTS` is not a checkpoint count this build has: a
    /// malformed or out-of-range value is a refusal, never a silent default.
    CheckpointsInvalid,
};

/// Where a rank keeps one tensor.
pub const Storage = enum {
    /// Copied into the rank's device arena, in the region that cannot move.
    device_fixed,
    /// Copied into an expert slab: the hot ones on device, the cold ones in the
    /// host tier.
    device_slab,
    /// Left in the read-only mapping: gather-only, never device-resident.
    mapping,
};

/// One tensor of the checkpoint, as one rank has to handle it.
pub const Item = struct {
    ref: manifest.TensorRef,
    role: manifest.Role,
    layer: ?u32 = null,
    /// First row of `ref` this rank opens; every slice is rows, because a
    /// safetensors tensor is row-major and a row range is a byte range.
    first_row: u64 = 0,
    rows: u64 = 0,
    storage: Storage = .device_fixed,
    /// Expert slab this item belongs to; `no_slab` for everything else.
    slab: u32 = no_slab,
};

/// Rows of one tensor a rank opens.
pub const RowSlice = struct {
    first: u64,
    rows: u64,
};

/// A sink for one walk over the checkpoint's tensors.
///
/// Public because the walk is the only place a rank's tensors are enumerated:
/// a consumer that needs views of its own (`model/loaded.zig`) walks again
/// rather than keeping a second table of names and offsets.
pub const Sink = struct {
    user: *anyopaque,
    add: *const fn (user: *anyopaque, item: Item) anyerror!void,

    fn push(self: Sink, item: Item) !void {
        assert(item.ref.byte_len > 0);
        assert(item.rows > 0);
        try self.add(self.user, item);
    }
};

/// Bytes one row of `ref` occupies; a rank-0 tensor is one row.
pub fn rowBytes(ref: manifest.TensorRef) u64 {
    assert(ref.byte_len > 0);
    assert(ref.dims.rank <= safetensors.rank_max);

    const rows: u64 = if (ref.dims.rank == 0) 1 else ref.dims.values[0];
    assert(rows > 0);
    const bytes = @divExact(ref.byte_len, rows);
    assert(bytes > 0);
    return bytes;
}

/// Bytes of `ref` one rank opens.
pub fn itemBytes(item: Item) u64 {
    assert(item.rows > 0);
    assert(item.ref.byte_len > 0);

    return item.rows * rowBytes(item.ref);
}

// --- the policy -------------------------------------------------------------

/// The placement row one manifest role belongs to.
///
/// This is `mem/placement.zig`'s decision read against the checkpoint's own
/// tensor names: no row here decides anything new, it names which decided row a
/// tensor falls under. `placement_table` budgets the *requantised* sizes;
/// `plan` measures the real ones.
pub fn shardingFor(role: manifest.Role) placement.Sharding {
    assert(manifest.all_roles.len == std.meta.fields(manifest.Role).len);

    return switch (role) {
        // Gather-only, one row per token: the table and its index stay in the
        // mapping, and every rank reads the same pages.
        .embed_tokens, .ngram_table, .ngram_index, .ngram_scale => .host_resident,
        // Row split by vocabulary, gathered and reduced on device.
        .lm_head => .tensor_parallel,
        // 128 consecutive experts per rank, in every layer.
        .expert => .expert_parallel,
        // Cheaper to copy than to reduce (attention, the indexer, the two GQA
        // key/value heads) or unsplittable (the router, so every rank routes
        // identically; the hyper-connection mixer, whose 10240-wide stream is
        // the residual itself).
        .attn_hyper_connection,
        .mlp_hyper_connection,
        .hyper_connection_mixer,
        .router_gate,
        .shared_expert,
        .shared_expert_gate,
        .q_proj,
        .k_proj,
        .v_proj,
        .o_proj,
        .attn_norm,
        .indexer,
        .ple_projection,
        .ple_norm,
        .ple_conv1d,
        => .replicated,
        // The GDN block: `out_proj` is split over output rows under TP (whole
        // in replica mode), the qkv/z/b/a projections are replicated because
        // their output is per-head state. `walkAttention` tells the two apart;
        // the row is the block's.
        .linear_attn => .tensor_parallel,
        // The draft (MTP) module is one copy, not a shard: under a layer split
        // `effectiveSharding` makes it `.layer_local` on the last stage, which
        // is the only rank that holds the pre-mixer stream the draft reads and
        // a band of the head it samples through.
        .mtp => .replicated,
        // The vision tower is not this engine's to load.
        .deferred => .host_resident,
    };
}

/// Rows of `ref` a rank opens under `sharding`, or null when it opens none.
fn shardRows(
    ref: manifest.TensorRef,
    sharding: placement.Sharding,
    rank: u32,
) !?RowSlice {
    assert(rank < rank_count);
    assert(ref.byte_len > 0);

    if (ref.dims.rank == 0) {
        return .{ .first = 0, .rows = 1 };
    } else {
        assert(ref.dims.rank <= safetensors.rank_max);
    }
    const rows: u64 = ref.dims.values[0];
    switch (sharding) {
        .replicated => return .{ .first = 0, .rows = rows },
        .tensor_parallel => {
            if (rows % rank_count != 0) {
                std.debug.print(
                    "shard: {d} rows do not split over {d} ranks\n",
                    .{ rows, rank_count },
                );
                return ShardError.shard_not_divisible;
            } else {
                assert(rows % rank_count == 0);
            }
            const per_rank = rows / rank_count;
            const first = per_rank * rank;
            assert(first + per_rank <= rows);
            return .{ .first = first, .rows = per_rank };
        },
        // An expert's rows belong to exactly one rank: the walker emits the
        // experts it owns and never asks a row split for one. A host-resident
        // tensor is the opposite case: the mapping is opened once and every
        // rank reads all of it, so the rank's slice is the whole tensor and no
        // rank copies it.
        // The owner holds the tensor whole; every other rank holds none of it,
        // and `walkRank` is what decides which ranks visit which layers.
        .layer_local => return .{ .first = 0, .rows = rows },
        .expert_parallel => return null,
        .host_resident => {
            assert(rows > 0);
            return .{ .first = 0, .rows = rows };
        },
    }
}

// --- the walk ---------------------------------------------------------------

/// The placement row a role's tensors actually follow under `mode`.
///
/// `shardingFor` names the design's TP=4 decision. The two replica shapes are
/// the one legitimate departure: they make every tensor-parallel tensor whole
/// on every rank, which is exactly the two dense linears whose output rows are
/// the hidden stream (`lm_head`, the GDN `out_proj`). They differ only in how
/// the routed experts are computed, and the expert row is never touched: the
/// tier is expert-parallel in every mode.
fn effectiveSharding(
    role: manifest.Role,
    mode: placement.DenseMode,
) placement.Sharding {
    assert(manifest.all_roles.len == std.meta.fields(manifest.Role).len);
    assert(@intFromEnum(mode) <= @intFromEnum(placement.DenseMode.layer_split));

    const base = shardingFor(role);
    return switch (mode) {
        .tensor_parallel => base,
        .replica,
        .expert_parallel,
        => if (base == .tensor_parallel) .replicated else base,
        // A layer split makes **every device-resident tensor of an owned
        // layer** whole on that layer's owner: there is no row split to gather
        // and no replication to pay for, because no two ranks hold the same
        // layer. The gather-only roles stay gathered, on every rank, since
        // `embed_tokens` is one row per token out of the mapping.
        //
        // **The head is the one row split a layer split keeps.** It is not a
        // layer's tensor but the read after the last one, and decode pays it
        // once per token: 636.7 MB of E4M3 rows at 465 GB/s is 1.37 ms/token
        // with the table whole on one rank (98 % of the read ceiling) against
        // 0.34 ms with a quarter on each. A chunk reads it once over a window,
        // which is why the split was deferred until the decode campaign; the
        // band gather (`loaded.zig`'s `gatherHead`) already exists for TP4.
        .layer_split => if (role == .lm_head)
            .tensor_parallel
        else if (base == .host_resident)
            base
        else
            .layer_local,
    };
}

/// Every text tensor of the checkpoint, as `rank` has to handle it.
///
/// One walk, two sinks: the accounting pass sizes the run and the extent pass
/// builds the load list, so the bytes the report prints and the bytes the
/// loader copies are the same numbers by construction. `mode` is the placement
/// decision the walk applies; in replica mode every non-expert tensor is
/// emitted whole on every rank.
pub fn walkRank(
    subject: *const manifest.Manifest,
    rank: u32,
    mode: placement.DenseMode,
    mtp: bool,
    sink: Sink,
) !void {
    assert(rank < rank_count);
    assert(subject.layers.len == subject.text.config.num_hidden_layers);

    try walkGlobal(subject, rank, mode, sink);
    if (mtp) {
        try walkMtp(subject, rank, mode, sink);
    } else {
        assert(!mtp);
    }
    const owned = placement.layersOf(rank);
    for (subject.layers) |*layer| {
        assert(layer.index < subject.layers.len);
        // A layer split emits **only the layers this rank owns**: the tensors of
        // an owned layer are whole here (`.layer_local`), and a layer another
        // rank owns must cost this rank nothing at all. Everything else - every
        // replicated, tensor-parallel and expert-parallel row - walks every
        // layer on every rank.
        if (mode == .layer_split and !owned.contains(@intCast(layer.index))) continue;
        try walkHyper(
            &layer.attn_hyper_connection,
            .attn_hyper_connection,
            layer.index,
            sink,
        );
        try walkHyper(
            &layer.mlp_hyper_connection,
            .mlp_hyper_connection,
            layer.index,
            sink,
        );
        try walkAttention(subject, layer, rank, mode, sink);
        try walkMoe(subject, layer, rank, mode, sink);
        if (layer.ple) |*ple| {
            try walkPle(subject, ple, layer.index, sink);
        } else {
            assert(layer.ple == null);
        }
    }
}

/// `embed_tokens` (mapped), `lm_head` (row split under TP, whole in replica)
/// and the final mixer (replica).
fn walkGlobal(
    subject: *const manifest.Manifest,
    rank: u32,
    mode: placement.DenseMode,
    sink: Sink,
) !void {
    assert(subject.layers.len > 0);
    assert(rank < rank_count);

    try emit(subject.embed_tokens, .embed_tokens, null, rank, mode, sink);
    // **The head is a vocabulary band on every rank under a layer split**
    // (`effectiveSharding` keeps the row split for it): decode reads it once
    // per token, so its bytes are the tail's largest term and a quarter of the
    // rows on each rank is a quarter of that read. `emit` applies the row split
    // under `.tensor_parallel` and the whole tensor everywhere else, so the
    // replica shapes are unchanged.
    try emit(subject.lm_head, .lm_head, null, rank, mode, sink);
    // **The final mixer belongs to the last stage under a layer split.** It
    // consumes the residual that stage produces, so it is the last rank's; the
    // gather-only embedding row stays on every rank, because it is one row per
    // token out of the mapping and costs no VRAM.
    const last_stage = !(mode == .layer_split and rank != rank_count - 1);
    if (last_stage) {
        const mixer = &subject.final_mixer;
        try emitFull(mixer.norm, .hyper_connection_mixer, null, sink);
        try emitFull(mixer.mix_down, .hyper_connection_mixer, null, sink);
        try emitFull(mixer.mix_up, .hyper_connection_mixer, null, sink);
    } else {
        assert(mode == .layer_split);
    }
}

/// The speculative-decoding (MTP) module: two `fc` projections, two pre-norms,
/// its own final mixer, and one indexed-attention layer — both hyper blocks,
/// nine attention/indexer tensors, the router, the shared expert and all 512
/// FP8-blockwise experts with their `128 x 128` inverse scales.
///
/// **Whose bytes these are.** `placement.rankHoldsDraft`: under a layer split
/// the module is one rank's, whole - the last stage, which holds the target's
/// pre-final-mixer multi stream the draft consumes, the final mixer and a vocab
/// band of the head it samples through. That is `effectiveSharding`'s
/// `.layer_local` for `.mtp` (nothing else is layer-local in the design's
/// policy), 2,698,026,496 B = 974 of that rank's expert slabs. Every other mode
/// replicates it, which is what `shardingFor(.mtp)` names.
///
/// **Walked only at `INFERNO_MTP_K > 0`.** With the switch off the plan is the
/// one that shipped, byte for byte: the module's 2.7 GB does not take 811 slabs
/// off the tail's fetch pool for a pass nothing runs.
///
/// The tensors live in three files (`model-00009` 9, `model-00010` 20, the
/// 53.7 GB `model-fp8-mtp-ple` 3,072); each emitted item carries its own
/// `TensorRef`, whose `file_index` is what the loader's copy reads, so spanning
/// files is the walk's own doing and not a special case in the copy.
fn walkMtp(
    subject: *const manifest.Manifest,
    rank: u32,
    mode: placement.DenseMode,
    sink: Sink,
) !void {
    assert(rank < rank_count);
    const module = if (subject.mtp) |*bound| bound else return;
    if (!placement.rankHoldsDraft(mode, rank)) return;
    assert(module.layer.experts.len == subject.text.config.num_experts);

    try emitFull(module.fc_embedding, .mtp, null, sink);
    try emitFull(module.fc_hidden, .mtp, null, sink);
    try emitFull(module.pre_norm_embedding, .mtp, null, sink);
    try emitFull(module.pre_norm_hidden, .mtp, null, sink);
    try emitFull(module.mixer.norm, .mtp, null, sink);
    try emitFull(module.mixer.mix_down, .mtp, null, sink);
    try emitFull(module.mixer.mix_up, .mtp, null, sink);

    const layer = &module.layer;
    for ([_]struct { block: *const manifest.HyperConnection }{
        .{ .block = &layer.attn_hyper_connection },
        .{ .block = &layer.mlp_hyper_connection },
    }) |entry| {
        try emitFull(entry.block.block_inject, .mtp, null, sink);
        try emitFull(entry.block.norm, .mtp, null, sink);
        try emitFull(entry.block.mix_down, .mtp, null, sink);
        try emitFull(entry.block.mix_up, .mtp, null, sink);
    }
    for ([_]manifest.TensorRef{
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
        layer.self_attn.v_proj,
        layer.self_attn.o_proj,
        layer.self_attn.q_norm,
        layer.self_attn.k_norm,
        layer.self_attn.indexer_qk_proj,
        layer.self_attn.indexer_q_norm,
        layer.self_attn.indexer_k_norm,
        layer.router_gate,
        layer.shared_expert.gate_proj,
        layer.shared_expert.up_proj,
        layer.shared_expert.down_proj,
        layer.shared_expert_gate,
    }) |ref| {
        try emitFull(ref, .mtp, null, sink);
    }
    for (layer.experts) |*expert| {
        for ([_]manifest.Fp8BlockProjection{
            expert.gate_proj,
            expert.up_proj,
            expert.down_proj,
        }) |projection| {
            try emitFull(projection.weight, .mtp, null, sink);
            try emitFull(projection.scale_inv, .mtp, null, sink);
        }
    }
}

/// One hyper-connection block: four replicated tensors, tagged with the role
/// the block belongs to so the per-role report separates the two halves.
fn walkHyper(
    block: *const manifest.HyperConnection,
    role: manifest.Role,
    layer: u32,
    sink: Sink,
) !void {
    assert(layer < placement.layer_count);
    assert(block.block_inject.byte_len > 0);

    assert(role == .attn_hyper_connection or role == .mlp_hyper_connection);
    try emitFull(block.block_inject, role, layer, sink);
    try emitFull(block.norm, role, layer, sink);
    try emitFull(block.mix_down, role, layer, sink);
    try emitFull(block.mix_up, role, layer, sink);
}

/// The attention slot: GatedDeltaNet's tensors, or indexed attention's.
fn walkAttention(
    subject: *const manifest.Manifest,
    layer: *const manifest.Layer,
    rank: u32,
    mode: placement.DenseMode,
    sink: Sink,
) !void {
    assert(subject.layers.len > 0);
    assert(layer.index < subject.layers.len);

    switch (layer.kind) {
        .linear_attention => {
            const attention = &layer.linear_attn;
            // The one projection whose output rows are the hidden stream, so
            // its slice is the rank's own dense slice under TP and the whole
            // projection in replica mode.
            try emit(
                attention.out_proj,
                .linear_attn,
                layer.index,
                rank,
                mode,
                sink,
            );
            try emitFull(attention.in_proj_qkv, .linear_attn, layer.index, sink);
            try emitFull(attention.in_proj_z, .linear_attn, layer.index, sink);
            try emitFull(attention.in_proj_a, .linear_attn, layer.index, sink);
            try emitFull(attention.in_proj_b, .linear_attn, layer.index, sink);
            try emitFull(attention.conv1d, .linear_attn, layer.index, sink);
            try emitFull(attention.a_log, .linear_attn, layer.index, sink);
            try emitFull(attention.dt_bias, .linear_attn, layer.index, sink);
            try emitFull(attention.norm, .linear_attn, layer.index, sink);
        },
        .full_attention => {
            const attention = &layer.self_attn;
            try emitFull(attention.q_proj, .q_proj, layer.index, sink);
            try emitFull(attention.k_proj, .k_proj, layer.index, sink);
            try emitFull(attention.v_proj, .v_proj, layer.index, sink);
            try emitFull(attention.o_proj, .o_proj, layer.index, sink);
            try emitFull(attention.q_norm, .attn_norm, layer.index, sink);
            try emitFull(attention.k_norm, .attn_norm, layer.index, sink);
            try emitFull(attention.indexer_qk_proj, .indexer, layer.index, sink);
            try emitFull(attention.indexer_q_norm, .indexer, layer.index, sink);
            try emitFull(attention.indexer_k_norm, .indexer, layer.index, sink);
        },
    }
}

/// The MoE block: router, the **whole** shared expert and this rank's expert
/// shard.
///
/// The shared expert is emitted full on every rank, not sliced: its row is
/// `placement.Sharding.replicated` in `shardingFor` and this walk is the place
/// that has to agree with it. Slicing `gate_proj`/`up_proj` to 160 columns made
/// the loaded reality disagree with the placement table and left the activation
/// short of the 640 the down projection contracts over. Full copies cost
/// 235,929,600 B a rank more than the slices did (85 expert slabs of VRAM) and
/// buy a shared expert that one rank can compute without a peer gather.
fn walkMoe(
    subject: *const manifest.Manifest,
    layer: *const manifest.Layer,
    rank: u32,
    mode: placement.DenseMode,
    sink: Sink,
) !void {
    assert(layer.index < subject.layers.len);
    assert(rank < rank_count);

    try emitFull(layer.router_gate, .router_gate, layer.index, sink);
    try emitFull(
        layer.shared_expert.gate_proj,
        .shared_expert,
        layer.index,
        sink,
    );
    try emitFull(
        layer.shared_expert.up_proj,
        .shared_expert,
        layer.index,
        sink,
    );
    try emitFull(layer.shared_expert.down_proj, .shared_expert, layer.index, sink);
    try emitFull(layer.shared_expert_gate, .shared_expert_gate, layer.index, sink);
    try walkExperts(subject, layer, rank, mode, sink);
}

/// This rank's experts of one layer.
///
/// Every mode but the layer split takes a **consecutive shard of every layer**
/// (`experts_per_rank` = 128). A layer split takes **all 512 of the layers it
/// owns** and none of the others, so its slab address is layer-major over its
/// own range: `local_layer * 512 + expert`, where `local_layer = layer.index -
/// range.first`. The slab *count* is unchanged (`12 x 512 == 48 x 128`), which
/// is why nothing sized from it moves.
fn walkExperts(
    subject: *const manifest.Manifest,
    layer: *const manifest.Layer,
    rank: u32,
    mode: placement.DenseMode,
    sink: Sink,
) !void {
    assert(subject.layers.len > 0);
    assert(rank < rank_count);

    if (layer.experts.len % rank_count != 0) {
        return ShardError.shard_not_divisible;
    } else {
        assert(layer.experts.len % rank_count == 0);
    }
    const range = placement.layersOf(rank);
    const layer_split = mode == .layer_split;
    const per_rank: u32 = if (layer_split)
        @intCast(layer.experts.len)
    else
        @intCast(layer.experts.len / rank_count);
    if (!layer_split) {
        assert(per_rank == placement.experts_per_rank);
    } else {
        assert(per_rank == placement.experts_total);
        assert(range.contains(@intCast(layer.index)));
    }
    const first: u32 = if (layer_split) 0 else per_rank * rank;
    // The slab address is the plan's, and the plan's is layer-major within what
    // this rank holds: a shard is `layer * 128 + local`, a layer split is
    // `(layer - range.first) * 512 + expert`.
    const slab_base: u32 = if (layer_split)
        (@as(u32, @intCast(layer.index)) - range.first) * per_rank
    else
        @as(u32, @intCast(layer.index)) * per_rank;
    for (0..per_rank) |offset| {
        const local: u32 = @intCast(offset);
        const expert_id: u32 = first + local;
        const expert = &layer.experts[expert_id];
        const slab = slab_base + local;
        // The walk's own arithmetic and `placement`'s one numbering have to
        // agree: the profile is written against global (layer, expert) pairs
        // and the extent list against slabs, and a second spelling of the
        // translation is defect 43953a5.
        assert(placement.slabOfExpert(
            mode,
            rank,
            @intCast(layer.index),
            expert_id,
        ) == slab);
        try emitSlab(expert.gate_proj, layer.index, slab, sink);
        try emitSlab(expert.up_proj, layer.index, slab, sink);
        try emitSlab(expert.down_proj, layer.index, slab, sink);
    }
}

/// The PLE layer: projections replicated, the n-gram table and its index in
/// the mapping.
fn walkPle(
    subject: *const manifest.Manifest,
    ple: *const manifest.Ple,
    layer: u32,
    sink: Sink,
) !void {
    assert(subject.layers.len > 0);
    assert(ple.embedding_shards.len > 0);

    try emitFull(ple.key_proj, .ple_projection, layer, sink);
    try emitFull(ple.value_proj, .ple_projection, layer, sink);
    try emitFull(ple.conv1d, .ple_conv1d, layer, sink);
    try emitFull(ple.norm_key, .ple_norm, layer, sink);
    try emitFull(ple.norm_query, .ple_norm, layer, sink);
    try emitFull(ple.norm_conv, .ple_norm, layer, sink);
    try emitFull(ple.heads_offsets, .ngram_index, layer, sink);
    try emitFull(ple.heads_vocab_sizes, .ngram_index, layer, sink);
    try emitFull(ple.layer_multipliers, .ngram_index, layer, sink);
    try emitFull(ple.embedding_scale, .ngram_scale, layer, sink);
    for (ple.embedding_shards) |ref| {
        try emitFull(ref, .ngram_table, layer, sink);
    }
}

/// Emits one tensor with the policy its role's placement row names under
/// `mode`. The two dense rows (`lm_head`, the GDN `out_proj`) are row slices
/// under TP and whole tensors in replica mode; the same call is the walk's one
/// spelling for both.
fn emit(
    ref: manifest.TensorRef,
    role: manifest.Role,
    layer: ?u32,
    rank: u32,
    mode: placement.DenseMode,
    sink: Sink,
) !void {
    assert(!ref.isEmpty());
    assert(rank < rank_count);

    const sharding = effectiveSharding(role, mode);
    const slice = try shardRows(ref, sharding, rank);
    if (slice) |rows| {
        assert(rows.rows > 0);
        try sink.push(.{
            .ref = ref,
            .role = role,
            .layer = layer,
            .first_row = rows.first,
            .rows = rows.rows,
            .storage = storageFor(role),
        });
    } else {
        assert(slice == null);
    }
}

/// Emits one tensor whole, on every rank.
fn emitFull(
    ref: manifest.TensorRef,
    role: manifest.Role,
    layer: ?u32,
    sink: Sink,
) !void {
    assert(!ref.isEmpty());
    assert(ref.dims.rank <= safetensors.rank_max);

    try sink.push(.{
        .ref = ref,
        .role = role,
        .layer = layer,
        .first_row = 0,
        .rows = if (ref.dims.rank == 0) 1 else ref.dims.values[0],
        .storage = storageFor(role),
    });
}

/// Emits one NVFP4 matrix and its three scales as part of a slab.
fn emitSlab(
    projection: manifest.QuantizedProjection,
    layer: u32,
    slab: u32,
    sink: Sink,
) !void {
    assert(slab != no_slab);
    assert(!projection.weight.isEmpty());

    try slabPart(projection.weight, layer, slab, sink);
    try slabPart(projection.weight_scale, layer, slab, sink);
    try slabPart(projection.weight_scale_2, layer, slab, sink);
    try slabPart(projection.input_scale, layer, slab, sink);
}

/// Emits one tensor of a slab whole; the slab is the unit that moves.
fn slabPart(
    ref: manifest.TensorRef,
    layer: u32,
    slab: u32,
    sink: Sink,
) !void {
    assert(slab != no_slab);
    assert(!ref.isEmpty());

    try sink.push(.{
        .ref = ref,
        .role = .expert,
        .layer = layer,
        .first_row = 0,
        .rows = if (ref.dims.rank == 0) 1 else ref.dims.values[0],
        .storage = .device_slab,
        .slab = slab,
    });
}

/// A role's tensors are in the mapping or on the device, and a slab part is
/// only ever an expert's.
fn storageFor(role: manifest.Role) Storage {
    assert(manifest.all_roles.len > 0);
    assert(@intFromEnum(role) < manifest.all_roles.len);

    if (shardingFor(role) == .host_resident) {
        return .mapping;
    } else {
        return .device_fixed;
    }
}

// --- the accounting ---------------------------------------------------------

/// Per-rank bytes, summed over the walk.
pub const Accounting = struct {
    /// Device bytes this rank would hold with every slab on the device.
    device_bytes_all: u64 = 0,
    /// Of which the region that cannot move: everything that is not a slab.
    fixed_bytes: u64 = 0,
    /// Alignment padding **inside** the fixed region: the bytes `ExtentSink`
    /// spends rounding each fixed tensor's slot up to `alignment_bytes`.
    ///
    /// Not part of `fixed_bytes`, because that number is the checkpoint's own
    /// byte sum and is what `checkCompleteness` reconciles against the
    /// manifest; but the arena has to hold the padding too, so the region is
    /// sized from `fixed_bytes + fixed_padding_bytes`. With the 3,101 tensors
    /// of the draft module (1,536 of them 200-byte FP8 inverse scales, which
    /// round to 208) the padding outgrew the 4,095 B the page rounding used to
    /// absorb and the extent cursor passed the region the arena was sized for.
    fixed_padding_bytes: u64 = 0,
    /// Where the fixed region's cursor stands after the walk: the same sum the
    /// extent pass computes, accumulated here once so the arena is sized from
    /// it before the extents exist.
    fixed_cursor: u64 = 0,
    /// Bytes this rank gathers out of the read-only mapping.
    mapping_bytes: u64 = 0,
    /// Slabs this rank owns.
    slab_count: u32 = 0,
    /// Tensors this rank opens or maps.
    tensors: u64 = 0,
    /// BF16 bytes of the slices the dense-E4M3 conversion replaces. Zero with
    /// `INFERNO_DENSE_FP8` unset, which is the inert setting.
    converted_source_bytes: u64 = 0,
    /// E4M3 codes plus FP32 scales those slices are replaced by, i.e. what the
    /// arena holds where `converted_source_bytes` used to be.
    converted_resident_bytes: u64 = 0,
    /// Tensors of this rank the conversion covers.
    converted_tensors: u64 = 0,
    per_role: [manifest.all_roles.len]manifest.RoleTotal =
        [_]manifest.RoleTotal{.{}} ** manifest.all_roles.len,

    /// Bytes the conversion saves this rank: the whole reason the arena is
    /// sized from the converted set and not from the checkpoint's dtypes.
    pub fn convertedBytesFreed(self: Accounting) u64 {
        assert(self.converted_source_bytes >= self.converted_resident_bytes);
        assert(self.converted_tensors <= self.tensors);

        return self.converted_source_bytes - self.converted_resident_bytes;
    }
};

/// The whitelists that claim a rank's BF16 tensors at load: the dense set
/// (`dense_fp8`/`dense_int8`, one whitelist two layouts) and the hc8 hyper mix
/// set (`hyper_hc8`, its own two matrices a block).
///
/// One struct rather than a second parameter on every call because the two are
/// the same kind of decision - "these slots hold converted bytes" - and the
/// walk, the accounting and the extent pass must read the same answer from the
/// same place. Either list is null when its switch is off, so the shipped path
/// is the BF16 walk byte for byte.
pub const Conversions = struct {
    /// The dense whitelist, or null when neither dense layout is asked for.
    dense: ?[]const dense_fp8.Member = null,
    /// The hc8 hyper mix whitelist, or null when `INFERNO_HYPER_HC8` selects
    /// `off`; absent now reads `down`.
    hc8: ?[]const hyper_hc8.Member = null,

    /// Whether any conversion is claimed at all: the walk's fast path.
    pub fn any(self: Conversions) bool {
        assert(@sizeOf(Conversions) == 4 * @sizeOf(usize));
        return self.dense != null or self.hc8 != null;
    }
};

/// Device bytes one walk item occupies, which is its BF16 bytes unless a
/// conversion claims it.
///
/// One function decides this for both the accounting pass and the extent pass,
/// so the arena cannot be sized from one answer and filled from another.
pub fn itemDeviceBytes(
    item: Item,
    conversions: Conversions,
) u64 {
    assert(item.rows > 0);
    assert(item.ref.byte_len > 0);

    if (!conversions.any()) return itemBytes(item);
    if (item.storage != .device_fixed) return itemBytes(item);
    // The hc8 set is asked first: it names two tensors a block, and the dense
    // whitelist names none of them, so the two answers cannot disagree - but
    // only one of them can be the one the extent is filled in.
    if (conversions.hc8) |hc8| {
        if (hyper_hc8.residentFor(hc8, item.ref, item.rows)) |resident| {
            return resident.total();
        } else {
            assert(hyper_hc8.residentFor(hc8, item.ref, item.rows) == null);
        }
    }
    const list = conversions.dense orelse return itemBytes(item);
    if (list.len == 0) return itemBytes(item);
    // One whitelist, two formats: `INFERNO_DENSE_INT8` picks which layout claims
    // the dense tensors, and `itemConverted` reads the same answer so the arena
    // cannot be sized from one format and filled in the other.
    if (dense_int8.enabled()) {
        if (dense_int8.residentFor(list, item.ref, item.rows)) |resident| {
            return resident.total();
        } else {
            assert(dense_int8.residentFor(list, item.ref, item.rows) == null);
            return itemBytes(item);
        }
    }
    if (dense_fp8.residentFor(list, item.ref, item.rows)) |resident| {
        return resident.total();
    } else {
        return itemBytes(item);
    }
}

/// Whether a conversion claims `item`; the extent mode follows it.
pub fn itemConverted(
    item: Item,
    conversions: Conversions,
) bool {
    assert(item.rows > 0);
    assert(item.ref.byte_len > 0);

    if (!conversions.any()) return false;
    if (item.storage != .device_fixed) return false;
    return convertedMode(conversions, item.ref, item.rows) != null;
}

/// Which conversion claims the row slice `rows` of `ref`, or null when none
/// does: the one function the size and the extent's fill mode both read.
pub fn convertedMode(
    conversions: Conversions,
    ref: manifest.TensorRef,
    rows: u64,
) ?ExtentMode {
    assert(rows > 0);

    if (conversions.hc8) |hc8| {
        if (hyper_hc8.residentFor(hc8, ref, rows) != null) return .hc8;
    } else {
        assert(conversions.hc8 == null);
    }
    const members = conversions.dense orelse return null;
    if (members.len == 0) return null;
    if (dense_int8.enabled()) {
        if (dense_int8.residentFor(members, ref, rows) != null) return .q8;
        return null;
    }
    if (dense_fp8.residentFor(members, ref, rows) != null) return .e4m3;
    return null;
}

const CountSink = struct {
    accounting: Accounting = .{},
    /// The conversion whitelists; empty when every switch is off.
    members: Conversions = .{},

    fn sink(self: *CountSink) Sink {
        assert(@intFromPtr(self) != 0);
        return .{ .user = @ptrCast(self), .add = add };
    }

    fn add(user: *anyopaque, item: Item) anyerror!void {
        const self: *CountSink = @ptrCast(@alignCast(user));
        const bytes = itemDeviceBytes(item, self.members);
        if (itemConverted(item, self.members)) {
            self.accounting.converted_source_bytes += itemBytes(item);
            self.accounting.converted_resident_bytes += bytes;
            self.accounting.converted_tensors += 1;
        } else {
            assert(!itemConverted(item, self.members));
        }
        switch (item.storage) {
            .device_fixed => {
                // The same alignment `ExtentSink.add` takes for the same item,
                // from the same walk order, so the two cursors cannot disagree.
                const slot = std.mem.alignForward(
                    u64,
                    self.accounting.fixed_cursor,
                    alignment_bytes,
                );
                self.accounting.fixed_padding_bytes += slot + bytes -
                    (self.accounting.fixed_cursor + bytes);
                self.accounting.fixed_cursor = slot + bytes;
                self.accounting.fixed_bytes += bytes;
                self.accounting.device_bytes_all += bytes;
            },
            .device_slab => {
                if (item.slab == no_slab) {
                    return ShardError.slab_layout_mismatch;
                } else {
                    assert(item.slab != no_slab);
                }
                self.accounting.device_bytes_all += bytes;
                self.accounting.slab_count = @max(
                    self.accounting.slab_count,
                    item.slab + 1,
                );
            },
            .mapping => self.accounting.mapping_bytes += bytes,
        }
        self.accounting.tensors += 1;
        self.accounting.per_role[@intFromEnum(item.role)].add(bytes);
    }
};

/// Sizes one rank's share of the checkpoint from the typed manifest.
///
/// `members` is the dense-E4M3 whitelist when the conversion is on, and null
/// when it is off; either way the same walk produces the numbers, so the two
/// settings differ only in the dtype of the tensors the whitelist names.
pub fn account(
    subject: *const manifest.Manifest,
    rank: u32,
    mode: placement.DenseMode,
    mtp: bool,
    conversions: Conversions,
) !Accounting {
    assert(rank < rank_count);
    assert(subject.layers.len > 0);

    var counter = CountSink{ .members = conversions };
    try walkRank(subject, rank, mode, mtp, counter.sink());
    const slab = try slabBytes(subject);
    if (counter.accounting.slab_count == 0) {
        return ShardError.slab_layout_mismatch;
    } else {
        assert(counter.accounting.slab_count > 0);
    }
    // Every slab part was counted into `device_bytes_all`; they must add up to
    // whole slabs, which is what lets the loader size an arena from the count.
    const slab_total = @as(u64, counter.accounting.slab_count) * slab;
    if (counter.accounting.device_bytes_all !=
        counter.accounting.fixed_bytes + slab_total)
    {
        std.debug.print(
            "shard: expert bytes {d} B are not {d} slabs of {d} B\n",
            .{
                counter.accounting.device_bytes_all -
                    counter.accounting.fixed_bytes,
                counter.accounting.slab_count,
                slab,
            },
        );
        return ShardError.slab_layout_mismatch;
    } else {
        assert(counter.accounting.device_bytes_all ==
            counter.accounting.fixed_bytes + slab_total);
    }
    try checkCompleteness(&counter.accounting, subject, mode, rank, mtp);
    return counter.accounting;
}

/// Bytes one (layer, expert) slab holds, from the checkpoint's own shapes:
/// gate, up and down as NVFP4 with both scale tensors each.
pub fn slabBytes(subject: *const manifest.Manifest) !u64 {
    assert(subject.layers.len > 0);
    assert(subject.layers[0].experts.len > 0);

    const expert = &subject.layers[0].experts[0];
    const projections = [_]manifest.QuantizedProjection{
        expert.gate_proj,
        expert.up_proj,
        expert.down_proj,
    };
    var total: u64 = 0;
    for (projections) |projection| {
        total += projection.weight.byte_len;
        total += projection.weight_scale.byte_len;
        total += projection.weight_scale_2.byte_len;
        total += projection.input_scale.byte_len;
    }
    if (total == 0) {
        return ShardError.slab_layout_mismatch;
    } else {
        assert(total > 0);
    }
    return total;
}

/// Twelve tensors make one shipped expert slab: gate, up and down, each as
/// packed weights, per-16 scales, `weight_scale_2` and `input_scale`. The walk
/// emits exactly this many, and a record set of another length is a layout
/// mismatch rather than a shorter slab.
pub const slab_record_max: u32 = 12;

/// One of the four tensors a quantized projection contributes to a slab.
/// Declaration order is the walk's order: the walk emits these four in this
/// order for gate, then up, then down.
pub const SlabPart = enum { weight, weight_scale, weight_scale_2, input_scale };

/// One tensor inside an expert slab, with its in-slab byte offset.
///
/// This is the layout the loader's `ExtentSink` computes while it copies: the
/// offset is `alignForward(cursor, alignment_bytes)` and the cursor advances by
/// the tensor's byte length. The accessor exists so a consumer that has to
/// build a cold slab image (the loaded path's all-512 tier, test-only until
/// Rust's staging pipeline owns it) uses that same rule instead of a second
/// one.
pub const SlabRecord = struct {
    ref: manifest.TensorRef,
    part: SlabPart,
    /// 0 gate, 1 up, 2 down.
    projection: u8,
    /// Byte offset inside the slab.
    offset: u64,
    bytes: u64,
};

/// The twelve tensors of one (layer, expert) slab, in the walk's order, with
/// their in-slab offsets. Returns the number written; a short buffer is
/// `slab_layout_mismatch` rather than a truncated layout.
pub fn slabRecords(
    subject: *const manifest.Manifest,
    layer_index: u32,
    expert_in_layer: u32,
    out: []SlabRecord,
) !u32 {
    assert(layer_index < subject.layers.len);
    assert(expert_in_layer < subject.layers[layer_index].experts.len);

    const layer = &subject.layers[layer_index];
    const expert = &layer.experts[expert_in_layer];
    const projections = [_]manifest.QuantizedProjection{
        expert.gate_proj,
        expert.up_proj,
        expert.down_proj,
    };
    var cursor: u64 = 0;
    var count: u32 = 0;
    for (projections, 0..) |projection, projection_index| {
        const refs = [_]manifest.TensorRef{
            projection.weight,
            projection.weight_scale,
            projection.weight_scale_2,
            projection.input_scale,
        };
        for (refs, 0..) |ref, part_index| {
            if (ref.isEmpty()) {
                return ShardError.slab_layout_mismatch;
            } else {
                assert(!ref.isEmpty());
            }
            if (count >= out.len) {
                return ShardError.slab_layout_mismatch;
            } else {
                assert(count < out.len);
            }
            const offset = std.mem.alignForward(u64, cursor, alignment_bytes);
            out[count] = .{
                .ref = ref,
                .part = @enumFromInt(part_index),
                .projection = @intCast(projection_index),
                .offset = offset,
                .bytes = ref.byte_len,
            };
            cursor = offset + ref.byte_len;
            count += 1;
        }
    }
    // The accessor and the sizing formula are one arithmetic: the twelve
    // tensors plus their alignment padding are at least the raw payload and
    // fit the page-rounded stride the arena allocates for them.
    const raw = try slabBytes(subject);
    if (cursor < raw or cursor > placement.slabStrideBytes(raw)) {
        return ShardError.slab_layout_mismatch;
    } else {
        assert(cursor >= raw);
    }
    return count;
}

/// Bytes one shipped slab image occupies, alignment included: the last
/// record's end. `slabBytes` is the raw tensor payload; the walk aligns every
/// tensor to `alignment_bytes`, so an image is a little larger and it is this
/// number, not the raw sum, that has to fit a tier slot.
pub fn slabImageBytes(subject: *const manifest.Manifest) !u64 {
    assert(subject.layers.len > 0);
    assert(subject.layers[0].experts.len > 0);

    var records: [12]SlabRecord = undefined;
    const count = try slabRecords(subject, 0, 0, records[0..]);
    assert(count == records.len);
    const last = records[count - 1];
    return last.offset + last.bytes;
}

/// One tensor's place in a slab image and in the checkpoint, without the ref.
///
/// `offset`, `bytes` and `part` are `SlabRecord`'s own; `file_index` and
/// `file_offset` are where the same bytes start in the mapping. Both consumers
/// of a slab need one of those halves and neither needs a `TensorRef`: the
/// packed views read `offset`/`bytes`/`part`, the assembler slices the mapping
/// by `file_index`/`file_offset`/`bytes`. Written by `buildSlabIndex`.
pub const SlabExtent = struct {
    /// Byte offset inside the slab image.
    offset: u64,
    /// The tensor's byte length.
    bytes: u64,
    /// Checkpoint file the same bytes live in, and where in it.
    file_index: u32,
    file_offset: u64,
    /// Which of the four tensors of a projection it is.
    part: SlabPart,
};

/// One (layer, expert) slab's immutable metadata: the twelve extents of its
/// tensors, in the walk's order, and the three per-tensor `weight_scale_2`
/// values the epilogue folds in.
///
/// None of it can change for the life of the process, and it used to be rebuilt
/// per routed expert of every token: `slab()` re-walked `shard.slabRecords` for
/// twelve extents and re-read three scales out of the mapping, and the
/// assembler re-walked the same twelve records for every cold fetch. `Shard`
/// builds this once (`buildSlabIndex`); the token path only reads it. The
/// slab's *bytes* are still the mapping's - this is metadata only.
pub const SlabMeta = struct {
    extents: [slab_record_max]SlabExtent,
    /// `weight_scale_2` of gate, up and down, in that order.
    scales: [3]f32,

    /// One extent by its index in the walk's order.
    pub fn extent(self: SlabMeta, index: u32) SlabExtent {
        assert(self.extents.len == slab_record_max);
        assert(index < slab_record_max);

        return self.extents[index];
    }

    /// The image bytes the twelve extents cover: the last one's end, which is
    /// what an assembled slab image has to hold.
    pub fn imageBytes(self: SlabMeta) u64 {
        assert(self.extents.len == slab_record_max);
        const last = self.extents[slab_record_max - 1];
        assert(last.bytes > 0);

        return last.offset + last.bytes;
    }
};

/// Every slab's metadata, in the tier's layer-major address order
/// (`layer * owners + expert`), built once when the tier opens.
pub const SlabIndex = struct {
    /// Experts of one layer: the address space's row width.
    owners: u32,
    /// The **global** expert id local expert 0 is: zero for a replica
    /// deployment, `rank * experts_per_rank` for an expert-parallel one.
    first_expert: u32,
    /// The first **global** layer this index covers, and how many consecutive
    /// layers it covers. A shard index covers the whole model (`0`, 48) and is
    /// addressed by the global layer number; a layer split's covers this rank's
    /// own range (`range.first`, `range.count`) and is addressed by the layer's
    /// offset **inside** that range, which is the tier's address space.
    first_layer: u32 = 0,
    layers: u32 = placement.layer_count,
    slabs: []const SlabMeta,

    /// One (layer, expert)'s metadata, `layer` being an offset inside this
    /// index's own layer range.
    pub fn meta(self: SlabIndex, layer: u32, expert: u32) *const SlabMeta {
        assert(self.owners > 0);
        assert(self.layers > 0);
        assert(self.first_layer + self.layers <= placement.layer_count);
        assert(layer < self.layers);
        assert(expert < self.owners);
        assert(self.slabs.len == @as(usize, self.layers) * self.owners);

        const address: usize = @as(usize, layer) * self.owners + expert;
        assert(address < self.slabs.len);
        return &self.slabs[address];
    }

    /// The global layer a local index entry belongs to.
    pub fn globalLayer(self: SlabIndex, layer: u32) u32 {
        assert(self.layers > 0);
        assert(layer < self.layers);

        return self.first_layer + layer;
    }

    pub fn deinit(self: SlabIndex, allocator: std.mem.Allocator) void {
        assert(self.slabs.len > 0);
        assert(self.owners > 0);
        allocator.free(self.slabs);
    }
};

/// Reads one `weight_scale_2` out of the checkpoint mapping, exactly the number
/// the loader copied into every slab image this tier can serve.
fn scaleOf(loaded: *const manifest.Loaded, record: SlabRecord) f32 {
    assert(record.part == .weight_scale_2);
    assert(record.bytes == 4);
    assert(!record.ref.isEmpty());

    return loaded.tensorF32(record.ref);
}

/// One slab's metadata from a freshly built record set: the twelve extents,
/// the mapping location of each, and the three scales. A record whose scale is
/// not positive, or a gate/up pair that stops sharing one - the checkpoint
/// shares it in every one of this model's (layer, expert) groups, which is what
/// lets `RoutedExpert` carry one scale for the pair - is a refusal, not a
/// silently scaled product.
fn metaOf(
    loaded: *const manifest.Loaded,
    records: []const SlabRecord,
) !SlabMeta {
    assert(records.len == slab_record_max);
    assert(loaded.files.len > 0);

    var meta: SlabMeta = undefined;
    for (records, 0..) |record, index| {
        if (record.bytes == 0) {
            return ShardError.slab_layout_mismatch;
        } else {
            assert(record.bytes > 0);
        }
        if (record.ref.file_index >= loaded.files.len) {
            return ShardError.slab_layout_mismatch;
        } else {
            assert(record.ref.file_index < loaded.files.len);
        }
        meta.extents[index] = .{
            .offset = record.offset,
            .bytes = record.bytes,
            .file_index = record.ref.file_index,
            .file_offset = record.ref.file_offset,
            .part = record.part,
        };
    }
    const gate_scale = scaleOf(loaded, records[2]);
    const up_scale = scaleOf(loaded, records[6]);
    const down_scale = scaleOf(loaded, records[10]);
    if (gate_scale <= 0 or up_scale <= 0 or down_scale <= 0) {
        return ShardError.bad_weight_scale;
    } else {
        assert(gate_scale > 0);
    }
    if (gate_scale != up_scale) {
        return ShardError.bad_weight_scale;
    } else {
        assert(gate_scale == up_scale);
    }
    meta.scales = .{ gate_scale, up_scale, down_scale };
    return meta;
}

/// Refuses a slab whose in-image layout is not its layer's. Every expert of a
/// layer has the same shapes, so the walk must produce the same offsets,
/// lengths and parts for all of them - and that is the check that caught the
/// expert-0 scale bug (stage I-054: reading one expert's `weight_scale_2`
/// through another's ref scaled every expert by expert 0's tensor). It runs
/// here, once per slab, instead of once per expert per token.
fn requireSameLayout(layer_layout: SlabMeta, candidate: SlabMeta) !void {
    assert(layer_layout.scales[0] > 0);
    assert(candidate.scales[0] > 0);

    for (layer_layout.extents, candidate.extents) |expected, actual| {
        if (actual.offset != expected.offset or
            actual.bytes != expected.bytes or
            actual.part != expected.part)
        {
            return ShardError.slab_layout_mismatch;
        } else {
            assert(actual.offset == expected.offset);
        }
    }
    assert(layer_layout.extents.len == slab_record_max);
}

/// Builds every slab's metadata once, from the same walk the loader's extents
/// use (`slabRecords`), and validates each entry against its layer's layout as
/// it goes. A manifest change that moves, resizes or renumerates a tensor
/// therefore fails here - at open, named - rather than silently reusing a
/// layout the token path built for an older manifest.
pub fn buildSlabIndex(
    allocator: std.mem.Allocator,
    loaded: *const manifest.Loaded,
    owners: u32,
    first_expert: u32,
    first_layer: u32,
    layers: u32,
) !SlabIndex {
    assert(loaded.manifest.layers.len > 0);
    assert(loaded.files.len > 0);

    const subject = &loaded.manifest;
    // The address space is the tier's, layer-major over the experts this
    // deployment owns; the manifest has to agree per layer or the index would
    // answer for an expert the tier cannot address. A replica deployment owns
    // the whole layer (`first_expert == 0`, `owners == num_experts`); an
    // expert-parallel one owns the `owners` consecutive experts starting at
    // `first_expert` - its rank's shard - and the index is keyed by the
    // **local** index, which is the tier's address space.
    if (owners == 0) {
        return ShardError.slab_layout_mismatch;
    } else {
        assert(owners > 0);
    }
    if (subject.layers.len != placement.layer_count) {
        return ShardError.slab_layout_mismatch;
    } else {
        assert(subject.layers.len == placement.layer_count);
    }
    if (layers == 0 or first_layer + layers > subject.layers.len) {
        return ShardError.slab_layout_mismatch;
    } else {
        assert(layers > 0);
        assert(first_layer + layers <= subject.layers.len);
    }
    const total: usize = @as(usize, layers) * owners;
    const slabs = try allocator.alloc(SlabMeta, total);
    errdefer allocator.free(slabs);
    var records: [slab_record_max]SlabRecord = undefined;
    for (subject.layers[first_layer .. first_layer + layers], 0..) |layer, local_index| {
        const layer_index = @as(u32, first_layer) + @as(u32, @intCast(local_index));
        if (@as(u64, first_expert) + owners > layer.experts.len) {
            return ShardError.slab_layout_mismatch;
        } else {
            assert(@as(u64, first_expert) + owners <= layer.experts.len);
        }
        var layer_layout: SlabMeta = undefined;
        for (0..owners) |expert| {
            const count = try slabRecords(
                subject,
                @intCast(layer_index),
                first_expert + @as(u32, @intCast(expert)),
                records[0..],
            );
            if (count != slab_record_max) {
                return ShardError.slab_layout_mismatch;
            } else {
                assert(count == slab_record_max);
            }
            // **The local index is the address.** The slab address space is
            // layer-major over the layers this index covers, so a shard index
            // (which covers all 48) is addressed by the global layer and a
            // layer split's is addressed by the offset inside its own range.
            const address: usize = @as(usize, local_index) * owners + expert;
            slabs[address] = try metaOf(loaded, records[0..count]);
            if (expert == 0) {
                layer_layout = slabs[address];
            } else {
                try requireSameLayout(layer_layout, slabs[address]);
            }
        }
    }
    assert(slabs.len == total);
    return .{
        .owners = owners,
        .first_expert = first_expert,
        .first_layer = first_layer,
        .layers = layers,
        .slabs = slabs,
    };
}

/// Bytes every rank's share of the text path should total: the whole checkpoint
/// text bytes, less what the splits take away three quarters of.
///
/// Derived from the manifest's own role totals and typed refs, never from the
/// walk, so a tensor the walk drops or double-counts fails here.
///
/// The split set follows the mode: experts are always a quarter; `lm_head` and
/// the GDN `out_proj` are a quarter under TP and whole in replica mode.
fn expectedRankBytes(
    subject: *const manifest.Manifest,
    mode: placement.DenseMode,
    mtp: bool,
) !u64 {
    assert(subject.layers.len > 0);
    assert(subject.total(.deferred).count > 0);

    var text_bytes: u64 = 0;
    for (manifest.all_roles) |role| {
        if (role == .deferred) {
            continue;
        } else {
            assert(role != .deferred);
        }
        // The draft module is walked only at `INFERNO_MTP_K > 0`; with the
        // switch off its bytes are in no rank's accounting either.
        if (role == .mtp and !mtp) continue;
        text_bytes += subject.total(role).bytes;
    }
    var split_bytes: u64 = subject.total(.expert).bytes;
    if (mode == .tensor_parallel) {
        split_bytes += subject.total(.lm_head).bytes;
    } else {
        assert(mode.denseReplicated());
    }
    for (subject.layers) |*layer| {
        switch (layer.kind) {
            .linear_attention => {
                if (mode == .tensor_parallel) {
                    split_bytes += layer.linear_attn.out_proj.byte_len;
                } else {
                    assert(mode.denseReplicated());
                }
            },
            .full_attention => {
                // Indexed attention is replicated whole.
            },
        }
        // The shared expert is replicated whole; nothing there is split.
    }
    if (split_bytes == 0 or split_bytes > text_bytes) {
        return ShardError.tensor_bytes_disagree;
    } else {
        assert(split_bytes <= text_bytes);
    }
    const kept = text_bytes - split_bytes;
    return kept + @divExact(split_bytes, rank_count);
}

/// Bytes one layer's own tensors occupy, whatever their placement row.
///
/// The layer split's per-rank expectation needs a **per-layer** total, which the
/// role totals cannot give: the two attention kinds hold different tensors
/// (`linear_attn`'s nine against `self_attn`'s nine), and the PLE layer's
/// tensors exist on one layer only. Every field of `manifest.Layer` is summed
/// here, so a tensor the walk emits and this function forgets makes the
/// per-rank byte check fail loudly rather than quietly weaken it.
fn layerTensorBytes(layer: *const manifest.Layer) u64 {
    assert(layer.index < placement.layer_count);

    var total: u64 = 0;
    for ([_]manifest.TensorRef{
        layer.attn_hyper_connection.block_inject,
        layer.attn_hyper_connection.norm,
        layer.attn_hyper_connection.mix_down,
        layer.attn_hyper_connection.mix_up,
        layer.mlp_hyper_connection.block_inject,
        layer.mlp_hyper_connection.norm,
        layer.mlp_hyper_connection.mix_down,
        layer.mlp_hyper_connection.mix_up,
        layer.router_gate,
        layer.shared_expert.gate_proj,
        layer.shared_expert.up_proj,
        layer.shared_expert.down_proj,
        layer.shared_expert_gate,
        layer.linear_attn.in_proj_qkv,
        layer.linear_attn.in_proj_z,
        layer.linear_attn.in_proj_a,
        layer.linear_attn.in_proj_b,
        layer.linear_attn.out_proj,
        layer.linear_attn.conv1d,
        layer.linear_attn.a_log,
        layer.linear_attn.dt_bias,
        layer.linear_attn.norm,
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
        layer.self_attn.v_proj,
        layer.self_attn.o_proj,
        layer.self_attn.q_norm,
        layer.self_attn.k_norm,
        layer.self_attn.indexer_qk_proj,
        layer.self_attn.indexer_q_norm,
        layer.self_attn.indexer_k_norm,
    }) |ref| {
        if (!ref.isEmpty()) total += ref.byte_len;
    }
    for (layer.experts) |expert| {
        for ([_]manifest.QuantizedProjection{
            expert.gate_proj,
            expert.up_proj,
            expert.down_proj,
        }) |projection| {
            for ([_]manifest.TensorRef{
                projection.weight,
                projection.weight_scale,
                projection.weight_scale_2,
                projection.input_scale,
            }) |ref| {
                if (!ref.isEmpty()) total += ref.byte_len;
            }
        }
    }
    if (layer.ple) |*ple| {
        for (ple.embedding_shards) |ref| {
            if (!ref.isEmpty()) total += ref.byte_len;
        }
        for ([_]manifest.TensorRef{
            ple.embedding_scale,   ple.heads_offsets, ple.heads_vocab_sizes,
            ple.layer_multipliers, ple.key_proj,      ple.value_proj,
            ple.conv1d,            ple.norm_key,      ple.norm_query,
            ple.norm_conv,
        }) |ref| {
            if (!ref.isEmpty()) total += ref.byte_len;
        }
    }
    assert(total > 0);
    return total;
}

/// The bytes one rank's walk must account for under a **layer split**: its own
/// layers' tensors, the embedding row it gathers, a vocabulary band of the head,
/// and - on the last rank only - the final mixer.
///
/// This is the per-rank expectation the "all four ranks are equal" assumption
/// becomes once the ranks hold different layers. The deployment-level version
/// (every text tensor exactly once across the four, the embedding row on each)
/// is checked in `plan`, so a *pair* of ranks that swapped a layer between them
/// cannot pass both checks.
fn expectedRankBytesScoped(
    subject: *const manifest.Manifest,
    rank: u32,
    mtp: bool,
) u64 {
    assert(rank < rank_count);
    assert(subject.layers.len == placement.layer_count);

    const range = placement.layersOf(rank);
    var total: u64 = 0;
    // Gather-only, one row per token, so every rank reads it out of the same
    // mapping and no rank holds it on a device.
    total += subject.embed_tokens.byte_len;
    // The head is a vocabulary band on every rank (`effectiveSharding` keeps
    // its row split under a layer split); the final mixer is the last stage's.
    total += @divExact(subject.lm_head.byte_len, rank_count);
    if (rank == rank_count - 1) {
        const mixer = &subject.final_mixer;
        total += mixer.norm.byte_len + mixer.mix_down.byte_len +
            mixer.mix_up.byte_len;
        // The draft module is the last stage's whole (`walkMtp`), and the plan
        // walks it only when a draft depth was asked for.
        if (mtp) total += subject.total(.mtp).bytes;
    } else {
        assert(rank + 1 < rank_count);
    }
    for (subject.layers[range.first..range.last()]) |*layer| {
        total += layerTensorBytes(layer);
    }
    assert(total > 0);
    return total;
}

/// The whole deployment's bytes under a layer split: every text tensor once,
/// plus the embedding row on each of the four ranks.
fn expectedDeploymentBytesScoped(
    subject: *const manifest.Manifest,
    mtp: bool,
) u64 {
    assert(subject.layers.len == placement.layer_count);

    var layers: u64 = 0;
    for (subject.layers) |*layer| {
        layers += layerTensorBytes(layer);
    }
    const mixer = &subject.final_mixer;
    const deployment = @as(u64, rank_count) * subject.embed_tokens.byte_len +
        subject.lm_head.byte_len +
        mixer.norm.byte_len + mixer.mix_down.byte_len + mixer.mix_up.byte_len +
        layers + (if (mtp) subject.total(.mtp).bytes else 0);
    assert(deployment > 0);
    return deployment;
}

/// Every text tensor is on the device or in the mapping, exactly once, and the
/// split ones are a quarter on this rank.
fn checkCompleteness(
    accounting: *const Accounting,
    subject: *const manifest.Manifest,
    mode: placement.DenseMode,
    rank: u32,
    mtp: bool,
) !void {
    assert(accounting.tensors > 0);
    assert(accounting.device_bytes_all > 0);
    assert(rank < rank_count);

    // The manifest's totals are the checkpoint's dtypes. A converted rank holds
    // less, and how much less is exactly what the walk measured, so the
    // control is applied to the difference rather than dropped: an accounting
    // pass that converted a tensor but sized it as BF16 still fails here.
    // **Not both.** `expectedRankBytes` is the whole-model, equal-ranks rule and
    // it asserts the mode replicates its dense set; a layer split's expectation
    // is its own range's, so the whole-model form is never asked for one.
    const expected = (if (mode == .layer_split)
        expectedRankBytesScoped(subject, rank, mtp)
    else
        try expectedRankBytes(subject, mode, mtp)) - accounting.convertedBytesFreed();
    const actual = accounting.device_bytes_all + accounting.mapping_bytes;
    if (actual != expected) {
        std.debug.print(
            "shard: rank accounts for {d} B against {d} B expected\n",
            .{ actual, expected },
        );
        return ShardError.tensor_bytes_disagree;
    } else {
        assert(actual == expected);
    }
}

// --- the load list ----------------------------------------------------------

/// How the loader fills one extent: verbatim BF16 bytes, or the dense-E4M3
/// conversion of them. The tag travels with the extent because the copy is the
/// only place that can apply it, and adding the field is what lets a converted
/// tensor's device range be smaller than its source range.
pub const ExtentMode = enum(u32) {
    /// Copy `byte_len` bytes from the mapping to the same count on the device.
    raw = 0,
    /// Quantise each E4M3 row of the source into `slot_bytes - scales`, then
    /// write the per-row FP32 scales after them.
    e4m3 = 1,
    /// Quantise each row of the source into int8 codes and one FP32 scale per
    /// 32 contracted elements, codes first (`dense_int8.Resident`).
    q8 = 2,
    /// Quantise each row of the source into int8 codes and one **fp16** scale
    /// per 32 contracted elements, codes first (`hyper_hc8.Resident`).
    hc8 = 3,
};

/// One byte range this rank copies into its arena.
pub const Extent = struct {
    /// Which tensor, and which of its rows.
    ref: manifest.TensorRef,
    role: manifest.Role,
    layer: ?u32 = null,
    first_row: u64,
    rows: u64,
    /// Byte offset inside the rank's device arena.
    slot: u64,
    /// Bytes this extent's source range covers, i.e. the checkpoint's own.
    byte_len: u64,
    /// Bytes of `slot` it occupies on the device: `byte_len` for a raw extent,
    /// E4M3 codes plus FP32 scales for a converted one.
    slot_bytes: u64,
    /// Slab this extent belongs to; `no_slab` for the fixed region.
    slab: u32 = no_slab,
    /// Raw or converted; the copy switches on it.
    mode: ExtentMode = .raw,
};

const ExtentSink = struct {
    extents: std.ArrayList(Extent),
    /// The conversion whitelists; empty when every switch is off.
    members: Conversions = .{},
    /// Bytes of the region that cannot move, page-rounded: where slabs start.
    fixed_region_bytes: u64,
    slab_stride_bytes: u64,
    /// Which slabs are pinned and the arena slot each holds: the residency map
    /// the walk's extents are written against.
    hot: placement.HotSet,
    /// Hot slabs the walk has visited, so the caller can hold the walk to the
    /// set it was given.
    hot_seen: u32 = 0,
    /// Running offset inside the fixed region.
    fixed_cursor: u64 = 0,
    /// The slab the previous item belonged to, and its running offset.
    slab: u32 = no_slab,
    slab_cursor: u64 = 0,

    fn sink(self: *ExtentSink) Sink {
        assert(@intFromPtr(self) != 0);
        return .{ .user = @ptrCast(self), .add = add };
    }

    fn add(user: *anyopaque, item: Item) anyerror!void {
        const self: *ExtentSink = @ptrCast(@alignCast(user));
        const bytes = itemDeviceBytes(item, self.members);
        switch (item.storage) {
            .device_fixed => {
                const slot = std.mem.alignForward(
                    u64,
                    self.fixed_cursor,
                    alignment_bytes,
                );
                self.fixed_cursor = slot + bytes;
                try self.append(item, slot, no_slab);
            },
            .device_slab => {
                if (item.slab == no_slab) {
                    return ShardError.slab_layout_mismatch;
                } else {
                    assert(item.slab != no_slab);
                }
                const arena_slot = self.hot.slotOf(item.slab);
                if (arena_slot == placement.HotSet.no_slot) {
                    // Cold: the tier holds it in pinned host memory, so the
                    // device arena has no slot for it.
                    return;
                } else {
                    assert(arena_slot < self.hot.count());
                }
                if (item.slab != self.slab) {
                    try self.openSlab(item.slab);
                } else {
                    assert(item.slab == self.slab);
                }
                const base = self.fixed_region_bytes +
                    @as(u64, arena_slot) * self.slab_stride_bytes;
                const slot = std.mem.alignForward(
                    u64,
                    base + self.slab_cursor,
                    alignment_bytes,
                );
                self.slab_cursor = slot + bytes - base;
                assert(self.slab_cursor <= self.slab_stride_bytes);
                try self.append(item, slot, item.slab);
            },
            .mapping => {
                // Gathered from the mapping: not an extent.
            },
        }
    }

    /// Starts a new slab; the walk visits slabs in ascending order, which is
    /// the order `placement.demandHotSet` keeps the pinned set in.
    fn openSlab(self: *ExtentSink, slab: u32) !void {
        assert(slab != no_slab);
        assert(self.hot.slotOf(slab) != placement.HotSet.no_slot);

        if (self.slab != no_slab and slab <= self.slab) {
            return ShardError.extent_out_of_order;
        } else {
            assert(self.slab == no_slab or slab > self.slab);
        }
        self.slab = slab;
        self.slab_cursor = 0;
        // One pinned **slab**, not one of its twelve tensor records: the count
        // is held against the residency map's own.
        self.hot_seen += 1;
    }

    fn append(self: *ExtentSink, item: Item, slot: u64, slab: u32) !void {
        assert(item.rows > 0);
        assert(slot % alignment_bytes == 0);

        const converted = itemConverted(item, self.members);
        const slot_bytes = itemDeviceBytes(item, self.members);
        const mode = if (converted) mode: {
            break :mode convertedMode(self.members, item.ref, item.rows) orelse
                return ShardError.slab_layout_mismatch;
        } else ExtentMode.raw;
        try self.extents.append(.{
            .ref = item.ref,
            .role = item.role,
            .layer = item.layer,
            .first_row = item.first_row,
            .rows = item.rows,
            .slot = slot,
            .byte_len = itemBytes(item),
            .slot_bytes = slot_bytes,
            .slab = slab,
            .mode = mode,
        });
    }
};

/// Builds one rank's load list: the fixed region, then the hot slabs.
fn collectExtents(
    allocator: std.mem.Allocator,
    subject: *const manifest.Manifest,
    rank: u32,
    accounting: *const Accounting,
    slab_bytes_total: u64,
    hot: placement.HotSet,
    mode: placement.DenseMode,
    mtp: bool,
    conversions: Conversions,
) ![]Extent {
    assert(rank < rank_count);
    assert(hot.count() <= accounting.slab_count);

    var collector = ExtentSink{
        .extents = std.ArrayList(Extent).init(allocator),
        .members = conversions,
        .fixed_region_bytes = std.mem.alignForward(
            u64,
            accounting.fixed_bytes + accounting.fixed_padding_bytes,
            placement.page_bytes,
        ),
        .slab_stride_bytes = placement.slabStrideBytes(slab_bytes_total),
        .hot = hot,
    };
    errdefer collector.extents.deinit();
    try walkRank(subject, rank, mode, mtp, collector.sink());
    // The fixed region holds exactly the bytes the accounting pass summed, plus
    // the padding between tensors.
    assert(collector.fixed_cursor <= collector.fixed_region_bytes);
    // Every pinned slab was visited exactly once, whatever order the set is in.
    assert(collector.hot_seen == hot.count());
    if (hot.count() > 0) {
        assert(collector.slab != no_slab);
    }
    return collector.extents.toOwnedSlice();
}

// --- the plan ---------------------------------------------------------------

/// One rank's shard: what it opens, where it goes, and how much is left over.
pub const RankShard = struct {
    rank: u32,
    accounting: Accounting,
    /// The measured-VRAM decision, from the same rule the planned table uses.
    placement: placement.RankPlacement,
    extents: []Extent,
    /// Bytes of the device arena: the fixed region plus the hot slabs, then
    /// the state region the placement reserved.
    arena_bytes: u64,
    /// First byte of the arena the weights do not occupy: where the KV and
    /// recurrent state buffers are carved from. The placement's own record is
    /// what sized it (`RankPlacement.kv_bytes + state_bytes`), so the arena and
    /// the reservation cannot drift: `arena_bytes - state_offset` is exactly
    /// those two fields.
    state_offset: u64,
    /// Reserved KV bytes at the carved dtype: `placement.kvBytesPerRank`.
    kv_bytes: u64,
    /// Reserved per-sequence state bytes, `placement.stateBytesPerRank(context)`.
    state_bytes: u64,
    /// Bytes of that reservation the arena actually carries: all of it. The
    /// placement chose the hot set with the forward's workspace already paid,
    /// so nothing is trimmed here; the state carve takes its size from this
    /// number, never from a formula of its own.
    reserved_bytes: u64,
    /// Bytes actually copied into it; the difference from `arena_bytes` is
    /// alignment padding.
    resident_bytes: u64,
    /// **The residency map**: which slabs this rank pins and which arena slot
    /// each holds. `placement.hot_slab_count` is `hot.count()`; the two are the
    /// same number stated once (`placeMeasured` sized the arena with it).
    hot: placement.HotSet,

    pub fn free(self: *RankShard, allocator: std.mem.Allocator) void {
        assert(self.rank < rank_count);
        allocator.free(self.extents);
        self.extents = &.{};
        self.hot.deinit(allocator);
    }
};

/// Every rank's shard, plus the checkpoint totals the report prints.
pub const Shards = struct {
    ranks: [rank_count]RankShard,
    /// One rank's device set: one copy of every text tensor the engine holds on
    /// a device in TP mode, plus the three extra dense copies replica mode
    /// puts on every rank. Hot or cold, the slabs are counted whole.
    device_bytes_checkpoint: u64,
    /// One copy of every gather-only tensor, shared by every rank's mapping.
    mapping_bytes_checkpoint: u64,
    /// Bytes the engine does not load (MTP head, vision tower).
    deferred_bytes: u64,
    /// Bytes of the checkpoint's tensor payload.
    tensor_bytes: u64,
    /// The shipped expert slab against the planned one: the difference the tier
    /// has to absorb.
    slab_bytes: u64,
    slab_bytes_planned: u64,
    slab_stride_bytes: u64,
    slab_count: u32,
    context_tokens: u32,
    /// The dense placement this plan was sized for. Every rank's shard, the
    /// extents and the loaded model's views follow it.
    mode: placement.DenseMode,
    /// Whether the plan chose a hot set smaller than the VRAM holds, i.e.
    /// whether the arena gave bytes back. `model/loaded.zig`'s `openTier`
    /// gives exactly those bytes to the fetch pool; `false` is the pre-split
    /// shape (`INFERNO_HOT_SLABS=0`), where the pool keeps its old cap.
    hot_split: bool,
    /// Whether the draft (MTP) module was walked (`INFERNO_MTP_K > 0`). The
    /// binder reads the plan's own answer rather than the environment a second
    /// time: a walk and a bind that disagreed about the module would shift
    /// every extent after it.
    mtp: bool,

    pub fn free(self: *Shards, allocator: std.mem.Allocator) void {
        assert(self.ranks.len == rank_count);
        for (&self.ranks) |*rank| {
            rank.free(allocator);
        }
    }
};

/// Sizes every rank from the checkpoint's own bytes and that rank's measured
/// free VRAM. Refuses, rather than degrades, when the fixed set cannot fit.
pub fn plan(
    allocator: std.mem.Allocator,
    loaded: *const manifest.Loaded,
    vrams: [rank_count]u64,
    modules: [rank_count]u64,
    context_tokens: u32,
    mode: placement.DenseMode,
) !*Shards {
    assert(loaded.files.len > 0);
    assert(context_tokens > 0);
    assert(@intFromEnum(mode) <= @intFromEnum(placement.DenseMode.layer_split));

    const subject = &loaded.manifest;
    // **Which layers each rank owns is a placement decision, and it is made
    // before anything is sized.** The two tables place different weights on
    // different cards, so this is read first and stated at load: the walk, the
    // state carve, the arena and the expert tier all read it through
    // `placement.layersOf`.
    const ranges = try placement.selectSplitRanges();
    if (mode == .layer_split) {
        const table = placement.splitRangesOf(ranges);
        std.debug.print(
            "shard plan: layer ranges {s}: {d}/{d}/{d}/{d} layers by rank " ++
                "(INFERNO_SPLIT_RANGES=balanced|even, or a,b,c boundaries " ++
                "of which basalt's 9,21,35 is 9/12/14/13)\n",
            .{
                @tagName(ranges),
                table[0].count,
                table[1].count,
                table[2].count,
                table[3].count,
            },
        );
    }
    const mtp = placement.mtpEnabled() catch return ShardError.MtpKInvalid;
    const hot_request = try hotSlabRequest();
    const hot_policy = try hotPolicyRequest();
    if (hot_policy == .demand and hot_request != .preferred) {
        // Two owners of one count: the operator named a hot set and a policy
        // that derives one. Refuse rather than pick.
        std.debug.print(
            "shard plan: INFERNO_HOT_POLICY=demand derives the hot set, so it " ++
                "cannot be combined with INFERNO_HOT_SLABS\n",
            .{},
        );
        return ShardError.HotPolicyInvalid;
    } else {
        assert(hot_policy == .even or hot_request == .preferred);
    }
    if (hotRequestAboveRoute(hot_request)) {
        // One token's route is the hot set's ceiling and the pool's floor: a
        // wider hot set is bought out of the fetch pool, and the arms that
        // measured it are 9.4x the thrash for no residency the router reads.
        // Refuse by name rather than clamp, so a sweep cannot silently run a
        // count nobody asked for.
        std.debug.print(
            "shard plan: INFERNO_HOT_SLABS={d} is above the hot set's ceiling, " ++
                "one token's route of {d} slabs (top_k {d} x {d} layers); " ++
                "every slab above it comes out of the fetch pool. Sweep " ++
                "downward, or use INFERNO_HOT_POLICY=demand to pin the set " ++
                "the router actually reads\n",
            .{
                hot_request.exact,
                placement.hot_slab_preferred,
                placement.num_experts_per_tok,
                placement.layer_count,
            },
        );
        return ShardError.HotSlabOverrideAboveRoute;
    }
    const chunk_request = try chunkRequest();
    const micro_batch_request = try microBatchRequest();
    const hop_depth = try hopDepthRequest();
    // **The block-checkpoint budget is read once for the run, like the hop
    // depth.** `INFERNO_CHECKPOINTS=N` is N shadow sets a rank, charged as room
    // beside the arena so the expert pool is sized *after* the return points
    // the prefix cache will spend, instead of being handed the card and then
    // starving them (W6-MTP1 §4.3). Unset is 0 and the plan before it.
    const checkpoints = placement.checkpointsRequested() catch
        return ShardError.CheckpointsInvalid;
    if (checkpoints > 0) {
        std.debug.print(
            "shard plan: INFERNO_CHECKPOINTS={d} reserves {d} block-checkpoint " ++
                "shadow set(s) a rank beside the arena, before the expert pool " ++
                "is sized\n",
            .{ checkpoints, checkpoints },
        );
    } else {
        assert(checkpoints == 0);
    }
    // **The VRAM reserve is read once for the run and stated at load.** It is
    // bytes of every card the plan is never told about, so the placement, the
    // state carve and the pool are all sized against `free - reserve`; a plan
    // that spent the last byte of the card is what took GPU1 down on
    // 2026-11-24 (`placement.vram_reserve_default_mib`).
    const vram_reserve = try placement.vramReserveBytes();
    std.debug.print(
        "shard plan: VRAM reserve {d} B a rank ({d} MiB from " ++
            "INFERNO_VRAM_RESERVE_MIB, 320 by default, the peer engine's " ++
            "figure); no rank plans past free - reserve\n",
        .{ vram_reserve, vram_reserve / (1 << 20) },
    );
    // The width is printed at load whether it was derived or pinned: the arena
    // bytes, the chunk and the reason are one statement, so a number in a
    // report can always be traced to the arm that produced it.
    if (chunk_request == 0) {
        std.debug.print(
            "shard plan: the chunk is derived from each rank's room, capped " ++
                "at the {d}-token measured optimum (ceiling {d}); " ++
                "INFERNO_CHUNK_TOKENS=N pins it\n",
            .{ placement.chunk_tokens_optimum, placement.chunk_tokens_max() },
        );
    } else {
        std.debug.print(
            "shard plan: INFERNO_CHUNK_TOKENS={d} pins the chunk (ceiling {d})\n",
            .{ chunk_request, placement.chunk_tokens_max() },
        );
    }
    if (micro_batch_request == 0) {
        std.debug.print(
            "shard plan: one forward walk covers the whole chunk, so the arena " ++
                "is the chunk's; INFERNO_MICRO_BATCH=N sizes it to an N-token " ++
                "walk instead (the chunk keeps its meaning)\n",
            .{},
        );
    } else {
        std.debug.print(
            "shard plan: INFERNO_MICRO_BATCH={d} sizes the forward arena to a " ++
                "{d}-token walk\n",
            .{ micro_batch_request, micro_batch_request },
        );
    }
    // **The hop ring is VRAM, so it is stated at load like the chunk is.** A
    // layer split's pipeline is as deep as its ring is long, and the ring is
    // paid for out of the same free VRAM the expert pool comes from: the number
    // is printed with the trade beside it rather than left to be inferred from
    // a smaller pool.
    if (hop_depth == 1) {
        std.debug.print(
            "shard plan: the layer split's hop ring is one slot, so the producer " ++
                "waits for each slice's copy before writing the next; " ++
                "INFERNO_HOP_DEPTH=N sizes it to N slots\n",
            .{},
        );
    } else {
        std.debug.print(
            "shard plan: INFERNO_HOP_DEPTH={d} - the layer split's producer may fill " ++
                "{d} slice(s) before waiting for a copy, at {d} extra residual " ++
                "buffer(s) per rank taken from the state reservation before the " ++
                "expert pool is sized (the per-rank line states the bytes)\n",
            .{ hop_depth, hop_depth, hop_depth - 1 },
        );
    }
    const hot_split = switch (hot_request) {
        .auto => false,
        .preferred, .exact => true,
    };
    if (hot_split) {
        switch (hot_request) {
            .exact => |hot| std.debug.print(
                "shard plan: INFERNO_HOT_SLABS={d} fixes the hot set (sweep override)\n",
                .{hot},
            ),
            .preferred => std.debug.print(
                "shard plan: the split reserves one token's route ({d} slabs) for " ++
                    "the fetch pool first and then up to one route ({d}) hot; a " ++
                    "card that holds less than both keeps a {d}th hot and the " ++
                    "pool the rest\n",
                .{
                    placement.hot_slab_preferred,
                    placement.hot_slab_preferred,
                    placement.hot_share_divisor,
                },
            ),
            .auto => unreachable,
        }
    } else {
        std.debug.print(
            "shard plan: INFERNO_HOT_SLABS=0 keeps every slab that fits hot " ++
                "(the pre-split shape)\n",
            .{},
        );
    }
    // **The demand policy's input is a profile, read once per rank before
    // anything is sized.** Its count is an argument to `placeMeasured`, so it
    // cannot be derived after the arena exists.
    var demands: [rank_count]?DemandRank = @splat(null);
    defer for (&demands) |*entry| {
        if (entry.*) |measured| allocator.free(measured.mass);
        entry.* = null;
    };
    if (hot_policy == .demand) {
        const prefix = std.posix.getenv(route_profile.variable) orelse {
            std.debug.print(
                "shard plan: INFERNO_HOT_POLICY=demand needs " ++
                    "INFERNO_ROUTE_PROFILE to name the measurement's files\n",
                .{},
            );
            return ShardError.HotPolicyInvalid;
        };
        if (prefix.len == 0) {
            std.debug.print(
                "shard plan: INFERNO_ROUTE_PROFILE is empty; the demand policy " ++
                    "needs a path\n",
                .{},
            );
            return ShardError.HotPolicyInvalid;
        } else {
            assert(prefix.len > 0);
        }
        for (0..rank_count) |index| {
            const measured = try demandFor(allocator, mode, @intCast(index), prefix);
            assert(measured.mass.len == placement.expertSlabsPerRankFor(
                mode,
                placement.layersOf(@intCast(index)),
            ));
            std.debug.print(
                "shard plan: demand policy rank {d}: {d} route entries over {d} " ++
                    "forward(s) of {s}, covering {d} % of them takes {d} slabs\n",
                .{
                    index,
                    measured.entries,
                    measured.forwards,
                    prefix,
                    placement.hot_mass_share,
                    measured.hot,
                },
            );
            demands[index] = measured;
        }
    } else {
        assert(hot_policy == .even);
    }
    const self = try allocator.create(Shards);
    errdefer allocator.destroy(self);
    self.* = .{
        .ranks = undefined,
        .device_bytes_checkpoint = 0,
        .mapping_bytes_checkpoint = 0,
        .deferred_bytes = subject.total(.deferred).bytes,
        .tensor_bytes = loaded.tensorBytesTotal(),
        .slab_bytes = try slabBytes(subject),
        .slab_bytes_planned = placement.expertSlabBytes(),
        .slab_stride_bytes = 0,
        .slab_count = 0,
        .context_tokens = context_tokens,
        .mode = mode,
        .hot_split = hot_split,
        .mtp = mtp,
    };
    var ready: u32 = 0;
    errdefer for (self.ranks[0..ready]) |*rank| rank.free(allocator);
    for (modules, 0..) |module_bytes, index| {
        std.debug.print(
            "shard plan: rank {d} vram {d} B, modules {d} B\n",
            .{ index, vrams[index], module_bytes },
        );
    }
    for (0..rank_count) |index| {
        self.ranks[index] = try planRank(
            allocator,
            subject,
            @intCast(index),
            vrams[index],
            vram_reserve,
            modules[index],
            context_tokens,
            self.slab_bytes,
            mode,
            mtp and placement.rankHoldsDraft(mode, @intCast(index)),
            hot_request,
            demands[index],
            chunk_request,
            micro_batch_request,
            hop_depth,
            checkpoints,
        );
        // The depth's own price, per rank, in the unit the pool is spent in.
        if (hop_depth > 1) {
            const layout = placement.CombineLayout.forMode(mode);
            const walk = self.ranks[index].placement.micro_batch_tokens;
            const ring = placement.hopRingBytes(layout, walk, hop_depth);
            const stride = placement.slabStrideBytes(self.slab_bytes);
            std.debug.print(
                "shard plan: rank {d} hop ring {d} slot(s) = {d} B of the state " ++
                    "reservation at the {d}-token walk, i.e. {d} slabs of the fetch " ++
                    "pool not spent on experts\n",
                .{ index, hop_depth, ring, walk, ring / stride },
            );
        }
        ready += 1;
    }
    assert(ready == rank_count);
    if (mode == .layer_split) {
        // **The equal-ranks assumption is false by construction here**, so the
        // check moves rather than disappears: each rank was held to its own
        // range's expectation in `account`, and the deployment is held to the
        // whole model - every text tensor accounted for **exactly once across
        // the four ranks**, with the gather-only embedding row on each. A pair of
        // ranks that swapped a layer between them fails both.
        var total: u64 = 0;
        var slabs: u64 = 0;
        for (&self.ranks) |*rank| {
            total += rank.accounting.device_bytes_all +
                rank.accounting.mapping_bytes +
                rank.accounting.convertedBytesFreed();
            slabs += rank.accounting.slab_count;
            try checkCompleteness(
                &rank.accounting,
                subject,
                mode,
                rank.rank,
                mtp and placement.rankHoldsDraft(mode, rank.rank),
            );
        }
        const expected = expectedDeploymentBytesScoped(subject, mtp);
        if (total != expected) {
            std.debug.print(
                "shard: the four ranks account for {d} B against {d} B of " ++
                    "text in the checkpoint\n",
                .{ total, expected },
            );
            return ShardError.rank_bytes_disagree;
        } else {
            assert(total == expected);
        }
        // The slab addresses are this rank's own layers, so the count is the
        // shard's `12 x 512 == 48 x 128` and nothing sized from it moves.
        assert(slabs == @as(u64, rank_count) * placement.expert_slabs_per_rank);
        // No single rank is a checkpoint total; the report says so by printing
        // the range instead.
        self.device_bytes_checkpoint = self.ranks[0].accounting.device_bytes_all;
        self.mapping_bytes_checkpoint = self.ranks[0].accounting.mapping_bytes;
        self.slab_count = @intCast(slabs / rank_count);
    } else {
        const first = self.ranks[0].accounting;
        for (&self.ranks, 0..) |*rank, index| {
            if (rank.accounting.device_bytes_all != first.device_bytes_all or
                rank.accounting.mapping_bytes != first.mapping_bytes)
            {
                std.debug.print(
                    "shard: rank {d} accounts for a different checkpoint total\n",
                    .{index},
                );
                return ShardError.rank_bytes_disagree;
            } else {
                assert(rank.accounting.slab_count == first.slab_count);
            }
        }
        self.device_bytes_checkpoint = first.device_bytes_all;
        self.mapping_bytes_checkpoint = first.mapping_bytes;
        self.slab_count = first.slab_count;
    }
    self.slab_stride_bytes = placement.slabStrideBytes(self.slab_bytes);
    return self;
}

/// The hot-set request `shard.plan` was given: the policy default, an exact
/// count, or the pre-split shape.
const HotRequest = union(enum) {
    /// No `INFERNO_HOT_SLABS`: `placement.hot_slab_preferred` slabs, clamped to
    /// what the measured VRAM holds, and the pool takes the rest.
    preferred,
    /// `INFERNO_HOT_SLABS=N`: exactly N hot slabs, refused if N does not fit
    /// (`hot_slab_count_too_large`). A measurement input.
    exact: u32,
    /// `INFERNO_HOT_SLABS=0`: every slab that fits stays hot and the pool keeps
    /// its one-route cap — the shape before lane Q, kept as the control.
    auto,
};

/// `INFERNO_HOT_SLABS`: the split's one operator-facing input. Unset is the
/// policy, `0` is the pre-split shape, and `N` is an exact hot count for a
/// measurement. A malformed value is a refusal, never a silent default.
fn hotSlabRequest() ShardError!HotRequest {
    const text = std.posix.getenv("INFERNO_HOT_SLABS") orelse
        return .preferred;
    const value = std.fmt.parseInt(u32, text, 10) catch
        return ShardError.HotSlabOverrideInvalid;
    if (value == 0) return .auto;
    return .{ .exact = value };
}

/// Whether an exact `INFERNO_HOT_SLABS` count is **above the hot set's
/// ceiling**, one token's route across the layers
/// (`placement.hot_slab_preferred`, 480 on this checkpoint and independent of
/// the deployment). `preferred` and `auto` are the two shapes the policy itself
/// produces and are never above it.
///
/// **Why this is a refusal and not a clamp.** A hot slab is residency a route
/// reads; a slab above one route's worth is residency nothing asks for, and it
/// is bought out of the fetch pool — the same bytes, on the same card. What
/// that costs is measured, not argued (`.agents/tasks/residency-distribution.md`
/// §2, `.agents/tasks/hot-slabs-refusal.md` §1: 16,384-token chunk, walk 1,024,
/// four-card layer split): rank 2's cold fetches a forward are **2,748** at the
/// ceiling, **2,753** at `INFERNO_HOT_SLABS=600` (neutral - the twenty extra
/// slabs buy nothing) and **25,940** at `1,235`, where rank 2's MoE lap is
/// 12,457.9 ms of a 16,322.4 ms forward and rank 3's forward reaches 18,308 ms
/// with 11,602 ms of hop wait. A hot set 2.6x wider than the route that reads it
/// is 9.4x the thrash. The same two arms **aborted at teardown** in that lane's
/// tree (`exec.Model.release`); on this tree they do not (both reach their
/// report), so the abort is not reproducible here and this refusal is the
/// landmine's removal rather than a diagnosis of it: the knob stops accepting a
/// count whose own measurement is already no better than the ceiling's.
fn hotRequestAboveRoute(request: HotRequest) bool {
    return switch (request) {
        .exact => |count| count > placement.hot_slab_preferred,
        .preferred, .auto => false,
    };
}

/// `INFERNO_CHUNK_TOKENS`: the forward's width, when a measurement needs to pin
/// it.
///
/// Unset (or `0`) is the load path's own derivation — the room the card affords,
/// capped at `placement.chunk_tokens_optimum`, which is the shipped default —
/// and `N` is that chunk exactly, refused above `placement.chunk_tokens_max()`.
/// It exists because the chunk curve (`448, 1,024, 4,096`) is what the optimum
/// rests on: re-testing it must not need an edit to the planner, and the
/// control arm has to be one variable away. A malformed value is a refusal,
/// never a silent default.
/// `INFERNO_HOP_DEPTH`: slots in the layer split's hop ring, i.e. how many slices
/// the producer may run ahead of the consumer.
///
/// Unset (or `1`) is the single-buffer hop: the producer publishes a slice's
/// residual out of its working buffer and may not write it again until that slice
/// has been copied, which is what bounds the pipeline to one slice of lookahead.
/// `N` is a ring of `N` residual buffers per rank — the depth the four-stage
/// pipeline needs, at `N - 1` extra buffers out of the state reservation.
///
/// It exists for the same reason `INFERNO_MICRO_BATCH` does: the depth curve is
/// the measurement this lever rests on, so trying a depth must be one variable
/// away and not an edit to the planner. A malformed value, or one above
/// `placement.hop_depth_max`, is a refusal and never a clamp — the slot index is
/// `slice % depth` on both sides of every edge, so two ranks disagreeing about it
/// would read each other's slices.
fn hopDepthRequest() !u32 {
    const text = std.posix.getenv("INFERNO_HOP_DEPTH") orelse return 2;
    const value = std.fmt.parseInt(u32, text, 10) catch
        return error.HopDepthOverrideInvalid;
    if (value == 0 or value > placement.hop_depth_max) {
        return error.HopDepthOverrideInvalid;
    } else {
        assert(value >= 1 and value <= placement.hop_depth_max);
    }
    return value;
}

fn chunkRequest() !u32 {
    const text = std.posix.getenv("INFERNO_CHUNK_TOKENS") orelse return 0;
    const value = std.fmt.parseInt(u32, text, 10) catch
        return error.ChunkOverrideInvalid;
    return value;
}

/// `INFERNO_MICRO_BATCH`: how many tokens one forward **walk** covers.
///
/// Unset is `default_micro_batch_tokens` = 2,048 (the measured optimum of walk
/// 4,096 / 2,048 / 1,024 on the 2026-12-15 tree: 5,462.556 / 4,805.787 /
/// 4,993.635 ms at the balanced split). `0` walks the whole chunk, which is the shape every plan before
/// the micro-batched arena had and is still the default: the arena is then
/// `forwardBufferBytesAt(chunk)`. `N` sizes the arena — and the state
/// reservation — to a walk of `N` tokens and leaves the chunk alone: the KV
/// append, the mRoPE row and the GDN recurrence read `State.length`, so the
/// chunk's own meaning does not move (see `placement.walkTokens`). A value above
/// the chunk walks the chunk; a value below the head's logits window is refused
/// by `placement.microBatchFor`, because the head runs over the final walk.
///
/// It exists because the arena's per-token term (~401 KB with the GDN chain
/// claimed) is the largest single item on the card's forward budget: 6.65 GB at a
/// 16,384-token chunk against 1.74 GB for a 4,096-token walk (9.95 GB and 2.96 GB
/// before `forward_arena.alias_lifetimes` was turned on), and every byte of the
/// difference is expert residency (`DESIGN-layer-split.md` §6, PLAN v2
/// item 2).
pub const default_micro_batch_tokens: u32 = 2048;

fn microBatchRequest() !u32 {
    const text = std.posix.getenv("INFERNO_MICRO_BATCH") orelse return default_micro_batch_tokens;
    const value = std.fmt.parseInt(u32, text, 10) catch
        return error.MicroBatchOverrideInvalid;
    return value;
}

/// `INFERNO_HOT_POLICY`: how each rank's pinned hot set is chosen.
///
/// Unset (or `even`) is the walk's order, which is every number this tree has
/// measured so far. `demand` reads a profile written by a previous run
/// (`INFERNO_ROUTE_PROFILE`) and pins the slabs the router actually selected,
/// with the count derived from that measurement (`placement.demandHotCount`).
/// A malformed value is a refusal, and asking for `demand` beside
/// `INFERNO_HOT_SLABS` is refused too: two policies for one count is one too
/// many, and silently preferring either would make a wall unattributeable.
fn hotPolicyRequest() !placement.HotPolicy {
    const text = std.posix.getenv("INFERNO_HOT_POLICY") orelse return .even;
    if (std.mem.eql(u8, text, "even")) {
        return .even;
    } else if (std.mem.eql(u8, text, "demand")) {
        return .demand;
    } else {
        return error.HotPolicyInvalid;
    }
}

/// One rank's measured route mass and the pin it asks for. Built once, before
/// any rank is sized, because the count is an input to `placeMeasured`.
const DemandRank = struct {
    /// Route entries per slab of this rank: `expertSlabsPerRankFor` entries,
    /// which is 6,144 only when the stage owns twelve layers.
    mass: []const u32,
    /// The pinned count the profile asks for, before the card clamps it.
    hot: u32,
    /// Entries the profile recorded for this rank and the forwards it covered:
    /// what the pin was derived from, printed at load.
    entries: u64,
    forwards: u32,
};

/// Reads `<prefix>.rank<rank>` and turns its global (layer, expert) counts into
/// this rank's own slab numbering.
///
/// A count against a pair this rank does not own is `RouteProfileMismatch`, not
/// a skipped row: it means the profile came from another deployment, whose
/// numbering is a different map onto the same cards.
fn demandFor(
    allocator: std.mem.Allocator,
    mode: placement.DenseMode,
    rank: u32,
    prefix: []const u8,
) !DemandRank {
    assert(prefix.len > 0);
    assert(rank < rank_count);

    var measured = route_profile.load(allocator, prefix, rank) catch |err| switch (err) {
        error.RouteProfileMissing => {
            std.debug.print(
                "shard plan: INFERNO_HOT_POLICY=demand has no profile at " ++
                    "{s}.rank{d} - write one with INFERNO_ROUTE_PROFILE on a " ++
                    "forward first\n",
                .{ prefix, rank },
            );
            return ShardError.HotPolicyInvalid;
        },
        else => return err,
    };
    defer measured.deinit(allocator);
    // This rank's own slab space, not the twelve-layer constant: the array is
    // indexed by slab, so an uneven split needs 7,168 entries on a fourteen-layer
    // stage and a 6,144-entry array is a refusal (or, worse, a misindexed one).
    const mass = try allocator.alloc(
        u32,
        placement.expertSlabsPerRankFor(mode, placement.layersOf(rank)),
    );
    errdefer allocator.free(mass);
    @memset(mass, 0);
    for (measured.counts, 0..) |count, index| {
        if (count == 0) continue;
        const layer: u32 = @intCast(index / placement.experts_total);
        const expert: u32 = @intCast(index % placement.experts_total);
        const slab = placement.slabOfExpert(mode, rank, layer, expert) orelse {
            std.debug.print(
                "shard plan: the profile routes layer {d} expert {d}, which " ++
                    "rank {d} does not hold in {s} mode\n",
                .{ layer, expert, rank, @tagName(mode) },
            );
            return ShardError.RouteProfileMismatch;
        };
        assert(slab < mass.len);
        mass[slab] = count;
    }
    const hot = try placement.demandHotCount(
        allocator,
        mass,
        placement.hot_mass_share,
    );
    return .{
        .mass = mass,
        .hot = hot,
        .entries = measured.entries(),
        .forwards = measured.forwards,
    };
}

/// The residency map one rank loads with: the walk's order under `even`, the
/// measured mass under `demand`. `hot` is the count the placement decided on, so
/// a set that cannot fill it is a refusal rather than a shower of assertions.
fn hotSetFor(
    allocator: std.mem.Allocator,
    rank: u32,
    hot: u32,
    demand: ?DemandRank,
    slab_count: u32,
) !placement.HotSet {
    assert(rank < rank_count);
    assert(hot > 0);
    // **The map spans this rank's own slab space** (`expertSlabsPerRankFor`),
    // not the twelve-layer constant: a stage that owns fourteen layers has 7,168
    // slabs, and a map stopped at 6,144 can never hold its last two layers hot,
    // which is a residency policy silently refusing to serve a third of them.
    assert(slab_count >= hot);

    const set = if (demand) |measured|
        try placement.demandHotSet(allocator, measured.mass, hot)
    else
        try placement.evenHotSet(
            allocator,
            slab_count,
            hot,
        );
    if (set.count() != hot) {
        set.deinit(allocator);
        std.debug.print(
            "shard plan: rank {d} pins {d} slabs but the profile records route " ++
                "mass for {d} - the hot region would hold experts nothing routed\n",
            .{ rank, hot, set.count() },
        );
        return ShardError.RouteProfileTooSparse;
    } else {
        assert(set.count() == hot);
    }
    return set;
}

/// Sizes one rank: account, then let the placement decide hot against cold.
fn planRank(
    allocator: std.mem.Allocator,
    subject: *const manifest.Manifest,
    rank: u32,
    vram_bytes: u64,
    reserve_bytes: u64,
    modules_bytes: u64,
    context_tokens: u32,
    slab_bytes_total: u64,
    mode: placement.DenseMode,
    mtp: bool,
    hot_request: HotRequest,
    demand: ?DemandRank,
    chunk_request: u32,
    micro_batch_request: u32,
    hop_depth: u32,
    checkpoints: u32,
) !RankShard {
    assert(rank < rank_count);
    assert(vram_bytes > 0);
    assert(modules_bytes > 0);

    // The whitelist is built once per rank from the same manifest the walk
    // reads, and only when the switch asks for it: with `INFERNO_DENSE_FP8`
    // unset the accounting, the extents and the arena bytes are the BF16 ones,
    // byte for byte, because the list below is null.
    var whitelist = dense_fp8.MemberList{};
    var hc8_whitelist = hyper_hc8.MemberList{};
    const members = Conversions{
        .dense = if (dense_fp8.enabled()) blk: {
            whitelist = try dense_fp8.collect(subject);
            break :blk whitelist.items();
        } else null,
        // The hc8 hyper mix set is its own whitelist and its own switch, and
        // the switch is a mode: `down`, `up` or both halves.
        .hc8 = if (try hyper_hc8.enabled()) blk: {
            hc8_whitelist = try hyper_hc8.collect(subject);
            break :blk hc8_whitelist.items();
        } else null,
    };

    const accounting = try account(subject, rank, mode, mtp, members);
    // The fixed region holds each tensor's slot rounded to `alignment_bytes`
    // (what `ExtentSink` writes) and starts on a page boundary: that rounding is
    // VRAM the placement has to leave free just like the forward's workspace,
    // so both are handed to it and the hot set is sized with them already paid.
    const fixed_padded = accounting.fixed_bytes +
        accounting.fixed_padding_bytes;
    assert(fixed_padded == accounting.fixed_cursor);
    const fixed_region = std.mem.alignForward(
        u64,
        fixed_padded,
        placement.page_bytes,
    );
    const page_pad = fixed_region - fixed_padded;
    const record = try placement.placeMeasured(.{
        .vram_bytes = vram_bytes,
        .reserve_bytes = reserve_bytes,
        .fixed_bytes = fixed_padded,
        .slab_bytes = slab_bytes_total,
        .slab_count = accounting.slab_count,
        .context_tokens = context_tokens,
        // The workspace's **base**: the 88 MiB measured at a 66-token forward.
        // `placeMeasured` adds the PLE block's growth at whatever chunk the
        // rank's free VRAM derives, so this term and the chunk are decided
        // together instead of the chunk being asked to fit a frozen constant.
        .workspace_bytes = workspace_bytes + page_pad,
        .modules_bytes = modules_bytes,
        .layout = placement.CombineLayout.forMode(mode),
        .hot_slab_count = switch (hot_request) {
            .preferred => 0,
            .exact => |hot| hot,
            .auto => 0,
        },
        .preferred_hot_slab_count = switch (hot_request) {
            // The demand policy names its own count - the measurement's answer
            // to "how many slabs carry this rank's routes" - and the card still
            // clamps it (`policyHotSlabs`).
            .preferred => if (demand) |measured|
                measured.hot
            else
                placement.hot_slab_preferred,
            .exact, .auto => 0,
        },
        // A pinned chunk is a measurement arm, so it is taken as given (only
        // the PLE block's capacity ceiling can refuse it); 0 is the derivation
        // capped at the measured optimum.
        .chunk_tokens = chunk_request,
        // A pinned micro-batch sizes the arena to the walk. 0 is the chunk,
        // i.e. one walk per forward.
        .micro_batch_tokens = micro_batch_request,
        // **The range is what a layer split divides.** Every other mode sizes
        // itself for the whole model (the same arithmetic as before, byte for
        // byte), and a layer split sizes itself for the layers it owns: its KV
        // and its layer schedule's state are a quarter, while the mRoPE tables
        // and the forward arena are not divided at all.
        .range = if (mode == .layer_split)
            placement.layersOf(rank)
        else
            placement.whole_range,
        // **The hop ring is the pipeline's depth, and the reservation pays for
        // it.** `INFERNO_HOP_DEPTH` defaults to 1, which is the single-buffer hop
        // every deployment but a pipelined layer split runs at and costs nothing;
        // `N` puts `N - 1` more residual buffers per rank into the state
        // reservation, so `placeMeasured` sizes the expert pool *after* them and
        // the depth shows up as slabs rather than as a silently larger arena.
        .hop_depth = hop_depth,
        // The draft module's state is this rank's exactly when the walk emitted
        // the module here (`placement.rankHoldsDraft`).
        .mtp = mtp,
        // The block-checkpoint shadows the prefix cache will hold: room beside
        // the arena, so the tier's pool cannot eat what a return point needs.
        .checkpoints = checkpoints,
    });
    // The residency map the loader fills and the tier admits, built from the
    // count the placement decided on: one number, one set.
    const hot = try hotSetFor(
        allocator,
        rank,
        record.hot_slab_count,
        demand,
        placement.expertSlabsPerRankFor(
            mode,
            if (mode == .layer_split) placement.layersOf(rank) else placement.whole_range,
        ),
    );
    errdefer hot.deinit(allocator);
    const extents = try collectExtents(
        allocator,
        subject,
        rank,
        &accounting,
        slab_bytes_total,
        hot,
        mode,
        mtp,
        members,
    );
    errdefer allocator.free(extents);
    const stride = placement.slabStrideBytes(slab_bytes_total);
    const state_offset = fixed_region +
        @as(u64, record.hot_slab_count) * stride;
    // The one arena carries the reservation, not just the weights: the
    // placement already decided that `weights + kv + state` fits beside the
    // workspace, so the state region is the placement's own number, in full.
    // A carve out of a second allocation, or one trimmed to what the arena
    // happened to leave, would be a second sizing formula.
    const reserved = record.kv_bytes + record.state_bytes;
    assert(reserved > 0);
    const arena_bytes = state_offset + reserved;
    if (arena_bytes + record.workspace_bytes > record.capacityBytes()) {
        // `placeMeasured` chose the hot set with the workspace already paid and
        // the reserve already taken off, so this cannot trip unless the
        // arithmetic drifted.
        std.debug.print(
            "shard plan: rank {d} arena {d} B + workspace {d} B against {d} B " ++
                "plannable ({d} B free less the {d} B reserve), short {d} B\n",
            .{
                rank,
                arena_bytes,
                record.workspace_bytes,
                record.capacityBytes(),
                vram_bytes,
                reserve_bytes,
                placement.shortfallBytes(
                    arena_bytes + record.workspace_bytes,
                    record.capacityBytes(),
                ),
            },
        );
        return placement.PlacementError.rank_exceeds_vram;
    } else {
        assert(arena_bytes + record.workspace_bytes <=
            record.capacityBytes());
    }
    var resident: u64 = 0;
    for (extents) |extent| {
        resident += extent.rows * rowBytes(extent.ref);
    }
    return .{
        .rank = rank,
        .accounting = accounting,
        .placement = record,
        .extents = extents,
        .arena_bytes = arena_bytes,
        .state_offset = state_offset,
        .kv_bytes = record.kv_bytes,
        .state_bytes = record.state_bytes,
        .reserved_bytes = reserved,
        .resident_bytes = resident,
        .hot = hot,
    };
}

/// The refusal: every rank under its measured free VRAM, and a tier where the
/// checkpoint needs one. The same function `placement.verify` runs.
pub fn verify(
    subject: *const Shards,
    dram_tier_enabled: bool,
) placement.PlacementError!void {
    assert(subject.ranks.len == rank_count);
    assert(subject.context_tokens > 0);

    var records: [rank_count]placement.RankPlacement = undefined;
    for (&subject.ranks, 0..) |*rank, index| {
        records[index] = rank.placement;
    }
    try placement.verifyRanks(records[0..], dram_tier_enabled);
}

/// Bits per weight of one shipped slab, for the report.
fn slabBitsPerWeight(subject: *const Shards) struct { whole: u64, fraction: u64 } {
    assert(subject.slab_bytes > 0);
    // Three 640 x 2560 matrices of four-bit weights per slab.
    const values: u64 = 3 * placement.expert_intermediate * placement.expert_hidden;
    const scaled = subject.slab_bytes * 800 / values;
    return .{ .whole = scaled / 100, .fraction = scaled % 100 };
}

/// Writes the shard report: per rank what it opens, what it holds on the device
/// and what is left, then the checkpoint totals.
pub fn render(subject: *const Shards, writer: anytype) !void {
    assert(subject.ranks.len == rank_count);
    assert(subject.tensor_bytes > 0);

    const bits = slabBitsPerWeight(subject);
    try writer.print(
        "shard plan: {d} ranks, dense {s}, context {d} tokens, " ++
            "shipped experts {d}.{d:0>2} b/p, planned {d}.{d:0>2} b/p\n",
        .{
            rank_count,
            subject.mode.label(),
            subject.context_tokens,
            bits.whole,
            bits.fraction,
            subject.slab_bytes_planned * 800 /
                (3 * placement.expert_intermediate * placement.expert_hidden) /
                100,
            subject.slab_bytes_planned * 800 /
                (3 * placement.expert_intermediate * placement.expert_hidden) %
                100,
        },
    );
    for (&subject.ranks) |*rank| {
        try renderRank(rank, subject, writer);
    }
    try writer.print(
        "shard totals: {d} B tensor payload | {d} B text on device | " ++
            "{d} B gathered from the mapping | {d} B deferred\n",
        .{
            subject.tensor_bytes,
            subject.device_bytes_checkpoint,
            subject.mapping_bytes_checkpoint,
            subject.deferred_bytes,
        },
    );
    try writer.print(
        "        slab {d} B on disk, {d} B stride in an arena, " ++
            "{d} slabs against {d} B planned\n",
        .{
            subject.slab_bytes,
            subject.slab_stride_bytes,
            subject.slab_count,
            subject.slab_bytes_planned,
        },
    );
}

/// One rank's lines.
fn renderRank(
    rank: *const RankShard,
    subject: *const Shards,
    writer: anytype,
) !void {
    assert(rank.rank < rank_count);
    assert(rank.arena_bytes <= rank.placement.capacityBytes());

    const record = &rank.placement;
    const accounting = &rank.accounting;
    try writer.print(
        "  rank {d}: vram {d} B | reserve {d} B | arena {d} B | " ++
            "headroom {d} B | {d} extents, {d} B copied\n",
        .{
            rank.rank,
            record.vram_bytes,
            record.reserve_bytes,
            rank.arena_bytes,
            record.capacityBytes() - record.device_bytes,
            rank.extents.len,
            rank.resident_bytes,
        },
    );
    if (subject.mode == .layer_split) {
        // **The range is the one number a layer split must print.** The failure
        // mode this design is most exposed to is a plan that loads twelve
        // layers and a forward that walks forty-eight, so the owner's range and
        // the slabs it addresses say what the rank really holds.
        const range = placement.layersOf(rank.rank);
        try writer.print(
            "    owns layers [{d}, {d}) of {d} | slab address space {d} = " ++
                "{d} layers x {d} experts ({d} indexed, {d} linear)\n",
            .{
                range.first,
                range.last(),
                placement.layer_count,
                @as(u32, range.count) * placement.experts_total,
                range.count,
                placement.experts_total,
                range.countOf(.indexed_attention),
                range.countOf(.linear_attention),
            },
        );
    }
    try writer.print(
        "    fixed {d} B | hot {d} of {d} slabs ({d} B) | cold {d} slabs " ++
            "-> tier {d} B | kv bf16 {d} B | state {d} B\n",
        .{
            accounting.fixed_bytes,
            record.hot_slab_count,
            accounting.slab_count,
            @as(u64, record.hot_slab_count) * subject.slab_stride_bytes,
            record.cold_slab_count,
            record.tier_bytes,
            record.kv_bytes,
            record.state_bytes,
        },
    );
    // **Both numbers, because either of two decided the width.** The load runs
    // `placement.chunk_tokens_optimum` when the card can afford it and what the
    // card affords when it cannot, so `chunk` below `fitting` is a measured
    // choice and `chunk` equal to `fitting` is the card's limit. A single
    // number here reads as the ceiling, which is exactly the assumption stage
    // 84 retired (4,096 is 3.3 % worse per token than 1,024).
    const width_reason: []const u8 = if (record.chunk_tokens < record.chunk_tokens_fitting)
        "the measured throughput optimum, not the ceiling"
    else
        "room-limited, below the optimum";
    // **The arena is the walk's**, so both numbers are printed: the chunk is
    // what a caller may ask for and what the KV append, the mRoPE row and the
    // GDN recurrence are indexed by, and the walk is what the forward's scratch
    // is sized by. Equal unless `INFERNO_MICRO_BATCH` pinned a narrower walk.
    try writer.print(
        "    chunk: {d} of {d} tokens the card affords ({s}; ceiling {d}), " ++
            "scratch {d} B at a {d}-token walk, plannable {d} B\n",
        .{
            record.chunk_tokens,
            record.chunk_tokens_fitting,
            width_reason,
            placement.chunk_tokens_max(),
            placement.forwardBufferBytesAt(
                placement.CombineLayout.forMode(subject.mode),
                record.micro_batch_tokens,
            ),
            record.micro_batch_tokens,
            record.capacityBytes(),
        },
    );
    try writer.print(
        "    mapping (gather-only) {d} B per rank\n",
        .{accounting.mapping_bytes},
    );
    for (manifest.all_roles) |role| {
        const total = accounting.per_role[@intFromEnum(role)];
        if (total.count == 0) {
            continue;
        } else {
            assert(total.count > 0);
        }
        try writer.print(
            "      {s: <24} {d: >7} tensors {d: >13} B {s}\n",
            .{
                @tagName(role),
                total.count,
                total.bytes,
                @tagName(effectiveSharding(role, subject.mode)),
            },
        );
    }
}

// --- the load ---------------------------------------------------------------

/// One primary context per rank and the free VRAM each reported before
/// anything was allocated.
pub const Devices = struct {
    contexts: [rank_count]cuda_context.Context = undefined,
    names: [rank_count][]const u8 = .{ "", "", "", "" },
    free_bytes: [rank_count]u64 = undefined,
    /// Bytes this rank's kernel modules cost once loaded, measured by loading
    /// every embedded cubin and reading the free-VRAM delta (I-017c stage L).
    /// The measurement happens after every `free_bytes` is read, so the free
    /// figures the plan is made against are the pre-module ones.
    module_bytes: [rank_count]u64 = undefined,
    ready: u32 = 0,

    /// Opens one primary context per rank and measures what is free. Null when
    /// there is no driver or not enough cards: the caller skips, it does not
    /// fail a machine that has no GPUs.
    pub fn open() !?Devices {
        assert(rank_count > 0);
        assert(rank_count <= cuda_driver.device_count_max);

        var devices: [cuda_driver.device_count_max]cuda_driver.Device =
            undefined;
        const count = cuda_driver.query_devices(devices[0..]) catch |err| switch (err) {
            error.driver_library_missing => return null,
            else => return err,
        };
        if (count < rank_count) {
            return null;
        } else {
            assert(count >= rank_count);
        }
        var self = Devices{};
        errdefer self.close();
        for (0..rank_count) |index| {
            const rank: u32 = @intCast(index);
            self.contexts[rank] = try cuda_context.Context.retain(
                &devices[rank],
            );
            self.names[rank] = devices[rank].name_slice();
            self.ready += 1;
            try self.contexts[rank].set_current();
            self.free_bytes[rank] = try self.contexts[rank].free_bytes();
        }
        for (self.contexts[0..self.ready], 0..) |*context, index| {
            self.module_bytes[index] = try module_reserve.measure(context);
        }
        assert(self.ready == rank_count);
        return self;
    }

    pub fn close(self: *Devices) void {
        assert(self.ready <= rank_count);
        for (self.contexts[0..self.ready]) |*context| {
            context.release();
        }
        self.ready = 0;
    }
};

/// What one rank's load did.
pub const RankLoad = struct {
    bytes: u64 = 0,
    extents: u64 = 0,
    elapsed_ns: u64 = 0,
    /// Sampled witness over the bytes that were copied, so a short or misplaced
    /// read is caught without hashing 13 GB per rank.
    witness: u64 = 0,
    /// Extents whose head and tail were read back off the device and compared
    /// with the mapping, byte for byte.
    verified: u64 = 0,
    /// One extent of this rank was also read with `pread` and compared, so the
    /// check does not depend on the mapping's own offset arithmetic.
    cross_checked: bool = false,
    free_after_bytes: u64 = 0,
};

/// The whole load.
pub const LoadReport = struct {
    ranks: [rank_count]RankLoad = [_]RankLoad{.{}} ** rank_count,
    bytes_total: u64 = 0,
    elapsed_ns: u64 = 0,
};

/// Copies every rank's shard into one arena per rank and reports the bytes, the
/// time and what is left free.
///
/// One arena per rank, all four held at once: this is the fleet's resident set,
/// not a per-card check. Every extent is read out of the read-only mapping and
/// copied through a pinned staging buffer, so the checkpoint's read rate and the
/// link rate are both measured rather than assumed.
pub fn load(
    allocator: std.mem.Allocator,
    subject: *const Shards,
    loaded: *const manifest.Loaded,
    devices: *Devices,
    staging_bytes: u64,
) !LoadReport {
    assert(subject.ranks.len == rank_count);
    assert(devices.ready == rank_count);
    if (staging_bytes < 2 * verify_window_bytes) {
        return ShardError.staging_too_small;
    } else {
        assert(staging_bytes >= 2 * verify_window_bytes);
    }

    var arenas: [rank_count]cuda_context.DeviceBuffer = undefined;
    var allocated: u32 = 0;
    errdefer for (arenas[0..allocated]) |*arena| arena.free();
    for (&subject.ranks, 0..) |*shard, index| {
        try devices.contexts[index].set_current();
        arenas[index] = try cuda_context.DeviceBuffer.allocate(
            std.mem.alignForward(u64, shard.arena_bytes, placement.page_bytes),
        );
        allocated += 1;
    }
    assert(allocated == rank_count);

    var report = LoadReport{};
    const started = std.time.nanoTimestamp();
    for (&subject.ranks, 0..) |*shard, index| {
        const rank: u32 = @intCast(index);
        report.ranks[rank] = try loadRank(
            allocator,
            shard,
            loaded,
            &devices.contexts[rank],
            &arenas[rank],
            staging_bytes,
        );
        report.bytes_total += report.ranks[rank].bytes;
        report.ranks[rank].free_after_bytes =
            try devices.contexts[rank].free_bytes();
    }
    report.elapsed_ns = @intCast(std.time.nanoTimestamp() - started);
    for (arenas[0..allocated]) |*arena| {
        arena.free();
    }
    assert(report.bytes_total > 0);
    return report;
}

/// One rank's arena: copy every extent, keep a witness.
fn loadRank(
    allocator: std.mem.Allocator,
    shard: *const RankShard,
    loaded: *const manifest.Loaded,
    context: *const cuda_context.Context,
    arena: *const cuda_context.DeviceBuffer,
    staging_bytes: u64,
) !RankLoad {
    assert(allocator.vtable != undefined);
    assert(shard.extents.len > 0);

    try context.set_current();
    const stream = try cuda_context.Stream.create();
    defer stream.destroy();
    const staging = try cuda_context.PinnedHostBuffer.allocate(
        std.mem.alignForward(u64, staging_bytes, placement.page_bytes),
    );
    defer staging.free();
    var result = RankLoad{};
    const started = std.time.nanoTimestamp();
    for (shard.extents) |extent| {
        result.bytes += try copyExtent(loaded, extent, arena, &stream, &staging);
        result.extents += 1;
        result.witness = witnessOf(result.witness, loaded, extent);
    }
    try stream.synchronize();
    result.elapsed_ns = @intCast(std.time.nanoTimestamp() - started);
    assert(result.bytes == shard.resident_bytes);
    // The bytes are in VRAM; now read a sample of them back and compare.
    // Without this the report would prove the plan agrees with itself, not that
    // the device holds the planned bytes.
    result.verified = try verifyCopied(loaded, shard, arena, &stream, &staging);
    assert(result.verified > 0);
    try crossCheckFile(loaded, shard, arena, &stream, &staging);
    result.cross_checked = true;
    return result;
}

/// One extent's head window, read with `pread` instead of through the mapping,
/// compared with the device.
///
/// The mapping and the loader share one offset computation, so a wrong base
/// offset would agree with itself and pass the read-back above. A file read
/// does not share it: the file the manifest named, at the offset the manifest
/// derived, is what the device must hold.
fn crossCheckFile(
    loaded: *const manifest.Loaded,
    shard: *const RankShard,
    arena: *const cuda_context.DeviceBuffer,
    stream: *const cuda_context.Stream,
    staging: *const cuda_context.PinnedHostBuffer,
) !void {
    assert(shard.extents.len > 0);
    assert(staging.slice().len >= 2 * verify_window_bytes);

    // The middle of the list, so the check is not the same extent the walk
    // emits first.
    const extent = shard.extents[shard.extents.len / 2];
    const file = &loaded.files[extent.ref.file_index];
    assert(extent.ref.file_index < loaded.files.len);
    const row_bytes = rowBytes(extent.ref);
    const window = @min(extent.rows * row_bytes, verify_window_bytes);
    assert(window > 0);
    const offset = extent.ref.file_offset + extent.first_row * row_bytes;
    const host = staging.slice()[0..window];
    const device_view = staging.slice()[verify_window_bytes..][0..window];
    try preadExact(file.path, offset, host);
    try stream.copy_d_to_h(
        &cuda_context.PinnedHostBuffer{
            .pointer = device_view.ptr,
            .bytes = window,
        },
        &cuda_context.DeviceBuffer{
            .pointer = arena.pointer + extent.slot,
            .bytes = window,
        },
        window,
    );
    try stream.synchronize();
    if (!std.mem.eql(u8, host, device_view)) {
        std.debug.print(
            "shard: {s} at {d} is not what the device holds\n",
            .{ file.path, offset },
        );
        return ShardError.tensor_bytes_disagree;
    } else {
        assert(std.mem.eql(u8, host, device_view));
    }
}

/// Reads exactly `into.len` bytes at `offset`, out of the file itself.
fn preadExact(path: []const u8, offset: u64, into: []u8) !void {
    assert(into.len > 0);
    assert(std.fs.path.isAbsolute(path));

    const file = try std.fs.openFileAbsolute(path, .{});
    defer file.close();
    const read = try file.preadAll(into, offset);
    if (read != into.len) {
        return ShardError.tensor_bytes_disagree;
    } else {
        assert(read == into.len);
    }
}

/// Reads the head and tail of every `verify_stride`-th extent, plus the last
/// one, back off the device and compares each window with the mapping.
fn verifyCopied(
    loaded: *const manifest.Loaded,
    shard: *const RankShard,
    arena: *const cuda_context.DeviceBuffer,
    stream: *const cuda_context.Stream,
    staging: *const cuda_context.PinnedHostBuffer,
) !u64 {
    assert(shard.extents.len > 0);
    assert(staging.slice().len >= 2 * verify_window_bytes);

    var compared: u64 = 0;
    var index: usize = 0;
    while (index < shard.extents.len) : (index += verify_stride) {
        assert(index < shard.extents.len);
        try compareExtent(loaded, shard.extents[index], arena, stream, staging);
        compared += 1;
    }
    const last = shard.extents.len - 1;
    if (last % verify_stride == 0) {
        // Already compared by the loop above.
    } else {
        try compareExtent(loaded, shard.extents[last], arena, stream, staging);
        compared += 1;
    }
    assert(compared > 0);
    assert(compared <= shard.extents.len);
    return compared;
}

/// Compares one extent's first and last window: mapping against device.
fn compareExtent(
    loaded: *const manifest.Loaded,
    extent: Extent,
    arena: *const cuda_context.DeviceBuffer,
    stream: *const cuda_context.Stream,
    staging: *const cuda_context.PinnedHostBuffer,
) !void {
    assert(extent.rows > 0);
    assert(extent.slot < arena.bytes);

    const bytes = extent.rows * rowBytes(extent.ref);
    const window = @min(bytes, verify_window_bytes);
    assert(window > 0);
    try compareWindow(loaded, extent, 0, window, arena, stream, staging);
    try compareWindow(
        loaded,
        extent,
        bytes - window,
        window,
        arena,
        stream,
        staging,
    );
}

/// One window at `offset` inside the extent: read the mapping, copy the device
/// bytes back, and refuse if they differ.
fn compareWindow(
    loaded: *const manifest.Loaded,
    extent: Extent,
    offset: u64,
    window: u64,
    arena: *const cuda_context.DeviceBuffer,
    stream: *const cuda_context.Stream,
    staging: *const cuda_context.PinnedHostBuffer,
) !void {
    assert(window > 0);
    assert(window <= verify_window_bytes);

    const row_bytes = rowBytes(extent.ref);
    assert(offset + window <= extent.rows * row_bytes);
    const source = extent.ref.file_offset +
        extent.first_row * row_bytes + offset;
    const slot = extent.slot + offset;
    assert(slot + window <= arena.bytes);
    const host = staging.slice()[0..window];
    const device_view = staging.slice()[verify_window_bytes..][0..window];
    try readMapping(loaded, extent.ref.file_index, source, host);
    try stream.copy_d_to_h(
        &cuda_context.PinnedHostBuffer{
            .pointer = device_view.ptr,
            .bytes = window,
        },
        &cuda_context.DeviceBuffer{
            .pointer = arena.pointer + slot,
            .bytes = window,
        },
        window,
    );
    try stream.synchronize();
    if (!std.mem.eql(u8, host, device_view)) {
        std.debug.print(
            "shard: device bytes at slot {d} differ from the mapping\n",
            .{slot},
        );
        return ShardError.tensor_bytes_disagree;
    } else {
        assert(std.mem.eql(u8, host, device_view));
    }
}

/// Copies one extent in staging-sized chunks: mapping -> pinned -> device.
///
/// The staging buffer is reused by the next chunk, so the copy that reads it
/// has to be finished first: `cuMemcpyHtoDAsync` from pinned memory returns
/// before the DMA has read a byte, and without the synchronise the CPU refills
/// the buffer underneath it. That is not hypothetical - the first version
/// skipped it and the read-back below found the device holding the wrong bytes
/// at the very first slot, with the byte count and the witnesses still correct.
fn copyExtent(
    loaded: *const manifest.Loaded,
    extent: Extent,
    arena: *const cuda_context.DeviceBuffer,
    stream: *const cuda_context.Stream,
    staging: *const cuda_context.PinnedHostBuffer,
) !u64 {
    assert(extent.rows > 0);
    assert(arena.pointer != 0);

    // This loader copies source bytes verbatim, so a converted extent - whose
    // device range is half its source range plus the scales - would be written
    // 2x past its slot and out of the arena. The converted copy lives in
    // `hw/load_session.zig` (`copyConverted`), which the Rust pipeline drives;
    // refusing here keeps the two from disagreeing silently (I-091).
    if (extent.mode != .raw) {
        std.debug.print(
            "shard: extent at slot {d} is converted; this loader copies raw " ++
                "bytes only\n",
            .{extent.slot},
        );
        return ShardError.tensor_bytes_disagree;
    } else {
        assert(extent.mode == .raw);
    }
    const row_bytes = rowBytes(extent.ref);
    const source_start = extent.ref.file_offset + extent.first_row * row_bytes;
    const bytes = extent.rows * row_bytes;
    assert(source_start + bytes <=
        extent.ref.file_offset + extent.ref.byte_len);
    assert(extent.slot + bytes <= arena.bytes);
    const window = staging.slice();
    assert(window.len > 0);
    var copied: u64 = 0;
    while (copied < bytes) {
        const chunk = @min(bytes - copied, window.len);
        assert(chunk > 0);
        const to = extent.slot + copied;
        // The previous chunk's DMA must have read the buffer before this one
        // overwrites it.
        try stream.synchronize();
        try readMapping(
            loaded,
            extent.ref.file_index,
            source_start + copied,
            window[0..chunk],
        );
        try stream.copy_h_to_d(
            &cuda_context.DeviceBuffer{ .pointer = arena.pointer + to, .bytes = chunk },
            &cuda_context.PinnedHostBuffer{ .pointer = window.ptr, .bytes = chunk },
            chunk,
        );
        copied += chunk;
    }
    assert(copied == bytes);
    return bytes;
}

/// Reads `count` bytes at absolute offset `from` out of one mapped file.
fn readMapping(
    loaded: *const manifest.Loaded,
    file_index: u32,
    from: u64,
    into: []u8,
) !void {
    assert(file_index < loaded.files.len);
    assert(into.len > 0);
    assert(into.len <= read_chunk_bytes);

    const file = &loaded.files[file_index];
    const start: usize = @intCast(from);
    if (start + into.len > file.bytes.len) {
        return ShardError.tensor_bytes_disagree;
    } else {
        assert(start + into.len <= file.bytes.len);
    }
    // Touching the mapping is the read: the page fault brings the bytes in.
    @memcpy(into, file.bytes[start..][0..into.len]);
}

/// A sampled witness over one extent's bytes: its first and last byte and one
/// in the middle. Not a checksum of the file; a witness that the range copied
/// is the range planned.
fn witnessOf(
    seed: u64,
    loaded: *const manifest.Loaded,
    extent: Extent,
) u64 {
    assert(extent.rows > 0);
    assert(extent.ref.file_index < loaded.files.len);

    const row_bytes = rowBytes(extent.ref);
    const start = extent.ref.file_offset + extent.first_row * row_bytes;
    const bytes = extent.rows * row_bytes;
    const file = &loaded.files[extent.ref.file_index];
    const first: usize = @intCast(start);
    const last: usize = @intCast(start + bytes - 1);
    var witness = seed;
    for ([_]usize{ first, last, (first + last) / 2 }) |at| {
        assert(at < file.bytes.len);
        witness = witness *% 1_099_511_628_211 +% file.bytes[at];
    }
    assert(last >= first);
    return witness;
}

// --- tests ------------------------------------------------------------------

test "the policy maps every role onto the placement's sharding" {
    try std.testing.expectEqual(
        @as(usize, placement.rank_count),
        @as(usize, rank_count),
    );
    // Every role is decided; none falls through to a default. The counts are
    // pinned so a role added without a decision changes this test, and each
    // bucket is named below so a wrong pinned number is checkable by reading the
    // two lists rather than by trusting them.
    //
    //   host (4)       embed_tokens, ngram_table, ngram_index, ngram_scale
    //   parallel (3)   lm_head and linear_attn (tensor), expert (expert)
    //   replicated(16) both hyper-connection blocks, the mixer, the router, the
    //                  shared expert and its gate, q/k/v/o, attn_norm, the
    //                  indexer, the three PLE tensors, and the draft (MTP)
    //                  module - one copy, `.layer_local` on the last stage
    //                  under a layer split
    //   deferred (1)   not this engine's to load (the vision tower)
    //
    // The four host roles are the gather-only ones: one row per token, read out
    // of the mapping, so no rank spends VRAM on them. Everything that a kernel
    // touches every step is on a device, even the small PLE tensors.
    var replicated: u32 = 0;
    var parallel: u32 = 0;
    var host: u32 = 0;
    var deferred: u32 = 0;
    for (manifest.all_roles) |role| {
        switch (shardingFor(role)) {
            .replicated => replicated += 1,
            .tensor_parallel, .expert_parallel => parallel += 1,
            // No role is layer-local in the design's policy: the layer split
            // rewrites the row per mode (`effectiveSharding`), it does not add
            // a role.
            .layer_local => return error.PlannedTableIsWholeModel,
            .host_resident => {
                if (role == .deferred) {
                    // Counted, never loaded.
                    deferred += 1;
                } else {
                    host += 1;
                }
            },
        }
    }
    try std.testing.expectEqual(@as(u32, 4), host);
    try std.testing.expectEqual(@as(u32, 3), parallel);
    try std.testing.expectEqual(@as(u32, 16), replicated);
    try std.testing.expectEqual(@as(u32, 1), deferred);
    // No role may fall outside the three buckets, whatever `shardingFor` grows.
    try std.testing.expectEqual(
        @as(u32, @intCast(manifest.all_roles.len)),
        host + parallel + replicated + deferred,
    );
}

test "a row slice is contiguous, whole and disjoint across the ranks" {
    const ref = manifest.TensorRef{
        .dims = .{ .values = .{ 2_560, 6_144, 0, 0, 0 }, .rank = 2 },
        .byte_len = 2 * 2_560 * 6_144,
    };
    try std.testing.expectEqual(@as(u64, 12_288), rowBytes(ref));
    var covered: u64 = 0;
    var previous_end: u64 = 0;
    for (0..rank_count) |index| {
        const slice = (try shardRows(ref, .tensor_parallel, @intCast(index))).?;
        try std.testing.expectEqual(@as(u64, 640), slice.rows);
        try std.testing.expectEqual(previous_end, slice.first);
        previous_end = slice.first + slice.rows;
        covered += slice.rows;
    }
    try std.testing.expectEqual(@as(u64, 2_560), covered);
    for (0..rank_count) |index| {
        const slice = (try shardRows(ref, .replicated, @intCast(index))).?;
        try std.testing.expectEqual(@as(u64, 2_560), slice.rows);
    }
    // A host-resident tensor is the whole mapping row range for every rank:
    // gather-only, so no rank copies it and no rank sees less than all of it.
    for (0..rank_count) |index| {
        const shared = (try shardRows(ref, .host_resident, @intCast(index))).?;
        try std.testing.expectEqual(@as(u64, 0), shared.first);
        try std.testing.expectEqual(@as(u64, 2_560), shared.rows);
    }
    var ragged = ref;
    ragged.dims.values[0] = 2_561;
    ragged.byte_len = 2 * 2_561 * 6_144;
    try std.testing.expectError(
        ShardError.shard_not_divisible,
        shardRows(ragged, .tensor_parallel, 0),
    );
}

/// The checkpoint's directory, or null when it is not on this machine.
fn checkpointDirectory(allocator: std.mem.Allocator) !?[]u8 {
    const variable = "INFERNO_MODEL_DIR";
    // No hard-coded default: a 132 GB artifact must never be scanned by the default
    // test suite. This test parses a 31 MB index with 299,545 tensors plus ten shard
    // headers, which made `zig build test` look hung. Opt in explicitly.
    const directory = std.posix.getenv(variable) orelse {
        std.debug.print(
            "SKIP: set INFERNO_MODEL_DIR to run the real-checkpoint tests\n",
            .{},
        );
        return null;
    };
    assert(directory.len > 0);
    const index = try std.fs.path.join(
        allocator,
        &.{ directory, "model.safetensors.index.json" },
    );
    defer allocator.free(index);
    const handle = std.fs.cwd().openFile(index, .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    handle.close();
    return try allocator.dupe(u8, directory);
}

/// Replica mode's claim, stated over the walk itself: every tensor the walk
/// does not put in an expert slab is the whole tensor on this rank. Expert
/// slabs are skipped because the tier is sharded in both modes; a mapping
/// tensor is whole by definition and is checked too.
const WholeSink = struct {
    count: u64 = 0,

    fn sink(self: *WholeSink) Sink {
        assert(@intFromPtr(self) != 0);
        assert(@sizeOf(WholeSink) > 0);
        return .{ .user = @ptrCast(self), .add = add };
    }

    fn add(user: *anyopaque, item: Item) anyerror!void {
        const self: *WholeSink = @ptrCast(@alignCast(user));
        assert(item.rows > 0);
        if (item.storage == .device_slab) {
            return;
        } else {
            assert(item.storage != .device_slab);
        }
        const rows: u64 = if (item.ref.dims.rank == 0)
            1
        else
            item.ref.dims.values[0];
        try std.testing.expectEqual(@as(u64, 0), item.first_row);
        try std.testing.expectEqual(rows, item.rows);
        self.count += 1;
    }
};

test "the real checkpoint's shard plan is sized against measured VRAM" {
    // An arena, not the tracked allocator: the manifest's tensor loop allocates
    // once per tensor over 299,545 tensors, which `std.testing.allocator` maps
    // and validates (measured: 478 ms against more than ten minutes, I-035).
    var arena = testing_alloc.arena();
    defer arena.deinit();
    const allocator = arena.allocator();
    const maybe_directory = try checkpointDirectory(allocator);
    if (maybe_directory == null) {
        std.debug.print("SKIP: no checkpoint (set INFERNO_MODEL_DIR)\n", .{});
        return error.SkipZigTest;
    }
    const directory = maybe_directory.?;
    defer allocator.free(directory);

    var loaded = try manifest.build(allocator, directory);
    defer manifest.unload(&loaded);
    try std.testing.expectEqual(
        @as(u64, 132_639_846_394),
        loaded.tensorBytesTotal(),
    );

    // Measured, not assumed: one context per card, free VRAM as it is now.
    var devices = (try Devices.open()) orelse {
        std.debug.print(
            "SKIP: the driver does not report {d} GPUs\n",
            .{rank_count},
        );
        return error.SkipZigTest;
    };
    defer devices.close();

    const plan_shards = try plan(
        allocator,
        &loaded,
        devices.free_bytes,
        devices.module_bytes,
        4_096,
        .tensor_parallel,
    );
    defer {
        plan_shards.free(allocator);
        allocator.destroy(plan_shards);
    }
    try verify(plan_shards, true);
    // Without a tier the real checkpoint cannot start on this machine: that
    // refusal is the measured situation, not a preference.
    try std.testing.expectError(
        placement.PlacementError.dram_tier_required,
        verify(plan_shards, false),
    );

    // The shipped slab is the NVFP4 one, not the planned per-32 requant.
    try std.testing.expectEqual(@as(u64, 2_764_824), plan_shards.slab_bytes);
    try std.testing.expectEqual(
        @as(u64, 2_611_212),
        plan_shards.slab_bytes_planned,
    );
    try std.testing.expectEqual(
        @as(u64, 2_768_896),
        plan_shards.slab_stride_bytes,
    );
    try std.testing.expectEqual(@as(u32, 6_144), plan_shards.slab_count);

    // Every rank: one whole copy of what is replicated, a quarter of what is
    // not, and its own expert shard. Pinned to the checkpoint's own bytes.
    //
    //   fixed     9,519,129,856 = replicated 8,918,164,736 + a quarter of the
    //                            sliced set 600,965,120
    //                            (the replicated set now carries the draft (MTP)
    //                            module whole, 2,698,026,496 B: it is one copy,
    //                            `.layer_local` on the last stage under a layer
    //                            split, and the design table's TP row replicates
    //                            it like any other non-sliced tensor)
    //   slabs    16,987,078,656 = 6,144 slabs of 2,764,824 shipped NVFP4
    //   mapping  52,471,644,442 = embed 1,271,398,400 + table 51,200,245,760
    //                            + 282 B of index and scale
    //
    // The replicated set grew by the shared expert's full gate/up pair
    // (314,572,800 B), which the walk now emits whole on every rank; the sliced
    // set lost the same pair's quarter (78,643,200 B). The fixed total moved by
    // the difference, 235,929,600 B, exactly as the plan change says.
    for (&plan_shards.ranks) |*rank| {
        try std.testing.expectEqual(
            @as(u64, 9_519_129_856),
            rank.accounting.fixed_bytes,
        );
        try std.testing.expectEqual(
            @as(u64, 16_987_078_656),
            rank.accounting.device_bytes_all - rank.accounting.fixed_bytes,
        );
        try std.testing.expectEqual(
            @as(u64, 52_471_644_442),
            rank.accounting.mapping_bytes,
        );
        try std.testing.expect(rank.arena_bytes <= rank.placement.vram_bytes);
        // The arena carries the whole state reservation, and the workspace the
        // placement held back is still free beside it. A plan that spends the
        // workspace on hot slabs fails right here.
        try std.testing.expectEqual(
            rank.kv_bytes + rank.state_bytes,
            rank.reserved_bytes,
        );
        try std.testing.expectEqual(
            rank.arena_bytes - rank.state_offset,
            rank.reserved_bytes,
        );
        try std.testing.expect(
            rank.arena_bytes + workspace_bytes <= rank.placement.vram_bytes,
        );
        try std.testing.expectEqual(
            rank.placement.hot_slab_count + rank.placement.cold_slab_count,
            @as(u32, 6_144),
        );
        try std.testing.expect(rank.resident_bytes <= rank.arena_bytes);
        try std.testing.expect(
            rank.resident_bytes > rank.accounting.fixed_bytes / 2,
        );
        // The tier has to hold the rest, and it is not small.
        try std.testing.expect(rank.placement.tier_bytes > 1_000_000_000);
    }
    // One rank's device bytes: the checkpoint's text weights are 129.04 GB,
    // of which a rank holds 23.81 GB and gathers 52.47 GB from the mapping.
    try std.testing.expectEqual(
        @as(u64, 26_506_208_512),
        plan_shards.device_bytes_checkpoint,
    );
    try std.testing.expectEqual(
        @as(u64, 52_471_644_442),
        plan_shards.mapping_bytes_checkpoint,
    );
    try std.testing.expectEqual(
        @as(u64, 897_862_112),
        plan_shards.deferred_bytes,
    );
    // The draft module's bytes are a role of their own now, not deferred.
    try std.testing.expectEqual(
        @as(u64, 2_698_026_496),
        loaded.manifest.total(.mtp).bytes,
    );
    try std.testing.expectEqual(
        @as(u64, 3_101),
        loaded.manifest.total(.mtp).count,
    );

    // --- replica mode: every non-expert tensor whole on every rank ----------
    //
    // The dense set the mode makes whole is `lm_head` (248,320 x 2,560 bf16)
    // and the 36 GDN `out_proj` (2,560 x 6,144 bf16 each). TP opens a quarter
    // of each; replica opens all of it, so the fixed region grows by three
    // quarters of 2,403,860,480 B = 1,802,895,360 B and the expert rows are
    // untouched.
    const replica = try plan(
        allocator,
        &loaded,
        devices.free_bytes,
        devices.module_bytes,
        4_096,
        .replica,
    );
    defer {
        replica.free(allocator);
        allocator.destroy(replica);
    }
    try verify(replica, true);
    try std.testing.expectEqual(placement.DenseMode.replica, replica.mode);
    try std.testing.expectEqual(
        plan_shards.slab_bytes,
        replica.slab_bytes,
    );
    try std.testing.expectEqual(
        plan_shards.slab_count,
        replica.slab_count,
    );
    const dense_whole: u64 = 1_271_398_400 + 36 * 31_457_280;
    const replica_fixed = @as(u64, 9_519_129_856) +
        @divExact(dense_whole, 4) * 3;
    try std.testing.expectEqual(
        @as(u64, 11_322_025_216),
        replica_fixed,
    );
    for (&replica.ranks, 0..) |*rank, index| {
        try std.testing.expectEqual(replica_fixed, rank.accounting.fixed_bytes);
        // The expert slabs are exactly what they were: the mode moves dense
        // bytes only.
        try std.testing.expectEqual(
            @as(u64, 16_987_078_656),
            rank.accounting.device_bytes_all - rank.accounting.fixed_bytes,
        );
        try std.testing.expectEqual(
            @as(u64, 52_471_644_442),
            rank.accounting.mapping_bytes,
        );
        // The hot/cold split is recomputed from the replica fixed set, the
        // measured free VRAM and the measured modules term: the plan may not
        // report a different decision.
        const expected = try hotSlabs(
            replica_fixed,
            replica.slab_bytes,
            4_096,
            devices.free_bytes[index],
            devices.module_bytes[index],
        );
        const expected_hot = expected.hot_slab_count;
        try std.testing.expectEqual(
            expected_hot,
            rank.placement.hot_slab_count,
        );
        try std.testing.expectEqual(
            @as(u32, 6_144) - expected_hot,
            rank.placement.cold_slab_count,
        );
        try std.testing.expectEqual(
            @as(u64, rank.placement.cold_slab_count) *
                replica.slab_stride_bytes,
            rank.placement.tier_bytes,
        );
        // Every item the walk does not put in an expert slab is whole on this
        // rank. This is replica mode's claim, stated over the walk itself:
        // first row zero, row count the tensor's own.
        var whole = WholeSink{};
        try walkRank(
            &loaded.manifest,
            @intCast(index),
            .replica,
            false,
            whole.sink(),
        );
        try std.testing.expect(whole.count > 0);
        try std.testing.expect(
            whole.count > 1_000,
        );
    }

    // --- expert-parallel mode: replica's bytes, the expert-id combine --------
    //
    // I-105's shape: the dense linears load exactly as replica loads them (so a
    // four-rank forward needs no dense gather) and only the routed products are
    // computed on their owner and exchanged by expert id. The claim is over the
    // **walk**: every extent is the same tensor, rows and bytes as replica's, so
    // the mode cannot have moved a dense row. The combine layout is the one
    // thing it does change, and that is what the chunk penalty is about.
    const expert_parallel = try plan(
        allocator,
        &loaded,
        devices.free_bytes,
        devices.module_bytes,
        4_096,
        .expert_parallel,
    );
    defer {
        expert_parallel.free(allocator);
        allocator.destroy(expert_parallel);
    }
    try verify(expert_parallel, true);
    try std.testing.expectEqual(
        placement.DenseMode.expert_parallel,
        expert_parallel.mode,
    );
    try std.testing.expectEqual(
        placement.CombineLayout.slot,
        placement.CombineLayout.forMode(replica.mode),
    );
    try std.testing.expectEqual(
        placement.CombineLayout.expert,
        placement.CombineLayout.forMode(expert_parallel.mode),
    );
    try std.testing.expectEqual(
        replica.device_bytes_checkpoint,
        expert_parallel.device_bytes_checkpoint,
    );
    for (&expert_parallel.ranks, replica.ranks) |*rank, reference| {
        try std.testing.expectEqual(
            reference.accounting.fixed_bytes,
            rank.accounting.fixed_bytes,
        );
        try std.testing.expectEqual(
            reference.placement.hot_slab_count,
            rank.placement.hot_slab_count,
        );
        try std.testing.expectEqual(
            reference.extents.len,
            rank.extents.len,
        );
        for (rank.extents, reference.extents) |left, right| {
            try std.testing.expectEqual(right.role, left.role);
            try std.testing.expectEqual(right.layer, left.layer);
            try std.testing.expectEqual(right.first_row, left.first_row);
            try std.testing.expectEqual(right.rows, left.rows);
            try std.testing.expectEqual(right.slot, left.slot);
            try std.testing.expectEqual(right.byte_len, left.byte_len);
            try std.testing.expectEqual(right.slot_bytes, left.slot_bytes);
            try std.testing.expectEqual(right.slab, left.slab);
            try std.testing.expectEqual(right.mode, left.mode);
        }
    }

    const buffer = try allocator.alloc(u8, 64 * 1024);
    defer allocator.free(buffer);
    var stream = std.io.fixedBufferStream(buffer);
    try render(plan_shards, stream.writer());
    const text = stream.getWritten();
    try std.testing.expect(
        std.mem.indexOf(u8, text, "shard totals:") != null,
    );
    try std.testing.expect(std.mem.indexOf(u8, text, "rank 3:") != null);
    try std.testing.expect(
        std.mem.indexOf(u8, text, "4.50 b/p") != null,
    );
    std.debug.print("{s}", .{text});
}

/// The one hot-slab number the tree carries, and the two questions it answers.
///
/// Two counts were reported for this machine and read as a drift: 3,544 hot of
/// 6,144 from the load session, 4,431 from a standalone probe of
/// `placement.plan` at the 262,144-token target. Both were right for the plan
/// they measured (`weights/shard.zig` now emits the shared expert whole,
/// stage L pays the measured kernel modules and stage N raised the workspace
/// to 52 MiB for the driver's allocation granularity, which moved the load
/// count to 3,442 — the numbers below are recomputed, not loosened). They
/// answer different questions, and three named terms separate
/// them. This test derives every count from those terms, so the tree cannot
/// grow a third number without one of these failing:
///
///   1. **context**: KV at 262,144 tokens is 3,170,893,824 B a rank more than
///      at 4,096, which is room for 1,145 fewer slabs. The load ran at 4,096
///      because that is what the caller asked for; the probe asked for the
///      target context.
///   2. **fixed set**: the shipped dense path is BF16 (6,821,103,360 B a rank
///      of weights that cannot move) against the requantised design's
///      1,647,500,000 B. That 5.2 GB difference is ~1,869 slabs of room, and it
///      is what I-020 (L2) buys.
///   3. **slab size**: a shipped NVFP4 slab is 2,764,824 B (2,768,896 B stride)
///      against the design's per-32 MXFP4 2,611,212 B (2,613,248 B stride), so
///      the same room holds slightly more planned slabs.
///
/// Every count is after the workspace the forward needs (`workspace_bytes`) and
/// the fixed region's page rounding, and the measured kernel-module term
/// (`modules_bytes`, 25,165,824 B), which the placement holds back before it
/// keeps a slab: that is why the load reports 3,442 and not 3,556, and it is
/// the difference between an arena that carries the state reservation and one
/// that is 33 MB short of it. The shared expert's replicated gate/up pair moved
/// 3,544 to 3,458 (235,929,600 B = 86 slabs); the modules term and the
/// workspace's routed-block/staging terms moved 3,458 to 3,442, and the whole
/// fixed set is measured by the test above, not assumed here.
///
/// The probe's 4,431 is this table's 4,431 at the free VRAM it measured
/// (16,496,206,848-16,498,820,095 B); the table pins 16,514,613,248 B, I-017a's
/// baseline, so the arithmetic is reproducible rather than machine-dependent.
/// **The number of record is the checkpoint's**: what a load reports is 3,442
/// at context 4,096, and what the design projects is a projection until I-020
/// rewrites the artifact.
///
/// **This probe answers the capacity question, not the policy one (lane Q).**
/// The plan's default now keeps `placement.hot_slab_preferred` slabs warm (one
/// token's route) where a quarter of the card is that large, and clamps to the
/// capacity below that (`placement.hot_share_divisor`, lane R), because the hot
/// prefix the walk order produces is a *layer* prefix and the sweep measured the
/// LRU pool serving the router better; the numbers here remain the capacity's
/// upper bound and the record of what the pre-split shape took.
/// `INFERNO_HOT_SLABS=N` reproduces any row exactly.
fn hotSlabs(
    fixed_bytes: u64,
    slab_bytes: u64,
    context_tokens: u32,
    vram_bytes: u64,
    modules_bytes: u64,
) !placement.RankPlacement {
    assert(fixed_bytes > 0);
    assert(slab_bytes > 0);

    const fixed_region = std.mem.alignForward(
        u64,
        fixed_bytes,
        placement.page_bytes,
    );
    const record = try placement.placeMeasured(.{
        .vram_bytes = vram_bytes,
        .fixed_bytes = fixed_bytes,
        .slab_bytes = slab_bytes,
        .slab_count = 6_144,
        .context_tokens = context_tokens,
        .workspace_bytes = workspace_bytes + (fixed_region - fixed_bytes),
        .modules_bytes = modules_bytes,
        // The policy's one-route preference: the load asks for it, so the
        // forward's chunk is derived from what the preference leaves rather
        // than from the whole card (see `placeMeasured`).
        .preferred_hot_slab_count = placement.hot_slab_preferred,
    });
    assert(record.hot_slab_count + record.cold_slab_count == 6_144);
    return record;
}

test "a hot set above one token's route is refused, not clamped" {
    // The ceiling is the policy's own name for one token's route, and it is the
    // count `policyHotSlabs` clamps a roomy card to, so nothing above it is an
    // arm the plan would run any differently from the ceiling itself.
    try std.testing.expectEqual(
        @as(u32, 480),
        placement.hot_slab_preferred,
    );
    try std.testing.expect(!hotRequestAboveRoute(.preferred));
    try std.testing.expect(!hotRequestAboveRoute(.auto));
    try std.testing.expect(!hotRequestAboveRoute(.{
        .exact = placement.hot_slab_preferred,
    }));
    try std.testing.expect(!hotRequestAboveRoute(.{ .exact = 1 }));
    // One slab above is the first count the knob refuses: the two the lane
    // measured (`600` neutral and `1,235` at 9.4x the thrash) are both above it.
    try std.testing.expect(hotRequestAboveRoute(.{
        .exact = placement.hot_slab_preferred + 1,
    }));
    try std.testing.expect(hotRequestAboveRoute(.{ .exact = 600 }));
    try std.testing.expect(hotRequestAboveRoute(.{ .exact = 1_235 }));
}

test "the hot set is the policy, and the chunk is the optimum the room allows" {
    // I-017a's measured free VRAM, so every figure below is reproducible.
    const vram: u64 = 16_514_613_248;
    // The shipped artifact, as `plan` reads it from the checkpoint (the test
    // above pins these two against the real headers).
    const shipped_fixed: u64 = 6_821_103_360;
    const shipped_slab: u64 = 2_764_824;
    // The requantised design, from the placement table.
    const planned_fixed = placement.fixedWeightBytesPerRank();
    const planned_slab = placement.expertSlabBytes();
    try std.testing.expectEqual(@as(u64, 1_647_500_000), planned_fixed);
    try std.testing.expectEqual(@as(u64, 2_611_212), planned_slab);
    // The modules term, measured on a clean context by `mem/module_reserve`
    // and recorded here so the counts stay arithmetic on named terms.
    const modules: u64 = 25_165_824;

    // **The five questions this test used to ask all have one answer now.**
    // Until I-113b they were five pinned hot-slab counts (3,197 / 501 / 5,065 /
    // 2,510 / 5,367), and each moved whenever the forward's per-token term
    // moved: the hot set was the *residual* of the card after the forward had
    // taken its share, so a bigger context, a bigger fixed set or a bigger slab
    // each removed slabs. The arena made the forward's share a **derived
    // chunk**, so the residual is now the chunk, and the hot set is the policy's
    // share of what is left (lane R): two routes of room keep one hot, and a
    // card that fits 480 slabs keeps a quarter.
    const shipped_short = try hotSlabs(
        shipped_fixed,
        shipped_slab,
        4_096,
        vram,
        modules,
    );
    const shipped_long = try hotSlabs(
        shipped_fixed,
        shipped_slab,
        262_144,
        vram,
        modules,
    );
    const planned_short = try hotSlabs(
        planned_fixed,
        shipped_slab,
        4_096,
        vram,
        modules,
    );
    const planned_long = try hotSlabs(
        planned_fixed,
        planned_slab,
        262_144,
        vram,
        modules,
    );
    const planned_requant = try hotSlabs(
        planned_fixed,
        planned_slab,
        4_096,
        vram,
        modules,
    );
    for ([_]placement.RankPlacement{
        shipped_short,
        shipped_long,
        planned_short,
        planned_long,
        planned_requant,
    }) |record| {
        try std.testing.expect(record.chunk_tokens >= 1);
        try std.testing.expect(record.chunk_tokens <= record.chunk_tokens_fitting);
        try std.testing.expect(record.chunk_tokens_fitting <=
            placement.chunk_tokens_max());
        try std.testing.expectEqual(
            @min(record.chunk_tokens_fitting, placement.chunk_tokens_optimum),
            record.chunk_tokens,
        );
        try std.testing.expect(record.device_bytes + record.workspace_bytes +
            record.modules_bytes <= record.vram_bytes);
    }
    // What the terms cost shows up in the two numbers that move: the target
    // context's 6.34 GB of extra KV narrows the forward, and the shipped
    // checkpoint's 5.17 GB fixed set narrows it further. Asserted on the room's
    // answer (`chunk_tokens_fitting`), because the *chosen* chunk is capped at
    // the measured optimum and would otherwise read the same at every shape.
    try std.testing.expect(
        shipped_long.chunk_tokens_fitting < shipped_short.chunk_tokens_fitting,
    );
    try std.testing.expect(
        planned_long.chunk_tokens_fitting < planned_short.chunk_tokens_fitting,
    );
    try std.testing.expect(
        shipped_short.chunk_tokens_fitting <
            planned_short.chunk_tokens_fitting,
    );
    // **A card with room for two routes keeps one hot; a full one keeps a
    // quarter.** Every 4,096-token shape has 1,056 slabs of room or more and
    // keeps all 480; both 262,144-token contexts leave room for 480 slabs in
    // total, so the hot set is 120 and the fetch pool takes the other 360.
    // Lane Q measured the direction for that pool: more pool than one route cut
    // prefill cold fetches 28-30 % and decode cold fetches 45-57 %.
    for ([_]placement.RankPlacement{
        shipped_short,
        planned_short,
        planned_requant,
    }) |roomy| {
        try std.testing.expectEqual(
            placement.hot_slab_preferred,
            roomy.hot_slab_count,
        );
    }
    for ([_]placement.RankPlacement{ shipped_long, planned_long }) |wide| {
        try std.testing.expectEqual(
            placement.hot_slab_preferred / placement.hot_share_divisor,
            wide.hot_slab_count,
        );
    }
    std.debug.print(
        "hot set: {d} slabs on a roomy card, {d} on one that fits 480 | chunk " ++
            "the load runs: shipped {d} at 4,096 and {d} at 262,144; planned " ++
            "{d} and {d} | room affords: {d} / {d} / {d} | shipped tier {d} B " ++
            "at 256 K\n",
        .{
            placement.hot_slab_preferred,
            shipped_long.hot_slab_count,
            shipped_short.chunk_tokens,
            shipped_long.chunk_tokens,
            planned_short.chunk_tokens,
            planned_long.chunk_tokens,
            shipped_short.chunk_tokens_fitting,
            shipped_long.chunk_tokens_fitting,
            planned_short.chunk_tokens_fitting,
            shipped_long.tier_bytes,
        },
    );
    // The KV term itself, which is the term the two reports disagreed about.
    try std.testing.expectEqual(
        @as(u64, 6_341_787_648),
        placement.kvBytesPerRank(262_144) - placement.kvBytesPerRank(4_096),
    );
}

test "the real shard plan loads into the four cards and reports headroom" {
    // Same arena rationale as the plan test above: the manifest build is a bulk
    // path (I-035).
    var arena = testing_alloc.arena();
    defer arena.deinit();
    const allocator = arena.allocator();
    const enabled = std.posix.getenv("INFERNO_SHARD_LOAD") orelse "";
    if (!std.mem.eql(u8, enabled, "1")) {
        std.debug.print(
            "SKIP: full shard load (set INFERNO_SHARD_LOAD=1; reads ~52 GB)\n",
            .{},
        );
        return error.SkipZigTest;
    }
    const maybe_directory = try checkpointDirectory(allocator);
    if (maybe_directory == null) {
        std.debug.print("SKIP: no checkpoint (set INFERNO_MODEL_DIR)\n", .{});
        return error.SkipZigTest;
    }
    const directory = maybe_directory.?;
    defer allocator.free(directory);

    var loaded = try manifest.build(allocator, directory);
    defer manifest.unload(&loaded);
    var devices = (try Devices.open()) orelse {
        std.debug.print(
            "SKIP: the driver does not report {d} GPUs\n",
            .{rank_count},
        );
        return error.SkipZigTest;
    };
    defer devices.close();

    const plan_shards = try plan(
        allocator,
        &loaded,
        devices.free_bytes,
        devices.module_bytes,
        4_096,
        .tensor_parallel,
    );
    defer {
        plan_shards.free(allocator);
        allocator.destroy(plan_shards);
    }
    try verify(plan_shards, true);
    const report = try load(allocator, plan_shards, &loaded, &devices, read_chunk_bytes);
    var expected: u64 = 0;
    for (&plan_shards.ranks) |*rank| {
        expected += rank.resident_bytes;
    }
    try std.testing.expectEqual(expected, report.bytes_total);
    for (&report.ranks, 0..) |*rank, index| {
        try std.testing.expect(rank.bytes > 0);
        try std.testing.expect(rank.elapsed_ns > 0);
        try std.testing.expect(rank.witness != 0);
        try std.testing.expect(rank.free_after_bytes < devices.free_bytes[index]);
        // Read back off the device and compared with the mapping, byte for byte.
        try std.testing.expect(rank.verified > 8);
        // And one extent compared against the file itself, not the mapping.
        try std.testing.expect(rank.cross_checked);
    }
    const gigabytes = @as(f64, @floatFromInt(report.bytes_total)) / 1e9;
    const seconds = @as(f64, @floatFromInt(report.elapsed_ns)) / 1e9;
    std.debug.print(
        "shard load: {d} B in {d:.3} s = {d:.2} GB/s across {d} ranks\n",
        .{ report.bytes_total, seconds, gigabytes / seconds, rank_count },
    );
    for (&report.ranks, 0..) |*rank, index| {
        std.debug.print(
            "  rank {d}: {d} B in {d:.3} s, {d} extents, {d} verified " ++
                "bit-identical, witness {x}, {d} B free after ({d} B headroom)\n",
            .{
                index,
                rank.bytes,
                @as(f64, @floatFromInt(rank.elapsed_ns)) / 1e9,
                rank.extents,
                rank.verified,
                rank.witness,
                rank.free_after_bytes,
                plan_shards.ranks[index].placement.vram_bytes -
                    plan_shards.ranks[index].placement.device_bytes,
            },
        );
    }
}

/// A synthetic `Loaded` whose slabs the walk accepts: `layers` layers of
/// `experts` experts, every projection's four tensors 16-byte-aligned and
/// non-empty, with each `weight_scale_2` a positive f32 that gate and up share.
///
/// The bytes live in one in-memory "file" laid out exactly like a checkpoint's
/// data section, so `tensorBytes`/`tensorF32` slice real bytes and the scales
/// the index stores are the ones the mapping holds. Nothing here reads
/// `manifest.text`, which the walk does not touch either.
const SyntheticCheckpoint = struct {
    bytes: []u8,
    files: []safetensors.File,
    layers: []manifest.Layer,
    experts: [][]manifest.Expert,
    loaded: manifest.Loaded,

    fn build(
        allocator: std.mem.Allocator,
        layer_count_arg: u32,
        expert_count: u32,
        gate_scale: f32,
        up_scale: f32,
    ) !SyntheticCheckpoint {
        assert(layer_count_arg > 0);
        assert(expert_count > 0);
        assert(gate_scale > 0);

        // Four tensors per projection: 64 B of packed weights, 16 B of per-16
        // scales, and two 4-byte per-tensor scales. Three projections, so one
        // expert is 264 B and one layer's expert table is contiguous.
        //
        // The data section starts past zero: `TensorRef.isEmpty` uses offset 0
        // as the empty sentinel, so no real tensor lives there.
        const data_start: u64 = 16;
        const record_bytes = [_]u64{ 64, 16, 4, 4, 64, 16, 4, 4, 64, 16, 4, 4 };
        const expert_bytes: u64 = 264;
        const total = data_start +
            @as(u64, layer_count_arg) * expert_count * expert_bytes;
        const bytes = try allocator.alloc(u8, @intCast(total));
        errdefer allocator.free(bytes);
        @memset(bytes, 0);
        const files = try allocator.alloc(safetensors.File, 1);
        errdefer allocator.free(files);
        const layers = try allocator.alloc(manifest.Layer, layer_count_arg);
        errdefer allocator.free(layers);
        const experts = try allocator.alloc([]manifest.Expert, layer_count_arg);
        errdefer allocator.free(experts);
        var built: u32 = 0;
        errdefer for (experts[0..built]) |row| allocator.free(row);

        for (layers, 0..) |*layer, layer_index| {
            const row = try allocator.alloc(manifest.Expert, expert_count);
            experts[layer_index] = row;
            built += 1;
            for (row, 0..) |*expert, expert_index| {
                var base = data_start +
                    (@as(u64, @intCast(layer_index)) * expert_count +
                        @as(u64, @intCast(expert_index))) * expert_bytes;
                var refs: [12]manifest.TensorRef = undefined;
                for (record_bytes, 0..) |length, at| {
                    refs[at] = .{
                        .dtype = if (length == 4) .f32 else .u8,
                        .file_index = 0,
                        .file_offset = base,
                        .byte_len = length,
                    };
                    base += length;
                }
                // The per-tensor scales the index refuses when they are not
                // positive or when gate and up stop sharing one.
                writeF32(bytes, refs[2].file_offset, gate_scale);
                writeF32(bytes, refs[6].file_offset, up_scale);
                writeF32(bytes, refs[10].file_offset, gate_scale);
                expert.* = .{
                    .gate_proj = .{
                        .weight = refs[0],
                        .weight_scale = refs[1],
                        .weight_scale_2 = refs[2],
                        .input_scale = refs[3],
                    },
                    .up_proj = .{
                        .weight = refs[4],
                        .weight_scale = refs[5],
                        .weight_scale_2 = refs[6],
                        .input_scale = refs[7],
                    },
                    .down_proj = .{
                        .weight = refs[8],
                        .weight_scale = refs[9],
                        .weight_scale_2 = refs[10],
                        .input_scale = refs[11],
                    },
                };
            }
            layer.* = .{
                .index = @intCast(layer_index),
                .experts = row,
            };
        }
        files[0] = .{
            .path = "synthetic.safetensors",
            .bytes = bytes,
            .map = null,
            .header_len = 0,
        };
        const subject = manifest.Manifest{
            .text = undefined,
            .layers = layers,
        };
        return .{
            .bytes = bytes,
            .files = files,
            .layers = layers,
            .experts = experts,
            .loaded = .{
                .manifest = subject,
                .files = files,
                .headers = &.{},
            },
        };
    }

    fn deinit(self: *SyntheticCheckpoint, allocator: std.mem.Allocator) void {
        assert(self.layers.len > 0);

        for (self.experts) |row| allocator.free(row);
        allocator.free(self.experts);
        allocator.free(self.layers);
        allocator.free(self.files);
        allocator.free(self.bytes);
    }
};

fn writeF32(bytes: []u8, offset: u64, value: f32) void {
    assert(offset + 4 <= bytes.len);

    const at: usize = @intCast(offset);
    std.mem.writeInt(u32, bytes[at..][0..4], @bitCast(value), .little);
}

test "a scoped slab index addresses local layers and knows their global index" {
    const allocator = std.testing.allocator;
    // The layer split's tier is addressed `local_layer * 512 + expert` inside
    // the rank's own range, so the index must cover the range and only the
    // range. The global layer is recoverable from the local one, which is what
    // the slab assembler needs to read the mapping.
    var synthetic = try SyntheticCheckpoint.build(
        allocator,
        placement.layer_count,
        2,
        0.5,
        0.5,
    );
    defer synthetic.deinit(allocator);

    const range = placement.layersOf(2);
    // The table is whatever is in force: this test's subject is the scoped
    // index, so it reads the range rather than restating it. (It used to pin
    // rank 2 at `[24, 36)`, which was the even default and stopped being true
    // when the measured table became the default.)
    try std.testing.expect(range.count > 0);
    try std.testing.expect(range.last() <= placement.layer_count);
    var index = try buildSlabIndex(
        allocator,
        &synthetic.loaded,
        2,
        0,
        range.first,
        range.count,
    );
    defer index.deinit(allocator);
    try std.testing.expectEqual(@as(usize, range.count) * 2, index.slabs.len);
    try std.testing.expectEqual(range.first, index.first_layer);
    try std.testing.expectEqual(range.count, index.layers);

    // Local row 0 is the range's first global layer, and the last local row is
    // the range's last: the two ends are what a phase-by-one error moves.
    try std.testing.expectEqual(range.first, index.globalLayer(0));
    try std.testing.expectEqual(range.last() - 1, index.globalLayer(range.count - 1));
    // Every entry is the walk's answer for its own (global layer, expert), not
    // the first layer's repeated - which is what a missed `first_layer` would
    // produce.
    for (0..range.count) |local| {
        for (0..2) |expert| {
            const meta = index.meta(@intCast(local), @intCast(expert));
            var records: [slab_record_max]SlabRecord = undefined;
            const count = try slabRecords(
                &synthetic.loaded.manifest,
                range.first + @as(u32, @intCast(local)),
                @intCast(expert),
                records[0..],
            );
            try std.testing.expectEqual(slab_record_max, count);
            for (0..count) |record| {
                // The extent's mapping read is what a wrong `first_layer` would
                // point at another layer's weights.
                try std.testing.expectEqual(
                    records[record].offset,
                    meta.extent(@intCast(record)).offset,
                );
            }
        }
    }
}

test "the real checkpoint's layer-split plan gives each rank its own layers" {
    // The assumption this mode changes: the four ranks were equal by
    // construction. Under a layer split each rank sizes itself for its own
    // range - nineteen, eleven, nine or eleven layers, never a constant - and
    // the last rank carries the head and the mixer.
    //
    // **No device**: the two inputs a plan needs from the machine are the
    // measured free VRAM and the measured modules term, and both are passed as
    // the figures this box reported (`shard plan: rank 0 vram 16514613248 B,
    // modules 25165824 B`), so the arithmetic is checkable without a card and
    // the test runs wherever the checkpoint's headers are.
    // The manifest build is a bulk path (I-035), so the test borrows an arena
    // the way the two plan tests above do.
    var arena = testing_alloc.arena();
    defer arena.deinit();
    const allocator = arena.allocator();
    const maybe_directory = try checkpointDirectory(allocator);
    if (maybe_directory == null) {
        std.debug.print("SKIP: no checkpoint (set INFERNO_MODEL_DIR)\n", .{});
        return error.SkipZigTest;
    }
    const directory = maybe_directory.?;
    defer allocator.free(directory);
    var loaded = try manifest.build(allocator, directory);
    defer manifest.unload(&loaded);
    const vrams = [_]u64{16_514_613_248} ** rank_count;
    const modules = [_]u64{25_165_824} ** rank_count;

    const plan_shards = try plan(
        allocator,
        &loaded,
        vrams,
        modules,
        16_384,
        .layer_split,
    );
    defer {
        plan_shards.free(allocator);
        allocator.destroy(plan_shards);
    }
    var fixed: [rank_count]u64 = undefined;
    const head_per_rank: u64 = @divExact(
        loaded.manifest.text.config.vocab_size,
        rank_count,
    );
    for (&plan_shards.ranks) |*rank| {
        const range = placement.layersOf(rank.rank);
        // The KV is this rank's indexed layers only.
        try std.testing.expectEqual(
            placement.kvBytesPerRankFor(16_384, range, false),
            rank.kv_bytes,
        );
        // The tier addresses this rank's own layers, 512 experts each. The
        // count is the range's, not `expert_slabs_per_rank`: the historical
        // `12 x 512 == 48 x 128` coincidence holds only for a rank that owns
        // twelve layers, and the measured table gives rank 0 seventeen.
        try std.testing.expectEqual(
            placement.expertSlabsPerRankFor(.layer_split, range),
            rank.accounting.slab_count,
        );
        // **The head is a vocabulary band on every rank** and the final mixer
        // is the last rank's: decode reads the head once per token, so a whole
        // table on one rank is the tail's 1.37 ms term (see
        // `effectiveSharding`). One head extent a rank, a quarter of the rows,
        // at that rank's own first row.
        var head_extents: u32 = 0;
        var mixer_extents: u32 = 0;
        for (rank.extents) |extent| {
            if (extent.role == .lm_head) {
                try std.testing.expectEqual(head_per_rank, extent.rows);
                try std.testing.expectEqual(
                    head_per_rank * rank.rank,
                    extent.first_row,
                );
                head_extents += 1;
            }
            if (extent.role == .hyper_connection_mixer) mixer_extents += 1;
        }
        try std.testing.expectEqual(@as(u32, 1), head_extents);
        try std.testing.expectEqual(
            if (rank.rank == rank_count - 1) @as(u32, 3) else @as(u32, 0),
            mixer_extents,
        );
        fixed[rank.rank] = rank.accounting.fixed_bytes;
        std.debug.print(
            "layer split: rank {d} layers [{d}, {d}) | fixed {d} B | arena {d} B | " ++
                "hot {d} slabs | kv {d} B | mapping {d} B\n",
            .{
                rank.rank,
                range.first,
                range.last(),
                rank.accounting.fixed_bytes,
                rank.arena_bytes,
                rank.placement.hot_slab_count,
                rank.kv_bytes,
                rank.accounting.mapping_bytes,
            },
        );
    }
    // `fixed` is not equal across the ranks: the layers differ and the mixer is
    // the last rank's alone, so equal fixed sets would mean neither rule
    // reached the walk.
    try std.testing.expect(fixed[rank_count - 1] != fixed[0]);
}

test "the slab index matches a freshly built record set, slab by slab" {
    const allocator = std.testing.allocator;
    // The tier's address space is `placement.layer_count` rows, so the
    // synthetic checkpoint has that many layers of two experts each.
    var synthetic = try SyntheticCheckpoint.build(
        allocator,
        placement.layer_count,
        2,
        0.5,
        0.5,
    );
    defer synthetic.deinit(allocator);

    var index = try buildSlabIndex(allocator, &synthetic.loaded, 2, 0, 0, placement.layer_count);
    defer index.deinit(allocator);
    try std.testing.expectEqual(
        @as(usize, placement.layer_count) * 2,
        index.slabs.len,
    );

    // Every entry must be the walk's own answer for **that** (layer, expert):
    // the offsets, lengths and parts, the mapping location of each tensor, and
    // the three scales. A cached entry that disagrees with a fresh build is
    // exactly the stale-metadata case this test exists to catch.
    var records: [slab_record_max]SlabRecord = undefined;
    for (synthetic.layers, 0..) |*layer, layer_index| {
        for (0..layer.experts.len) |expert| {
            const count = try slabRecords(
                &synthetic.loaded.manifest,
                @intCast(layer_index),
                @intCast(expert),
                records[0..],
            );
            try std.testing.expectEqual(slab_record_max, count);
            const meta = index.meta(@intCast(layer_index), @intCast(expert));
            for (records[0..count], 0..) |record, at| {
                const extent = meta.extent(@intCast(at));
                try std.testing.expectEqual(record.offset, extent.offset);
                try std.testing.expectEqual(record.bytes, extent.bytes);
                try std.testing.expectEqual(record.part, extent.part);
                try std.testing.expectEqual(
                    record.ref.file_index,
                    extent.file_index,
                );
                try std.testing.expectEqual(
                    record.ref.file_offset,
                    extent.file_offset,
                );
            }
            try std.testing.expectEqual(
                synthetic.loaded.tensorF32(records[2].ref),
                meta.scales[0],
            );
            try std.testing.expectEqual(
                synthetic.loaded.tensorF32(records[6].ref),
                meta.scales[1],
            );
            try std.testing.expectEqual(
                synthetic.loaded.tensorF32(records[10].ref),
                meta.scales[2],
            );
        }
    }
}

test "a manifest change that moves a slab is refused, not silently reused" {
    const allocator = std.testing.allocator;
    var synthetic = try SyntheticCheckpoint.build(
        allocator,
        placement.layer_count,
        2,
        0.5,
        0.5,
    );
    defer synthetic.deinit(allocator);
    var index = try buildSlabIndex(allocator, &synthetic.loaded, 2, 0, 0, placement.layer_count);
    defer index.deinit(allocator);

    // A manifest change that resizes one expert's packed weights: the walk
    // moves every later tensor of that slab, which the layer's layout check
    // has to refuse. Without the check the index would hold offsets from the
    // old manifest for ever, because it is built once.
    const moved = &synthetic.layers[3].experts[1].down_proj.weight;
    moved.byte_len += 16;
    try std.testing.expectError(
        ShardError.slab_layout_mismatch,
        buildSlabIndex(allocator, &synthetic.loaded, 2, 0, 0, placement.layer_count),
    );
    moved.byte_len -= 16;

    // The same slab rebuilt after the revert is the layout the open index
    // holds: the refusal above was the change, not a drift in the builder.
    const again = try buildSlabIndex(allocator, &synthetic.loaded, 2, 0, 0, placement.layer_count);
    defer again.deinit(allocator);
    for (index.slabs, again.slabs) |before, after| {
        try std.testing.expectEqual(before.imageBytes(), after.imageBytes());
    }
}

test "a slab whose gate and up stop sharing a scale is refused" {
    const allocator = std.testing.allocator;
    // Gate 0.5, up 0.25: `RoutedExpert` carries one scale for the pair, so a
    // checkpoint that stops sharing them must fail at open instead of scaling
    // the up product by gate's.
    var synthetic = try SyntheticCheckpoint.build(
        allocator,
        placement.layer_count,
        2,
        0.5,
        0.25,
    );
    defer synthetic.deinit(allocator);
    try std.testing.expectError(
        ShardError.bad_weight_scale,
        buildSlabIndex(allocator, &synthetic.loaded, 2, 0, 0, placement.layer_count),
    );
}

test "the real checkpoint's slab index is the walk's own record set" {
    var arena = testing_alloc.arena();
    defer arena.deinit();
    const allocator = arena.allocator();
    const maybe_directory = try checkpointDirectory(allocator);
    if (maybe_directory == null) {
        std.debug.print("SKIP: no checkpoint (set INFERNO_MODEL_DIR)\n", .{});
        return error.SkipZigTest;
    }
    const directory = maybe_directory.?;
    var loaded = try manifest.build(allocator, directory);
    defer manifest.unload(&loaded);

    var timer = std.time.Timer.start() catch unreachable;
    const index = try buildSlabIndex(allocator, &loaded, placement.experts_total, 0, 0, placement.layer_count);
    defer index.deinit(allocator);
    const build_ns = timer.read();
    try std.testing.expectEqual(
        @as(usize, placement.layer_count) * placement.experts_total,
        index.slabs.len,
    );

    // Every one of the 24,576 slabs, against a fresh walk of the real
    // manifest: the offsets, lengths and parts, where the bytes live, and the
    // three scales. This is the per-token work the token path no longer does,
    // done once as proof that the cached answer is the walk's.
    var records: [slab_record_max]SlabRecord = undefined;
    var compared: u64 = 0;
    for (loaded.manifest.layers, 0..) |*layer, layer_index| {
        try std.testing.expectEqual(
            @as(usize, placement.experts_total),
            layer.experts.len,
        );
        for (0..layer.experts.len) |expert| {
            const count = try slabRecords(
                &loaded.manifest,
                @intCast(layer_index),
                @intCast(expert),
                records[0..],
            );
            try std.testing.expectEqual(slab_record_max, count);
            const meta = index.meta(@intCast(layer_index), @intCast(expert));
            for (records[0..count], 0..) |record, at| {
                const extent = meta.extent(@intCast(at));
                try std.testing.expectEqual(record.offset, extent.offset);
                try std.testing.expectEqual(record.bytes, extent.bytes);
                try std.testing.expectEqual(record.part, extent.part);
                try std.testing.expectEqual(
                    record.ref.file_index,
                    extent.file_index,
                );
                try std.testing.expectEqual(
                    record.ref.file_offset,
                    extent.file_offset,
                );
            }
            try std.testing.expectEqual(
                loaded.tensorF32(records[2].ref),
                meta.scales[0],
            );
            try std.testing.expectEqual(
                loaded.tensorF32(records[6].ref),
                meta.scales[1],
            );
            try std.testing.expectEqual(
                loaded.tensorF32(records[10].ref),
                meta.scales[2],
            );
            compared += 1;
        }
    }
    std.debug.print(
        "slab index: {d} slabs compared against a fresh walk, built in {d} ms, " ++
            "{d} B\n",
        .{
            compared,
            build_ns / std.time.ns_per_ms,
            index.slabs.len * @sizeOf(SlabMeta),
        },
    );
}
