//! The caches and buffers one sequence's forward runs on.
//!
//! Everything is allocated once, at init, and reused by every forward: the
//! per-forward activation buffers (they are scratch, overwritten each time) and
//! the per-layer caches (KV, indexer keys, GDN conv ring and recurrent state),
//! which survive across decode steps until `reset`. That is the tiger-style
//! "no allocation after init" rule applied to the graph, and it is also why the
//! sizes here are derived from the config rather than measured per forward.

const std = @import("std");

const attention_kernels = @import("../kernels/attention.zig");
const gemv_kernels = @import("../kernels/gemv.zig");
const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const epochs = @import("../hw/epochs.zig");
const guards = @import("../hw/buffer.zig");
const fixtures = @import("../ref/fixtures.zig");
const forward_arena = @import("../mem/forward_arena.zig");
const placement = @import("../mem/placement.zig");
const plan_module = @import("plan.zig");
const staging_window = @import("../hw/api.zig").staging;
const typed = @import("../hw/api.zig").typed_buffer;

const assert = std.debug.assert;

/// An unallocated device buffer, as the hop ring's unused slots are spelled.
const empty_buffer = cuda_context.DeviceBuffer{ .pointer = 0, .bytes = 0 };

/// Tokens one forward may cover: a prefill of the tiny prompt plus fourteen
/// decode steps fits in 32; 64 leaves room for the full-recompute variant with
/// margin, and the arena still bounds the total sequence length.
pub const tokens_max: u32 = 64;

/// Bytes of pinned host staging every upload and download goes through.
const staging_bytes: u64 = 1 << 20;

/// Bytes of pinned host staging one **bulk** copy goes through, when the
/// request is larger than `staging_bytes`.
///
/// The 1 MiB window costs one `cuStreamSynchronize` per MiB, which is a
/// per-**row** barrier for the head: a token's logits row is 496,640 B of bf16
/// and a 66-row band is 65.5 MB of f32, so a teacher-forced readback of a band
/// was 63 copies and 63 barriers. A bulk request is one copy and one barrier.
/// The size is the logits window - the largest single transfer the head asks
/// for - so a request that does not fit it keeps the staging loop rather than
/// failing.
fn bulkStagingBytes(config: fixtures.RefConfig) u64 {
    assert(config.vocab_size > 0);
    assert(forward_arena.logits_rows > 0);

    return allocationBytes(@as(u64, forward_arena.logits_rows) *
        config.vocab_size * @sizeOf(f32));
}

/// Rounds a byte count up to a whole device allocation.
pub fn allocationBytes(bytes: u64) u64 {
    assert(bytes > 0);
    assert(@alignOf(u64) == 8);

    return (bytes + 4095) / 4096 * 4096;
}

/// The host-copy call sites `host_copy_barriers` is attributed by (I-129).
///
/// A barrier is one `cuStreamSynchronize` inside `uploadRaw`/`downloadRaw`, and
/// what it costs depends entirely on which copy issued it: a per-layer copy is
/// amortised by the chunk, a per-token one serialises the host behind the
/// device and shows up as dead time in every term after it. So the count is
/// only useful split by site, and this enum is that split.
///
/// `other` is every site that has not been given a name, counted rather than
/// assumed away: a prefill report whose `other` is zero has attributed its
/// whole barrier count, and one where it is not says so.
pub const CopySite = enum(u8) {
    /// `loadEmbeddingBf16`: the chunk's gathered embedding rows, one copy.
    embedding_rows,
    /// `uploadPositions`: the chunk's absolute positions, one copy.
    positions,
    /// `beginFiniteness`: the 8-byte guard mask, one copy per forward.
    finite_mask_seed,
    /// `finishFiniteness`: the same mask, read back once per forward.
    finite_mask_read,
    /// The per-layer router top-k readback (`moe_indices`, `tokens * top_k`).
    route_ids,
    /// `moeRoutedSlab`'s pair table: one upload per layer, chunk-wide.
    route_pairs,
    /// The grouped prefill schedule: one upload per layer, chunk-wide.
    grouped_schedule,
    /// `attendUnion`'s readback of the batch's per-row selection lists.
    selection_lists,
    /// `attendUnion`'s gather index upload, one per union batch.
    selection_index,
    /// `attendUnion`'s selection bitmap upload, one per union batch.
    selection_mask,
    /// `selectedExperts`: the cluster path's per-layer id readback.
    selected_experts,
    /// `runHeadOnly`'s one logits-band readback per `logits_rows` band.
    head_band,
    /// The head's device argmax index, one 4-byte readback per forward.
    argmax_index,
    /// The head's device argmax value, one 4-byte readback per forward.
    argmax_value,
    /// A draft step's band exponential mass, one 4-byte readback per step that
    /// asks for the drafter's per-position probability.
    head_mass,
    /// `kv_export`: parked KV rows, one copy per table range and indexed layer.
    kv_export,
    /// `kv_import`: the same rows back, one copy per table range and layer.
    kv_import,
    /// Copies no named site issued.
    other,
};

/// How many sites the attribution table holds.
pub const copy_site_count: usize = @typeInfo(CopySite).@"enum".fields.len;

/// The host-copy counters for one site: copies issued and bytes moved.
///
/// Bytes are what separates two sites that differ only in count: a per-token
/// 2.5 KiB gather and a per-token logits row are indistinguishable by copy
/// count alone and are different problems.
///
/// A copy is one staged transfer. It is **not** one barrier: `uploadRawPairAt`
/// issues two copies under one synchronise, so the copies a table reports can
/// exceed the barriers beside it and the two are printed separately.
///
/// `waits` and `wait_ns` are what the site **cost the host**: every copy here
/// is followed by one `cuStreamSynchronize`, and the time inside that call is
/// the host blocked behind whatever the device still had queued (I-130). A
/// site's copies can be small and its wait enormous, and that gap is exactly
/// the difference between host work and device work the host is waiting for.
///
/// `copy_ns` is the other half of that gap and is printed beside `wait_ns`
/// (`printCopySites`): the time inside the copy calls themselves, which is a
/// transfer rate *only* of the bytes moved. The route readback is the site
/// that needed the split - `route_ids` comes straight after the router top-k,
/// so its wait is the device reaching that launch, while `route_pairs` and
/// `grouped_schedule` one launch later are already-drained copies of the same
/// order of size. One number for both is how a device wait gets read as host
/// work.
pub const CopySiteTally = struct {
    copies: u64 = 0,
    bytes: u64 = 0,
    /// Barriers this site synchronised on (one per copy chunk).
    waits: u64 = 0,
    /// Host nanoseconds spent inside those synchronises.
    wait_ns: u64 = 0,
    /// Host nanoseconds spent inside the copy calls, before the wait.
    copy_ns: u64 = 0,
};

/// One attention layer's caches.
pub const AttentionCache = struct {
    /// `[arena, kv_heads * head_dim]`, post-RoPE keys, in the KV cache's dtype:
    /// bf16 shipped, fp16 under `INFERNO_KV_FP16` (`attention.kv_fp16`). Two
    /// bytes an element either way, so the reservation and the carve are the
    /// same under both arms.
    key: cuda_context.DeviceBuffer,
    /// `[arena, kv_heads * head_dim]`, the same dtype as `key`.
    value: cuda_context.DeviceBuffer,
    /// bf16 `[arena, index_dim]`: the indexer's per-token keys. **bf16 under both
    /// KV arms**: the indexer's key cache is not the attention KV cache.
    index_keys: cuda_context.DeviceBuffer,
    /// bf16 `[arena / compress_ratio, index_dim]`: pooled block keys.
    index_pooled: cuda_context.DeviceBuffer,
};

/// One Gated DeltaNet layer's caches.
pub const GdnCache = struct {
    /// f32 `[conv_dim, conv_kernel - 1]`, the causal conv's history ring.
    conv: cuda_context.DeviceBuffer,
    /// f32 `[value_heads, key_head_dim, value_head_dim]`.
    recurrent: cuda_context.DeviceBuffer,
};

/// One layer's persistent state; only the slot of its kind is filled.
pub const LayerCache = struct {
    attention: ?AttentionCache = null,
    gdn: ?GdnCache = null,
};

/// A byte range of an existing device allocation: the region the placement
/// reserved for state, inside the load session's one arena.
///
/// A `State` built on a `Carve` allocates nothing: every buffer is a view into
/// these bytes and the cursor only advances. The reservation decided the size
/// (`mem/placement.zig` via `weights/shard.zig`); this type only spends it.
pub const Carve = struct {
    /// The reserved bytes. Borrowed: the arena belongs to the load session.
    buffer: cuda_context.DeviceBuffer,
    /// First free byte.
    cursor: u64 = 0,

    pub fn check(self: Carve) void {
        assert(self.buffer.pointer != 0);
        assert(self.buffer.bytes > 0);
        assert(self.cursor <= self.buffer.bytes);
    }

    /// The next `bytes` bytes, rounded up to a whole allocation.
    pub fn take(self: *Carve, bytes: u64) !cuda_context.DeviceBuffer {
        assert(bytes > 0);
        assert(self.buffer.pointer != 0);

        const whole = allocationBytes(bytes);
        const start = std.mem.alignForward(u64, self.cursor, 4096);
        if (start + whole > self.buffer.bytes) {
            std.debug.print(
                "state: {d} B asked at {d} of {d} B reserved\n",
                .{ whole, start, self.buffer.bytes },
            );
            return error.StateArenaFull;
        } else {
            assert(start + whole <= self.buffer.bytes);
        }
        self.cursor = start + whole;
        return view(&self.buffer, start, whole);
    }
};

/// How many decoder layers a `State` builds caches for, and which they are.
///
/// The plan's state reservation is sized for the design's TP=4 split
/// (`stateBytesPerRank`); one rank holding every GDN layer's recurrent state is
/// 113 MB and does not fit it. A forward that walks outside the scope is a
/// `error.LayerNotCached` rather than a read of an unallocated cache.
///
/// The layers are a `LayerSet`, not one range: a stage owns at most two
/// contiguous runs (`placement.LayerSet`). Every split this engine shipped
/// before per-layer placement fills run 0 alone, so `first()` and `count()`
/// mean what the two fields they replace meant.
pub const Scope = struct {
    set: placement.LayerSet,

    /// The first layer of run 0: what the old `first` field meant.
    pub fn first(self: Scope) u32 {
        return self.set.first();
    }

    /// Layers owned across every run.
    pub fn count(self: Scope) u32 {
        return self.set.count();
    }

    /// The owned layers in ascending order, expanded into `buf`.
    pub fn layers(self: Scope, buf: *[placement.layer_count]u32) []u32 {
        return self.set.layers(buf);
    }

    pub fn contains(self: Scope, index: u32) bool {
        assert(self.count() > 0);
        assert(index < 1024);

        return self.set.contains(index);
    }

    pub fn check(self: Scope, model_layers: u32) void {
        assert(self.count() > 0);
        assert(self.set.end() <= model_layers);
    }

    /// The scope every layer of `config`.
    pub fn all(config: fixtures.RefConfig) Scope {
        assert(config.num_hidden_layers > 0);

        return .{ .set = placement.layerSetOf(.{
            .first = 0,
            .count = config.num_hidden_layers,
        }) };
    }
};

/// Which rows the `moe_expert_out` combine buffer carries, and therefore what
/// a routed expert's product is addressed by. The one statement of the choice
/// is `mem/placement.zig`'s, because the plan's reservation is what spends it;
/// this is the forward's spelling of the same name.
pub const CombineLayout = placement.CombineLayout;

/// Bytes one indexed-attention layer's keys hold: `arena` rows of
/// `num_key_value_heads * head_dim` two-byte values - bf16 or fp16, whichever
/// arm (`INFERNO_KV_FP16`) the process runs, the width being the same.
fn attentionKeyBytes(config: fixtures.RefConfig, arena: u64) u64 {
    assert(arena > 0);
    assert(config.head_dim > 0);

    const width: u64 = config.num_key_value_heads * config.head_dim;
    assert(width > 0);
    return arena * width * 2;
}

/// Bytes one layer's indexer keys hold, one per token.
fn indexerKeyBytes(config: fixtures.RefConfig, arena: u64) u64 {
    assert(arena > 0);
    assert(config.indexer_head_dim > 0);

    return arena * @as(u64, config.indexer_head_dim) * 2;
}

/// Bytes one layer's pooled indexer keys hold, one per compression ratio.
fn indexerPooledBytes(config: fixtures.RefConfig, arena: u64) u64 {
    assert(arena > 0);
    assert(config.indexer_compress_ratio > 0);

    const pooled = arena / config.indexer_compress_ratio;
    assert(pooled > 0);
    return pooled * @as(u64, config.indexer_head_dim) * 2;
}

/// Bytes one GatedDeltaNet layer's causal-conv ring holds in f32.
fn gdnConvBytes(config: fixtures.RefConfig) u64 {
    assert(config.linear_conv_kernel_dim > 1);
    assert(config.conv_dim() > 0);

    return @as(u64, config.conv_dim()) *
        (config.linear_conv_kernel_dim - 1) * @sizeOf(f32);
}

/// Bytes one GatedDeltaNet layer's recurrent state holds in f32.
fn gdnRecurrentBytes(config: fixtures.RefConfig) u64 {
    assert(config.linear_num_value_heads > 0);
    assert(config.linear_key_head_dim > 0);

    return @as(u64, config.linear_num_value_heads) *
        config.linear_key_head_dim * config.linear_value_head_dim *
        @sizeOf(f32);
}

/// One layer's cache bytes, from the config alone: what `allocateLayer` carves,
/// in one expression, so `initScoped` can assert the plan's own per-layer terms
/// are this arithmetic and not a second guess.
///
/// Every term is a **separately rounded allocation**, because that is what the
/// carve spends: `allocateLayer` takes the key, the value, the indexer's key and
/// its pooled key one at a time (`Carve.take` rounds each), and a GDN layer's
/// conv ring and recurrent state likewise. A raw sum here is short of the carve
/// by the sum of those roundings — 75,252 B at context 2,051 — which is the
/// grid defect I-085 measured, so the rounding is where the size is decided
/// rather than a correction applied to it.
pub fn cacheBytes(
    config: fixtures.RefConfig,
    kind: plan_module.BlockKind,
    arena: u64,
) u64 {
    assert(arena > 0);
    assert(config.hidden_size > 0);

    return switch (kind) {
        .indexed_attention => 2 * allocationBytes(
            attentionKeyBytes(config, arena),
        ) + allocationBytes(indexerKeyBytes(config, arena)) +
            allocationBytes(indexerPooledBytes(config, arena)),
        .linear_attention => allocationBytes(gdnConvBytes(config)) +
            allocationBytes(gdnRecurrentBytes(config)),
    };
}

/// Everything one sequence's forward needs.
pub const State = struct {
    allocator: std.mem.Allocator,
    /// The queue the host copies are issued on; the executor owns it.
    stream_handle: *cuda_context.Stream,
    config: fixtures.RefConfig,
    plan: plan_module.Plan,
    arena_length: u32,
    /// Tokens one forward may cover. `tokens_max` is the fixture's bound; a
    /// state sized for one token (the real path's stage) sets this to 1 and
    /// every buffer below shrinks with it.
    tokens_max: u32,
    /// Which combine layout `moe_expert_out` carries; see `CombineLayout`.
    combine_layout: CombineLayout,
    /// The layers this state holds caches for.
    scope: Scope,
    /// Non-null when the buffers are carved out of the placement's reserved
    /// bytes instead of allocated: then nothing here is freed individually and
    /// the arena belongs to the load session.
    carve: ?Carve,
    /// The geometry and the plan the forward's activation buffers are placed
    /// by (`mem/forward_arena.zig`). The plan is the region's size **and** every
    /// buffer's offset, so a buffer cannot be sized beside it.
    forward_geometry: forward_arena.Geometry,
    forward: forward_arena.Plan,
    /// The one region the forward's activation buffers live in, when this state
    /// was carved. Null for the fixture state, whose buffers are allocated
    /// individually at the plan's own sizes.
    forward_region: ?cuda_context.DeviceBuffer,
    allocations: std.ArrayList(cuda_context.DeviceBuffer),
    /// The windows every upload and download goes through. Their bytes never
    /// leave `hw/staging.zig`: the loop, the copy and the wait for it are the
    /// window's, so a caller cannot refill one before its copy landed (defect
    /// `9ebe28f`).
    staging: staging_window.StagingWindow,
    /// The window `downloadRaw`/`uploadRaw` use when the request is larger than
    /// `staging`. It is sized by `bulkStagingBytes`.
    bulk_staging: staging_window.StagingWindow,
    /// Host nanoseconds spent in the two halves of `downloadRaw` over this
    /// state's lifetime: issuing the D2H copy, and then waiting for it. They
    /// are split because the route readback's 540-630 us per layer is either a
    /// transfer or a wait and the two have different fixes (I-098).
    copy_ns: u64 = 0,
    wait_ns: u64 = 0,
    /// Host stream barriers this state has issued: one per
    /// `cuStreamSynchronize` inside `uploadRaw`/`downloadRaw`. It is the count
    /// I-125 asks for, because a barrier is what stops the host running ahead
    /// of the device: a per-token copy is a per-token barrier.
    host_copy_barriers: u64 = 0,
    /// `host_copy_barriers` split by the site that issued it (I-129). The total
    /// above stays the sum of these, so a table that does not add up to the
    /// count it explains is a bug in the table, not an unlisted site.
    copy_sites: [copy_site_count]CopySiteTally =
        [_]CopySiteTally{.{}} ** copy_site_count,

    // Per-forward activations, all `[tokens, ...]` for `tokens <= tokens_max`.
    /// f32 `[tokens, hyper]`: the multi-stream residual **of the slice being
    /// walked**, which is `hyper_ring[slice % hop_depth]`.
    ///
    /// Every buffer below is one buffer the forward reads and writes; this one is
    /// the exception, because a pipelined layer split hands a slice's residual to
    /// the next stage while it computes the next slice, so two slices cannot share
    /// it. `hyper_ring` is the ring; this field names the slot in play, and the
    /// forward sets it at the start of each slice. With `hop_depth == 1` — every
    /// deployment but a pipelined layer split — it is `hyper_ring[0]` for the life
    /// of the state and nothing rotates.
    hyper: cuda_context.DeviceBuffer,
    /// The layer split's hop ring: `hyper_ring[0]` is the `.hyper` claim and
    /// slots `1 .. hop_depth` are the extra residual buffers a deeper pipeline
    /// paid for out of the state reservation (`placement.hopRingBytes`). Slots at
    /// or above `hop_depth` are empty and never addressed.
    hyper_ring: [placement.hop_depth_max]cuda_context.DeviceBuffer,
    /// Slots in `hyper_ring`: 1 for every deployment but a pipelined layer split,
    /// where it is the depth of each pipeline edge (`collective.Gate.depth`).
    hop_depth: u32,
    /// f32 `[tokens, hc_count]`.
    injection: cuda_context.DeviceBuffer,
    /// f32 `[tokens, hidden]`: a block's single-stream input.
    ///
    /// Tagged (I-079): this is the buffer `moe_quantize_gathered` read as bf16.
    /// Its dtype is now part of its type, so the quantiser that declares bf16
    /// cannot be handed it.
    stream_in: typed.Buffer(f32),
    /// f32 `[tokens, hidden]`: a block's single-stream output.
    stream_out: cuda_context.DeviceBuffer,
    /// bf16 `[tokens, hidden]`: the same stream for the bf16 kernels.
    stream_bf16: typed.Buffer(typed.Bf16),
    /// f32 `[tokens, hidden]`: the final mixer's output and the logits input.
    mixed: cuda_context.DeviceBuffer,
    /// f32 `[forward_arena.logits_rows, vocab]`: **a window of the chunk's last
    /// rows**, not one row per token. The head used to write
    /// `[tokens, vocab]` — 993,280 B/token, 68 % of the old per-token term —
    /// and generation reads one row of it. `forwardHeadBf16` writes the last
    /// `min(tokens, logits_rows)` rows of the forward here, at window row
    /// `token - (tokens - rows)`, so a chunked prefill keeps the buffer small
    /// and keeps its last row; a caller that needs *every* row of a longer
    /// chunk is refused and must chunk by `logits_rows`.
    logits: cuda_context.DeviceBuffer,
    /// u32 `[1]` and f32 `[1]`: the device-side argmax.
    argmax_index: cuda_context.DeviceBuffer,
    argmax_value: cuda_context.DeviceBuffer,
    /// f32 `[1]`: one band's `sum exp(x - max)` (`ew_band_mass`), the drafter's
    /// per-position probability readout.
    head_mass: cuda_context.DeviceBuffer,
    /// The staged argmax's `(value, index)` pairs: `elementwise.argmaxPartialsBytes()`.
    argmax_partials: cuda_context.DeviceBuffer,
    /// i32 `[tokens]`: absolute positions of this forward.
    positions: cuda_context.DeviceBuffer,
    /// i32 `[1]`: gathered rows past a query's causal horizon.
    violations: cuda_context.DeviceBuffer,
    /// f32 `[arena, rotary_dim]` and int32 `[arena]` per mRoPE axis.
    ///
    /// These two are `Sealed`, not `DeviceBuffer`: `State.reset` voids them, so
    /// a read of either before `Model.fillRopeTables` runs again is the
    /// `read_before_write` error rather than a silent rotation by zero.
    rope_cos: epochs.Sealed,
    rope_sin: epochs.Sealed,
    rope_positions: cuda_context.DeviceBuffer,

    // Gated DeltaNet scratch.
    /// f32 `[tokens, conv_dim]`, `[tokens, value_dim]` and `[tokens, heads]`.
    gdn_qkv: cuda_context.DeviceBuffer,
    gdn_z: cuda_context.DeviceBuffer,
    gdn_a: cuda_context.DeviceBuffer,
    gdn_b: cuda_context.DeviceBuffer,
    /// f32 `[tokens, heads]` each.
    gdn_beta: cuda_context.DeviceBuffer,
    gdn_decay: cuda_context.DeviceBuffer,
    /// bf16 `[tokens, conv_dim]`: conv input and output.
    gdn_conv_in: cuda_context.DeviceBuffer,
    gdn_conv_out: cuda_context.DeviceBuffer,
    /// The staged int8 dense arm's `Q8_1` plane (`mem/forward_arena.zig`).
    dense_q8_plane: cuda_context.DeviceBuffer,
    /// f32 `[tokens, key_dim]` each.
    gdn_query: cuda_context.DeviceBuffer,
    gdn_key: cuda_context.DeviceBuffer,
    /// f32 `[tokens, value_dim]`.
    gdn_value: cuda_context.DeviceBuffer,
    /// bf16 `[tokens, value_dim]`: the delta rule output, the gate, the normed
    /// output.
    gdn_core: cuda_context.DeviceBuffer,
    gdn_gate: cuda_context.DeviceBuffer,
    gdn_normed: cuda_context.DeviceBuffer,
    /// f32 `[tokens, value_dim]`: the normed output upcast for `out_proj`.
    /// gdn_normed_f32 is the gated norm widened for the f32 out projection.
    gdn_normed_f32: cuda_context.DeviceBuffer,
    /// bf16 `[tokens, hidden]`: the loaded block's bf16 products before they
    /// are widened — `in_proj_b`/`in_proj_a` (a row per token, then f32) and
    /// `out_proj` (this rank's rows, then f32). A `gemv_bf16` writes bf16, and
    /// the loaded path has no f32 weight copy to project with instead.
    gdn_stage_bf16: cuda_context.DeviceBuffer,
    /// bf16 `[tokens, vocab]`: the real checkpoint's head product, one row per
    /// token, before it is widened into `logits`.
    head_bf16: cuda_context.DeviceBuffer,

    // Indexed-attention scratch.
    /// f32 `[tokens, heads * head_dim]` each: the query projection and gate.
    attn_query: cuda_context.DeviceBuffer,
    attn_gate: cuda_context.DeviceBuffer,
    /// f32 `[tokens, kv_dim]` each.
    attn_key: cuda_context.DeviceBuffer,
    attn_value: cuda_context.DeviceBuffer,
    /// bf16 `[tokens, heads * head_dim]`: normed and roped. The query is bf16
    /// under both KV arms; it is the key and the value that follow the cache.
    attn_query_bf16: cuda_context.DeviceBuffer,
    /// `[tokens, kv_dim]` each: this step's normed and roped keys and its
    /// values, in the KV cache's dtype - bf16 shipped, fp16 under
    /// `INFERNO_KV_FP16` (`attention.kv_fp16`). Two bytes an element either
    /// way, so the buffer and its claim are the same under both arms; the name
    /// says the rows rather than one of the two dtypes.
    attn_key_rows: cuda_context.DeviceBuffer,
    attn_value_rows: cuda_context.DeviceBuffer,
    /// bf16 `[tokens, index_heads, index_dim]`.
    index_query: cuda_context.DeviceBuffer,
    /// f32 `[tokens, projected_width]`.
    index_projected: cuda_context.DeviceBuffer,
    /// f32 `[indexerScoreBytes(tokens_max, arena / ratio)]`.
    index_scores: cuda_context.DeviceBuffer,
    /// u64 `[tokens, block_topk]`.
    index_partial: cuda_context.DeviceBuffer,
    /// i32 `[tokens, slots]`.
    index_selected: cuda_context.DeviceBuffer,
    /// i32 `[union_slots]` and bf16 `[union_slots, kv_dim]` each: the gather a
    /// prefill batch reads. `union_slots` is `attention.unionSlotsOf` —
    /// `prefill_union_rows x slots`, a constant — because past 2,051 visible tokens the rows of a
    /// batch no longer share one selection list (I-083) and a full batch's union
    /// is bounded by the lists themselves, not by the arena (I-084).
    gather_index: cuda_context.DeviceBuffer,
    gathered_key: cuda_context.DeviceBuffer,
    gathered_value: cuda_context.DeviceBuffer,
    /// u32 `[prefill_mma_rows, ceil(union_slots / 32)]`: the per-row bitmap over
    /// that gather, which is what keeps a batched launch exact QSA once the
    /// rows' selections diverge. Unused while the selections nest.
    selection_mask: cuda_context.DeviceBuffer,
    /// bf16 `[tokens, heads * head_dim]`: the attention output.
    attn_out: cuda_context.DeviceBuffer,
    /// f32 `[tokens, heads * head_dim]`: the same, gated.
    attn_out_f32: cuda_context.DeviceBuffer,
    attn_gated: cuda_context.DeviceBuffer,

    // MoE scratch.
    /// f32 `[tokens, num_experts]`.
    moe_logits: cuda_context.DeviceBuffer,
    /// u32 `[tokens, top_k]` and f32 `[tokens, top_k]`.
    moe_indices: cuda_context.DeviceBuffer,
    moe_weights: cuda_context.DeviceBuffer,
    /// f32 `[grouped_rows, 2 * intermediate]` and `[grouped_rows, intermediate]`.
    ///
    /// `grouped_rows` is one **batch** of the grouped MMA's gathered row span
    /// (`placement.forwardGroupedRows`), not `tokens`: the slab tier holds
    /// `top_k` experts at a time, so the W4A4 prefill path quantises a padded
    /// gather of each expert's routed rows and reuses these buffers batch by
    /// batch. The row-batched GEMV paths use the front of them at `tokens`
    /// rows, which is smaller.
    moe_gate_up: typed.Buffer(f32),
    moe_act: typed.Buffer(f32),
    /// f32 `[combine_layout.rows()][tokens, hidden]`: see `CombineLayout` for
    /// which rows and what addresses them.
    moe_expert_out: typed.Buffer(f32),
    /// u32 `[tokens, top_k]`: router **slots**, `0..top_k` in order, the same
    /// pattern for every token. The combine reads it as its index array when
    /// the layout is `.slot`, which is what makes a `[top_k]` buffer read the
    /// row the slot names rather than the row the expert id names.
    moe_slots: cuda_context.DeviceBuffer,
    /// u32 `[2][tokens * top_k]`: one layer's routed pairs, expert-major. The
    /// first half is each pair's activation row (its token), the second half
    /// the row of `moe_expert_out` its product lands in, so the slab path's
    /// row-batched GEMV reads its gather and its scatter from one upload. See
    /// `exec.Model.planRoutedPairs`.
    moe_route: cuda_context.DeviceBuffer,
    /// u32 `[2 * grouped_schedule_rows + 3 * grouped_schedule_tiles]`: one
    /// layer's grouped-MMA schedule for **every** batch, in run order - each
    /// batch's gather (`row_index`, padded with `row_invalid`), its combine
    /// destinations, and its three tile maps (expert slot, first gathered row,
    /// live rows). One upload per layer, see `exec.Model.planGroupedSchedule`.
    moe_grouped_schedule: cuda_context.DeviceBuffer,
    /// u64 `[batches][6][top_k]`: per batch, the checkpoint-order base pointer
    /// of gate, up and down and their scale arrays, indexed by the sidebar
    /// the tile map names. The slab tier's slot for an expert moves with every
    /// eviction, so these can only be filled after `prepare`.
    moe_grouped_tables: cuda_context.DeviceBuffer,
    /// The grouped decode GEMV's group table: `3 x capacity` `F32Group`
    /// records - one per expert for each of gate, up and down - which is
    /// ~1.2 KB - or the device route's rows union table: one
    /// `F32GroupPairRows` and one `F32GroupRows` record per distinct expert of
    /// a verify, up to `dense_row_rows_max * top_k` = 90 records (8,640 B).
    /// The one-row eager form fills it after `prepare` (the slab tier's slots
    /// move), uploads it on the compute stream, and reads it once per
    /// projection by `gemv_nvfp4_f32_split_grouped`; the rows device route
    /// (`exec.moeRoutedDeviceRows`) has the resolver write it in place.
    moe_gemv_groups: cuda_context.DeviceBuffer,
    /// FP4 activation fragments and scales of the gathered rows: `[grouped
    /// rows, hidden]` for the gate/up stage and `[grouped rows, intermediate]`
    /// for the down stage.
    moe_a_frag: typed.Buffer(typed.Fp4Pair),
    moe_a_scale: typed.Buffer(typed.Ue4m3),
    /// The slice's token rows quantised **once** (`INFERNO_MOE_TOKEN_FRAG`),
    /// and the identity row map that quantisation reads. See
    /// `.agents/tasks/MOE-LAUNCHES.md` §5a: the gathered quantiser pays for a
    /// token's row once per expert it routes to, and this plane is what lets
    /// `moe_gather_frag` move an entry's rows out of a plane paid for once.
    moe_token_frag: typed.Buffer(typed.Fp4Pair),
    moe_token_scale: typed.Buffer(typed.Ue4m3),
    moe_token_rows: cuda_context.DeviceBuffer,
    moe_down_frag: typed.Buffer(typed.Fp4Pair),
    moe_down_scale: typed.Buffer(typed.Ue4m3),
    /// f32 `[grouped_rows, hidden]`: the down projection in gathered row order,
    /// which `moe_scatter_rows` moves onto the combine rows.
    moe_down_out: typed.Buffer(f32),
    /// f32 `[tokens, 2 * shared]`, `[tokens, shared]`, `[tokens, hidden]`, and
    /// the gated shared output `[tokens, hidden]`.
    moe_shared_gate_up: cuda_context.DeviceBuffer,
    moe_shared_act: cuda_context.DeviceBuffer,
    moe_shared_out: cuda_context.DeviceBuffer,
    moe_shared_gated: cuda_context.DeviceBuffer,

    /// Per-layer caches, one entry per hidden layer.
    layers: [fixtures.layers_max]LayerCache = undefined,
    layer_count: u32 = 0,
    /// The speculative-decoding (MTP) module's own cache, on the rank that
    /// holds the module (`placement.rankHoldsDraft`): one indexed-attention
    /// layer's K/V and indexer tables, because the draft layer is a clone of a
    /// main indexed layer and keeps its own `[0, p)` positions. Null when
    /// `INFERNO_MTP_K` is off, or on a rank that does not hold the module.
    draft: ?AttentionCache = null,
    /// Tokens written to the caches so far.
    length: u32 = 0,
    /// Complete pooled indexer blocks so far.
    pooled_blocks: u32 = 0,

    /// Allocates every buffer and cache for `config`'s plan.
    pub fn init(
        allocator: std.mem.Allocator,
        queue: *cuda_context.Stream,
        config: fixtures.RefConfig,
        plan: plan_module.Plan,
    ) !State {
        assert(config.num_hidden_layers > 0);
        assert(plan.layer_count == config.num_hidden_layers);

        const scope = Scope.all(config);
        return initScoped(
            allocator,
            queue,
            config,
            plan,
            config.max_position_embeddings,
            tokens_max,
            tokens_max,
            // The fixture forward computes every expert and the expert-parallel
            // gather addresses a peer's product by expert id, so its combine
            // buffer is the one shape that serves both.
            .expert,
            scope,
            1,
            null,
            false,
        );
    }

    /// Allocates the same buffers under an explicit context, **walk** width,
    /// chunk, layer scope and — for the real path — a region of the load
    /// session's arena to carve them out of. One sizing formula: the shapes come
    /// from `config` either way, and only the source of the bytes differs.
    ///
    /// **`token_bound` is the walk, not the chunk.** Every forward buffer below
    /// is `[tokens, ...]` for `tokens <= token_bound`, so this is the number the
    /// forward arena is sized by and the number the model's `forward` slices a
    /// chunk into; `chunk_tokens` is what a caller may ask for, and it only
    /// decides the words this function prints (`forward_arena.zig`'s claims are
    /// all walk-scoped). The two are equal when no micro-batch is pinned.
    pub fn initScoped(
        allocator: std.mem.Allocator,
        queue: *cuda_context.Stream,
        config: fixtures.RefConfig,
        plan: plan_module.Plan,
        context_tokens: u32,
        token_bound: u32,
        chunk_tokens: u32,
        combine_layout: CombineLayout,
        scope: Scope,
        hop_depth: u32,
        carve: ?Carve,
        mtp: bool,
    ) !State {
        assert(config.num_hidden_layers > 0);
        assert(plan.layer_count == config.num_hidden_layers);
        assert(context_tokens > 0);
        assert(token_bound > 0);
        assert(chunk_tokens >= token_bound);
        assert(combine_layout.rows(
            config.num_experts,
            config.num_experts_per_tok,
        ) > 0);

        scope.check(config.num_hidden_layers);
        // The ring the reservation paid for, before a byte is carved: a depth the
        // placement cannot size is refused here rather than carving a ring that
        // does not add up to the reservation (`reserved.buffer.bytes` below).
        if (hop_depth == 0 or hop_depth > placement.hop_depth_max) {
            return error.HopDepthOutOfRange;
        } else {
            assert(hop_depth >= 1 and hop_depth <= placement.hop_depth_max);
        }
        // The layers this carve is sized for, as the placement's own spelling:
        // the reservation is a sum over the scope, so a rank that owns twelve
        // layers reserves a quarter of the KV and of the layer schedule's state
        // (`DESIGN-layer-split.md` §4). The whole scope is `whole_range`, which
        // is what every deployment but a layer split passes, so the arithmetic
        // below is the single-rank one byte for byte.
        //
        // Run 0 is the whole scope for every split that ships - run 1 is empty
        // until per-layer placement populates it - and the reservation itself is
        // sized from `layersOf`, which names the first run.
        const range = scope.set.runs[0];
        if (carve) |reserved| {
            reserved.check();
            // The plan's reservation is what this carve spends, term for term:
            // KV at the dtype the caches are written in, and state as the layer
            // schedule's own cache bytes plus the forward buffers. Checked here,
            // on the region itself, because a reservation that lies about its
            // size has now failed three times as an allocation error at the far
            // end (state, workspace, kernel modules).
            // `mtp` here is the caller's statement that this rank holds the
            // draft module's state; the reservation it is checked against was
            // sized by the same flag (`weights/shard.zig`'s `planRank`), so the
            // draft's KV and indexer are terms of this equality and not a
            // constant folded into one.
            assert(reserved.buffer.bytes ==
                placement.kvBytesPerRankFor(context_tokens, range, mtp) +
                    placement.stateBytesPerRankFor(
                        context_tokens,
                        combine_layout,
                        token_bound,
                        range,
                        hop_depth,
                        mtp,
                    ));
            // One spelling of the per-layer sizes: the config's shapes and the
            // plan's constants must be the same arithmetic for both kinds.
            assert(cacheBytes(config, .linear_attention, context_tokens) ==
                placement.gdnLayerStateBytes());
            assert(cacheBytes(config, .indexed_attention, context_tokens) ==
                placement.attentionLayerKvBytes(context_tokens) +
                    placement.attentionLayerIndexerBytes(context_tokens));
        } else {
            assert(carve == null);
        }
        const arena_length = context_tokens;
        var window = try staging_window.StagingWindow.init(staging_bytes);
        // The `State` below owns this window from construction (`release` frees
        // it), so there is no `errdefer window.deinit()` beside it: two owners
        // of one pinned allocation is a double `cuMemFreeHost`, which logged
        // `driver_invalid_value` on this function's failure path and made
        // I-085's carve overrun look like a second driver defect. The struct
        // literal in between cannot fail — so the one fallible step after the
        // window, the bulk window's own allocation, frees it by hand: with the
        // struct built, `release` owns both.
        const bulk_staging = staging_window.StagingWindow.init(
            bulkStagingBytes(config),
        ) catch |err| {
            window.deinit();
            return err;
        };
        var state = State{
            .allocator = allocator,
            .draft = null,
            .stream_handle = queue,
            .config = config,
            .plan = plan,
            .arena_length = arena_length,
            .tokens_max = token_bound,
            .combine_layout = combine_layout,
            .scope = scope,
            .carve = carve,
            .forward_geometry = undefined,
            .forward = .{ .total = 0 },
            .forward_region = null,
            .allocations = std.ArrayList(cuda_context.DeviceBuffer).init(allocator),
            .staging = window,
            .bulk_staging = bulk_staging,
            .hyper = undefined,
            .hyper_ring = [_]cuda_context.DeviceBuffer{empty_buffer} **
                placement.hop_depth_max,
            .hop_depth = hop_depth,
            .injection = undefined,
            .stream_in = undefined,
            .stream_out = undefined,
            .stream_bf16 = undefined,
            .mixed = undefined,
            .logits = undefined,
            .argmax_index = undefined,
            .argmax_value = undefined,
            .head_mass = undefined,
            .argmax_partials = undefined,
            .positions = undefined,
            .violations = undefined,
            .rope_cos = undefined,
            .rope_sin = undefined,
            .rope_positions = undefined,
            .gdn_qkv = undefined,
            .gdn_z = undefined,
            .gdn_a = undefined,
            .gdn_b = undefined,
            .gdn_beta = undefined,
            .gdn_decay = undefined,
            .gdn_conv_in = undefined,
            .gdn_conv_out = undefined,
            .dense_q8_plane = undefined,
            .gdn_query = undefined,
            .gdn_key = undefined,
            .gdn_value = undefined,
            .gdn_core = undefined,
            .gdn_gate = undefined,
            .gdn_normed = undefined,
            .gdn_normed_f32 = undefined,
            .gdn_stage_bf16 = undefined,
            .head_bf16 = undefined,
            .attn_query = undefined,
            .attn_gate = undefined,
            .attn_key = undefined,
            .attn_value = undefined,
            .attn_query_bf16 = undefined,
            .attn_key_rows = undefined,
            .attn_value_rows = undefined,
            .index_query = undefined,
            .index_projected = undefined,
            .index_scores = undefined,
            .index_partial = undefined,
            .index_selected = undefined,
            .gather_index = undefined,
            .gathered_key = undefined,
            .gathered_value = undefined,
            .selection_mask = undefined,
            .attn_out = undefined,
            .attn_out_f32 = undefined,
            .attn_gated = undefined,
            .moe_logits = undefined,
            .moe_indices = undefined,
            .moe_weights = undefined,
            .moe_gate_up = undefined,
            .moe_act = undefined,
            .moe_expert_out = undefined,
            .moe_slots = undefined,
            .moe_route = undefined,
            .moe_grouped_schedule = undefined,
            .moe_grouped_tables = undefined,
            .moe_gemv_groups = undefined,
            .moe_a_frag = undefined,
            .moe_a_scale = undefined,
            .moe_token_frag = undefined,
            .moe_token_scale = undefined,
            .moe_token_rows = undefined,
            .moe_down_frag = undefined,
            .moe_down_scale = undefined,
            .moe_down_out = undefined,
            .moe_shared_gate_up = undefined,
            .moe_shared_act = undefined,
            .moe_shared_out = undefined,
            .moe_shared_gated = undefined,
        };
        errdefer state.release();
        try state.allocateForwardBuffers();
        try state.allocateHopRing();
        try state.allocateRope();
        try state.allocateLayers();
        if (mtp) {
            try state.allocateDraft();
        } else {
            assert(state.draft == null);
        }
        // A fresh state is a start-of-sequence state, which includes the
        // combine's slot pattern: `reset` restores the same thing after it
        // zeroes the buffers.
        try state.fillCombineSlots();
        // Same statement for the token-major quantisation's identity map, and
        // after the claims for the same reason: it is a copy through the
        // staging window, which the claims above are what size.
        try state.fillTokenRows();
        // With a carve, the region's cursor is the plan's own total, term for
        // term: this scope's layer caches, the mRoPE tables and the forward
        // arena. A buffer added here without a claim fails on the first load
        // instead of under-reserving a reservation nobody re-measures.
        if (state.carve) |carved| {
            var owned: [placement.layer_count]u32 = undefined;
            var layers: u64 = 0;
            for (scope.layers(&owned)) |index| {
                const kind: plan_module.BlockKind =
                    state.plan.layer(@intCast(index)).kind;
                layers += cacheBytes(config, kind, arena_length);
            }
            // The arena the carve spends, from the plan that placed it: the
            // slope, the fixed part and the reservation it came out of. The
            // chunk itself is derived at load from the rank's free VRAM and
            // capped at the measured throughput optimum
            // (`placement.placeMeasured`), and `weights/shard.zig`'s rank
            // report prints it beside the same numbers.
            const slope: u64 = if (token_bound > 1)
                placement.forwardPerToken(combine_layout, token_bound)
            else
                0;
            // The thread's own bound, not the ceiling: `token_bound` is the
            // chunk the load chose, and it is the measured throughput optimum
            // (`placement.chunk_tokens_optimum`) whenever the card could afford
            // it — so state it with the reason here. A 1,024-token arena read as
            // "the card ran out" is the assumption stage 84 retired (4,096 is
            // 3.3 % *worse* per token than 1,024).
            const width_reason: []const u8 = if (token_bound < chunk_tokens)
                "a micro-batch of a wider chunk, so the arena is the walk's"
            else if (token_bound == placement.chunk_tokens_optimum)
                "the measured throughput optimum, not the ceiling"
            else if (token_bound < placement.chunk_tokens_optimum)
                "narrower than the measured optimum"
            else
                "a pinned chunk above the measured optimum";
            // The PLE block's own reservation at this chunk, not its slope: the
            // block is opened for `ple.run_tile_tokens` and the forward walks a
            // wider chunk in tiles of that width, so the term **stops growing**
            // at the tile and a per-token slope quoted past it would be a lie.
            const ple_growth: u64 = placement.pleBlockGrowth(chunk_tokens);
            std.debug.print(
                "loaded: forward arena: {d} B at a {d}-token walk of a {d}-token " ++
                    "chunk ({s}; ceiling {d}), {d} B/token, saturating: {d} B " ++
                    "once; PLE block +{d} B at this chunk -> {d} B/token of " ++
                    "forward scratch, of the {d} B state carve\n",
                .{
                    state.forward.total,
                    token_bound,
                    chunk_tokens,
                    width_reason,
                    placement.chunk_tokens_max(),
                    slope,
                    // Saturating, because a slope read between two adjacent
                    // bounds can exceed the average: a claim that crosses its
                    // own page rounding moves more than its per-token share.
                    state.forward.total -| slope * @as(u64, token_bound),
                    ple_growth,
                    slope + ple_growth / @as(u64, token_bound),
                    carved.cursor,
                },
            );
            const draft_bytes: u64 = if (mtp)
                placement.mtpStateBytes(context_tokens)
            else
                0;
            assert(carved.cursor == layers + draft_bytes +
                placement.ropeStateBytes(context_tokens) +
                state.forward.total +
                placement.hopRingBytes(combine_layout, token_bound, hop_depth));
        } else {
            assert(carve == null);
        }
        assert(state.length == 0);
        assert(state.pooled_blocks == 0);
        return state;
    }

    /// Frees every buffer, the staging window and the caches.
    pub fn deinit(self: *State) void {
        assert(self.layer_count > 0);
        assert(self.allocations.items.len > 0);

        self.release();
        self.layer_count = 0;
    }

    /// Forgets every cached token: the caches return to their init state.
    ///
    /// The zero fill is `epochs.fillVoid`, which also voids each buffer's write
    /// epoch: after a reset nothing may be *read* until a data path writes it
    /// again. A reset that only zeroed memory was the mRoPE bug — the tables
    /// were wiped and read back as zeros with no error anywhere.
    ///
    /// `moe_slots` is the one forward buffer whose content is a **constant
    /// pattern** rather than something a lane writes per forward, so the fill
    /// that zeroes it restores that pattern itself. It used to be rewritten by
    /// `exec.Model.reset` alone, which made every other caller of this function
    /// — `loaded.measureMixer` is one — leave the combine reading ten zeroes:
    /// every token then sums slot 0's product ten times, which is finite,
    /// plausible and wrong (I-066, and the top-1 5/5 -> 3/5 that found it).
    /// Restoring it here is the invariant, not a workaround: whatever zeroes a
    /// buffer owns what that buffer must hold afterwards.
    pub fn reset(self: *State) !void {
        assert(self.arena_length > 0);
        assert(self.layer_count > 0);

        if (self.forward_region) |region| {
            // One region, one zero fill, and every claim voided. The aliased
            // buffers share bytes, so filling each of them would zero the same
            // region several times over; `fillVoid` voids the address it fills
            // and `markEmpty` voids each claim's own base, because the epoch
            // registry is keyed by base address and one region is many bases.
            try epochs.fillVoid(region, self.stream());
        } else {
            assert(self.forward_region == null);
        }
        for (self.allocations.items) |buffer| {
            if (self.isInForwardRegion(&buffer)) {
                epochs.markEmpty(buffer.pointer);
            } else {
                // The mRoPE tables, the position grid and — with no carve — the
                // whole forward are outside the region and are filled one by
                // one, which is also their epoch's own void.
                try epochs.fillVoid(buffer, self.stream());
            }
        }
        try self.fillCombineSlots();
        // The token-major quantisation's identity row map is a constant of the
        // same kind, and the fill above zeroed it: a `tokens_max`-long run of
        // zeroes sends every identity row to row 0, so the token-major plane
        // holds token 0's rows in every tile and every `moe_gather_frag` reads
        // them. Finite, plausible and wrong - the I-066 class, and it made a
        // 512-token KLD read 5.33 with `INFERNO_MOE_TOKEN_FRAG` on.
        try self.fillTokenRows();
        self.length = 0;
        self.pooled_blocks = 0;
        assert(self.length == 0);
    }

    /// Writes the router-slot index array the combine reads when the layout is
    /// `.slot`.
    ///
    /// `model_moe_combine` computes
    /// `expert_out[indices[token * top_k + slot] * tokens + token]`, so a
    /// `[top_k]` buffer needs the *slot* there rather than the expert id
    /// `moe_indices` holds. The pattern is the same for every token
    /// (`0..top_k` in order) and never changes, which is why it lives here and
    /// not in a forward: a forward that had to remember it is a forward that
    /// can forget.
    /// Writes the identity row map the token-major quantisation reads: row `i`
    /// of the slice is row `i` of `stream_in`.
    ///
    /// A constant, like `fillCombineSlots`, and for the same reason: a forward
    /// that had to remember it is a forward that can forget. The quantiser's
    /// `row_index` exists because the *routed* rows are gathered; over a slice's
    /// own rows the map is the identity.
    pub fn fillTokenRows(self: *State) !void {
        assert(self.tokens_max > 0);
        assert(self.moe_token_rows.bytes >= @as(u64, self.tokens_max) * 4);
        const count: usize = self.tokens_max;
        const rows = self.allocator.alloc(u32, count) catch
            return error.OutOfMemory;
        defer self.allocator.free(rows);
        for (rows, 0..) |*entry, index| {
            assert(index < count);
            entry.* = @intCast(index);
        }
        try self.uploadRaw(&self.moe_token_rows, std.mem.sliceAsBytes(rows));
    }

    pub fn fillCombineSlots(self: *State) !void {
        assert(self.tokens_max > 0);
        assert(self.config.num_experts_per_tok > 0);

        const top_k: usize = self.config.num_experts_per_tok;
        const count: usize = @as(usize, self.tokens_max) * top_k;
        assert(self.moe_slots.bytes >= @as(u64, count) * 4);
        const slots = self.allocator.alloc(u32, count) catch
            return error.OutOfMemory;
        defer self.allocator.free(slots);
        for (slots, 0..) |*entry, index| {
            assert(index < count);
            entry.* = @intCast(index % top_k);
        }
        try self.uploadRaw(&self.moe_slots, std.mem.sliceAsBytes(slots));
    }

    /// Zeroes one layer's caches — the causal conv's history ring and the
    /// recurrent state — and nothing else. The block harness's reset: the
    /// whole-state reset also voids the mRoPE tables and every forward buffer,
    /// none of which one block run reads, and a loaded model has no PLE id
    /// stream for `Model.reset` to clear.
    pub fn resetLayer(self: *State, index: u32) !void {
        assert(index < self.layer_count);
        assert(self.scope.count() > 0);

        if (!self.hasLayer(index)) {
            return error.LayerNotCached;
        } else {
            assert(self.hasLayer(index));
        }
        const layer = &self.layers[index];
        if (layer.gdn) |cache| {
            try epochs.fillVoid(cache.conv, self.stream());
            try epochs.fillVoid(cache.recurrent, self.stream());
        } else {
            assert(layer.gdn == null);
        }
        if (layer.attention) |cache| {
            // The KV rows and the indexer's keys are as much this layer's state
            // as the conv ring is a GDN layer's: a prefill that starts again at
            // position 0 must not read the previous sequence's rows.
            try epochs.fillVoid(cache.key, self.stream());
            try epochs.fillVoid(cache.value, self.stream());
            try epochs.fillVoid(cache.index_keys, self.stream());
            try epochs.fillVoid(cache.index_pooled, self.stream());
        } else {
            assert(layer.attention == null);
        }
    }

    /// Frees the buffers; safe on a partially constructed state.
    fn release(self: *State) void {
        assert(self.allocator.vtable != undefined);

        for (self.allocations.items) |buffer| {
            if (self.carve != null) {
                // Carved out of the load session's arena: the bytes are that
                // allocation's and only the epoch entry is ours.
                epochs.forget(buffer.pointer);
            } else {
                guards.free(&buffer) catch |err| {
                    std.log.err(
                        "cannot free a state buffer: {s}",
                        .{@errorName(err)},
                    );
                };
            }
        }
        self.allocations.deinit();
        self.staging.deinit();
        self.bulk_staging.deinit();
    }

    /// Allocates the per-forward activation buffers: **one region**, placed by
    /// `mem/forward_arena.zig`'s lifetime plan, and one view per named buffer.
    ///
    /// The 68 individual pushes this replaces each spent a page-rounded
    /// allocation and each sized itself from an expression restated beside the
    /// reservation's. Both are gone: `forward_arena.bytesOf` is the size (moved
    /// out of here, not changed) and `forward_arena.plan()` is the layout, so
    /// the region the carve takes and the offsets the buffers sit at are one
    /// plan. A buffer this forward uses but the plan does not claim cannot be
    /// allocated at all, which is the invariance the old 66-term sum could only
    /// assert after the fact.
    ///
    /// **What aliasing costs, stated.** Two buffers with disjoint phase
    /// lifetimes share bytes, so a write to one provably ends before the other
    /// is read. The proof is checked at runtime by the epoch registry: every
    /// claim is opened here with its own base address, so a forward that reads
    /// before writing fails with `read_before_write` and names the buffer. That
    /// is why the plan refuses to give two claims one base — one address is one
    /// epoch, and a shared base would blind exactly this check.
    fn allocateForwardBuffers(self: *State) !void {
        assert(self.tokens_max > 0);
        assert(self.config.hidden_size > 0);

        const rows: u32 = self.combine_layout.rows(
            self.config.num_experts,
            self.config.num_experts_per_tok,
        );
        assert(rows > 0);
        self.forward_geometry = forward_arena.Geometry.fromConfig(self.config);
        self.forward = forward_arena.plan(
            self.forward_geometry,
            self.tokens_max,
            rows,
        );
        assert(self.forward.total > 0);
        if (self.carve) |*reserved| {
            // One allocation, the plan's own total. `Carve.take` rounds it to a
            // page, which `plan` has already done, so the region is exactly what
            // the reservation promised.
            self.forward_region = try reserved.take(self.forward.total);
            assert(self.forward_region.?.bytes >= self.forward.total);
        } else {
            assert(self.forward_region == null);
        }

        self.hyper = try self.claim(.hyper);
        self.injection = try self.claim(.injection);
        self.stream_in = try self.claimTyped(f32, .stream_in);
        self.stream_out = try self.claim(.stream_out);
        self.stream_bf16 = try self.claimTyped(typed.Bf16, .stream_bf16);
        self.mixed = try self.claim(.mixed);
        self.logits = try self.claim(.logits);
        self.argmax_index = try self.claim(.argmax_index);
        self.argmax_value = try self.claim(.argmax_value);
        self.head_mass = try self.claim(.head_mass);
        self.argmax_partials = try self.claim(.argmax_partials);
        self.positions = try self.claim(.positions);
        self.violations = try self.claim(.violations);
        self.rope_positions = try self.push("rope_positions", self.arena_length * 4);

        self.gdn_qkv = try self.claim(.gdn_qkv);
        self.gdn_z = try self.claim(.gdn_z);
        self.gdn_a = try self.claim(.gdn_a);
        self.gdn_b = try self.claim(.gdn_b);
        self.gdn_beta = try self.claim(.gdn_beta);
        self.gdn_decay = try self.claim(.gdn_decay);
        self.gdn_conv_in = try self.claim(.gdn_conv_in);
        self.gdn_conv_out = try self.claim(.gdn_conv_out);
        self.dense_q8_plane = try self.claim(.dense_q8_plane);
        self.gdn_query = try self.claim(.gdn_query);
        self.gdn_key = try self.claim(.gdn_key);
        self.gdn_value = try self.claim(.gdn_value);
        self.gdn_core = try self.claim(.gdn_core);
        self.gdn_gate = try self.claim(.gdn_gate);
        self.gdn_normed = try self.claim(.gdn_normed);
        self.gdn_normed_f32 = try self.claim(.gdn_normed_f32);
        self.gdn_stage_bf16 = try self.claim(.gdn_stage_bf16);
        self.head_bf16 = try self.claim(.head_bf16);

        self.attn_query = try self.claim(.attn_query);
        self.attn_gate = try self.claim(.attn_gate);
        self.attn_key = try self.claim(.attn_key);
        self.attn_value = try self.claim(.attn_value);
        self.attn_query_bf16 = try self.claim(.attn_query_bf16);
        self.attn_key_rows = try self.claim(.attn_key_rows);
        self.attn_value_rows = try self.claim(.attn_value_rows);
        self.index_query = try self.claim(.index_query);
        self.index_projected = try self.claim(.index_projected);
        self.index_scores = try self.claim(.index_scores);
        self.index_partial = try self.claim(.index_partial);
        self.index_selected = try self.claim(.index_selected);
        self.gather_index = try self.claim(.gather_index);
        self.gathered_key = try self.claim(.gathered_key);
        self.gathered_value = try self.claim(.gathered_value);
        self.selection_mask = try self.claim(.selection_mask);
        self.attn_out = try self.claim(.attn_out);
        self.attn_out_f32 = try self.claim(.attn_out_f32);
        self.attn_gated = try self.claim(.attn_gated);

        self.moe_logits = try self.claim(.moe_logits);
        self.moe_indices = try self.claim(.moe_indices);
        self.moe_weights = try self.claim(.moe_weights);
        self.moe_gate_up = try self.claimTyped(f32, .moe_gate_up);
        self.moe_act = try self.claimTyped(f32, .moe_act);
        self.moe_down_out = try self.claimTyped(f32, .moe_down_out);
        self.moe_a_frag = try self.claimTypedBytes(typed.Fp4Pair, .moe_a_frag);
        self.moe_a_scale = try self.claimTypedBytes(typed.Ue4m3, .moe_a_scale);
        self.moe_token_frag = try self.claimTypedBytes(typed.Fp4Pair, .moe_token_frag);
        self.moe_token_scale = try self.claimTypedBytes(typed.Ue4m3, .moe_token_scale);
        self.moe_token_rows = try self.claim(.moe_token_rows);
        self.moe_down_frag = try self.claimTypedBytes(typed.Fp4Pair, .moe_down_frag);
        self.moe_down_scale = try self.claimTypedBytes(typed.Ue4m3, .moe_down_scale);
        self.moe_grouped_schedule = try self.claim(.moe_grouped_schedule);
        self.moe_grouped_tables = try self.claim(.moe_grouped_tables);
        self.moe_gemv_groups = try self.claim(.moe_gemv_groups);
        self.moe_expert_out = try self.claimTyped(f32, .moe_expert_out);
        self.moe_slots = try self.claim(.moe_slots);
        self.moe_route = try self.claim(.moe_route);
        self.moe_shared_gate_up = try self.claim(.moe_shared_gate_up);
        self.moe_shared_act = try self.claim(.moe_shared_act);
        self.moe_shared_out = try self.claim(.moe_shared_out);
        self.moe_shared_gated = try self.claim(.moe_shared_gated);
        assert(self.staging.bytes() >= staging_bytes);
    }

    /// Allocates the layer split's hop ring: the residual buffers a pipelined
    /// stage hands its slices across.
    ///
    /// **Slot 0 is the working `state.hyper`** the forward already had, so
    /// `hop_depth == 1` allocates nothing and every deployment but a pipelined
    /// layer split is byte for byte the state it was before the ring existed.
    /// Slots `1 .. hop_depth` are one residual each — `[tokens, hyper]` f32,
    /// 160 MiB at a 4,096-token walk — and they are carved from the same
    /// reservation as the arena, which is why `placement.hopRingBytes` is a term
    /// of `stateBytesPerRankFor` and why `initScoped`'s cursor assert counts
    /// them.
    fn allocateHopRing(self: *State) !void {
        assert(self.hop_depth >= 1);
        assert(self.hop_depth <= placement.hop_depth_max);
        assert(self.hyper_ring.len == placement.hop_depth_max);

        // Slot 0 is the claim the arena already holds, whatever the depth: a
        // depth of one means the ring *is* the working buffer.
        self.hyper_ring[0] = self.hyper;
        self.hyper = self.hyper_ring[0];
        const rows = self.combine_layout.rows(
            self.config.num_experts,
            self.config.num_experts_per_tok,
        );
        const slot_bytes = forward_arena.bytesOf(
            self.forward_geometry,
            .hyper,
            self.tokens_max,
            rows,
        );
        assert(slot_bytes > 0);
        assert(slot_bytes == self.hyper.bytes);
        var slot: u32 = 1;
        while (slot < self.hop_depth) : (slot += 1) {
            const index = @as(usize, slot);
            self.hyper_ring[index] = try self.push("hop_ring.slot", slot_bytes);
            assert(self.hyper_ring[index].bytes >= slot_bytes);
        }
        assert(self.hyper_ring[0].pointer == self.hyper.pointer);
    }

    /// The residual buffer slice `slice` of a forward writes, from the ring.
    ///
    /// One spelling of the rotation, because the slot index is the hop's
    /// arithmetic: the producer published slice `k` into slot `k % hop_depth` and
    /// the consumer reads that slot, so a stage whose index disagrees with its
    /// neighbour's reads another slice's residual. That is why the depth is
    /// process-wide (`placement.hopRingBytes` sized it from the same number).
    pub fn residualForSlice(self: *State, slice: u32) cuda_context.DeviceBuffer {
        assert(self.hop_depth >= 1);
        assert(self.hop_depth <= placement.hop_depth_max);
        assert(slice < std.math.maxInt(u32) / 2);

        const slot = slice % self.hop_depth;
        const buffer = self.hyper_ring[@intCast(slot)];
        assert(buffer.pointer != 0);
        assert(buffer.bytes >= self.hyper.bytes);
        return buffer;
    }

    /// Whether `buffer` is one of the forward arena's claims, i.e. bytes inside
    /// the one carved region rather than an allocation of its own.
    fn isInForwardRegion(self: *const State, buffer: *const cuda_context.DeviceBuffer) bool {
        assert(buffer.pointer != 0);
        assert(buffer.bytes > 0);

        const region = self.forward_region orelse return false;
        return buffer.pointer >= region.pointer and
            buffer.pointer < region.pointer + region.bytes;
    }

    /// The bytes `which` occupies in this forward's arena at this state's token
    /// bound, from the plan that placed it.
    fn claimBytes(self: *const State, which: forward_arena.Buffer) u64 {
        assert(self.tokens_max > 0);
        assert(self.forward.total > 0);

        const bytes = forward_arena.bytesOf(
            self.forward_geometry,
            which,
            self.tokens_max,
            self.combine_layout.rows(
                self.config.num_experts,
                self.config.num_experts_per_tok,
            ),
        );
        assert(bytes > 0);
        assert(self.forward.at(which) + bytes <= self.forward.total);
        return bytes;
    }

    /// One forward buffer at its planned offset: a view into the carved region
    /// when there is one, an allocation of its own when there is not (the
    /// fixture state, which has no reservation to carve).
    fn claimSealed(
        self: *State,
        which: forward_arena.Buffer,
    ) !epochs.Sealed {
        const bytes = self.claimBytes(which);
        if (self.forward_region) |region| {
            const carved = view(&region, self.forward.at(which), bytes);
            // The label is the claim's own name, so an epoch refusal names the
            // buffer the plan placed rather than a call site's spelling.
            const writable = try epochs.open(@tagName(which), carved, .must_write);
            const sealed = writable.seal();
            try self.allocations.append(sealed.device());
            assert(sealed.device().bytes >= bytes);
            return sealed;
        } else {
            assert(self.forward_region == null);
        }
        const writable = try guards.allocate(
            @tagName(which),
            allocationBytes(bytes),
            self.stream(),
            .must_write,
        );
        const sealed = writable.seal();
        const device = sealed.device();
        errdefer guards.free(&device) catch {};
        try self.allocations.append(device);
        return sealed;
    }

    /// `claimSealed`, as the raw view the forward's kernels take.
    fn claim(self: *State, which: forward_arena.Buffer) !cuda_context.DeviceBuffer {
        const sealed = try self.claimSealed(which);
        return sealed.device();
    }

    /// `claimSealed`, addressed in elements of `T`.
    fn claimTyped(
        self: *State,
        comptime T: type,
        which: forward_arena.Buffer,
    ) !typed.Buffer(T) {
        typed.requireElementUnits(T);
        const bytes = self.claimBytes(which);
        assert(bytes % @sizeOf(T) == 0);
        const sealed = try self.claimSealed(which);
        const buffer = typed.Buffer(T).fromSealed(sealed);
        assert(buffer.raw.bytes >= bytes);
        return buffer;
    }

    /// `claimSealed`, for a buffer whose bytes come from a packed layout
    /// (`forward_arena.groupedFragmentBytes`/`groupedScaleBytes`): the unit is
    /// bytes and the element type only says how the kernels address it.
    fn claimTypedBytes(
        self: *State,
        comptime T: type,
        which: forward_arena.Buffer,
    ) !typed.Buffer(T) {
        const bytes = self.claimBytes(which);
        assert(bytes % @sizeOf(T) == 0);
        const sealed = try self.claimSealed(which);
        const buffer = typed.Buffer(T).fromSealed(sealed);
        assert(buffer.raw.bytes >= bytes);
        return buffer;
    }

    /// Allocates the mRoPE cos/sin tables and their position grid.
    fn allocateRope(self: *State) !void {
        assert(self.arena_length > 0);
        assert(self.config.rotary_dim() > 0);

        const rotary: u64 = self.config.rotary_dim();
        self.rope_cos = try self.pushSealed("rope_cos", self.arena_length * rotary * 4);
        self.rope_sin = try self.pushSealed("rope_sin", self.arena_length * rotary * 4);
        assert(self.rope_positions.bytes >= @as(u64, self.arena_length) * 4);
    }

    /// Allocates one cache set per layer in scope.
    fn allocateLayers(self: *State) !void {
        assert(self.config.num_hidden_layers <= fixtures.layers_max);
        assert(self.arena_length > 0);

        const scope = self.scope;
        scope.check(self.config.num_hidden_layers);
        var owned: [placement.layer_count]u32 = undefined;
        for (scope.layers(&owned)) |index| {
            self.layers[index] = try self.allocateLayer(index);
            self.layer_count += 1;
        }
        assert(self.layer_count == scope.count());
    }

    /// Whether this state holds a cache for decoder layer `index`; a forward
    /// outside the scope is a refusal, not a read of unallocated bytes.
    pub fn hasLayer(self: *const State, index: u32) bool {
        assert(self.scope.count() > 0);

        return self.scope.contains(index);
    }

    /// Allocates the draft module's own cache: K and V (two allocations) and
    /// the indexer's key and pooled-key tables, sized exactly as one indexed
    /// attention layer's (`placement.mtpKvBytes` + `placement.mtpIndexerBytes`).
    fn allocateDraft(self: *State) !void {
        assert(self.draft == null);
        assert(self.arena_length > 0);
        const arena: u64 = self.arena_length;
        self.draft = .{
            .key = try self.push("mtp.key", attentionKeyBytes(self.config, arena)),
            .value = try self.push("mtp.value", attentionKeyBytes(self.config, arena)),
            .index_keys = try self.push(
                "mtp.index_keys",
                indexerKeyBytes(self.config, arena),
            ),
            .index_pooled = try self.push(
                "mtp.index_pooled",
                indexerPooledBytes(self.config, arena),
            ),
        };
    }

    /// Allocates the cache set of layer `index`.
    fn allocateLayer(self: *State, index: u32) !LayerCache {
        assert(index < self.config.num_hidden_layers);
        const kind: plan_module.BlockKind = switch (self.config.layer_types[index]) {
            .linear_attention => .linear_attention,
            .indexed_attention => .indexed_attention,
        };
        assert(self.plan.layer(index).kind == kind);

        const arena: u64 = self.arena_length;
        var cache = LayerCache{};
        switch (self.plan.layer(index).kind) {
            .indexed_attention => cache.attention = .{
                .key = try self.push(
                    "attention.key",
                    attentionKeyBytes(self.config, arena),
                ),
                .value = try self.push(
                    "attention.value",
                    attentionKeyBytes(self.config, arena),
                ),
                .index_keys = try self.push(
                    "attention.index_keys",
                    indexerKeyBytes(self.config, arena),
                ),
                .index_pooled = try self.push(
                    "attention.index_pooled",
                    indexerPooledBytes(self.config, arena),
                ),
            },
            .linear_attention => cache.gdn = .{
                .conv = try self.push(
                    "gdn.conv",
                    gdnConvBytes(self.config),
                ),
                .recurrent = try self.push(
                    "gdn.recurrent",
                    gdnRecurrentBytes(self.config),
                ),
            },
        }
        assert(cacheBytes(self.config, self.plan.layer(index).kind, arena) > 0);
        return cache;
    }

    /// Allocates one buffer and tracks it for `deinit`.
    ///
    /// `label` names the allocation in a guard-band report and in an epoch
    /// error; allocation itself goes through `hw/buffer.zig`, so the canary
    /// band and the write epoch are both decided in one place.
    fn push(
        self: *State,
        comptime label: []const u8,
        bytes: u64,
    ) !cuda_context.DeviceBuffer {
        assert(label.len > 0);
        assert(bytes > 0);

        const sealed = try self.pushSealed(label, bytes);
        return sealed.device();
    }

    /// `push`, addressed in elements of `T`: the byte count is derived from the
    /// element size, so a tagged buffer's size cannot be stated in a different
    /// dtype than its type. Refuses a one-byte element type, where the element
    /// count and the byte count are the same number and the call site would not
    /// say which it meant; those go through `pushTypedBytes`.
    fn pushTyped(
        self: *State,
        comptime T: type,
        comptime label: []const u8,
        elements: u64,
    ) !typed.Buffer(T) {
        typed.requireElementUnits(T);
        assert(elements > 0);
        assert(label.len > 0);

        return self.pushTypedBytes(T, label, elements * @sizeOf(T));
    }

    /// `push`, addressed in **bytes** of `T`: for a buffer whose size comes from
    /// a byte-oriented layout helper (`placement.groupedFragmentBytes`,
    /// `placement.groupedScaleBytes`), so the call site states the unit the
    /// helper already returns instead of dividing by an element size of one.
    fn pushTypedBytes(
        self: *State,
        comptime T: type,
        comptime label: []const u8,
        bytes: u64,
    ) !typed.Buffer(T) {
        assert(bytes > 0);
        assert(bytes % @sizeOf(T) == 0);
        assert(label.len > 0);

        const sealed = try self.pushSealed(label, bytes);
        const buffer = typed.Buffer(T).fromSealed(sealed);
        assert(buffer.raw.bytes >= bytes);
        return buffer;
    }

    /// `push`, but keeping the readable capability handle.
    fn pushSealed(
        self: *State,
        comptime label: []const u8,
        bytes: u64,
    ) !epochs.Sealed {
        assert(label.len > 0);
        assert(bytes > 0);

        if (self.carve) |*reserved| {
            const carved = try reserved.take(bytes);
            const writable = try epochs.open(label, carved, .must_write);
            const sealed = writable.seal();
            try self.allocations.append(sealed.device());
            assert(sealed.device().bytes >= bytes);
            return sealed;
        } else {
            assert(self.carve == null);
        }
        const writable = try guards.allocate(
            label,
            allocationBytes(bytes),
            self.stream(),
            .must_write,
        );
        const sealed = writable.seal();
        const device = sealed.device();
        errdefer guards.free(&device) catch {};
        try self.allocations.append(device);
        return sealed;
    }

    /// Scans every guarded allocation's canary; a no-op unless guard bands are
    /// enabled. `exec.zig` calls this after each decoder layer.
    pub fn verifyGuards(self: *State) !void {
        assert(self.allocations.items.len > 0);
        assert(self.layer_count > 0);

        try guards.verifyGuardsAll(self.stream());
    }

    /// Uploads `values` into `buffer` through the pinned staging window.
    pub fn uploadF32(self: *State, buffer: *const cuda_context.DeviceBuffer, values: []const f32) !void {
        assert(values.len > 0);
        assert(values.len * 4 <= buffer.bytes);

        const bytes = std.mem.sliceAsBytes(values);
        // The window owns the loop and the wait a reused window needs, so a
        // request larger than it is the same statement as one that fits: the
        // `memcpy`-before-the-copy-landed defect is not expressible here.
        const moved = try self.staging.upload(self.stream(), buffer, bytes);
        assert(moved.bytes == bytes.len);
        assert(moved.copies > 0);
    }

    /// Uploads `values` into `buffer` as i32 words.
    pub fn uploadI32(self: *State, buffer: *const cuda_context.DeviceBuffer, values: []const i32) !void {
        assert(values.len > 0);
        assert(values.len * 4 <= buffer.bytes);

        try self.uploadRaw(buffer, std.mem.sliceAsBytes(values));
    }

    /// Uploads raw bytes into `buffer`.
    ///
    /// The site is `other`: a caller that wants its barrier attributed to a
    /// name (`uploadRawAt`) passes one, and the named sites on the timed prefill
    /// path all do. This form is for the rest of the tree, so that attributing
    /// a barrier is an opt-in tag rather than a signature every caller pays for.
    pub fn uploadRaw(self: *State, buffer: *const cuda_context.DeviceBuffer, bytes: []const u8) !void {
        assert(bytes.len > 0);
        assert(bytes.len <= buffer.bytes);

        try self.uploadRawAt(buffer, bytes, .other);
    }

    /// Uploads raw bytes into `buffer`, counting the barriers at `site`.
    pub fn uploadRawAt(
        self: *State,
        buffer: *const cuda_context.DeviceBuffer,
        bytes: []const u8,
        site: CopySite,
    ) !void {
        assert(bytes.len > 0);
        assert(bytes.len <= buffer.bytes);
        assert(@intFromEnum(site) < copy_site_count);

        // A request larger than the 1 MiB staging window is one copy and one
        // barrier when it fits the bulk window; otherwise the staging loop
        // keeps its behaviour, one barrier per MiB.
        if (bytes.len > self.staging.bytes() and bytes.len <= self.bulk_staging.bytes()) {
            const moved = try self.bulk_staging.upload(self.stream(), buffer, bytes);
            self.recordMoved(site, moved);
            assert(moved.copies == 1);
            return;
        } else {
            assert(bytes.len <= self.staging.bytes() or
                bytes.len > self.bulk_staging.bytes());
        }
        // **One copy per window and a wait between them**, which is the window's
        // loop and not this function's: `copy_h_to_d` is an async DMA out of the
        // pinned buffer and is still reading it when it returns, so the next
        // `memcpy` into that buffer must not start until it lands. Without the
        // wait a request larger than `bulk_staging` lands as a mixture of two
        // adjacent windows, nondeterministically, and only requests above that
        // size reach this loop at all: it was the 80 MiB embedding upload at a
        // 16,384-token chunk (16,384 x 2,560 x 2 B against a 62.5 MiB bulk
        // window), which made two runs of one binary differ in 7,437,272 of
        // 167,772,160 residual values at chunk 16,384 and in none at chunk 8,192
        // (41.9 MiB, one bulk copy).
        const moved = try self.staging.upload(self.stream(), buffer, bytes);
        self.recordMoved(site, moved);
        assert(moved.bytes == bytes.len);
    }

    /// Uploads two requests into two buffers with **one** barrier (I-129).
    ///
    /// `uploadRawAt` synchronises so its pinned window is reusable when it
    /// returns, which is one barrier per request. Two requests that one launch
    /// reads - the union gather's index and its selection bitmap - pay two
    /// barriers for one launch that way. Here both are staged into disjoint
    /// halves of the window, both copies are issued back to back, and one
    /// synchronise makes the window reusable: the device sees the same two
    /// copies in the same order, so the bytes that land are identical.
    ///
    /// Both requests must fit the window together; a caller whose requests do
    /// not keeps the separate uploads (the window is 1 MiB and these are 11 KiB
    /// and 6 KiB at chunk 4,096).
    pub fn uploadRawPairAt(
        self: *State,
        first_buffer: *const cuda_context.DeviceBuffer,
        first_bytes: []const u8,
        first_site: CopySite,
        second_buffer: *const cuda_context.DeviceBuffer,
        second_bytes: []const u8,
        second_site: CopySite,
    ) !void {
        assert(first_bytes.len > 0 and second_bytes.len > 0);
        assert(first_bytes.len <= first_buffer.bytes);
        assert(second_bytes.len <= second_buffer.bytes);
        assert(first_bytes.len + second_bytes.len <= self.staging.bytes());

        const moved = try self.staging.uploadPair(
            self.stream(),
            first_bytes,
            first_buffer,
            second_bytes,
            second_buffer,
        );
        // The barrier is the first site's, as it was when this loop called
        // `synchronizeAt(first_site)` by hand, and the copy time goes with it:
        // `moved.copy_ns` covers both halves, so attributing it to the other
        // site would report a copy that site did not issue.
        self.recordMoved(first_site, .{
            .copies = 1,
            .bytes = first_bytes.len,
            .barriers = moved.barriers,
            .wait_ns = moved.wait_ns,
            .copy_ns = moved.copy_ns,
        });
        self.recordMoved(second_site, .{
            .copies = 1,
            .bytes = second_bytes.len,
        });
        assert(moved.copies == 2);
        assert(moved.barriers == 1);
    }

    /// Records one copy against `site`: its count and its bytes.
    ///
    /// The staging loop issues a copy and a barrier per MiB, so the bytes
    /// recorded are the chunk's and the count is the loop's; the two are
    /// counted separately on purpose, because a 40 MB request through the 1 MiB
    /// window is 40 copies and 40 barriers and that is the shape a per-token
    /// site has.
    fn noteCopy(self: *State, site: CopySite, bytes: u64) void {
        assert(bytes > 0);
        assert(@intFromEnum(site) < copy_site_count);

        self.copy_sites[@intFromEnum(site)].copies += 1;
        self.copy_sites[@intFromEnum(site)].bytes += bytes;
    }

    /// Records what one window operation did against `site`: its copies and
    /// bytes, its barriers and the host nanoseconds they blocked for.
    ///
    /// The window reports these rather than the caller counting them, so a
    /// measurement cannot disagree with the operation it describes, and a
    /// request the window looped over is `copies` copies and `barriers`
    /// barriers exactly as the loop issued them.
    fn recordMoved(self: *State, site: CopySite, moved: staging_window.Moved) void {
        assert(@intFromEnum(site) < copy_site_count);
        assert(moved.bytes > 0);
        assert(moved.copies > 0);

        const tally = &self.copy_sites[@intFromEnum(site)];
        tally.copies += moved.copies;
        tally.bytes += moved.bytes;
        tally.waits += moved.barriers;
        tally.wait_ns += moved.wait_ns;
        tally.copy_ns += moved.copy_ns;
        self.host_copy_barriers += moved.barriers;
    }

    /// Records one synchronise against `site`: the barrier count and the host
    /// nanoseconds it blocked for (I-130).
    fn noteWait(self: *State, site: CopySite, nanoseconds: u64) void {
        assert(@intFromEnum(site) < copy_site_count);
        assert(nanoseconds > 0 or nanoseconds == 0);

        self.copy_sites[@intFromEnum(site)].waits += 1;
        self.copy_sites[@intFromEnum(site)].wait_ns += nanoseconds;
    }

    /// Synchronises the copy stream, counting the barrier and its host-blocked
    /// time against `site`.
    ///
    /// The barrier is counted here rather than at each call site so the count
    /// and the wait cannot disagree: every `cuStreamSynchronize` in this file
    /// goes through either this or `downloadRawAt`, which times its own copy
    /// and wait because it reports them separately.
    fn synchronizeAt(self: *State, site: CopySite) !void {
        assert(@intFromEnum(site) < copy_site_count);
        assert(self.host_copy_barriers >= 0);

        var timer = std.time.Timer.start() catch null;
        try self.stream().synchronize();
        self.host_copy_barriers += 1;
        if (timer) |*lap| self.noteWait(site, lap.lap());
    }

    /// Downloads `out.len` f32 values from `buffer`.
    pub fn downloadF32(self: *State, buffer: *const cuda_context.DeviceBuffer, out: []f32) !void {
        assert(out.len > 0);
        assert(out.len * 4 <= buffer.bytes);

        try self.downloadRaw(buffer, std.mem.sliceAsBytes(out));
    }

    /// Downloads `bytes.len` raw bytes from `buffer`.
    ///
    /// The 1 MiB staging window costs a copy **and a barrier** per MiB, so a
    /// request that fits the bulk window takes one of each. That is what makes
    /// a head band - 66 rows of f32 logits, 65.5 MB at this vocabulary - one
    /// barrier instead of 63, and one per-token row one barrier rather than the
    /// same. `host_copy_barriers` counts them.
    pub fn downloadRaw(self: *State, buffer: *const cuda_context.DeviceBuffer, out: []u8) !void {
        assert(out.len > 0);
        assert(out.len <= buffer.bytes);

        try self.downloadRawAt(buffer, out, .other);
    }

    /// Downloads raw bytes from `buffer`, counting the barriers at `site`.
    pub fn downloadRawAt(
        self: *State,
        buffer: *const cuda_context.DeviceBuffer,
        out: []u8,
        site: CopySite,
    ) !void {
        assert(out.len > 0);
        assert(out.len <= buffer.bytes);

        if (out.len > self.staging.bytes() and out.len <= self.bulk_staging.bytes()) {
            const moved = try self.bulk_staging.download(self.stream(), buffer, out);
            self.recordMoved(site, moved);
            assert(moved.copies == 1);
            return;
        } else {
            assert(out.len <= self.staging.bytes() or
                out.len > self.bulk_staging.bytes());
        }
        const moved = try self.staging.download(self.stream(), buffer, out);
        self.recordMoved(site, moved);
        // The copy and the wait are split because the route readback's 540-630
        // us per layer is either a transfer or a wait, and the two have
        // different fixes (I-098).
        self.copy_ns += moved.copy_ns;
        self.wait_ns += moved.wait_ns;
        assert(moved.bytes == out.len);
    }

    /// Prints the per-site copy table over the window `before` opened, one
    /// line per site that issued a copy, with its share of `tokens`.
    ///
    /// Copies are what a site asks for; barriers are what they cost, and the
    /// two are equal until a site pairs its copies under one synchronise. The
    /// caller prints the barrier count beside this table, so a table whose
    /// copies exceed it is saying "these were paired", not disagreeing.
    pub fn printCopySites(
        self: *const State,
        before: [copy_site_count]CopySiteTally,
        tokens: u32,
    ) void {
        assert(tokens > 0);
        assert(before.len == copy_site_count);

        // **One write, not one per field.** `std.debug.print` writes every
        // literal and every formatted argument as its own unbuffered stderr
        // write under the process-wide stderr lock: this table was sixty-odd
        // syscalls, and measured at 51 us a line the tail rank's per-step copy
        // table cost ~0.5 ms of a decode step's critical path. The text below is
        // byte-identical to what those calls wrote; only the number of writes
        // changed. The window is sized for the widest table (fifteen sites) and
        // a line that outgrows it is written the way it always was.
        var window: [copy_table_window]u8 = undefined;
        var buffered = std.io.fixedBufferStream(&window);
        var total: u64 = 0;
        var total_waits: u64 = 0;
        var total_wait_ns: u64 = 0;
        var total_copy_ns: u64 = 0;
        inline for (std.meta.fields(CopySite)) |field| {
            const site: CopySite = @enumFromInt(field.value);
            const copies = self.copy_sites[field.value].copies -
                before[field.value].copies;
            if (copies > 0) {
                const bytes = self.copy_sites[field.value].bytes -
                    before[field.value].bytes;
                const waits = self.copy_sites[field.value].waits -
                    before[field.value].waits;
                const wait_ns = self.copy_sites[field.value].wait_ns -
                    before[field.value].wait_ns;
                const copy_ns = self.copy_sites[field.value].copy_ns -
                    before[field.value].copy_ns;
                // The copy and the wait, per copy. A site whose wait dwarfs its
                // copy cost the host its *turn*, not its bytes: what it waited
                // for was the device reaching that launch, and no change to the
                // transfer can shorten it.
                emitBufferedLine(&buffered, site_line, .{
                    @tagName(site),
                    copies,
                    bytes / 1024,
                    copies * 1000 / tokens,
                    waits,
                    (copy_ns + wait_ns) / 1000 / copies,
                    copy_ns / 1000 / copies,
                    wait_ns / 1000 / copies,
                    (copy_ns + wait_ns) / 1000 * 1000 / tokens,
                });
                total += copies;
                total_waits += waits;
                total_wait_ns += wait_ns;
                total_copy_ns += copy_ns;
            } else {
                assert(copies == 0);
            }
        }
        emitBufferedLine(&buffered, total_line, .{
            total,
            total_waits,
            (total_copy_ns + total_wait_ns) / 1000,
            total_copy_ns / 1000,
            total_wait_ns / 1000,
            tokens,
        });
        flushBuffered(&buffered);
    }

    /// The queue every host copy is issued on.
    fn stream(self: *State) *cuda_context.Stream {
        assert(self.config.hidden_size > 0);

        return self.stream_handle;
    }
};

/// The window one forward's copy-site table is formatted into: fifteen sites
/// of ~150 bytes each plus the total line is under 2.6 KiB.
const copy_table_window: usize = 4096;

/// The copy-site row's format, named so the buffered and the unbuffered paths
/// below cannot drift into printing different text.
const site_line =
    "    copy site {s}: {d} copies, {d} KiB, " ++
    "{d} per 1000 tokens, {d} barriers, {d} us a copy " ++
    "({d} copy + {d} wait), {d} us blocked per 1000 tokens\n";

/// The table's closing line, in the same one spelling.
const total_line =
    "    copy sites total {d} copies, {d} barriers, host blocked {d} us " ++
    "({d} us in the copies, {d} us waiting) for {d} tokens\n";

/// Formats one line into `stream`, flushing what is already there when the
/// window cannot hold it, and writing the line straight out when even an empty
/// window cannot: a diagnostic must never be lost or truncated silently.
pub fn emitBufferedLine(
    buffered: *std.io.FixedBufferStream([]u8),
    comptime fmt: []const u8,
    args: anytype,
) void {
    assert(buffered.pos <= buffered.buffer.len);

    const start = buffered.pos;
    buffered.writer().print(fmt, args) catch {
        // The failed print left a partial line in the window: rewind to where
        // the line began before flushing, so a truncated line is never emitted.
        buffered.pos = start;
        flushBuffered(buffered);
        buffered.writer().print(fmt, args) catch {
            std.debug.print(fmt, args);
        };
    };
    assert(buffered.pos <= buffered.buffer.len);
}

/// Writes the buffered text as **one** unbuffered stderr write and rewinds.
pub fn flushBuffered(buffered: *std.io.FixedBufferStream([]u8)) void {
    assert(buffered.pos <= buffered.buffer.len);

    if (buffered.pos > 0) {
        std.debug.print("{s}", .{buffered.getWritten()});
        buffered.reset();
    }
    assert(buffered.pos == 0);
}

/// One diagnostic line as a single stderr write: `printLineOnce`'s buffer is
/// sized for the widest per-forward line (the arena and route-readback lines).
const one_line_window: usize = 1024;

/// `std.debug.print` writes each literal and each argument as its own
/// unbuffered stderr write under the process-wide stderr lock, so one line of
/// ten fields is twenty-odd syscalls. Formatting into a stack window and
/// writing it once is the same text for one write.
pub fn printLineOnce(comptime fmt: []const u8, args: anytype) void {
    var window: [one_line_window]u8 = undefined;
    const text = std.fmt.bufPrint(&window, fmt, args) catch {
        // A line wider than the window goes out the way it always did.
        std.debug.print(fmt, args);
        return;
    };
    std.debug.print("{s}", .{text});
}

/// A device buffer view: `bytes` starting `offset` bytes into `buffer`.
pub fn view(
    buffer: *const cuda_context.DeviceBuffer,
    offset: u64,
    bytes: u64,
) cuda_context.DeviceBuffer {
    assert(offset + bytes <= buffer.bytes);
    assert(bytes > 0);

    return .{ .pointer = buffer.pointer + offset, .bytes = bytes };
}

/// The stream every host copy is issued on.
fn stream(self: *State) *cuda_context.Stream {
    assert(self.stream_handle != undefined);
    assert(self.config.hidden_size > 0);
    return self.stream_handle;
}
