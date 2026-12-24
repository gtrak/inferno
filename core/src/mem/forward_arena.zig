//! The forward's scratch arena, laid out **by phase and lifetime** rather than
//! as a sum of per-token terms (I-113).
//!
//! **What was wrong with a sum.** The old region was every per-token activation
//! added together, times the token bound: 1,460,200 B/token of which one
//! full-vocabulary f32 logits row was 993,280 (68 %), plus a 102,400 B/token
//! routed combine, so a chunk of 448 tokens cost 741,761,024 B and any larger
//! chunk died. Almost none of those bytes are live at the same time. The
//! forward is a strictly ordered pipeline — embed, the PLE block, hyperMix
//! (attn), the GDN or attention block, its inject, hyperMix (mlp), the router,
//! the grouped gather, the combine, its inject, the mixer, the head — and a
//! buffer that is written and read inside one phase can share bytes with a
//! buffer that is dead by then.
//!
//! **What this module is.** One ordered phase list, one claim per forward
//! buffer (`Buffer`), each with the phase interval it is live across, and a
//! packer that places each claim at the lowest offset no *overlapping-lifetime*
//! claim already occupies. The region is then the high-water mark over phases,
//! not the sum over buffers, and — the part that matters for the contract —
//! **the reservation and the placement come from the same plan**, so there is
//! no parallel hand-maintained sum to drift from the carve.
//!
//! **The two rules that make an aliased arena safe here.**
//!
//! 1. **Guard bands ON.** `hw/epochs.zig` refuses a read of a buffer whose
//!    content is void since allocation or reset, naming the kernel and the
//!    buffer. An alias that breaks liveness shows up as `read_before_write` on
//!    the first forward, not as a plausible wrong number.
//! 2. **No two claims share a base address.** The epoch registry is keyed by
//!    (context, address); two names at one address would share one epoch and
//!    the refusal above would go blind at exactly the point it is needed. So
//!    the packer bumps a claim that would land on a base already taken, by
//!    `base_tie_break` bytes, and the cost is bounded by the claim count.
//!
//! **What it does not do.** The PLE block's device buffers are allocated by
//! `kernels/ple.zig` outside this region, so they are *not* claims; they are
//! `pleBlockBytes` and they are charged beside the arena in the chunk search.
//! That is the remaining per-token limiter and it is named in the open-time
//! print rather than hidden here.
//!
//! **The one shape that changed rather than moved: `logits`.** The head used to
//! write a full-vocabulary f32 row per token (993,280 B/token, 68 % of the old
//! per-token term) and generation reads one of them. It is a claim now, but of
//! `logits_rows` rows — see that constant for the number and its reason — so it
//! is a **fixed** term of the region that a teacher-forced run bounds, not a
//! per-token one.
//!
//! **No dynamic allocation, no recursion.** The claim table is a comptime
//! constant; `plan` fills a caller-provided `Plan` with a stack array of placed
//! claims.

const std = @import("std");
const elementwise = @import("../kernels/elementwise.zig");
const int8_mma = @import("../kernels/int8_mma.zig");

const assert = std.debug.assert;

/// The phases of one forward, in execution order.
///
/// Order is the contract: a claim's interval is `[first, last]`, and two claims
/// may share bytes only if their intervals do not intersect. A phase added out
/// of order silently widens or narrows every interval after it, which is why
/// this is a closed enum and `checkClaims` asserts the order it assumes.
pub const Phase = enum(u8) {
    /// The embedding gather: writes `stream_bf16` and the initial `hyper`.
    embed,
    /// The PLE block, one layer of the forty-eight.
    ple,
    /// `hyperMix(.attn)`: reads `hyper`, writes `stream_in` and `injection`.
    mix_attn,
    /// The block's input projection: `gdn_qkv`, or `attn_query`/`index_query`.
    qkv,
    /// The causal conv, or RoPE plus the KV append.
    conv,
    /// The indexer's selection.
    index,
    /// The block's core: the GDN scan, or the sparse attention.
    core,
    /// The block's output projection into `stream_out`.
    out,
    /// `inject(.attn)` writes `hyper` back.
    inject_attn,
    /// `hyperMix(.mlp)` reads `hyper`, writes `stream_in`.
    mix_mlp,
    /// The router and the shared expert.
    router,
    /// The grouped gather: one batch of gathered rows through the experts.
    gather,
    /// The combine, and the shared expert's gate.
    combine,
    /// `inject(.mlp)` writes `hyper` back.
    inject_mlp,
    /// The final mixer, into `mixed` and then `stream_bf16`.
    mixer,
    /// The head, into its own buffer and the argmax cells.
    head,
};

/// One forward buffer the arena holds.
///
/// The declaration order is the claim table's order and the order the carve
/// takes offsets in; `state.allocateForwardBuffers` names each entry, so a
/// buffer cannot be allocated without a lifetime.
pub const Buffer = enum(u8) {
    hyper,
    injection,
    stream_in,
    stream_out,
    stream_bf16,
    mixed,
    positions,
    argmax_index,
    argmax_value,
    /// f32 `[1]`: the exponential mass of this rank's vocabulary band about the
    /// band's own maximum (`ew_band_mass`), read back by a draft step that asks
    /// for the drafter's per-position probability (`head_mass_request`).
    head_mass,
    /// The staged argmax's `(value, index)` pairs: `argmax_staged_blocks` f32
    /// values then that many int32 indices, written by `ew_argmax_partials` and
    /// read by `ew_argmax_pairs` inside the head phase.
    argmax_partials,
    violations,
    head_bf16,
    gdn_qkv,
    gdn_z,
    gdn_a,
    gdn_b,
    gdn_beta,
    gdn_decay,
    gdn_conv_in,
    gdn_conv_out,
    gdn_query,
    gdn_key,
    gdn_value,
    gdn_core,
    gdn_gate,
    gdn_normed,
    gdn_normed_f32,
    gdn_stage_bf16,
    attn_query,
    attn_gate,
    attn_key,
    attn_value,
    attn_query_bf16,
    attn_key_rows,
    attn_value_rows,
    index_query,
    index_projected,
    index_scores,
    index_partial,
    index_selected,
    gather_index,
    gathered_key,
    gathered_value,
    selection_mask,
    attn_out,
    attn_out_f32,
    attn_gated,
    moe_logits,
    moe_indices,
    moe_weights,
    moe_slots,
    moe_route,
    moe_gate_up,
    moe_act,
    moe_down_out,
    moe_a_frag,
    moe_a_scale,
    moe_down_frag,
    moe_down_scale,
    /// The **token-major** activation fragment a slice's rows are quantised
    /// once into, and the identity row map that quantisation reads
    /// (`MOE-LAUNCHES.md` §5a). A route's gathered rows are up to 10x a token's
    /// rows, so this plane is what makes the quantiser's price proportional to
    /// token rows instead of routed ones; `moe_gather_frag` then moves the words
    /// each entry needs into `moe_a_frag`.
    moe_token_frag,
    moe_token_scale,
    moe_token_rows,
    moe_grouped_schedule,
    moe_grouped_tables,
    moe_gemv_groups,
    moe_expert_out,
    moe_shared_gate_up,
    moe_shared_act,
    moe_shared_out,
    moe_shared_gated,
    /// The **staged** int8 dense arm's `Q8_1` activation plane (I-147b):
    /// `tokens x widest` int8 codes followed by `tokens x widest / 32` f32 block
    /// scales, one claim carved into two views, where `widest` is the deepest
    /// contraction any dense int8 projection has.
    ///
    /// **`widest` is the GDN `out_proj`, not `hidden`** (approved 2026-12-07):
    /// `out_proj` is `hidden x value_dim`, so its contraction is `value_dim` =
    /// 6,144 while every other whitelisted projection is `hidden_size` (2,560) or
    /// narrower (`down` is 640). Sizing at `hidden` would have left the family's
    /// largest single launch - 1.853 ms in one launch, 8.69 TFLOP/s - on the
    /// inline tile, so the plane is `max(hidden, value_dim)` deep.
    ///
    /// **The price is 6,912 B/token against 2,880**: `6,144 x (1 + 4/32)` instead
    /// of `2,560 x (1 + 4/32)`, i.e. 4,032 B/token more, which is 28 MB at a
    /// 4,096-token chunk and 113 MB at 16,384 against a multi-gigabyte forward
    /// arena. It buys the 40 % of the dense-int8 line that was still inline.
    dense_q8_plane,
    logits,
};

pub const buffer_count: u8 = @intFromEnum(Buffer.logits) + 1;

/// Rows the head's logits window holds.
///
/// **A window, not `[tokens][vocab]`.** The head wrote one full-vocabulary f32
/// row per token — 248,320 x 4 = **993,280 B/token**, 68 % of the whole
/// per-token term — and generation reads exactly one of them, the last. What
/// still needs more than one row is a **teacher-forced** run, which compares
/// the model's next-token distribution at every prompt position; the largest
/// such window this project's quality gate asks for in one forward is
/// `real_quality`'s natural-text pass, whose prompt is **66 ids** and whose
/// scored rows are 55..65, so 66 rows is the number and not a taste.
///
/// The rows the window carries are the **last** `min(tokens, logits_rows)` of
/// the forward: the head writes them at window row
/// `token - (tokens - rows)` (`model/exec.zig`'s `forwardHeadBf16`), so a
/// chunked prefill keeps `state.logits` small and still has its last row. A
/// caller that needs *every* row of a longer chunk is refused by
/// `inferno_model_forward_logits_loaded` and must chunk by this bound; see
/// `prefill_limits`, which reports it.
pub const logits_rows: u32 = 66;

/// The lifetimes, one per `Buffer`, in the same order.
///
/// Every interval here is read off the phase that writes the buffer and the
/// last phase that reads it. Where a buffer is written once per layer and read
/// in a later layer's phase (the residual `hyper`), the interval is the whole
/// forward — that is class (a) in the audit and it is not aliasable, so it is
/// the one part of the region no packing can shrink.
/// **The block's scratch spans the block, on purpose.** Every GDN and attention
/// activation is claimed over `.qkv .. .out` rather than over the one or two
/// phases the code reads it in. A single-phase claim that is read later is
/// *invisible to the epoch guard* — the guard refuses a read of a buffer nothing
/// wrote, not a read of bytes an alias overwrote — and I-113b found four of them
/// in the first wiring (`stream_in`, `moe_shared_out`, `gdn_stage_bf16`, and
/// `moe_slots`), each of which produced a plausible wrong number. So the
/// intervals here are the ones this lane could **prove** from the launch order in
/// `model/exec.zig`, and the block's scratch is proven to span the block. The
/// cost is aliasing across the block boundary only, which is where the region
/// shrank from 1,460,200 B/token to the number `plan()` prints.
pub const claims: [buffer_count]Lifetime = .{
    .{ .first = .embed, .last = .head }, // hyper
    // **Written twice and read twice.** `hyperMix(.attn)` writes it, `inject(.attn)
    // reads it, `hyperMix(.mlp)` writes it again and `inject(.mlp)` reads it again
    // (`inject` passes `state.injection` on its `which`-independent path), so the
    // last read is `.inject_mlp`, not `.inject_attn` (I-126).
    .{ .first = .mix_attn, .last = .inject_mlp }, // injection
    // Read by the combine as well: `combineLoaded` passes `stream_in` as the
    // residual input and writes `stream_out`, so its last read is `.combine`,
    // not `.gather` (I-113b: claimed `.gather`, aliased a combine-phase claim,
    // and the residual came out as another buffer's bytes).
    .{ .first = .mix_attn, .last = .combine }, // stream_in
    .{ .first = .out, .last = .inject_mlp }, // stream_out
    .{ .first = .embed, .last = .head }, // stream_bf16
    .{ .first = .mixer, .last = .head }, // mixed
    .{ .first = .embed, .last = .head }, // positions
    .{ .first = .head, .last = .head }, // argmax_index
    .{ .first = .head, .last = .head }, // argmax_value
    .{ .first = .head, .last = .head }, // head_mass
    .{ .first = .head, .last = .head }, // argmax_partials
    .{ .first = .qkv, .last = .out }, // violations
    .{ .first = .head, .last = .head }, // head_bf16
    // **The GDN block's chain, read off the launches, not off the block's span.**
    // `gdnBlockLoaded` (`model/exec.zig`) and the fixture's `gdnBlockFixture`
    // run the same order: `in_proj_qkv` -> conv -> `gdnPrepare` -> `gdnDecay` ->
    // the scan -> `gateNorm` -> `out_proj`. Claimed over the whole `[.qkv, .out]`
    // that chain is 879,755,264 B of a 4,096-token walk that never has more than
    // ~350 MB of it live; on the real intervals it is 137,363,456 B cheaper
    // (1,875,513,344 -> 1,738,149,888 packed). Six of these are *sequence* facts,
    // not taste:
    //   * `gdn_conv_in` is dead when `conv` returns (its only reader),
    //   * `gdn_conv_out` is written and read inside `conv` (`gdnPrepare`),
    //   * `gdn_query`/`key`/`value`, `gdn_beta`/`decay` are written in `conv` and
    //     read by the scan in `core`,
    //   * `gdn_core`/`gdn_normed` are written in `core` and read by `out_proj`,
    //   * `gdn_a`/`gdn_b` are read by `gdnDecay` in `conv`,
    //   * `gdn_qkv`/`gdn_z` are the **fixture's** f32 projections: written in
    //     `qkv` and read by the cast that fills `gdn_conv_in`/`gdn_gate` in
    //     `conv`. The loaded path never touches them, so their window is the
    //     fixture's and the pair is 268 MB of the reclaim,
    //   * `gdn_normed_f32` is not a fixture buffer at all (its declaration says
    //     it is): it is the **attention block's K/V norm scratch**, written and
    //     read inside `conv` on both the k and v paths.
    // `gdn_gate` stays `[.qkv, .core]` because the loaded path writes it from
    // `proj_z` in `qkv` while the fixture writes it in `conv`, and `gdn_core`
    // stays to `.out` because the recurrent form hands it to `out_proj`.
    // `gdn_stage_bf16` is two phases (`in_proj_b`/`a` then `out_proj`) and keeps
    // the block's span.
    //
    // **The attention and indexer buffers keep `[.qkv, .out]`, deliberately.**
    // Their chain is the same shape and worth a further ~88 MB, but three of
    // them are shared with paths this lane did not walk end to end:
    // `attn_out_f32` is the q-norm's destination on the loaded path *and* the
    // fixture's f32 attention product, and `gathered_key`/`gathered_value`/
    // `gather_index`/`selection_mask` are live only in `attendByBatch`, the
    // pre-`attn_prefill_rows` loop `model.tiny_check` still runs. 88 MB is
    // ~0.3 ms of wall by this campaign's own 0.009 ms-a-fetch figure; it is not
    // worth a claim this lane cannot prove from the launches.
    .{ .first = .qkv, .last = .conv }, // gdn_qkv
    .{ .first = .qkv, .last = .conv }, // gdn_z
    .{ .first = .qkv, .last = .conv }, // gdn_a
    .{ .first = .qkv, .last = .conv }, // gdn_b
    .{ .first = .conv, .last = .core }, // gdn_beta
    .{ .first = .conv, .last = .core }, // gdn_decay
    .{ .first = .qkv, .last = .conv }, // gdn_conv_in
    .{ .first = .conv, .last = .conv }, // gdn_conv_out
    .{ .first = .conv, .last = .core }, // gdn_query
    .{ .first = .conv, .last = .core }, // gdn_key
    .{ .first = .conv, .last = .core }, // gdn_value
    .{ .first = .core, .last = .out }, // gdn_core
    .{ .first = .qkv, .last = .core }, // gdn_gate
    .{ .first = .core, .last = .out }, // gdn_normed
    .{ .first = .conv, .last = .conv }, // gdn_normed_f32
    // **Two phases, not one.** This buffer is the bf16 staging of the GDN
    // block's loaded products: `in_proj_b`/`in_proj_a` write it in `.qkv` (a row
    // per token, widened to f32 immediately) and `out_proj` writes it again in
    // `.out`. Claimed `.out` only, so it shared bytes with the conv phase and the
    // conv overwrote `in_proj_a`'s rows before the core read them (I-113b: the
    // block's output was right in shape and wrong in value).
    .{ .first = .qkv, .last = .out }, // gdn_stage_bf16
    .{ .first = .qkv, .last = .out }, // attn_query
    .{ .first = .qkv, .last = .out }, // attn_gate
    .{ .first = .qkv, .last = .out }, // attn_key
    .{ .first = .qkv, .last = .out }, // attn_value
    .{ .first = .qkv, .last = .out }, // attn_query_bf16
    .{ .first = .qkv, .last = .out }, // attn_key_rows
    .{ .first = .qkv, .last = .out }, // attn_value_rows
    .{ .first = .qkv, .last = .out }, // index_query
    .{ .first = .qkv, .last = .out }, // index_projected
    .{ .first = .qkv, .last = .out }, // index_scores
    .{ .first = .qkv, .last = .out }, // index_partial
    .{ .first = .qkv, .last = .out }, // index_selected
    .{ .first = .qkv, .last = .out }, // gather_index
    .{ .first = .qkv, .last = .out }, // gathered_key
    .{ .first = .qkv, .last = .out }, // gathered_value
    .{ .first = .qkv, .last = .out }, // selection_mask
    .{ .first = .qkv, .last = .out }, // attn_out
    .{ .first = .qkv, .last = .out }, // attn_out_f32
    .{ .first = .qkv, .last = .out }, // attn_gated
    // **`.router`, not the block's span.** The router's logits are written by
    // `loadedRouter` and read by `launchRouterTopk`, both in `.router`; claiming
    // the block's `[.qkv, .out]` put them a phase earlier than their use, so the
    // packer was free to hand their bytes to a `.router`-phase claim (I-126).
    .{ .first = .router, .last = .router }, // moe_logits
    .{ .first = .router, .last = .combine }, // moe_indices
    .{ .first = .router, .last = .combine }, // moe_weights
    // **The whole forward, not `.combine`.** `moe_slots` is the one buffer
    // whose content is a *constant* the host writes at init (`fillCombineSlots`)
    // and every combine reads: its bytes must survive the forward, so nothing
    // may share them. The epoch guard cannot catch this class — it refuses a
    // read of a buffer nothing has written, not a read of a buffer whose bytes
    // an alias overwrote — so the interval *is* the protection. Claimed as
    // `.{ .combine, .combine }` it aliased a GDN buffer, every combine then read
    // `expert_out[garbage * tokens + token]`, and the fault arrived as
    // `driver_unknown_failure` on the next launch (I-113b).
    .{ .first = .embed, .last = .head }, // moe_slots
    .{ .first = .router, .last = .gather }, // moe_route
    .{ .first = .gather, .last = .gather }, // moe_gate_up
    .{ .first = .gather, .last = .gather }, // moe_act
    .{ .first = .gather, .last = .gather }, // moe_down_out
    .{ .first = .gather, .last = .gather }, // moe_a_frag
    .{ .first = .gather, .last = .gather }, // moe_a_scale
    .{ .first = .gather, .last = .gather }, // moe_down_frag
    .{ .first = .gather, .last = .gather }, // moe_down_scale
    // Written once a layer-slice before the batch loop and read by every
    // entry's gather, so the interval covers the whole routed phase.
    .{ .first = .router, .last = .combine }, // moe_token_frag
    .{ .first = .router, .last = .combine }, // moe_token_scale
    .{ .first = .embed, .last = .head }, // moe_token_rows
    .{ .first = .router, .last = .gather }, // moe_grouped_schedule
    .{ .first = .router, .last = .gather }, // moe_grouped_tables
    .{ .first = .router, .last = .gather }, // moe_gemv_groups
    .{ .first = .gather, .last = .combine }, // moe_expert_out
    // **`.router` through `.combine`, because the shared expert moves.** The
    // fixture path and `moeBlockLoaded` run it after the router, but the shipped
    // loaded path (`moeBlockRouted` -> `moeRoutedSlab`) launches
    // `loadedSharedExpert` **inside the fetch batch loop**, i.e. in `.gather`,
    // and an expert-parallel rank that owns no selected expert runs it there and
    // returns. Claimed `.router` only, the packer could share these bytes with a
    // `.gather` claim (`moe_gate_up` first) while the shared expert was still
    // writing them (I-126).
    .{ .first = .router, .last = .combine }, // moe_shared_gate_up
    .{ .first = .router, .last = .combine }, // moe_shared_act
    // Written by the shared expert's down projection (`.router` or `.gather`,
    // see the pair above) and read in `.combine` by the combine. Claimed
    // `.combine` only, so it aliased the routed gate/up scratch and the shared
    // product was another buffer's bytes (I-113b).
    .{ .first = .router, .last = .combine }, // moe_shared_out
    .{ .first = .combine, .last = .combine }, // moe_shared_gated
    // **`.qkv` through `.combine`.** The staged int8 dense arm launches from
    // `exec.launchQ8F32x`, which is the block's `projectBlock` (`.qkv`) and the
    // shared expert's three projections (`.router` through `.combine`, including
    // the `.gather` the expert-parallel rank with no selected expert runs it in
    // - see `moe_shared_gate_up` above). The plane is written and read inside one
    // call, so a wider claim costs nothing here: it is the interval the code
    // proves, and the packer may still give these bytes to a `.head` claim.
    .{ .first = .qkv, .last = .combine }, // dense_q8_plane
    .{ .first = .head, .last = .head }, // logits
};

/// The phase interval one buffer is live across, inclusive.
pub const Lifetime = struct {
    first: Phase,
    last: Phase,

    pub fn overlaps(self: Lifetime, other: Lifetime) bool {
        assert(@intFromEnum(self.first) <= @intFromEnum(self.last));
        assert(@intFromEnum(other.first) <= @intFromEnum(other.last));

        return @intFromEnum(self.first) <= @intFromEnum(other.last) and
            @intFromEnum(other.first) <= @intFromEnum(self.last);
    }
};

/// The checkpoint's text dimensions, as the arena needs them.
///
/// Derived from the config rather than restated: `fromConfig` is the only
/// constructor the forward uses, and the tiny fixture's geometry comes out of
/// the same fields, so a small test model gets a small arena.
pub const Geometry = struct {
    hidden: u64,
    hyper: u64,
    hc_count: u64,
    heads: u64,
    head_dim: u64,
    kv_dim: u64,
    index_heads: u64,
    index_dim: u64,
    index_kv_heads: u64,
    slots: u64,
    block_topk: u64,
    experts: u64,
    top_k: u64,
    intermediate: u64,
    shared: u64,
    conv_dim: u64,
    value_dim: u64,
    key_dim: u64,
    gdn_heads: u64,
    vocab: u64,
    arena_length: u64,
    compress_ratio: u64,
    union_slots: u64,

    /// The widths the forward's blocks read out of the config.
    pub fn fromConfig(config: anytype) Geometry {
        assert(config.hidden_size > 0);
        assert(config.num_attention_heads > 0);

        const attention = @import("../kernels/attention.zig");
        const shapes = attention.shapesOf(config);
        return .{
            .hidden = config.hidden_size,
            .hyper = config.hyper_size(),
            .hc_count = config.hc_count,
            .heads = config.num_attention_heads,
            .head_dim = config.head_dim,
            .kv_dim = @as(u64, config.num_key_value_heads) * config.head_dim,
            .index_heads = config.indexer_n_heads,
            .index_dim = config.indexer_head_dim,
            .index_kv_heads = config.indexer_kv_heads,
            .slots = config.indexer_selected_slots(),
            .block_topk = config.indexer_block_topk(),
            .experts = config.num_experts,
            .top_k = config.num_experts_per_tok,
            .intermediate = config.moe_intermediate_size,
            .shared = config.shared_expert_intermediate_size,
            .conv_dim = config.conv_dim(),
            .value_dim = config.value_dim(),
            .key_dim = config.key_dim(),
            .gdn_heads = config.linear_num_value_heads,
            .vocab = config.vocab_size,
            .arena_length = config.max_position_embeddings,
            .compress_ratio = config.indexer_compress_ratio,
            .union_slots = attention.unionSlotsOf(shapes),
        };
    }

    /// The width of one attention row: `heads * head_dim`.
    fn width(self: Geometry) u64 {
        assert(self.heads > 0 and self.head_dim > 0);

        return self.heads * self.head_dim;
    }

    /// Query, key and value heads the indexer's projection writes.
    fn index_projected(self: Geometry) u64 {
        assert(self.index_heads > 0);

        return self.index_heads + self.index_kv_heads;
    }
};

/// Bytes one buffer occupies, given the token bound.
///
/// Every expression here is the one the buffer was allocated with before the
/// arena existed, moved, not changed: `checkAgainstSizes` in `mem/placement.zig`
/// would have no meaning if a size moved with the layout.
pub fn bytesOf(geo: Geometry, which: Buffer, tokens: u32, combine_rows: u32) u64 {
    assert(tokens > 0);
    assert(geo.hidden > 0);

    const t: u64 = tokens;
    const f32_bytes: u64 = @sizeOf(f32);
    // The gathered-row bound the routed products are sized by: one gather tile,
    // widened to `tokens` because the two arms that run **one expert at a time**
    // (the int8 prefill and the row-batched GEMV) address that expert's whole row
    // set in a single launch. Inside the chunk ceiling the tile is the wider of
    // the two; the max is what keeps the single-expert arms correct for a chunk
    // wider than one tile, which is the case the tile exists for.
    const moe_rows: u32 = @max(moeRows(geo, tokens), tokens);
    // The token bound of a tile: the shared expert's projections are launched
    // over exactly this many rows per call (`loadedSharedExpert`).
    const moe_tokens: u64 = @min(t, moe_tile_tokens);
    return switch (which) {
        .hyper => t * geo.hyper * f32_bytes,
        .injection => t * geo.hc_count * f32_bytes,
        .stream_in => t * geo.hidden * f32_bytes,
        .stream_out => t * geo.hidden * f32_bytes,
        .stream_bf16 => t * geo.hidden * 2,
        .mixed => t * geo.hidden * f32_bytes,
        .positions => t * f32_bytes,
        .argmax_index => f32_bytes,
        .argmax_value => f32_bytes,
        .head_mass => f32_bytes,
        .argmax_partials => elementwise.argmaxPartialsBytes(),
        .violations => f32_bytes,
        .head_bf16 => geo.vocab * 2,
        .gdn_qkv => t * geo.conv_dim * f32_bytes,
        .gdn_z => t * geo.value_dim * f32_bytes,
        .gdn_a => t * geo.gdn_heads * f32_bytes,
        .gdn_b => t * geo.gdn_heads * f32_bytes,
        .gdn_beta => t * geo.gdn_heads * f32_bytes,
        .gdn_decay => t * geo.gdn_heads * f32_bytes,
        .gdn_conv_in => t * geo.conv_dim * 2,
        .gdn_conv_out => t * geo.conv_dim * 2,
        .gdn_query => t * geo.key_dim * f32_bytes,
        .gdn_key => t * geo.key_dim * f32_bytes,
        .gdn_value => t * geo.value_dim * f32_bytes,
        .gdn_core => t * geo.value_dim * 2,
        .gdn_gate => t * geo.value_dim * 2,
        .gdn_normed => t * geo.value_dim * 2,
        .gdn_normed_f32 => t * geo.value_dim * f32_bytes,
        .gdn_stage_bf16 => t * geo.hidden * 2,
        .attn_query => t * geo.width() * f32_bytes,
        .attn_gate => t * geo.width() * f32_bytes,
        .attn_key => t * geo.kv_dim * f32_bytes,
        .attn_value => t * geo.kv_dim * f32_bytes,
        .attn_query_bf16 => t * geo.width() * 2,
        .attn_key_rows => t * geo.kv_dim * 2,
        .attn_value_rows => t * geo.kv_dim * 2,
        .index_query => t * geo.index_heads * geo.index_dim * 2,
        .index_projected => t * geo.index_projected() * geo.index_dim * f32_bytes,
        .index_scores => @min(t, score_rows_max) * score_row_bytes(geo),
        .index_partial => t * geo.block_topk * @sizeOf(u64),
        .index_selected => t * geo.slots * f32_bytes,
        .gather_index => geo.union_slots * f32_bytes,
        .gathered_key => geo.union_slots * geo.kv_dim * 2,
        .gathered_value => geo.union_slots * geo.kv_dim * 2,
        .selection_mask => selectionMaskBytes(geo),
        .attn_out => t * geo.width() * 2,
        .attn_out_f32 => t * geo.width() * f32_bytes,
        .attn_gated => t * geo.width() * f32_bytes,
        .moe_logits => t * geo.experts * f32_bytes,
        .moe_indices => t * geo.top_k * f32_bytes,
        .moe_weights => t * geo.top_k * f32_bytes,
        .moe_slots => t * geo.top_k * f32_bytes,
        .moe_route => 2 * t * geo.top_k * f32_bytes,
        .moe_gate_up => moe_rows * 2 * geo.intermediate * f32_bytes,
        .moe_act => moe_rows * geo.intermediate * f32_bytes,
        .moe_down_out => moe_rows * geo.hidden * f32_bytes,
        // The four staged-activation planes are the **wider of two shapes**: the
        // grouped MMA's FP4 fragments over the gather tile's rows, and the int8
        // prefill arm's `Q8_1` codes over one expert's whole row set. Neither arm
        // widens a buffer the other needs to be bigger, and the arena must hold
        // whichever one the flags select.
        //
        // The FP4 side is sized for `fp4_term_max` terms because the ladder picks
        // its arm at run time (`INFERNO_EXPERT_MMA=fp4x2` is two terms) and a
        // buffer sized for the arm a run did *not* select cannot hold the one it
        // did - the same argument the int8 `@max` above makes. One term is the
        // single-term W4A4 rung and two is the residual split; both read the
        // fragment as `terms * k_tiles` tiles per row tile.
        .moe_a_frag => @max(
            groupedFragmentBytes(moe_rows, @intCast(geo.hidden)) * fp4_term_max,
            t * geo.hidden,
        ),
        // The token-major plane is `tokens` rows deep, not `moe_rows`: it holds
        // the **slice's** token rows, and the gather reads it for every entry.
        // `fragmentRows` rounds, because `perToken` evaluates the plan at
        // `tokens - 1` and the fragment layout is one 16-row tile a block.
        .moe_token_frag => groupedFragmentBytes(fragmentRows(tokens), @intCast(geo.hidden)) *
            fp4_term_max,
        .moe_token_scale => groupedScaleBytes(fragmentRows(tokens), @intCast(geo.hidden)) *
            fp4_term_max,
        .moe_token_rows => t * @sizeOf(u32),
        // The int8 arm's `Q8_1` scale planes are one f32 per
        // `int8_mma.activation_block` elements, and that block is **16**, not
        // the 32 this expression was written for: halving it (issue-148, the
        // 0.05604 -> 0.05577 arm) doubled the plane and left the reservation
        // behind, so `INFERNO_EXPERT_MMA=q8` tripped
        // `routedExpertSlabInt8`'s size assertion before its first launch.
        // Read the kernel's own constant rather than copy its value.
        .moe_a_scale => @max(
            groupedScaleBytes(moe_rows, @intCast(geo.hidden)) * fp4_term_max,
            t * (geo.hidden / int8_mma.activation_block) * f32_bytes,
        ),
        .moe_down_frag => @max(
            groupedFragmentBytes(moe_rows, @intCast(geo.intermediate)) * fp4_term_max,
            t * geo.intermediate,
        ),
        .moe_down_scale => @max(
            groupedScaleBytes(moe_rows, @intCast(geo.intermediate)) * fp4_term_max,
            t * (geo.intermediate / int8_mma.activation_block) * f32_bytes,
        ),
        .moe_grouped_schedule => groupedScheduleBytes(geo, tokens),
        .moe_grouped_tables => groupedTableBytes(geo),
        .moe_gemv_groups => @max(
            3 * geo.top_k * @import("../kernels/gemv.zig").f32_group_bytes,
            // A verify's device route writes one record per distinct expert
            // over the route's `rows_max * top_k` pairs: a
            // `F32GroupPairRows` (56 B) and a `F32GroupRows` (40 B) region of
            // that many records, 8,640 B at the checkpoint's top_k = 10.
            @as(u64, @import("../kernels/moe.zig").dense_row_rows_max) *
                geo.top_k *
                (@import("../kernels/gemv.zig").f32_group_pair_rows_bytes +
                    @import("../kernels/gemv.zig").f32_group_rows_bytes),
        ),
        .moe_expert_out => @as(u64, combine_rows) * t * geo.hidden * f32_bytes,
        // The shared expert's gate/up and its `silu * up` are **tile-scoped**:
        // the expert is run one gather tile at a time and only its down product
        // - `moe_shared_out`, which the combine reads per token - is chunk-wide.
        .moe_shared_gate_up => moe_tokens * 2 * geo.shared * f32_bytes,
        .moe_shared_act => moe_tokens * geo.shared * f32_bytes,
        .moe_shared_out => t * geo.hidden * f32_bytes,
        .moe_shared_gated => t * geo.hidden * f32_bytes,
        // `t * widest` int8 codes plus `t * (widest / 32)` f32 scales, the two
        // views `exec`'s staged arm carves out of this one claim. `widest` is the
        // deepest dense contraction, i.e. the GDN `out_proj`'s `value_dim` - see
        // this buffer's declaration for why it is not `hidden`.
        .dense_q8_plane => blk: {
            const wide = @max(geo.hidden, geo.value_dim);
            break :blk t * wide + t * (wide / 32) * f32_bytes;
        },
        .logits => @as(u64, logits_rows) * geo.vocab * f32_bytes,
    };
}

/// Rows the indexer's streaming score band keeps: one per token, capped.
pub const score_rows_max: u64 = 256;

/// Bytes one row of the indexer's score band occupies: one streaming group of
/// block scores, `kernels/attention.zig`'s `score_group_blocks`.
fn score_row_bytes(geo: Geometry) u64 {
    assert(geo.compress_ratio > 0);

    const attention = @import("../kernels/attention.zig");
    return @as(u64, attention.score_group_blocks) * @sizeOf(f32);
}

/// Bytes the per-row selection bitmap occupies: one bit per union slot, rounded
/// to 32-bit words, for every row a prefill tile holds.
fn selectionMaskBytes(geo: Geometry) u64 {
    assert(geo.union_slots > 0);

    const words = (geo.union_slots + 31) / 32;
    return @import("../kernels/attention.zig").prefill_mma_rows * words * @sizeOf(u32);
}

/// Gathered rows one batch of the grouped MMA covers: the routed path's own
/// bound, because the slab tier holds `top_k` experts at a time.
///
/// **The whole-layer bound, not the gather scratch's.** `rowsUpper` sizes the
/// per-layer schedule (every batch's gather and destination rows), which is one
/// upload of a few tens of bytes per token and is not tiled. The *product*
/// buffers are `moeRows` below, one gather tile at a time.
pub fn groupedRows(geo: Geometry, tokens: u32) u32 {
    assert(tokens > 0);
    assert(geo.top_k > 0);

    return @import("../kernels/moe.zig").batchRowsUpper(
        tokens,
        @intCast(geo.top_k),
        @intCast(geo.top_k),
    );
}

/// Tokens one **MoE gather tile** covers.
///
/// The routed expert products are `top_k * tokens` gathered rows at worst, and
/// every one of those rows is a per-token term in the arena: at the checkpoint's
/// geometry the batch's `gate_up`, `act`, `down_out` and fragment buffers cost
/// **203,200 B/token**, which is 3.3 GB at a 16,384-token chunk and more than the
/// card has. None of it has to be that wide: an expert's weights are resident
/// while its rows are processed, and the rows of one expert inside one batch are
/// a contiguous span of the gathered-row space in token order, so the batch's row
/// span can be walked in **row tiles** with the weights untouched. The same
/// number of product launches, over fewer rows each; the gather index, the
/// combine destination and the tile map are already absolute, so a tile is a
/// `[row_first, rows)` slice of the schedule and no arithmetic moves.
///
/// 2,048 tokens is the tile: it is the chunk the PLE block and the arena were
/// measured at before a wide chunk existed, it keeps ~8 tiles at the 16,384-token
/// chunk the campaign is buying, and a tile costs 438 MB of fixed scratch against
/// the 3.3 GB the whole chunk's batch would.
pub const moe_tile_tokens: u32 = 2_048;

/// Gathered rows one MoE gather tile can address: the batch bound at
/// `min(tokens, moe_tile_tokens)`.
pub fn moeRows(geo: Geometry, tokens: u32) u32 {
    assert(tokens > 0);
    assert(geo.top_k > 0);
    assert(moe_tile_tokens > 0);

    return groupedRows(geo, @min(tokens, moe_tile_tokens));
}

/// Gathered rows one layer's grouped schedule spans at `tokens`.
fn groupedScheduleRows(geo: Geometry, tokens: u32) u32 {
    assert(tokens > 0);

    return @import("../kernels/moe.zig").rowsUpper(
        tokens,
        @intCast(geo.top_k),
        @intCast(geo.experts),
    );
}

/// The most FP4 activation terms the ladder stages per 64-value K window: the
/// two-term split (`INFERNO_EXPERT_MMA=fp4x2`) writes the first term's codes and
/// the residual's, one fragment tile each, so the planes are two deep.
pub const fp4_term_max: u64 = 2;

/// `rows` rounded up to the MMA row tile. `perToken` measures the plan's slope
/// between `tokens` and `tokens - 1`, so a buffer sized by the token bound must
/// accept a row count the fragment layout cannot express.
fn fragmentRows(rows: u32) u32 {
    assert(rows > 0);
    const moe = @import("../kernels/moe.zig");
    return (rows + moe.mma_rows - 1) / moe.mma_rows * moe.mma_rows;
}

/// Bytes `rows` gathered rows' FP4 activation fragments occupy for `width`.
pub fn groupedFragmentBytes(rows: u32, width: u32) u64 {
    assert(rows > 0);
    assert(width > 0);

    const moe = @import("../kernels/moe.zig");
    const pack = @import("../weights/pack_nvfp4.zig");
    const padded = std.mem.alignForward(u32, width, moe.nvfp4_k);
    return pack.activationFragmentWords(rows, padded) * @sizeOf(u32);
}

/// Bytes the same rows' FP4 block scales occupy.
pub fn groupedScaleBytes(rows: u32, width: u32) u64 {
    assert(rows > 0);
    assert(width > 0);

    const moe = @import("../kernels/moe.zig");
    const pack = @import("../weights/pack_nvfp4.zig");
    const padded = std.mem.alignForward(u32, width, moe.nvfp4_k);
    return pack.activationScaleWords(rows, padded) * @sizeOf(u32);
}

/// Bytes one layer's grouped schedule occupies: the gather and the combine
/// destination per gathered row, and three words per row tile.
fn groupedScheduleBytes(geo: Geometry, tokens: u32) u64 {
    const rows = groupedScheduleRows(geo, tokens);
    const moe = @import("../kernels/moe.zig");
    assert(rows % moe.mma_rows == 0);

    return (@as(u64, rows) * 2 + @as(u64, rows / moe.mma_rows) * 3) * @sizeOf(u32);
}

/// Bytes one batch's weight tables occupy, over every batch width the pool can
/// present.
fn groupedTableBytes(geo: Geometry) u64 {
    assert(geo.experts > 0);

    var bytes: u64 = 0;
    var capacity: u32 = 1;
    while (capacity <= geo.top_k) : (capacity += 1) {
        const batches = (geo.experts + capacity - 1) / capacity;
        const bases = @as(u64, capacity) * 6 * @sizeOf(u64);
        const scales = @as(u64, capacity) * 3 * @sizeOf(f32);
        const stride = std.mem.alignForward(u64, bases + scales, @sizeOf(u64));
        bytes = @max(bytes, @as(u64, batches) * stride);
    }
    assert(bytes > 0);
    return bytes;
}

/// Bytes `push` rounds every claim to, inside the region.
///
/// Coarser than an element and finer than a page: a 4096-byte round per buffer
/// was the old `forwardScratchAlignment` term, 28,924 B of hand-measured
/// padding, and it exists only because each buffer was its own allocation.
pub const claim_align: u64 = 256;

/// Bytes an aliased claim is nudged by when it would share a base with another,
/// which the epoch registry needs (see this file's header).
pub const base_tie_break: u64 = 256;

/// Whether the packer may give two buffers with disjoint phase lifetimes the
/// same bytes.
///
/// **`true`, and the reason it was `false` for so long is the reason it is worth
/// 1,088,978,944 B a card now.** The table beside this flag is the audited one:
/// I-113b fixed five wrong intervals, I-126 found **three more** by walking every
/// claim against `model/exec.zig`'s launch order — `moe_logits` (claimed over the
/// block's `[.qkv, .out]`, actually `.router`), `injection` (ended at
/// `.inject_attn`, but `inject(.mlp)` reads it too) and the shared expert's
/// `gate_up`/`act` pair (claimed `.router`, but the shipped loaded path launches
/// `loadedSharedExpert` inside the fetch batch loop, i.e. in `.gather`).
///
/// **The epoch guard cannot see this class**: it refuses a read of a buffer
/// nothing has written, not a read of bytes an alias overwrote. So the proof is
/// behavioural and it is now complete on both limbs I-126 asked for:
///
/// * the packing itself — I-126's 4,096-token arm (same next id, same argmax
///   bits, byte for byte, from the real checkpoint) plus this lane's
///   16,384-token chunk arm, which walks four 4,096-token slices on four ranks;
/// * the **KLD gate**, 100 chunks at T 512: **0.05552**, the recorded number to
///   the fifth decimal. An interval that let one phase overwrite another's bytes
///   cannot leave a 25,500-row KL unchanged, and it would not leave the ids
///   unchanged either.
///
/// With the flag off the packer never shares bytes, so the region is the sum of
/// its 68 claims: **2,964,492,288 B** at the shipped 4,096-token walk, against
/// **1,875,513,344 B** packed. That is 1,088,978,944 B of a card's VRAM back to
/// the expert pool — 393 slabs at the 2,768,896 B stride — for no arithmetic and
/// no change to any launch.
///
/// What is left is the **one shape a phase packer cannot express**: every GDN
/// buffer and every attention/indexer buffer claims the block's `[.qkv, .out]`,
/// so a linear layer's scratch (214,784 B/token) and an indexed layer's
/// (144,908 B/token) are reserved *side by side* even though no layer runs both.
/// Expressing that needs a per-layer-kind axis in `Phase`, which is a change to
/// the liveness model rather than to a table.
pub const alias_lifetimes: bool = true;

/// One placed claim: the bytes `Buffer` occupies and where.
pub const Placement = struct {
    offset: u64,
    bytes: u64,
};

/// The region one chunk's forward scratch occupies, and where each buffer sits.
pub const Plan = struct {
    total: u64,
    offsets: [buffer_count]u64 = [_]u64{0} ** buffer_count,

    pub fn at(self: *const Plan, which: Buffer) u64 {
        return self.offsets[@intFromEnum(which)];
    }
};

/// Places every claim at the lowest offset no live-at-the-same-time claim
/// occupies.
///
/// `occupants` is a stack array of the claims placed so far. The packing rule
/// is one line of statement: two buffers may share bytes **iff** their phase
/// intervals do not intersect — everything else is arithmetic. Complexity is
/// quadratic in the buffer count (64), which is the price of not carrying an
/// interval tree for a table that is fixed at comptime.
pub fn plan(geo: Geometry, tokens: u32, combine_rows: u32) Plan {
    assert(tokens > 0);
    assert(buffer_count > 0);

    var placed: [buffer_count]struct { offset: u64, bytes: u64, span: Lifetime } =
        undefined;
    var count: usize = 0;
    var result = Plan{ .total = 0 };

    for (0..buffer_count) |index| {
        const which: Buffer = @enumFromInt(@as(u8, @intCast(index)));
        const span = claims[index];
        const raw = bytesOf(geo, which, tokens, combine_rows);
        assert(raw > 0);
        const bytes = std.mem.alignForward(u64, raw, claim_align);

        // The lowest offset whose bytes do not intersect a claim that is live
        // at the same time, and whose base is not already taken.
        var offset: u64 = 0;
        while (true) {
            var bumped: ?u64 = null;
            for (placed[0..count]) |other| {
                const hits = offset < other.offset + other.bytes and
                    other.offset < offset + bytes;
                if (!hits) {
                    continue;
                }
                if (span.overlaps(other.span) or !alias_lifetimes) {
                    bumped = other.offset + other.bytes;
                    break;
                }
                // Disjoint lifetimes may share bytes, but not a base address.
                if (offset == other.offset) {
                    bumped = offset + base_tie_break;
                    break;
                }
            }
            const next = bumped orelse break;
            offset = next;
        }
        assert(offset % claim_align == 0);
        placed[count] = .{ .offset = offset, .bytes = bytes, .span = span };
        count += 1;
        result.offsets[index] = offset;
        result.total = @max(result.total, offset + bytes);
    }
    assert(count == buffer_count);
    assert(result.total > 0);
    result.total = std.mem.alignForward(u64, result.total, page_bytes);
    return result;
}

/// Bytes one more token costs at `tokens`, from the plan itself: the slope
/// between two bounds. The old region had one such number because every buffer
/// scaled with the bound; here only some do, and the peak moves between phases,
/// so the slope is measured rather than restated.
pub fn perToken(geo: Geometry, combine_rows: u32, tokens: u32) u64 {
    assert(tokens > 1);

    const high = plan(geo, tokens, combine_rows).total;
    const low = plan(geo, tokens - 1, combine_rows).total;
    if (high <= low) {
        return 0;
    }
    return high - low;
}

/// Bytes a device allocation is rounded to.
pub const page_bytes: u64 = 4096;

test "the arena's region is the high-water mark over phases, not the sum" {
    const geo = checkpointGeometry();
    const tokens: u32 = 448;
    const planned = plan(geo, tokens, test_combine_rows);

    var sum: u64 = 0;
    for (0..buffer_count) |index| {
        const which: Buffer = @enumFromInt(@as(u8, @intCast(index)));
        sum += std.mem.alignForward(u64, bytesOf(geo, which, tokens, test_combine_rows), claim_align);
    }
    // The packing has to be a real saving when it is on, and exactly the sum
    // when it is off — both directions, because the flag is a policy and a
    // region larger than the sum would be a packer defect either way.
    if (alias_lifetimes) {
        try std.testing.expect(planned.total < sum);
    } else {
        try std.testing.expectEqual(
            std.mem.alignForward(u64, sum, page_bytes),
            planned.total,
        );
    }
    const slope = perToken(geo, test_combine_rows, tokens);
    try std.testing.expect(slope > 0);
    try std.testing.expect(slope < sum / tokens);
}

test "no two live-at-once claims share bytes, and no two share a base" {
    const geo = checkpointGeometry();
    const planned = plan(geo, 448, test_combine_rows);

    for (0..buffer_count) |left| {
        const left_span = claims[left];
        const left_off = planned.offsets[left];
        const left_end = left_off +
            std.mem.alignForward(u64, bytesOf(geo, @as(Buffer, @enumFromInt(@as(u8, @intCast(left)))), 448, test_combine_rows), claim_align);
        for (left + 1..buffer_count) |right| {
            const right_span = claims[right];
            const right_off = planned.offsets[right];
            const right_end = right_off + std.mem.alignForward(
                u64,
                bytesOf(geo, @as(Buffer, @enumFromInt(@as(u8, @intCast(right)))), 448, test_combine_rows),
                claim_align,
            );
            try std.testing.expect(left_off != right_off);
            if (left_span.overlaps(right_span) or !alias_lifetimes) {
                const disjoint = left_end <= right_off or right_end <= left_off;
                try std.testing.expect(disjoint);
            }
        }
    }
}

test "the plan grows monotonically with the token bound" {
    const geo = checkpointGeometry();
    var previous: u64 = 0;
    var tokens: u32 = 1;
    while (tokens <= 1024) : (tokens += 1) {
        const planned = plan(geo, tokens, test_combine_rows);
        try std.testing.expect(planned.total >= previous);
        previous = planned.total;
    }
}

/// Combine rows the single-rank deployment addresses its routed product by:
/// the router's `top_k`.
pub const test_combine_rows: u32 = 10;

/// The checkpoint's own text dimensions, as one constant.
///
/// `Geometry.fromConfig` is how the forward derives them; this is the same
/// numbers stated once so a reservation can be sized without a config in hand
/// (`mem/placement.zig` asks for it on the load path). `model/loaded.zig`'s
/// state grid asserts the two agree for the shipped config, so the constant
/// cannot drift into a second geometry.
pub fn checkpointGeometry() Geometry {
    return .{
        .hidden = 2560,
        .hyper = 10240,
        .hc_count = 4,
        .heads = 24,
        .head_dim = 256,
        .kv_dim = 512,
        .index_heads = 4,
        .index_dim = 128,
        .index_kv_heads = 1,
        .slots = 2051,
        .block_topk = 512,
        .experts = 512,
        .top_k = 10,
        .intermediate = 640,
        .shared = 640,
        .conv_dim = 10240,
        .value_dim = 6144,
        .key_dim = 2048,
        .gdn_heads = 48,
        .vocab = 248320,
        .arena_length = 262144,
        .compress_ratio = 4,
        .union_slots = 32816,
    };
}

test "the routed products and the PLE block are tile-bounded, not chunk-bounded" {
    // **The keystone of the 16,384-token chunk.** Both families were per-token
    // terms of the arena: the routed products were `top_k * tokens` gathered rows
    // (203,200 B/token at the checkpoint's geometry) and the PLE block's own
    // scratch was 184,320 B/token, so the pair was 15.9 GB at 16,384 tokens
    // against a card that has 16.5 G and 5.5 G of it already spent on weights.
    // Both are now one tile wide - `moe_tile_tokens` here and
    // `kernels/ple.zig`'s `run_tile_tokens` - so their cost stops growing at the
    // tile and the same forward reserves correctly at any chunk above it.
    //
    // What is **not** tile-bounded is the int8 arm's `Q8_1` plane: it is the
    // chunk's own token rows quantised once per layer, so it is per-token by
    // construction (3,600 B/token across the four planes). Those four claims are
    // the wider of the two shapes and the next test states that.
    const tiled = [_]Buffer{
        .moe_gate_up,
        .moe_act,
        .moe_down_out,
        .moe_shared_gate_up,
        .moe_shared_act,
    };
    var family: u64 = 0;
    for (tiled) |which| {
        const at_tile = roundedClaim(which, moe_tile_tokens);
        try std.testing.expect(at_tile > 0);
        // The same bytes at every chunk from the tile up: a chunk cannot widen
        // the product buffers, because a gather tile is what a launch covers.
        for ([_]u32{ 2048, 4096, 8192, 16384 }) |tokens| {
            try std.testing.expectEqual(at_tile, roundedClaim(which, tokens));
        }
        // And below the tile the chunk is the bound: a 1,024-token chunk asks for
        // fewer rows than the tile (the row padding is why it is not exactly
        // half).
        try std.testing.expect(roundedClaim(which, 1024) < at_tile);
        family += at_tile;
    }
    for ([_]Buffer{ .moe_a_frag, .moe_a_scale, .moe_down_frag, .moe_down_scale }) |which| {
        family += roundedClaim(which, 16384);
    }
    // The family's whole cost at a 16,384-token chunk, per token: 27,135 B
    // against the 203,200 the routed products were. The bound is stated, not
    // re-derived.
    // 28,574 B/token, of which 1,439 is the FP4 arm's residual plane (the arena
    // reserves `forward_arena.zig`'s `fp4_term_max` copies because
    // `INFERNO_EXPERT_MMA=fp4x2` is a run-time arm). Against the 203,200 B/token
    // the routed products were per token, the win this test pins is intact.
    const per_token = family / 16384;
    try std.testing.expect(per_token <= 29_000);
    try std.testing.expect(203_200 / per_token >= 7);

    // The PLE block, the same claim on the other family.
    const placement = @import("placement.zig");
    const ple = @import("../kernels/ple.zig");
    try std.testing.expectEqual(
        placement.pleBlockBytes(ple.run_tile_tokens),
        placement.pleBlockBytes(16384),
    );
    try std.testing.expect(placement.pleBlockBytes(16384) <= 400_000_000);
}

/// Bytes one claim occupies, exactly as `plan` rounds it.
fn roundedClaim(which: Buffer, tokens: u32) u64 {
    assert(tokens > 0);

    const raw = bytesOf(checkpointGeometry(), which, tokens, test_combine_rows);
    return std.mem.alignForward(u64, raw, claim_align);
}

test "the plan at a 16,384-token chunk is the tile's bill, and the fit bar is named" {
    // What this pins is the progress the tile bought, not the final fit: the
    // pair (forward arena + the PLE block's growth over the measured 66-token
    // workspace) at 16,384 tokens, against the terms the load itself reported
    // when it refused that chunk (`placement`'s refusal print, tree 3e02396 —
    // vram 16,514,613,248, fixed dense weights 5,521,688,320, kv 402,653,184,
    // layer state 180,584,448, rope 8,454,144, modules 25,165,824, workspace base
    // 92,274,688). Those terms leave **10,283,792,640 B** for the pair, and the
    // policy's 480-slab hot set takes 1,329,686,400 B of it before any fetch-pool
    // slot. A future change that shrinks the arena further moves this number; a
    // change that grows a per-token term above the tile moves it up.
    const geo = checkpointGeometry();
    const placement = @import("placement.zig");
    const tokens: u32 = 16384;
    const arena = plan(geo, tokens, test_combine_rows).total;
    const pair = arena + placement.pleBlockGrowth(tokens);
    // 9,930,055,680 before the int8 arm's `Q8_1` scale planes were resized from
    // one f32 per 32 elements to one per `int8_mma.activation_block` (16), and
    // 9,934,909,440 before the two-term FP4 split's residual plane was reserved:
    // +17,022,976 B, the extra fragment plane per quantised operand. `terms == 1`
    // reads and writes exactly the bytes it always did; what grew is the
    // reservation the run-time arm needs. **7,198,969,856 since the packer was
    // turned on** (`alias_lifetimes`), i.e. -2,752,962,560 B at this chunk and
    // -1,088,978,944 B at the shipped 4,096-token walk; the sum this region used
    // to be is what the test beside this one prints.
    try std.testing.expectEqual(@as(u64, 6_649_581_568), arena);
    // Pinned exactly rather than bounded: the pair must fit the
    // 10,283,792,640 B the load's own terms leave, and it does with
    // 2,905,794,816 B to spare - a change that spends that margin should have
    // to say so here, not inside a loose bound.
    try std.testing.expectEqual(@as(u64, 6_828_609_536), pair);
    try std.testing.expect(pair <= 10_283_792_640);
    // The reserve is a whole number of pages and grows with the chunk.
    try std.testing.expect(arena % page_bytes == 0);
    try std.testing.expect(plan(geo, 4096, test_combine_rows).total < arena);
}
