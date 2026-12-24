//! The real checkpoint's weights bound for the forward pass (I-017c).
//!
//! Loading belongs to Rust now (`host/src/load/`), and the arena it fills lives
//! inside the Zig device session (`hw/load_session.zig`). This module is the
//! other half of that bridge: it re-walks the manifest with
//! `weights/shard.zig`'s own walk, binds each tensor the forward reads to the
//! arena offset that walk named, and proves that the offsets the loader copied
//! to are exactly those — tensor by tensor, in the walk's order.
//!
//! **One source of offsets.** No byte offset is computed here. The walk visits
//! the tensors in order (`shard.walkRank`), and each visit is matched
//! positionally against the extent list the loader was handed
//! (`shard.collectExtents`, stored on the plan session). A tensor's arena slot
//! is read off that list; the loader's own copy instruction for the same
//! position must name the same destination and the same source range. Two
//! spellings of an offset would make the check a tolerance, so there is one.
//!
//! **What this is today, plainly.** `embed_tokens` (bf16, host-mapped,
//! gather-only), `lm_head` (bf16: this rank's tensor-parallel row slice, or the
//! whole table in the plan's replica mode) and every decoder layer's weight
//! views — 1,056 of them — are bound, including each layer's two
//! hyper-connection blocks, router and shared expert. The head *runs* inside
//! `exec.Model`, and the whole 48-layer stack is wired (I-017c stage R), so one
//! `forward` is the model's own computation from embedding to logits. Whether
//! that computation is *the model* rather than a self-consistent one is
//! measured, not asserted: `host/tests/real_quality.rs` (I-031) runs the same
//! ids as the published BF16 exllamav3 trace and reports top-1 agreement, KL
//! and the logit scale row by row.
//!
//! **Layer 0's GDN block runs.** `Model.runGdnBlock` drives
//! `exec.Model.runLoadedBlock`: four BF16 input projections and this rank's
//! `out_proj` slice through `gemv_bf16`, then the causal conv, the chunked
//! UT-scan and the gated norm. The four parameter vectors those kernels read in
//! f32 (conv taps, `A_log`, `dt_bias`, gated-norm weight) are widened once at
//! bind from the same mapping bytes — `widenParam` — never per forward and
//! never on the device. The block's output is reported against `ref/gdn.forward`
//! fed the same nine tensors widened; that is a measured number, not a gate.
//!
//! **Layer 0 runs whole.** `Model.runLoadedLayer` is the one forward's decoder
//! body - embed -> hyperMix -> GDN -> inject -> hyperMix -> MoE (router, shared,
//! and the routed experts through the tier) -> inject - addressed to one layer,
//! because the scope carries four caches and the measurement reports one layer.
//! `measureLayerTotal` reports every phase of that same run against its oracle
//! and the layer total against `ref/layer.forward`.
//!
//! **Layer 1's PLE block runs on real bytes.** `openPle` proves the
//! checkpoint's own n-gram index is `ple.deriveHeadTable`'s, maps the 47.7 GiB
//! e4m3 table (mapped, never read into RAM: the gather is 16 rows per token
//! through the mapping and the pool's `pread`s) and hands the forward
//! `exec.Model.openPleLoaded`, so `runPle` is the one PLE with two weight
//! sources. `measurePle` runs that block and reports every phase against
//! `ref/ple.zig` over the same widened bytes.
//!
//! **Layer 3's indexed attention runs on real bytes.** `exec.Model`'s
//! `attentionBlockLoaded` is the forward's block - the checkpoint's interleaved
//! `q_proj` split per head, the per-head norms, mRoPE, the KV append from the
//! carve, the indexer's block scoring and selection, the gathered softmax and
//! this rank's `o_proj` rows - and `measureAttention` reports every phase of
//! that same run against `ref/attention.zig`, plus whether the device selected
//! the reference's KV lists exactly. The scope is the prefix 0..3, so layers 0
//! (GDN) and 3 (indexed attention) are measured in one instance and one carve;
//! `measureLayerTotal`/`runLoadedLayer` address the layer they report rather
//! than the whole scope.
//!
//! **The final mixer runs** (`measureMixer`): the model's last hyper-connection
//! block, which has no injection weights, through the forward's own
//! `forwardMixer` — the same kernel call a decoder layer's mix makes, with a
//! null injection pointer. Measured on `4.147e-7` against `ref/hc.zig` over the
//! same widened bytes, in line with the layer hyperMix's ~1e-6, because the
//! block is f32 arithmetic over bf16 weights.
//!
//! What is still refused: a walk over a layer whose tensors are not bound
//! (`error.LayerNotBound` — three layers are staged, so layer 2 is the first),
//! and a walk that needs a cache outside the carve's scope.
//!
//! **The head is exec's, not this file's.** `Model.runHeadOnly` drives
//! `exec.Model`'s own BF16 head over the state carved from the placement's
//! reserved region, and `runGdnBlock` drives the forward's own block. This file
//! binds views, widens parameters once, and compares — it computes no product
//! of its own (target state invariant 1).

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const collective = @import("collective.zig");
const dense_int8 = @import("../weights/dense_int8.zig");
const hyper_hc8 = @import("../weights/hyper_hc8.zig");
const device = @import("../hw/api.zig").load_session;
const config_bridge = @import("config_bridge.zig");
const exec = @import("exec.zig");
const kernel_family = @import("../hw/kernel_family.zig");
const load_api = @import("../weights/load_api.zig");
const manifest = @import("../weights/manifest.zig");
const multi = @import("multi.zig");
const plan_module = @import("plan.zig");
const placement = @import("../mem/placement.zig");
const ple = @import("../kernels/ple.zig");
const quant = @import("../weights/quant.zig");
const ref_attention = @import("../ref/attention.zig");
const ref_ple = @import("../ref/ple.zig");
const ref_gdn = @import("../ref/gdn.zig");
const ref_layer = @import("../ref/layer.zig");
const forward_arena = @import("../mem/forward_arena.zig");
const ref_fixtures = @import("../ref/fixtures.zig");
const ref_hc = @import("../ref/hc.zig");
const ref_rope = @import("../ref/rope.zig");
const state_module = @import("state.zig");
const ops = @import("../ref/ops.zig");
const ref_moe = @import("../ref/moe.zig");
const generate = @import("generate.zig");
const snapshot = @import("snapshot.zig");
const checkpoint = @import("checkpoint.zig");
const route_profile = @import("../mem/route_profile.zig");
const shard = @import("../weights/shard.zig");

const assert = std.debug.assert;

/// Bytes per BF16 element, the dtype of every tensor this stage binds.
const bf16_bytes: u64 = 2;

/// Audit switch for the head gather (I-106): one line per gather naming the
/// bytes it moved and the wall time the collective cost, which is how the
/// head exchange's own price is reported rather than derived. It is off unless
/// the variable is exported, and it is registered in `host/src/config.rs`'s
/// `FOREIGN_VARIABLES` so an operator can export it without the server
/// refusing the name.
const head_gather_audit_variable = "INFERNO_HEAD_GATHER_AUDIT";

/// The two token bounds one rank's plan carries: the **chunk** one forward call
/// accepts, and the **walk** the forward arena is sized by.
const ForwardBounds = struct {
    /// Tokens one `forward` may be asked for. The KV append, the mRoPE row and
    /// the GDN recurrence are indexed by absolute position, so this is what a
    /// caller walks a prompt in.
    chunk_tokens: u32,
    /// Tokens one walk of the layer stack covers: what the state's forward
    /// buffers are and what `exec.Model.forward` slices the chunk into. Equal to
    /// `chunk_tokens` unless the load pinned a micro-batch.
    walk_tokens: u32,
};

/// The chunk and the walk this model's plan decided.
///
/// **Derived at load from this rank's measured free VRAM**, not chosen here:
/// `placement.placeMeasured` searches for the widest chunk the card's room
/// carries, caps it at the measured throughput optimum
/// (`placement.chunk_tokens_optimum`, stage 84) and sizes the arena by the walk
/// (`placement.walkTokens`), carrying both on the rank's record — so the state's
/// token bound, the reservation the arena was carved out of and the slice the
/// forward walks are one number each, and they cannot disagree. The chunk was a
/// 66-token constant while the per-token term was 7.06 MiB, then 448 from the old
/// scratch budget; both were constants because the reservation could not ask the
/// card.
///
/// The head pass chunks by the caller's id count (the ABI caps that at
/// `chunk_tokens`), and its logits are bit-identical either way (pinned in
/// `host/tests/real_logits.rs`).
/// The layers one rank owns under `mode`: the layer split's range, and the whole
/// model for every other mode. The one spelling the bind, the forward's layer
/// groups and the tier's address space read.
fn ownedLayers(mode: placement.DenseMode, rank: u32) placement.LayerRange {
    assert(rank < shard.rank_count);
    assert(@intFromEnum(mode) <= @intFromEnum(placement.DenseMode.layer_split));

    return if (mode == .layer_split)
        placement.layersOf(rank)
    else
        placement.whole_range;
}

/// The device finiteness mask a walk over `scope` seeds: bits
/// `[first, first + count)` set. It is `exec.scopeMask`'s arithmetic, restated
/// here because the report is what compares against it, and a bit that leaks in
/// from outside the scope would make every stage's `all_finite` false.
///
/// Run 0 covers the whole scope for every split that ships: a two-run scope
/// needs a bit per run and is refused here rather than reported as non-finite.
fn scopeMask(scope: state_module.Scope) u64 {
    assert(scope.count() > 0);
    assert(scope.set.runs[1].count == 0);

    return ((@as(u64, 1) << @intCast(scope.count())) - 1) << @intCast(scope.first());
}

/// Whether `rank` is the rank that owns the model's tail — `lm_head` and the
/// final mixer — and therefore runs them.
///
/// Every rank does in every mode but a layer split: a replica arena holds the
/// head whole on each rank and a tensor-parallel one holds a band of it. Under a
/// layer split only the **last stage** does, because the tail consumes the
/// residual that stage produces (`DESIGN-layer-split.md` §2.2).
fn rankOwnsTail(mode: placement.DenseMode, rank: u32) bool {
    assert(rank < shard.rank_count);
    assert(@intFromEnum(mode) <= @intFromEnum(placement.DenseMode.layer_split));

    if (mode != .layer_split) return true;
    return placement.layersOf(rank).last() == placement.layer_count;
}

fn forwardBounds(plan: *const load_api.Session, rank: u32) !ForwardBounds {
    assert(rank < shard.rank_count);
    assert(plan.context_tokens > 0);

    const shards = plan.shards orelse return BindError.NotPlanned;
    const record = shards.ranks[rank].placement;
    if (record.chunk_tokens == 0 or
        record.chunk_tokens > placement.chunk_tokens_max())
    {
        return BindError.StateNotReserved;
    } else {
        assert(record.chunk_tokens >= 1);
    }
    // The walk is the arena's, and a plan that carries none is a reservation
    // this forward cannot spend.
    if (record.micro_batch_tokens == 0 or
        record.micro_batch_tokens > record.chunk_tokens)
    {
        return BindError.StateNotReserved;
    } else {
        assert(record.micro_batch_tokens >= 1);
    }
    assert(record.micro_batch_tokens <= record.chunk_tokens);
    return .{
        .chunk_tokens = record.chunk_tokens,
        .walk_tokens = record.micro_batch_tokens,
    };
}

/// The ceiling on one forward's token bound: what a stack array sized for
/// "any bound the plan can derive" has to hold. It is a bound, not the bound —
/// `tokenBound` returns that for a rank — and it is asserted against at every
/// use.
///
/// **Derived, never stated.** It *is* `placement.chunk_tokens_max()`: the one
/// constant `kernels/ple.zig` refuses a PLE capacity above, which is also the
/// ceiling `tokenBound` refuses a plan's chunk past, which is therefore the
/// ceiling on the state's `tokens_max` — so the array, the plan's derived chunk
/// and the state's own bound cannot disagree. The authority is that function;
/// this name exists only so the array has a length.
///
/// It was a literal `1024` while the plan derived and printed **4,096**, so a
/// forward of 1,025 ids passed the ABI's `tokens_max` check and then aborted on
/// `assert(ids.len <= token_bound_max)` *inside the C ABI* (exit 134) — the same
/// two-numbers-for-one-ceiling drift as I-113's 1,460,200 B scratch base
/// (I-118).
const token_bound_max: u32 = placement.chunk_tokens_max();

/// Return codes, taken from the load boundary rather than restated: one
/// boundary answers with one vocabulary.
pub const code_ok: i32 = load_api.code_ok;
pub const code_invalid_argument: i32 = load_api.code_invalid_argument;
pub const code_out_of_range: i32 = load_api.code_out_of_range;
pub const code_refused: i32 = load_api.code_refused;
/// The arena and the walk disagree about where a tensor lives, or the loader's
/// copy instructions are not the walk's. Never a tolerance: stop and report.
pub const code_offset_mismatch: i32 = 6;
/// A tensor the forward needs is missing, or its dtype or shape is not the one
/// the checkpoint's own header declares.
pub const code_tensor: i32 = 7;
/// A device call or a kernel refused.
pub const code_device: i32 = 8;
/// The arena's tail is not the state region the placement reserved: opening
/// would carve KV and recurrent state out of bytes sized for something else.
pub const code_state_not_reserved: i32 = 9;
/// A second sequence, or a model-level forward/reset, while one already owns
/// the state: the loaded path has one KV arena and one GDN recurrence.
pub const code_sequence_open: i32 = 10;
/// The handle names no live issuance: closed, forged, or its cell was reused.
pub const code_stale_sequence: i32 = 11;
/// The sequence's model was closed, so the state it owned is gone.
pub const code_model_closed: i32 = 12;
/// `open` was given no prompt ids. A loaded sequence starts from a prompt, not
/// from an invented beginning-of-sequence token.
pub const code_empty_prompt: i32 = 13;
/// The sequence's position and the caches disagree: the KV rows are not its.
pub const code_sequence_state: i32 = 14;
/// A block checkpoint cannot answer: the plan reserved none (`INFERNO_CHECKPOINTS`
/// unset), every reserved shadow set is issued, or nothing was captured into the
/// set the handle owns. One code for "this return point does not exist" rather
/// than one per cause, as `snapshot_unusable` is for the MTP restore point.
/// Not `code_no_checkpoint` — that name is `load_api`'s "no checkpoint
/// directory", a different refusal with a different fix.
pub const code_checkpoint_unavailable: i32 = 16;
/// The checkpoint handle names no live issuance: closed, forged, or its cell was
/// reused.
pub const code_stale_checkpoint: i32 = 17;
/// A KV row range the sequence may not read: an import that leaves a gap, or a
/// checkpoint restore past the rows this sequence has written or imported.
pub const code_kv_rows_not_valid: i32 = 18;

/// Everything this module can refuse, as a closed set.
pub const BindError = error{
    NotPlanned,
    NoArena,
    NotCurrent,
    OffsetMismatch,
    CopyMismatch,
    MissingTensor,
    WrongDtype,
    /// The real-weight diagnostic widens the roped KV rows as bf16, so it cannot
    /// read a cache the fp16 KV arm wrote (`INFERNO_KV_FP16`). Refused by name
    /// rather than compared through the wrong interpretation.
    KvFp16CaptureUnsupported,
    WrongShape,
    OutOfRange,
    Kernel,
    Driver,
    /// A host buffer for one layer's probe could not be allocated.
    OutOfMemory,
    /// The arena does not carry the state region the placement promised. The
    /// loaded forward sizes its carve from the placement, so a short arena is
    /// a plan defect and a refusal, never a smaller cache.
    StateNotReserved,
    /// Free VRAM beside the arena cannot hold even one fetch-pool slab, so the
    /// routed block cannot read a cold expert. A finding, not a workaround.
    PoolDoesNotFit,
    /// A sequence already owns this model's state (or a model-level forward or
    /// reset was asked for while it does).
    SequenceOpen,
    /// A handle the sequence pool never issued, has closed, or has moved past.
    StaleSequence,
    /// The sequence's model was closed; the slot is an orphan.
    ModelClosed,
    /// `open` was asked for an empty prompt.
    EmptyPrompt,
    /// The sequence's position and the KV the model holds disagree. The state
    /// is not this sequence's, so continuing would read another run's rows.
    SequenceState,
    /// Every sequence slot is taken.
    OutOfSequences,
    /// A restore was asked for with no capture taken, or the capture belonged to
    /// another sequence or another layout. A named refusal, never a partial
    /// copy: a half-restored recurrence is a plausible wrong answer.
    SnapshotUnusable,
    /// `connect` was asked for a model that is already joined to peers.
    AlreadyConnected,
    /// The driver cannot connect this rank to a peer over P2P, so the head
    /// gather has no path to the peer's band.
    NoPeer,
    /// `connect` was asked to form a second loaded head cluster in a process
    /// that already has one. The four-thread rendezvous is process-wide, so a
    /// different rank set must be refused rather than wait on a barrier it
    /// does not own.
    ClusterInUse,
    /// The plan is a layer split and this build can size and load it but not
    /// run its forward: the residual handoff and the scoped layer loop are
    /// `DESIGN-layer-split.md`'s step 2. Refused by name so a run that would
    /// walk all 48 layers over an arena holding 12 dies here instead of
    /// reading unbound weights.
    LayerSplitForwardUnwired,
    /// A block checkpoint was asked for and this deployment reserved none: the
    /// plan's `INFERNO_CHECKPOINTS` is 0, every reserved shadow set is already
    /// issued, or nothing has been captured into the set the handle owns.
    CheckpointUnavailable,
    /// A checkpoint handle the pool never issued, or has moved past.
    StaleCheckpoint,
    /// A KV row range the sequence may not read: an import that leaves a gap,
    /// or a checkpoint restore past the rows this sequence has written or
    /// imported.
    KvRowsNotValid,
};

/// Twelve tensors make one shipped expert slab; the walk owns the number.
const slab_record_max: u32 = shard.slab_record_max;

/// Experts one layer holds; the all-512 deployment's slab count.
const layer_expert_count: u32 = 512;

/// The hot shard every rank loads for a layer: 512 / 4 ranks.
const hot_experts_per_layer: u32 = 128;

/// One layer's full routed block, measured against `ref/moe.zig`. Reported,
/// never gated (plan.md 7e).
///
/// A `hot_selected`/`cold_selected` pair counts the router's choices by where
/// the expert lives; `cold_fetched` counts the pool moves those choices
/// actually issued (a cold expert already in the pool from an earlier token is
/// not fetched again). A hot slab is never fetched: it is read in place from
/// the load arena.
pub const MoeReport = extern struct {
    layer: u32,
    tokens: u32,
    hot_selected: u32,
    cold_selected: u32,
    cold_fetched: u32,
    /// Slabs the plan kept in the arena (read in place) and addresses that are
    /// assembled from the checkpoint mapping on demand. `hot + cold` is the
    /// whole model's tier space, not one layer's 512.
    hot_slabs: u32,
    cold_slabs: u32,
    /// Wall time this block's cold fetches took, and the bytes they moved.
    cold_fetch_ns: u64,
    cold_fetch_bytes: u64,
    /// Bit 0: every selected expert's gate/up product is finite,
    /// bit 1: every activation, bit 2: every down product,
    /// bit 3: the block's output.
    finite: u32,
    /// Slabs the fetch pool holds: the most experts that can be resident at
    /// once, measured from free VRAM rather than assumed.
    pool_slots: u32,
    router_rel_rms: f64,
    gate_up_rel_rms: f64,
    act_rel_rms: f64,
    down_rel_rms: f64,
    combined_rel_rms: f64,
    elapsed_ns: u64,
};

/// The cold-slab assembly proof: one cold expert's image, dequantised both
/// from the assembled slab and from the checkpoint tensors directly.
pub const ColdSlabReport = extern struct {
    layer: u32,
    expert: u32,
    records: u32,
    slab_bytes: u64,
    image_digest: u64,
    /// Relative RMS between the two dequantisations. Zero is the claim: the
    /// image is the checkpoint's bytes in the slab's order.
    rel_rms: f64,
    /// Bytes of the image covered by a record (the rest is alignment padding).
    covered_bytes: u64,
};

/// One slab's resolution through the whole-model tier, and the image the
/// checkpoint holds for the same (layer, expert).
///
/// The gate is `equal`: a tier indexed by one layer's slab ids answers layer 40
/// with layer 0's bytes and every aggregate number still looks healthy - the
/// fetch count, the bytes moved and the pool all agree - so the only test that
/// can see it is the bytes.
pub const TierSlabReport = extern struct {
    layer: u32,
    expert: u32,
    /// The tier's own address for this pair: `layer * owners + expert`.
    address: u32,
    /// 1 when the plan kept this slab in the arena, i.e. read in place.
    hot: u32,
    /// The tier slot the fetch resolved to (an arena slot when `hot`).
    device_slot: u32,
    records: u32,
    slab_bytes: u64,
    /// FNV-1a 64 of the bytes the tier resolved for this address.
    fetched_digest: u64,
    /// FNV-1a 64 of `assembleSlab(layer, expert)` out of the checkpoint.
    assembled_digest: u64,
    /// 1 when the two images are byte-identical.
    equal: u32,
    /// Wall time the fetch took; zero when the slab was already resident.
    fetch_ns: u64,
};

/// One **whole forward** of the loaded model: the embedding gather, all 48
/// decoder layers, the final mixer and the head, with the argmax of the last
/// row and whether the residual stayed finite at every layer.
///
/// This is ONE greedy step, not an answer: there is no golden token id for this
/// checkpoint at this precision (plan.md 7i puts quality on the published bf16
/// trace, I-031), so the numbers here are a structural report - it ran, it
/// stayed finite, it produced a token - and the first id is a measurement, not
/// a claim about the model.
pub const ForwardReport = extern struct {
    rank: u32,
    device_index: u32,
    tokens: u32,
    /// Decoder layers the walk covered.
    layers: u32,
    /// The argmax of the last row's logits: the next token this one forward
    /// predicts. The path that produces it agrees with the published BF16
    /// reference at every position compared so far (I-031,
    /// `host/tests/real_quality.rs`); a token for a prompt the trace does not
    /// contain is still a measurement, not a golden id.
    next_token: u32,
    /// That logit's value.
    next_value: f32,
    /// Bit `i` set when layer `i`'s residual was entirely finite.
    layer_finite: u64,
    /// 1 when every one of `layers` bits is set.
    all_finite: u32,
    /// Cold slabs the tier fetched and the wall time they took.
    cold_fetches: u32,
    cold_fetch_ns: u64,
    /// Bytes those fetches moved across the link: `cold_fetches` slabs at the
    /// tier's own `slab_bytes`. It is the numerator of the PCIe proof
    /// (bytes/token divided by a measured copy rate), and it is the tier's
    /// count rather than `slabs x stride` because stride includes padding no
    /// copy moves.
    cold_fetch_bytes: u64,
    /// CPU wall time inside `cold_fetch_ns` that the tier spent assembling
    /// slab images out of the checkpoint mapping: the twelve `memcpy`s and the
    /// padding fill. A mapping-backed tier's fetch is host assembly plus a
    /// device copy, and this is the half that is not the link.
    assemble_ns: u64,
    /// Wall time of the whole forward.
    elapsed_ns: u64,
    /// Pinned host bytes the tier holds after the forward: its bounces, plus
    /// the provider's staging. The cold side itself is not pinned.
    tier_pinned_bytes: u64,
    /// The MoE blocks' own lap time: router, shared expert, every routed
    /// expert and the combine, over the whole walk. `cold_fetch_ns` is inside
    /// it (the tier's fetch is what `prepare` waits for), so
    /// `moe_ns - cold_fetch_ns` is the expert products themselves, and
    /// `elapsed_ns - moe_ns` is attention, PLE, the embedding gather, the head
    /// and the per-layer checks. It is how I-053's attribution is re-measured:
    /// the host dequant used to live in this lap.
    moe_ns: u64,
    /// The head's own lap: one `gemv_bf16` per token plus the widen, over
    /// `tokens` rows. It is inside `elapsed_ns - moe_ns`, so this is what
    /// isolates it: divide by `tokens` and the per-row cost says whether the
    /// head streams its whole `lm_head` slice once per token (which is what a
    /// chunk larger than a few tokens cannot afford) or once per chunk.
    head_ns: u64,
    /// Device time the tier's fetch pipeline was in flight: from the first
    /// copy of a batch starting to the last copy of that batch landing, summed
    /// over the forward's batches. Both ends are event timestamps on the fetch
    /// lanes, so this is the device's measurement of the transport, not a host
    /// clock around it.
    fetch_span_ns: u64,
    /// The part of `fetch_span_ns` the compute stream actually waited for: the
    /// time from the stream reaching its first product to the last slab of the
    /// batch landing. Zero means the fetch was fully hidden.
    fetch_exposed_ns: u64,
    /// `fetch_span_ns - fetch_exposed_ns`: fetch time that overlapped compute.
    /// It is a subtraction of two measured device times, not an estimate.
    fetch_overlapped_ns: u64,
    /// Host wall time this rank spent in the layer split's residual handoff:
    /// the ring's two rendezvous and the peer copy of one boundary, summed over
    /// the forward's slices. Zero on every deployment that is not a layer split,
    /// because no hop runs. It is inside `elapsed_ns` and inside no other term —
    /// the copy is neither a kernel nor the tier's fetch — so it is the hop's
    /// price per forward, and dividing by the slice count gives it per boundary.
    handoff_ns: u64,
    /// The part of `handoff_ns` that was **waiting** rather than moving bytes: the
    /// producer's wait for a free ring slot and the consumer's wait for the peer's
    /// publish. It is the pipeline's bubble, so the depth table reads the two
    /// together: a deeper ring should shrink this and leave the copy's own time
    /// where it was.
    hop_wait_ns: u64,
};

/// The three numbers a chunked prefill sizes itself from, and the only ones it
/// may not invent: one forward's token bound (a chunk), the KV arena's context
/// length (the sequence ceiling) and the vocabulary (a logits row's width).
///
/// The loop that spends them is the host's, because `plan.md` gives the host
/// *when* work runs and the core *how big*: a chunk larger than
/// `chunk_tokens` is refused by the forward, and more than `context_tokens` is
/// beyond the caches the plan reserved.
///
/// The prefill is the same forward called once per chunk with `State.length`
/// carrying the absolute position: the KV append, the mRoPE row and the GDN
/// recurrence all read it (target state invariant 1 - this is not a second
/// forward).
pub const PrefillLimits = extern struct {
    /// Tokens per forward a caller may ask for **and read every logits row of
    /// without banding**: `forward_arena.logits_rows`, the head's window.
    chunk_tokens: u32,
    /// Tokens the caches were reserved for: `State.arena_length`.
    context_tokens: u32,
    /// Logits values per row.
    vocab: u32,
    /// The widest forward the plan runs at all: `Model.chunk_tokens`, the chunk
    /// the load derived from the cards' room. `chunk_tokens` bounds a prompt
    /// walk that wants every row of one forward; above it the forward is
    /// accepted and its rows arrive in `chunk_tokens`-row bands, which is what
    /// `inferno_model_forward_logits_loaded` does. This field was the record's
    /// explicit padding, so the ABI's size and offsets are unchanged.
    chunk_tokens_max: u32,
    /// Tokens one forward **walks**: the slice the forward arena is sized by
    /// (`State.tokens_max`). Equal to `chunk_tokens_max` unless the plan pinned
    /// a micro-batch (`INFERNO_MICRO_BATCH`; the shipped default is 2,048, not
    /// the whole chunk). The head's band surface
    /// (`inferno_model_head_band_loaded`) indexes the **last walk's** rows, so a
    /// caller that bands a chunk needs this number to find the band's offset;
    /// `host/tests/real_determinism.rs` reads the last band of a 16,384-token
    /// chunk through it.
    walk_tokens: u32,
};

/// What opening a loaded sequence did: the prompt it prefilled (one chunk per
/// `chunk_tokens`), the position the sequence starts at, and the argmax of the
/// prompt's last row — the first token a greedy decode loop would append.
///
/// `position` is the number of KV rows the sequence owns: `[0, position)`.
/// `next_token` and `next_value` are the device's argmax of the logits at
/// `position - 1`, not a re-reduction on the host.
pub const SequenceOpenReport = extern struct {
    elapsed_ns: u64,
    /// Bit `i` set when layer `i`'s residual was entirely finite, over every
    /// chunk the prompt needed.
    layer_finite: u64,
    tokens: u32,
    chunks: u32,
    position: u32,
    next_token: u32,
    /// 1 when every layer this rank walked stayed finite in every chunk — the
    /// rank's own scope mask, as `ForwardReport.all_finite` is.
    all_finite: u32,
    next_value: f32,
};

/// What one block of parked KV costs on this rank, and the granularity the
/// export/import pair accepts (SRV-3).
///
/// **The core's answer, not Rust's arithmetic.** A 2,048-token block is
/// 13.9 MiB a rank and 55.5 MiB across the four ranks at `7,104 B/token/rank`
/// (KV 6,144 + indexer 960); the mRoPE cos/sin tables are a function of
/// position and are not stored.
///
/// `rows_ratio` is the indexer's compress ratio: one pooled indexer key covers
/// that many tokens, so `first` and `count` of an export or import must be
/// multiples of it (a block size is), and a range that splits one is refused
/// rather than answered with a partial row.
pub const BlockBytes = extern struct {
    /// Tokens the block covers: the value the caller asked.
    block_tokens: u32,
    /// `indexer_compress_ratio`: the granularity of a row range.
    rows_ratio: u32,
    /// Bytes one token's KV + indexer rows hold on this rank.
    bytes_per_token: u64,
    /// `block_tokens * bytes_per_token`.
    block_bytes: u64,
    /// Indexed layers this rank's export covers, in ascending layer order.
    indexed_layers: u32,
    /// Explicit padding, so the record is the core's size exactly.
    padding: u32,
};

/// What one `step` did: the token was appended at `position`, the forward
/// attended over `[0, position]`, and the logits of that row are the step's
/// output. `next_position` is `position + 1`, the next token's row.
pub const SequenceStepReport = extern struct {
    elapsed_ns: u64,
    layer_finite: u64,
    position: u32,
    next_position: u32,
    next_token: u32,
    all_finite: u32,
    next_value: f32,
    padding: u32 = 0,
    /// What the one-token forward inside the step cost the tier: the slabs it
    /// fetched, the bytes they moved, the host assembly inside that wall time,
    /// and the MoE laps it sits in. A step is the unit the decode target is
    /// quoted in, so the fetch attribution travels with it.
    cold_fetches: u32,
    padding2: u32 = 0,
    cold_fetch_ns: u64,
    cold_fetch_bytes: u64,
    assemble_ns: u64,
    moe_ns: u64,
    fetch_span_ns: u64,
    fetch_exposed_ns: u64,
    fetch_overlapped_ns: u64,
};

/// What one **verify** forward did: `rows` ids (1..=`k + 1` — 2..9 in a round,
/// 1 for the re-append of a rejected round) were appended at
/// `position` .. `position + rows`, and `next_token` is the
/// device's argmax of each of those rows — the ids the accept rule in
/// `host/src/engine/speculate.rs` compares the drafts against. The rows' ids are
/// written into the caller's own array, so this record carries the first of
/// them as a cross-check (`rows >= 1`) and nothing that is not a scalar.
pub const SequenceVerifyReport = extern struct {
    elapsed_ns: u64,
    layer_finite: u64,
    /// The absolute position the first row was appended at.
    position: u32,
    /// `position + rows`: the next token's row.
    next_position: u32,
    /// Rows this forward verified; the caller's id array holds this many.
    rows: u32,
    /// 1 when every layer stayed finite.
    all_finite: u32,
    /// The argmax of the **first** row, the one the caller's array already
    /// holds: a copy, never the only place it lives.
    next_token: u32,
    /// That argmax's logit value.
    next_value: f32,
    /// What the forward cost the tier, as a step's report carries it.
    cold_fetches: u32,
    padding: u32 = 0,
    cold_fetch_ns: u64,
    cold_fetch_bytes: u64,
    assemble_ns: u64,
    moe_ns: u64,
    fetch_span_ns: u64,
    fetch_exposed_ns: u64,
    fetch_overlapped_ns: u64,
};

/// What one **draft** step did, as the C ABI reports it. One draft step is a
/// collective command: the tail rank runs the module's arithmetic, then every
/// rank runs the banded head's rendezvous (`forwardHeadBandSplit`, `tokens = 1`,
/// `window = 1`), and only the reduced id crosses to the host. `draft_ns` is
/// the tail's module pass and `band_ns` the rendezvous (zero on the ranks that
/// ran no module, so `draft_ns + band_ns` is a rank's whole wall).
pub const SequenceDraftReport = extern struct {
    /// Wall time of this rank's whole draft step: module (tail only) + band.
    elapsed_ns: u64,
    /// The tail's module pass; zero on a rank that holds no module.
    draft_ns: u64,
    /// The band rendezvous: the tail's sample row pulled to every rank, four
    /// band argmaxes and the reduce.
    band_ns: u64,
    /// The reduced greedy id of the draft's sample row: the same value on every
    /// rank (the reduce runs on all four), which is why this is the only field
    /// the host reads out of the step. Zero on a module-only step
    /// (`inferno_model_sequence_draft_advance_loaded`), which ran no band.
    next_token: u32,
    /// The draft KV row this step wrote, `draft_cursor` before the step.
    position: u32,
    /// `position + 1`: the next draft step's row.
    next_position: u32,
    /// The probability of `next_token` under the draft head's own distribution
    /// (`exp(max) / sum exp` over the whole vocabulary row, reduced from the
    /// four bands): the drafter's stated chance for this draft position, which
    /// is what the window policy prices a draft by. Zero on a module-only step
    /// (`inferno_model_sequence_draft_advance_loaded`), which runs no head, and
    /// the same value on every rank (the band masses are a four-rank reduce,
    /// like the id).
    next_prob: f32,
};

/// One bf16 device matrix in `nn.Linear` layout: `[rows, cols]`, row-major, a
/// view into the session's arena. `data.bytes` is `rows * cols * 2` exactly,
/// because a view longer than its matrix would let a kernel read the next
/// tensor.
pub const Matrix = struct {
    data: cuda_context.DeviceBuffer,
    rows: u32,
    cols: u32,

    fn check(self: Matrix) void {
        assert(self.rows > 0);
        assert(self.cols > 0);
        assert(self.data.bytes == bytesFor(self.rows, self.cols));
    }
};

/// Bytes one bf16 `[rows, cols]` matrix occupies.
fn bytesFor(rows: u32, cols: u32) u64 {
    assert(rows > 0);
    assert(cols > 0);

    return @as(u64, rows) * cols * bf16_bytes;
}

/// One weight view of a decoder layer, bound for the stage-B probe: the same
/// bytes the layer's kernels will read, plus the header's own `ref` so the
/// probe can read the *mapping* for its f32 oracle without a second reader.
///
/// Every role the layer reads is bound, not just the attention block's nine:
/// the hyper-connection blocks, the router and the shared expert are the same
/// bytes the block kernels take, and binding them here is what makes the probe
/// a per-tensor statement about the layer. What is still *not* wired is the
/// layer around the block (hyperMix, injection, MoE) and indexed attention's
/// softmax — see `Model.forwardLayers`; the GDN block itself runs.
pub const LayerTensor = struct {
    ref: manifest.TensorRef,
    role: manifest.Role,
    /// The typed slot the manifest names for this visit, when a block reads it
    /// by kind; `.other` for the hyper-connection, router, shared-expert and
    /// indexed-attention tensors no block is wired to yet.
    kind: exec.LoadedKind = .other,
    layer: u32,
    /// First row of `ref` this rank's view starts at.
    first_row: u64,
    /// Rows of this rank's view. A parameter vector is `rows` rows of one
    /// element (`conv1d` is `rows` taps of `kernel`), because a safetensors
    /// slice is always a row range.
    rows: u32,
    /// Columns of a matrix view; one for a parameter vector.
    cols: u32,
    /// The dtype the loader left at this tensor's slot. `.raw` views are
    /// `rows * shard.rowBytes(ref)` BF16 bytes; a converted tensor's `view` is
    /// its whole slot (codes then scales), because no BF16 view of it exists,
    /// and every reader of `view` except `probeLayer` is a parameter's - the
    /// conversion's whitelist names no parameter.
    mode: shard.ExtentMode = .raw,
    /// The bound bytes: `rows * shard.rowBytes(ref)` for a raw slot, and the
    /// slot's own (codes plus scales) for a converted one.
    view: cuda_context.DeviceBuffer,

    /// Whether `gemv_bf16` can read it as a matrix.
    fn isMatrix(self: LayerTensor) bool {
        assert(self.rows > 0);
        assert(self.cols > 0);

        return self.ref.dims.rank == 2 and self.cols > 1;
    }
};

/// Decoder views one layer binds: every role of a decoder block that the real
/// path reads — the two hyper-connection blocks (4 tensors each), the
/// attention block (9), the router, the shared expert and its gate (5). 22
/// either way, for a GatedDeltaNet layer and for an indexed-attention one.
const tensors_per_layer_max: u32 = 22;

/// Layer views the whole model binds: every layer of the plan times its 22.
/// 1,056 for the 48-layer checkpoint, where the three staged layers were 66.
///
/// The PLE layer's own six tensors are not in this list: they are bound into
/// `ple_bindings`, one per kind, because the block reads them by kind and not
/// by role.
pub const layer_tensor_max: u32 = placement.layer_count *
    tensors_per_layer_max;

/// The PLE layer's six block tensors, named by the manifest's typed slots.
///
/// A role tag cannot tell them apart — three are `ple_norm`, two are
/// `ple_projection` — so the visit is resolved against the layer's `ple`
/// payload, the same way `aroundKind` resolves the hyper-connection tensors.
const PleKind = enum {
    key_proj,
    value_proj,
    norm_key,
    norm_query,
    norm_conv,
    taps,
};

/// One line of the stage-B report: a tensor this rank bound, the bytes the
/// kernel read, and how far the kernel's product is from an f32 dot product
/// over the *same* bytes.
pub const TensorReport = extern struct {
    /// `manifest.Role` tag value, so the caller names the tensor without a
    /// second spelling of the role list.
    role: u32,
    layer: u32,
    first_row: u32,
    rows: u32,
    cols: u32,
    /// 1 when the record is a matrix: the kernel's product against the f32
    /// oracle's dot product. 0 when it is a parameter vector: the bound view's
    /// values against the mapping's, which has no contraction to get wrong.
    kind: u32,
    /// 1 when every value the record covers is finite.
    finite: u32,
    padding: u32,
    /// Relative RMS of the kernel's product against the oracle. Reported, never
    /// gated: the tolerances live with the layer gates that come later (7e).
    rel_rms: f64,
    /// Bytes the kernel read.
    bytes: u64,
};

/// What one loaded GDN block reported: the forward's own output against the
/// fp32 oracle fed the same checkpoint bytes widened.
pub const BlockReport = extern struct {
    layer: u32,
    tokens: u32,
    /// This rank's `out_proj` rows: the width of `stream_out` the block wrote.
    rows: u32,
    /// First row of the hidden stream this rank's `out_proj` slice starts at.
    first_row: u32,
    /// 1 when every value the block wrote is finite.
    finite: u32,
    padding: u32,
    /// Relative RMS of the block's output against `ref/gdn.forward` over the
    /// same weights, widened out of the same bytes. Reported, never gated
    /// (plan.md 7e).
    rel_rms: f64,
    /// Wall time of the block, information only.
    elapsed_ns: u64,
};

/// What the phases around layer 0's block reported: the hyper-connection mix,
/// the injection, and the MoE block's router and shared expert, each against an
/// fp32 oracle fed the same checkpoint bytes. Reported, never gated (plan.md
/// 7e): every number here is a relative RMS a reader can judge.
pub const PhaseReport = extern struct {
    layer: u32,
    tokens: u32,
    /// This rank's block columns: the width the injection covers.
    rows: u32,
    first_row: u32,
    hidden: u32,
    /// Bit `i` set when phase `i`'s output is entirely finite
    /// (0 attn mixed, 1 injection weights, 2 injected residual, 3 mlp mixed,
    /// 4 router logits, 5 gated shared expert).
    finite: u32,
    padding: u32,
    /// The attention block's `hyperMix`: `mixed` and the injection weights.
    mixed_rel_rms: f64,
    injection_rel_rms: f64,
    /// The residual increment the injection wrote, over this rank's columns.
    injected_rel_rms: f64,
    /// The MLP block's `hyperMix`, fed the residual the injection produced.
    mlp_mixed_rel_rms: f64,
    /// The router's logits.
    router_rel_rms: f64,
    /// The shared expert, projection by projection, all over the full 640
    /// intermediate columns this rank now holds: the `gate_proj` and
    /// `up_proj` products, the `silu(gate) * up` activation, the ungated
    /// `down_proj` product, and the sigmoid-gated output. Reported, never
    /// gated (plan.md 7e); the numbers are the localisation.
    shared_gate_rel_rms: f64,
    shared_up_rel_rms: f64,
    shared_act_rel_rms: f64,
    shared_down_rel_rms: f64,
    shared_rel_rms: f64,
    elapsed_ns: u64,
};

/// `ref/hc.forward`'s two outputs, owned until the caller is done with them.
const HcOracle = struct {
    mixed: []f32,
    injection: []f32,

    fn deinit(self: HcOracle) void {
        assert(self.mixed.len > 0);
        std.heap.page_allocator.free(self.injection);
        std.heap.page_allocator.free(self.mixed);
    }
};

/// `ref/moe.forward_route`'s router logits, owned until the caller is done.
const RouterOracle = struct {
    logits: []f32,

    fn deinit(self: RouterOracle) void {
        assert(self.logits.len > 0);
        std.heap.page_allocator.free(self.logits);
    }
};

/// The shared expert's fp32 oracle, per token: `ref/moe.forward_shared`, the
/// same function `ref/layer.forward` calls inside `ref/model.zig`'s decoder
/// layer. Every buffer is laid out exactly like its device counterpart, so no
/// index arithmetic is repeated in the comparison.
const SharedOracle = struct {
    /// `[tokens][2 * shared]`, gate first then up, the `moe_silu_mul` layout.
    gate_up: []f32,
    /// `[tokens][shared]`: `silu(gate) * up`.
    act: []f32,
    /// `[tokens][hidden]`: the down product before the sigmoid gate.
    down: []f32,
    /// `[tokens][hidden]`: `sigmoid(dot(x, gate_logit)) * down`.
    gated: []f32,
    flat: []f32,

    fn deinit(self: SharedOracle) void {
        assert(self.flat.len > 0);
        std.heap.page_allocator.free(self.flat);
    }
};

/// The four shared-expert tensors widened into one f32 arena: one allocation
/// for the oracle pass, freed when it returns (a bulk path takes an arena, G3).
const SharedWeights = struct {
    gate: []const f32,
    up: []const f32,
    down: []const f32,
    logit: []const f32,
    flat: []f32,

    fn deinit(self: SharedWeights) void {
        assert(self.flat.len > 0);
        std.heap.page_allocator.free(self.flat);
    }
};

/// One `ref_moe.Weights` whose shared half is `widened` and whose routed half
/// is empty: `forward_shared` reads none of the expert slots.
fn sharedReference(widened: SharedWeights) ref_moe.Weights {
    assert(widened.flat.len > 0);

    var weights = ref_moe.Weights{
        .router = &.{},
        .gate_proj = undefined,
        .up_proj = undefined,
        .down_proj = undefined,
        .shared_gate = widened.gate,
        .shared_up = widened.up,
        .shared_down = widened.down,
        .shared_gate_logit = widened.logit,
    };
    for (&weights.gate_proj) |*slot| {
        slot.* = &.{};
    }
    for (&weights.up_proj) |*slot| {
        slot.* = &.{};
    }
    for (&weights.down_proj) |*slot| {
        slot.* = &.{};
    }
    return weights;
}

/// The five shared-expert numbers one phase pass reports.
const SharedErrors = struct {
    gate: f64 = 0,
    up: f64 = 0,
    act: f64 = 0,
    down: f64 = 0,
    gated: f64 = 0,
    finite: bool = false,
    flat: []f32 = &.{},

    fn deinit(self: *SharedErrors) void {
        if (self.flat.len > 0) {
            std.heap.page_allocator.free(self.flat);
        } else {
            assert(self.flat.len == 0);
        }
        self.flat = &.{};
    }
};

/// A running relative-RMS accumulator for a projection whose rows are strided
/// (the gate/up pair interleaves token by token).
const RmsAccum = struct {
    squared_error: f64 = 0,
    reference: f64 = 0,

    fn add(self: *RmsAccum, measured: []const f32, oracle: []const f32) void {
        assert(measured.len == oracle.len);
        assert(measured.len > 0);

        for (measured, oracle) |actual, expected| {
            const delta = @as(f64, actual) - @as(f64, expected);
            self.squared_error += delta * delta;
            self.reference += @as(f64, expected) * @as(f64, expected);
        }
    }

    fn value(self: RmsAccum) f64 {
        assert(self.squared_error >= 0);

        if (self.reference == 0) {
            return if (self.squared_error == 0) 0 else std.math.inf(f64);
        } else {
            assert(self.reference > 0);
        }
        return @sqrt(self.squared_error / self.reference);
    }
};

/// Host buffers one `runPhases` pass measures into: the device's outputs, the
/// oracles' outputs, and the two residuals the injection is measured between.
/// One allocation for the lot, freed when the pass returns.
const PhaseScratch = struct {
    hyper_before: []f32,
    hyper_after: []f32,
    mixed: []f32,
    injection: []f32,
    block: []f32,
    increment: []f32,
    increment_oracle: []f32,
    logits: []f32,
    router_oracle: []f32,
    flat: []f32,
    stats: exec.Model.BlockStats = .{},

    fn init(
        allocator: std.mem.Allocator,
        tokens: u32,
        hidden: usize,
        rows: usize,
        streams: usize,
        experts: usize,
    ) !PhaseScratch {
        assert(tokens > 0);
        assert(rows > 0);

        const hyper = @as(usize, tokens) * hidden * streams;
        const count = 2 * hyper + @as(usize, tokens) * hidden +
            @as(usize, tokens) * rows +
            2 * @as(usize, tokens) * rows * streams +
            2 * @as(usize, tokens) * experts +
            @as(usize, tokens) * streams + 8;
        const flat = try allocator.alloc(f32, count);
        var at: usize = 0;
        var parts = PhaseScratch{
            .hyper_before = flat[at..][0..hyper],
            .hyper_after = &.{},
            .mixed = &.{},
            .injection = &.{},
            .block = &.{},
            .increment = &.{},
            .increment_oracle = &.{},
            .logits = &.{},
            .router_oracle = &.{},
            .flat = flat,
        };
        at += hyper;
        parts.hyper_after = flat[at..][0..hyper];
        at += hyper;
        parts.mixed = flat[at..][0 .. @as(usize, tokens) * hidden];
        at += @as(usize, tokens) * hidden;
        parts.block = flat[at..][0 .. @as(usize, tokens) * rows];
        at += @as(usize, tokens) * rows;
        parts.increment = flat[at..][0 .. @as(usize, tokens) * rows * streams];
        at += @as(usize, tokens) * rows * streams;
        parts.increment_oracle =
            flat[at..][0 .. @as(usize, tokens) * rows * streams];
        at += @as(usize, tokens) * rows * streams;
        parts.logits = flat[at..][0 .. @as(usize, tokens) * experts];
        at += @as(usize, tokens) * experts;
        parts.router_oracle = flat[at..][0 .. @as(usize, tokens) * experts];
        at += @as(usize, tokens) * experts;
        parts.injection = flat[at..][0 .. @as(usize, tokens) * streams];
        at += @as(usize, tokens) * streams;
        assert(at + 8 == flat.len);
        assert(parts.injection.len > 0);
        return parts;
    }

    fn deinit(self: *PhaseScratch, allocator: std.mem.Allocator) void {
        assert(self.flat.len > 0);
        allocator.free(self.flat);
        self.flat = &.{};
    }
};

/// What one composed decoder layer did, in the terms I-017c stage M reports.
///
/// Every number is a relative RMS against `ref/` fed the same widened
/// checkpoint bytes; none is gated (plan.md §7e). `layer_rel_rms` is this
/// rank's columns of the layer's residual, `peer_rel_rms` is the rest — the
/// columns whose block output another rank owns and the loaded path has no
/// peer gather for, so it is a structural term and is reported apart rather
/// than folded into the layer's number.
pub const LayerTotalReport = extern struct {
    layer: u32,
    tokens: u32,
    /// `out_proj` rows this rank holds.
    rows: u32,
    first_row: u32,
    hidden: u32,
    /// Bit i set: intermediate i was finite (mixed, injection, block, the
    /// increment,    /// mlp mixed, router, shared, moe, layer).
    finite: u32,
    mixed_rel_rms: f64,
    injection_rel_rms: f64,
    block_rel_rms: f64,
    injected_rel_rms: f64,
    mlp_mixed_rel_rms: f64,
    router_rel_rms: f64,
    shared_rel_rms: f64,
    routed_rel_rms: f64,
    moe_rel_rms: f64,
    layer_rel_rms: f64,
    peer_rel_rms: f64,
    /// The routed half, token by token, against the reference's own routed
    /// sum for the same token. The whole-block `routed_rel_rms` cannot localise
    /// a product that read the wrong expert's bytes for one route in ten; this
    /// can, and it is what a tier reused across forwards has to answer for.
    /// `tokens <= routed_tokens_max`.
    routed_token_rel_rms: [routed_tokens_max]f64,
    elapsed_ns: u64,
};

/// Tokens `LayerTotalReport.routed_token_rel_rms` holds one number per. One
/// forward of a five-id prompt is the measurement; a longer prompt is refused
/// rather than truncated.
pub const routed_tokens_max: usize = 8;

/// What one run of the final mixer did: the model's last hyper-connection
/// block, with no injection weights (`use_combine = false`), measured against
/// `ref/hc.zig` fed the same widened bytes and the same hyper input the device
/// read.
///
/// Reported, never gated (plan.md 7e). The block is a norm, a low-rank mix and
/// a sigmoid-weighted sum, all f32 over bf16 weights, so the number to expect
/// is the layer hyperMix's ~1e-6 and not bf16's 2^-9: nothing stores bf16.
pub const MixerReport = extern struct {
    tokens: u32,
    /// `hc_count * hidden`, the norm's width.
    hyper: u32,
    streams: u32,
    lowrank: u32,
    /// Bit 0 the hyper input the mixer read, bit 1 the mixed stream it wrote.
    finite: u32,
    /// Padding so the f64 is aligned in the ABI struct.
    padding: u32,
    mixed_rel_rms: f64,
    elapsed_ns: u64,
};

/// What one run of the real PLE block did, phase by phase.
///
/// Every number is a relative RMS against `ref/ple.zig` fed the same widened
/// bytes — the device's *own* f32 embeddings, so the projections are measured
/// against the reference arithmetic and not against a second gather. The
/// gather itself is measured against the dtype: the rows are E4M3 in the file,
/// so decoding them is a lookup with no arithmetic to disagree about, and the
/// comparison is the checkpoint's bytes through `weights/quant.zig`.
///
/// The ids are integers, so their comparison is a count of disagreements, not
/// an RMS: `ids_mismatched` must be zero and a non-zero count names the
/// head/position pair that the derivation and the host's O(1) stream split on.
pub const PleReport = extern struct {
    layer: u32,
    tokens: u32,
    heads: u32,
    embed_dim: u32,
    hyper: u32,
    conv_state_len: u32,
    /// Bit i set when phase i's device output is finite: 0 the ids are in
    /// range, 1 the gathered rows, 2 the key, 3 the value, 4 the gated value,
    /// 5 the normed conv input, 6 the conv output, 7 the block output, 8 the
    /// conv ring buffer.
    finite: u32,
    /// Head/position pairs where the host's id stream and the reference's
    /// derivation disagreed. Zero is the claim.
    ids_mismatched: u32,
    /// Padding so the f64s are aligned in the ABI struct.
    padding: u32,
    gather_rel_rms: f64,
    key_rel_rms: f64,
    value_rel_rms: f64,
    gate_rel_rms: f64,
    gated_value_rel_rms: f64,
    norm_conv_rel_rms: f64,
    conv_rel_rms: f64,
    conv_state_rel_rms: f64,
    block_rel_rms: f64,
    elapsed_ns: u64,
};

/// The real checkpoint's indexed-attention block, each phase against
/// `ref/attention.zig` over the same widened bytes. Reported, never gated
/// (plan.md 7e); `rows_selected_mismatch` is an integer comparison, so zero is
/// the claim. The bf16 phases carry bf16's 2^-9 = 1.95e-3 and are named as
/// such: `query`, `key`, `value`, `attend` and `index_query` are the buffers the
/// kernels store in bf16, `index_qk` and `block` are the f32 ones.
pub const AttentionReport = extern struct {
    layer: u32,
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    index_dim: u32,
    selected_slots: u32,
    /// Rows whose selected KV token list is the reference's, position for
    /// position.
    rows_selected_match: u32,
    /// Rows where the two disagree. Zero is the claim.
    rows_selected_mismatch: u32,
    /// Bit i set when phase i's device output is finite: 0 the indexer's
    /// projection, 1 its queries, 2 the roped queries, 3 the KV keys, 4 the KV
    /// values, 5 the attended values, 6 the block output.
    finite: u32,
    padding: u32,
    padding2: u32,
    index_qk_rel_rms: f64,
    index_query_rel_rms: f64,
    query_rel_rms: f64,
    key_rel_rms: f64,
    value_rel_rms: f64,
    attend_rel_rms: f64,
    block_rel_rms: f64,
    elapsed_ns: u64,
};

/// Host buffers one indexed-attention measurement needs: the device's phases in
/// f32 (every bf16 buffer widened from the bytes the kernel wrote) and the
/// reference's own rope tables. One flat arena for the values and one for the
/// selection.
const AttentionHost = struct {
    flat: []f32,
    index_hidden: []f32,
    stream_in: []f32,
    index_projected: []f32,
    index_query: []f32,
    query: []f32,
    key: []f32,
    value: []f32,
    attend: []f32,
    block: []f32,
    selected: []i32,
    oracle: struct {
        positions: []u32,
        cos: []f32,
        sin: []f32,
    },

    fn init(
        allocator: std.mem.Allocator,
        tokens: u32,
        config: *const ref_fixtures.RefConfig,
    ) !AttentionHost {
        assert(tokens > 0);
        assert(config.hidden_size > 0);

        const t: usize = tokens;
        const hidden: usize = config.hidden_size;
        const head_dim: usize = config.head_dim;
        const heads: usize = @as(usize, config.num_attention_heads) * head_dim;
        const kv: usize = @as(usize, config.num_key_value_heads) * head_dim;
        const index_heads: usize = @as(usize, config.indexer_n_heads) +
            config.indexer_kv_heads;
        const index_dim: usize = config.indexer_head_dim;
        const rotary: usize = config.rotary_dim();
        const slots: usize = config.indexer_selected_slots();
        const values = 3 * t * hidden +
            t * index_heads * index_dim +
            t * config.indexer_n_heads * index_dim +
            t * heads * 2 + t * kv * 2 + t * rotary * 2;
        const flat = try allocator.alloc(f32, values);
        errdefer allocator.free(flat);
        const positions = try allocator.alloc(u32, t);
        errdefer allocator.free(positions);
        const selected = try allocator.alloc(i32, t * slots);
        errdefer allocator.free(selected);
        var at: usize = 0;
        const index_hidden = flat[at..][0 .. t * hidden];
        at += index_hidden.len;
        const stream_in = flat[at..][0 .. t * hidden];
        at += stream_in.len;
        const index_projected = flat[at..][0 .. t * index_heads * index_dim];
        at += index_projected.len;
        const index_query = flat[at..][0 .. t * config.indexer_n_heads * index_dim];
        at += index_query.len;
        const query = flat[at..][0 .. t * heads];
        at += query.len;
        const attend = flat[at..][0 .. t * heads];
        at += attend.len;
        const block = flat[at..][0 .. t * hidden];
        at += block.len;
        const key = flat[at..][0 .. t * kv];
        at += key.len;
        const value = flat[at..][0 .. t * kv];
        at += value.len;
        const cos = flat[at..][0 .. t * rotary];
        at += cos.len;
        const sin = flat[at..][0 .. t * rotary];
        at += sin.len;
        if (at != values) {
            return BindError.WrongShape;
        } else {
            assert(at == values);
        }
        for (positions, 0..) |*slot, index| {
            slot.* = @intCast(index);
        }
        @memset(selected, -1);
        return .{
            .flat = flat,
            .index_hidden = index_hidden,
            .stream_in = stream_in,
            .index_projected = index_projected,
            .index_query = index_query,
            .query = query,
            .key = key,
            .value = value,
            .attend = attend,
            .block = block,
            .selected = selected,
            .oracle = .{ .positions = positions, .cos = cos, .sin = sin },
        };
    }

    fn deinit(self: *AttentionHost, allocator: std.mem.Allocator) void {
        assert(self.flat.len > 0);
        assert(self.selected.len > 0);

        allocator.free(self.selected);
        allocator.free(self.oracle.positions);
        allocator.free(self.flat);
    }

    /// Downloads the phases the block left on the device: the indexer's input,
    /// projection and queries, the roped queries, the two KV rows this prefill
    /// appended, the attended values and the block's output. Every bf16 buffer
    /// is widened from the bytes the kernel wrote, never recomputed here.
    fn download(
        self: *AttentionHost,
        model: *Model,
        layer: u32,
    ) !void {
        assert(self.query.len > 0);
        assert(layer < 64);

        const state = &model.exec_model.state;
        if (!state.hasLayer(layer)) {
            return BindError.MissingTensor;
        } else {
            assert(state.hasLayer(layer));
        }
        if (model.exec_model.attention.kv_fp16) {
            return BindError.KvFp16CaptureUnsupported;
        }
        const cache = if (state.layers[layer].attention) |entry|
            entry
        else
            return BindError.MissingTensor;
        try model.download(&state.stream_in.raw, self.stream_in);
        try model.download(&state.index_projected, self.index_projected);
        try model.download(&state.index_selected, self.selected);
        try model.download(&state.stream_out, self.block);
        try model.downloadWidened(&state.stream_bf16.raw, self.index_hidden);
        try model.downloadWidened(&state.attn_query_bf16, self.query);
        try model.downloadWidened(&state.attn_out, self.attend);
        // The device's indexer query buffer is `[rows][index_heads][index_dim]`
        // with `index_heads = config.indexer_n_heads`: the kv head's rotated key
        // is appended to the index-key cache, not parked here, so this is the
        // same compact layout the reference's `scratch.index_query` uses.
        try model.downloadWidened(&state.index_query, self.index_query);
        try model.downloadWidened(&cache.key, self.key);
        try model.downloadWidened(&cache.value, self.value);
        assert(self.key.len > 0);
    }
};

/// The device's own PLE phases, downloaded for the comparison: one arena, so/// The device's own PLE phases, downloaded for the comparison: one arena, so
/// a bulk path allocates twice (this and the oracle's weights), not ten times.
const PleArena = struct {
    flat: []f32,
    embeddings: []f32,
    key: []f32,
    value: []f32,
    gate: []f32,
    gated_value: []f32,
    gated_value_normed: []f32,
    conv_out: []f32,
    conv_state: []f32,
    hyper_before: []f32,
    hyper_after: []f32,

    fn init(
        allocator: std.mem.Allocator,
        tokens: u32,
        shapes: ple.Shapes,
    ) !PleArena {
        assert(tokens > 0);
        try shapes.validate();
        const t: usize = tokens;
        const embed_dim: usize = shapes.ple_embed_dim;
        const hidden: usize = shapes.hidden_size;
        const hyper: usize = shapes.hyperSize();
        const streams: usize = shapes.hc_count;
        const state_len: usize = shapes.stateLen();
        const count = t * embed_dim + 6 * t * hyper + t * hidden +
            t * streams + hyper * state_len;
        const flat = try allocator.alloc(f32, count);
        var arena = PleArena{
            .flat = flat,
            .embeddings = flat[0 .. t * embed_dim],
            .key = &.{},
            .value = &.{},
            .gate = &.{},
            .gated_value = &.{},
            .gated_value_normed = &.{},
            .conv_out = &.{},
            .conv_state = &.{},
            .hyper_before = &.{},
            .hyper_after = &.{},
        };
        var at: usize = t * embed_dim;
        inline for (.{ "key", "gated_value", "gated_value_normed", "conv_out", "hyper_before", "hyper_after" }) |name| {
            @field(arena, name) = flat[at..][0 .. t * hyper];
            at += t * hyper;
        }
        arena.value = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.gate = flat[at..][0 .. t * streams];
        at += t * streams;
        arena.conv_state = flat[at..][0 .. hyper * state_len];
        at += hyper * state_len;
        assert(at == flat.len);
        assert(arena.hyper_after.len == t * hyper);
        return arena;
    }

    fn deinit(self: *PleArena, allocator: std.mem.Allocator) void {
        assert(self.flat.len > 0);
        allocator.free(self.flat);
        self.flat = &.{};
    }
};

/// The device side of the PLE phase capture: one buffer per phase the
/// measurement compares, because the block's own scratch is lifetime-packed and
/// a phase's bytes are gone by the end of the run.
///
/// The names are `ple.Capture`'s, and the sizes are the arena's host slices, so
/// a captured phase is exactly what the run wrote.
const PleCapture = struct {
    embeddings: cuda_context.DeviceBuffer,
    key: cuda_context.DeviceBuffer,
    key_normed: cuda_context.DeviceBuffer,
    query_normed: cuda_context.DeviceBuffer,
    value: cuda_context.DeviceBuffer,
    gates: cuda_context.DeviceBuffer,
    gated_value: cuda_context.DeviceBuffer,
    gated_value_normed: cuda_context.DeviceBuffer,
    out: cuda_context.DeviceBuffer,

    /// Allocates one buffer per name, sized from the arena's own slices.
    ///
    /// The two normed streams are captured but not compared here — the golden
    /// comparison in `kernels/ple.zig` is what reads them — so they take
    /// `key`'s size, which is the same width (`hyper` per token).
    fn init(arena: *const PleArena) !PleCapture {
        assert(arena.embeddings.len > 0);
        assert(arena.conv_out.len > 0);

        var capture = PleCapture{
            .embeddings = try allocateCapture(arena.embeddings),
            .key = undefined,
            .key_normed = undefined,
            .query_normed = undefined,
            .value = undefined,
            .gates = undefined,
            .gated_value = undefined,
            .gated_value_normed = undefined,
            .out = undefined,
        };
        errdefer capture.embeddings.free();
        capture.key = try allocateCapture(arena.key);
        errdefer capture.key.free();
        capture.key_normed = try allocateCapture(arena.key);
        errdefer capture.key_normed.free();
        capture.query_normed = try allocateCapture(arena.key);
        errdefer capture.query_normed.free();
        capture.value = try allocateCapture(arena.value);
        errdefer capture.value.free();
        capture.gates = try allocateCapture(arena.gate);
        errdefer capture.gates.free();
        capture.gated_value = try allocateCapture(arena.gated_value);
        errdefer capture.gated_value.free();
        capture.gated_value_normed = try allocateCapture(arena.gated_value_normed);
        errdefer capture.gated_value_normed.free();
        capture.out = try allocateCapture(arena.conv_out);
        assert(capture.out.bytes > 0);
        return capture;
    }

    fn deinit(self: *PleCapture) void {
        inline for (std.meta.fields(PleCapture)) |field| {
            @field(self, field.name).free();
        }
    }

    /// The block's own view of the same buffer set, which `runCaptured` fills.
    fn blockView(self: *const PleCapture) ple.Capture {
        return .{
            .embeddings = self.embeddings,
            .key = self.key,
            .key_normed = self.key_normed,
            .query_normed = self.query_normed,
            .value = self.value,
            .gates = self.gates,
            .gated_value = self.gated_value,
            .gated_value_normed = self.gated_value_normed,
            .out = self.out,
        };
    }
};

/// One f32 slice's bytes, as a fresh device buffer.
///
/// **Rounded up to the driver's allocation granularity**, because
/// `DeviceBuffer.allocate` refuses a size that is not a page multiple and a
/// capture is as wide as the *phase*, not as wide as the allocation it came
/// from: the gate weights are `tokens * hc_count` f32, which is 80 B at five
/// tokens.
fn allocateCapture(values: []const f32) !cuda_context.DeviceBuffer {
    assert(values.len > 0);

    const granularity: u64 = 4096;
    const bytes = values.len * @sizeOf(f32);
    const buffer = try cuda_context.DeviceBuffer.allocate(
        std.mem.alignForward(u64, bytes, granularity),
    );
    assert(buffer.bytes >= bytes);
    assert(buffer.pointer != 0);
    return buffer;
}

/// The reference's side of the PLE comparison: `ref/ple.zig`'s weights widened
/// out of the checkpoint's own bytes, plus its `State` and `Scratch`.
///
/// The widened projections are 131 MB at the real geometry (10,240 x 2,560 and
/// 2,560 x 2,560 f32) and exist only for a measurement; the forward never holds
/// an f32 copy of them. `shards` stays empty: the table is 47.7 GiB of E4M3 and
/// cannot be widened, so the phases below are fed the device's own decoded rows
/// and the gather is compared against the dtype instead.
const PleOracle = struct {
    weights: ref_ple.Weights,
    state: ref_ple.State,
    scratch: ref_ple.Scratch,
    /// `[key_proj | value_proj | norms | taps]` f32, one allocation.
    values: []f32,
    /// `[offsets | sizes | multipliers]` i64, one allocation.
    index: []i64,
    /// The config the reference was opened with: the model's own, with the
    /// position limit narrowed to this measurement's token count.
    ref_config: ref_fixtures.RefConfig,

    fn init(
        allocator: std.mem.Allocator,
        config: *const ref_fixtures.RefConfig,
        plan: *const load_api.Session,
        payload: *const manifest.Ple,
    ) !PleOracle {
        assert(config.ple_embed_dim > 0);
        assert(!payload.key_proj.isEmpty());

        const hyper: usize = config.hyper_size();
        const hidden: usize = config.hidden_size;
        const embed_dim: usize = config.ple_embed_dim;
        const heads: usize = config.ngram_heads();
        const taps_count = hyper * config.ple_conv_kernel_size;
        const values_count = hyper * embed_dim + hidden * embed_dim +
            3 * hyper + taps_count;
        const values = try allocator.alloc(f32, values_count);
        errdefer allocator.free(values);
        const index = try allocator.alloc(i64, 2 * heads + config.ngram_size);
        errdefer allocator.free(index);
        var oracle = PleOracle{
            .weights = std.mem.zeroes(ref_ple.Weights),
            .state = undefined,
            .scratch = undefined,
            .values = values,
            .index = index,
            .ref_config = config.*,
        };
        // The three index tensors are the checkpoint's own numbers (the bind
        // proved them equal to the derivation).
        const offsets = try manifest.readI64(
            allocator,
            plan.loaded.tensorBytes(payload.heads_offsets),
        );
        defer allocator.free(offsets);
        const sizes = try manifest.readI64(
            allocator,
            plan.loaded.tensorBytes(payload.heads_vocab_sizes),
        );
        defer allocator.free(sizes);
        const multipliers = try manifest.readI64(
            allocator,
            plan.loaded.tensorBytes(payload.layer_multipliers),
        );
        defer allocator.free(multipliers);
        if (offsets.len != heads or sizes.len != heads or
            multipliers.len != config.ngram_size)
        {
            std.debug.print("PLE index: {d} {d} {d} vs heads {d}\n", .{ offsets.len, sizes.len, multipliers.len, heads });
            return BindError.WrongShape;
        } else {
            assert(offsets.len == sizes.len);
        }
        @memcpy(index[0..heads], offsets);
        @memcpy(index[heads..][0..heads], sizes);
        @memcpy(index[2 * heads ..][0..config.ngram_size], multipliers);
        var at: usize = 0;
        const key_proj = values[at..][0 .. hyper * embed_dim];
        at += hyper * embed_dim;
        const value_proj = values[at..][0 .. hidden * embed_dim];
        at += hidden * embed_dim;
        const norm_key = values[at..][0..hyper];
        at += hyper;
        const norm_query = values[at..][0..hyper];
        at += hyper;
        const norm_conv = values[at..][0..hyper];
        at += hyper;
        const taps = values[at..][0..taps_count];
        at += taps_count;
        assert(at == values_count);
        try widenInto(key_proj, plan, payload.key_proj);
        try widenInto(value_proj, plan, payload.value_proj);
        try widenInto(norm_key, plan, payload.norm_key);
        try widenInto(norm_query, plan, payload.norm_query);
        try widenInto(norm_conv, plan, payload.norm_conv);
        try widenInto(taps, plan, payload.conv1d);
        oracle.state = try ref_ple.State.init(allocator, config);
        errdefer oracle.state.deinit(allocator);
        oracle.scratch = try ref_ple.Scratch.init(allocator, config);
        errdefer oracle.scratch.deinit(allocator);
        var shards: [ple.shards_max][]const f32 = undefined;
        for (&shards) |*slot| slot.* = &[_]f32{};
        oracle.weights = .{
            .shards = shards,
            .shard_count = 0,
            .head_dim = config.ngram_head_dim(),
            .multipliers = index[2 * heads ..][0..config.ngram_size],
            .head_vocab_sizes = index[heads..][0..heads],
            .head_offsets = index[0..heads],
            .key_proj = key_proj,
            .value_proj = value_proj,
            .norm_key = norm_key,
            .norm_query = norm_query,
            .norm_conv = norm_conv,
            .conv = taps,
        };
        assert(oracle.weights.head_offsets.len == heads);
        return oracle;
    }

    fn deinit(self: *PleOracle, allocator: std.mem.Allocator) void {
        assert(self.values.len > 0);
        self.scratch.deinit(allocator);
        self.state.deinit(allocator);
        allocator.free(self.index);
        allocator.free(self.values);
        self.values = &.{};
        self.index = &.{};
    }
};

/// One bit per PLE phase, set when that phase's device buffer is finite: the
/// embedding rows, the key, the value, the gated value, the normed conv input,
/// the conv output, the residual after the block, the conv ring, and the
/// residual before it.
fn pleFinite(arena: *const PleArena) u32 {
    assert(arena.flat.len > 0);
    assert(arena.conv_state.len > 0);

    return @as(u32, @intFromBool(allFinite(arena.embeddings))) |
        (@as(u32, @intFromBool(allFinite(arena.key))) << 1) |
        (@as(u32, @intFromBool(allFinite(arena.value))) << 2) |
        (@as(u32, @intFromBool(allFinite(arena.gated_value))) << 3) |
        (@as(u32, @intFromBool(allFinite(arena.gated_value_normed))) << 4) |
        (@as(u32, @intFromBool(allFinite(arena.conv_out))) << 5) |
        (@as(u32, @intFromBool(allFinite(arena.hyper_after))) << 6) |
        (@as(u32, @intFromBool(allFinite(arena.conv_state))) << 7) |
        (@as(u32, @intFromBool(allFinite(arena.hyper_before))) << 8);
}

/// The block's output against the reference's: the increment the block added
/// to the residual, measured at `gated_value + conv_out`, which is what
/// `ref_ple.forward` adds in its last two loops. The reference keeps `conv_out`
/// channel-major, so each term is indexed by `(channel, token)`.
fn pleBlockRms(
    shapes: ple.Shapes,
    arena: *const PleArena,
    oracle: *const PleOracle,
) f64 {
    assert(shapes.hyperSize() > 0);
    assert(oracle.scratch.conv_out.len > 0);

    const hyper: usize = shapes.hyperSize();
    const t: usize = arena.hyper_before.len / hyper;
    assert(t > 0);
    assert(arena.hyper_after.len == arena.hyper_before.len);
    var squared_error: f64 = 0;
    var reference: f64 = 0;
    for (0..hyper) |channel| {
        for (0..t) |token| {
            const at = token * hyper + channel;
            const expected = @as(f64, oracle.scratch.gated_value[at]) +
                @as(f64, oracle.scratch.conv_out[channel * t + token]);
            const measured = @as(f64, arena.hyper_after[at]) -
                @as(f64, arena.hyper_before[at]);
            squared_error += (measured - expected) * (measured - expected);
            reference += expected * expected;
        }
    }
    if (reference == 0) {
        return if (squared_error == 0) 0 else std.math.inf(f64);
    } else {
        assert(reference > 0);
    }
    return @sqrt(squared_error / reference);
}

/// Widens one bf16 tensor of the checkpoint into `out` (f32), refusing a
/// length that is not its own: the mapping's bytes decide, never a constant.
fn widenInto(
    out: []f32,
    plan: *const load_api.Session,
    ref: manifest.TensorRef,
) !void {
    assert(out.len > 0);
    assert(!ref.isEmpty());

    const bytes = plan.loaded.tensorBytes(ref);
    if (out.len * bf16_bytes != bytes.len) {
        std.debug.print("PLE widen: {d} f32 vs {d} B\n", .{ out.len, bytes.len });
        return BindError.WrongShape;
    }
    exec.toF32(out, bytes);
    assert(out.len * bf16_bytes == bytes.len);
}

/// Host buffers one layer-total measurement needs, in one arena.
const LayerArena = struct {
    flat: []f32,
    /// The embedding residual every stream starts from.
    hyper_before: []f32,
    /// The forward's probe: the block's `stream_out`, the attention block's
    /// injection weights, the residual after its injection, and the MoE block's
    /// input.
    block_device: []f32,
    attn_injection: []f32,
    hyper_after_attn: []f32,
    moe_input: []f32,
    /// Where the forward left each buffer it is read from.
    hyper_final: []f32,
    mixed_device: []f32,
    logits_device: []f32,
    shared_device: []f32,
    moe_out_device: []f32,
    /// Compacted device intermediates and their oracle.
    block_compact: []f32,
    block_oracle: []f32,
    increment_device: []f32,
    increment_oracle: []f32,
    routed_device: []f32,
    moe_oracle: []f32,
    /// The reference's own pre-pass: its residual after the attention half and
    /// its MoE input, used only to learn which experts its route selects.
    oracle_hyper_after_attn: []f32,
    oracle_moe_input: []f32,
    oracle_mixed: []f32,
    oracle_injection: []f32,
    oracle_block: []f32,

    fn init(
        allocator: std.mem.Allocator,
        tokens: u32,
        hidden: usize,
        hyper: usize,
        streams: usize,
        rows: usize,
        experts: usize,
    ) !LayerArena {
        assert(tokens > 0);
        assert(hidden > 0);
        const t: usize = tokens;
        const count = 4 * t * hyper + 10 * t * hidden + 2 * t * rows +
            2 * t * streams + 2 * t * rows * streams + t * experts + 8;
        const flat = try allocator.alloc(f32, count);
        var at: usize = 0;
        var arena = LayerArena{
            .flat = flat,
            .hyper_before = &.{},
            .block_device = &.{},
            .attn_injection = &.{},
            .hyper_after_attn = &.{},
            .moe_input = &.{},
            .hyper_final = &.{},
            .mixed_device = &.{},
            .logits_device = &.{},
            .shared_device = &.{},
            .moe_out_device = &.{},
            .block_compact = &.{},
            .block_oracle = &.{},
            .increment_device = &.{},
            .increment_oracle = &.{},
            .routed_device = &.{},
            .moe_oracle = &.{},
            .oracle_hyper_after_attn = &.{},
            .oracle_moe_input = &.{},
            .oracle_mixed = &.{},
            .oracle_injection = &.{},
            .oracle_block = &.{},
        };
        arena.hyper_before = flat[at..][0 .. t * hyper];
        at += t * hyper;
        arena.oracle_hyper_after_attn = flat[at..][0 .. t * hyper];
        at += t * hyper;
        arena.oracle_mixed = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.block_device = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.attn_injection = flat[at..][0 .. t * streams];
        at += t * streams;
        arena.hyper_after_attn = flat[at..][0 .. t * hyper];
        at += t * hyper;
        arena.hyper_final = flat[at..][0 .. t * hyper];
        at += t * hyper;
        arena.moe_input = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.oracle_moe_input = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.mixed_device = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.logits_device = flat[at..][0 .. t * experts];
        at += t * experts;
        arena.shared_device = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.moe_out_device = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.block_compact = flat[at..][0 .. t * rows];
        at += t * rows;
        arena.block_oracle = flat[at..][0 .. t * rows];
        at += t * rows;
        arena.oracle_block = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.oracle_injection = flat[at..][0 .. t * streams];
        at += t * streams;
        arena.increment_device = flat[at..][0 .. t * rows * streams];
        at += t * rows * streams;
        arena.increment_oracle = flat[at..][0 .. t * rows * streams];
        at += t * rows * streams;
        arena.routed_device = flat[at..][0 .. t * hidden];
        at += t * hidden;
        arena.moe_oracle = flat[at..][0 .. t * hidden];
        at += t * hidden;
        assert(at + 8 == flat.len);
        assert(arena.block_device.len == t * hidden);
        return arena;
    }

    fn deinit(self: *LayerArena, allocator: std.mem.Allocator) void {
        assert(self.flat.len > 0);
        allocator.free(self.flat);
        self.flat = &.{};
    }
};

/// The layer's weights widened out of the checkpoint's own bytes, in the
/// reference shape `ref/layer.forward` reads.
const WidenedLayer = struct {
    flat: []f32,
    weights: ref_layer.Weights,

    fn deinit(self: *WidenedLayer) void {
        assert(self.flat.len > 0);
        std.heap.page_allocator.free(self.flat);
        self.flat = &.{};
    }
};

/// The per-expert f32 arrays `ref_moe.forward` and `ref/layer.forward` read,
/// one/// slot per distinct selected expert.
const ExpertArena = struct {
    flat: []f32,
    count: usize,
    values: usize,

    fn init(
        allocator: std.mem.Allocator,
        capacity: usize,
        values: usize,
    ) !ExpertArena {
        assert(capacity > 0);
        assert(values > 0);
        const flat = try allocator.alloc(f32, capacity * values);
        return .{ .flat = flat, .count = 0, .values = values };
    }

    fn deinit(self: *ExpertArena, allocator: std.mem.Allocator) void {
        assert(self.flat.len > 0);
        allocator.free(self.flat);
        self.flat = &.{};
    }

    fn gateUp(self: *const ExpertArena, slot: usize) []f32 {
        assert(slot < self.count);
        const half = self.values - self.values / 3;
        return self.flat[slot * self.values ..][0..half];
    }

    fn down(self: *const ExpertArena, slot: usize) []f32 {
        assert(slot < self.count);
        const half = self.values - self.values / 3;
        return self.flat[slot * self.values + half ..][0 .. self.values / 3];
    }
};

/// What one head-only pass did, for the caller to report and to hold to the
/// "finite, deterministic, sane magnitude" acceptance without gating on it.
pub const Stats = extern struct {
    rank: u32,
    device_index: u32,
    /// Token ids the pass covered.
    tokens: u32,
    /// Logit rows this rank computed: the vocabulary divided by the ranks
    /// under TP, the whole vocabulary in replica mode.
    rows: u32,
    /// The whole vocabulary, so a reader can see what the slice is a slice of.
    vocab: u32,
    hidden: u32,
    /// First vocabulary row of this rank's `lm_head` slice.
    first_row: u32,
    padding: u32,
    /// Bytes gathered out of the embedding mapping.
    embed_bytes: u64,
    /// Bytes of `lm_head` the kernels read.
    head_bytes: u64,
    /// Stored bytes per head row - the packed layout the checkpoint ships, not
    /// `hidden * 2`. Callers check coverage with this rather than deriving it
    /// from `hidden`, which is the assumption `real_logits` had to drop.
    head_row_bytes: u64,
    elapsed_ns: u64,
};

/// The PLE layer's bound tensors: the two bf16 projections read where they lie,
/// and the four parameter vectors widened to f32 once at bind, because
/// `ple_gate`/`ple_norm_conv`/`ple_conv_apply` read f32.
///
/// Every field is optional so the walk may visit the six tensors in its own
/// order and a half-bound set is still safe to free.
const PleBindings = struct {
    key_proj: ?LayerTensor = null,
    value_proj: ?LayerTensor = null,
    /// f32 `[hyper]` each.
    norm_key: ?cuda_context.DeviceBuffer = null,
    norm_query: ?cuda_context.DeviceBuffer = null,
    norm_conv: ?cuda_context.DeviceBuffer = null,
    /// f32 `[hyper, ple_conv_kernel_size]`.
    taps: ?cuda_context.DeviceBuffer = null,

    /// Whether the six views the block reads are all bound.
    fn complete(self: PleBindings) bool {
        assert(@sizeOf(PleBindings) > 0);

        return self.key_proj != null and self.value_proj != null and
            self.norm_key != null and self.norm_query != null and
            self.norm_conv != null and self.taps != null;
    }

    /// Releases the four widened vectors; the two projections are the arena's.
    fn deinit(self: *PleBindings) void {
        assert(@sizeOf(PleBindings) > 0);

        if (self.taps) |buffer| buffer.free();
        if (self.norm_conv) |buffer| buffer.free();
        if (self.norm_query) |buffer| buffer.free();
        if (self.norm_key) |buffer| buffer.free();
        self.* = .{};
    }
};

/// The final mixer's three bound views, named by the manifest's slots: the
/// per-stream norm weight, the low-rank down projection and the up projection.
/// It has no injection weights (`use_combine = false`), which is why there are
/// three and not four.
const FinalMixerViews = struct {
    norm: ?exec.Bf16Matrix = null,
    /// The two mix matrices, in whichever format their slots hold: BF16, or hc8
    /// where the load's `hyper_hc8` whitelist claims them — the model's own
    /// mixer, and the draft module's while `hyper_hc8.draftMixers` is on.
    mix_down: ?exec.HcMix = null,
    mix_up: ?exec.HcMix = null,

    /// Whether the three views the mixer reads are all bound.
    fn complete(self: FinalMixerViews) bool {
        assert(@sizeOf(FinalMixerViews) > 0);

        return self.norm != null and self.mix_down != null and
            self.mix_up != null;
    }
};

/// How many tensors the draft module's one layer carries outside the expert
/// stack: two hyper-connection blocks (4 each), the nine attention/indexer
/// tensors, the router, the shared expert's three projections and its gate.
const draft_layer_tensor_max: u32 = 8 + 9 + 1 + 3 + 1;

/// The draft (MTP) module's views as the walk binds them. Filled by
/// `Binder.bindDraft`; assembled into `exec.LoadedDraft` once every slot is
/// present, so a module with a missing tensor fails the bind instead of
/// leaving the draft pass a zero view. The experts are stored in the
/// checkpoint's own order (`manifest.Mtp.layer.experts`).
const DraftBindings = struct {
    fc_embedding: ?exec.Bf16Matrix = null,
    fc_hidden: ?exec.Bf16Matrix = null,
    pre_norm_embedding: ?exec.Bf16Matrix = null,
    pre_norm_hidden: ?exec.Bf16Matrix = null,
    /// The same two pre-norms widened to f32 (`widenVector`), freed in
    /// `release`.
    pre_norm_embedding_f32: ?cuda_context.DeviceBuffer = null,
    pre_norm_hidden_f32: ?cuda_context.DeviceBuffer = null,
    mixer: FinalMixerViews = .{},
    tensors: [draft_layer_tensor_max]LayerTensor = undefined,
    tensor_count: u32 = 0,
    params: exec.LoadedParams = .{},
    experts: [placement.experts_total]exec.DraftExpert = undefined,
    /// The draft layer's forward views, `tensors` converted once the arena is
    /// bound (`forwardWeight`).
    forward: [draft_layer_tensor_max]exec.LoadedTensor = undefined,
    /// Expert projections with both halves (codes and inverse scale) bound.
    experts_ready: [placement.experts_total]u8 = [_]u8{0} **
        placement.experts_total,

    fn complete(self: *const DraftBindings, experts: u32) bool {
        assert(experts > 0 and experts <= placement.experts_total);

        if (self.fc_embedding == null or self.fc_hidden == null) return false;
        if (self.pre_norm_embedding == null or self.pre_norm_hidden == null) {
            return false;
        }
        if (self.pre_norm_embedding_f32 == null or
            self.pre_norm_hidden_f32 == null)
        {
            return false;
        }
        if (!self.mixer.complete()) return false;
        if (self.tensor_count != draft_layer_tensor_max) return false;
        // Three projections an expert, each with two visits — the E4M3 codes
        // (bits 1, 2, 4) and the BF16 inverse scale (bits 8, 16, 32): all six
        // bits set is a whole expert.
        for (self.experts_ready[0..experts]) |mask| {
            if (mask != 63) return false;
        }
        return true;
    }
};

/// Which tensor of the draft module one walk visit is, resolved against the
/// manifest's typed slots (`manifest.Mtp`), or null when the visit names none
/// of them.
const DraftVisit = union(enum) {
    fc_embedding,
    fc_hidden,
    pre_norm_embedding,
    pre_norm_hidden,
    mixer_norm,
    mixer_down,
    mixer_up,
    layer: exec.LoadedKind,
    expert_weight: struct { index: u32, which: exec.DraftProjection },
    expert_scale: struct { index: u32, which: exec.DraftProjection },
};

fn draftVisit(module: *const manifest.Mtp, ref: manifest.TensorRef) ?DraftVisit {
    assert(!ref.isEmpty());
    assert(module.layer.experts.len > 0);

    if (sameTensor(module.fc_embedding, ref)) return .fc_embedding;
    if (sameTensor(module.fc_hidden, ref)) return .fc_hidden;
    if (sameTensor(module.pre_norm_embedding, ref)) return .pre_norm_embedding;
    if (sameTensor(module.pre_norm_hidden, ref)) return .pre_norm_hidden;
    if (sameTensor(module.mixer.norm, ref)) return .mixer_norm;
    if (sameTensor(module.mixer.mix_down, ref)) return .mixer_down;
    if (sameTensor(module.mixer.mix_up, ref)) return .mixer_up;
    const layer = &module.layer;
    const named = [_]struct {
        ref: manifest.TensorRef,
        kind: exec.LoadedKind,
    }{
        .{ .ref = layer.self_attn.q_proj, .kind = .attn_q_proj },
        .{ .ref = layer.self_attn.k_proj, .kind = .attn_k_proj },
        .{ .ref = layer.self_attn.v_proj, .kind = .attn_v_proj },
        .{ .ref = layer.self_attn.o_proj, .kind = .out_proj },
        .{ .ref = layer.self_attn.q_norm, .kind = .attn_q_norm },
        .{ .ref = layer.self_attn.k_norm, .kind = .attn_k_norm },
        .{ .ref = layer.self_attn.indexer_qk_proj, .kind = .index_qk_proj },
        .{ .ref = layer.self_attn.indexer_q_norm, .kind = .index_q_norm },
        .{ .ref = layer.self_attn.indexer_k_norm, .kind = .index_k_norm },
        .{ .ref = layer.attn_hyper_connection.block_inject, .kind = .attn_hc_inject },
        .{ .ref = layer.attn_hyper_connection.norm, .kind = .attn_hc_norm },
        .{ .ref = layer.attn_hyper_connection.mix_down, .kind = .attn_hc_mix_down },
        .{ .ref = layer.attn_hyper_connection.mix_up, .kind = .attn_hc_mix_up },
        .{ .ref = layer.mlp_hyper_connection.block_inject, .kind = .mlp_hc_inject },
        .{ .ref = layer.mlp_hyper_connection.norm, .kind = .mlp_hc_norm },
        .{ .ref = layer.mlp_hyper_connection.mix_down, .kind = .mlp_hc_mix_down },
        .{ .ref = layer.mlp_hyper_connection.mix_up, .kind = .mlp_hc_mix_up },
        .{ .ref = layer.router_gate, .kind = .router },
        .{ .ref = layer.shared_expert.gate_proj, .kind = .shared_gate },
        .{ .ref = layer.shared_expert.up_proj, .kind = .shared_up },
        .{ .ref = layer.shared_expert.down_proj, .kind = .shared_down },
        .{ .ref = layer.shared_expert_gate, .kind = .shared_gate_logit },
    };
    for (named) |entry| {
        if (sameTensor(entry.ref, ref)) return .{ .layer = entry.kind };
    }
    for (layer.experts, 0..) |*expert, index| {
        const projections = [_]struct {
            projection: manifest.Fp8BlockProjection,
            which: exec.DraftProjection,
        }{
            .{ .projection = expert.gate_proj, .which = .gate_proj },
            .{ .projection = expert.up_proj, .which = .up_proj },
            .{ .projection = expert.down_proj, .which = .down_proj },
        };
        for (projections) |entry| {
            if (sameTensor(entry.projection.weight, ref)) {
                return .{ .expert_weight = .{
                    .index = @intCast(index),
                    .which = entry.which,
                } };
            }
            if (sameTensor(entry.projection.scale_inv, ref)) {
                return .{ .expert_scale = .{
                    .index = @intCast(index),
                    .which = entry.which,
                } };
            }
        }
    }
    return null;
}

/// The loaded forward's rank set, as the collectives need it: every peer's
/// model, so a gather can read each peer's band of this layer's activation,
/// and the barrier that orders the write against the read.
///
/// **One rendezvous for every exchange.** The head gather, the expert gather
/// and `model/collective.zig`'s dense exchange are all "everyone has written,
/// now everyone reads", so they share the barrier the join installs; a second
/// rendezvous would be a second thing to keep in step with the first.
const HeadCluster = struct {
    /// Indexed by rank; `peers[rank]` is the model this cluster is installed on.
    peers: [placement.rank_count]*Model,
    /// The process-wide rendezvous; see `head_barrier`. A pointer because all
    /// four ranks' clusters must name the same barrier for the gather to meet.
    barrier: *collective.Barrier,
};

/// The loaded head cluster's rendezvous, process-wide.
///
/// The four rank threads are in one process, so the barrier they meet at is one
/// object. `connect` refuses a second, different rank set with
/// `BindError.ClusterInUse` rather than joining a rendezvous it does not own,
/// and re-initialises the barrier when the first rank of a fresh cluster
/// connects, so a timed-out predecessor's `arrived` count cannot leak into it.
/// `head_cluster_joined` is the live membership: it reaches `rank_count` only
/// after every rank's `connect`, and each model's `deinit` decrements it so a
/// cluster can be formed again in the same process. `connect` and model close
/// are host-serialised by the caller (the C ABI's cluster call is one loop).
var head_barrier: collective.Barrier = .{ .parties = placement.rank_count };
var head_cluster_peers: ?[placement.rank_count]*Model = null;
var head_cluster_joined: u32 = 0;

/// The layer split's three pipeline edges, process-wide: `stage_gates[b]` is the
/// hop from rank `b` to rank `b+1`, and the four rank threads live in one
/// process so they share these the way they shared the barrier before. It is a
/// **separate** set from the head cluster's barrier because a layer split never
/// runs the head gather - its `lm_head` is whole on the last stage - and a
/// point-to-point hop must not wait on a cluster-wide rendezvous (that is what
/// would relock the pipeline into a serial chain).
var stage_gates: [placement.rank_count]collective.Gate =
    [_]collective.Gate{.{}} ** placement.rank_count;
var stage_cluster_peers: ?[placement.rank_count]*Model = null;
var stage_cluster_joined: u32 = 0;

/// The layer split's stage set: every peer's model, so a consumer can read the
/// producer's residual over P2P, and the rendezvous that orders the write
/// against the copy.
///
/// **It is not the head cluster, and a layer split has no head cluster.** The
/// design's whole point is that a rank owns whole layers: the router runs on the
/// layer's owner over the full 512-expert space, so no product is exchanged and
/// nothing is all-reduced. The only cross-rank buffer is the residual.
const StageCluster = struct {
    /// Indexed by rank; `peers[rank]` is the model it is installed on.
    peers: [placement.rank_count]*Model,
};

/// The real checkpoint's weights, bound to one rank's loaded arena.
pub const Model = struct {
    /// The plan session: the manifest, the walk's extent list and the mapping
    /// the gather-only tensors are read out of. Borrowed, not owned.
    plan: *const load_api.Session,
    /// The device session owning the arena. Borrowed, not owned.
    session: *device.Session,
    rank: u32,
    arena: cuda_context.DeviceBuffer,
    /// `[vocab, hidden]` bf16, straight out of the read-only mapping: the
    /// placement keeps the table host-side and the gather is one row.
    embed: []const u8 = &.{},
    /// `[vocab / ranks, hidden]`: this rank's output-row slice, in the dtype
    /// the loader left it in.
    head: ?exec.Weight = null,
    /// First vocabulary row of `head`.
    head_first: u32 = 0,
    /// The weight views of the staged decoder layers, in the walk's order.
    layer_tensors: [layer_tensor_max]LayerTensor = undefined,
    layer_count: u32 = 0,
    vocab: u32,
    hidden: u32,
    /// The BF16 head and the one-row scratch the layer probe reads its weights
    /// through. The *forward*'s head is the one inside `exec_model`; this one is
    /// the probe's kernel harness and never runs inside a forward.
    head_scratch: ?exec.Head = null,
    /// **The forward.** `exec.Model` built on this rank's bound views, with its
    /// state carved out of the placement's reserved bytes. The head-only pass
    /// this module exposes is `exec_model.runHeadOnly`, so the real path has no
    /// arithmetic of its own (target state invariant 1).
    exec_model: exec.Model = undefined,
    /// Whether `exec_model` was constructed; `open` sets it once the views and
    /// the reserved region are both known.
    forward_ready: bool = false,
    /// True while a sequence owns this model's KV, GDN recurrence and mRoPE
    /// position. The loaded path has one state region, so a model-level
    /// forward, reset or second sequence would write another run's rows; each
    /// of those refuses by name while this is set.
    sequence_open: bool = false,
    /// The verify's per-row restore points (`snapshot.RowPoints`), allocated at
    /// sequence open when the model carries the decode form's row bound
    /// (`mtp_rows_max > 1`). A rejected round restores row `m` from these
    /// instead of re-appending the rows that stood. One per model, because a
    /// model holds one open sequence (`sequence_open`); freed when that
    /// sequence is released and when the model closes.
    row_points: ?snapshot.RowPoints = null,
    /// **The route-speculative step's pre-token restore point** (W13-DS A2),
    /// one row of `snapshot.RowPoints`: reserved at sequence open - before the
    /// prompt's forward opens the expert tier, for `reserveVerifyRowPoints`'s
    /// reason - only when `INFERNO_ROUTE_SPECULATIVE` is set. The exec model
    /// captures into it before each eligible decode step and restores from it
    /// when the end-of-step status flags a miss. Null with the switch off.
    route_points: ?snapshot.RowPoints = null,
    /// The block-checkpoint shadows this deployment reserved for the prefix
    /// cache (`INFERNO_CHECKPOINTS` -> `placement.checkpoints`), allocated at
    /// sequence open and **before** the prompt's forward opens the expert tier.
    /// The plan paid for them beside the arena (`checkpoint_state_bytes`), so
    /// the tier's pool is sized with them already gone; a set is leant to one
    /// checkpoint handle at a time and comes back on release, never to the
    /// driver, because a fresh allocation after the tier opened finds the card
    /// full (W6-MTP1 §4.3).
    checkpoints: checkpoint.Reserve = .{},
    /// The f32 widening of the four GDN parameter vectors of each staged
    /// layer, done once at bind: the conv kernel, the decay and the gated norm
    /// read f32, and the checkpoint stores bf16. Indexed by staged slot, the
    /// same order `forward_layers` is built in; owned here and freed with the
    /// model, because a weight is the source's, not the sequence's.
    layer_params: [placement.layer_count]exec.LoadedParams =
        [_]exec.LoadedParams{.{}} ** placement.layer_count,
    /// The forward's per-tensor views and per-layer groups, in `self` so the
    /// slices the forward holds stay valid (a local here would dangle).
    forward_tensors: [layer_tensor_max]exec.LoadedTensor = undefined,
    forward_layers: [placement.layer_count]exec.LoadedLayer = undefined,
    used_tensors: u32 = 0,
    /// The **whole model's** expert tier, one address space over every
    /// (layer, expert) the deployment owns: the plan's hot slabs are read in
    /// place out of the load arena (no copy, no host slot), every other
    /// address is assembled from the checkpoint mapping on demand into the
    /// tier's rotating pinned bounce, and a fetch pool carved from the
    /// workspace beside the arena holds the fetched slabs. Opened lazily by
    /// `openTier`, because the existing probes never read a routed expert.
    tier: ?multi.ExpertTier = null,
    tier_ready: bool = false,
    /// The expert-blob prefetch ring's depth in slabs, decided once at tier
    /// open from the deployment's chunk (`INFERNO_PREFETCH_RING`,
    /// `multi.prefetchRingDepth`) and bounded by the pool it borrows. Zero is
    /// the shipped batch-at-a-time pipeline, and it is the only value a tier
    /// closed and reopened cannot change: the walk's provider is built from it.
    tier_ring_depth: u32 = 0,
    /// Whether this model's tier is a **stream** (`INFERNO_EXPERT_STREAM`),
    /// decided once at tier open beside the ring's depth and for the same
    /// reason: the walk's provider is built from it, and the two supply
    /// mechanisms are answers to one question, so they cannot both be on.
    tier_stream: bool = false,
    /// The fetch pool `openTier` allocated beside the arena. The tier borrows
    /// it (`initOnArena` owns only the pinned host tier), so its lifetime is
    /// this model's: without this, closing a tier leaks the pool and opening a
    /// second one no longer finds room for ten slabs.
    tier_pool: ?cuda_context.DeviceBuffer = null,
    /// The measured route mass per tier slab, when `INFERNO_EVICT_POLICY=mass`
    /// installed one: the swap set borrows it for the tier's life, so it is
    /// owned here beside the pool it was measured for.
    eviction_weight: ?[]u32 = null,
    /// The forward's provider over `tier`: fetch-only, installed into
    /// `exec_model.expert_provider` when the tier opens so the one forward can
    /// read a cold expert. It lives here, not on the stack, because the
    /// interface holds its address for the forward's lifetime.
    forward_provider: ?TierProvider = null,
    /// Experts of one layer this deployment owns: the tier's address space is
    /// `layers * tier_owners`, layer-major, and the same number decodes an
    /// address back into (layer, expert) for the assembler.
    tier_owners: u32 = 0,
    /// The global layer the tier's local layer 0 is, and how many layers its
    /// address space covers: 0 and 48 for every mode but a layer split, whose
    /// tier covers only its own range.
    tier_first_layer: u32 = 0,
    tier_layers: u32 = 0,
    /// The twelve in-slab offsets of the shipped layout, bound once at tier
    /// open from `shard.slabRecords`. The measurement and probe paths use it;
    /// the token path reads `slab_index`.
    tier_layout: [slab_record_max]shard.SlabRecord = undefined,
    tier_layout_count: u32 = 0,
    /// Every (layer, expert) slab's twelve extents and three per-tensor scales,
    /// built once when the tier opens (`shard.buildSlabIndex`). The token path
    /// reads this and never the manifest walk or the mapping: `slab()` used to
    /// rebuild all twelve extents and re-read three scales out of the 132 GB
    /// mapping for every routed expert of every token, and the cold-slab
    /// assembler re-walked the same twelve records per fetch.
    slab_index: ?shard.SlabIndex = null,
    /// The PLE layer's six bound tensors. The block itself lives in
    /// `exec_model` (`openPleLoaded`), because the forward is the one that
    /// runs it; this is the provenance the bind collected.
    ple_bindings: PleBindings = .{},
    /// The final mixer's three bound views. It is not a decoder layer, so it
    /// has no row in `layer_tensors`; the fields are named by the manifest's
    /// slots and the forward reads them as `exec.LoadedMixer`.
    mixer_views: FinalMixerViews = .{},
    /// The draft (MTP) module's bound views. It is a module, not a decoder
    /// layer: no row of `layer_tensors` (the 48-layer walk never reads it) and
    /// `exec.Loaded.draft` is what the draft pass takes.
    draft_bindings: DraftBindings = .{},
    /// Non-null once `connect` has joined this rank to its peers: the loaded
    /// forward computes only this rank's vocabulary band of `lm_head` and
    /// gathers every rank's band into `state.logits` before the argmax. Null
    /// is the single-device forward the existing tests open, unchanged.
    head_cluster: ?HeadCluster = null,
    /// Non-null once `connectStage` has joined this rank to the other stages of
    /// a layer split: the peers, and the rendezvous the residual handoff meets
    /// at. A layer split has no `head_cluster`: nothing is gathered or summed,
    /// and `lm_head` and the final mixer are whole on the last stage.
    stage_cluster: ?StageCluster = null,
    /// The overlapped hop's resources, open exactly while this rank receives
    /// at a ring depth ≥ 2: the copy stream and the per-slot copy-done and
    /// slice-done events `exec.Stage` holds pointers to. `forward` at depth 1
    /// or on rank 0 touches none of them.
    hop_overlap_open: bool = false,
    hop_copy_stream: cuda_context.Stream = undefined,
    hop_copy_done: [placement.hop_depth_max]cuda_context.Event = undefined,
    hop_slice_done: [placement.hop_depth_max]cuda_context.Event = undefined,

    /// Binds this rank's view of the real checkpoint.
    ///
    /// `copies` are the loader's own copy instructions, in the walk's order:
    /// destination offsets as it wrote them, source range as it read it. They
    /// are the evidence that the arena holds what the walk names.
    /// `self` is opened in place: a `Model` holds the forward at its own
    /// address, so returning one by value would leave the forward's interior
    /// pointers naming a dead frame (I-032).
    pub fn open(
        self: *Model,
        plan: *const load_api.Session,
        session: *device.Session,
        rank: u32,
        copies: []const device.Extent,
    ) !void {
        assert(rank < shard.rank_count);
        assert(session.arena != null);

        const shards = plan.shards orelse return BindError.NotPlanned;
        // A layer split's rank opens the layers it owns and runs them: the walk
        // below is scoped to its range, the tail (`lm_head`, the final mixer) is
        // the last stage's, and the residual crossing a boundary is
        // `decl.Model.Stage`. The range is printed because the failure this
        // design is most exposed to is a plan that loads 12 layers and a forward
        // that walks 48.
        if (shards.mode == .layer_split) {
            const range = placement.layersOf(rank);
            std.debug.print(
                "loaded: rank {d} owns layers [{d}, {d}) of {d}, {s} stage; " ++
                    "residual handoff over P2P\n",
                .{
                    rank,
                    range.first,
                    range.last(),
                    placement.layer_count,
                    if (rankOwnsTail(shards.mode, rank)) "last" else "interior",
                },
            );
        }
        const arena = session.arena orelse return BindError.NoArena;
        if (arena.bytes == 0) {
            return BindError.NoArena;
        } else {
            assert(arena.bytes > 0);
        }
        try setCurrent(session);
        const extents = shards.ranks[rank].extents;
        try verifyCopies(extents, copies);
        const config = plan.loaded.manifest.text.config;
        self.* = .{
            .plan = plan,
            .session = session,
            .rank = rank,
            .arena = arena,
            .vocab = config.vocab_size,
            .hidden = config.hidden_size,
        };
        errdefer self.release();
        try self.bind(extents);
        std.debug.print(
            "loaded: bound, arena {d} B, state offset {d} B, reserved {d} B\n",
            .{
                self.arena.bytes,
                shards.ranks[rank].state_offset,
                shards.ranks[rank].reserved_bytes,
            },
        );
        self.allocate() catch |err| {
            std.debug.print("loaded: allocate: {s}\n", .{@errorName(err)});
            return err;
        };
        self.openForward() catch |err| {
            std.debug.print("loaded: openForward: {s}\n", .{@errorName(err)});
            return err;
        };
        // **The PLE block is the PLE layer owner's.** It is 51.2 GB of
        // gather-only table plus a per-token conv ring, and only the rank that
        // runs the PLE layer reads any of it: a layer split whose rank 0 owns
        // layer 1 skips the block on the other three ranks entirely
        // (`DESIGN-layer-split.md` §5). `runPle` refuses where the block is not
        // open, and the layer is outside those ranks' scope, so nothing reaches
        // it.
        const owns_ple = ownedLayers(shards.mode, rank).contains(
            plan.loaded.manifest.text.ple_layer_index,
        );
        if (owns_ple) {
            self.openPle() catch |err| {
                std.debug.print("loaded: openPle: {s}\n", .{@errorName(err)});
                return err;
            };
        } else {
            assert(!self.exec_model.ple_open);
        }
        // Every rank binds a head: whole on the replica, expert-parallel and
        // tensor-parallel shapes and a **vocabulary band** on every rank of a
        // layer split (`weights/shard.zig`'s `effectiveSharding`), so a rank
        // without one is a walk that never reached the head.
        assert(self.head != null);
        assert(self.forward_ready);
    }

    /// Joins this rank's **vocabulary band of the head** to the other three:
    /// slices the band out of a whole table when this rank's walk loaded one
    /// (the replica and expert-parallel shapes) and installs the rendezvous the
    /// band gather meets at.
    ///
    /// Two deployments share it and differ only in what the band is for. A
    /// tensor-parallel arena's head is already a quarter, and the gather
    /// completes `state.logits` so one rank can sample it. A **layer split's**
    /// head is a quarter on every rank (decode reads 636.7 MB of rows once per
    /// token, 1.37 ms on one rank against 0.34 ms on four) and the bands are
    /// argmax-reduced as well as gathered; see `exec.zig`'s
    /// `forwardHeadBandSplit`.
    fn joinHeadCluster(self: *Model, incoming: [placement.rank_count]*Model, per_rank: u32) !void {
        assert(per_rank > 0);
        assert(self.vocab % placement.rank_count == 0);
        assert(incoming[self.rank] == self);

        const head = self.head orelse return BindError.MissingTensor;
        // A different rank set cannot share this process's barrier: its waits
        // would be satisfied by threads it does not know. The first rank of a
        // cluster installs the membership; its peers must name the same set.
        if (head_cluster_peers) |joined_peers| {
            for (joined_peers, incoming) |joined_peer, peer| {
                if (joined_peer != peer) return BindError.ClusterInUse;
            }
        } else {
            assert(head_cluster_joined == 0);
        }
        const first: u32 = self.rank * per_rank;
        if (head.rows() == self.vocab) {
            self.head = sliceHead(head, first, per_rank);
        } else if (head.rows() != per_rank or self.head_first != first) {
            return BindError.WrongShape;
        } else {
            assert(head.rows() == per_rank and self.head_first == first);
        }
        self.head_first = first;
        const source = self.exec_model.loadedSourceMut() orelse
            return BindError.MissingTensor;
        source.head = self.head orelse return BindError.MissingTensor;
        source.head_first = first;
        self.head_cluster = .{
            .peers = incoming,
            .barrier = &head_barrier,
        };
        if (head_cluster_peers == null) {
            assert(head_cluster_joined == 0);
            // A fresh cluster starts from a barrier with no arrivals, so a
            // predecessor that timed out cannot leak into this rendezvous.
            head_barrier = collective.Barrier.init(placement.rank_count);
            head_cluster_peers = incoming;
        } else {
            assert(head_cluster_joined > 0);
            for (head_cluster_peers.?, incoming) |joined_peer, peer| {
                assert(joined_peer == peer);
            }
        }
        head_cluster_joined += 1;
        assert(head_cluster_joined <= placement.rank_count);
    }

    /// Joins this model to its peers: the loaded forward's TP=4 head.
    ///
    /// `peers` is indexed by rank and every peer must be an open model over the
    /// same vocabulary and hidden width. The head binds this rank's vocabulary
    /// band — from the whole tensor a replica arena holds, or the slice a
    /// tensor-parallel arena already holds — and the gather in `gatherHead`
    /// completes the logits row from every peer's band.
    ///
    /// **Only the head is connected in this window.** The GDN `out_proj`
    /// stays replicated: a replica arena holds it whole, so this rank's
    /// residual is complete without a dense gather. The dense and expert hooks
    /// refuse by name rather than run a half-wired block.
    pub fn connect(self: *Model, peers: []const *Model) !void {
        assert(self.forward_ready);
        const shape = self.plan.shards orelse return BindError.NotPlanned;
        const mode = shape.mode;
        if (mode == .layer_split) return self.connectStage(peers);
        assert(mode != .layer_split);
        // The rendezvous is process-wide, so a full cluster is the one this
        // process has; a second join is refused before the per-model check so
        // a repeated cluster call is named for what it is. A re-join of a
        // cluster still forming (`head_cluster_joined < rank_count`) falls
        // through to the identity check below.
        if (head_cluster_joined == placement.rank_count) {
            return BindError.ClusterInUse;
        }
        if (self.head_cluster != null) return BindError.AlreadyConnected;
        if (peers.len != placement.rank_count) return BindError.WrongShape;
        const per_rank = self.vocab / placement.rank_count;
        if (per_rank == 0 or self.vocab % placement.rank_count != 0) {
            return BindError.WrongShape;
        }
        for (peers, 0..) |peer, index| {
            if (peer.rank != index) return BindError.WrongShape;
            if (peer.vocab != self.vocab or peer.hidden != self.hidden) {
                return BindError.WrongShape;
            }
            if (peer == self and index != self.rank) return BindError.WrongShape;
        }
        if (peers[self.rank] != self) return BindError.WrongShape;
        // A tensor-parallel arena is joined only if **every** layer's GDN
        // `out_proj` really is this rank's row slice: a rank holding the whole
        // tensor while its peers hold quarters would gather a residual with
        // rows no rank computed. `gatherDense` is the exchange that completes a
        // split, and `exec` runs the whole-projection path instead when this
        // rank holds every row.
        const split_dense = shape.mode == .tensor_parallel;
        for (self.layer_tensors[0..self.layer_count]) |tensor| {
            // The **GDN** `out_proj`, by its role: an indexed-attention layer's
            // `o_proj` is the same `kind` and is replicated whole in every mode
            // (`shardingFor`'s `.o_proj` row), so a check on the kind alone
            // would refuse a correct TP arena at the first indexed layer.
            if (tensor.kind != .out_proj or tensor.role != .linear_attn) continue;
            const rows = if (split_dense) self.hidden / placement.rank_count else self.hidden;
            const first: u32 = if (split_dense) rows * self.rank else 0;
            if (tensor.rows != rows or tensor.first_row != first) {
                std.debug.print(
                    "loaded: rank {d} holds {d} rows of out_proj from row {d} " ++
                        "in {s} mode, where {d} rows from {d} is the shape\n",
                    .{ self.rank, tensor.rows, tensor.first_row, @tagName(shape.mode), rows, first },
                );
                return BindError.WrongShape;
            }
        }
        if (self.head == null) return BindError.MissingTensor;
        const incoming = peers[0..placement.rank_count].*;
        try self.joinHeadCluster(incoming, per_rank);
        // **The head's dtype is not this join's business.** The loaded gather
        // below (`gatherHead`) moves each rank's **f32 logits band** out of
        // `state.logits`, not weight rows: a converted head's E4M3 codes and
        // their per-row scales never cross the link, so a band of either dtype
        // is a band the hook can complete. `headBandData` is total over
        // `exec.Weight` for exactly that reason - the fixture path writes a
        // rank's f32 band through `head_slice`, and an E4M3 head names its
        // codes buffer there instead of refusing the join. (A refusal here
        // would make every expert-parallel run BF16-dense, and no EP number
        // could then be compared against the FP8 default - I-106.)
        const whole = self.head orelse return BindError.MissingTensor;
        const band = headBandData(whole);

        // Peer access is per ordered pair and per context: the gather reads a
        // peer's buffer from this rank's stream, so this rank's context must
        // reach every peer's memory. The peer's own `connect` does the reverse.
        for (peers) |peer| {
            if (peer != self) {
                try self.enablePeer(peer);
            }
        }
        const cluster = &self.head_cluster.?;
        const not_wired = struct {
            /// The fetch half of the expert-parallel seam on the **loaded** path
            /// is the tier provider's own `prepare`: the rank's selected experts
            /// of its shard are fetched into the provider's slots, and the
            /// products then read those slots where they lie. There is no second
            /// fetch mechanism to wire.
            fn prepare(
                user: *anyopaque,
                layer: u32,
                selected: []const u32,
            ) anyerror!void {
                return prepareExperts(user, layer, selected);
            }

            /// `expert_weights` has **no loaded counterpart, by construction**.
            /// It returns `exec.ExpertSlice`, which is two f32 `load.Matrix`
            /// weights; only the fixture's `routedExpertMatrices` multiplies
            /// those. The loaded forward multiplies the tier's **packed NVFP4
            /// slab where it lies** (I-075 closed "no repack" permanently), so an
            /// f32 slice path here would be either dead code or a second
            /// arithmetic path - and a second path in the hot loop is how a
            /// bit-identity claim becomes untestable. The loaded analogue is
            /// `TierProvider.slab`; the dequantised form that *does* exist is the
            /// measurement provider's `.staged` purpose, which the fixture keeps.
            fn weights(
                _: *anyopaque,
                _: u32,
                _: u32,
            ) anyerror!exec.ExpertSlice {
                return error.ExpertWeightsAreTierSlabs;
            }
        };
        self.exec_model.cluster = .{
            .user = @ptrCast(self),
            // **This rank's own `out_proj` view, not an offset into a whole
            // one.** The walk already loaded `dense_rows` rows here, so the
            // slice `exec` takes starts at its first row; a non-zero
            // `dense_first` would read past this rank's rows. `dense_rows ==
            // hidden` is the whole tensor, and `exec` then runs the
            // single-device projection and never calls the gather.
            .dense_first = 0,
            .dense_rows = if (split_dense) self.hidden / placement.rank_count else self.hidden,
            // The shared expert is replicated whole by the walk in every mode
            // (`weights/shard.zig`'s `shardingFor`), so its columns are never
            // split and `exec` never gathers it: `shared_rows` is the whole
            // intermediate width.
            .shared_first = 0,
            .shared_rows = self.exec_model.config.shared_expert_intermediate_size,
            .shared_gate_up = &.{},
            .head_first = self.head_first,
            .head_rows = per_rank,
            // The routed shard this rank computes: the whole layer for a
            // replica or tensor-parallel deployment (every rank fetches and
            // computes the whole route, and the `.slot` combine addresses a
            // product by router slot), the rank's own 128 consecutive experts
            // for an expert-parallel one. `exec` reads this only when the
            // combine layout is `.expert`.
            .expert_first = if (mode == .expert_parallel)
                placement.experts_per_rank * self.rank
            else
                0,
            .expert_count = if (mode == .expert_parallel)
                placement.experts_per_rank
            else
                placement.experts_total,
            .dense_slice = self.exec_model.state.stream_bf16.raw,
            .shared_gate_up_slice = self.exec_model.state.stream_bf16.raw,
            .shared_act_slice = self.exec_model.state.stream_bf16.raw,
            .head_slice = band,
            .gather_dense = gatherDense,
            // The shared expert is replicated whole on every rank in every
            // mode, so there is no shared band to gather and `exec` never asks.
            // A hook that refuses is what makes that a fact rather than an
            // assumption: a mode that split it would fail here on its first
            // layer instead of running a down projection over a quarter of the
            // activation.
            .gather_shared = struct {
                fn refuse(
                    _: *anyopaque,
                    _: *const cuda_context.DeviceBuffer,
                    _: u32,
                    _: u32,
                ) anyerror!void {
                    return error.ClusterHalfWired;
                }
            }.refuse,
            .gather_head = gatherHead,
            .prepare_experts = not_wired.prepare,
            .expert_weights = not_wired.weights,
            .gather_experts = gatherExperts,
        };
        assert(cluster.peers[self.rank] == self);
        assert(self.exec_model.cluster.?.head_rows == per_rank);
    }

    /// Joins this rank to the other stages of a layer split.
    ///
    /// What a join installs is small, because the split needs almost nothing:
    /// peer access between every pair (one `cuMemcpyPeerAsync` per boundary
    /// reads the producer's residual in place), one process-wide rendezvous, and
    /// the four legs `exec.Stage` copies between. No band is sliced, no head is
    /// gathered, no expert product is exchanged - the design's `CombineLayout`
    /// stays `.slot` and every layer's route is computed whole on its owner.
    ///
    /// The peers are checked the same way the head cluster's are, because a rank
    /// joined to the wrong set would meet a barrier satisfied by threads it does
    /// not know, and the residual would cross between two models that disagree
    /// about the vocabulary or the hidden width.
    pub fn connectStage(self: *Model, peers: []const *Model) !void {
        assert(self.forward_ready);
        assert(self.stage_cluster == null);
        assert(self.head_cluster == null);

        const shape = self.plan.shards orelse return BindError.NotPlanned;
        if (shape.mode != .layer_split) return BindError.WrongShape;
        if (stage_cluster_joined == placement.rank_count) {
            return BindError.ClusterInUse;
        } else {
            assert(stage_cluster_joined < placement.rank_count);
        }
        if (peers.len != placement.rank_count) return BindError.WrongShape;
        for (peers, 0..) |peer, index| {
            if (peer.rank != index) return BindError.WrongShape;
            if (peer.vocab != self.vocab or peer.hidden != self.hidden) {
                return BindError.WrongShape;
            }
            if (peer == self and index != self.rank) return BindError.WrongShape;
        }
        if (peers[self.rank] != self) return BindError.WrongShape;
        const incoming = peers[0..placement.rank_count].*;
        // **The depth is one number for the whole pipeline.** A slot is
        // `slice % depth`, and a stage that disagreed with its neighbour about
        // `depth` would read a different slice's residual with every count still
        // healthy - so the four ranks' rings are compared before any edge is set
        // up, and a mismatch is a refusal.
        const depth = self.exec_model.state.hop_depth;
        for (peers) |peer| {
            if (peer.exec_model.state.hop_depth != depth) {
                return BindError.WrongShape;
            } else {
                assert(peer.exec_model.state.hop_depth == depth);
            }
        }
        if (stage_cluster_peers) |joined_peers| {
            for (joined_peers, incoming) |joined_peer, peer| {
                if (joined_peer != peer) return BindError.ClusterInUse;
            }
        } else {
            assert(stage_cluster_joined == 0);
            // A fresh pipeline starts with every edge empty, so a predecessor's
            // in-flight slice cannot leak into it.
            for (&stage_gates) |*gate| {
                gate.* = collective.Gate.init(depth);
                assert(gate.quiescent());
            }
            stage_cluster_peers = incoming;
        }
        for (peers) |peer| {
            if (peer != self) try self.enablePeer(peer);
        }
        self.stage_cluster = .{
            .peers = incoming,
        };
        stage_cluster_joined += 1;
        assert(stage_cluster_joined <= placement.rank_count);
        // The four legs the handoff copies between: each rank's residual **ring**
        // and the context it lives in, this rank's own included. Every slot is
        // handed over, because the consumer copies slot `slice % depth` and has to
        // find the producer's buffer of that index.
        var legs: [placement.rank_count]exec.StageLeg = undefined;
        for (peers, 0..) |peer, index| {
            var residuals: [placement.hop_depth_max]cuda_context.DeviceBuffer =
                [_]cuda_context.DeviceBuffer{.{ .pointer = 0, .bytes = 0 }} **
                placement.hop_depth_max;
            var slot: u32 = 0;
            while (slot < depth) : (slot += 1) {
                const residual = peer.exec_model.state.hyper_ring[slot];
                if (residual.pointer == 0 or residual.bytes == 0) {
                    return BindError.StateNotReserved;
                } else {
                    assert(residual.bytes > 0);
                }
                residuals[slot] = residual;
            }
            legs[index] = .{
                .context = &peer.session.context,
                .residuals = residuals,
            };
        }
        const range = placement.layersOf(self.rank);
        // The scope is the placement's own spelling of this rank's layers, with
        // no second run: `layersOf` names the first run, and the split's tables
        // still place one contiguous run a rank.
        if (!self.exec_model.state.scope.set.isSingleRun(range)) {
            return BindError.WrongShape;
        } else {
            assert(self.exec_model.state.scope.set.isSingleRun(range));
        }
        // **The head is banded in a layer split too.** Every rank holds a quarter
        // of `lm_head`'s rows (`weights/shard.zig`'s `effectiveSharding`) and the
        // four bands are reduced after the tail's mixer, so the head cluster is
        // joined here as the TP arena joins it at `connect`. The stage's own
        // `head` carries what the head phase reads from the peers.
        const per_rank: u32 = @intCast(self.vocab / placement.rank_count);
        try self.joinHeadCluster(incoming, per_rank);
        var activations: [placement.rank_count]cuda_context.DeviceBuffer =
            undefined;
        for (peers, 0..) |peer, index| {
            assert(peer.rank == index);
            activations[index] = peer.exec_model.state.stream_bf16.raw;
        }
        const head_band = exec.HeadBand{
            .first = @as(u32, self.rank) * per_rank,
            .rows = per_rank,
            .gather = gatherHead,
            .user = @ptrCast(self),
            .activations = activations,
            .barrier = &head_barrier,
        };
        // A depth ≥ 2 ring lets the receiver overlap the hop with its own
        // compute; that needs a second stream for the copy and the per-slot
        // events that order it. Rank 0 only publishes and depth 1 keeps the
        // landed single-stream hop, so neither opens them.
        const overlapped = depth >= 2 and self.rank > 0;
        if (overlapped) {
            try self.openHopOverlap();
            errdefer self.closeHopOverlap();
        } else {
            assert(depth < 2 or self.rank == 0);
        }
        try self.exec_model.attachStage(.{
            .legs = legs,
            .rank = self.rank,
            .gates = &stage_gates,
            .stream = &self.exec_model.ple.stream,
            .depth = depth,
            .copy_stream = if (overlapped) &self.hop_copy_stream else null,
            .copy_done = if (overlapped) &self.hop_copy_done else null,
            .slice_done = if (overlapped) &self.hop_slice_done else null,
            .head = head_band,
        });
        std.debug.print(
            "loaded: rank {d} joined the layer-split stage: layers [{d}, {d}), " ++
                "{d} B of residual per boundary at {d} tokens, {d} ranks, " ++
                "hop ring {d} slot(s) = {d} B\n",
            .{
                self.rank,
                range.first,
                range.last(),
                @as(u64, self.exec_model.state.tokens_max) *
                    self.exec_model.config.hyper_size() * @sizeOf(f32),
                self.exec_model.state.tokens_max,
                placement.rank_count,
                depth,
                placement.hopRingBytes(
                    self.exec_model.state.combine_layout,
                    self.exec_model.state.tokens_max,
                    depth,
                ),
            },
        );
    }

    /// Opens the overlapped hop's copy stream and per-slot events on this
    /// rank's context. The context must be made current here because
    /// `inferno_model_connect_loaded` does not require a current one, and both
    /// creates name the calling thread's context.
    fn openHopOverlap(self: *Model) !void {
        assert(!self.hop_overlap_open);
        assert(self.rank > 0 and self.rank < placement.rank_count);

        try setCurrent(self.session);
        self.hop_copy_stream = try cuda_context.Stream.create();
        errdefer self.hop_copy_stream.destroy();
        var copy_created: usize = 0;
        var slice_created: usize = 0;
        errdefer {
            for (0..copy_created) |slot| self.hop_copy_done[slot].destroy();
            for (0..slice_created) |slot| self.hop_slice_done[slot].destroy();
        }
        while (copy_created < placement.hop_depth_max) : (copy_created += 1) {
            self.hop_copy_done[copy_created] = try cuda_context.Event.create();
        }
        while (slice_created < placement.hop_depth_max) : (slice_created += 1) {
            self.hop_slice_done[slice_created] = try cuda_context.Event.create();
        }
        self.hop_overlap_open = true;
        assert(self.hop_overlap_open);
    }

    /// Releases the overlapped hop's stream and events; a no-op when they were
    /// never opened (rank 0, or a depth-1 ring).
    fn closeHopOverlap(self: *Model) void {
        if (!self.hop_overlap_open) return;
        assert(self.hop_overlap_open);

        setCurrent(self.session) catch {};
        for (0..placement.hop_depth_max) |slot| {
            self.hop_copy_done[slot].destroy();
            self.hop_slice_done[slot].destroy();
        }
        self.hop_copy_stream.destroy();
        self.hop_overlap_open = false;
    }

    /// Enables this rank's context to read `peer`'s memory, after checking the
    /// driver says the pair can reach at all. A pair that cannot is a refusal
    /// here, not a wrong logit later.
    fn enablePeer(self: *Model, peer: *Model) !void {
        assert(peer != self);

        // A pair the driver cannot connect refuses here, by name. The query
        // needs the device handles the load session did not keep, so the
        // enable call is the check: it fails with the same condition.
        self.session.context.enable_peer_access(
            &peer.session.context,
        ) catch |err| {
            std.debug.print(
                "loaded: rank {d} cannot reach rank {d} over P2P: {s}\n",
                .{ self.rank, peer.rank, @errorName(err) },
            );
            return BindError.NoPeer;
        };
    }

    /// A view inside a device buffer, bounds-checked here because the band
    /// arithmetic is the one place a vocabulary stride could point past the row.
    fn bufferView(
        buffer: *const cuda_context.DeviceBuffer,
        offset: u64,
        bytes: u64,
    ) cuda_context.DeviceBuffer {
        assert(bytes > 0);
        if (offset + bytes > buffer.bytes) {
            @panic("loaded: a logits band lies outside its buffer");
        } else {
            assert(offset + bytes <= buffer.bytes);
        }
        const view: cuda_context.DeviceBuffer = .{
            .pointer = buffer.pointer + offset,
            .bytes = bytes,
        };
        assert(view.bytes == bytes);
        return view;
    }

    /// Completes one rank's full logits row from every rank's vocabulary band.
    ///
    /// Each rank wrote `[head_first, head_first + head_rows)` of every token's row
    /// in its own `state.logits`; this copies the peers' bands into the same
    /// offsets here. The row split makes the exchange a concat, not a sum, so the
    /// result is the single-device row's own bytes.
    ///
    /// **This exchange is not part of the tier's fetch term.** `fetch_span_ns` /
    /// `fetch_exposed_ns` count the cold-slab pipeline only (their closure is
    /// asserted in `mem`'s `printLayerTimeline`), so these copies - three peer
    /// bands of `vocab/4` f32 words per token - are wall time the exposed figure
    /// never sees. `INFERNO_HEAD_GATHER_AUDIT=1` prints them, which is how I-106
    /// reported the gather's own cost rather than deriving it.
    fn gatherHead(
        user: *anyopaque,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        columns: u32,
    ) anyerror!void {
        const self: *Model = @ptrCast(@alignCast(user));
        const cluster = if (self.head_cluster) |*joined| joined else return BindError.MissingTensor;
        assert(tokens > 0);
        assert(columns == self.vocab);
        assert(cluster.peers[self.rank] == self);
        const per_rank = self.vocab / placement.rank_count;
        const row_bytes: u64 = @as(u64, self.vocab) * @sizeOf(f32);
        const band_bytes: u64 = @as(u64, per_rank) * @sizeOf(f32);
        if (target.bytes < @as(u64, tokens) * row_bytes) {
            return BindError.OutOfRange;
        } else {
            assert(target.bytes >= @as(u64, tokens) * row_bytes);
        }
        const audit = std.posix.getenv(head_gather_audit_variable) != null;
        var audit_timer: ?std.time.Timer = if (audit)
            std.time.Timer.start() catch null
        else
            null;

        // Write before read: every rank's band is complete in its own buffer
        // before any rank reads it, and the second rendezvous keeps a peer from
        // starting the next forward into the bands being copied.
        //
        // The band writes are on the compute stream (`forwardHeadBf16` queues
        // the GEMV and the widen-to-f32 on `exec_model.ple.stream`), not on the
        // load session's stream. Syncing the load stream here would let the
        // rendezvous pass before a peer's band is materialised, and the copies
        // below would read the previous forward's bytes. The copies themselves
        // are on the load stream and are awaited after the loop.
        try self.exec_model.ple.stream.synchronize();
        try cluster.barrier.wait();
        for (cluster.peers, 0..) |peer, peer_index| {
            if (peer == self) continue;
            assert(peer.rank == peer_index);
            assert(peer.head_first == peer_index * per_rank);
            for (0..tokens) |token| {
                const offset = @as(u64, @intCast(token)) * row_bytes +
                    @as(u64, peer.head_first) * @sizeOf(f32);
                const source = bufferView(
                    &peer.exec_model.state.logits,
                    offset,
                    band_bytes,
                );
                const destination = bufferView(target, offset, band_bytes);
                try self.session.stream.copy_peer(
                    &destination,
                    &self.session.context,
                    &source,
                    &peer.session.context,
                    band_bytes,
                );
            }
        }
        try self.session.stream.synchronize();
        try cluster.barrier.wait();
        if (audit) {
            const moved: u64 = @as(u64, placement.rank_count - 1) *
                @as(u64, tokens) * band_bytes;
            const elapsed_ns: u64 = if (audit_timer) |*clock| clock.read() else 0;
            const micros: u64 = @max(elapsed_ns / 1000, 1);
            const gigabytes_per_second: f64 = @as(f64, @floatFromInt(moved)) /
                (@as(f64, @floatFromInt(micros)) * 1000.0);
            std.debug.print(
                "head gather: rank {d}, {d} tokens, {d} B from {d} peers in {d} us " ++
                    "({d:.2} GB/s), peers' share of one row {d} B\n",
                .{
                    self.rank,
                    tokens,
                    moved,
                    placement.rank_count - 1,
                    micros,
                    gigabytes_per_second,
                    row_bytes - band_bytes,
                },
            );
        }
    }

    /// Completes the GDN `out_proj`'s row split: the peers' hidden-column bands
    /// copied into this rank's `stream_out`, in place.
    ///
    /// **A concat, not a sum.** Under `DenseMode.tensor_parallel` the walk loads
    /// `hidden / ranks` rows of each layer's `out_proj` on this rank, so
    /// `gdnBlockLoaded` writes that band of every token's row at
    /// `out.first_row` and the residual needs all four. Rank `r`'s band is a
    /// different set of output features, so the exchange moves bytes and
    /// re-adds nothing: the completed row is the single-device one's own
    /// values, which is why the TP4 oracle needs no all-reduce bound.
    ///
    /// This rank's own band is already in `target` - the projection put it
    /// there - so only the other `rank_count - 1` bands move. The exchange
    /// itself is `model/collective.zig`'s, reading each peer's slice **in
    /// place** over P2P: staging a 640-row slice at a 16,384-token chunk would
    /// cost 126 MB per layer, against the ~192 MB such a chunk leaves on the
    /// card in total.
    ///
    /// `INFERNO_HEAD_GATHER_AUDIT=1` prints the gather's own cost, the figure
    /// the fetch accounting's `exposed` term does not carry: a kernel that reads
    /// a peer is wall time `fetch_span_ns` never sees.
    fn gatherDense(
        user: *anyopaque,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        columns: u32,
    ) anyerror!void {
        const self: *Model = @ptrCast(@alignCast(user));
        const cluster = if (self.head_cluster) |*joined| joined else return BindError.MissingTensor;
        assert(tokens > 0);
        assert(columns == self.hidden);
        assert(cluster.peers[self.rank] == self);
        assert(columns % placement.rank_count == 0);
        const slice = columns / placement.rank_count;
        const row_bytes: u64 = @as(u64, tokens) * columns * @sizeOf(f32);
        if (target.bytes < row_bytes) {
            return BindError.OutOfRange;
        } else {
            assert(target.bytes >= row_bytes);
        }
        const audit = std.posix.getenv(head_gather_audit_variable) != null;
        var audit_timer: ?std.time.Timer = if (audit)
            std.time.Timer.start() catch null
        else
            null;

        // Every party's buffer is its own `stream_out`, which holds its band at
        // the same offset this rank's holds its own.
        var parties: [collective.rank_count]collective.Party = undefined;
        for (cluster.peers, 0..) |peer, index| {
            assert(peer.rank == index);
            assert(peer.hidden == columns);
            parties[index] = .{
                .context = &peer.session.context,
                .partial = peer.exec_model.state.stream_out,
            };
        }
        const exchange: collective.Collective = .{
            .parties = parties,
            .rank = self.rank,
            .partial_stream = &self.exec_model.ple.stream,
            .stream = &self.exec_model.ple.stream,
            .barrier = cluster.barrier,
        };
        try exchange.allGatherBands(
            &self.exec_model.glue_kernels,
            target,
            tokens,
            columns,
        );
        if (audit) {
            const moved: u64 = (placement.rank_count - 1) *
                @as(u64, tokens) * slice * @sizeOf(f32);
            const elapsed_ns: u64 = if (audit_timer) |*clock| clock.read() else 0;
            const micros: u64 = @max(elapsed_ns / 1000, 1);
            std.debug.print(
                "dense gather: rank {d}, {d} tokens, {d} B from {d} peers in {d} us " ++
                    "({d:.2} GB/s), band {d} of {d} columns\n",
                .{
                    self.rank,
                    tokens,
                    moved,
                    placement.rank_count - 1,
                    micros,
                    @as(f64, @floatFromInt(moved)) /
                        (@as(f64, @floatFromInt(micros)) * 1000.0),
                    slice,
                    columns,
                },
            );
        }
    }

    /// Fetches the selected experts of this rank's shard into the tier's slots.
    ///
    /// The expert-parallel seam's fetch half. `selected` is a batch of **own**
    /// experts that `exec.moeRoutedSlab` cut from the restricted pair plan, and
    /// the call is the provider's own `prepare` - there is no second fetch
    /// mechanism on the loaded path, only one call site that the cluster hook
    /// makes visible to `exec`.
    fn prepareExperts(
        user: *anyopaque,
        layer: u32,
        selected: []const u32,
    ) anyerror!void {
        const self: *Model = @ptrCast(@alignCast(user));
        assert(selected.len > 0);
        assert(layer < placement.layer_count);
        assert(self.exec_model.state.combine_layout == .expert);

        const provider = self.exec_model.expert_provider orelse
            return BindError.MissingTensor;
        for (selected) |expert| {
            if (expert < placement.experts_per_rank * self.rank or
                expert >= placement.experts_per_rank * (self.rank + 1))
            {
                return BindError.OutOfRange;
            } else {
                assert(expert >= placement.experts_per_rank * self.rank);
                assert(expert < placement.experts_per_rank * (self.rank + 1));
            }
        }
        try provider.prepare(provider.user, layer, selected);
    }

    /// Completes the routed MoE's combine buffer from every rank's own expert
    /// range.
    ///
    /// The rank computed only the experts it owns, each written at its **expert
    /// id** row of `[num_experts][tokens][hidden]`. The ranges are consecutive,
    /// so one copy per peer carries a whole shard, the receiving rank needs no
    /// per-token routing, and the combine then reads any selected expert by id.
    /// The `.slot` layout cannot be gathered this way - a slot is one token's
    /// router position, not an expert - which is why an expert-parallel plan's
    /// layout is `.expert` (`CombineLayout.forMode`).
    ///
    /// The copies are on the compute stream, so the combine that the forward
    /// queues next is ordered behind them without a second fence, and the two
    /// rendezvous are the head gather's: every rank's products are complete
    /// before any peer copies its buffer (write before read), and every peer's
    /// copy is complete before any rank starts the next layer into the same
    /// buffer.
    fn gatherExperts(
        user: *anyopaque,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        hidden: u32,
    ) anyerror!void {
        const self: *Model = @ptrCast(@alignCast(user));
        const cluster = if (self.head_cluster) |*joined| joined else return BindError.MissingTensor;
        assert(tokens > 0);
        assert(hidden > 0);
        assert(cluster.peers[self.rank] == self);
        assert(self.exec_model.state.combine_layout == .expert);

        const per_rank: u64 = placement.experts_per_rank;
        const rank_count: u64 = placement.rank_count;
        const shard_bytes = per_rank * tokens * hidden * @sizeOf(f32);
        if (target.bytes < shard_bytes * rank_count) {
            return BindError.OutOfRange;
        } else {
            assert(target.bytes >= shard_bytes * rank_count);
        }
        // The own shard is already here: the products wrote it. Only the peers'
        // ranges move, and each is one contiguous copy.
        try self.exec_model.ple.stream.synchronize();
        try cluster.barrier.wait();
        for (cluster.peers, 0..) |peer, peer_index| {
            if (peer == self) continue;
            assert(peer.rank == peer_index);
            const offset = @as(u64, peer_index) * shard_bytes;
            const source = bufferView(
                &peer.exec_model.state.moe_expert_out.raw,
                offset,
                shard_bytes,
            );
            const destination = bufferView(target, offset, shard_bytes);
            try self.exec_model.ple.stream.copy_peer(
                &destination,
                &self.session.context,
                &source,
                &peer.session.context,
                shard_bytes,
            );
        }
        try self.exec_model.ple.stream.synchronize();
        try cluster.barrier.wait();
    }

    /// Opens the real PLE layer: proves the checkpoint's own n-gram index is the
    /// derivation, maps the 47.7 GiB table, and builds the forward's PLE block
    /// from the bound views.
    ///
    /// **The table is mapped, never read.** `ple.Table.open` maps the file and
    /// indexes its shards; a forward gathers 16 rows per token through the
    /// mapping (and the pool's `pread`s), so the resident set is the checkpoint
    /// mapping's hot pages, not 47.7 GiB of RAM.
    ///
    /// The head vocabulary is the checkpoint's (three i64 tensors), and the
    /// derivation is the *check* on it: the ids address rows, so a stored table
    /// that disagreed with `ple.deriveHeadTable` would read another row's
    /// bytes, which is a refusal here rather than a number later.
    fn openPle(self: *Model) !void {
        assert(self.forward_ready);
        assert(self.exec_model.config.ngram_size >= 2);

        const manifest_ = &self.plan.loaded.manifest;
        const layer_index = manifest_.text.ple_layer_index;
        if (!self.ple_bindings.complete()) {
            std.debug.print("loaded: PLE layer {d} bound no block\n", .{
                layer_index,
            });
            return BindError.MissingTensor;
        } else {
            assert(self.ple_bindings.complete());
        }
        const payload = manifest_.layers[layer_index].ple orelse
            return BindError.MissingTensor;
        const config = try config_bridge.toRefConfig(&manifest_.text.config);
        const spec = ple.specFromConfig(&config, layer_index);
        try spec.validate();
        const head_table = try self.checkHeadTable(&spec, &payload);
        const shapes = ple.shapesFromConfig(&config);
        try shapes.validate();
        const scale = try self.pinnedScale(&payload);
        const key_proj = self.ple_bindings.key_proj.?;
        const value_proj = self.ple_bindings.value_proj.?;
        if (key_proj.rows != config.hyper_size() or
            value_proj.rows != config.hidden_size or
            key_proj.cols != config.ple_embed_dim)
        {
            return BindError.WrongShape;
        } else {
            assert(key_proj.cols == value_proj.cols);
        }
        const shards = payload.embedding_shards;
        const path = self.plan.loaded.files[shards[0].file_index].path;
        try self.exec_model.openPleLoaded(.{
            .table_path = path,
            .table_prefix = ple.table_prefix,
            .split_parts = config.split_ngram_parts,
            .head_table = head_table,
            .spec = spec,
            .weights = .{
                .key_proj = key_proj.view.pointer,
                .value_proj = value_proj.view.pointer,
                .norm_key = self.ple_bindings.norm_key.?.pointer,
                .norm_query = self.ple_bindings.norm_query.?.pointer,
                .norm_conv = self.ple_bindings.norm_conv.?.pointer,
                .taps = self.ple_bindings.taps.?.pointer,
                .table_format = .e4m3,
                .table_scale = scale,
                .proj_dtype = .bf16,
            },
            .shapes = shapes,
            .capacity_tokens = self.exec_model.state.tokens_max,
        });
        std.debug.print(
            "loaded: PLE layer {d} open: {d} heads, {d} rows per shard, " ++
                "{d} shards, table scale {e:.6}, {d} tokens per call\n",
            .{
                layer_index,
                head_table.head_count,
                self.exec_model.table.rows_per_shard,
                self.exec_model.table.shard_count,
                scale,
                self.exec_model.state.tokens_max,
            },
        );
        assert(self.exec_model.ple_open);
    }

    /// The checkpoint's n-gram index, proven equal to `ple.deriveHeadTable`.
    ///
    /// The three i64 tensors are the model's numbers; the derivation is the
    /// independent one (`kernels/ple.zig`, pinned against the tiny checkpoint by
    /// its own test). They must agree head by head and order by order, because
    /// an offset that differed would gather a neighbouring head's rows.
    fn checkHeadTable(
        self: *Model,
        spec: *const ple.HashSpec,
        payload: *const manifest.Ple,
    ) !ple.HeadTable {
        assert(spec.headCount() == payload.heads_offsets.dims.values[0]);
        assert(spec.ngram_size >= 2);

        const derived = try ple.deriveHeadTable(spec);
        const allocator = std.heap.page_allocator;
        const offsets = try manifest.readI64(
            allocator,
            self.plan.loaded.tensorBytes(payload.heads_offsets),
        );
        defer allocator.free(offsets);
        const sizes = try manifest.readI64(
            allocator,
            self.plan.loaded.tensorBytes(payload.heads_vocab_sizes),
        );
        defer allocator.free(sizes);
        const multipliers = try manifest.readI64(
            allocator,
            self.plan.loaded.tensorBytes(payload.layer_multipliers),
        );
        defer allocator.free(multipliers);
        if (offsets.len != derived.head_count or
            sizes.len != derived.head_count or
            multipliers.len != derived.ngram_size)
        {
            return BindError.WrongShape;
        } else {
            assert(offsets.len == sizes.len);
        }
        for (0..derived.head_count) |head| {
            if (offsets[head] != derived.offsets[head] or
                sizes[head] != derived.sizes[head])
            {
                std.debug.print(
                    "loaded: PLE head {d}: checkpoint [{d}, {d}], " ++
                        "derivation [{d}, {d}]\n",
                    .{
                        head,
                        offsets[head],
                        sizes[head],
                        derived.offsets[head],
                        derived.sizes[head],
                    },
                );
                return BindError.WrongShape;
            } else {
                assert(offsets[head] == derived.offsets[head]);
            }
        }
        for (0..derived.ngram_size) |order| {
            if (multipliers[order] != derived.multipliers[order]) {
                return BindError.WrongShape;
            } else {
                assert(multipliers[order] == derived.multipliers[order]);
            }
        }
        return derived;
    }

    /// The table's one per-tensor scale, widened from the checkpoint's bf16.
    fn pinnedScale(self: *Model, payload: *const manifest.Ple) !f32 {
        assert(!payload.embedding_scale.isEmpty());

        const bytes = self.plan.loaded.tensorBytes(payload.embedding_scale);
        if (bytes.len != bf16_bytes) return BindError.WrongShape;
        var wide: [1]f32 = undefined;
        exec.toF32(wide[0..], bytes);
        // A zero scale would make every gathered row zero and every downstream
        // number finite and meaningless.
        if (!(wide[0] > 0.0)) return BindError.WrongShape;
        return wide[0];
    }

    /// Builds the forward on the bound views: `exec.Model.initLoaded` with the
    /// placement's reserved state region and layer 0's caches.
    ///
    /// The region is the one `weights/shard.zig` reserved — a view into the same
    /// arena, past the weights — so no device memory is allocated here and the
    /// size comes from `mem/placement.zig` alone.
    fn openForward(self: *Model) !void {
        // The final mixer is the last stage's, and every rank holds a head - a
        // vocabulary band on a layer split (`weights/shard.zig`'s
        // `effectiveSharding`) - so a rank without one is a walk that never
        // reached the head. `bind` checked both.
        const shards = self.plan.shards orelse return BindError.NotPlanned;
        assert(self.head != null);
        assert(self.forward_ready == false);

        const rank = &shards.ranks[self.rank];
        const reserved = rank.arena_bytes - rank.state_offset;
        if (reserved == 0 or reserved != rank.reserved_bytes) {
            return BindError.StateNotReserved;
        } else {
            assert(reserved == rank.reserved_bytes);
        }
        // The plan's context is READ, never inferred: it is the number of KV
        // rows the carve will spend and the number the reservation was sized
        // from. A short arena is refused by name, not ground through.
        const context_tokens = self.plan.context_tokens;
        assert(context_tokens > 0);
        try checkStateReservation(rank.kv_bytes, rank.state_bytes, reserved);
        std.debug.print(
            "loaded: plan context {d}; arena carries kv {d} + state {d} = " ++
                "{d} B, {d} B of plannable room free beside it ({d} B reserved " ++
                "from the driver)\n",
            .{
                context_tokens,
                rank.kv_bytes,
                rank.state_bytes,
                reserved,
                rank.placement.capacityBytes() - rank.arena_bytes,
                rank.placement.reserve_bytes,
            },
        );
        // A KV cache is `context_tokens` rows; the model's own position limit is
        // much larger, so the plan's context is the bound a loaded forward may
        // walk, not `max_position_embeddings`.
        assert(context_tokens <=
            self.plan.loaded.manifest.text.config.max_position_embeddings);
        const config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        const tensors = &self.forward_tensors;
        const layers = &self.forward_layers;
        // **Only the layers this rank owns.** A layer split's rank binds 12
        // layers, all whole; every other mode owns the whole schedule. The
        // groups are keyed by the **global** layer index, which is what
        // `exec.forwardLayer` looks up, and `state.scope` below is the same
        // range, so a walk cannot name a layer whose weights are elsewhere.
        const range = ownedLayers(shards.mode, self.rank);
        var layer_count: u32 = 0;
        for (range.first..range.last()) |index| {
            const slot = stagedSlot(@intCast(index)) orelse
                return BindError.WrongShape;
            var count: u32 = 0;
            for (self.layer_tensors[0..self.layer_count]) |tensor| {
                if (tensor.layer == index) {
                    tensors[self.used_tensors + count] = .{
                        .role = @intFromEnum(tensor.role),
                        .kind = tensor.kind,
                        .first_row = @intCast(tensor.first_row),
                        // The forward's views are the typed ones the binder
                        // bound; `tensor.view` is the probe's and is only BF16
                        // for a raw slot, which is why the probe refuses the
                        // converted ones by name.
                        .matrix = try self.forwardWeight(tensor),
                    };
                    count += 1;
                } else {
                    assert(tensor.layer != index);
                }
            }
            // Every layer of the plan binds 22 views, so an empty group is a
            // binding defect and is refused rather than skipped: a walk over
            // 47 layers that silently ran 46 is the failure this whole stage
            // exists to prevent.
            if (count == 0) {
                std.debug.print(
                    "loaded: layer {d} bound no decoder views\n",
                    .{index},
                );
                return BindError.MissingTensor;
            } else {
                assert(count > 0);
            }
            layers[layer_count] = .{
                .index = @intCast(index),
                .tensors = tensors[self.used_tensors..][0..count],
                .params = self.layer_params[slot],
            };
            assert(layers[layer_count].tensors.len == count);
            layer_count += 1;
            self.used_tensors += count;
        }
        if (layer_count != range.count) {
            std.debug.print(
                "loaded: the forward groups {d} layers of this rank's {d}\n",
                .{ layer_count, range.count },
            );
            return BindError.WrongShape;
        } else {
            assert(layer_count == range.count);
        }
        // The tail is the last stage's; a stage without it walks its own layers
        // and hands the residual on, so the mixer and the head are simply absent
        // rather than bound to something else.
        const mixer: ?exec.LoadedMixer = if (self.mixer_views.complete()) .{
            .norm = self.mixer_views.norm.?,
            .mix_down = self.mixer_views.mix_down.?,
            .mix_up = self.mixer_views.mix_up.?,
        } else null;
        const draft: ?exec.LoadedDraft = try draftLoaded(self);
        const loaded = exec.Loaded{
            .embed = self.embed,
            .head = self.head,
            .head_first = self.head_first,
            .layers = layers[0..layer_count],
            .mixer = mixer,
            .draft = draft,
            .hidden = self.hidden,
            .vocab = self.vocab,
        };
        // The deployment decides the combine layout, and it is the plan's own
        // mode: a replica plan holds every non-expert tensor whole on this rank,
        // so no peer exchange is needed and the routed products are addressed by
        // router slot. An expert-parallel plan addresses them by expert id.
        const combine_layout =
            placement.CombineLayout.forMode(shards.mode);
        const bounds = try forwardBounds(self.plan, self.rank);
        try self.exec_model.initLoaded(
            std.heap.page_allocator,
            config,
            self.session,
            loaded,
            self.plan.context_tokens,
            bounds.walk_tokens,
            bounds.chunk_tokens,
            combine_layout,
            viewOf(self.arena, rank.state_offset, reserved),
            // The layers this rank's caches are carved for, which is exactly
            // what its reservation was sized from (`placement.kvBytesPerRankFor`
            // and `stateBytesPerRankFor`: a 12-layer stage is 3 indexers and 9
            // GDN recurrent states, against the whole schedule's 12 and 36).
            // **Why a contiguous range:** the placement reserves KV and state as
            // a contiguous tail of the arena and the carve spends it in plan
            // order, so the scope must be the same half-open interval. Run 1 is
            // empty here, so the set is that interval and nothing else.
            .{ .set = placement.layerSetOf(range) },
            // The hop ring the reservation paid for. The state must be carved for
            // the same depth the gates run at, because the slot index is one
            // arithmetic on both sides of every edge.
            rank.placement.hop_depth,
            // The bytes the plan kept off this card for the driver and the CUDA
            // runtime, so the carve line can state the card's headroom beside
            // the reservation's own fullness.
            rank.placement.reserve_bytes,
        );
        // The one place the model learns which rank it is, **after**
        // `initLoaded` has assigned the whole model (an assignment before it is
        // overwritten by that `self.* = Model{...}`, which is how the first arm
        // printed four ranks all labelled 0). The per-layer and per-family cost
        // tables print it; a layer split's four models then print four.
        self.exec_model.rank = self.rank;
        self.forward_ready = true;
        assert(self.exec_model.state.scope.set.isSingleRun(range));
        assert(self.exec_model.state.scope.set.runs[1].count == 0);
    }

    /// Frees the buffers and the kernel module. The arena belongs to the load
    /// session and is not touched here.
    pub fn deinit(self: *Model) void {
        assert(self.session.arena != null);
        // Every rank of every mode binds a head: whole on the replica shapes
        // and a vocabulary band on a layer split and a TP arena.
        assert(self.head != null);

        // The verify route union is a property of the whole stream, so its
        // per-layer table prints once, here; `INFERNO_ROUTE_STATS` gates it.
        self.exec_model.printRouteUnionFinal();

        // Leave the process-wide rendezvous before freeing anything: a model
        // that was connected is one of the cluster's four members, and the
        // last one out clears the membership so a later cluster can form. A
        // layer split's pipeline edges are the same rule on their own gates.
        if (self.stage_cluster != null) {
            // A rank that leaves with a slice in flight would strand its
            // neighbours on a gate that can never advance: the pipeline is only
            // ever torn down once every hop it issued has been copied.
            for (&stage_gates) |*gate| assert(gate.quiescent());
            assert(stage_cluster_joined > 0);
            stage_cluster_joined -= 1;
            if (stage_cluster_joined == 0) {
                stage_cluster_peers = null;
            } else {
                assert(stage_cluster_peers != null);
            }
            self.exec_model.stage = null;
            self.closeHopOverlap();
            self.stage_cluster = null;
        } else {
            assert(self.stage_cluster == null);
        }
        if (self.head_cluster != null) {
            assert(head_cluster_joined > 0);
            head_cluster_joined -= 1;
            if (head_cluster_joined == 0) {
                head_cluster_peers = null;
            } else {
                assert(head_cluster_peers != null);
            }
            self.head_cluster = null;
        } else {
            assert(self.head_cluster == null);
        }

        // A sequence's cell must not resolve to a model whose arena is gone.
        // Its handles answer `model_closed` from here on.
        orphanSequences(self);
        // Checkpoint handles belong to this model's reserve and to the live
        // buffers its shadows mirror: orphan them, then free the reserve,
        // before `exec_model.deinit` hands those buffers back.
        checkpoint.orphan(&self.exec_model);
        self.checkpoints.close();
        // The verify's per-row points borrow the live buffers and own their
        // region: freed here, before `exec_model.deinit` hands those buffers
        // back.
        if (self.row_points) |*points| {
            points.deinit();
            self.row_points = null;
        } else {
            assert(self.row_points == null);
        }
        // The route-speculative step's restore point borrows the same live
        // buffers and its region is freed here, before `exec_model.deinit`.
        self.releaseRoutePoints();
        if (self.tier_ready) {
            self.tier_ready = false;
            if (self.forward_provider) |*provider| {
                provider.deinit();
                self.forward_provider = null;
                self.exec_model.expert_provider = null;
            } else {
                assert(self.forward_provider == null);
            }
            if (self.tier) |*tier| {
                tier.deinit(std.heap.page_allocator);
            } else {
                assert(self.tier == null);
            }
            self.tier = null;
            if (self.tier_pool) |*pool| {
                pool.free();
                self.tier_pool = null;
            } else {
                assert(self.tier_pool == null);
            }
            if (self.eviction_weight) |weight| {
                std.heap.page_allocator.free(weight);
                self.eviction_weight = null;
            } else {
                assert(self.eviction_weight == null);
            }
            if (self.slab_index) |index| {
                index.deinit(std.heap.page_allocator);
                self.slab_index = null;
            } else {
                assert(self.slab_index == null);
            }
        } else {
            assert(self.tier == null);
            assert(self.forward_provider == null);
            assert(self.tier_pool == null);
            assert(self.slab_index == null);
        }
        if (self.forward_ready) {
            self.forward_ready = false;
            self.exec_model.deinit();
        } else {
            assert(!self.forward_ready);
        }
        self.release();
        self.head = null;
    }

    /// Walks the manifest and binds every tensor the real path reads, asserting
    /// that each visit is the extent at the same position.
    fn bind(self: *Model, extents: []const shard.Extent) !void {
        assert(extents.len > 0);
        assert(self.vocab > 0);

        const shards = self.plan.shards orelse return BindError.NotPlanned;
        var binder = Binder{
            .model = self,
            .extents = extents,
            .hot = shards.ranks[self.rank].hot,
            .mode = shards.mode,
        };
        try shard.walkRank(
            &self.plan.loaded.manifest,
            self.rank,
            shards.mode,
            shards.mtp,
            binder.sink(),
        );
        if (binder.next != extents.len) {
            std.debug.print(
                "loaded: the walk visited {d} copied tensors, the plan " ++
                    "named {d}\n",
                .{ binder.next, extents.len },
            );
            return BindError.OffsetMismatch;
        } else {
            assert(binder.next == extents.len);
        }
        if (self.embed.len == 0) {
            return BindError.MissingTensor;
        } else {
            assert(self.embed.len > 0);
        }
        // **The mixer is the last stage's; the head is a band on every rank.**
        // A layer split emits the final mixer on the rank that owns the last
        // layers, so every other stage binds none of it and would fail a check
        // that required it (`DESIGN-layer-split.md` §2.2 item 2); the head's
        // rows are a quarter per rank there, because decode reads them once per
        // token (`weights/shard.zig`'s `effectiveSharding`). So the mixer and
        // the head are no longer present-or-absent together, and the head is
        // required on every rank of every mode.
        const tail = rankOwnsTail(shards.mode, self.rank);
        if (self.mixer_views.complete() != tail) {
            std.debug.print(
                "loaded: rank {d} bound {d} of the mixer's three tensors, " ++
                    "where {s} stage is the {s}\n",
                .{
                    self.rank,
                    @intFromBool(self.mixer_views.norm != null) +
                        @intFromBool(self.mixer_views.mix_down != null) +
                        @intFromBool(self.mixer_views.mix_up != null),
                    shards.mode.label(),
                    if (tail) "last" else "not the last",
                },
            );
            return BindError.MissingTensor;
        } else {
            assert(self.mixer_views.complete() == tail);
        }
        if (self.head != null) {
            const head = self.head.?;
            head.check();
            assert(self.head_first + head.rows() <= self.vocab);
            // A band in the two modes that split the vocabulary, the whole
            // table in the replica shapes.
            const split_head = shards.mode == .tensor_parallel or
                shards.mode == .layer_split;
            if (head.rows() != (if (split_head)
                self.vocab / placement.rank_count
            else
                self.vocab))
            {
                return BindError.WrongShape;
            } else {
                assert(head.rows() > 0);
            }
        } else {
            std.debug.print(
                "loaded: rank {d} bound no head in {s} mode\n",
                .{ self.rank, shards.mode.label() },
            );
            return BindError.MissingTensor;
        }
        // Every layer of the **scope** binds 22 views, so the count is the
        // layers this rank owns times that - 1,056 for the whole model, 264 for
        // a 12-layer stage. An empty group is a binding defect and is refused
        // rather than skipped: a walk over 47 layers that silently ran 46 is the
        // failure this whole stage exists to prevent.
        const expected = ownedLayers(shards.mode, self.rank).count *
            tensors_per_layer_max;
        if (self.layer_count != expected) {
            std.debug.print(
                "loaded: bound {d} decoder-layer views of the {d} this rank's layers hold\n",
                .{ self.layer_count, expected },
            );
            return BindError.MissingTensor;
        } else {
            assert(self.layer_count == expected);
        }
    }

    /// The forward's typed view of one bound tensor: the tag is the slot's own
    /// mode, and each dtype's ranges are its own byte counts. The binder built
    /// `tensor.view` from the same mode, so this is a re-statement of one fact
    /// rather than a second opinion about it.
    fn forwardWeight(self: *Model, tensor: LayerTensor) !exec.Weight {
        assert(self.hidden > 0);
        assert(tensor.rows > 0);
        assert(tensor.cols > 0);
        assert(tensor.view.pointer != 0);

        const rows: u64 = tensor.rows;
        const codes = rows * tensor.cols;
        return switch (tensor.mode) {
            .raw => .{ .bf16 = .{
                .data = tensor.view,
                .rows = tensor.rows,
                .cols = tensor.cols,
            } },
            .e4m3 => blk: {
                const scales = rows * @sizeOf(f32);
                if (tensor.view.bytes != codes + scales) {
                    return BindError.WrongShape;
                } else {
                    assert(tensor.view.bytes == codes + scales);
                }
                // The scales are read as f32 by the kernel, so their offset
                // has to be one: every converted tensor's row is a whole number
                // of f32s, and this states it rather than assuming it.
                assert(codes % @sizeOf(f32) == 0);
                break :blk .{ .fp8 = .{
                    .codes = .{
                        .pointer = tensor.view.pointer,
                        .bytes = codes,
                    },
                    .scales = .{
                        .pointer = tensor.view.pointer + codes,
                        .bytes = scales,
                    },
                    .rows = tensor.rows,
                    .cols = tensor.cols,
                } };
            },
            .q8 => blk: {
                const blocks = rows * dense_int8.blocksPerRow(tensor.cols);
                // `dense_int8.scaleBytes`: an f32 a block in the shipped layout,
                // an f16 one under `INFERNO_Q8_SCALES_F16` - the same width the
                // placement sized the slot and the copy filled it at.
                const scales = blocks * dense_int8.scaleBytes();
                if (tensor.view.bytes != codes + scales) {
                    return BindError.WrongShape;
                } else {
                    assert(tensor.view.bytes == codes + scales);
                }
                assert(codes % @sizeOf(f32) == 0);
                break :blk .{ .q8 = .{
                    .codes = .{
                        .pointer = tensor.view.pointer,
                        .bytes = codes,
                    },
                    .scales = .{
                        .pointer = tensor.view.pointer + codes,
                        .bytes = scales,
                    },
                    .rows = tensor.rows,
                    .cols = tensor.cols,
                } };
            },
            .hc8 => blk: {
                const blocks = rows * hyper_hc8.blocksPerRow(tensor.cols);
                const scales = blocks * hyper_hc8.scale_bytes;
                if (tensor.view.bytes != codes + scales) {
                    return BindError.WrongShape;
                } else {
                    assert(tensor.view.bytes == codes + scales);
                }
                // The scales are fp16, so their offset is two-byte aligned and
                // a code region that is not would misalign the fp16 reads.
                assert(codes % hyper_hc8.scale_bytes == 0);
                break :blk .{ .hc8 = .{
                    .codes = .{
                        .pointer = tensor.view.pointer,
                        .bytes = codes,
                    },
                    .scales = .{
                        .pointer = tensor.view.pointer + codes,
                        .bytes = scales,
                    },
                    .rows = tensor.rows,
                    .cols = tensor.cols,
                } };
            },
        };
    }

    /// The one-row buffers the head and the layer probe share, sized for the
    /// widest view either of them reads, and the BF16 head that owns them.
    fn allocate(self: *Model) !void {
        assert(self.hidden > 0);

        // The head scratch is the head's and the layer probe's: a layer split's
        // interior stage has neither, so its widest rows and columns are its own
        // layers' and the scratch starts from zero rather than from a `lm_head`
        // it does not hold.
        var rows_max: u32 = 0;
        if (self.head) |head| rows_max = head.rows();
        var cols_max = self.hidden;
        for (self.layer_tensors[0..self.layer_count]) |tensor| {
            rows_max = @max(rows_max, tensor.rows);
            cols_max = @max(cols_max, tensor.cols);
        }
        self.head_scratch = exec.Head.init(
            &self.session.stream,
            cols_max,
            rows_max,
        ) catch |err| return headError(err);
        if (self.head) |head| {
            assert(self.head_scratch.?.rows_max >= head.rows());
        } else {
            assert(self.head == null);
        }
        assert(self.head_scratch.?.cols_max >= self.hidden);
        assert(self.head_scratch.?.rows_max > 0);
    }

    /// One head-only pass: gather every id's embedding row, project it through
    /// this rank's `lm_head` slice, and write the logits as f32.
    ///
    /// The arithmetic is `exec.Head`'s, not this file's: the executor owns the
    /// head, and this module only binds the view it reads.
    ///
    /// `out` is `[ids.len][head.rows]` row-major: token `t`'s logits for
    /// vocabulary rows `head_first .. head_first + head.rows`.
    pub fn runHead(
        self: *Model,
        ids: []const u32,
        out: []f32,
        stats: *Stats,
    ) !void {
        const head = self.head orelse return BindError.MissingTensor;
        assert(ids.len > 0);
        assert(out.len >= ids.len * head.rows());

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        var measured = exec.HeadStats{};
        self.exec_model.runHeadOnly(ids, out, &measured) catch |err| {
            return headError(err);
        };
        stats.* = .{
            .rank = self.rank,
            .device_index = self.session.device_index,
            .tokens = @intCast(ids.len),
            .rows = head.rows(),
            .vocab = self.vocab,
            .hidden = self.hidden,
            .first_row = self.head_first,
            .padding = 0,
            .embed_bytes = measured.embed_bytes,
            .head_bytes = measured.head_bytes,
            .head_row_bytes = measured.head_row_bytes,
            .elapsed_ns = measured.elapsed_ns,
        };
        assert(stats.tokens == ids.len);
        assert(stats.rows == head.rows());
    }

    /// Widens one bound view out of the mapping into a new f32 device buffer —
    /// once, at bind, never per forward. The bytes are the *view's* rows, which
    /// for a replicated tensor is the whole thing.
    fn widenView(self: *Model, tensor: LayerTensor) !cuda_context.DeviceBuffer {
        assert(tensor.rows > 0);
        assert(tensor.view.bytes % bf16_bytes == 0);

        const bytes = tensor.view.bytes;
        const values: usize = @intCast(bytes / bf16_bytes);
        const f32_bytes: u64 = @intCast(values * @sizeOf(f32));
        assert(values > 0);
        const allocator = std.heap.page_allocator;
        const host = allocator.alloc(f32, values) catch
            return BindError.OutOfMemory;
        defer allocator.free(host);
        exec.toF32(host, try self.mappingRows(tensor));
        const device_bytes = (f32_bytes + 4095) / 4096 * 4096;
        const wide = cuda_context.DeviceBuffer.allocate(device_bytes) catch
            return BindError.Driver;
        errdefer wide.free();
        const pinned = cuda_context.PinnedHostBuffer.allocate(device_bytes) catch
            return BindError.Driver;
        defer pinned.free();
        @memcpy(pinned.slice()[0..f32_bytes], std.mem.sliceAsBytes(host));
        self.session.stream.copy_h_to_d(&wide, &pinned, f32_bytes) catch
            return BindError.Driver;
        self.session.stream.synchronize() catch return BindError.Driver;
        assert(wide.bytes >= f32_bytes);
        return wide;
    }

    /// Widens one parameter view out of the mapping into a new f32 device
    /// buffer — once, at bind, never per forward. `tensor` is the view the
    /// loader's extents placed (its rows out of the mapping bytes); `kind`
    /// names which of the block's parameters it is.
    fn widenParam(
        self: *Model,
        slot: usize,
        kind: exec.LoadedKind,
        tensor: LayerTensor,
    ) !void {
        assert(slot < placement.layer_count);
        return self.widenParamInto(&self.layer_params[slot], kind, tensor);
    }

    /// `widenParam` into any parameter set: a decoder layer's (`layer_params`,
    /// by staged slot) or the draft module's (`draft_bindings.params`, which has
    /// no slot).
    fn widenParamInto(
        self: *Model,
        params: *exec.LoadedParams,
        kind: exec.LoadedKind,
        tensor: LayerTensor,
    ) !void {
        assert(kind != .other);

        const wide = try self.widenVector(tensor);
        switch (kind) {
            .conv => params.conv = wide,
            .norm => params.norm = wide,
            .a_log => params.a_log = wide,
            .dt_bias => params.dt_bias = wide,
            .shared_gate_logit => params.shared_gate = wide,
            .index_q_norm => params.index_q_norm = wide,
            .index_k_norm => params.index_k_norm = wide,
            else => {
                wide.free();
                return BindError.WrongShape;
            },
        }
    }

    /// Widens one bf16 vector to f32 in its own device buffer. The decoder
    /// blocks' parameter vectors land in a `LoadedParams`
    /// (`widenParamInto`); the draft module's two pre-norm weights have no
    /// slot and take the buffer directly.
    fn widenVector(self: *Model, tensor: LayerTensor) !cuda_context.DeviceBuffer {
        assert(tensor.view.bytes % bf16_bytes == 0);

        const bytes = tensor.view.bytes;
        const values: usize = @intCast(bytes / bf16_bytes);
        const f32_bytes: u64 = @intCast(values * @sizeOf(f32));
        assert(values > 0);
        const allocator = std.heap.page_allocator;
        const host = allocator.alloc(f32, values) catch
            return BindError.OutOfMemory;
        defer allocator.free(host);
        exec.toF32(host, try self.mappingRows(tensor));
        // The device allocation (and the pinned window) round up to whole
        // pages; the upload is the widened values, not the rounding.
        const device_bytes = (f32_bytes + 4095) / 4096 * 4096;
        const wide = cuda_context.DeviceBuffer.allocate(device_bytes) catch
            return BindError.Driver;
        errdefer wide.free();
        const pinned = cuda_context.PinnedHostBuffer.allocate(device_bytes) catch
            return BindError.Driver;
        defer pinned.free();
        @memcpy(pinned.slice()[0..f32_bytes], std.mem.sliceAsBytes(host));
        self.session.stream.copy_h_to_d(&wide, &pinned, f32_bytes) catch
            return BindError.Driver;
        self.session.stream.synchronize() catch return BindError.Driver;
        return wide;
    }

    /// Widens a `[values]`-long bf16 vector and repeats it `groups` times: the
    /// weight layout `ew_rmsnorm_grouped` reads (`weight[within * group + i]`).
    /// The checkpoint stores one copy per norm, the kernel needs one per head,
    /// and this is where the two spellings meet, once, off the hot path.
    fn widenTiled(
        self: *Model,
        slot: usize,
        kind: exec.LoadedKind,
        tensor: LayerTensor,
        groups: u32,
    ) !void {
        assert(slot < placement.layer_count);
        return self.widenTiledInto(&self.layer_params[slot], kind, tensor, groups);
    }

    /// `widenTiled` into any parameter set; see `widenParamInto`.
    fn widenTiledInto(
        self: *Model,
        params: *exec.LoadedParams,
        kind: exec.LoadedKind,
        tensor: LayerTensor,
        groups: u32,
    ) !void {
        assert(kind != .other);
        assert(groups > 0);

        const rows = try self.mappingRows(tensor);
        const values: usize = @intCast(rows.len / bf16_bytes);
        if (values == 0 or values * groups > std.math.maxInt(u32)) {
            return BindError.WrongShape;
        } else {
            assert(values > 0);
        }
        const allocator = std.heap.page_allocator;
        const host = allocator.alloc(f32, values * groups) catch
            return BindError.OutOfMemory;
        defer allocator.free(host);
        exec.toF32(host[0..values], rows);
        for (1..groups) |group| {
            @memcpy(host[group * values ..][0..values], host[0..values]);
        }
        const f32_bytes: u64 = @intCast(host.len * @sizeOf(f32));
        const device_bytes = (f32_bytes + 4095) / 4096 * 4096;
        const wide = cuda_context.DeviceBuffer.allocate(device_bytes) catch
            return BindError.Driver;
        errdefer wide.free();
        const pinned = cuda_context.PinnedHostBuffer.allocate(device_bytes) catch
            return BindError.Driver;
        defer pinned.free();
        @memcpy(pinned.slice()[0..f32_bytes], std.mem.sliceAsBytes(host));
        self.session.stream.copy_h_to_d(&wide, &pinned, f32_bytes) catch
            return BindError.Driver;
        self.session.stream.synchronize() catch return BindError.Driver;
        switch (kind) {
            .attn_q_norm => params.q_norm = wide,
            .attn_k_norm => params.k_norm = wide,
            else => return BindError.WrongShape,
        }
        assert(params.q_norm != null or params.k_norm != null);
    }

    /// Runs the staged GatedDeltaNet block — layer 0 today — over `ids`'s
    /// embedding rows and reports the block's output against the fp32 oracle.
    ///
    /// The block runs inside `exec.Model` (`runLoadedBlock`): the four input
    /// projections and the output projection are `gemv_bf16` over the bound
    /// views, and the conv, chunked UT-scan and gated norm are the same kernels
    /// `forwardLayer` calls. The oracle is `ref/gdn.forward` with the nine
    /// tensors widened out of the *same* checkpoint bytes, and the input is the
    /// embedding rows widened out of the same table bytes the block gathered.
    ///
    /// `out` is `[ids.len][rows]` f32 row-major, this rank's `out_proj` rows;
    /// `rows` is in the report and may not be computed by the caller.
    pub fn runGdnBlock(
        self: *Model,
        layer: u32,
        ids: []const u32,
        out: []f32,
        report: *BlockReport,
    ) !void {
        assert(ids.len > 0);
        assert(out.len >= ids.len);

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        const rows = try self.blockRows(layer);
        const tokens: u32 = @intCast(ids.len);
        if (out.len < ids.len * rows) {
            return BindError.OutOfRange;
        } else {
            assert(out.len >= ids.len * rows);
        }
        var stats = exec.Model.BlockStats{};
        self.exec_model.runLoadedBlock(layer, ids, out, &stats) catch |err| {
            std.debug.print(
                "loaded: gdn block: {s}\n",
                .{@errorName(err)},
            );
            return BindError.Kernel;
        };
        if (stats.rows != rows or stats.tokens != tokens) {
            return BindError.WrongShape;
        } else {
            assert(stats.rows == rows);
        }
        const measured = out[0 .. ids.len * rows];
        const elapsed = stats.elapsed_ns;
        report.* = .{
            .layer = layer,
            .tokens = stats.tokens,
            .rows = rows,
            .first_row = stats.first_row,
            .finite = @intFromBool(allFinite(measured)),
            .padding = 0,
            .rel_rms = try self.blockRelRms(layer, ids, measured),
            .elapsed_ns = elapsed,
        };
        assert(report.layer == layer);
    }

    /// The `out_proj` rows this rank holds for `layer`: the width of the block's
    /// output, read from the bound view rather than computed by a caller.
    pub fn blockRows(self: *Model, layer: u32) !u32 {
        assert(layer < 64);

        for (self.layer_tensors[0..self.layer_count]) |tensor| {
            if (tensor.layer == layer and tensor.kind == .out_proj) {
                assert(tensor.rows > 0);
                return tensor.rows;
            } else {
                assert(tensor.layer != layer or tensor.kind != .out_proj);
            }
        }
        return BindError.MissingTensor;
    }

    /// First column of the hidden stream this rank's `out_proj` slice covers.
    fn firstRow(self: *Model, layer: u32) !u32 {
        assert(layer < 64);

        for (self.layer_tensors[0..self.layer_count]) |tensor| {
            if (tensor.layer == layer and tensor.kind == .out_proj) {
                return @intCast(tensor.first_row);
            } else {
                assert(tensor.layer != layer or tensor.kind != .out_proj);
            }
        }
        return BindError.MissingTensor;
    }

    /// The block's relative RMS against the oracle over the same bytes: reported,
    /// never gated.
    fn blockRelRms(
        self: *Model,
        layer: u32,
        ids: []const u32,
        measured: []const f32,
    ) !f64 {
        assert(layer < 64);
        assert(ids.len > 0);

        const allocator = std.heap.page_allocator;
        const oracle = allocator.alloc(f32, measured.len) catch
            return BindError.OutOfMemory;
        defer allocator.free(oracle);
        try self.gdnOracleValues(layer, ids, oracle);
        return relativeRms(measured, oracle);
    }

    /// Runs the phases around a staged layer's block, in one forward's order,
    /// and measures each against its fp32 oracle: embed -> hyperMix(attn) ->
    /// GDN block -> inject -> hyperMix(mlp) -> MoE router + shared expert.
    ///
    /// Every one of them runs inside `exec.Model` over the loaded views
    /// (`runLoadedEmbed`, `runLoadedMix`, `runLoadedBlock`, `runLoadedInject`,
    /// `runLoadedMoeShared`): this method orchestrates and compares, it computes
    /// no product of its own (target state invariant 1). Each phase's oracle is
    /// `ref/hc.forward` or `ref/moe`'s route, fed the same checkpoint bytes
    /// widened to f32 and the *device's own* input for that phase — so a
    /// difference localises to the phase rather than to cumulative drift. The
    /// block is not one of them: it is fed its embedding rows here only to have
    /// something to inject, and `runGdnBlock` measures it against
    /// `ref/gdn.forward` on its own.
    ///
    /// Still missing, named: the routed NVFP4 experts through the hot/cold
    /// tier. The shared expert is whole (gate/up, silu, down, gate), but no
    /// routed sum exists and the block's output is not written to `stream_out`,
    /// so `forwardLayers` still refuses the loaded path.
    pub fn runPhases(
        self: *Model,
        layer: u32,
        ids: []const u32,
        report: *PhaseReport,
    ) !void {
        assert(ids.len > 0);
        assert(layer < 64);

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        const tokens: u32 = @intCast(ids.len);
        const rows: u32 = try self.blockRows(layer);
        const first_row: u32 = try self.firstRow(layer);
        const hidden: usize = self.hidden;
        // The block's caches start where the oracle's state starts: zeroed. A
        // second pass over the same model would otherwise run the block on the
        // first pass's conv history and recurrent state, and every phase
        // downstream of the block — the injected residual, the MLP mix, the
        // router — is a function of the block's output and would be compared
        // against an oracle fed a different state.
        if (self.exec_model.plan.layer(layer).kind != .linear_attention) {
            return BindError.WrongShape;
        } else {
            assert(self.exec_model.plan.layer(layer).kind == .linear_attention);
        }
        try self.exec_model.resetBlockState(layer);
        const streams: usize = @intCast(self.exec_model.config.hc_count);
        const experts: usize = @intCast(self.exec_model.config.num_experts);
        var timer = try std.time.Timer.start();
        const allocator = std.heap.page_allocator;
        var scratch = try PhaseScratch.init(
            allocator,
            tokens,
            hidden,
            rows,
            streams,
            experts,
        );
        defer scratch.deinit(allocator);

        try self.exec_model.runLoadedEmbed(ids);
        try self.download(&self.exec_model.state.hyper, scratch.hyper_before);
        // The attention block's mix, over the embedding residual.
        try self.exec_model.runLoadedMix(layer, .attn, tokens);
        try self.download(&self.exec_model.state.mixed, scratch.mixed);
        try self.download(&self.exec_model.state.injection, scratch.injection);
        const hc_attn = try self.hcOracle(.attn, layer, tokens, scratch.hyper_before);
        defer hc_attn.deinit();
        const mixed_error = relativeRms(scratch.mixed, hc_attn.mixed);
        const injection_error = relativeRms(scratch.injection, hc_attn.injection);
        // The block, then the injection of its output into the residual.
        try self.exec_model.runLoadedBlock(layer, ids, scratch.block, &scratch.stats);
        try self.exec_model.runLoadedInject(layer, .attn, tokens);
        try self.download(&self.exec_model.state.hyper, scratch.hyper_after);
        const injected_error = relativeRms(
            injectionIncrement(scratch.hyper_after, scratch.hyper_before, scratch.increment, tokens, hidden, streams, first_row, rows),
            try self.incrementOracle(&scratch, hc_attn.injection),
        );
        // The MLP block's mix, over the residual the injection produced.
        try self.exec_model.runLoadedMix(layer, .mlp, tokens);
        try self.download(&self.exec_model.state.stream_in.raw, scratch.mixed);
        const hc_mlp = try self.hcOracle(.mlp, layer, tokens, scratch.hyper_after);
        defer hc_mlp.deinit();
        const mlp_error = relativeRms(scratch.mixed, hc_mlp.mixed);
        // The MoE block's router and its **whole** shared expert: gate/up over
        // all 640 intermediate columns, silu, down, and the sigmoid gate. Each
        // projection is measured against `ref/moe.forward_shared` over the same
        // widened bytes; the routed experts are the next lane and are absent.
        try self.exec_model.runLoadedMoeShared(layer, tokens);
        try self.download(&self.exec_model.state.moe_logits, scratch.logits);
        const router_oracle = try self.routerOracle(tokens, scratch.mixed);
        defer router_oracle.deinit();
        const router_error = relativeRms(scratch.logits, router_oracle.logits);
        var shared_errors = try self.measureShared(tokens, scratch.mixed);
        defer shared_errors.deinit();
        report.* = .{
            .layer = layer,
            .tokens = tokens,
            .rows = rows,
            .first_row = first_row,
            .hidden = @intCast(hidden),
            .finite = @intFromBool(allFinite(scratch.mixed)) |
                (@as(u32, @intFromBool(allFinite(scratch.injection))) << 1) |
                (@as(u32, @intFromBool(allFinite(scratch.increment))) << 2) |
                (@as(u32, @intFromBool(allFinite(scratch.mixed))) << 3) |
                (@as(u32, @intFromBool(allFinite(scratch.logits))) << 4) |
                (@as(u32, @intFromBool(shared_errors.finite)) << 5),
            .padding = 0,
            .mixed_rel_rms = mixed_error,
            .injection_rel_rms = injection_error,
            .injected_rel_rms = injected_error,
            .mlp_mixed_rel_rms = mlp_error,
            .router_rel_rms = router_error,
            .shared_gate_rel_rms = shared_errors.gate,
            .shared_up_rel_rms = shared_errors.up,
            .shared_act_rel_rms = shared_errors.act,
            .shared_down_rel_rms = shared_errors.down,
            .shared_rel_rms = shared_errors.gated,
            .elapsed_ns = timer.read(),
        };
        assert(report.layer == layer);
        assert(report.rows == rows);
    }

    /// The **whole model's** expert tier, opened on first use: one address
    /// space over every (layer, expert) this deployment owns, so a fetch can
    /// never resolve to another layer's slab.
    ///
    /// **What this is, and is not.** The hot slabs are the load arena's own —
    /// the plan kept `hot_slab_count` of this rank's 128-experts-per-layer
    /// shard, layer-major — and they are read in place, with no copy and no
    /// host slot. Every other address is **cold** and is assembled from the
    /// checkpoint mapping on demand into the tier's rotating pinned bounce
    /// (`fillTierSlab`): one 2.6 MB memcpy of twelve tensors per fetched slab,
    /// then the device copy. Nothing cold is pinned, so the resident set of the
    /// cold side is the page cache's — the same property the 47.7 GiB PLE table
    /// relies on — and `tier_bytes` of pinned host memory is not allocated by
    /// this path at all.
    ///
    /// **Why the address space is a parameter and not 6,144.** The plan's slab
    /// space is `layer_count * experts_per_rank` = 48 x 128: the EP=4 shard.
    /// The single-device replica shape routes top-10 over *every* expert of a
    /// layer, so it owns 512 per layer and its space is 48 x 512 = 24,576.
    /// Both come from `mem/placement.zig`; hardcoding either would make one
    /// deployment work and the other read the wrong layer's bytes.
    ///
    /// The fetch pool is the workspace beside the arena — `workspace_bytes` of
    /// the placement, which is 52 MiB because it also carries this block's
    /// staging and the driver's own allocation granularity; the plan's
    /// measured modules term is paid before it, so the free VRAM found here is
    /// the workspace itself. At the shipped 2,768,896 B stride that is 19 slabs
    /// of room, and the pool is capped at one token's route
    /// (`num_experts_per_tok` = 10). The tier never allocates a second weight
    /// arena: `initOnArena` borrows both device regions and owns no host tier.
    fn openTier(self: *Model) !void {
        assert(self.forward_ready);
        assert(!self.tier_ready);

        const shards = self.plan.shards orelse return BindError.NotPlanned;
        const rank = &shards.ranks[self.rank];
        // The layers this rank's slab index covers: **the whole model for every
        // mode but the layer split**, whose tier is addressed by a local layer
        // number inside its own range. Getting this wrong is silent and fatal -
        // a 12-layer index answering for layer 47 trips the index's own bound
        // assert in a replica run that has nothing to do with layer splits,
        // which is how it was found.
        const range = if (shards.mode == .layer_split)
            placement.layersOf(self.rank)
        else
            placement.whole_range;
        const hot = rank.placement.hot_slab_count;
        const residency = rank.hot;
        // The plan's count and the map are the same number stated twice, and
        // only the plan's sizes the arena: a map that disagrees would admit a
        // different number of slabs than the hot region holds.
        assert(residency.count() == hot);
        if (hot == 0) {
            std.debug.print("loaded: the plan kept no slab on the device\n", .{});
            return BindError.OutOfRange;
        } else {
            assert(hot > 0);
        }
        const stride = shards.slab_stride_bytes;
        // The chunk this deployment will prefill at, and the ring depth the
        // prefetch asks for at that chunk (`INFERNO_PREFETCH_RING`). Both are
        // read here because the depth is a function of the chunk, and a
        // refusal is a refusal: a malformed depth is never the shipped path.
        const chunk_tokens: u32 = self.exec_model.chunk_tokens;
        // **The stream is the other answer to "what supplies the walk"**, and
        // asking for both is refused: the ring prefetches part of a route into a
        // pool the swap set keeps choosing, and the stream replaces the choice
        // entirely. A deployment that set both would be reporting a mechanism
        // nobody asked for.
        const streaming = multi.streamRequest() catch {
            std.debug.print(
                "loaded: INFERNO_EXPERT_STREAM must be `on` or `off`\n",
                .{},
            );
            return BindError.OutOfRange;
        };
        if (streaming and std.posix.getenv("INFERNO_PREFETCH_RING") != null) {
            std.debug.print(
                "loaded: INFERNO_EXPERT_STREAM and INFERNO_PREFETCH_RING are two " ++
                    "supply mechanisms for one walk; unset INFERNO_PREFETCH_RING\n",
                .{},
            );
            return BindError.OutOfRange;
        } else {
            assert(!streaming or std.posix.getenv("INFERNO_PREFETCH_RING") == null);
        }
        self.tier_stream = streaming;
        const ring_request = multi.prefetchRingRequest() catch {
            std.debug.print(
                "loaded: INFERNO_PREFETCH_RING must be `off`, `derived` or 1..{d}\n",
                .{multi.prefetch_ring_depth_max},
            );
            return BindError.OutOfRange;
        };
        assert(chunk_tokens > 0);
        const image_bytes = try shard.slabImageBytes(&self.plan.loaded.manifest);
        if (image_bytes > stride) {
            return BindError.WrongShape;
        } else {
            assert(image_bytes <= stride);
        }
        // Experts of one layer this deployment owns, from the plan's own
        // table: a shape that computes the whole route itself owns every
        // expert, and a shape that computes only its own shard owns
        // `experts_per_rank` and gathers the peers' products.
        //
        // **`tensor_parallel` owns every expert**, because it splits only the
        // dense linears: the routed experts are still fetched per slab out of
        // the mapped checkpoint and computed whole on every rank, and the
        // `.slot` combine addresses a product by router slot
        // (`CombineLayout.forMode`). Grouping it with `expert_parallel` here
        // would refuse every expert outside this rank's arena shard - the
        // forward died as `ExpertNotInShard` on its first layer - and the
        // dense split could not be run at all.
        const owners: u32 = switch (shards.mode) {
            .replica, .tensor_parallel => placement.experts_total,
            .expert_parallel => placement.experts_per_rank,
            // A layer split owns **all 512** experts of the layers it holds, so
            // its address space is `local_layer * 512 + expert` and the tier
            // covers only its own range. The translation from that local layer
            // to the global one is step 2's (`DESIGN-layer-split.md` §2.2 item
            // 4); `open` refuses the mode until it exists, so this arm is
            // unreachable rather than half-served.
            .layer_split => placement.experts_total,
        };
        if (owners < placement.experts_per_rank) {
            return BindError.WrongShape;
        } else {
            assert(owners >= placement.experts_per_rank);
        }
        // **The address space is this rank's own layers.** A replica or
        // tensor-parallel tier spans the whole schedule (48 x 512), since every
        // rank holds every layer's shard; a layer split's holds its range
        // (12 x 512), addressed by a **local** layer number inside it. The two
        // counts coincide (12 x 512 == 48 x 128), which is why nothing sized
        // from the slab count moves.
        const addresses = range.count * owners;
        const slabs_owned = placement.expertSlabsPerRankFor(shards.mode, range);
        // The address space must hold the slabs the plan loaded. It is larger for
        // a replica or tensor-parallel tier, whose 48 layers each address the
        // whole 512-expert space while the arena holds only the hot 6,144, and
        // exactly equal for an expert-parallel or layer-split one, whose space is
        // its own shard.
        if (addresses < slabs_owned) {
            std.debug.print(
                "loaded: tier address space {d} against the plan's {d} slabs\n",
                .{ addresses, slabs_owned },
            );
            return BindError.WrongShape;
        } else {
            assert(addresses >= slabs_owned);
        }
        const geometry = multi.SlabGeometry{
            .slab_count = addresses,
            .slab_bytes = image_bytes,
            .slab_stride_bytes = stride,
            // The address table's stride, so the tier can recover a slab's
            // layer for I-087's route window: `layer * owners + expert`.
            .experts_per_rank = owners,
        };
        // The hot region starts where the fixed region ends: the loader's own
        // `state_offset` is fixed_region + hot_slab_count * stride.
        const hot_bytes = @as(u64, hot) * stride;
        if (rank.state_offset < hot_bytes) {
            return BindError.StateNotReserved;
        } else {
            assert(rank.state_offset >= hot_bytes);
        }
        const fixed_region = rank.state_offset - hot_bytes;
        const hot_region = viewOf(self.arena, fixed_region, hot_bytes);
        // The fetch pool is measured, not assumed: the placement's 88 MiB
        // workspace is the budget, and the modules term beside it is already
        // paid, so the pool is the largest number of slabs that fits — capped
        // at one token's route.
        //
        // **The split changes the cap, not the measurement.** With the hot
        // set shrunk to a chosen count (`INFERNO_HOT_SLABS`, recorded in the
        // plan as `hot_split`), the VRAM the arena gave back is exactly this
        // pool's: the plan keeps one formula, and the two shapes differ only
        // in which tier holds the bytes. The workspace term does not bound it
        // then, because the plan chose the hot set with the workspace already
        // paid — the freed slab bytes are the bound.
        // One expert's dequantised staging is VRAM the pool cannot spend, so it
        // is allocated first and the pool is measured from what is left. A pool
        // sized without it takes the room the block needs and the forward dies
        // inside the first MoE block (measured, stage R: 41.4 MB free, 27.7 MB
        // of pool at ten slots, 23.6 MB of staging).
        var staging = DeviceStaging.allocate(self.exec_model.config) catch |err| {
            std.debug.print("loaded: expert staging: {s}\n", .{@errorName(err)});
            return BindError.Driver;
        };
        errdefer staging.gate_up.free();
        errdefer staging.down.free();
        const free = self.session.context.free_bytes() catch
            return BindError.Driver;
        // **The reserve comes off this figure before the pool is sized.** It is
        // the plan's own number (`RankPlacement.reserve_bytes`, from
        // `INFERNO_VRAM_RESERVE_MIB`) and not a second reading of the
        // environment: the arena and the pool spend one card, so a pool sized
        // off the raw free bytes takes back the headroom the plan kept for the
        // driver - which is the shape that took GPU1 down when the whole card
        // was carved (`placement.vram_reserve_default_mib`).
        const reserve = rank.placement.reserve_bytes;
        const plannable = if (free > reserve) free - reserve else 0;
        std.debug.print(
            "loaded: fetch pool sees {d} B plannable beside the arena " ++
                "({d} B free less the {d} B VRAM reserve), {d} B of it one " ++
                "expert's staging\n",
            .{
                plannable,
                free,
                reserve,
                DeviceStaging.bytes(self.exec_model.config),
            },
        );
        // The pinned DRAM arena: one pinned, device-mapped allocation of
        // assembled slab images, filled from the mapping on first touch and
        // reused across forwards, so a fetch that hits it copies out of pinned
        // DRAM instead of reading the checkpoint's page cache and re-assembling
        // the slab. Two ways to size it and **one** arena: `INFERNO_PINNED_SLABS`
        // in slabs (the exact form every earlier measurement used) and
        // `INFERNO_RESIDENT_GIB` in GiB of this process's host DRAM (the form an
        // operator budgets in), and asking for both is refused rather than
        // silently preferring one. Both are 0 by default: pinned RAM the box
        // cannot get back, and a default nobody chose is a number nobody can
        // attribute.
        const slab_count = geometry.slab_count;
        const pinned_request = multi.pinnedSlabCount() catch {
            std.debug.print(
                "loaded: INFERNO_PINNED_SLABS must be 0..{d}\n",
                .{multi.pinned_slabs_max},
            );
            return BindError.OutOfRange;
        };
        const resident_gib = multi.residentGibRequest() catch {
            std.debug.print(
                "loaded: INFERNO_RESIDENT_GIB must be 0..{d}\n",
                .{multi.resident_gib_max},
            );
            return BindError.OutOfRange;
        };
        // `INFERNO_TIER_RESIDENT=on` replaces the GiB knob with the number the
        // tier itself implies: enough pinned DRAM for every slab this rank owns,
        // on every rank, so the arena **covers** the tier and the checkpoint's
        // pages are never re-read. It is refused, not trimmed, when the box
        // cannot hold it: a partial arena is the mechanism the 8 GiB arm
        // measured as a 3 % wall loss, and silently running a smaller one is how
        // that measurement would be re-taken by accident.
        const covering = if (multi.tierResidentEnabled())
            multi.coveringArenaGib(placement.rank_count, slab_count, stride)
        else
            0;
        if (covering > 0) {
            std.debug.print(
                "loaded: INFERNO_TIER_RESIDENT asks for a covering arena: " ++
                    "{d} slabs a rank x {d} B x {d} ranks = {d} GiB\n",
                .{ slab_count, stride, placement.rank_count, covering },
            );
            if (resident_gib > 0) {
                std.debug.print(
                    "loaded: INFERNO_RESIDENT_GIB and INFERNO_TIER_RESIDENT size " ++
                        "the same arena; unset the knob\n",
                    .{},
                );
                return BindError.OutOfRange;
            } else {
                assert(resident_gib == 0);
            }
        } else {
            assert(covering == 0);
        }
        const arena_gib = if (covering > 0) covering else resident_gib;
        if (arena_gib > multi.resident_gib_max) {
            std.debug.print(
                "loaded: a covering arena needs {d} GiB of host DRAM; this box's " ++
                    "budget is {d} GiB, so the tier cannot be made resident here\n",
                .{ arena_gib, multi.resident_gib_max },
            );
            return BindError.OutOfRange;
        } else {
            assert(arena_gib <= multi.resident_gib_max);
        }
        if (pinned_request > 0 and arena_gib > 0) {
            std.debug.print(
                "loaded: INFERNO_PINNED_SLABS and INFERNO_RESIDENT_GIB size the " ++
                    "same pinned arena; unset one of them\n",
                .{},
            );
            return BindError.OutOfRange;
        } else {
            assert(pinned_request == 0 or arena_gib == 0);
        }
        const pinned_slabs = if (arena_gib > 0) blk: {
            // The budget is the **process's**, divided by the ranks running in
            // it: the ranks are threads on this box's one 62 GB of DDR4, so a
            // per-rank GiB would be four times the number the operator typed.
            const derived = multi.residentSlabsFor(
                arena_gib,
                placement.rank_count,
                stride,
                slab_count,
            ) catch {
                std.debug.print(
                    "loaded: {d} GiB is under one {d} B slab a rank across {d} ranks\n",
                    .{ arena_gib, stride, placement.rank_count },
                );
                return BindError.OutOfRange;
            };
            std.debug.print(
                "loaded: resident arena {d} GiB of host DRAM over {d} ranks = " ++
                    "{d} B a rank = {d} slabs of {d} B ({d} of the tier's {d})\n",
                .{
                    arena_gib,
                    placement.rank_count,
                    (arena_gib * multi.gib_bytes) / placement.rank_count,
                    derived,
                    stride,
                    derived,
                    slab_count,
                },
            );
            if (derived == slab_count) {
                std.debug.print(
                    "loaded: the requested arena holds this rank's whole tier " ++
                        "({d} slabs); the rest of the budget is not spent\n",
                    .{slab_count},
                );
            } else {
                assert(derived < slab_count);
            }
            break :blk derived;
        } else if (pinned_request > 0) blk: {
            std.debug.print(
                "loaded: pinned cold cache asks for {d} slabs x {d} B = {d} B of host DRAM\n",
                .{ pinned_request, stride, pinned_request * stride },
            );
            break :blk pinned_request;
        } else 0;
        if (pinned_slabs > 0) {
            assert(pinned_slabs <= multi.pinned_slabs_max);
        } else {
            assert(pinned_slabs == 0);
        }
        const split = shards.hot_split;
        // **The pool's size is `placement`'s number, not this file's.** The plan
        // spells the workspace term the pool may spend
        // (`weights/shard.zig`'s `workspace_bytes`, paid inside
        // `placeMeasured`), one token's route bounds it, and
        // `placement.poolSlabsFor` is the only place the three become a count.
        // I-043 was this function deciding the same number a second time from a
        // second `free_bytes()`, with the two bounded by different expressions -
        // a probabilistic guard on the load path. What stays here is the
        // measurement (`free`, which only the driver can answer) and the probe
        // below, which finds what the driver actually hands back.
        const sizing = placement.PoolSizing{
            .free_bytes = plannable,
            .slab_stride_bytes = stride,
            .workspace_bytes = shard.workspace_bytes,
            .hot_split = split,
            .route_slabs = self.exec_model.config.num_experts_per_tok,
        };
        const wanted = placement.poolSlabsFor(sizing) catch |err| switch (err) {
            error.pool_does_not_fit => {
                std.debug.print(
                    "loaded: {d} B plannable ({d} B free less the {d} B reserve) " ++
                        "holds no {d} B slab; a cold expert cannot be fetched\n",
                    .{ plannable, free, reserve, stride },
                );
                return BindError.PoolDoesNotFit;
            },
            error.pool_over_workspace => {
                std.debug.print(
                    "loaded: the pool the free VRAM holds is wider than the " ++
                        "{d} B of workspace the plan paid for it\n",
                    .{shard.workspace_bytes},
                );
                return BindError.OutOfRange;
            },
        };
        assert(wanted > 0);
        const pool_bytes = placement.poolBytesFor(sizing) catch
            return BindError.PoolDoesNotFit;
        if (split) {
            // The plan chose a hot set smaller than the VRAM holds, so the
            // pool's only bound is the VRAM the shrink returned; the driver is
            // the final authority below.
            std.debug.print(
                "loaded: split: {d} B plannable beside the arena, {d} B kept for " ++
                    "the tier's page mapping, {d} B reserved from the driver; " ++
                    "the pool asks for {d} slabs\n",
                .{
                    plannable,
                    placement.pool_mapping_reserve_bytes,
                    reserve,
                    wanted,
                },
            );
            assert(pool_bytes <= plannable);
        } else {
            // The plan paid this term inside `placeMeasured`, so the pool it
            // sized is inside the plan's own reservation as well: the equality
            // that says the plan, not this file, owns the number. (A split
            // pool's bound is the VRAM the hot-set shrink returned, which is
            // why this holds for the workspace-bounded shape only.)
            assert(pool_bytes <= shard.workspace_bytes);
            assert(pool_bytes <= rank.placement.workspace_bytes);
        }
        // The pool is the largest number of slabs the driver **actually hands
        // back**, not the largest the arithmetic allows: cuMemGetInfo's free
        // bytes are not all allocatable beside a 16 GiB arena (measured, stage
        // R: 28,901,376 B free, a 27,688,960 B pool refused). So the size is
        // measured by trying, one slot at a time, and the count that fits is
        // reported. A pool of zero is the refusal.
        var pool_slots: u32 = @intCast(wanted);
        var pool: cuda_context.DeviceBuffer = undefined;
        while (pool_slots > 0) {
            pool = cuda_context.DeviceBuffer.allocate(pool_slots * stride) catch |err| {
                std.debug.print(
                    "loaded: pool {d} slots x {d} B: {s}\n",
                    .{ pool_slots, stride, @errorName(err) },
                );
                pool_slots -= 1;
                continue;
            };
            break;
        }
        if (pool_slots == 0) {
            std.debug.print(
                "loaded: not one {d} B slab fits beside the arena\n",
                .{stride},
            );
            return BindError.PoolDoesNotFit;
        } else {
            assert(pool_slots > 0);
        }
        assert(pool.bytes > 0);
        self.tier_pool = pool;
        // Exactly one undo for the pool: two errdefers freed the same
        // allocation and made the *first* error of a failed tier open report
        // `cuMemFree_v2: driver_invalid_value` instead of its own cause.
        errdefer {
            if (self.tier_pool) |*held| held.free();
            self.tier_pool = null;
        }
        self.tier_owners = owners;
        self.tier_first_layer = range.first;
        self.tier_layers = range.count;
        // The expert-blob prefetch ring (`INFERNO_PREFETCH_RING`): its depth is
        // derived from **this deployment's chunk**, because the lookahead a
        // layer needs is a function of how long that layer's compute lasts
        // against how long its route takes on the wire. Zero is the shipped
        // batch-at-a-time pipeline.
        // The ring's window is bounded by the pool it borrows: slabs fetched
        // ahead sit at the head of the LRU chain and a fetch takes its victim
        // from the tail, so half the pool is the most a tranche may hold and
        // still leave the tail out of its own reach. A pool this narrow is a
        // replica deployment's ten slabs, and there the ring is off rather than
        // shrinking the residency that is the whole mechanism.
        const ring_window = @min(
            multi.prefetchRingDepth(ring_request, chunk_tokens),
            @as(u32, @intCast(pool_slots / 2)),
        );
        if (ring_window != multi.prefetchRingDepth(ring_request, chunk_tokens)) {
            std.debug.print(
                "loaded: prefetch ring {d} slabs is wider than half this pool ({d}); " ++
                    "the ring is {d}\n",
                .{
                    multi.prefetchRingDepth(ring_request, chunk_tokens),
                    pool_slots,
                    ring_window,
                },
            );
        } else {
            assert(ring_window == multi.prefetchRingDepth(ring_request, chunk_tokens));
        }
        const ring_depth = ring_window;
        self.tier_ring_depth = ring_depth;
        if (ring_depth > 0) {
            std.debug.print(
                "loaded: expert prefetch ring {d} slabs ({s}), {d} B of pinned " ++
                    "bounces a lane; the pool is unchanged\n",
                .{
                    ring_depth,
                    if (ring_request == .derived) "derived from the chunk" else "pinned",
                    multi.bounceCountFor(ring_depth) * stride,
                },
            );
        } else {
            assert(ring_request == .off);
        }
        self.tier = multi.ExpertTier.initOnArena(
            std.heap.page_allocator,
            geometry,
            hot_region,
            pool,
            hot,
            0,
            &self.session.stream,
            .{
                .user = @ptrCast(self),
                .fill = fillTierSlab,
                // The release is correct **only when the covering set is
                // complete**: every slab this rank owns sits in a pinned arena
                // slot or in a device slot, so a page dropped here is a page
                // nothing reads again. Coverage is VRAM + DRAM and not DRAM
                // alone - 2,685 device slabs plus 3,459 arena slabs is 6,144,
                // the whole tier, while no DRAM budget alone can hold it (63.4
                // GiB against 57.7 available). A partial covering set keeps its
                // pages: that is the 8 GiB arm, where releasing turned 53.3 GB
                // of NVMe into 1,644.7 GB.
                .release = if (coversTier(pinned_slabs, hot, pool_slots, slab_count) and
                    multi.arenaReleaseEnabled())
                    releaseTierSlab
                else
                    null,
            },
            pinned_slabs,
            ring_depth,
            streaming,
        ) catch |err| {
            std.debug.print("loaded: tier init: {s}\n", .{@errorName(err)});
            return BindError.Driver;
        };
        errdefer if (self.tier) |*tier| tier.deinit(std.heap.page_allocator);
        const tier = &self.tier.?;
        // Admit the arena's slabs: the loader wrote plan slab `s` into arena
        // slot `s`, and plan slab `s` is (layer = s / per_rank, local expert =
        // s % per_rank) of this rank's shard. The tier's address is layer-major
        // over the experts this deployment owns, so the translation is here and
        // nowhere else: an expert-parallel tier's space **is** the shard, and a
        // replica tier's is the whole layer with this rank's shard inside it.
        // No copy: the slab is read where it lies.
        var arena_slot: u32 = 0;
        // **A stream admits nothing.** The arena's slabs are not a resident set
        // in a stream: its slots are the first positions of one ring
        // (`multi.streamSlot`), every slab of the tier is copied into that ring
        // every walk, and `residentSlot` never consults the swap set. Admitting
        // them here would put a second, contradicting answer beside the ring's.
        while (!streaming and arena_slot < hot) : (arena_slot += 1) {
            // The residency map says which slab this slot holds: under the even
            // policy that is the identity, under the demand policy it is the
            // measured set, and only the map knows which.
            const slab = residency.slabOf(arena_slot);
            try tier.admitArena(
                arenaSlotAddress(shards.mode, range, self.rank, slab, owners),
                arena_slot,
            );
        }
        // **The pool's replacement policy** (`INFERNO_EVICT_POLICY`, `mass` by
        // default since the policy was measured to move 910 ms of wall). It
        // changes which resident slab a fetch displaces, never how many are
        // resident: `setWeights` borrows the mass array, so it lives beside the
        // tier.
        const policy = multi.evictionPolicy() catch |err| {
            std.debug.print("loaded: INFERNO_EVICT_POLICY: {s}\n", .{@errorName(err)});
            return BindError.OutOfRange;
        };
        // A stream displaces by arithmetic (`multi.streamDisplaced`), so a
        // measured victim policy beside it would install weights nothing reads -
        // a knob that silently does nothing is a trap. It is now the **default**
        // policy that meets a stream, so the stream wins by name and says so
        // rather than refusing a deployment whose operator asked for neither.
        const victim_policy: multi.EvictionPolicy = if (streaming and policy == .mass)
            .recency
        else
            policy;
        if (streaming and policy == .mass) {
            std.debug.print(
                "loaded: INFERNO_EXPERT_STREAM displaces by arithmetic, so the " ++
                    "victim policy is recency, not mass\n",
                .{},
            );
        } else {
            assert(!streaming or policy != .mass);
        }
        if (victim_policy == .mass) {
            // **The live counter when no profile is named** (`INFERNO_ROUTE_PROFILE`
            // unset): the operator's placement is learned online, so the mass the
            // victim rule reads is this process's own route counts and not a file.
            // A named profile still wins, because the arm that measured the policy
            // was measured with one.
            if (std.posix.getenv(route_profile.variable) == null) {
                // The provider is built after the tier, so the weights are
                // installed below (`live_mass`) rather than here.
                std.debug.print(
                    "loaded: eviction mass from the live route counter " ++
                        "(installed once the provider exists)\n",
                    .{},
                );
            } else {
                const weight = try self.evictionMass(shards, addresses, owners);
                self.eviction_weight = weight;
                tier.swap.setWeights(weight);
            }
        } else {
            assert(victim_policy == .recency);
        }
        if (streaming) {
            // **Nothing to verify, because nothing is planned.** A stream's swap
            // set is empty by construction - the arena is not admitted and every
            // fetch is arithmetic - and `SwapSet.verify` reads the hot/pool
            // split it was sized for (`device_resident - hot_slot_count`, an
            // underflow on an empty set). Stating emptiness is the stronger
            // check here: the ring's ordering is `refillOrder`'s, and this says
            // the swap set cannot be answering anything beside it.
            assert(tier.swap.deviceSlotsInUse() == 0);
            assert(tier.swap.hostSlotsInUse() == 0);
        } else {
            tier.swap.verify() catch |err| {
                std.debug.print("loaded: tier bookkeeping: {s}\n", .{@errorName(err)});
                return BindError.Driver;
            };
            assert(tier.swap.deviceSlotsInUse() == hot);
            assert(tier.swap.hostSlotsInUse() == 0);
        }
        if (streaming) {
            // The ring, stated at load: how wide it is, what it must copy per
            // walk, and what that is on the wire at the measured 6.62 GB/s. A
            // stream's per-walk bytes are `slab_count` whatever the router did,
            // which is the property that makes its supply independent of the
            // working set.
            const ring_slots = tier.stream_slots;
            const slab_bytes = tier.geometry.slab_bytes;
            const per_walk = @as(u64, addresses) * slab_bytes;
            std.debug.print(
                "loaded: expert stream ON: one ring of {d} device slots (hot " ++
                    "{d} + pool {d}), {d} slabs x {d} B = {d} B per walk in " ++
                    "fixed (layer, expert) order, window {d} slabs, {d} bounces a lane; " ++
                    "no hot set, no pool policy, no eviction\n",
                .{
                    ring_slots,
                    hot,
                    pool_slots,
                    addresses,
                    slab_bytes,
                    per_walk,
                    multi.stream_window_slabs,
                    multi.streamBounceCount(),
                },
            );
            assert(ring_slots == tier.device_slot_count);
        } else {
            assert(tier.stream_slots == 0);
        }
        self.tier_ready = true;
        // Every slab's metadata, once, from the same walk the loader's extents
        // use: twelve in-image extents, the mapping location of each, and the
        // three per-tensor scales. Built here so the token path never re-walks
        // the manifest or touches the mapping for an expert; a slab whose
        // layout disagrees with its layer's is refused by name at this point
        // (`shard.ShardError.slab_layout_mismatch`) instead of being scaled by
        // another expert's tensor at the product.
        assert(self.slab_index == null);
        var index_timer = std.time.Timer.start() catch return BindError.Driver;
        self.slab_index = try shard.buildSlabIndex(
            std.heap.page_allocator,
            &self.plan.loaded,
            owners,
            // The index is keyed by the tier's address space, so an
            // expert-parallel tier's local expert 0 is the rank's first global
            // expert and a replica tier's is expert 0.
            if (owners == placement.experts_total)
                0
            else
                placement.experts_per_rank * self.rank,
            // The layers this index covers: the whole model for every mode but
            // the layer split, whose tier is addressed by a local layer number
            // inside its own range (`DESIGN-layer-split.md` §2.2 item 4).
            range.first,
            range.count,
        );
        errdefer {
            if (self.slab_index) |index| index.deinit(std.heap.page_allocator);
            self.slab_index = null;
        }
        std.debug.print(
            "loaded: slab index {d} slabs x {d} B = {d} B in {d} ms " ++
                "(twelve extents and three scales per slab, read once)\n",
            .{
                addresses,
                @sizeOf(shard.SlabMeta),
                @as(u64, addresses) * @sizeOf(shard.SlabMeta),
                index_timer.read() / std.time.ns_per_ms,
            },
        );
        // The forward's provider: fetch-only, over the same tier. Installed on
        // the execution model's one `ExpertProvider` seam, so `forwardLayers`
        // reads a routed expert through the tier and nowhere else.
        const provider = try TierProvider.init(
            self,
            &self.tier.?,
            owners,
            self.exec_model.state.tokens_max,
            staging,
            self.tier_ring_depth,
        );
        self.forward_provider = provider;
        self.exec_model.expert_provider = self.forward_provider.?.interfaceSlab();
        // The live mass, borrowed from the provider's own counter: the victim
        // rule reads `weight[slab]` at each eviction, so one install is enough
        // and the policy follows the route counts **without a re-weight call** -
        // the array it reads is the counter itself.
        if (victim_policy == .mass and std.posix.getenv(route_profile.variable) == null) {
            // The live counter is per **rank's own shard** (6,144 slabs under a
            // layer split), and a weight array has to be one entry per slab of
            // *this tier's* address space. A replica deployment's tier is the
            // whole model (24,576), so the two do not line up there: refused as
            // a policy that cannot be installed, rather than asserting inside
            // the eviction path (which is how this was found - SIGABRT in
            // `real_determinism`).
            if (self.forward_provider.?.mass.len < tier.geometry.slab_count) {
                std.debug.print(
                    "loaded: live eviction mass is {d} slabs and this tier's address " ++
                        "space is {d}; the mass policy needs the per-rank shard, so " ++
                        "this deployment keeps the LRU\n",
                    .{ self.forward_provider.?.mass.len, tier.geometry.slab_count },
                );
            } else {
                tier.swap.setWeights(
                    self.forward_provider.?.mass[0..tier.geometry.slab_count],
                );
                std.debug.print(
                    "loaded: eviction mass installed from the live counter " ++
                        "({d} slabs)\n",
                    .{self.forward_provider.?.mass.len},
                );
            }
        } else {
            assert(victim_policy != .mass or std.posix.getenv(route_profile.variable) != null);
        }
        assert(self.exec_model.expert_provider != null);
        std.debug.print(
            "loaded: tier addresses {d} = {d} layers x {d} experts " ++
                "(layers [{d}, {d})), hot {d} in the arena, cold {d} from the " ++
                "mapping, pool {d} slots, pinned {d} B, cold cache {d} slots " ++
                "({d} B)\n",
            .{
                addresses,
                range.count,
                owners,
                range.first,
                range.last(),
                hot,
                addresses - hot,
                pool_slots,
                multi.ExpertTier.hostAllocatedBytes(tier),
                if (tier.cache) |cache| cache.slot_count else 0,
                if (tier.cache) |cache| cache.bytes() else 0,
            },
        );
    }

    /// The route mass of every tier slab, from the profile a previous run wrote
    /// (`INFERNO_ROUTE_PROFILE`), in this rank's own slab numbering.
    ///
    /// A pair the profile names that this rank does not hold is a refusal: the
    /// profile came from another deployment, and its numbers are a map onto
    /// other cards. A slab the profile never routed keeps mass zero, which the
    /// policy treats as the cheapest slab on the card - a stranger is the right
    /// thing to displace.
    fn evictionMass(
        self: *Model,
        shards: *const shard.Shards,
        addresses: u32,
        owners: u32,
    ) ![]u32 {
        // The tier's own slab count is the array's length: a deployment whose
        // tier addresses more slabs than the plan's per-rank count is one this
        // policy has no measurement for. The count is the **rank's own**
        // (`expertSlabsPerRankFor`): a fourteen-layer stage addresses 7,168
        // slabs, and comparing it with the twelve-layer constant refused the
        // policy on every uneven split.
        const planned = placement.expertSlabsPerRankFor(
            shards.mode,
            placement.layersOf(self.rank),
        );
        if (addresses != planned) {
            std.debug.print(
                "loaded: eviction mass: the tier addresses {d} slabs against the " ++
                    "plan's {d} per rank; a weight array is per rank's shard\n",
                .{ addresses, planned },
            );
            return BindError.OutOfRange;
        } else {
            assert(addresses == planned);
        }
        assert(owners > 0);

        const allocator = std.heap.page_allocator;
        const prefix = std.posix.getenv(route_profile.variable) orelse {
            std.debug.print(
                "loaded: INFERNO_EVICT_POLICY=mass needs INFERNO_ROUTE_PROFILE to " ++
                    "name the measured profiles\n",
                .{},
            );
            return BindError.OutOfRange;
        };
        if (prefix.len == 0) {
            return BindError.OutOfRange;
        } else {
            assert(prefix.len > 0);
        }
        var measured = route_profile.load(allocator, prefix, self.rank) catch |err| {
            std.debug.print(
                "loaded: eviction mass: {s} ({s}.rank{d})\n",
                .{ @errorName(err), prefix, self.rank },
            );
            return BindError.OutOfRange;
        };
        defer measured.deinit(allocator);
        const weight = try allocator.alloc(u32, addresses);
        @memset(weight, 0);
        for (measured.counts, 0..) |count, index| {
            if (count == 0) continue;
            const layer: u32 = @intCast(index / placement.experts_total);
            const expert: u32 = @intCast(index % placement.experts_total);
            const slab = placement.slabOfExpert(
                shards.mode,
                self.rank,
                layer,
                expert,
            ) orelse {
                std.debug.print(
                    "loaded: eviction mass: the profile routes layer {d} expert " ++
                        "{d}, which rank {d} does not hold in {s} mode\n",
                    .{ layer, expert, self.rank, @tagName(shards.mode) },
                );
                allocator.free(weight);
                return BindError.OutOfRange;
            };
            assert(slab < weight.len);
            weight[slab] = count;
        }
        std.debug.print(
            "loaded: eviction policy mass, rank {d}: {d} route entries over {d} " ++
                "forward(s) weight {d} slabs ({d} of them never routed)\n",
            .{
                self.rank,
                measured.entries(),
                measured.forwards,
                addresses,
                countZero(weight),
            },
        );
        return weight;
    }

    /// One arena slot's **tier address**: the plan's slot order translated into
    /// the tier's own address space, and the only place that translation
    /// exists.
    ///
    /// `shard.walkExperts` numbers a shard `layer * 128 + local` over the whole
    /// schedule - the rank's 128 experts of every layer, layer-major - and a layer
    /// split `(layer - first) * 512 + expert` over its own range. Reading a slot
    /// with the wrong one of those is silent and wrong: a 480-slot hot set under a
    /// replica plan maps slots 128..255 to layer 1's experts 0..127, while under a
    /// layer split those same slots hold layer 0's experts 128..255, so the layer-1
    /// MoE block multiplies another expert's weights and every aggregate number
    /// still looks healthy. That is the defect this function exists to make
    /// impossible; it was found as layer 0's residual matching the single-device run
    /// byte for byte and layer 1's not.
    ///
    /// The two numberings were also two `u32` values over one 6,144-slab arena,
    /// which is why the result is a `multi.SlabAddress`: a slot number cannot be
    /// used where a tier address is wanted, and it cannot be built except by the
    /// one bijection.
    fn arenaSlotAddress(
        mode: placement.DenseMode,
        range: placement.LayerRange,
        rank: u32,
        slab: u32,
        owners: u32,
    ) multi.SlabAddress {
        assert(rank < shard.rank_count);
        assert(range.count > 0);
        assert(owners > 0);
        assert(@intFromEnum(mode) <= @intFromEnum(placement.DenseMode.layer_split));

        // Slab -> (layer, expert) is `placement`'s one numbering, and this
        // function must not spell it a second time: a layer split reads
        // `local_layer * 512 + expert` and a shard `layer * 128 + local`, and
        // reading one as the other is defect 43953a5 (a slot and a slab
        // silently swapped, layer 1 multiplying another expert's weights).
        const pair = placement.expertOfSlab(mode, rank, slab) orelse {
            // Unreachable for a slab the walk produced; the search space is
            // this rank's own, so a miss is a plan/walk disagreement.
            std.debug.assert(mode == .layer_split);
            std.debug.assert(range.count > 0);
            return multi.SlabAddress.none;
        };
        const local_layer = pair.layer - range.first;
        assert(local_layer < range.count);
        return multi.SlabAddress.layerMajor(local_layer, pair.expert, owners);
    }

    /// Fills one cold slab's image out of the checkpoint mapping: the tier's
    /// `SlabSource`, called once per fetched slab with the address the fetch
    /// named. The layout is `shard.slabRecords`'s, the same twelve records the
    /// loader's extents use, so an assembled slab and a copied one are the same
    /// bytes in the same order.
    fn fillTierSlab(
        user: *anyopaque,
        address: multi.SlabAddress,
        image: []u8,
    ) anyerror!void {
        assert(@intFromPtr(user) != 0);
        assert(image.len > 0);

        const self: *Model = @ptrCast(@alignCast(user));
        const owners = self.tier_owners;
        if (owners == 0) {
            return BindError.MissingTensor;
        } else {
            assert(owners > 0);
        }
        // The address decodes against the tier's own divisor, which is the one
        // it was built with: this callback is the assembler and nothing else.
        const layer = address.layerOf(owners);
        const expert = address.expertOf(owners);
        if (layer >= placement.layer_count or expert >= layer_expert_count) {
            return BindError.OutOfRange;
        } else {
            assert(layer < placement.layer_count);
            assert(expert < layer_expert_count);
        }
        const written = try self.assembleSlabFromIndex(address.index(), image);
        if (written != slab_record_max) {
            return BindError.WrongShape;
        } else {
            assert(written == slab_record_max);
        }
    }

    /// `SlabSource.release`: the pages an assembled slab was read from are a
    /// **second copy** once the arena holds the image, so they are handed back.
    ///
    /// The ranges are the slab's own `SlabMeta.extents` - the twelve records
    /// `assembleSlabFromIndex` just copied - page-rounded outward because
    /// `madvise` takes whole pages. A page-rounded edge can reach into the
    /// padding around a record, or into a neighbouring tensor's first bytes;
    /// that costs a re-read at worst and can never hand back a wrong byte,
    /// which is why the rounding is tolerable here and why nothing wider is:
    /// the mapping also serves the dense tensors, the per-tensor scales and the
    /// headers, and a range that named those would drop pages the walk reads
    /// next.
    ///
    /// `MADV_PAGEOUT` rather than `POSIX_FADV_DONTNEED`: these pages are
    /// **mapped** - the assembler reads them out of the mapping - and
    /// `invalidate_mapping_pages` skips a mapped page, so the file-descriptor
    /// advice is a no-op on exactly the pages this is for.
    ///
    /// Advisory and silent: a kernel that declines leaves the mapping as it was,
    /// and no forward may fail over an optimisation. Nothing here is called when
    /// the tier has no arena.
    fn releaseTierSlab(user: *anyopaque, address: multi.SlabAddress) void {
        assert(@intFromPtr(user) != 0);
        assert(address != multi.SlabAddress.none);

        const self: *Model = @ptrCast(@alignCast(user));
        if (self.slab_index == null) return;
        const index = &self.slab_index.?;
        const owners = index.owners;
        if (owners == 0) return;
        const layer = address.layerOf(owners);
        const expert = address.expertOf(owners);
        if (layer >= index.layers or expert >= owners) return;
        const meta = index.meta(layer, expert);
        const page = std.heap.page_size_min;
        assert(page > 0);
        assert(@sizeOf(usize) >= @sizeOf(u64));
        var released_to: usize = 0;
        for (meta.extents) |extent| {
            if (extent.bytes == 0) continue;
            if (extent.file_index >= self.plan.loaded.files.len) continue;
            const file = &self.plan.loaded.files[extent.file_index];
            const base = @intFromPtr(file.bytes.ptr);
            const limit = base + file.bytes.len;
            const start = base + @as(usize, @intCast(extent.file_offset));
            const stop = start + @as(usize, @intCast(extent.bytes));
            if (stop > limit or start < base) continue;
            const lo = start & ~(page - 1);
            const hi = @min((stop + page - 1) & ~(page - 1), limit);
            if (hi <= lo or lo < released_to) continue;
            released_to = hi;
            const at: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(lo);
            std.posix.madvise(at, hi - lo, std.posix.MADV.PAGEOUT) catch {};
        }
    }

    /// The same image `assembleSlab` writes, from the slab index rather than a
    /// fresh `shard.slabRecords` walk: twelve tensors in the walk's order,
    /// sliced straight out of the checkpoint mapping, at the offsets the index
    /// holds. Identical bytes by construction - the index entries *are* the
    /// walk's records, converted once when the tier opened.
    fn assembleSlabFromIndex(
        self: *Model,
        address: u32,
        image: []u8,
    ) !u32 {
        assert(image.len > 0);
        assert(self.slab_index != null);

        const index = &self.slab_index.?;
        const owners = index.owners;
        if (owners == 0) {
            return BindError.MissingTensor;
        } else {
            assert(owners > 0);
        }
        const meta = index.meta(address / owners, address % owners);
        if (meta.imageBytes() > image.len) {
            return BindError.OutOfRange;
        } else {
            assert(meta.imageBytes() <= image.len);
        }
        try zeroUncovered(shard.SlabExtent, image, meta.extents[0..]);
        for (meta.extents, 0..) |extent, at| {
            if (extent.offset + extent.bytes > image.len) {
                return BindError.OutOfRange;
            } else {
                assert(extent.offset + extent.bytes <= image.len);
            }
            const bytes = self.plan.loaded.tensorBytesAt(
                extent.file_index,
                extent.file_offset,
                extent.bytes,
            );
            const start: usize = @intCast(extent.offset);
            @memcpy(image[start..][0..bytes.len], bytes);
            assert(at < slab_record_max);
        }
        return slab_record_max;
    }

    /// Whether the covering set holds **every** slab this rank owns: the pinned
    /// arena's slots plus the device slots (the fixed hot set and the fetch
    /// pool), against the tier's slab count.
    ///
    /// This is the gate on releasing a slab's source pages, and it is why the
    /// two levels are one mechanism and not two: coverage is VRAM **plus** DRAM.
    /// A DRAM budget that covers the tier alone cannot exist here (63.4 GiB
    /// against 57.7 available), and a *partial* covering set that releases its
    /// pages turns page-cache hits into NVMe reads - measured, 53.3 -> 1,644.7
    /// GB at 8 GiB - because the pages it dropped are fetched again next chunk.
    fn coversTier(arena_slots: u32, hot_slots: u32, pool_slots: u32, slab_count: u32) bool {
        assert(hot_slots <= slab_count);
        assert(pool_slots <= slab_count);
        assert(arena_slots <= slab_count);

        const covering = @as(u64, arena_slots) + hot_slots + pool_slots;
        return covering >= slab_count;
    }

    /// Slabs a weight array leaves at zero: the ones the profile never routed.
    fn countZero(weight: []const u32) u32 {
        assert(weight.len > 0);
        assert(weight.len <= std.math.maxInt(u32));

        var zero: u32 = 0;
        for (weight) |mass| {
            if (mass == 0) zero += 1;
        }
        assert(zero <= weight.len);
        return zero;
    }

    /// Zeroes the bytes of `image` that no record covers: the 16-byte
    /// alignment padding between records and the page-rounded tail of the slot
    /// stride.
    ///
    /// One spelling for the fetch path and the test scaffolding, and it exists
    /// because the full-image `@memset` it replaces wrote **2,768,384 B per
    /// fetched slab to define 3,560 B**: the twelve records cover all but 72 B
    /// of padding and the slot's ~3.5 KB tail (I-099). At 97 cold slabs a token
    /// that is 268 MB of host writes on the fetch's critical path, for bytes the
    /// device never reads, and it was half of the tier's 13.4 ms assembly.
    ///
    /// A record that starts before the previous one ended would leave a byte of
    /// its neighbour's image behind, so it is refused rather than partly zeroed.
    fn zeroUncovered(
        comptime Record: type,
        image: []u8,
        records: []const Record,
    ) !void {
        assert(image.len > 0);
        assert(records.len > 0);

        var filled: u64 = 0;
        for (records) |record| {
            if (record.offset < filled or record.offset + record.bytes > image.len) {
                return BindError.OutOfRange;
            } else {
                assert(record.offset >= filled);
                assert(record.offset + record.bytes <= image.len);
            }
            if (record.offset > filled) {
                @memset(image[@intCast(filled)..@intCast(record.offset)], 0);
            }
            filled = record.offset + record.bytes;
        }
        if (filled < image.len) @memset(image[@intCast(filled)..], 0);
    }

    /// Assembles one (layer, expert) slab image from the checkpoint mapping in
    /// the walk's layout. Test-only scaffolding: the layout comes from
    /// `shard.slabRecords`, the bytes from the same mapping the loader copied
    /// its own extents from. Returns the number of records written.
    fn assembleSlab(
        self: *Model,
        layer_index: u32,
        expert: u32,
        image: []u8,
    ) !u32 {
        assert(expert < layer_expert_count);
        assert(image.len > 0);

        const records = self.tier_layout[0..];
        const count = try shard.slabRecords(
            &self.plan.loaded.manifest,
            layer_index,
            expert,
            records,
        );
        return self.assembleSlabBytes(
            layer_index,
            expert,
            records[0..count],
            image,
        );
    }

    /// The same assembly over an explicit record list: the measurement paths
    /// name the layer they are dequantising, and the twelve records are a pure
    /// function of (manifest, layer, expert), so no second layout is computed.
    fn assembleSlabBytes(
        self: *Model,
        layer_index: u32,
        expert: u32,
        records: []const shard.SlabRecord,
        image: []u8,
    ) !u32 {
        assert(layer_index < 48);
        assert(expert < layer_expert_count);
        assert(records.len > 0);
        assert(image.len > 0);

        try zeroUncovered(shard.SlabRecord, image, records);
        var covered: u64 = 0;
        for (records) |record| {
            const bytes = self.plan.loaded.tensorBytes(record.ref);
            const at: usize = @intCast(record.offset);
            if (at + bytes.len > image.len) {
                return BindError.OutOfRange;
            } else {
                assert(at + bytes.len <= image.len);
            }
            @memcpy(image[at..][0..bytes.len], bytes);
            covered += bytes.len;
        }
        if (covered > @as(u64, @intCast(image.len))) {
            return BindError.OutOfRange;
        } else {
            assert(covered <= image.len);
        }
        return @intCast(records.len);
    }

    /// One f32 read out of the little-endian image (the checkpoint's dtype
    /// for `weight_scale_2` and `input_scale`).
    fn readF32(bytes: []const u8, offset: u64) f32 {
        assert(offset + 4 <= bytes.len);
        assert(@sizeOf(f32) == 4);

        const at: usize = @intCast(offset);
        const bits = std.mem.readInt(u32, bytes[at..][0..4], .little);
        return @bitCast(bits);
    }

    /// One quantised projection of a resident slab as the device reads it: the
    /// `weight` and `weight_scale` records where they lie inside the slot, plus
    /// the projection's per-tensor scale. The sizes are the checkpoint's own
    /// (`[rows][cols / 2]` nibbles, `[rows][cols / 16]` E4M3 scales), so a
    /// record whose byte count disagrees is a layout mismatch, not a view.
    fn packedMatrix(
        base: cuda_context.DeviceBuffer,
        weight: shard.SlabExtent,
        scales: shard.SlabExtent,
        rows: u32,
        cols: u32,
        scale_2: f32,
    ) !exec.Model.PackedMatrix {
        assert(base.bytes > 0);
        assert(rows > 0 and cols > 0);
        assert(cols % 32 == 0);
        assert(scale_2 > 0);

        if (weight.part != .weight or scales.part != .weight_scale) {
            return BindError.WrongShape;
        } else {
            assert(weight.part == .weight and scales.part == .weight_scale);
        }
        assert(weight.offset % shard.alignment_bytes == 0);
        assert(scales.offset % shard.alignment_bytes == 0);
        const view = exec.Model.PackedMatrix{
            .packed_weights = .{
                .pointer = base.pointer + weight.offset,
                .bytes = weight.bytes,
            },
            .scales = .{
                .pointer = base.pointer + scales.offset,
                .bytes = scales.bytes,
            },
            .rows = rows,
            .cols = cols,
            .scale_2 = scale_2,
        };
        // The two records must be the matrix they claim to be: a wrong shape
        // here would read one projection's bytes as another's.
        if (weight.bytes != view.bytes()) {
            return BindError.WrongShape;
        } else {
            assert(view.bytes() > 0);
        }
        if (scales.bytes != view.scaleBytes()) {
            return BindError.WrongShape;
        } else {
            assert(view.scaleBytes() > 0);
        }
        assert(weight.offset + weight.bytes <= base.bytes);
        assert(scales.offset + scales.bytes <= base.bytes);
        view.check();
        return view;
    }

    /// One quantised matrix dequantised to BF16 (device weights, no per-tensor
    /// scale) or f32 (oracle weights, scale folded in). The primitive is
    /// `quant.dequant_nvfp4_row`, the same one the exact path uses.
    fn dequantRows(
        image: []const u8,
        packed_offset: u64,
        scale_offset: u64,
        weight_scale: f32,
        n: u32,
        k: u32,
        out: []f32,
    ) void {
        assert(n > 0);
        assert(k > 0);
        assert(out.len == @as(usize, n) * k);
        assert(weight_scale > 0);

        const packed_at: usize = @intCast(packed_offset);
        const scale_at: usize = @intCast(scale_offset);
        const blocks = k / quant.nvfp4_block_size;
        for (0..n) |index| {
            const packed_row = image[packed_at + index * (k / 2) ..][0 .. k / 2];
            const scales = image[scale_at + index * blocks ..][0..blocks];
            quant.dequant_nvfp4_row(
                packed_row,
                @ptrCast(scales),
                weight_scale,
                out[index * k ..][0..k],
            );
        }
    }

    /// One quantised matrix dequantised to BF16 values, for the device.
    fn dequantRowsBf16(
        image: []const u8,
        packed_offset: u64,
        scale_offset: u64,
        n: u32,
        k: u32,
        scratch: []f32,
        out: []u16,
    ) void {
        assert(n > 0);
        assert(k > 0);
        assert(out.len == @as(usize, n) * k);
        assert(scratch.len >= @as(usize, n) * k);

        // The fp4 x ue4m3 value is exact in BF16; only the per-tensor scale is
        // left out, and it rides in the GEMM epilogue.
        dequantRows(
            image,
            packed_offset,
            scale_offset,
            1.0,
            n,
            k,
            scratch[0 .. @as(usize, n) * k],
        );
        for (0..@as(usize, n) * k) |index| {
            out[index] = quant.f32_to_bf16(scratch[index]);
        }
    }

    /// A `ref_moe.Weights` with every slot empty: what a provider that does not
    /// measure holds, so `deinit` and `observe` have one shape in both modes.
    fn emptyMoeWeights() ref_moe.Weights {
        var weights = ref_moe.Weights{
            .router = &.{},
            .gate_proj = undefined,
            .up_proj = undefined,
            .down_proj = undefined,
            .shared_gate = &.{},
            .shared_up = &.{},
            .shared_down = &.{},
            .shared_gate_logit = &.{},
        };
        for (&weights.gate_proj) |*slot| slot.* = &.{};
        for (&weights.up_proj) |*slot| slot.* = &.{};
        for (&weights.down_proj) |*slot| slot.* = &.{};
        return weights;
    }

    /// The routed block's weight provider: it owns the tier, the slab image a
    /// fetch reads, the dequantised device matrices one expert at a time, and
    /// the fp32 oracle accumulators. `exec.Model` owns the arithmetic — this
    /// struct only says which bytes it multiplies.
    /// The two device buffers one dequantised expert occupies: gate/up as
    /// `[2 * intermediate, hidden]` bf16 and down as `[hidden, intermediate]`
    /// bf16. They are allocated **before** the fetch pool is measured, because
    /// they are VRAM the pool cannot have: with 48 layers bound the free VRAM
    /// beside the arena is 41 MB, one expert's staging is 23 MB and a slab is
    /// 2.7 MB, so a pool sized without them takes the room they need and the
    /// forward dies at the first block (measured, stage R).
    const DeviceStaging = struct {
        gate_up: cuda_context.DeviceBuffer,
        down: cuda_context.DeviceBuffer,

        fn bytes(config: ref_fixtures.RefConfig) u64 {
            assert(config.hidden_size > 0);
            assert(config.moe_intermediate_size > 0);

            const hidden: u64 = config.hidden_size;
            const inter: u64 = config.moe_intermediate_size;
            return std.mem.alignForward(u64, 2 * inter * hidden * 2, placement.page_bytes) +
                std.mem.alignForward(u64, hidden * inter * 2, placement.page_bytes);
        }

        fn allocate(config: ref_fixtures.RefConfig) !DeviceStaging {
            assert(DeviceStaging.bytes(config) > 0);

            const hidden: u64 = config.hidden_size;
            const inter: u64 = config.moe_intermediate_size;
            const gate_up = try cuda_context.DeviceBuffer.allocate(
                std.mem.alignForward(u64, 2 * inter * hidden * 2, placement.page_bytes),
            );
            errdefer gate_up.free();
            const down = try cuda_context.DeviceBuffer.allocate(
                std.mem.alignForward(u64, hidden * inter * 2, placement.page_bytes),
            );
            errdefer down.free();
            return .{ .gate_up = gate_up, .down = down };
        }

        fn check(self: DeviceStaging) void {
            assert(self.gate_up.bytes > 0);
            assert(self.down.bytes > 0);
        }
    };

    /// The most moves one `prepare` batch can issue: one token's whole route.
    /// The provider's `addresses`/`moves` arrays are this wide and the tier's
    /// pending ledger is this wide, so a wider route is a refusal, not a
    /// silently truncated batch.
    const batch_slot_max: usize = 32;

    /// One in-flight fetch the compute stream has not waited for yet.
    const PendingSlab = struct {
        /// The tier address being fetched, or `SlabAddress.none` once consumed.
        address: multi.SlabAddress = multi.SlabAddress.none,
        /// The fetch lane carrying it and the lane bounce whose `landed` event
        /// says it arrived. Two bounces per lane, so the lane alone does not
        /// name the copy: the slot does.
        lane: u8 = multi.no_lane,
        slot: u8 = multi.no_bounce,
    };

    /// `INFERNO_ROUTE_PROFILE`: where this rank's routing profile is written.
    ///
    /// Resolved once, at tier open, because the counter is an allocation and
    /// this core does not allocate after init. An empty value is a refusal: a
    /// prefix of nothing names a file in the working directory, which is not a
    /// measurement anyone asked for.
    fn routeProfileWriter(rank: u32) !?route_profile.Writer {
        assert(rank < placement.rank_count);

        const prefix = std.posix.getenv(route_profile.variable) orelse return null;
        if (prefix.len == 0) {
            return BindError.OutOfRange;
        } else {
            assert(prefix.len > 0);
        }
        const writer = try route_profile.Writer.init(
            std.heap.page_allocator,
            prefix,
            rank,
        );
        std.debug.print(
            "loaded: route profile on, rank {d} writes {s} at the end of every forward\n",
            .{ rank, writer.path },
        );
        return writer;
    }

    const TierProvider = struct {
        model: *Model,
        tier: *multi.ExpertTier,
        /// Experts of one layer the tier addresses: the same number the tier
        /// was opened with, so the provider cannot invent a second space.
        owners: u32,
        /// The **global** expert id the tier's local expert 0 is. Zero for a
        /// replica plan, whose tier spans the whole layer; `rank *
        /// experts_per_rank` for an expert-parallel one, whose tier is the
        /// rank's own shard. `address` is the only reader.
        first_expert: u32,
        /// The **global** layer the tier's local layer 0 is: 0 for every mode but
        /// a layer split, whose tier covers its own 12-layer range, and the
        /// number of layers the tier covers is `layers`. `address` is the only
        /// reader.
        first_layer: u32,
        /// Layers the tier's address space spans: the whole schedule, or the
        /// layer split's range.
        layers: u32,
        /// The layer the oracle accounting was begun for.
        measured_layer: u32,
        tokens: u32,
        top_k: u32,
        image: cuda_context.PinnedHostBuffer,
        gate_up_host: []u16,
        down_host: []u16,
        gate_up_pinned: cuda_context.PinnedHostBuffer,
        down_pinned: cuda_context.PinnedHostBuffer,
        gate_up_device: cuda_context.DeviceBuffer,
        down_device: cuda_context.DeviceBuffer,
        scratch: []f32,
        input: []f32,
        oracle_config: ref_fixtures.RefConfig,
        oracle_weights: ref_moe.Weights,
        oracle_scratch: ref_moe.Scratch,
        oracle_gate_up: []f32,
        oracle_down: []f32,
        /// The routed sum the oracle expects, accumulated one expert at a
        /// time as the tier serves them. `ref_moe.forward_experts` cannot be
        /// used here: it re-reads every selected expert's weights, and this
        /// provider holds one dequantised buffer per projection, so all
        /// experts would be recomputed from the last one fetched (stage L).
        oracle_routed: []f32,
        router: []f32,
        shared: SharedWeights,
        device_gate_up: []f32,
        device_act: []f32,
        device_down: []f32,
        accum_gate_up: RmsAccum = .{},
        accum_act: RmsAccum = .{},
        accum_down: RmsAccum = .{},
        hot_selected: u32 = 0,
        cold_selected: u32 = 0,
        cold_fetched: u32 = 0,
        /// Host wall time `prepare` spent: assembling the cold slabs and
        /// queueing their copies. It is **not** the fetch's duration: with the
        /// pipeline the copies run on the fetch lanes while the compute stream
        /// works, and the device-side numbers are
        /// `ExpertTier.fetch_span_ns` / `fetch_exposed_ns`.
        prepare_ns: u64 = 0,
        /// The batch the tier is currently fetching: one entry per move, the
        /// slab address it fills and the lane carrying it. `slab()` consumes an
        /// entry by making the compute stream wait for exactly that lane's copy
        /// before the product reads the bytes, which is what lets the first
        /// expert multiply while the rest are still in flight.
        pending: [batch_slot_max]PendingSlab = [_]PendingSlab{.{}} ** batch_slot_max,
        pending_count: u32 = 0,
        /// Whether this batch has issued copies whose lane's copy the compute
        /// stream has not yet been told to wait for. The first product records
        /// the batch's `need` timestamp (see `ExpertTier.recordNeed`).
        pending_need: bool = false,
        /// `INFERNO_EXPERT_STREAM`: this rank's tier is a stream, so nothing
        /// here plans residency. `prepare` issues nothing and evicts nothing,
        /// `streamAhead` copies every slab of the tier once per walk in fixed
        /// (layer, expert) order into the tier's ring (`multi.streamSlot`), and
        /// `slab()` waits the copy of exactly the slab the walk reads.
        stream: bool = false,
        /// The stream's next slab ordinal to issue: `0 .. slab_count`, in the
        /// tier's own ascending address order, which is layer-major and
        /// therefore (layer, then expert).
        stream_cursor: u32 = 0,
        /// Slabs of lookahead the stream keeps in flight
        /// (`multi.stream_window_slabs`, clamped to the ring's width).
        stream_window: u32 = 0,
        /// The slab ordinal the walk has **passed**, which is not the same as
        /// the last one it read: a layer's route names only the experts it
        /// routed, and a stream copies all of a layer's slabs whether or not the
        /// router asked for them. The window is `cursor - consumed`, so a
        /// stream's depth stays honest on a route that skips slabs.
        stream_consumed: u32 = 0,
        /// The local layer the last `streamAhead` was called for. A layer that
        /// goes *backwards* is a new walk over the same tier, and the stream
        /// restarts from that layer's first needed slab.
        stream_layer: u32 = 0,
        stream_started: bool = false,
        /// Slabs the stream has issued and copies it has queued, so an arm that
        /// changed nothing says so.
        stream_fetched: u64 = 0,
        stream_issues: u64 = 0,
        /// The expert-blob prefetch ring's depth in slabs
        /// (`INFERNO_PREFETCH_RING`): how many slabs of **this layer's own
        /// route** may be fetched ahead of the batch the compute stream is on.
        /// Zero is the shipped pipeline, in which `prepare` is the only issuer
        /// and one batch is the whole lookahead.
        ///
        /// The route set is the deepest legal lookahead: layer `L+1`'s route
        /// needs layer `L`'s output, so it cannot be known while `L` computes
        /// (`observeRoute` records that prediction and it is not used for
        /// supply). What *is* known, in one piece, is the rest of the current
        /// layer's route (`planRoutedPairs` groups it before the walk starts),
        /// and that is what the ring issues.
        ring_depth: u32 = 0,
        /// Per tier slab address, the lane and bounce its in-flight copy is on
        /// (`no_lane` when nothing is in flight). Indexed by the address, not
        /// by a batch position, because the copy that fills a slab this batch
        /// reads may have been issued by a ring tranche batches ago: one probe
        /// per product answers it either way, and a slab is in flight at most
        /// once.
        ring_lane: []u8 = &.{},
        ring_bounce: []u8 = &.{},
        /// Slabs in flight, so the ring's room is a count instead of a scan.
        ring_inflight: u32 = 0,
        /// The ring's plan buffer: at most `ring_depth` moves a tranche.
        ring_moves: []multi.Move = &.{},
        /// The addresses one tranche is about to plan, so a slab already
        /// resident or already in flight is not planned twice.
        ring_addresses: [multi.prefetch_ring_depth_max]multi.SlabAddress =
            [_]multi.SlabAddress{multi.SlabAddress.none} **
            multi.prefetch_ring_depth_max,
        /// Slabs the ring fetched ahead and the number of tranches it issued:
        /// the mechanism's own count, so an arm that changed nothing says so.
        ring_fetched: u64 = 0,
        ring_tranches: u64 = 0,
        finite: u32 = 0xf,
        pool_slots: u32,
        /// The most experts one `prepare` batch may hold: one token's whole
        /// route, or the pool's size when the pool is smaller. The pool
        /// itself may be larger — it is the LRU's capacity across tokens, not
        /// the batch width — and `exec.moeBlockRouted` refuses a batch wider
        /// than one route, so this is the number it sees.
        batch_slots: u32,
        /// Whether this provider also computes the fp32 oracle while it serves
        /// the tier. The forward's provider does not: it fetches, and
        /// `exec.Model` does the arithmetic. The stage-L measurement run sets
        /// it, and every oracle field below is empty otherwise.
        measure: bool,
        /// **The device route directory** (W13-DS mechanism (a)): the three
        /// device tables the resolver kernel reads and the status record it
        /// writes, with the tier's two device regions as constants. `null` when
        /// this tier cannot serve the device route path (a stream, the prefetch
        /// ring), which is what `exec.Model.deviceRouteEligible` reads.
        ///
        /// The tables live here because residency is the tier's: `init` fills
        /// the directory from the tier as it stands and `prepare` rewrites an
        /// entry for every move it plans, so the device reads the residency the
        /// host just decided instead of a second copy of it.
        route: ?exec.Model.RouteProvider = null,
        /// The directory's host shadow: the same `[layers * owners]` words the
        /// device holds, kept because a move changes one entry and a device row
        /// is written whole. Owned beside `route` and empty when it is null.
        route_host: []u32 = &.{},
        /// The routing profile (`INFERNO_ROUTE_PROFILE`), when the operator
        /// asked for one: every (layer, expert) this rank routed, counted at
        /// the one site that sees a batch before it is fetched. Null is the
        /// instrument off, which costs the token path nothing.
        profile: ?route_profile.Writer,
        /// Which experts each **global** layer's route touched this forward, one
        /// bit per expert id (`experts_total`), so the per-layer table can say
        /// how much of a layer's 512 the router actually asks for. It is the
        /// route mass a stage pays for, and it is a property of the router and
        /// not of the tier: a streamed slab is copied whether or not the route
        /// names it, which is exactly why the two have to be read side by side.
        ///
        /// Recorded at the one site that sees a batch before it is fetched
        /// (`prepare`), which already translates every selected expert to a slab
        /// address - so the set test costs a byte update beside an address
        /// computation. Zeroed per forward by `resetRouted`.
        routed_bits: [placement.layer_count][placement.experts_total / 8]u8 =
            [_][placement.experts_total / 8]u8{
                [_]u8{0} ** (placement.experts_total / 8),
            } ** placement.layer_count,
        /// Distinct experts `routed_bits` holds per layer: the popcount, kept as
        /// a count so the table's print does not scan 64 KiB.
        routed_count: [placement.layer_count]u32 =
            [_]u32{0} ** placement.layer_count,
        /// **Live route mass per slab**, in the tier's own address space:
        /// how many times this rank has selected each `(layer, expert)` since
        /// the process started.
        ///
        /// `routed_bits` answers "was this expert selected", which is a presence
        /// bitmap and cannot rank anything; the replacement policy needs a
        /// *frequency*, and the only one in the tree was a profile file
        /// (`INFERNO_ROUTE_PROFILE`), which an online placement must not need.
        /// Counted at `prepare`, the one site that already translates every
        /// selected expert to a slab address, so the count costs an increment
        /// beside an address computation. Never reset: the mass is what the
        /// chunk boundary re-weights the victim rule with (`setWeights`), and a
        /// per-forward count would re-learn the same chunk every time.
        /// Sized by the **widest** tier this process can have - a replica
        /// deployment's whole model, `layer_count x experts_total` - because the
        /// index is the slab's address in *this tier's* space, which is 6,144
        /// under a layer split and 24,576 in replica. Sizing it by the per-rank
        /// constant indexed past its end in replica (found as
        /// `index out of bounds: index 6144, len 6144`).
        mass: [placement.layer_count * placement.experts_total]u32 =
            [_]u32{0} ** (placement.layer_count * placement.experts_total),

        fn init(
            model: *Model,
            tier: *multi.ExpertTier,
            owners: u32,
            tokens: u32,
            staging: DeviceStaging,
            ring_depth: u32,
        ) !TierProvider {
            assert(tokens > 0);
            assert(model.hidden > 0);
            assert(owners >= placement.experts_per_rank);
            assert(ring_depth <= multi.prefetch_ring_depth_max);
            staging.check();

            const allocator = std.heap.page_allocator;
            const config = try config_bridge.toRefConfig(
                &model.plan.loaded.manifest.text.config,
            );
            var oracle_config = config;
            oracle_config.max_position_embeddings = tokens;
            const hidden: usize = config.hidden_size;
            const intermediate: usize = config.moe_intermediate_size;
            const gate_values = 2 * intermediate * hidden;
            const pool_slots: u32 = @intCast(tier.device_slot_count -
                tier.hot_slot_count);
            assert(pool_slots > 0);
            const batch_slots = @min(pool_slots, config.num_experts_per_tok);
            assert(batch_slots > 0);
            var provider = TierProvider{
                .model = model,
                .tier = tier,
                .owners = owners,
                .first_expert = if (owners == placement.experts_total)
                    0
                else
                    placement.experts_per_rank * model.rank,
                .first_layer = model.tier_first_layer,
                .layers = model.tier_layers,
                .measured_layer = 0,
                .tokens = tokens,
                .top_k = config.num_experts_per_tok,
                .image = try cuda_context.PinnedHostBuffer.allocate(
                    tier.geometry.slab_stride_bytes,
                ),
                .gate_up_host = undefined,
                .down_host = undefined,
                .gate_up_pinned = undefined,
                .down_pinned = undefined,
                .gate_up_device = undefined,
                .down_device = undefined,
                .scratch = undefined,
                .input = undefined,
                .oracle_config = oracle_config,
                .oracle_weights = undefined,
                .oracle_scratch = undefined,
                .oracle_gate_up = undefined,
                .oracle_down = undefined,
                .oracle_routed = undefined,
                .router = undefined,
                .shared = undefined,
                .device_gate_up = undefined,
                .device_act = undefined,
                .device_down = undefined,
                .pool_slots = pool_slots,
                .batch_slots = batch_slots,
                .measure = false,
                .profile = try routeProfileWriter(model.rank),
            };
            errdefer provider.image.free();
            provider.gate_up_host = try allocator.alloc(u16, gate_values);
            errdefer allocator.free(provider.gate_up_host);
            const down_values = hidden * intermediate;
            provider.down_host = try allocator.alloc(u16, down_values);
            errdefer allocator.free(provider.down_host);
            const gate_bytes = @as(u64, gate_values) * @sizeOf(u16);
            const down_bytes = @as(u64, down_values) * @sizeOf(u16);
            provider.gate_up_pinned = try cuda_context.PinnedHostBuffer.allocate(
                std.mem.alignForward(u64, gate_bytes, placement.page_bytes),
            );
            errdefer provider.gate_up_pinned.free();
            provider.down_pinned = try cuda_context.PinnedHostBuffer.allocate(
                std.mem.alignForward(u64, down_bytes, placement.page_bytes),
            );
            errdefer provider.down_pinned.free();
            // The two device buffers arrive allocated: they are VRAM the fetch
            // pool must not spend, so `openTier` takes them before it measures
            // how much room the pool has (`DeviceStaging`).
            provider.gate_up_device = staging.gate_up;
            provider.down_device = staging.down;
            provider.scratch = try allocator.alloc(f32, gate_values);
            errdefer allocator.free(provider.scratch);
            provider.input = &.{};
            provider.oracle_weights = emptyMoeWeights();
            provider.shared = SharedWeights{
                .gate = &.{},
                .up = &.{},
                .down = &.{},
                .logit = &.{},
                .flat = &.{},
            };
            provider.oracle_gate_up = &.{};
            provider.oracle_down = &.{};
            provider.oracle_routed = &.{};
            provider.router = &.{};
            provider.device_gate_up = &.{};
            provider.device_act = &.{};
            provider.device_down = &.{};
            provider.oracle_scratch = undefined;
            // The prefetch ring's own tables, sized once (`INFERNO_PREFETCH_RING`;
            // empty when the ring is off, which is the shipped path). One entry
            // per tier address, so an in-flight slab is found by its address and
            // not by which batch asked for it.
            provider.ring_depth = ring_depth;
            // **One table for both supply mechanisms**, because they answer the
            // same question: which (lane, bounce) carries a given slab's copy
            // right now. A stream's window is bounded by the ring it copies
            // into, not by the pool it borrows - the ring *is* the tier.
            provider.stream = model.tier_stream;
            provider.stream_window = if (provider.stream)
                @min(multi.stream_window_slabs, tier.device_slot_count - 1)
            else
                0;
            if (provider.stream) {
                assert(ring_depth == 0);
                assert(provider.stream_window > 0);
            } else {
                assert(provider.stream_window == 0);
            }
            if (ring_depth > 0 or provider.stream) {
                assert(tier.geometry.slab_count > 0);
                assert(provider.stream or ring_depth <= provider.pool_slots / 2);
                provider.ring_lane = try allocator.alloc(u8, tier.geometry.slab_count);
                errdefer allocator.free(provider.ring_lane);
                provider.ring_bounce = try allocator.alloc(u8, tier.geometry.slab_count);
                errdefer allocator.free(provider.ring_bounce);
                @memset(provider.ring_lane, multi.no_lane);
                @memset(provider.ring_bounce, multi.no_bounce);
                const moves = if (provider.stream)
                    provider.stream_window
                else
                    ring_depth;
                provider.ring_moves = try allocator.alloc(multi.Move, moves);
                errdefer allocator.free(provider.ring_moves);
            } else {
                assert(ring_depth == 0);
                assert(!provider.stream);
            }
            // **The device route directory** (W13-DS §5.2). Four page-scale
            // side allocations beside the arena, sized from this tier's own
            // layer range and expert width so a layout that over-indexes
            // cannot be built:
            //
            //   dir      u32 [layers * owners]     slot number, or `no_slot`
            //   scale2   f32 [layers * owners * 2] gate/up and down `scale_2`
            //   extents  u64 [layers * 12]         the layer's twelve extents
            //   status   u32 [1 + top_k]           the resolver's miss flag
            //                                      then its resolved slots
            //
            // A tier that cannot answer a directory - a stream, whose slots
            // are arithmetic and whose walk copies every slab, and the prefetch
            // ring, which issues copies the resolver's launch does not wait for
            // - publishes none, and `exec.Model.deviceRouteEligible` then reads
            // the eager path.
            if (!provider.stream and ring_depth == 0) {
                assert(model.slab_index != null);
                provider.route = try provider.openRouteDirectory(tier, owners);
            } else {
                assert(provider.route == null);
            }
            assert(provider.pool_slots > 0);
            return provider;
        }

        /// Allocates the device route directory and fills it from the tier and
        /// the slab index as they stand: residency from `residentSlot`, the
        /// scales and extents from the index, which is immutable.
        ///
        /// One walk of the tier's own address space per process (7,168 entries
        /// at a layer split), once, at open. The three fills are three copies
        /// under three barriers: this is the open path, not the token path.
        fn openRouteDirectory(
            provider: *TierProvider,
            tier: *const multi.ExpertTier,
            owners: u32,
        ) !exec.Model.RouteProvider {
            const layers: u32 = provider.layers;
            assert(layers > 0 and owners > 0);
            const config = provider.oracle_config;
            const top_k: u32 = config.num_experts_per_tok;
            assert(top_k > 0);
            const entries: u64 = @as(u64, layers) * owners;
            const extents_per_layer: u32 = shard.slab_record_max;
            var route = exec.Model.RouteProvider{
                .dir = try cuda_context.DeviceBuffer.allocate(
                    std.mem.alignForward(u64, entries * 4, placement.page_bytes),
                ),
                .scale2 = undefined,
                .extents = undefined,
                .status = undefined,
                .rows_status = undefined,
                .hot_base = tier.hot.pointer,
                .pool_base = tier.pool.pointer,
                .slot_stride = tier.geometry.slab_stride_bytes,
                .hot_slots = tier.hot_slot_count,
                .first_layer = provider.first_layer,
                .layers = layers,
                .owners = owners,
                .resolved = resolved,
            };
            errdefer route.dir.free();
            route.scale2 = try cuda_context.DeviceBuffer.allocate(
                std.mem.alignForward(u64, entries * 8, placement.page_bytes),
            );
            errdefer route.scale2.free();
            route.extents = try cuda_context.DeviceBuffer.allocate(
                std.mem.alignForward(
                    u64,
                    @as(u64, layers) * extents_per_layer * 8,
                    placement.page_bytes,
                ),
            );
            errdefer route.extents.free();
            // **The status records share the model's `finite_mask` page.** The
            // one-row records take the page's first 4 KiB past the 8-byte
            // finiteness word; the rows form's 640-byte records follow past
            // them (`route_rows_status_offset_bytes`). Both are borrowed views
            // of the page the model owns and outlives the provider, so a
            // speculative step reads the mask and every layer's record in the
            // one copy `finishFiniteness` already makes and there are no
            // extra allocations to free.
            const mask = provider.model.exec_model.finite_mask;
            assert(mask.pointer != 0 and mask.bytes >= exec.finite_mask_page_bytes);
            assert(exec.route_status_offset_bytes +
                @as(u64, layers) * exec.route_status_stride_bytes <= mask.bytes);
            assert((@as(u64, top_k) + 1) * 4 <= exec.route_status_stride_bytes);
            route.status = state_module.view(
                &mask,
                exec.route_status_offset_bytes,
                mask.bytes - exec.route_status_offset_bytes,
            );
            assert(top_k <= @import("../kernels/moe.zig").route_resolve_max_topk);
            assert((@as(u64, 2) +
                @as(u64, @import("../kernels/moe.zig").dense_row_rows_max) * top_k) *
                4 <= exec.route_rows_status_stride_bytes);
            assert(exec.route_rows_status_offset_bytes +
                @as(u64, layers) * exec.route_rows_status_stride_bytes <=
                mask.bytes);
            route.rows_status = state_module.view(
                &mask,
                exec.route_rows_status_offset_bytes,
                @as(u64, layers) * exec.route_rows_status_stride_bytes,
            );
            assert(route.dir.bytes >= entries * 4);
            assert(route.scale2.bytes >= entries * 8);
            assert(route.extents.bytes >=
                @as(u64, layers) * extents_per_layer * 8);
            // The two regions `deviceSlot` reads are two allocations; a slot
            // number is only an address beside both of them and the stride.
            assert(route.slot_stride == tier.geometry.slab_stride_bytes);
            assert(route.hot_slots == tier.hot_slot_count);
            assert(route.hot_slots == 0 or route.hot_base != 0);

            const allocator = std.heap.page_allocator;
            const dir = try allocator.alloc(u32, @intCast(entries));
            errdefer allocator.free(dir);
            provider.route_host = dir;
            const scale2 = try allocator.alloc(f32, @intCast(entries * 2));
            defer allocator.free(scale2);
            const extent_rows = try allocator.alloc(
                u64,
                @as(usize, layers) * extents_per_layer,
            );
            defer allocator.free(extent_rows);
            const index = provider.model.slab_index orelse
                return BindError.MissingTensor;
            assert(index.layers == layers);
            assert(index.owners == owners);
            assert(index.first_layer == provider.first_layer);
            for (0..layers) |layer_index| {
                const layer: u32 = @intCast(layer_index);
                // **One extent row a layer.** Every expert of a layer has the
                // same in-image layout (`shard.requireSameLayout` refuses a
                // manifest that disagrees), and the claim is re-checked here
                // for every expert rather than trusted: this table is what the
                // resolver's pointer arithmetic reads.
                const first = index.meta(layer, 0);
                for (first.extents, 0..) |extent, at| {
                    extent_rows[layer_index * extents_per_layer + at] =
                        extent.offset;
                }
                for (0..owners) |expert_index| {
                    const expert: u32 = @intCast(expert_index);
                    const at = layer_index * owners + expert_index;
                    const meta = index.meta(layer, expert);
                    for (meta.extents, 0..) |extent, k| {
                        assert(extent.offset ==
                            extent_rows[layer_index * extents_per_layer + k]);
                    }
                    assert(meta.scales[0] == meta.scales[1]);
                    scale2[at * 2] = meta.scales[0];
                    scale2[at * 2 + 1] = meta.scales[2];
                    const address =
                        multi.SlabAddress.layerMajor(layer, expert, owners);
                    assert(address.index() == at);
                    dir[at] = tier.residentSlot(address) orelse multi.no_slot;
                }
            }
            const state = &provider.model.exec_model.state;
            try state.uploadRawAt(&route.dir, std.mem.sliceAsBytes(dir), .other);
            try state.uploadRawAt(&route.scale2, std.mem.sliceAsBytes(scale2), .other);
            try state.uploadRawAt(
                &route.extents,
                std.mem.sliceAsBytes(extent_rows),
                .other,
            );
            // The directory's residency bit is the slot number: `multi.no_slot`
            // and `moe.route_no_slot` are one value, and the kernel's constant
            // is that one.
            assert(multi.no_slot == @import("../kernels/moe.zig").route_no_slot);
            return route;
        }

        /// Allocates the oracle accounting beside the same fetch path: the
        /// stage-L measurement's input, the widened router and shared expert,
        /// the per-expert f32 buffers and the device copies of the products.
        /// A provider that never calls this fetches only, which is what the
        /// forward needs and all it pays for.
        fn beginMeasure(
            provider: *TierProvider,
            layer: u32,
            input: []const f32,
        ) !void {
            assert(!provider.measure);
            assert(layer < placement.layer_count);
            // The measurement may cover fewer tokens than one forward is
            // allowed to: `provider.tokens` is the state's 66-token bound and
            // the probes measure five. The oracle buffers are sized for the
            // bound, so the shorter input is a prefix of them, not a second
            // shape.
            assert(input.len % provider.model.hidden == 0);
            const measure_tokens = input.len / provider.model.hidden;
            assert(measure_tokens > 0 and measure_tokens <= provider.tokens);

            const allocator = std.heap.page_allocator;
            const layers = provider.model.plan.loaded.manifest.layers;
            const manifest_layer = &layers[layer];
            provider.measured_layer = layer;
            const config = provider.oracle_config;
            const hidden: usize = config.hidden_size;
            const intermediate: usize = config.moe_intermediate_size;
            const gate_values = 2 * intermediate * hidden;
            const down_values = hidden * intermediate;
            provider.input = try allocator.alloc(f32, input.len);
            errdefer allocator.free(provider.input);
            @memcpy(provider.input, input);
            provider.oracle_gate_up = try allocator.alloc(f32, gate_values);
            errdefer allocator.free(provider.oracle_gate_up);
            provider.oracle_down = try allocator.alloc(f32, down_values);
            errdefer allocator.free(provider.oracle_down);
            provider.oracle_routed = try allocator.alloc(
                f32,
                @as(usize, provider.tokens) * hidden,
            );
            errdefer allocator.free(provider.oracle_routed);
            @memset(provider.oracle_routed, 0);
            provider.router = try provider.model.widenIntoAlloc(
                manifest_layer.router_gate,
                config.num_experts * hidden,
            );
            errdefer allocator.free(provider.router);
            provider.shared = try provider.model.sharedWeights();
            errdefer provider.shared.deinit();
            provider.device_gate_up = try allocator.alloc(f32, gate_values);
            errdefer allocator.free(provider.device_gate_up);
            provider.device_act = try allocator.alloc(f32, intermediate);
            errdefer allocator.free(provider.device_act);
            provider.device_down = try allocator.alloc(f32, down_values);
            errdefer allocator.free(provider.device_down);
            provider.oracle_scratch = try ref_moe.Scratch.init(
                allocator,
                &provider.oracle_config,
            );
            errdefer provider.oracle_scratch.deinit(allocator);
            var weights = ref_moe.Weights{
                .router = provider.router,
                .gate_proj = undefined,
                .up_proj = undefined,
                .down_proj = undefined,
                .shared_gate = provider.shared.gate,
                .shared_up = provider.shared.up,
                .shared_down = provider.shared.down,
                .shared_gate_logit = provider.shared.logit,
            };
            for (&weights.gate_proj) |*slot| slot.* = &.{};
            for (&weights.up_proj) |*slot| slot.* = &.{};
            for (&weights.down_proj) |*slot| slot.* = &.{};
            provider.oracle_weights = weights;
            provider.hot_selected = 0;
            provider.cold_selected = 0;
            provider.cold_fetched = 0;
            provider.finite = 0xf;
            provider.accum_gate_up = .{};
            provider.accum_act = .{};
            provider.accum_down = .{};
            provider.measure = true;
            assert(provider.oracle_gate_up.len > 0);
        }

        /// Frees the oracle accounting, returning the provider to fetch-only:
        /// the forward and the stage-L harness share one provider and one set
        /// of device staging buffers, so the measurement cannot double them.
        fn endMeasure(provider: *TierProvider) void {
            assert(provider.measure);
            const allocator = std.heap.page_allocator;
            provider.oracle_scratch.deinit(allocator);
            allocator.free(provider.device_down);
            allocator.free(provider.device_act);
            allocator.free(provider.device_gate_up);
            provider.shared.deinit();
            allocator.free(provider.router);
            allocator.free(provider.oracle_routed);
            allocator.free(provider.oracle_down);
            allocator.free(provider.oracle_gate_up);
            allocator.free(provider.input);
            provider.device_gate_up = &.{};
            provider.device_act = &.{};
            provider.device_down = &.{};
            provider.input = &.{};
            provider.oracle_gate_up = &.{};
            provider.oracle_down = &.{};
            provider.oracle_routed = &.{};
            provider.router = &.{};
            provider.shared = SharedWeights{
                .gate = &.{},
                .up = &.{},
                .down = &.{},
                .logit = &.{},
                .flat = &.{},
            };
            provider.oracle_weights = emptyMoeWeights();
            provider.measure = false;
            assert(!provider.measure);
        }

        fn deinit(provider: *TierProvider) void {
            assert(provider.tokens > 0);
            const allocator = std.heap.page_allocator;
            if (provider.measure) {
                provider.endMeasure();
            } else {
                assert(provider.measure == false);
            }
            allocator.free(provider.scratch);
            provider.down_device.free();
            provider.gate_up_device.free();
            provider.down_pinned.free();
            provider.gate_up_pinned.free();
            allocator.free(provider.down_host);
            allocator.free(provider.gate_up_host);
            // **One table for both supply mechanisms** (`init` below allocates
            // it for a stream as well as for a ring), so it is freed for both:
            // `ring_depth` is zero on a stream, and testing it alone leaked the
            // three tables and tripped the "nothing was allocated" assertion on
            // the way out.
            if (provider.ring_depth > 0 or provider.stream) {
                assert(provider.ring_lane.len > 0);
                allocator.free(provider.ring_moves);
                allocator.free(provider.ring_bounce);
                allocator.free(provider.ring_lane);
                provider.ring_moves = &.{};
                provider.ring_bounce = &.{};
                provider.ring_lane = &.{};
            } else {
                assert(provider.ring_lane.len == 0);
            }
            provider.image.free();
            if (provider.route) |*route| {
                assert(provider.route_host.len > 0);
                allocator.free(provider.route_host);
                provider.route_host = &.{};
                route.dir.free();
                route.scale2.free();
                route.extents.free();
                // `route.status` and `route.rows_status` borrow the model's
                // `finite_mask` page; the model frees it.
                provider.route = null;
            } else {
                assert(provider.route_host.len == 0);
            }
            if (provider.profile) |*profile| {
                profile.deinit(allocator);
                provider.profile = null;
            } else {
                assert(provider.profile == null);
            }
        }

        /// One finished forward, counted and written out. The file a later
        /// process's planner reads is therefore the run's **cumulative**
        /// profile - the last write wins - and a run that cannot write it says
        /// so and drops the instrument instead of failing a measurement it was
        /// only supposed to observe.
        fn finishProfile(provider: *TierProvider) void {
            assert(provider.tokens > 0);
            assert(provider.profile == null or
                provider.profile.?.counts.len == route_profile.rows);

            if (provider.profile) |*profile| {
                profile.endForward();
                profile.dump() catch |err| {
                    std.debug.print(
                        "loaded: route profile {s}: {s} - instrument off\n",
                        .{ profile.path, @errorName(err) },
                    );
                    profile.deinit(std.heap.page_allocator);
                    provider.profile = null;
                    return;
                };
            } else {
                assert(provider.profile == null);
            }
        }

        /// The forward's provider: the hot path, which multiplies the tier's
        /// packed NVFP4 slab where the tier holds it. `fetch`/`observe` are the
        /// staged path's entry points and refuse under this purpose.
        fn interfaceSlab(provider: *TierProvider) exec.Model.ExpertProvider {
            assert(provider.pool_slots > 0);
            assert(provider.batch_slots > 0);
            return .{
                .user = @ptrCast(provider),
                .capacity = provider.batch_slots,
                .purpose = .slab,
                .prepare = prepare,
                .ringAhead = if (provider.stream)
                    streamAhead
                else if (provider.ring_depth > 0)
                    ringAhead
                else
                    null,
                .noteReads = noteReads,
                .fetch = refuseStagedFetch,
                .slab = slab,
                .route = provider.route,
                .observe = refuseStagedObserve,
            };
        }

        /// The measurement path's provider: the same tier, dequantised on the
        /// host into bf16 matrices so stage L's per-expert oracle has the same
        /// bytes to compare against. `slab` refuses under this purpose.
        fn interfaceStaged(provider: *TierProvider) exec.Model.ExpertProvider {
            assert(provider.pool_slots > 0);
            assert(provider.batch_slots > 0);
            return .{
                .user = @ptrCast(provider),
                .capacity = provider.batch_slots,
                .purpose = .staged,
                .prepare = refuseStagedPrepare,
                .ringAhead = null,
                .noteReads = noteReads,
                .fetch = fetch,
                .slab = refuseSlab,
                // A staged provider dequantises on the host: it has no packed
                // slab to resolve a route against.
                .route = null,
                .observe = observe,
            };
        }

        /// The tier address of a **global** expert id on this rank.
        ///
        /// A replica plan's tier spans the whole layer (`owners ==
        /// experts_total`), so the id is the address. An expert-parallel tier
        /// spans only this rank's shard, so the id is translated to the local
        /// index, and a peer's expert is refused here rather than read as
        /// another expert's slab. One spelling: every fetch, product and read
        /// marker goes through it, and it returns the arena's own type so a
        /// slot number cannot stand in for an address.
        fn tierAddressOf(
            provider: *const TierProvider,
            layer: u32,
            expert: u32,
        ) !multi.SlabAddress {
            assert(layer < placement.layer_count);
            assert(expert < layer_expert_count);

            return multi.SlabAddress.layerMajor(
                try provider.localLayer(layer),
                try provider.localExpert(expert),
                provider.owners,
            );
        }

        /// The layer offset a **global** layer has in this rank's tier: the
        /// identity for every mode but a layer split, whose tier starts at its
        /// own first layer. One spelling, because the tier's address space and
        /// the slab index's rows are the same interval - a global index reaching
        /// either would name another rank's layer.
        fn localLayer(provider: *const TierProvider, layer: u32) !u32 {
            assert(layer < placement.layer_count);
            assert(provider.layers > 0);

            if (layer < provider.first_layer or
                layer >= provider.first_layer + provider.layers)
            {
                return error.ExpertNotInShard;
            } else {
                assert(layer >= provider.first_layer);
                assert(layer < provider.first_layer + provider.layers);
            }
            return layer - provider.first_layer;
        }

        /// The same translation for the slab index, which is keyed by the
        /// tier's address space too: a peer's expert is refused here, never
        /// looked up as another expert's twelve extents and three scales.
        fn localExpert(provider: *const TierProvider, expert: u32) !u32 {
            assert(expert < layer_expert_count);
            assert(provider.owners > 0);

            if (provider.owners == placement.experts_total) {
                assert(provider.first_expert == 0);
                return expert;
            } else {
                if (expert < provider.first_expert or
                    expert >= provider.first_expert + provider.owners)
                {
                    return error.ExpertNotInShard;
                } else {
                    assert(expert >= provider.first_expert);
                    assert(expert < provider.first_expert + provider.owners);
                }
                return expert - provider.first_expert;
            }
        }

        /// A `.slab` provider holds no dequantised matrices: asking it for one
        /// is a caller that wanted the reference path and named the fast one.
        fn refuseStagedFetch(
            user: *anyopaque,
            layer: u32,
            expert: u32,
        ) anyerror!exec.Model.RoutedExpert {
            assert(@intFromPtr(user) != 0);
            assert(expert < layer_expert_count);
            assert(layer < placement.layer_count);
            return error.ProviderPurposeMismatch;
        }

        fn refuseStagedObserve(
            user: *anyopaque,
            expert: u32,
            token: u32,
            gate_up: cuda_context.DeviceBuffer,
            act: cuda_context.DeviceBuffer,
            down: cuda_context.DeviceBuffer,
        ) anyerror!void {
            assert(@intFromPtr(user) != 0);
            assert(expert < layer_expert_count);
            assert(token < exec.tokens_max);
            assert(gate_up.bytes > 0 and act.bytes > 0 and down.bytes > 0);
            return error.ProviderPurposeMismatch;
        }

        /// A `.staged` provider has no packed views: its slab bytes were
        /// dequantised on the host, so the fast path cannot run over them.
        fn refuseSlab(
            user: *anyopaque,
            layer: u32,
            expert: u32,
        ) anyerror!exec.Model.RoutedSlab {
            assert(@intFromPtr(user) != 0);
            assert(expert < layer_expert_count);
            assert(layer < placement.layer_count);
            return error.ProviderPurposeMismatch;
        }

        /// One selected expert's three projections as the tier holds them: the
        /// slab's own `weight` and `weight_scale` records inside the resident
        /// slot, plus the per-tensor `weight_scale_2` the epilogue folds in.
        ///
        /// Nothing is copied. The slab is the checkpoint's byte order - the
        /// loader copied it from that mapping and a cold fetch assembles it
        /// from the same one - so a packed view here is the same bytes
        /// `dequantRows` reads in the staged path, read in place instead.
        fn slab(
            user: *anyopaque,
            layer: u32,
            expert: u32,
        ) anyerror!exec.Model.RoutedSlab {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(expert < layer_expert_count);
            assert(layer < placement.layer_count);

            const address = try self.tierAddressOf(layer, expert);
            // The slab may still be in flight: wait on the compute stream for
            // exactly this one before reading the slot it is being copied into.
            // A hot or already-resident slab has no pending entry and this is a
            // no-op.
            try self.awaitPending(address);
            const slot = self.tier.residentSlot(address) orelse
                return error.ExpertNotResident;
            const base = self.tier.slotBuffer(slot);
            // The twelve extents and the three scales are the index's: built
            // once from `shard.slabRecords` for **this** (layer, expert) and
            // validated against the layer's layout when the tier opened, so
            // nothing here re-walks the manifest or reads the mapping. The
            // entry is per (layer, expert), not per layer, because reading a
            // `weight_scale_2` through another expert's ref scales every expert
            // by that one's tensor - a wrong answer, measured in stage I-054
            // (top-1 13938 instead of 279).
            const index = self.model.slab_index orelse
                return BindError.MissingTensor;
            const meta = index.meta(
                try self.localLayer(layer),
                try self.localExpert(expert),
            );
            const hidden: u32 = self.model.hidden;
            const inter: u32 = @intCast(self.oracle_config.moe_intermediate_size);
            // gate, up, down: the index refuses a slab whose gate/up pair stops
            // sharing one `weight_scale_2`, which is what lets `RoutedExpert`
            // carry one scale for the pair.
            return .{
                .gate = try packedMatrix(base, meta.extent(0), meta.extent(1), inter, hidden, meta.scales[0]),
                .up = try packedMatrix(base, meta.extent(4), meta.extent(5), inter, hidden, meta.scales[1]),
                .down = try packedMatrix(base, meta.extent(8), meta.extent(9), hidden, inter, meta.scales[2]),
            };
        }

        /// The staged path's `prepare`: the same call, minus the tier. A
        /// **stream** refuses it by name, because a streamed slab has no
        /// resident set for a synchronous probe to read - the bytes are in the
        /// ring for one batch and in the wire's hands before and after - and a
        /// probe that answered from the ring would be reading a slot the stream
        /// had already overwritten. The staged path is the oracle's, and the
        /// oracle does not run under a supply experiment.
        fn refuseStagedPrepare(
            user: *anyopaque,
            layer: u32,
            selected: []const u32,
        ) anyerror!void {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(@intFromPtr(user) != 0);
            assert(selected.len > 0);
            assert(layer < placement.layer_count);
            if (self.stream) {
                return error.ProviderPurposeMismatch;
            } else {
                assert(!self.stream);
            }
            return prepare(user, layer, selected);
        }

        /// Adds one selected expert to its layer's route set, counting it only
        /// the first time this forward (`routed_count` is the popcount the
        /// per-layer table prints).
        fn recordRouted(provider: *TierProvider, layer: u32, expert: u32) void {
            assert(layer < placement.layer_count);
            assert(expert < placement.experts_total);
            const byte = expert / 8;
            const bit: u3 = @intCast(expert % 8);
            const mask: u8 = @as(u8, 1) << bit;
            if (provider.routed_bits[layer][byte] & mask == 0) {
                provider.routed_bits[layer][byte] |= mask;
                provider.routed_count[layer] += 1;
            } else {
                assert(provider.routed_bits[layer][byte] & mask != 0);
            }
            assert(provider.routed_count[layer] <= placement.experts_total);
        }

        /// Zeroes the per-forward route counters: a table row is one forward's.
        fn resetRouted(provider: *TierProvider) void {
            assert(provider.routed_bits.len == placement.layer_count);
            provider.routed_bits =
                [_][placement.experts_total / 8]u8{
                    [_]u8{0} ** (placement.experts_total / 8),
                } ** placement.layer_count;
            provider.routed_count = [_]u32{0} ** placement.layer_count;
            assert(provider.routed_count.len == placement.layer_count);
        }

        fn prepare(
            user: *anyopaque,
            layer: u32,
            selected: []const u32,
        ) anyerror!void {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(selected.len > 0);
            assert(selected.len <= self.pool_slots);
            assert(selected.len <= batch_slot_max);
            assert(layer < placement.layer_count);
            // The measurement the residency policy is read from: this batch's
            // (layer, expert) pairs are exactly what a pin would have saved a
            // fetch for, so they are counted where the fetch is planned.
            if (self.profile) |*profile| {
                for (selected) |expert| profile.record(layer, expert);
            } else {
                assert(self.profile == null);
            }
            // The route's own mass per layer, for the per-layer cost table
            // (`exec.LayerCost`): one bit per expert id, counted when it is set.
            for (selected) |expert| self.recordRouted(layer, expert);
            var addresses: [batch_slot_max]multi.SlabAddress = undefined;
            assert(selected.len <= addresses.len);
            for (selected, 0..) |expert, index| {
                addresses[index] = try self.tierAddressOf(layer, expert);
                self.mass[addresses[index].index()] += 1;
                // Hot is "the plan kept it in the arena", not "it happens to
                // be resident": a slab fetched into the pool is still cold, and
                // counting it as hot would hide the fetch cost. A stream has no
                // hot set at all - every slab of the tier is copied every walk,
                // including the ones the arena happens to hold - so each of its
                // selections is a stream read and not a hot hit.
                const host_side = if (self.stream) true else if (self.tier.residentSlot(
                    addresses[index],
                )) |slot|
                    slot >= self.tier.hot_slot_count
                else
                    true;
                if (host_side) {
                    self.cold_selected += 1;
                } else {
                    self.hot_selected += 1;
                }
            }
            // **A stream plans nothing here.** There is no victim to choose, no
            // slot to reserve and no host side to bring a slab in from: every
            // slab already has its ring slot (`multi.streamSlot`) and its copy
            // was issued by `streamAhead` before this batch ran. What is left is
            // the guard that the issuer really did get there first - a batch that
            // read a slot whose copy had not been issued would read another
            // slab's bytes, which is the one failure this mechanism can have.
            if (self.stream) {
                for (addresses[0..selected.len]) |address| {
                    if (address.index() >= self.stream_cursor) {
                        return error.ExpertNotResident;
                    } else {
                        assert(address.index() < self.stream_cursor);
                    }
                }
                self.pending_count = 0;
                self.pending_need = self.anyInFlight(addresses[0..selected.len]);
                assert(self.pending_need ==
                    self.anyInFlight(addresses[0..selected.len]));
                // The window's lower end: the walk has now asked for every slab
                // up to the last one this batch named, so those copies are its
                // past and no longer its lookahead.
                const last = addresses[selected.len - 1].index();
                assert(last < self.stream_cursor);
                self.stream_consumed = @max(self.stream_consumed, last + 1);
                return;
            } else {
                assert(!self.stream and self.stream_window == 0);
            }
            var moves: [batch_slot_max]multi.Move = undefined;
            assert(selected.len <= moves.len);
            // **The pool's read-after-write hazard, now a per-slot event.** The
            // products of a previous batch were launched on the compute stream
            // and may still be reading the slots this batch is about to
            // rewrite. The tier's `prefetch` makes each lane wait the read
            // marker of the slot it overwrites (`noteReads` recorded it after
            // that slot's last product) instead of a global fence, so a copy
            // starts as soon as its own victim is idle. The host does not block
            // here: that is what lets this batch's copies start while the
            // previous batch's products drain. The named fallback - a displaced
            // slot with no marker, which only the synchronous probe paths can
            // produce - keeps the old global fence for that move.
            var started = std.time.Timer.start() catch
                return error.TimerUnavailable;
            const planned = try self.tier.planLayer(
                addresses[0..selected.len],
                moves[0..],
            );
            self.pending_count = 0;
            // A slab this batch reads may already be in flight from a ring
            // tranche (`ringAhead`), in which case `planLayer` planned nothing
            // for it and the `need` timestamp still has to be taken: without
            // it the tranche's own attribution entry would report its whole
            // span as exposed, which is the opposite of what the ring does.
            self.pending_need = planned > 0 or
                self.anyInFlight(addresses[0..selected.len]);
            if (planned > 0) {
                try self.tier.prefetch(
                    moves[0..planned],
                    &self.model.exec_model.ple.stream,
                    layer,
                );
                // **The directory follows the move.** The resolver reads these
                // entries on the device, so an entry naming a slot the tier has
                // since evicted is a wrong answer and not a slow one. The tier's
                // own state is the authority for what is written
                // (`residentSlot` after the move): the two cannot disagree about
                // which slot a slab landed in.
                try self.writeRouteMoves(moves[0..planned]);
                for (moves[0..planned], 0..) |move, index| {
                    self.pending[index] = .{
                        .address = move.fetch_slab,
                        .lane = move.lane,
                        .slot = move.slot,
                    };
                }
                self.pending_count = planned;
                self.cold_fetched += planned;
            } else {
                assert(planned == 0);
                // **A batch with no moves of its own has nothing to wait for —
                // unless the ring is already fetching for it.** That is the case
                // the shipped path could not express: `pending_count` is zero
                // because the slabs are resident (planned by a tranche), and the
                // wait is the ring's own table in `awaitPending`. This assertion
                // caught exactly that when the ring first ran, which is what it
                // is for: a batch with no pending copy and no `need` taken would
                // read a slot whose bytes are still on the wire.
                assert(self.pending_need ==
                    self.anyInFlight(addresses[0..selected.len]));
            }
            // Host time spent here: assembly plus queueing. The waiting is the
            // compute stream's, and the tier times it separately.
            self.prepare_ns += started.read();
            assert(self.pending_count <= batch_slot_max);
        }

        /// Whether any of `addresses` has a copy in flight that the walk has
        /// not asked for yet: the ring's table, one probe per address.
        fn anyInFlight(provider: *const TierProvider, addresses: []const multi.SlabAddress) bool {
            assert(provider.ring_depth == 0 or provider.ring_lane.len > 0);
            if (provider.ring_depth == 0 and !provider.stream) return false;

            for (addresses) |address| {
                assert(address.inside(@intCast(provider.ring_lane.len)));
                if (provider.ring_lane[address.index()] != multi.no_lane) {
                    return true;
                } else {
                    assert(provider.ring_lane[address.index()] == multi.no_lane);
                }
            }
            return false;
        }

        /// **The stream's issuer**: copies this rank's tier in fixed
        /// (layer, expert) order, `stream_window` slabs ahead of the walk.
        ///
        /// Called by the walk where the ring's tranche is called - once before
        /// a layer's batch loop, and once after each batch's `noteReads` - so
        /// the copies are queued while the previous batch's products are still
        /// on the compute stream. That is the whole mechanism: **no residency
        /// decision exists anywhere below it.** Which slot a slab lands in is
        /// `multi.streamSlot`, which slab that slot displaced is
        /// `multi.streamDisplaced`, and what to fetch next is the cursor.
        ///
        /// **What bounds the lookahead.** Not the pool: `cursor - consumed`,
        /// where `consumed` is the last slab the walk has *passed*. A stream
        /// copies a whole layer whether or not the router asked for its experts,
        /// so a route that skips slabs would otherwise leave their copies
        /// counted as lookahead for ever and the window would close.
        ///
        /// **A backward layer is a new walk.** A chunk wider than the walk is
        /// walked in slices that each run the whole layer range, so the layer
        /// number comes round again; the stream then restarts from that layer's
        /// first needed slab and copies the tier again. A stream moves
        /// `slab_count` slabs **per walk**, and the wall is the sum of the walks
        /// - which is why a walk's width is a supply question as well as a
        /// compute one.
        fn streamAhead(
            user: *anyopaque,
            layer: u32,
            remaining: []const u32,
        ) anyerror!void {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(self.stream);
            assert(self.stream_window > 0);
            assert(layer < placement.layer_count);
            assert(self.ring_lane.len == self.tier.geometry.slab_count);
            assert(self.ring_moves.len >= self.stream_window);

            const local = try self.localLayer(layer);
            const start = local * self.owners;
            assert(start < self.tier.geometry.slab_count);
            // Every slab before this layer's first one has been walked past,
            // named by a route or not. The mark never passes the cursor: a
            // route that skips the tail of a layer never has those slabs copied,
            // and counting them as passed is what keeps `cursor - consumed` a
            // window and not an underflow.
            self.streamConsumedThrough(start);
            if (remaining.len == 0) {
                // The layer's route is finished: so is the layer.
                self.streamConsumedThrough(start + self.owners);
                return;
            } else {
                assert(remaining.len > 0);
            }
            if (self.stream_started and local < self.stream_layer) {
                // A new walk over the same tier: restart at the first slab this
                // layer needs. **The tables are cleared first**, because the
                // invariant `streamIssue` and `awaitPending` both rely on is
                // "a slab's entry names a copy this walk issued": the slabs a
                // previous walk issued but the route never read still hold
                // their (lane, bounce), and re-issuing over a set entry would
                // make the ledger disagree with the wire. Clearing costs one
                // byte per tier slab per walk and restores exactly the state
                // the first walk starts in.
                //
                // A copy of the previous walk may still be *physically* on the
                // wire, into the device slot `slab % ring_width`. That cannot
                // race this walk's copy of another slab into the same slot:
                // a restart begins at the lowest ordinals of the tier while a
                // flight that is still open sits at the highest, and the two
                // are a whole ring apart - the window is 64 slabs against a
                // ring of thousands, so the near end of the tier is reached
                // (thousands of slabs and ~150 ms of compute later) long after
                // any tail copy has landed.
                @memset(self.ring_lane, multi.no_lane);
                @memset(self.ring_bounce, multi.no_bounce);
                self.stream_cursor = start + try self.localExpert(remaining[0]);
                self.stream_consumed = self.stream_cursor;
                assert(self.stream_cursor < self.tier.geometry.slab_count);
            } else {
                assert(!self.stream_started or local >= self.stream_layer);
            }
            self.stream_layer = local;
            self.stream_started = true;
            // The batch this call is refilling the window for ends at its last
            // selected expert: everything up to there must be on the wire.
            const batch = @min(@as(usize, self.batch_slots), remaining.len);
            assert(batch > 0);
            const through = start + try self.localExpert(remaining[batch - 1]);
            assert(through < self.tier.geometry.slab_count);
            const slab_count = self.tier.geometry.slab_count;
            const in_flight = self.stream_cursor - self.stream_consumed;
            assert(in_flight <= self.stream_window);
            // **How far ahead this batch may legally put the copies.** The
            // window is the regular bound, but the walk needs the batch's *last*
            // expert on the wire whatever its index is: a ten-expert batch of a
            // sparse route names experts up to 70-109 slabs past the window's
            // end, and filling that gap is the gap-fill the loop below is
            // documented to do ("the copies are then further ahead than the
            // window ... never a wrong byte"). The lookahead is therefore the
            // window **or the batch's own reach**, whichever is further - and
            // the reach is bounded by the layer's own width, because `start`
            // bounds `consumed` from below and `through` is inside the layer.
            const covered = @min(through + 1, self.stream_consumed);
            const reach = through + 1 - covered;
            const lookahead_bound = @max(self.stream_window, reach);
            const window_room = self.stream_cursor +
                (self.stream_window - in_flight);
            const target = @max(through + 1, @min(slab_count, window_room));
            if (target <= self.stream_cursor) return;
            assert(target > self.stream_cursor);
            while (self.stream_cursor < target) {
                // One window's worth per copy call, so the lookahead never
                // outgrows the bounce rotation (`multi.streamBounceCount`) on
                // the regular path. A route that skips the tail of a layer leaves
                // a **gap** the walk needs on its next batch, and that is filled
                // over as many copy calls as it takes: the copies are then
                // further ahead than the window, which costs the host a bounce
                // wait and never a wrong byte - a per-slab wait captures the
                // copy in flight when it is enqueued, and a slab whose copy has
                // landed in its slot is read correctly however late the wait.
                const count: usize = @min(
                    self.stream_window,
                    target - self.stream_cursor,
                );
                assert(count > 0 and count <= self.ring_moves.len);
                try self.streamIssue(layer, count);
            }
            assert(self.stream_cursor == target);
            assert(self.stream_cursor - self.stream_consumed <= lookahead_bound);
            assert(through < self.stream_cursor);
        }

        /// Queues `count` copies from the stream's cursor, in fixed (layer,
        /// expert) order: the one place the stream's moves are built. Split out
        /// of `streamAhead` so the issuer stays inside the project's line rule
        /// and so the arithmetic of a move is in one place.
        /// Marks every slab below `through` as walked past, never past the
        /// stream's own cursor. `cursor - consumed` is the lookahead, so both
        /// ends of it have to be ordered the same way round.
        fn streamConsumedThrough(self: *TierProvider, through: u32) void {
            assert(self.stream);
            const bounded = @min(through, self.stream_cursor);
            self.stream_consumed = @max(self.stream_consumed, bounded);
            assert(self.stream_consumed <= self.stream_cursor);
        }

        fn streamIssue(
            self: *TierProvider,
            layer: u32,
            count: usize,
        ) !void {
            assert(self.stream);
            assert(count > 0);
            assert(count <= self.ring_moves.len);
            const slab_count = self.tier.geometry.slab_count;
            const owners = self.owners;
            assert(owners > 0);
            var index: usize = 0;
            while (index < count) : (index += 1) {
                const ordinal = self.stream_cursor + @as(u32, @intCast(index));
                assert(ordinal < slab_count);
                const address = multi.SlabAddress.layerMajor(
                    ordinal / owners,
                    ordinal % owners,
                    owners,
                );
                assert(address.index() == ordinal);
                self.ring_moves[index] = .{
                    .fetch_slab = address,
                    .host_slot = multi.no_slot,
                    .device_slot = multi.ExpertTier.streamSlot(self.tier, address),
                    .displaced_slab = multi.ExpertTier.streamDisplaced(
                        self.tier,
                        address,
                    ),
                };
            }
            assert(index == count);
            // Host time to assemble these slabs and queue their copies: the
            // same term `prepare` reports on the demand path, so the stream's
            // "host assembly of the tier's wall fetch" column is a ratio of like
            // with like and not a zero over a number.
            var issuing = std.time.Timer.start() catch
                return error.TimerUnavailable;
            try self.tier.prefetch(
                self.ring_moves[0..count],
                &self.model.exec_model.ple.stream,
                layer,
            );
            self.prepare_ns += issuing.read();
            for (self.ring_moves[0..count]) |move| {
                const filled = move.fetch_slab.index();
                assert(self.ring_lane[filled] == multi.no_lane);
                self.ring_lane[filled] = move.lane;
                self.ring_bounce[filled] = move.slot;
            }
            self.stream_cursor += @intCast(count);
            self.stream_fetched += count;
            self.stream_issues += 1;
            self.cold_fetched += @intCast(count);
            assert(self.stream_cursor <= slab_count);
        }

        /// Issues the prefetch ring's next tranche: up to `ring_depth` slabs of
        /// this layer's **own** route are fetched now, ahead of the batch that
        /// will read them.
        ///
        /// **The defect this exists for, measured.** A layer's route is known
        /// to the host in one piece (`planRoutedPairs` cuts it before the walk
        /// starts), but the shipped walk fetches it one batch of `capacity` = 10
        /// experts at a time and multiplies each batch immediately, so the copy
        /// engine has work only for the batch the compute stream is on: at the
        /// 262,144-context arm the wall stage's 1.94 s slice is 1.52 s of
        /// waiting on one rank, and that rank's own MoE lap is 1.69 s of it.
        /// The ring turns *when* the copies are issued into a depth instead of a
        /// batch boundary, which is what basalt's `kPrefillRing`/
        /// `kPrefillRingDeep` do (see `multi.PrefetchRing`).
        ///
        /// **What it cannot do, stated where the code is.** A prefetch changes
        /// when a slab arrives, never what it holds, and it does not reduce the
        /// bytes: the ring is *supply depth*, so it can only recover the part of
        /// the wait that is the pipeline's (a lane with nothing queued, a host
        /// assembling between batches) and not the part that is the wire's.
        /// Which of the two the wait is, is what `INFERNO_FETCH_AUDIT`'s
        /// `host_exposed`/`copy_exposed` split says, and the depth curve in
        /// `.agents/tasks/DESIGN-expert-prefetch-ring.md`'s follow-up is where
        /// the knee is read off.
        ///
        /// **Depth is bounded by the pool, not by the slab count.** A slate of
        /// slabs fetched ahead sits at the head of the LRU chain, and a fetch
        /// takes its victim from the tail, so a window of at most half the pool
        /// leaves the tail `pool/2` positions away from anything in flight; the
        /// `init` assertion states that bound and this function keeps it by
        /// construction (it never issues more than `ring_depth`).
        fn ringAhead(
            user: *anyopaque,
            layer: u32,
            remaining: []const u32,
        ) anyerror!void {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(layer < placement.layer_count);
            assert(self.ring_depth > 0);
            assert(self.ring_moves.len == self.ring_depth);
            assert(self.ring_lane.len == self.tier.geometry.slab_count);

            std.debug.print("R1 t{d} rank{d} layer {d} remaining {d} inflight {d}\n", .{ std.Thread.getCurrentId(), self.model.rank, layer, remaining.len, self.ring_inflight });
            if (remaining.len == 0) return;
            if (self.ring_inflight >= self.ring_depth) return;
            const room = self.ring_depth - self.ring_inflight;
            assert(room > 0);
            assert(self.ring_inflight <= self.pool_slots / 2);
            // The tranche is the first `room` slabs of the rest of this layer's
            // route that are neither resident nor already in flight: a resident
            // slab needs no copy, and one in flight is already this ring's work.
            var wanted: usize = 0;
            for (remaining) |expert| {
                if (wanted == room) break;
                assert(expert < layer_expert_count);
                const address = try self.tierAddressOf(layer, expert);
                assert(address.inside(@intCast(self.ring_lane.len)));
                if (self.ring_lane[address.index()] != multi.no_lane) continue;
                if (self.tier.residentSlot(address) != null) continue;
                self.ring_addresses[wanted] = address;
                wanted += 1;
            }
            if (wanted == 0) return;
            assert(wanted <= room and wanted <= self.ring_depth);
            std.debug.print("R2 t{d} rank{d} wanted {d}\n", .{ std.Thread.getCurrentId(), self.model.rank, wanted });
            const planned = try self.tier.planLayer(
                self.ring_addresses[0..wanted],
                self.ring_moves,
            );
            std.debug.print("R3 t{d} rank{d} planned {d}\n", .{ std.Thread.getCurrentId(), self.model.rank, planned });
            self.ring_tranches += 1;
            if (planned == 0) return;
            assert(planned <= wanted);
            try self.tier.prefetch(
                self.ring_moves[0..planned],
                &self.model.exec_model.ple.stream,
                layer,
            );
            std.debug.print("R4 t{d} rank{d} prefetched\n", .{ std.Thread.getCurrentId(), self.model.rank });
            for (self.ring_moves[0..planned]) |move| {
                const index = move.fetch_slab.index();
                assert(self.ring_lane[index] == multi.no_lane);
                self.ring_lane[index] = move.lane;
                self.ring_bounce[index] = move.slot;
            }
            self.ring_inflight += planned;
            assert(self.ring_inflight <= self.ring_depth);
            assert(self.ring_inflight <= self.pool_slots / 2);
            self.ring_fetched += planned;
            self.cold_fetched += planned;
            assert(self.ring_fetched > 0);
        }

        /// The read side of the ordering: every product that reads this batch's
        /// slabs has been queued on the compute stream, so mark the stream's
        /// position after them for each **fetch-pool** slot the batch read.
        /// `prefetch` waits that marker before it overwrites the slot, which is
        /// I-044's invariant at its actual scope instead of a global fence. Hot
        /// arena slots are skipped: the loader owns them for the tier's life and
        /// nothing evicts them.
        ///
        /// Called by `exec.moeBlockRouted` after each batch's products and
        /// before the next `prepare`, so a slot's marker is always at least as
        /// new as its last read when an eviction is planned. The staged path
        /// reads the slot synchronously in `fetch`, so its marker is
        /// conservative rather than required; recording it anyway keeps one
        /// rule for both purposes.
        fn noteReads(
            user: *anyopaque,
            layer: u32,
            selected: []const u32,
        ) anyerror!void {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(selected.len > 0);
            assert(selected.len <= self.batch_slots);
            assert(layer < placement.layer_count);

            const stream = &self.model.exec_model.ple.stream;
            var cold: [batch_slot_max]u32 = undefined;
            var cold_len: usize = 0;
            for (selected) |expert| {
                assert(expert < layer_expert_count);
                const address = try self.tierAddressOf(layer, expert);
                const slot = self.tier.residentSlot(address) orelse
                    return error.ExpertNotResident;
                // A stream's ring covers the load arena's slots as well as the
                // pool's, so every slot it reads carries a marker; the shipped
                // path reads the arena in place and marks only the pool.
                if (self.stream or slot >= self.tier.hot_slot_count) {
                    assert(cold_len < cold.len);
                    cold[cold_len] = slot;
                    cold_len += 1;
                } else {
                    assert(!self.stream and slot < self.tier.hot_slot_count);
                }
            }
            // One marker for every slot the batch read: their products were
            // queued together, so the whole batch shares one last-reader
            // position (`ExpertTier.noteSlotReads`).
            if (cold_len > 0) try self.tier.noteSlotReads(cold[0..cold_len], stream);
        }

        /// Rewrites the device route directory for one batch's planned moves:
        /// the slab each move fetches, and - when it displaced one - the slab
        /// it evicted.
        ///
        /// **One copy and one barrier per changed layer**, not per entry: the
        /// host keeps the directory's shadow (`route_host`), a move changes one
        /// word of it, and the row of every layer it touched goes up whole
        /// (`owners * 4` bytes, 2 KiB under a layer split). The steady state
        /// plans no move and writes nothing at all; a chunk pays this beside the
        /// two per-layer uploads it already issues (`moe_route`,
        /// `moe_grouped_schedule`), which is why it is a row and not an entry -
        /// a barrier per planned slab would be ten a layer.
        fn writeRouteMoves(self: *TierProvider, moves: []const multi.Move) !void {
            const route = &(self.route orelse return);
            assert(moves.len > 0);
            const owners = route.owners;
            assert(owners > 0);
            assert(route.layers <= 64);
            assert(self.route_host.len == @as(usize, route.layers) * owners);
            var touched: u64 = 0;
            for (moves) |move| {
                const fetched = move.fetch_slab;
                assert(fetched != multi.SlabAddress.none);
                const slot = self.tier.residentSlot(fetched) orelse
                    return error.ExpertNotResident;
                touched |= self.setRouteEntry(route, fetched, slot);
                if (move.displaced_slab != multi.SlabAddress.none) {
                    // An evicted slab holds no slot, and its entry has to say
                    // so: a directory that still named the slot would have the
                    // next layer's resolver read the bytes the fetch just
                    // dropped there.
                    const evicted = self.tier.residentSlot(
                        move.displaced_slab,
                    ) orelse multi.no_slot;
                    touched |= self.setRouteEntry(route, move.displaced_slab, evicted);
                } else {
                    assert(move.displaced_slab == multi.SlabAddress.none);
                }
            }
            const state = &self.model.exec_model.state;
            for (0..route.layers) |layer_index| {
                const bit: u64 = @as(u64, 1) << @intCast(layer_index);
                if (touched & bit == 0) continue;
                const row = state_module.view(
                    &route.dir,
                    @as(u64, layer_index) * owners * 4,
                    @as(u64, owners) * 4,
                );
                try state.uploadRawAt(
                    &row,
                    std.mem.sliceAsBytes(
                        self.route_host[layer_index * owners ..][0..owners],
                    ),
                    .other,
                );
            }
        }

        /// One directory entry in the host shadow: the slot `address` is
        /// resident in, or `multi.no_slot` when the tier does not hold it.
        /// Returns the bit of the local layer it changed, which is the row the
        /// caller has to upload.
        fn setRouteEntry(
            self: *TierProvider,
            route: *const exec.Model.RouteProvider,
            address: multi.SlabAddress,
            slot: u32,
        ) u64 {
            assert(address != multi.SlabAddress.none);
            assert(route.owners > 0);
            const local_layer = address.layerOf(route.owners);
            const expert = address.expertOf(route.owners);
            assert(local_layer < route.layers);
            assert(local_layer < 64);
            assert(expert < route.owners);
            const entry: usize = @as(usize, local_layer) * route.owners + expert;
            assert(entry < self.route_host.len);
            self.route_host[entry] = slot;
            return @as(u64, 1) << @intCast(local_layer);
        }

        /// **The device route path's booking**: one layer whose route the
        /// resolver wrote, from the slot numbers it returned.
        ///
        /// `prepare` is what keeps these counters on the eager path, and the
        /// device path never calls it - a route with every expert resident
        /// plans no move, so there is no batch to prepare. What `prepare` still
        /// owns is the accounting: the route mass the eviction policy reads
        /// (`mass`), the per-layer route bitset, the hot/cold split the tier
        /// line prints, the route profile. Each is a function of the
        /// (layer, expert) pair, and a resident slot names exactly one such
        /// pair (`swap.slab_of_device_slot` is that bijection), so the booking
        /// derives the address from the slot and counts what `prepare` counts.
        ///
        /// The read markers are `noteReads`', at the same point in the layer:
        /// after the products that read the slot are queued on the compute
        /// stream and before the next `prepare` can plan an eviction.
        ///
        /// `slots` is one slot per **distinct** expert (the one-row form's
        /// router slots are distinct too; a verify's union is up to
        /// `route_rows_slots_max` experts). One marker covers all the cold
        /// slots, as `noteReads` gives one marker a batch.
        fn resolved(
            user: *anyopaque,
            layer: u32,
            slots: []const u32,
        ) anyerror!void {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(slots.len > 0);
            assert(slots.len <= exec.route_rows_slots_max);
            assert(layer < placement.layer_count);
            const route = self.route orelse
                return error.ProviderPurposeMismatch;
            assert(layer >= route.first_layer and
                layer < route.first_layer + route.layers);
            assert(route.owners == self.owners);
            assert(route.hot_slots == self.tier.hot_slot_count);
            const local_layer = layer - route.first_layer;
            const stream = &self.model.exec_model.ple.stream;
            var cold: [exec.route_rows_slots_max]u32 = undefined;
            var cold_len: usize = 0;
            for (slots) |slot| {
                assert(slot != multi.no_slot);
                assert(slot < self.tier.device_slot_count);
                // The slot the resolver read the directory for is the slot the
                // tier holds; a disagreement would mean the directory and the
                // swap set were stale relative to each other.
                const address = self.tier.swap.slab_of_device_slot[slot];
                assert(address != multi.SlabAddress.none);
                assert(address.layerOf(self.owners) == local_layer);
                const expert = self.first_expert +
                    address.expertOf(self.owners);
                assert(address.index() < self.mass.len);
                self.mass[address.index()] += 1;
                if (self.profile) |*profile| profile.record(layer, expert);
                self.recordRouted(layer, expert);
                if (slot >= self.tier.hot_slot_count) {
                    self.cold_selected += 1;
                    assert(cold_len < cold.len);
                    cold[cold_len] = slot;
                    cold_len += 1;
                } else {
                    assert(slot < self.tier.hot_slot_count);
                    self.hot_selected += 1;
                }
            }
            // One marker for every cold slot the route read: all their
            // products were queued before this call, so they share one
            // last-reader position (`ExpertTier.noteSlotReads`).
            if (cold_len > 0) try self.tier.noteSlotReads(cold[0..cold_len], stream);
        }

        /// The compute-stream half of the pipeline: before this expert's bytes
        /// are multiplied, wait for exactly this slab's copy.
        ///
        /// The first product of a batch also records the batch's `need`
        /// timestamp, so the tier can measure how much of the fetch the compute
        /// stream actually waited for. Both are enqueued on the compute stream
        /// in the layer's own order, so a wait costs nothing unless the slab has
        /// not landed; `slab()` then reads the slot the copy wrote.
        fn awaitPending(provider: *TierProvider, address: multi.SlabAddress) !void {
            assert(provider.pending_count <= batch_slot_max);
            const stream = &provider.model.exec_model.ple.stream;
            if (provider.pending_need) {
                try provider.tier.recordNeed(stream);
                provider.pending_need = false;
            } else {
                assert(!provider.pending_need);
            }
            // **The stream's wait, and the whole of its ordering on this side.**
            // Every slab of the walk was issued by `streamAhead` before the
            // batch that reads it, so the table names the (lane, bounce) whose
            // `landed` event bounds this copy. The wait is enqueued on the
            // compute stream ahead of the products that read the slot, so a
            // slab that has already landed costs nothing and one still on the
            // wire costs exactly its remaining flight.
            //
            // The bounce cannot have been reused since: a stream's rotation
            // period is wider than its window (`multi.streamBounceCount`), so a
            // bounce's next refill is always issued after this wait was
            // enqueued, and the wait keeps the record it captured.
            if (provider.stream) {
                const waiting = address.index();
                assert(waiting < provider.stream_cursor);
                if (provider.ring_lane[waiting] != multi.no_lane) {
                    const lane_index: usize = provider.ring_lane[waiting];
                    const bounce_index: usize = provider.ring_bounce[waiting];
                    assert(lane_index < multi.lane_count);
                    assert(bounce_index < provider.tier.bounce_count);
                    try stream.wait_event(
                        &provider.tier.lanes[lane_index].landed[bounce_index],
                    );
                    provider.ring_lane[waiting] = multi.no_lane;
                    provider.ring_bounce[waiting] = multi.no_bounce;
                } else {
                    assert(provider.ring_bounce[waiting] == multi.no_bounce);
                }
                return;
            } else {
                assert(provider.stream_window == 0);
            }
            // The ring next: a slab fetched by a tranche is not in this batch's
            // `pending` list, and it stops being the ring's the moment the walk
            // asks for it (the slot's bytes are then the swap set's resident
            // slab, evicted later under the same read marker as any fetch).
            if (provider.ring_depth > 0 and address.index() < provider.ring_lane.len) {
                const ring_index = address.index();
                if (provider.ring_lane[ring_index] != multi.no_lane) {
                    const lane_index: usize = provider.ring_lane[ring_index];
                    const bounce_index: usize = provider.ring_bounce[ring_index];
                    assert(lane_index < multi.lane_count);
                    assert(bounce_index < provider.tier.bounce_count);
                    assert(provider.ring_inflight > 0);
                    try stream.wait_event(
                        &provider.tier.lanes[lane_index].landed[bounce_index],
                    );
                    provider.ring_lane[ring_index] = multi.no_lane;
                    provider.ring_bounce[ring_index] = multi.no_bounce;
                    provider.ring_inflight -= 1;
                    return;
                } else {
                    assert(provider.ring_bounce[ring_index] == multi.no_bounce);
                }
            } else {
                assert(provider.ring_depth == 0 or address.index() >= provider.ring_lane.len);
            }
            var index: usize = 0;
            while (index < provider.pending_count) : (index += 1) {
                const entry = &provider.pending[index];
                if (entry.address != address) {
                    continue;
                } else {
                    assert(entry.address == address);
                }
                if (entry.lane == multi.no_lane) {
                    return error.FetchLaneMissing;
                } else {
                    assert(entry.lane < multi.lane_count);
                }
                if (entry.slot == multi.no_bounce) {
                    return error.FetchLaneMissing;
                } else {
                    assert(entry.slot < provider.tier.bounce_count);
                }
                try stream.wait_event(&provider.tier.lanes[entry.lane].landed[entry.slot]);
                entry.address = multi.SlabAddress.none;
                entry.lane = multi.no_lane;
                entry.slot = multi.no_bounce;
                return;
            }
        }

        fn fetch(
            user: *anyopaque,
            layer: u32,
            expert: u32,
        ) anyerror!exec.Model.RoutedExpert {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(expert < layer_expert_count);
            assert(layer < placement.layer_count);
            const address = try self.tierAddressOf(layer, expert);
            const slot = self.tier.residentSlot(address) orelse
                return error.ExpertNotResident;
            const source = self.tier.slotBuffer(slot);
            const slab_bytes = self.tier.geometry.slab_bytes;
            const stream = &self.model.session.stream;
            try stream.copy_d_to_h(&self.image, &source, slab_bytes);
            try stream.synchronize();
            const image = self.image.slice()[0..@intCast(slab_bytes)];
            const index = self.model.slab_index orelse
                return BindError.MissingTensor;
            const meta = index.meta(
                try self.localLayer(layer),
                try self.localExpert(expert),
            );
            const records = meta.extents;
            const hidden: u32 = self.model.hidden;
            const hidden_usize: usize = hidden;
            // The slab's own order: gate, up, down; each weight, scales,
            // weight_scale_2, input_scale.
            const inter_size: u32 = @intCast(
                self.oracle_config.moe_intermediate_size,
            );
            const gate_scale = readF32(image, records[2].offset);
            const up_scale = readF32(image, records[6].offset);
            const down_scale = readF32(image, records[10].offset);
            if (gate_scale <= 0 or up_scale <= 0 or down_scale <= 0) {
                return error.BadWeightScale;
            } else {
                assert(gate_scale > 0);
            }
            dequantRowsBf16(
                image,
                records[0].offset,
                records[1].offset,
                inter_size,
                hidden,
                self.scratch,
                self.gate_up_host[0 .. @as(usize, inter_size) * hidden_usize],
            );
            dequantRowsBf16(
                image,
                records[4].offset,
                records[5].offset,
                inter_size,
                hidden,
                self.scratch,
                self.gate_up_host[@as(usize, inter_size) * hidden_usize ..][0 .. @as(usize, inter_size) * hidden_usize],
            );
            dequantRowsBf16(
                image,
                records[8].offset,
                records[9].offset,
                hidden,
                inter_size,
                self.scratch,
                self.down_host,
            );
            if (self.measure) {
                // The oracle: the same bytes, dequantised with the per-tensor
                // scale folded in, exactly like `ref/moe.zig` expects.
                dequantRows(
                    image,
                    records[0].offset,
                    records[1].offset,
                    gate_scale,
                    inter_size,
                    hidden,
                    self.oracle_gate_up[0 .. @as(usize, inter_size) * hidden_usize],
                );
                dequantRows(
                    image,
                    records[4].offset,
                    records[5].offset,
                    up_scale,
                    inter_size,
                    hidden,
                    self.oracle_gate_up[@as(usize, inter_size) * hidden_usize ..][0 .. @as(usize, inter_size) * hidden_usize],
                );
                dequantRows(
                    image,
                    records[8].offset,
                    records[9].offset,
                    down_scale,
                    hidden,
                    inter_size,
                    self.oracle_down,
                );
                self.oracle_weights.gate_proj[expert] =
                    self.oracle_gate_up[0 .. @as(usize, inter_size) * hidden_usize];
                self.oracle_weights.up_proj[expert] = self.oracle_gate_up[@as(usize, inter_size) * hidden_usize ..][0 .. @as(usize, inter_size) * hidden_usize];
                self.oracle_weights.down_proj[expert] = self.oracle_down;
            } else {
                assert(self.measure == false);
            }
            try uploadPinned(
                stream,
                &self.gate_up_device,
                &self.gate_up_pinned,
                std.mem.sliceAsBytes(self.gate_up_host),
            );
            try uploadPinned(
                stream,
                &self.down_device,
                &self.down_pinned,
                std.mem.sliceAsBytes(self.down_host),
            );
            return .{
                .gate_up = .{
                    .data = self.gate_up_device,
                    .rows = 2 * inter_size,
                    .cols = hidden,
                },
                .down = .{
                    .data = self.down_device,
                    .rows = hidden,
                    .cols = inter_size,
                },
                .gate_up_scale = gate_scale,
                .down_scale = down_scale,
            };
        }

        /// The router weight this token gave this expert, from the oracle's
        /// own top-k; null means the provider was asked about an expert the
        /// reference did not route there, which is a disagreement.
        fn routerWeight(self: *const TierProvider, token: u32, expert: u32) ?f32 {
            assert(token < self.tokens);
            assert(expert < layer_expert_count);

            for (0..self.top_k) |slot| {
                const at = @as(usize, token) * self.top_k + slot;
                if (self.oracle_scratch.topk_indices[at] == expert) {
                    return self.oracle_scratch.topk_values[at];
                } else {
                    assert(self.oracle_scratch.topk_indices[at] != expert);
                }
            }
            return null;
        }

        fn observe(
            user: *anyopaque,
            expert: u32,
            token: u32,
            gate_up: cuda_context.DeviceBuffer,
            act: cuda_context.DeviceBuffer,
            down: cuda_context.DeviceBuffer,
        ) anyerror!void {
            const self: *TierProvider = @ptrCast(@alignCast(user));
            assert(token < self.tokens);
            assert(expert < layer_expert_count);
            if (!self.measure) {
                return;
            } else {
                assert(self.measure);
            }

            const inter: u32 = @intCast(
                self.oracle_config.moe_intermediate_size,
            );
            const hidden: u32 = self.model.hidden;
            try self.model.download(&gate_up, self.device_gate_up[0..@as(usize, 2 * inter)]);
            try self.model.download(&act, self.device_act[0..inter]);
            try self.model.download(&down, self.device_down[0..@as(usize, hidden)]);
            ref_moe.forward_expert(
                self.input,
                token,
                1.0,
                expert,
                &self.oracle_weights,
                &self.oracle_scratch,
                &self.oracle_config,
            );
            self.accum_gate_up.add(
                self.device_gate_up[0..@as(usize, 2 * inter)],
                self.oracle_scratch.gate_up[0..@as(usize, 2 * inter)],
            );
            self.accum_act.add(
                self.device_act[0..inter],
                self.oracle_scratch.hidden[0..inter],
            );
            self.accum_down.add(
                self.device_down[0..hidden],
                self.oracle_scratch.down[0..hidden],
            );
            // The combine multiplies each expert's down product by its router
            // weight, so the oracle's routed sum is accumulated here, while
            // this expert's bytes are the ones in the shared oracle buffers.
            const weight = self.routerWeight(token, expert) orelse
                return error.RouteDisagreement;
            for (0..hidden) |column| {
                self.oracle_routed[token * hidden + column] +=
                    self.oracle_scratch.down[column] * weight;
            }
            if (!allFinite(self.device_gate_up[0..@as(usize, 2 * inter)])) {
                self.finite &= ~@as(u32, 1);
            } else {
                assert(self.finite & ~@as(u32, 1) >= 0);
            }
            if (!allFinite(self.device_act[0..inter])) {
                self.finite &= ~@as(u32, 2);
            } else {
                assert(self.finite & ~@as(u32, 2) >= 0);
            }
            if (!allFinite(self.device_down[0..hidden])) {
                self.finite &= ~@as(u32, 4);
            } else {
                assert(self.finite & ~@as(u32, 4) >= 0);
            }
        }
    };

    /// Uploads `bytes` into `destination` through a pinned staging buffer the
    /// caller already owns. The copy is synchronous so the staging contents
    /// may be reused for the next expert.
    fn uploadPinned(
        stream: *const cuda_context.Stream,
        destination: *const cuda_context.DeviceBuffer,
        staging: *const cuda_context.PinnedHostBuffer,
        bytes: []const u8,
    ) !void {
        assert(bytes.len > 0);
        assert(bytes.len <= destination.bytes);
        assert(bytes.len <= staging.bytes);

        @memcpy(staging.slice()[0..bytes.len], bytes);
        const target = cuda_context.DeviceBuffer{
            .pointer = destination.pointer,
            .bytes = bytes.len,
        };
        const source = cuda_context.PinnedHostBuffer{
            .pointer = staging.pointer,
            .bytes = bytes.len,
        };
        try stream.copy_h_to_d(&target, &source, bytes.len);
        try stream.synchronize();
    }

    /// Runs layer 0's routed MoE block through the all-512 tier: the phases
    /// that produce its input, then every selected expert, then the one
    /// combine. The oracle is fed the device's own input and the same
    /// checkpoint bytes.
    pub fn runMoeRouted(
        self: *Model,
        layer: u32,
        ids: []const u32,
        report: *MoeReport,
    ) !void {
        assert(ids.len > 0);
        assert(layer < placement.layer_count);

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        if (self.exec_model.plan.layer(layer).kind != .linear_attention) {
            return BindError.WrongShape;
        } else {
            assert(self.exec_model.plan.layer(layer).kind == .linear_attention);
        }
        if (!self.tier_ready) {
            try self.openTier();
        } else {
            assert(self.tier_ready);
        }
        var timer = try std.time.Timer.start();
        const tokens: u32 = @intCast(ids.len);
        const hidden: usize = self.hidden;
        const rows: usize = try self.blockRows(layer);
        const allocator = std.heap.page_allocator;
        const block = try allocator.alloc(f32, @as(usize, tokens) * rows);
        defer allocator.free(block);
        var input_host = try allocator.alloc(f32, @as(usize, tokens) * hidden);
        defer allocator.free(input_host);
        const output_host = try allocator.alloc(f32, @as(usize, tokens) * hidden);
        defer allocator.free(output_host);
        try self.exec_model.resetBlockState(layer);
        // The phases before the MoE block, in the forward's order, exactly as
        // `runPhases` runs them.
        try self.exec_model.runLoadedEmbed(ids);
        try self.exec_model.runLoadedMix(layer, .attn, tokens);
        var stats = exec.Model.BlockStats{};
        self.exec_model.runLoadedBlock(layer, ids, block, &stats) catch |err| {
            std.debug.print("loaded: moe prefix block: {s}\n", .{@errorName(err)});
            return BindError.Kernel;
        };
        try self.exec_model.runLoadedInject(layer, .attn, tokens);
        try self.exec_model.runLoadedMix(layer, .mlp, tokens);
        try self.download(&self.exec_model.state.stream_in.raw, input_host);
        const provider = if (self.forward_provider) |*stored|
            stored
        else
            return BindError.MissingTensor;
        try provider.beginMeasure(layer, input_host);
        defer provider.endMeasure();
        // The reference route comes FIRST: the provider's weighted routed sum
        // is accumulated while the tier serves each expert, and it needs the
        // reference's own top-k weights to scale by. The device route is
        // compared against it after the run.
        ref_moe.forward_route(
            provider.input,
            tokens,
            &provider.oracle_weights,
            &provider.oracle_scratch,
            &provider.oracle_config,
            self.routerOperand(layer, tokens),
        );
        self.exec_model.runLoadedMoe(layer, tokens, provider.interfaceStaged()) catch |err|
            {
                std.debug.print("loaded: routed moe: {s}\n", .{@errorName(err)});
                return BindError.Kernel;
            };
        try self.download(&self.exec_model.state.stream_out, output_host);
        const logit_count: usize = @as(usize, tokens) *
            self.exec_model.config.num_experts;
        const logits_host = try allocator.alloc(f32, logit_count);
        defer allocator.free(logits_host);
        try self.download(&self.exec_model.state.moe_logits, logits_host);
        const router_rms = relativeRms(
            logits_host,
            provider.oracle_scratch.router_logits[0..logit_count],
        );
        // The device's route and the reference's must agree; a disagreement
        // would make the store below read an empty expert slot and is a
        // finding, not a tolerance.
        for (0..tokens) |token| {
            for (0..self.exec_model.config.num_experts_per_tok) |slot| {
                const at = token * self.exec_model.config.num_experts_per_tok + slot;
                if (self.exec_model.moe_selected[at] != provider.oracle_scratch.topk_indices[at]) {
                    return BindError.OffsetMismatch;
                } else {
                    assert(self.exec_model.moe_selected[at] == provider.oracle_scratch.topk_indices[at]);
                }
            }
        }
        ref_moe.forward_shared(
            provider.input,
            tokens,
            &provider.oracle_weights,
            &provider.oracle_scratch,
            &provider.oracle_config,
        );
        // The combine multiplies each expert's product by its router weight;
        // the provider accumulated that weighted sum in `oracle_routed` as it
        // served each expert, because the shared dequantised buffers cannot
        // hold every selected expert at once. The shared expert is the
        // reference's own gated output, the same call `measureShared` uses.
        for (0..@as(usize, tokens) * hidden) |index| {
            input_host[index] = provider.oracle_routed[index] +
                provider.oracle_scratch.shared_out[index];
        }
        report.* = .{
            .layer = layer,
            .tokens = tokens,
            .hot_selected = provider.hot_selected,
            .cold_selected = provider.cold_selected,
            .cold_fetched = provider.cold_fetched,
            // A stream keeps no slab hot: every slab of the tier is copied
            // every walk, so the arena's region is ring space and not residency.
            .hot_slabs = if (self.tier_stream) 0 else self.tier.?.hot_slot_count,
            .cold_slabs = self.tier.?.geometry.slab_count -
                (if (self.tier_stream) 0 else self.tier.?.hot_slot_count),
            .cold_fetch_ns = provider.prepare_ns,
            .cold_fetch_bytes = self.tier.?.fetch_bytes,
            // Bits 0..2 are the provider's per-product answers; bit 3 is the
            // block's own output. A mask here would erase the provider's bits
            // and report a healthy routed block as 0x8 (the stage-L defect:
            // `& 0x8` keeps only bit 3).
            .finite = (provider.finite & 0x7) |
                (@as(u32, @intFromBool(allFinite(output_host))) << 3),
            .pool_slots = provider.pool_slots,
            .router_rel_rms = router_rms,
            .gate_up_rel_rms = provider.accum_gate_up.value(),
            .act_rel_rms = provider.accum_act.value(),
            .down_rel_rms = provider.accum_down.value(),
            .combined_rel_rms = relativeRms(output_host, input_host),
            .elapsed_ns = timer.read(),
        };
        assert(report.tokens == tokens);
        // Every address of the model is either arena-hot or cold: the whole
        // model's space, not one layer's 512.
        assert(report.hot_slabs + report.cold_slabs ==
            self.tier.?.geometry.slab_count);
    }

    /// Returns the model to its start-of-sequence state: every layer cache, the
    /// PLE conv and n-gram history, and the mRoPE tables. `forward` at
    /// `state.length == 0` reads those caches, so a forward that runs after a
    /// probe must reset first or it silently attends to the probe's state.
    ///
    /// While a sequence owns the state, a model-level reset would wipe the KV
    /// and recurrence that sequence's `p` counts: it is refused, and the
    /// sequence's own `close` is the reset.
    pub fn reset(self: *Model) !void {
        if (self.sequence_open) {
            return BindError.SequenceOpen;
        } else {
            assert(!self.sequence_open);
        }
        try self.resetState();
    }

    /// The reset itself, with no lease check: `openSequence` calls it while it
    /// holds the model's only sequence, and `reset` calls it after refusing a
    /// reset while a sequence is live.
    fn resetState(self: *Model) !void {
        assert(self.session.arena != null);
        assert(self.exec_model.state.arena_length > 0);

        try setCurrent(self.session);
        try self.exec_model.reset();
    }

    /// Runs **one** forward over `ids` — the model's only forward
    /// (`exec.Model.forward`), not a second chain — and reports what it did:
    /// the argmax of the last row, whether the residual stayed finite at every
    /// layer, the wall time and the tier's cold-fetch cost.
    ///
    /// The tier is opened first: every routed expert of every layer is read
    /// through it, and the forward refuses (`error.ExpertTierNotWired`) rather
    /// than reading a weight some other way.
    ///
    /// A live sequence has already appended its prompt at `[0, p)`, so a
    /// second forward at `p` would be appended to that KV without the
    /// sequence's bookkeeping: refused by name, never merged.
    pub fn runForwardLoaded(
        self: *Model,
        ids: []const u32,
        report: *ForwardReport,
        gather_logits: bool,
    ) !void {
        if (self.sequence_open) {
            return BindError.SequenceOpen;
        } else {
            assert(!self.sequence_open);
        }
        try self.runForwardIds(ids, report, gather_logits);
    }

    /// The forward body, with no sequence check: a sequence's own prefill and
    /// step are the calls that own the state and must reach it.
    ///
    /// `gather_logits` asks the head to leave the **whole** logits row of the
    /// final window in `state.logits`. A banded head (`exec.zig`'s
    /// `forwardHeadBandSplit`, a layer split) can only do that by gathering the
    /// peers' bands, which every stage takes part in - a layer split's stages
    /// are called symmetrically with the same ids, so they set the same value.
    fn runForwardIds(
        self: *Model,
        ids: []const u32,
        report: *ForwardReport,
        gather_logits: bool,
    ) !void {
        assert(ids.len > 0);
        // A chunk wider than the plan decided is a **refusal by name**, not an
        // assertion: this body is reachable from the C ABI (`count` is checked at
        // the entry, and this is the same check one level in), and a panic here
        // aborts the Rust server instead of returning a code. The bound is the
        // **chunk**; the walk below it is the arena's and `exec.forward` slices
        // the chunk into it. `token_bound_max` is derived from the platform
        // ceiling, so the conversion array below cannot be the thing that
        // refuses (I-118).
        if (ids.len > self.exec_model.chunk_tokens) {
            return BindError.OutOfRange;
        } else {
            assert(ids.len <= self.exec_model.chunk_tokens);
        }
        // Past the KV arena there is no row to append, and the forward's own
        // bound is an assertion: a chunked prefill that walked off the end of
        // the context must be refused here, as a code, before it can abort the
        // process across the C ABI.
        if (@as(u64, self.exec_model.state.length) + ids.len >
            self.exec_model.state.arena_length)
        {
            return BindError.OutOfRange;
        } else {
            assert(@as(u64, self.exec_model.state.length) + ids.len <=
                self.exec_model.state.arena_length);
        }

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        if (!self.tier_ready) {
            try self.openTier();
        } else {
            assert(self.tier_ready);
        }
        const tokens: u32 = @intCast(ids.len);
        // The step path runs here too, so the conversion buffer is on the
        // stack, and it is sized by the **platform** ceiling rather than by
        // this state's bound: every state the loader carves has
        // `tokens_max <= token_bound_max`, so the array holds any chunk the
        // forward accepts. No allocation after init.
        assert(ids.len <= token_bound_max);
        assert(ids.len <= self.exec_model.chunk_tokens);
        var sequence: [token_bound_max]i64 = undefined;
        for (ids, 0..) |id, index| {
            if (id >= self.vocab) {
                return BindError.OutOfRange;
            } else {
                assert(id < self.vocab);
            }
            sequence[index] = @intCast(id);
        }
        self.exec_model.check_layers = true;
        defer self.exec_model.check_layers = false;
        self.exec_model.head_gather_request = gather_logits;
        defer self.exec_model.head_gather_request = false;
        // A forward of two rows or more inside the decode form's row bound is a
        // **verify** and asks the head for every row's argmax; one row is the
        // generation case and asks for the last row's alone (its own field).
        self.exec_model.head_row_argmax = ids.len > 1 and
            ids.len <= self.exec_model.mtp_rows_max;
        defer self.exec_model.head_row_argmax = false;
        // A banded head publishes this forward's winner itself; a stale one
        // from the previous forward must never answer for this one.
        self.exec_model.head_pair = null;
        defer self.exec_model.head_pair = null;
        // Cleared at the start and **not** on the way out: the count and
        // `head_rows` are this forward's answer, which `verifySequence` reads
        // after `runForwardIds` returns. A forward whose head is neither banded
        // nor whole leaves the count at zero, so a stale one can never answer.
        self.exec_model.head_row_count = 0;
        self.exec_model.layer_finite = 0;
        // Per-forward counters: the provider's are cumulative over its
        // lifetime, and a report is one forward (a chunked prefill sums the
        // per-chunk reports, so cumulative figures would double-count).
        const fetches_before = if (self.forward_provider) |provider|
            provider.cold_fetched
        else
            0;
        const prepare_ns_before = if (self.forward_provider) |provider|
            provider.prepare_ns
        else
            0;
        const fetch_bytes_before = if (self.tier) |tier| tier.fetch_bytes else 0;
        const hot_before = if (self.forward_provider) |provider|
            provider.hot_selected
        else
            0;
        const cold_before = if (self.forward_provider) |provider|
            provider.cold_selected
        else
            0;
        const assemble_before = if (self.tier) |tier| tier.assemble_ns else 0;
        const span_before = if (self.tier) |tier| tier.fetch_span_ns else 0;
        const exposed_before = if (self.tier) |tier| tier.fetch_exposed_ns else 0;
        const overlapped_before = if (self.tier) |tier| tier.fetch_overlapped_ns else 0;
        var timer = std.time.Timer.start() catch return BindError.Driver;
        const moe_before = self.exec_model.timings.moe_ns;
        const head_before = self.exec_model.timings.head_ns;
        const embed_before = self.exec_model.timings.embed_ns;
        const route_before = self.exec_model.timings.route_ns;
        const handoff_before = self.exec_model.timings.handoff_ns;
        const hop_wait_before = self.exec_model.timings.hop_wait_ns;
        const barriers_before = self.exec_model.state.host_copy_barriers;
        const copy_sites_before = self.exec_model.state.copy_sites;
        if (self.tier) |*tier| tier.beginFetchAttribution();
        // The route set behind the per-layer table (`INFERNO_LAYER_COST`): one
        // forward's rows, so it starts empty. The cost is a 3 KiB clear, which
        // is why it is unconditional rather than plumbed through the flag.
        if (self.forward_provider) |*provider| {
            provider.resetRouted();
        } else {
            assert(self.forward_provider == null);
        }
        self.exec_model.forward(sequence[0..ids.len]) catch |err| {
            std.debug.print("loaded: forward: {s}\n", .{@errorName(err)});
            return BindError.Kernel;
        };
        const elapsed = timer.read();
        assert(self.exec_model.timings.moe_ns >= moe_before);
        const moe_ns = self.exec_model.timings.moe_ns - moe_before;
        assert(self.exec_model.timings.head_ns >= head_before);
        const head_ns = self.exec_model.timings.head_ns - head_before;
        const bits = self.exec_model.layer_finite;
        // The head's own device-side argmax of the last row, read back: the
        // forward computed it (`forwardHeadBf16` runs the argmax when this rank
        // holds the whole vocabulary), so nothing here reduces logits again.
        const bound = self.exec_model.loadedSource() orelse
            return BindError.MissingTensor;
        var next_token: u32 = 0;
        var next_value: f32 = 0;
        if (rankOwnsTail(self.planMode(), self.rank)) {
            if (!bound.headIsWhole() and self.head_cluster == null) {
                // A row-sliced head's argmax is a quarter of the vocabulary
                // unless the peers are connected: refuse, never report a
                // slice's argmax as the model's token.
                return BindError.WrongShape;
            } else {
                assert(bound.headIsWhole() or self.head_cluster != null);
            }
            if (self.exec_model.head_pair) |pair| {
                // The **banded** head (`exec.zig`'s `forwardHeadBandSplit`) is
                // already reduced, on the host, under `ew_outranks`'s order: the
                // four bands' pairs were read back inside the forward, so there
                // is nothing left to copy out here.
                next_token = pair.index;
                next_value = pair.value;
            } else {
                assert(bound.headIsWhole() or self.head_cluster != null);
                try self.exec_model.state.downloadRawAt(
                    &self.exec_model.state.argmax_index,
                    std.mem.asBytes(&next_token),
                    .argmax_index,
                );
                try self.exec_model.state.downloadRawAt(
                    &self.exec_model.state.argmax_value,
                    std.mem.asBytes(&next_value),
                    .argmax_value,
                );
            }
            if (next_token >= self.vocab) {
                return BindError.OutOfRange;
            } else {
                assert(next_token < self.vocab);
            }
            // The tail rank owns both the residual the draft consumes and the
            // argmax it is graded against; see `dumpMtpProbe`.
            try self.dumpMtpProbe(ids, next_token);
        } else {
            // The head is the last stage's (`DESIGN-layer-split.md` §2.2), so an
            // interior stage has no argmax to report: it reports 0 and says so
            // by its `layers`, which is its own range's count rather than the
            // model's. The stream is still synchronised here, because draining
            // the fetch attribution below reads the lanes' own events.
            assert(!rankOwnsTail(self.planMode(), self.rank));
            try self.exec_model.ple.stream.synchronize();
        }
        // The forward's counters are this forward's, so the fetch timing ring
        // is drained here: the argmax copies above synchronised the compute
        // stream, which is what every lane's copy was awaited by, so every
        // batch this forward issued is complete.
        if (self.tier) |*tier| {
            tier.settleFetchTimings() catch |err| {
                std.debug.print("loaded: fetch timings: {s}\n", .{@errorName(err)});
                return BindError.Driver;
            };
            multi.ExpertTier.printFetchAttribution(tier);
            // **The arena's line, per rank and per forward.** Rank-tagged and
            // unconditional on `INFERNO_FETCH_AUDIT`, because without a tag the
            // four ranks' hit rates cannot be told apart (the load line prints
            // in thread order, which is not rank order), and because the hit
            // rate *is* the residency question the arena exists to answer. It
            // prints only when the deployment has an arena, so the shipped path
            // stays silent.
            if (multi.ExpertTier.forwardCache(tier)) |arena| {
                std.debug.print(
                    "arena rank={d}: {d} slots x {d} B = {d} B pinned, " ++
                        "{d} hits of {d} accesses ({d:.1} %), {d} fills ({d} evictions) " ++
                        "in {d} ms of host assembly\n",
                    .{
                        self.rank,
                        arena.slots,
                        arena.stride_bytes,
                        arena.arena_bytes,
                        arena.hits,
                        arena.hits + arena.misses,
                        arena.hitRate() * 100.0,
                        arena.misses,
                        arena.evictions,
                        arena.fill_ns / std.time.ns_per_ms,
                    },
                );
            } else {
                assert(tier.cache == null);
            }
            // **The residency term, per rank and per forward, on one line.**
            // Every wall this project has quoted rests on this number and none
            // of it was printed: the same tree, the same shape and the same pool
            // ran **3,991** cold fetches in one arm and **8,073** in another, a
            // 910 ms difference of wall, because the *victim policy* decided it
            // (`INFERNO_EVICT_POLICY`; `mass` 1,842 fetches, `recency` 8,073 on
            // this tree). A wall quoted without the hit rate is a number whose
            // main input is invisible, so the line is unconditional on every
            // audit flag, rank-tagged, and one line a forward.
            //
            // `hit` is the share of the router's selections served **in place**
            // from the arena (`hot_selected`): the peer engine's `hit=expert
            // cache`. A selection the arena does not hold is `pcie` - the
            // tier's pool or the mapping - whether or not it has to be moved
            // this forward, so `pcie_slabs` is the selections and `moved` the
            // copies they actually issued (`cold_fetched`).
            if (self.forward_provider) |provider| {
                const hot: u64 = provider.hot_selected - hot_before;
                const cold: u64 = provider.cold_selected - cold_before;
                const selections = hot + cold;
                const moved: u64 = provider.cold_fetched - fetches_before;
                const bytes: u64 = tier.fetch_bytes - fetch_bytes_before;
                // One write per line: `std.debug.print` would write each
                // literal and each field separately, which is `state_module`'s
                // `printLineOnce` note and ~20 syscalls for this one line on
                // every decode step's critical path.
                state_module.printLineOnce(
                    "tier rank={d}: hit={d:.1} % ({d} of {d} selections) " ++
                        "pcie={d} slabs moved, {d:.2} GB this forward; " ++
                        "resident {d} hot + {d} pool of {d} tier slabs, " ++
                        "miss rate {d:.1} % of the pool\n",
                    .{
                        self.rank,
                        if (selections == 0)
                            0.0
                        else
                            100.0 * @as(f64, @floatFromInt(hot)) /
                                @as(f64, @floatFromInt(selections)),
                        hot,
                        selections,
                        moved,
                        @as(f64, @floatFromInt(bytes)) / 1e9,
                        tier.hot_slot_count,
                        provider.pool_slots,
                        tier.geometry.slab_count,
                        if (provider.pool_slots == 0)
                            0.0
                        else
                            100.0 * @as(f64, @floatFromInt(moved)) /
                                @as(f64, @floatFromInt(provider.pool_slots)),
                    },
                );
            } else {
                assert(self.forward_provider == null);
            }
            // The ring's own counter, when it is on: how many of this forward's
            // slabs the walk never had to ask for behind time. Silence is the
            // shipped path, which is what makes a zero-depth arm's log
            // indistinguishable from every number before the ring.
            if (self.forward_provider) |provider| {
                if (provider.stream) {
                    // The stream's own line: how much of the tier this forward
                    // copied, and how far ahead of the walk it ran. A stream's
                    // byte count is `slab_count` per walk whatever the router
                    // did, which is the property being measured.
                    std.debug.print(
                        "expert stream: {d} slabs copied in {d} issues ({d} window), " ++
                            "{d} of {d} passed, {d} still issued ahead at the end\n",
                        .{
                            provider.stream_fetched,
                            provider.stream_issues,
                            provider.stream_window,
                            provider.stream_consumed,
                            provider.tier.geometry.slab_count,
                            provider.stream_cursor -
                                provider.stream_consumed,
                        },
                    );
                } else if (provider.ring_depth > 0) {
                    std.debug.print(
                        "prefetch ring: depth {d} slabs, {d} tranches, {d} of " ++
                            "{d} fetched slabs issued ahead of the walk ({d:.1} %), " ++
                            "{d} still in flight at the end\n",
                        .{
                            provider.ring_depth,
                            provider.ring_tranches,
                            provider.ring_fetched,
                            provider.cold_fetched,
                            if (provider.cold_fetched == 0)
                                0.0
                            else
                                100.0 * @as(f64, @floatFromInt(provider.ring_fetched)) /
                                    @as(f64, @floatFromInt(provider.cold_fetched)),
                            provider.ring_inflight,
                        },
                    );
                } else {
                    assert(provider.ring_depth == 0);
                }
            } else {
                assert(self.forward_provider == null);
            }
            // The route readback is one synchronous D2H per layer, so it is
            // counted with the fetch table rather than inside a kernel's lap.
            //
            // The barrier count beside it is every `cuStreamSynchronize`
            // `State`'s host copies issued for this forward (I-125). It is the
            // number that says whether a prefill is barrier-per-token or
            // barrier-per-layer.
            //
            // **The unit that is comparable across shapes is the copy, not the
            // layer.** One readback is issued per (layer the rank owns x slice
            // of the chunk), so a 16,384-token chunk walked at 4,096 is four
            // copies a layer and an 8,192-token one is two: dividing by the
            // model's 48 layers makes a four-slice forward read 2.25x a
            // two-slice one at an identical per-copy cost. The copy count and
            // the per-copy microseconds are printed so the two shapes cannot be
            // compared by `us/layer` again; `us/layer` is now the rank's own
            // layer count, not the model's.
            const route_site = self.exec_model.state.copy_sites[
                @intFromEnum(
                    state_module.CopySite.route_ids,
                )
            ];
            const route_prior = copy_sites_before[
                @intFromEnum(
                    state_module.CopySite.route_ids,
                )
            ];
            const route_copies = route_site.copies - route_prior.copies;
            const route_copy_ns = route_site.copy_ns - route_prior.copy_ns;
            const route_wait_ns = route_site.wait_ns - route_prior.wait_ns;
            const route_ns = self.exec_model.timings.route_ns - route_before;
            const rank_layers = self.exec_model.state.scope.count();
            state_module.printLineOnce(
                "host thread: route readback {d} us per forward over {d} copies " ++
                    "({d} us each, {d} us/layer over this rank's {d} layers x {d} " ++
                    "slices: {d} copy + {d} wait), moe lap {d} us, {d} host copy " ++
                    "barriers ({d} per 1000 tokens)\n",
                .{
                    route_ns / 1000,
                    route_copies,
                    if (route_copies == 0) 0 else route_ns / 1000 / route_copies,
                    if (rank_layers == 0) 0 else route_ns / 1000 / rank_layers,
                    rank_layers,
                    self.exec_model.cost.slices,
                    route_copy_ns / 1000 / @max(route_copies, 1),
                    route_wait_ns / 1000 / @max(route_copies, 1),
                    (self.exec_model.timings.moe_ns - moe_before) / 1000,
                    self.exec_model.state.host_copy_barriers - barriers_before,
                    (self.exec_model.state.host_copy_barriers - barriers_before) *
                        1000 / tokens,
                },
            );
            // The same count split by the site that issued each barrier
            // (I-129): a per-layer copy is amortised by the chunk, a per-token
            // one serialises the host behind the device, and the two are one
            // number until they are separated.
            self.exec_model.state.printCopySites(copy_sites_before, tokens);
        } else {
            assert(self.tier == null);
        }
        // The routing profile's one write per forward (`INFERNO_ROUTE_PROFILE`):
        // the residency policy is read from these counts, so the forward that
        // produced them is the one that states how many it covers.
        if (self.forward_provider) |*provider| {
            provider.finishProfile();
        } else {
            assert(self.forward_provider == null);
        }
        // Route-prediction statistics are off unless `INFERNO_ROUTE_STATS`
        // named them; printing is a no-op otherwise.
        self.exec_model.printRouteStats(tokens);
        // The host's post-readback work on a single-token step
        // (`INFERNO_HOST_GAP`): a no-op unless the variable asked for it.
        self.exec_model.printHostGap(tokens);
        // The MoE block's boundary-only device span (`INFERNO_MOE_SPAN`): a
        // no-op unless the variable asked for it.
        self.exec_model.printMoeSpan(tokens);
        // The per-layer cost table (`INFERNO_LAYER_COST`): the rows, then the
        // footer that closes the forward's wall against them.
        if (self.exec_model.cost.enabled) {
            const hop_ns = (self.exec_model.timings.handoff_ns - handoff_before) +
                (self.exec_model.timings.hop_wait_ns - hop_wait_before);
            // **The family arm prints its rows on the one recorded forward
            // only.** `INFERNO_LAYER_FAMILY` brackets one forward of the burst
            // and attributes its rows; printing the per-layer rows of the other
            // forwards is a 48-line-per-rank-per-forward storm (W13-GAP §5.4:
            // +4.9 ms/token on the burst median, 7.8 MB a log). The
            // per-layer arm alone (`INFERNO_LAYER_COST=1`, family off) is
            // unchanged and still prints every forward's rows.
            if (!self.exec_model.cost_family.enabled or
                self.exec_model.cost_family.attributable())
            {
                self.printLayerCostRows(
                    &self.exec_model.cost,
                    if (self.tier) |*tier| tier else null,
                    if (self.forward_provider) |*provider| provider else null,
                    tokens,
                );
            }
            self.printLayerCostTotal(
                &self.exec_model.cost,
                tokens,
                elapsed,
                hop_ns,
                head_ns,
                self.exec_model.timings.embed_ns - embed_before,
            );
            // The same forward's device time split into the peer engine's
            // families (`INFERNO_LAYER_FAMILY`): the columns are on the rows and
            // the footer above, and this line says which forward they are - so
            // printed after both, and a no-op on every other forward.
            self.exec_model.cost_family.print();
        } else {
            assert(!self.exec_model.cost.enabled);
        }
        report.* = .{
            .rank = self.rank,
            .device_index = self.session.device_index,
            .tokens = tokens,
            // The layers **this rank walked**: the whole model for every mode
            // but a layer split, whose stage reports its own range and whose
            // finiteness mask is its own scope's.
            .layers = self.exec_model.state.scope.count(),
            .next_token = next_token,
            .next_value = next_value,
            .layer_finite = bits,
            // The scope's own mask: `[first, first + count)` bits set, which is
            // the mask `exec` seeds the device reduction with.
            .all_finite = @intFromBool(bits == scopeMask(self.exec_model.state.scope)),
            .cold_fetches = if (self.forward_provider) |provider|
                provider.cold_fetched - fetches_before
            else
                0,
            .cold_fetch_ns = if (self.forward_provider) |provider|
                provider.prepare_ns - prepare_ns_before
            else
                0,
            .cold_fetch_bytes = if (self.tier) |tier|
                tier.fetch_bytes - fetch_bytes_before
            else
                0,
            .assemble_ns = if (self.tier) |tier|
                tier.assemble_ns - assemble_before
            else
                0,
            .fetch_span_ns = if (self.tier) |tier|
                tier.fetch_span_ns - span_before
            else
                0,
            .fetch_exposed_ns = if (self.tier) |tier|
                tier.fetch_exposed_ns - exposed_before
            else
                0,
            .fetch_overlapped_ns = if (self.tier) |tier|
                tier.fetch_overlapped_ns - overlapped_before
            else
                0,
            .elapsed_ns = elapsed,
            .tier_pinned_bytes = if (self.tier) |tier|
                multi.ExpertTier.hostAllocatedBytes(&tier)
            else
                0,
            .moe_ns = moe_ns,
            .head_ns = head_ns,
            .handoff_ns = self.exec_model.timings.handoff_ns - handoff_before,
            .hop_wait_ns = self.exec_model.timings.hop_wait_ns - hop_wait_before,
        };
        assert(report.layers == self.exec_model.state.scope.count());
        assert(report.tokens == tokens);
    }

    /// The **rows** of `INFERNO_LAYER_COST`: one line per layer of this rank's
    /// scope, rank-tagged because a layer split's four ranks walk disjoint
    /// ranges and write to one log.
    ///
    /// The columns every `layer cost` row carries, whichever arm printed it:
    /// the layer's own laps (`exec.LayerCost`), the fetch its walk issued
    /// (`multi.LayerFetch` counts moves per layer whatever the supply mechanism
    /// is) and the route mass that fetch serves (`TierProvider.routed_count`) -
    /// the three quantities a stage's cost is made of, which is what a split
    /// has to equalise.
    const layer_cost_columns =
        "layer cost rank={d} layer={d} kind={s} tokens={d} slices={d} " ++
        "total_ms={d:.2} moe_ms={d:.2} route_ms={d:.2} attn_ms={d:.2} rest_ms={d:.2} " ++
        "fetches={d} fetch_mb={d:.2} exposed_ms={d:.2} experts={d}/{d}";

    /// The twelve families `INFERNO_LAYER_FAMILY` attributes a layer to, named
    /// as the peer engine names them and in its order, so a row of ours and a
    /// per-chunk figure of theirs are read against each other directly.
    const layer_family_columns =
        " inputs_ms={d:.2} ple_ms={d:.2} hyper_read_ms={d:.2} gdn_ms={d:.2} " ++
        "qsa_proj_ms={d:.2} indexer_ms={d:.2} qsa_attn_ms={d:.2} router_ms={d:.2} " ++
        "shared_ms={d:.2} routed_ms={d:.2} hyper_write_ms={d:.2} other_ms={d:.2}";

    fn printLayerCostRows(
        self: *Model,
        cost: *const exec.LayerCost,
        tier: ?*const multi.ExpertTier,
        provider: ?*const TierProvider,
        tokens: u32,
    ) void {
        assert(cost.enabled);
        assert(tokens > 0);
        var owned: [placement.layer_count]u32 = undefined;
        for (self.exec_model.state.scope.layers(&owned)) |layer| {
            self.printLayerCostRow(cost, tier, provider, tokens, layer);
        }
    }

    /// One `layer cost` row, and - on the one forward `INFERNO_LAYER_FAMILY`
    /// recorded - the twelve families that row's `total_ms` decomposes into.
    ///
    /// **The families are on the same line only when they are this forward's.**
    /// `kernel_family.Table` brackets the launches of one forward and keeps it,
    /// so on every other forward of the arm the columns would be another
    /// forward's device time printed beside these laps; they are omitted there
    /// and the row says nothing rather than something wrong.
    fn printLayerCostRow(
        self: *Model,
        cost: *const exec.LayerCost,
        tier: ?*const multi.ExpertTier,
        provider: ?*const TierProvider,
        tokens: u32,
        layer: u32,
    ) void {
        assert(cost.enabled);
        assert(tokens > 0);
        const moe = cost.moe_ns[layer];
        const attention = cost.attention_ns[layer];
        const total = cost.total_ns[layer];
        const route = cost.route_ns[layer];
        assert(moe + attention <= total);
        // The readback is inside the MoE lap by construction (`moeBlock` starts
        // that lap before the router) - asserted rather than assumed, because a
        // `route_ms` larger than `moe_ms` would mean the two laps came from
        // different clocks and `moe_ms - route_ms` would be meaningless.
        assert(route <= moe);
        const slab_bytes = if (tier) |t| t.geometry.slab_bytes else 0;
        const row = if (tier) |t| t.layers[layer] else multi.LayerFetch{};
        const fetch_mb = @as(f64, @floatFromInt(row.moves * slab_bytes)) / 1e6;
        const exposed_ms = @as(f64, @floatFromInt(row.exposed_ns)) / 1e6;
        const experts = if (provider) |p| p.routed_count[layer] else 0;
        const table = &self.exec_model.cost_family;
        if (table.attributable()) {
            const index: u16 = @intCast(layer);
            std.debug.print(layer_cost_columns ++ layer_family_columns ++ "\n", .{
                self.rank,
                layer,
                @tagName(placement.layerKindAt(layer)),
                tokens,
                cost.slices,
                @as(f64, @floatFromInt(total)) / 1e6,
                @as(f64, @floatFromInt(moe)) / 1e6,
                @as(f64, @floatFromInt(route)) / 1e6,
                @as(f64, @floatFromInt(attention)) / 1e6,
                @as(f64, @floatFromInt(total - moe - attention)) / 1e6,
                row.moves,
                fetch_mb,
                exposed_ms,
                experts,
                placement.experts_total,
                table.familyMs(index, .inputs),
                table.familyMs(index, .ple),
                table.familyMs(index, .hyper_read),
                table.familyMs(index, .gdn),
                table.familyMs(index, .qsa_projections),
                table.familyMs(index, .indexer),
                table.familyMs(index, .qsa_attention),
                table.familyMs(index, .router),
                table.familyMs(index, .shared_expert),
                table.familyMs(index, .routed_experts),
                table.familyMs(index, .hyper_write),
                table.familyMs(index, .other),
            });
        } else {
            std.debug.print(layer_cost_columns ++ "\n", .{
                self.rank,
                layer,
                @tagName(placement.layerKindAt(layer)),
                tokens,
                cost.slices,
                @as(f64, @floatFromInt(total)) / 1e6,
                @as(f64, @floatFromInt(moe)) / 1e6,
                @as(f64, @floatFromInt(route)) / 1e6,
                @as(f64, @floatFromInt(attention)) / 1e6,
                @as(f64, @floatFromInt(total - moe - attention)) / 1e6,
                row.moves,
                fetch_mb,
                exposed_ms,
                experts,
                placement.experts_total,
            });
        }
    }

    /// The **footer** of `INFERNO_LAYER_COST`: this rank's layers summed, then
    /// every other term of the forward's wall, so a table that missed a term
    /// reads as an `unattributed` gap instead of as a plausible breakdown.
    /// `wall` is the forward's own elapsed time and the rows are inside it.
    fn printLayerCostTotal(
        self: *Model,
        cost: *const exec.LayerCost,
        tokens: u32,
        elapsed_ns: u64,
        hop_ns: u64,
        head_ns: u64,
        embed_ns: u64,
    ) void {
        assert(cost.enabled);
        assert(tokens > 0);
        const first = self.exec_model.state.scope.first();
        assert(self.exec_model.state.scope.count() > 0);
        var owned: [placement.layer_count]u32 = undefined;
        var total: u64 = 0;
        var moe: u64 = 0;
        var route: u64 = 0;
        var attention: u64 = 0;
        for (self.exec_model.state.scope.layers(&owned)) |layer| {
            total += cost.total_ns[layer];
            moe += cost.moe_ns[layer];
            route += cost.route_ns[layer];
            attention += cost.attention_ns[layer];
        }
        assert(moe + attention <= total);
        assert(route <= moe);
        // **The hop is inside the pre-stage lap on every stage but the first.**
        // `forwardSlice` laps `embed_ns` across the embedding gather *or* the
        // residual receive, so on an interior stage that lap already contains
        // the hop and adding both counts it twice (it did: rank 2's footer read
        // `hop 4,024` and `embed 4,024` for one receive). `scope.first() != 0` is
        // the identical test `stageIsFirst` makes, spelled here because the
        // stage is not attached on every deployment.
        const hop_inside_embed = first != 0;
        const embed_outside = if (hop_inside_embed)
            embed_ns - @min(embed_ns, hop_ns)
        else
            embed_ns;
        const attributed = total + embed_outside + head_ns + hop_ns;
        // A negative `unattributed` would mean a term was counted twice; it is
        // reported as zero rather than as a wrapped number.
        const unattributed = if (elapsed_ns > attributed)
            elapsed_ns - attributed
        else
            0;
        assert(total > 0);
        std.debug.print(
            "layer cost rank={d} total: layers={d} slices={d} layer_ms={d:.2} " ++
                "(moe {d:.2} of which route readback {d:.2} -> moe work {d:.2}, " ++
                "attn {d:.2}, rest {d:.2}), embed_or_receive_ms={d:.2}, " ++
                "of which hop_ms={d:.2}, head_ms={d:.2}, unattributed_ms={d:.2}, " ++
                "wall_ms={d:.2}\n",
            .{
                self.rank,
                self.exec_model.state.scope.count(),
                cost.slices,
                @as(f64, @floatFromInt(total)) / 1e6,
                @as(f64, @floatFromInt(moe)) / 1e6,
                @as(f64, @floatFromInt(route)) / 1e6,
                @as(f64, @floatFromInt(moe - route)) / 1e6,
                @as(f64, @floatFromInt(attention)) / 1e6,
                @as(f64, @floatFromInt(total - moe - attention)) / 1e6,
                @as(f64, @floatFromInt(embed_ns)) / 1e6,
                @as(f64, @floatFromInt(hop_ns)) / 1e6,
                @as(f64, @floatFromInt(head_ns)) / 1e6,
                @as(f64, @floatFromInt(unattributed)) / 1e6,
                @as(f64, @floatFromInt(elapsed_ns)) / 1e6,
            },
        );
        // The footer's family half, on the one forward the attribution
        // recorded: the twelve families summed over this rank's rows, with the
        // device time they are a share of, so a family reads as a share of
        // compute rather than as an absolute nobody can check.
        if (self.exec_model.cost_family.attributable()) self.printLayerCostFamilies(tokens);
    }

    /// The **family footer** of `INFERNO_LAYER_FAMILY`: this rank's twelve
    /// families over the whole recorded forward, and the device time they add up
    /// to. A line of its own rather than more columns on `layer cost rank=…
    /// total:`, because that line already closes nine terms against the wall and
    /// these twelve close a different quantity - device time, with the tier's
    /// exposed fetch and the host's own time deliberately outside it.
    fn printLayerCostFamilies(self: *Model, tokens: u32) void {
        assert(tokens > 0);
        const table = &self.exec_model.cost_family;
        assert(table.attributable());
        const device_ms = table.deviceMs();
        assert(device_ms >= 0);
        std.debug.print(
            "layer cost rank={d} family: tokens={d} device_ms={d:.2}" ++
                layer_family_columns ++ "\n",
            .{
                self.rank,
                tokens,
                device_ms,
                table.totalMs(.inputs),
                table.totalMs(.ple),
                table.totalMs(.hyper_read),
                table.totalMs(.gdn),
                table.totalMs(.qsa_projections),
                table.totalMs(.indexer),
                table.totalMs(.qsa_attention),
                table.totalMs(.router),
                table.totalMs(.shared_expert),
                table.totalMs(.routed_experts),
                table.totalMs(.hyper_write),
                table.totalMs(.other),
            },
        );
    }

    /// Opens the model's one sequence: voids the caches, prefills `ids` through
    /// the same forward (`runForwardIds`, one chunk per `tokens_max`), and
    /// hands back the handle plus the argmax of the prompt's last row.
    ///
    /// The sequence owns the KV rows `[0, p)`, the GDN recurrence, the mRoPE
    /// position and `p` from here until `closeSequence`: every other path that
    /// would write them is refused while `sequence_open` is set.
    pub fn openSequence(
        self: *Model,
        ids: []const u32,
        logits_out: ?[]f32,
        report: *SequenceOpenReport,
    ) !*Sequence {
        if (ids.len == 0) {
            return BindError.EmptyPrompt;
        } else {
            assert(ids.len > 0);
        }
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        if (ids.len > self.exec_model.state.arena_length) {
            return BindError.OutOfRange;
        } else {
            assert(ids.len <= self.exec_model.state.arena_length);
        }
        if (self.sequence_open) {
            return BindError.SequenceOpen;
        } else {
            assert(!self.sequence_open);
        }
        if (logits_out) |logits| {
            if (logits.len < self.vocab) {
                return BindError.OutOfRange;
            } else {
                assert(logits.len >= self.vocab);
            }
        } else {
            assert(logits_out == null);
        }
        const slot_index = claimSequenceSlot(self) orelse
            return BindError.OutOfSequences;
        const slot = &sequence_slots[slot_index];
        // The verify's per-row points belong to the sequence that reserved them;
        // a fresh open starts with none (`close` and `invalidate` both release
        // them).
        assert(self.row_points == null);
        assert(self.route_points == null);
        self.sequence_open = true;
        errdefer {
            self.sequence_open = false;
            releaseSequenceSlot(slot_index);
        }
        try self.resetState();
        // A speculative deployment's per-row verify points are state this
        // deployment holds: reserved before the prompt's forward opens the
        // expert tier, which sizes its pool to every byte left beside the arena.
        if (self.exec_model.mtp_rows_max > 1) {
            try self.reserveVerifyRowPoints(slot);
        } else {
            assert(self.exec_model.mtp_rows_max == 1);
        }
        // The route-speculative step's restore point is reserved here for the
        // same reason: the prompt's forward opens the expert tier, which sizes
        // its pool to every byte left beside the arena.
        if (routeSpeculativeRequested()) {
            try self.reserveRoutePoints(slot);
            errdefer self.releaseRoutePoints();
        } else {
            assert(self.route_points == null);
        }
        // The prefix cache's block checkpoints are reserved for the same reason
        // and at the same point: the prompt's forward below is what opens the
        // expert tier, and a shadow set allocated after that finds the card full.
        try self.reserveCheckpoints(slot);
        const result = try self.prefillIds(ids, logits_out);
        slot.position = @intCast(ids.len);
        slot.kv_rows_valid = @intCast(ids.len);
        report.* = .{
            .elapsed_ns = result.elapsed_ns,
            .layer_finite = result.layer_finite,
            .tokens = @intCast(ids.len),
            .chunks = result.chunks,
            .position = slot.position,
            .next_token = result.next_token,
            // **This rank's own scope**, as `ForwardReport.all_finite` is (the
            // `runForwardIds` report this number is copied from). The whole
            // 48-layer mask was wrong for a layer split: a stage owns 14/12/10/12
            // layers, so its `layer_finite` never held every bit and the open
            // report answered 0 for a healthy prefill on all four ranks (found
            // by SRV-1's `LocalEngine`, which checks the prefill's finiteness).
            .all_finite = @intFromBool(
                result.layer_finite == scopeMask(self.exec_model.state.scope),
            ),
            .next_value = result.next_value,
        };
        const cell = issueSequenceCell(slot_index);
        assert(cell.slot == slot_index);
        return cell;
    }

    /// What one chunked prefill of ids did, over the forwards it needed.
    const PrefillResult = struct {
        elapsed_ns: u64,
        chunks: u32,
        layer_finite: u64,
        next_token: u32,
        next_value: f32,
    };

    /// Walks `ids` at the model's current position in chunks of the plan's
    /// token bound, downloading the last row's logits when `logits_out` is
    /// given.
    ///
    /// **The one prefill loop.** `openSequence` runs it for the prompt and
    /// `appendSequence` for a prefix-cache tail, so a restored-then-appended
    /// suffix is the same code the cold run executed.
    fn prefillIds(
        self: *Model,
        ids: []const u32,
        logits_out: ?[]f32,
    ) !PrefillResult {
        assert(ids.len > 0);
        assert(self.forward_ready);
        assert(ids.len <= self.exec_model.state.arena_length);

        var timer = std.time.Timer.start() catch return BindError.Driver;
        const chunk_max: usize = self.exec_model.chunk_tokens;
        var done: usize = 0;
        var chunks: u32 = 0;
        var last_take: usize = 0;
        var layer_finite: u64 = std.math.maxInt(u64);
        var last: ForwardReport = undefined;
        while (done < ids.len) {
            const take = @min(chunk_max, ids.len - done);
            try self.runForwardIds(
                ids[done .. done + take],
                &last,
                logits_out != null,
            );
            layer_finite &= last.layer_finite;
            chunks += 1;
            last_take = take;
            done += take;
        }
        const elapsed = timer.read();
        if (logits_out) |logits| {
            // The head wrote the chunk's **last** `min(take, logits_rows)` rows
            // into the window, so the prompt's last row is the window's last —
            // not row `take - 1`, which is outside the window once a chunk is
            // wider than it.
            const rows: usize = @min(last_take, forward_arena.logits_rows);
            assert(rows > 0);
            const row = rowView(
                self.exec_model.state.logits,
                @intCast(rows - 1),
                self.vocab,
            );
            self.exec_model.state.downloadF32(
                &row,
                logits[0..self.vocab],
            ) catch |err| {
                std.debug.print("loaded: prefill row: {s}\n", .{@errorName(err)});
                return BindError.Driver;
            };
        } else {
            assert(logits_out == null);
        }
        return .{
            .elapsed_ns = elapsed,
            .chunks = chunks,
            .layer_finite = layer_finite,
            .next_token = last.next_token,
            .next_value = last.next_value,
        };
    }

    /// Appends `token` at `slot.position`, attends over `[0, position]`, and
    /// returns the logits of that position. The KV row, the GDN recurrence and
    /// the mRoPE row all advance through the one forward; this is a chunk of
    /// one, not a second chain.
    ///
    /// A failed step invalidates the sequence: the caches may already hold half
    /// a token, so the next call must be `openSequence`, never a retry.
    pub fn stepSequence(
        self: *Model,
        slot: *SequenceSlot,
        token: u32,
        logits_out: ?[]f32,
    ) !SequenceStepReport {
        assert(slot.model == self);
        assert(self.sequence_open);

        if (token >= self.vocab) {
            return BindError.OutOfRange;
        } else {
            assert(token < self.vocab);
        }
        if (logits_out) |logits| {
            if (logits.len < self.vocab) {
                return BindError.OutOfRange;
            } else {
                assert(logits.len >= self.vocab);
            }
        } else {
            assert(logits_out == null);
        }
        if (self.exec_model.state.length != slot.position) {
            self.invalidateSequence(slot);
            return BindError.SequenceState;
        } else {
            assert(self.exec_model.state.length == slot.position);
        }
        const position = slot.position;
        var ids = [_]u32{token};
        var forward: ForwardReport = undefined;
        self.runForwardIds(ids[0..], &forward, logits_out != null) catch |err| {
            self.invalidateSequence(slot);
            return err;
        };
        slot.position = position + 1;
        slot.kv_rows_valid = @max(slot.kv_rows_valid, slot.position);
        if (logits_out) |logits| {
            const row = rowView(self.exec_model.state.logits, 0, self.vocab);
            self.exec_model.state.downloadF32(
                &row,
                logits[0..self.vocab],
            ) catch |err| {
                std.debug.print("loaded: step row: {s}\n", .{@errorName(err)});
                self.invalidateSequence(slot);
                return BindError.Driver;
            };
        } else {
            assert(logits_out == null);
        }
        return .{
            .elapsed_ns = forward.elapsed_ns,
            .layer_finite = forward.layer_finite,
            .position = position,
            .next_position = slot.position,
            .next_token = forward.next_token,
            .all_finite = forward.all_finite,
            .next_value = forward.next_value,
            .cold_fetches = forward.cold_fetches,
            .cold_fetch_ns = forward.cold_fetch_ns,
            .cold_fetch_bytes = forward.cold_fetch_bytes,
            .assemble_ns = forward.assemble_ns,
            .moe_ns = forward.moe_ns,
            .fetch_span_ns = forward.fetch_span_ns,
            .fetch_exposed_ns = forward.fetch_exposed_ns,
            .fetch_overlapped_ns = forward.fetch_overlapped_ns,
        };
    }

    /// Verifies `ids` (`1`..=`mtp_rows_max`, so `k + 1` rows of 2..9 a round,
    /// or one row for the re-append of a rejected round) in **one** forward and
    /// writes the device's argmax of each row into `out_tokens`.
    ///
    /// This is the verify half of a speculative round and nothing else: it
    /// appends the rows at `slot.position`, runs the one forward (the decode
    /// form, because `INFERNO_MTP_K` raised the row bound), and reports the
    /// target's own greedy id for each row. The accept rule lives in Rust
    /// (`host/src/engine/speculate.rs`); a rejection is undone by the
    /// snapshot/restore pair below, and the accepted rows are re-appended —
    /// through this same call, one row included, so the re-append's id is the
    /// one a single-token step produces (`head_row_argmax` is `window == 1`
    /// there: `argmax_first` 0, one row, the reduction the step already runs).
    ///
    /// **Every rank learns every id.** The banded head reduces the four bands'
    /// pairs per row inside the forward, so all four ranks hold the same
    /// `head_rows` and none of them has to be told the answer — which is what
    /// the re-append's comparison of the two forwards needs, the `step` report
    /// carrying the argmax on the tail rank alone.
    pub fn verifySequence(
        self: *Model,
        slot: *SequenceSlot,
        ids: []const u32,
        out_tokens: []u32,
        logits_out: ?[]f32,
    ) !SequenceVerifyReport {
        assert(slot.model == self);
        assert(self.sequence_open);

        if (ids.len < 1) {
            return BindError.OutOfRange;
        } else {
            assert(ids.len >= 1);
        }
        // The row bound is the decode form's: above it the forward would take
        // the prefill form and the ids would no longer be the single-token
        // steps' ids, which is the whole point of verifying them.
        if (ids.len > self.exec_model.mtp_rows_max) {
            return BindError.OutOfRange;
        } else {
            assert(ids.len <= self.exec_model.mtp_rows_max);
        }
        if (out_tokens.len != ids.len) {
            return BindError.OutOfRange;
        } else {
            assert(out_tokens.len == ids.len);
        }
        // A sampled round's `p` rows: the caller asks for every verified row's
        // whole logits vector (`ids.len * vocab` floats). `runForwardIds`
        // gathers each window row across the four bands, which every stage
        // takes part in, so the flag must be the same on all four (`ids` is).
        if (logits_out) |logits| {
            const wanted = @as(u64, ids.len) * self.vocab;
            if (logits.len < wanted) {
                return BindError.OutOfRange;
            } else {
                assert(logits.len >= wanted);
            }
        } else {
            assert(logits_out == null);
        }
        if (self.exec_model.state.length != slot.position) {
            self.invalidateSequence(slot);
            return BindError.SequenceState;
        } else {
            assert(self.exec_model.state.length == slot.position);
        }
        const position = slot.position;
        var forward: ForwardReport = undefined;
        const rows_expected: u32 = @intCast(ids.len);
        // **The per-row points**: the verify's forward writes the state it holds
        // at each of its rows into the reserved region, so a rejected round can
        // restore row `m` without a forward. **Every row but the last**: the
        // state after the last row is the live state the forward leaves, and a
        // round only restores when a draft failed, so `restoreRow` is never
        // asked for that row (`snapshot.zig`'s `RowPoints`).
        if (self.row_points) |*points| {
            assert(rows_expected <= points.rows);
            points.captured = 0;
            self.exec_model.row_capture = points;
        } else {
            assert(rows_expected == 1);
        }
        defer self.exec_model.row_capture = null;
        self.runForwardIds(ids, &forward, logits_out != null) catch |err| {
            self.invalidateSequence(slot);
            return err;
        };
        const rows: u32 = @intCast(ids.len);
        if (self.row_points) |*points| {
            points.start = position;
            points.captured = rows - 1;
        } else {
            assert(rows == 1);
        }
        if (self.exec_model.head_row_count != rows) {
            // A head that reduced no per-row pairs - a whole head on one rank,
            // or a stage that owns none - cannot answer a verify. Refused by
            // name after the forward, never answered from a stale pair.
            self.invalidateSequence(slot);
            return BindError.WrongShape;
        } else {
            assert(self.exec_model.head_row_count == rows);
        }
        for (out_tokens, 0..) |*token, row| {
            const pair = self.exec_model.head_rows[row];
            if (pair.index >= self.vocab) return BindError.OutOfRange;
            token.* = pair.index;
        }
        // The rows the forward left in `state.logits`: after the banded head's
        // gather every stage holds the window's full rows, and only the tail's
        // copy is the one the host reads (a peer's is the same bytes and would
        // be a second copy of the same transfer).
        if (logits_out) |logits| {
            if (rankOwnsTail(self.planMode(), self.rank)) {
                for (0..rows) |row| {
                    const view = rowView(self.exec_model.state.logits, @intCast(row), self.vocab);
                    const offset = row * self.vocab;
                    self.exec_model.state.downloadF32(
                        &view,
                        logits[offset..][0..self.vocab],
                    ) catch |err| {
                        std.debug.print("loaded: verify row: {s}\n", .{@errorName(err)});
                        self.invalidateSequence(slot);
                        return BindError.Driver;
                    };
                }
            } else {
                assert(!rankOwnsTail(self.planMode(), self.rank));
            }
        } else {
            assert(logits_out == null);
        }
        slot.position = position + rows;
        slot.kv_rows_valid = @max(slot.kv_rows_valid, slot.position);
        assert(slot.position == position + rows);
        return .{
            .elapsed_ns = forward.elapsed_ns,
            .layer_finite = forward.layer_finite,
            .position = position,
            .next_position = slot.position,
            .rows = rows,
            .all_finite = forward.all_finite,
            .next_token = out_tokens[0],
            .next_value = self.exec_model.head_rows[0].value,
            .cold_fetches = forward.cold_fetches,
            .cold_fetch_ns = forward.cold_fetch_ns,
            .cold_fetch_bytes = forward.cold_fetch_bytes,
            .assemble_ns = forward.assemble_ns,
            .moe_ns = forward.moe_ns,
            .fetch_span_ns = forward.fetch_span_ns,
            .fetch_exposed_ns = forward.fetch_exposed_ns,
            .fetch_overlapped_ns = forward.fetch_overlapped_ns,
        };
    }

    /// Points the draft module at the open sequence's last accepted row:
    /// copies `state.hyper` row `hidden_row` (0 of the last one-token step, or
    /// the accepted row of a verify) into the module's `h`, and puts the draft
    /// KV cursor one row before the sequence's position. A rank without the
    /// module has nothing to seed and returns.
    ///
    /// The seed is **not** a collective: only the rank that holds the module
    /// acts, and the next `draftStep`'s band rendezvous is where the four ranks
    /// meet. In a layer split that is the tail rank alone holding the row it
    /// needs, which is why `hidden_row` names a row of **this rank's**
    /// `state.hyper` and is only meaningful there.
    pub fn seedDraft(
        self: *Model,
        slot: *SequenceSlot,
        hidden_row: u32,
        draft_position: u32,
    ) !void {
        assert(slot.model == self);
        assert(self.sequence_open);

        if (self.exec_model.state.length != slot.position) {
            self.invalidateSequence(slot);
            return BindError.SequenceState;
        } else {
            assert(self.exec_model.state.length == slot.position);
        }
        try setCurrent(self.session);
        self.exec_model.seedDraft(hidden_row, draft_position) catch |err| {
            self.invalidateSequence(slot);
            return switch (err) {
                error.DraftPositionOutOfRange, error.OutOfRange => BindError.OutOfRange,
                else => err,
            };
        };
    }

    /// One MTP draft step over the open sequence: `tokens == 1`, the module's
    /// arithmetic on the tail, and — when the caller wants the id — the
    /// four-rank band rendezvous over the draft's sample row. The reduced id is
    /// returned **the same on every rank** — the band's reduce runs on all four
    /// — and is also written to `out_token`.
    ///
    /// `out_token == null` is the advance pass alone: the next chained step's
    /// hidden is written, the final mixer and sample cast are skipped (nothing
    /// reads `state.mixed` or a sample row without the band, and the next step's
    /// embedding upload overwrites `state.stream_bf16`), and the band is skipped,
    /// so the next step of the chain consumes the hidden without paying the
    /// head's 0.65 ms.
    /// The chain needs an id only where the token is not already known: draft
    /// `i + 1` takes draft `i`'s id through `fc_embedding`, so the round's
    /// **first** step (whose input is the accepted token `a_m` and whose id is
    /// the `pending` the round already holds) is the one call that can skip it.
    ///
    /// The shell of a speculative round: `host/src/engine/mtp.rs` chains
    /// `k + 1` of these from the seeded row and hands the last `k` ids to
    /// `run_round` as the drafts.
    ///
    /// **`logits_out` asks for the sample row itself** (`vocab` floats): the
    /// banded head gathers the four bands and the tail copies the row to the
    /// host, which is what a sampled round's proposal distribution `q` is
    /// computed from (the four ranks' bands are the same bytes; only the
    /// tail's is downloaded). It runs the band even when `out_token` is null.
    pub fn draftStep(
        self: *Model,
        slot: *SequenceSlot,
        token: u32,
        out_token: ?*u32,
        logits_out: ?[]f32,
    ) !SequenceDraftReport {
        assert(slot.model == self);
        assert(self.sequence_open);

        if (self.exec_model.state.length != slot.position) {
            self.invalidateSequence(slot);
            return BindError.SequenceState;
        } else {
            assert(self.exec_model.state.length == slot.position);
        }
        if (token >= self.vocab) return BindError.OutOfRange;
        if (logits_out) |logits| {
            if (logits.len < self.vocab) {
                return BindError.OutOfRange;
            } else {
                assert(logits.len >= self.vocab);
            }
        } else {
            assert(logits_out == null);
        }
        try setCurrent(self.session);
        var timer = try std.time.Timer.start();
        var report: SequenceDraftReport = .{
            .elapsed_ns = 0,
            .draft_ns = 0,
            .band_ns = 0,
            .next_token = 0,
            .position = 0,
            .next_position = 0,
            .next_prob = 0.0,
        };
        // The module lives on the tail alone (`placement.rankHoldsDraft`); the
        // other three ranks hold no draft state and go straight to the band.
        // The final mixer and sample cast are dead weight only when neither an
        // id nor a row is asked for (the round's advance).
        const want_band = out_token != null or logits_out != null;
        if (self.exec_model.draft_scratch != null) {
            report.position = self.exec_model.draft_cursor;
            report.next_position = report.position + 1;
            // `want_band == false` is the round's advance (`draft_advance`):
            // the band is skipped and its sample row is never read, so the
            // module skips the dead final mixer and sample cast too.
            self.exec_model.draftStep(token, want_band) catch |err| {
                self.invalidateSequence(slot);
                return switch (err) {
                    error.DraftNotBound, error.DraftNotCached => BindError.MissingTensor,
                    error.DraftPositionOutOfRange, error.IdOutOfRange => BindError.OutOfRange,
                    else => err,
                };
            };
            report.draft_ns = timer.lap();
            if (report.next_position != self.exec_model.draft_cursor) {
                self.invalidateSequence(slot);
                return BindError.SequenceState;
            } else {
                assert(report.next_position == self.exec_model.draft_cursor);
            }
        } else {
            assert(self.exec_model.draft_cursor == 0);
        }
        if (!want_band) {
            // Module pass only: no band, and no id to report.
            assert(report.band_ns == 0 and report.next_token == 0);
            assert(out_token == null and logits_out == null);
            report.elapsed_ns = report.draft_ns;
            return report;
        } else {
            assert(want_band);
        }
        const loaded = self.exec_model.loadedSource() orelse
            return BindError.MissingTensor;
        // The sample row is the tail's `stream_bf16` row 0; the band is the
        // generation case the decode step runs, `window = 1`, and it gathers
        // the four bands into `state.logits` only when the caller asked for
        // the row itself.
        //
        // **The probability of the id the band answers** is asked for whenever
        // an id is (`out_token != null`): the band head already reduces the
        // global argmax, and one `ew_band_mass` per band gives the row's
        // normaliser, so the drafter's per-position chance costs one small
        // kernel and one 4-byte readback a step instead of a 1 MB row copy and
        // a host softmax.
        self.exec_model.head_mass_request = out_token != null;
        defer self.exec_model.head_mass_request = false;
        self.exec_model.forwardHeadBandSplit(loaded, 1, 1, logits_out != null) catch |err| {
            self.invalidateSequence(slot);
            return err;
        };
        report.band_ns = timer.lap();
        if (self.exec_model.head_row_count != 1) {
            self.invalidateSequence(slot);
            return BindError.WrongShape;
        } else {
            assert(self.exec_model.head_row_count == 1);
        }
        const pair = self.exec_model.head_rows[0];
        if (pair.index >= self.vocab) return BindError.OutOfRange;
        if (out_token) |target| target.* = pair.index;
        report.next_token = pair.index;
        if (out_token != null) {
            report.next_prob = self.exec_model.head_mass;
            assert(report.next_prob > 0.0 and report.next_prob <= 1.0);
        } else {
            assert(report.next_prob == 0.0);
        }
        if (logits_out) |logits| {
            if (rankOwnsTail(self.planMode(), self.rank)) {
                const view = rowView(self.exec_model.state.logits, 0, self.vocab);
                self.exec_model.state.downloadF32(
                    &view,
                    logits[0..self.vocab],
                ) catch |err| {
                    std.debug.print("loaded: draft row: {s}\n", .{@errorName(err)});
                    self.invalidateSequence(slot);
                    return BindError.Driver;
                };
            } else {
                assert(!rankOwnsTail(self.planMode(), self.rank));
            }
        } else {
            assert(logits_out == null);
        }
        report.elapsed_ns = report.draft_ns + report.band_ns;
        return report;
    }

    /// The transient `generate.Sequence` view `model/snapshot.zig` needs: the
    /// loaded path's position lives in the slot, and the snapshot reads and
    /// writes it through this view, so there is one copy/restore path and not a
    /// second one for this deployment.
    fn snapshotView(self: *Model, slot: *const SequenceSlot) generate.Sequence {
        assert(slot.model == self);
        assert(self.exec_model.state.length == slot.position);

        return .{
            .model = &self.exec_model,
            .cached = slot.position,
            // The snapshot refuses a capture with nothing generated; the
            // loaded path's position is its whole bookkeeping, so a sequence
            // that has appended its prompt has produced something.
            .generated = @max(slot.position, 1),
            .pending = 0,
            .epoch = @max(slot.generation, 1),
        };
    }

    /// Allocates the open sequence's per-row verify points, once, **before**
    /// the prompt's forward opens the expert tier.
    ///
    /// The tier sizes its pool to the free VRAM beside the arena (`cuMemGetInfo`
    /// at open), so a region allocated after that finds the card full — the
    /// measured failure for the sequence-level restore point was
    /// `driver_out_of_memory` at capture and `driver allocation failed` on the
    /// driver's own stack. A speculative deployment takes the room up front,
    /// and the pool then asks for the slabs that are actually left:
    /// `mtp_rows_max` rows of `row_bytes` (36 MB a row on rank 0 at the
    /// production shape, 144 MB at k = 3), paid only when `INFERNO_MTP_K` is set.
    ///
    /// **Only the per-row points.** The round used to reserve a whole-sequence
    /// `snapshot.Snapshot` here as well (36 MB more) for a pre-round capture and
    /// a rewind on a rejection; MTP-3's reject-free rollback replaced both with
    /// `RowPoints` and `restoreRow`, so that reservation was freed with nothing
    /// reading it (MTP-4).
    fn reserveVerifyRowPoints(self: *Model, slot: *SequenceSlot) !void {
        assert(slot.model == self);
        assert(self.sequence_open);
        assert(self.row_points == null);

        var view = self.snapshotView(slot);
        const rows: u32 = self.exec_model.mtp_rows_max;
        assert(rows > 1 and rows <= snapshot.RowPoints.rows_max);
        const points = snapshot.RowPoints.init(
            std.heap.page_allocator,
            &view,
            rows,
        ) catch |err| return snapshotError(err);
        self.row_points = points;
        assert(self.row_points != null);
    }

    /// Restores the open sequence to the state **after row `row` of the last
    /// verify**, in place: the per-row points the verify wrote replace the
    /// Gated DeltaNet recurrence, the conv rings and the n-gram stream, and the
    /// logical position becomes `row_points.start + row + 1`. No forward runs —
    /// this is the reject-free rollback (`host/src/engine/mtp.rs`'s
    /// `run_round`), 0.2 ms of copies against the 20-39 ms a re-append costs.
    pub fn restoreRow(self: *Model, slot: *SequenceSlot, row: u32) !void {
        assert(slot.model == self);
        assert(self.sequence_open);

        const points = if (self.row_points) |*value|
            value
        else
            return BindError.SnapshotUnusable;
        if (row >= points.captured) return BindError.OutOfRange;
        try setCurrent(self.session);
        const position = points.start + row + 1;
        if (position > slot.position) return BindError.OutOfRange;
        const stream = &self.exec_model.ple.stream;
        // Every layer's conv ring and recurrence, then the PLE ring and the
        // n-gram stream: the state after the row the verify stopped at.
        var owned: [placement.layer_count]u32 = undefined;
        var index: usize = 0;
        for (self.ownedLayersForRestore(&owned)) |layer| {
            if (self.exec_model.state.layers[layer].gdn) |*cache| {
                const shadow = points.view(
                    row,
                    points.slots[index].conv,
                    points.slots[index].conv_bytes,
                );
                try stream.copy_d_to_d(&cache.conv, &shadow, cache.conv.bytes);
                const rec = points.view(
                    row,
                    points.slots[index].recurrent,
                    points.slots[index].recurrent_bytes,
                );
                try stream.copy_d_to_d(&cache.recurrent, &rec, cache.recurrent.bytes);
                index += 1;
            } else {
                assert(self.exec_model.state.layers[layer].attention != null);
            }
        }
        if (self.exec_model.ple_open) {
            const ring = points.pleConvOf(row) orelse
                return BindError.SnapshotUnusable;
            try stream.copy_d_to_d(
                &self.exec_model.ple_block.buffers.conv_state,
                &ring,
                self.exec_model.ple_block.buffers.conv_state.bytes,
            );
            self.exec_model.id_stream = points.streams[row];
        } else {
            assert(!self.exec_model.ple_open);
        }
        try stream.synchronize();
        self.exec_model.state.length = position;
        // The pooled-block count is never advanced in this tree and a reset
        // asserts it is zero, so a restore leaves it zero (`Snapshot` carries
        // it because its capture predates that fact).
        assert(self.exec_model.state.pooled_blocks == 0);
        slot.position = position;
        // The KV and indexer rows past `position` stay in the arena and are
        // unread until an append overwrites them (the snapshot's contract).
        assert(self.exec_model.state.length == slot.position);
        assert(self.exec_model.state.length == position);
    }

    /// The decoder layers this model's state owns, in walk order.
    fn ownedLayersForRestore(
        self: *Model,
        buf: *[placement.layer_count]u32,
    ) []u32 {
        assert(self.exec_model.state.layer_count > 0);
        const scope = self.exec_model.state.scope;
        scope.check(self.exec_model.config.num_hidden_layers);
        const list = scope.layers(buf);
        assert(list.len == self.exec_model.state.layer_count);
        return list;
    }

    /// The rollback gate's instrument: a 64-bit digest of the recurrent state
    /// and the logical position (`snapshot.digest`), copied to the host. Not a
    /// hot path.
    pub fn sequenceDigest(self: *Model, slot: *SequenceSlot) !u64 {
        assert(slot.model == self);
        assert(self.sequence_open);

        const view = self.snapshotView(slot);
        return snapshot.digest(std.heap.page_allocator, &view) catch |err|
            return snapshotError(err);
    }

    /// Frees the verify's per-row points: they belong to the open sequence.
    fn releaseVerifyRowPoints(self: *Model) void {
        assert(self.sequence_open or self.row_points != null);
        if (self.row_points) |*points| {
            points.deinit();
            self.row_points = null;
        } else {
            assert(self.row_points == null);
        }
    }

    /// Whether the no-sync route step is on (default ON since W19-A2WARM):
    /// `exec.routeSpeculativeEnabled` is the one reading of
    /// `INFERNO_ROUTE_SPECULATIVE` (absent = ON, `0`/`off`/`false` = OFF), so
    /// the snapshot reservation and the armed step cannot disagree.
    fn routeSpeculativeRequested() bool {
        return exec.routeSpeculativeEnabled();
    }

    /// Allocates the route-speculative step's pre-token restore point: one row
    /// of `snapshot.RowPoints` over the owned GDN layers, the PLE conv ring and
    /// the host n-gram stream, taken before the prompt's forward opens the
    /// expert tier (36 MB on rank 0 at the production shape).
    fn reserveRoutePoints(self: *Model, slot: *SequenceSlot) !void {
        assert(slot.model == self);
        assert(self.sequence_open);
        assert(self.route_points == null);
        assert(self.exec_model.route_points == null);

        var view = self.snapshotView(slot);
        const points = snapshot.RowPoints.init(
            std.heap.page_allocator,
            &view,
            1,
        ) catch |err| return snapshotError(err);
        self.route_points = points;
        self.exec_model.route_points = &self.route_points.?;
        assert(self.route_points != null);
    }

    /// Frees the route-speculative restore point: it belongs to the open
    /// sequence and borrows the live state buffers, so it goes wherever the
    /// verify's points go.
    fn releaseRoutePoints(self: *Model) void {
        if (self.route_points) |*points| {
            self.exec_model.route_points = null;
            points.deinit();
            self.route_points = null;
        } else {
            assert(self.route_points == null);
            assert(self.exec_model.route_points == null);
        }
    }

    /// Drops a sequence whose bookkeeping cannot be trusted: its cell stops
    /// resolving and the model's state is free for a fresh open (which voids
    /// it). The KV is not zeroed here; `openSequence` resets before reading.
    fn invalidateSequence(self: *Model, slot: *SequenceSlot) void {
        assert(slot.model == self);
        assert(self.sequence_open);

        sequence_pool_mutex.lock();
        defer sequence_pool_mutex.unlock();
        self.releaseVerifyRowPoints();
        self.releaseRoutePoints();
        self.sequence_open = false;
        slot.model = null;
        slot.cell = no_sequence_cell;
        slot.position = 0;
        slot.kv_rows_valid = 0;
    }

    // --- block checkpoints and parked KV (SRV-3, the prefix cache's device
    // half) -----------------------------------------------------------------

    /// The transient `generate.Sequence` view a **block checkpoint** needs: the
    /// loaded path's position, and the **model's own identity** as the epoch.
    ///
    /// This is the one difference from `snapshotView`, and it is the whole
    /// reason a checkpoint can be restored into a later sequence: the MTP
    /// restore point belongs to one sequence, so a reset invalidates it and its
    /// epoch is the slot's generation, while a checkpoint belongs to the model
    /// and outlives the sequence that captured it (`&self.exec_model` is stable
    /// for the model's life; `Model.deinit` frees the reserve and orphans every
    /// handle that could still name it).
    fn checkpointView(self: *Model, slot: *const SequenceSlot) generate.Sequence {
        assert(slot.model == self);
        assert(self.exec_model.state.length == slot.position);

        return .{
            .model = &self.exec_model,
            .cached = slot.position,
            .generated = @max(slot.position, 1),
            .pending = 0,
            .epoch = @intFromPtr(&self.exec_model),
        };
    }

    /// Reserves this deployment's block-checkpoint shadow sets: the count is
    /// the plan's own (`INFERNO_CHECKPOINTS` -> `RankPlacement.checkpoints`),
    /// and the allocation is taken **here**, at sequence open and before the
    /// prompt's forward, because that forward opens the expert tier and the
    /// tier sizes its pool to every free byte (W6-MTP1 §4.3).
    fn reserveCheckpoints(self: *Model, slot: *const SequenceSlot) !void {
        assert(slot.model == self);
        assert(self.sequence_open);

        const shards = self.plan.shards orelse return BindError.NotPlanned;
        const planned = shards.ranks[self.rank].placement.checkpoints;
        if (planned == 0) {
            assert(self.checkpoints.opened == 0);
            return;
        } else {
            assert(planned <= placement.checkpoints_max);
        }
        var view = self.checkpointView(slot);
        self.checkpoints.open(planned, &view) catch |err| {
            std.debug.print(
                "loaded: checkpoint reserve: {s}\n",
                .{@errorName(err)},
            );
            return BindError.OutOfMemory;
        };
        assert(self.checkpoints.opened == planned);
        assert(self.checkpoints.planned == planned);
    }

    /// Issues a checkpoint handle over one of this model's reserved shadow sets.
    pub fn createSequenceCheckpoint(
        self: *Model,
        slot: *const SequenceSlot,
    ) !*checkpoint.Checkpoint {
        assert(slot.model == self);
        assert(self.sequence_open);

        const view = self.checkpointView(slot);
        const point = checkpoint.create(&self.exec_model, &self.checkpoints, &view) catch |err| {
            return checkpointError(err);
        };
        return point;
    }

    /// Captures the open sequence's recurrent state into `handle`'s shadow set:
    /// the Gated DeltaNet recurrence, the PLE conv ring, the n-gram stream and
    /// the logical position. Not the KV rows - those are position-addressed and
    /// are `exportKvRows`'s.
    pub fn captureSequenceCheckpoint(
        self: *Model,
        slot: *const SequenceSlot,
        handle: *const checkpoint.Checkpoint,
    ) !checkpoint.Report {
        assert(slot.model == self);
        assert(self.sequence_open);
        assert(self.exec_model.state.length == slot.position);

        const view = self.checkpointView(slot);
        const report = checkpoint.capture(handle, &view) catch |err| {
            return checkpointError(err);
        };
        return report;
    }

    /// Restores `handle`'s shadow set into the open sequence and rewinds its
    /// position to the captured one.
    ///
    /// Refused past the rows this sequence has actually written or imported
    /// (`kv_rows_valid`): a checkpoint's state assumes the KV rows below its
    /// position exist, and a restore into a sequence that never imported them
    /// would answer from whatever the arena happened to hold.
    pub fn restoreSequenceCheckpoint(
        self: *Model,
        slot: *SequenceSlot,
        handle: *const checkpoint.Checkpoint,
    ) !checkpoint.Report {
        assert(slot.model == self);
        assert(self.sequence_open);
        assert(self.exec_model.state.length == slot.position);

        // The guard comes **before** the copy: a restore of a checkpoint past
        // the rows this sequence may read would already have rewound the
        // model's length, and refusing afterwards would leave the sequence
        // half moved. Ask where the checkpoint is, then move.
        const position = checkpoint.positionOf(handle) catch |err| {
            return checkpointError(err);
        };
        if (position > slot.kv_rows_valid) {
            return BindError.KvRowsNotValid;
        } else {
            assert(position <= slot.kv_rows_valid);
        }
        var view = self.checkpointView(slot);
        const report = checkpoint.restore(handle, &view) catch |err| {
            return checkpointError(err);
        };
        assert(report.position == position);
        slot.position = report.position;
        // Rows at or past the rewind point are unknown from here: they may be a
        // diverged run's. Only an append or a fresh import makes them readable.
        slot.kv_rows_valid = report.position;
        assert(self.exec_model.state.length == slot.position);
        assert(slot.kv_rows_valid == slot.position);
        return report;
    }

    /// Appends `ids` at the open sequence's position, in chunks of the plan's
    /// token bound, and writes the logits of the last row into `logits_out`.
    ///
    /// **The prefix cache's tail re-prefill.** A hit restores the deepest
    /// checkpoint at or below its boundary and re-prefills the tail from it;
    /// the cold path's prompt prefill and this are one loop (`prefillIds`), so
    /// a restored-then-appended suffix is the same code the cold run executed.
    pub fn appendSequence(
        self: *Model,
        slot: *SequenceSlot,
        ids: []const u32,
        logits_out: ?[]f32,
        report: *SequenceOpenReport,
    ) !void {
        assert(slot.model == self);
        assert(self.sequence_open);

        if (ids.len == 0) {
            return BindError.OutOfRange;
        } else {
            assert(ids.len > 0);
        }
        if (self.exec_model.state.length != slot.position) {
            self.invalidateSequence(slot);
            return BindError.SequenceState;
        } else {
            assert(self.exec_model.state.length == slot.position);
        }
        if (@as(u64, slot.position) + ids.len > self.exec_model.state.arena_length) {
            return BindError.OutOfRange;
        } else {
            assert(@as(u64, slot.position) + ids.len <=
                self.exec_model.state.arena_length);
        }
        const start = slot.position;
        const result = self.prefillIds(ids, logits_out) catch |err| {
            self.invalidateSequence(slot);
            return err;
        };
        slot.position = @intCast(@as(u64, start) + ids.len);
        slot.kv_rows_valid = @max(slot.kv_rows_valid, slot.position);
        assert(self.exec_model.state.length == slot.position);
        report.* = .{
            .elapsed_ns = result.elapsed_ns,
            .layer_finite = result.layer_finite,
            .tokens = @intCast(ids.len),
            .chunks = result.chunks,
            .position = slot.position,
            .next_token = result.next_token,
            .all_finite = @intFromBool(
                result.layer_finite == scopeMask(self.exec_model.state.scope),
            ),
            .next_value = result.next_value,
        };
    }

    /// What one block of KV + indexer rows costs on this rank, and the
    /// granularity the export/import pair accepts.
    ///
    /// **The one answer to "how big is a block".** Rust must not re-derive it:
    /// 7,104 B a token a rank on the shipped 14/12/10/12 split (3 indexed
    /// layers x 2,368), so a 2,048-token block is 13.9 MiB here and 55.5 MiB
    /// across four ranks. The mRoPE cos/sin tables are a function of position
    /// and are **not** stored (`placement.ropeBytesPerRank` is the arena's, not
    /// a cache's).
    pub fn kvBlock(self: *const Model, block_tokens: u32) !BlockBytes {
        assert(self.exec_model.config.vocab_size > 0);
        assert(block_tokens > 0);

        return kvBlockOf(&self.exec_model, block_tokens);
    }

    /// Copies rows `[first, first+count)` of every indexed layer's key, value,
    /// indexer keys and pooled indexer keys into `host`, bit for bit.
    ///
    /// **The host layout**, per indexed layer of this rank's scope in ascending
    /// layer order: `key` rows, `value` rows, `index_keys` rows, then the
    /// pooled rows those tokens complete (`count / rows_ratio` of them). No
    /// padding, no header, native little-endian bytes exactly as the device
    /// holds them - a round trip through `importKvRows` is bit-exact by
    /// construction, which is the gate.
    pub fn exportKvRows(
        self: *Model,
        slot: *const SequenceSlot,
        first: u32,
        count: u32,
        host: []u8,
    ) !void {
        assert(slot.model == self);
        assert(self.sequence_open);

        if (count == 0) {
            return BindError.OutOfRange;
        } else {
            assert(count > 0);
        }
        const needed = try kvRowsBytesOf(&self.exec_model, first, count);
        if (host.len != @as(usize, @intCast(needed))) {
            return BindError.OutOfRange;
        } else {
            assert(@as(u64, host.len) == needed);
        }
        // The rows must be this sequence's own prefix: a parked block past the
        // position would bank bytes no forward produced.
        if (@as(u64, first) + count > slot.position) {
            return BindError.OutOfRange;
        } else {
            assert(@as(u64, first) + count <= slot.position);
        }
        assert(slot.position <= slot.kv_rows_valid);
        try copyKvRowsOf(&self.exec_model, first, count, host, true, .kv_export);
    }

    /// The mirror of `exportKvRows`: writes `host`'s bytes into rows
    /// `[first, first+count)` of every indexed layer's caches on this rank.
    ///
    /// **The import must be contiguous with the rows already valid**: `first`
    /// may not be past `kv_rows_valid`, so an import can extend a prefix but
    /// never leave a hole the next forward would read. That guard is what makes
    /// "nothing reads an evicted block's rows without an import" a refusal
    /// rather than a stale-key answer.
    pub fn importKvRows(
        self: *Model,
        slot: *SequenceSlot,
        first: u32,
        count: u32,
        host: []const u8,
    ) !void {
        assert(slot.model == self);
        assert(self.sequence_open);

        if (count == 0) {
            return BindError.OutOfRange;
        } else {
            assert(count > 0);
        }
        if (self.exec_model.state.length != slot.position) {
            self.invalidateSequence(slot);
            return BindError.SequenceState;
        } else {
            assert(self.exec_model.state.length == slot.position);
        }
        const needed = try kvRowsBytesOf(&self.exec_model, first, count);
        if (host.len != @as(usize, @intCast(needed))) {
            return BindError.OutOfRange;
        } else {
            assert(@as(u64, host.len) == needed);
        }
        if (@as(u64, first) + count > self.exec_model.state.arena_length) {
            return BindError.OutOfRange;
        } else {
            assert(@as(u64, first) + count <=
                self.exec_model.state.arena_length);
        }
        if (first > slot.kv_rows_valid) {
            return BindError.KvRowsNotValid;
        } else {
            assert(first <= slot.kv_rows_valid);
        }
        try copyKvRowsOf(&self.exec_model, first, count, host, false, .kv_import);
        slot.kv_rows_valid = @max(
            slot.kv_rows_valid,
            @as(u32, @intCast(@as(u64, first) + count)),
        );
        assert(slot.kv_rows_valid <= self.exec_model.state.arena_length);
    }

    /// Appends one record to the file `INFERNO_MTP_DUMP` names:
    /// `u32 tokens, u32 last_id, u32 next_token, f32 residual[tokens * hyper]`.
    ///
    /// The residual is `state.hyper`, the multi-stream hidden this forward
    /// emitted before the final mixer — what an MTP draft consumes (`h_t`), not the
    /// mixed single stream `lm_head` reads (`state.mixed`) nor `state.stream_in`,
    /// which is the MoE block's single-stream input. A teacher-forced acceptance
    /// measurement feeds `(embed_tokens(a_t), h_t)` to the draft for exactly these
    /// rows and compares the draft's argmax with the head's `a_{t+1}`.
    ///
    /// Off unless the environment names a path, and called on the tail rank only:
    /// one D2H copy and one append per forward is a measurement instrument, not a
    /// step of the forward.
    fn dumpMtpProbe(self: *Model, ids: []const u32, next_token: u32) !void {
        assert(ids.len > 0);
        assert(self.exec_model.state.hyper.bytes > 0);

        const path = std.posix.getenv("INFERNO_MTP_DUMP") orelse return;
        if (path.len == 0) return;
        if (ids.len > std.math.maxInt(u32)) return BindError.OutOfRange;
        const hidden: u32 = self.exec_model.config.hidden_size;
        const hyper: u32 = self.exec_model.config.hc_count * hidden;
        const tokens: u32 = @intCast(ids.len);
        const values: usize = @as(usize, tokens) * hyper;
        if (values * @sizeOf(f32) > self.exec_model.state.hyper.bytes) {
            return BindError.OutOfRange;
        } else {
            assert(values * @sizeOf(f32) <= self.exec_model.state.hyper.bytes);
        }
        var file = std.fs.cwd().createFile(path, .{ .truncate = false }) catch |err| {
            std.debug.print("loaded: mtp dump {s}: {s}\n", .{ path, @errorName(err) });
            return BindError.Driver;
        };
        defer file.close();
        file.seekFromEnd(0) catch |err| {
            std.debug.print("loaded: mtp dump seek: {s}\n", .{@errorName(err)});
            return BindError.Driver;
        };
        var header: [3]u32 = .{ tokens, ids[ids.len - 1], next_token };
        try appendDumpBytes(&file, std.mem.sliceAsBytes(header[0..]));
        // The residual is one contiguous range, so it goes out in one copy; the
        // buffer is the checkpoint's own width (10,240 f32 a token) and this is
        // a measurement instrument, not a step of the forward.
        const values_host = std.heap.page_allocator.alloc(f32, values) catch
            return BindError.OutOfMemory;
        defer std.heap.page_allocator.free(values_host);
        const source: cuda_context.DeviceBuffer = .{
            .pointer = self.exec_model.state.hyper.pointer,
            .bytes = values * @sizeOf(f32),
        };
        self.exec_model.state.downloadF32(&source, values_host) catch |err| {
            std.debug.print("loaded: mtp dump copy: {s}\n", .{@errorName(err)});
            return BindError.Driver;
        };
        try appendDumpBytes(&file, std.mem.sliceAsBytes(values_host));
    }

    /// The tier's resolution proof for one (layer, expert): fetch the slab
    /// through the tier's address space, digest the bytes it resolved to, and
    /// digest the image `assembleSlab(layer, expert)` builds from the
    /// checkpoint for the same pair.
    ///
    /// **Why a digest and not a count.** A tier still indexed by one layer's
    /// slab ids fetches, stages and counts exactly the right number of slabs
    /// and serves the wrong layer's bytes: the failure is in the address
    /// arithmetic, so only the bytes can see it. Layer 40 is entirely cold at
    /// the shipped context (its plan slabs start at 5,120 of 3,371 hot), so it
    /// exercises the assembled path; layer 0's expert 3 is arena-hot and
    /// exercises the in-place read.
    pub fn tierSlabProbe(
        self: *Model,
        layer: u32,
        expert: u32,
        report: *TierSlabReport,
    ) !void {
        assert(layer < placement.layer_count);
        assert(expert < layer_expert_count);

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        if (!self.tier_ready) {
            try self.openTier();
        } else {
            assert(self.tier_ready);
        }
        const tier = &(self.tier orelse return BindError.MissingTensor);
        assert(layer < placement.layer_count);
        assert(expert < self.tier_owners);
        // The probe names one (layer, expert) **in the tier's own space**: a
        // local layer inside the range, and the expert of the layer this
        // deployment owns. The one bijection is what says so.
        const address = multi.SlabAddress.layerMajor(layer, expert, self.tier_owners);
        var fetch_ns: u64 = 0;
        var slot = tier.residentSlot(address);
        if (slot == null) {
            var moves: [1]multi.Move = undefined;
            const planned = try tier.planLayer(&.{address}, moves[0..]);
            if (planned != 1) {
                return BindError.WrongShape;
            } else {
                assert(planned == 1);
            }
            var timer = std.time.Timer.start() catch
                return BindError.Driver;
            // The synchronous form: this probe wants the bytes, not a
            // pipeline, so its fence is the load session's own stream and it
            // waits for every lane afterwards.
            try tier.prefetch(
                moves[0..planned],
                &self.session.stream,
                multi.no_layer,
            );
            try tier.waitReady();
            fetch_ns = timer.read();
            slot = tier.residentSlot(address);
        } else {
            assert(slot != null);
        }
        const resolved = slot orelse return BindError.MissingTensor;
        const slab_bytes = tier.geometry.slab_bytes;
        assert(slab_bytes > 0);
        const pinned = cuda_context.PinnedHostBuffer.allocate(
            std.mem.alignForward(u64, slab_bytes, placement.page_bytes),
        ) catch return BindError.Driver;
        defer pinned.free();
        const source = tier.slotBuffer(resolved);
        const target = cuda_context.DeviceBuffer{
            .pointer = source.pointer,
            .bytes = slab_bytes,
        };
        self.session.stream.copy_d_to_h(&pinned, &target, slab_bytes) catch
            return BindError.Driver;
        self.session.stream.synchronize() catch return BindError.Driver;
        const fetched = pinned.slice()[0..@intCast(slab_bytes)];
        const allocator = std.heap.page_allocator;
        const image = allocator.alloc(u8, @intCast(slab_bytes)) catch
            return BindError.OutOfMemory;
        defer allocator.free(image);
        const written = try self.assembleSlab(layer, expert, image);
        if (written != slab_record_max) {
            return BindError.WrongShape;
        } else {
            assert(written == slab_record_max);
        }
        report.* = .{
            .layer = layer,
            .expert = expert,
            .address = address.index(),
            .hot = @intFromBool(resolved < tier.hot_slot_count),
            .device_slot = resolved,
            .records = written,
            .slab_bytes = slab_bytes,
            .fetched_digest = digestBytes(fetched),
            .assembled_digest = digestBytes(image),
            .equal = @intFromBool(std.mem.eql(u8, fetched, image)),
            .fetch_ns = fetch_ns,
        };
        assert(report.layer == layer);
        assert(report.address == address.index());
    }

    /// FNV-1a over one slab image: the digest both sides of
    /// `tierSlabProbe` are compared by.
    fn digestBytes(bytes: []const u8) u64 {
        assert(bytes.len > 0);

        var hash: u64 = 0xcbf2_9ce4_8422_2325;
        for (bytes) |byte| {
            hash = (hash ^ byte) *% 0x0000_0100_0000_01b3;
        }
        return hash;
    }

    /// Widens layer `layer`'s whole weight set out of the checkpoint into the
    /// reference shape `ref/layer.forward` reads. One arena, one pass; a GDN
    /// layer's attention slot stays `undefined` exactly as `ref/layer.load`
    /// leaves it.
    fn widenLayerWeights(
        self: *Model,
        layer: u32,
    ) !WidenedLayer {
        assert(layer < 64);
        assert(self.plan.loaded.manifest.layers.len == 48);

        const manifest_layer = &self.plan.loaded.manifest.layers[layer];
        if (manifest_layer.kind != .linear_attention) {
            return BindError.WrongShape;
        } else {
            assert(manifest_layer.kind == .linear_attention);
        }
        const config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        const hidden: usize = config.hidden_size;
        const hyper: usize = config.hyper_size();
        const lowrank: usize = config.hc_lowrank;
        const streams: usize = config.hc_count;
        const shared: usize = config.shared_expert_intermediate_size;
        const linear = &manifest_layer.linear_attn;
        const gdn_values = @as(usize, config.conv_dim()) * hidden +
            @as(usize, config.value_dim()) * hidden +
            2 * @as(usize, config.linear_num_value_heads) * hidden +
            @as(usize, config.conv_dim()) * config.linear_conv_kernel_dim +
            hidden * @as(usize, config.value_dim()) +
            2 * @as(usize, config.linear_num_value_heads) +
            @as(usize, config.linear_value_head_dim);
        const hc_values = hyper + lowrank * hyper + hyper * lowrank +
            streams * hyper;
        const moe_values = @as(usize, config.num_experts) * hidden +
            2 * shared * hidden + hidden * shared + hidden;
        const count = gdn_values + 2 * hc_values + moe_values;
        const allocator = std.heap.page_allocator;
        const flat = allocator.alloc(f32, count) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(flat);
        var at: usize = 0;
        const gdn = ref_gdn.Weights{
            .in_proj_qkv = try self.widenInto(flat, &at, linear.in_proj_qkv),
            .in_proj_z = try self.widenInto(flat, &at, linear.in_proj_z),
            .in_proj_b = try self.widenInto(flat, &at, linear.in_proj_b),
            .in_proj_a = try self.widenInto(flat, &at, linear.in_proj_a),
            .conv = try self.widenInto(flat, &at, linear.conv1d),
            .norm = try self.widenInto(flat, &at, linear.norm),
            .out_proj = try self.widenInto(flat, &at, linear.out_proj),
            .a_log = try self.widenInto(flat, &at, linear.a_log),
            .dt_bias = try self.widenInto(flat, &at, linear.dt_bias),
        };
        const attn_hyper = try self.widenHyper(flat, &at, &manifest_layer.attn_hyper_connection);
        const mlp_hyper = try self.widenHyper(flat, &at, &manifest_layer.mlp_hyper_connection);
        const shared_expert = &manifest_layer.shared_expert;
        const moe = ref_moe.Weights{
            .router = try self.widenInto(flat, &at, manifest_layer.router_gate),
            .gate_proj = undefined,
            .up_proj = undefined,
            .down_proj = undefined,
            .shared_gate = try self.widenInto(flat, &at, shared_expert.gate_proj),
            .shared_up = try self.widenInto(flat, &at, shared_expert.up_proj),
            .shared_down = try self.widenInto(flat, &at, shared_expert.down_proj),
            .shared_gate_logit = try self.widenInto(
                flat,
                &at,
                manifest_layer.shared_expert_gate,
            ),
        };
        if (at != count) {
            return BindError.WrongShape;
        } else {
            assert(at == count);
        }
        var weights = ref_layer.Weights{
            .kind = .linear_attention,
            .gdn = gdn,
            .attention = undefined,
            .moe = moe,
            .ple = null,
            .attn_hyper = attn_hyper,
            .mlp_hyper = mlp_hyper,
        };
        for (&weights.moe.gate_proj) |*slot| slot.* = &.{};
        for (&weights.moe.up_proj) |*slot| slot.* = &.{};
        for (&weights.moe.down_proj) |*slot| slot.* = &.{};
        assert(weights.moe.router.len == @as(usize, config.num_experts) * hidden);
        return .{ .flat = flat, .weights = weights };
    }

    /// One hyper-connection block widened into the next values of `flat`.
    fn widenHyper(
        self: *Model,
        flat: []f32,
        at: *usize,
        block: *const manifest.HyperConnection,
    ) !ref_hc.Weights {
        assert(flat.len > 0);
        assert(at.* < flat.len);

        return .{
            .norm = try self.widenInto(flat, at, block.norm),
            .mix_down = try self.widenInto(flat, at, block.mix_down),
            .mix_up = try self.widenInto(flat, at, block.mix_up),
            .inject = try self.widenInto(flat, at, block.block_inject),
        };
    }

    /// The embedding residual a loaded layer starts from: every stream is the
    /// same BF16 row widened, which is what `loadEmbeddingLoaded` uploads.
    fn fillHyperBefore(
        self: *Model,
        ids: []const u32,
        out: []f32,
    ) void {
        assert(ids.len > 0);
        assert(out.len == ids.len * self.exec_model.config.hyper_size());

        const hidden: usize = self.hidden;
        const streams: usize = self.exec_model.config.hc_count;
        for (ids, 0..) |id, token| {
            const row = exec.embeddingRow(self.embed, id, self.hidden) orelse
                @panic("layer ids are inside the vocabulary");
            const values = out[token * streams * hidden ..][0 .. streams * hidden];
            for (0..streams) |stream| {
                exec.toF32(values[stream * hidden ..][0..hidden], row);
            }
        }
    }

    /// Dequantises the selected experts into `arena`, one slot each, with the
    /// per-tensor scale folded in — the form `ref/moe.zig` reads. Returns the
    /// number of slots written. The layout comes from `shard.slabRecords` (the
    /// same twelve records the tier fetches), never a second formula.
    fn dequantSelected(
        self: *Model,
        layer: u32,
        ids: []const u32,
        arena: *ExpertArena,
        weights: *ref_moe.Weights,
    ) !void {
        assert(ids.len > 0);
        assert(arena.count == 0);

        const config = self.exec_model.config;
        const hidden: usize = config.hidden_size;
        const intermediate: usize = config.moe_intermediate_size;
        const records_flat = std.heap.page_allocator.alloc(
            shard.SlabRecord,
            slab_record_max,
        ) catch return BindError.OutOfMemory;
        defer std.heap.page_allocator.free(records_flat);
        const image = std.heap.page_allocator.alloc(u8, 4 << 20) catch
            return BindError.OutOfMemory;
        defer std.heap.page_allocator.free(image);
        for (ids) |expert| {
            assert(expert < @as(u32, @intCast(config.num_experts)));
            if (weights.gate_proj[expert].len > 0) {
                continue;
            } else {
                assert(weights.gate_proj[expert].len == 0);
            }
            const count = try shard.slabRecords(
                &self.plan.loaded.manifest,
                layer,
                expert,
                records_flat,
            );
            if (count != slab_record_max) {
                return BindError.WrongShape;
            } else {
                assert(count == slab_record_max);
            }
            const written = try self.assembleSlabBytes(layer, expert, records_flat, image);
            if (written != count) {
                return BindError.WrongShape;
            } else {
                assert(written == count);
            }
            arena.count += 1;
            const slot = arena.count - 1;
            const gate_up = arena.gateUp(slot);
            const down = arena.down(slot);
            const gate_scale = readF32(image, records_flat[2].offset);
            const up_scale = readF32(image, records_flat[6].offset);
            const down_scale = readF32(image, records_flat[10].offset);
            if (gate_scale <= 0 or up_scale <= 0 or down_scale <= 0) {
                return BindError.WrongShape;
            } else {
                assert(gate_scale > 0);
            }
            dequantRows(
                image,
                records_flat[0].offset,
                records_flat[1].offset,
                gate_scale,
                @intCast(intermediate),
                @intCast(hidden),
                gate_up[0 .. intermediate * hidden],
            );
            dequantRows(
                image,
                records_flat[4].offset,
                records_flat[5].offset,
                up_scale,
                @intCast(intermediate),
                @intCast(hidden),
                gate_up[intermediate * hidden ..][0 .. intermediate * hidden],
            );
            dequantRows(
                image,
                records_flat[8].offset,
                records_flat[9].offset,
                down_scale,
                @intCast(hidden),
                @intCast(intermediate),
                down,
            );
            weights.gate_proj[expert] = gate_up[0 .. intermediate * hidden];
            weights.up_proj[expert] = gate_up[intermediate * hidden ..][0 .. intermediate * hidden];
            weights.down_proj[expert] = down;
        }
        assert(arena.count > 0);
    }

    /// Runs the **one forward's** decoder-layer walk over a loaded layer and
    /// measures every phase of that same run, then the layer total against
    /// `ref/layer.forward` fed the same widened checkpoint bytes.
    ///
    /// The per-phase oracles are the existing ones (`hcOracle`, `gdnOracleOn`,
    /// `routerOracle`, `measureShared`) fed the device's *own* input for that
    /// phase, so a difference localises. The total is one call to the layer
    /// authority. `ref/layer.forward` computes all 2,560 columns; the report
    /// covers the `out_proj` rows this rank holds. In replica mode that is the
    /// whole stream and `peer_rel_rms` is zero; under TP it is a quarter and
    /// the other columns are the peer gather the loaded path does not wire, so
    /// they stay a separate structural term never folded into the layer's
    /// number.
    /// Runs the forward's final mixer over `ids`'s embedding row and reports it
    /// against `ref/hc.zig` fed the same widened bytes and the device's own
    /// hyper input.
    ///
    /// The device side is `exec.Model.runMixerBlock`, which is `forwardMixer`
    /// behind the embedding gather — the same call `forward` makes at the end
    /// of a whole walk, not a second mix. The oracle reads the checkpoint's
    /// bf16 tensors out of the mapping once and keeps no f32 copy of the
    /// 1.27 GB a full model's hyper-connection blocks would cost.
    pub fn measureMixer(
        self: *Model,
        ids: []const u32,
        report: *MixerReport,
    ) !void {
        assert(ids.len > 0);
        assert(ids.len <= self.exec_model.state.tokens_max);

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        const manifest_ = &self.plan.loaded.manifest;
        var config = try config_bridge.toRefConfig(&manifest_.text.config);
        const tokens: u32 = @intCast(ids.len);
        config.max_position_embeddings = tokens;
        const hyper: usize = config.hyper_size();
        const hidden: usize = config.hidden_size;
        const allocator = std.heap.page_allocator;
        const ids_i64 = allocator.alloc(i64, ids.len) catch
            return BindError.OutOfMemory;
        defer allocator.free(ids_i64);
        for (ids, 0..) |id, index| ids_i64[index] = id;

        // A fresh sequence's hyper streams: the gather the mixer reads, twice
        // the same bytes so two runs of one id list are one computation.
        try self.exec_model.state.reset();
        var timer = try std.time.Timer.start();
        self.exec_model.runMixerBlock(ids_i64) catch |err| {
            std.debug.print("loaded: final mixer: {s}\n", .{@errorName(err)});
            return BindError.Kernel;
        };
        const elapsed = timer.read();
        const input = allocator.alloc(f32, tokens * hyper) catch
            return BindError.OutOfMemory;
        defer allocator.free(input);
        const output = allocator.alloc(f32, tokens * hidden) catch
            return BindError.OutOfMemory;
        defer allocator.free(output);
        try self.download(&self.exec_model.state.hyper, input);
        try self.download(&self.exec_model.state.mixed, output);

        const mixer = manifest_.final_mixer;
        const norm = allocator.alloc(f32, hyper) catch
            return BindError.OutOfMemory;
        defer allocator.free(norm);
        const lowrank: usize = config.hc_lowrank;
        const mix_down = allocator.alloc(f32, lowrank * hyper) catch
            return BindError.OutOfMemory;
        defer allocator.free(mix_down);
        const mix_up = allocator.alloc(f32, hyper * lowrank) catch
            return BindError.OutOfMemory;
        defer allocator.free(mix_up);
        try self.widenWhole(mixer.norm, norm);
        try self.widenWhole(mixer.mix_down, mix_down);
        try self.widenWhole(mixer.mix_up, mix_up);
        var scratch = ref_hc.Scratch.init(allocator, &config) catch
            return BindError.OutOfMemory;
        defer scratch.deinit(allocator);
        const expected = allocator.alloc(f32, tokens * hidden) catch
            return BindError.OutOfMemory;
        defer allocator.free(expected);
        const weights = ref_hc.Weights{
            .norm = norm,
            .mix_down = mix_down,
            .mix_up = mix_up,
            .inject = null,
        };
        ref_hc.forward(
            input,
            tokens,
            expected,
            null,
            &weights,
            &scratch,
            &config,
        );

        report.* = .{
            .tokens = tokens,
            .hyper = @intCast(hyper),
            .streams = @intCast(config.hc_count),
            .lowrank = @intCast(lowrank),
            .finite = @intFromBool(allFinite(input)) |
                (@as(u32, @intFromBool(allFinite(output))) << 1),
            .padding = 0,
            .mixed_rel_rms = relativeRms(output, expected),
            .elapsed_ns = elapsed,
        };
        assert(report.mixed_rel_rms >= 0);
    }

    /// Widens one whole bf16 tensor out of the checkpoint's mapping: the final
    /// mixer's three views are replicated, so the mapping's bytes for the ref
    /// are exactly the bytes the forward reads.
    fn widenWhole(
        self: *Model,
        ref: manifest.TensorRef,
        out: []f32,
    ) !void {
        assert(!ref.isEmpty());
        assert(out.len > 0);

        const bytes = self.plan.loaded.tensorBytes(ref);
        if (bytes.len != out.len * bf16_bytes) {
            return BindError.WrongShape;
        } else {
            assert(bytes.len == out.len * bf16_bytes);
        }
        exec.toF32(out, bytes);
    }

    pub fn measureLayerTotal(
        self: *Model,
        layer: u32,
        ids: []const u32,
        report: *LayerTotalReport,
    ) !void {
        assert(ids.len > 0);
        assert(layer < placement.layer_count);
        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        if (self.exec_model.plan.layer(layer).kind != .linear_attention) {
            return BindError.WrongShape;
        } else {
            assert(self.exec_model.plan.layer(layer).kind == .linear_attention);
        }
        // The tier is opened once and **reused** by every later forward: that
        // is the engine's decode shape (one tier, one forward per token), so a
        // measurement that reopened it between forwards would be measuring a
        // path no token ever takes. I-044 was exactly that bug, and the
        // per-token routed numbers in the report are what make it visible.
        if (!self.tier_ready) {
            try self.openTier();
        } else {
            assert(self.tier_ready);
        }
        const config = self.exec_model.config;
        const tokens: u32 = @intCast(ids.len);
        assert(tokens <= self.exec_model.state.tokens_max);
        assert(tokens <= routed_tokens_max);
        const hidden: usize = self.hidden;
        const hyper: usize = config.hyper_size();
        const streams: usize = config.hc_count;
        const rows: usize = try self.blockRows(layer);
        const first_row: u32 = try self.firstRow(layer);
        const allocator = std.heap.page_allocator;
        var arena = try LayerArena.init(
            allocator,
            tokens,
            hidden,
            hyper,
            streams,
            rows,
            config.num_experts,
        );
        defer arena.deinit(allocator);
        self.fillHyperBefore(ids, arena.hyper_before);
        const ids_i64 = allocator.alloc(i64, ids.len) catch
            return BindError.OutOfMemory;
        defer allocator.free(ids_i64);
        for (ids, 0..) |id, index| ids_i64[index] = id;

        try self.exec_model.resetBlockState(layer);
        var probe = exec.LayerProbe{
            .block_out = arena.block_device,
            .attn_injection = arena.attn_injection,
            .hyper_after_attn = arena.hyper_after_attn,
            .moe_input = arena.moe_input,
        };
        self.exec_model.probe = &probe;
        defer self.exec_model.probe = null;
        var timer = try std.time.Timer.start();
        self.exec_model.runLoadedLayer(layer, ids_i64) catch |err| {
            std.debug.print("loaded: layer walk: {s}\n", .{@errorName(err)});
            return BindError.Kernel;
        };
        try self.download(&self.exec_model.state.hyper, arena.hyper_final);
        try self.download(&self.exec_model.state.mixed, arena.mixed_device);
        try self.download(&self.exec_model.state.moe_logits, arena.logits_device);
        try self.download(&self.exec_model.state.moe_shared_gated, arena.shared_device);
        try self.download(&self.exec_model.state.stream_out, arena.moe_out_device);
        const elapsed = timer.read();
        report.* = .{
            .layer = layer,
            .tokens = tokens,
            .rows = @intCast(rows),
            .first_row = first_row,
            .hidden = @intCast(hidden),
            .finite = 0xf,
            .mixed_rel_rms = 0,
            .injection_rel_rms = 0,
            .block_rel_rms = 0,
            .injected_rel_rms = 0,
            .mlp_mixed_rel_rms = 0,
            .router_rel_rms = 0,
            .shared_rel_rms = 0,
            .routed_rel_rms = 0,
            .moe_rel_rms = 0,
            .layer_rel_rms = 0,
            .peer_rel_rms = 0,
            .routed_token_rel_rms = .{0} ** routed_tokens_max,
            .elapsed_ns = elapsed,
        };
        try self.measureLayerPhases(layer, ids, ids_i64, &arena, report);
        // One bit per intermediate the measurement covers, read from the same
        // buffers the numbers came from. A phase that produced a NaN cannot
        // pass by having a finite neighbour.
        const t: usize = tokens;
        report.finite = @intFromBool(allFinite(arena.mixed_device[0 .. t * hidden])) |
            (@as(u32, @intFromBool(allFinite(arena.attn_injection))) << 1) |
            (@as(u32, @intFromBool(allFinite(arena.block_device[0 .. t * hidden]))) << 2) |
            (@as(u32, @intFromBool(allFinite(arena.hyper_after_attn))) << 3) |
            (@as(u32, @intFromBool(allFinite(arena.moe_input[0 .. t * hidden]))) << 4) |
            (@as(u32, @intFromBool(allFinite(arena.logits_device))) << 5) |
            (@as(u32, @intFromBool(allFinite(arena.shared_device[0 .. t * hidden]))) << 6) |
            (@as(u32, @intFromBool(allFinite(arena.moe_out_device[0 .. t * hidden]))) << 7) |
            (@as(u32, @intFromBool(allFinite(arena.hyper_final))) << 8);
        report.elapsed_ns = elapsed;
        assert(report.layer == layer);
        assert(report.rows == rows);
    }

    /// Runs the real PLE block — the forward's own, via `runPleBlock` — and
    /// reports each phase against `ref/ple.zig` over the same widened bytes.
    ///
    /// The device's f32 embeddings are the reference's *input*, so the
    /// projections, the gate, the norms and the conv are each measured against
    /// the reference arithmetic and not against a second gather. The gather is
    /// measured against the dtype: E4M3 decode is a lookup, and the comparison
    /// is the checkpoint's own bytes through `weights/quant.zig`.
    ///
    /// Reported, never gated (plan.md §7e). What a caller may gate on is that
    /// every phase is finite, that the ids agree head for head (integers, so no
    /// tolerance), and that two runs from a reset block agree bit for bit.
    pub fn measurePle(
        self: *Model,
        layer: u32,
        ids: []const u32,
        report: *PleReport,
    ) !void {
        assert(ids.len > 0);
        assert(layer == self.plan.loaded.manifest.text.ple_layer_index);
        try setCurrent(self.session);
        if (!self.forward_ready or !self.exec_model.ple_open) {
            return BindError.MissingTensor;
        } else {
            assert(self.exec_model.ple_open);
        }
        const manifest_ = &self.plan.loaded.manifest;
        const payload = manifest_.layers[layer].ple orelse
            return BindError.MissingTensor;
        var config = try config_bridge.toRefConfig(&manifest_.text.config);
        const tokens: u32 = @intCast(ids.len);
        assert(tokens <= self.exec_model.state.tokens_max);
        // The reference's buffers are per-token rows; the model's own position
        // limit would ask for 262,144 of them.
        config.max_position_embeddings = tokens;
        const shapes = ple.shapesFromConfig(&config);
        const heads: usize = shapes.ngram_heads;
        const allocator = std.heap.page_allocator;
        std.debug.print("M2-arena\n", .{});
        var arena = try PleArena.init(allocator, tokens, shapes);
        defer arena.deinit(allocator);
        var oracle = try PleOracle.init(allocator, &config, self.plan, &payload);
        std.debug.print("M3-oracle\n", .{});
        defer oracle.deinit(allocator);
        const ids_i64 = allocator.alloc(i64, ids.len) catch
            return BindError.OutOfMemory;
        defer allocator.free(ids_i64);
        for (ids, 0..) |id, index| ids_i64[index] = id;

        // A fresh sequence's state: an empty id stream and a zeroed conv ring,
        // so two runs of the same ids are the same computation.
        try self.exec_model.resetPle();
        std.debug.print("M4-reset\n", .{});
        // The residual the block reads is the embedding gathered into every
        // stream, and it is read *after* the gather: `runPleBlock` gathers it
        // again (the same rows to the same bytes) before it runs the block.
        try self.exec_model.runLoadedEmbed(ids);
        try self.download(&self.exec_model.state.hyper, arena.hyper_before);
        self.exec_model.probe = null;
        // The phase snapshots, because the block's scratch is packed: a download
        // after the run would read whichever phase last owned those bytes.
        var capture = try PleCapture.init(&arena);
        defer capture.deinit();
        const view = capture.blockView();
        var timer = try std.time.Timer.start();
        self.exec_model.runPleBlockCaptured(ids_i64, &view) catch |err| {
            std.debug.print("loaded: PLE block: {s}\n", .{@errorName(err)});
            return BindError.Kernel;
        };
        const elapsed = timer.read();
        try self.download(&self.exec_model.state.hyper, arena.hyper_after);
        try self.downloadPlePhases(&capture, &arena);
        try self.measurePlePhases(layer, ids_i64, shapes, &arena, &oracle, report);
        report.layer = layer;
        report.tokens = tokens;
        report.heads = @intCast(heads);
        report.embed_dim = shapes.ple_embed_dim;
        report.hyper = shapes.hyperSize();
        report.conv_state_len = shapes.stateLen();
        report.elapsed_ns = elapsed;
        report.finite = pleFinite(&arena);
        assert(report.tokens == tokens);
    }

    /// Every buffer the forward's PLE block wrote, downloaded once.
    fn downloadPlePhases(
        self: *Model,
        capture: *const PleCapture,
        arena: *const PleArena,
    ) !void {
        assert(arena.flat.len > 0);
        assert(arena.embeddings.len > 0);

        try self.download(&capture.embeddings, arena.embeddings);
        try self.download(&capture.key, arena.key);
        try self.download(&capture.value, arena.value);
        try self.download(&capture.gates, arena.gate);
        try self.download(&capture.gated_value, arena.gated_value);
        try self.download(&capture.gated_value_normed, arena.gated_value_normed);
        try self.download(&capture.out, arena.conv_out);
        // The conv ring is the block's one buffer that is not packed, so it is
        // read where it lives.
        try self.download(&self.exec_model.ple_block.buffers.conv_state, arena.conv_state);
        assert(arena.conv_state.len > 0);
    }

    /// The per-phase comparisons of `measurePle`, over buffers the forward's
    /// own block wrote. `shapes` is the block's own geometry, read from the
    /// config: no width here is re-derived from a buffer length.
    fn measurePlePhases(
        self: *Model,
        layer: u32,
        ids: []const i64,
        shapes: ple.Shapes,
        arena: *const PleArena,
        oracle: *PleOracle,
        report: *PleReport,
    ) !void {
        assert(layer == self.plan.loaded.manifest.text.ple_layer_index);
        assert(ids.len > 0);

        const t: usize = ids.len;
        const hyper: usize = shapes.hyperSize();
        const streams: usize = shapes.hc_count;
        assert(arena.gated_value.len == t * hyper);
        assert(arena.gate.len == t * streams);
        // 1. The ids: integers, so the comparison is a count of disagreements
        // between the host's O(1) stream and the reference's derivation on the
        // same history.
        report.ids_mismatched = self.pleIdMismatches(ids, oracle);
        std.debug.print("M10-ids\n", .{});
        // 2. The gather: the checkpoint's own bytes decoded, per id.
        // The rows the block actually gathered: one id per (token, head), in
        // the order they were staged.
        report.gather_rel_rms = try self.gatherOracle(
            self.exec_model.ngram_ids[0 .. t * shapes.ngram_heads],
            arena.embeddings,
            self.exec_model.ple_block.weights.table_scale,
        );
        // 3. The projections and the gate, then 4. the conv.
        try self.pleProjectPhases(shapes, arena, oracle, report);
        std.debug.print("M11-proj\n", .{});
        try self.pleOracleNormConv(shapes, arena, oracle, report);
        std.debug.print("M12-conv\n", .{});
        // 4. The block output: the increment the block added to the residual.
        std.debug.print("M13-block\n", .{});
        report.block_rel_rms = pleBlockRms(shapes, arena, oracle);
    }

    /// The two projections and the gate, fed the device's own f32 embeddings:
    /// `ref_ple.forward_gates` writes its phases into `Scratch`, which is the
    /// oracle here, and the raw key is `ref/ops.matmul` over the same rows.
    fn pleProjectPhases(
        self: *Model,
        shapes: ple.Shapes,
        arena: *const PleArena,
        oracle: *PleOracle,
        report: *PleReport,
    ) !void {
        assert(shapes.ple_embed_dim > 0);
        assert(oracle.weights.key_proj.len > 0);

        const t: usize = arena.gated_value.len / shapes.hyperSize();
        assert(t > 0);
        const hyper: usize = shapes.hyperSize();
        const hidden: usize = shapes.hidden_size;
        const embed_dim: usize = shapes.ple_embed_dim;
        @memcpy(
            oracle.scratch.embeddings[0 .. t * embed_dim],
            arena.embeddings[0 .. t * embed_dim],
        );
        ref_ple.forward_gates(
            arena.hyper_before,
            @intCast(t),
            &oracle.weights,
            &oracle.scratch,
            &oracle.ref_config,
        );
        report.gated_value_rel_rms = relativeRms(
            arena.gated_value[0 .. t * hyper],
            oracle.scratch.gated_value[0 .. t * hyper],
        );
        report.value_rel_rms = relativeRms(
            arena.value[0 .. t * hidden],
            oracle.scratch.value[0 .. t * hidden],
        );
        const allocator = std.heap.page_allocator;
        const key_oracle = try allocator.alloc(f32, t * hyper);
        defer allocator.free(key_oracle);
        ops.matmul(
            arena.embeddings[0 .. t * embed_dim],
            oracle.weights.key_proj,
            key_oracle,
            .{
                .rows = @intCast(t),
                .in_features = @intCast(embed_dim),
                .out_features = @intCast(hyper),
            },
        );
        report.key_rel_rms = relativeRms(arena.key[0 .. t * hyper], key_oracle);
        assert(self.hidden == hidden);
    }

    /// How many of the fed n-gram ids the reference's derivation disagrees
    /// with. `ref_ple.forward_ids` writes the reference's own vector.
    fn pleIdMismatches(
        self: *Model,
        ids: []const i64,
        oracle: *PleOracle,
    ) u32 {
        assert(ids.len > 0);
        assert(oracle.weights.head_offsets.len > 0);

        ref_ple.forward_ids(
            ids,
            @intCast(ids.len),
            &oracle.weights,
            &oracle.state,
            &oracle.scratch,
            &oracle.ref_config,
        );
        const count: usize = ids.len * oracle.weights.head_offsets.len;
        var mismatched: u32 = 0;
        for (0..count) |index| {
            const fed = self.exec_model.ngram_ids[index];
            if (fed != oracle.scratch.ngram_ids[index]) {
                mismatched += 1;
            } else {
                assert(fed == oracle.scratch.ngram_ids[index]);
            }
        }
        assert(oracle.scratch.ngram_ids.len >= count);
        return mismatched;
    }

    /// `forward_conv`'s comparison: the signed-sqrt gate, the normed conv
    /// input, the conv output and the ring buffer the next step reads.
    fn pleOracleNormConv(
        self: *Model,
        shapes: ple.Shapes,
        arena: *const PleArena,
        oracle: *PleOracle,
        report: *PleReport,
    ) !void {
        assert(oracle.weights.conv.len > 0);
        assert(arena.conv_state.len == shapes.hyperSize() * shapes.stateLen());

        const t: usize = arena.hyper_before.len / shapes.hyperSize();
        assert(t > 0);
        const hyper: usize = shapes.hyperSize();
        ref_ple.forward_conv(
            @intCast(t),
            &oracle.weights,
            &oracle.state,
            &oracle.scratch,
            &oracle.ref_config,
        );
        report.norm_conv_rel_rms = relativeRms(
            arena.gated_value_normed[0 .. t * hyper],
            oracle.scratch.gated_value_normed[0 .. t * hyper],
        );
        report.gate_rel_rms = relativeRms(
            arena.gate[0 .. t * shapes.hc_count],
            oracle.scratch.gate[0 .. t * shapes.hc_count],
        );
        // `ple_conv_apply` writes `gated_value + silu(conv)` into its `out`
        // buffer (the residual itself is accumulated separately), and the
        // reference's `conv_out` is `silu(conv)` alone. Subtracting the gated
        // value is that contract, not an adjustment: the block total below adds
        // the two terms back and is the check on the sum.
        const allocator = std.heap.page_allocator;
        const convolved = try allocator.alloc(f32, t * hyper);
        defer allocator.free(convolved);
        // The device writes `[tokens, channels]`; the reference keeps
        // `conv_out` channel-major (`forward`'s last loop indexes
        // `conv_out[c * tokens + t]`), so the comparison transposes rather than
        // pretending one layout is the other.
        for (0..t) |token| {
            for (0..hyper) |channel| {
                const written = arena.conv_out[token * hyper + channel];
                const gated = arena.gated_value[token * hyper + channel];
                convolved[channel * t + token] = written - gated;
            }
        }
        report.conv_rel_rms = relativeRms(
            convolved,
            oracle.scratch.conv_out[0 .. t * hyper],
        );
        report.conv_state_rel_rms = relativeRms(
            arena.conv_state[0 .. hyper * shapes.stateLen()],
            oracle.state.conv[0 .. hyper * shapes.stateLen()],
        );
        assert(self.hidden > 0);
    }

    /// The gather's oracle: every id's row, read out of the checkpoint mapping
    /// and decoded with the same per-tensor scale the kernel applies.
    ///
    /// `ngram_ids` is `[tokens * ngram_heads]`, the ids the block was fed, so
    /// this compares the kernel's decode of those rows and nothing else.
    fn gatherOracle(
        self: *Model,
        ids: []const i64,
        embeddings: []const f32,
        scale: f32,
    ) !f64 {
        assert(ids.len > 0);
        assert(scale > 0.0);

        const payload = self.plan.loaded.manifest.layers[
            self.plan.loaded.manifest.text.ple_layer_index
        ].ple orelse return BindError.MissingTensor;
        const width: usize = self.exec_model.config.ngram_head_dim();
        const rows_per_shard: u64 = self.exec_model.table.rows_per_shard;
        const row_bytes = self.exec_model.table.rowBytes();
        if (embeddings.len != ids.len * width) return BindError.WrongShape;
        const allocator = std.heap.page_allocator;
        const expected = try allocator.alloc(f32, embeddings.len);
        defer allocator.free(expected);
        for (ids, 0..) |id, row| {
            const index: u64 = @intCast(id);
            const shard_index: u32 = @intCast(index / rows_per_shard);
            const offset: u64 = index % rows_per_shard;
            const bytes = self.plan.loaded.tensorBytes(
                payload.embedding_shards[shard_index],
            );
            const start: usize = @intCast(offset * row_bytes);
            assert(start + width <= bytes.len);
            for (bytes[start..][0..width], 0..) |code, column| {
                const value = quant.f8_e4m3_to_f32(@enumFromInt(code));
                expected[row * width + column] = value * scale;
            }
        }
        return relativeRms(embeddings, expected);
    }

    /// The per-phase and whole-layer comparisons of `measureLayerTotal`, over
    /// buffers the forward itself wrote.
    fn measureLayerPhases(
        self: *Model,
        layer: u32,
        ids: []const u32,
        ids_i64: []const i64,
        arena: *LayerArena,
        report: *LayerTotalReport,
    ) !void {
        assert(ids.len > 0);
        assert(layer < placement.layer_count);

        const tokens: u32 = @intCast(ids.len);
        const config = self.exec_model.config;
        const hidden: usize = self.hidden;
        const streams: usize = config.hc_count;
        const rows: usize = try self.blockRows(layer);
        const first_row: u32 = try self.firstRow(layer);
        const allocator = std.heap.page_allocator;
        // 1. The attention block's hyper mix and its injection weights.
        const hc_attn = try self.hcOracle(.attn, layer, tokens, arena.hyper_before);
        defer hc_attn.deinit();
        report.mixed_rel_rms = relativeRms(
            arena.mixed_device[0 .. @as(usize, tokens) * hidden],
            hc_attn.mixed,
        );
        report.injection_rel_rms = relativeRms(arena.attn_injection, hc_attn.injection);
        // 2. The block itself, over the *mixed* stream the forward fed it.
        try self.gdnOracleOn(
            layer,
            arena.mixed_device[0 .. @as(usize, tokens) * hidden],
            arena.block_oracle,
        );
        try compactBlockColumns(
            arena.block_device,
            arena.block_compact,
            tokens,
            hidden,
            first_row,
            rows,
        );
        report.block_rel_rms = relativeRms(arena.block_compact, arena.block_oracle);
        // 3. The injection's measured increment against the oracle's.
        try copyRankColumns(
            arena.hyper_after_attn,
            arena.increment_device,
            tokens,
            hidden,
            streams,
            first_row,
            rows,
        );
        subtractRankColumns(
            arena.increment_device,
            arena.hyper_before,
            tokens,
            hidden,
            streams,
            first_row,
            rows,
        );
        for (0..@as(usize, tokens) * rows * streams) |index| {
            const token = index / (rows * streams);
            const stream = index / rows % streams;
            const column = index % rows;
            arena.increment_oracle[index] =
                arena.block_oracle[token * rows + column] *
                hc_attn.injection[token * streams + stream];
        }
        report.injected_rel_rms = relativeRms(
            arena.increment_device,
            arena.increment_oracle,
        );
        // 4. The MLP block's hyper mix, over the residual the forward left.
        const hc_mlp = try self.hcOracle(.mlp, layer, tokens, arena.hyper_after_attn);
        defer hc_mlp.deinit();
        report.mlp_mixed_rel_rms = relativeRms(
            arena.moe_input[0 .. @as(usize, tokens) * hidden],
            hc_mlp.mixed,
        );
        // 5. Router logits.
        const router_oracle = try self.routerOracle(tokens, arena.moe_input);
        defer router_oracle.deinit();
        report.router_rel_rms = relativeRms(
            arena.logits_device[0 .. @as(usize, tokens) * config.num_experts],
            router_oracle.logits,
        );
        // 6. The MoE block and the layer total, over the widened reference.
        var widened = try self.widenLayerWeights(layer);
        defer widened.deinit();
        // The dequantised experts must outlive both the MoE oracle and the
        // layer oracle: `ref/layer.forward` reads the same per-expert arrays.
        const intermediate: usize = config.moe_intermediate_size;
        const expert_values =
            2 * intermediate * hidden + hidden * intermediate;
        const capacity = ids.len * config.num_experts_per_tok +
            2 * config.num_experts_per_tok;
        var experts = try ExpertArena.init(allocator, capacity, expert_values);
        defer experts.deinit(allocator);
        try self.measureMoEDetails(ids, arena, &widened, &experts, report);
        try self.measureLayerTotalRms(ids_i64, arena, &widened, report);
        assert(report.layer == layer);
    }

    /// The shared/routed/MoE comparisons over the device's own MoE input, and
    /// the dequantised expert set both the MoE oracle and the layer oracle read.
    fn measureMoEDetails(
        self: *Model,
        ids: []const u32,
        arena: *LayerArena,
        widened: *WidenedLayer,
        experts: *ExpertArena,
        report: *LayerTotalReport,
    ) !void {
        assert(ids.len > 0);

        const tokens: u32 = @intCast(ids.len);
        var config = self.exec_model.config;
        config.max_position_embeddings = tokens;
        const hidden: usize = self.hidden;
        const allocator = std.heap.page_allocator;
        var moe_scratch = try ref_moe.Scratch.init(allocator, &config);
        defer moe_scratch.deinit(allocator);
        // The reference route on the device's input: the same route the
        // combine's weights name, and the set the per-phase MoE oracle reads.
        const operand = self.routerOperand(report.layer, tokens);
        ref_moe.forward_route(
            arena.moe_input,
            tokens,
            &widened.weights.moe,
            &moe_scratch,
            &config,
            operand,
        );
        var selected = try self.selectedUnion(ids, arena, widened, operand);
        defer selected.deinit(allocator);
        try self.dequantSelected(
            report.layer,
            selected.ids,
            experts,
            &widened.weights.moe,
        );
        ref_moe.forward(
            arena.moe_input,
            tokens,
            arena.moe_oracle,
            &widened.weights.moe,
            &moe_scratch,
            &config,
            operand,
        );
        // The device's route and the reference's must agree on this input; a
        // disagreement would make the per-phase compare read a different
        // expert set, which is a finding, not a tolerance (stage L's rule).
        for (0..@as(usize, tokens) * config.num_experts_per_tok) |slot| {
            if (self.exec_model.moe_selected[slot] != moe_scratch.topk_indices[slot]) {
                return BindError.OffsetMismatch;
            } else {
                assert(self.exec_model.moe_selected[slot] ==
                    moe_scratch.topk_indices[slot]);
            }
        }
        // The device's routed sum, from the forward's own products and the
        // router weights the combine read. The combine is one multiply-add per
        // product; this is the same decomposition `injectionIncrement` does,
        // over device data, so the routed half can be named apart from the
        // shared half.
        //
        // Every address here is the **combine layout's**, not a stride spelled
        // at this call site: the layout owns the buffer's row count and the
        // index the combine kernel reads. I-066 is what a second spelling
        // costs - stage 32 right-sized `moe_expert_out` to `.slot` (ten rows of
        // router slots) and this reconstruction kept `[num_experts][token]
        // [hidden]`, so it read rows the forward never wrote and reported
        // `rel_rms ≈ 1` per token while ids, quality rows and every per-expert
        // phase stayed green.
        const layout = self.exec_model.state.combine_layout;
        const top_k: usize = config.num_experts_per_tok;
        const combine_rows: usize = layout.rows(
            config.num_experts,
            @intCast(top_k),
        );
        // The rows derived here and the rows the state carved are one
        // statement, so a layout this file has not followed stops here instead
        // of reading another slot's bytes.
        assert(self.exec_model.state.moe_expert_out.raw.bytes ==
            state_module.allocationBytes(
                @as(u64, combine_rows) *
                    @as(u64, self.exec_model.state.tokens_max) * hidden * 4,
            ));
        const product_host = allocator.alloc(
            f32,
            combine_rows * @as(usize, tokens) * hidden,
        ) catch return BindError.OutOfMemory;
        defer allocator.free(product_host);
        const weight_host = allocator.alloc(f32, @as(usize, tokens) * top_k) catch
            return BindError.OutOfMemory;
        defer allocator.free(weight_host);
        try self.download(&self.exec_model.state.moe_expert_out.raw, product_host);
        try self.download(&self.exec_model.state.moe_weights, weight_host);
        @memset(arena.routed_device, 0);
        for (0..tokens) |token| {
            for (0..top_k) |slot| {
                const at = token * top_k + slot;
                const expert = self.exec_model.moe_selected[at];
                const weight = weight_host[at];
                // The router's top-k is distinct, so a one-element batch makes
                // `productIndex` name this pair's own row: its slot in `.slot`,
                // its expert id in `.expert`.
                const single = [_]u32{expert};
                const base = layout.productIndex(
                    slot,
                    &single,
                    expert,
                    token,
                    tokens,
                    @intCast(hidden),
                );
                for (0..hidden) |column| {
                    arena.routed_device[token * hidden + column] +=
                        product_host[base + column] * weight;
                }
            }
        }
        for (0..@as(usize, tokens) * hidden) |index| {
            // The device's gated shared half: the combine's output less the
            // routed sum it added.
            arena.shared_device[index] =
                arena.moe_out_device[index] - arena.routed_device[index];
        }
        report.shared_rel_rms = relativeRms(
            arena.shared_device[0 .. @as(usize, tokens) * hidden],
            moe_scratch.shared_out[0 .. @as(usize, tokens) * hidden],
        );
        report.routed_rel_rms = relativeRms(
            arena.routed_device,
            moe_scratch.expert_out[0 .. @as(usize, tokens) * hidden],
        );
        // The same comparison, one token at a time. A tier that serves one
        // route in ten from the wrong slab moves one or two of these numbers
        // by five orders of magnitude and barely moves the block average.
        for (0..tokens) |token| {
            const at = token * hidden;
            report.routed_token_rel_rms[token] = relativeRms(
                arena.routed_device[at..][0..hidden],
                moe_scratch.expert_out[at..][0..hidden],
            );
        }
        report.moe_rel_rms = relativeRms(
            arena.moe_out_device[0 .. @as(usize, tokens) * hidden],
            arena.moe_oracle,
        );
        for (0..tokens) |token| {
            try self.localiseRoutedToken(
                token,
                tokens,
                hidden,
                top_k,
                product_host,
                weight_host,
                moe_scratch.expert_out[0 .. @as(usize, tokens) * hidden],
                report.routed_token_rel_rms[token],
            );
        }
        assert(experts.count > 0);
    }

    /// Names the product responsible for one token's routed disagreement: each
    /// of the token's experts is left out in turn, and the omission that
    /// collapses the error is the one the tier served from the wrong slab. It
    /// fires only on a failed gate, so a green run pays nothing for it.
    fn localiseRoutedToken(
        self: *const Model,
        token: usize,
        tokens: usize,
        hidden: usize,
        top_k: usize,
        products: []const f32,
        weights: []const f32,
        reference: []const f32,
        got: f64,
    ) !void {
        assert(token < tokens);
        assert(top_k > 0);

        if (got <= 1e-3) {
            return;
        } else {
            assert(got > 1e-3);
        }
        const allocator = std.heap.page_allocator;
        const omitted = allocator.alloc(f32, hidden) catch
            return BindError.OutOfMemory;
        defer allocator.free(omitted);
        var best_slot: usize = 0;
        var best: f64 = std.math.floatMax(f64);
        for (0..top_k) |skip| {
            @memset(omitted, 0);
            for (0..top_k) |slot| {
                if (slot == skip) {
                    continue;
                } else {
                    assert(slot != skip);
                }
                const at = token * top_k + slot;
                const expert = self.exec_model.moe_selected[at];
                const weight = weights[at];
                // The same address `measureMoEDetails` reconstructs and the
                // combine kernel reads: the layout's row, times the call's own
                // token count. A stride spelled here would be a third copy.
                const single = [_]u32{expert};
                const base = self.exec_model.state.combine_layout.productIndex(
                    slot,
                    &single,
                    expert,
                    token,
                    @intCast(tokens),
                    @intCast(hidden),
                );
                for (0..hidden) |column| {
                    omitted[column] += products[base + column] * weight;
                }
            }
            const value = relativeRms(
                omitted,
                reference[token * hidden ..][0..hidden],
            );
            if (value < best) {
                best = value;
                best_slot = skip;
            } else {
                assert(value >= best);
            }
        }
        std.debug.print(
            "routed: token {d} rel_rms {d:.3} -> omitting slot {d} " ++
                "(expert {d}) gives {d:.3}\n",
            .{
                token,
                got,
                best_slot,
                self.exec_model.moe_selected[token * top_k + best_slot],
                best,
            },
        );
        assert(best_slot < top_k);
    }

    /// Every expert the two references and the device route select, deduplicated:
    /// the device's top-k, the reference's route on the device's own MoE input,
    /// and the reference's route on the input its own layer will compute. The
    /// third is what makes `ref/layer.forward` safe to call: it can only read a
    /// slot this set filled.
    const SelectionUnion = struct {
        flat: []u32,
        ids: []u32,

        fn deinit(self: *SelectionUnion, allocator: std.mem.Allocator) void {
            assert(self.flat.len > 0);
            allocator.free(self.flat);
            self.flat = &.{};
            self.ids = &.{};
        }
    };

    fn selectedUnion(
        self: *Model,
        ids: []const u32,
        arena: *LayerArena,
        widened: *const WidenedLayer,
        operand: ref_moe.RouterOperand,
    ) !SelectionUnion {
        assert(ids.len > 0);
        assert(arena.moe_input.len > 0);

        const tokens: u32 = @intCast(ids.len);
        var config = self.exec_model.config;
        config.max_position_embeddings = tokens;
        const top_k: usize = config.num_experts_per_tok;
        const allocator = std.heap.page_allocator;
        const capacity = ids.len * top_k + 2 * top_k;
        const flat = allocator.alloc(u32, capacity) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(flat);
        var selected = SelectionUnion{ .flat = flat, .ids = &.{} };
        var count: usize = 0;
        // The device's route: what the tier actually served.
        for (self.exec_model.moe_selected[0 .. ids.len * top_k]) |expert| {
            count = addDistinct(flat, count, expert);
        }
        // The reference's route on the device's input, and on the input the
        // reference layer will compute for itself.
        var scratch = try ref_moe.Scratch.init(allocator, &config);
        defer scratch.deinit(allocator);
        // The three routes are read at the device's own router precision: the
        // device's route is already in `flat`, and both reference routes are
        // asked at `operand` so the set that fills the expert arena is the set
        // `ref/layer.forward` will read. `ref/layer.forward` is handed the same
        // operand for the same reason - a reference that routed differently
        // from the device would be a different model's layer, not a tolerance.
        ref_moe.forward_route(
            arena.moe_input,
            tokens,
            &widened.weights.moe,
            &scratch,
            &config,
            operand,
        );
        for (scratch.topk_indices[0 .. ids.len * top_k]) |expert| {
            count = addDistinct(flat, count, expert);
        }
        try self.oracleMoeInput(&widened.weights, arena, tokens);
        ref_moe.forward_route(
            arena.oracle_moe_input,
            tokens,
            &widened.weights.moe,
            &scratch,
            &config,
            operand,
        );
        for (scratch.topk_indices[0 .. ids.len * top_k]) |expert| {
            count = addDistinct(flat, count, expert);
        }
        assert(count > 0);
        selected.ids = flat[0..count];
        return selected;
    }

    /// The reference layer's MoE input, computed with the reference's own
    /// public functions in `ref/layer.zig`'s order. It exists only so the
    /// expert set can cover the route `ref/layer.forward` will take; the layer
    /// number itself comes from that one call.
    fn oracleMoeInput(
        self: *Model,
        weights: *const ref_layer.Weights,
        arena: *LayerArena,
        tokens: u32,
    ) !void {
        assert(tokens > 0);
        assert(arena.oracle_moe_input.len > 0);

        const allocator = std.heap.page_allocator;
        var config = self.exec_model.config;
        config.max_position_embeddings = tokens;
        const hidden: usize = self.hidden;
        const streams: usize = config.hc_count;
        const hyper: usize = config.hyper_size();
        var hc_scratch = try ref_hc.Scratch.init(allocator, &config);
        defer hc_scratch.deinit(allocator);
        ref_hc.forward(
            arena.hyper_before,
            tokens,
            arena.oracle_mixed,
            arena.oracle_injection,
            &weights.attn_hyper,
            &hc_scratch,
            &config,
        );
        var gdn_state = try ref_gdn.State.init(allocator, &config);
        defer gdn_state.deinit(allocator);
        var gdn_scratch = try ref_gdn.Scratch.init(allocator, &config);
        defer gdn_scratch.deinit(allocator);
        ref_gdn.forward(
            arena.oracle_mixed,
            tokens,
            arena.oracle_block,
            &weights.gdn,
            &gdn_state,
            &gdn_scratch,
            &config,
            false,
        );
        @memcpy(arena.oracle_hyper_after_attn, arena.hyper_before);
        for (0..tokens) |token| {
            for (0..streams) |stream| {
                const weight = arena.oracle_injection[token * streams + stream];
                for (0..hidden) |column| {
                    arena.oracle_hyper_after_attn[
                        token * streams * hidden + stream * hidden + column
                    ] += arena.oracle_block[token * hidden + column] * weight;
                }
            }
        }
        ref_hc.forward(
            arena.oracle_hyper_after_attn,
            tokens,
            arena.oracle_moe_input,
            null,
            &weights.mlp_hyper,
            &hc_scratch,
            &config,
        );
        assert(arena.oracle_hyper_after_attn.len == @as(usize, tokens) * hyper);
    }

    /// The layer total: `ref/layer.forward` from the same embedding residual,
    /// compared with the forward's final residual. The rank's columns are the
    /// layer's number; the other columns need the peer gather and are reported
    /// apart.
    fn measureLayerTotalRms(
        self: *Model,
        ids: []const i64,
        arena: *LayerArena,
        widened: *WidenedLayer,
        report: *LayerTotalReport,
    ) !void {
        assert(ids.len > 0);
        assert(arena.hyper_final.len > 0);

        const tokens: u32 = @intCast(ids.len);
        const allocator = std.heap.page_allocator;
        var config = self.exec_model.config;
        config.max_position_embeddings = tokens;
        const hidden: usize = self.hidden;
        const streams: usize = config.hc_count;
        const hyper: usize = config.hyper_size();
        const rows: usize = try self.blockRows(report.layer);
        const first_row: u32 = report.first_row;
        const positions = allocator.alloc(u32, tokens) catch
            return BindError.OutOfMemory;
        defer allocator.free(positions);
        @memset(positions, 0);
        var state = try ref_layer.State.init(allocator, &config, report.layer);
        defer state.deinit(allocator);
        var scratch = try ref_layer.Scratch.init(allocator, &config);
        defer scratch.deinit(allocator);
        @memcpy(arena.hyper_after_attn, arena.hyper_before);
        ref_layer.forward(
            arena.hyper_after_attn,
            tokens,
            positions,
            ids,
            &widened.weights,
            &state,
            &scratch,
            .{ .cos = &.{}, .sin = &.{} },
            self.routerOperand(report.layer, tokens),
            &config,
            false,
            null,
        );
        report.layer_rel_rms = columnRms(
            arena.hyper_final,
            arena.hyper_after_attn,
            tokens,
            hidden,
            streams,
            first_row,
            rows,
            true,
        );
        if (rows == hidden) {
            // Replica mode: this rank's block output is the whole hidden
            // stream, so there are no peer columns to report apart. The layer
            // number above already covers every column.
            assert(first_row == 0);
            report.peer_rel_rms = 0;
        } else {
            assert(rows < hidden);
            report.peer_rel_rms = columnRms(
                arena.hyper_final,
                arena.hyper_after_attn,
                tokens,
                hidden,
                streams,
                first_row,
                rows,
                false,
            );
        }
        assert(report.layer_rel_rms >= 0);
        assert(arena.hyper_after_attn.len == @as(usize, tokens) * hyper);
    }

    /// Appends `expert` to `flat[0..count]` unless it is already there.
    fn addDistinct(flat: []u32, count: usize, expert: u32) usize {
        assert(count <= flat.len);
        assert(expert < layer_expert_count);

        for (flat[0..count]) |existing| {
            if (existing == expert) {
                return count;
            } else {
                assert(existing != expert);
            }
        }
        flat[count] = expert;
        assert(count < flat.len);
        return count + 1;
    }

    /// The cold-slab assembly proof: one cold expert's image is built from the
    /// mapping, then dequantised twice — once through the assembled slab's
    /// layout offsets, once straight from the checkpoint's own tensors. A
    /// non-zero difference means the image is not the checkpoint's bytes in
    /// the slab's order.
    pub fn coldSlabProbe(
        self: *Model,
        layer: u32,
        expert: u32,
        report: *ColdSlabReport,
    ) !void {
        assert(layer < placement.layer_count);
        assert(expert < layer_expert_count);

        const shards = self.plan.shards orelse return BindError.NotPlanned;
        const stride = shards.slab_stride_bytes;
        const allocator = std.heap.page_allocator;
        const image = try allocator.alloc(u8, @intCast(stride));
        defer allocator.free(image);
        const count = try shard.slabRecords(
            &self.plan.loaded.manifest,
            layer,
            expert,
            self.tier_layout[0..],
        );
        if (count != slab_record_max) {
            return BindError.WrongShape;
        } else {
            assert(count == slab_record_max);
        }
        const written = try self.assembleSlab(layer, expert, image);
        assert(written == count);
        const slab_bytes = try shard.slabImageBytes(&self.plan.loaded.manifest);
        const config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        const hidden: usize = config.hidden_size;
        const inter: usize = config.moe_intermediate_size;
        const gate_values = 2 * inter * hidden;
        const down_values = hidden * inter;
        const from_image = try allocator.alloc(f32, gate_values + down_values);
        defer allocator.free(from_image);
        const direct = try allocator.alloc(f32, gate_values + down_values);
        defer allocator.free(direct);
        const manifest_layer = &self.plan.loaded.manifest.layers[layer];
        const source = &manifest_layer.experts[expert];
        // The image side: the slab's own layout offsets.
        dequantRows(
            image,
            self.tier_layout[0].offset,
            self.tier_layout[1].offset,
            readF32(image, self.tier_layout[2].offset),
            @intCast(inter),
            @intCast(hidden),
            from_image[0 .. inter * hidden],
        );
        dequantRows(
            image,
            self.tier_layout[4].offset,
            self.tier_layout[5].offset,
            readF32(image, self.tier_layout[6].offset),
            @intCast(inter),
            @intCast(hidden),
            from_image[inter * hidden ..][0 .. inter * hidden],
        );
        dequantRows(
            image,
            self.tier_layout[8].offset,
            self.tier_layout[9].offset,
            readF32(image, self.tier_layout[10].offset),
            @intCast(hidden),
            @intCast(inter),
            from_image[gate_values..][0..down_values],
        );
        // The direct side: each tensor's own bytes out of the mapping, with no
        // slab offset arithmetic in between.
        const gate_weight = self.plan.loaded.tensorBytes(source.gate_proj.weight);
        const gate_scales = self.plan.loaded.tensorBytes(source.gate_proj.weight_scale);
        const gate_scale2 = blk: {
            const bytes = self.plan.loaded.tensorBytes(source.gate_proj.weight_scale_2);
            break :blk readF32(bytes, 0);
        };
        dequantDirect(
            gate_weight,
            gate_scales,
            gate_scale2,
            @intCast(inter),
            @intCast(hidden),
            direct[0 .. inter * hidden],
        );
        const up = source.up_proj;
        const up_scale2 = blk: {
            const bytes = self.plan.loaded.tensorBytes(up.weight_scale_2);
            break :blk readF32(bytes, 0);
        };
        dequantDirect(
            self.plan.loaded.tensorBytes(up.weight),
            self.plan.loaded.tensorBytes(up.weight_scale),
            up_scale2,
            @intCast(inter),
            @intCast(hidden),
            direct[inter * hidden ..][0 .. inter * hidden],
        );
        const down = source.down_proj;
        const down_scale2 = blk: {
            const bytes = self.plan.loaded.tensorBytes(down.weight_scale_2);
            break :blk readF32(bytes, 0);
        };
        dequantDirect(
            self.plan.loaded.tensorBytes(down.weight),
            self.plan.loaded.tensorBytes(down.weight_scale),
            down_scale2,
            @intCast(hidden),
            @intCast(inter),
            direct[gate_values..][0..down_values],
        );
        var hash: u64 = 0xcbf2_9ce4_8422_2325;
        for (image[0..@intCast(slab_bytes)]) |byte| {
            hash = (hash ^ byte) *% 0x0000_0100_0000_01b3;
        }
        var covered: u64 = 0;
        for (self.tier_layout[0..count]) |record| covered += record.bytes;
        report.* = .{
            .layer = layer,
            .expert = expert,
            .records = count,
            .slab_bytes = slab_bytes,
            .image_digest = hash,
            .rel_rms = relativeRms(from_image, direct),
            .covered_bytes = covered,
        };
        assert(report.records == slab_record_max);
    }

    /// Dequantises a quantized matrix whose three parts are read straight from
    /// the checkpoint's tensors (no slab offsets).
    fn dequantDirect(
        weight: []const u8,
        scales: []const u8,
        weight_scale: f32,
        n: u32,
        k: u32,
        out: []f32,
    ) void {
        assert(n > 0);
        assert(k > 0);
        assert(out.len == @as(usize, n) * k);
        assert(weight.len == @as(usize, n) * k / 2);

        const blocks = k / quant.nvfp4_block_size;
        for (0..n) |index| {
            const packed_row = weight[index * (k / 2) ..][0 .. k / 2];
            const block = scales[index * blocks ..][0..blocks];
            quant.dequant_nvfp4_row(
                packed_row,
                @ptrCast(block),
                weight_scale,
                out[index * k ..][0..k],
            );
        }
    }

    /// One hyper-connection block's fp32 oracle: `ref/hc.forward` over the four
    /// tensors widened out of the checkpoint's own bytes, fed `hyper_input` (the
    /// device's own residual for that phase).
    fn hcOracle(
        self: *Model,
        which: exec.HcBlock,
        layer: u32,
        tokens: u32,
        hyper_input: []const f32,
    ) !HcOracle {
        assert(layer < 64);
        assert(tokens > 0);

        const manifest_layer = &self.plan.loaded.manifest.layers[layer];
        const hc = switch (which) {
            .attn => &manifest_layer.attn_hyper_connection,
            .mlp => &manifest_layer.mlp_hyper_connection,
        };
        var config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        config.max_position_embeddings = tokens;
        const allocator = std.heap.page_allocator;
        const hidden: usize = config.hidden_size;
        const hyper: usize = config.hyper_size();
        const lowrank: usize = config.hc_lowrank;
        const streams: usize = config.hc_count;
        const total = hyper + lowrank * hyper + hyper * lowrank + streams * hyper;
        const weights_flat = allocator.alloc(f32, total) catch
            return BindError.OutOfMemory;
        defer allocator.free(weights_flat);
        var at: usize = 0;
        const weights = ref_hc.Weights{
            .norm = try self.widenInto(weights_flat, &at, hc.norm),
            .mix_down = try self.widenInto(weights_flat, &at, hc.mix_down),
            .mix_up = try self.widenInto(weights_flat, &at, hc.mix_up),
            .inject = try self.widenInto(weights_flat, &at, hc.block_inject),
        };
        if (at != total) {
            return BindError.WrongShape;
        } else {
            assert(at == total);
        }
        const mixed = allocator.alloc(f32, @as(usize, tokens) * hidden) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(mixed);
        const injection = allocator.alloc(f32, @as(usize, tokens) * streams) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(injection);
        var ref_scratch = ref_hc.Scratch.init(allocator, &config) catch
            return BindError.OutOfMemory;
        defer ref_scratch.deinit(allocator);
        ref_hc.forward(
            hyper_input,
            tokens,
            mixed,
            injection,
            &weights,
            &ref_scratch,
            &config,
        );
        return .{ .mixed = mixed, .injection = injection };
    }

    /// The injection's fp32 oracle: the *device's own* block output times the
    /// oracle's injection weight, for every stream of this rank's columns.
    ///
    /// The block output is the operand the device's kernel read, so this number
    /// measures the injection — its multiply, its slice and its placement — and
    /// not the block's BF16 rounding, which `runGdnBlock` measures by itself
    /// (4.035e-3 on layer 0). It is the same rule every other phase here
    /// follows: the oracle is fed the device's own input for the phase.
    fn incrementOracle(
        self: *Model,
        scratch: *PhaseScratch,
        injection: []const f32,
    ) ![]const f32 {
        assert(injection.len > 0);

        const tokens: usize = scratch.stats.tokens;
        const rows: usize = scratch.stats.rows;
        const streams: usize = self.exec_model.config.hc_count;
        assert(injection.len == tokens * streams);
        assert(rows > 0);
        const out = scratch.increment_oracle;
        if (out.len != tokens * rows * streams) {
            return BindError.WrongShape;
        } else {
            assert(out.len == tokens * rows * streams);
        }
        for (0..tokens) |token| {
            for (0..streams) |stream| {
                const weight = injection[token * streams + stream];
                for (0..rows) |column| {
                    const index = token * rows * streams + stream * rows + column;
                    out[index] = scratch.block[token * rows + column] * weight;
                }
            }
        }
        return out;
    }

    /// The precision the device's router multiplies at on this layer and token
    /// count, which is the precision every router oracle here multiplies at
    /// too.
    ///
    /// The loaded forward's router is a bf16 tensor-core tile on a prefill
    /// (`exec.Model.routerRunsBf16`), so its activation is rounded once before
    /// the product. An oracle that kept the whole f32 row would pick a
    /// different top-k on the rows where that rounding moves the order, and
    /// every route comparison against the device - `RouteDisagreement`, the
    /// layer-total route check - would report the device's chosen precision as
    /// a bug. `.f32` is the FFMA path and leaves the oracles exactly as they
    /// were.
    fn routerOperand(
        self: *const Model,
        layer: u32,
        tokens: u32,
    ) ref_moe.RouterOperand {
        assert(tokens > 0);
        assert(layer < self.exec_model.plan.layer_count);

        const loaded = switch (self.exec_model.weights) {
            .loaded => |bound| bound,
            else => return .f32,
        };
        const bound = loaded.layer(layer) orelse return .f32;
        const router = bound.findKind(.router) orelse return .f32;
        return if (exec.Model.routerRunsBf16(
            router,
            tokens,
            self.exec_model.mtp_rows_max,
        )) .bf16 else .f32;
    }

    /// The router's fp32 oracle: `ref/moe.forward_route` over the router's own
    /// bf16 bytes widened, fed the same residual the kernel read.
    fn routerOracle(
        self: *Model,
        tokens: u32,
        input: []const f32,
    ) !RouterOracle {
        assert(tokens > 0);

        const manifest_layer = &self.plan.loaded.manifest.layers[0];
        var config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        config.max_position_embeddings = tokens;
        const allocator = std.heap.page_allocator;
        const hidden = config.hidden_size;
        const experts = config.num_experts;
        const router_bytes = self.widenIntoAlloc(
            manifest_layer.router_gate,
            experts * hidden,
        ) catch return BindError.OutOfMemory;
        defer allocator.free(router_bytes);
        var weights = ref_moe.Weights{
            .router = router_bytes,
            .gate_proj = undefined,
            .up_proj = undefined,
            .down_proj = undefined,
            .shared_gate = &.{},
            .shared_up = &.{},
            .shared_down = &.{},
            .shared_gate_logit = &.{},
        };
        for (&weights.gate_proj) |*slot| {
            slot.* = &.{};
        }
        for (&weights.up_proj) |*slot| {
            slot.* = &.{};
        }
        for (&weights.down_proj) |*slot| {
            slot.* = &.{};
        }
        var scratch = ref_moe.Scratch.init(allocator, &config) catch
            return BindError.OutOfMemory;
        defer scratch.deinit(allocator);
        ref_moe.forward_route(
            input,
            tokens,
            &weights,
            &scratch,
            &config,
            // Layer 0's router bytes are the ones widened above, so layer 0's
            // device router is the one this oracle has to match.
            self.routerOperand(0, tokens),
        );
        const logits = allocator.alloc(f32, @as(usize, tokens) * experts) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(logits);
        @memcpy(logits, scratch.router_logits[0 .. @as(usize, tokens) * experts]);
        return .{ .logits = logits };
    }

    /// The four shared-expert tensors widened into one f32 arena: the oracle
    /// reads the checkpoint's own bytes, rounded once to bf16 where they lie.
    fn sharedWeights(self: *Model) !SharedWeights {
        assert(self.hidden > 0);
        assert(self.plan.loaded.manifest.layers.len > 0);

        const manifest_layer = &self.plan.loaded.manifest.layers[0];
        const source = &manifest_layer.shared_expert;
        const hidden: usize = self.hidden;
        const shared: usize =
            self.plan.loaded.manifest.text.config.shared_expert_intermediate_size;
        const count = 2 * shared * hidden + hidden * shared + hidden;
        assert(count > 0);
        const flat = std.heap.page_allocator.alloc(f32, count) catch
            return BindError.OutOfMemory;
        errdefer std.heap.page_allocator.free(flat);
        var at: usize = 0;
        const gate = try self.widenInto(flat, &at, source.gate_proj);
        const up = try self.widenInto(flat, &at, source.up_proj);
        const down = try self.widenInto(flat, &at, source.down_proj);
        const logit = try self.widenInto(
            flat,
            &at,
            manifest_layer.shared_expert_gate,
        );
        if (at != count) {
            return BindError.WrongShape;
        } else {
            assert(at == count);
        }
        return .{
            .gate = gate,
            .up = up,
            .down = down,
            .logit = logit,
            .flat = flat,
        };
    }

    /// The shared expert's fp32 oracle, per token: `ref/moe.forward_shared`
    /// (the function `ref/model.zig`'s decoder layer calls) fed the device's
    /// own `stream_in` row. The reference's per-token scratch is not
    /// token-indexed, so the oracle is built one token at a time and every
    /// intermediate is copied out before the next one overwrites it.
    fn sharedOracle(
        self: *Model,
        tokens: u32,
        input: []const f32,
    ) !SharedOracle {
        assert(tokens > 0);

        const widened = try self.sharedWeights();
        defer widened.deinit();
        return self.sharedOracleValues(tokens, input, widened);
    }

    /// The per-token reference loop behind `sharedOracle`, over weights already
    /// widened into one arena.
    fn sharedOracleValues(
        self: *Model,
        tokens: u32,
        input: []const f32,
        widened: SharedWeights,
    ) !SharedOracle {
        assert(tokens > 0);
        assert(widened.flat.len > 0);

        var config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        config.max_position_embeddings = tokens;
        const allocator = std.heap.page_allocator;
        const hidden: usize = config.hidden_size;
        const shared: usize = config.shared_expert_intermediate_size;
        assert(input.len >= @as(usize, tokens) * hidden);
        const weights = sharedReference(widened);
        var scratch = ref_moe.Scratch.init(allocator, &config) catch
            return BindError.OutOfMemory;
        defer scratch.deinit(allocator);
        const gate_up_count = @as(usize, tokens) * 2 * shared;
        const act_count = @as(usize, tokens) * shared;
        const hidden_count = @as(usize, tokens) * hidden;
        const flat = allocator.alloc(
            f32,
            gate_up_count + act_count + 2 * hidden_count,
        ) catch return BindError.OutOfMemory;
        errdefer allocator.free(flat);
        const gate_up = flat[0..][0..gate_up_count];
        const act = flat[gate_up_count..][0..act_count];
        const down = flat[gate_up_count + act_count ..][0..hidden_count];
        const gated = flat[gate_up_count + act_count + hidden_count ..][0..hidden_count];
        for (0..tokens) |index| {
            const token: usize = @intCast(index);
            ref_moe.forward_shared(
                input[token * hidden ..][0..hidden],
                1,
                &weights,
                &scratch,
                &config,
            );
            @memcpy(
                gate_up[token * 2 * shared ..][0 .. 2 * shared],
                scratch.shared_gate_up[0 .. 2 * shared],
            );
            @memcpy(
                act[token * shared ..][0..shared],
                scratch.shared_hidden[0..shared],
            );
            @memcpy(
                down[token * hidden ..][0..hidden],
                scratch.down[0..hidden],
            );
            @memcpy(
                gated[token * hidden ..][0..hidden],
                scratch.shared_out[0..hidden],
            );
        }
        return .{
            .gate_up = gate_up,
            .act = act,
            .down = down,
            .gated = gated,
            .flat = flat,
        };
    }

    /// Downloads what `moeBlockLoaded` computed and measures it against the
    /// shared expert's fp32 oracle. Reported, never gated (plan.md 7e).
    fn measureShared(
        self: *Model,
        tokens: u32,
        input: []const f32,
    ) !SharedErrors {
        assert(tokens > 0);

        const state = &self.exec_model.state;
        const config = self.exec_model.config;
        const hidden: usize = config.hidden_size;
        const shared: usize = config.shared_expert_intermediate_size;
        const gate_up_count = @as(usize, tokens) * 2 * shared;
        const act_count = @as(usize, tokens) * shared;
        const hidden_count = @as(usize, tokens) * hidden;
        const allocator = std.heap.page_allocator;
        const flat = allocator.alloc(
            f32,
            gate_up_count + act_count + 2 * hidden_count,
        ) catch return BindError.OutOfMemory;
        errdefer allocator.free(flat);
        const gate_up = flat[0..][0..gate_up_count];
        const act = flat[gate_up_count..][0..act_count];
        const down = flat[gate_up_count + act_count ..][0..hidden_count];
        const gated = flat[gate_up_count + act_count + hidden_count ..][0..hidden_count];
        try self.download(&state.moe_shared_gate_up, gate_up);
        try self.download(&state.moe_shared_act, act);
        try self.download(&state.moe_shared_out, down);
        try self.download(&state.moe_shared_gated, gated);
        const oracle = try self.sharedOracle(tokens, input);
        defer oracle.deinit();
        var gate_rms = RmsAccum{};
        var up_rms = RmsAccum{};
        for (0..tokens) |index| {
            const token: usize = @intCast(index);
            const base = token * 2 * shared;
            gate_rms.add(
                gate_up[base..][0..shared],
                oracle.gate_up[base..][0..shared],
            );
            up_rms.add(
                gate_up[base + shared ..][0..shared],
                oracle.gate_up[base + shared ..][0..shared],
            );
        }
        var errors = SharedErrors{ .flat = flat };
        errors.gate = gate_rms.value();
        errors.up = up_rms.value();
        errors.act = relativeRms(act, oracle.act);
        errors.down = relativeRms(down, oracle.down);
        errors.gated = relativeRms(gated, oracle.gated);
        errors.finite = allFinite(gated);
        return errors;
    }

    /// Widens one whole tensor into a fresh f32 array, count-checked.
    fn widenIntoAlloc(
        self: *Model,
        ref: manifest.TensorRef,
        expected: usize,
    ) ![]f32 {
        assert(!ref.isEmpty());
        assert(expected > 0);

        const bytes = self.plan.loaded.tensorBytes(ref);
        if (bytes.len != expected * bf16_bytes) {
            return BindError.WrongShape;
        } else {
            assert(bytes.len == expected * bf16_bytes);
        }
        const values = std.heap.page_allocator.alloc(f32, expected) catch
            return BindError.OutOfMemory;
        exec.toF32(values, bytes);
        return values;
    }

    /// The measured injection increment: the residual after minus before, over
    /// this rank's columns, in `[token][stream][column]` order.
    fn injectionIncrement(
        after: []const f32,
        before: []const f32,
        out: []f32,
        tokens: u32,
        hidden: usize,
        streams: usize,
        first_row: u32,
        rows: usize,
    ) []const f32 {
        assert(after.len == before.len);
        assert(after.len >= @as(usize, tokens) * hidden * streams);
        assert(out.len >= @as(usize, tokens) * rows * streams);

        for (0..tokens) |token| {
            for (0..streams) |stream| {
                for (0..rows) |column| {
                    const source = token * hidden * streams + stream * hidden +
                        first_row + column;
                    const target = token * rows * streams + stream * rows + column;
                    out[target] = after[source] - before[source];
                }
            }
        }
        return out[0 .. @as(usize, tokens) * rows * streams];
    }

    /// Copies a device buffer into a host slice of the same byte length.
    /// One bf16 device buffer decoded into f32: the kernel's own bytes, widened
    /// by the one decoder `exec.toF32`, with a staging slice for the read.
    fn downloadWidened(
        self: *Model,
        buffer: *const cuda_context.DeviceBuffer,
        out: []f32,
    ) !void {
        assert(out.len > 0);
        assert(buffer.bytes >= @as(u64, out.len) * bf16_bytes);

        const allocator = std.heap.page_allocator;
        const staging = allocator.alloc(u16, out.len) catch
            return BindError.OutOfMemory;
        defer allocator.free(staging);
        try self.exec_model.state.downloadRaw(
            buffer,
            std.mem.sliceAsBytes(staging),
        );
        exec.toF32(out, std.mem.sliceAsBytes(staging));
        assert(out.len == staging.len);
    }

    fn download(
        self: *Model,
        buffer: *const cuda_context.DeviceBuffer,
        out: anytype,
    ) !void {
        assert(buffer.bytes > 0);
        assert(out.len * @sizeOf(f32) <= buffer.bytes);

        const bytes = std.mem.sliceAsBytes(out[0..]);
        try self.exec_model.state.downloadRaw(buffer, bytes);
    }

    /// Runs the real indexed-attention block — the forward's own, via
    /// `runLoadedAttention` — and reports each phase against `ref/attention.zig`
    /// over the same widened bytes.
    ///
    /// The chain is the oracle's own phases in `forward`'s order
    /// (`forward_indexer`, `forward_projections`, `forward_attend`,
    /// `forward_output`), each fed the device's input *for that phase*: the
    /// indexer reads the bf16 residual the kernel is handed, the projections
    /// the f32 one. The selection comparison is integer equality of the per-row
    /// KV token lists, so one swapped block is visible where a tolerance would
    /// hide it.
    ///
    /// Reported, never gated (plan.md 7e). What a caller gates on is that every
    /// phase is finite, that the selection count is exact, and that a second run
    /// from a reset cache returns the same digest.
    pub fn measureAttention(
        self: *Model,
        layer: u32,
        ids: []const u32,
        report: *AttentionReport,
    ) !void {
        assert(ids.len > 0);
        assert(layer < 64);

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        var config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        const tokens: u32 = @intCast(ids.len);
        // The reference sizes every per-forward buffer from
        // `max_position_embeddings`, and this measurement compares those
        // buffers against `AttentionHost`'s, which are exactly `tokens` wide.
        // Measuring `tokens` says so: the same assignment
        // `measureLayerTotalRms` makes for the layer total.
        config.max_position_embeddings = tokens;
        const allocator = std.heap.page_allocator;
        var host = try AttentionHost.init(allocator, tokens, &config);
        defer host.deinit(allocator);
        var timer = try std.time.Timer.start();
        self.exec_model.runLoadedAttention(layer, ids) catch |err| {
            std.debug.print("loaded: attention: {s}\n", .{@errorName(err)});
            return BindError.Kernel;
        };
        try host.download(self, layer);
        const elapsed = timer.read();
        var widened = try self.widenAttentionWeights(layer);
        defer allocator.free(widened.flat);
        var state = try ref_attention.State.init(allocator, &config, tokens);
        defer state.deinit(allocator);
        // `Scratch.init`'s third argument is the KV length, and `Scratch.row`
        // doubles as the norm row: `forward_indexer` slices `index_dim` values
        // out of it and `forward_projections` slices `head_dim`. A five-token
        // measurement with a five-row cache would slice 128 values from a
        // five-value row, so the length handed over covers the widest row too.
        // A longer cache length only over-allocates: every use indexes by the
        // actual `state.length`, never by the capacity.
        const row_width = @max(config.head_dim, config.indexer_head_dim);
        const scratch_rows = @max(tokens, row_width);
        var scratch = try ref_attention.Scratch.init(
            allocator,
            &config,
            scratch_rows,
        );
        defer scratch.deinit(allocator);
        fillRope(
            &config,
            host.oracle.positions,
            host.oracle.cos,
            host.oracle.sin,
        );
        const table = ref_attention.Rope{
            .cos = host.oracle.cos,
            .sin = host.oracle.sin,
        };
        assert(table.cos.len > 0);
        const positions = host.oracle.positions;
        ref_attention.forward_indexer(
            host.index_hidden,
            tokens,
            positions,
            &widened.weights,
            &state,
            &scratch,
            table,
            &config,
        );
        const selection = selectionAgreement(&host, &scratch, &config);
        ref_attention.forward_projections(
            host.stream_in,
            tokens,
            positions,
            &widened.weights,
            &state,
            &scratch,
            table,
            &config,
        );
        const query_error = relativeRms(host.query, scratch.query);
        const kv_values: usize = @as(usize, config.num_key_value_heads) *
            config.head_dim * tokens;
        const key_error = relativeRms(host.key, state.key[0..kv_values]);
        const value_error = relativeRms(host.value, state.value[0..kv_values]);
        ref_attention.forward_attend(tokens, positions, &state, &scratch, &config);
        const attend_error = relativeRms(host.attend, scratch.attn_out);
        ref_attention.forward_output(tokens, &widened.weights, &scratch, &config);
        report.* = .{
            .layer = layer,
            .tokens = tokens,
            .heads = config.num_attention_heads,
            .kv_heads = config.num_key_value_heads,
            .head_dim = config.head_dim,
            .index_dim = config.indexer_head_dim,
            .selected_slots = config.indexer_selected_slots(),
            .rows_selected_match = selection.matched,
            .rows_selected_mismatch = selection.mismatched,
            .finite = 0,
            .padding = 0,
            .padding2 = 0,
            .index_qk_rel_rms = relativeRms(
                host.index_projected,
                scratch.index_qk,
            ),
            .index_query_rel_rms = relativeRms(
                host.index_query,
                scratch.index_query,
            ),
            .query_rel_rms = query_error,
            .key_rel_rms = key_error,
            .value_rel_rms = value_error,
            .attend_rel_rms = attend_error,
            .block_rel_rms = relativeRms(host.block, scratch.output),
            .elapsed_ns = elapsed,
        };
        // "Every phase finite" is the caller's gate, not an assert: a panic
        // here would cross the C ABI as a crash instead of a number.
        report.finite = @intFromBool(allFinite(host.index_projected)) |
            (@as(u32, @intFromBool(allFinite(host.index_query))) << 1) |
            (@as(u32, @intFromBool(allFinite(host.query))) << 2) |
            (@as(u32, @intFromBool(allFinite(host.key))) << 3) |
            (@as(u32, @intFromBool(allFinite(host.value))) << 4) |
            (@as(u32, @intFromBool(allFinite(host.attend))) << 5) |
            (@as(u32, @intFromBool(allFinite(host.block))) << 6);
    }

    /// The staged attention layer's nine tensors widened into one arena in the
    /// shape `ref/attention.zig` reads: the reference's weights, out of the same
    /// checkpoint bytes the kernels read.
    fn widenAttentionWeights(self: *Model, layer: u32) !WidenedAttention {
        assert(layer < 64);
        assert(self.plan.loaded.manifest.layers.len == 48);

        const manifest_layer = &self.plan.loaded.manifest.layers[layer];
        if (manifest_layer.kind != .full_attention) {
            return BindError.WrongShape;
        } else {
            assert(manifest_layer.kind == .full_attention);
        }
        const attn = &manifest_layer.self_attn;
        const refs = [_]manifest.TensorRef{
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            attn.q_norm,
            attn.k_norm,
            attn.indexer_qk_proj,
            attn.indexer_q_norm,
            attn.indexer_k_norm,
        };
        var count: usize = 0;
        for (refs) |ref| {
            if (ref.isEmpty()) {
                return BindError.MissingTensor;
            } else {
                assert(!ref.isEmpty());
            }
            const bytes = self.plan.loaded.tensorBytes(ref);
            if (bytes.len % bf16_bytes != 0) {
                return BindError.WrongShape;
            } else {
                assert(bytes.len % bf16_bytes == 0);
            }
            count += bytes.len / bf16_bytes;
        }
        const allocator = std.heap.page_allocator;
        const flat = allocator.alloc(f32, count) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(flat);
        var at: usize = 0;
        const weights = ref_attention.Weights{
            .q_proj = try self.widenInto(flat, &at, attn.q_proj),
            .k_proj = try self.widenInto(flat, &at, attn.k_proj),
            .v_proj = try self.widenInto(flat, &at, attn.v_proj),
            .o_proj = try self.widenInto(flat, &at, attn.o_proj),
            .q_norm = try self.widenInto(flat, &at, attn.q_norm),
            .k_norm = try self.widenInto(flat, &at, attn.k_norm),
            .index_qk_proj = try self.widenInto(flat, &at, attn.indexer_qk_proj),
            .q_layernorm = try self.widenInto(flat, &at, attn.indexer_q_norm),
            .k_layernorm = try self.widenInto(flat, &at, attn.indexer_k_norm),
        };
        if (at != count) {
            return BindError.WrongShape;
        } else {
            assert(at == count);
        }
        assert(weights.q_proj.len > 0);
        return .{ .flat = flat, .weights = weights };
    }

    /// Runs the staged indexed-attention block — layer 3 today — over `ids`,
    /// writing this rank's `stream_out` rows and a digest of the two buffers a
    /// second run from a reset cache must reproduce: the block's output and
    /// every row's KV selection.
    ///
    /// The block is the forward's own (`exec.Model.runLoadedAttention`): the
    /// checkpoint's interleaved `q_proj` split per head, the per-head norms on
    /// the widened parameters, mRoPE, the KV append from the carve, the
    /// indexer with its block scoring, the gathered softmax and this rank's
    /// `o_proj` rows. This method downloads and folds; it computes no product
    /// (target state invariant 1), and its digest is a determinism claim, not a
    /// correctness one.
    pub fn runAttentionBlock(
        self: *Model,
        layer: u32,
        ids: []const u32,
        digest: *u64,
    ) !void {
        assert(ids.len > 0);
        assert(layer < 64);

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        const hidden: usize = self.hidden;
        const allocator = std.heap.page_allocator;
        const out = allocator.alloc(f32, ids.len * hidden) catch
            return BindError.OutOfMemory;
        defer allocator.free(out);
        self.exec_model.runLoadedAttention(layer, ids) catch |err| {
            std.debug.print("loaded: attention block: {s}\n", .{@errorName(err)});
            return BindError.Kernel;
        };
        try self.download(&self.exec_model.state.stream_out, out);
        if (!allFinite(out)) {
            return BindError.Kernel;
        } else {
            assert(allFinite(out));
        }
        const slots: usize = self.exec_model.indexerSlots();
        const selected = allocator.alloc(i32, ids.len * slots) catch
            return BindError.OutOfMemory;
        defer allocator.free(selected);
        try self.download(&self.exec_model.state.index_selected, selected);
        if (selected[0] < 0) {
            return BindError.WrongShape;
        } else {
            assert(selected[0] >= 0);
        }
        var fold: u64 = fnv_basis;
        fold = fnvFold(std.mem.sliceAsBytes(out), fold);
        fold = fnvFold(std.mem.sliceAsBytes(selected), fold);
        digest.* = fold;
        if (digest.* == 0) {
            return BindError.Kernel;
        } else {
            assert(digest.* != 0);
        }
    }

    /// Zeroes the staged indexed-attention block's caches so the next
    /// `runAttentionBlock` starts where the first one did.
    pub fn resetAttentionBlock(self: *Model, layer: u32) !void {
        assert(layer < 64);

        try setCurrent(self.session);
        self.exec_model.resetAttentionState(layer) catch |err| {
            std.debug.print(
                "loaded: reset attention: {s}\n",
                .{@errorName(err)},
            );
            return BindError.Kernel;
        };
    }

    /// Zeroes the staged GDN block's caches so the next `runGdnBlock` starts
    /// where the first one did. The determinism check: two runs of the same ids
    /// from the same start must agree bit for bit.
    pub fn resetGdnBlock(self: *Model, layer: u32) !void {
        assert(layer < 64);

        try setCurrent(self.session);
        if (!self.forward_ready) {
            return BindError.MissingTensor;
        } else {
            assert(self.forward_ready);
        }
        self.exec_model.resetBlockState(layer) catch |err| {
            std.debug.print("loaded: reset block: {s}\n", .{@errorName(err)});
            return BindError.Kernel;
        };
    }

    /// The block's fp32 oracle: `ref/gdn.forward` over the nine tensors widened
    /// out of the checkpoint's own mapping bytes, fed the embedding rows widened
    /// out of the same table. `measured` is the forward's compact output; the
    /// oracle is compared on this rank's `out_proj` rows only.
    /// The GDN block's fp32 oracle as a value: `ref/gdn.forward` over the nine
    /// tensors widened out of the checkpoint's own mapping bytes, fed the
    /// embedding rows widened out of the same table. `out` is
    /// `[ids.len][rows]` f32 row-major, this rank's `out_proj` rows.
    fn gdnOracleValues(
        self: *Model,
        layer: u32,
        ids: []const u32,
        out: []f32,
    ) !void {
        assert(layer < 64);
        assert(ids.len > 0);

        var config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        config.max_position_embeddings = @intCast(ids.len);
        const hidden: usize = config.hidden_size;
        const input = std.heap.page_allocator.alloc(f32, ids.len * hidden) catch
            return BindError.OutOfMemory;
        defer std.heap.page_allocator.free(input);
        for (ids, 0..) |id, token| {
            const row = exec.embeddingRow(self.embed, id, config.hidden_size) orelse
                return BindError.OutOfRange;
            exec.toF32(input[token * hidden ..][0..hidden], row);
        }
        try self.gdnOracleOn(layer, input, out);
    }

    /// The same oracle over an explicit block input: the residual's mixed
    /// stream, which is what a block inside a layer reads. `ref/gdn.forward`
    /// computes all 2,560 output columns and this keeps this rank's slice.
    fn gdnOracleOn(
        self: *Model,
        layer: u32,
        input: []const f32,
        out: []f32,
    ) !void {
        assert(layer < 64);
        assert(out.len > 0);

        const rows = try self.blockRows(layer);
        if (out.len % rows != 0) {
            return BindError.OutOfRange;
        } else {
            assert(out.len % rows == 0);
        }
        const tokens: u32 = @intCast(out.len / rows);
        const hidden_expected: usize = @as(usize, tokens) *
            self.exec_model.config.hidden_size;
        if (input.len != hidden_expected) {
            return BindError.WrongShape;
        } else {
            assert(input.len == hidden_expected);
        }

        const manifest_layer = &self.plan.loaded.manifest.layers[layer];
        if (manifest_layer.kind != .linear_attention) {
            return BindError.WrongShape;
        } else {
            assert(manifest_layer.kind == .linear_attention);
        }
        const attention = &manifest_layer.linear_attn;
        var config = try config_bridge.toRefConfig(
            &self.plan.loaded.manifest.text.config,
        );
        // The reference sizes its scratch by `max_position_embeddings` — 262,144
        // rows of conv/z buffers at this model's geometry. The prompt is what
        // this run covers, so that is the sequence bound the oracle is built
        // for; nothing else in it reads the field.
        config.max_position_embeddings = tokens;
        const allocator = std.heap.page_allocator;
        const hidden: usize = config.hidden_size;
        const conv_dim: usize = config.conv_dim();
        const value_dim: usize = config.value_dim();
        const heads: usize = config.linear_num_value_heads;
        const kernel: usize = config.linear_conv_kernel_dim;
        const value_head: usize = config.linear_value_head_dim;
        const total: usize = conv_dim * hidden + value_dim * hidden +
            2 * heads * hidden + conv_dim * kernel + value_head +
            hidden * value_dim + 2 * heads;
        // One allocation for the nine widened tensors: a bulk path takes an
        // arena (G3), and all of it is freed when the comparison returns.
        const flat = allocator.alloc(f32, total) catch
            return BindError.OutOfMemory;
        defer allocator.free(flat);
        var at: usize = 0;
        const weights = ref_gdn.Weights{
            .in_proj_qkv = try self.widenInto(flat, &at, attention.in_proj_qkv),
            .in_proj_z = try self.widenInto(flat, &at, attention.in_proj_z),
            .in_proj_b = try self.widenInto(flat, &at, attention.in_proj_b),
            .in_proj_a = try self.widenInto(flat, &at, attention.in_proj_a),
            .conv = try self.widenInto(flat, &at, attention.conv1d),
            .norm = try self.widenInto(flat, &at, attention.norm),
            .out_proj = try self.widenInto(flat, &at, attention.out_proj),
            .a_log = try self.widenInto(flat, &at, attention.a_log),
            .dt_bias = try self.widenInto(flat, &at, attention.dt_bias),
        };
        if (at != total) {
            return BindError.WrongShape;
        } else {
            assert(at == total);
        }
        const output = allocator.alloc(f32, tokens * hidden) catch
            return BindError.OutOfMemory;
        defer allocator.free(output);
        var state = ref_gdn.State.init(allocator, &config) catch
            return BindError.OutOfMemory;
        defer state.deinit(allocator);
        var scratch = ref_gdn.Scratch.init(allocator, &config) catch
            return BindError.OutOfMemory;
        defer scratch.deinit(allocator);
        ref_gdn.forward(
            input,
            tokens,
            output,
            &weights,
            &state,
            &scratch,
            &config,
            false,
        );
        const first_row = self.firstRow(layer) catch |err| switch (err) {
            BindError.MissingTensor => 0,
            else => return err,
        };
        for (0..tokens) |token| {
            @memcpy(
                out[token * rows ..][0..rows],
                output[token * hidden + first_row ..][0..rows],
            );
        }
        assert(out.len == @as(usize, tokens) * rows);
    }

    /// Widens the whole tensor `ref` names into the next values of `flat`, which
    /// is the one arena the oracle's nine weight arrays live in.
    fn widenInto(
        self: *Model,
        flat: []f32,
        at: *usize,
        ref: manifest.TensorRef,
    ) ![]const f32 {
        assert(!ref.isEmpty());
        assert(at.* < flat.len);

        const bytes = self.plan.loaded.tensorBytes(ref);
        if (bytes.len % bf16_bytes != 0) {
            return BindError.WrongShape;
        } else {
            assert(bytes.len % bf16_bytes == 0);
        }
        const count = bytes.len / bf16_bytes;
        if (at.* + count > flat.len) {
            return BindError.OutOfRange;
        } else {
            assert(at.* + count <= flat.len);
        }
        const values = flat[at.*..][0..count];
        exec.toF32(values, bytes);
        at.* += count;
        return values;
    }

    /// Runs the stage-B metric over one bound layer: for every matrix, the
    /// kernel that will read it against an f32 dot product over the *same*
    /// bytes; for every parameter vector, the bound view against the mapping's
    /// values. One record per tensor, so a bad offset, dtype, row split or
    /// column order names itself instead of hiding in a layer total.
    ///
    /// The metric is relative RMS. Cosine is a localiser only: it is
    /// scale-invariant, saturates near 1 and reads 0.999+ on a degraded model,
    /// so it cannot carry this number.
    pub fn probeLayer(self: *Model, layer: u32, out: []TensorReport) !u32 {
        assert(layer < 64);
        assert(out.len > 0);

        var values_max: u32 = 1;
        var cols_max: u32 = 1;
        var bytes_max: u64 = bf16_bytes;
        var bound: u32 = 0;
        for (self.layer_tensors[0..self.layer_count]) |tensor| {
            if (tensor.layer == layer) {
                bound += 1;
                values_max = @max(values_max, valueCount(tensor));
                bytes_max = @max(bytes_max, tensor.view.bytes);
                if (tensor.isMatrix()) {
                    cols_max = @max(cols_max, tensor.cols);
                } else {
                    assert(!tensor.isMatrix());
                }
            } else {
                assert(tensor.layer != layer);
            }
        }
        if (bound == 0 or bound > out.len) {
            return BindError.OutOfRange;
        } else {
            assert(bound <= out.len);
        }
        var scratch = try ProbeScratch.init(values_max, cols_max, bytes_max);
        defer scratch.deinit();
        var written: u32 = 0;
        for (self.layer_tensors[0..self.layer_count]) |tensor| {
            if (tensor.layer == layer) {
                out[written] = try self.probeTensor(tensor, &scratch);
                written += 1;
            } else {
                assert(tensor.layer != layer);
            }
        }
        assert(written == bound);
        return written;
    }

    /// One tensor's record: a kernel product for a matrix, a byte-faithful view
    /// for a parameter.
    fn probeTensor(
        self: *Model,
        tensor: LayerTensor,
        scratch: *ProbeScratch,
    ) !TensorReport {
        assert(tensor.rows > 0);
        assert(tensor.view.bytes > 0);

        // The probe's kernel is `gemv_bf16` and its oracle is the mapping's
        // BF16 words, so it has nothing to say about a converted slot: the
        // bytes there are E4M3 codes and their scales, and reading them as
        // words is the exact confusion the typed views exist to prevent. The
        // forward reads converted weights through their own family
        // (`exec.Weight`); this path refuses by name.
        if (tensor.mode != .raw) {
            std.debug.print(
                "loaded: probe of layer {d} role {s}: the slot is converted " ++
                    "and the probe reads BF16\n",
                .{ tensor.layer, @tagName(tensor.role) },
            );
            return BindError.WrongDtype;
        } else {
            assert(tensor.mode == .raw);
        }
        if (tensor.isMatrix()) {
            return self.probeMatrix(tensor, scratch);
        } else {
            assert(!tensor.isMatrix());
        }
        return self.probeParameter(tensor, scratch);
    }

    /// A matrix: `gemv_bf16` — the kernel the decode path reads every one of
    /// these through — against the f32 dot product of the same rows.
    fn probeMatrix(
        self: *Model,
        tensor: LayerTensor,
        scratch: *ProbeScratch,
    ) !TensorReport {
        assert(tensor.isMatrix());
        assert(tensor.cols % 8 == 0);

        const head = if (self.head_scratch) |*bound|
            bound
        else
            return BindError.MissingTensor;
        const rows: usize = @intCast(tensor.rows);
        const cols: usize = @intCast(tensor.cols);
        const weight = exec.Bf16Matrix{
            .data = tensor.view,
            .rows = tensor.rows,
            .cols = tensor.cols,
        };
        weight.check();
        const product = scratch.device[0..rows];
        head.runRow(
            weight,
            scratch.probe[0 .. cols * bf16_bytes],
            product,
        ) catch |err| return headError(err);
        try self.dotRows(tensor, scratch.probe_values[0..cols], scratch.oracle[0..rows]);
        return .{
            .role = @intFromEnum(tensor.role),
            .layer = tensor.layer,
            .first_row = @intCast(tensor.first_row),
            .rows = tensor.rows,
            .cols = tensor.cols,
            .kind = 1,
            .finite = @intFromBool(allFinite(product)),
            .padding = 0,
            .rel_rms = relativeRms(product, scratch.oracle[0..rows]),
            .bytes = weight.data.bytes,
        };
    }

    /// A parameter vector: no contraction to get wrong, so the check is the
    /// bound bytes against the mapping's, exactly, in the dtype they are stored
    /// in.
    fn probeParameter(
        self: *Model,
        tensor: LayerTensor,
        scratch: *ProbeScratch,
    ) !TensorReport {
        assert(!tensor.isMatrix());
        assert(tensor.view.bytes % bf16_bytes == 0);

        const bytes = tensor.view.bytes;
        const values: usize = @intCast(bytes / bf16_bytes);
        const stream = &self.session.stream;
        const window = scratch.host.slice();
        stream.copy_d_to_h(&scratch.host, &tensor.view, bytes) catch
            return BindError.Driver;
        stream.synchronize() catch return BindError.Driver;
        const measured = scratch.device[0..values];
        exec.toF32(measured, window[0..@intCast(bytes)]);
        const expected = scratch.oracle[0..values];
        exec.toF32(expected, try self.mappingRows(tensor));
        return .{
            .role = @intFromEnum(tensor.role),
            .layer = tensor.layer,
            .first_row = @intCast(tensor.first_row),
            .rows = tensor.rows,
            .cols = tensor.cols,
            .kind = 0,
            .finite = @intFromBool(allFinite(measured)),
            .padding = 0,
            .rel_rms = relativeRms(measured, expected),
            .bytes = bytes,
        };
    }

    /// The f32 oracle for every row of a matrix view: the checkpoint's own
    /// bytes, widened, dotted with the probe row in ascending column order.
    fn dotRows(
        self: *Model,
        tensor: LayerTensor,
        x: []const f32,
        out: []f32,
    ) !void {
        assert(tensor.isMatrix());
        assert(out.len == tensor.rows);

        const rows_bytes = try self.mappingRows(tensor);
        const cols: usize = @intCast(tensor.cols);
        for (out, 0..) |*slot, row| {
            const at = row * cols * bf16_bytes;
            slot.* = dotRow(rows_bytes[at..][0 .. cols * bf16_bytes], x);
        }
        assert(x.len == tensor.cols);
    }

    /// The mapping window of one bound view: the same rows out of the same file
    /// the loader copied them from. One source of bytes — `tensorBytes` — so
    /// the oracle cannot read a different tensor or a second derivation of the
    /// offsets.
    /// The deployment this model's plan was made for. Every rank of a plan
    /// answers the same mode; it is read rather than stored so the mode and the
    /// arena cannot disagree.
    fn planMode(self: *const Model) placement.DenseMode {
        const shards = self.plan.shards orelse return .replica;
        assert(@intFromEnum(shards.mode) <= @intFromEnum(placement.DenseMode.layer_split));

        return shards.mode;
    }

    fn mappingRows(self: *Model, tensor: LayerTensor) ![]const u8 {
        assert(tensor.rows > 0);
        assert(!tensor.ref.isEmpty());

        const row_bytes = shard.rowBytes(tensor.ref);
        const start = tensor.first_row * row_bytes;
        const length = @as(u64, tensor.rows) * row_bytes;
        const all = self.plan.loaded.tensorBytes(tensor.ref);
        if (start + length > all.len) {
            return BindError.OutOfRange;
        } else {
            assert(start + length <= all.len);
        }
        const from: usize = @intCast(start);
        const count: usize = @intCast(length);
        return all[from..][0..count];
    }

    /// Releases whatever `allocate` may have built, in reverse order. Every
    /// field it touches is an optional, so a half-built model is safe.
    fn release(self: *Model) void {
        self.ple_bindings.deinit();

        assert(@sizeOf(Model) > 0);
        assert(self.vocab > 0);

        self.draft_bindings.params.deinit();
        if (self.draft_bindings.pre_norm_embedding_f32) |*buffer| buffer.free();
        if (self.draft_bindings.pre_norm_hidden_f32) |*buffer| buffer.free();
        self.draft_bindings.pre_norm_embedding_f32 = null;
        self.draft_bindings.pre_norm_hidden_f32 = null;
        for (&self.layer_params) |*params| {
            params.deinit();
        }
        if (self.head_scratch) |*scratch| {
            scratch.deinit();
            self.head_scratch = null;
        } else {
            assert(self.head_scratch == null);
        }
    }
};

/// The reservation a loaded forward opens on: the arena's tail past the
/// weights must carry every KV byte and every state byte the placement
/// promised. The carve is sized from the placement, so a short arena is a
/// plan defect; opening on it would let the carve spend bytes that belong to
/// the workspace instead.
fn checkStateReservation(
    kv_bytes: u64,
    state_bytes: u64,
    reserved_bytes: u64,
) !void {
    assert(kv_bytes > 0);
    assert(state_bytes > 0);

    const full = kv_bytes + state_bytes;
    if (reserved_bytes < full) {
        std.debug.print(
            "loaded: the arena carries {d} B of state; the placement " ++
                "reserved kv {d} + state {d} = {d} B\n",
            .{ reserved_bytes, kv_bytes, state_bytes, full },
        );
        return BindError.StateNotReserved;
    } else {
        assert(reserved_bytes >= full);
    }
}

/// The walk's sink: one visit per tensor, matched to the extent at the same
/// position, and a view built for the roles the real path reads.
const Binder = struct {
    model: *Model,
    extents: []const shard.Extent,
    /// The placement's residency map: which slabs are pinned and the arena slot
    /// each holds. The walk also visits the cold ones, which have no arena slot
    /// and therefore no extent.
    hot: placement.HotSet,
    /// The dense placement the plan was built for. `bindHead` is the one view
    /// whose shape it changes: a row slice under TP, the whole table in
    /// replica mode.
    mode: placement.DenseMode,
    next: u64 = 0,

    fn sink(self: *Binder) shard.Sink {
        assert(self.extents.len > 0);
        assert(@intFromPtr(self) != 0);

        return .{ .user = @ptrCast(self), .add = add };
    }

    fn add(user: *anyopaque, item: shard.Item) anyerror!void {
        assert(@intFromPtr(user) != 0);
        assert(item.rows > 0);

        const self: *Binder = @ptrCast(@alignCast(user));
        if (item.storage == .device_slab and
            self.hot.slotOf(item.slab) == placement.HotSet.no_slot)
        {
            // Cold: the tier holds it, the arena has no slot for it. This is
            // the same skip `shard.collectExtents` applies, and the only rule
            // in this file that is not a lookup.
            return;
        } else {
            assert(item.storage != .device_slab or
                self.hot.slotOf(item.slab) != placement.HotSet.no_slot);
        }
        if (item.storage == .mapping) {
            try self.bindMapping(item);
        } else {
            try self.bindExtent(item);
        }
    }

    /// A gather-only tensor: its bytes come from the plan session's mapping,
    /// and the walk's ref is the only statement of where they are.
    fn bindMapping(self: *Binder, item: shard.Item) !void {
        assert(item.storage == .mapping);
        assert(item.first_row == 0);

        if (item.role == .embed_tokens) {
            const bytes = self.model.plan.loaded.tensorBytes(item.ref);
            try checkTensor(item.ref, self.model.vocab, self.model.hidden);
            self.model.embed = bytes;
        } else {
            assert(item.role != .embed_tokens);
        }
    }

    /// A device tensor: the extent at this position is the walk's own statement
    /// of where the loader put it, so every field of the two must agree.
    fn bindExtent(self: *Binder, item: shard.Item) !void {
        assert(item.role != .embed_tokens or item.storage != .mapping);
        assert(item.rows > 0);

        if (self.next >= self.extents.len) {
            return BindError.OffsetMismatch;
        } else {
            assert(self.next < self.extents.len);
        }
        const extent = self.extents[@intCast(self.next)];
        if (!sameVisit(item, extent)) {
            reportVisit(item, extent, self.next);
            return BindError.OffsetMismatch;
        } else {
            assert(extent.rows == item.rows);
        }
        // The extent's mode is the dtype the slot holds, and every view below
        // is built from it (`weightViewOf`): a BF16 view of a converted slot
        // would read one tensor's E4M3 codes as another tensor's weights. The
        // roles that still read raw bytes only refuse a converted slot by name
        // (`bf16ViewOf`), because the conversion's whitelist has no tensor of
        // theirs - a converted slot there would mean the whitelist and the walk
        // disagree.
        if (item.role == .lm_head) {
            try self.bindHead(item, extent);
        } else if (item.role == .hyper_connection_mixer) {
            try self.bindMixer(item, extent);
        } else if (item.role == .mtp) {
            try self.bindDraft(item, extent);
        } else {
            try self.bindLayer(item, extent);
        }
        self.next += 1;
        assert(self.next <= self.extents.len);
    }

    /// `lm_head`: this rank's rows under TP, the whole table in replica mode,
    /// in the arena at the slot the walk named.
    fn bindHead(self: *Binder, item: shard.Item, extent: shard.Extent) !void {
        assert(item.role == .lm_head);
        assert(item.layer == null);

        const model = self.model;
        try checkTensor(item.ref, model.vocab, model.hidden);
        const per_rank = model.vocab / shard.rank_count;
        switch (self.mode) {
            .tensor_parallel, .layer_split => {
                // A vocabulary band: a quarter of the rows, at this rank's own
                // first row. A layer split keeps the head row-split for the same
                // reason TP4 has one - decode reads it once per token - and its
                // band is loaded that way rather than sliced at `connect` time.
                if (item.rows != per_rank or
                    item.first_row != @as(u64, per_rank) * model.rank)
                {
                    return BindError.WrongShape;
                } else {
                    assert(item.rows == per_rank);
                }
            },
            // Every replica shape holds the head whole on every rank.
            .replica, .expert_parallel => {
                if (item.rows != model.vocab or item.first_row != 0) {
                    return BindError.WrongShape;
                } else {
                    assert(item.rows == model.vocab);
                }
            },
        }
        model.head = try weightViewOf(
            model.arena,
            extent,
            item.rows,
            model.hidden,
        );
        model.head_first = @intCast(item.first_row);
    }

    /// One of the final mixer's three tensors.
    ///
    /// The mixer is the model's, not a layer's — the walk visits it with
    /// `item.layer == null`, between `lm_head` and the first layer — so it
    /// takes its own path through the same walk and the same extents. A visit
    /// the manifest does not name is refused: three tensors, three slots, no
    /// fourth.
    fn bindMixer(self: *Binder, item: shard.Item, extent: shard.Extent) !void {
        assert(item.role == .hyper_connection_mixer);
        assert(item.layer == null);

        if (item.ref.dtype != .bf16) {
            std.debug.print(
                "loaded: mixer tensor at {d} is {s}, not bf16\n",
                .{ item.ref.file_offset, @tagName(item.ref.dtype) },
            );
            return BindError.WrongDtype;
        } else {
            assert(item.ref.dtype == .bf16);
        }
        const model = self.model;
        const mixer = model.plan.loaded.manifest.final_mixer;
        const cols = try matrixCols(item.ref);
        if (sameTensor(mixer.norm, item.ref)) {
            // The norm weight is 20 KB and is in no conversion whitelist: a
            // converted slot here is a whitelist/walk disagreement, refused by
            // name rather than read as words.
            const view = try bf16ViewOf(model.arena, extent, item.rows, cols);
            view.check();
            model.mixer_views.norm = view;
        } else if (sameTensor(mixer.mix_down, item.ref)) {
            const view = try hcMixViewOf(model.arena, extent, item.rows, cols);
            view.check();
            model.mixer_views.mix_down = view;
        } else if (sameTensor(mixer.mix_up, item.ref)) {
            const view = try hcMixViewOf(model.arena, extent, item.rows, cols);
            view.check();
            model.mixer_views.mix_up = view;
        } else {
            std.debug.print(
                "loaded: mixer tensor at {d} is not one of the three\n",
                .{item.ref.file_offset},
            );
            return BindError.MissingTensor;
        }
        assert(model.mixer_views.norm != null or
            model.mixer_views.mix_down != null or
            model.mixer_views.mix_up != null);
    }

    /// Whether this visit is one of the PLE layer's six block tensors.
    ///
    /// The PLE layer is not one of the staged decoder layers, so its tensors
    /// take their own path: same walk, same extents, a different set of views.
    fn isPleVisit(self: *const Binder, item: shard.Item) bool {
        assert(item.rows > 0);
        assert(item.role != .lm_head);

        const layer = item.layer orelse return false;
        if (layer != self.model.plan.loaded.manifest.text.ple_layer_index) {
            return false;
        } else {
            assert(layer ==
                self.model.plan.loaded.manifest.text.ple_layer_index);
        }
        return switch (item.role) {
            .ple_projection, .ple_norm, .ple_conv1d => true,
            else => false,
        };
    }

    /// One of the PLE block's six tensors: a view for the two bf16
    /// projections, a widened f32 copy for the four vectors the kernels read as
    /// f32.
    fn bindPle(self: *Binder, item: shard.Item, extent: shard.Extent) !void {
        assert(item.role != .lm_head);
        assert(item.layer != null);

        const layer = item.layer.?;
        const manifest_layer = &self.model.plan.loaded.manifest.layers[layer];
        const payload = manifest_layer.ple orelse return BindError.MissingTensor;
        const kind = pleKind(&payload, item.ref) orelse
            return BindError.MissingTensor;
        if (item.ref.dtype != .bf16) {
            std.debug.print(
                "loaded: PLE {s} is {s}, not bf16\n",
                .{ @tagName(kind), @tagName(item.ref.dtype) },
            );
            return BindError.WrongDtype;
        } else {
            assert(item.ref.dtype == .bf16);
        }
        const model = self.model;
        // The PLE block's six tensors are not in the conversion's whitelist
        // either: their views are BF16 bytes at a raw slot, and a converted one
        // is refused by name.
        const view = try bf16ViewOf(
            model.arena,
            extent,
            item.rows,
            try matrixCols(item.ref),
        );
        const tensor: LayerTensor = .{
            .ref = item.ref,
            .role = item.role,
            .layer = layer,
            .first_row = item.first_row,
            .rows = @intCast(item.rows),
            .cols = view.cols,
            .view = view.data,
        };
        switch (kind) {
            .key_proj => model.ple_bindings.key_proj = tensor,
            .value_proj => model.ple_bindings.value_proj = tensor,
            // The kernels read these four as f32; widening happens here, once,
            // while the mapping is at hand, never per forward.
            .norm_key => model.ple_bindings.norm_key =
                try model.widenView(tensor),
            .norm_query => model.ple_bindings.norm_query =
                try model.widenView(tensor),
            .norm_conv => model.ple_bindings.norm_conv =
                try model.widenView(tensor),
            .taps => model.ple_bindings.taps = try model.widenView(tensor),
        }
        assert(model.ple_bindings.key_proj == null or
            model.ple_bindings.key_proj.?.view.bytes > 0);
    }

    /// Resolves and widens one tensor of an indexed-attention layer. A visit
    /// the block does not read stays `.other`, which is the hyper-connection,
    /// router and shared-expert path `aroundKind` names next.
    fn bindAttention(
        self: *Binder,
        model: *Model,
        slot: usize,
        layer: *const manifest.Layer,
        ref: manifest.TensorRef,
        tensor: LayerTensor,
    ) !void {
        assert(tensor.rows > 0);
        assert(!ref.isEmpty());

        const config = &self.model.plan.loaded.manifest.text.config;
        const kind = selfAttnKind(&layer.self_attn, ref);
        model.layer_tensors[model.layer_count].kind = kind;
        switch (kind) {
            .attn_q_norm => try model.widenTiled(
                slot,
                kind,
                tensor,
                config.num_attention_heads,
            ),
            .attn_k_norm => try model.widenTiled(
                slot,
                kind,
                tensor,
                config.num_key_value_heads,
            ),
            .index_q_norm, .index_k_norm => try model.widenParam(
                slot,
                kind,
                tensor,
            ),
            else => {
                assert(!kind.isAttention() or
                    kind == .attn_q_proj or kind == .attn_k_proj or
                    kind == .attn_v_proj or kind == .out_proj or
                    kind == .index_qk_proj or kind == .other);
            },
        }
    }

    /// One tensor of the draft (MTP) module, bound into `draft_bindings`.
    ///
    /// The module's views are typed by the manifest's own slots
    /// (`manifest.Mtp`), so this resolves each visit against them once — the
    /// 512 experts by their position in `manifest.Mtp.layer.experts`, the one
    /// layer's tensors by `draftVisit`. The three dtypes are the checkpoint's:
    /// BF16 for everything but the experts, which are E4M3 codes plus one BF16
    /// inverse scale per `128 x 128` block.
    fn bindDraft(self: *Binder, item: shard.Item, extent: shard.Extent) !void {
        assert(item.role == .mtp);
        assert(item.layer == null);
        assert(item.rows > 0);

        const model = self.model;
        const module = model.plan.loaded.manifest.mtp orelse {
            std.debug.print(
                "loaded: an mtp tensor but the config declares no module\n",
                .{},
            );
            return BindError.MissingTensor;
        };
        const visited = draftVisit(&module, item.ref) orelse {
            std.debug.print(
                "loaded: mtp tensor at {d} names no slot of the module\n",
                .{item.ref.file_offset},
            );
            return BindError.MissingTensor;
        };
        const config = &model.plan.loaded.manifest.text.config;
        const bindings = &model.draft_bindings;
        switch (visited) {
            .fc_embedding => bindings.fc_embedding = try bf16ViewOf(
                model.arena,
                extent,
                item.rows,
                try matrixCols(item.ref),
            ),
            .fc_hidden => bindings.fc_hidden = try bf16ViewOf(
                model.arena,
                extent,
                item.rows,
                try matrixCols(item.ref),
            ),
            .pre_norm_embedding => {
                bindings.pre_norm_embedding = try bf16ViewOf(
                    model.arena,
                    extent,
                    item.rows,
                    try matrixCols(item.ref),
                );
                bindings.pre_norm_embedding_f32 = try model.widenVector(
                    try draftTensor(model, item, extent, .other),
                );
            },
            .pre_norm_hidden => {
                bindings.pre_norm_hidden = try bf16ViewOf(
                    model.arena,
                    extent,
                    item.rows,
                    try matrixCols(item.ref),
                );
                bindings.pre_norm_hidden_f32 = try model.widenVector(
                    try draftTensor(model, item, extent, .other),
                );
            },
            .mixer_norm => bindings.mixer.norm = try bf16ViewOf(
                model.arena,
                extent,
                item.rows,
                try matrixCols(item.ref),
            ),
            .mixer_down => {
                const view = try hcMixViewOf(
                    model.arena,
                    extent,
                    item.rows,
                    try matrixCols(item.ref),
                );
                view.check();
                bindings.mixer.mix_down = view;
            },
            .mixer_up => {
                const view = try hcMixViewOf(
                    model.arena,
                    extent,
                    item.rows,
                    try matrixCols(item.ref),
                );
                view.check();
                bindings.mixer.mix_up = view;
            },
            .layer => |kind| {
                if (bindings.tensor_count >= draft_layer_tensor_max) {
                    return BindError.WrongShape;
                } else {
                    assert(bindings.tensor_count < draft_layer_tensor_max);
                }
                const tensor = try draftTensor(model, item, extent, kind);
                bindings.tensors[bindings.tensor_count] = tensor;
                bindings.tensor_count += 1;
                switch (kind) {
                    .attn_q_norm => try model.widenTiledInto(
                        &bindings.params,
                        kind,
                        tensor,
                        config.num_attention_heads,
                    ),
                    .attn_k_norm => try model.widenTiledInto(
                        &bindings.params,
                        kind,
                        tensor,
                        config.num_key_value_heads,
                    ),
                    .index_q_norm, .index_k_norm, .shared_gate_logit => try model.widenParamInto(
                        &bindings.params,
                        kind,
                        tensor,
                    ),
                    else => assert(kind != .other),
                }
            },
            .expert_weight => |which| {
                if (which.index >= bindings.experts.len or
                    item.ref.dtype != .f8_e4m3)
                {
                    return BindError.WrongDtype;
                } else {
                    assert(item.ref.dtype == .f8_e4m3);
                }
                const rows: u32 = @intCast(item.rows);
                const cols: u32 = try matrixCols(item.ref);
                const bytes = extent.rows * shard.rowBytes(item.ref);
                const matrix = placeDraftProjection(
                    &bindings.experts[which.index],
                    which.which,
                );
                matrix.codes = viewOf(model.arena, extent.slot, bytes);
                matrix.rows = rows;
                matrix.cols = cols;
                const weight_bit = [3]u8{ 1, 2, 4 };
                bindings.experts_ready[which.index] |=
                    weight_bit[@intFromEnum(which.which)];
            },
            .expert_scale => |which| {
                if (which.index >= bindings.experts.len or
                    item.ref.dtype != .bf16)
                {
                    return BindError.WrongDtype;
                } else {
                    assert(item.ref.dtype == .bf16);
                }
                const bytes = extent.rows * shard.rowBytes(item.ref);
                const matrix = placeDraftProjection(
                    &bindings.experts[which.index],
                    which.which,
                );
                matrix.scale_inv = viewOf(model.arena, extent.slot, bytes);
                const scale_bit = [3]u8{ 8, 16, 32 };
                bindings.experts_ready[which.index] |=
                    scale_bit[@intFromEnum(which.which)];
            },
        }
    }

    /// One weight view of a staged decoder layer. Every tensor with a decoder
    /// role and a staged layer index is bound, so the view list is the walk's
    /// own enumeration rather than a hand-kept table: the roles are the two
    /// attention blocks' (`manifest.Role`), and the dtype and shape come from
    /// the checkpoint's header before a view exists.
    fn bindLayer(self: *Binder, item: shard.Item, extent: shard.Extent) !void {
        assert(item.role != .lm_head);
        assert(item.rows > 0);

        const layer = item.layer orelse return;
        if (self.isPleVisit(item)) {
            try self.bindPle(item, extent);
            return;
        } else {
            assert(!self.isPleVisit(item));
        }
        if (!isStaged(layer) or !isBoundRole(item.role)) {
            return;
        } else {
            assert(isStaged(layer));
        }
        if (item.ref.dtype != .bf16) {
            // Every view the probe reads is widened as bf16: one tensor of
            // another dtype would be read as the wrong bytes, so it is named
            // before a view exists.
            std.debug.print(
                "loaded: layer {d} role {s} is {s}, not bf16\n",
                .{ layer, @tagName(item.role), @tagName(item.ref.dtype) },
            );
            return BindError.WrongDtype;
        } else {
            assert(item.ref.dtype == .bf16);
        }
        const model = self.model;
        if (model.layer_count >= layer_tensor_max) {
            return BindError.WrongShape;
        } else {
            assert(model.layer_count < layer_tensor_max);
        }
        const cols = try matrixCols(item.ref);
        // The probe's view. A converted slot has no BF16 view (its bytes are
        // E4M3 codes and scales), so it is the whole slot and `mode` is what
        // says so; `probeLayer` refuses it rather than reading codes as
        // weights. The forward never reads this field: it reads the typed
        // `LoadedTensor` the same visit binds below.
        const bytes = if (extent.mode == .raw)
            item.rows * shard.rowBytes(item.ref)
        else
            extent.slot_bytes;
        const view = viewOf(model.arena, extent.slot, bytes);
        const tensor: LayerTensor = .{
            .ref = item.ref,
            .role = item.role,
            .layer = layer,
            .first_row = item.first_row,
            .rows = @intCast(item.rows),
            .cols = cols,
            .mode = extent.mode,
            .view = view,
        };
        // The GDN block reads four parameter vectors that are not matrices, and
        // one role tag cannot tell them apart: the manifest's typed slots can,
        // so the visit is resolved against them here and the widening happens
        // once, while the mapping is at hand.
        const slot = stagedSlot(layer) orelse return BindError.WrongShape;
        const manifest_layer = &model.plan.loaded.manifest.layers[layer];
        model.layer_tensors[model.layer_count] = tensor;
        if (manifest_layer.kind == .linear_attention) {
            const kind = gdnKind(&manifest_layer.linear_attn, item.ref);
            model.layer_tensors[model.layer_count].kind = kind;
            if (isParameter(kind)) {
                try model.widenParam(slot, kind, tensor);
            } else {
                assert(!isParameter(kind));
            }
        } else {
            assert(manifest_layer.kind != .linear_attention);
            try self.bindAttention(model, slot, manifest_layer, item.ref, tensor);
        }
        // The tensors around the block: both hyper-connection blocks, the
        // router and the shared expert. A role tag cannot tell the four
        // hyper-connection tensors apart, so the manifest's typed slots do.
        // A GDN slot keeps its own name: one tensor, one kind.
        const around = aroundKind(manifest_layer, item.ref);
        if (model.layer_tensors[model.layer_count].kind == .other) {
            model.layer_tensors[model.layer_count].kind = around;
        } else {
            assert(around == .other);
        }
        // The MoE combine kernel reads the shared expert's gate logit as f32.
        // It is 5 KiB and is widened once here, beside the GDN parameters, so
        // the loaded path never widens a weight on the device or per forward.
        if (around == .shared_gate_logit) {
            try model.widenParam(slot, around, tensor);
        } else {
            assert(around != .shared_gate_logit);
        }
        model.layer_count += 1;
        assert(model.layer_count <= layer_tensor_max);
        assert(model.layer_tensors[model.layer_count - 1].view.bytes == bytes);
    }
};

/// One draft-module visit as a `LayerTensor` against the module's sentinel
/// layer index: the record `mappingRows`, `forwardWeight` and the probe read.
fn draftTensor(
    model: *Model,
    item: shard.Item,
    extent: shard.Extent,
    kind: exec.LoadedKind,
) !LayerTensor {
    assert(item.rows > 0);
    const cols = try matrixCols(item.ref);
    const bytes = if (extent.mode == .raw)
        item.rows * shard.rowBytes(item.ref)
    else
        extent.slot_bytes;
    return .{
        .ref = item.ref,
        .role = item.role,
        .kind = kind,
        .layer = exec.draft_layer_index,
        .first_row = item.first_row,
        .rows = @intCast(item.rows),
        .cols = cols,
        .mode = extent.mode,
        .view = viewOf(model.arena, extent.slot, bytes),
    };
}

/// The draft expert projection one visit fills: `gate_proj`, `up_proj` or
/// `down_proj` of `expert`. The returned pointer is the record's own field, so
/// the caller writes `codes` or `scale_inv` into it in place.
fn placeDraftProjection(
    expert: *exec.DraftExpert,
    which: exec.DraftProjection,
) *exec.DraftFp8Matrix {
    return switch (which) {
        .gate_proj => &expert.gate_proj,
        .up_proj => &expert.up_proj,
        .down_proj => &expert.down_proj,
    };
}

/// The draft module as the forward reads it, or null when this rank bound none
/// (the switch is off, or this rank holds no module).
fn draftLoaded(model: *Model) !?exec.LoadedDraft {
    const bindings = &model.draft_bindings;
    const config = &model.plan.loaded.manifest.text.config;
    if (bindings.tensor_count == 0 and bindings.experts_ready[0] == 0 and
        bindings.fc_embedding == null)
    {
        // Nothing was visited: the plan did not walk the module on this rank.
        return null;
    } else {
        assert(bindings.tensor_count > 0);
    }
    if (!bindings.complete(config.num_experts)) {
        var experts_ready: u32 = 0;
        for (bindings.experts_ready[0..config.num_experts]) |mask| {
            if (mask == 63) experts_ready += 1;
        }
        std.debug.print(
            "loaded: the draft module is incomplete: {d} layer views of {d}, " ++
                "{d} of {d} experts whole\n",
            .{
                bindings.tensor_count,
                draft_layer_tensor_max,
                experts_ready,
                config.num_experts,
            },
        );
        return BindError.MissingTensor;
    } else {
        assert(bindings.complete(config.num_experts));
    }
    const mixer: exec.LoadedMixer = .{
        .norm = bindings.mixer.norm.?,
        .mix_down = bindings.mixer.mix_down.?,
        .mix_up = bindings.mixer.mix_up.?,
    };
    for (bindings.tensors[0..bindings.tensor_count], 0..) |tensor, index| {
        bindings.forward[index] = .{
            .role = @intFromEnum(tensor.role),
            .kind = tensor.kind,
            .first_row = @intCast(tensor.first_row),
            .matrix = try model.forwardWeight(tensor),
        };
    }
    const draft = exec.LoadedDraft{
        .fc_embedding = bindings.fc_embedding.?,
        .fc_hidden = bindings.fc_hidden.?,
        .pre_norm_embedding = bindings.pre_norm_embedding.?,
        .pre_norm_hidden = bindings.pre_norm_hidden.?,
        .pre_norm_embedding_f32 = bindings.pre_norm_embedding_f32.?,
        .pre_norm_hidden_f32 = bindings.pre_norm_hidden_f32.?,
        .mixer = mixer,
        .layer = .{
            .index = exec.draft_layer_index,
            .tensors = bindings.forward[0..bindings.tensor_count],
            .params = bindings.params,
        },
        .experts = bindings.experts[0..config.num_experts],
        .hidden = config.hidden_size,
        .hyper = config.hc_count * config.hidden_size,
        .experts_count = config.num_experts,
    };
    return draft;
}

/// One attention layer's weights widened, with the arena they were cut from.
const WidenedAttention = struct {
    flat: []f32,
    weights: ref_attention.Weights,
};

/// The mRoPE tables for `positions`, out of `fixtures.RefConfig`'s own
/// parameters: the reference's table, not the device's, so a rotation
/// difference is the kernel's.
fn fillRope(
    config: *const ref_fixtures.RefConfig,
    positions: []const u32,
    cos: []f32,
    sin: []f32,
) void {
    assert(positions.len > 0);
    assert(cos.len == positions.len * config.rotary_dim());

    var frequencies: [64]f32 = undefined;
    assert(config.rotary_freqs() <= frequencies.len);
    const freqs = frequencies[0..config.rotary_freqs()];
    ref_rope.inv_freq_init(config.rope_theta, freqs);
    ref_rope.cos_sin(
        .{ positions, positions, positions },
        freqs,
        config.mrope_section,
        cos,
        sin,
    );
    assert(sin.len == cos.len);
}

/// Per-row agreement of the device's KV selection with the reference's. The
/// counts come from the same rule (`selectionCount`), and the lists are
/// integers: an equal set in the same order is the claim, a difference is
/// counted, never tolerated.
fn selectionAgreement(
    host: *const AttentionHost,
    scratch: *const ref_attention.Scratch,
    config: *const ref_fixtures.RefConfig,
) SelectionAgreement {
    assert(host.selected.len > 0);
    assert(config.indexer_compress_ratio > 0);

    const slots: usize = config.indexer_selected_slots();
    const ratio: u32 = config.indexer_compress_ratio;
    const top: u32 = config.indexer_block_topk();
    var result = SelectionAgreement{ .matched = 0, .mismatched = 0 };
    for (0..host.selected.len / slots) |row| {
        const visible: u32 = @intCast(row + 1);
        const count: usize = exec.selectionCount(visible, ratio, top) * ratio +
            visible % ratio;
        const measured = host.selected[row * slots ..][0..slots];
        const oracle = scratch.selected[row * slots ..][0..slots];
        if (count > slots) {
            result.mismatched += 1;
            continue;
        }
        var same = true;
        for (0..count) |slot| {
            if (measured[slot] != oracle[slot]) {
                same = false;
            } else {
                assert(measured[slot] == oracle[slot]);
            }
        }
        if (same) {
            result.matched += 1;
        } else {
            result.mismatched += 1;
        }
    }
    assert(result.matched + result.mismatched > 0);
    return result;
}

/// How many rows' selections the device and the reference agree on.
const SelectionAgreement = struct {
    matched: u32,
    mismatched: u32,
};

/// The FNV-1a offset basis, the seed of every digest this file folds.
const fnv_basis: u64 = 0xcbf29ce484222325;

/// FNV-1a over a byte range: the one digest a second run must reproduce. No
/// tolerance and no second implementation — a torn or reordered write changes
/// the fold.
fn fnvFold(bytes: []const u8, seed: u64) u64 {
    assert(bytes.len > 0);
    assert(seed != 0);

    var hash = seed;
    for (bytes) |byte| {
        hash ^= byte;
        hash *%= 0x100000001b3;
    }
    return hash;
}

/// Names and widens one of an indexed-attention layer's nine tensors: the
/// projections stay BF16 views, the two per-head norms are widened and tiled
/// per head, the indexer's two vectors are widened as they are.
fn selfAttnKind(
    attn: *const manifest.SelfAttention,
    ref: manifest.TensorRef,
) exec.LoadedKind {
    assert(!ref.isEmpty());
    assert(!attn.q_proj.isEmpty());

    const slots = [_]struct {
        ref: manifest.TensorRef,
        kind: exec.LoadedKind,
    }{
        .{ .ref = attn.q_proj, .kind = .attn_q_proj },
        .{ .ref = attn.k_proj, .kind = .attn_k_proj },
        .{ .ref = attn.v_proj, .kind = .attn_v_proj },
        .{ .ref = attn.o_proj, .kind = .out_proj },
        .{ .ref = attn.q_norm, .kind = .attn_q_norm },
        .{ .ref = attn.k_norm, .kind = .attn_k_norm },
        .{ .ref = attn.indexer_qk_proj, .kind = .index_qk_proj },
        .{ .ref = attn.indexer_q_norm, .kind = .index_q_norm },
        .{ .ref = attn.indexer_k_norm, .kind = .index_k_norm },
    };
    for (slots) |slot| {
        if (sameTensor(slot.ref, ref)) {
            return slot.kind;
        } else {
            assert(!sameTensor(slot.ref, ref));
        }
    }
    return .other;
}

/// Whether `layer` is one the real path binds: every layer of the plan, so a
/// walk outside it is `error.LayerNotBound` rather than a lookup with no view.
fn isStaged(layer: u32) bool {
    assert(layer < 1024);
    assert(placement.layer_count == 48);

    return layer < placement.layer_count;
}

/// The slot a layer's parameter set and forward group are stored under: its
/// own index, because every layer is bound. `isStaged` is this by existence.
fn stagedSlot(layer: u32) ?usize {
    assert(layer < 1024);

    if (layer < placement.layer_count) {
        return layer;
    } else {
        assert(layer >= placement.layer_count);
        return null;
    }
}

/// Whether a kind is one of the four GDN parameter vectors the kernels read in
/// f32. The five matrices stay BF16 views: widening them is the 13 GB trap.
fn isParameter(kind: exec.LoadedKind) bool {
    assert(@sizeOf(exec.LoadedKind) == 1);

    return switch (kind) {
        .conv, .norm, .a_log, .dt_bias => true,
        else => false,
    };
}

/// The GDN slot `ref` names in the layer's typed manifest entry, or `.other`
/// when it is not one of the nine tensors this block reads.
/// One hyper-connection block's four tensors, named.
fn hcKinds(
    hc: *const manifest.HyperConnection,
    kinds: [4]exec.LoadedKind,
) [4]struct { ref: manifest.TensorRef, kind: exec.LoadedKind } {
    assert(!hc.norm.isEmpty());
    assert(!hc.block_inject.isEmpty());

    return .{
        .{ .ref = hc.norm, .kind = kinds[0] },
        .{ .ref = hc.mix_down, .kind = kinds[1] },
        .{ .ref = hc.mix_up, .kind = kinds[2] },
        .{ .ref = hc.block_inject, .kind = kinds[3] },
    };
}

/// The tensor's typed slot among the tensors a decoder layer reads *around* its
/// attention block: the two hyper-connection blocks, the router, the shared
/// expert and its gate. `.other` for one no phase reads yet (the routed
/// experts, indexed attention's own weights).
fn aroundKind(
    layer: *const manifest.Layer,
    ref: manifest.TensorRef,
) exec.LoadedKind {
    assert(!ref.isEmpty());

    const attn = hcKinds(&layer.attn_hyper_connection, .{
        .attn_hc_norm,
        .attn_hc_mix_down,
        .attn_hc_mix_up,
        .attn_hc_inject,
    });
    const mlp = hcKinds(&layer.mlp_hyper_connection, .{
        .mlp_hc_norm,
        .mlp_hc_mix_down,
        .mlp_hc_mix_up,
        .mlp_hc_inject,
    });
    for (attn) |slot| {
        if (sameTensor(slot.ref, ref)) {
            return slot.kind;
        } else {
            assert(!sameTensor(slot.ref, ref));
        }
    }
    for (mlp) |slot| {
        if (sameTensor(slot.ref, ref)) {
            return slot.kind;
        } else {
            assert(!sameTensor(slot.ref, ref));
        }
    }
    const shared = &layer.shared_expert;
    const rest = [_]struct {
        ref: manifest.TensorRef,
        kind: exec.LoadedKind,
    }{
        .{ .ref = layer.router_gate, .kind = .router },
        .{ .ref = shared.gate_proj, .kind = .shared_gate },
        .{ .ref = shared.up_proj, .kind = .shared_up },
        .{ .ref = shared.down_proj, .kind = .shared_down },
        .{ .ref = layer.shared_expert_gate, .kind = .shared_gate_logit },
    };
    for (rest) |slot| {
        if (sameTensor(slot.ref, ref)) {
            return slot.kind;
        } else {
            assert(!sameTensor(slot.ref, ref));
        }
    }
    return .other;
}

/// Which of the PLE block's six tensors `ref` names in the layer's typed
/// manifest entry. `.other` is every tensor of the layer this block does not
/// read (its attention block, its MoE tensors, the n-gram index and the table).
fn pleKind(payload: *const manifest.Ple, ref: manifest.TensorRef) ?PleKind {
    assert(!ref.isEmpty());
    assert(!payload.key_proj.isEmpty());

    const slots = [_]struct { ref: manifest.TensorRef, kind: PleKind }{
        .{ .ref = payload.key_proj, .kind = .key_proj },
        .{ .ref = payload.value_proj, .kind = .value_proj },
        .{ .ref = payload.conv1d, .kind = .taps },
        .{ .ref = payload.norm_key, .kind = .norm_key },
        .{ .ref = payload.norm_query, .kind = .norm_query },
        .{ .ref = payload.norm_conv, .kind = .norm_conv },
    };
    for (slots) |slot| {
        if (sameTensor(slot.ref, ref)) {
            return slot.kind;
        } else {
            assert(!sameTensor(slot.ref, ref));
        }
    }
    return null;
}

fn gdnKind(
    attention: *const manifest.LinearAttention,
    ref: manifest.TensorRef,
) exec.LoadedKind {
    assert(!ref.isEmpty());

    const slots = [_]struct {
        ref: manifest.TensorRef,
        kind: exec.LoadedKind,
    }{
        .{ .ref = attention.in_proj_qkv, .kind = .in_proj_qkv },
        .{ .ref = attention.in_proj_z, .kind = .in_proj_z },
        .{ .ref = attention.in_proj_b, .kind = .in_proj_b },
        .{ .ref = attention.in_proj_a, .kind = .in_proj_a },
        .{ .ref = attention.out_proj, .kind = .out_proj },
        .{ .ref = attention.conv1d, .kind = .conv },
        .{ .ref = attention.a_log, .kind = .a_log },
        .{ .ref = attention.dt_bias, .kind = .dt_bias },
        .{ .ref = attention.norm, .kind = .norm },
    };
    for (slots) |slot| {
        if (sameTensor(slot.ref, ref)) {
            return slot.kind;
        } else {
            assert(!sameTensor(slot.ref, ref));
        }
    }
    return .other;
}

/// Whether two refs name the same tensor of the same file. The manifest holds
/// one ref per slot, so identity is where it starts and how long it is.
fn sameTensor(a: manifest.TensorRef, b: manifest.TensorRef) bool {
    if (a.isEmpty() or b.isEmpty()) {
        return false;
    } else {
        assert(!a.isEmpty() and !b.isEmpty());
    }
    assert(a.byte_len > 0 and b.byte_len > 0);
    return a.file_index == b.file_index and
        a.file_offset == b.file_offset and a.byte_len == b.byte_len;
}

/// The roles of a staged decoder block: the two hyper-connection blocks, the
/// attention block (GDN's nine tensors or indexed attention's nine, the QSA
/// indexer included), the router, the shared expert and its gate. Everything
/// the layer's kernels read is here; nothing the walk emits for another layer
/// kind is.
fn isBoundRole(role: manifest.Role) bool {
    assert(manifest.all_roles.len == std.meta.fields(manifest.Role).len);
    assert(@intFromEnum(role) < manifest.all_roles.len);

    return switch (role) {
        .attn_hyper_connection,
        .mlp_hyper_connection,
        .router_gate,
        .shared_expert,
        .shared_expert_gate,
        .linear_attn,
        .q_proj,
        .k_proj,
        .v_proj,
        .o_proj,
        .attn_norm,
        .indexer,
        => true,
        else => false,
    };
}

/// Columns of one tensor's matrix view: the header's second dimension, or one
/// for a parameter vector, whose rows are its elements.
fn matrixCols(ref: manifest.TensorRef) !u32 {
    assert(!ref.isEmpty());
    assert(ref.dims.values[1] <= std.math.maxInt(u32));

    if (ref.dims.rank == 2) {
        if (ref.dims.values[1] == 0 or
            ref.dims.values[1] > std.math.maxInt(u32))
        {
            return BindError.WrongShape;
        } else {
            assert(ref.dims.values[1] > 0);
        }
        return @intCast(ref.dims.values[1]);
    } else {
        assert(ref.dims.rank != 2);
    }
    // A rank-3 tensor is still a matrix of rows with an inner width: the GDN
    // conv is `[conv_dim, 1, taps]`, so its row is `taps` bf16 values, not one.
    // The rows are `shard.rowBytes` wide whatever the trailing dims multiply to.
    if (ref.dims.rank > 2) {
        var inner: u64 = 1;
        for (ref.dims.values[1..ref.dims.rank]) |dim| {
            inner *= dim;
        }
        if (inner == 0 or inner > std.math.maxInt(u32)) {
            return BindError.WrongShape;
        } else {
            assert(inner > 0);
        }
        return @intCast(inner);
    } else {
        assert(ref.dims.rank <= 2);
    }
    return 1;
}

/// Values one bound view produces: the rows of a matrix, or the elements of a
/// parameter vector.
fn valueCount(tensor: LayerTensor) u32 {
    assert(tensor.rows > 0);
    assert(tensor.view.bytes % bf16_bytes == 0);

    if (tensor.isMatrix()) {
        return tensor.rows;
    } else {
        assert(!tensor.isMatrix());
    }
    const values = tensor.view.bytes / bf16_bytes;
    if (values > std.math.maxInt(u32)) {
        @panic("loaded: a parameter view is wider than a u32");
    } else {
        assert(values <= std.math.maxInt(u32));
    }
    return @intCast(values);
}

/// The host and device scratch one probe of one layer needs, allocated once for
/// the layer: the widest product, the oracle's twin of it, the probe row and a
/// pinned window for a parameter vector's read-back.
const ProbeScratch = struct {
    /// The values the kernel produced, or the view's own values.
    device: []f32,
    /// The f32 oracle's values for the same bytes.
    oracle: []f32,
    /// The probe row as the kernel reads it: BF16 bytes.
    probe: []u8,
    /// The same probe row widened, for the oracle.
    probe_values: []f32,
    /// Page-locked: a read-back is real DMA.
    host: cuda_context.PinnedHostBuffer,

    fn init(values_max: u32, cols_max: u32, bytes_max: u64) !ProbeScratch {
        assert(values_max > 0);
        assert(cols_max > 0);

        const allocator = std.heap.page_allocator;
        const measured = allocator.alloc(f32, values_max) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(measured);
        const expected = allocator.alloc(f32, values_max) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(expected);
        const probe_values = allocator.alloc(f32, cols_max) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(probe_values);
        const probe = allocator.alloc(u8, @as(usize, cols_max) * bf16_bytes) catch
            return BindError.OutOfMemory;
        errdefer allocator.free(probe);
        const host = cuda_context.PinnedHostBuffer.allocate(bytes_max) catch
            return BindError.Driver;
        errdefer host.free();
        fillProbe(probe, probe_values);
        const scratch = ProbeScratch{
            .device = measured,
            .oracle = expected,
            .probe = probe,
            .probe_values = probe_values,
            .host = host,
        };
        assert(scratch.device.len == values_max);
        assert(scratch.probe.len == @as(usize, cols_max) * bf16_bytes);
        return scratch;
    }

    fn deinit(self: *ProbeScratch) void {
        assert(self.device.len > 0);
        assert(self.probe.len > 0);

        const allocator = std.heap.page_allocator;
        self.host.free();
        allocator.free(self.probe);
        allocator.free(self.probe_values);
        allocator.free(self.oracle);
        allocator.free(self.device);
    }
};

/// The probe row every matrix reads: a deterministic BF16 pattern built from the
/// column index alone, so the same column is the same value for every width and
/// two runs of the probe compare the same numbers. `values` is the same row
/// widened, which is what the oracle contracts against — the probe's only
/// rounding happens once, here, where the dtype asks for it.
fn fillProbe(bytes: []u8, values: []f32) void {
    assert(bytes.len % bf16_bytes == 0);
    assert(values.len * bf16_bytes == bytes.len);

    for (values, 0..) |*value, index| {
        const step: u32 = @intCast(index % 89);
        const magnitude = (@as(f32, @floatFromInt(step)) - 44.0) / 89.0;
        const word = roundBf16(magnitude);
        const at = index * bf16_bytes;
        std.mem.writeInt(u16, bytes[at..][0..2], word, .little);
        value.* = exec.bf16ToF32(word);
    }
    assert(values.len * bf16_bytes == bytes.len);
}

/// One f32 as a BF16 bit pattern, truncated toward zero: the probe's rounding,
/// applied once and widened back, so no value the kernel reads is
/// unrepresentable in the dtype the checkpoint stores.
fn roundBf16(value: f32) u16 {
    assert(@sizeOf(f32) == 4);
    assert(@sizeOf(u16) == 2);

    const bits: u32 = @bitCast(value);
    const word: u16 = @intCast(bits >> 16);
    assert(@sizeOf(u16) == 2);
    return word;
}

/// Relative RMS of `measured` against `oracle`: the honest metric, because it
/// keeps the scale a cosine throws away.
fn relativeRms(measured: []const f32, oracle: []const f32) f64 {
    assert(measured.len == oracle.len);
    assert(measured.len > 0);

    var squared_error: f64 = 0;
    var reference: f64 = 0;
    for (measured, oracle) |value, expected| {
        const delta = @as(f64, value) - @as(f64, expected);
        squared_error += delta * delta;
        reference += @as(f64, expected) * @as(f64, expected);
    }
    if (reference == 0) {
        return if (squared_error == 0) 0 else std.math.inf(f64);
    } else {
        assert(reference > 0);
    }
    return @sqrt(squared_error / reference);
}

/// Copies this rank's columns of a `[tokens][hidden]` block output into a
/// compact `[tokens][rows]` buffer.
fn compactBlockColumns(
    source: []const f32,
    out: []f32,
    tokens: u32,
    hidden: usize,
    first_row: u32,
    rows: usize,
) !void {
    assert(tokens > 0);
    assert(first_row + rows <= hidden);
    assert(source.len >= @as(usize, tokens) * hidden);
    assert(out.len >= @as(usize, tokens) * rows);

    for (0..tokens) |token| {
        @memcpy(
            out[token * rows ..][0..rows],
            source[token * hidden + first_row ..][0..rows],
        );
    }
}

/// Copies this rank's columns of a multi-stream residual into a compact
/// `[tokens][streams][rows]` buffer.
fn copyRankColumns(
    source: []const f32,
    out: []f32,
    tokens: u32,
    hidden: usize,
    streams: usize,
    first_row: u32,
    rows: usize,
) !void {
    assert(tokens > 0);
    assert(first_row + rows <= hidden);
    assert(source.len >= @as(usize, tokens) * streams * hidden);
    assert(out.len >= @as(usize, tokens) * streams * rows);

    for (0..tokens) |token| {
        for (0..streams) |stream| {
            @memcpy(
                out[(token * streams + stream) * rows ..][0..rows],
                source[(token * streams + stream) * hidden + first_row ..][0..rows],
            );
        }
    }
}

/// Turns the compact rank-column copy into the measured increment: the residual
/// after the injection minus the residual before it.
fn subtractRankColumns(
    compact: []f32,
    before: []const f32,
    tokens: u32,
    hidden: usize,
    streams: usize,
    first_row: u32,
    rows: usize,
) void {
    assert(tokens > 0);
    assert(before.len >= @as(usize, tokens) * streams * hidden);
    assert(compact.len >= @as(usize, tokens) * streams * rows);

    for (0..tokens) |token| {
        for (0..streams) |stream| {
            for (0..rows) |column| {
                const at = (token * streams + stream) * rows + column;
                compact[at] -= before[
                    (token * streams + stream) * hidden +
                        first_row + column
                ];
            }
        }
    }
}

/// Relative RMS over this rank's columns (`rank == true`) or over the ones it
/// does not own (`rank == false`) of a multi-stream residual.
fn columnRms(
    measured: []const f32,
    oracle: []const f32,
    tokens: u32,
    hidden: usize,
    streams: usize,
    first_row: u32,
    rows: usize,
    rank: bool,
) f64 {
    assert(tokens > 0);
    assert(measured.len == oracle.len);
    assert(measured.len >= @as(usize, tokens) * streams * hidden);
    assert(first_row + rows <= hidden);

    var squared_error: f64 = 0;
    var reference: f64 = 0;
    for (0..tokens) |token| {
        for (0..streams) |stream| {
            const base = (token * streams + stream) * hidden;
            var column: usize = 0;
            while (column < hidden) : (column += 1) {
                const mine = column >= first_row and column < first_row + rows;
                if (mine == rank) {
                    const delta = @as(f64, measured[base + column]) -
                        @as(f64, oracle[base + column]);
                    squared_error += delta * delta;
                    reference += @as(f64, oracle[base + column]) *
                        @as(f64, oracle[base + column]);
                } else {
                    assert(mine != rank);
                }
            }
        }
    }
    if (reference == 0) {
        return if (squared_error == 0) 0 else std.math.inf(f64);
    } else {
        assert(reference > 0);
    }
    return @sqrt(squared_error / reference);
}

/// Whether every value is finite — the one acceptance the issue can gate on at
/// this stage, because there is no golden token id for this checkpoint.
fn allFinite(values: []const f32) bool {
    assert(values.len > 0);
    assert(@sizeOf(f32) == 4);

    for (values) |value| {
        if (!std.math.isFinite(value)) {
            return false;
        } else {
            assert(std.math.isFinite(value));
        }
    }
    return true;
}

/// The f32 oracle for one matrix row: the checkpoint's own BF16 bytes, widened,
/// dotted with the probe row in ascending column order.
fn dotRow(row: []const u8, x: []const f32) f32 {
    assert(x.len * bf16_bytes == row.len);
    assert(row.len > 0);

    var sum: f32 = 0;
    for (x, 0..) |value, index| {
        const at = index * bf16_bytes;
        const word = std.mem.readInt(u16, row[at..][0..2], .little);
        sum += exec.bf16ToF32(word) * value;
    }
    assert(x.len * bf16_bytes == row.len);
    return sum;
}

/// Maps the head's closed error set onto this module's, so a caller sees one
/// vocabulary of refusals.
fn headError(err: anyerror) BindError {
    assert(@sizeOf(@TypeOf(err)) > 0);
    assert(@sizeOf(BindError) > 0);

    return switch (err) {
        error.IdOutOfRange => BindError.OutOfRange,
        error.Shape => BindError.WrongShape,
        error.Device => BindError.Driver,
        error.NotLoaded => BindError.MissingTensor,
        error.LayersNotWired => BindError.MissingTensor,
        error.LayerNotCached => BindError.OutOfRange,
        error.PleNotOpen => BindError.MissingTensor,
        error.StateArenaFull => BindError.NoArena,
        else => BindError.Kernel,
    };
}

test "a slot's mode is the only thing that decides how its bytes are read" {
    // The non-vacuity of the typed weight view (I-093): lifting
    // `BindError.WrongDtype` with a correct view must not delete the refusal
    // for a wrong one. A raw extent is BF16 words and a converted one is E4M3
    // codes plus scales; each constructor refuses the other's slot, and the tag
    // `weightViewOf` returns follows the extent rather than a caller's belief.
    //
    // No device: these two functions only compute byte ranges inside the
    // arena, which is why an invented pointer is enough here.
    const arena: cuda_context.DeviceBuffer = .{
        .pointer = 0x1_0000_0000,
        .bytes = 1 << 20,
    };
    const raw = fakeExtent(.q_proj, 0, 16, 0, 4096);
    var converted = fakeExtent(.q_proj, 0, 16, 0, 4096);
    converted.mode = .e4m3;
    converted.slot_bytes = 16 * 16 + 16 * @sizeOf(f32);
    const elements: u64 = 16 * 16;

    // The raw slot: a BF16 view of exactly its matrix, and no E4M3 view.
    const bf16 = try weightViewOf(arena, raw, 16, 16);
    try std.testing.expect(bf16 == .bf16);
    bf16.check();
    try std.testing.expectEqual(elements * bf16_bytes, bf16.slotBytes());
    if (fp8ViewOf(arena, raw, 16, 16)) |_| {
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expectEqual(BindError.WrongDtype, err);
    }

    // The converted slot: the E4M3 view, whose two ranges are the extent's own
    // halves, and a BF16 read of it is a refusal. That refusal is what I-092
    // measured as the only thing standing between the switch and a
    // plausible-garbage forward.
    const fp8 = try weightViewOf(arena, converted, 16, 16);
    try std.testing.expect(fp8 == .fp8);
    fp8.check();
    try std.testing.expectEqual(
        elements + 16 * @sizeOf(f32),
        fp8.slotBytes(),
    );
    try std.testing.expectEqual(converted.slot, fp8.fp8.codes.pointer - arena.pointer);
    try std.testing.expectEqual(
        converted.slot + elements,
        fp8.fp8.scales.pointer - arena.pointer,
    );
    if (bf16ViewOf(arena, converted, 16, 16)) |_| {
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expectEqual(BindError.WrongDtype, err);
    }

    // And the tag, not a second lookup, is what a launch reads: the BF16 block
    // of a BF16 weight carries no scales, and the E4M3 one does.
    const words = bf16.block(0, 16);
    try std.testing.expectEqual(exec.BlockKind.bf16, words.kind);
    try std.testing.expectEqual(@as(cuda_driver.DevicePtr, 0), words.scales);
    const codes = fp8.block(0, 16);
    try std.testing.expectEqual(exec.BlockKind.e4m3, codes.kind);
    try std.testing.expectEqual(fp8.fp8.scales.pointer, codes.scales);
    try std.testing.expectEqual(elements, codes.weightBuffer().bytes);
    try std.testing.expectEqual(elements * bf16_bytes, words.weightBuffer().bytes);
}

test "a converted head names a band instead of refusing the cluster" {
    // I-106. `connect` used to refuse a converted `lm_head` by name, which made
    // every expert-parallel run BF16-dense and left its exposed-fetch saving
    // unmeasurable against the FP8 default. `headBandData` answers the question
    // `connect` actually asks - which buffer does this rank's band live in - and
    // it answers it for both dtypes, so there is no dtype to refuse. The E4M3
    // band is `rows * cols` codes followed by one f32 scale per row, which is
    // the per-row payload-plus-scale geometry the band has to name; a band that
    // named the scales instead of the codes would move the wrong bytes with the
    // right size, which is why the offset is asserted and not just the tag.
    //
    // No device: `headBandData` copies two words out of the view, so invented
    // pointers are enough here (same argument as the slot-mode test above).
    const rows: u32 = 38_016;
    const cols: u32 = 2_560;
    const elements: u64 = @as(u64, rows) * cols;
    const scales: u64 = @as(u64, rows) * @sizeOf(f32);
    const codes_at: cuda_driver.DevicePtr = 0x1_0000_0000;
    const bf16 = exec.Weight{ .bf16 = .{
        .data = .{ .pointer = codes_at, .bytes = elements * bf16_bytes },
        .rows = rows,
        .cols = cols,
    } };
    const fp8 = exec.Weight{ .fp8 = .{
        .codes = .{ .pointer = codes_at, .bytes = elements },
        .scales = .{ .pointer = codes_at + elements, .bytes = scales },
        .rows = rows,
        .cols = cols,
    } };

    bf16.check();
    const bf16_band = headBandData(bf16);
    try std.testing.expectEqual(codes_at, bf16_band.pointer);
    try std.testing.expectEqual(elements * bf16_bytes, bf16_band.bytes);

    fp8.check();
    const fp8_band = headBandData(fp8);
    // The payload, not the scales: a gather that named the scale words would
    // move `rows` f32 instead of `rows * cols` codes and still look plausible.
    try std.testing.expectEqual(codes_at, fp8_band.pointer);
    try std.testing.expectEqual(elements, fp8_band.bytes);
    // The scales sit after the codes in the same slot, so a converted band is
    // `rows * cols` codes followed by one f32 per row - the per-row geometry a
    // tag-only gather would get wrong.
    try std.testing.expectEqual(
        fp8.slotBytes(),
        fp8_band.bytes + scales,
    );
    try std.testing.expectEqual(
        codes_at + elements,
        fp8.fp8.scales.pointer,
    );
}

/// True when one walk visit and one extent describe the same bytes.
fn sameVisit(item: shard.Item, extent: shard.Extent) bool {
    assert(item.rows > 0);
    assert(extent.rows > 0);

    if (extent.role != item.role or extent.layer != item.layer) {
        return false;
    } else {
        assert(extent.role == item.role);
    }
    if (extent.first_row != item.first_row or extent.rows != item.rows) {
        return false;
    } else {
        assert(extent.rows == item.rows);
    }
    if (extent.slab != item.slab) {
        return false;
    } else {
        assert(extent.slab == item.slab);
    }
    assert(extent.ref.byte_len == item.ref.byte_len);
    return extent.ref.file_offset == item.ref.file_offset;
}

/// Prints the two visits that disagreed, so a stop names the tensor.
fn reportVisit(item: shard.Item, extent: shard.Extent, index: u64) void {
    assert(index < std.math.maxInt(u32));
    assert(item.rows > 0);

    std.debug.print(
        "loaded: walk says {s} layer {any} rows {d} at file offset {d}; " ++
            "extent {d} says {s} layer {any} rows {d} at {d}\n",
        .{
            @tagName(item.role),
            item.layer,
            item.rows,
            item.ref.file_offset,
            index,
            @tagName(extent.role),
            extent.layer,
            extent.rows,
            extent.ref.file_offset,
        },
    );
}

/// Binds one tensor's dtype and full shape against the checkpoint's own header,
/// so a matrix view can never be built for the wrong dtype.
fn checkTensor(ref: manifest.TensorRef, rows: u32, cols: u32) !void {
    assert(rows > 0);
    assert(cols > 0);

    if (ref.dtype != .bf16) {
        return BindError.WrongDtype;
    } else {
        assert(ref.dtype == .bf16);
    }
    if (ref.dims.rank != 2 or ref.dims.values[0] != rows or
        ref.dims.values[1] != cols)
    {
        return BindError.WrongShape;
    } else {
        assert(ref.dims.values[1] == cols);
    }
    if (ref.byte_len != bytesFor(rows, cols)) {
        return BindError.WrongShape;
    } else {
        assert(ref.byte_len == bytesFor(rows, cols));
    }
}

/// The loader's copy instructions must be the walk's extents, position for
/// position: same source byte range, same destination slot.
fn verifyCopies(
    extents: []const shard.Extent,
    copies: []const device.Extent,
) !void {
    assert(extents.len > 0);
    assert(extents.len <= std.math.maxInt(u32));

    if (copies.len != extents.len) {
        std.debug.print(
            "loaded: the loader issued {d} copies, the walk named {d}\n",
            .{ copies.len, extents.len },
        );
        return BindError.CopyMismatch;
    } else {
        assert(copies.len == extents.len);
    }
    for (extents, copies, 0..) |extent, copy, index| {
        const row_bytes = shard.rowBytes(extent.ref);
        const source = extent.ref.file_offset + extent.first_row * row_bytes;
        const bytes = extent.rows * row_bytes;
        if (copy.dst_offset != extent.slot or copy.src_offset != source or
            copy.len != bytes)
        {
            std.debug.print(
                "loaded: copy {d} wrote {d}+{d} from {d}; the walk says " ++
                    "{s} layer {any} slot {d}+{d} from {d}\n",
                .{
                    index,
                    copy.dst_offset,
                    copy.len,
                    copy.src_offset,
                    @tagName(extent.role),
                    extent.layer,
                    extent.slot,
                    bytes,
                    source,
                },
            );
            return BindError.CopyMismatch;
        } else {
            assert(copy.dst_offset == extent.slot);
        }
    }
}

/// A sub-view of the arena: `bytes` at `offset`, checked inside it and on the
/// 16-byte boundary every bf16 weight buffer must sit on.
fn viewOf(
    arena: cuda_context.DeviceBuffer,
    offset: u64,
    bytes: u64,
) cuda_context.DeviceBuffer {
    assert(bytes > 0);
    assert(offset % 16 == 0);

    if (offset + bytes > arena.bytes) {
        @panic("loaded: an extent lies outside the arena");
    } else {
        assert(offset + bytes <= arena.bytes);
    }
    const view: cuda_context.DeviceBuffer = .{
        .pointer = arena.pointer + offset,
        .bytes = bytes,
    };
    assert(view.bytes == bytes);
    return view;
}

/// The BF16 view of one **raw** extent: `rows * cols` BF16 words at the slot.
///
/// A converted extent's slot is E4M3 codes plus FP32 scales - half the
/// elements' bytes plus four per row - so a BF16 view over it would read one
/// tensor's codes as another tensor's weights and produce plausible garbage
/// rather than a failure. This is where that is refused, once, for every role
/// whose tensor the conversion's whitelist does not name; a whitelisted role
/// takes `fp8ViewOf` instead, through the extent's own mode.
fn bf16ViewOf(
    arena: cuda_context.DeviceBuffer,
    extent: shard.Extent,
    rows: u64,
    cols: u32,
) !exec.Bf16Matrix {
    assert(rows > 0);
    assert(cols > 0);
    assert(extent.rows == rows);

    if (extent.mode != .raw) {
        std.debug.print(
            "loaded: extent at slot {d} is converted; role {s} has no E4M3 " ++
                "view\n",
            .{ extent.slot, @tagName(extent.role) },
        );
        return BindError.WrongDtype;
    } else {
        assert(extent.mode == .raw);
    }
    if (rows > std.math.maxInt(u32)) {
        return BindError.WrongShape;
    } else {
        assert(rows <= std.math.maxInt(u32));
    }
    const bytes = extent.rows * shard.rowBytes(extent.ref);
    assert(bytes == rows * cols * bf16_bytes);
    return .{
        .data = viewOf(arena, extent.slot, bytes),
        .rows = @intCast(rows),
        .cols = cols,
    };
}

/// The E4M3 view of one **converted** extent: `rows * cols` codes at the slot,
/// then one FP32 scale per row, which is the order `copyConverted` writes and
/// the byte count the placement sized the slot from.
///
/// A raw extent is twice the codes' bytes, so the two layouts are
/// distinguishable by size alone: this refuses a raw extent, and
/// `bf16ViewOf` refuses a converted one. Neither reads the other's bytes.
fn fp8ViewOf(
    arena: cuda_context.DeviceBuffer,
    extent: shard.Extent,
    rows: u64,
    cols: u32,
) !exec.Fp8Matrix {
    assert(rows > 0);
    assert(cols > 0);
    assert(extent.rows == rows);

    if (extent.mode != .e4m3) {
        std.debug.print(
            "loaded: extent at slot {d} is not converted; role {s} has no " ++
                "BF16 view here\n",
            .{ extent.slot, @tagName(extent.role) },
        );
        return BindError.WrongDtype;
    } else {
        assert(extent.mode == .e4m3);
    }
    if (rows > std.math.maxInt(u32)) {
        return BindError.WrongShape;
    } else {
        assert(rows <= std.math.maxInt(u32));
    }
    const codes = rows * cols;
    const scales = rows * @sizeOf(f32);
    if (extent.slot_bytes != codes + scales) {
        std.debug.print(
            "loaded: converted extent at slot {d} holds {d} B; role {s} is " ++
                "{d} codes + {d} scales = {d} B\n",
            .{ extent.slot, extent.slot_bytes, @tagName(extent.role), codes, scales, codes + scales },
        );
        return BindError.WrongShape;
    } else {
        assert(extent.slot_bytes == codes + scales);
    }
    return .{
        .codes = viewOf(arena, extent.slot, codes),
        .scales = viewOf(arena, extent.slot + codes, scales),
        .rows = @intCast(rows),
        .cols = cols,
    };
}

/// The int8 block-scaled view of one **converted** extent: `rows * cols` codes
/// at the slot, then one FP32 scale per 32 contracted elements, which is the
/// order `copyConvertedQ8` writes and the byte count the placement sized the
/// slot from.
///
/// The layout is distinguishable from E4M3's by its scale count alone (`cols/32`
/// per row against one), and `fp8ViewOf` refuses a `.q8` extent and vice versa, so
/// neither reads the other's bytes.
fn q8ViewOf(
    arena: cuda_context.DeviceBuffer,
    extent: shard.Extent,
    rows: u64,
    cols: u32,
) !exec.Q8Matrix {
    assert(rows > 0);
    assert(cols > 0);
    assert(extent.rows == rows);

    if (extent.mode != .q8) {
        std.debug.print(
            "loaded: extent at slot {d} is not int8 block-scaled; role {s} has " ++
                "no such view\n",
            .{ extent.slot, @tagName(extent.role) },
        );
        return BindError.WrongDtype;
    } else {
        assert(extent.mode == .q8);
    }
    if (rows > std.math.maxInt(u32)) {
        return BindError.WrongShape;
    } else {
        assert(rows <= std.math.maxInt(u32));
    }
    const blocks: u64 = dense_int8.blocksPerRow(cols);
    const codes = rows * cols;
    // `dense_int8.scaleBytes`: an f32 scale a block in the shipped layout, an
    // f16 one under `INFERNO_Q8_SCALES_F16` - the same answer the placement
    // sized the slot from and the copy wrote.
    const scales = rows * blocks * dense_int8.scaleBytes();
    if (extent.slot_bytes != codes + scales) {
        std.debug.print(
            "loaded: int8 extent at slot {d} holds {d} B; role {s} is {d} codes " ++
                "+ {d} scales = {d} B\n",
            .{
                extent.slot,
                extent.slot_bytes,
                @tagName(extent.role),
                codes,
                scales,
                codes + scales,
            },
        );
        return BindError.WrongShape;
    } else {
        assert(extent.slot_bytes == codes + scales);
    }
    return .{
        .codes = viewOf(arena, extent.slot, codes),
        .scales = viewOf(arena, extent.slot + codes, scales),
        .rows = @intCast(rows),
        .cols = cols,
    };
}

/// The **hc8** view of one converted extent: `rows * cols` codes at the slot,
/// then one **fp16** scale per 32 contracted elements, which is the order
/// `copyConvertedHc8` writes and the byte count the placement sized the slot
/// from.
///
/// The layout is distinguishable from q8's by its scale count alone (two bytes
/// a block against four), and each view refuses the other's extent mode, so
/// neither reads the other's bytes.
fn hc8ViewOf(
    arena: cuda_context.DeviceBuffer,
    extent: shard.Extent,
    rows: u64,
    cols: u32,
) !exec.Hc8Matrix {
    assert(rows > 0);
    assert(cols > 0);
    assert(extent.rows == rows);

    if (extent.mode != .hc8) {
        std.debug.print(
            "loaded: extent at slot {d} is not hc8; role {s} has no such " ++
                "view\n",
            .{ extent.slot, @tagName(extent.role) },
        );
        return BindError.WrongDtype;
    } else {
        assert(extent.mode == .hc8);
    }
    if (rows > std.math.maxInt(u32)) {
        return BindError.WrongShape;
    } else {
        assert(rows <= std.math.maxInt(u32));
    }
    const blocks: u64 = hyper_hc8.blocksPerRow(cols);
    const codes = rows * cols;
    const scales = rows * blocks * hyper_hc8.scale_bytes;
    if (extent.slot_bytes != codes + scales) {
        std.debug.print(
            "loaded: hc8 extent at slot {d} holds {d} B; role {s} is {d} codes " ++
                "+ {d} fp16 scales = {d} B\n",
            .{
                extent.slot,
                extent.slot_bytes,
                @tagName(extent.role),
                codes,
                scales,
                codes + scales,
            },
        );
        return BindError.WrongShape;
    } else {
        assert(extent.slot_bytes == codes + scales);
    }
    return .{
        .codes = viewOf(arena, extent.slot, codes),
        .scales = viewOf(arena, extent.slot + codes, scales),
        .rows = @intCast(rows),
        .cols = cols,
    };
}

/// The hyper-mix view of one extent: BF16 words for a raw slot, hc8 codes and
/// fp16 scales for a converted one. The dense conversions (E4M3, Q8_0) name no
/// hyper mix matrix, so a slot holding one is refused rather than read.
fn hcMixViewOf(
    arena: cuda_context.DeviceBuffer,
    extent: shard.Extent,
    rows: u64,
    cols: u32,
) !exec.HcMix {
    assert(rows > 0);
    assert(cols > 0);

    return switch (extent.mode) {
        .raw => .{ .bf16 = try bf16ViewOf(arena, extent, rows, cols) },
        .hc8 => .{ .hc8 = try hc8ViewOf(arena, extent, rows, cols) },
        .e4m3, .q8 => BindError.WrongDtype,
    };
}

/// The typed view of one extent: which dtype a slot holds is the mode the
/// loader filled it in, so the tag and the bytes cannot disagree.
fn weightViewOf(
    arena: cuda_context.DeviceBuffer,
    extent: shard.Extent,
    rows: u64,
    cols: u32,
) !exec.Weight {
    assert(rows > 0);
    assert(cols > 0);

    return switch (extent.mode) {
        .raw => .{ .bf16 = try bf16ViewOf(arena, extent, rows, cols) },
        .e4m3 => .{ .fp8 = try fp8ViewOf(arena, extent, rows, cols) },
        .q8 => .{ .q8 = try q8ViewOf(arena, extent, rows, cols) },
        .hc8 => .{ .hc8 = try hc8ViewOf(arena, extent, rows, cols) },
    };
}

/// The buffer a rank's head band lives in, **whatever the head's dtype**.
///
/// The loaded head gather moves f32 logits rows (`state.logits`), so this names
/// the band only for `Cluster.head_slice`: the fixture path writes a rank's f32
/// band into that buffer, and the loaded path never reads it. Total over
/// `exec.Weight` on purpose - an E4M3 band is `rows * cols` codes followed by
/// one f32 scale per row (`Fp8Matrix`), and a gather over it must have
/// something to name rather than a dtype to refuse.
fn headBandData(head: exec.Weight) cuda_context.DeviceBuffer {
    assert(head.rows() > 0);
    assert(head.cols() > 0);

    return switch (head) {
        .bf16 => |matrix| matrix.data,
        .fp8 => |matrix| matrix.codes,
        .q8 => |matrix| matrix.codes,
        .hc8 => |matrix| matrix.codes,
    };
}

/// This rank's vocabulary band of the whole-table head, in the layout the head
/// is in: rows `[first, first + count)` of a BF16 table, or the same rows'
/// codes and their scales.
fn sliceHead(head: exec.Weight, first: u32, count: u32) exec.Weight {
    assert(count > 0);
    assert(first + count <= head.rows());

    const cols: u64 = head.cols();
    const at: u64 = first;
    const words: u64 = count;
    return switch (head) {
        .bf16 => |matrix| .{ .bf16 = .{
            .data = viewOf(
                matrix.data,
                at * cols * bf16_bytes,
                words * cols * bf16_bytes,
            ),
            .rows = count,
            .cols = matrix.cols,
        } },
        .fp8 => |matrix| .{ .fp8 = .{
            .codes = viewOf(matrix.codes, at * cols, words * cols),
            .scales = viewOf(
                matrix.scales,
                at * @sizeOf(f32),
                words * @sizeOf(f32),
            ),
            .rows = count,
            .cols = matrix.cols,
        } },
        .q8 => |matrix| .{
            .q8 = .{
                .codes = viewOf(matrix.codes, at * cols, words * cols),
                // One scale per 32 contracted elements: a row slice's scale offset
                // is its first row times the blocks per row, not its first row -
                // at the width the running layout stores a scale.
                .scales = viewOf(
                    matrix.scales,
                    at * matrix.blocks() * dense_int8.scaleBytes(),
                    words * matrix.blocks() * dense_int8.scaleBytes(),
                ),
                .rows = count,
                .cols = matrix.cols,
            },
        },
        .hc8 => |matrix| .{
            .hc8 = .{
                .codes = viewOf(matrix.codes, at * cols, words * cols),
                .scales = viewOf(
                    matrix.scales,
                    at * matrix.blocks() * hyper_hc8.scale_bytes,
                    words * matrix.blocks() * hyper_hc8.scale_bytes,
                ),
                .rows = count,
                .cols = matrix.cols,
            },
        },
    };
}

/// Makes the arena's context current, so every call below names one device.
fn setCurrent(session: *device.Session) !void {
    assert(session.arena != null);
    assert(session.device_index < 64);

    session.context.set_current() catch return BindError.Driver;
    const current = session.context.is_current() catch return BindError.Driver;
    if (!current) {
        return BindError.NotCurrent;
    } else {
        assert(current);
    }
}

// --- the loaded sequence ----------------------------------------------------

/// Sequences open at once, summed over every loaded model. A loaded model's
/// KV arena and GDN recurrence are one sequence's, so a second open on the
/// same model is refused by name (`Model.sequence_open`) rather than sharing
/// `[0, p)`. **One per rank**, because a four-rank deployment holds four models
/// in one process — a layer split's ranks walk one token together — and each of
/// them holds its own sequence for that token.
const sequences_max: u32 = placement.rank_count;

/// Issuances before a cell is reused. A pointer handle cannot remove the ABA
/// hazard past this many reopenings while a caller holds the old pointer; the
/// count is stated rather than pretended away, as in `handles.zig`.
const sequence_cells_max: u32 = 64;

/// A cell that is not any slot's newest issuance.
const no_sequence_cell: u32 = std.math.maxInt(u32);

/// What one issuance owns: the model whose state it holds and the position
/// `p` whose KV rows `[0, p)` are this sequence's.
const SequenceSlot = struct {
    model: ?*Model = null,
    generation: u32 = 0,
    cell: u32 = no_sequence_cell,
    /// The next token's absolute position: rows `[0, position)` are written.
    position: u32 = 0,
    /// Rows `[0, kv_rows_valid)` this sequence may let a forward read: its own
    /// forwards' rows plus whatever `kv_import` restored. **The import guard**:
    /// an import that skips a gap and a checkpoint restore past the valid rows
    /// are both refused by name, so "nothing reads an evicted block's rows
    /// without an import" is a refusal rather than a stale-key answer. Its
    /// honest limit: a row written by a diverged run is indistinguishable from
    /// an imported one here — the prefix, not the row, is the caller's contract.
    kv_rows_valid: u32 = 0,
};

/// The caller-visible handle: one cell of a static pool. Only these two numbers
/// cross the C ABI; `sequenceCell` range-checks the address, and the numbers
/// must be the slot's newest issuance, so a closed, forged or reused handle is
/// refused before any model is dereferenced.
pub const Sequence = extern struct {
    slot: u32,
    generation: u32,
};

var sequence_slots: [sequences_max]SequenceSlot =
    [_]SequenceSlot{.{}} ** sequences_max;
var sequence_cells: [sequence_cells_max]Sequence =
    [_]Sequence{.{ .slot = no_sequence_cell, .generation = 0 }} **
    sequence_cells_max;
var sequence_next_cell: u32 = 0;

/// Guards the sequence pool's bookkeeping. A four-rank deployment's ranks open
/// their sequences on four threads, and "find a free slot and claim it" has to
/// be one step: two ranks that both read a free slot would otherwise share it,
/// each one's close resetting the other's model. It also keeps the cell
/// issuance (`sequence_next_cell`) and the slot's generation one arithmetic.
var sequence_pool_mutex: std.Thread.Mutex = .{};

/// The cell index `handle` names, or null when the address is outside the pool,
/// misaligned, or no longer the slot's newest issuance. Reads two fields of a
/// cell inside the static pool and nothing else, so a forged pointer is a
/// refusal rather than a load.
fn sequenceCell(handle: *const Sequence) ?u32 {
    const base = @intFromPtr(&sequence_cells[0]);
    const bytes = @sizeOf([sequence_cells_max]Sequence);
    const address = @intFromPtr(handle);
    if (address < base or address >= base + bytes) {
        return null;
    } else {
        assert(address >= base and address < base + bytes);
    }
    const offset = address - base;
    if (offset % @sizeOf(Sequence) != 0) {
        return null;
    } else {
        assert(offset % @sizeOf(Sequence) == 0);
    }
    const index: u32 = @intCast(offset / @sizeOf(Sequence));
    sequence_pool_mutex.lock();
    defer sequence_pool_mutex.unlock();
    const cell = sequence_cells[index];
    if (cell.slot >= sequences_max) {
        return null;
    } else {
        assert(cell.slot < sequences_max);
    }
    const slot = sequence_slots[cell.slot];
    if (slot.cell != index or slot.generation != cell.generation) {
        return null;
    } else {
        assert(slot.cell == index);
    }
    return index;
}

/// The slot a live handle names. A cell the pool issued but whose model has
/// since closed answers `ModelClosed`; one the pool has moved past answers
/// `StaleSequence`.
fn liveSequence(handle: *const Sequence) !*SequenceSlot {
    const index = sequenceCell(handle) orelse return BindError.StaleSequence;
    const cell = sequence_cells[index];
    const slot = &sequence_slots[cell.slot];
    if (slot.model == null) {
        return BindError.ModelClosed;
    } else {
        assert(slot.model != null);
    }
    return slot;
}

/// The first slot no model owns, or null when every slot is in use.
///
/// The caller holds `sequence_pool_mutex`.
fn freeSequenceSlot() ?u32 {
    for (&sequence_slots, 0..) |slot, index| {
        if (slot.model == null) {
            return @intCast(index);
        }
    }
    return null;
}

/// Claims a free slot for `self` and returns its index: the scan and the claim
/// are one step under the pool lock, so two rank threads cannot claim the same
/// slot.
fn claimSequenceSlot(self: *Model) ?u32 {
    assert(self.rank < shard.rank_count);
    sequence_pool_mutex.lock();
    defer sequence_pool_mutex.unlock();
    const index = freeSequenceSlot() orelse return null;
    const slot = &sequence_slots[index];
    slot.model = self;
    slot.cell = no_sequence_cell;
    slot.position = 0;
    slot.kv_rows_valid = 0;
    assert(slot.model == self);
    return index;
}

/// Returns the slot a failed open claimed, under the same lock
/// `claimSequenceSlot` took.
fn releaseSequenceSlot(slot_index: u32) void {
    assert(slot_index < sequences_max);
    sequence_pool_mutex.lock();
    defer sequence_pool_mutex.unlock();
    const slot = &sequence_slots[slot_index];
    slot.model = null;
    slot.cell = no_sequence_cell;
    slot.position = 0;
    slot.kv_rows_valid = 0;
}

/// Issues the next cell for `slot_index`, bumping both generations so every
/// older cell for that slot stops resolving.
fn issueSequenceCell(slot_index: u32) *Sequence {
    assert(slot_index < sequences_max);
    assert(sequence_cells_max > 0);
    sequence_pool_mutex.lock();
    defer sequence_pool_mutex.unlock();
    const index: u32 = sequence_next_cell % sequence_cells_max;
    sequence_next_cell +%= 1;
    const slot = &sequence_slots[slot_index];
    slot.generation +%= 1;
    const cell = &sequence_cells[index];
    cell.slot = slot_index;
    cell.generation = slot.generation;
    slot.cell = index;
    assert(cell.slot == slot_index);
    return cell;
}

/// Orphans every sequence this model owns: its cells keep their numbers so a
/// late `step` answers `ModelClosed` rather than `StaleSequence`, but no cell
/// resolves to a live model after `deinit` returns.
fn orphanSequences(self: *Model) void {
    assert(self.session.arena != null);
    sequence_pool_mutex.lock();
    defer sequence_pool_mutex.unlock();
    for (&sequence_slots) |*slot| {
        if (slot.model == self) {
            slot.model = null;
            slot.position = 0;
        }
    }
    self.sequence_open = false;
}

/// `row`'s f32 row of `width` values inside a `[tokens, width]` buffer. The
/// offset is `width * 4` and need not be 16-byte aligned (a vocabulary need not
/// be a multiple of four), so this is deliberately not `viewOf`.
/// Floats one D2H chunk of the MTP dump holds: the 10,240-wide stream of this
/// checkpoint is one chunk, and a 16-row prompt prefill ten.
const dump_staging_f32: usize = 16384;

/// One write of a dump record's bytes, as a named refusal rather than a panic.
fn appendDumpBytes(file: *std.fs.File, bytes: []const u8) !void {
    assert(bytes.len > 0);
    assert(file.handle >= 0);

    file.writeAll(bytes) catch |err| {
        std.debug.print("loaded: mtp dump write: {s}\n", .{@errorName(err)});
        return BindError.Driver;
    };
}

fn rowView(
    buffer: cuda_context.DeviceBuffer,
    row: u32,
    width: u32,
) cuda_context.DeviceBuffer {
    assert(width > 0);
    assert(buffer.bytes > 0);

    const row_bytes = @as(u64, width) * @sizeOf(f32);
    assert(buffer.bytes % row_bytes == 0);
    if (row >= buffer.bytes / row_bytes) {
        @panic("loaded: a logits row lies outside its buffer");
    } else {
        assert(row < buffer.bytes / row_bytes);
    }
    const offset = @as(u64, row) * row_bytes;
    const view: cuda_context.DeviceBuffer = .{
        .pointer = buffer.pointer + offset,
        .bytes = row_bytes,
    };
    assert(view.bytes == row_bytes);
    return view;
}

// --- the C ABI --------------------------------------------------------------

/// Opens the real checkpoint's model on one rank: `plan` is the session
/// `inferno_plan_open` built (manifest plus the walk's extents), `session` the
/// device session `inferno_load_open` built and the loader filled.
///
/// `copies` are the loader's copy instructions, in the walk's order.
pub export fn inferno_model_open_loaded(
    plan: ?*const load_api.Session,
    session: ?*device.Session,
    rank: u32,
    copies: ?[*]const device.Extent,
    count: u64,
    out: ?*?*Model,
) i32 {
    const target = out orelse return code_invalid_argument;
    target.* = null;
    const plan_session = plan orelse return code_invalid_argument;
    const device_session = session orelse return code_invalid_argument;
    const records = copies orelse return code_invalid_argument;
    if (count == 0 or count > std.math.maxInt(u32)) {
        return code_out_of_range;
    } else {
        assert(count > 0);
    }
    if (rank >= shard.rank_count) {
        return code_out_of_range;
    } else {
        assert(rank < shard.rank_count);
    }
    const handle = std.heap.page_allocator.create(Model) catch
        return code_refused;
    handle.open(
        plan_session,
        device_session,
        rank,
        records[0..@intCast(count)],
    ) catch |err| {
        std.debug.print(
            "inferno_model_open_loaded: {s}\n",
            .{@errorName(err)},
        );
        std.heap.page_allocator.destroy(handle);
        return codeFor(err);
    };
    target.* = handle;
    assert(target.* != null);
    return code_ok;
}

/// Frees a model from `inferno_model_open_loaded`. A null handle is a no-op.
pub export fn inferno_model_close_loaded(model: ?*Model) void {
    const self = model orelse return;
    self.deinit();
    std.heap.page_allocator.destroy(self);
}

/// Joins a rank's loaded model to its peers: `peers[r]` is rank `r`'s model.
///
/// Every model must already be open over the same checkpoint, and the call is
/// made once per rank after all opens. It sets the loaded forward's cluster,
/// narrows `lm_head` to this rank's vocabulary band and enables the peer
/// access the head gather needs. Returns the same codes as the other loaded
/// entry points.
pub export fn inferno_model_connect_loaded(
    model: ?*Model,
    peers: ?[*]const *Model,
    count: u32,
) i32 {
    const self = model orelse return code_invalid_argument;
    const list = peers orelse return code_invalid_argument;
    if (count != placement.rank_count) return code_invalid_argument;
    var handles: [placement.rank_count]*Model = undefined;
    for (0..count) |index| {
        handles[index] = list[index];
    }
    self.connect(handles[0..]) catch |err| {
        std.debug.print(
            "inferno_model_connect_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Opens the loaded model's **one** sequence: voids the caches, prefills `ids`
/// in chunks of the plan's token bound, and writes the prompt's last logits row
/// into `out_logits` (`capacity` bytes, refused when short). The handle owns
/// the KV rows `[0, position)`, the GDN recurrence and the mRoPE position until
/// `inferno_model_sequence_close_loaded`.
///
pub export fn inferno_model_sequence_open_loaded(
    model: ?*Model,
    ids: ?[*]const u32,
    count: u32,
    out_logits: ?[*]f32,
    capacity: u64,
    report: ?*SequenceOpenReport,
    out: ?*?*Sequence,
) i32 {
    const target = out orelse return code_invalid_argument;
    target.* = null;
    const self = model orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    if (count == 0) {
        return code_empty_prompt;
    } else {
        assert(count > 0);
    }
    const vocab_bytes = @as(u64, self.vocab) * @sizeOf(f32);
    if (out_logits) |logits| {
        if (capacity < vocab_bytes) {
            return code_out_of_range;
        } else {
            assert(capacity >= vocab_bytes);
        }
        const values: []f32 = logits[0..@intCast(self.vocab)];
        target.* = self.openSequence(
            source[0..@intCast(count)],
            values,
            summary,
        ) catch |err| {
            std.debug.print(
                "inferno_model_sequence_open_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    } else {
        target.* = self.openSequence(
            source[0..@intCast(count)],
            null,
            summary,
        ) catch |err| {
            std.debug.print(
                "inferno_model_sequence_open_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    }
    return code_ok;
}

/// Appends `token` at the sequence's position `p`, attends over `[0, p]`, and
/// writes the logits of that row into `out_logits` (`capacity` bytes, refused
/// when short; a null buffer leaves them on the device and the report still
/// carries the argmax).
pub export fn inferno_model_sequence_step_loaded(
    sequence: ?*Sequence,
    token: u32,
    out_logits: ?[*]f32,
    capacity: u64,
    report: ?*SequenceStepReport,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    const vocab_bytes = @as(u64, self.vocab) * @sizeOf(f32);
    if (out_logits) |logits| {
        if (capacity < vocab_bytes) {
            return code_out_of_range;
        } else {
            assert(capacity >= vocab_bytes);
        }
        const values: []f32 = logits[0..@intCast(self.vocab)];
        summary.* = self.stepSequence(slot, token, values) catch |err| {
            std.debug.print(
                "inferno_model_sequence_step_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    } else {
        summary.* = self.stepSequence(slot, token, null) catch |err| {
            std.debug.print(
                "inferno_model_sequence_step_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    }
    return code_ok;
}

/// Verifies `count` ids (`1`..=`k + 1`: the `k + 1` rows of 2..9 a round, or
/// one row for the re-append of a rejected round) in **one** forward of the
/// open sequence and writes the device's argmax of each row into `out_tokens`.
///
/// The verify half of a speculative round, and nothing else: the ids are
/// appended at the sequence's position, the one forward runs (the decode form,
/// because `INFERNO_MTP_K` raised the row bound), and every rank learns every
/// row's id from the banded head's own per-row reduce. The accept rule lives in
/// Rust (`host/src/engine/speculate.rs`); a rejection is undone by the
/// snapshot/restore pair below.
///
/// `out_logits` (`count * vocab` floats, a `capacity` in bytes refused when
/// short) is the sampled round's half: the banded head gathers every verified
/// row whole and the tail rank — the only copy the host reads — downloads each
/// row, which is what the target distributions `p` are computed from
/// (`host/src/engine/sampled.rs`). A null buffer leaves them on the device.
pub export fn inferno_model_sequence_verify_loaded(
    sequence: ?*Sequence,
    ids: ?[*]const u32,
    count: u32,
    out_tokens: ?[*]u32,
    out_logits: ?[*]f32,
    capacity: u64,
    report: ?*SequenceVerifyReport,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const target = out_tokens orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    if (count == 0) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    const wanted = @as(u64, count) * self.vocab * @sizeOf(f32);
    if (out_logits) |logits| {
        if (capacity < wanted) {
            return code_out_of_range;
        } else {
            assert(capacity >= wanted);
        }
        const values: []f32 = logits[0..@intCast(@as(u64, count) * self.vocab)];
        summary.* = self.verifySequence(
            slot,
            source[0..@intCast(count)],
            target[0..@intCast(count)],
            values,
        ) catch |err| {
            std.debug.print(
                "inferno_model_sequence_verify_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    } else {
        summary.* = self.verifySequence(
            slot,
            source[0..@intCast(count)],
            target[0..@intCast(count)],
            null,
        ) catch |err| {
            std.debug.print(
                "inferno_model_sequence_verify_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    }
    return code_ok;
}

/// Seeds the draft module from `state.hyper` row `hidden_row` of the open
/// sequence's last forward and puts the draft KV cursor at `draft_position`.
/// Only the rank that holds the module acts; the call is safe on every rank.
pub export fn inferno_model_sequence_draft_seed_loaded(
    sequence: ?*Sequence,
    hidden_row: u32,
    draft_position: u32,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    self.seedDraft(slot, hidden_row, draft_position) catch |err| {
        std.debug.print(
            "inferno_model_sequence_draft_seed_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// One MTP draft step: the module's arithmetic on the tail and the four-rank
/// band rendezvous over its sample row. Every rank calls it with the same
/// `token`; every rank receives the same reduced id.
///
/// `out_logits` (`vocab` floats, a `capacity` in bytes refused when short) asks
/// for the drafter's sample row itself — a sampled round's proposal
/// distribution `q` — which runs the band's gather and downloads the row on the
/// tail rank; a null buffer leaves it on the device.
pub export fn inferno_model_sequence_draft_loaded(
    sequence: ?*Sequence,
    token: u32,
    out_token: ?*u32,
    out_logits: ?[*]f32,
    capacity: u64,
    report: ?*SequenceDraftReport,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const target = out_token orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    const wanted = @as(u64, self.vocab) * @sizeOf(f32);
    if (out_logits) |logits| {
        if (capacity < wanted) {
            return code_out_of_range;
        } else {
            assert(capacity >= wanted);
        }
        const values: []f32 = logits[0..@intCast(self.vocab)];
        summary.* = self.draftStep(slot, token, target, values) catch |err| {
            std.debug.print(
                "inferno_model_sequence_draft_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    } else {
        summary.* = self.draftStep(slot, token, target, null) catch |err| {
            std.debug.print(
                "inferno_model_sequence_draft_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    }
    return code_ok;
}

/// One MTP draft step's **module pass alone**: the chain's hidden advances and
/// the sample row is written, but the four-rank band rendezvous is skipped and
/// no id comes back. A round's first step is this call — its id would predict
/// the `pending` token the round already holds, so the band would buy nothing.
pub export fn inferno_model_sequence_draft_advance_loaded(
    sequence: ?*Sequence,
    token: u32,
    report: ?*SequenceDraftReport,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    summary.* = self.draftStep(slot, token, null, null) catch |err| {
        std.debug.print(
            "inferno_model_sequence_draft_advance_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Restores the open sequence to the state after row `row` of the last verify:
/// the reject-free rollback. The per-row points the verify wrote replace the
/// Gated DeltaNet recurrence, the conv rings and the n-gram stream, and the
/// logical position becomes the verify's start plus `row + 1`. No forward runs.
pub export fn inferno_model_sequence_restore_row_loaded(
    sequence: ?*Sequence,
    row: u32,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    self.restoreRow(slot, row) catch |err| {
        std.debug.print(
            "inferno_model_sequence_restore_row_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Writes a 64-bit digest of the open sequence's recurrent state and logical
/// position into `out`. The rollback gate's instrument, not a hot path: it
/// copies the recurrent state to the host.
pub export fn inferno_model_sequence_digest_loaded(
    sequence: ?*Sequence,
    out: ?*u64,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    target.* = self.sequenceDigest(slot) catch |err| {
        std.debug.print(
            "inferno_model_sequence_digest_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Closes a sequence and returns the model to its start-of-sequence state. The
/// handle stops resolving; a second close is `code_stale_sequence`.
pub export fn inferno_model_sequence_close_loaded(sequence: ?*Sequence) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const index = sequenceCell(handle) orelse return code_stale_sequence;
    const cell = sequence_cells[index];
    const slot = &sequence_slots[cell.slot];
    const self = slot.model orelse return code_model_closed;
    // Invalidate first: a reset that fails afterwards must not leave a live
    // sequence whose caches were half voided. The slot fields move under the
    // pool lock, the same one `claimSequenceSlot` claims under, so a peer rank's
    // concurrent open cannot see this slot half released.
    self.releaseVerifyRowPoints();
    self.releaseRoutePoints();
    sequence_pool_mutex.lock();
    slot.cell = no_sequence_cell;
    slot.position = 0;
    slot.kv_rows_valid = 0;
    slot.model = null;
    self.sequence_open = false;
    sequence_pool_mutex.unlock();
    self.resetState() catch |err| {
        std.debug.print(
            "inferno_model_sequence_close_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Appends `count` ids at the open sequence's position — the prefix cache's
/// **tail re-prefill** — in chunks of the plan's token bound, and fills
/// `report` exactly as `inferno_model_sequence_open_loaded` does: `tokens` is
/// the count appended, `chunks` the forwards it took, `position` the
/// sequence's first free row after it, `next_token` the argmax of its last row.
///
/// A hit restores the deepest checkpoint at or below its boundary and
/// re-prefills the tail from it; the cold path's prompt prefill and this are
/// one loop (`Model.prefillIds`), so a restored-then-appended suffix is the
/// code the cold run executed.
///
/// `out_logits` is the last row's logits (`vocab` floats, a short buffer
/// refused rather than truncated); a null buffer leaves them on the device and
/// the report still carries the argmax.
pub export fn inferno_model_sequence_append_loaded(
    sequence: ?*Sequence,
    ids: ?[*]const u32,
    count: u32,
    out_logits: ?[*]f32,
    capacity: u64,
    report: ?*SequenceOpenReport,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    if (count == 0) {
        return code_out_of_range;
    } else {
        assert(count > 0);
    }
    const vocab_bytes = @as(u64, self.vocab) * @sizeOf(f32);
    if (out_logits) |logits| {
        if (capacity < vocab_bytes) {
            return code_out_of_range;
        } else {
            assert(capacity >= vocab_bytes);
        }
        const values: []f32 = logits[0..@intCast(self.vocab)];
        self.appendSequence(
            slot,
            source[0..@intCast(count)],
            values,
            summary,
        ) catch |err| {
            std.debug.print(
                "inferno_model_sequence_append_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    } else {
        self.appendSequence(
            slot,
            source[0..@intCast(count)],
            null,
            summary,
        ) catch |err| {
            std.debug.print(
                "inferno_model_sequence_append_loaded: {s}\n",
                .{@errorName(err)},
            );
            return codeFor(err);
        };
    }
    return code_ok;
}

/// Issues a block checkpoint over the open sequence: takes one of the shadow
/// sets the plan reserved (`INFERNO_CHECKPOINTS`) and returns the handle that
/// owns it until `inferno_model_sequence_checkpoint_release_loaded`.
///
/// Allocates no device memory — the reserve was taken at sequence open, before
/// the prompt's forward opened the expert tier — so this call cannot fail for
/// room. It fails when the deployment reserved none and when every reserved set
/// is already issued, both with `code_checkpoint_unavailable`.
pub export fn inferno_model_sequence_checkpoint_create_loaded(
    sequence: ?*Sequence,
    out: ?*?*checkpoint.Checkpoint,
) i32 {
    const target = out orelse return code_invalid_argument;
    target.* = null;
    const handle = sequence orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    const point = self.createSequenceCheckpoint(slot) catch |err| {
        std.debug.print(
            "inferno_model_sequence_checkpoint_create_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    target.* = point;
    return code_ok;
}

/// Captures the sequence's recurrent state into the checkpoint's shadow set:
/// the Gated DeltaNet recurrence of every linear layer this rank owns, the PLE
/// conv ring, the n-gram stream and the logical position — **not** the KV rows,
/// which are position-addressed and are `kv_export`'s. `report` carries the
/// captured position and the bytes the shadows occupy on this rank.
pub export fn inferno_model_sequence_checkpoint_capture_loaded(
    checkpoint_handle: ?*checkpoint.Checkpoint,
    sequence: ?*Sequence,
    report: ?*checkpoint.Report,
) i32 {
    const point = checkpoint_handle orelse return code_invalid_argument;
    const handle = sequence orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    summary.* = self.captureSequenceCheckpoint(slot, point) catch |err| {
        std.debug.print(
            "inferno_model_sequence_checkpoint_capture_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Restores the checkpoint into the open sequence and rewinds its position to
/// the captured one. `report` carries that position and the shadow bytes.
///
/// The rows below the rewind point must be this sequence's own or imported:
/// the restore is refused with `code_kv_rows_not_valid` when the checkpoint is
/// past the rows the sequence has written or imported, so **import first, then
/// restore**. The rows a diverged run wrote past the point stay in the arena
/// and are unread until the ordinary append overwrites them.
pub export fn inferno_model_sequence_checkpoint_restore_loaded(
    checkpoint_handle: ?*checkpoint.Checkpoint,
    sequence: ?*Sequence,
    report: ?*checkpoint.Report,
) i32 {
    const point = checkpoint_handle orelse return code_invalid_argument;
    const handle = sequence orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    summary.* = self.restoreSequenceCheckpoint(slot, point) catch |err| {
        std.debug.print(
            "inferno_model_sequence_checkpoint_restore_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Releases a checkpoint: its shadow set returns to the model's reserve for the
/// next capture and the handle stops resolving. Idempotent — a stale handle
/// releases nothing, as `close` on a stale sequence does.
pub export fn inferno_model_sequence_checkpoint_release_loaded(
    checkpoint_handle: ?*checkpoint.Checkpoint,
) i32 {
    const point = checkpoint_handle orelse return code_invalid_argument;
    checkpoint.release(point);
    return code_ok;
}

/// Copies rows `[first, first+count)` of every indexed layer's `key`, `value`,
/// `index_keys` and `index_pooled` on this rank into `host`: the parked KV
/// block, bit for bit.
///
/// `capacity` must be **exactly** the bytes one range of that size holds —
/// `BlockBytes.block_bytes` for a whole block, and refused rather than
/// truncated. `rows_ratio` is the granularity: `first` and `count` are
/// multiples of it, and the rows must be the sequence's own prefix
/// (`first + count <= position`), so a block past the position is refused
/// rather than banked from bytes no forward produced.
pub export fn inferno_model_sequence_kv_export_loaded(
    sequence: ?*Sequence,
    first: u32,
    count: u32,
    host: ?[*]u8,
    capacity: u64,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const target = host orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    if (capacity > std.math.maxInt(usize)) {
        return code_out_of_range;
    } else {
        assert(capacity <= std.math.maxInt(usize));
    }
    const buffer = target[0..@intCast(capacity)];
    self.exportKvRows(slot, first, count, buffer) catch |err| {
        std.debug.print(
            "inferno_model_sequence_kv_export_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// The mirror: writes `host`'s bytes into rows `[first, first+count)` of every
/// indexed layer's caches on this rank.
///
/// **The import must be contiguous with the rows already valid**: `first` may
/// not be past the sequence's valid rows, so an import extends a prefix and
/// never leaves a hole the next forward would read. A range that splits a
/// pooled indexer block, or a capacity that is not exactly the bytes the range
/// holds, is `code_out_of_range`.
pub export fn inferno_model_sequence_kv_import_loaded(
    sequence: ?*Sequence,
    first: u32,
    count: u32,
    host: ?[*]const u8,
    capacity: u64,
) i32 {
    const handle = sequence orelse return code_invalid_argument;
    const source = host orelse return code_invalid_argument;
    const slot = liveSequence(handle) catch |err| return codeFor(err);
    const self = slot.model orelse return code_model_closed;
    if (capacity > std.math.maxInt(usize)) {
        return code_out_of_range;
    } else {
        assert(capacity <= std.math.maxInt(usize));
    }
    const buffer = source[0..@intCast(capacity)];
    self.importKvRows(slot, first, count, buffer) catch |err| {
        std.debug.print(
            "inferno_model_sequence_kv_import_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// What one block of KV + indexer rows costs on this rank, and the granularity
/// an export or import of it accepts. **Rust must not re-derive a size**: the
/// answer is 7,104 B a token a rank (KV 6,144 + indexer 960) on the shipped
/// 14/12/10/12 split, so a 2,048-token block is 13.9 MiB here.
pub export fn inferno_model_block_bytes_loaded(
    model: ?*Model,
    block_tokens: u32,
    out: ?*BlockBytes,
) i32 {
    const self = model orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    if (block_tokens == 0) {
        return code_out_of_range;
    } else {
        assert(block_tokens > 0);
    }
    target.* = self.kvBlock(block_tokens) catch |err| {
        std.debug.print(
            "inferno_model_block_bytes_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// How many block-checkpoint shadow sets this deployment reserved: the plan's
/// own count (`INFERNO_CHECKPOINTS`), i.e. the most handles this model can
/// issue at once and the length the prefix cache's checkpoint ladder may be.
///
/// Zero is a deployment that reserved none: every `checkpoint_create` answers
/// `code_checkpoint_unavailable`, which is the refusal a caller reads instead of
/// a `driver_out_of_memory` half way up a session.
pub export fn inferno_model_checkpoints_loaded(
    model: ?*Model,
    out: ?*u32,
) i32 {
    const self = model orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    const shards = self.plan.shards orelse return code_refused;
    if (self.rank >= shard.rank_count) {
        return code_out_of_range;
    } else {
        assert(self.rank < shard.rank_count);
    }
    target.* = shards.ranks[self.rank].placement.checkpoints;
    return code_ok;
}

/// Runs the head over `count` token ids and writes `[count][rows]` f32 logits.
/// `capacity` is bytes; a short buffer is refused, never truncated.
pub export fn inferno_model_logits_loaded(
    model: ?*Model,
    ids: ?[*]const u32,
    count: u32,
    out: ?[*]f32,
    capacity: u64,
    stats: ?*Stats,
) i32 {
    const self = model orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    const summary = stats orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const head = self.head orelse return code_refused;
    if (count == 0) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    const values: u64 = @as(u64, count) * head.rows();
    if (capacity < values * @sizeOf(f32)) {
        return code_out_of_range;
    } else {
        assert(capacity >= values * @sizeOf(f32));
    }
    const f32_count: usize = @intCast(values);
    self.runHead(source[0..count], target[0..f32_count], summary) catch |err| {
        std.debug.print(
            "inferno_model_logits_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Probes one staged decoder layer against the fp32 oracle and writes one
/// `TensorReport` per tensor it bound, in the walk's order. `capacity` is bytes;
/// a short buffer is refused, never truncated.
pub export fn inferno_model_layer_probe_loaded(
    model: ?*Model,
    layer: u32,
    out: ?[*]TensorReport,
    capacity: u64,
    count: ?*u32,
    elapsed_ns: ?*u64,
) i32 {
    const self = model orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    const written = count orelse return code_invalid_argument;
    const elapsed = elapsed_ns orelse return code_invalid_argument;
    written.* = 0;
    elapsed.* = 0;
    if (self.layer_count == 0) {
        return code_refused;
    } else {
        assert(self.layer_count > 0);
    }
    const room: u64 = capacity / @sizeOf(TensorReport);
    if (room == 0 or room > std.math.maxInt(u32)) {
        return code_out_of_range;
    } else {
        assert(room > 0);
    }
    var timer = std.time.Timer.start() catch return code_device;
    const records = self.probeLayer(
        layer,
        target[0..@intCast(room)],
    ) catch |err| {
        std.debug.print(
            "inferno_model_layer_probe_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    elapsed.* = timer.read();
    written.* = records;
    assert(written.* > 0);
    return code_ok;
}

/// The width of one staged GDN block's output on this rank: the rows of
/// `out_proj` the rank holds. The caller sizes its buffer from this instead of
/// deriving `hidden / ranks` itself.
pub export fn inferno_model_block_rows_loaded(
    model: ?*Model,
    layer: u32,
    rows: ?*u32,
    first_row: ?*u32,
) i32 {
    const self = model orelse return code_invalid_argument;
    const width = rows orelse return code_invalid_argument;
    const start = first_row orelse return code_invalid_argument;
    width.* = 0;
    start.* = 0;
    const bound = self.blockRows(layer) catch |err| {
        return codeFor(err);
    };
    var first: u32 = 0;
    for (self.layer_tensors[0..self.layer_count]) |tensor| {
        if (tensor.layer == layer and tensor.kind == .out_proj) {
            first = @intCast(tensor.first_row);
        } else {
            assert(tensor.layer != layer or tensor.kind != .out_proj);
        }
    }
    width.* = bound;
    start.* = first;
    assert(width.* > 0);
    return code_ok;
}

/// Runs one staged GatedDeltaNet block over `count` token ids and writes
/// `[count][rows]` f32, this rank's `out_proj` rows, plus the block's report:
/// finite, and its relative RMS against the fp32 oracle over the same bytes.
/// `capacity` is bytes; a short buffer is refused, never truncated.
pub export fn inferno_model_run_gdn_block_loaded(
    model: ?*Model,
    layer: u32,
    ids: ?[*]const u32,
    count: u32,
    out: ?[*]f32,
    capacity: u64,
    report: ?*BlockReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    if (count == 0) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    const rows = self.blockRows(layer) catch |err| {
        return codeFor(err);
    };
    const values: u64 = @as(u64, count) * rows;
    if (capacity < values * @sizeOf(f32)) {
        return code_out_of_range;
    } else {
        assert(capacity >= values * @sizeOf(f32));
    }
    self.runGdnBlock(
        layer,
        source[0..count],
        target[0..@intCast(values)],
        summary,
    ) catch |err| {
        std.debug.print(
            "inferno_model_run_gdn_block_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Zeroes one staged GDN block's caches: two runs of the same ids from the
/// same start are the determinism check.
pub export fn inferno_model_reset_gdn_block_loaded(
    model: ?*Model,
    layer: u32,
) i32 {
    const self = model orelse return code_invalid_argument;
    self.resetGdnBlock(layer) catch |err| {
        std.debug.print(
            "inferno_model_reset_gdn_block_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs one staged indexed-attention layer's block over `count` token ids and
/// returns a digest of its output and the per-row KV selection: two runs from a
/// reset cache must agree bit for bit. A value the block wrote that is not
/// finite is a refusal, so a caller gates on the digest and on getting one.
pub export fn inferno_model_run_attention_loaded(
    model: ?*Model,
    layer: u32,
    ids: ?[*]const u32,
    count: u32,
    digest: ?*u64,
) i32 {
    const self = model orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const fold = digest orelse return code_invalid_argument;
    if (count == 0) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    self.runAttentionBlock(layer, source[0..count], fold) catch |err| {
        std.debug.print(
            "inferno_model_run_attention_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs one staged indexed-attention layer's block over `count` token ids and
/// reports every phase against `ref/attention.zig` over the same widened bytes,
/// plus the per-row KV selection agreement. Reported, never gated (plan.md 7e).
pub export fn inferno_model_measure_attention_loaded(
    model: ?*Model,
    layer: u32,
    ids: ?[*]const u32,
    count: u32,
    report: ?*AttentionReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    if (count == 0) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    self.measureAttention(layer, source[0..count], summary) catch |err| {
        std.debug.print(
            "inferno_model_measure_attention_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Zeroes one staged indexed-attention block's caches: two runs of the same ids
/// from the same start are the determinism check.
pub export fn inferno_model_reset_attention_loaded(
    model: ?*Model,
    layer: u32,
) i32 {
    const self = model orelse return code_invalid_argument;
    self.resetAttentionBlock(layer) catch |err| {
        std.debug.print(
            "inferno_model_reset_attention_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs the phases around a staged layer's block and reports each against its
/// fp32 oracle: hyperMix (attention and MLP), the injection, the router and the
/// shared expert. Layer 0's block is the same call's middle.
pub export fn inferno_model_run_phases_loaded(
    model: ?*Model,
    layer: u32,
    ids: ?[*]const u32,
    count: u32,
    report: ?*PhaseReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    if (count == 0) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    self.runPhases(layer, source[0..count], summary) catch |err| {
        std.debug.print(
            "inferno_model_run_phases_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs the real PLE layer's block — the forward's own — and reports each phase
/// against `ref/ple.zig` over the same widened bytes: the ids, the gather, the
/// two projections, the gate, the normed conv input, the conv, the ring buffer
/// and the block output.
pub export fn inferno_model_ple_loaded(
    model: ?*Model,
    layer: u32,
    ids: ?[*]const u32,
    count: u32,
    report: ?*PleReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    if (count == 0 or count > routed_tokens_max) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    self.measurePle(layer, source[0..count], summary) catch |err| {
        std.debug.print(
            "inferno_model_ple_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs the forward's final mixer over `ids`'s embedding row and reports it
/// against `ref/hc.zig`: the model's last hyper-connection block, with no
/// injection weights, on the checkpoint's own bf16 bytes.
pub export fn inferno_model_mixer_loaded(
    model: ?*Model,
    ids: ?[*]const u32,
    count: u32,
    report: ?*MixerReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    if (count == 0 or count > self.exec_model.state.tokens_max) {
        // The state's bound, not the platform's: `measureMixer` runs the
        // mixer's own buffers over the same tokens and asserts this bound.
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    self.measureMixer(source[0..count], summary) catch |err| {
        std.debug.print(
            "inferno_model_mixer_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs the **one forward's** decoder-layer walk over layer 0 and measures each
/// phase of that run, then the layer total against `ref/layer.forward` over the
/// same widened bytes. The layer's number is this rank's columns; the columns
/// the peer gather would supply are reported apart (`peer_rel_rms`).
pub export fn inferno_model_layer_total_loaded(
    model: ?*Model,
    layer: u32,
    ids: ?[*]const u32,
    count: u32,
    report: ?*LayerTotalReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    if (count == 0 or count > routed_tokens_max) {
        // `measureLayerTotal` reports one relative RMS per routed token and
        // asserts the same bound; a wider list is refused here rather than
        // asserted there (I-118).
        return code_out_of_range;
    } else {
        assert(count > 0);
    }
    self.measureLayerTotal(layer, source[0..count], summary) catch |err| {
        std.debug.print(
            "inferno_model_layer_total_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs layer 0's routed MoE block through the all-512 expert tier and reports
/// the per-tensor and combined relative RMS against `ref/moe.zig`, plus where
/// each selected expert lived (hot arena slab or cold fetch).
pub export fn inferno_model_run_moe_loaded(
    model: ?*Model,
    layer: u32,
    ids: ?[*]const u32,
    count: u32,
    report: ?*MoeReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    if (count == 0 or count > routed_tokens_max) {
        // `runMoeRouted` reports one relative RMS per routed token and asserts
        // the same bound; a wider list is refused here rather than asserted
        // there (I-118).
        return code_out_of_range;
    } else {
        assert(count > 0);
    }
    self.runMoeRouted(layer, source[0..count], summary) catch |err| {
        std.debug.print(
            "inferno_model_run_moe_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Assembles one cold expert's slab image from the checkpoint mapping and
/// proves it is the checkpoint's bytes in the slab layout, by dequantising it
/// twice (image offsets vs each tensor's own bytes).
pub export fn inferno_model_cold_slab_loaded(
    model: ?*Model,
    layer: u32,
    expert: u32,
    report: ?*ColdSlabReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    setCurrentFor(self) catch return code_device;
    self.coldSlabProbe(layer, expert, summary) catch |err| {
        std.debug.print(
            "inferno_model_cold_slab_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Returns a loaded model to its start-of-sequence state, so the next forward
/// at token zero starts where a first forward would.
pub export fn inferno_model_reset_loaded(model: ?*Model) i32 {
    const self = model orelse return code_invalid_argument;
    self.reset() catch |err| {
        std.debug.print(
            "inferno_model_reset_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs ONE forward over `count` token ids and reports the next-token argmax,
/// the per-layer finiteness mask, the wall time and the tier's cold-fetch cost.
pub export fn inferno_model_forward_loaded(
    model: ?*Model,
    ids: ?[*]const u32,
    count: u32,
    report: ?*ForwardReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    if (count == 0 or count > self.exec_model.chunk_tokens) {
        return code_out_of_range;
    } else {
        assert(count > 0);
        // The chunk cannot exceed the array the forward converts the ids into:
        // `forwardBounds` refuses a plan chunk above
        // `placement.chunk_tokens_max()`, and `token_bound_max` *is* that.
        assert(self.exec_model.chunk_tokens <= token_bound_max);
    }
    setCurrentFor(self) catch return code_device;
    self.runForwardLoaded(source[0..count], summary, false) catch |err| {
        std.debug.print(
            "inferno_model_forward_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Runs ONE forward over `count` ids — the same forward
/// `inferno_model_forward_loaded` runs, not a second chain — and copies every
/// row's logits, so a caller can compare a whole short context against a
/// published reference instead of one argmax. `out` is `[count][vocab]` f32,
/// row-major; `capacity` is bytes and a short buffer is refused, never
/// truncated.
///
/// **Every row of a chunk wider than the logits window arrives in bands.**
/// `state.logits` holds `forward_arena.logits_rows` rows, so a forward of
/// `count` > that is copied `logits_rows` rows at a time: `rerunHeadBand`
/// recomputes one window of the head over the forward's own final activations
/// and this copies it out before the next window overwrites the arena. It is
/// the same launch `forwardHeadBf16` makes for the chunk's last window — a
/// teacher-forced caller over 512 ids therefore runs **one** forward instead of
/// eight, which is the whole cost of a KLD check — and it changes no VRAM and
/// no arithmetic per row (`host/tests/real_head_bands.rs` holds that by byte).
///
/// **A layer split makes this call a four-rank rendezvous.** The head's rows are
/// a vocabulary band on each rank there, so the full row is the four bands
/// gathered (`exec.zig`'s `forwardHeadBandSplit` with `gather_logits`) and every
/// stage has to make the call: a rank that asked alone would wait at the head
/// cluster's barrier and fail with the barrier's timeout. Every rank answers the
/// same row, because every rank gathers the same four bands.
pub export fn inferno_model_forward_logits_loaded(
    model: ?*Model,
    ids: ?[*]const u32,
    count: u32,
    out: ?[*]f32,
    capacity: u64,
    report: ?*ForwardReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const logits_out = out orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    // **The banded surface is the walk's, not the chunk's.** Every band re-reads
    // the head over the forward's own final `stream_bf16`, which holds one walk's
    // rows: a chunk wider than the walk has already overwritten the earlier
    // slices, so a caller is refused rather than handed another slice's rows.
    if (count == 0 or count > self.exec_model.state.tokens_max) {
        return code_out_of_range;
    } else {
        assert(count > 0);
        assert(count <= self.exec_model.state.tokens_max);
    }
    const values: u64 = @as(u64, count) * self.vocab;
    if (capacity < values * @sizeOf(f32)) {
        return code_out_of_range;
    } else {
        assert(capacity >= values * @sizeOf(f32));
    }
    // The logits are the head's. **A layer split's head is a band on every
    // rank**, so this call is made on all four of them together: the forward
    // gathers the four bands into each rank's own row (`gather_logits`) and
    // every rank answers the same row. A rank with no head at all has nothing to
    // give and is refused by code (`DESIGN-layer-split.md` §2.2).
    if (self.head == null) return code_refused;
    setCurrentFor(self) catch return code_device;
    self.runForwardLoaded(source[0..count], summary, true) catch |err| {
        std.debug.print(
            "inferno_model_forward_logits_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    const vocab: usize = self.vocab;
    if (count <= forward_arena.logits_rows) {
        self.exec_model.state.downloadF32(
            &self.exec_model.state.logits,
            logits_out[0..@intCast(values)],
        ) catch return code_device;
    } else {
        var first: u32 = 0;
        while (first < count) {
            const band: u32 = @min(count - first, forward_arena.logits_rows);
            self.exec_model.rerunHeadBand(first, band) catch |err| {
                std.debug.print(
                    "inferno_model_forward_logits_loaded band {d}: {s}\n",
                    .{ first, @errorName(err) },
                );
                return codeFor(err);
            };
            const window: cuda_context.DeviceBuffer = .{
                .pointer = self.exec_model.state.logits.pointer,
                .bytes = @as(u64, band) * vocab * @sizeOf(f32),
            };
            assert(window.bytes <= self.exec_model.state.logits.bytes);
            const from: usize = @intCast(first);
            const to: usize = @intCast(first + band);
            self.exec_model.state.downloadF32(
                &window,
                logits_out[from * vocab ..][0 .. (to - from) * vocab],
            ) catch return code_device;
            first += band;
        }
    }
    return code_ok;
}

/// Answers the three numbers a chunked prefill sizes itself from
/// (`PrefillLimits`). A caller that has them can walk a prompt longer than one
/// forward accepts by calling `inferno_model_forward_logits_loaded` once per
/// chunk of `chunk_tokens_max`: `State.length` is the absolute position, so the
/// caches, the mRoPE rows and the GDN recurrence continue across the calls, and
/// a chunk above `chunk_tokens` returns its rows in `chunk_tokens`-row bands
/// rather than being refused.
pub export fn inferno_model_prefill_limits_loaded(
    model: ?*Model,
    out: ?*PrefillLimits,
) i32 {
    const self = model orelse return code_invalid_argument;
    const limits = out orelse return code_invalid_argument;
    // The chunk a caller that wants **every** logits row may ask for: the
    // forward's own bound, capped by the head's window. `prefill_logits_at`
    // walks a prompt in chunks of this, which is what keeps a 2,048-position
    // quality run at `forward_arena.logits_rows` tokens per forward and states
    // that number with the result.
    limits.* = .{
        .chunk_tokens = @min(
            self.exec_model.chunk_tokens,
            forward_arena.logits_rows,
        ),
        .context_tokens = self.exec_model.state.arena_length,
        .vocab = self.vocab,
        .chunk_tokens_max = self.exec_model.chunk_tokens,
        .walk_tokens = self.exec_model.state.tokens_max,
    };
    if (limits.chunk_tokens == 0 or limits.context_tokens == 0 or
        limits.vocab == 0 or limits.chunk_tokens_max < limits.chunk_tokens)
    {
        return code_refused;
    } else {
        assert(limits.chunk_tokens > 0);
        assert(limits.vocab > 0);
    }
    return code_ok;
}

/// One window of the head over the **last forward's** final activations: rows
/// `[first, first+band)` of `stream_bf16`, written as `[band][vocab]` f32 — the
/// launch `inferno_model_forward_logits_loaded` makes per band, named so a test
/// can band one forward two ways and compare the bytes
/// (`host/tests/real_head_bands.rs`). The window is the arena's own
/// `logits_rows`, so `band` may not exceed `PrefillLimits.chunk_tokens`.
///
/// **A layer split makes this a four-rank rendezvous**, and only over the
/// window the last forward published: every rank holds a vocabulary band of
/// `lm_head` and re-reads its band over the rows its `stream_bf16` carries,
/// which the forward filled with the tail's window (`forwardHeadBandSplit`). A
/// rank that asked alone, or for rows outside that window, is refused by the
/// barrier's timeout or by `rerunHeadBand`'s window check.
pub export fn inferno_model_head_band_loaded(
    model: ?*Model,
    first: u32,
    band: u32,
    out: ?[*]f32,
    capacity: u64,
) i32 {
    const self = model orelse return code_invalid_argument;
    const logits_out = out orelse return code_invalid_argument;
    if (band == 0 or band > forward_arena.logits_rows) {
        return code_invalid_argument;
    } else {
        assert(band > 0 and band <= forward_arena.logits_rows);
    }
    if (first + band > self.exec_model.state.tokens_max) {
        return code_out_of_range;
    } else {
        assert(first + band <= self.exec_model.state.tokens_max);
    }
    const values: u64 = @as(u64, band) * self.vocab;
    if (capacity < values * @sizeOf(f32)) {
        return code_out_of_range;
    } else {
        assert(capacity >= values * @sizeOf(f32));
    }
    self.exec_model.rerunHeadBand(first, band) catch |err| {
        std.debug.print(
            "inferno_model_head_band_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    const window: cuda_context.DeviceBuffer = .{
        .pointer = self.exec_model.state.logits.pointer,
        .bytes = values * @sizeOf(f32),
    };
    assert(window.bytes <= self.exec_model.state.logits.bytes);
    self.exec_model.state.downloadF32(
        &window,
        logits_out[0..@intCast(values)],
    ) catch return code_device;
    return code_ok;
}

/// Resolves one (layer, expert) through the whole-model tier and reports the
/// bytes it served against the image the checkpoint holds for that pair.
pub export fn inferno_model_tier_slab_loaded(
    model: ?*Model,
    layer: u32,
    expert: u32,
    report: ?*TierSlabReport,
) i32 {
    const self = model orelse return code_invalid_argument;
    const summary = report orelse return code_invalid_argument;
    if (layer >= placement.layer_count) {
        return code_out_of_range;
    } else {
        assert(layer < placement.layer_count);
    }
    if (expert >= layer_expert_count) {
        return code_out_of_range;
    } else {
        assert(expert < layer_expert_count);
    }
    setCurrentFor(self) catch return code_device;
    self.tierSlabProbe(layer, expert, summary) catch |err| {
        std.debug.print(
            "inferno_model_tier_slab_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// Makes the model's device current for a call that may run kernels.
fn setCurrentFor(self: *Model) !void {
    assert(self.session.arena != null);
    assert(self.rank < shard.rank_count);

    try setCurrent(self.session);
}

/// The ABI's answer for one refusal: a code, never a panic.
/// A `model/snapshot.zig` failure becomes this module's own refusal: a restore
/// with nothing captured, or a capture taken from another layout or sequence,
/// is refused by name and never a partial copy.
fn snapshotError(err: anyerror) BindError {
    assert(err != error.NoError);
    assert(@sizeOf(BindError) <= @sizeOf(usize));

    std.debug.print("loaded: sequence snapshot: {s}\n", .{@errorName(err)});
    return BindError.SnapshotUnusable;
}

/// A `model/checkpoint.zig` failure becomes this module's own refusal.
///
/// Two answers only, because that is what a caller can act on: the handle is
/// dead (`StaleCheckpoint` — reopen or drop it), or this return point cannot
/// answer (`CheckpointUnavailable` — the plan reserved none, or nothing was
/// captured into the set it owns).
fn checkpointError(err: anyerror) BindError {
    assert(err != error.NoError);
    assert(@sizeOf(BindError) <= @sizeOf(usize));

    return switch (err) {
        error.StaleCheckpoint => BindError.StaleCheckpoint,
        error.NoCheckpointReserved,
        error.OutOfCheckpoints,
        error.NoSnapshot,
        error.CheckpointModelMismatch,
        => {
            std.debug.print(
                "loaded: block checkpoint: {s}\n",
                .{@errorName(err)},
            );
            return BindError.CheckpointUnavailable;
        },
        error.SequenceState => BindError.SequenceState,
        else => {
            std.debug.print(
                "loaded: block checkpoint: {s}\n",
                .{@errorName(err)},
            );
            return BindError.CheckpointUnavailable;
        },
    };
}

/// Bytes one row of an indexed layer's key or value cache holds:
/// `num_key_value_heads x head_dim`, two bytes an element (bf16 shipped, fp16
/// under `INFERNO_KV_FP16` — the width is the same either way).
///
/// The row width the carve spends (`state.attentionKeyBytes`) is this times the
/// arena; the parked block's layout reads rows at this stride, so the export
/// and the carve cannot disagree about where row `p` lives.
fn kvRowBytes(config: ref_fixtures.RefConfig) u64 {
    assert(config.num_key_value_heads > 0);
    assert(config.head_dim > 0);
    assert(bf16_bytes == 2);

    return @as(u64, config.num_key_value_heads) * config.head_dim * bf16_bytes;
}

/// Bytes one row of an indexed layer's indexer keys holds - and one **pooled**
/// indexer key, which has the same width and one row per `indexer_compress_ratio`
/// tokens. Both are bf16 under either KV arm, as `AttentionCache` documents.
fn indexRowBytes(config: ref_fixtures.RefConfig) u64 {
    assert(config.indexer_head_dim > 0);
    assert(bf16_bytes == 2);

    return @as(u64, config.indexer_head_dim) * bf16_bytes;
}

/// The indexed layers a state holds caches for, in ascending layer order: the
/// layers `copyKvRowsOf` covers, and the count `kvBlockOf` reports.
fn indexedLayersOf(model: *const exec.Model, buf: *[placement.layer_count]u32) []u32 {
    assert(model.state.layer_count > 0);
    assert(model.plan.layer_count > 0);

    const scope = model.state.scope;
    scope.check(model.config.num_hidden_layers);
    const owned = scope.layers(buf);
    assert(owned.len == model.state.layer_count);
    var kept: usize = 0;
    for (owned, 0..) |layer, index| {
        assert(index < @as(usize, placement.layer_count));
        if (model.state.layers[layer].attention != null) {
            assert(kept <= index);
            buf[kept] = layer;
            kept += 1;
        } else {
            assert(model.state.layers[layer].gdn != null);
        }
    }
    assert(kept <= owned.len);
    return buf[0..kept];
}

/// What one block of KV + indexer rows costs for one state, and the granularity
/// an export or import accepts. `Model.kvBlock` is this, over the model's own
/// forward.
fn kvBlockOf(model: *const exec.Model, block_tokens: u32) !BlockBytes {
    assert(model.config.vocab_size > 0);
    assert(block_tokens > 0);

    var buf: [placement.layer_count]u32 = undefined;
    const layers = indexedLayersOf(model, &buf);
    const config = model.config;
    const ratio = config.indexer_compress_ratio;
    assert(ratio > 0);
    const kv_row = kvRowBytes(config);
    const index_row = indexRowBytes(config);
    if (index_row % ratio != 0) {
        return BindError.WrongShape;
    } else {
        assert(index_row % ratio == 0);
    }
    const per_layer = 2 * kv_row + index_row + index_row / ratio;
    const per_token = @as(u64, layers.len) * per_layer;
    return .{
        .block_tokens = block_tokens,
        .rows_ratio = ratio,
        .bytes_per_token = per_token,
        .block_bytes = per_token * block_tokens,
        .indexed_layers = @intCast(layers.len),
        .padding = 0,
    };
}

/// The bytes `count` rows of an export or import move for one state, and the
/// range granularity those rows must respect.
fn kvRowsBytesOf(model: *const exec.Model, first: u32, count: u32) !u64 {
    assert(count > 0);

    var buf: [placement.layer_count]u32 = undefined;
    const layers = indexedLayersOf(model, &buf);
    const config = model.config;
    const ratio = config.indexer_compress_ratio;
    if (first % ratio != 0 or count % ratio != 0) {
        // A pooled indexer row covers `ratio` tokens, so a range that splits
        // one would need a read-modify-write of a block the cache does not
        // own. Refused by name rather than answered with a partial row.
        return BindError.OutOfRange;
    } else {
        assert(first % ratio == 0 and count % ratio == 0);
    }
    const kv_bytes = @as(u64, count) * kvRowBytes(config);
    const index_bytes = @as(u64, count) * indexRowBytes(config);
    const pooled_bytes = @as(u64, count / ratio) * indexRowBytes(config);
    const total = @as(u64, layers.len) * (2 * kv_bytes + index_bytes + pooled_bytes);
    assert(total > 0);
    return total;
}

/// One direction of the block copy: a range per table, per indexed layer.
fn copyKvRowsOf(
    model: *exec.Model,
    first: u32,
    count: u32,
    host: anytype,
    comptime to_host: bool,
    comptime site: state_module.CopySite,
) !void {
    assert(count > 0);
    assert(@intFromEnum(site) < state_module.copy_site_count);

    var buf: [placement.layer_count]u32 = undefined;
    const layers = indexedLayersOf(model, &buf);
    const config = model.config;
    const ratio = config.indexer_compress_ratio;
    const kv_row = kvRowBytes(config);
    const index_row = indexRowBytes(config);
    var cursor: u64 = 0;
    for (layers) |layer| {
        const cache = &model.state.layers[layer].attention.?;
        cursor = try copyKvRangeOf(model, &cache.key, first, count, kv_row, host, cursor, to_host, site);
        cursor = try copyKvRangeOf(model, &cache.value, first, count, kv_row, host, cursor, to_host, site);
        cursor = try copyKvRangeOf(model, &cache.index_keys, first, count, index_row, host, cursor, to_host, site);
        cursor = try copyKvRangeOf(model, &cache.index_pooled, first / ratio, count / ratio, index_row, host, cursor, to_host, site);
    }
    assert(cursor == @as(u64, host.len));
}

/// One table's row range, in the direction `to_host` names.
fn copyKvRangeOf(
    model: *exec.Model,
    buffer: *const cuda_context.DeviceBuffer,
    first: u32,
    count: u32,
    row_bytes: u64,
    host: anytype,
    cursor: u64,
    comptime to_host: bool,
    comptime site: state_module.CopySite,
) !u64 {
    assert(count > 0);
    assert(row_bytes > 0);

    const bytes = @as(u64, count) * row_bytes;
    const start = @as(u64, first) * row_bytes;
    const slice = host[@intCast(cursor)..][0..@intCast(bytes)];
    const range = state_module.view(buffer, start, bytes);
    if (to_host) {
        model.state.downloadRawAt(&range, slice, site) catch |err| {
            std.debug.print("loaded: kv export: {s}\n", .{@errorName(err)});
            return BindError.Driver;
        };
    } else {
        model.state.uploadRawAt(&range, slice, site) catch |err| {
            std.debug.print("loaded: kv import: {s}\n", .{@errorName(err)});
            return BindError.Driver;
        };
    }
    return cursor + bytes;
}

fn codeFor(err: anyerror) i32 {
    assert(err != error.NoError);
    assert(@sizeOf(i32) == 4);

    return switch (err) {
        BindError.OutOfRange => code_out_of_range,
        BindError.NotPlanned,
        BindError.NoArena,
        BindError.OutOfMemory,
        BindError.OutOfSequences,
        BindError.AlreadyConnected,
        BindError.NoPeer,
        BindError.ClusterInUse,
        => code_refused,
        BindError.StateNotReserved => code_state_not_reserved,
        BindError.PoolDoesNotFit => code_refused,
        BindError.OffsetMismatch,
        BindError.CopyMismatch,
        => code_offset_mismatch,
        BindError.MissingTensor => code_tensor,
        BindError.WrongDtype => code_tensor,
        BindError.WrongShape => code_tensor,
        BindError.NotCurrent => code_device,
        BindError.Kernel => code_device,
        BindError.Driver => code_device,
        BindError.SequenceOpen => code_sequence_open,
        BindError.StaleSequence => code_stale_sequence,
        BindError.ModelClosed => code_model_closed,
        BindError.EmptyPrompt => code_empty_prompt,
        BindError.SequenceState => code_sequence_state,
        BindError.SnapshotUnusable => code_refused,
        BindError.CheckpointUnavailable => code_checkpoint_unavailable,
        BindError.StaleCheckpoint => code_stale_checkpoint,
        BindError.KvRowsNotValid => code_kv_rows_not_valid,
        else => code_device,
    };
}

// --- tests ------------------------------------------------------------------

test "the copy check agrees on a matching list and refuses a shifted slot" {
    const extents = [_]shard.Extent{
        fakeExtent(.lm_head, 0, 4, 0, 16384),
        fakeExtent(.q_proj, 7, 8, 1024, 49152),
    };
    // row_bytes is 32: a fake `[rows, 16]` bf16 tensor.
    const copies = [_]device.Extent{
        .{ .src_offset = 16384, .dst_offset = 0, .len = 128, .dst_len = 128, .row_bytes = 0, .mode = 0 },
        .{ .src_offset = 49152, .dst_offset = 1024, .len = 256, .dst_len = 256, .row_bytes = 0, .mode = 0 },
    };
    try verifyCopies(extents[0..], copies[0..]);

    // One byte of destination drift is a finding, not a tolerance.
    const shifted = [_]device.Extent{
        copies[0],
        .{ .src_offset = copies[1].src_offset, .dst_offset = 1025, .len = 256, .dst_len = 256, .row_bytes = 0, .mode = 0 },
    };
    try std.testing.expectError(
        BindError.CopyMismatch,
        verifyCopies(extents[0..], shifted[0..]),
    );
    // A short copy: the byte total alone would not catch it.
    const short = [_]device.Extent{
        .{ .src_offset = copies[0].src_offset, .dst_offset = 0, .len = 64, .dst_len = 64, .row_bytes = 0, .mode = 0 },
        copies[1],
    };
    try std.testing.expectError(
        BindError.CopyMismatch,
        verifyCopies(extents[0..], short[0..]),
    );
    // A source range that names another tensor.
    const other = [_]device.Extent{
        .{ .src_offset = 8192, .dst_offset = 0, .len = 128, .dst_len = 128, .row_bytes = 0, .mode = 0 },
        copies[1],
    };
    try std.testing.expectError(
        BindError.CopyMismatch,
        verifyCopies(extents[0..], other[0..]),
    );
    // And a loader that copied every byte but one record.
    try std.testing.expectError(
        BindError.CopyMismatch,
        verifyCopies(extents[0..], copies[0..1]),
    );
}

/// The checkpoint's own geometry, field by field from its `config.json`
/// (`text_config`), so the sweep below runs on a machine with no 132 GB
/// checkpoint on disk; `config_bridge.loadReal` is used instead whenever the
/// checkpoint is there.
///
/// Nothing here is a second source of truth: every term the reservation is made
/// of is asserted against `mem/placement.zig`'s constants by
/// `State.initScoped` itself, so a field that drifts from the shipped
/// checkpoint's geometry fails on the first context rather than passing quietly.
fn shippedGeometry() ref_fixtures.RefConfig {
    var config = ref_fixtures.RefConfig{};
    config.hidden_size = 2_560;
    config.hc_count = 4;
    config.hc_lowrank = 320;
    config.num_hidden_layers = 48;
    config.vocab_size = 248_320;
    config.num_attention_heads = 24;
    config.num_key_value_heads = 2;
    config.head_dim = 256;
    config.attention_bias = false;
    config.linear_num_key_heads = 16;
    config.linear_num_value_heads = 48;
    config.linear_key_head_dim = 128;
    config.linear_value_head_dim = 128;
    config.linear_conv_kernel_dim = 4;
    config.num_experts = 512;
    config.num_experts_per_tok = 10;
    config.moe_intermediate_size = 640;
    config.shared_expert_intermediate_size = 640;
    config.norm_topk_prob = true;
    config.rms_norm_eps = 1e-6;
    config.eos_token_id = 248_044;
    config.max_position_embeddings = 262_144;
    config.rope_theta = 10_000_000;
    config.partial_rotary_factor = 0.25;
    config.mrope_section = .{ 11, 11, 10 };
    config.indexer_budget = 2_048;
    config.indexer_compress_ratio = 4;
    config.indexer_head_dim = 128;
    config.indexer_kv_heads = 1;
    config.indexer_n_heads = 4;
    config.ple_embed_dim = 2_560;
    config.ple_conv_kernel_size = 4;
    config.ngram_size = 3;
    config.heads_per_ngram = 8;
    config.ngram_vocab_size_base = 20_000_000;
    config.make_ngram_vocab_size_divisible_by = 128;
    config.split_ngram_parts = 128;
    config.seed = 1_234;
    config.output_gate_type = .sigmoid;
    // `full_attention_interval: 4`: every fourth layer is the indexed block.
    for (0..config.num_hidden_layers) |index| {
        config.layer_types[index] = if (index % 4 == 3)
            .indexed_attention
        else
            .linear_attention;
    }
    config.ple_layer_ids[0] = 1;
    config.ple_layer_ids_count = 1;
    assert(config.hyper_size() == 10_240);
    assert(config.conv_dim() == 10_240);
    assert(config.indexer_selected_slots() == 2_051);
    return config;
}

/// The real checkpoint's config when it is on disk, otherwise the shipped
/// geometry above. The state grid is geometry, so both are the same arithmetic.
fn realOrShippedConfig(allocator: std.mem.Allocator) !ref_fixtures.RefConfig {
    assert(allocator.vtable != undefined);
    assert(allocator.ptr != undefined);

    const config = (try config_bridge.loadReal(allocator)) orelse
        shippedGeometry();
    // The one shape the reservation is made for: a config with a different
    // layer count is a different grid, and `initScoped` would refuse it anyway.
    assert(config.num_hidden_layers == placement.layer_count);
    return config;
}

/// The contexts the state grid is swept at. The campaign's own four
/// (32,768 / 65,536 / 131,072 / 262,144) plus the piecewise boundaries its terms
/// have: `indexer_compress_ratio` divides the pooled indexer key (4, 64), the
/// position grid is `4 x context_tokens` and only a multiple of 1,024 is a whole
/// page, and 2,051 is the saturation I-081 measured. The odd values are the ones
/// a two-point check cannot see, and they are where the grid was short.
const grid_contexts = [_]u32{
    1_024,   2_048,   2_051,   4_096,   4_097,
    8_192,   16_384,  30_000,  32_768,  32_769,
    65_536,  65_537,  100_003, 131_072, 131_073,
    262_143, 262_144,
};

/// The deployment shapes the state grid is swept at: `replica` is the one this
/// tree loads today (`loaded.openForward`); `expert_parallel` is the shape a
/// four-rank loaded forward needs (dense replicated, experts computed by their
/// owner and exchanged by expert id) and `tensor_parallel` is the design's TP=4
/// plan. The two expert-id shapes' state reservations are the larger ones
/// because their combine buffer holds a row per expert instead of a row per
/// router slot.
const grid_modes = [_]placement.DenseMode{
    .replica,
    .expert_parallel,
    .tensor_parallel,
};

test "the state grid holds at every context, not at two endpoints" {
    // I-084 checked the formula at 4,096 and 262,144 — both exact — and the
    // grid was short in between, which a two-point check cannot see. This is
    // the property instead: the reservation equals the sum of the allocations
    // the carve takes, at every context, compared against the carve itself and
    // not against a second spelling of the formula.
    //
    // `mem/placement.zig`'s context-scaled terms are all sums of **rounded**
    // allocations (K and V one at a time, the indexer's key and pooled key one
    // at a time, cos and sin one at a time, the position grid once), because
    // that is what `Carve.take` spends. A raw sum is short by the rounding and
    // is not even a whole number of pages: at context 2,051 that is 75,252 B,
    // and the load died there as `StateArenaFull` (or, with the arena's own
    // rounding, as a reservation that lies about its size).
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const config = try realOrShippedConfig(allocator);
    const plan = try plan_module.Plan.init(config);

    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const count = cuda_driver.query_devices(devices[0..]) catch |err| switch (err) {
        error.driver_library_missing => return error.SkipZigTest,
        else => return err,
    };
    if (count == 0) {
        return error.SkipZigTest;
    } else {
        assert(count > 0);
    }
    const context = try cuda_context.Context.retain(&devices[0]);
    defer context.release();
    try context.set_current();
    var queue = try cuda_context.Stream.create();
    defer queue.destroy();

    // Both deployment shapes, because they are two reservations: `replica`
    // addresses a routed product by router slot and `tensor_parallel` by expert
    // id, so their combine buffers are `[top_k]` and `[num_experts]` rows wide
    // and their forward chunks are 448 tokens and whatever the same budget
    // carries at the larger shape. The `.expert` reservation was never carved
    // (I-085 found it refusing at every context, I-097 fixes it), so a sweep of
    // one layout says nothing about the other.
    for (grid_modes) |mode| {
        const layout: state_module.CombineLayout =
            placement.CombineLayout.forMode(mode);
        var last_bound: u32 = 0;
        // Both readings of `INFERNO_MTP_K`: off is the plan that shipped, and on
        // adds the draft module's KV beside the target's KV and its indexer
        // inside the state term (I-058 scope item 2). The carve equality is
        // asserted for both, at both contexts.
        for ([_]bool{ false, true }) |mtp| {
            for (grid_contexts) |tokens| {
                // **The chunk comes from the placement, at a stated free-VRAM
                // figure**, because it is derived from the card's own free bytes at
                // load and a device-free sizing test must not depend on what this
                // machine happens to have free. One card's worth here, with the
                // shipped FP8 fixed set and the policy's hot preference, is the
                // same arithmetic the load runs.
                const record = placement.placeMeasured(.{
                    .vram_bytes = 16_660_430_848,
                    .fixed_bytes = placement.fixedWeightBytesPerRank(),
                    .slab_bytes = placement.expertSlabBytes(),
                    .slab_count = placement.experts_per_rank,
                    .context_tokens = tokens,
                    .layout = layout,
                    .preferred_hot_slab_count = placement.hot_slab_preferred,
                    .mtp = mtp,
                }) catch |err| {
                    std.debug.print(
                        "state grid: {s} context {d}: {s}\n",
                        .{ mode.label(), tokens, @errorName(err) },
                    );
                    return err;
                };
                const bound = record.chunk_tokens;
                const reserved = placement.kvBytesPerRankFor(
                    tokens,
                    placement.whole_range,
                    mtp,
                ) + record.state_bytes;
                try std.testing.expect(bound >= 1);
                try std.testing.expect(bound <= placement.chunk_tokens_max());
                last_bound = bound;
                if (mtp) {
                    try std.testing.expectEqual(
                        placement.mtpStateBytes(tokens),
                        record.mtp_state_bytes,
                    );
                } else {
                    try std.testing.expectEqual(@as(u64, 0), record.mtp_state_bytes);
                }
                // A reservation is a whole number of pages or the arena cannot be
                // asked for it (`DeviceBuffer.allocate`'s own assertion).
                if (reserved % placement.page_bytes != 0) {
                    std.debug.print(
                        "state grid: {s} context {d} reserves {d} B, {d} B past a " ++
                            "whole page: the terms are not each rounded\n",
                        .{
                            mode.label(),
                            tokens,
                            reserved,
                            reserved % placement.page_bytes,
                        },
                    );
                    return error.NotWholePages;
                } else {
                    assert(reserved % placement.page_bytes == 0);
                }
                const region = try cuda_context.DeviceBuffer.allocate(reserved);
                defer cuda_context.DeviceBuffer.free(&region);
                var built = state_module.State.initScoped(
                    allocator,
                    &queue,
                    config,
                    plan,
                    tokens,
                    record.micro_batch_tokens,
                    bound,
                    layout,
                    .{ .set = placement.layerSetOf(placement.whole_range) },
                    // One slot: this grid is the deployment's own reservation, and
                    // the hop ring is a layer split's (its own test covers it).
                    record.hop_depth,
                    .{ .buffer = region },
                    mtp,
                ) catch |err| {
                    std.debug.print(
                        "state grid: {s} context {d} does not fit its own {d} B " ++
                            "reservation: {s}\n",
                        .{ mode.label(), tokens, reserved, @errorName(err) },
                    );
                    return err;
                };
                const carved = built.carve.?;
                // Not an over-reservation either: the carve spends the reservation
                // it was given, to the byte, or the plan is holding VRAM nothing
                // uses.
                try std.testing.expectEqual(reserved, carved.cursor);
                try std.testing.expectEqual(tokens, built.arena_length);
                // The draft's cache is carved exactly when the plan paid for it.
                try std.testing.expectEqual(mtp, built.draft != null);
                built.deinit();
            }
        }
        std.debug.print(
            "state grid: {s}, {d} contexts, {d}..{d} tokens, {d} tokens of " ++
                "forward scratch, every reservation equal to the carve byte " ++
                "for byte\n",
            .{
                mode.label(),
                grid_contexts.len,
                grid_contexts[0],
                grid_contexts[grid_contexts.len - 1],
                last_bound,
            },
        );
    }
    // The arena's own geometry and the config's must be one geometry: the
    // placement sizes the reservation from the constant and the state plans
    // from `Geometry.fromConfig`, so a drift is a reservation for a different
    // model.
    try std.testing.expectEqual(
        placement.checkpointGeometry(),
        forward_arena.Geometry.fromConfig(config),
    );
}

test "a reservation short on state is refused, not carved" {
    const kv = placement.kvBytesPerRank(4_096);
    const layout = placement.CombineLayout.forMode(.replica);
    // The chunk a 448-token replica forward has (the shape this campaign quotes
    // prefill at), passed explicitly: the reservation is a function of the chunk
    // and `placeMeasured` derives that from a card's free bytes.
    const chunk: u32 = 448;
    const state = placement.stateBytesPerRank(4_096, layout, chunk);
    // bf16 K and V over 12 layers at 4,096 tokens, and the whole schedule's
    // state beside them: the indexer, 36 GatedDeltaNet layers and the forward
    // arena.
    try std.testing.expectEqual(@as(u64, 100_663_296), kv);
    // **The state term is the arena's own plan now.** It used to be a pinned
    // number recomputed by hand at every issue; at I-113b the reservation is
    // `layerStateBytes + ropeStateBytes + forward_arena.plan().total`, so the
    // guard that matters is that the carve spends exactly that and that the
    // arena's total is the plan's — not that a remembered byte count agrees
    // with itself. `mem/placement.zig` and `mem/forward_arena.zig` carry the
    // arithmetic tests; this one is the *carve*.
    try std.testing.expectEqual(
        placement.layerStateBytes(4_096) + placement.ropeStateBytes(4_096) +
            placement.forwardBufferBytesAt(layout, chunk),
        state,
    );
    try std.testing.expect(state % placement.page_bytes == 0);
    // The arena is the term that moved, and its per-token slope is the arena's
    // own: 1,460,200 B/token of per-token sum (993,280 of it one f32 logits row)
    // became a packed region with a 66-row logits window.
    try std.testing.expect(
        placement.forwardBufferBytesAt(layout, chunk) <
            placement.forwardBufferBytesAt(layout, chunk - 1) +
                placement.forwardPerToken(layout, chunk) + 4096,
    );
    // What the plan promises at context 4,096 is what the arena must carry.
    try checkStateReservation(kv, state, kv + state);
    // One byte short is a plan defect, not a smaller cache.
    try std.testing.expectError(
        BindError.StateNotReserved,
        checkStateReservation(kv, state, kv + state - 1),
    );
    // The stage C defect in its own numbers: an arena carrying 49,688,576 B
    // against this reservation is refused, not carved smaller.
    try std.testing.expectError(
        BindError.StateNotReserved,
        checkStateReservation(kv, state, 49_688_576),
    );
}

/// An extent of a made-up bf16 `[16, 16]` tensor at `file_offset`.
fn fakeExtent(
    role: manifest.Role,
    layer: u32,
    rows: u64,
    slot: u64,
    file_offset: u64,
) shard.Extent {
    assert(rows > 0);
    assert(file_offset > 0);

    const ref = manifest.TensorRef{
        .dtype = .bf16,
        .dims = .{ .values = .{ 16, 16, 0, 0, 0 }, .rank = 2 },
        .file_index = 0,
        .file_offset = file_offset,
        .byte_len = 16 * 16 * bf16_bytes,
    };
    const extent = shard.Extent{
        .ref = ref,
        .role = role,
        .layer = layer,
        .first_row = 0,
        .rows = rows,
        .slot = slot,
        // A raw extent: the device bytes equal the source bytes.
        .byte_len = ref.byte_len,
        .slot_bytes = ref.byte_len,
    };
    assert(extent.role == role);
    return extent;
}

test "a parked KV block round-trips bit for bit through the export and the import" {
    // SRV-3's gate for the parked-KV half: what `kv_export` writes to host RAM
    // and `kv_import` reads back is the same bytes, over the tables a real
    // prefix's rows live in (key, value, indexer keys, pooled indexer keys) for
    // every indexed layer of this rank's scope - and the compare can fail.
    const allocator = std.testing.allocator;
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();

    // The tiny fixture's own prompt: one forward writes the rows every table is
    // read through.
    const prompt = [_]i64{ 13, 4, 199, 42, 7, 88, 211, 30, 96, 155, 61, 240 };
    try model.reset();
    try model.forward(prompt[0..]);
    const rows: u32 = @intCast(prompt.len);
    assert(model.state.length == rows);

    // The block answer is the config's own row widths: the indexed layers this
    // state holds (one here), a key and a value row each, an indexer key row
    // and an indexer key row per `rows_ratio` tokens.
    const ratio: u64 = model.config.indexer_compress_ratio;
    const kv_row = kvRowBytes(model.config);
    const index_row = indexRowBytes(model.config);
    const block = try kvBlockOf(&model, rows);
    try std.testing.expectEqual(@as(u32, @intCast(ratio)), block.rows_ratio);
    try std.testing.expectEqual(@as(u32, 1), block.indexed_layers);
    try std.testing.expectEqual(
        2 * kv_row + index_row + index_row / ratio,
        block.bytes_per_token,
    );
    try std.testing.expectEqual(block.bytes_per_token * rows, block.block_bytes);
    try std.testing.expectEqual(
        block.block_bytes,
        try kvRowsBytesOf(&model, 0, rows),
    );

    // Rows `[0, rows)` are the whole prompt: `first` and `count` on the pooled
    // indexer's granularity, which a 2,048-token block always satisfies.
    const bytes = try kvRowsBytesOf(&model, 0, rows);
    const parked = try allocator.alloc(u8, @intCast(bytes));
    defer allocator.free(parked);
    try copyKvRowsOf(&model, 0, rows, parked, true, .kv_export);

    // A second export of the untouched rows is the same bytes (the export is a
    // read, and a read that moved the cache would be a finding).
    const again = try allocator.alloc(u8, @intCast(bytes));
    defer allocator.free(again);
    try copyKvRowsOf(&model, 0, rows, again, true, .kv_export);
    try std.testing.expectEqualSlices(u8, parked, again);

    // Scramble every row, then read it back: the control that says the compare
    // can fail, and the state an evicted block's rows are in.
    const scramble = try allocator.alloc(u8, @intCast(bytes));
    defer allocator.free(scramble);
    @memset(scramble, 0x5a);
    try copyKvRowsOf(&model, 0, rows, scramble, false, .kv_import);
    try copyKvRowsOf(&model, 0, rows, again, true, .kv_export);
    try std.testing.expect(!std.mem.eql(u8, parked, again));

    // The import puts the parked block back, bit for bit.
    try copyKvRowsOf(&model, 0, rows, parked, false, .kv_import);
    try copyKvRowsOf(&model, 0, rows, again, true, .kv_export);
    try std.testing.expectEqualSlices(u8, parked, again);

    // A range that splits a pooled indexer block is refused, never rounded.
    try std.testing.expectError(BindError.OutOfRange, kvRowsBytesOf(&model, 1, 2));
    try std.testing.expectError(BindError.OutOfRange, kvRowsBytesOf(&model, 0, 1));
    std.debug.print(
        "parked KV: {d} rows round-tripped bit-identically, {d} B a token over " ++
            "{d} indexed layer(s), {d} B a row range of {d} tokens\n",
        .{ rows, block.bytes_per_token, block.indexed_layers, bytes, rows },
    );
}

test "a forged, closed or orphaned sequence handle is a refusal, never a panic" {
    var report: SequenceStepReport = undefined;
    // A null handle is an argument error, not a dereference.
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_model_sequence_step_loaded(null, 0, null, 0, &report),
    );
    // An address outside the static pool is refused by the range check before
    // any cell is loaded: the one hazard a pointer handle must never have.
    var forged = Sequence{ .slot = 0, .generation = 1 };
    try std.testing.expectEqual(
        code_stale_sequence,
        inferno_model_sequence_step_loaded(&forged, 0, null, 0, &report),
    );
    // A cell issued to a slot no model owns names the closed model, not a
    // sequence at position zero.
    sequence_slots[0] = .{};
    const cell = issueSequenceCell(0);
    try std.testing.expectEqual(
        code_model_closed,
        inferno_model_sequence_step_loaded(cell, 0, null, 0, &report),
    );
    // Closing the sequence moves the slot past that cell: the same pointer is
    // stale, and a token id is never reached.
    sequence_slots[0].cell = no_sequence_cell;
    try std.testing.expectEqual(
        code_stale_sequence,
        inferno_model_sequence_step_loaded(
            cell,
            std.math.maxInt(u32),
            null,
            0,
            &report,
        ),
    );
    // Close and open refuse the same null arguments without panicking.
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_model_sequence_close_loaded(null),
    );
    var handle: ?*Sequence = @ptrFromInt(8);
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_model_sequence_open_loaded(
            null,
            null,
            1,
            null,
            0,
            null,
            &handle,
        ),
    );
    try std.testing.expect(handle == null);
}

test "a model-level reset or forward is refused while a sequence owns the state" {
    // The lease is checked before any other field is read, so this needs no
    // device: the point is that the refusal comes first, not after a reset has
    // wiped the KV the sequence's `p` counts.
    var model: Model = undefined;
    model.sequence_open = true;
    try std.testing.expectError(BindError.SequenceOpen, model.reset());

    var report: ForwardReport = undefined;
    const ids = [_]u32{1};
    try std.testing.expectError(
        BindError.SequenceOpen,
        model.runForwardLoaded(ids[0..], &report, false),
    );
}

test "a forward one token past the state's bound is a refusal code, never a panic" {
    // I-118. The measured failure was 1,025 ids against a state carved for
    // 1,024: the ABI's own `count > tokens_max` check passed (the arena derived
    // 4,096), the body's `assert(ids.len <= token_bound_max)` fired, and the
    // process exited 134 **inside the C ABI** — the rule-1b violation.
    //
    // Both bounds are exercised here, and neither needs a device: the refusal
    // is the first thing the entry point does.
    var model: Model = undefined;
    var report: ForwardReport = undefined;
    var ids: [token_bound_max + 1]u32 = undefined;
    for (&ids, 0..) |*id, index| id.* = @intCast(index % 7 + 1);

    // (1) A plan whose chunk is 1,024 refuses 1,025 by name, with the code the
    // ABI already answers for a count it cannot serve. The bound is the chunk,
    // not the walk: the forward slices a chunk into the arena's own width.
    model.exec_model.chunk_tokens = 1024;
    try std.testing.expectEqual(
        code_out_of_range,
        inferno_model_forward_loaded(
            &model,
            ids[0..1025].ptr,
            1025,
            &report,
        ),
    );
    // (2) A plan at the platform ceiling refuses one past it, so the ceiling
    // is the plan's derived bound and not a second, smaller number.
    model.exec_model.chunk_tokens = token_bound_max;
    try std.testing.expectEqual(
        code_out_of_range,
        inferno_model_forward_loaded(
            &model,
            ids[0..].ptr,
            @intCast(ids.len),
            &report,
        ),
    );
    // (3) The two probe entries whose bodies assert `routed_tokens_max` refuse
    // a wider list the same way, rather than asserting a count the ABI accepted.
    var layer_report: LayerTotalReport = undefined;
    try std.testing.expectEqual(
        code_out_of_range,
        inferno_model_layer_total_loaded(&model, 0, ids[0..].ptr, 9, &layer_report),
    );
    var moe_report: MoeReport = undefined;
    try std.testing.expectEqual(
        code_out_of_range,
        inferno_model_run_moe_loaded(&model, 0, ids[0..].ptr, 9, &moe_report),
    );
    // (4) The number the conversion array is sized by **is** the widest chunk
    // the plan can derive. Two constants describing one ceiling is what made
    // 1,025 panic; this is the assertion that keeps them one.
    try std.testing.expectEqual(placement.chunk_tokens_max(), token_bound_max);
    try std.testing.expect(token_bound_max >= 1024);
}
