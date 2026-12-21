//! The load pipeline's read-only seam, as Rust sees it (issue I-038).
//!
//! Zig still answers every size: `mem/placement.zig` is the kernels' layout
//! contract and `weights/shard.zig` is the walk that turns the typed checkpoint
//! into per-rank byte ranges. Rust decides *what* to load, *when*, and *where
//! the bytes come from* — so this module is a client of that seam, not a second
//! implementation of it. Nothing here computes a byte count.
//!
//! The records are `#[repr(C)]` mirrors of `core/src/weights/load_api.zig`,
//! and a test on each side pins the size and offsets, so a field added on one
//! side without the other fails rather than silently reinterpreting memory.
//!
//! `Session` unlinks the core's mapping and frees its plan in `Drop`: no
//! lifetime policy is left to the caller, which is the whole reason the
//! pipeline is moving here.

use std::ffi::{CString, c_char};
use std::fmt;
use std::mem::size_of_val;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// The core's return codes (`core/src/weights/load_api.zig`).
const CODE_OK: i32 = 0;
const CODE_INVALID_ARGUMENT: i32 = 1;
const CODE_OUT_OF_RANGE: i32 = 2;
const CODE_NO_CHECKPOINT: i32 = 3;
const CODE_REFUSED: i32 = 4;
const CODE_NO_DEVICES: i32 = 5;
/// The arena and the walk disagree about where a tensor lives (I-017c).
const CODE_OFFSET_MISMATCH: i32 = 6;
/// A tensor is missing, or its dtype or shape is not the declared one.
const CODE_TENSOR: i32 = 7;
/// A device call or a kernel refused.
const CODE_DEVICE: i32 = 8;
/// A second sequence, or a model-level forward/reset, while one owns the state
/// (`core/src/model/loaded.zig`).
const CODE_SEQUENCE_OPEN: i32 = 10;
/// The sequence handle names no live issuance: closed, forged, or reused.
const CODE_STALE_SEQUENCE: i32 = 11;
/// The sequence's model was closed.
const CODE_MODEL_CLOSED: i32 = 12;
/// A sequence was opened with no prompt ids.
const CODE_EMPTY_PROMPT: i32 = 13;
/// The sequence's position and the caches disagree: the KV is not its.
const CODE_SEQUENCE_STATE: i32 = 14;
/// The request is past the free VRAM the capacity guard measured at the moment
/// of the decision (`core/src/hw/load_session.zig`), so the guard refused it and
/// the driver was never asked. Distinct from [`CODE_REFUSED`] on purpose: a
/// guard's refusal and an allocator failure are different findings.
const CODE_CAPACITY: i32 = 15;
/// A block checkpoint cannot answer: the plan reserved none (`INFERNO_CHECKPOINTS`
/// unset), every reserved shadow set is issued, or nothing was captured into the
/// set the handle owns (`core/src/model/loaded.zig`).
const CODE_CHECKPOINT_UNAVAILABLE: i32 = 16;
/// The block-checkpoint handle names no live issuance: closed, forged or reused.
const CODE_STALE_CHECKPOINT: i32 = 17;
/// A parked-KV row range the sequence may not read: an import that leaves a gap,
/// or a checkpoint restore past the rows the sequence has written or imported.
const CODE_KV_ROWS_NOT_VALID: i32 = 18;

/// An open load session. The type is opaque on purpose: Rust never looks
/// inside, it only passes it back.
#[repr(C)]
#[allow(non_camel_case_types)]
pub struct inferno_load_session {
    _private: [u8; 0],
}

/// One weights file of the checkpoint, in `file_index` order.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CoreLoadFile {
    pub name: *const u8,
    pub name_bytes: u64,
    pub file_bytes: u64,
    pub header_bytes: u64,
    pub data_start: u64,
    pub data_complete: u8,
    pub padding: [u8; 7],
}

/// How the dense (non-expert) linears are spread, as the core's
/// `placement.DenseMode` code.
///
/// `TensorParallel` is the design's TP=4: `lm_head` and the GDN `out_proj`
/// are output-row slices. `Replica` holds every non-expert tensor whole on
/// every rank, so one rank's residual is the full hidden stream. The expert
/// tier is identical in both.
///
/// `ExpertParallel` is the shape neither of those is: the dense linears load
/// exactly as `Replica` (whole on every rank, so no dense gather), and the
/// routed experts are computed only by the rank that owns them and exchanged
/// by expert id — which is what a four-rank loaded forward needs and what
/// makes its combine buffer `[num_experts][tokens][hidden]` rather than
/// `[top_k]`. **Opt-in**: the shipped path is `Replica`, whose prefill chunk
/// is 448 tokens against this shape's 59 (I-105).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DenseMode {
    #[default]
    TensorParallel = 0,
    Replica = 1,
    ExpertParallel = 2,
    /// Rank `r` owns layers `[a_r, b_r)` whole: every dense tensor of those
    /// layers, all 512 of their experts, their state and their router. Nothing
    /// is exchanged per expert and nothing is all-reduced per layer; the only
    /// cross-rank traffic is the residual handoff at each stage boundary
    /// (`.agents/tasks/DESIGN-layer-split.md`).
    LayerSplit = 3,
}

/// One rank's placement decision, as data.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CoreRankPlan {
    pub rank: u32,
    pub hot_slabs: u32,
    pub cold_slabs: u32,
    pub slab_count: u32,
    pub context_tokens: u32,
    pub dense_mode: u32,
    pub vram_bytes: u64,
    pub headroom_bytes: u64,
    pub weights_bytes: u64,
    pub fixed_bytes: u64,
    pub mapping_bytes: u64,
    pub slab_bytes: u64,
    pub slab_stride_bytes: u64,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub tier_bytes: u64,
    pub arena_bytes: u64,
    pub resident_bytes: u64,
    pub extents: u64,
    pub alignment_bytes: u64,
    pub page_bytes: u64,
}

/// The checkpoint totals, once for all ranks.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CoreLoadTotal {
    pub rank_count: u32,
    pub files: u32,
    pub context_tokens: u32,
    pub slab_count: u32,
    pub tensor_bytes: u64,
    pub device_bytes_checkpoint: u64,
    pub mapping_bytes_checkpoint: u64,
    pub deferred_bytes: u64,
    pub slab_bytes: u64,
    pub slab_bytes_planned: u64,
    pub slab_stride_bytes: u64,
}

/// One byte range a rank copies into its arena.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    /// Offset inside the rank's device arena.
    pub slot: u64,
    /// Absolute offset of the first byte inside its file.
    pub file_offset: u64,
    /// Source bytes this extent covers: the checkpoint's own dtype.
    pub byte_len: u64,
    /// First row of the tensor this rank opens.
    pub first_row: u64,
    /// Rows of the tensor this extent covers.
    pub rows: u64,
    pub file_index: u32,
    /// Expert slab, or `u32::MAX` for the fixed region.
    pub slab: u32,
    /// `manifest.Role` as its tag value.
    pub role: u32,
    /// Layer the tensor belongs to, or -1.
    pub layer: i32,
    /// Bytes of `slot` this extent occupies on the device: `byte_len` unless the
    /// dense-E4M3 conversion claims the tensor, in which case it is the codes
    /// plus the per-row scales and the arena is sized from it.
    pub slot_bytes: u64,
    /// `EXTENT_MODE_RAW` or `EXTENT_MODE_E4M3`.
    pub mode: u32,
    /// Keeps the record 8-byte aligned; the core writes zero.
    pub padding: u32,
}

/// `Extent::slab` when the extent is not part of an expert slab.
pub const NO_SLAB: u32 = u32::MAX;

/// An open device session: one rank's context, arena, stream and staging
/// buffer. Opaque, like `inferno_load_session` — Rust holds the handle and
/// never looks inside, because the arena is the core's to own.
#[repr(C)]
#[allow(non_camel_case_types)]
pub struct inferno_load_device {
    _private: [u8; 0],
}

/// An open real-weights model (`core/src/model/loaded.zig`): this rank's view
/// of the checkpoint, bound to the arena the load filled.
#[repr(C)]
#[allow(non_camel_case_types)]
pub struct inferno_loaded_model {
    _private: [u8; 0],
}

/// What one head-only pass over the real weights did.
///
/// The mirror of `model/loaded.zig`'s `Stats`. `rows` is this rank's slice of
/// the vocabulary, `first_row` its first row: `lm_head` is tensor parallel, so
/// no rank holds the whole logit row and none of them can print it alone.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LogitsStats {
    pub rank: u32,
    pub device_index: u32,
    pub tokens: u32,
    pub rows: u32,
    pub vocab: u32,
    pub hidden: u32,
    pub first_row: u32,
    pub padding: u32,
    pub embed_bytes: u64,
    pub head_bytes: u64,
    pub head_row_bytes: u64,
    pub elapsed_ns: u64,
}

/// One tensor of a staged decoder layer, measured against the fp32 oracle
/// (I-017c stage B).
///
/// The mirror of `model/loaded.zig`'s `TensorReport`. `kind` says what was
/// compared: 1 is a matrix, whose kernel product is held against an f32 dot
/// product over the same bytes; 0 is a parameter vector, whose bound bytes are
/// held against the mapping's. `rel_rms` is reported, never gated — the
/// tolerances belong to the layer gates that come later (plan.md §7e).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TensorReport {
    /// `manifest.Role` tag value: 9 is `linear_attn`, 10-13 are q/k/v/o, 14 is
    /// `attn_norm`, 15 is `indexer`.
    pub role: u32,
    pub layer: u32,
    pub first_row: u32,
    pub rows: u32,
    pub cols: u32,
    /// 1 for a matrix, 0 for a parameter vector.
    pub kind: u32,
    /// 1 when every value the record covers is finite.
    pub finite: u32,
    pub padding: u32,
    pub rel_rms: f64,
    /// Bytes the kernel read.
    pub bytes: u64,
}

/// What one loaded GatedDeltaNet block reported: the forward's own output
/// against the fp32 oracle over the same checkpoint bytes widened.
///
/// The mirror of `model/loaded.zig`'s `BlockReport`. `rows` is this rank's
/// `out_proj` width and `first_row` its place in the hidden stream; a client
/// reads both here rather than deriving `hidden / ranks`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct BlockReport {
    pub layer: u32,
    pub tokens: u32,
    pub rows: u32,
    pub first_row: u32,
    /// 1 when every value the block wrote is finite.
    pub finite: u32,
    pub padding: u32,
    /// Relative RMS against the fp32 oracle: reported, never gated (plan.md 7e).
    pub rel_rms: f64,
    /// Wall time of the block, information only.
    pub elapsed_ns: u64,
}

/// The mirror of `model/loaded.zig`'s `PhaseReport`: the phases around a
/// staged layer's block, each against its fp32 oracle. Reported, never gated.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct PhaseReport {
    pub layer: u32,
    pub tokens: u32,
    pub rows: u32,
    pub first_row: u32,
    pub hidden: u32,
    /// Bit `i` set when phase `i`'s output is entirely finite.
    pub finite: u32,
    pub padding: u32,
    pub mixed_rel_rms: f64,
    pub injection_rel_rms: f64,
    pub injected_rel_rms: f64,
    pub mlp_mixed_rel_rms: f64,
    pub router_rel_rms: f64,
    /// The shared expert, projection by projection: gate, up, silu product,
    /// ungated down product, and the sigmoid-gated output. Reported, never
    /// gated (plan.md 7e).
    pub shared_gate_rel_rms: f64,
    pub shared_up_rel_rms: f64,
    pub shared_act_rel_rms: f64,
    pub shared_down_rel_rms: f64,
    pub shared_rel_rms: f64,
    pub elapsed_ns: u64,
}

/// The mirror of `model/loaded.zig`'s `PleReport`: the real PLE block's phases,
/// each against `ref/ple.zig` over the same widened bytes. Reported, never gated
/// (plan.md 7e); `ids_mismatched` is an integer comparison, so zero is a fact.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct PleReport {
    pub layer: u32,
    pub tokens: u32,
    pub heads: u32,
    pub embed_dim: u32,
    pub hyper: u32,
    pub conv_state_len: u32,
    /// Bit `i` set when phase `i`'s output is entirely finite.
    pub finite: u32,
    /// Head/position pairs where the host's id stream and the reference's
    /// derivation disagreed. Zero is the claim: the ids are integers.
    pub ids_mismatched: u32,
    pub padding: u32,
    pub gather_rel_rms: f64,
    pub key_rel_rms: f64,
    pub value_rel_rms: f64,
    pub gate_rel_rms: f64,
    pub gated_value_rel_rms: f64,
    pub norm_conv_rel_rms: f64,
    pub conv_rel_rms: f64,
    pub conv_state_rel_rms: f64,
    pub block_rel_rms: f64,
    pub elapsed_ns: u64,
}

/// The mirror of `model/loaded.zig`'s `MixerReport`: the forward's final
/// hyper-connection mixer — no injection weights — against `ref/hc.zig` fed the
/// same widened bytes and the device's own hyper input. The block is f32
/// arithmetic over bf16 weights, so the number to expect is the layer hyperMix's
/// ~1e-6, not bf16's 2^-9. Reported, never gated (plan.md 7e).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct MixerReport {
    pub tokens: u32,
    pub hyper: u32,
    pub streams: u32,
    pub lowrank: u32,
    /// Bit 0 the hyper input the mixer read, bit 1 the mixed stream it wrote.
    pub finite: u32,
    pub padding: u32,
    pub mixed_rel_rms: f64,
    pub elapsed_ns: u64,
}

/// The mirror of `model/loaded.zig`'s `AttentionReport`: the real
/// indexed-attention block's phases, each against `ref/attention.zig` over the
/// same widened bytes. Reported, never gated (plan.md 7e);
/// `rows_selected_mismatch` is an integer comparison, so zero is the claim.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct AttentionReport {
    pub layer: u32,
    pub tokens: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub index_dim: u32,
    pub selected_slots: u32,
    /// Rows whose selected KV token list is the reference's, position for
    /// position.
    pub rows_selected_match: u32,
    /// Rows where the two disagree. Zero is the claim: the tokens are integers.
    pub rows_selected_mismatch: u32,
    /// Bit `i` set when phase `i`'s output is entirely finite.
    pub finite: u32,
    pub padding: u32,
    pub padding2: u32,
    pub index_qk_rel_rms: f64,
    pub index_query_rel_rms: f64,
    pub query_rel_rms: f64,
    pub key_rel_rms: f64,
    pub value_rel_rms: f64,
    pub attend_rel_rms: f64,
    pub block_rel_rms: f64,
    pub elapsed_ns: u64,
}

/// The mirror of `model/loaded.zig`'s `MoeReport`: layer 0's whole routed MoE
/// block through the all-512 tier, each product against `ref/moe.zig`.
/// Reported, never gated (plan.md 7e).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct MoeReport {
    pub layer: u32,
    pub tokens: u32,
    /// Router selections that lived in the load arena's hot shard.
    pub hot_selected: u32,
    /// Router selections that lived in pinned host memory.
    pub cold_selected: u32,
    /// Fetch-pool moves those cold selections actually issued.
    pub cold_fetched: u32,
    /// Slabs the plan kept in the arena (read in place) and addresses the tier
    /// assembles from the checkpoint mapping on demand.
    pub hot_slabs: u32,
    pub cold_slabs: u32,
    /// Wall time this block's cold fetches took, and the bytes they moved.
    pub cold_fetch_ns: u64,
    pub cold_fetch_bytes: u64,
    /// Bits 0..=3: gate/up, activation, down, and the block output finite.
    pub finite: u32,
    /// Slabs the fetch pool holds, measured from free VRAM.
    pub pool_slots: u32,
    pub router_rel_rms: f64,
    pub gate_up_rel_rms: f64,
    pub act_rel_rms: f64,
    pub down_rel_rms: f64,
    pub combined_rel_rms: f64,
    pub elapsed_ns: u64,
}

/// The mirror of `model/loaded.zig`'s `LayerTotalReport`: the composed layer's
/// every phase plus its total against `ref/layer.forward`, all measured on the
/// forward's own run. Reported, never gated (plan.md 7e); `layer_rel_rms` is
/// this rank's columns and `peer_rel_rms` is the columns the TP peer gather
/// would supply, which the loaded path does not wire.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct LayerTotalReport {
    pub layer: u32,
    pub tokens: u32,
    /// `out_proj` rows this rank holds.
    pub rows: u32,
    pub first_row: u32,
    pub hidden: u32,
    /// Bit `i` set when intermediate `i` is entirely finite.
    pub finite: u32,
    pub mixed_rel_rms: f64,
    pub injection_rel_rms: f64,
    pub block_rel_rms: f64,
    pub injected_rel_rms: f64,
    pub mlp_mixed_rel_rms: f64,
    pub router_rel_rms: f64,
    pub shared_rel_rms: f64,
    pub routed_rel_rms: f64,
    pub moe_rel_rms: f64,
    pub layer_rel_rms: f64,
    pub peer_rel_rms: f64,
    /// The routed half of the MoE block, token by token, against the
    /// reference's routed sum for the same token (`routed_rel_rms` is the
    /// whole block's). One entry per token; `tokens <= len`.
    pub routed_token_rel_rms: [f64; 8],
    pub elapsed_ns: u64,
}

/// The mirror of `model/loaded.zig`'s `ColdSlabReport`: one cold expert's slab
/// image, dequantised once from the image and once from the checkpoint
/// tensors directly. Zero relative RMS is the claim.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct ColdSlabReport {
    pub layer: u32,
    pub expert: u32,
    pub records: u32,
    pub slab_bytes: u64,
    pub image_digest: u64,
    pub rel_rms: f64,
    pub covered_bytes: u64,
}

/// The mirror of `model/loaded.zig`'s `TierSlabReport`: one slab's resolution
/// through the whole-model tier against the image the checkpoint holds for the
/// same (layer, expert). `equal` is the gate: a tier indexed by one layer's
/// slab ids answers another layer with the wrong bytes while every count and
/// every byte total still looks healthy.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct TierSlabReport {
    pub layer: u32,
    pub expert: u32,
    /// The tier's own address for this pair: `layer * owners + expert`.
    pub address: u32,
    /// 1 when the plan kept this slab in the arena, i.e. it is read in place.
    pub hot: u32,
    pub device_slot: u32,
    pub records: u32,
    pub slab_bytes: u64,
    pub fetched_digest: u64,
    pub assembled_digest: u64,
    pub equal: u32,
    /// Wall time the fetch took; zero when the slab was already resident.
    pub fetch_ns: u64,
}

/// The mirror of `hw/load_session.zig`'s `CopyBaseline`: a pure device<-host
/// copy timed on one stream and on four, over the same bytes. It is the
/// denominator of the fetch-rate proof, measured with no assembly and no
/// compute in the way.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CopyBaseline {
    pub one_stream_ns: u64,
    pub four_stream_ns: u64,
    pub bytes: u64,
    pub streams: u32,
    pub padding: u32,
}

/// The mirror of `model/loaded.zig`'s `ForwardReport`: **one** whole forward of
/// the loaded model — the embedding gather, all 48 decoder layers, the final
/// mixer and the head — with the argmax of the last row and whether the residual
/// stayed finite at every layer.
///
/// One greedy step, not an answer: there is no golden token id for this
/// checkpoint at this precision, so the first id is a measurement and not a
/// claim about the model (quality is I-031's, on the published trace).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct ForwardReport {
    pub rank: u32,
    pub device_index: u32,
    pub tokens: u32,
    pub layers: u32,
    pub next_token: u32,
    pub next_value: f32,
    /// Bit `i` set when layer `i`'s residual was entirely finite.
    pub layer_finite: u64,
    /// 1 when every layer's bit is set.
    pub all_finite: u32,
    pub cold_fetches: u32,
    pub cold_fetch_ns: u64,
    /// Bytes the cold fetches moved: `cold_fetches` slabs at the tier's own
    /// `slab_bytes`. The numerator of the PCIe proof.
    pub cold_fetch_bytes: u64,
    /// CPU wall time inside `cold_fetch_ns` spent assembling slab images from
    /// the checkpoint mapping: the part of a mapping-backed fetch that is not
    /// the link.
    pub assemble_ns: u64,
    pub elapsed_ns: u64,
    pub tier_pinned_bytes: u64,
    /// The MoE blocks' own lap time over the walk. `cold_fetch_ns` is inside
    /// it, so `moe_ns - cold_fetch_ns` is the expert products and
    /// `elapsed_ns - moe_ns` is attention, PLE, the gather, the head and the
    /// checks: I-053's attribution, measurable per forward.
    pub moe_ns: u64,
    /// The head's own lap, over `tokens` rows. Divide by `tokens` against a run
    /// at a different token count to see whether the head streams its
    /// `lm_head` slice once per token or once per chunk.
    pub head_ns: u64,
    /// Device time the tier's fetch pipeline was in flight over this forward,
    /// the part the compute stream waited for, and the difference (hidden).
    pub fetch_span_ns: u64,
    pub fetch_exposed_ns: u64,
    pub fetch_overlapped_ns: u64,
    /// Host wall time this rank spent in the layer split's residual handoff
    /// (`model/exec.zig`'s `Stage`): the hop ring's two rendezvous and the peer
    /// copy of one boundary. Zero on every deployment that is not a layer split.
    /// It is inside `elapsed_ns` and inside no other term, so the depth a
    /// pipeline is run at is measured here and not inferred.
    pub handoff_ns: u64,
    /// The part of `handoff_ns` spent **waiting** rather than moving bytes: the
    /// producer's wait for a free ring slot and the consumer's wait for the
    /// peer's publish. Reading the two together says whether a depth is being
    /// used — a deeper ring shrinks the wait and leaves the copy where it was.
    pub hop_wait_ns: u64,
}

/// The mirror of `model/loaded.zig`'s `PrefillLimits`: the numbers a chunked
/// prefill sizes itself from.
///
/// A prompt longer than one forward accepts is prefilled by calling the same
/// forward once per chunk; `State.length` is the absolute position, so the KV
/// append, the mRoPE row and the GDN recurrence continue across the calls.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefillLimits {
    /// Tokens per forward a prompt walk may use **and read every logits row
    /// of**: the head's logits window. It is below `chunk_tokens_max` because
    /// the arena keeps one window of rows, not one row per chunk token.
    pub chunk_tokens: u32,
    /// Tokens the caches were reserved for: the KV arena's context length.
    pub context_tokens: u32,
    /// Logits values in one row.
    pub vocab: u32,
    /// The widest forward the plan runs: a chunk of this many tokens is
    /// accepted and its rows come back in `chunk_tokens`-row bands.
    pub chunk_tokens_max: u32,
    /// Tokens one forward **walks**: the slice the forward arena is sized by.
    /// Equal to `chunk_tokens_max` unless the plan pinned a micro-batch
    /// (`INFERNO_MICRO_BATCH`, shipped default 2,048). `head_band` indexes the
    /// last walk's rows, so a chunk wider than the walk must subtract this.
    pub walk_tokens: u32,
}

/// What one chunked prefill did, assembled from the per-chunk `ForwardReport`s
/// and the sampler.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct PrefillReport {
    /// Tokens prefilled.
    pub tokens: u32,
    /// Tokens per forward, which is what bounds the scratch.
    pub chunk_tokens: u32,
    /// Forwards the prompt took.
    pub chunks: u32,
    /// Decoder layers every forward walked.
    pub layers: u32,
    /// Bit `i` set when layer `i`'s residual was finite in **every** chunk.
    pub layer_finite: u64,
    /// 1 when every layer's bit is set.
    pub all_finite: u32,
    /// The argmax of the last row of the last chunk, and its logit.
    pub next_token: u32,
    pub next_value: f32,
    /// Wall time of the whole prefill, summed over the chunks.
    pub elapsed_ns: u64,
    /// Cold slabs the tier fetched during it.
    pub cold_fetches: u32,
    /// Positions whose logits were copied to the caller.
    pub sampled: u32,
}

/// One byte range to copy into a rank's arena, relative to the caller's buffer.
///
/// The mirror of `hw/load_session.zig`'s `Extent`. The offsets are the core's
/// (`file_offset` on one side, `slot` on the other); nothing here is derived.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyExtent {
    pub src_offset: u64,
    pub dst_offset: u64,
    /// Source bytes: the checkpoint's own dtype, which is what the mapping
    /// range is bounded by.
    pub len: u64,
    /// Device bytes the destination range covers. Equal to `len` for a raw
    /// extent; E4M3 codes plus FP32 scales for a converted one.
    pub dst_len: u64,
    /// Bytes of one source row; read only by the converted mode.
    pub row_bytes: u32,
    /// `EXTENT_MODE_RAW` copies, `EXTENT_MODE_E4M3` quantises.
    pub mode: u32,
}

/// The copy's two fill modes, mirroring `hw/load_session.zig`'s tags.
pub const EXTENT_MODE_RAW: u32 = 0;
pub const EXTENT_MODE_E4M3: u32 = 1;
/// int8 codes with one FP32 scale per 32 contracted elements
/// (`dense_int8.Resident`, `INFERNO_DENSE_INT8`).
pub const EXTENT_MODE_Q8: u32 = 2;
/// `hw/load_session.zig`'s `extent_mode_hc8`: int8 codes with one **fp16**
/// scale per [`HC8_BLOCK_ELEMENTS`] contracted elements — the hyper-connection
/// mix matrices' format (`core/src/weights/hyper_hc8.zig`).
pub const EXTENT_MODE_HC8: u32 = 3;

/// One dense-E4M3 class's share of a converted-set verification.
///
/// The mirror of `weights/fp8_verify.zig`'s `inferno_fp8_class`: the rows and
/// bytes the class covers, and whether every one of them matched the
/// quantiser.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Fp8ClassVerify {
    /// `dense_fp8.Class` as its tag value; the Zig side prints its name.
    pub class: u32,
    /// Whitelisted tensors of this class compared.
    pub members: u32,
    /// Source rows those tensors hold.
    pub rows: u64,
    /// E4M3 codes read back and compared.
    pub codes_bytes: u64,
    /// FP32 scale bytes read back and compared.
    pub scale_bytes: u64,
    /// 1 when every byte of every member of this class matched.
    pub matched: u32,
    pub padding: u32,
}

/// The converted set read back off the device and compared with the quantiser.
///
/// The mirror of `weights/fp8_verify.zig`'s `inferno_fp8_verify`. Both hashes
/// are `SHA-256` of `dense_fp8.Provenance`: `device_hash` from the bytes the
/// device holds, `source_hash` from the host quantisation of the same rows,
/// which is the value Part 1's conversion report prints.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8Verify {
    pub members: u32,
    pub ranks: u32,
    pub extents: u32,
    pub source_bytes: u64,
    pub codes_bytes: u64,
    pub scale_bytes: u64,
    pub device_hash: [u8; 32],
    pub source_hash: [u8; 32],
    /// 1 when every byte compared equal.
    pub matched: u32,
    pub classes: u32,
    pub per_class: [Fp8ClassVerify; CLASS_COUNT],
    pub elapsed_ns: u64,
}

/// `dense_fp8.Class`'s length, from the generated ABI (`per_class`'s size).
pub const CLASS_COUNT: usize = 11;

impl Fp8Verify {
    /// A zeroed record, so a refused call leaves numbers rather than
    /// uninitialised bytes in the caller's hands.
    pub fn blank() -> Fp8Verify {
        Fp8Verify {
            members: 0,
            ranks: 0,
            extents: 0,
            source_bytes: 0,
            codes_bytes: 0,
            scale_bytes: 0,
            device_hash: [0u8; 32],
            source_hash: [0u8; 32],
            matched: 0,
            classes: 0,
            per_class: [Fp8ClassVerify::default(); CLASS_COUNT],
            elapsed_ns: 0,
        }
    }
}

/// Bytes the core's staging buffer covers: one copy chunk.
pub const CHUNK_BYTES: u64 = 1 << 26;

/// The core's witness fold: `hash = hash * prime + byte`, in byte order.
///
/// The same fold `hw/load_session.zig` applies to a device read-back, so the
/// two values are comparable rather than "close". The prime lives in
/// [`crate::load::WITNESS_PRIME`], which is where the module doc defines the
/// witness; this is only the code.
pub fn witness_fold(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0;
    for byte in bytes {
        hash = hash
            .wrapping_mul(crate::load::WITNESS_PRIME)
            .wrapping_add(u64::from(*byte));
    }
    hash
}

unsafe extern "C" {
    fn inferno_plan_rank_count() -> u32;
    fn inferno_plan_open(
        directory: *const c_char,
        length: u32,
        context_tokens: u32,
        out: *mut *mut inferno_load_session,
    ) -> i32;
    fn inferno_plan_close(session: *mut inferno_load_session);
    fn inferno_plan_file_count(session: *const inferno_load_session) -> u32;
    fn inferno_plan_file_at(
        session: *const inferno_load_session,
        index: u32,
        out: *mut CoreLoadFile,
    ) -> i32;
    fn inferno_plan_build(
        session: *mut inferno_load_session,
        vram_bytes: *const u64,
        modules_bytes: *const u64,
        count: u32,
        dense_mode: u32,
    ) -> i32;
    fn inferno_plan_rank(
        session: *const inferno_load_session,
        rank: u32,
        out: *mut CoreRankPlan,
    ) -> i32;
    fn inferno_plan_totals(session: *const inferno_load_session, out: *mut CoreLoadTotal) -> i32;
    fn inferno_plan_extents(
        session: *const inferno_load_session,
        rank: u32,
        out: *mut Extent,
        capacity: u64,
    ) -> u64;
    fn inferno_load_open(device_index: u32, out: *mut *mut inferno_load_device) -> i32;
    fn inferno_load_free_vram(session: *const inferno_load_device, out: *mut u64) -> i32;
    fn inferno_load_arena(session: *mut inferno_load_device, bytes: u64) -> i32;
    fn inferno_load_extents(
        session: *mut inferno_load_device,
        extents: *const CopyExtent,
        count: u32,
        base: *const u8,
    ) -> i32;
    fn inferno_load_witness(
        session: *mut inferno_load_device,
        dst_offset: u64,
        len: u64,
        out: *mut u64,
    ) -> i32;
    fn inferno_load_read_back(
        session: *mut inferno_load_device,
        dst_offset: u64,
        len: u64,
        out: *mut u8,
    ) -> i32;
    fn inferno_dense_fp8_quantise_rows(
        source: *const u8,
        row_bytes: u32,
        rows: u32,
        codes: *mut u8,
        scales: *mut f32,
    ) -> i32;
    fn inferno_dense_int8_quantise_rows(
        source: *const u8,
        row_bytes: u32,
        rows: u32,
        codes: *mut i8,
        scales: *mut f32,
    ) -> i32;

    /// `load_api.inferno_hc8_quantise_rows`: the reference producer for the
    /// `.hc8` extents, whose scales are **fp16 bits** rather than f32.
    fn inferno_hc8_quantise_rows(
        source: *const u8,
        row_bytes: u32,
        rows: u32,
        codes: *mut i8,
        scales: *mut u16,
    ) -> i32;
    fn inferno_load_verify_fp8(
        plan: *const inferno_load_session,
        devices: *const *mut inferno_load_device,
        count: u32,
        out: *mut Fp8Verify,
    ) -> i32;
    fn inferno_copy_baseline(
        session: *mut inferno_load_device,
        bytes: u64,
        samples: u32,
        out: *mut CopyBaseline,
    ) -> i32;
    fn inferno_load_close(session: *mut inferno_load_device);
    fn inferno_model_open_loaded(
        plan: *const inferno_load_session,
        session: *mut inferno_load_device,
        rank: u32,
        copies: *const CopyExtent,
        count: u64,
        out: *mut *mut inferno_loaded_model,
    ) -> i32;
    fn inferno_model_close_loaded(model: *mut inferno_loaded_model);
    fn inferno_model_connect_loaded(
        model: *mut inferno_loaded_model,
        peers: *const *mut inferno_loaded_model,
        count: u32,
    ) -> i32;
    fn inferno_model_logits_loaded(
        model: *mut inferno_loaded_model,
        ids: *const u32,
        count: u32,
        out: *mut f32,
        capacity: u64,
        stats: *mut LogitsStats,
    ) -> i32;
    fn inferno_model_layer_probe_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        out: *mut TensorReport,
        capacity: u64,
        count: *mut u32,
        elapsed_ns: *mut u64,
    ) -> i32;
    fn inferno_model_block_rows_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        rows: *mut u32,
        first_row: *mut u32,
    ) -> i32;
    fn inferno_model_run_gdn_block_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        ids: *const u32,
        count: u32,
        out: *mut f32,
        capacity: u64,
        report: *mut BlockReport,
    ) -> i32;
    fn inferno_model_reset_gdn_block_loaded(model: *mut inferno_loaded_model, layer: u32) -> i32;
    fn inferno_model_run_attention_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        ids: *const u32,
        count: u32,
        digest: *mut u64,
    ) -> i32;
    fn inferno_model_reset_attention_loaded(model: *mut inferno_loaded_model, layer: u32) -> i32;
    fn inferno_model_measure_attention_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        ids: *const u32,
        count: u32,
        report: *mut AttentionReport,
    ) -> i32;
    fn inferno_model_run_phases_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        ids: *const u32,
        count: u32,
        report: *mut PhaseReport,
    ) -> i32;
    fn inferno_model_ple_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        ids: *const u32,
        count: u32,
        report: *mut PleReport,
    ) -> i32;
    fn inferno_model_mixer_loaded(
        model: *mut inferno_loaded_model,
        ids: *const u32,
        count: u32,
        report: *mut MixerReport,
    ) -> i32;
    fn inferno_model_run_moe_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        ids: *const u32,
        count: u32,
        report: *mut MoeReport,
    ) -> i32;
    fn inferno_model_layer_total_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        ids: *const u32,
        count: u32,
        report: *mut LayerTotalReport,
    ) -> i32;
    fn inferno_model_cold_slab_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        expert: u32,
        report: *mut ColdSlabReport,
    ) -> i32;
    fn inferno_model_tier_slab_loaded(
        model: *mut inferno_loaded_model,
        layer: u32,
        expert: u32,
        report: *mut TierSlabReport,
    ) -> i32;
    fn inferno_model_forward_loaded(
        model: *mut inferno_loaded_model,
        ids: *const u32,
        count: u32,
        report: *mut ForwardReport,
    ) -> i32;
    fn inferno_model_forward_logits_loaded(
        model: *mut inferno_loaded_model,
        ids: *const u32,
        count: u32,
        out: *mut f32,
        capacity: u64,
        report: *mut ForwardReport,
    ) -> i32;
    fn inferno_model_reset_loaded(model: *mut inferno_loaded_model) -> i32;
    fn inferno_model_prefill_limits_loaded(
        model: *mut inferno_loaded_model,
        out: *mut PrefillLimits,
    ) -> i32;
    fn inferno_model_head_band_loaded(
        model: *mut inferno_loaded_model,
        first: u32,
        band: u32,
        out: *mut f32,
        capacity: u64,
    ) -> i32;
}

/// Why the core refused a call.
#[derive(Debug)]
pub enum LoadError {
    /// The arguments were unusable (empty path, zero context, null handle).
    InvalidArgument,
    /// A rank or file index past the end.
    OutOfRange,
    /// The directory does not hold a checkpoint this build can type.
    NoCheckpoint,
    /// The plan was refused: the checkpoint does not fit the measured VRAM, or
    /// a second plan was asked for on one session.
    Refused,
    /// The capacity guard refused the arena: the request is past the free VRAM it
    /// measured when it decided, and nothing was allocated or copied. It is the
    /// one refusal that cannot come from the driver, which is what lets a caller —
    /// and a test — tell "it would not fit" from "the allocation failed".
    Capacity,
    /// Fewer devices than ranks, so free VRAM cannot be measured. A caller on a
    /// machine that is not this one skips; it is not a failure of the tree.
    NoDevices,
    /// A device call or a kernel refused.
    Device,
    /// The arena and the walk disagree about where a tensor lives, or the copy
    /// instructions are not the walk's. Stop and report: never a tolerance.
    OffsetMismatch,
    /// A tensor the forward needs is missing, or its dtype or shape is not the
    /// one the checkpoint's own header declares.
    Tensor,
    /// A file name was not UTF-8.
    NameNotUtf8,
    /// A second sequence, or a model-level forward/reset, while one is open.
    SequenceOpen,
    /// The handle names no live sequence: closed, or its cell was reused.
    StaleSequence,
    /// The sequence's model was closed, so its state is gone.
    ModelClosed,
    /// The sequence was opened with no prompt ids.
    EmptyPrompt,
    /// The sequence's position and the caches disagree: the KV is not its.
    SequenceState,
    /// A block checkpoint cannot answer: none was reserved by the plan, every
    /// reserved set is issued, or nothing was captured into the one it owns.
    CheckpointUnavailable,
    /// The block-checkpoint handle is not a live issuance.
    StaleCheckpoint,
    /// The KV rows the call names are not rows this sequence may read: an import
    /// that leaves a gap, or a checkpoint restore past the valid rows.
    KvRowsNotValid,
    /// The core answered with a code this build does not know.
    UnknownCode(i32),
}

impl fmt::Display for LoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::InvalidArgument => write!(formatter, "the core refused the arguments"),
            LoadError::OutOfRange => write!(formatter, "an index was past the end"),
            LoadError::NoCheckpoint => write!(
                formatter,
                "the directory does not hold a checkpoint (is INFERNO_MODEL_DIR set?)"
            ),
            LoadError::Refused => write!(formatter, "the core refused the plan"),
            LoadError::Capacity => write!(
                formatter,
                "the request is past the free VRAM the capacity guard measured"
            ),
            LoadError::NoDevices => write!(
                formatter,
                "the core sees fewer GPUs than ranks, so it cannot measure free VRAM"
            ),
            LoadError::Device => write!(formatter, "a device call or a kernel refused"),
            LoadError::OffsetMismatch => write!(
                formatter,
                "the arena does not hold the tensor the walk named at that offset"
            ),
            LoadError::Tensor => write!(
                formatter,
                "a tensor is missing, or its dtype or shape is not the declared one"
            ),
            LoadError::NameNotUtf8 => write!(formatter, "a file name was not UTF-8"),
            LoadError::SequenceOpen => write!(
                formatter,
                "a sequence already owns the model's KV and recurrence"
            ),
            LoadError::StaleSequence => write!(
                formatter,
                "the sequence handle is not a live issuance (closed or reused)"
            ),
            LoadError::ModelClosed => write!(
                formatter,
                "the sequence's model was closed, so its state is gone"
            ),
            LoadError::EmptyPrompt => write!(formatter, "a sequence needs at least one prompt id"),
            LoadError::SequenceState => {
                write!(formatter, "the sequence's position and the caches disagree")
            }
            LoadError::CheckpointUnavailable => write!(
                formatter,
                "no block checkpoint is available (did the plan reserve one?)"
            ),
            LoadError::StaleCheckpoint => write!(
                formatter,
                "the checkpoint handle is not a live issuance (released or reused)"
            ),
            LoadError::KvRowsNotValid => {
                write!(
                    formatter,
                    "the KV rows are not this sequence's (import them before restoring)"
                )
            }
            LoadError::UnknownCode(code) => write!(formatter, "the core answered {code}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Turns a core code into a `Result`.
pub(crate) fn check(code: i32) -> Result<(), LoadError> {
    match code {
        CODE_OK => Ok(()),
        CODE_INVALID_ARGUMENT => Err(LoadError::InvalidArgument),
        CODE_OUT_OF_RANGE => Err(LoadError::OutOfRange),
        CODE_NO_CHECKPOINT => Err(LoadError::NoCheckpoint),
        CODE_REFUSED => Err(LoadError::Refused),
        CODE_CAPACITY => Err(LoadError::Capacity),
        CODE_NO_DEVICES => Err(LoadError::NoDevices),
        CODE_OFFSET_MISMATCH => Err(LoadError::OffsetMismatch),
        CODE_TENSOR => Err(LoadError::Tensor),
        CODE_DEVICE => Err(LoadError::Device),
        CODE_SEQUENCE_OPEN => Err(LoadError::SequenceOpen),
        CODE_STALE_SEQUENCE => Err(LoadError::StaleSequence),
        CODE_MODEL_CLOSED => Err(LoadError::ModelClosed),
        CODE_EMPTY_PROMPT => Err(LoadError::EmptyPrompt),
        CODE_SEQUENCE_STATE => Err(LoadError::SequenceState),
        CODE_CHECKPOINT_UNAVAILABLE => Err(LoadError::CheckpointUnavailable),
        CODE_STALE_CHECKPOINT => Err(LoadError::StaleCheckpoint),
        CODE_KV_ROWS_NOT_VALID => Err(LoadError::KvRowsNotValid),
        other => Err(LoadError::UnknownCode(other)),
    }
}

/// One weights file, as the core typed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadFile {
    pub name: String,
    pub file_bytes: u64,
    pub header_bytes: u64,
    pub data_start: u64,
    pub data_complete: bool,
}

impl LoadFile {
    /// Bytes of tensor payload the header accounts for.
    pub fn payload_bytes(&self) -> u64 {
        self.file_bytes.saturating_sub(self.data_start)
    }
}

/// The typed checkpoint and its plan, owned by the core until `Drop`.
pub struct Session {
    handle: *mut inferno_load_session,
    rank_count: u32,
}

impl Session {
    /// Types every weights file under `directory` and holds them mapped.
    ///
    /// The path comes from the caller and there is no default: a 132 GB
    /// artifact is named by whoever asks for it.
    pub fn open(directory: &Path, context_tokens: u32) -> Result<Session, LoadError> {
        let bytes = directory.as_os_str().as_bytes();
        let name = CString::new(bytes).map_err(|_| LoadError::InvalidArgument)?;
        let mut handle: *mut inferno_load_session = std::ptr::null_mut();
        // SAFETY: `name` is a NUL terminated path that outlives the call, and
        // `handle` is a valid out-parameter for the duration of it.
        let code = unsafe {
            inferno_plan_open(
                name.as_ptr(),
                u32::try_from(bytes.len()).map_err(|_| LoadError::InvalidArgument)?,
                context_tokens,
                &mut handle,
            )
        };
        check(code)?;
        if handle.is_null() {
            return Err(LoadError::Refused);
        }
        // SAFETY: the core answers its own rank count; it is not a size this
        // crate may derive.
        let rank_count = unsafe { inferno_plan_rank_count() };
        Ok(Session { handle, rank_count })
    }

    /// Ranks the engine plans for.
    pub fn rank_count(&self) -> u32 {
        self.rank_count
    }

    /// How many weights files the checkpoint has.
    pub fn file_count(&self) -> u32 {
        // SAFETY: the handle is live until `Drop`.
        unsafe { inferno_plan_file_count(self.handle) }
    }

    /// One file record. The name is copied out, so nothing borrows the session.
    pub fn file(&self, index: u32) -> Result<LoadFile, LoadError> {
        let mut record = CoreLoadFile {
            name: std::ptr::null(),
            name_bytes: 0,
            file_bytes: 0,
            header_bytes: 0,
            data_start: 0,
            data_complete: 0,
            padding: [0; 7],
        };
        // SAFETY: the handle is live and `record` is a valid out-parameter.
        check(unsafe { inferno_plan_file_at(self.handle, index, &mut record) })?;
        if record.name.is_null() || record.name_bytes == 0 {
            return Err(LoadError::Refused);
        }
        let length = usize::try_from(record.name_bytes).map_err(|_| LoadError::Refused)?;
        // SAFETY: the core guarantees a name of `name_bytes` bytes that lives as
        // long as the session, which this borrow does not outlive.
        let name = unsafe { std::slice::from_raw_parts(record.name, length) };
        Ok(LoadFile {
            name: std::str::from_utf8(name)
                .map_err(|_| LoadError::NameNotUtf8)?
                .to_owned(),
            file_bytes: record.file_bytes,
            header_bytes: record.header_bytes,
            data_start: record.data_start,
            data_complete: record.data_complete != 0,
        })
    }

    /// Every file record, in `file_index` order.
    pub fn files(&self) -> Result<Vec<LoadFile>, LoadError> {
        let count = self.file_count();
        let mut files = Vec::with_capacity(count as usize);
        for index in 0..count {
            files.push(self.file(index)?);
        }
        Ok(files)
    }

    /// Builds every rank's plan against `vram_bytes`, one entry per rank.
    ///
    /// A zero entry asks the core to measure that rank's free VRAM, which is
    /// the production path; the numbers themselves are the core's answer.
    pub fn plan(&mut self, vram_bytes: &[u64], dense_mode: DenseMode) -> Result<(), LoadError> {
        if vram_bytes.len() != self.rank_count as usize {
            return Err(LoadError::InvalidArgument);
        }
        // SAFETY: the slice is `rank_count` entries and outlives the call. A
        // null modules pointer asks the core to measure that term on every
        // rank, which is the only honest source for it: Rust cannot name a
        // CUDA call, and a figure from here would be a constant.
        check(unsafe {
            inferno_plan_build(
                self.handle,
                vram_bytes.as_ptr(),
                std::ptr::null(),
                self.rank_count,
                dense_mode as u32,
            )
        })
    }

    /// One rank's decision, copied out.
    pub fn rank_plan(&self, rank: u32) -> Result<CoreRankPlan, LoadError> {
        let mut record = CoreRankPlan::default();
        // SAFETY: the handle is live and `record` is a valid out-parameter.
        check(unsafe { inferno_plan_rank(self.handle, rank, &mut record) })?;
        Ok(record)
    }

    /// The checkpoint totals, copied out.
    pub fn totals(&self) -> Result<CoreLoadTotal, LoadError> {
        let mut record = CoreLoadTotal::default();
        // SAFETY: the handle is live and `record` is a valid out-parameter.
        check(unsafe { inferno_plan_totals(self.handle, &mut record) })?;
        Ok(record)
    }

    /// One rank's byte ranges, in the order the walk emits them.
    ///
    /// The order is load-bearing: it is the order the bytes are copied, and the
    /// witness `weights/shard.zig` reports folds one byte group per extent in
    /// exactly this sequence.
    pub fn extents(&self, rank: u32) -> Result<Vec<Extent>, LoadError> {
        // SAFETY: the handle is live; a null buffer with zero capacity asks for
        // the count the core would write.
        let required = unsafe { inferno_plan_extents(self.handle, rank, std::ptr::null_mut(), 0) };
        if required == 0 {
            return Err(LoadError::OutOfRange);
        }
        let mut extents = vec![
            Extent {
                slot: 0,
                file_offset: 0,
                byte_len: 0,
                first_row: 0,
                rows: 0,
                file_index: 0,
                slab: 0,
                role: 0,
                layer: 0,
                slot_bytes: 0,
                mode: 0,
                padding: 0,
            };
            usize::try_from(required).map_err(|_| LoadError::Refused)?
        ];
        // SAFETY: the buffer holds `required` records, which is what the core
        // writes.
        let written =
            unsafe { inferno_plan_extents(self.handle, rank, extents.as_mut_ptr(), required) };
        if written != required {
            return Err(LoadError::Refused);
        }
        Ok(extents)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: the handle came from `inferno_plan_open` and is closed
            // exactly once, here.
            unsafe { inferno_plan_close(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// One rank's device session: the core's context, arena, stream and staging
/// buffer, driven from here.
///
/// The type is a client of the core in the only direction that is safe: it
/// never computes a size (`inferno_load_arena` is called with the arena bytes
/// the plan answered), never allocates device memory of its own, and lends its
/// bytes as a `&[u8]` so a pointer cannot outlive the copy.
pub struct DeviceSession {
    handle: *mut inferno_load_device,
    device_index: u32,
}

impl DeviceSession {
    /// Opens one device: retains its context and prepares the staging buffer. No
    /// arena yet — that is sized from the plan, and the guard that decides
    /// whether the size fits measures free VRAM when it decides.
    pub fn open(device_index: u32) -> Result<DeviceSession, LoadError> {
        let mut handle: *mut inferno_load_device = std::ptr::null_mut();
        // SAFETY: `handle` is a valid out-parameter for the call.
        check(unsafe { inferno_load_open(device_index, &mut handle) })?;
        if handle.is_null() {
            return Err(LoadError::Refused);
        }
        Ok(DeviceSession {
            handle,
            device_index,
        })
    }

    /// Which device this session drives, as the caller asked for it.
    pub fn device_index(&self) -> u32 {
        self.device_index
    }

    /// Free device bytes on this session's device, measured now.
    ///
    /// Live, not the figure the session saw when it opened: the same measurement
    /// the capacity guard makes, so a caller reasoning about what fits and the
    /// guard deciding whether it fits answer from one kind of number.
    pub fn free_vram(&self) -> Result<u64, LoadError> {
        let mut bytes: u64 = 0;
        // SAFETY: the handle is live until `Drop`.
        check(unsafe { inferno_load_free_vram(self.handle, &mut bytes) })?;
        Ok(bytes)
    }

    /// Allocates the one arena, with the size the plan answered. A request past
    /// the free VRAM at this call is refused with [`LoadError::Capacity`] before
    /// the driver is asked; a second call is refused by the core, so the session
    /// cannot end up with two arenas.
    pub fn arena(&mut self, bytes: u64) -> Result<(), LoadError> {
        // SAFETY: the handle is live and this is the only place the arena is
        // sized.
        check(unsafe { inferno_load_arena(self.handle, bytes) })
    }

    /// Copies one group of ranges out of `base`, synchronously.
    ///
    /// `base` is the mapping the ranges are relative to, and the borrow is the
    /// contract: it cannot outlive the call, and the core stores no pointer.
    /// The source-side bounds are checked here because they are the one thing
    /// the core cannot see.
    pub fn copy(&mut self, extents: &[CopyExtent], base: &[u8]) -> Result<(), LoadError> {
        if extents.is_empty() {
            return Ok(());
        }
        for extent in extents {
            let end = extent.src_offset.checked_add(extent.len);
            match end {
                Some(end) if end <= base.len() as u64 && extent.len > 0 => {}
                _ => return Err(LoadError::InvalidArgument),
            }
        }
        let count = u32::try_from(extents.len()).map_err(|_| LoadError::OutOfRange)?;
        // SAFETY: the slice is `count` records and outlives the call; `base` is
        // a borrow of the whole mapping and every range was proved inside it.
        check(unsafe { inferno_load_extents(self.handle, extents.as_ptr(), count, base.as_ptr()) })
    }

    /// Reads `len` bytes back off the device and answers with the witness fold
    /// over them, for the caller to compare with its own.
    /// Times `bytes` of host-to-device copy on one stream and on four, a median
    /// of `samples` passes each. No arena is needed: the buffers are the call's
    /// own, so this works on a fresh session.
    pub fn copy_baseline(&mut self, bytes: u64, samples: u32) -> Result<CopyBaseline, LoadError> {
        let mut report = CopyBaseline::default();
        // SAFETY: the handle is live and `report` is a valid out-parameter.
        check(unsafe { inferno_copy_baseline(self.handle, bytes, samples, &mut report) })?;
        Ok(report)
    }

    pub fn witness(&mut self, dst_offset: u64, len: u64) -> Result<u64, LoadError> {
        let mut hash: u64 = 0;
        // SAFETY: the handle is live and `hash` is a valid out-parameter.
        check(unsafe { inferno_load_witness(self.handle, dst_offset, len, &mut hash) })?;
        Ok(hash)
    }

    /// Reads `len` device bytes at `dst_offset` back and hands them to the
    /// caller.
    ///
    /// `witness` answers a fold, which is all a comparison against this file's
    /// own copy needs. A converted extent's device bytes have to be compared
    /// against the **quantiser**, so the caller has to hold both sides and a
    /// fold cannot name the byte that differs.
    pub fn read_back(&mut self, dst_offset: u64, len: u64) -> Result<Vec<u8>, LoadError> {
        let size = usize::try_from(len).map_err(|_| LoadError::OutOfRange)?;
        let mut bytes = vec![0u8; size];
        if size == 0 {
            return Err(LoadError::InvalidArgument);
        }
        // SAFETY: the handle is live, the range was proved inside the arena by
        // the core, and `bytes` is `len` long.
        check(unsafe { inferno_load_read_back(self.handle, dst_offset, len, bytes.as_mut_ptr()) })?;
        Ok(bytes)
    }

    /// The core's handle, for the calls that take a device session as one
    /// argument of several (`inferno_model_open_loaded`).
    pub(crate) fn raw(&mut self) -> *mut inferno_load_device {
        self.handle
    }
}

impl Session {
    /// The core's handle, for the calls that take a plan session as one
    /// argument of several.
    pub(crate) fn raw(&self) -> *const inferno_load_session {
        self.handle
    }
}

/// The E4M3 codes and FP32 scales the quantiser produces for `rows` BF16 rows
/// of `source`.
///
/// The arithmetic is `dense_fp8.quantiseRow`'s — the same function the copy
/// applies to fill a converted slot — so a comparison against this is a
/// comparison against the producer, not against a second implementation that
/// could agree with itself.
pub fn quantise_rows(
    source: &[u8],
    row_bytes: u32,
    rows: u32,
) -> Result<(Vec<u8>, Vec<f32>), LoadError> {
    if row_bytes == 0 || rows == 0 || !row_bytes.is_multiple_of(2) {
        return Err(LoadError::InvalidArgument);
    }
    let span = usize::try_from(row_bytes).map_err(|_| LoadError::OutOfRange)?;
    let count = usize::try_from(rows).map_err(|_| LoadError::OutOfRange)?;
    let expected = span.checked_mul(count).ok_or(LoadError::OutOfRange)?;
    if source.len() < expected {
        return Err(LoadError::InvalidArgument);
    }
    let cols = span / 2;
    let mut codes = vec![0u8; cols * count];
    let mut scales = vec![0f32; count];
    // SAFETY: `source` holds `rows * row_bytes` bytes and both output buffers
    // are sized from the same two numbers, which the core writes exactly.
    check(unsafe {
        inferno_dense_fp8_quantise_rows(
            source.as_ptr(),
            row_bytes,
            rows,
            codes.as_mut_ptr(),
            scales.as_mut_ptr(),
        )
    })?;
    Ok((codes, scales))
}

/// The int8 codes and FP32 scales the quantiser produces for `rows` BF16 rows of
/// `source`, i.e. one f32 per 32 contracted elements - or one per row when
/// [`q8_scales_per_row`] says the fold-free layout is on.
///
/// The arithmetic is `dense_int8.quantiseRows`'s — the function the copy applies
/// to fill a q8 slot — so a comparison against this is a comparison against the
/// producer, exactly as `quantise_rows` is for the E4M3 layout.
pub fn quantise_rows_q8(
    source: &[u8],
    row_bytes: u32,
    rows: u32,
) -> Result<(Vec<u8>, Vec<f32>), LoadError> {
    if row_bytes == 0 || rows == 0 || !row_bytes.is_multiple_of(2) {
        return Err(LoadError::InvalidArgument);
    }
    let span = usize::try_from(row_bytes).map_err(|_| LoadError::OutOfRange)?;
    let count = usize::try_from(rows).map_err(|_| LoadError::OutOfRange)?;
    let expected = span.checked_mul(count).ok_or(LoadError::OutOfRange)?;
    if source.len() < expected {
        return Err(LoadError::InvalidArgument);
    }
    let cols = span / 2;
    if !cols.is_multiple_of(Q8_BLOCK_ELEMENTS) {
        return Err(LoadError::InvalidArgument);
    }
    let blocks = q8_scales_per_row(cols as u64)?;
    let mut codes = vec![0u8; cols * count];
    let mut scales = vec![0f32; blocks * count];
    // SAFETY: `source` holds `rows * row_bytes` bytes and both output buffers are
    // sized from the same two numbers, which the core writes exactly.
    check(unsafe {
        inferno_dense_int8_quantise_rows(
            source.as_ptr(),
            row_bytes,
            rows,
            codes.as_mut_ptr().cast(),
            scales.as_mut_ptr(),
        )
    })?;
    Ok((codes, scales))
}

/// The int8 codes and **fp16** block scales the hc8 quantiser produces for
/// `rows` BF16 rows of `source`: one scale per [`HC8_BLOCK_ELEMENTS`] contracted
/// elements, returned as raw fp16 bits.
///
/// The arithmetic is `hyper_hc8.quantiseRows`'s — the function the copy applies
/// to fill an hc8 slot — so a comparison against this is a comparison against
/// the producer, exactly as `quantise_rows_q8` is for the dense int8 layout.
pub fn quantise_rows_hc8(
    source: &[u8],
    row_bytes: u32,
    rows: u32,
) -> Result<(Vec<u8>, Vec<u16>), LoadError> {
    if row_bytes == 0 || rows == 0 || !row_bytes.is_multiple_of(2) {
        return Err(LoadError::InvalidArgument);
    }
    let span = usize::try_from(row_bytes).map_err(|_| LoadError::OutOfRange)?;
    let count = usize::try_from(rows).map_err(|_| LoadError::OutOfRange)?;
    let expected = span.checked_mul(count).ok_or(LoadError::OutOfRange)?;
    if source.len() < expected {
        return Err(LoadError::InvalidArgument);
    }
    let cols = span / 2;
    if !cols.is_multiple_of(HC8_BLOCK_ELEMENTS) {
        return Err(LoadError::InvalidArgument);
    }
    let blocks = cols / HC8_BLOCK_ELEMENTS;
    let mut codes = vec![0u8; cols * count];
    let mut scales = vec![0u16; blocks * count];
    // SAFETY: `source` holds `rows * row_bytes` bytes and both output buffers
    // are sized from the same two numbers, which the core writes exactly.
    check(unsafe {
        inferno_hc8_quantise_rows(
            source.as_ptr(),
            row_bytes,
            rows,
            codes.as_mut_ptr().cast(),
            scales.as_mut_ptr(),
        )
    })?;
    Ok((codes, scales))
}

/// Contracted elements sharing one fp16 block scale in the hc8 layout
/// (`hyper_hc8.block_elements`).
pub const HC8_BLOCK_ELEMENTS: usize = 32;

/// FP32 scales one output row of a q8 matrix carries **in the layout the core is
/// running**: one per 32 contracted elements, or one for the whole row when
/// `INFERNO_DENSE_INT8_FOLDFREE` selects the per-row layout.
///
/// `core/src/weights/dense_int8.zig`'s `blocksPerRow` is the producer's answer
/// and this is the verifier's copy of the same reading of the same switch: the
/// load's byte comparison sizes its buffer and its scale offset from here, so it
/// cannot ask the core for `rows * cols / 32` f32 and then compare that slice
/// with a per-row write.
pub fn q8_scales_per_row(cols: u64) -> Result<usize, LoadError> {
    if !cols.is_multiple_of(Q8_BLOCK_ELEMENTS as u64) {
        return Err(LoadError::InvalidArgument);
    }
    if foldfree_enabled() {
        return Ok(1);
    }
    let blocks =
        usize::try_from(cols / Q8_BLOCK_ELEMENTS as u64).map_err(|_| LoadError::OutOfRange)?;
    if blocks == 0 {
        return Err(LoadError::InvalidArgument);
    }
    Ok(blocks)
}

/// The fold-free switch, read the way `dense_int8.foldfreeEnabled` reads it:
/// absent, empty or `0` is off, anything else is on.
fn foldfree_enabled() -> bool {
    matches!(
        std::env::var("INFERNO_DENSE_INT8_FOLDFREE"),
        Ok(value) if !value.is_empty() && value != "0"
    )
}

/// Bytes one q8 block scale occupies in the layout the core is running: 4 for
/// the shipped f32 scale, 2 under `INFERNO_Q8_SCALES_F16`
/// (`core/src/weights/dense_int8.zig`'s `scaleBytes`).
///
/// The verifier sizes its scale offsets from here, so it cannot read a
/// four-byte scale out of a region the copy filled with two-byte ones.
pub fn q8_scale_bytes() -> usize {
    if q8_scales_f16() { 2 } else { 4 }
}

/// The f16 block-scale switch, read the way `dense_int8.scalesF16Enabled` reads
/// it: **absent is ON** since W13-STACK (2026-12-19, the B-RN default); `0`,
/// `off` or `false` turns it off (the f32 layout).
pub fn q8_scales_f16() -> bool {
    match std::env::var("INFERNO_Q8_SCALES_F16") {
        Err(_) => true,
        Ok(value) => !(value == "0" || value == "off" || value == "false"),
    }
}

/// The scale region's bytes for the f32 scales the core's quantiser returns:
/// their little-endian f32 words in the shipped layout, or their little-endian
/// **f16** halves under the arm. Under the arm the core's quantiser already
/// returns exact f16 values (`dense_int8.f16BlockScale`), so this conversion is
/// the lossless 2-byte encoding; `f32_to_f16_bits` is the same round-to-nearest-
/// even the f32 layout's narrowing uses and catches any drift from it.
///
pub fn q8_scale_region(scales: &[f32]) -> Vec<u8> {
    if q8_scales_f16() {
        scales
            .iter()
            .flat_map(|scale| f32_to_f16_bits(*scale).to_le_bytes())
            .collect()
    } else {
        scales
            .iter()
            .flat_map(|scale| scale.to_bits().to_le_bytes())
            .collect()
    }
}

/// IEEE binary32 -> binary16 bits, round to nearest even - the rule the core's
/// `@floatCast(f16)` applies and the device's `__half2float` inverts exactly.
///
/// Written out rather than called because `f16` is not stable in this toolchain;
/// it is a verifier's conversion, so a disagreement with the producer fails the
/// load rather than passing quietly.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        let payload = (mantissa >> 13) as u16;
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7c00 | payload | 0x0200;
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    let significand = 0x0080_0000u32 | mantissa;
    if unbiased < -14 {
        // A subnormal: `significand * 2^(unbiased + 1)` units of 2^-24, and 1024
        // of them is the smallest normal, which this bit pattern already spells.
        let shift = (-unbiased - 1) as u32;
        return sign | round_shift(significand, shift) as u16;
    }
    let rounded = round_shift(significand, 13);
    let (field, carry) = if rounded == 0x800 {
        (0x400u32, 1u32)
    } else {
        (rounded, 0u32)
    };
    let mut biased = (unbiased + 15) as u32 + carry;
    if biased >= 31 {
        return sign | 0x7c00;
    }
    biased <<= 10;
    sign | (biased | (field & 0x3ff)) as u16
}

/// `value >> shift` with the discarded bits rounded to nearest, ties to even.
fn round_shift(value: u32, shift: u32) -> u32 {
    assert!(shift > 0 && shift < 32);

    let quotient = value >> shift;
    let remainder = value & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if remainder > half || (remainder == half && (quotient & 1) == 1) {
        quotient + 1
    } else {
        quotient
    }
}

/// Contracted elements sharing one int8 block scale (`dense_int8.block_elements`).
pub const Q8_BLOCK_ELEMENTS: usize = 32;

/// Verifies a loaded converted set against the quantiser, off the device.
///
/// Every rank's arena is read back — one session per rank, all from the same
/// plan — and each converted extent's codes and scales are compared byte for
/// byte with `dense_fp8.quantiseRow`'s output for the same source rows. The two
/// `SHA-256` provenance hashes in the answer must be equal: the device set
/// reproduced from the bytes it holds, against Part 1's value for the same
/// checkpoint.
pub fn verify_fp8(plan: &Session, devices: &mut [DeviceSession]) -> Result<Fp8Verify, LoadError> {
    let count = u32::try_from(devices.len()).map_err(|_| LoadError::OutOfRange)?;
    let handles: Vec<*mut inferno_load_device> =
        devices.iter_mut().map(|device| device.raw()).collect();
    let mut report = Fp8Verify::blank();
    // SAFETY: the handles are live for the call and the slice of them is
    // `count` long; `report` is a valid out-parameter.
    check(unsafe { inferno_load_verify_fp8(plan.raw(), handles.as_ptr(), count, &mut report) })?;
    Ok(report)
}

impl Drop for DeviceSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: the handle came from `inferno_load_open` and is closed
            // exactly once, here. The core frees the arena before the context.
            unsafe { inferno_load_close(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// The real checkpoint's weights, open for the forward pass (I-017c's bridge).
///
/// This is the client side of `model/loaded.zig`: it lends the core the plan
/// session (manifest plus the walk's extents), the device session holding the
/// arena, and the copy instructions the load issued, and the core answers with
/// a model that binds its views from the walk — or refuses, naming the tensor,
/// if the arena does not hold what the walk named.
///
/// The two sessions must outlive this handle: the arena and the mapping both
/// belong to them, and the model holds no device memory of its own beyond its
/// activation and logit rows.
pub struct LoadedModel {
    handle: *mut inferno_loaded_model,
}

impl LoadedModel {
    /// Binds `rank`'s view of the checkpoint.
    ///
    /// `copies` are `RankLoad::copies`: the load's own instructions, in the
    /// walk's order. They are the evidence the binding check compares against,
    /// so they must come from the load that filled this arena.
    pub fn open(
        plan: &Session,
        device: &mut DeviceSession,
        rank: u32,
        copies: &[CopyExtent],
    ) -> Result<LoadedModel, LoadError> {
        let mut handle: *mut inferno_loaded_model = std::ptr::null_mut();
        let count = u64::try_from(copies.len()).map_err(|_| LoadError::OutOfRange)?;
        // SAFETY: both session handles are live for the call, `copies` holds
        // `count` records, and `handle` is a valid out-parameter.
        check(unsafe {
            inferno_model_open_loaded(
                plan.raw(),
                device.raw(),
                rank,
                copies.as_ptr(),
                count,
                &mut handle,
            )
        })?;
        if handle.is_null() {
            return Err(LoadError::Refused);
        }
        Ok(LoadedModel { handle })
    }

    /// Joins every rank's model into one loaded cluster: `models` is indexed by
    /// rank and every model must already be open over the same checkpoint.
    ///
    /// This is the loaded forward's TP=4 head wiring: each rank keeps its
    /// vocabulary band of `lm_head`, and the forward gathers every rank's band
    /// into a full logits row before the argmax. The models must be stepped
    /// concurrently afterwards — the gather rendezvous waits for all four.
    pub fn connect_cluster(models: &mut [LoadedModel]) -> Result<(), LoadError> {
        let count = u32::try_from(models.len()).map_err(|_| LoadError::OutOfRange)?;
        let handles: Vec<*mut inferno_loaded_model> = models.iter().map(|m| m.handle).collect();
        for model in models.iter_mut() {
            // SAFETY: every handle is a live `LoadedModel` in this slice, the
            // array holds `count` entries, and the core checks the rank set.
            check(unsafe { inferno_model_connect_loaded(model.handle, handles.as_ptr(), count) })?;
        }
        Ok(())
    }

    /// The model's opaque C handle, borrowed by `engine::loaded::Sequence` for
    /// the sequence ABI. `pub(crate)` because the pointer is the boundary's,
    /// not a client's: nothing outside this crate may step a handle directly.
    pub(crate) fn raw(&self) -> *mut inferno_loaded_model {
        self.handle
    }

    /// Runs the head over `ids` and writes `[ids.len()][rows]` logits.
    ///
    /// `out` is the caller's buffer: its length must be exactly the logit
    /// count, so a short buffer is refused by the core rather than truncated.
    /// `rows` comes back in the stats — it is `vocab / ranks`, which no client
    /// may compute for itself.
    pub fn logits(&mut self, ids: &[u32], out: &mut [f32]) -> Result<LogitsStats, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let capacity = u64::try_from(out.len())
            .map_err(|_| LoadError::OutOfRange)?
            .checked_mul(4)
            .ok_or(LoadError::OutOfRange)?;
        let mut stats = LogitsStats::default();
        // SAFETY: the handle is live, `ids` holds `count` ids, `out` holds
        // `capacity` bytes and `stats` is a valid out-parameter.
        check(unsafe {
            inferno_model_logits_loaded(
                self.handle,
                ids.as_ptr(),
                count,
                out.as_mut_ptr(),
                capacity,
                &mut stats,
            )
        })?;
        Ok(stats)
    }

    /// Probes one staged decoder layer against the fp32 oracle.
    ///
    /// The core binds the layer's weight views from the walk, runs the kernel
    /// that will read each matrix, and compares its product with an f32 dot
    /// product over the *same* bytes read out of the checkpoint's mapping — one
    /// reader, no second derivation of an offset. Parameters have no
    /// contraction to get wrong, so their check is the bound bytes against the
    /// mapping's.
    ///
    /// `out` is the caller's record buffer: a short one is refused rather than
    /// truncated. Only layers 0 and 3 are bound (a GatedDeltaNet block and an
    /// indexed-attention block); any other layer is refused by the core.
    pub fn layer_probe(
        &mut self,
        layer: u32,
        out: &mut [TensorReport],
    ) -> Result<(usize, u64), LoadError> {
        if out.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let capacity = u64::try_from(out.len())
            .map_err(|_| LoadError::OutOfRange)?
            .checked_mul(u64::try_from(std::mem::size_of::<TensorReport>()).unwrap_or(u64::MAX))
            .ok_or(LoadError::OutOfRange)?;
        let mut count: u32 = 0;
        let mut elapsed_ns: u64 = 0;
        // SAFETY: the handle is live, `out` holds `capacity` bytes and both
        // out-parameters are valid for the call.
        check(unsafe {
            inferno_model_layer_probe_loaded(
                self.handle,
                layer,
                out.as_mut_ptr(),
                capacity,
                &mut count,
                &mut elapsed_ns,
            )
        })?;
        let written = usize::try_from(count).map_err(|_| LoadError::OutOfRange)?;
        if written > out.len() {
            return Err(LoadError::OutOfRange);
        }
        Ok((written, elapsed_ns))
    }

    /// The width of one staged GDN block's output on this rank, as
    /// `(rows, first_row)`: the `out_proj` rows this rank holds and where they
    /// start in the hidden stream. A client sizes its buffer from this instead
    /// of deriving the split itself.
    pub fn gdn_block_rows(&mut self, layer: u32) -> Result<(u32, u32), LoadError> {
        let mut rows: u32 = 0;
        let mut first_row: u32 = 0;
        // SAFETY: the handle is live and both out-parameters are valid.
        check(unsafe {
            inferno_model_block_rows_loaded(self.handle, layer, &mut rows, &mut first_row)
        })?;
        if rows == 0 {
            return Err(LoadError::Tensor);
        }
        Ok((rows, first_row))
    }

    /// Runs the staged GatedDeltaNet block over `ids` and reports its output.
    ///
    /// The block is the forward's own (`exec.Model.runLoadedBlock`): four
    /// `gemv_bf16` input projections, the causal conv, the chunked UT-scan, the
    /// gated norm and `gemv_bf16` on this rank's `out_proj` rows. The report
    /// carries the relative RMS against `ref/gdn.forward` fed the same
    /// checkpoint bytes widened.
    ///
    /// `out` must hold `ids.len() * rows` values; `rows` is
    /// `gdn_block_rows`'s first number, never derived here.
    pub fn run_gdn_block(
        &mut self,
        layer: u32,
        ids: &[u32],
        out: &mut [f32],
    ) -> Result<BlockReport, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let capacity = u64::try_from(out.len())
            .map_err(|_| LoadError::OutOfRange)?
            .checked_mul(4)
            .ok_or(LoadError::OutOfRange)?;
        let mut report = BlockReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids, `out` holds
        // `capacity` bytes and `report` is a valid out-parameter.
        check(unsafe {
            inferno_model_run_gdn_block_loaded(
                self.handle,
                layer,
                ids.as_ptr(),
                count,
                out.as_mut_ptr(),
                capacity,
                &mut report,
            )
        })?;
        Ok(report)
    }

    /// Runs one staged indexed-attention layer's block — the forward's own —
    /// over `ids`, writing this rank's `stream_out` rows to `out` and returning
    /// a digest of the output and every row's KV selection.
    ///
    /// The block reads the checkpoint's interleaved `q_proj` per head, the
    /// per-head norms, mRoPE, the KV cache carved from the placement's
    /// reservation, the indexer's block scoring and this rank's `o_proj` rows.
    /// Two runs from a reset cache must return the same digest; that is a
    /// determinism claim, not a quality one.
    ///
    pub fn run_attention_block(&mut self, layer: u32, ids: &[u32]) -> Result<u64, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut digest: u64 = 0;
        // SAFETY: the handle is live, `ids` holds `count` ids and `digest` is a
        // valid out-parameter.
        check(unsafe {
            inferno_model_run_attention_loaded(self.handle, layer, ids.as_ptr(), count, &mut digest)
        })?;
        Ok(digest)
    }

    /// Runs the real indexed-attention block — the forward's own — and returns
    /// each phase against `ref/attention.zig` over the same widened bytes, plus
    /// how many rows' KV selections the two agree on.
    pub fn measure_attention(
        &mut self,
        layer: u32,
        ids: &[u32],
    ) -> Result<AttentionReport, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut report = AttentionReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids and `report` is a
        // valid out-parameter.
        check(unsafe {
            inferno_model_measure_attention_loaded(
                self.handle,
                layer,
                ids.as_ptr(),
                count,
                &mut report,
            )
        })?;
        Ok(report)
    }

    /// Zeroes one staged indexed-attention block's caches, so the next
    /// `run_attention_block` starts where the first one did.
    pub fn reset_attention_block(&mut self, layer: u32) -> Result<(), LoadError> {
        // SAFETY: the handle is live.
        check(unsafe { inferno_model_reset_attention_loaded(self.handle, layer) })
    }

    /// Runs the phases around a staged layer's block — `hyperMix`, the
    /// injection, the router and the shared expert — and returns each phase's
    /// relative RMS against its fp32 oracle.
    pub fn run_phases(&mut self, layer: u32, ids: &[u32]) -> Result<PhaseReport, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut report = PhaseReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids and `report` is a
        // valid out-parameter.
        check(unsafe {
            inferno_model_run_phases_loaded(self.handle, layer, ids.as_ptr(), count, &mut report)
        })?;
        Ok(report)
    }

    /// Runs the real PLE layer's block — the forward's own — and returns each
    /// phase against `ref/ple.zig`: the ids, the gather, the two projections,
    /// the gate, the normed conv input, the conv, the ring buffer and the block
    /// output.
    pub fn run_ple(&mut self, layer: u32, ids: &[u32]) -> Result<PleReport, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut report = PleReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids and `report` is a
        // valid out-parameter.
        check(unsafe {
            inferno_model_ple_loaded(self.handle, layer, ids.as_ptr(), count, &mut report)
        })?;
        Ok(report)
    }

    /// Runs the forward's final mixer over `ids`'s embedding row and reports it
    /// against `ref/hc.zig`: the model's last hyper-connection block, with no
    /// injection weights, on the checkpoint's own bf16 bytes. Reported, never
    /// gated (plan.md 7e).
    pub fn run_mixer(&mut self, ids: &[u32]) -> Result<MixerReport, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut report = MixerReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids and `report` is a
        // valid out-parameter.
        check(unsafe {
            inferno_model_mixer_loaded(self.handle, ids.as_ptr(), count, &mut report)
        })?;
        Ok(report)
    }

    /// Runs layer 0's whole routed MoE block through the all-512 expert tier:
    /// 128 hot slabs read in place from the load arena, 384 cold experts pinned
    /// in host memory and fetched through a 12-slab pool. Reports the
    /// per-tensor and combined relative RMS against `ref/moe.zig` and the
    /// hot/cold selection counts. Reported, never gated (plan.md 7e).
    pub fn run_moe(&mut self, layer: u32, ids: &[u32]) -> Result<MoeReport, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut report = MoeReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids and `report` is a
        // valid out-parameter.
        check(unsafe {
            inferno_model_run_moe_loaded(self.handle, layer, ids.as_ptr(), count, &mut report)
        })?;
        Ok(report)
    }

    /// Runs the **one forward's** decoder-layer walk over a loaded layer and
    /// returns every phase of that run plus the layer total against
    /// `ref/layer.forward` over the same widened checkpoint bytes.
    pub fn run_layer_total(
        &mut self,
        layer: u32,
        ids: &[u32],
    ) -> Result<LayerTotalReport, LoadError> {
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut report = LayerTotalReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids and `report` is a
        // valid out-parameter.
        check(unsafe {
            inferno_model_layer_total_loaded(self.handle, layer, ids.as_ptr(), count, &mut report)
        })?;
        Ok(report)
    }

    /// Assembles one cold expert's slab image from the checkpoint mapping and
    /// proves it is the checkpoint's bytes in the slab layout: the image and
    /// the tensors are dequantised independently and must agree exactly.
    pub fn cold_slab(&mut self, layer: u32, expert: u32) -> Result<ColdSlabReport, LoadError> {
        let mut report = ColdSlabReport::default();
        // SAFETY: the handle is live and `report` is a valid out-parameter.
        check(unsafe { inferno_model_cold_slab_loaded(self.handle, layer, expert, &mut report) })?;
        Ok(report)
    }

    /// Resolves one `(layer, expert)` through the whole-model tier and reports
    /// the bytes it served against the image the checkpoint holds for the same
    /// pair. The layer is named because the tier's address space spans the
    /// model: an expert id alone cannot say which layer's slab to read.
    pub fn tier_slab(&mut self, layer: u32, expert: u32) -> Result<TierSlabReport, LoadError> {
        let mut report = TierSlabReport::default();
        // SAFETY: the handle is live and `report` is a valid out-parameter.
        check(unsafe { inferno_model_tier_slab_loaded(self.handle, layer, expert, &mut report) })?;
        Ok(report)
    }

    /// Runs **one** forward over the given ids — the model's only forward — and
    /// reports the next-token argmax, whether the residual stayed finite at
    /// every layer, the wall time and the tier's cold-fetch cost.
    pub fn forward_ids(&mut self, ids: &[u32]) -> Result<ForwardReport, LoadError> {
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::InvalidArgument)?;
        let mut report = ForwardReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids and `report` is a
        // valid out-parameter.
        check(unsafe {
            inferno_model_forward_loaded(self.handle, ids.as_ptr(), count, &mut report)
        })?;
        Ok(report)
    }

    /// Returns the model to its start-of-sequence state: caches, PLE history
    /// and mRoPE tables. A forward at token zero reads those caches, so a new
    /// sequence starts here, not by forgetting that the last one happened.
    pub fn reset(&mut self) -> Result<(), LoadError> {
        // SAFETY: the handle is live.
        check(unsafe { inferno_model_reset_loaded(self.handle) })
    }

    /// Runs **the** forward over the given ids and writes every row's logits:
    /// `[ids.len()][vocab]`, row-major. The report is the same one
    /// `forward_ids` returns. `out` must hold `ids.len() * vocab` values; a
    /// short buffer is refused, never truncated.
    pub fn forward_logits(
        &mut self,
        ids: &[u32],
        out: &mut [f32],
    ) -> Result<ForwardReport, LoadError> {
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::InvalidArgument)?;
        let capacity = u64::try_from(size_of_val(out)).map_err(|_| LoadError::InvalidArgument)?;
        let mut report = ForwardReport::default();
        // SAFETY: the handle is live, `ids` holds `count` ids, `out` holds
        // `capacity` writable bytes and `report` is a valid out-parameter.
        check(unsafe {
            inferno_model_forward_logits_loaded(
                self.handle,
                ids.as_ptr(),
                count,
                out.as_mut_ptr(),
                capacity,
                &mut report,
            )
        })?;
        Ok(report)
    }

    /// The three numbers a chunked prefill sizes itself from.
    pub fn prefill_limits(&mut self) -> Result<PrefillLimits, LoadError> {
        let mut limits = PrefillLimits::default();
        // SAFETY: the handle is live and `limits` is a valid out-parameter.
        check(unsafe { inferno_model_prefill_limits_loaded(self.handle, &mut limits) })?;
        if limits.chunk_tokens == 0 || limits.context_tokens == 0 || limits.vocab == 0 {
            return Err(LoadError::Refused);
        }
        Ok(limits)
    }

    /// Prefills `ids` through the **one forward**, `chunk_tokens` tokens at a
    /// time, and copies the logits of the `positions` named — the whole point
    /// being that the forward scratch stays sized for one chunk while the
    /// context grows to `context_tokens`.
    ///
    /// `positions` are absolute token indices, strictly ascending, each less
    /// than `ids.len()`; `out` holds `positions.len() * vocab` f32, row `i`
    /// being `positions[i]`. The caches carry the position across the calls:
    /// chunk `k` appends at `[k*chunk, (k+1)*chunk)`, the mRoPE row is read at
    /// the absolute position, and the GDN recurrence continues. **The caller
    /// resets first**: this continues whatever the model already holds, so a
    /// second call extends the first instead of starting over.
    ///
    /// `chunk_tokens` of 0 means `PrefillLimits::chunk_tokens`, the head's
    /// logits window; anything above `chunk_tokens_max` is refused by the core
    /// rather than silently clamped. A chunk between the two is one forward
    /// whose rows come back in window-sized bands, which is what makes a
    /// whole-chunk teacher-forced pass cost one forward instead of
    /// `ceil(chunk / window)`.
    pub fn prefill_logits_at(
        &mut self,
        ids: &[u32],
        positions: &[u32],
        out: &mut [f32],
        chunk_tokens: u32,
    ) -> Result<PrefillReport, LoadError> {
        let limits = self.prefill_limits()?;
        if ids.is_empty() {
            return Err(LoadError::InvalidArgument);
        }
        if ids.len() > usize::try_from(limits.context_tokens).map_err(|_| LoadError::OutOfRange)? {
            return Err(LoadError::OutOfRange);
        }
        let vocab = usize::try_from(limits.vocab).map_err(|_| LoadError::OutOfRange)?;
        if out.len() != positions.len() * vocab {
            return Err(LoadError::InvalidArgument);
        }
        if positions.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(LoadError::InvalidArgument);
        }
        if positions
            .last()
            .is_some_and(|position| *position as usize >= ids.len())
        {
            return Err(LoadError::OutOfRange);
        }
        // A chunk is the logits window unless the caller asks for more: one
        // forward cannot take more than the plan's bound, and the core would
        // refuse it anyway.
        let chunk = if chunk_tokens == 0 {
            limits.chunk_tokens
        } else {
            chunk_tokens
        };
        if chunk == 0 || chunk > limits.chunk_tokens_max {
            return Err(LoadError::InvalidArgument);
        }
        let chunk = usize::try_from(chunk).map_err(|_| LoadError::OutOfRange)?;

        // The one forward's logits buffer for the chunk being run. `positions`
        // are absolute, so a sampled row is at `position - done` inside it.
        let mut scratch = vec![0.0f32; chunk * vocab];
        let mut report = PrefillReport {
            tokens: u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?,
            chunk_tokens: u32::try_from(chunk).map_err(|_| LoadError::OutOfRange)?,
            layer_finite: u64::MAX,
            ..PrefillReport::default()
        };
        let mut done = 0usize;
        let mut sampled = 0usize;
        while done < ids.len() {
            let take = chunk.min(ids.len() - done);
            let step =
                self.forward_logits(&ids[done..done + take], &mut scratch[..take * vocab])?;
            while sampled < positions.len()
                && usize::try_from(positions[sampled]).map_err(|_| LoadError::OutOfRange)?
                    < done + take
            {
                let row =
                    usize::try_from(positions[sampled]).map_err(|_| LoadError::OutOfRange)? - done;
                out[sampled * vocab..][..vocab].copy_from_slice(&scratch[row * vocab..][..vocab]);
                sampled += 1;
            }
            report.chunks += 1;
            report.layers = step.layers;
            report.layer_finite &= step.layer_finite;
            report.elapsed_ns += step.elapsed_ns;
            report.cold_fetches += step.cold_fetches;
            report.next_token = step.next_token;
            report.next_value = step.next_value;
            done += take;
        }
        report.all_finite = u32::from(report.layer_finite == u64::MAX >> (64 - report.layers));
        report.sampled = u32::try_from(sampled).map_err(|_| LoadError::OutOfRange)?;
        if sampled != positions.len() || done != ids.len() {
            return Err(LoadError::InvalidArgument);
        }
        Ok(report)
    }

    /// One window of the head over the **last forward's** final activations:
    /// rows `[first, first+band)` of the forward's last chunk, as `[band][vocab]`
    /// f32 row-major.
    ///
    /// This is the launch `prefill_logits_at` makes per band for a chunk wider
    /// than the logits window, named so a caller can band one forward two ways
    /// and compare the bytes: the row values must not depend on which band
    /// carried them (`host/tests/real_head_bands.rs`). `band` may not exceed
    /// the logits window (`PrefillLimits::chunk_tokens`).
    pub fn head_band(&mut self, first: u32, band: u32, out: &mut [f32]) -> Result<(), LoadError> {
        let capacity = u64::try_from(size_of_val(out)).map_err(|_| LoadError::InvalidArgument)?;
        // SAFETY: the handle is live, `out` holds `capacity` writable bytes, and
        // `first`/`band` are bounds-checked by the core against the forward that
        // produced the activations.
        check(unsafe {
            inferno_model_head_band_loaded(self.handle, first, band, out.as_mut_ptr(), capacity)
        })
    }

    /// Zeroes one staged GDN block's caches, so a second run of the same ids
    /// starts where the first did — the block's determinism check.
    pub fn reset_gdn_block(&mut self, layer: u32) -> Result<(), LoadError> {
        // SAFETY: the handle is live.
        check(unsafe { inferno_model_reset_gdn_block_loaded(self.handle, layer) })
    }
}

impl Drop for LoadedModel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: the handle came from `inferno_model_open_loaded` and is
            // closed exactly once, here, before the sessions it borrows.
            unsafe { inferno_model_close_loaded(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

// The ABI's Rust-side pins (I-079 part 2): every record's size, alignment and
// field offsets, every mirrored constant and enum discriminant, and every
// `extern "C"` signature this module declares, all generated from the Zig types
// by `zig build abi`. Included rather than written as a module because these
// pins must see the private `extern "C"` items they pin.
include!("abi_generated.rs");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_witness_fold_is_the_one_the_core_applies() {
        // Pinned against `hw/load_session.zig`'s own vector: a fold that agreed
        // only with itself would make every read-back comparison vacuous.
        use crate::load::WITNESS_PRIME;
        // `hash = hash * prime + byte`, seeded at zero. The FNV-1a variant that
        // XORs first would answer `prime` for a single 1, so this vector tells
        // the two folds apart instead of pinning whichever one is compiled.
        assert_eq!(0, witness_fold(&[]));
        assert_eq!(1, witness_fold(&[1]));
        assert_eq!(0xff, witness_fold(&[0xff]));
        assert_eq!(WITNESS_PRIME + 2, witness_fold(&[1, 2]));
        assert_eq!(
            WITNESS_PRIME.wrapping_mul(3).wrapping_add(7),
            witness_fold(&[3, 7])
        );
    }

    #[test]
    fn a_directory_that_is_not_a_checkpoint_is_an_error_not_a_panic() {
        let refused = Session::open(Path::new(""), 4096);
        assert!(matches!(refused, Err(LoadError::InvalidArgument)));
        let missing = Session::open(Path::new("/nonexistent-inferno-checkpoint"), 4096);
        assert!(matches!(missing, Err(LoadError::NoCheckpoint)));
    }

    #[test]
    fn the_f16_scale_narrowing_is_round_to_nearest_even() {
        // The values a q8 block scale actually takes: `widest / 127` for a dense
        // weight row, so positive and small. Every case is checked against the
        // bit pattern the narrowing must produce, and the ties are the ones that
        // tell nearest-even from nearest-away.
        assert_eq!(0x0000, f32_to_f16_bits(0.0));
        assert_eq!(0x8000, f32_to_f16_bits(-0.0));
        assert_eq!(0x3c00, f32_to_f16_bits(1.0));
        assert_eq!(0xbc00, f32_to_f16_bits(-1.0));
        assert_eq!(0x3800, f32_to_f16_bits(0.5));
        // 1 + 2^-11 is exactly representable; 1 + 2^-11 + 2^-12 is a tie and goes
        // to the even neighbour (the lower one).
        assert_eq!(0x3c01, f32_to_f16_bits(1.0 + 1.0 / 1024.0));
        assert_eq!(0x3c00, f32_to_f16_bits(1.0 + 1.0 / 2048.0));
        // 1 + 3 * 2^-11 goes up to the next grid point.
        assert_eq!(0x3c02, f32_to_f16_bits(1.0 + 3.0 / 2048.0));
        // The smallest normal, and one subnormal step below it.
        assert_eq!(0x0400, f32_to_f16_bits(2f32.powi(-14)));
        assert_eq!(0x03ff, f32_to_f16_bits(1023.0 * 2f32.powi(-24)));
        // 2^-25 is a tie between zero and the smallest subnormal; even wins.
        assert_eq!(0x0000, f32_to_f16_bits(2f32.powi(-25)));
        assert_eq!(0x0001, f32_to_f16_bits(1.5 * 2f32.powi(-25)));
        // Above the f16 range the value saturates to infinity rather than wrapping.
        assert_eq!(0x7c00, f32_to_f16_bits(65536.0));
        assert_eq!(0xfc00, f32_to_f16_bits(-65536.0));
        assert_eq!(0x7bff, f32_to_f16_bits(65504.0));
        // A scale is never zero in the shipped layout, and the narrowing's own
        // rounding bound is the whole of the arm's arithmetic claim.
        for value in [1.2e-4f32, 0.0039, 0.0078, 0.0625, 0.281, 1.0, 3.7] {
            let bits = f32_to_f16_bits(value);
            let exponent = ((bits >> 10) & 0x1f) as i32;
            let mantissa = (bits & 0x3ff) as f32;
            let restored = if exponent == 0 {
                mantissa * 2f32.powi(-24)
            } else {
                (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
            };
            assert!(restored > 0.0);
            assert!((restored - value).abs() <= value / 2048.0);
        }
    }
}
