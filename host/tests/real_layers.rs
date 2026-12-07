//! The real checkpoint's decoder-layer weights, measured against the fp32
//! oracle (I-017c stage B).
//!
//! **All 48 layers are bound** (I-017c stage R): every layer of the plan, its
//! twenty-two tensors bound to the arena slot the load wrote — the attention
//! block's nine, both hyper-connection blocks' four each, the router, the shared
//! expert and its gate (1,056 views) — and probed layer by layer: for a matrix,
//! the GEMV kernel that will read it against an f32 dot product over the *same
//! bytes* out of the checkpoint's mapping; for a parameter vector, the bound
//! bytes against the mapping's, which have no contraction to get wrong.
//!
//! **The expert tier is the whole model's** (stage R): one address space over
//! every (layer, expert) this deployment owns, so a fetch can never resolve to
//! another layer's slab. `check_tier_resolution` is the gate: the bytes a fetch
//! serves for layer 0 and for layer 40 are each compared, byte for byte, with
//! the image the checkpoint holds for that pair. A tier still indexed by one
//! layer's slab ids passes every count and every byte total and fails exactly
//! this comparison.
//!
//! **What this proves and what it does not.** It proves the views — dtype,
//! offset, row split, column order — are the checkpoint's own bytes, tensor by
//! tensor, because a wrong view of a 12,288 × 2,560 matrix cannot agree with the
//! fp32 oracle. It also runs **layer 0's GatedDeltaNet block** over real bytes
//! (`exec.Model.runLoadedBlock`): the four BF16 input projections, the causal
//! conv, the chunked UT-scan, the gated norm and this rank's BF16 `out_proj`
//! rows, against `ref/gdn.forward` fed the same nine tensors widened out of the
//! same mapping bytes. The block's relative RMS is reported, never gated
//! (plan.md §7e); what is gated is that its output is finite and that two runs
//! from a zeroed cache are bit-identical.
//!
//! It also runs **layer 0 whole**, through the one forward's decoder walk
//! (`exec.Model.runLoadedLayers`) and not a second chain: `check_layer_total`
//! reports every phase of that run against its oracle and the layer total
//! against `ref/layer.forward`.
//!
//! **The load is replica mode** (I-017c stage N): every non-expert tensor is
//! whole on this rank, so the decoder walk computes the full 2,560-wide hidden
//! stream and the layer total is a dtype number over every column, not a
//! structural number over one rank's 640. The tensor-parallel plan is still
//! the default and is covered by the plan-level tests; this file is the one
//! that has to answer "does the composition produce the model's layer".
//! **Layer 1's PLE block runs** too (`check_ple`): the n-gram ids from the
//! checkpoint's own index, the e4m3 gather out of the mapped 47.7 GiB table, the
//! bf16 projections, the signed-sqrt gate and the dilated conv, each against
//! `ref/ple.zig` over the same widened bytes. The walk still runs one layer cache
//! (the layer-total measurement addresses the layer it reports), so the stack
//! 0..1 is not measured here.
//!
//! **Layer 3's indexed attention runs** (`check_attention_block`): the
//! checkpoint's interleaved `q_proj` split per head, the per-head norms, mRoPE,
//! the KV append into the carve, the indexer's block scoring and selection, the
//! gathered softmax and this rank's `o_proj` rows - each phase against
//! `ref/attention.zig` over the same widened bytes, and the device's per-row KV
//! selection against the reference's list, position for position.
//!
//! Relative RMS is reported, never gated (plan.md §7e): a number a reader can
//! judge. Cosine is not used — it is scale-invariant and reads 0.999+ on a
//! degraded model, so it localises and does not measure.
//!
//! Every run maps 132 GB and copies 65.7 GB into four cards, so it is behind
//! `INFERNO_SHARD_LOAD=1` like the load itself, and the checkpoint is named by
//! `INFERNO_MODEL_DIR` only.
//!
//! **The gate runs this file** (`tools/gate.sh`, step "real checkpoint suite"):
//! a `SKIP` from `cargo test` is exit status 0, which is how this file's
//! routed-expert assertion failed on main for a day while the gate reported
//! green (I-066). `tools/real_checkpoint_gate.py` sets the flag, runs this
//! test against the checkpoint, and fails if it skips or if a real-checkpoint
//! test file appears that the gate neither runs nor names.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LayerTotalReport, LoadedModel, Session, TensorReport};

/// Context the plan is made for: the same 4,096 the load tests use, so the
/// hot/cold split is the measured one.
const CONTEXT_TOKENS: u32 = 4_096;

/// `manifest.Role` tag values this file names, in the declaration order of
/// `weights/manifest.zig`: `attn_hyper_connection` 2, `mlp_hyper_connection` 3,
/// `router_gate` 5, `shared_expert` 6, `shared_expert_gate` 7, `linear_attn` 9,
/// `indexer` 15.
const ROLE_ATTN_HYPER_CONNECTION: u32 = 2;
const ROLE_MLP_HYPER_CONNECTION: u32 = 3;
const ROLE_ROUTER_GATE: u32 = 5;
const ROLE_SHARED_EXPERT: u32 = 6;
const ROLE_SHARED_EXPERT_GATE: u32 = 7;
const ROLE_LINEAR_ATTN: u32 = 9;
const ROLE_INDEXER: u32 = 15;

/// Layers the issue stages: a GatedDeltaNet block and an indexed-attention one.
const LINEAR_LAYER: u32 = 0;
const INDEXED_LAYER: u32 = 3;

/// The model's decoder layers: every one of them binds.
const LAYERS: u32 = 48;

/// Experts of one layer. The single-device deployment routes over every one, so
/// its tier address space is `LAYERS * EXPERTS`.
const EXPERTS: u32 = 512;

/// The most a bound view may differ from the f32 oracle over the same bytes,
/// relative RMS. Derived from the dtype: a bf16 GEMV's output rounds one
/// operand to 2^-9 = 1.95e-3, and the measured sweep is 1.5e-3 .. 2.5e-3, so
/// this bound is ~5x the measurement and ~30x below the O(0.3-1) a wrong
/// offset, row split or column order produces.
const VIEW_TOL: f64 = 1e-2;

/// The layer the checkpoint's `ple_layer_ids = [2]` names (1-based), i.e. the
/// one with a PLE block.
const PLE_LAYER: u32 = 1;

/// Tensors each staged layer holds: its attention block's nine (GDN's or
/// indexed attention's, indexer included), both hyper-connection blocks' four
/// each, the router, the shared expert's three and its gate. 22 for either
/// layer.
const TENSORS_PER_LAYER: usize = 22;

/// Whether the load was asked for. Without it this file reads no weights at
/// all, so a default `cargo test` never touches 132 GB.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

#[test]
fn the_staged_layers_bind_real_bytes_and_match_the_f32_oracle() {
    if !shard_load_enabled() {
        eprintln!(
            "SKIP real-checkpoint test real_layers: INFERNO_SHARD_LOAD is not 1, so the \
             ~52 GB the 4 ranks copy is not read. `tools/gate.sh` runs this file through \
             tools/real_checkpoint_gate.py and fails if it skips there (I-066)."
        );
        return;
    }
    // **This file pins the BF16 dense path**, and it does so deliberately: its
    // probe reads the bound slot's own words and compares them to the mapping's
    // BF16 source, which is a statement about the *binder's view arithmetic*
    // (I-066), not about a dtype. Since 2026-12-03 the shipped default converts
    // the dense whitelist to E4M3, and a converted slot has no BF16 words to
    // read - the probe refuses it by name. Converting the probe instead would
    // mean comparing dequantised weights to a BF16 oracle at an e4m3-derived
    // tolerance, i.e. a different test. So the BF16 arm is selected here, and
    // the converted path is covered where it belongs: `weights/fp8_verify.zig`
    // (byte-for-byte read-back on all four ranks), the kernel suite's
    // `ref/`-validated fp8 family, and `real_quality`'s KL/ids gates.
    // SAFETY: this binary has one test and it runs on the main test thread
    // before any other thread reads the environment; nothing else in the
    // process mutates it.
    unsafe { std::env::set_var("INFERNO_DENSE_FP8", "0") };
    let Some(directory) = checkpoint("real layers") else {
        return;
    };
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::replica(CONTEXT_TOKENS);
    let report = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    assert_eq!(4, report.ranks.len());
    assert_eq!(
        inferno_host::load::DenseMode::Replica,
        report.dense_mode,
        "the plan must carry the dense mode it was sized for"
    );

    let load = &report.ranks[0];
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &load.copies)
        .expect("the walk and the arena agree");

    // The head is whole on this rank too: one extent of 248,320 rows, and the
    // head pass writes every logit rather than a quarter of them. This is the
    // binding `bindHead`'s replica branch owns.
    check_head_whole(&mut model);

    // A one-record buffer for a nine-tensor layer is refused, not truncated.
    let mut short = [TensorReport::default(); 1];
    assert!(
        model.layer_probe(LINEAR_LAYER, &mut short).is_err(),
        "a one-record buffer must be refused"
    );

    for layer in [LINEAR_LAYER, INDEXED_LAYER] {
        let mut records = [TensorReport::default(); TENSORS_PER_LAYER];
        let (written, elapsed_ns) = model
            .layer_probe(layer, &mut records)
            .expect("the layer's views probe against the oracle");
        assert_eq!(
            TENSORS_PER_LAYER, written,
            "layer {layer} bound {written} tensors"
        );
        assert!(elapsed_ns > 0, "layer {layer}: the probe took no time");

        // Determinism inside one process: the same layer, twice, bit for bit.
        let mut again = [TensorReport::default(); TENSORS_PER_LAYER];
        let (repeat, _) = model
            .layer_probe(layer, &mut again)
            .expect("the layer probes twice");
        assert_eq!(written, repeat);
        for (first, second) in records.iter().zip(again.iter()) {
            assert_eq!(
                first, second,
                "layer {layer}: two probes of role {} disagreed",
                first.role
            );
        }

        let mut matrices = 0usize;
        let mut parameters = 0usize;
        eprintln!("layer {layer}: {written} tensors in {elapsed_ns} ns");
        for record in &records[..written] {
            assert_eq!(layer, record.layer);
            assert_eq!(1, record.finite, "layer {layer}: a value is not finite");
            assert!(
                record.rel_rms.is_finite(),
                "layer {layer}: role {} reported a non-finite relative RMS",
                record.role
            );
            assert!(record.bytes > 0, "layer {layer}: a view read no bytes");
            if record.kind == 1 {
                matrices += 1;
                // A matrix is a contraction: one or more output rows over more
                // than one column (the shared expert's gate is [1, hidden]).
                assert!(
                    record.cols > 1,
                    "layer {layer}: a matrix record is not a matrix"
                );
                assert_eq!(
                    record.bytes,
                    u64::from(record.rows) * u64::from(record.cols) * 2,
                    "layer {layer}: a matrix view is not its matrix"
                );
            } else {
                parameters += 1;
                // Not a 2-D matrix: a parameter vector is one value per row,
                // and the GDN conv's rank-3 [conv_dim, 1, taps] is `taps`
                // values per row. Either way the view is exactly rows x cols.
                assert_eq!(
                    record.bytes,
                    u64::from(record.rows) * u64::from(record.cols) * 2,
                    "layer {layer}: a parameter view is not its rows x cols"
                );
            }
            eprintln!(
                "  layer {layer} role {:2} rows {:6} cols {:5} first_row {:6} \
                 kind {} finite {} rel_rms {:.3e} bytes {}",
                record.role,
                record.rows,
                record.cols,
                record.first_row,
                record.kind,
                record.finite,
                record.rel_rms,
                record.bytes,
            );
        }
        assert!(matrices > 0, "layer {layer} bound no matrix");
        assert!(parameters > 0, "layer {layer} bound no parameter");
        eprintln!(
            "layer {layer}: {matrices} matrices and {parameters} parameter vectors, \
             all finite, every view the checkpoint's own bytes"
        );
    }

    // The roles are the two blocks' own: GDN's in the first, the QSA indexer's
    // in the second, and both layers' hyper-connection blocks, router and
    // shared expert. A bound layer that answered with the other block's roles
    // would still be finite, so this is the check that names the tensors.
    let mut first = [TensorReport::default(); TENSORS_PER_LAYER];
    let (written, _) = model
        .layer_probe(LINEAR_LAYER, &mut first)
        .expect("layer 0 probes");
    assert!(
        first[..written].iter().all(|record| {
            matches!(
                record.role,
                ROLE_ATTN_HYPER_CONNECTION
                    | ROLE_MLP_HYPER_CONNECTION
                    | ROLE_ROUTER_GATE
                    | ROLE_SHARED_EXPERT
                    | ROLE_SHARED_EXPERT_GATE
                    | ROLE_LINEAR_ATTN
            )
        }),
        "layer 0 bound a tensor that is not one of its own roles"
    );
    for role in [
        ROLE_ATTN_HYPER_CONNECTION,
        ROLE_MLP_HYPER_CONNECTION,
        ROLE_ROUTER_GATE,
        ROLE_SHARED_EXPERT,
        ROLE_LINEAR_ATTN,
    ] {
        assert!(
            first[..written].iter().any(|record| record.role == role),
            "layer 0 bound no tensor of role {role}"
        );
    }
    let mut second = [TensorReport::default(); TENSORS_PER_LAYER];
    let (written, _) = model
        .layer_probe(INDEXED_LAYER, &mut second)
        .expect("layer 3 probes");
    assert!(
        second[..written]
            .iter()
            .any(|record| record.role == ROLE_INDEXER),
        "layer 3 bound no indexer tensor"
    );
    assert!(
        second[..written]
            .iter()
            .all(|record| record.role != ROLE_LINEAR_ATTN),
        "layer 3 bound a GDN tensor"
    );

    // Layer 1 is the PLE layer and is bound for the walk that will run it: its
    // 22 decoder-block views are the checkpoint's bytes, tensor by tensor, the
    // same probe. Its PLE tensors are not in this list — the block reads them by
    // kind and they are proven by the block's own phases below.
    let mut ple_layer = [TensorReport::default(); TENSORS_PER_LAYER];
    let (written, _) = model
        .layer_probe(PLE_LAYER, &mut ple_layer)
        .expect("the PLE layer's decoder views probe");
    assert_eq!(
        TENSORS_PER_LAYER, written,
        "layer {PLE_LAYER} bound {written} decoder tensors"
    );
    for record in &ple_layer[..written] {
        assert_eq!(PLE_LAYER, record.layer);
        assert_eq!(1, record.finite, "a value of layer 1 is not finite");
        assert!(record.bytes > 0, "layer 1: a view read no bytes");
        assert!(
            !matches!(record.role, ROLE_LINEAR_ATTN) || record.rel_rms.is_finite(),
            "layer 1: the GDN view's relative RMS is not finite"
        );
    }
    eprintln!("layer {PLE_LAYER}: {written} decoder views, all finite");

    // A layer outside the model is refused rather than answered with silence.
    // Every layer 0..=47 binds now, so the boundary is what the probe has to
    // refuse: an index past the plan is not a lookup that quietly returns
    // nothing.
    let mut unbound = [TensorReport::default(); TENSORS_PER_LAYER];
    assert!(
        model.layer_probe(LAYERS, &mut unbound).is_err(),
        "layer {LAYERS} is outside the model and must be refused"
    );

    check_all_layers_bound(&mut model);
    check_mixer(&mut model);
    check_gdn_block(&mut model);
    check_attention_block(&mut model);
    check_ple(&mut model);
    check_phases(&mut model);
    check_cold_slab(&mut model);
    check_tier_resolution(&mut model, load.hot_slabs);
    check_routed_moe(&mut model, load.hot_slabs);
    // Deliberately after the routed MoE, so the tier is already warm with that
    // block's residency: the three forwards here are the tier's second, third
    // and fourth uses, and nothing between them reopens it (I-044).
    check_layer_total(&mut model);
    check_one_forward(&mut model);
    check_forward_refuses_the_wrong_shape(&mut model);
}

/// **One forward, 48 layers, argmax** (stage R, M3): the loaded model's single
/// forward — embed gather, every decoder layer, the final mixer, the head — over
/// a fixed prompt, reporting the next-token argmax, whether the residual stayed
/// finite at every layer, the wall time and what the tier's cold fetches cost.
///
/// **What this is not.** One greedy step is not an answer, and this test does
/// not pin the id: the published trace (plan.md 7i, I-031) has no row for this
/// prompt, so there is nothing external to hold it against. The path that
/// produces it is held against that trace in `host/tests/real_quality.rs` —
/// five prefix ids, five top-1 agreements, and ten natural-text rows — which is
/// what makes the token a measurement of the model rather than of itself.
///
/// The prompt is short on purpose: the next-token measurement is one step, not
/// a quality number. The state carve's forward-buffer term is now measured at a
/// 66-token bound (`placement.forward_buffer_bytes`) so one forward can score
/// ten natural-text rows behind the 55-token chat-template prefix.
fn check_one_forward(model: &mut LoadedModel) {
    const PROMPT: [u32; 2] = [9707, 1879];
    // The probes above ran blocks in place; a forward at token zero reads the
    // caches they left, and a dirty layer-0 GDN state changes the token (I-031
    // measured a different id from this sequence than from a clean one). Start
    // from the state a first forward would see.
    model
        .reset()
        .expect("the model returns to its start-of-sequence state");
    let report = model
        .forward_ids(&PROMPT)
        .expect("the model runs one forward over the prompt");
    assert_eq!(PROMPT.len() as u32, report.tokens);
    assert_eq!(LAYERS, report.layers, "the walk did not cover the model");
    assert_eq!(
        1, report.all_finite,
        "the residual is not finite at every layer: mask {:#x} of {} layers",
        report.layer_finite, report.layers
    );
    assert_eq!(
        u64::MAX >> (64 - LAYERS),
        report.layer_finite,
        "the per-layer mask does not cover every layer"
    );
    assert!(
        report.next_token < EXPERTS * 485,
        "the argmax is not a vocabulary row"
    );
    assert!(
        report.next_value.is_finite(),
        "the argmax value is not finite"
    );
    assert!(report.elapsed_ns > 0, "the forward took no time");
    assert!(
        report.tier_pinned_bytes > 0,
        "the tier pinned nothing, so the cold side is not measurable"
    );
    let (rss, peak) = resident_bytes();
    eprintln!(
        "ONE FORWARD: {} tokens, {} layers, next token {} (logit {:.6}), \
         layer finite mask {:#x} ({} of {} layers), {} cold fetches in {} ns, \
         {} ms wall, {} B pinned, RSS {} B, peak RSS {} B",
        report.tokens,
        report.layers,
        report.next_token,
        report.next_value,
        report.layer_finite,
        report.layer_finite.count_ones(),
        report.layers,
        report.cold_fetches,
        report.cold_fetch_ns,
        report.elapsed_ns as f64 / 1e6,
        report.tier_pinned_bytes,
        rss,
        peak,
    );
    assert!(
        report.cold_fetches > 0 && report.cold_fetch_ns > 0,
        "a whole-model forward read no cold expert, so the tier was not exercised"
    );
}

/// A forward over more ids than the state's context is refused, not truncated:
/// the carve is sized for a context and a longer prefill would write past the KV
/// arena.
///
/// **`prefill_limits.chunk_tokens` is no longer this bound (I-113b).** That
/// field answers the widest chunk a caller may ask for *and read every logits
/// row of*, which is now the head's window (`forward_arena.logits_rows`), while
/// the forward itself runs at the chunk the card's free VRAM derived — up to the
/// PLE block's ceiling. So the refusal worth pinning here is the context, which
/// is still one number and still the arena's.
fn check_forward_refuses_the_wrong_shape(model: &mut LoadedModel) {
    // The bound is the state's own, **asked for** rather than assumed. It was
    // a hard-coded 67 here, from the 66-token carve; stage 32 moved the bound
    // to 448 when the combine was right-sized, so the old literal asserted
    // nothing about this state at all (I-066's neighbour: a real-checkpoint
    // assertion whose constant had drifted).
    let limits = model
        .prefill_limits()
        .expect("the model states the forward bound its scratch was sized for");
    assert!(
        limits.chunk_tokens > 1,
        "a {}-token logits window is not a chunk",
        limits.chunk_tokens
    );
    let too_long = vec![9707u32; limits.context_tokens as usize + 1];
    assert!(
        model.forward_ids(&too_long).is_err(),
        "a {}-id forward must be refused by the {}-token context",
        too_long.len(),
        limits.context_tokens,
    );
}

/// The head in replica mode: every vocabulary row in one view, every logit
/// written, and two passes bit-identical because the head is a pure function of
/// the bound bytes.
fn check_head_whole(model: &mut LoadedModel) {
    const VOCAB: usize = 248_320;
    let ids = [9707u32, 1879];
    let mut out = vec![0f32; ids.len() * VOCAB];
    let stats = model.logits(&ids, &mut out).expect("the whole head runs");
    assert_eq!(ids.len() as u32, stats.tokens);
    assert_eq!(
        VOCAB as u32, stats.rows,
        "the head is not the whole vocabulary"
    );
    assert_eq!(VOCAB as u32, stats.vocab);
    assert_eq!(
        0, stats.first_row,
        "the whole head starts at vocabulary row 0"
    );
    assert!(stats.head_bytes > 0, "the head read no bytes");
    assert!(stats.elapsed_ns > 0, "the head took no time");
    assert!(
        out.iter().all(|value| value.is_finite()),
        "a logit is not finite"
    );
    let mut again = vec![0f32; out.len()];
    let repeat = model.logits(&ids, &mut again).expect("the head runs twice");
    assert_eq!(stats.rows, repeat.rows);
    for (index, (first, second)) in out.iter().zip(again.iter()).enumerate() {
        assert_eq!(
            first.to_bits(),
            second.to_bits(),
            "two head passes disagreed at logit {index}"
        );
    }
    let widest = out.iter().fold(0f32, |most, value| most.max(value.abs()));
    eprintln!(
        "replica head: {} rows from vocabulary row {}, max|logit| {:.6}, elapsed {} ns",
        stats.rows, stats.first_row, widest, stats.elapsed_ns,
    );
}

/// The final mixer before `lm_head`: the model's last hyper-connection block,
/// with no injection weights (`use_combine = false`), on the checkpoint's own
/// bf16 bytes.
///
/// It is the forward's own mix — `forwardMixer` behind the embedding gather —
/// measured against `ref/hc.zig` fed the same widened bytes and the device's own
/// hyper input. The number is reported, never gated (plan.md 7e): what is gated
/// is that both streams are finite and that two runs of the same ids agree bit
/// for bit.
fn check_mixer(model: &mut LoadedModel) {
    /// The checkpoint's `hc_hidden_size`: `hc_count` (4) copies of the 2,560
    /// hidden stream.
    const HYPER: u32 = 10_240;
    const STREAMS: u32 = 4;
    let ids = [9707u32, 1879, 2168, 13, 220];
    let report = model.run_mixer(&ids).expect("the final mixer runs");
    assert_eq!(ids.len() as u32, report.tokens);
    assert_eq!(HYPER, report.hyper, "the norm is not the hyper stream");
    assert_eq!(STREAMS, report.streams);
    assert!(report.lowrank > 0, "the low-rank width is zero");
    assert_eq!(
        0x3, report.finite,
        "the mixer's input or output is not finite: {:#x}",
        report.finite
    );
    assert!(
        report.mixed_rel_rms.is_finite(),
        "the mixer's relative RMS is not finite"
    );
    assert!(report.elapsed_ns > 0, "the mixer took no time");
    eprintln!(
        "final mixer: {} tokens, hyper {}, {} streams, lowrank {}, \
         rel_rms {:.3e}, elapsed {} ns",
        report.tokens,
        report.hyper,
        report.streams,
        report.lowrank,
        report.mixed_rel_rms,
        report.elapsed_ns,
    );
    let repeat = model.run_mixer(&ids).expect("the mixer runs twice");
    assert_eq!(report.finite, repeat.finite);
    assert_eq!(
        report.mixed_rel_rms.to_bits(),
        repeat.mixed_rel_rms.to_bits(),
        "two runs of the mixer disagreed ({:.3e} vs {:.3e})",
        report.mixed_rel_rms,
        repeat.mixed_rel_rms,
    );
}

/// Layer 0's GatedDeltaNet block over the real bytes: run it, report its
/// relative RMS against the fp32 oracle, and prove it is finite and
/// deterministic from a zeroed cache.
///
/// Five ids is the probe's shape, not the state's bound: the placement's
/// reservation now admits 66 (see `model/loaded.zig`), and this five-token
/// prefill is the chunked UT-scan measured in the same shape as stage R.
fn check_gdn_block(model: &mut LoadedModel) {
    // The stage-A prompt's first five ids.
    let ids = [9707u32, 1879, 2168, 13, 220];
    let (rows, first_row) = model
        .gdn_block_rows(LINEAR_LAYER)
        .expect("layer 0's out_proj rows come back");
    assert!(rows > 0, "layer 0 bound no out_proj rows");
    assert_eq!(
        0, first_row,
        "rank 0 holds the first rows of the hidden stream"
    );

    assert_eq!(
        2560, rows,
        "replica mode holds the whole out_proj, so the block writes the whole stream"
    );
    let mut out = vec![0f32; ids.len() * rows as usize];
    let report = model
        .run_gdn_block(LINEAR_LAYER, &ids, &mut out)
        .expect("the GDN block runs on real bytes");
    assert_eq!(LINEAR_LAYER, report.layer);
    assert_eq!(ids.len() as u32, report.tokens);
    assert_eq!(rows, report.rows);
    assert_eq!(
        0, report.first_row,
        "the block writes this rank's rows where they belong"
    );
    assert_eq!(1, report.finite, "a value the block wrote is not finite");
    assert!(
        report.rel_rms.is_finite(),
        "the block's relative RMS is not finite"
    );
    assert!(report.elapsed_ns > 0, "the block took no time");
    let widest = out.iter().fold(0f32, |most, value| most.max(value.abs()));
    assert!(
        widest.is_finite(),
        "the output's widest value is not finite"
    );
    eprintln!(
        "layer 0 GDN block: {} tokens, {} rows at {}, rel_rms {:.3e},          max|out| {:.6}, elapsed {} ns",
        report.tokens, report.rows, report.first_row, report.rel_rms, widest, report.elapsed_ns,
    );

    // Determinism from the same state: zero the layer's caches, run the same
    // ids, and require the bits to agree. A drift here is not rounding — the
    // same kernels on the same bytes must not move.
    let mut again = vec![0f32; out.len()];
    model
        .reset_gdn_block(LINEAR_LAYER)
        .expect("the block's caches reset");
    let second = model
        .run_gdn_block(LINEAR_LAYER, &ids, &mut again)
        .expect("the block runs a second time");
    assert_eq!(report.finite, second.finite);
    assert_eq!(report.rows, second.rows);
    assert_eq!(
        report.rel_rms, second.rel_rms,
        "two runs of the block disagreed with the oracle"
    );
    for (index, (first, repeat)) in out.iter().zip(again.iter()).enumerate() {
        assert_eq!(
            first.to_bits(),
            repeat.to_bits(),
            "two runs of the block disagreed at value {index}"
        );
    }
}

/// The real indexed-attention block — layer 3, the indexed layer the checkpoint's
/// `config.layer_types` names — through the forward's own `runLoadedAttention`:
/// the checkpoint's interleaved `q_proj` split per head, `k_proj`/`v_proj`,
/// `q_norm`/`k_norm` on the widened parameters, mRoPE, the KV append into the
/// carve, the indexer's block scoring and selection, the gathered softmax and
/// this rank's `o_proj` rows.
///
/// Reported, never gated (plan.md 7e): what is gated here is that the block
/// runs at all on real bytes, that every value it wrote is finite, that each row
/// selected the reference's KV list, and that two runs from a zeroed cache are
/// bit-identical. The per-phase relative RMS against `ref/attention.zig` is the
/// measured number, reported in full.
fn check_attention_block(model: &mut LoadedModel) {
    // The same five-token prefill the GDN block is measured on.
    let ids = [9707u32, 1879, 2168, 13, 220];
    let report = model
        .measure_attention(INDEXED_LAYER, &ids)
        .expect("the indexed-attention block runs on real bytes");
    assert_eq!(INDEXED_LAYER, report.layer);
    assert_eq!(ids.len() as u32, report.tokens);
    assert_eq!(5, report.tokens, "a five-token prefill is the measurement");
    assert_eq!(
        0x7f, report.finite,
        "a phase the attention block wrote is not finite"
    );
    assert_eq!(
        0, report.rows_selected_mismatch,
        "the device's KV selection is not the reference's: {} of {} rows agree",
        report.rows_selected_match, report.tokens
    );
    assert!(report.elapsed_ns > 0, "the block took no time");
    for (named, value) in [
        ("index qk_proj", report.index_qk_rel_rms),
        ("index query norm+rope", report.index_query_rel_rms),
        ("q_norm+rope", report.query_rel_rms),
        ("k_norm+rope+KV write", report.key_rel_rms),
        ("v_proj+KV write", report.value_rel_rms),
        ("attended values", report.attend_rel_rms),
        ("o_proj (block)", report.block_rel_rms),
    ] {
        assert!(value.is_finite(), "phase {named} has no relative RMS");
    }
    eprintln!(
        "layer 3 attention block: {} tokens, {} heads x {}, KV {} x {}, \
         index dim {} x {} slots, selected rows {}/{} exact, {} ns",
        report.tokens,
        report.heads,
        report.head_dim,
        report.kv_heads,
        report.head_dim,
        report.index_dim,
        report.selected_slots,
        report.rows_selected_match,
        report.tokens,
        report.elapsed_ns,
    );
    eprintln!(
        "  index qk_proj {:.3e} | index query {:.3e} | q {:.3e} | k {:.3e} | \
         v {:.3e} | attend {:.3e} | block {:.3e}",
        report.index_qk_rel_rms,
        report.index_query_rel_rms,
        report.query_rel_rms,
        report.key_rel_rms,
        report.value_rel_rms,
        report.attend_rel_rms,
        report.block_rel_rms,
    );

    let first = model
        .run_attention_block(INDEXED_LAYER, &ids)
        .expect("the indexed-attention block runs on real bytes");
    assert_ne!(0, first, "the block's digest is the empty fold");

    // Determinism from the same state: zero the KV and indexer caches, run the
    // same ids, and require the digest to agree. A drift is not rounding.
    model
        .reset_attention_block(INDEXED_LAYER)
        .expect("the attention block's caches reset");
    let second = model
        .run_attention_block(INDEXED_LAYER, &ids)
        .expect("the attention block runs a second time");
    assert_eq!(
        first, second,
        "two runs of the attention block from a zeroed cache disagreed"
    );
}

/// The real PLE layer's block — layer 1, the one the checkpoint names in
/// `ple_layer_ids` — run through the forward's own `runPleBlock` and measured
/// phase by phase against `ref/ple.zig`.
///
/// The gather is measured against the dtype (the rows are F4M3 in the file, and
/// decoding them is a lookup), and every phase after it against the reference
/// fed the device's own f32 embeddings, so the comparison localises a kernel
/// rather than a gather. The ids are integers: the comparison is a count of
/// disagreements and it must be zero.
///
/// Reported, never gated (plan.md 7e). What is gated: every phase finite, the
/// ids exact, and two runs from a reset block bit-identical.
/// The process's peak resident set and current resident set, in bytes, from
/// `/proc/self/status`. The n-gram table is 47.7 GiB; a peak that stays near the
/// arena's working set is the evidence that the rows are paged through the
/// mapping rather than read into RAM.
fn resident_bytes() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut peak = 0u64;
    let mut current = 0u64;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            peak = kibibytes(rest);
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            current = kibibytes(rest);
        }
    }
    (current, peak)
}

/// The leading number of a `/proc/self/status` value, in bytes.
fn kibibytes(text: &str) -> u64 {
    let field = text.split_whitespace().next().unwrap_or("0");
    field.parse::<u64>().unwrap_or(0) * 1024
}

fn check_ple(model: &mut LoadedModel) {
    let ids = [9707u32, 1879, 2168, 13, 220];
    let (rss_before, peak_before) = resident_bytes();
    eprintln!(
        "PLE: resident {rss_before} B, peak {peak_before} B before the block; \
         the 47.7 GiB table is mapped, not resident"
    );
    let report = model
        .run_ple(PLE_LAYER, &ids)
        .expect("the real PLE block runs on the checkpoint's bytes");
    assert_eq!(PLE_LAYER, report.layer);
    assert_eq!(ids.len() as u32, report.tokens);
    assert_eq!(16, report.heads, "the real layer has 16 n-gram heads");
    assert_eq!(2560, report.embed_dim);
    assert_eq!(10_240, report.hyper);
    assert_eq!(9, report.conv_state_len, "(conv_kernel - 1) * dilation");
    assert_eq!(
        0, report.ids_mismatched,
        "{} head/position pairs of the host's id stream disagree with ref/ple's \
         derivation: the ids are integers, so this is a disagreement and not \
         rounding",
        report.ids_mismatched
    );
    assert_eq!(
        0x1ff, report.finite,
        "a PLE phase wrote a non-finite value: {:#x}",
        report.finite
    );
    assert!(
        report.gather_rel_rms == 0.0,
        "the gathered rows are not the checkpoint's bytes decoded: rel_rms {:.3e}",
        report.gather_rel_rms
    );
    for (name, value) in [
        ("key_proj", report.key_rel_rms),
        ("value_proj", report.value_rel_rms),
        ("gate", report.gate_rel_rms),
        ("gated value", report.gated_value_rel_rms),
        ("norm_conv", report.norm_conv_rel_rms),
        ("conv", report.conv_rel_rms),
        ("conv state", report.conv_state_rel_rms),
        ("block", report.block_rel_rms),
    ] {
        assert!(value.is_finite(), "PLE {name}: relative RMS is not finite");
        eprintln!("PLE phase {name}: rel_rms {value:.3e}");
    }
    let (rss_after, peak_after) = resident_bytes();
    eprintln!(
        "PLE: resident {rss_after} B, peak {peak_after} B after {} tokens \
         (gather {:.3e})",
        report.tokens, report.gather_rel_rms
    );
    // The table is 47.7 GiB; a peak anywhere near that would mean it was read
    // into this process's memory. The bound is the checkpoint's dense bytes,
    // which the load does map and copy, plus a working set.
    assert!(
        peak_after < 47_700_000_000u64,
        "the peak resident set ({peak_after} B) is the whole n-gram table"
    );
    assert!(report.elapsed_ns > 0, "the PLE block took no time");
    eprintln!(
        "PLE layer {PLE_LAYER}: {} tokens, {} heads x {} = {} in, {} out, elapsed {} ns",
        report.tokens,
        report.heads,
        report.conv_state_len,
        report.hyper,
        report.gather_rel_rms,
        report.elapsed_ns,
    );

    // The same ids again from a reset block: the ids, the gather, the
    // projections, the conv and the ring must not move.
    let again = model
        .run_ple(PLE_LAYER, &ids)
        .expect("the PLE block runs twice");
    assert_eq!(report.ids_mismatched, again.ids_mismatched);
    for (name, first, repeat) in [
        ("finite", f64::from(report.finite), f64::from(again.finite)),
        ("gather", report.gather_rel_rms, again.gather_rel_rms),
        ("key", report.key_rel_rms, again.key_rel_rms),
        ("value", report.value_rel_rms, again.value_rel_rms),
        ("gate", report.gate_rel_rms, again.gate_rel_rms),
        (
            "gated",
            report.gated_value_rel_rms,
            again.gated_value_rel_rms,
        ),
        (
            "norm_conv",
            report.norm_conv_rel_rms,
            again.norm_conv_rel_rms,
        ),
        ("conv", report.conv_rel_rms, again.conv_rel_rms),
        (
            "conv_state",
            report.conv_state_rel_rms,
            again.conv_state_rel_rms,
        ),
        ("block", report.block_rel_rms, again.block_rel_rms),
    ] {
        assert_eq!(
            first.to_bits(),
            repeat.to_bits(),
            "two runs of the PLE block disagreed on {name}"
        );
    }
}

/// The phases around layer 0's block, each against its fp32 oracle: the
/// hyper-connection mix (norm / mix_down / mix_up / inject), the injection of
/// the block's output, the MoE router and the whole shared expert (gate, up,
/// silu product, down product, sigmoid gate).
///
/// Reported, never gated (plan.md 7e). The full-layer number is
/// `check_layer_total`'s, measured on the forward's own run.
fn check_phases(model: &mut LoadedModel) {
    let ids = [9707u32, 1879, 2168, 13, 220];
    let report = model
        .run_phases(LINEAR_LAYER, &ids)
        .expect("the phases run on real bytes");
    assert_eq!(LINEAR_LAYER, report.layer);
    assert_eq!(ids.len() as u32, report.tokens);
    assert!(report.rows > 0, "the block reported no columns");
    // Bits 0..=5: the mix, the injection weights, the injected residual, the
    // MLP mix, the router and the gated shared expert.
    assert_eq!(0x3f, report.finite, "a phase wrote a non-finite value");
    for (name, value) in [
        ("hyperMix", report.mixed_rel_rms),
        ("injection", report.injection_rel_rms),
        ("injected", report.injected_rel_rms),
        ("mlp hyperMix", report.mlp_mixed_rel_rms),
        ("router", report.router_rel_rms),
        ("shared gate", report.shared_gate_rel_rms),
        ("shared up", report.shared_up_rel_rms),
        ("shared silu", report.shared_act_rel_rms),
        ("shared down", report.shared_down_rel_rms),
        ("shared gated", report.shared_rel_rms),
    ] {
        assert!(value.is_finite(), "{name}: relative RMS is not finite");
        eprintln!("layer 0 phase {name}: rel_rms {value:.3e}");
    }
    eprintln!(
        "layer 0 phases: {} tokens, {} columns at {}, elapsed {} ns",
        report.tokens, report.rows, report.first_row, report.elapsed_ns,
    );

    // Determinism: the same phases again. `runPhases` zeroes the block's caches
    // first, so every phase — the residual, the MLP mix, the router and the
    // shared expert included — is a pure function of the bytes and must agree
    // bit for bit.
    let again = model
        .run_phases(LINEAR_LAYER, &ids)
        .expect("the phases run twice");
    assert_eq!(report.mixed_rel_rms, again.mixed_rel_rms);
    assert_eq!(report.injection_rel_rms, again.injection_rel_rms);
    assert_eq!(report.injected_rel_rms, again.injected_rel_rms);
    assert_eq!(report.mlp_mixed_rel_rms, again.mlp_mixed_rel_rms);
    assert_eq!(report.router_rel_rms, again.router_rel_rms);
    assert_eq!(report.shared_gate_rel_rms, again.shared_gate_rel_rms);
    assert_eq!(report.shared_up_rel_rms, again.shared_up_rel_rms);
    assert_eq!(report.shared_act_rel_rms, again.shared_act_rel_rms);
    assert_eq!(report.shared_down_rel_rms, again.shared_down_rel_rms);
    assert_eq!(report.shared_rel_rms, again.shared_rel_rms);
}

/// One cold expert's slab image, assembled from the mapping and dequantised
/// twice: through the slab's layout offsets and straight from the checkpoint's
/// own tensors. Zero relative RMS is the claim: the image is the checkpoint's
/// bytes in the slab's order.
fn check_cold_slab(model: &mut LoadedModel) {
    // Expert 128 is the first cold one: the rank's own hot shard is 0..127.
    let report = model
        .cold_slab(0, 128)
        .expect("the cold slab assembles and dequantises");
    assert_eq!(0, report.layer);
    assert_eq!(128, report.expert);
    assert_eq!(12, report.records, "a slab is twelve tensors");
    assert_eq!(0.0, report.rel_rms, "the image is not the checkpoint bytes");
    assert!(
        report.covered_bytes > 0 && report.covered_bytes < report.slab_bytes,
        "the covered bytes must be the payload, short of the page-rounded slab"
    );
    eprintln!(
        "cold slab expert {}: {} records, {} of {} B covered, digest {:#x}, rel_rms {:.3e}",
        report.expert,
        report.records,
        report.covered_bytes,
        report.slab_bytes,
        report.image_digest,
        report.rel_rms,
    );
}

/// Every decoder layer of the model binds its twenty-two views, and each view
/// is the checkpoint's own bytes (I-017c stage R, M1).
///
/// This is the sweep the three-layer stage could not do: layer 2's
/// `error.LayerNotBound` and the walk's two-layer stack were the refusal this
/// closes. A view that bound another layer's rows would still be finite and
/// still be the right shape, so the number that catches it is the per-tensor
/// relative RMS against the f32 oracle over the same mapping bytes.
fn check_all_layers_bound(model: &mut LoadedModel) {
    let mut worst = 0.0f64;
    let mut matrices = 0usize;
    let mut parameters = 0usize;
    for layer in 0..LAYERS {
        let mut records = [TensorReport::default(); TENSORS_PER_LAYER];
        let (written, _) = model
            .layer_probe(layer, &mut records)
            .unwrap_or_else(|error| panic!("layer {layer} does not bind: {error:?}"));
        assert_eq!(
            TENSORS_PER_LAYER, written,
            "layer {layer} bound {written} views of the {TENSORS_PER_LAYER} it holds"
        );
        for record in &records[..written] {
            assert_eq!(layer, record.layer, "a view names another layer");
            assert_eq!(1, record.finite, "layer {layer}: a value is not finite");
            assert!(
                record.rel_rms.is_finite(),
                "layer {layer}: role {} reported a non-finite relative RMS",
                record.role
            );
            assert!(
                record.rel_rms < VIEW_TOL,
                "layer {layer} role {}: rel_rms {:.3e} is not a dtype rounding",
                record.role,
                record.rel_rms
            );
            assert_eq!(
                record.bytes,
                u64::from(record.rows) * u64::from(record.cols) * 2,
                "layer {layer}: a view is not its matrix"
            );
            if record.kind == 1 {
                matrices += 1;
            } else {
                parameters += 1;
            }
            worst = worst.max(record.rel_rms);
        }
    }
    assert_eq!(
        LAYERS as usize * TENSORS_PER_LAYER,
        matrices + parameters,
        "the sweep did not cover every view"
    );
    assert!(matrices > 0 && parameters > 0, "a kind of view is missing");
    eprintln!(
        "{LAYERS} layers bound: {matrices} matrices and {parameters} parameter vectors,          worst relative RMS {worst:.3e} (bound {VIEW_TOL:.0e})"
    );
}

/// The tier resolves a fetch to the **layer that was asked for** (stage R, M2).
///
/// The layer-0-only tier served layer 40 with layer 0's slab and every count,
/// every byte total and every pool statistic still agreed, so the only test that
/// can see that defect compares bytes: the digest of what the tier served
/// against the digest of `assembleSlab(layer, expert)` out of the checkpoint.
///
/// Two addresses, chosen because they take different paths: layer 0's expert 3
/// is one of the arena's own slabs (`hot`), read in place with no copy, and
/// layer 40's expert 3 is entirely cold — its plan slab is 40 x 128 + 3 = 5,123,
/// past the 3,371 the plan kept — so it is assembled from the mapping. If the
/// tier answered layer 40 with layer 0's bytes, `equal` would be zero on the
/// cold pair and the two `fetched_digest`s would be equal.
fn check_tier_resolution(model: &mut LoadedModel, hot: u32) {
    assert!(hot > 0, "the plan kept no slab on the device");
    let in_arena = model
        .tier_slab(LINEAR_LAYER, 3)
        .expect("layer 0's arena slab resolves");
    let cold = model
        .tier_slab(40, 3)
        .expect("layer 40's cold slab resolves");

    for report in [&in_arena, &cold] {
        assert_eq!(12, report.records, "a slab is twelve tensors");
        assert!(report.slab_bytes > 0, "a slab has no bytes");
        assert_eq!(
            1, report.equal,
            "layer {} expert {}: the tier served bytes that are not that pair's slab              (served {:#x}, checkpoint {:#x})",
            report.layer, report.expert, report.fetched_digest, report.assembled_digest
        );
        assert_eq!(
            report.address,
            report.layer * EXPERTS + report.expert,
            "the tier address is not layer-major over the experts it owns"
        );
    }
    // The hot pair is read in place: its slot is the arena slot the loader
    // wrote (plan slab 0 x 128 + 3), and no pool slot was involved.
    assert_eq!(1, in_arena.hot, "layer 0's expert 3 is not arena-hot");
    assert_eq!(
        3, in_arena.device_slot,
        "a hot slab is not read at its arena slot"
    );
    assert_eq!(0, cold.hot, "layer 40's slab is not cold");
    assert!(
        cold.device_slot >= hot,
        "a cold slab resolved to a slot inside the hot region"
    );
    assert!(
        cold.fetch_ns > 0,
        "the first cold fetch of a slab took no time and fetched nothing"
    );
    // The two slabs are different experts' bytes. Without this, a tier that
    // served one slab for both would pass the digest comparison by accident on
    // a checkpoint whose layers happened to share bytes.
    assert_ne!(
        in_arena.fetched_digest, cold.fetched_digest,
        "two layers resolved to the same slab"
    );
    // What a cold fetch costs, per fetch and per token: the number a decode step
    // pays for the cold side, and the fraction of the measured 5.34 ms/token
    // budget it would be if every one of a token's 480 selections were cold.
    let per_fetch_us = cold.fetch_ns as f64 / 1e3;
    let per_token_us = per_fetch_us * (LAYERS * 10) as f64;
    eprintln!(
        "tier resolution: layer 0 expert 3 hot at slot {} (digest {:#x}); layer 40 expert 3          cold at slot {}, address {}, {} B, {per_fetch_us:.1} us to fetch;          480 such fetches/token = {per_token_us:.1} us = {:.0}% of a 5.34 ms step",
        in_arena.device_slot,
        in_arena.fetched_digest,
        cold.device_slot,
        cold.address,
        cold.slab_bytes,
        per_token_us / 5_340.0 * 100.0,
    );
}

/// Layer 0's whole routed MoE block through the whole-model tier: the plan's
/// arena slabs read in place and every other address assembled from the
/// checkpoint mapping on demand through the fetch pool. Every selected expert is
/// measured against `ref/moe.zig` over the same checkpoint bytes, and the
/// route's own hot/cold choices are counted.
fn check_routed_moe(model: &mut LoadedModel, hot: u32) {
    let ids = [9707u32, 1879, 2168, 13, 220];
    let report = match model.run_moe(LINEAR_LAYER, &ids) {
        Ok(report) => report,
        // NOT a skip. This test exists to prove the hot/cold tier serves real
        // routed experts, so "no pool to measure" must fail: a test that prints
        // BLOCKED and returns is green while the campaign's critical path is
        // broken, which is the silence-as-pass class this repo keeps paying for.
        //
        // The cause is a missing term, not a small pool: after the load arena and
        // the model's own kernel modules, free VRAM is 3,735,552 B against a
        // 2,768,896 B slab. `workspace_bytes` promises 32 MiB that the modules
        // consume, so the plan must reserve BOTH.
        Err(inferno_host::load::LoadError::Refused) => panic!(
            "layer 0 routed MoE is BLOCKED: the placement's workspace is consumed by the \
             model's own kernel modules, so no fetch pool exists to measure. Reserve the \
             modules' measured footprint in the plan (see the run log, the third missing \
             VRAM term after state and workspace) - do not shrink the pool here."
        ),
        Err(error) => panic!("layer 0's routed block ran and failed: {error:?}"),
    };
    assert_eq!(LINEAR_LAYER, report.layer);
    assert_eq!(ids.len() as u32, report.tokens);
    assert_eq!(
        0xf, report.finite,
        "a routed product or the block output is not finite"
    );
    assert_eq!(
        hot, report.hot_slabs,
        "the tier's hot side is not the plan's arena slab count"
    );
    assert_eq!(
        LAYERS * EXPERTS - hot,
        report.cold_slabs,
        "the cold side is not the rest of the model's address space"
    );
    assert_eq!(
        10 * ids.len() as u32,
        report.hot_selected + report.cold_selected,
        "every token routes ten experts"
    );
    assert!(
        report.cold_fetched <= report.cold_selected,
        "a cold slab already in the pool is not fetched again"
    );
    assert!(
        report.cold_fetch_ns > 0 && report.cold_fetch_bytes > 0,
        "cold selections were made and no fetch was measured"
    );
    eprintln!(
        "layer 0 routed MoE cold fetches: {} in {} ns ({:.1} us each, {} B)",
        report.cold_fetched,
        report.cold_fetch_ns,
        report.cold_fetch_ns as f64 / 1e3 / f64::from(report.cold_fetched),
        report.cold_fetch_bytes,
    );
    for (name, value) in [
        ("router", report.router_rel_rms),
        ("gate/up", report.gate_up_rel_rms),
        ("activation", report.act_rel_rms),
        ("down", report.down_rel_rms),
        ("combined MoE", report.combined_rel_rms),
    ] {
        assert!(value.is_finite(), "{name}: relative RMS is not finite");
        eprintln!("layer 0 routed MoE {name}: rel_rms {value:.3e}");
    }
    eprintln!(
        "layer 0 routed MoE: {} tokens, pool {}, hot {} cold {} selected, {} cold fetched, \
         elapsed {} ns",
        report.tokens,
        report.pool_slots,
        report.hot_selected,
        report.cold_selected,
        report.cold_fetched,
        report.elapsed_ns,
    );
}

/// The checkpoint's directory, or a skip.
fn checkpoint(name: &str) -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP real-checkpoint test {name}: INFERNO_MODEL_DIR names no checkpoint");
    }
    directory
}

/// The most a routed product may differ from the reference's routed sum for
/// the same token, relative RMS. Derived from the dtype, not from the
/// measurement.
///
/// **It moved from 1e-3 to 2e-3 when the routed prefill became the dequantising
/// bf16 tile (`8f18eb1`).** That tile reads its *activation* as bf16 — one
/// rounding of an operand with 8 mantissa bits, 2^-9 = 1.95e-3 worst case — where
/// the FFMA path it replaced read the f32 row whole. So the expected agreement is
/// one bf16 round, not zero, and the measured value is **1.2-1.4e-3** across the
/// five tokens. The bound still discriminates by two orders: reading another
/// expert's bytes produces 2.8e-1 to 6.1e-1.
///
/// The quality of that rounding is not asserted here; it is measured by the KLD
/// arm, which puts the dequant arm at **0.05462 against basalt's 0.05568 bar**.
const ROUTED_TOKEN_TOL: f64 = 2e-3;

/// Layer 0's **whole output** on the checkpoint's own bytes: the one forward's
/// decoder-layer walk (embed -> hyperMix(attn) -> GDN -> inject -> hyperMix(mlp)
/// -> MoE router + shared + routed through the tier -> inject), every phase of
/// that same run against its `ref/` oracle, and the layer total against
/// `ref/layer.forward` fed the same widened bytes.
///
/// The layer's relative RMS is reported, not gated (plan.md 7e). In replica
/// mode this rank's `out_proj` is the whole hidden stream, so the number covers
/// all 2,560 columns of the residual and `peer_rel_rms` is zero: there are no
/// peer columns left to report apart. In tensor-parallel mode the same report
/// would carry a quarter of the stream and a structural `peer_rel_rms` for the
/// other three quarters; the plan-level tests cover that shape, and this file's
/// job is the composition number.
///
/// **What is gated** is what a broken composition or a tier that outlives one
/// forward cannot survive: every intermediate finite, the rank split the views
/// declare, and every token's routed product within `ROUTED_TOKEN_TOL`.
///
/// The walk runs **three times through one open tier** — the engine's decode
/// shape, one tier and one forward per token. Nothing here reopens or resets
/// the tier between forwards: a tier that serves its second or third forward
/// from the wrong slab is I-044, and the per-token number is what makes it
/// loud, because the block average barely moves when one route in ten is wrong.
fn check_layer_total(model: &mut LoadedModel) {
    let ids = [9707u32, 1879, 2168, 13, 220];
    let first = model
        .run_layer_total(LINEAR_LAYER, &ids)
        .expect("layer 0's phases compose into one forward walk");
    assert_layer_total(&first, &ids);
    // Forwards two and three: the same tier, no reopen between them. The
    // first of these is the tier's second forward in this process, because
    // `check_routed_moe` already served one over it.
    let second = model
        .run_layer_total(LINEAR_LAYER, &ids)
        .expect("the layer composes a second time");
    assert_layer_total(&second, &ids);
    let third = model
        .run_layer_total(LINEAR_LAYER, &ids)
        .expect("the layer composes a third time");
    assert_layer_total(&third, &ids);
    for (name, first, repeat) in [
        ("finite", f64::from(first.finite), f64::from(second.finite)),
        ("rows", f64::from(first.rows), f64::from(second.rows)),
        (
            "first_row",
            f64::from(first.first_row),
            f64::from(second.first_row),
        ),
        ("mixed", first.mixed_rel_rms, second.mixed_rel_rms),
        (
            "injection",
            first.injection_rel_rms,
            second.injection_rel_rms,
        ),
        ("block", first.block_rel_rms, second.block_rel_rms),
        ("injected", first.injected_rel_rms, second.injected_rel_rms),
        (
            "mlp_mixed",
            first.mlp_mixed_rel_rms,
            second.mlp_mixed_rel_rms,
        ),
        ("router", first.router_rel_rms, second.router_rel_rms),
        ("shared", first.shared_rel_rms, second.shared_rel_rms),
        ("routed", first.routed_rel_rms, second.routed_rel_rms),
        ("moe", first.moe_rel_rms, second.moe_rel_rms),
        ("layer", first.layer_rel_rms, second.layer_rel_rms),
        ("peer", first.peer_rel_rms, second.peer_rel_rms),
    ] {
        assert_eq!(
            first.to_bits(),
            repeat.to_bits(),
            "two runs of the layer disagreed on {name}"
        );
    }
    // A tier reused across forwards must also be *reproducible*: the same ids
    // on the same bytes may not move, token by token, between forwards.
    for token in 0..ids.len() {
        for run in [&second, &third] {
            assert_eq!(
                first.routed_token_rel_rms[token].to_bits(),
                run.routed_token_rel_rms[token].to_bits(),
                "token {token}: a later forward over the same tier disagreed \
                 with the first ({:.3e} vs {:.3e})",
                first.routed_token_rel_rms[token],
                run.routed_token_rel_rms[token],
            );
        }
    }
}

/// What one layer-total run must satisfy: finite, the rank split the views
/// declare, and **every token's routed product agreeing with the reference's**.
fn assert_layer_total(report: &LayerTotalReport, ids: &[u32]) {
    assert_eq!(LINEAR_LAYER, report.layer);
    assert_eq!(ids.len() as u32, report.tokens);
    assert_eq!(
        0x1ff, report.finite,
        "an intermediate of the layer is not finite: {:#x}",
        report.finite
    );
    assert_eq!(2560, report.hidden);
    assert_eq!(
        2560, report.rows,
        "replica mode holds the whole out_proj, so the layer is measured on \
         the whole hidden stream"
    );
    assert_eq!(0, report.first_row, "the whole hidden stream starts at 0");
    assert_eq!(
        0.0, report.peer_rel_rms,
        "a whole-rank block has no peer columns to report apart"
    );
    for (name, value) in [
        ("mixed", report.mixed_rel_rms),
        ("injection", report.injection_rel_rms),
        ("block", report.block_rel_rms),
        ("injected", report.injected_rel_rms),
        ("mlp_mixed", report.mlp_mixed_rel_rms),
        ("router", report.router_rel_rms),
        ("shared", report.shared_rel_rms),
        ("routed", report.routed_rel_rms),
        ("moe", report.moe_rel_rms),
        ("layer", report.layer_rel_rms),
        ("peer", report.peer_rel_rms),
    ] {
        assert!(value.is_finite(), "the layer's {name} RMS is not finite");
    }
    assert!(report.elapsed_ns > 0, "the layer took no time");
    eprintln!(
        "layer 0 total: {} tokens, rank rows {} at {}, finite {:#x}, elapsed {} ns",
        report.tokens, report.rows, report.first_row, report.finite, report.elapsed_ns,
    );
    eprintln!(
        "  per phase rel_rms: mixed {:.3e}  injection {:.3e}  block {:.3e}  \
         injected {:.3e}",
        report.mixed_rel_rms,
        report.injection_rel_rms,
        report.block_rel_rms,
        report.injected_rel_rms,
    );
    eprintln!(
        "  per phase rel_rms: mlp_mixed {:.3e}  router {:.3e}  shared {:.3e}  \
         routed {:.3e}  moe {:.3e}",
        report.mlp_mixed_rel_rms,
        report.router_rel_rms,
        report.shared_rel_rms,
        report.routed_rel_rms,
        report.moe_rel_rms,
    );
    eprintln!(
        "  layer rel_rms (all {} columns) {:.3e} | peer columns {:.3e}",
        report.rows, report.layer_rel_rms, report.peer_rel_rms,
    );
    eprintln!(
        "  routed rel_rms per token: {:.3e} {:.3e} {:.3e} {:.3e} {:.3e}",
        report.routed_token_rel_rms[0],
        report.routed_token_rel_rms[1],
        report.routed_token_rel_rms[2],
        report.routed_token_rel_rms[3],
        report.routed_token_rel_rms[4],
    );
    for (token, value) in report
        .routed_token_rel_rms
        .iter()
        .enumerate()
        .take(ids.len())
    {
        let value = *value;
        assert!(
            value.is_finite(),
            "token {token}: the routed product is not finite"
        );
        assert!(
            value <= ROUTED_TOKEN_TOL,
            "token {token}: the routed product read the wrong expert's bytes \
             (rel_rms {value:.3e} > {ROUTED_TOKEN_TOL:.1e}). The tier served \
             this token's route from a slab that does not hold those weights."
        );
    }
}
