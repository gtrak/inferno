//! The real checkpoint's decoder-layer weights, measured against the fp32
//! oracle (I-017c stage B).
//!
//! Two layers are staged: layer 0, a GatedDeltaNet (linear attention) block, and
//! layer 3, an indexed-attention block (`config.layer_types`). The core binds
//! each of their eighteen tensors to the arena slot the load wrote and probes
//! them: for a matrix, the GEMV kernel that will read it against an f32 dot
//! product over the *same bytes* out of the checkpoint's mapping; for a
//! parameter vector, the bound bytes against the mapping's, which have no
//! contraction to get wrong.
//!
//! **What this proves and what it does not.** It proves the views — dtype,
//! offset, row split, column order — are the checkpoint's own bytes, tensor by
//! tensor, because a wrong view of a 12,288 × 2,560 matrix cannot agree with the
//! fp32 oracle. It does **not** produce the layer's output: GDN's conv, chunked
//! UT-scan and gated norm, and attention's softmax over the KV cache, are not
//! wired yet, so what is reported is every projection those blocks will read and
//! whether each one is finite.
//!
//! Relative RMS is reported, never gated (plan.md §7e): a number a reader can
//! judge. Cosine is not used — it is scale-invariant and reads 0.999+ on a
//! degraded model, so it localises and does not measure.
//!
//! Every run maps 132 GB and copies 65.7 GB into four cards, so it is behind
//! `INFERNO_SHARD_LOAD=1` like the load itself, and the checkpoint is named by
//! `INFERNO_MODEL_DIR` only.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session, TensorReport};

/// Context the plan is made for: the same 4,096 the load tests use, so the
/// hot/cold split is the measured one.
const CONTEXT_TOKENS: u32 = 4_096;

/// `manifest.Role` tag values this file names (`weights/manifest.zig`'s
/// declaration order: `linear_attn` is 9, `indexer` 15, `attn_norm` 14).
const ROLE_LINEAR_ATTN: u32 = 9;
const ROLE_INDEXER: u32 = 15;

/// Layers the issue stages: a GatedDeltaNet block and an indexed-attention one.
const LINEAR_LAYER: u32 = 0;
const INDEXED_LAYER: u32 = 3;

/// Tensors each staged block holds: nine for GDN and nine for indexed
/// attention, indexer included.
const TENSORS_PER_LAYER: usize = 9;

/// Whether the load was asked for. Without it this file reads no weights at
/// all, so a default `cargo test` never touches 132 GB.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

#[test]
fn the_staged_layers_bind_real_bytes_and_match_the_f32_oracle() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint("real layers") else {
        return;
    };
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::new(CONTEXT_TOKENS);
    let report = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    assert_eq!(4, report.ranks.len());

    let load = &report.ranks[0];
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &load.copies)
        .expect("the walk and the arena agree");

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
                assert!(
                    record.cols > 1 && record.rows > 1,
                    "layer {layer}: a matrix record is not a matrix"
                );
                assert_eq!(
                    record.bytes,
                    u64::from(record.rows) * u64::from(record.cols) * 2,
                    "layer {layer}: a matrix view is not its matrix"
                );
            } else {
                parameters += 1;
                assert_eq!(
                    1, record.cols,
                    "layer {layer}: a parameter record has columns"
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
    // in the second. A bound layer that answered with the other block's roles
    // would still be finite, so this is the check that names the tensors.
    let mut first = [TensorReport::default(); TENSORS_PER_LAYER];
    let (written, _) = model
        .layer_probe(LINEAR_LAYER, &mut first)
        .expect("layer 0 probes");
    assert!(
        first[..written]
            .iter()
            .all(|record| record.role == ROLE_LINEAR_ATTN),
        "layer 0 bound a tensor that is not GDN's"
    );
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

    // A layer nothing staged is refused rather than answered with silence.
    let mut unbound = [TensorReport::default(); TENSORS_PER_LAYER];
    assert!(
        model.layer_probe(1, &mut unbound).is_err(),
        "layer 1 is not staged and must be refused"
    );
}

/// The checkpoint's directory, or a skip.
fn checkpoint(name: &str) -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint ({name})");
    }
    directory
}
