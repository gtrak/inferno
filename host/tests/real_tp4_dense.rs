//! TP4 dense, against the single-device row (I-030's missing collectives).
//!
//! **What TP4 is here.** `weights/shard.zig` loads `lm_head` and each layer's
//! GDN `out_proj` as **output-row slices**: rank `r` holds rows
//! `[r*N/4, (r+1)*N/4)` and nothing else, so a rank's forward produces a
//! quarter of the vocabulary's logits and a quarter of every token's hidden
//! row. `model/collective.zig` completes both: the head gather (a concat of
//! vocabulary bands, already wired) and the new dense gather (a concat of
//! hidden-column bands, this file's subject).
//!
//! **A concat is not a sum, so the gate is bit-identity and not a tolerance.**
//! Rank `r`'s band of `out_proj` is a different set of output features computed
//! over the *whole* contraction, so the gathered activation is the same f32
//! values the single-device projection produces - no arithmetic is re-run on
//! the receiving side and nothing is re-associated. That makes the check a
//! byte comparison: every f32 of the two runs' logit rows must have the same
//! bits, and a differing one is a stride, an offset or a dropped band rather
//! than a rounding.
//!
//! **Two phases, one process.** Phase 1 loads the `replica` plan (every
//! non-expert tensor whole on rank 0) and captures the single-device rows
//! before any rank joins. Phase 2 loads the `tensor_parallel` plan, joins all
//! four ranks, and runs the same prompt on four threads - the gather's
//! rendezvous waits for all four, so a single-threaded call would deadlock.
//! Both phases use the shipped dense dtype, so the comparison isolates the
//! split and not a quantisation choice.
//!
//! Behind `INFERNO_SHARD_LOAD=1` and `INFERNO_TP=1`: four arenas and a 132 GB
//! mapping per phase, twice.

use std::path::{Path, PathBuf};

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, ForwardReport, LoadedModel, Session};

/// Context the plan is made for: the same 4,096 the load tests use.
const CONTEXT_TOKENS: u32 = 4_096;

/// Prompt A: the published trace's first 16 ids.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Prompt A's greedy continuation, recorded in stage 29 and produced by every
/// deployment since: 8 ids, the first of which the prefill names.
const EXPECTED: [u32; 8] = [279, 2614, 10895, 11, 321, 3019, 25522, 1518];

/// `manifest.Role.linear_attn`'s tag: the GDN block's tensors.
const ROLE_LINEAR_ATTN: u32 = 9;

/// Rows of one GDN `out_proj`: the hidden stream's width, which is what a
/// tensor-parallel rank opens a quarter of.
const OUT_PROJ_ROWS: u64 = 2_560;

/// GDN layers in this checkpoint: every layer that is not indexed attention.
const OUT_PROJ_LAYERS: usize = 36;

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn tp_enabled() -> bool {
    std::env::var("INFERNO_TP").is_ok_and(|value| value == "1")
}

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP real-checkpoint: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// One rank's whole logit rows plus the report the ABI returned.
struct RankRows {
    rank: u32,
    rows: Vec<f32>,
    report: ForwardReport,
}

/// One model lent to one thread. `LoadedModel` owns a raw handle and is not
/// `Send` by itself; each thread gets a **unique** borrow of one rank's model,
/// and the core re-establishes that rank's CUDA context on every call.
struct ThreadModel<'a> {
    model: &'a mut LoadedModel,
    rank: usize,
    vocab: usize,
}

// SAFETY: one model per thread, one unique borrow each, and the core
// re-establishes the model's context on every entry.
unsafe impl Send for ThreadModel<'_> {}

impl ThreadModel<'_> {
    fn forward(self, ids: &[u32]) -> RankRows {
        let rank = self.rank;
        let mut rows = vec![0f32; ids.len() * self.vocab];
        let report = self
            .model
            .forward_logits(ids, &mut rows)
            .unwrap_or_else(|error| panic!("rank {rank}: forward refused: {error}"));
        assert_eq!(report.rank as usize, rank, "the report names another rank");
        RankRows {
            rank: rank as u32,
            rows,
            report,
        }
    }
}

/// Runs the same forward on all four ranks concurrently: the dense gather's
/// rendezvous needs every rank in flight.
fn forward_on_ranks(models: &mut [LoadedModel], ids: &[u32], vocab: usize) -> Vec<RankRows> {
    assert_eq!(4, models.len());

    std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let lent = ThreadModel { model, rank, vocab };
                scope.spawn(move || lent.forward(ids))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    })
}

/// Every f32's bits must match, and the first difference names its row and
/// column so a wrong band is named rather than averaged away.
fn assert_same_bytes(reference: &[f32], measured: &[f32], vocab: usize, label: &str, rank: u32) {
    assert_eq!(reference.len(), measured.len(), "{label}: row count");
    let mut differing: u64 = 0;
    let mut worst: f32 = 0.0;
    for (index, (left, right)) in reference.iter().zip(measured).enumerate() {
        if left.to_bits() != right.to_bits() {
            differing += 1;
            worst = worst.max((left - right).abs());
            if differing == 1 {
                eprintln!(
                    "{label}: rank {rank} first differs at row {} vocabulary {}: \
                     {left:e} vs {right:e}",
                    index / vocab,
                    index % vocab
                );
            }
        }
    }
    assert_eq!(
        0, differing,
        "{label}: rank {rank}'s gathered row is not the single-device row \
         ({differing} values, max |d| {worst:e})"
    );
}

/// One phase's models, their plan and the devices they borrow, dropped
/// together in the order the borrowing requires. `plan` and `devices` are held
/// only to outlive `models`, which borrows both.
struct Deployment {
    #[allow(dead_code)]
    plan: Session,
    #[allow(dead_code)]
    devices: Vec<DeviceSession>,
    models: Vec<LoadedModel>,
    vocab: usize,
    chunk: u32,
}

impl Deployment {
    /// Loads `mode` across four ranks and opens every rank's model.
    fn open(directory: &Path, mode: DenseMode, label: &str) -> Deployment {
        let options = match mode {
            DenseMode::Replica => LoadOptions::replica(CONTEXT_TOKENS),
            DenseMode::TensorParallel => LoadOptions::new(CONTEXT_TOKENS),
            DenseMode::ExpertParallel => {
                panic!("{label}: the expert-parallel arm is real_ep.rs's")
            }
            DenseMode::LayerSplit => {
                panic!("{label}: the layer split's forward is step 2 of its own design")
            }
        };
        let mut plan = Session::open(directory, CONTEXT_TOKENS).expect("the checkpoint opens");
        let mut devices: Vec<DeviceSession> = (0..4)
            .map(|index| DeviceSession::open(index).expect("the device opens"))
            .collect();
        let load = load_with(&mut plan, directory, &options, &mut devices).expect("the load ends");
        let mut models: Vec<LoadedModel> = (0..4)
            .map(|rank| {
                LoadedModel::open(
                    &plan,
                    &mut devices[rank],
                    rank as u32,
                    &load.ranks[rank].copies,
                )
                .expect("the rank's walk and arena agree")
            })
            .collect();
        let limits = models[0]
            .prefill_limits()
            .expect("the plan answers its limits");
        assert_eq!(
            4,
            plan.rank_count(),
            "{label}: the plan is not a four-rank plan"
        );
        eprintln!(
            "{label}: dense mode {:?}, {} context tokens, {} tokens per chunk, vocab {}",
            mode, limits.context_tokens, limits.chunk_tokens, limits.vocab
        );
        // The split is asserted, not assumed: the GDN `out_proj` holds
        // `hidden / ranks` rows per rank under `tensor_parallel` and the whole
        // tensor under `replica`. Without this, "tp4" in a label would be a
        // claim about a flag rather than about the bytes the walk emits.
        let expected_rows = match mode {
            DenseMode::TensorParallel => OUT_PROJ_ROWS / u64::from(plan.rank_count()),
            DenseMode::Replica | DenseMode::ExpertParallel | DenseMode::LayerSplit => OUT_PROJ_ROWS,
        };
        let mut out_proj_rows: Vec<(u64, u64)> = Vec::new();
        for extent in plan.extents(0).expect("rank 0 answers its extents") {
            if extent.role == ROLE_LINEAR_ATTN && extent.rows == expected_rows {
                out_proj_rows.push((extent.rows, extent.first_row));
            }
        }
        assert_eq!(
            OUT_PROJ_LAYERS,
            out_proj_rows.len(),
            "{label}: rank 0 holds {} extents of {expected_rows} rows, not one per GDN layer",
            out_proj_rows.len()
        );
        assert_eq!(
            (0, 0),
            out_proj_rows[0],
            "{label}: rank 0's first out_proj band does not start at row 0"
        );
        eprintln!(
            "{label}: {} GDN out_proj extents of {expected_rows} rows on rank 0 (from row {})",
            out_proj_rows.len(),
            out_proj_rows[0].1
        );
        Deployment {
            plan,
            devices,
            models,
            vocab: limits.vocab as usize,
            chunk: limits.chunk_tokens,
        }
    }

    /// Drops the models, then the devices, then the plan: the same order the
    /// loaded ABI requires (a model borrows both).
    fn close(mut self) {
        while let Some(mut model) = self.models.pop() {
            let _ = model.reset();
            drop(model);
        }
        self.devices.clear();
    }
}

/// The single-device reference: one forward over the whole prompt on rank 0,
/// before any rank joins a cluster.
fn single_device_rows(model: &mut LoadedModel, ids: &[u32], vocab: usize) -> RankRows {
    model
        .reset()
        .expect("the single-device rank returns to its start");
    let mut rows = vec![0.0f32; ids.len() * vocab];
    let report = model
        .forward_logits(ids, &mut rows)
        .expect("the single-device forward runs");
    assert_eq!(1, report.all_finite, "the reference was not finite");
    RankRows {
        rank: 0,
        rows,
        report,
    }
}

#[test]
fn tp4_dense_reproduces_the_single_device_row_byte_for_byte() {
    if !shard_load_enabled() {
        eprintln!("SKIP real-checkpoint: set INFERNO_SHARD_LOAD=1 to copy the checkpoint");
        return;
    }
    if !tp_enabled() {
        eprintln!("SKIP real-checkpoint: set INFERNO_TP=1 to join four tensor-parallel ranks");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };

    // --- phase 1: the reference, from the replica plan -----------------------
    let reference = {
        let mut deployment = Deployment::open(&directory, DenseMode::Replica, "replica");
        assert!(
            PROMPT_A.len() as u32 <= deployment.chunk,
            "replica: prompt A must fit one chunk"
        );
        let vocab = deployment.vocab;
        let rows = single_device_rows(&mut deployment.models[0], &PROMPT_A, vocab);
        assert_eq!(
            EXPECTED[0], rows.report.next_token,
            "replica: the single-device top-1 is not the recorded {}",
            EXPECTED[0]
        );
        eprintln!(
            "replica: single-device top-1 {} over {} tokens in {:.3} s",
            rows.report.next_token,
            rows.report.tokens,
            rows.report.elapsed_ns as f64 / 1e9
        );
        deployment.close();
        rows
    };

    // --- phase 2: the tensor-parallel deployment, four ranks joined ----------
    let mut deployment = Deployment::open(&directory, DenseMode::TensorParallel, "tp4");
    let vocab = deployment.vocab;
    assert!(
        PROMPT_A.len() as u32 <= deployment.chunk,
        "tp4: prompt A must fit one chunk"
    );
    // The join is what makes the dense gather reachable: before it the forward
    // refuses (`MissingTensor`), and after it every rank's model knows the
    // other three.
    LoadedModel::connect_cluster(&mut deployment.models).expect("the four ranks join");

    let prefill = forward_on_ranks(&mut deployment.models, &PROMPT_A, vocab);
    for measured in &prefill {
        assert_eq!(
            1, measured.report.all_finite,
            "tp4: rank {} was not finite",
            measured.rank
        );
        eprintln!(
            "tp4: rank {} top-1 {}, {} tokens, {:.3} ms, cold fetches {}, head {:.3} ms",
            measured.rank,
            measured.report.next_token,
            measured.report.tokens,
            measured.report.elapsed_ns as f64 / 1e6,
            measured.report.cold_fetches,
            measured.report.head_ns as f64 / 1e6,
        );
    }
    // The oracle: every rank's assembled row against the replica run's row.
    for measured in &prefill {
        assert_eq!(
            EXPECTED[0], measured.report.next_token,
            "tp4: rank {}'s gathered row gives top-1 {}, not {}",
            measured.rank, measured.report.next_token, EXPECTED[0]
        );
        assert_same_bytes(
            &reference.rows,
            &measured.rows,
            vocab,
            "tp4 prompt A",
            measured.rank,
        );
    }
    eprintln!(
        "tp4: all four ranks' gathered rows are the replica row's own bytes \
         ({} values each)",
        prefill[0].rows.len()
    );

    // --- chunk-vs-step invariance on the split path --------------------------
    // The same model, one token at a time: the recurrent state, the KV and the
    // dense gather all run at `tokens = 1` here, and the chain must be the
    // recorded one - a gather that only works at a chunk's shape would move it.
    let mut ids = vec![EXPECTED[0]];
    for step in 0..(EXPECTED.len() - 1) {
        let decoded = forward_on_ranks(&mut deployment.models, &[ids[step]], vocab);
        for measured in &decoded {
            assert_eq!(
                1,
                measured.report.all_finite,
                "tp4 step {}: rank {} was not finite",
                step + 1,
                measured.rank
            );
            assert_eq!(
                1,
                measured.report.tokens,
                "tp4 step {}: rank {} ran {} tokens",
                step + 1,
                measured.rank,
                measured.report.tokens
            );
        }
        for measured in &decoded[1..] {
            assert_same_bytes(
                &decoded[0].rows,
                &measured.rows,
                vocab,
                &format!("tp4 step {} rank {} vs rank 0", step + 1, measured.rank),
                measured.rank,
            );
        }
        ids.push(decoded[0].report.next_token);
    }
    assert_eq!(
        EXPECTED.to_vec(),
        ids,
        "tp4: the greedy chain through the split path is not the recorded one"
    );
    eprintln!("tp4: chunk-16 prefill then 7 single-token steps give {ids:?}");

    deployment.close();
}
