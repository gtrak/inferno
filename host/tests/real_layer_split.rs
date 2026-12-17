//! The layer split's four-rank walk against the single-device row
//! (`DESIGN-layer-split.md` §2-§3, `NIGHT-PLAN.md` step 2).
//!
//! **What the split is here.** Each rank owns twelve layers **whole** — their
//! dense tensors, all 512 of their experts, their KV/indexer/GDN state and their
//! router — and the only thing that crosses a boundary is the residual:
//! `state.hyper`, four hidden-wide f32 streams, copied from the producer's
//! device buffer into the consumer's over P2P. Nothing is summed, nothing is
//! gathered and no product is exchanged, because the router runs on the layer's
//! own owner over the full expert space.
//!
//! **So the oracle needs no tolerance: a peer copy moves bytes.** The single
//! device's f32 values are the split's f32 values — the same kernels, the same
//! order, the same operands, with a `cuMemcpyPeerAsync` where the single-device
//! run had the next layer reading a buffer it had just written. Every value of
//! the compared window must therefore have the same bits, and a differing one is
//! an offset, a stride, a stage that ran the wrong layers, or a residual that
//! crossed in the wrong direction — never a rounding.
//!
//! **Two phases, one process, one chunk.** Phase 1 loads the `replica` plan and
//! captures the head's last 66 rows — `forward_arena`'s logits window — over the
//! prompt. Phase 2 loads the `layer_split` plan, joins all four ranks, forwards the
//! same prompt on four threads and captures the same window from the rank that owns
//! `lm_head`. Both phases take the chunk from `INFERNO_CHUNK_TOKENS` and the walk
//! from `INFERNO_MICRO_BATCH`, so the two deployments differ in exactly one
//! variable — the split — and the compared rows are the same rows of the same
//! sequence.
//!
//! Two arms are worth running, and both must be 0-differ:
//!
//! * `INFERNO_CHUNK_TOKENS=4096` (walk = chunk, `m = 1`): the landed identity, one
//!   slice per forward, and the ring is the single working buffer.
//! * `INFERNO_CHUNK_TOKENS=16384 INFERNO_MICRO_BATCH=4096` (`m = 4`): the arm the
//!   pipeline's wall is measured at. The rows are the chunk's last 66, which live
//!   at the end of the final 4,096-token slice.
//!
//! An `INFERNO_HOP_DEPTH` of 2 or 4 changes no arithmetic — the ring moves the
//! same bytes into the same slot — so this test must pass at every depth, which is
//! what makes it the ring's correctness gate and not just the handoff's.
//!
//! Behind `INFERNO_SHARD_LOAD=1` and `INFERNO_LAYER_SPLIT=1`: two plans, five
//! arenas and a 132 GB mapping per phase.

use std::path::{Path, PathBuf};

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, ForwardReport, LoadedModel, Session};

/// The chunk the prompt is scored at and the context the plan is made for:
/// `INFERNO_CHUNK_TOKENS`, which both deployments pin so the compared rows are
/// the same rows.
const DEFAULT_CHUNK: u32 = 4_096;

/// The prompt: the published trace's first sixteen ids, cycled to one chunk.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Rows of the logits window the head writes per forward: `forward_arena`'s
/// `logits_rows`, which is what a banded head reads out.
const BAND: u32 = 66;

/// Layers the checkpoint has. **Not** how many one rank owns: the split's table
/// is a placement decision (`placement.balanced_ranges` is 17/11/9/11 and
/// `INFERNO_SPLIT_RANGES=even` is 12/12/12/12), so this test asserts that the
/// four ranks' counts *tile* the model rather than that they are equal — it is
/// the same test at any table, which is what makes it range-agnostic.
const LAYERS_TOTAL: u32 = 48;

/// The chunk both phases are scored at.
fn chunk() -> u32 {
    match std::env::var("INFERNO_CHUNK_TOKENS") {
        Ok(text) => text.parse().expect("INFERNO_CHUNK_TOKENS is a token count"),
        Err(_) => DEFAULT_CHUNK,
    }
}

/// Tokens one forward walk covers: `INFERNO_MICRO_BATCH`, and the chunk when it
/// is unset — so the default arm is one slice per forward (`m = 1`).
fn walk(chunk: u32) -> u32 {
    match std::env::var("INFERNO_MICRO_BATCH") {
        Ok(text) => text.parse().expect("INFERNO_MICRO_BATCH is a token count"),
        Err(_) => chunk,
    }
}

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn layer_split_enabled() -> bool {
    std::env::var("INFERNO_LAYER_SPLIT").is_ok_and(|value| value == "1")
}

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP real-checkpoint: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// One rank's model lent to one thread. `LoadedModel` owns a raw handle and is
/// not `Send`; each thread gets a **unique** borrow of one rank's model, and the
/// core re-establishes that rank's CUDA context on every call.
struct ThreadModel<'a> {
    model: &'a mut LoadedModel,
    rank: u32,
}

// SAFETY: one model per thread, one unique borrow each, and the core
// re-establishes the model's context on every entry.
unsafe impl Send for ThreadModel<'_> {}

impl ThreadModel<'_> {
    fn forward(&mut self, ids: &[u32]) -> ForwardReport {
        let rank = self.rank;
        self.model
            .forward_ids(ids)
            .unwrap_or_else(|error| panic!("rank {rank}: forward refused: {error}"))
    }

    /// One band of the head over the last forward's final activations. A method
    /// on the wrapper because a closure that touched `lent.model` directly would
    /// capture the `&mut LoadedModel` field alone, which is not `Send`.
    fn head_band(&mut self, first: u32, band: u32, out: &mut [f32]) {
        let rank = self.rank;
        self.model
            .head_band(first, band, out)
            .unwrap_or_else(|error| panic!("rank {rank}: head band refused: {error}"));
    }
}

/// The prompt at one chunk: the trace's sixteen ids cycled.
fn prompt(tokens: usize) -> Vec<u32> {
    (0..tokens)
        .map(|index| PROMPT_A[index % PROMPT_A.len()])
        .collect()
}

/// Reads one head window on all four ranks concurrently and returns the tail's:
/// a layer split holds a vocabulary band of `lm_head` on every rank, so the
/// window is the four bands gathered and a single-threaded call would wait for
/// ranks that are not coming.
fn head_band_on_ranks(
    models: &mut [LoadedModel],
    first: u32,
    band: u32,
    vocab: usize,
) -> Vec<f32> {
    assert_eq!(4, models.len());

    let windows: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let mut lent = ThreadModel {
                    model,
                    rank: rank as u32,
                };
                scope.spawn(move || {
                    let mut rows = vec![0f32; band as usize * vocab];
                    lent.head_band(first, band, &mut rows);
                    rows
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    });
    windows
        .into_iter()
        .nth(models.len() - 1)
        .expect("four ranks answered the head band")
}

/// Runs the same forward on all four ranks concurrently: the handoff's
/// rendezvous needs every rank in flight, so a single-threaded call would
/// deadlock on the first boundary.
fn forward_on_ranks(models: &mut [LoadedModel], ids: &[u32]) -> Vec<(u32, ForwardReport)> {
    assert_eq!(4, models.len());

    std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let mut lent = ThreadModel {
                    model,
                    rank: rank as u32,
                };
                scope.spawn(move || (lent.rank, lent.forward(ids)))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    })
}

/// Every f32's bits must match, and the first difference names its row and
/// column so a wrong band or a displaced residual is named rather than averaged
/// away.
fn assert_same_bytes(reference: &[f32], measured: &[f32], vocab: usize, label: &str) {
    assert_eq!(reference.len(), measured.len(), "{label}: value count");
    let mut differing: u64 = 0;
    let mut worst: f32 = 0.0;
    for (index, (left, right)) in reference.iter().zip(measured).enumerate() {
        if left.to_bits() != right.to_bits() {
            differing += 1;
            worst = worst.max((left - right).abs());
            if differing == 1 {
                eprintln!(
                    "{label}: first differs at row {} vocabulary {}: {left:e} vs {right:e}",
                    index / vocab,
                    index % vocab
                );
            }
        }
    }
    assert_eq!(
        0, differing,
        "{label}: the split's row is not the single-device row \
         ({differing} values, max |d| {worst:e})"
    );
}

/// One phase's models, their plan and the devices they borrow, dropped in the
/// order the borrowing requires. `plan` and `devices` are held only to outlive
/// `models`, which borrows both.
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
    /// Loads `mode` (over one rank for `replica`, four for `layer_split`) and
    /// opens every rank's model. Every rank's arena is checked against the
    /// layers it owns, so "twelve layers" in a label is a claim about the plan.
    fn open(directory: &Path, mode: DenseMode, label: &str, chunk: u32) -> Deployment {
        let options = match mode {
            DenseMode::Replica => LoadOptions::replica(chunk),
            DenseMode::LayerSplit => LoadOptions::layer_split(chunk),
            DenseMode::TensorParallel | DenseMode::ExpertParallel => {
                panic!("{label}: the tp4 and expert-parallel arms are their own tests")
            }
        };
        // Every phase opens all four device sessions: the load pipeline is
        // handed one session per rank of the **plan**, whatever subset of them
        // the deployment then opens models on.
        let ranks: usize = if mode == DenseMode::LayerSplit { 4 } else { 1 };
        let mut plan = Session::open(directory, chunk).expect("the checkpoint opens");
        let mut devices: Vec<DeviceSession> = (0..plan.rank_count())
            .map(|index| DeviceSession::open(index).expect("the device opens"))
            .collect();
        let load = load_with(&mut plan, directory, &options, &mut devices).expect("the load ends");
        let mut models: Vec<LoadedModel> = (0..ranks)
            .map(|rank| {
                let copies = load.ranks[rank].copies.clone();
                LoadedModel::open(&plan, &mut devices[rank], rank as u32, &copies)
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
        assert_eq!(
            chunk, limits.chunk_tokens_max,
            "{label}: INFERNO_CHUNK_TOKENS must pin the chunk to {chunk}"
        );
        let walked = walk(chunk);
        assert!(
            u64::from(walked) >= u64::from(BAND),
            "{label}: a {walked}-token walk cannot carry the head's {BAND}-row window"
        );
        eprintln!(
            "{label}: dense mode {:?}, {} context tokens, chunk {} of {}, walked {} token(s) at a              time, vocab {}",
            mode,
            limits.context_tokens,
            limits.chunk_tokens,
            limits.chunk_tokens_max,
            walked,
            limits.vocab
        );
        Deployment {
            plan,
            devices,
            models,
            vocab: limits.vocab as usize,
            chunk: limits.chunk_tokens_max,
        }
    }

    /// Drops the models, then the devices, then the plan: the order the loaded
    /// ABI requires (a model borrows both).
    fn close(mut self) {
        while let Some(mut model) = self.models.pop() {
            let _ = model.reset();
            drop(model);
        }
        self.devices.clear();
    }
}

#[test]
fn layer_split_four_rank_walk_is_the_single_device_row_byte_for_byte() {
    if !shard_load_enabled() {
        eprintln!("SKIP real-checkpoint: set INFERNO_SHARD_LOAD=1 to copy the checkpoint");
        return;
    }
    if !layer_split_enabled() {
        eprintln!("SKIP real-checkpoint: set INFERNO_LAYER_SPLIT=1 to join four stages");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let chunk = chunk();
    let walked = walk(chunk);
    assert!(
        walked >= chunk.min(BAND),
        "a {walked}-token walk cannot carry the head's {BAND}-row window"
    );
    let ids = prompt(chunk as usize);
    eprintln!(
        "layer-split identity: chunk {chunk} walked in {} slice(s) of at most {walked} tokens",
        chunk.div_ceil(walked)
    );

    // --- phase 1: the reference, from the replica plan -----------------------
    let (reference, reference_token) = {
        let mut deployment = Deployment::open(&directory, DenseMode::Replica, "replica", chunk);
        assert_eq!(chunk, deployment.chunk, "replica: chunk");
        let vocab = deployment.vocab;
        deployment.models[0]
            .reset()
            .expect("the single-device rank returns to its start");
        let report = deployment.models[0]
            .forward_ids(&ids)
            .expect("the single-device forward runs");
        assert_eq!(1, report.all_finite, "the reference was not finite");
        assert_eq!(
            LAYERS_TOTAL, report.layers,
            "replica: the reference walked {} layers of {LAYERS_TOTAL}",
            report.layers
        );
        let mut rows = vec![0f32; BAND as usize * vocab];
        // The window is the chunk's **last** `BAND` rows, which live at the end
        // of its final walk: a micro-batched forward keeps only the last slice's
        // activations, and this is where its rows are.
        deployment.models[0]
            .head_band(walked - BAND, BAND, &mut rows)
            .expect("the reference's logits window reads");
        eprintln!(
            "replica: top-1 {} over {} tokens in {:.3} s, {} logits values captured",
            report.next_token,
            report.tokens,
            report.elapsed_ns as f64 / 1e9,
            rows.len()
        );
        let token = report.next_token;
        deployment.close();
        (rows, token)
    };

    // --- phase 2: the layer split, four stages joined ------------------------
    let mut deployment = Deployment::open(&directory, DenseMode::LayerSplit, "layer-split", chunk);
    assert_eq!(chunk, deployment.chunk, "layer-split: chunk");
    let vocab = deployment.vocab;
    LoadedModel::connect_cluster(&mut deployment.models).expect("the four stages join");
    for model in deployment.models.iter_mut() {
        model.reset().expect("every stage returns to its start");
    }

    let reports = forward_on_ranks(&mut deployment.models, &ids);
    // **Not `walked`**: that name is the walk's width in this test, and
    // shadowing it here asked the head for row `48 - 66` of the final walk —
    // which is the shape of a test bug that reads as an engine panic.
    let layers_walked: u32 = reports.iter().map(|(_, report)| report.layers).sum();
    assert_eq!(
        LAYERS_TOTAL, layers_walked,
        "the four stages walked {layers_walked} layers of {LAYERS_TOTAL}; the \
         split's table must tile the model exactly once"
    );
    for (rank, report) in &reports {
        assert_eq!(
            1, report.all_finite,
            "layer-split: rank {rank} was not finite (mask {:#x})",
            report.layer_finite
        );
        assert!(
            report.layers > 0,
            "layer-split: rank {rank} walked no layer at all; the split's table \
             must give every stage work, and 17/11/9/11 is not 12/12/12/12"
        );
        assert_eq!(chunk, report.tokens, "layer-split: rank {rank} tokens");
        eprintln!(
            "layer-split: rank {rank} walked {} layers, top-1 {}, {:.3} ms, \
             cold fetches {}",
            report.layers,
            report.next_token,
            report.elapsed_ns as f64 / 1e6,
            report.cold_fetches,
        );
    }
    assert_eq!(
        reference_token, reports[3].1.next_token,
        "layer-split: the head rank's top-1 is not the single-device one"
    );

    // The oracle: the four bands' gathered window against the replica run's.
    // Every stage calls `head_band` because the bands are exchanged across all
    // four; the tail's answer is the one compared.
    let rows = head_band_on_ranks(&mut deployment.models, walked - BAND, BAND, vocab);
    assert_same_bytes(&reference, &rows, vocab, "layer-split logits window");
    eprintln!(
        "layer-split: the four-stage walk's head window is the replica row's own \
         bytes ({} values, {} rows of vocab {vocab})",
        rows.len(),
        BAND
    );

    deployment.close();
}
