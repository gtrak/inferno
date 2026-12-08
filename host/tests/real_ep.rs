//! Expert parallel measured against the FP8 default: four arms, one tree
//! (I-105, I-106).
//!
//! **The two shapes.** `DenseMode::Replica` is every non-expert tensor whole on
//! every rank, so no dense gather exists and a rank's hidden state is complete;
//! `DenseMode::ExpertParallel` loads the dense linears identically and computes
//! only the 128 experts a rank owns, exchanging them by expert id through
//! `Cluster.gather_experts` before one combine. Both are run here against the
//! **dense dtype the forward actually binds** - BF16 words or the shipped E4M3
//! default (`INFERNO_DENSE_FP8`) - because until I-106 an EP run could only be
//! BF16: `connect` refused a converted `lm_head` by name on the belief that the
//! head gather moved BF16 weight rows. It does not. The loaded gather
//! (`model/loaded.zig`'s `gatherHead`) copies each rank's **f32 logits band**
//! out of `state.logits`, so a converted head's E4M3 codes and per-row scales
//! never cross the link and the join has no dtype question to ask. Four arms in
//! one process is what makes the EP saving a wall number instead of a ceiling.
//!
//! **What it asserts, per arm.** The greedy chain is prompt A's recorded one
//! (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), every rank finite, the
//! `lm_head` extents in the dtype the arm claims (so an arm label cannot be
//! decoration), and **the four ranks' logit rows are bit-identical** - which is
//! the gathered-versus-own-row claim: a rank's own band is `[rank*vocab/4,
//! (rank+1)*vocab/4)` of the row it computed, and every other band arrived by
//! `copy_peer`. Bit patterns, not a tolerance: the exchange moves f32 logits,
//! so no arithmetic is re-run on the receiving side and there is nothing to
//! round differently. A difference here would be a gather that moved the wrong
//! bytes.
//!
//! **What it reports, per arm.** Decode wall per token, the tier's fetch span,
//! the exposed and hidden parts of it, bytes per rank per step, the head's own
//! lap and the id hash - the table stage 75 could not fill.
//!
//! **Cost.** Four arenas and a 132 GB mapping **per arm**, behind
//! `INFERNO_SHARD_LOAD=1` and `INFERNO_EP=1`; the checkpoint is named by
//! `INFERNO_MODEL_DIR`. Four arms sequentially is ~2-3 minutes.

use std::path::{Path, PathBuf};

use inferno_host::load::ffi::{EXTENT_MODE_E4M3, EXTENT_MODE_RAW};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, ForwardReport, LoadedModel, Session};

/// The context the plan is made for: the same 4,096 the load tests use.
const CONTEXT_TOKENS: u32 = 4_096;

/// Prompt A: the published trace's first 16 ids.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Prompt A's greedy continuation, recorded in stage 29 and produced by the
/// replica plan in every run since: 8 ids, the first of which the prefill names.
const EXPECTED: [u32; 8] = [279, 2614, 10895, 11, 321, 3019, 25522, 1518];

/// `manifest.Role.lm_head`'s tag (`weights/manifest.zig`), as the plan reports
/// it: the extent whose mode says which dtype the head is a band of.
const ROLE_LM_HEAD: u32 = 1;

/// The chunk every arm is also measured at, so the two deployments are
/// compared at **equal token count**: `replica`'s own bound is 448 and EP's is
/// 59 (the `.expert` combine's `[num_experts][tokens][hidden]`), and a
/// cross-chunk ratio is not a comparison.
const EQUAL_CHUNK: usize = 59;

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// Whether the four-arena copy is asked for. The name is the marker
/// `tools/real_checkpoint_gate.py` discovers a real-checkpoint test by: a file
/// that gates itself on the checkpoint but carries no marker is in no table at
/// all, which is how this file went unlisted until I-106.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

/// One measured deployment: a dense layout, a dense dtype, and the label the
/// table is read by.
#[derive(Clone, Copy)]
struct Arm {
    label: &'static str,
    mode: DenseMode,
    fp8: bool,
    /// Tokens one forward of this plan accepts, asserted per arm so a shape that
    /// silently changed is named rather than measured.
    chunk: u32,
}

impl Arm {
    fn options(self) -> LoadOptions {
        match self.mode {
            DenseMode::Replica => LoadOptions::replica(CONTEXT_TOKENS),
            DenseMode::ExpertParallel => LoadOptions::expert_parallel(CONTEXT_TOKENS),
            DenseMode::TensorParallel => {
                panic!("{}: the dense gather is not wired", self.label)
            }
            DenseMode::LayerSplit => {
                panic!("{}: the layer split's forward is step 2", self.label)
            }
        }
    }
}

/// The four arms the ceiling needs: two deployments times the two dense dtypes.
const ARMS: [Arm; 4] = [
    Arm {
        label: "replica/BF16",
        mode: DenseMode::Replica,
        fp8: false,
        chunk: 448,
    },
    Arm {
        label: "replica/E4M3",
        mode: DenseMode::Replica,
        fp8: true,
        chunk: 448,
    },
    Arm {
        label: "EP/BF16",
        mode: DenseMode::ExpertParallel,
        fp8: false,
        chunk: 59,
    },
    Arm {
        label: "EP/E4M3",
        mode: DenseMode::ExpertParallel,
        fp8: true,
        chunk: 59,
    },
];

/// One rank's forward, as the four threads report it.
struct RankForward {
    rank: u32,
    report: ForwardReport,
    /// The whole `[ids.len()][vocab]` logit rows this rank assembled, so the
    /// four ranks' gathers can be compared bit for bit.
    logits: Vec<f32>,
}

/// One model lent to one thread. `LoadedModel` owns a raw handle, so it is not
/// `Send` by itself; the safety argument is the same one `real_decode.rs` makes:
/// each thread gets a **unique** borrow of one rank's model, and the core
/// re-establishes that rank's CUDA context on every call.
struct ThreadModel<'a> {
    model: &'a mut LoadedModel,
    rank: usize,
    vocab: usize,
}

// SAFETY: one model per thread, one unique borrow each, and the core
// re-establishes the model's context on every entry.
unsafe impl Send for ThreadModel<'_> {}

impl ThreadModel<'_> {
    fn forward(self, ids: &[u32]) -> RankForward {
        let rank = self.rank;
        let mut logits = vec![0f32; ids.len() * self.vocab];
        let report = self
            .model
            .forward_logits(ids, &mut logits)
            .unwrap_or_else(|error| panic!("rank {rank}: forward refused: {error}"));
        assert_eq!(report.rank as usize, rank, "the report names another rank");
        RankForward {
            rank: rank as u32,
            report,
            logits,
        }
    }
}

/// Runs the same forward on all four ranks concurrently: both the expert
/// gather's rendezvous and the head gather's need every rank in flight.
fn forward_on_ranks(models: &mut [LoadedModel], ids: &[u32], vocab: usize) -> Vec<RankForward> {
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

/// FNV-1a 64 over the ids, so every arm's chain carries a hash a reader can
/// compare without transcribing eight numbers. Ids are hashed as their four
/// little-endian bytes.
fn id_hash(ids: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for id in ids {
        for byte in id.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// The gathered-versus-own-row check: every rank's row must be the *same bits*.
///
/// A rank's own band is the quarter of the row it computed; the other three
/// arrived by `copy_peer`. Two ranks agreeing on the whole row therefore means
/// each one's received copies are exactly the owner's own bytes - and because
/// the gather moves f32 logits rather than weight rows, no arithmetic runs
/// twice, so this is a bit-pattern comparison and not a tolerance.
fn assert_rows_identical(label: &str, forwards: &[RankForward], vocab: usize) -> u32 {
    let reference = &forwards[0];
    let mut compared: u32 = 0;
    for other in &forwards[1..] {
        assert_eq!(
            reference.logits.len(),
            other.logits.len(),
            "{label}: row size"
        );
        let mut differing: u64 = 0;
        let mut worst: f32 = 0.0;
        for (index, (left, right)) in reference.logits.iter().zip(&other.logits).enumerate() {
            if left.to_bits() != right.to_bits() {
                differing += 1;
                worst = worst.max((left - right).abs());
                if differing == 1 {
                    let band = index / vocab;
                    eprintln!(
                        "{label}: rank {} row {band} first differs at vocab {index}: \
                         {left:e} vs {right:e}",
                        other.rank
                    );
                }
            }
        }
        assert_eq!(
            0, differing,
            "{label}: rank {}'s gathered row is not rank {}'s row (max |d| {worst:e})",
            other.rank, reference.rank
        );
        compared += 1;
    }
    compared
}

/// Prints one forward's fetch accounting and returns the next token every rank
/// agreed on.
fn report_forward(label: &str, forwards: &[RankForward], vocab: usize) -> u32 {
    let mut next = u32::MAX;
    for measured in forwards {
        let report = &measured.report;
        assert_eq!(
            1, report.all_finite,
            "{label}: rank {} was not finite",
            measured.rank
        );
        if next == u32::MAX {
            next = report.next_token;
        } else {
            assert_eq!(
                next, report.next_token,
                "{label}: rank {}'s gathered row names another token",
                measured.rank
            );
        }
        eprintln!(
            "{label}: rank {} tokens {} next {} | wall {:.3} ms, moe {:.3} ms, head {:.3} ms | \
             cold {} ({} B) span {:.3} ms exposed {:.3} ms hidden {:.3} ms",
            measured.rank,
            report.tokens,
            report.next_token,
            report.elapsed_ns as f64 / 1e6,
            report.moe_ns as f64 / 1e6,
            report.head_ns as f64 / 1e6,
            report.cold_fetches,
            report.cold_fetch_bytes,
            report.fetch_span_ns as f64 / 1e6,
            report.fetch_exposed_ns as f64 / 1e6,
            report.fetch_overlapped_ns as f64 / 1e6,
        );
    }
    let pairs = assert_rows_identical(label, forwards, vocab);
    eprintln!(
        "{label}: {pairs} rank pairs' logit rows bit-identical over {} values",
        forwards[0].logits.len()
    );
    next
}

/// `report_forward` without the per-rank line: the same assertions, for a
/// warmup pass whose timings are not quoted.
fn report_quietly(label: &str, forwards: &[RankForward], vocab: usize) -> u32 {
    let mut next = u32::MAX;
    for measured in forwards {
        assert_eq!(
            1, measured.report.all_finite,
            "{label}: rank {} was not finite",
            measured.rank
        );
        if next == u32::MAX {
            next = measured.report.next_token;
        } else {
            assert_eq!(
                next, measured.report.next_token,
                "{label}: rank {}'s gathered row names another token",
                measured.rank
            );
        }
    }
    let pairs = assert_rows_identical(label, forwards, vocab);
    eprintln!(
        "{label}: {pairs} rank pairs' logit rows bit-identical over {} values",
        forwards[0].logits.len()
    );
    next
}

/// What one arm's table row is made of.
struct ArmRow {
    label: &'static str,
    ids: Vec<u32>,
    /// Decode wall of the slowest rank: worst step and median step, ms.
    worst_step_ms: f64,
    median_step_ms: f64,
    /// Medians over the decode steps, slowest rank of the four for the times
    /// and the median rank for the bytes (each rank fetches its own share).
    median_bytes: u64,
    median_span_ms: f64,
    median_exposed_ms: f64,
    median_head_ms: f64,
    /// The equal-chunk forward, same quantities per token.
    chunk_ms_per_token: f64,
    chunk_bytes_per_rank: u64,
    chunk_span_ms: f64,
    chunk_exposed_ms: f64,
}

fn median(values: &mut [f64]) -> f64 {
    assert!(!values.is_empty());
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// One pass of the chain: prompt A's prefill and seven decode steps, with the
/// per-step quantities the table is built from. `verbose` prints every rank's
/// line; a warmup pass prints only its ids.
struct ChainStats {
    ids: Vec<u32>,
    steps_ms: Vec<f64>,
    bytes: Vec<f64>,
    spans: Vec<f64>,
    exposed: Vec<f64>,
    heads: Vec<f64>,
}

impl ChainStats {
    fn worst_step_ms(&self) -> f64 {
        self.steps_ms.iter().copied().fold(0.0f64, f64::max)
    }
}

/// Runs prompt A's chain on all four ranks and collects the per-step numbers.
///
/// Every step's logit rows are compared bit for bit across the four ranks, and
/// the chain is asserted to be the recorded one - in the warmup pass as well, so
/// the measured pass cannot be the only one that had to be right.
fn run_chain(models: &mut [LoadedModel], label: &str, vocab: usize, verbose: bool) -> ChainStats {
    assert!(!label.is_empty());
    assert!(vocab > 0);

    let prefill = forward_on_ranks(models, &PROMPT_A, vocab);
    let first = if verbose {
        report_forward(&format!("{label} prefill 16"), &prefill, vocab)
    } else {
        report_quietly(&format!("{label} prefill 16"), &prefill, vocab)
    };
    assert_eq!(
        EXPECTED[0], first,
        "{label}: prefill: the greedy chain's first id moved"
    );

    let mut stats = ChainStats {
        ids: vec![first],
        steps_ms: Vec::new(),
        bytes: Vec::new(),
        spans: Vec::new(),
        exposed: Vec::new(),
        heads: Vec::new(),
    };
    for step in 0..(EXPECTED.len() - 1) {
        let decoded = forward_on_ranks(models, &[stats.ids[step]], vocab);
        let name = format!("{label} decode {}", step + 1);
        let next = if verbose {
            report_forward(&name, &decoded, vocab)
        } else {
            report_quietly(&name, &decoded, vocab)
        };
        stats.ids.push(next);
        stats
            .steps_ms
            .push(slowest(&decoded, |report| report.elapsed_ns as f64 / 1e6));
        stats
            .bytes
            .push(slowest(&decoded, |report| report.cold_fetch_bytes as f64));
        stats.spans.push(slowest(&decoded, |report| {
            report.fetch_span_ns as f64 / 1e6
        }));
        stats.exposed.push(slowest(&decoded, |report| {
            report.fetch_exposed_ns as f64 / 1e6
        }));
        stats
            .heads
            .push(slowest(&decoded, |report| report.head_ns as f64 / 1e6));
    }
    stats
}

/// The slowest rank's value of one quantity: a four-rank step is as slow as its
/// slowest member, which is the number a wall claim is about.
fn slowest(forwards: &[RankForward], quantity: fn(&ForwardReport) -> f64) -> f64 {
    assert!(!forwards.is_empty());

    forwards
        .iter()
        .map(|measured| quantity(&measured.report))
        .fold(0.0f64, f64::max)
}

/// Runs one arm end to end and returns its numbers.
fn measure_arm(directory: &Path, arm: Arm) -> ArmRow {
    eprintln!("\n=== {} ===", arm.label);
    // The dtype switch is the core's (`weights/dense_fp8.zig`): the plan's
    // extents are converted at load time and the forward binds what the plan
    // says, so it must be set before the session plans and not move inside the
    // arm.
    //
    // SAFETY: this test binary sets the variable before any rank thread exists
    // and joins every thread it spawns before returning, so no other thread can
    // read the environment while it is being written.
    unsafe { std::env::set_var("INFERNO_DENSE_FP8", if arm.fp8 { "1" } else { "0" }) };

    let mut plan = Session::open(directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let load =
        load_with(&mut plan, directory, &arm.options(), &mut devices).expect("the load ends");

    // The dtype the arm claims, read off the plan: the `lm_head` extents are
    // E4M3 codes plus per-row scales in the FP8 arms and BF16 words in the
    // BF16 ones. Without this, "E4M3" in a label would be a claim about an
    // environment variable rather than about the bytes the head is a band of.
    let wanted = if arm.fp8 {
        EXTENT_MODE_E4M3
    } else {
        EXTENT_MODE_RAW
    };
    let mut head_slot_bytes: u64 = 0;
    let mut head_extents: u32 = 0;
    for rank in 0..plan.rank_count() {
        for extent in plan.extents(rank).expect("every rank has extents") {
            if extent.role != ROLE_LM_HEAD {
                continue;
            }
            assert_eq!(
                wanted, extent.mode,
                "{}: rank {rank} lm_head extent is mode {}",
                arm.label, extent.mode
            );
            head_slot_bytes += extent.slot_bytes;
            head_extents += 1;
        }
    }
    assert!(head_extents > 0, "{}: no lm_head extent", arm.label);
    eprintln!(
        "{}: {head_extents} lm_head extents, {head_slot_bytes} B of head per rank",
        arm.label
    );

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
    let vocab = limits.vocab as usize;
    eprintln!(
        "{}: {} context tokens, {} tokens per chunk, vocab {vocab}",
        arm.label, limits.context_tokens, limits.chunk_tokens
    );
    assert_eq!(
        arm.chunk, limits.chunk_tokens,
        "{}: the plan's chunk moved",
        arm.label
    );
    assert!(
        PROMPT_A.len() as u32 <= limits.chunk_tokens,
        "{}: prompt A must fit one chunk",
        arm.label
    );

    // **The join that used to refuse a converted head.** If `connect` ever
    // reintroduces a dtype refusal for an E4M3 head, every FP8 arm dies here.
    LoadedModel::connect_cluster(&mut models).expect("the four ranks join");

    // **Warmup, then measure** (stage 73's method): the expert pool's window is
    // route statistics, so the first chain an arm runs is cold and its steps are
    // not comparable between deployments - EP fetches a quarter of replica's
    // slabs and reaches its steady state sooner. One unmeasured chain warms both
    // arms to the same second-pass state; its ids are asserted too, because a
    // warmup that disagreed would make the measured pass a coincidence.
    let warmup = run_chain(&mut models, &format!("{} warmup", arm.label), vocab, false);
    assert_eq!(
        EXPECTED.to_vec(),
        warmup.ids,
        "{}: the warmup chain is not the recorded one",
        arm.label
    );
    for model in models.iter_mut() {
        model.reset().expect("the rank returns to its start");
    }
    let measured = run_chain(&mut models, arm.label, vocab, true);
    let produced = measured.ids.clone();
    eprintln!("{} ids {produced:?}", arm.label);
    assert_eq!(
        EXPECTED.to_vec(),
        produced,
        "{}: the greedy chain is not the recorded one",
        arm.label
    );
    let hash = id_hash(&produced);
    eprintln!("{} id hash {hash:#018x}", arm.label);

    // The equal-chunk forward: this plan's own maximum chunk capped at
    // `EQUAL_CHUNK`, after a reset so the number is not a decode step counted as
    // prefill. Both deployments accept 59, which is what makes the two columns
    // comparable at all.
    let chunk: Vec<u32> = (0..EQUAL_CHUNK)
        .map(|index| PROMPT_A[index % PROMPT_A.len()])
        .collect();
    for model in models.iter_mut() {
        model.reset().expect("the rank returns to its start");
    }
    let full = forward_on_ranks(&mut models, &chunk, vocab);
    let chunk_next = report_forward(&format!("{} chunk {EQUAL_CHUNK}", arm.label), &full, vocab);
    let chunk_wall_ms = full
        .iter()
        .map(|measured| measured.report.elapsed_ns as f64 / 1e6)
        .fold(0.0f64, f64::max);
    let chunk_bytes = full
        .iter()
        .map(|measured| measured.report.cold_fetch_bytes)
        .max()
        .unwrap_or(0);
    let chunk_span = full
        .iter()
        .map(|measured| measured.report.fetch_span_ns as f64 / 1e6)
        .fold(0.0f64, f64::max);
    let chunk_exposed = full
        .iter()
        .map(|measured| measured.report.fetch_exposed_ns as f64 / 1e6)
        .fold(0.0f64, f64::max);
    eprintln!(
        "{} chunk {EQUAL_CHUNK}: next {chunk_next}, slowest rank {chunk_wall_ms:.3} ms = \
         {:.3} ms/token",
        arm.label,
        chunk_wall_ms / EQUAL_CHUNK as f64
    );
    for model in models.iter_mut() {
        model.reset().expect("the rank returns to its start");
    }

    let mut steps_ms_sorted = measured.steps_ms.clone();
    let worst_step_ms = measured.worst_step_ms();
    let mut bytes = measured.bytes;
    let mut spans = measured.spans;
    let mut exposed = measured.exposed;
    let mut heads = measured.heads;
    let row = ArmRow {
        label: arm.label,
        ids: produced,
        worst_step_ms,
        median_step_ms: median(&mut steps_ms_sorted),
        median_bytes: median(&mut bytes) as u64,
        median_span_ms: median(&mut spans),
        median_exposed_ms: median(&mut exposed),
        median_head_ms: median(&mut heads),
        chunk_ms_per_token: chunk_wall_ms / EQUAL_CHUNK as f64,
        chunk_bytes_per_rank: chunk_bytes,
        chunk_span_ms: chunk_span,
        chunk_exposed_ms: chunk_exposed,
    };
    // Drop this arm's models, arenas and mapping before the next arm's, so the
    // four arms do not have to fit in VRAM together.
    drop(models);
    row
}

#[test]
fn four_arms_of_deployment_and_dense_dtype_reproduce_prompt_a() {
    if std::env::var("INFERNO_EP").as_deref() != Ok("1") {
        eprintln!("SKIP: set INFERNO_EP=1 to run four ranks in both deployments");
        return;
    }
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the checkpoint across four ranks");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };

    let mut rows: Vec<ArmRow> = Vec::with_capacity(ARMS.len());
    for arm in ARMS {
        rows.push(measure_arm(&directory, arm));
    }

    // The table, printed once at the end so a reader gets the comparison rather
    // than four interleaved logs. `exposed` is the part of the fetch span the
    // device could not hide (stage 73's term), and `bytes` is the cold expert
    // traffic per rank per step - the quantity EP divides by four.
    eprintln!("\n=== four arms, one tree (context {CONTEXT_TOKENS}) ===");
    eprintln!(
        "{:<14} {:>10} {:>10} {:>12} {:>10} {:>10} {:>10} {:>10} {:>18}",
        "arm",
        "med ms/tok",
        "worst ms",
        "med B/rank",
        "span ms",
        "exposed ms",
        "head ms",
        "chunk ms/t",
        "id hash"
    );
    for row in &rows {
        eprintln!(
            "{:<14} {:>10.3} {:>10.3} {:>12} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:#018x}",
            row.label,
            row.median_step_ms,
            row.worst_step_ms,
            row.median_bytes,
            row.median_span_ms,
            row.median_exposed_ms,
            row.median_head_ms,
            row.chunk_ms_per_token,
            id_hash(&row.ids),
        );
    }
    eprintln!(
        "equal chunk {EQUAL_CHUNK}: arm, ms/token, B/rank, span, exposed (the gather's own \
         bytes are on top and land outside this term)"
    );
    for row in &rows {
        eprintln!(
            "  {:<14} {:.3} ms/token, {} B/rank, span {:.3} ms, exposed {:.3} ms",
            row.label,
            row.chunk_ms_per_token,
            row.chunk_bytes_per_rank,
            row.chunk_span_ms,
            row.chunk_exposed_ms,
        );
    }

    // Every arm must produce the recorded chain, and the two dtypes of one
    // deployment **need not** agree with each other: E4M3 dense weights are a
    // different model by 9.05e-3 KL (I-094), so a cross-dtype id difference is
    // a quality signal, not a gather defect. What is asserted is that every arm
    // reproduces the recorded chain, which is what the four-arm comparison is
    // only meaningful on.
    for row in &rows {
        assert_eq!(EXPECTED.to_vec(), row.ids, "{}: chain moved", row.label);
    }
}
