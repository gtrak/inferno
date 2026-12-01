//! Decode on the loaded path: a step is a chunk of one (issue I-045).
//!
//! **The question.** `core/src/model/loaded.zig` can run one forward over a
//! prompt, and chunked prefill walks a longer prompt with `State.length` as the
//! absolute position. What this file tests is the shape the user asked for: a
//! *sequence* that accepts one token at a time, appends its KV at absolute
//! position `p`, attends over `[0, p)`, and returns the logits of `p`. The
//! claim is that a step is the same forward with a chunk of one, not a second
//! chain — so the comparison is decode-against-chunked-prefill, never against
//! a bit-exact expectation.
//!
//! **Why the band is 0.25 relative RMS.** The state carry across a chunk
//! boundary is bit-exact, but the NVFP4 router is discontinuous: stage 24
//! measured 1 chunk vs 2x32 at 64 ids moving `max|dlogit|` to 1.109 at relative
//! RMS 8.2e-2 (KL 5.9e-3), and 3 chunks dropped natural-text top-1 to 8/10
//! (`plan.md` §7i). A decode step makes every position after the prompt a chunk
//! boundary, so the comparison here carries the same class of difference: 0.25
//! is ~3x the measured 8.2e-2 two-chunk effect, chosen to fire on a genuinely
//! different row (a step that did not append KV, attended the wrong rows, or
//! advanced the wrong mRoPE position) while tolerating the router's discrete
//! expert flips. It is not an architecture tolerance and must not be tightened
//! by re-baselining: if the number moves, that is a finding.
//!
//! **The two prompts.** The ids are the published trace's first 33 WikiText-2
//! ids (`tools/ref-trace/traces/published/logits/quality/wiki2_r0/case.txt`);
//! the second prompt starts inside the same document so the test is not one
//! lucky row.
//!
//! **Cost.** Every run maps 132 GB and copies 52 GB into four cards, and a
//! 66-token forward was measured at 314 s cold (22,872 cold slabs off disk), so
//! this file is behind `INFERNO_SHARD_LOAD=1` and the checkpoint is named by
//! `INFERNO_MODEL_DIR` only. The first comparison is cold; the repeat is warm,
//! which is also the determinism check.
//!
//! **The TP=4 head test (I-049 stage 27a).** The second test in this file
//! verifies the loaded forward's head wiring: four replica models on devices
//! 0-3 are joined with `connect_cluster`, then one prompt-A forward runs on
//! four threads (the gather's rendezvous needs all four concurrently). The head
//! exchange is a *concat of disjoint vocabulary bands*, not a sum: rank `r`
//! writes `[r*vocab/4, (r+1)*vocab/4)` and peer-copies the other three bands in.
//! A gathered row must therefore be **bit-identical** to the single-device row
//! captured in the same run — f32 bytes exactly, no tolerance band, because
//! there is no floating-point summation anywhere on the path. A byte that
//! differs is a stride or offset bug, and the assertion names the first
//! differing index and which rank's band it lands in. It is behind
//! `INFERNO_TP4=1` on top of `INFERNO_SHARD_LOAD=1`, because it is a bigger run
//! than a single rank's (four tiers, four forward scratch regions).

use std::path::PathBuf;
use std::time::Instant;

use inferno_host::engine::loaded::{OpenReport, StepReport};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, ForwardReport, LoadError, LoadedModel, Session};

/// Context the plan is made for: the same 4,096 the load tests use.
const CONTEXT_TOKENS: u32 = 4_096;

/// One chunk of 16, then a fresh 8 + 8 single-token steps, keeping position 15.
const PROMPT_IDS: usize = 16;

/// The published trace's ids 0..33; prompt A is 0..16 and prompt B is 20..36.
const TRACE_IDS: [u32; 36] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
    279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11,
    321, 30246, 303,
];

/// The relative-RMS band; see the module doc for its reason and measurement.
const BAND_RELATIVE_RMS: f64 = 0.25;

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// Argmax over the whole vocabulary, with its value.
fn argmax(row: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    let mut value = f32::NEG_INFINITY;
    for (index, candidate) in row.iter().enumerate() {
        if *candidate > value {
            best = index;
            value = *candidate;
        }
    }
    (best, value)
}

/// `||ours - reference|| / ||reference||` over the row, in f64.
fn relative_rms(reference: &[f32], ours: &[f32]) -> f64 {
    let mut error = 0.0f64;
    let mut signal = 0.0f64;
    for (r, o) in reference.iter().zip(ours) {
        error += (f64::from(*o) - f64::from(*r)).powi(2);
        signal += f64::from(*r).powi(2);
    }
    (error / signal).sqrt()
}

/// Nanoseconds as seconds, for the attribution line.
fn secs(nanoseconds: u64) -> f64 {
    nanoseconds as f64 / 1e9
}

/// Prints one forward's own terms (I-053's attribution, re-measured): the MoE
/// lap, the tier's cold fetch inside it, the expert products that remain, and
/// everything outside the MoE blocks. The hi/lo split is the one that moved.
fn report_attribution(label: &str, report: &inferno_host::load::ForwardReport) {
    eprintln!(
        "  {label}: {} tokens, wall {:.3} s = MoE lap {:.3} s [tier cold fetch {:.3} s over {} slabs, \
         expert products {:.3} s] + rest {:.3} s, of which the head {:.3} s \
         ({} us/row)",
        report.tokens,
        secs(report.elapsed_ns),
        secs(report.moe_ns),
        secs(report.cold_fetch_ns),
        report.cold_fetches,
        secs(report.moe_ns.saturating_sub(report.cold_fetch_ns)),
        secs(report.elapsed_ns.saturating_sub(report.moe_ns)),
        secs(report.head_ns),
        report.head_ns / u64::from(report.tokens.max(1)) / 1_000,
    );
}

/// The largest absolute logit difference, for the report.
fn max_abs_difference(reference: &[f32], ours: &[f32]) -> f64 {
    reference.iter().zip(ours).fold(0.0f64, |worst, (r, o)| {
        worst.max((f64::from(*o) - f64::from(*r)).abs())
    })
}

/// One comparison's rows: the one-chunk prefill's row 15 and the 8+8-step
/// path's row 15, plus the ids both paths name and the core's device argmax.
struct Measured {
    chunk_row: Vec<f32>,
    step_row: Vec<f32>,
    chunk_next: u32,
    step_next: u32,
    /// The device argmax the no-logits `step` reported at position 8. Reported
    /// only: row 8's chunking differs between the two paths, so its argmax is
    /// not held to the position-15 equality (that is the band's whole point).
    first_step_next: u32,
}

impl Measured {
    fn argmax(&self) -> (usize, usize) {
        (argmax(&self.chunk_row).0, argmax(&self.step_row).0)
    }
}

/// Runs one prompt both ways: one 16-id chunk, then fresh 8 ids + 8 steps.
fn measure(model: &mut LoadedModel, ids: &[u32], vocab: usize) -> Measured {
    assert_eq!(PROMPT_IDS, ids.len());
    assert!(vocab > 0);

    // Path one: the whole prompt in one chunk, after a reset the model-level
    // path requires (a forward continues whatever the caches hold).
    model.reset().expect("the model returns to its start");
    let mut chunk = vec![0.0f32; ids.len() * vocab];
    let report = model
        .forward_logits(ids, &mut chunk)
        .expect("the one-chunk prefill runs");
    report_attribution("one-chunk prefill", &report);
    assert_eq!(PROMPT_IDS as u32, report.tokens);
    assert_eq!(
        1, report.all_finite,
        "a layer of the one-chunk prefill was not finite"
    );
    let chunk_row = chunk[(PROMPT_IDS - 1) * vocab..PROMPT_IDS * vocab].to_vec();
    assert!(chunk_row.iter().all(|value| value.is_finite()));
    assert!(chunk_row.iter().any(|value| *value != 0.0));

    // Path two: fresh, prefill 8 ids in one chunk, then 8 single-token steps.
    // The sequence's own open resets, so the one-chunk caches cannot leak in.
    let mut sequence = model
        .sequence(&ids[..8])
        .expect("the 8-id prompt prefills through the sequence");
    let OpenReport {
        position,
        next_token,
        ..
    } = sequence.open_report();
    assert_eq!(8, position, "the prompt's 8 rows are the sequence's");
    assert!(
        sequence
            .prompt_logits()
            .iter()
            .all(|value| value.is_finite())
    );
    assert_eq!(
        argmax(sequence.prompt_logits()).0,
        next_token as usize,
        "the open report's argmax is not the prompt row's"
    );

    // The first post-prompt token through `step` rather than `step_logits`:
    // same forward, no logits copy. Its report names its own row's argmax.
    let first: StepReport = sequence
        .step(ids[8])
        .expect("the first single-token step runs");
    assert_eq!(8, first.position);
    assert_eq!(9, first.next_position);
    assert_eq!(1, first.all_finite);
    assert_eq!(9, sequence.position());
    let first_step_next = first.next_token;

    // A token id past the vocabulary is a refusal with a name, not a panic and
    // not a step: the sequence is still live at position 9 afterwards.
    assert!(matches!(
        sequence.step(u32::MAX),
        Err(LoadError::OutOfRange)
    ));
    assert_eq!(9, sequence.position());

    let mut step_row = vec![0.0f32; vocab];
    let mut last = StepReport::default();
    for token in &ids[9..] {
        last = sequence
            .step_logits(*token, &mut step_row)
            .expect("a single-token step runs and writes its row");
    }
    assert_eq!(PROMPT_IDS as u32, sequence.position());
    assert_eq!((PROMPT_IDS - 1) as u32, last.position);
    assert_eq!(PROMPT_IDS as u32, last.next_position);
    assert_eq!(1, last.all_finite);
    assert!(step_row.iter().all(|value| value.is_finite()));
    assert!(step_row.iter().any(|value| *value != 0.0));
    let step_next = last.next_token;
    assert_eq!(
        argmax(&step_row).0,
        step_next as usize,
        "the step's device argmax disagrees with its own logits row"
    );
    sequence.close();

    Measured {
        chunk_row,
        step_row,
        chunk_next: report.next_token,
        step_next,
        first_step_next,
    }
}

/// The comparison the lane exists for: argmax equal, relative RMS inside the
/// band, and every row finite.
fn compare(measured: &Measured, ids: &[u32], label: &str) -> f64 {
    let (chunk_argmax, step_argmax) = measured.argmax();
    let delta = max_abs_difference(&measured.chunk_row, &measured.step_row);
    let rms = relative_rms(&measured.chunk_row, &measured.step_row);
    eprintln!(
        "{label}: ids {:?}\n  one chunk of 16 -> top-1 {chunk_argmax} (device {})\n  \
         8 prefill + 8 steps -> top-1 {step_argmax} (device {}, first step {})\n  \
         max|dlogit| {delta:.6e}, relative RMS {rms:.6e} (band {BAND_RELATIVE_RMS})",
        ids, measured.chunk_next, measured.step_next, measured.first_step_next,
    );
    assert_eq!(
        chunk_argmax, step_argmax,
        "{label}: the argmax moved between one chunk and 8+8 steps"
    );
    assert_eq!(
        chunk_argmax as u32, measured.chunk_next,
        "{label}: the chunk's device argmax is not its own row's"
    );
    assert_eq!(
        step_argmax as u32, measured.step_next,
        "{label}: the step's device argmax is not its own row's"
    );
    assert!(
        rms < BAND_RELATIVE_RMS,
        "{label}: relative RMS {rms:.6e} is outside the measured band {BAND_RELATIVE_RMS} \
         (a step is not the same forward at a chunk of one)"
    );
    rms
}

#[test]
fn a_loaded_step_is_a_chunk_of_one() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::replica(CONTEXT_TOKENS);
    let load = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    let rank = &load.ranks[0];
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &rank.copies)
        .expect("the walk and the arena agree");
    let limits = model.prefill_limits().expect("the plan answers its limits");
    let vocab = usize::try_from(limits.vocab).expect("the vocabulary fits a usize");
    assert!(
        TRACE_IDS.iter().all(|id| *id < limits.vocab),
        "a prompt id is outside the vocabulary"
    );
    eprintln!(
        "loaded: {} tokens per chunk, {} context, {vocab} vocabulary",
        limits.chunk_tokens, limits.context_tokens
    );

    // The prompt policy's named refusals, before any state is owned.
    assert!(matches!(model.sequence(&[]), Err(LoadError::EmptyPrompt)));

    let prompt_a = &TRACE_IDS[0..PROMPT_IDS];
    let prompt_b = &TRACE_IDS[20..20 + PROMPT_IDS];

    // 1 and 2: the comparison, then the same comparison again, bit for bit.
    let first = measure(&mut model, prompt_a, vocab);
    compare(&first, prompt_a, "prompt A");
    let repeat = measure(&mut model, prompt_a, vocab);
    compare(&repeat, prompt_a, "prompt A repeat");
    assert_eq!(
        first.chunk_row, repeat.chunk_row,
        "prompt A: two one-chunk prefills differ"
    );
    assert_eq!(
        first.step_row, repeat.step_row,
        "prompt A: two 8+8-step decodes differ"
    );
    assert_eq!(first.chunk_next, repeat.chunk_next);
    assert_eq!(first.step_next, repeat.step_next);
    eprintln!(
        "prompt A determinism: both paths bit-identical over two runs ({} f32 values each)",
        first.chunk_row.len() + first.step_row.len()
    );

    // 3: a second prompt, so the agreement is not one lucky row.
    let second = measure(&mut model, prompt_b, vocab);
    let rms = compare(&second, prompt_b, "prompt B");
    eprintln!(
        "SUMMARY: prompt A rel RMS {:.6e}, prompt B rel RMS {rms:.6e}, band {BAND_RELATIVE_RMS}",
        relative_rms(&first.chunk_row, &first.step_row)
    );
}

// --- I-049 stage 27a: the TP=4 head on the loaded path ----------------------

fn tp4_enabled() -> bool {
    std::env::var("INFERNO_TP4").is_ok_and(|value| value == "1")
}

/// One rank's model lent to one scoped thread for one forward.
///
/// `LoadedModel` is `!Send` on purpose: it owns a raw core handle, and the
/// core's CUDA context is one thread's at a time. The head gather is a
/// four-thread rendezvous, so the test states the contract the core already
/// enforces: each thread is handed exactly one model, it touches only that
/// model, and every ABI entry point makes that model's context current before
/// it issues work (`loaded.zig`'s `setCurrentFor`). The models are not moved;
/// the borrow is unique for the scope.
struct ThreadModel<'a> {
    model: &'a mut LoadedModel,
    rank: usize,
}

// SAFETY: see `ThreadModel`. One model per thread, unique borrow, and the core
// re-establishes the model's context on every call.
unsafe impl Send for ThreadModel<'_> {}

impl ThreadModel<'_> {
    /// Resets this rank and runs one forward. The wrapper is consumed by value
    /// so the closure that calls this captures the whole `Send` wrapper rather
    /// than the `!Send` field inside it.
    fn forward(self, ids: &[u32], vocab: usize) -> RankRows {
        let rank = self.rank;
        self.model
            .reset()
            .unwrap_or_else(|error| panic!("rank {rank}: reset refused: {error}"));
        let mut rows = vec![0.0f32; ids.len() * vocab];
        let report = self
            .model
            .forward_logits(ids, &mut rows)
            .unwrap_or_else(|error| panic!("rank {rank}: the four-rank forward refused: {error}"));
        RankRows {
            rank: rank as u32,
            rows,
            report,
        }
    }
}

/// What one rank's forward produced: the whole `[ids][vocab]` rows and the
/// report (its `next_token` is the device argmax of the last row).
struct RankRows {
    rank: u32,
    rows: Vec<f32>,
    report: ForwardReport,
}

/// Runs one forward per rank on four threads, concurrently. Each rank resets
/// first so the run starts at position zero; the barrier inside the head gather
/// waits for all four, so a sequential loop would time out instead.
fn forward_on_ranks(models: &mut [LoadedModel], ids: &[u32], vocab: usize) -> Vec<RankRows> {
    assert_eq!(4, models.len());
    assert!(vocab > 0);

    std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let lent = ThreadModel { model, rank };
                scope.spawn(move || lent.forward(ids, vocab))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    })
}

/// The first index whose f32 *bits* differ, or `None` when every value is the
/// same bytes. Bit comparison, not `==`: the invariant is a concat of bands, so
/// `-0.0` vs `0.0` and every NaN payload are differences, not equal values.
fn first_byte_difference(reference: &[f32], ours: &[f32]) -> Option<usize> {
    reference
        .iter()
        .zip(ours)
        .position(|(left, right)| left.to_bits() != right.to_bits())
        .or_else(|| (reference.len() != ours.len()).then(|| reference.len().min(ours.len())))
}

/// Asserts one rank's gathered rows are the single-device rows, byte for byte.
///
/// On a difference the panic names the flat f32 index, the token row, the
/// vocabulary column and the rank band the column falls in — enough to tell a
/// band-stride bug from a band that was never copied in.
fn assert_same_bytes(reference: &[f32], ours: &[f32], vocab: usize, label: &str, rank: u32) {
    assert_eq!(
        reference.len(),
        ours.len(),
        "{label}: rank {rank} produced {} values, the single-device run produced {}",
        ours.len(),
        reference.len()
    );
    let Some(index) = first_byte_difference(reference, ours) else {
        eprintln!(
            "{label}: rank {rank}'s {} values ({} rows) are byte-identical to the single-device rows",
            reference.len(),
            reference.len() / vocab
        );
        return;
    };
    let differing = reference
        .iter()
        .zip(ours)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    let row = index / vocab;
    let column = index % vocab;
    let band = column / (vocab / 4);
    panic!(
        "{label}: rank {rank}'s gathered row differs from the single-device row at f32 index \
         {index} (token row {row}, vocabulary column {column}, in rank {band}'s band): \
         single-device {:#010x} ({:?}), TP=4 {:#010x} ({:?}); {differing} of {} values differ",
        reference[index].to_bits(),
        reference[index],
        ours[index].to_bits(),
        ours[index],
        reference.len()
    );
}

/// `/proc/self/status`'s resident and peak-resident sizes, in KiB.
fn resident_kib() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut current = 0u64;
    let mut peak = 0u64;
    for line in status.lines() {
        let mut fields = line.split_whitespace();
        match fields.next() {
            Some("VmRSS:") => {
                current = fields
                    .next()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0)
            }
            Some("VmHWM:") => {
                peak = fields
                    .next()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0)
            }
            _ => {}
        }
    }
    (current, peak)
}

fn report_resident(label: &str) {
    let (current, peak) = resident_kib();
    eprintln!(
        "RSS {label}: VmRSS {:.2} GiB, VmHWM {:.2} GiB",
        current as f64 / 1_048_576.0,
        peak as f64 / 1_048_576.0
    );
}

/// The single-device reference: reset, run the whole prompt as one chunk, and
/// keep every row. Must run **before** `connect_cluster`, while this rank still
/// holds the whole `lm_head`.
fn single_device_rows(model: &mut LoadedModel, ids: &[u32], vocab: usize) -> RankRows {
    model
        .reset()
        .expect("the single-device rank returns to its start");
    let mut rows = vec![0.0f32; ids.len() * vocab];
    let report = model
        .forward_logits(ids, &mut rows)
        .expect("the single-device forward runs");
    RankRows {
        rank: 0,
        rows,
        report,
    }
}

/// One prompt through the four-rank head: assert the device argmax and the
/// gathered row, then the four ranks against each other.
fn assert_prompt(
    prompt: &[u32],
    reference: &RankRows,
    gathered: &[RankRows],
    vocab: usize,
    label: &str,
    expected_top1: u32,
) {
    assert_eq!(PROMPT_IDS, prompt.len());
    assert_eq!(4, gathered.len());
    let mut wall = 0.0f64;
    for measured in gathered {
        assert_eq!(
            measured.rank, measured.report.rank,
            "{label}: the thread and the report disagree about the rank"
        );
        assert_eq!(
            PROMPT_IDS as u32, measured.report.tokens,
            "{label}: rank {} ran a different token count",
            measured.rank
        );
        assert_eq!(
            1, measured.report.all_finite,
            "{label}: rank {}'s residual was not finite at every layer",
            measured.rank
        );
        eprintln!(
            "{label}: rank {} top-1 {} (single-device {expected_top1}), forward {:.3} s, \
             cold fetches {}, tier pinned {:.2} GiB",
            measured.rank,
            measured.report.next_token,
            measured.report.elapsed_ns as f64 / 1e9,
            measured.report.cold_fetches,
            measured.report.tier_pinned_bytes as f64 / (1u64 << 30) as f64,
        );
        wall += measured.report.elapsed_ns as f64 / 1e9;
        assert_eq!(
            expected_top1, measured.report.next_token,
            "{label}: rank {}'s gathered row gives top-1 {}, not the single-device {expected_top1}",
            measured.rank, measured.report.next_token
        );
        assert_same_bytes(&reference.rows, &measured.rows, vocab, label, measured.rank);
    }
    // The four gathered rows are the same bytes as each other because each is
    // the same single-device row; state it, so a per-rank discrepancy is named.
    for measured in &gathered[1..] {
        assert_same_bytes(
            &gathered[0].rows,
            &measured.rows,
            vocab,
            &format!("{label} rank {} vs rank 0", measured.rank),
            measured.rank,
        );
    }
    eprintln!("{label}: four ranks' forward wall time sums to {wall:.3} s");
}

/// Four replica models on devices 0-3, joined at the head, must reproduce the
/// single-device row byte for byte.
#[test]
fn a_tp4_head_gathers_the_single_device_row() {
    if !tp4_enabled() {
        eprintln!("SKIP: set INFERNO_TP4=1 to join four loaded ranks (the gather needs all four)");
        return;
    }
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB each of the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::replica(CONTEXT_TOKENS);
    let load = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    report_resident("after the load");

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
    report_resident("after the four model opens");

    let limits = models[0]
        .prefill_limits()
        .expect("the plan answers its limits");
    let vocab = usize::try_from(limits.vocab).expect("the vocabulary fits a usize");
    assert_eq!(
        0,
        vocab % 4,
        "the head is split four ways, so the vocabulary must divide by four"
    );
    let per_rank = vocab / 4;
    assert!(
        TRACE_IDS.iter().all(|id| *id < limits.vocab),
        "a prompt id is outside the vocabulary"
    );
    eprintln!(
        "loaded four replicas: {vocab} vocabulary, {per_rank} rows per rank, \
         {} context tokens, {} tokens per chunk",
        limits.context_tokens, limits.chunk_tokens
    );

    let prompt_a = &TRACE_IDS[0..PROMPT_IDS];
    let prompt_b = &TRACE_IDS[20..20 + PROMPT_IDS];

    // The reference first, while rank 0 still holds the whole lm_head: the same
    // rank, the same arena and the same prompt the four-rank run will use.
    let reference_a = single_device_rows(&mut models[0], prompt_a, vocab);
    let reference_b = single_device_rows(&mut models[0], prompt_b, vocab);
    report_resident("after the two single-device forwards");
    // The single-device sanity: the reference is the recorded row's top-1, so a
    // moved baseline is named before any TP=4 comparison can absorb it.
    for (label, reference, expected_top1) in [
        ("prompt A", &reference_a, 279),
        ("prompt B", &reference_b, 660),
    ] {
        assert_eq!(
            PROMPT_IDS as u32, reference.report.tokens,
            "{label}: the single-device forward ran a different token count"
        );
        assert_eq!(1, reference.report.all_finite);
        assert_eq!(
            expected_top1, reference.report.next_token,
            "{label}: the single-device top-1 is not the recorded {expected_top1}"
        );
        eprintln!(
            "{label}: single-device reference top-1 {expected_top1}, forward {:.3} s",
            reference.report.elapsed_ns as f64 / 1e9
        );
    }

    LoadedModel::connect_cluster(&mut models).expect("the four ranks join at the head");
    // The shared rendezvous is process-wide: a second cluster join must be
    // refused by name, not silently attach to the barrier the four ranks
    // already own. The core's stderr line (`ClusterInUse`) is the evidence.
    let second = LoadedModel::connect_cluster(&mut models);
    assert!(
        matches!(second, Err(LoadError::Refused)),
        "a second cluster join was not refused by code: {second:?}"
    );
    eprintln!("second connect refused as expected: {second:?} (core log names ClusterInUse)");
    eprintln!("connected: rank r holds rows [r*{per_rank}, (r+1)*{per_rank}) of lm_head");

    let started = Instant::now();
    let gathered_a = forward_on_ranks(&mut models, prompt_a, vocab);
    eprintln!(
        "prompt A: four-rank wall {:.3} s",
        started.elapsed().as_secs_f64()
    );
    assert_prompt(prompt_a, &reference_a, &gathered_a, vocab, "prompt A", 279);
    report_resident("after prompt A under TP=4");

    let started = Instant::now();
    let gathered_b = forward_on_ranks(&mut models, prompt_b, vocab);
    eprintln!(
        "prompt B: four-rank wall {:.3} s",
        started.elapsed().as_secs_f64()
    );
    assert_prompt(prompt_b, &reference_b, &gathered_b, vocab, "prompt B", 660);
    report_resident("after prompt B under TP=4");

    // Close each model with its own context current, so the core frees the
    // right device allocations: `reset` is what makes a rank's context current,
    // and the models are borrowed from `plan`/`devices`, which outlive them.
    while let Some(mut model) = models.pop() {
        model
            .reset()
            .expect("a rank returns to its start before close");
        drop(model);
    }
    eprintln!("closed: four ranks released, devices and plan still hold their arenas");
}
