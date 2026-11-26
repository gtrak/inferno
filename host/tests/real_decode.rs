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

use std::path::PathBuf;

use inferno_host::engine::loaded::{OpenReport, StepReport};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadError, LoadedModel, Session};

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
