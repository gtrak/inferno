//! Is a micro-batched chunk the same model? (`DESIGN-layer-split.md` M7, the
//! licensing question behind every number above 1,037 t/s.)
//!
//! **Why this is a test and not an assumption.** The layer split's pipelined
//! wall is measured at `m = 4` — a 16,384-token chunk walked as four 4,096-token
//! slices — while every quality number this project has was measured at `m = 1`.
//! A walk boundary is invisible to the *state carry* (`State.length` is the
//! absolute position, so the KV append, the mRoPE row and the GDN recurrence
//! continue across a slice), but it is not obviously invisible to the
//! **router**: `plan.md` §7i records that chunked prefill is bit-exact in the
//! state carry and *not* in the logits, because the NVFP4 router is
//! discontinuous at a batch boundary. So the equivalence m>1 needs is a
//! measurement, and this is it.
//!
//! **One deployment, two walks.** Both phases load the `replica` plan — the
//! single-device path, no layer split, no handoff — and forward the same
//! 16,384-token prompt at chunk 16,384. Phase 1 lets one forward walk the whole
//! chunk (`m = 1`); phase 2 pins the walk to 4,096 (`INFERNO_MICRO_BATCH=4096`,
//! i.e. `m = 4`, the arm the split's 1,037 t/s is measured at). The two runs
//! therefore differ in exactly one variable: how many slices the chunk was
//! walked in.
//!
//! **The comparison is the chunk's last 66 logits rows, as bits.** That is
//! `forward_arena.logits_rows`, the window the head keeps, and it is the rows a
//! quality run scores. `m = 1` writes them from the chunk's own final
//! activations and `m = 4` from the last slice's — the same 66 rows of the same
//! sequence either way.
//!
//! **What each verdict licenses.**
//!
//! * 0 differing values: micro-batching is exact, the fast arm is the model, and
//!   every later lane may trust `m > 1` without a quality arm.
//! * Any differing value: `m > 1` is a *different model* by some amount, and the
//!   100-chunk KLD at the micro-batch width is owed before any number measured
//!   on it is quoted. The count and `max |d|` are printed and the test fails —
//!   not as a regression, but because a lane that reads "green" must not go on
//!   to quote an m>1 wall.
//!
//! Behind `INFERNO_SHARD_LOAD=1` and `INFERNO_MICRO_BATCH_ARM=1`: two plans, four
//! arenas each and a 132 GB mapping per phase.

use std::path::{Path, PathBuf};

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};

/// The chunk both phases forward, and the context the plan is made for.
const CHUNK: u32 = 16_384;

/// The walk phase 2 pins: `m = 4` over the chunk, the split's fast arm.
const WALK: u32 = 4_096;

/// Rows of the logits window the head writes per forward: `forward_arena`'s
/// `logits_rows`, which is what a banded head reads out.
const BAND: u32 = 66;

/// The prompt: the published trace's first sixteen ids, cycled to one chunk.
const PROMPT: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn micro_batch_arm_enabled() -> bool {
    std::env::var("INFERNO_MICRO_BATCH_ARM").is_ok_and(|value| value == "1")
}

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP real-checkpoint: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// The prompt at one chunk: the trace's sixteen ids cycled.
fn prompt(tokens: usize) -> Vec<u32> {
    (0..tokens)
        .map(|index| PROMPT[index % PROMPT.len()])
        .collect()
}

/// One phase's walk of the chunk: what the head wrote, and the top-1 the
/// sampler read out of it.
struct Walked {
    window: Vec<f32>,
    next_token: u32,
    elapsed_ns: u64,
    cold_fetches: u32,
}

/// Forwards `CHUNK` tokens on the replica plan with the walk pinned to `walk`,
/// and reads the chunk's last `BAND` logits rows back.
///
/// The walk is `INFERNO_MICRO_BATCH`, the planner's own knob: it sizes the
/// forward arena and the state reservation to `walk` tokens and leaves the chunk
/// (the caller's bound) alone. `walk == CHUNK` is therefore `m = 1` and
/// `walk == 4,096` is `m = 4`, on one binary and one plan shape.
fn walk_chunk(directory: &Path, ids: &[u32], walk: u32, label: &str) -> Walked {
    unsafe { std::env::set_var("INFERNO_MICRO_BATCH", walk.to_string()) };
    let mut plan = Session::open(directory, CHUNK).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..plan.rank_count())
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::replica(CHUNK);
    let load = load_with(&mut plan, directory, &options, &mut devices).expect("the load ends");
    let copies = load.ranks[0].copies.clone();
    let mut model =
        LoadedModel::open(&plan, &mut devices[0], 0, &copies).expect("the walk and arena agree");
    let limits = model.prefill_limits().expect("the plan answers its limits");
    assert_eq!(
        CHUNK, limits.chunk_tokens_max,
        "{label}: INFERNO_CHUNK_TOKENS must pin the chunk to {CHUNK}"
    );
    let vocab = usize::try_from(limits.vocab).expect("the vocabulary fits a usize");
    assert!(ids.iter().all(|id| *id < limits.vocab));
    model.reset().expect("the rank returns to its start");
    let report = model.forward_ids(ids).expect("the forward runs");
    assert_eq!(1, report.all_finite, "{label}: the forward was not finite");
    assert_eq!(
        48, report.layers,
        "{label}: the walk covered {} layers",
        report.layers
    );
    assert_eq!(CHUNK, report.tokens, "{label}: tokens");
    // The band the head kept is the chunk's **last** `BAND` rows, and with a
    // micro-batched walk it lives at the end of the final slice: rows
    // `walk - BAND .. walk` of that slice, which are the chunk's rows
    // `CHUNK - BAND .. CHUNK`.
    let mut window = vec![0f32; BAND as usize * vocab];
    model
        .head_band(walk - BAND, BAND, &mut window)
        .expect("the logits window reads");
    eprintln!(
        "{label}: chunk {CHUNK} walked in {} slice(s) of at most {walk} tokens, top-1 {} in \
         {:.3} s, {} cold fetches, {} logits values captured",
        CHUNK.div_ceil(walk),
        report.next_token,
        report.elapsed_ns as f64 / 1e9,
        report.cold_fetches,
        window.len()
    );
    Walked {
        window,
        next_token: report.next_token,
        elapsed_ns: report.elapsed_ns,
        cold_fetches: report.cold_fetches,
    }
}

#[test]
fn a_micro_batched_chunk_is_the_single_walk_chunk() {
    if !shard_load_enabled() {
        eprintln!("SKIP real-checkpoint: set INFERNO_SHARD_LOAD=1 to copy the checkpoint");
        return;
    }
    if !micro_batch_arm_enabled() {
        eprintln!(
            "SKIP real-checkpoint: set INFERNO_MICRO_BATCH_ARM=1 to license m>1 \
             (this is the M7 comparison, not a run on every gate)"
        );
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let ids = prompt(CHUNK as usize);

    // --- phase 1: one slice, the arm every quality number was measured at ----
    let single = walk_chunk(&directory, &ids, CHUNK, "m=1");

    // --- phase 2: four slices, the arm the pipeline's wall is measured at ----
    let sliced = walk_chunk(&directory, &ids, WALK, "m=4");

    // The two walk's top-1 decisions are the head's own row, so a different one
    // is already a different model; say it before the value comparison does.
    assert_eq!(
        single.next_token, sliced.next_token,
        "m=1 and m=4 disagree on the chunk's next token ({} vs {})",
        single.next_token, sliced.next_token
    );

    let mut differing: u64 = 0;
    let mut worst: f32 = 0.0;
    let mut first: Option<usize> = None;
    for (index, (left, right)) in single.window.iter().zip(&sliced.window).enumerate() {
        if left.to_bits() != right.to_bits() {
            differing += 1;
            worst = worst.max((left - right).abs());
            first.get_or_insert(index);
        }
    }
    let values = single.window.len() as u64;
    eprintln!(
        "micro-batch: {values} logits values compared as bits at chunk {CHUNK}: \
         {differing} differ, max |d| {worst:e}, first at {first:?}"
    );
    // The one number the whole campaign's m>1 arms rest on.
    if differing == 0 {
        eprintln!(
            "MICRO-BATCH VERDICT: identical at m=4 — the fast arm is the single walk's own \
             bytes ({values} values, 0 differ)"
        );
    } else {
        eprintln!(
            "MICRO-BATCH VERDICT: DIFFERS at m=4 — {differing} of {values} values, max |d| \
             {worst:e}. An m>1 number is a different model's number until the 100-chunk KLD at \
             the micro-batch width is inside the bar."
        );
    }
    assert_eq!(
        0, differing,
        "m=4 is not the m=1 forward: {differing} of {values} logits values differ \
         (max |d| {worst:e}, first at {first:?}). The pipeline's wall is measured on this arm, \
         so it is a scheduling datapoint and not the model until the KLD arm lands \
         (DESIGN-layer-split.md M7)"
    );

    // Wall time is not this test's verdict, but the two arms' per-token cost is
    // what the pipeline exists for, and it is free to report beside the bytes.
    eprintln!(
        "micro-batch: m=1 {:.1} us/token ({:.0} t/s), m=4 {:.1} us/token ({:.0} t/s), \
         1 slice vs 4, cold fetches {} vs {}",
        single.elapsed_ns as f64 / 1e3 / f64::from(CHUNK),
        f64::from(CHUNK) * 1e9 / single.elapsed_ns as f64,
        sliced.elapsed_ns as f64 / 1e3 / f64::from(CHUNK),
        f64::from(CHUNK) * 1e9 / sliced.elapsed_ns as f64,
        single.cold_fetches,
        sliced.cold_fetches,
    );
}
