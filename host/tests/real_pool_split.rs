//! The hot/pool split is a plan decision with a measured default, and this test
//! is its regression guard (I-049's first move). The plan now reserves one
//! route's worth of slabs (10 x 48 = 480) for the hot side and hands the rest to
//! the LRU pool; the sweep that chose it moved prefill 4.78 -> 3.09 s and decode
//! 4.28 -> 2.88 s with cold fetches roughly halved.
//!
//! It asserts ids, never timings: a split that changes prompt A's greedy chain
//! means the combine layout/write path broke and the pool did not help, which is
//! exactly the failure a timing win would hide. `INFERNO_HOT_SLABS` re-runs the
//! sweep for a measurement.
//!
//! One load, then one 16-id prefill (prompt A, whose first id must stay 279)
//! and seven one-token forwards fed the model's own argmax, which is
//! `--max-tokens 8` with the prefill's id counted first. Every forward prints
//! the tier's own `cold_fetches`, `cold_fetch_ns` and `elapsed_ns`, so the
//! table's rows are the engine's numbers, not a wall clock around a harness.
//!
//! This file is a measurement lane's instrument, not a gate: it is behind
//! `INFERNO_SHARD_LOAD=1` like every real-checkpoint test, it asserts only the
//! ids that must not move, and it is removed once the split is decided.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};

/// The context the plan is made for: the same 4,096 the load tests use, unless
/// `INFERNO_CONTEXT_TOKENS` names another. The grid is the state reservation's
/// input, so a lane checking it at 32,768 or 262,144 runs this same one load
/// with that context rather than keeping a second copy of the harness.
const CONTEXT_TOKENS: u32 = 4_096;

/// `CONTEXT_TOKENS`, or the context the environment names.
fn context_tokens() -> u32 {
    match std::env::var("INFERNO_CONTEXT_TOKENS") {
        Ok(text) => text.parse().expect("INFERNO_CONTEXT_TOKENS is a u32"),
        Err(_) => CONTEXT_TOKENS,
    }
}

/// Prompt A: the published trace's first 16 ids.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Prompt A's greedy continuation, recorded in stage 29: 8 ids total, the
/// first of which the prefill itself names.
const EXPECTED: [u32; 8] = [279, 2614, 10895, 11, 321, 3019, 25522, 1518];

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| "unset".into())
}

#[test]
fn the_hot_pool_split_moves_cold_fetches_not_ids() {
    if std::env::var("INFERNO_SHARD_LOAD").as_deref() != Ok("1") {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the checkpoint across four ranks");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let mut plan = Session::open(&directory, context_tokens()).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..plan.rank_count())
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let load = load_with(
        &mut plan,
        &directory,
        &LoadOptions::replica(context_tokens()),
        &mut devices,
    )
    .expect("the load ends");
    let copies = load.ranks[0].copies.clone();
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &copies)
        .expect("the walk and the arena agree");

    model.reset().expect("the model returns to its start");

    let prefill = model.forward_ids(&PROMPT_A).expect("the prompt prefills");
    assert_eq!(PROMPT_A.len() as u32, prefill.tokens);
    assert_eq!(
        EXPECTED[0], prefill.next_token,
        "prompt A's first id moved: the layout/write path broke, the pool did not help"
    );
    eprintln!(
        "LANE_Q split hot={} pool={} | PREFILL tokens {} elapsed_ns {} cold {} cold_ns {} next {}",
        env("INFERNO_HOT_SLABS"),
        env("INFERNO_POOL_SLABS"),
        prefill.tokens,
        prefill.elapsed_ns,
        prefill.cold_fetches,
        prefill.cold_fetch_ns,
        prefill.next_token,
    );

    let mut ids = vec![prefill.next_token];
    let mut cold: u64 = 0;
    let mut cold_ns: u64 = 0;
    let mut elapsed: u64 = 0;
    let mut decode: u32 = 0;
    let mut id = prefill.next_token;
    while ids.len() < EXPECTED.len() {
        let step = model.forward_ids(&[id]).expect("one decode forward");
        assert_eq!(1, step.tokens);
        assert_eq!(1, step.all_finite);
        decode += 1;
        cold += u64::from(step.cold_fetches);
        cold_ns += step.cold_fetch_ns;
        elapsed += step.elapsed_ns;
        id = step.next_token;
        ids.push(id);
    }
    assert_eq!(EXPECTED, ids.as_slice(), "the greedy continuation moved");
    eprintln!(
        "LANE_Q split hot={} pool={} | DECODE forwards {} elapsed_ns {} cold {} cold_ns {} ids {:?}",
        env("INFERNO_HOT_SLABS"),
        env("INFERNO_POOL_SLABS"),
        decode,
        elapsed,
        cold,
        cold_ns,
        ids,
    );
    eprintln!(
        "LANE_Q split hot={} pool={} | PREFILL ms/token {:.2} DECODE ms/token {:.2}",
        env("INFERNO_HOT_SLABS"),
        env("INFERNO_POOL_SLABS"),
        prefill.elapsed_ns as f64 / 1e6 / f64::from(prefill.tokens),
        elapsed as f64 / 1e6 / f64::from(decode),
    );
}
