//! Expert parallel on four loaded ranks (I-105).
//!
//! **The shape.** `LoadOptions::expert_parallel` is the deployment neither
//! existing mode could express: the dense linears are whole on every rank (so
//! no `gather_dense`, no `gather_shared`), and each rank computes only the 128
//! experts it owns, which are exchanged by expert id through
//! `Cluster.gather_experts` before the one combine. The four ranks are joined
//! with `connect_cluster`, exactly as the TP=4 head test joins them.
//!
//! **What it asserts.** The ids, not the timings: prompt A's greedy chain must
//! be the recorded one (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), which
//! is the same chain the replica plan produces, so a product that was gathered
//! from the wrong expert or a route that was left out of the plan names itself.
//!
//! **What it reports.** Per forward: the tier's cold fetches, the bytes they
//! moved, the fetch span, the exposed part of it and the hidden part — the
//! numbers stage 73 measured on the replica plan (268.2 MB/rank, 37.7 ms, 95.9 %
//! of the exposure on the wire) and the ones this shape is supposed to cut to
//! 67.05 MB/rank and ~9.4 ms. The wall is reported, not claimed: one run cannot
//! separate a 10 ms move from this box's noise.
//!
//! **Cost.** Four arenas and a 132 GB mapping, behind `INFERNO_SHARD_LOAD=1`
//! and `INFERNO_EP=1`; the checkpoint is named by `INFERNO_MODEL_DIR`.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, ForwardReport, LoadedModel, Session};

/// The context the plan is made for: the same 4,096 the load tests use.
const CONTEXT_TOKENS: u32 = 4_096;

/// Prompt A: the published trace's first 16 ids.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Prompt A's greedy continuation, recorded in stage 29 and produced by the
/// replica plan in every run since: 8 ids, the first of which the prefill names.
const EXPECTED: [u32; 8] = [279, 2614, 10895, 11, 321, 3019, 25522, 1518];

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// One rank's forward, as the four threads report it.
struct RankForward {
    rank: u32,
    report: ForwardReport,
}

/// One model lent to one thread. `LoadedModel` owns a raw handle, so it is not
/// `Send` by itself; the safety argument is the same one `real_decode.rs` makes:
/// each thread gets a **unique** borrow of one rank's model, and the core
/// re-establishes that rank's CUDA context on every call.
struct ThreadModel<'a> {
    model: &'a mut LoadedModel,
    rank: usize,
}

// SAFETY: one model per thread, one unique borrow each, and the core
// re-establishes the model's context on every entry.
unsafe impl Send for ThreadModel<'_> {}

impl ThreadModel<'_> {
    fn forward(self, ids: &[u32]) -> RankForward {
        let rank = self.rank;
        let report = self
            .model
            .forward_ids(ids)
            .unwrap_or_else(|error| panic!("rank {rank}: forward refused: {error}"));
        assert_eq!(report.rank as usize, rank, "the report names another rank");
        RankForward {
            rank: rank as u32,
            report,
        }
    }
}

/// Runs the same forward on all four ranks concurrently: the expert gather's
/// rendezvous and the head gather's both need every rank in flight.
fn forward_on_ranks(models: &mut [LoadedModel], ids: &[u32]) -> Vec<RankForward> {
    assert_eq!(4, models.len());

    std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let lent = ThreadModel { model, rank };
                scope.spawn(move || lent.forward(ids))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    })
}

/// Prints one forward's fetch accounting and returns the next token every rank
/// agreed on.
fn report_forward(label: &str, forwards: &[RankForward]) -> u32 {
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
            "{label}: rank {} tokens {} next {} | wall {:.3} ms, moe {:.3} ms | \
             cold {} ({} B) span {:.3} ms exposed {:.3} ms hidden {:.3} ms",
            measured.rank,
            report.tokens,
            report.next_token,
            report.elapsed_ns as f64 / 1e6,
            report.moe_ns as f64 / 1e6,
            report.cold_fetches,
            report.cold_fetch_bytes,
            report.fetch_span_ns as f64 / 1e6,
            report.fetch_exposed_ns as f64 / 1e6,
            report.fetch_overlapped_ns as f64 / 1e6,
        );
    }
    next
}

#[test]
fn four_ranks_expert_parallel_reproduce_prompt_a() {
    if std::env::var("INFERNO_EP").as_deref() != Ok("1") {
        eprintln!("SKIP: set INFERNO_EP=1 to run four ranks with expert-parallel experts");
        return;
    }
    if std::env::var("INFERNO_SHARD_LOAD").as_deref() != Ok("1") {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the checkpoint across four ranks");
        return;
    }
    // **The BF16 arm, and why it is forced here.** `connect` refuses a converted
    // `lm_head` by name (`WeightDtype`): the head gather moves BF16 rows and an
    // E4M3 band is codes plus per-row scales, a layout no hook moves. That is a
    // pre-existing constraint of the head exchange, not of the expert exchange,
    // and wiring an E4M3 head gather is not this lane's change. The dense dtype
    // does not interact with the routed products, and prompt A's chain is the
    // BF16-era one the tree records, so the ids remain the bar.
    //
    // SAFETY: this binary has one test and it runs on the main test thread
    // before any other thread reads the environment; nothing else in the
    // process mutates it.
    unsafe { std::env::set_var("INFERNO_DENSE_FP8", "0") };
    let Some(directory) = checkpoint() else {
        return;
    };
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::expert_parallel(CONTEXT_TOKENS);
    let load = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");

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
    eprintln!(
        "expert parallel: {} context tokens, {} tokens per chunk (replica's is 448)",
        limits.context_tokens, limits.chunk_tokens
    );
    assert_eq!(
        59, limits.chunk_tokens,
        "the expert-parallel plan's chunk is the `.expert` combine's own token bound"
    );
    assert!(
        PROMPT_A.len() as u32 <= limits.chunk_tokens,
        "prompt A must fit one chunk"
    );

    LoadedModel::connect_cluster(&mut models).expect("the four ranks join");

    // Prefill: one chunk, the whole prompt, all four ranks. The first id of the
    // chain is the prefill's own argmax.
    let prefill = forward_on_ranks(&mut models, &PROMPT_A);
    let first = report_forward("prefill 16", &prefill);
    assert_eq!(
        EXPECTED[0], first,
        "prefill: the greedy chain's first id moved"
    );

    let mut produced = vec![first];
    for step in 0..(EXPECTED.len() - 1) {
        let decoded = forward_on_ranks(&mut models, &[produced[step]]);
        produced.push(report_forward(&format!("decode {}", step + 1), &decoded));
    }
    eprintln!("expert parallel ids {produced:?}");
    assert_eq!(
        EXPECTED.to_vec(),
        produced,
        "the expert-parallel chain is not the replica plan's chain"
    );

    // The chunk cost, measured where it is paid: one forward of this plan's own
    // maximum chunk (59 tokens) after a reset, so the number is not a decode
    // step counted as prefill. The ids repeat the trace, which changes the route
    // but not the shape; the wall is reported and not claimed against a run of
    // another length.
    let chunk: Vec<u32> = (0..limits.chunk_tokens)
        .map(|index| PROMPT_A[index as usize % PROMPT_A.len()])
        .collect();
    for model in models.iter_mut() {
        model.reset().expect("the rank returns to its start");
    }
    let full = forward_on_ranks(&mut models, &chunk);
    let wall_ms = full
        .iter()
        .map(|measured| measured.report.elapsed_ns as f64 / 1e6)
        .fold(0.0f64, f64::max);
    eprintln!(
        "prefill chunk {}: slowest rank {:.3} ms = {:.3} ms/token",
        limits.chunk_tokens,
        wall_ms,
        wall_ms / f64::from(limits.chunk_tokens)
    );
    for model in models.iter_mut() {
        model.reset().expect("the rank returns to its start");
    }
}
