//! The MTP measurement driver: speculative decoding with the draft module,
//! MTP off (`INFERNO_MTP_K=0`) against `k = 1/2/3` or the adaptive depth
//! (`INFERNO_MTP_ADAPTIVE=1`: each round's `k` picked from the request's
//! rolling acceptance, `engine::speculate::AdaptiveDepth`, with `INFERNO_MTP_K`
//! as the deepest round), on the two A/B prompts and the sixteen-id prompt.
//!
//! **What it reports, per rank and per run.** tok/s over the decode burst, the
//! accepted-length distribution (`1..=k + 1` ids a round), α̂ per draft index
//! with its Wilson 95 % lower bound, the cost of one draft step split into the
//! module pass and the band rendezvous (`C_draft`), the `k + 1`-row verify
//! wall (the warm Δ_row inside the burst), the draft prefill's cost, and the
//! emitted id stream.
//!
//! **The identity gate.** Greedy decoding with MTP on emits the unassisted
//! stream id for id (`engine::speculate`'s rule, `thread.rs`'s acceptance
//! gate); the driver writes the emitted ids to `INFERNO_MTP_IDS` when set so
//! the two arms can be compared with `cmp`.
//!
//! Run it alone, with the box to itself:
//! `INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MODEL_DIR=... \
//!  INFERNO_MTP_PROMPT=A INFERNO_MTP_BURST=64 \
//!  cargo test --release --test mtp_measure -- --nocapture`

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use inferno_host::engine::mtp::{MtpRound, draft_prefill, run_mtp_round};
use inferno_host::engine::speculate::{AdaptiveDepth, RoundCost};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, LoadedModel, Session};

const CONTEXT_TOKENS: u32 = 4_096;

/// The published trace's ids 0..36: prompt A is 0..16, prompt B is 20..36
/// (`real_decode.rs`), and the sixteen-id prompt is 0..16.
const TRACE_IDS: [u32; 36] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
    279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11,
    321, 30246, 303,
];

fn prompt(name: &str) -> Vec<u32> {
    match name.to_ascii_uppercase().as_str() {
        "A" | "16" => TRACE_IDS[..16].to_vec(),
        "B" => TRACE_IDS[20..36].to_vec(),
        other => panic!("INFERNO_MTP_PROMPT must be A, B or 16, got {other:?}"),
    }
}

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

/// `INFERNO_MTP_K`: 0 is the unassisted control, 1..=8 the draft depth.
fn draft_depth() -> u32 {
    std::env::var("INFERNO_MTP_K")
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok())
        .filter(|k| *k <= 8)
        .unwrap_or(0)
}

/// `INFERNO_MTP_ADAPTIVE=1`: pick each round's `k` from the request's rolling
/// acceptance (`engine::speculate::AdaptiveDepth`) instead of holding
/// `INFERNO_MTP_K` fixed; `INFERNO_MTP_K` is then the deepest round the model
/// was opened for (`mtp_rows_max - 1`).
fn adaptive_enabled() -> bool {
    std::env::var("INFERNO_MTP_ADAPTIVE").is_ok_and(|value| value == "1")
}

/// `INFERNO_MTP_WARM`: ids walked before the measured burst (default 32).
fn warm_tokens() -> usize {
    std::env::var("INFERNO_MTP_WARM")
        .ok()
        .and_then(|text| text.trim().parse::<usize>().ok())
        .unwrap_or(32)
}

fn burst_tokens() -> usize {
    std::env::var("INFERNO_MTP_BURST")
        .ok()
        .and_then(|text| text.trim().parse::<usize>().ok())
        .filter(|steps| *steps >= 8)
        .unwrap_or(64)
}

fn median_ns(samples: &[u64]) -> f64 {
    if samples.is_empty() {
        return f64::NAN;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid] as f64
    } else {
        (sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0
    }
}

/// Wilson score interval on a binomial proportion: `(hits, count)` -> `(lower, upper)`.
fn wilson(hits: usize, count: usize) -> (f64, f64) {
    if count == 0 {
        return (0.0, 1.0);
    }
    let z = 1.959_963_985_f64;
    let n = count as f64;
    let phat = hits as f64 / n;
    let denominator = 1.0 + z * z / n;
    let centre = (phat + z * z / (2.0 * n)) / denominator;
    let half = z * ((phat * (1.0 - phat) / n + z * z / (4.0 * n * n)).sqrt()) / denominator;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// What one rank measured.
struct Run {
    rank: u32,
    /// The ids the measured burst emitted, in order.
    ids: Vec<u32>,
    /// Every id the sequence emitted, warm-up included: the identity gate's
    /// stream, compared across the k arms.
    stream: Vec<u32>,
    /// Wall of the decode phase alone (after any prefill), in nanoseconds.
    decode_ns: u64,
    /// The draft prefill: wall and draft steps.
    draft_prefill_ns: u64,
    draft_prefill_steps: u32,
    /// Draft hits over the teacher-forced prompt positions (`ids[i] == prompt[i+1]`).
    draft_prefill_hits: u32,
    /// Draft step walls: module and band.
    draft_ns: Vec<u64>,
    band_ns: Vec<u64>,
    /// Verify forward walls (`k + 1` rows), and refill walls on a rejection.
    verify_ns: Vec<u64>,
    refill_ns: Vec<u64>,
    /// Rounds: how many ids each emitted, and the drafts the module proposed.
    emitted_per_round: Vec<usize>,
    /// The draft depth each round actually ran at: `k` for a fixed arm, the
    /// tracker's pick for an adaptive one.
    k_per_round: Vec<u32>,
    drafts_per_round: Vec<Vec<u32>>,
    verified_per_round: Vec<Vec<u32>>,
}

struct RankThread<'a> {
    model: &'a mut LoadedModel,
    rank: u32,
    tail: bool,
    outboxes: Vec<Sender<u32>>,
    inbox: Receiver<u32>,
}

// SAFETY: one model per thread, consumed by value; the core re-establishes
// each model's context on every call (`mtp_verify.rs`'s wrapper).
unsafe impl Send for RankThread<'_> {}

const ID_WAIT: Duration = Duration::from_secs(120);

fn recv_id(inbox: &Receiver<u32>, rank: u32) -> Result<u32, String> {
    inbox
        .recv_timeout(ID_WAIT)
        .map_err(|_| format!("rank {rank}: the tail broadcast no id"))
}

impl RankThread<'_> {
    fn run(mut self, prompt: &[u32], k: u32, burst: usize, warm: usize) -> (Run, Option<String>) {
        let mut run = Run {
            rank: self.rank,
            ids: Vec::new(),
            stream: Vec::new(),
            decode_ns: 0,
            draft_prefill_ns: 0,
            draft_prefill_steps: 0,
            draft_prefill_hits: 0,
            draft_ns: Vec::new(),
            band_ns: Vec::new(),
            verify_ns: Vec::new(),
            refill_ns: Vec::new(),
            emitted_per_round: Vec::new(),
            k_per_round: Vec::new(),
            drafts_per_round: Vec::new(),
            verified_per_round: Vec::new(),
        };
        let failure = self
            .arms(&mut run, prompt, k, burst, warm, adaptive_enabled())
            .err();
        (run, failure)
    }

    fn arms(
        &mut self,
        run: &mut Run,
        prompt: &[u32],
        k: u32,
        burst: usize,
        warm: usize,
        adaptive: bool,
    ) -> Result<(), String> {
        let rank = self.rank;
        let tail = self.tail;
        let outboxes = &self.outboxes;
        let inbox = &self.inbox;
        let share = |id: u32| -> Result<u32, String> {
            if tail {
                for outbox in outboxes {
                    let _ = outbox.send(id);
                }
                Ok(id)
            } else {
                recv_id(inbox, rank)
            }
        };
        let mut sequence = self
            .model
            .sequence(prompt)
            .map_err(|error| format!("rank {rank}: the prefill failed: {error}"))?;
        let mut pending = share(sequence.open_report().next_token)?;
        run.stream.push(pending);
        if k > 0 {
            let started = Instant::now();
            let draft_ids = draft_prefill(&mut sequence, prompt)
                .map_err(|error| format!("rank {rank}: the draft prefill failed: {error}"))?;
            run.draft_prefill_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            run.draft_prefill_steps = u32::try_from(prompt.len()).expect("a prompt length");
            run.draft_prefill_hits = draft_ids
                .iter()
                .zip(prompt.iter().skip(1))
                .filter(|(draft, next)| *draft == *next)
                .count() as u32;
        }
        // The warm-up walks the same loop and throws its ids and walls away: a
        // short burst is dominated by the expert pool's cold fetches, and a
        // 1-row step costs ~2x a warm one until the pool holds the route.
        let mut emitted: usize = 0;
        let mut started: Option<Instant> = None;
        let target_total = warm + burst;
        if k == 0 {
            while emitted < target_total {
                let report = sequence
                    .step(pending)
                    .map_err(|error| format!("rank {rank}: a step failed: {error}"))?;
                if report.all_finite != 1 {
                    return Err(format!("rank {rank}: a step was not finite"));
                }
                pending = share(report.next_token)?;
                run.stream.push(pending);
                emitted += 1;
                if emitted > warm {
                    if started.is_none() {
                        started = Some(Instant::now());
                    }
                    run.verify_ns.push(report.elapsed_ns);
                    run.ids.push(pending);
                }
            }
        } else {
            let prompt_len = u32::try_from(prompt.len()).expect("a prompt length");
            let mut last_row = prompt_len - 1;
            let mut last_token = prompt[prompt.len() - 1];
            let mut last_position = prompt_len - 1;
            // The adaptive arm starts from the prior (alpha 0.5 at every draft
            // index) and picks a depth a round from the request's own
            // acceptance; the fixed arm holds `INFERNO_MTP_K`.
            let mut tracker = AdaptiveDepth::new(k);
            while emitted < target_total {
                let depth = if adaptive {
                    // The production rule (`drafter.rs`): the served round cost,
                    // not the bracketed-window fit the rule shipped with.
                    tracker.depth(&RoundCost::SERVED)
                } else {
                    k
                };
                let round: MtpRound = run_mtp_round(
                    &mut sequence,
                    pending,
                    last_row,
                    last_token,
                    last_position,
                    depth as usize,
                )
                .map_err(|error| format!("rank {rank}: a round failed: {error}"))?;
                if adaptive {
                    tracker.observe(round.drafts.len(), round.verify.drafted);
                }
                let position = sequence.position();
                last_position = position - 1;
                last_row = round.last_row;
                last_token = round.last_token;
                pending = *round.emitted.last().expect("a round emits an id");
                run.stream.extend_from_slice(&round.emitted);
                let measured = emitted >= warm;
                emitted += round.emitted.len();
                if measured {
                    if started.is_none() {
                        started = Some(Instant::now());
                    }
                    run.draft_ns.extend_from_slice(&round.draft_ns);
                    run.band_ns.extend_from_slice(&round.band_ns);
                    run.verify_ns.push(round.verify.verify_ns);
                    if round.verify.refill_ns > 0 {
                        run.refill_ns.push(round.verify.refill_ns);
                    }
                    run.emitted_per_round.push(round.emitted.len());
                    run.k_per_round.push(depth);
                    run.drafts_per_round.push(round.drafts.clone());
                    run.verified_per_round.push(round.verify.verified.clone());
                    run.ids.extend_from_slice(&round.emitted);
                }
            }
        }
        run.decode_ns = started
            .map(|at| u64::try_from(at.elapsed().as_nanos()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        if !tail {
            // The peers were told every id; what they hold must be the last one
            // the tail's stream emitted. (`pending, pending` was vacuous: the
            // assert could not fail.)
            assert_eq!(
                Some(&pending),
                run.stream.last(),
                "the peers track the tail's stream"
            );
        }
        sequence.close();
        Ok(())
    }
}

#[test]
fn the_mtp_driver_measures_a_burst_with_and_without_the_draft() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to run the MTP measurement");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let k = draft_depth();
    let burst = burst_tokens();
    let warm = warm_tokens();
    let name = std::env::var("INFERNO_MTP_PROMPT").unwrap_or_else(|_| "16".to_owned());
    let prompt = prompt(&name);

    let mut plan = Session::open(&directory, CONTEXT_TOKENS)
        .map_err(|error| format!("cannot open the checkpoint plan: {error}"))
        .expect("the plan");
    let rank_count = plan.rank_count();
    assert_eq!(
        4, rank_count,
        "the measurement runs the four-rank layer split"
    );
    let mut devices: Vec<DeviceSession> = (0..rank_count)
        .map(DeviceSession::open)
        .collect::<Result<_, _>>()
        .expect("a device session");
    let mut options = LoadOptions::replica(CONTEXT_TOKENS);
    options.dense_mode = DenseMode::LayerSplit;
    let load = load_with(&mut plan, &directory, &options, &mut devices)
        .map_err(|error| format!("the checkpoint load failed: {error}"))
        .expect("the load");
    let mut models: Vec<LoadedModel> = Vec::with_capacity(rank_count as usize);
    for rank in 0..rank_count as usize {
        let copies = load.ranks[rank].copies.clone();
        models.push(
            LoadedModel::open(&plan, &mut devices[rank], rank as u32, &copies)
                .map_err(|error| format!("rank {rank} did not bind: {error}"))
                .expect("a rank"),
        );
    }
    LoadedModel::connect_cluster(&mut models)
        .map_err(|error| format!("the four ranks did not join: {error}"))
        .expect("the join");

    let results: Vec<(Run, Option<String>)> = {
        let tail = models.len() - 1;
        let mut pipes: Vec<(Sender<u32>, Option<Receiver<u32>>)> = (0..models.len())
            .map(|_| {
                let (sender, receiver) = channel::<u32>();
                (sender, Some(receiver))
            })
            .collect();
        std::thread::scope(|scope| {
            let handles: Vec<_> = models
                .iter_mut()
                .enumerate()
                .map(|(rank, model)| {
                    let outboxes: Vec<Sender<u32>> = pipes
                        .iter()
                        .enumerate()
                        .filter(|(peer, _)| *peer != rank)
                        .map(|(_, (sender, _))| sender.clone())
                        .collect();
                    let inbox = pipes[rank].1.take().expect("one receiver per rank");
                    let lent = RankThread {
                        model,
                        rank: rank as u32,
                        tail: rank == tail,
                        outboxes,
                        inbox,
                    };
                    let prompt = prompt.clone();
                    scope.spawn(move || lent.run(&prompt, k, burst, warm))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread panicked"))
                .collect()
        })
    };

    let mut failures: Vec<String> = Vec::new();
    for (run, failure) in &results {
        if let Some(failure) = failure {
            failures.push(format!("rank {}: {failure}", run.rank));
        }
    }
    if let Some((first, _)) = results.first() {
        for (run, _) in &results[1..] {
            if run.stream != first.stream {
                failures.push(format!(
                    "rank {} emitted a different stream than rank 0",
                    run.rank
                ));
            }
        }
    }
    if let Some(ids_path) = std::env::var("INFERNO_MTP_IDS")
        .ok()
        .filter(|p| !p.is_empty())
        && let Some((run, _)) = results.first()
    {
        let text: String = run
            .stream
            .iter()
            .map(|id| format!("{id}\n"))
            .collect::<Vec<_>>()
            .join("");
        std::fs::write(&ids_path, text).expect("writing the ids");
    }
    for (run, _) in &results {
        let decoded = (run.ids.len() - 1) as f64;
        let tps = decoded / (run.decode_ns as f64 / 1e9);
        let mean_draft = median_ns(&run.draft_ns) / 1e6;
        let mean_band = median_ns(&run.band_ns) / 1e6;
        let arm = if adaptive_enabled() {
            format!("adaptive(max {k})")
        } else {
            format!("k={k}")
        };
        let mean_rows = if run.k_per_round.is_empty() {
            f64::from(k) + 1.0
        } else {
            run.k_per_round
                .iter()
                .map(|depth| f64::from(*depth))
                .sum::<f64>()
                / run.k_per_round.len() as f64
                + 1.0
        };
        eprintln!(
            "rank {} {arm} prompt={name}: {} ids in {:.2} s = {:.2} tok/s; draft step module \
             {:.2} + band {:.2} ms; verify {:.1} rows mean, {:.2} ms; refills {}",
            run.rank,
            run.ids.len(),
            run.decode_ns as f64 / 1e9,
            tps,
            mean_draft,
            mean_band,
            mean_rows,
            median_ns(&run.verify_ns) / 1e6,
            run.refill_ns.len(),
        );
        if k > 0 {
            let mut counts = vec![0usize; k as usize + 2];
            for emitted in &run.emitted_per_round {
                counts[*emitted.min(&(k as usize + 1))] += 1;
            }
            let rounds = run.emitted_per_round.len();
            let draft_total_ns: u64 = run.draft_ns.iter().chain(run.band_ns.iter()).sum();
            let verify_total_ns: u64 = run.verify_ns.iter().sum();
            eprintln!(
                "rank {}: {rounds} rounds, mean {:.2} ids a round; accepted ids per round {counts:?}; \
                 refill median {:.2} ms over {} rejected round(s); round wall median {:.2} ms; \
                 draft/rd {:.2} ms ({} passes/rd), verify/rd {:.2} ms",
                run.rank,
                (run.ids.len() - 1) as f64 / rounds as f64,
                median_ns(&run.refill_ns) / 1e6,
                run.refill_ns.len(),
                (run.decode_ns as f64 / rounds as f64) / 1e6,
                draft_total_ns as f64 / rounds as f64 / 1e6,
                run.draft_ns.len() as f64 / rounds as f64,
                verify_total_ns as f64 / rounds as f64 / 1e6,
            );
            if !run.k_per_round.is_empty() {
                let mut by_depth = vec![0usize; k as usize + 1];
                for depth in &run.k_per_round {
                    by_depth[(*depth as usize).min(k as usize)] += 1;
                }
                eprintln!(
                    "rank {}: draft depth per round {by_depth:?} over {} round(s) (depth 1..={k}); \
                     first {}: {:?}",
                    run.rank,
                    run.k_per_round.len(),
                    run.k_per_round.len().min(12),
                    &run.k_per_round[..run.k_per_round.len().min(12)],
                );
            }
            // **Conditional per-index acceptance**: draft `i` is compared only
            // when every earlier draft stood, so a round that stopped at index 0
            // is no evidence about indices 1 and 2. Counting the unreachable
            // indices as opportunities — and a coincidental match on an
            // unreachable row as a hit — reads a chain acceptance of 0.47 as
            // 0.53 and makes the depth rule's own estimate unreadable beside it.
            let mut hits = vec![0usize; k as usize];
            let mut opps = vec![0usize; k as usize];
            for (round, drafts) in run.drafts_per_round.iter().enumerate() {
                // The round compared `drafted` drafts that stood and, when it
                // stopped short, the one that did not.
                let drafted = run.emitted_per_round[round] - 1;
                for (index, draft) in drafts.iter().enumerate() {
                    if index > drafted {
                        break;
                    }
                    opps[index] += 1;
                    let agreed = run.verified_per_round[round].get(index) == Some(draft);
                    if index < drafted {
                        assert!(agreed, "a draft the round kept must have matched its row");
                        hits[index] += 1;
                    } else {
                        assert!(
                            !agreed || index + 1 < run.emitted_per_round[round],
                            "a draft the round stopped at must not have matched its row"
                        );
                    }
                }
            }
            for (round, (drafts, verified)) in run
                .drafts_per_round
                .iter()
                .zip(run.verified_per_round.iter())
                .take(3)
                .enumerate()
            {
                eprintln!(
                    "rank {}: round {round} drafts {drafts:?} verified {verified:?}",
                    run.rank
                );
            }
            for index in 0..k as usize {
                let (lo, hi) = wilson(hits[index], opps[index]);
                eprintln!(
                    "rank {}: α̂[draft {index}] = {}/{} = {:.4} (Wilson 95 % [{lo:.4}, {hi:.4}])",
                    run.rank,
                    hits[index],
                    opps[index],
                    if opps[index] > 0 {
                        hits[index] as f64 / opps[index] as f64
                    } else {
                        f64::NAN
                    },
                );
            }
            eprintln!(
                "rank {}: draft prefill {} steps in {:.2} s, teacher-forced hits {}/{}",
                run.rank,
                run.draft_prefill_steps,
                run.draft_prefill_ns as f64 / 1e9,
                run.draft_prefill_hits,
                run.draft_prefill_steps.saturating_sub(1),
            );
        }
    }
    assert!(failures.is_empty(), "a rank reported: {failures:?}");
}
