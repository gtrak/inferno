//! The suffix-drafter measurement driver (W9-SUFFIX,
//! `.agents/tasks/w9-suffix-drafter-2026-12-17.md`): the drafted round loop
//! (`engine::drafter::run_drafted_round`) over the four-rank layer split, on
//! the structured tool-calling prompt and the two prose prompts A and B.
//!
//! **What it reports, per rank and per run.** tok/s over the decode burst, the
//! accepted-length distribution (ids per round), α̂ per draft index with its
//! Wilson 95 % interval, how many rounds each drafter (suffix / MTP / plain)
//! proposed, the suffix match lengths, the verify wall and the refill wall a
//! rejection pays, the emitted id stream, and the recorded greedy stream for
//! the offline evaluator (`host/tests/suffix_offline.rs`).
//!
//! **The arms** (`INFERNO_DRAFTER`): `plain` (no drafts — the control),
//! `suffix` (suffix drafts only), `mtp` (the MTP module's drafts only) and
//! `auto` (the engine's own rule: suffix when a match exists, else MTP, else a
//! plain step). The configuration is `INFERNO_SUFFIX_DRAFT`,
//! `INFERNO_SUFFIX_MIN_MATCH` and `INFERNO_MTP_K` (`engine::drafter::
//! DrafterConfig::from_env`). `INFERNO_MTP_K` is also the **core's** decode-form
//! row bound, so a multi-row verify needs it set to at least the suffix depth
//! even when the MTP module is never called: the module is then placed on rank
//! 3 (2,698,026,496 B, −811 pool slabs, measured neutral in W6-MTP2) but no
//! draft pass runs.
//!
//! **The identity gate.** Every rank's stream must be the same, and the drafted
//! arms' streams must equal the plain arm's id for id — write both with
//! `INFERNO_SUFFIX_IDS=<path>` and compare them. (The device-free form of the
//! same rule is `engine::drafter`'s property test.)
//!
//! Run it alone, with the box to itself:
//! `INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=... INFERNO_MTP_K=4 \
//!  INFERNO_SUFFIX_PROMPT=S INFERNO_DRAFTER=suffix INFERNO_SUFFIX_DRAFT=4 \
//!  INFERNO_SUFFIX_BURST=64 cargo test --release --test suffix_measure -- --nocapture`

#[path = "support/mod.rs"]
#[allow(dead_code)]
mod support;

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use inferno_host::engine::drafter::{
    DrafterConfig, DrafterKind, DrafterPortfolio, MAX_DRAFTS, MtpSeed, run_drafted_round,
};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, LoadedModel, Session};
use support::stream::RecordedStream;
use support::structured;

const CONTEXT_TOKENS: u32 = 4_096;

/// The published trace's ids: prompt A is 0..16, prompt B is 20..36
/// (`mtp_measure.rs`).
const TRACE_IDS: [u32; 36] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
    279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11,
    321, 30246, 303,
];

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

/// `INFERNO_SUFFIX_PROMPT`: `S` (structured tool-calling, the default), `A`,
/// `B`, or `16` (`mtp_measure`'s sixteen-id prompt).
fn prompt(directory: &Path, name: &str) -> Vec<u32> {
    match name.to_ascii_uppercase().as_str() {
        "S" => structured::tokens(directory).expect("the structured prompt tokenizes"),
        "A" | "16" => TRACE_IDS[..16].to_vec(),
        "B" => TRACE_IDS[20..36].to_vec(),
        other => panic!("INFERNO_SUFFIX_PROMPT must be S, A, B or 16, got {other:?}"),
    }
}

/// The portfolio configuration of the arm `INFERNO_DRAFTER` selects, from the
/// environment's depths. `plain` drafts nothing; `suffix` drops the portfolio's
/// MTP fallback (the core's `INFERNO_MTP_K` row bound stays, so a `k = 8` suffix
/// round is legal) and `mtp` drops the suffix depth; `auto` keeps both, which is
/// the engine's own rule.
fn portfolio_config(arm: &str) -> Result<DrafterConfig, String> {
    let environment = DrafterConfig::from_env().map_err(|error| error.to_string())?;
    match arm.to_ascii_lowercase().as_str() {
        "auto" => Ok(environment),
        "suffix" => Ok(DrafterConfig {
            mtp_draft_k: 0,
            ..environment
        }),
        "mtp" => Ok(DrafterConfig {
            suffix_drafts: 0,
            ..environment
        }),
        "plain" => Ok(DrafterConfig {
            suffix_drafts: 0,
            mtp_draft_k: 0,
            ..environment
        }),
        other => Err(format!(
            "INFERNO_DRAFTER must be auto, suffix, mtp or plain, got {other:?}"
        )),
    }
}

fn warm_tokens() -> usize {
    std::env::var("INFERNO_SUFFIX_WARM")
        .ok()
        .and_then(|text| text.trim().parse::<usize>().ok())
        .unwrap_or(32)
}

fn burst_tokens() -> usize {
    std::env::var("INFERNO_SUFFIX_BURST")
        .ok()
        .and_then(|text| text.trim().parse::<usize>().ok())
        .filter(|steps| *steps >= 8)
        .unwrap_or(64)
}

/// The box's one-, five- and fifteen-minute load averages, read at a wall's
/// boundaries: rule 11 quotes them beside every wall.
fn load_average() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|text| {
            text.split_whitespace()
                .take(3)
                .collect::<Vec<_>>()
                .join("/")
        })
        .unwrap_or_else(|_| "?".to_owned())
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

/// Wilson score interval on a binomial proportion.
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
    /// stream, compared across the arms.
    stream: Vec<u32>,
    /// Wall of the decode phase alone, in nanoseconds.
    decode_ns: u64,
    /// Rounds per drafter kind, in the measured window.
    kinds: [usize; 3],
    /// Verify forward walls (suffix and MTP rounds).
    verify_ns: Vec<u64>,
    /// Refill walls a rejected round paid.
    refill_ns: Vec<u64>,
    /// Plain single-row step walls.
    step_ns: Vec<u64>,
    /// Ids emitted per round, drafts and verified per round, and the suffix
    /// match length of a matched round.
    emitted_per_round: Vec<usize>,
    drafts_per_round: Vec<Vec<u32>>,
    verified_per_round: Vec<Vec<u32>>,
    matched_per_round: Vec<usize>,
    rounds: usize,
    /// The load averages when the measured window opened.
    load_at_start: String,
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
    fn run(
        mut self,
        prompt: &[u32],
        config: DrafterConfig,
        burst: usize,
        warm: usize,
    ) -> (Run, Option<String>) {
        let mut run = Run {
            rank: self.rank,
            ids: Vec::new(),
            stream: Vec::new(),
            decode_ns: 0,
            kinds: [0; 3],
            verify_ns: Vec::new(),
            refill_ns: Vec::new(),
            step_ns: Vec::new(),
            emitted_per_round: Vec::new(),
            drafts_per_round: Vec::new(),
            verified_per_round: Vec::new(),
            matched_per_round: Vec::new(),
            rounds: 0,
            load_at_start: String::new(),
        };
        let failure = self.arms(&mut run, prompt, config, burst, warm).err();
        (run, failure)
    }

    fn arms(
        &mut self,
        run: &mut Run,
        prompt: &[u32],
        config: DrafterConfig,
        burst: usize,
        warm: usize,
    ) -> Result<(), String> {
        let rank = self.rank;
        let tail = self.tail;
        let outboxes = &self.outboxes;
        let inbox = &self.inbox;
        // The prefill's argmax is the tail's to broadcast: every rank must
        // start its loop with the same `pending`.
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
        let mut portfolio = DrafterPortfolio::new(config);
        portfolio.push_all(prompt);
        // The MTP seed is only valid after a one-forward prefill (the last
        // forward's walk is all `state.hyper` holds): refuse the arm by name
        // rather than seeding a row that does not exist.
        let open = sequence.open_report();
        let mut seed = MtpSeed::after_prefill_chunks(prompt, open.chunks);
        let target_total = warm + burst;
        let mut emitted = 0usize;
        let mut started: Option<Instant> = None;
        while emitted < target_total {
            let round = run_drafted_round(
                &mut sequence,
                &mut portfolio,
                pending,
                &mut seed,
                MAX_DRAFTS,
            )
            .map_err(|error| format!("rank {rank}: a round failed: {error}"))?;
            if !round.all_finite {
                return Err(format!("rank {rank}: a round was not finite"));
            }
            let measured = emitted >= warm;
            emitted += round.emitted.len();
            pending = *round.emitted.last().expect("a round emits an id");
            run.stream.extend_from_slice(&round.emitted);
            if measured {
                if started.is_none() {
                    started = Some(Instant::now());
                    run.load_at_start = load_average();
                }
                let kind = match round.kind {
                    DrafterKind::Suffix => 0,
                    DrafterKind::Mtp => 1,
                    DrafterKind::Plain => 2,
                };
                run.kinds[kind] += 1;
                run.rounds += 1;
                run.emitted_per_round.push(round.emitted.len());
                run.drafts_per_round.push(round.drafts.clone());
                run.matched_per_round.push(round.matched);
                match (&round.verify, &round.mtp) {
                    (Some(verify), _) => {
                        run.verify_ns.push(verify.verify_ns);
                        if verify.refill_ns > 0 {
                            run.refill_ns.push(verify.refill_ns);
                        }
                        run.verified_per_round.push(verify.verified.clone());
                    }
                    (None, _) => {
                        run.step_ns.push(round.step_ns);
                        run.verified_per_round.push(round.emitted.clone());
                    }
                }
                run.ids.extend_from_slice(&round.emitted);
            }
        }
        run.decode_ns = started
            .map(|at| u64::try_from(at.elapsed().as_nanos()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        sequence.close();
        Ok(())
    }
}

#[test]
fn the_suffix_driver_measures_a_burst_with_and_without_the_drafter() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to run the suffix measurement");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let arm = std::env::var("INFERNO_DRAFTER").unwrap_or_else(|_| "auto".to_owned());
    let config = portfolio_config(&arm).expect("the arm's configuration");
    let burst = burst_tokens();
    let warm = warm_tokens();
    let name = std::env::var("INFERNO_SUFFIX_PROMPT").unwrap_or_else(|_| "S".to_owned());
    let prompt = prompt(&directory, &name);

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
                    scope.spawn(move || lent.run(&prompt, config, burst, warm))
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
        if let Some(path) = std::env::var("INFERNO_SUFFIX_IDS")
            .ok()
            .filter(|text| !text.trim().is_empty())
        {
            let text: String = first
                .stream
                .iter()
                .map(|id| format!("{id}\n"))
                .collect::<Vec<_>>()
                .join("");
            std::fs::write(&path, text).expect("writing the ids");
        }
        if let Some(path) = std::env::var("INFERNO_SUFFIX_STREAM")
            .ok()
            .filter(|text| !text.trim().is_empty())
        {
            let mut ids = prompt.clone();
            ids.extend_from_slice(&first.stream);
            RecordedStream {
                prompt_len: prompt.len(),
                ids,
            }
            .write(std::path::Path::new(&path));
        }
    }
    for (run, _) in &results {
        let decoded = (run.ids.len() - 1) as f64;
        let tps = decoded / (run.decode_ns as f64 / 1e9);
        let port = (decoded / run.decode_ns as f64 * 1e9).max(0.0);
        let ms_per_token = if tps > 0.0 { 1000.0 / tps } else { f64::NAN };
        eprintln!(
            "rank {} arm={arm} prompt={name} k={:?}: {} ids in {:.2} s = {:.2} tok/s ({:.2} \
             ms/token), {} rounds (suffix {} / mtp {} / plain {}); plain step {:.2} ms; verify \
             {:.2} ms; refills {}; load {} -> {}",
            run.rank,
            (config.suffix_drafts, config.mtp_draft_k),
            run.ids.len(),
            run.decode_ns as f64 / 1e9,
            tps,
            ms_per_token,
            run.rounds,
            run.kinds[0],
            run.kinds[1],
            run.kinds[2],
            median_ns(&run.step_ns) / 1e6,
            median_ns(&run.verify_ns) / 1e6,
            run.refill_ns.len(),
            run.load_at_start,
            load_average(),
        );
        eprintln!(
            "rank {}: {:.0} ids/s, round wall median {:.2} ms, refill median {:.2} ms over {} \
             rejected round(s)",
            run.rank,
            port,
            (run.decode_ns as f64 / run.rounds.max(1) as f64) / 1e6,
            median_ns(&run.refill_ns) / 1e6,
            run.refill_ns.len(),
        );
        if run.rounds == 0 {
            continue;
        }
        let max_drafts = config.suffix_drafts.max(config.mtp_draft_k).max(1);
        let mut counts = vec![0usize; max_drafts + 2];
        for emitted in &run.emitted_per_round {
            counts[*emitted.min(&(max_drafts + 1))] += 1;
        }
        eprintln!(
            "rank {}: mean {:.2} ids a round; emitted per round {:?}",
            run.rank,
            (run.ids.len() - 1) as f64 / run.rounds as f64,
            counts,
        );
        // α̂ per draft index over the proposed drafts, and the suffix match
        // lengths.
        let mut hits = vec![0usize; max_drafts];
        let mut opportunities = vec![0usize; max_drafts];
        for (drafts, verified) in run
            .drafts_per_round
            .iter()
            .zip(run.verified_per_round.iter())
        {
            for (index, draft) in drafts.iter().enumerate() {
                if index >= max_drafts {
                    continue;
                }
                opportunities[index] += 1;
                if verified.get(index) == Some(draft) {
                    hits[index] += 1;
                }
            }
        }
        for index in 0..max_drafts {
            if opportunities[index] == 0 {
                continue;
            }
            let (lo, hi) = wilson(hits[index], opportunities[index]);
            eprintln!(
                "rank {}: α̂[draft {index}] = {}/{} = {:.4} (Wilson 95 % [{lo:.4}, {hi:.4}])",
                run.rank,
                hits[index],
                opportunities[index],
                hits[index] as f64 / opportunities[index] as f64,
            );
        }
        let mut matched: Vec<usize> = run
            .matched_per_round
            .iter()
            .copied()
            .filter(|value| *value > 0)
            .collect();
        if !matched.is_empty() {
            matched.sort_unstable();
            let total = run.matched_per_round.len();
            eprintln!(
                "rank {}: suffix match length min {} / median {} / max {} over {} matched round(s) \
                 of {total}",
                run.rank,
                matched[0],
                matched[matched.len() / 2],
                matched[matched.len() - 1],
                matched.len(),
            );
        }
        for (round, (drafts, verified)) in run
            .drafts_per_round
            .iter()
            .zip(run.verified_per_round.iter())
            .take(2)
            .enumerate()
        {
            eprintln!(
                "rank {}: round {round} drafts {drafts:?} verified {verified:?}",
                run.rank
            );
        }
    }
    assert!(failures.is_empty(), "a rank reported: {failures:?}");
}
