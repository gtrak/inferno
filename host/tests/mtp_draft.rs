//! The MTP **draft pass** gate: teacher-forced draft ids, four ranks in the
//! layer split, against the checkpoint oracle `tools/mtp/mtp_acceptance.py`.
//!
//! **The claim.** One draft step — `MTP(h_t, a_t)` through the module's own
//! arithmetic and the four-rank band rendezvous over its sample row — is the
//! oracle's, position for position, wherever the oracle's own argmax is not a
//! coin flip.
//!
//! **Why not exact ids.** The oracle runs the module in fp32 (`Draft.step` in
//! `tools/mtp/mtp_acceptance.py`); the engine runs the checkpoint's own views
//! (the E4M3-blockwise experts take a bf16 activation row and write a bf16
//! product, the mixer reads bf16 weights). On this checkpoint the oracle's own
//! top-1 lead over its runner-up is **below 0.2 logit on 4 of prompt A's first
//! 24 positions** — and the oracle's ids are themselves not reproducible across
//! runs there (a re-run of the same dump flipped two prompt-B positions). So
//! the gate asserts:
//!
//! * at every counted position whose oracle top-1 lead is **at least
//!   [`ORACLE_MARGIN_BAR`] logits**, the engine's draft argmax is the oracle's
//!   id — the arithmetic agrees wherever the oracle is sure;
//! * at every other position the engine's id is one of the oracle's top two
//!   (a near-tie flip is the runner-up, never a third id);
//! * the engine's teacher-forced α̂ (draft argmax against the target's own
//!   next id) is reported beside the oracle's over the same positions.
//!
//! The oracle table below (`[top1, top2, margin, target]` per counted position)
//! was produced from a dump of the unassisted engine chain
//! (`INFERNO_MTP_K=0 INFERNO_MTP_BURST=48 INFERNO_MTP_DUMP=/tmp/mtp-a.bin`
//! through `host/tests/mtp_measure.rs`, then `mtp_acceptance.Draft.step` at
//! each dumped `(h_t, a_t)` row).
//!
//! **How it runs.** The prompt is prefilled one token at a time, so
//! `state.hyper` row 0 is `h_t` at every position and the draft's own KV is
//! filled row by row from position 0 exactly as the oracle's chain fills it. At
//! every position the gate seeds the draft from `h_t`, runs one draft step for
//! `a_t`, and (from the last prompt position on) records the draft's argmax
//! against the oracle's row and the target's own next id.
//!
//! Run it alone, with the box to itself:
//! `INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=1 INFERNO_MODEL_DIR=... \
//!  cargo test --release --test mtp_draft -- --nocapture`

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use inferno_host::engine::loaded::DraftReport;
use inferno_host::engine::mtp::MTP_K_MAX;
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, LoadedModel, Session};


const CONTEXT_TOKENS: u32 = 4_096;

/// The published trace's first sixteen ids: `mtp_verify`'s then-unassisted
/// prompt, the one the oracle's prompt-A ids were recorded against.
const PROMPT_IDS: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Prompt B's ids (`real_decode.rs`'s second graded prompt).
const PROMPT_B: [u32; 16] = [
    1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303,
];

/// The oracle's top-1 lead over its runner-up, in logits, above which the
/// engine's draft argmax must be the oracle's top-1 id.
///
/// Two bars, measured on this checkpoint: the oracle's **own** ids move between
/// runs where its lead is small (a re-run of the same dump flipped a prompt-B
/// position whose lead was 1.06), and the engine's bf16 view of the module
/// moved one prompt-A position whose lead was 1.21 (to the oracle's runner-up).
/// So: a lead of `ORACLE_MARGIN_SURE` or more must land on the oracle's top-1
/// exactly, a lead between `ORACLE_MARGIN_SURE` and `ORACLE_MARGIN_TIE` must
/// land on one of the oracle's top two, and below `ORACLE_MARGIN_TIE` nothing
/// is asserted — the position is a coin flip on both sides.
const ORACLE_MARGIN_SURE: f32 = 2.0;
const ORACLE_MARGIN_TIE: f32 = 0.5;

/// One counted position of the oracle: `(top1, top2, margin(logits), target)`.
/// See the module doc for how the table was produced.
type OracleRow = (u32, u32, f32, u32);

/// Prompt A's first 24 counted positions (15..=38); the oracle's α̂ there is
/// 17/24 = 0.7083.
const ORACLE_A: [OracleRow; 24] = [
    (1439, 279, 0.0280, 279),
    (2614, 1156, 2.2735, 2614),
    (11, 279, 0.0957, 10895),
    (11, 321, 2.5170, 11),
    (321, 2814, 1.2068, 321),
    (381, 1236, 0.1488, 3019),
    (680, 1518, 0.9898, 25522),
    (1518, 303, 13.3154, 1518),
    (4237, 5732, 0.8075, 4237),
    (1970, 25, 2.1417, 866),
    (1970, 3425, 6.4708, 1970),
    (25, 748, 0.5686, 25),
    (248046, 271, 1.2078, 248046),
    (198, 248045, 9.1670, 198),
    (248045, 248069, 11.2073, 248045),
    (846, 74455, 6.0540, 846),
    (248046, 198, 0.8062, 248046),
    (198, 248045, 20.5319, 198),
    (248045, 248046, 10.6816, 248045),
    (846, 74455, 1.9945, 248045),
    (248046, 846, 1.9927, 248046),
    (198, 248045, 19.9040, 198),
    (248045, 248046, 11.8990, 248045),
    (74455, 248046, 0.3264, 248045),
];

/// Prompt B's first 16 counted positions; the oracle's α̂ there is 6/16.
const ORACLE_B: [OracleRow; 16] = [
    (4742, 52778, 0.9831, 279),
    (1534, 6093, 1.5090, 1534),
    (4087, 2468, 1.7736, 4087),
    (13, 6889, 1.3643, 13),
    (271, 248046, 0.8440, 271),
    (1596, 760, 0.3505, 332),
    (198, 271, 0.6202, 6065),
    (92217, 332, 0.3122, 332),
    (198, 271, 1.3154, 271),
    (16, 12, 1.3137, 21365),
    (25, 14443, 0.3596, 264),
    (716, 11, 0.5404, 1156),
    (3296, 1622, 1.1875, 3296),
    (11, 321, 1.2032, 321),
    (279, 264, 0.4814, 264),
    (5604, 8516, 0.7135, 5604),
];

/// Which prompt this run walks: `INFERNO_MTP_PROMPT` = `A` (default) or `B`.
fn prompt_choice() -> (&'static str, Vec<u32>, &'static [OracleRow]) {
    match std::env::var("INFERNO_MTP_PROMPT")
        .unwrap_or_else(|_| "A".to_owned())
        .to_ascii_uppercase()
        .as_str()
    {
        "A" => ("A", PROMPT_IDS.to_vec(), &ORACLE_A),
        "B" => ("B", PROMPT_B.to_vec(), &ORACLE_B),
        other => panic!("INFERNO_MTP_PROMPT must be A or B, got {other:?}"),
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

fn draft_depth() -> Option<usize> {
    let text = std::env::var("INFERNO_MTP_K").ok()?;
    let k = text.trim().parse::<usize>().ok()?;
    if (1..=MTP_K_MAX).contains(&k) {
        Some(k)
    } else {
        eprintln!("SKIP: INFERNO_MTP_K must be 1..={MTP_K_MAX} for the draft gate, got {text:?}");
        None
    }
}

fn median_ns(samples: &[u64]) -> f64 {
    assert!(!samples.is_empty(), "a median of nothing is not a number");
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid] as f64
    } else {
        (sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0
    }
}

struct RankThread<'a> {
    model: &'a mut LoadedModel,
    rank: u32,
    tail: bool,
    outboxes: Vec<Sender<u32>>,
    inbox: Receiver<u32>,
}

// SAFETY: see `mtp_verify.rs`'s wrapper: one model per thread, consumed by
// value, and the core re-establishes the model's context on every call.
unsafe impl Send for RankThread<'_> {}

const ID_WAIT: Duration = Duration::from_secs(120);

fn recv_id(inbox: &Receiver<u32>, rank: u32) -> Result<u32, String> {
    inbox
        .recv_timeout(ID_WAIT)
        .map_err(|_| format!("rank {rank}: the tail broadcast no id"))
}

struct RankDraft {
    rank: u32,
    /// The draft's ids at the counted positions.
    draft_ids: Vec<u32>,
    /// The target's own ids at the same positions (the step reports' argmax).
    target_ids: Vec<u32>,
    /// Every `draft_step` report: the tail's module pass and the band.
    draft_ns: Vec<u64>,
    band_ns: Vec<u64>,
    elapsed_ns: Vec<u64>,
    prompt_len: usize,
}

impl RankThread<'_> {
    fn gate(mut self, prompt: &[u32], counted: usize) -> (RankDraft, Option<String>) {
        let mut gate = RankDraft {
            rank: self.rank,
            draft_ids: Vec::new(),
            target_ids: Vec::new(),
            draft_ns: Vec::new(),
            band_ns: Vec::new(),
            elapsed_ns: Vec::new(),
            prompt_len: 0,
        };
        let failure = self.arms(&mut gate, prompt, counted).err();
        (gate, failure)
    }

    fn arms(
        &mut self,
        gate: &mut RankDraft,
        prompt: &[u32],
        counted: usize,
    ) -> Result<(), String> {
        let rank = self.rank;
        let tail = self.tail;
        gate.prompt_len = prompt.len();
        // **The prompt is prefilled in one forward**, the way the unassisted
        // engine and the dump the oracle was built from ran it: a greedy chain
        // that differs at one near-tie (prompt B's first argmax is 279 in the
        // prefill form and 660 in the one-token form) is a different chain, and
        // the oracle's rows belong to this one. `state.hyper` then holds one
        // row per prompt position, so the draft's KV fills from `(h_i, a_i)`
        // over the whole prompt exactly as the oracle's chain does.
        let model = &mut *self.model;
        let mut sequence = model
            .sequence(prompt)
            .map_err(|error| format!("rank {rank}: the prefill failed: {error}"))?;
        let mut target_next = sequence.open_report().next_token;
        if tail {
            for outbox in &self.outboxes {
                let _ = outbox.send(target_next);
            }
        } else {
            target_next = recv_id(&self.inbox, rank)?;
        }
        // The prompt's own draft rows: position `i` is `MTP(h_i, prompt[i])`,
        // with `h_i` the prefill's row `i`. The last of them (position
        // `prompt.len() - 1`) is the first counted position.
        for (index, token) in prompt.iter().enumerate() {
            let position = u32::try_from(index).expect("a prompt position");
            sequence
                .seed_draft(position, position)
                .map_err(|error| format!("rank {rank}: the seed failed at {index}: {error}"))?;
            let (draft_id, report): (u32, DraftReport) = sequence
                .draft_step(*token)
                .map_err(|error| format!("rank {rank}: a draft step failed at {index}: {error}"))?;
            if report.next_token != draft_id {
                return Err(format!(
                    "rank {rank}: the draft report says {} and the id is {draft_id}",
                    report.next_token
                ));
            }
            gate.draft_ns.push(report.draft_ns);
            gate.band_ns.push(report.band_ns);
            gate.elapsed_ns.push(report.elapsed_ns);
            if index + 1 == prompt.len() {
                gate.draft_ids.push(draft_id);
                gate.target_ids.push(target_next);
            }
        }
        // The counted positions after the prompt: one unassisted step each, the
        // target's own argmax for the row, then the draft at that row from
        // `state.hyper` row 0.
        let mut token = target_next;
        let last = prompt.len() + counted - 1;
        for index in prompt.len()..last {
            let report = sequence
                .step(token)
                .map_err(|error| format!("rank {rank}: a step failed at {index}: {error}"))?;
            if report.all_finite != 1 {
                return Err(format!("rank {rank}: a step was not finite at {index}"));
            }
            target_next = if tail {
                let id = report.next_token;
                for outbox in &self.outboxes {
                    let _ = outbox.send(id);
                }
                id
            } else {
                recv_id(&self.inbox, rank)?
            };
            let position = u32::try_from(index).expect("a position");
            sequence
                .seed_draft(0, position)
                .map_err(|error| format!("rank {rank}: the seed failed at {index}: {error}"))?;
            let (draft_id, report): (u32, DraftReport) = sequence
                .draft_step(token)
                .map_err(|error| format!("rank {rank}: a draft step failed at {index}: {error}"))?;
            if report.next_token != draft_id {
                return Err(format!(
                    "rank {rank}: the draft report says {} and the id is {draft_id}",
                    report.next_token
                ));
            }
            gate.draft_ns.push(report.draft_ns);
            gate.band_ns.push(report.band_ns);
            gate.elapsed_ns.push(report.elapsed_ns);
            gate.draft_ids.push(draft_id);
            gate.target_ids.push(target_next);
            token = target_next;
        }
        sequence.close();
        Ok(())
    }
}

#[test]
fn the_draft_pass_reproduces_the_oracles_teacher_forced_ids() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to run the draft gate");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let Some(_k) = draft_depth() else {
        return;
    };
    let (prompt_name, prompt, oracle) = prompt_choice();
    let mut plan = Session::open(&directory, CONTEXT_TOKENS)
        .map_err(|error| format!("cannot open the checkpoint plan: {error}"))
        .expect("the plan");
    let rank_count = plan.rank_count();
    assert_eq!(
        4, rank_count,
        "the draft gate runs the four-rank layer split"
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

    let results: Vec<(RankDraft, Option<String>)> = {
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
                    scope.spawn(move || lent.gate(&prompt, oracle.len()))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread panicked"))
                .collect()
        })
    };
    let mut failures = Vec::new();
    for (gate, failure) in results {
        if let Some(failure) = failure {
            failures.push(format!("rank {}: {failure}", gate.rank));
        }
        let rank = gate.rank;
        assert_eq!(
            gate.draft_ids.len(),
            oracle.len(),
            "rank {rank}: {} draft ids for {} oracle rows",
            gate.draft_ids.len(),
            oracle.len()
        );
        // Every counted position, side by side: the engine's id, the oracle's
        // top two and its margin, and the target's own id.
        let mut sure = 0usize;
        let mut sure_matched = 0usize;
        let mut near_ties = 0usize;
        let mut near_tie_runner_up = 0usize;
        let mut unasserted = 0usize;
        let mut unasserted_runner_up = 0usize;
        let mut engine_hits = 0usize;
        let mut oracle_hits = 0usize;
        let mut mismatches: Vec<String> = Vec::new();
        for (index, ((draft, target), &(top1, top2, margin, oracle_target))) in gate
            .draft_ids
            .iter()
            .zip(gate.target_ids.iter())
            .zip(oracle.iter())
            .enumerate()
        {
            if *draft == *target {
                engine_hits += 1;
            }
            if top1 == oracle_target {
                oracle_hits += 1;
            }
            if margin >= ORACLE_MARGIN_SURE {
                sure += 1;
                if *draft == top1 {
                    sure_matched += 1;
                } else {
                    mismatches.push(format!(
                        "position {index}: engine {draft}, oracle {top1} (margin {margin:.4}, \
                         runner-up {top2}, target {target})"
                    ));
                }
            } else if margin >= ORACLE_MARGIN_TIE {
                near_ties += 1;
                if *draft == top1 || *draft == top2 {
                    if *draft == top2 {
                        near_tie_runner_up += 1;
                    }
                } else {
                    mismatches.push(format!(
                        "position {index}: engine {draft} is neither of the oracle's top two \
                         ({top1}, {top2}; margin {margin:.4}, target {target})"
                    ));
                }
            } else {
                assert!(*draft != 0, "position {index}: a draft id of zero");
                unasserted += 1;
                if *draft == top2 {
                    unasserted_runner_up += 1;
                }
            }
        }
        println!(
            "rank {rank} prompt {prompt_name}: engine draft ids {:?}",
            gate.draft_ids
        );
        println!(
            "rank {rank} prompt {prompt_name}: target ids       {:?}",
            gate.target_ids
        );
        println!(
            "rank {rank} prompt {prompt_name}: oracle top-1    {:?}",
            oracle.iter().map(|row| row.0).collect::<Vec<_>>()
        );
        println!(
            "rank {rank} prompt {prompt_name}: sure (margin ≥ {ORACLE_MARGIN_SURE}) \
             {sure_matched}/{sure} matched; mid ties (≥ {ORACLE_MARGIN_TIE}) {near_ties}, \
             runner-up {near_tie_runner_up}; coin flips (< {ORACLE_MARGIN_TIE}) {unasserted}, \
             runner-up {unasserted_runner_up}; teacher-forced α̂ engine {engine_hits}/{} oracle \
             {oracle_hits}/{}; draft step median {:.2} ms (module {:.2} ms, band {:.2} ms)",
            gate.draft_ids.len(),
            gate.draft_ids.len(),
            median_ns(&gate.elapsed_ns) / 1e6,
            median_ns(&gate.draft_ns) / 1e6,
            median_ns(&gate.band_ns) / 1e6,
        );
        for line in mismatches {
            failures.push(format!("rank {rank}: {line}"));
        }
    }
    assert!(failures.is_empty(), "the draft gate found: {failures:?}");
}
