//! The MTP **draft pass** gate: teacher-forced draft ids, four ranks in the
//! layer split, against the checkpoint oracle `tools/mtp/mtp_acceptance.py`.
//!
//! **The claim.** One draft step — `MTP(h_t, a_t)` through the module's own
//! arithmetic and the four-rank band rendezvous over its sample row — is the
//! oracle's: `mtp-acceptance-2026-12-17.md` records prompt A's draft argmax ids
//! over the first eight counted positions as
//! `1439, 2614, 11, 11, 321, 381, 680, 1518`, and this gate asserts the engine
//! produces exactly those, position for position.
//!
//! The oracle ran the draft in fp32; the engine runs the checkpoint's own
//! bf16 views (the E4M3-blockwise experts take a bf16 activation row and write
//! a bf16 product). The ids are therefore an agreement check and not a
//! tolerance: a mismatch is a finding about the pass.
//!
//! **How it runs.** The prompt is prefilled one token at a time (sixteen
//! one-token forwards), so `state.hyper` row 0 is `h_t` at every position and
//! the draft's own KV is filled row by row from position 0 exactly as the
//! oracle's `Chain` fills it. At every position the gate seeds the draft from
//! `h_t`, runs one draft step for `a_t`, and (from position 15 on) counts the
//! draft's argmax against the target's own next id — the teacher-forced α̂ of
//! the draft pass, to be compared with the oracle's 0.9141 on this prompt.
//!
//! Run it alone, with the box to itself:
//! `INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MODEL_DIR=... \
//!  cargo test --release --test mtp_draft -- --nocapture`

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use inferno_host::engine::loaded::DraftReport;
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, LoadedModel, Session};


const CONTEXT_TOKENS: u32 = 4_096;

/// The published trace's first sixteen ids: `mtp_verify`'s then-unassisted
/// prompt, the one the oracle's prompt-A ids were recorded against.
const PROMPT_IDS: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// The oracle's draft argmax ids for prompt A, positions 15..22
/// (`mtp-acceptance-2026-12-17.md` §"the eight ids").
const ORACLE_DRAFT_A: [u32; 8] = [1439, 2614, 11, 11, 321, 381, 680, 1518];

/// Counted positions after the prompt: the eight the oracle names.
const COUNTED: usize = 8;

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
    if (1..=4).contains(&k) {
        Some(k)
    } else {
        eprintln!("SKIP: INFERNO_MTP_K must be 1..=4 for the draft gate, got {text:?}");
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
}

impl RankThread<'_> {
    fn gate(mut self) -> (RankDraft, Option<String>) {
        let mut gate = RankDraft {
            rank: self.rank,
            draft_ids: Vec::new(),
            target_ids: Vec::new(),
            draft_ns: Vec::new(),
            band_ns: Vec::new(),
            elapsed_ns: Vec::new(),
        };
        let failure = self.arms(&mut gate).err();
        (gate, failure)
    }

    fn arms(&mut self, gate: &mut RankDraft) -> Result<(), String> {
        let rank = self.rank;
        let tail = self.tail;
        // One token of the prompt, then one at a time: `state.hyper` row 0 is
        // `h_t` at every position and the draft's KV fills from row 0.
        let model = &mut *self.model;
        let mut sequence = model
            .sequence(&PROMPT_IDS[..1])
            .map_err(|error| format!("rank {rank}: the open failed: {error}"))?;
        let mut token = PROMPT_IDS[0];
        let mut target_next = sequence.open_report().next_token;
        if tail {
            for outbox in &self.outboxes {
                let _ = outbox.send(target_next);
            }
        } else {
            target_next = recv_id(&self.inbox, rank)?;
        }
        let total = PROMPT_IDS.len() + COUNTED;
        for index in 0..total {
            if index > 0 {
                let report = sequence
                    .step(token)
                    .map_err(|error| format!("rank {rank}: a step failed at {index}: {error}"))?;
                if report.all_finite != 1 {
                    return Err(format!("rank {rank}: a step was not finite at {index}"));
                }
                if tail {
                    target_next = report.next_token;
                    for outbox in &self.outboxes {
                        let _ = outbox.send(target_next);
                    }
                } else {
                    target_next = recv_id(&self.inbox, rank)?;
                }
            }
            let draft_position = u32::try_from(index).expect("an index");
            sequence
                .seed_draft(0, draft_position)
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
            if index >= PROMPT_IDS.len() - 1 {
                gate.draft_ids.push(draft_id);
                gate.target_ids.push(target_next);
            }
            token = if index + 1 < PROMPT_IDS.len() {
                PROMPT_IDS[index + 1]
            } else {
                target_next
            };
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
                    scope.spawn(move || lent.gate())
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
        println!(
            "rank {rank}: draft ids {:?}; target ids {:?}",
            gate.draft_ids, gate.target_ids
        );
        let hits = gate
            .draft_ids
            .iter()
            .zip(gate.target_ids.iter())
            .filter(|(draft, target)| draft == target)
            .count();
        println!(
            "rank {rank}: teacher-forced draft hits {hits}/{}; draft step median {:.2} ms \
             (module {:.2} ms, band {:.2} ms)",
            gate.draft_ids.len(),
            median_ns(&gate.elapsed_ns) / 1e6,
            median_ns(&gate.draft_ns) / 1e6,
            median_ns(&gate.band_ns) / 1e6,
        );
        assert_eq!(
            gate.draft_ids,
            ORACLE_DRAFT_A.to_vec(),
            "rank {rank}: the draft pass disagrees with the oracle's prompt-A ids"
        );
    }
    assert!(failures.is_empty(), "a rank reported: {failures:?}");
}
