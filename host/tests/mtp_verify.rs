//! The speculative **verify** gate (I-058 acceptance 1 and 2) on the real
//! checkpoint, four ranks in the layer split.
//!
//! **The two claims.** (1) A greedy verify of `k + 1` rows, followed by the
//! accept rule of `engine::speculate`, emits exactly the ids `k + 1` unassisted
//! single-token steps emit — id for id, a bug and not a band. (2) After a
//! rejected draft, the sequence's position, its recurrent state and its
//! KV/indexer rows equal a no-speculation run at the same position: the
//! rollback is bookkeeping and is checked as bytes (`inferno_seq_state_digest`
//! through `model/snapshot.zig`), not as a tolerance.
//!
//! **How it runs.** Every rank opens its own sequence over the same prompt
//! (the same 16 ids the decode scenario uses) and then walks three arms of the
//! *same* procedure, so the four rank threads stay in lockstep on the layer
//! split's own gates and the banded head's barrier:
//!
//! * **control** — unassisted single-token steps. Records the ids `U[i]` and the
//!   recurrent-state digest `D[p]` at every position `p` it passes.
//! * **teacher-forced** — drafts are the control's own next `k` ids, so every
//!   draft stands and the round emits `k + 1` ids. Its emitted stream must equal
//!   `U[1..]`, and its digest after every round must equal `D[position]`.
//! * **one wrong draft** — the same, except the last draft of every round is
//!   replaced by an id that cannot stand. The accept rule then keeps `k - 1` of
//!   them, the round rolls the state back (`engine::mtp::run_round` restores the
//!   snapshot and re-appends the rows that stood), and both the emitted stream
//!   and the digest must still match the control.
//!
//! **Cost.** It maps 132 GB and copies 52 GB into four cards, so it is behind
//! `INFERNO_SHARD_LOAD=1` and `INFERNO_MODEL_DIR`, and it needs
//! `INFERNO_MTP_K=k` (1..=8) so the core runs the `k + 1`-row forward in the
//! decode form (`k = 8` is the 9-row bound W9-ROWBOUND opened).
//! `INFERNO_MTP_VERIFY_STEPS` sets how many ids the control walks
//! (default 48). `INFERNO_MTP_VERIFY_DIGEST=0` turns the rollback digests off
//! for the arm that quotes walls: a digest copies ~30 MB a rank to the host per
//! position and churns the expert pool, so the rollback gate (the default) and
//! the wall arm are two runs of this one gate.
//!
//! Run it alone, with the box to itself:
//! `INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MODEL_DIR=... \
//!  cargo test --release --test mtp_verify -- --nocapture`

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use inferno_host::engine::mtp::{MTP_K_MAX, RoundOutcome, run_round};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, LoadedModel, Session};

/// Context the plan is made for: the same 4,096 the decode scenario uses.
const CONTEXT_TOKENS: u32 = 4_096;

/// The published trace's first sixteen ids: the decode scenario's prompt, so
/// this gate's stream is the one the 20.930 ms/token baseline was measured on.
const PROMPT_IDS: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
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

/// The draft depth the core was told to allow: `INFERNO_MTP_K`, read once by
/// each rank's model at open. The gate and the core must agree, so the gate
/// reads the same variable rather than a flag of its own.
fn draft_depth() -> Option<usize> {
    let text = std::env::var("INFERNO_MTP_K").ok()?;
    let k = text.trim().parse::<usize>().ok()?;
    if (1..=MTP_K_MAX).contains(&k) {
        Some(k)
    } else {
        eprintln!("SKIP: INFERNO_MTP_K must be 1..={MTP_K_MAX} for the verify gate, got {text:?}");
        None
    }
}

/// Whether the rollback gate's state digests run. They copy ~30 MB a rank to
/// the host per position and cost the *walls* the pool's residency, so the wall
/// arm turns them off (`INFERNO_MTP_VERIFY_DIGEST=0`); the rollback gate is the
/// default and needs them.
fn digests_enabled() -> bool {
    !matches!(
        std::env::var("INFERNO_MTP_VERIFY_DIGEST").as_deref(),
        Ok("0")
    )
}

fn control_steps() -> usize {
    std::env::var("INFERNO_MTP_VERIFY_STEPS")
        .ok()
        .and_then(|text| text.trim().parse::<usize>().ok())
        .filter(|steps| *steps >= 8)
        .unwrap_or(48)
}

/// Median of a non-empty slice of nanosecond timings.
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

/// What one rank's gate run found.
struct RankGate {
    rank: u32,
    /// The control's greedy ids: `U[0]` the prompt's argmax, then one a step.
    control_ids: Vec<u32>,
    /// The control's recurrent-state digest at each position it passed.
    control_digests: Vec<(u32, u64)>,
    /// Unassisted single-token step walls, in nanoseconds.
    step_ns: Vec<u64>,
    /// Teacher-forced rounds: their emitted ids concatenated and their walls.
    forced_ids: Vec<u32>,
    forced_verify_ns: Vec<u64>,
    /// Every round's whole host wall, verify plus any refill.
    round_ns: Vec<u64>,
    /// The one-wrong-draft rounds: emitted ids, verify walls and refill walls.
    wrong_ids: Vec<u32>,
    wrong_verify_ns: Vec<u64>,
    wrong_refill_ns: Vec<u64>,
}

impl RankGate {
    /// The control's digest at `position`, or `None` when the control never
    /// reached it.
    fn digest_at(&self, position: u32) -> Option<u64> {
        self.control_digests
            .iter()
            .find(|(at, _)| *at == position)
            .map(|(_, digest)| *digest)
    }
}

/// `LoadedModel` and its open `Sequence` are `!Send` on purpose: the core's
/// CUDA context is one thread's at a time and each rank's model is driven by
/// its own thread. One model per thread, unique borrow, and the core
/// re-establishes the model's context on every call.
struct RankThread<'a> {
    model: &'a mut LoadedModel,
    rank: u32,
    /// True when this rank owns `lm_head`: its `step` report carries the id the
    /// next step appends. Every other rank reports 0, so the control arm's id
    /// chain is the tail's and the peers are *told* it - the wiring the decode
    /// scenario uses.
    tail: bool,
    /// The tail's outgoing id channel to every peer.
    outboxes: Vec<Sender<u32>>,
    /// This rank's own incoming id channel.
    inbox: Receiver<u32>,
}

// SAFETY: see `RankThread`. The wrapper is consumed by value, so the closure
// captures the wrapper rather than the `!Send` field inside it.
unsafe impl Send for RankThread<'_> {}

/// How long a peer waits for the tail's id before refusing: the core's own
/// stage rendezvous refuses a peer at 30 s, so a live burst never reaches this.
const ID_WAIT: Duration = Duration::from_secs(120);

/// The next id the tail broadcast, or a refusal naming the dead peer.
fn recv_id(inbox: &Receiver<u32>, rank: u32) -> Result<u32, String> {
    inbox
        .recv_timeout(ID_WAIT)
        .map_err(|_| format!("rank {rank}: the tail broadcast no id"))
}

impl RankThread<'_> {
    /// Runs the three arms and reports the failure beside the measurements: a
    /// gate that fails still has a wall to quote.
    fn gate(mut self, k: usize, wanted: usize) -> (RankGate, Option<String>) {
        let mut gate = RankGate {
            rank: self.rank,
            control_ids: Vec::new(),
            control_digests: Vec::new(),
            step_ns: Vec::new(),
            forced_ids: Vec::new(),
            forced_verify_ns: Vec::new(),
            round_ns: Vec::new(),
            wrong_ids: Vec::new(),
            wrong_verify_ns: Vec::new(),
            wrong_refill_ns: Vec::new(),
        };
        let failure = self.arms(&mut gate, k, wanted).err();
        (gate, failure)
    }

    /// The three arms themselves, filling `gate` as they go.
    fn arms(&mut self, gate: &mut RankGate, k: usize, wanted: usize) -> Result<(), String> {
        let rank = self.rank;
        let tail = self.tail;
        let digests = digests_enabled();
        let prompt: Vec<u32> = PROMPT_IDS.to_vec();
        // ---- arm 1: the control, unassisted --------------------------------
        {
            let inbox = &self.inbox;
            let mut sequence = self
                .model
                .sequence(&prompt)
                .map_err(|error| format!("rank {rank}: the control prefill failed: {error}"))?;
            let mut pending = sequence.open_report().next_token;
            if tail {
                for outbox in &self.outboxes {
                    let _ = outbox.send(pending);
                }
            } else {
                pending = recv_id(inbox, rank)?;
            }
            gate.control_ids.push(pending);
            if digests {
                let digest = sequence
                    .state_digest()
                    .map_err(|error| format!("rank {rank}: the control digest failed: {error}"))?;
                gate.control_digests.push((sequence.position(), digest));
            }
            while gate.control_ids.len() <= wanted {
                let report = sequence
                    .step(pending)
                    .map_err(|error| format!("rank {rank}: a control step failed: {error}"))?;
                if report.all_finite != 1 {
                    return Err(format!(
                        "rank {rank}: a control step was not finite at position {}",
                        report.position
                    ));
                }
                gate.step_ns.push(report.elapsed_ns);
                if tail {
                    pending = report.next_token;
                    for outbox in &self.outboxes {
                        let _ = outbox.send(pending);
                    }
                } else {
                    pending = recv_id(inbox, rank)?;
                }
                gate.control_ids.push(pending);
                if digests {
                    let digest = sequence.state_digest().map_err(|error| {
                        format!("rank {rank}: a control digest failed: {error}")
                    })?;
                    gate.control_digests.push((sequence.position(), digest));
                }
            }
        }
        // The prompt's own position is where the control started.
        if digests {
            let base = gate
                .control_digests
                .first()
                .map(|(at, _)| *at)
                .ok_or_else(|| format!("rank {rank}: the control recorded no position"))?
                as usize;
            assert_eq!(
                base,
                prompt.len(),
                "the prompt is the position the control starts at"
            );
        }
        // ---- arm 2 and arm 3: the rounds ----------------------------------
        for wrong in [false, true] {
            let label = if wrong {
                "wrong-draft"
            } else {
                "teacher-forced"
            };
            let mut sequence = self
                .model
                .sequence(&prompt)
                .map_err(|error| format!("rank {rank}: the {label} prefill failed: {error}"))?;
            // Only the tail's prefill report carries the model's argmax; the
            // interior ranks report 0, so the check is the tail's and every
            // rank's first pending id is the control's.
            if tail {
                let first = sequence.open_report().next_token;
                if first != gate.control_ids[0] {
                    return Err(format!(
                        "rank {rank}: the {label} prefill argmaxed to {first}, the control to {}",
                        gate.control_ids[0]
                    ));
                }
            }
            let mut pending = gate.control_ids[0];
            // Emitted ids the assisted stream has produced, which is the
            // control's index they must match.
            let mut emitted = 0usize;
            while emitted + k < wanted {
                let mut drafts: Vec<u32> = gate.control_ids[emitted + 1..emitted + 1 + k].to_vec();
                if wrong {
                    // An id that cannot be the target's next one: the control's
                    // first id shifted by one, which the target would only
                    // produce by coincidence at a position this gate names.
                    let mut bogus = gate.control_ids[0].wrapping_add(1);
                    if bogus == drafts[k - 1] {
                        bogus = bogus.wrapping_add(1);
                    }
                    drafts[k - 1] = bogus;
                }
                let round_started = Instant::now();
                let outcome: RoundOutcome = run_round(&mut sequence, pending, &drafts)
                    .map_err(|error| format!("rank {rank}: a {label} round failed: {error}"))?;
                let round_ns =
                    u64::try_from(round_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                gate.round_ns.push(round_ns);
                if !wrong {
                    gate.forced_verify_ns.push(outcome.verify_ns);
                }
                if wrong {
                    if outcome.rejected != 1 {
                        return Err(format!(
                            "rank {rank}: the wrong-draft round rejected {} rows, one was planted",
                            outcome.rejected
                        ));
                    }
                    gate.wrong_verify_ns.push(outcome.verify_ns);
                    gate.wrong_refill_ns.push(outcome.refill_ns);
                } else if outcome.rejected != 0 {
                    return Err(format!(
                        "rank {rank}: a teacher-forced round rejected {} rows: a draft that was \
                         the control's own id did not stand",
                        outcome.rejected
                    ));
                }
                // The emitted stream must be the control's own ids.
                let expected = &gate.control_ids[emitted + 1..emitted + 1 + outcome.emitted.len()];
                if outcome.emitted != expected {
                    return Err(format!(
                        "rank {rank}: the {label} round emitted {:?}, the control's next ids \
                         are {:?}",
                        outcome.emitted, expected
                    ));
                }
                // The state after the round must be the control's state at the
                // position the round left the sequence at.
                let position = sequence.position();
                if !digests {
                    if wrong {
                        gate.wrong_ids.extend_from_slice(&outcome.emitted);
                    } else {
                        gate.forced_ids.extend_from_slice(&outcome.emitted);
                    }
                    pending = *outcome.emitted.last().expect("a round emits an id");
                    emitted += outcome.emitted.len();
                    continue;
                }
                let digest = sequence
                    .state_digest()
                    .map_err(|error| format!("rank {rank}: a {label} digest failed: {error}"))?;
                match gate.digest_at(position) {
                    Some(control) if control == digest => {}
                    Some(control) => {
                        return Err(format!(
                            "rank {rank}: the {label} round left digest {digest:#018x} at \
                             position {position}; the control's is {control:#018x}"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "rank {rank}: the {label} round reached position {position}, past \
                             the control's {} ",
                            gate.control_digests.len()
                        ));
                    }
                }
                if wrong {
                    gate.wrong_ids.extend_from_slice(&outcome.emitted);
                } else {
                    gate.forced_ids.extend_from_slice(&outcome.emitted);
                }
                pending = *outcome
                    .emitted
                    .last()
                    .ok_or_else(|| format!("rank {rank}: a {label} round emitted nothing"))?;
                emitted += outcome.emitted.len();
            }
        }
        Ok(())
    }
}

/// One rank's gate, on one thread.
fn gate_on_ranks(
    models: &mut [LoadedModel],
    k: usize,
    wanted: usize,
) -> Vec<(RankGate, Option<String>)> {
    assert_eq!(4, models.len());
    assert!((1..=MTP_K_MAX).contains(&k));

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
                scope.spawn(move || lent.gate(k, wanted))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    })
}

#[test]
fn a_k_plus_one_row_verify_emits_the_unassisted_ids_and_rolls_back_exactly() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let Some(k) = draft_depth() else {
        return;
    };
    let wanted = control_steps();
    assert!(wanted > k, "the gate needs at least one full round");

    let mut plan = Session::open(&directory, CONTEXT_TOKENS)
        .map_err(|error| format!("cannot open the checkpoint plan: {error}"))
        .expect("the plan");
    let rank_count = plan.rank_count();
    assert_eq!(
        4, rank_count,
        "the verify gate runs the four-rank layer split"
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
    let started = Instant::now();
    let gates = gate_on_ranks(&mut models, k, wanted);
    eprintln!(
        "mtp verify gate: k={k}, control {wanted} ids, {} rounds an arm, {:.1} s wall",
        wanted / (k + 1),
        started.elapsed().as_secs_f64()
    );
    let mut failures: Vec<String> = Vec::new();
    let mut ran: Vec<RankGate> = Vec::new();
    for (gate, failure) in gates {
        if let Some(message) = failure {
            failures.push(format!("rank {}: {message}", gate.rank));
        }
        ran.push(gate);
    }
    // The four ranks walk one model; the ids must be the same four times.
    if let Some(first) = ran.first() {
        for gate in &ran[1..] {
            if gate.control_ids != first.control_ids {
                failures.push(format!(
                    "rank {} argmaxed a different stream than rank {}: {:?} against {:?}",
                    gate.rank,
                    first.rank,
                    &gate.control_ids[..8.min(gate.control_ids.len())],
                    &first.control_ids[..8.min(first.control_ids.len())]
                ));
            }
        }
    }
    for gate in &ran {
        let ms = |samples: &[u64]| match samples.is_empty() {
            true => "n/a".to_owned(),
            false => format!("{:.3}", median_ns(samples) / 1e6),
        };
        eprintln!(
            "rank {}: step {} ms unassisted; verify {} rows {} ms; wrong-draft verify {} ms + \
             refill {} ms; digests {} control positions, {} round(s) checked; ids {id_preview:?}",
            gate.rank,
            ms(&gate.step_ns),
            k + 1,
            ms(&gate.forced_verify_ns),
            ms(&gate.wrong_verify_ns),
            ms(&gate.wrong_refill_ns),
            gate.control_digests.len(),
            gate.forced_verify_ns.len() + gate.wrong_verify_ns.len(),
            id_preview = &gate.control_ids[..9.min(gate.control_ids.len())],
        );
        if !gate.round_ns.is_empty() {
            eprintln!(
                "rank {}: a round's whole wall {} ms (verify + refill)",
                gate.rank,
                ms(&gate.round_ns),
            );
        }
        if let (Some(step), Some(verify)) = (
            gate.step_ns.first().copied(),
            gate.forced_verify_ns.first().copied(),
        ) {
            let step = step as f64 / 1e6;
            let verify = verify as f64 / 1e6;
            eprintln!(
                "rank {}: first round's {} rows took {verify:.3} ms against {step:.3} ms for \
                 one step: delta {:+.3} ms over the step, {:+.3} ms against {} steps",
                gate.rank,
                k + 1,
                verify - step,
                verify - step * (k + 1) as f64,
                k + 1,
            );
        }
    }
    if !failures.is_empty() {
        for failure in &failures {
            eprintln!("FAIL: {failure}");
        }
        panic!("the verify gate failed on {} of four ranks", failures.len());
    }
    assert_eq!(4, ran.len(), "every rank ran");
    for gate in &ran {
        assert_eq!(
            gate.forced_ids.len(),
            (wanted / (k + 1)) * (k + 1),
            "rank {}: the teacher-forced arm emitted {} ids",
            gate.rank,
            gate.forced_ids.len()
        );
        assert_eq!(
            gate.forced_ids,
            gate.control_ids[1..1 + gate.forced_ids.len()],
            "rank {}: the teacher-forced stream is the control's",
            gate.rank
        );
        assert_eq!(
            gate.wrong_ids,
            gate.control_ids[1..1 + gate.wrong_ids.len()],
            "rank {}: the wrong-draft stream is the control's",
            gate.rank
        );
    }
}
