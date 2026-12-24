//! The speculative round's engine half: verify the drafts, accept the longest
//! prefix, roll the state back when a draft did not stand.
//!
//! [`crate::engine::speculate`] is the **policy** — which ids a round emits,
//! given the drafts and the target's own rows — and stays device-free so its
//! property test can run anywhere. This module is the mechanism over a loaded
//! sequence: one `k + 1`-row verify forward, the accept rule, and the restore
//! a rejection needs.
//!
//! **Nothing here proposes a draft.** The caller hands the ids in, which is what
//! lets the same code serve a teacher-forced measurement and the MTP head. The
//! draft module binds to [`run_round`]'s `drafts` argument and to nothing else.
//!
//! **Why a rejection restores the row's own state.** The Gated DeltaNet state is
//! a recurrence updated in place: after a `k + 1`-row verify the state is the
//! state at `position + k + 1`, and it cannot be inverted to the state at
//! `position + drafted + 1` the rejected rows were carried through. The verify
//! therefore writes the state after **each** of its rows into the per-row points
//! (`model/snapshot.zig`'s `RowPoints`, captured inside the Gated DeltaNet
//! kernels as they walk the rows), and a rejection restores row `drafted` in
//! place — a copy, no forward, so the state is the no-speculation state at that
//! position bit for bit (I-058 acceptance 2) and a rejected round costs ~0.2 ms
//! instead of the 20-39 ms of re-appending the rows that stood. A round where
//! every draft stood pays nothing: its state is already the unassisted state.

use std::time::Instant;

use crate::engine::loaded::{DraftReport, Sequence};
use crate::engine::speculate::{Round, SpecError};
use crate::load::LoadError;

/// The most drafted ids one round may carry, `k`: the core's `mtp_k_max`
/// (`core/src/model/exec.zig`), so a round verifies at most `k + 1` = 9 rows.
/// **8 since W9-ROWBOUND (2026-12-17)**: the suffix/n-gram drafter runs a
/// `k = 8` window and the engine's verify bound has to admit it.
pub const MTP_K_MAX: usize = 8;

/// What one round did.
#[derive(Debug, Clone, Default)]
pub struct RoundOutcome {
    /// The pending id the round started from: the id at the sequence's position
    /// its first verify row appends.
    pub pending: u32,
    /// The ids the round emitted, in order.
    pub emitted: Vec<u32>,
    /// Drafts the target's own argmax agreed with.
    pub drafted: u32,
    /// Every row the verify forward argmaxed, `drafts + 1` of them.
    pub verified: Vec<u32>,
    /// Wall time of the `k + 1`-row verify forward, from the core's own timer.
    pub verify_ns: u64,
    /// Wall time of the re-append a rejection needs; zero when every draft
    /// stood.
    pub refill_ns: u64,
    /// Rows the verify appended that the round did not keep: `drafts - drafted`.
    pub rejected: usize,
    /// True when every layer stayed finite through the verify forward.
    pub all_finite: bool,
}

/// Why a round could not run.
#[derive(Debug, thiserror::Error)]
pub enum RoundError {
    /// The sequence or the core refused a call.
    #[error("the sequence: {0}")]
    Load(#[from] LoadError),
    /// The accept rule refused the round's shape.
    #[error("the accept rule: {0}")]
    Accept(#[from] SpecError),
    /// An MTP round was chosen with no seed row: the last accepted position's
    /// hidden row is not known (a chunked prefill before any verify row, or a
    /// caller that did not seed one). Refused by name rather than seeded at a
    /// row the last forward did not write.
    #[error(
        "the MTP drafter needs the last accepted position's hidden row, and no seed is known: \
         a chunked prefill leaves state.hyper holding only the last chunk's rows, which the ABI \
         does not report (run a suffix or plain step first, or pin INFERNO_CHUNK_TOKENS)"
    )]
    MtpSeedUnavailable,
    /// The engine's rank cluster refused the round or was lost. The adapter
    /// keeps the cluster's own failure (and whether the cluster survived it):
    /// that is the engine's fact, not this module's.
    #[error("the rank cluster refused the round: {0}")]
    Cluster(String),
    /// A sampled round's sampler refused a row. The request's mode was
    /// validated when its sampler was built, so a served request cannot reach
    /// this; it is a named error rather than a panic.
    #[error("the sampler refused a row: {0}")]
    Sampled(#[from] crate::sampling::Refusal),
}

/// Runs one round: verify `[pending, drafts]`, accept the longest agreeing
/// prefix, and roll back when a draft did not stand.
///
/// `pending` is the id at the sequence's current position — the id the last
/// step (or round) emitted, which the sequence has not appended yet.
///
/// **No drafts is the plain round**: `[pending]` is one row, the argmax a
/// single-token step produces, and the accept rule emits that one id (the
/// drafted loop's plain arm goes through here, so a rank without a drafter and
/// a rank that chose none run the same call).
pub fn run_round(
    sequence: &mut Sequence<'_>,
    pending: u32,
    drafts: &[u32],
) -> Result<RoundOutcome, RoundError> {
    assert!(
        drafts.len() <= MTP_K_MAX,
        "a round drafts at most {MTP_K_MAX} ids ({} verified rows)",
        MTP_K_MAX + 1
    );

    let mut rows = Vec::with_capacity(drafts.len() + 1);
    rows.push(pending);
    rows.extend_from_slice(drafts);
    // No pre-round snapshot: the verify captures the state after each of its
    // rows (`inferno_model_sequence_restore_row_loaded`), which is the state a
    // rejection rewinds to.
    let (verified, report) = sequence.verify(&rows)?;
    let mut out = vec![0u32; drafts.len() + 1];
    let accepted = Round {
        drafts,
        verified: &verified,
    }
    .accept(&mut out)?;
    let take = usize::try_from(accepted.emitted).expect("an emitted count");
    let stood = usize::try_from(accepted.drafted).expect("a drafted count");
    let mut outcome = RoundOutcome {
        pending,
        emitted: out[..take].to_vec(),
        drafted: accepted.drafted,
        verified,
        verify_ns: report.elapsed_ns,
        refill_ns: 0,
        rejected: drafts.len() - stood,
        all_finite: report.all_finite == 1,
    };
    if stood < drafts.len() {
        let started = Instant::now();
        // **The reject-free rollback.** The verify wrote the state after each
        // of its rows into the per-row points; restoring row `stood` puts the
        // recurrence, the conv rings and the n-gram stream back to where the
        // standing rows left them, and rewinds the logical position — no
        // forward, ~0.2 ms of device copies against 20-39 ms of re-append.
        sequence.restore_row(u32::try_from(stood).expect("a drafted count"))?;
        outcome.refill_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    }
    assert_eq!(outcome.emitted.len(), stood + 1);
    Ok(outcome)
}

/// What a verify round that hands its target rows back found: every verified
/// position's greedy id and its whole logits row.
///
/// The sampled round's device half. Unlike [`RoundOutcome`] nothing is
/// accepted and nothing is rolled back here: the accept rule
/// (`engine::sampled::accept_sampled`) runs on the engine thread, which holds
/// the request's [`crate::sampling::Sampler`], and asks for
/// [`Sequence::restore_row`] on the first draft that does not stand.
#[derive(Debug, Clone, Default)]
pub struct RoundRows {
    /// The pending id the round started from.
    pub pending: u32,
    /// The target's greedy id for each verified position: `drafts.len() + 1`
    /// of them, the same on every rank.
    pub verified: Vec<u32>,
    /// The logits row of each verified position (empty on a rank that sends
    /// none: only the tail's is the host's copy).
    pub rows: Vec<Vec<f32>>,
    /// Wall time of the verify forward, from the core's own timer.
    pub verify_ns: u64,
    /// True when every layer stayed finite through the forward.
    pub all_finite: bool,
}

/// Verifies `[pending, drafts..]` in **one** forward and returns the target's
/// per-row id and logits; no accept rule, no rollback.
pub fn run_round_rows(
    sequence: &mut Sequence<'_>,
    pending: u32,
    drafts: &[u32],
) -> Result<RoundRows, RoundError> {
    assert!(
        drafts.len() <= MTP_K_MAX,
        "a round drafts at most {MTP_K_MAX} ids ({} verified rows)",
        MTP_K_MAX + 1
    );
    let mut rows = Vec::with_capacity(drafts.len() + 1);
    rows.push(pending);
    rows.extend_from_slice(drafts);
    let answer = sequence.verify_logits(&rows)?;
    assert_eq!(answer.ids.len(), rows.len());
    assert_eq!(answer.rows.len(), rows.len());
    Ok(RoundRows {
        pending,
        verified: answer.ids,
        rows: answer.rows,
        verify_ns: answer.report.elapsed_ns,
        all_finite: answer.report.all_finite == 1,
    })
}

/// One draft step whose drafter sample row comes back: the sampled round's
/// proposal distribution `q` is computed from it.
///
/// The greedy id is the same on every rank (the band reduce runs on all four);
/// the row is the tail's alone.
pub fn draft_step_rows(
    sequence: &mut Sequence<'_>,
    token: u32,
) -> Result<(DraftDownload, DraftReport), RoundError> {
    let (id, logits, report) = sequence.draft_step_logits(token)?;
    Ok((DraftDownload { greedy: id, logits }, report))
}

/// One draft step's download: the reduced greedy id and the drafter's row.
#[derive(Debug, Clone, Default)]
pub struct DraftDownload {
    pub greedy: u32,
    pub logits: Vec<f32>,
}

/// One chained draft step's answer: the id the draft head proposed, the
/// probability the head assigned it under its own distribution, and the step's
/// two walls.
///
/// `prob` is the window policy's stated chance for this draft position
/// (`SequenceDraftReport.next_prob`): the softmax mass on `id` over the whole
/// vocabulary. Nothing in the accept path reads it — only the policy's window
/// choice does.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DraftStep {
    /// The id the head proposed.
    pub id: u32,
    /// The probability the head gave that id.
    pub prob: f32,
    /// The module pass's wall, in nanoseconds (zero on a rank without the
    /// module).
    pub draft_ns: u64,
    /// The band rendezvous's wall, in nanoseconds.
    pub band_ns: u64,
}

/// One speculative round driven by the MTP draft module: the draft chain, the
/// `k + 1`-row verify, and the accept rule, in the order the module's own
/// arithmetic allows.
///
/// **The chain runs one position behind the verify.** The checkpoint's draft
/// pairs `(h_t, a_t) -> a_{t+1}` — the target's pre-final-mixer hidden and the
/// token at the same position — so a round starts from the last *accepted*
/// position: step 1 is `MTP(h_m, a_m)`, which predicts the `pending` token the
/// round already holds and leaves the module's own hidden as the next step's
/// `h`; steps 2..k+1 chain that hidden with the token before each to propose
/// `k` drafts. The drafts then enter [`run_round`]'s `[pending, drafts..]`
/// verify unchanged.
///
/// `draft_k` is `INFERNO_MTP_K` (1..=[`MTP_K_MAX`]): the model was opened with
/// that row bound, so the verify's row count and the draft count agree by
/// construction.
#[derive(Debug, Clone, Default)]
pub struct MtpRound {
    /// The ids the round emitted, in order (`drafted + 1` of them).
    pub emitted: Vec<u32>,
    /// The `k` drafts the module proposed, in order.
    pub drafts: Vec<u32>,
    /// The verify half's own record (row ids, walls, rollback).
    pub verify: RoundOutcome,
    /// Wall of each draft step's module pass (tail rank's; zero on a peer) and
    /// of each band rendezvous, in nanoseconds: `k + 1` entries each.
    pub draft_ns: Vec<u64>,
    pub band_ns: Vec<u64>,
    /// The last accepted position's hidden row in `state.hyper` and the token
    /// at that position: the next round's seed.
    pub last_row: u32,
    pub last_token: u32,
}

/// The draft chain's output: the `k` ids the module proposed from a seed,
/// without the verify. [`run_mtp_drafts`] runs it; the round runners drive the
/// chain a step at a time through [`DraftStep`] so the policy can stop it on
/// the stated chances, and this is the whole-chain form the measurement tests
/// and the draft prefill use.
#[derive(Debug, Clone, Default)]
pub struct MtpDrafts {
    /// The `k` drafts the module proposed, in order.
    pub drafts: Vec<u32>,
    /// The probability the draft head assigned each of `drafts`, in order: the
    /// head's softmax mass on the id it proposed, which is the stated chance
    /// the window policy prices that draft position by
    /// (`SequenceDraftReport.next_prob`). Empty on a chain that recorded none.
    pub probs: Vec<f32>,
    /// Wall of each draft step's module pass (tail rank's; zero on a peer) and
    /// of each band rendezvous, in nanoseconds: `k + 1` entries each.
    pub draft_ns: Vec<u64>,
    pub band_ns: Vec<u64>,
    /// The last accepted position's hidden row in `state.hyper` and the token
    /// at that position: the next round's seed.
    pub last_row: u32,
    pub last_token: u32,
}

impl MtpDrafts {
    /// Total wall of the chain's module passes and band rendezvous, in
    /// nanoseconds.
    pub fn elapsed_ns(&self) -> u64 {
        self.draft_ns
            .iter()
            .chain(self.band_ns.iter())
            .fold(0u64, |sum, nanos| sum.saturating_add(*nanos))
    }
}

/// Runs one MTP round: `k + 1` draft steps from the seeded position, then
/// [`run_round`] over `[pending, drafts..]`.
///
/// `last_row` and `last_token` are the target's hidden row and the token
/// at the last accepted position, and `last_position` is that position: the
/// draft KV cursor is set there and the chain writes `k + 1` rows from it.
pub fn run_mtp_round(
    sequence: &mut Sequence<'_>,
    pending: u32,
    last_row: u32,
    last_token: u32,
    last_position: u32,
    k: usize,
) -> Result<MtpRound, RoundError> {
    let chain = run_mtp_drafts(sequence, pending, last_row, last_token, last_position, k)?;
    let verify = run_round(sequence, pending, &chain.drafts)?;
    let stood = usize::try_from(verify.drafted).expect("a drafted count");
    let mut rows = Vec::with_capacity(k + 1);
    rows.push(pending);
    rows.extend_from_slice(&chain.drafts);
    Ok(MtpRound {
        emitted: verify.emitted.clone(),
        drafts: chain.drafts,
        last_row: u32::try_from(stood).expect("a hidden row"),
        last_token: rows[stood],
        verify,
        draft_ns: chain.draft_ns,
        band_ns: chain.band_ns,
    })
}

/// The MTP module's `k` drafts from a seed, without the verify.
///
/// Step 0 is the module-only advance over the last accepted token (`a_m`),
/// whose sample row is the `pending` id the round already holds; steps 1..=k
/// chain `(hidden, draft)` pairs, each a sampled step, and return the id. The
/// verify that consumes these drafts is [`run_round`].
pub fn run_mtp_drafts(
    sequence: &mut Sequence<'_>,
    pending: u32,
    last_row: u32,
    last_token: u32,
    last_position: u32,
    k: usize,
) -> Result<MtpDrafts, RoundError> {
    assert!(
        (1..=MTP_K_MAX).contains(&k),
        "a round drafts 1..={MTP_K_MAX} ids"
    );
    sequence.seed_draft(last_row, last_position)?;
    let mut draft_ns = Vec::with_capacity(k + 1);
    let mut band_ns = Vec::with_capacity(k + 1);
    let mut drafts = Vec::with_capacity(k);
    let mut probs = Vec::with_capacity(k);
    let mut token = last_token;
    for index in 0..=k {
        if index == 0 {
            // `MTP(h_m, a_m)` predicts the token after the last accepted one:
            // the `pending` this round already holds, so its id is not sampled
            // — the module pass alone advances the chain (`draft_advance`), one
            // head band a round not paid.
            let report: DraftReport = sequence.draft_advance(token)?;
            draft_ns.push(report.draft_ns);
            band_ns.push(report.band_ns);
            token = pending;
        } else {
            // Every later step's token is the id the previous step sampled, so
            // the chain is feedback-bound and each of these is a whole step.
            let (id, report): (u32, DraftReport) = sequence.draft_step(token)?;
            draft_ns.push(report.draft_ns);
            band_ns.push(report.band_ns);
            drafts.push(id);
            probs.push(report.next_prob);
            token = id;
        }
    }
    Ok(MtpDrafts {
        drafts,
        probs,
        draft_ns,
        band_ns,
        last_row,
        last_token,
    })
}

/// Fills the draft module's own KV over the prompt, teacher-forced: position
/// `i` is `MTP(h_i, prompt[i])`, the pair the checkpoint's draft reads
/// (`tools/mtp/mtp_acceptance.py` runs the same chain before its counted
/// positions). Returns the draft's greedy id at every prompt position.
///
/// This is the draft half of a prefill: the module is not part of the target's
/// prefill, so its KV cache starts empty and is filled one position at a time.
/// The cost is reported with every measurement (`P` draft steps).
pub fn draft_prefill(sequence: &mut Sequence<'_>, prompt: &[u32]) -> Result<Vec<u32>, RoundError> {
    assert!(!prompt.is_empty(), "a prompt has tokens");
    let mut ids = Vec::with_capacity(prompt.len());
    for (index, token) in prompt.iter().enumerate() {
        let position = u32::try_from(index).expect("a prompt position");
        sequence.seed_draft(position, position)?;
        let (id, _) = sequence.draft_step(*token)?;
        ids.push(id);
    }
    Ok(ids)
}
