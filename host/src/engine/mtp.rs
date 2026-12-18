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
//! **Why a rejection restores and re-appends.** The Gated DeltaNet state is a
//! recurrence updated in place: after a `k + 1`-row verify the state is the
//! state at `position + k + 1`, and it cannot be inverted to the state at
//! `position + drafted + 1` the rejected rows were carried through. So a
//! rejection rewinds to the restore point `model/snapshot.zig` captured before
//! the round and re-appends the rows that stood — the unassisted forward of
//! those rows, which is why the state after it is the no-speculation state at
//! that position bit for bit (I-058 acceptance 2). A round where every draft
//! stood pays nothing: its state is already the unassisted state.

use std::time::Instant;

use crate::engine::loaded::Sequence;
use crate::engine::speculate::{Round, SpecError};
use crate::load::LoadError;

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
    /// A re-appended row argmaxed to something the verify had already reported:
    /// the two forwards disagree, which is a finding and not a tolerance.
    #[error("a re-appended row argmaxed to {replayed}, the verify reported {verified}")]
    ReplayDisagreement {
        /// The id the re-append produced.
        replayed: u32,
        /// The id the verify produced for the same position.
        verified: u32,
    },
}

/// Runs one round: verify `[pending, drafts]`, accept the longest agreeing
/// prefix, and roll back when a draft did not stand.
///
/// `pending` is the id at the sequence's current position — the id the last
/// step (or round) emitted, which the sequence has not appended yet.
pub fn run_round(
    sequence: &mut Sequence<'_>,
    pending: u32,
    drafts: &[u32],
) -> Result<RoundOutcome, RoundError> {
    assert!(!drafts.is_empty(), "a round drafts at least one id");
    assert!(drafts.len() < 5, "a round verifies at most five rows");

    let mut rows = Vec::with_capacity(drafts.len() + 1);
    rows.push(pending);
    rows.extend_from_slice(drafts);
    // The restore point is captured before the rows the verify appends.
    sequence.snapshot()?;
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
    };
    if stood < drafts.len() {
        sequence.restore()?;
        let kept = &rows[..stood + 1];
        let started = Instant::now();
        if kept.len() == 1 {
            // One row is a single-token step, which is the whole of the
            // unassisted work for that position.
            let replayed = sequence.step(kept[0])?.next_token;
            if replayed != outcome.emitted[0] {
                return Err(RoundError::ReplayDisagreement {
                    replayed,
                    verified: outcome.emitted[0],
                });
            }
        } else {
            let (replayed, _) = sequence.verify(kept)?;
            for (index, id) in replayed.iter().enumerate() {
                if *id != outcome.emitted[index] {
                    return Err(RoundError::ReplayDisagreement {
                        replayed: *id,
                        verified: outcome.emitted[index],
                    });
                }
            }
        }
        outcome.refill_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    }
    assert_eq!(outcome.emitted.len(), stood + 1);
    Ok(outcome)
}
