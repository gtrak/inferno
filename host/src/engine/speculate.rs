//! The greedy acceptance rule of a speculative decode round — the policy half
//! of the MTP path (`.agents/tasks/decode-mtp-2026-12-16.md`).
//!
//! A round proposes `k` draft ids and verifies them in **one `k + 1`-row
//! forward** of the target, whose last row is the target's own id after the last
//! draft. The rule below decides how many of the drafts stand and which id the
//! round emits in place of the first draft that does not.
//!
//! **Why the assisted stream is byte-identical to the unassisted one.** Greedy
//! decoding is a function of the row: the target's argmax at a position is the
//! id an unassisted loop would have emitted there. So an accepted draft is the
//! unassisted id *because it equals it*, and at the first disagreement the round
//! emits the target's own id for that same position. The emitted stream is the
//! unassisted stream position for position — a property of this rule that holds
//! with no device, which is what makes it the gate and not a tolerance.
//!
//! **What is not here.** Proposing the drafts (the MTP head), the `k + 1`-row
//! verify forward, and the KV/indexer rollback after a rejected draft are
//! engine work. This module is the rule those three have to agree with, and
//! nothing else.

/// The most ids one round can emit: a `k`-draft round verifies `k + 1`
/// positions and emits at most all of them.
pub fn round_capacity(drafts: usize) -> usize {
    drafts + 1
}

/// A round's inputs: the ids the draft proposed and the ids the target's verify
/// rows argmaxed to.
#[derive(Debug, Clone, Copy)]
pub struct Round<'a> {
    /// Draft ids, in the order they were proposed.
    pub drafts: &'a [u32],
    /// The target's greedy ids for the verified positions: exactly
    /// `drafts.len() + 1` of them, the last being the id after the final draft.
    pub verified: &'a [u32],
}

/// What a round emitted and how much of it was drafted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Accepted {
    /// Draft ids the target agreed with, `0..=drafts.len()`.
    pub drafted: u32,
    /// Ids the round emitted: `drafted + 1` — the accepted drafts and the
    /// target's own id for the first position no draft stood for.
    pub emitted: u32,
}

/// Why a round could not be accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpecError {
    /// The verify rows are not `drafts + 1`.
    #[error("a round of {drafts} drafts verifies {wanted} positions, got {got} rows")]
    VerifyShape {
        /// Drafts the round proposed.
        drafts: usize,
        /// Verified rows the round needs.
        wanted: usize,
        /// Verified rows it was given.
        got: usize,
    },
    /// The output slice cannot hold the ids the round has to emit.
    #[error("the output holds {got} ids; the round emitted {wanted}")]
    ShortOutput {
        /// Ids the output slice holds.
        got: usize,
        /// Ids the round emitted before it ran out of room.
        wanted: usize,
    },
}

impl Round<'_> {
    /// Accepts the longest draft prefix the target agrees with, and writes the
    /// ids the round emits from `out`'s start.
    ///
    /// The ids written are the unassisted stream's ids for those positions:
    /// `verified[i]` for every accepted position (equal to `drafts[i]`) and
    /// `verified[i]` at the first disagreement. Returns how many ids were
    /// written and how many of them were drafts.
    pub fn accept(&self, out: &mut [u32]) -> Result<Accepted, SpecError> {
        let drafts = self.drafts.len();
        let wanted = round_capacity(drafts);
        if self.verified.len() != wanted {
            return Err(SpecError::VerifyShape {
                drafts,
                wanted,
                got: self.verified.len(),
            });
        }
        assert_eq!(self.verified.len(), drafts + 1);
        for position in 0..drafts {
            if position >= out.len() {
                return Err(SpecError::ShortOutput {
                    got: out.len(),
                    wanted: position + 1,
                });
            }
            // The target's row is the unassisted id for this position whether
            // the draft stood or not, so writing it is the whole rule.
            out[position] = self.verified[position];
            if self.drafts[position] != self.verified[position] {
                let drafted = u32::try_from(position).unwrap_or(u32::MAX);
                return Ok(Accepted {
                    drafted,
                    emitted: drafted.saturating_add(1),
                });
            }
        }
        // Every draft stood: the target's id after the last one is the round's
        // own last id, and without it the round would emit nothing new.
        if drafts >= out.len() {
            return Err(SpecError::ShortOutput {
                got: out.len(),
                wanted: wanted.max(1),
            });
        }
        out[drafts] = self.verified[drafts];
        let drafted = u32::try_from(drafts).unwrap_or(u32::MAX);
        Ok(Accepted {
            drafted,
            emitted: drafted.saturating_add(1),
        })
    }
}

/// The ids a round is expected to emit at a per-draft acceptance `p`: the
/// probability the first `i` drafts all stand is `p^i`, so the expectation is
/// `1 + p + ... + p^drafts`.
///
/// This is the note's table: at `p = 0.86` it is 1.86 / 2.60 / 3.23 / 3.78 for
/// `drafts` = 1 / 2 / 3 / 4. It assumes the positions are independent, which is
/// a model of the round and not a measurement of the head — the measured
/// acceptance is the gate (`decode-mtp-2026-12-16.md`).
pub fn expected_tokens_per_round(acceptance: f64, drafts: u32) -> f64 {
    assert!(
        acceptance.is_finite() && (0.0..=1.0).contains(&acceptance),
        "an acceptance probability is a number in [0, 1]"
    );
    assert!(drafts > 0, "a round drafts at least one id");
    let mut total = 1.0;
    let mut power = 1.0;
    for _ in 0..drafts {
        power *= acceptance;
        total += power;
    }
    assert!(total >= 1.0 && total <= f64::from(drafts) + 1.0);
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic greedy target: the next id is a function of the whole
    /// prefix, so a wrong position's id is wrong for every later position too
    /// unless the rule replaces it exactly.
    fn target(prefix: &[u32]) -> u32 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for id in prefix {
            hash = (hash ^ u64::from(*id)).wrapping_mul(0x100_0000_01b3);
        }
        u32::try_from((hash >> 24) % 1_000).expect("an id under 1,000")
    }

    /// The unassisted greedy loop: one id per step, never pooled into a round.
    fn unassisted(prompt: &[u32], wanted: usize) -> Vec<u32> {
        let mut stream = prompt.to_vec();
        let mut emitted = Vec::with_capacity(wanted);
        while emitted.len() < wanted {
            let id = target(&stream);
            stream.push(id);
            emitted.push(id);
        }
        emitted
    }

    #[test]
    fn a_round_the_target_agrees_with_emits_every_draft_and_the_targets_last_id() {
        let mut out = [0u32; 4];
        let round = Round {
            drafts: &[11, 12, 13],
            verified: &[11, 12, 13, 14],
        };
        let accepted = round.accept(&mut out).expect("a well-shaped round");
        assert_eq!(
            accepted,
            Accepted {
                drafted: 3,
                emitted: 4
            }
        );
        assert_eq!(&out[..4], &[11, 12, 13, 14]);
    }

    #[test]
    fn the_first_disagreement_is_replaced_by_the_targets_id() {
        let mut out = [0u32; 4];
        // Draft 0 stood, draft 1 did not: the round emits the target's id for
        // position 1 and stops, so no later draft is emitted.
        let round = Round {
            drafts: &[11, 12, 13],
            verified: &[11, 99, 13, 14],
        };
        let accepted = round.accept(&mut out).expect("a well-shaped round");
        assert_eq!(
            accepted,
            Accepted {
                drafted: 1,
                emitted: 2
            }
        );
        assert_eq!(&out[..2], &[11, 99]);
    }

    #[test]
    fn a_first_draft_that_does_not_stand_still_emits_the_targets_id() {
        let mut out = [0u32; 4];
        let round = Round {
            drafts: &[11, 12],
            verified: &[42, 12, 13],
        };
        let accepted = round.accept(&mut out).expect("a well-shaped round");
        assert_eq!(
            accepted,
            Accepted {
                drafted: 0,
                emitted: 1
            }
        );
        assert_eq!(&out[..1], &[42]);
    }

    #[test]
    fn a_round_with_no_draft_emits_the_targets_own_id() {
        let mut out = [0u32; 1];
        let round = Round {
            drafts: &[],
            verified: &[7],
        };
        let accepted = round.accept(&mut out).expect("a well-shaped round");
        assert_eq!(
            accepted,
            Accepted {
                drafted: 0,
                emitted: 1
            }
        );
        assert_eq!(&out[..1], &[7]);
    }

    #[test]
    fn a_misshapen_verified_row_set_is_refused() {
        let mut out = [0u32; 4];
        // Three drafts verify four positions; three rows is one short.
        let round = Round {
            drafts: &[11, 12, 13],
            verified: &[11, 12, 13],
        };
        assert_eq!(
            round.accept(&mut out),
            Err(SpecError::VerifyShape {
                drafts: 3,
                wanted: 4,
                got: 3
            })
        );
        // One draft with three rows is one too many.
        let round = Round {
            drafts: &[11],
            verified: &[11, 12, 13],
        };
        assert_eq!(
            round.accept(&mut out),
            Err(SpecError::VerifyShape {
                drafts: 1,
                wanted: 2,
                got: 3
            })
        );
    }

    #[test]
    fn an_output_that_cannot_hold_the_round_is_refused_not_truncated() {
        let mut out = [0u32; 1];
        let round = Round {
            drafts: &[11, 12],
            verified: &[11, 12, 13],
        };
        assert_eq!(
            round.accept(&mut out),
            Err(SpecError::ShortOutput { got: 1, wanted: 2 })
        );
        let mut empty: [u32; 0] = [];
        let round = Round {
            drafts: &[],
            verified: &[7],
        };
        assert_eq!(
            round.accept(&mut empty),
            Err(SpecError::ShortOutput { got: 0, wanted: 1 })
        );
    }

    /// The gate: the assisted stream is the unassisted stream, id for id, for
    /// every draft pattern — an agreeing draft, a guessing draft, and a draft
    /// that is right on even positions and wrong on odd ones.
    #[test]
    fn the_assisted_stream_is_the_unassisted_stream_id_for_id() {
        const WANTED: usize = 40;
        const DRAFTS: usize = 3;
        let prompt = [279u32, 2614, 10895, 11];
        let greedy = unassisted(&prompt, WANTED);
        // Three draft policies over the positions already emitted: always right,
        // always wrong, and right every other position.
        for policy in 0..3 {
            let mut stream = prompt.to_vec();
            let mut emitted: Vec<u32> = Vec::new();
            let mut rounds = 0usize;
            let mut drafted = 0usize;
            let mut out = [0u32; DRAFTS + 1];
            while emitted.len() < WANTED {
                // The draft proposes from the stream so far, which the target
                // then verifies: the drafts are ids, never state mutations.
                let mut drafts = Vec::with_capacity(DRAFTS);
                for position in 0..DRAFTS {
                    let truth = target(&stream);
                    let guess = match policy {
                        0 => truth,
                        1 => truth.wrapping_add(1),
                        _ => {
                            if position % 2 == 0 {
                                truth
                            } else {
                                truth.wrapping_add(1)
                            }
                        }
                    };
                    drafts.push(guess);
                    stream.push(guess);
                }
                // The verify forward over `stream`, at the round's positions:
                // `verified[i]` is the target's id after `stream[..base + i]`,
                // i.e. for the position draft `i` claimed, and `verified[k]`
                // is after every draft.
                let base = stream.len() - DRAFTS;
                let verified: Vec<u32> = (0..=DRAFTS)
                    .map(|offset| target(&stream[..base + offset]))
                    .collect();
                assert_eq!(
                    verified.len(),
                    drafts.len() + 1,
                    "a k-draft round verifies k + 1 positions"
                );
                let accepted = Round {
                    drafts: &drafts,
                    verified: &verified,
                }
                .accept(&mut out)
                .expect("a well-shaped round");
                // Roll the KV back to the accepted prefix and append the
                // round's own ids: the state after the round is the state an
                // unassisted loop would have at the same position.
                stream.truncate(base);
                let take = usize::try_from(accepted.emitted).expect("a count");
                assert_eq!(
                    take,
                    usize::try_from(accepted.drafted).expect("a count") + 1
                );
                stream.extend_from_slice(&out[..take]);
                emitted.extend_from_slice(&out[..take]);
                rounds += 1;
                drafted += usize::try_from(accepted.drafted).expect("a count");
                assert!(rounds <= WANTED, "every round emits at least one id");
            }
            // The last round may overshoot the target count; the streams agree
            // over what the unassisted loop produced, id for id.
            assert!(emitted.len() >= WANTED, "a full burst of rounds");
            assert_eq!(
                &emitted[..WANTED],
                greedy.as_slice(),
                "policy {policy}: the assisted ids must equal the unassisted ones"
            );
            assert_eq!(
                &stream[prompt.len()..prompt.len() + WANTED],
                greedy.as_slice(),
                "policy {policy}: the assisted state carries the same ids"
            );
            match policy {
                0 => assert_eq!(drafted, rounds * DRAFTS, "an always-right draft"),
                1 => assert_eq!(drafted, 0, "an always-wrong draft"),
                _ => assert!(
                    drafted > 0 && drafted < rounds * DRAFTS,
                    "the mixed draft accepts only the agreeing positions"
                ),
            }
        }
    }

    #[test]
    fn expected_tokens_per_round_at_the_basalt_acceptance() {
        // `p = 0.86` is the peer engine's reported MTP acceptance; independent
        // positions give 1 + p + ... + p^k.
        let cases = [(1u32, 1.86), (2, 2.5996), (3, 3.235656), (4, 3.78266416)];
        for (drafts, expected) in cases {
            let got = expected_tokens_per_round(0.86, drafts);
            assert!(
                (got - expected).abs() < 1e-9,
                "k = {drafts}: {got} against {expected}"
            );
            assert_eq!(round_capacity(drafts as usize), drafts as usize + 1);
        }
        // A draft that always stands is the ceiling: k + 1 ids per round; one
        // that never stands is the floor: 1.
        assert_eq!(expected_tokens_per_round(1.0, 4), 5.0);
        assert_eq!(expected_tokens_per_round(0.0, 4), 1.0);
    }
}
