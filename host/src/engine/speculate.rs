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

/// What one speculative round costs on this box, in nanoseconds: a one-row step
/// (the verify's first row), each further verify row, and each draft step.
///
/// **Measured, not re-derived.** The defaults are the arms the note records
/// (`w6-mtp2-draft-module-2026-12-17.md` §7, `PLAN-beat-basalt-2026-12-18.md`
/// §3 P1): a warm one-row step 19.9 ms, the marginal verify row 5.45 ms and one
/// draft step 1.47 ms (module pass 0.82 + band 0.64). `mtp_measure` prints the
/// numbers it actually saw so the depth rule can be re-checked against them.
#[derive(Debug, Clone, Copy)]
pub struct RoundCost {
    /// The verify's first row: one unassisted step's cost.
    pub step_ns: f64,
    /// Each verify row after the first.
    pub row_ns: f64,
    /// Each draft step: the module pass and its band rendezvous.
    pub draft_ns: f64,
}

impl RoundCost {
    /// The measured defaults above.
    pub const MEASURED: RoundCost = RoundCost {
        step_ns: 19_900_000.0,
        row_ns: 5_450_000.0,
        draft_ns: 1_470_000.0,
    };

    /// Nanoseconds one `drafts`-draft round costs: the verify's rows and the
    /// drafts that were proposed for it.
    pub fn round_ns(&self, drafts: u32) -> f64 {
        assert!(drafts >= 1, "a round drafts at least one id");
        assert!(
            self.step_ns > 0.0 && self.row_ns >= 0.0 && self.draft_ns >= 0.0,
            "a cost is not negative"
        );
        self.step_ns + f64::from(drafts) * (self.row_ns + self.draft_ns)
    }
}

/// The rolling acceptance of one request's draft head, and the rule that picks
/// the round's draft depth `k` from it.
///
/// **Why per request and rolling.** Acceptance is a property of the text: code
/// and boilerplate accept at ~1.0, prose at 0.5-0.8, and it moves within one
/// conversation. The depth that minimises the per-token wall is a function of
/// that acceptance and of the round's own cost, so it moves with it — a fixed
/// `k` pays the marginal row on rounds that cannot fill it and leaves ids on the
/// table where the head is right.
///
/// **The estimator.** Per draft index: `alpha_i` is the probability draft `i`
/// stands, from a beta(prior, prior) posterior over the rounds that actually
/// compared it — a round compares index `i` only when every earlier draft stood,
/// so an untested index is not evidence against itself. The prior is 0.5 with a
/// weight of two trials, so one round cannot swing the depth and three can.
///
/// **The rule.** Enumerate `k` in `1..=k_max` and take the smallest `k` whose
/// expected wall per emitted token `round_ns(k) / (1 + sum_{i<k} alpha_i)` is
/// least. The expectation is the per-index one (the chain's acceptance decays),
/// not `p^i`.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveDepth {
    /// Hits and trials per draft index, `0..k_max`.
    hits: [f64; 4],
    trials: [f64; 4],
    /// The deepest round the model was opened for (`mtp_rows_max - 1`).
    k_max: u32,
}

impl AdaptiveDepth {
    /// The prior's weight in trials and its mean: two trials at 0.5.
    const PRIOR_TRIALS: f64 = 2.0;
    const PRIOR_ALPHA: f64 = 0.5;

    /// A fresh request's tracker: no evidence yet, prior 0.5 at every index.
    pub fn new(k_max: u32) -> AdaptiveDepth {
        assert!((1..=4).contains(&k_max), "a depth of 1..=4");
        AdaptiveDepth {
            hits: [0.0; 4],
            trials: [0.0; 4],
            k_max,
        }
    }

    /// The deepest round the tracker may pick.
    pub fn k_max(&self) -> u32 {
        self.k_max
    }

    /// Records one round: `drafted` of `drafts.len()` drafts stood. Index `i`
    /// was compared when `i <= drafted`, so the first failing draft is a trial
    /// that missed and the indices past it are untouched.
    pub fn observe(&mut self, drafts: usize, drafted: u32) {
        assert!(drafts >= 1 && drafts <= self.k_max as usize);
        assert!(drafted as usize <= drafts);
        let tested = (drafted as usize + 1).min(drafts);
        for index in 0..tested {
            self.trials[index] += 1.0;
            if index < drafted as usize {
                self.hits[index] += 1.0;
            }
        }
    }

    /// The posterior acceptance of draft index `index`.
    pub fn alpha(&self, index: usize) -> f64 {
        assert!(index < self.k_max as usize);
        let alpha = (Self::PRIOR_TRIALS * Self::PRIOR_ALPHA + self.hits[index])
            / (Self::PRIOR_TRIALS + self.trials[index]);
        assert!(alpha.is_finite() && (0.0..=1.0).contains(&alpha));
        alpha
    }

    /// The expected ids a `drafts`-draft round emits: `1 + sum_{i<drafts} alpha_i`.
    pub fn expected_tokens(&self, drafts: u32) -> f64 {
        assert!(drafts >= 1 && drafts <= self.k_max);
        (0..drafts as usize)
            .map(|index| self.alpha(index))
            .sum::<f64>()
            + 1.0
    }

    /// The round depth that minimises expected wall per emitted token.
    pub fn depth(&self, cost: &RoundCost) -> u32 {
        let mut best = 1u32;
        let mut best_ns = cost.round_ns(1) / self.expected_tokens(1);
        for drafts in 2..=self.k_max {
            let per_token = cost.round_ns(drafts) / self.expected_tokens(drafts);
            if per_token < best_ns {
                best = drafts;
                best_ns = per_token;
            }
        }
        assert!(best >= 1 && best <= self.k_max);
        assert!(best_ns > 0.0);
        best
    }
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

    /// The measured round cost divided by the expected ids, in milliseconds.
    fn ms_per_token(tracker: &AdaptiveDepth, drafts: u32) -> f64 {
        RoundCost::MEASURED.round_ns(drafts) / tracker.expected_tokens(drafts) / 1e6
    }

    /// A tracker whose posterior sits at `alphas[index]` over a hundred trials.
    fn tracker_with(alphas: &[f64]) -> AdaptiveDepth {
        let mut tracker = AdaptiveDepth::new(u32::try_from(alphas.len()).expect("a depth"));
        for (index, alpha) in alphas.iter().enumerate() {
            let trials = 100.0;
            tracker.trials[index] = trials;
            let prior = AdaptiveDepth::PRIOR_TRIALS * AdaptiveDepth::PRIOR_ALPHA;
            tracker.hits[index] = alpha * (trials + AdaptiveDepth::PRIOR_TRIALS) - prior;
            assert!((tracker.alpha(index) - alpha).abs() < 1e-12);
        }
        tracker
    }

    #[test]
    fn the_depth_rule_reproduces_the_plans_break_even_table() {
        // The plan's numbers (`PLAN-beat-basalt-2026-12-18.md` §3 P1.2) with the
        // measured cost: at alpha 0.77/0.50 `k = 2` is the cheapest round, and
        // at a head that is right every time the depth is the maximum.
        let prose = tracker_with(&[0.77, 0.50, 0.25]);
        assert_eq!(prose.depth(&RoundCost::MEASURED), 2);
        assert!(
            ms_per_token(&prose, 2) < ms_per_token(&prose, 1)
                && ms_per_token(&prose, 2) < ms_per_token(&prose, 3)
        );
        // 16.3 ms/token is the plan's figure for that row; the rule's cost agrees
        // to the tenth.
        assert!((ms_per_token(&prose, 2) - 14.9).abs() < 0.5);
        let perfect = tracker_with(&[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(perfect.depth(&RoundCost::MEASURED), 4);
        // A head that never stands is a one-draft round: the marginal row costs
        // more than an id the head cannot produce.
        let fruitless = tracker_with(&[0.05, 0.05, 0.05]);
        assert_eq!(fruitless.depth(&RoundCost::MEASURED), 1);
    }

    #[test]
    fn a_round_only_counts_the_draft_indices_it_compared() {
        let mut tracker = AdaptiveDepth::new(3);
        // Three drafts proposed, none stood: index 0 is a miss, indices 1 and 2
        // were never compared and keep the prior.
        tracker.observe(3, 0);
        assert!((tracker.alpha(0) - (1.0 / 3.0)).abs() < 1e-12);
        assert_eq!(tracker.alpha(1), 0.5);
        assert_eq!(tracker.alpha(2), 0.5);
        // A round where one draft stood compares index 1 as a miss.
        tracker.observe(3, 1);
        assert!((tracker.alpha(0) - 0.5).abs() < 1e-12);
        assert!((tracker.alpha(1) - (1.0 / 3.0)).abs() < 1e-12);
        assert_eq!(tracker.alpha(2), 0.5);
        // Eight rounds where every draft stood: all three are hits, and the
        // index no round has missed (two) keeps the best posterior while the one
        // with a miss on record (one) keeps the worst.
        for _ in 0..8 {
            tracker.observe(3, 3);
        }
        assert!((tracker.alpha(0) - 10.0 / 12.0).abs() < 1e-12);
        assert!((tracker.alpha(1) - 9.0 / 11.0).abs() < 1e-12);
        assert!((tracker.alpha(2) - 9.0 / 10.0).abs() < 1e-12);
        assert!(tracker.alpha(1) < tracker.alpha(0) && tracker.alpha(0) < tracker.alpha(2));
    }

    #[test]
    fn the_depth_never_costs_more_per_token_than_one_draft() {
        // A flat acceptance sweep: the rule picks the minimum over `1..=k_max`,
        // so it can never be worse than the shallowest round at the same
        // acceptance, nor than the deepest.
        for step in 0..=10u32 {
            let p = f64::from(step) / 10.0;
            let tracker = tracker_with(&[p, p, p, p]);
            let chosen = tracker.depth(&RoundCost::MEASURED);
            assert!((1..=4).contains(&chosen));
            assert!(
                ms_per_token(&tracker, chosen) <= ms_per_token(&tracker, 1) + 1e-12,
                "alpha {p}: depth {chosen} is worse than one draft"
            );
            assert!(ms_per_token(&tracker, chosen) <= ms_per_token(&tracker, 4) + 1e-12);
            // The break-even is where extending stops paying: 0.5 accepts to
            // depth 4, 0.2 stays at one draft.
            if p <= 0.2 {
                assert_eq!(chosen, 1, "alpha {p} cannot fill a round");
            } else if p >= 0.5 {
                assert_eq!(chosen, 4, "alpha {p} fills every row");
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
