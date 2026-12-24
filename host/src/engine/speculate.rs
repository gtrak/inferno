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

/// What one speculative round costs on this box, in nanoseconds: the round's
/// fixed cost, the verify rows it adds, and the drafts it proposes.
///
/// **Fitted from a bracketed window, on the verify path.** A round of `k` drafts
/// verifies `k + 1` rows; the window (`w9-mtp4-adaptive-refit-2026-12-18.md` §2)
/// ran `k = 0, 1, 2, 3` and `k = 0` again on prompts A and B inside one lock
/// acquisition, and the model is the fit to that window's verify walls. Three
/// things are different from the constant-per-row model MTP-3 shipped:
///
/// * **The round's fixed cost is fitted, not the unassisted step.** `fixed_ns`
///   is the verify forward's first row plus the round's own host work (the id
///   broadcast, the position read, the restore, the stream wait): the window
///   reads 31.4 ms on A and 52.0 ms on B against an unassisted step of 30.0 and
///   38.1 — the fixed cost of a round is the step *plus* 1.3-13 ms, and it is
///   what makes a deeper round worth paying.
/// * **The row cost is the verify's, not the step's.** The unassisted `k = 0`
///   forward is not the verify's first row (a one-row forward pays every row's
///   expert fetch exposed), so it is not in the fit.
/// * **The per-row cost falls with the row index** (`row_decay`), it does not
///   grow: the window's verify walls are 43.50 / 57.63 / 61.85 ms at 2 / 3 / 4
///   rows on A (deltas 14.13 then 4.22) and 60.60 / 72.80 / 87.87 on B (12.20
///   then 15.07), a pooled first row of 13.2 ms and a pooled ratio of 0.73. The
///   prediction that a marginal row gets *dearer* as rows are added is not what
///   the chain measured: the distinct expert slabs an extra row routes to are a
///   union that saturates (W9-ROW: 231 distinct at 2 rows, 388 at 4). The
///   warm verify harness does rise above five rows (W9-ROWBOUND: 6.2-8.1 ms at
///   6..9 rows against 4.6-6.4 at 2..5), which this model does not carry: the
///   decay is a fit to rows 2..4, the range the adaptive arm runs in.
#[derive(Debug, Clone, Copy)]
pub struct RoundCost {
    /// The round's own fixed cost: the verify's first row and the host round
    /// trip.
    pub fixed_ns: f64,
    /// The first added verify row (rows 1 -> 2).
    pub row_ns: f64,
    /// Each further row's price relative to the one before it: `1.0` is a
    /// constant per-row cost, `> 1` a growing one.
    pub row_decay: f64,
    /// Each draft step after the round's first: a sampling step (module pass +
    /// band rendezvous).
    pub draft_ns: f64,
    /// The round's first draft step, which samples nothing (`draft_advance`).
    pub advance_ns: f64,
}

impl RoundCost {
    /// The bracketed window's fit (task note `w9-mtp4-adaptive-refit-2026-12-18.md`
    /// §2, `/tmp/mtp4-w2`): `fixed` 41.7 ms (A 31.4, B 52.0), first row 13.2 ms,
    /// decay 0.73, sampling step 1.46 ms, advance 0.87 ms.
    pub const MEASURED: RoundCost = RoundCost {
        fixed_ns: 41_700_000.0,
        row_ns: 13_200_000.0,
        row_decay: 0.73,
        draft_ns: 1_460_000.0,
        advance_ns: 870_000.0,
    };

    /// The served round cost: the fit to the W15-SERVED fixed-depth walls on the
    /// production stack (`.agents/tasks/w15-served-2026-12-20.md` §3, and the
    /// fixed-k increments of `.agents/tasks/w13-kdepth-2026-12-19.md` §3).
    ///
    /// Three things are different from [`Self::MEASURED`], and the served fit is
    /// what the depth rule has to agree with:
    ///
    /// * **The round's fixed cost is ~20 ms**, not 41.7: W15-SERVED reads
    ///   `R(k) = 19.89 + 7.699k` on A, `19.96 + 7.781k` on B and
    ///   `22.09 + 8.582k` on structured — a round's zero-depth intercept is the
    ///   unassisted step's 18.7-19.7 ms plus ~1 ms of host work.
    /// * **Each added depth costs a flat ~7.8 ms**, not 13.2 ms decaying ×0.73:
    ///   the served marginal is 6.6-8.4 ms all-in (draft 1.4-1.5 + verify row
    ///   5.3-6.8) and it does *not* fall with depth (it rises at k=4→8).
    /// * **The draft step and advance are the served ones**: the draft counter
    ///   fits `D(k) = 0.96 + 1.412k` on A/B (`1.05 + 1.492k` structured) against
    ///   the recorded 0.87 + 1.46k.
    ///
    /// The fields below give `round_ns(k) = 20.86 + 7.74k` ms: `added_rows_ns`
    /// over `k + 1` rows adds `6.30k` ms, the `k` sampling steps `1.44k` ms and
    /// the advance `0.96` ms sit on the 19.9 ms fixed cost. Against the sweeps'
    /// `R(2)/R(1) = 1.228-1.268` this reads 1.271; the fit's 1.194 is the model
    /// that made a second draft look cheap.
    pub const SERVED: RoundCost = RoundCost {
        fixed_ns: 19_900_000.0,
        row_ns: 6_300_000.0,
        row_decay: 1.0,
        draft_ns: 1_440_000.0,
        advance_ns: 960_000.0,
    };

    /// The round cost on today's stack: the W19 served window's walls
    /// (`.agents/tasks/w19-a2warm-2026-12-20.md` §6), after the rows-forward
    /// lanes cut the marginal verify row from 6.3 ms to ~3.3-4.3 ms.
    ///
    /// The served window measures `R(k=1) = 23.8 / 23.6 ms` and `R(k=2) =
    /// 27.9 / 27.4 ms` on prompts A / B (`R2/R1 = 1.175`) and `26.5 / 31.8 ms`
    /// on the structured prompt (`R2/R1 = 1.20`), i.e. a round intercept near
    /// 20 ms and a flat ~4.4-5.3 ms per added depth (draft 1.15 ms + row
    /// 3.3-4.3 ms). [`Self::SERVED`] still carries the W15 walls (a 7.74 ms
    /// marginal) and is what [`AdaptiveDepth`]'s chain-product rule was
    /// calibrated on (the served 1/2-draft traces), so that rule keeps using
    /// it; the newer fit is what compares **depths at different window sizes**
    /// (the escalation ladder and the suffix-lookup window), where only the
    /// ratio between depths matters.
    pub const CURRENT: RoundCost = RoundCost {
        fixed_ns: 19_600_000.0,
        row_ns: 3_700_000.0,
        row_decay: 1.0,
        draft_ns: 1_150_000.0,
        advance_ns: 700_000.0,
    };

    /// Nanoseconds the verify forward over `rows` rows costs (the round's fixed
    /// cost is its first row, so the added rows are 2..=rows).
    pub fn added_rows_ns(&self, rows: u32) -> f64 {
        let mut total = 0.0;
        let mut row = self.row_ns;
        for _ in 1..rows {
            assert!(row > 0.0, "an added verify row must cost something");
            total += row;
            row *= self.row_decay;
        }
        total
    }

    /// Nanoseconds one `drafts`-draft round costs: the round's fixed cost, the
    /// `drafts` verify rows it adds, its module-only first draft step and its
    /// `drafts` sampling steps.
    pub fn round_ns(&self, drafts: u32) -> f64 {
        assert!(drafts >= 1, "a round drafts at least one id");
        assert!(
            self.fixed_ns > 0.0 && self.row_ns > 0.0 && self.row_decay > 0.0,
            "a cost is not negative"
        );
        assert!(self.draft_ns >= 0.0 && self.advance_ns >= 0.0);
        self.fixed_ns
            + self.added_rows_ns(drafts + 1)
            + self.advance_ns
            + f64::from(drafts) * self.draft_ns
    }
}

/// The rolling per-position acceptance of one request's draft head, and the
/// rule that picks the round's draft depth `k` from it.
///
/// **What the rule is.** Draft position `i` (`0..k_max`) is compared only in a
/// round that reaches it and every earlier draft stood, so its acceptance is
/// conditional: `p_i = P(draft i stands | drafts 0..i stood)`. A `k`-draft
/// round therefore emits `E[T(k)] = 1 + p_0 + p_0 p_1 + ...` ids, and the
/// round's wall is `R(k) = fixed + marginal · k` — its first verify row, host
/// work and draft advance plus one added verify row and one draft step per
/// draft. The depth is the **arg-max of `E[T(k)] / R(k)`** over `1..=cap`.
///
/// **The estimator: a decayed count with a prior, aged every round.**
/// `tested[i]` and `accepted[i]` decay by [`Self::DECAY`] on *every* observed
/// round — the positions the round compared as much as the ones it did not —
/// and the compared ones gain 1.0. `p_i` is
/// `(accepted_i + prior_i · PRIOR_WEIGHT) / (tested_i + PRIOR_WEIGHT)`, so:
///
/// * a position the policy stops reaching **relaxes toward its prior** instead
///   of freezing at its last observation (the latch the trunk's per-index EMA
///   had: one miss at index 1 set it to 0.536 and, because the rule then stayed
///   at k = 1 forever, the index was never compared again and the estimate
///   never recovered — W21-DRAFTERROOT);
/// * the prior is the pooled measured acceptance of the MTP head's draft
///   positions (`.agents/tasks/w21-mtpwindow-2026-12-24.md` §2.1: conv
///   .739/.629/…, prose .633/.582/…, struct .872/.756/…; served A .75/.80, B
///   1.0): 0.75 for the first draft, 0.65 for each later one, worth
///   [`Self::PRIOR_WEIGHT`] observations — so one round moves an estimate but
///   cannot decide it;
/// * a depth is never remembered by its best round. The trunk's realized-ids
///   table kept the *most* ids any round at depth `d` ever emitted, so one
///   lucky full round enshrined `d` (fixture conv under `INFERNO_HYPER_HC8=down`
///   ran 1,986 of 3,252 rounds at k = 3 while that depth's own rate was
///   below the off arm's k = 1).
///
/// **The price is measured, not fitted.** The one thing that is not a constant
/// across today's cells is the marginal draft: 4.9 ms on a greedy served round
/// (A: 22.97 ms at k = 1, 28.55 ms at mean depth 2.125), 7.4–8.7 ms on the
/// sampled fixtures (a 1 MB logits row a verified position) and on struct at
/// 7 k context. So the tracker learns it: on a round whose depth differs from
/// the last observed round's, `(wall − last_wall) / (depth − last_depth)` is an
/// observation of the marginal (an EMA of it), and `fixed` follows from the
/// last round's own wall. A tracker that has not changed depth yet prices with
/// [`RoundCost::CURRENT`]'s shape (20.3 ms fixed, 4.85 ms marginal).
///
/// **Per prompt, not per request.** A prompt's text statistics do not change
/// between two requests of it, so the decayed per-position counts and the
/// learned price carry across requests of the same prompt through
/// [`LadderSeed`] (the engine's prompt-scoped memory); a different prompt
/// starts from the priors.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveDepth {
    /// Decayed comparisons of each draft position, `0..k_max`.
    tested: [f64; crate::engine::mtp::MTP_K_MAX],
    /// Decayed acceptances of each draft position.
    accepted: [f64; crate::engine::mtp::MTP_K_MAX],
    /// The deepest round the model was opened for (`mtp_rows_max - 1`).
    k_max: u32,
    /// The last observed round's depth and wall (verify plus drafts, ns).
    last: Option<(u32, f64)>,
    /// The round's wall at depth zero: its first verify row, the host work and
    /// the draft advance, in nanoseconds.
    fixed_ns: f64,
    /// One more draft's wall: an added verify row and a draft step, in
    /// nanoseconds.
    marginal_ns: f64,
}

impl AdaptiveDepth {
    /// The prior acceptance of each draft position — the pooled measured
    /// acceptance of the MTP head's positions (W21-MTPWINDOW §2.1, served A/B):
    /// the first draft stands ~0.75 of the time and each later one ~0.65.
    const PRIOR_ACCEPTANCE: [f64; crate::engine::mtp::MTP_K_MAX] =
        [0.75, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65];
    /// How many observations the prior is worth: one round moves an estimate by
    /// at most a third of the gap, and a position nothing has compared reads
    /// its prior.
    const PRIOR_WEIGHT: f64 = 2.0;
    /// What one observed round ages every position's evidence by: a ten-round
    /// memory, so the estimate follows the text within a request and an index
    /// the policy stops reaching relaxes toward its prior.
    const DECAY: f64 = 0.9;
    /// The bounds a measured marginal is clamped to: below a millisecond no
    /// round step is that cheap, and above 40 ms an added draft costs more than
    /// two unassisted steps on this box.
    const MARGINAL_FLOOR_NS: f64 = 1_000_000.0;
    const MARGINAL_CEILING_NS: f64 = 40_000_000.0;
    /// What one depth transition moves the measured marginal by.
    const MARGINAL_RATE: f64 = 0.25;

    /// A fresh tracker: no evidence yet, so every position reads its prior and
    /// the round is priced at [`RoundCost::CURRENT`]'s shape.
    pub fn new(k_max: u32) -> AdaptiveDepth {
        assert!(
            (1..=crate::engine::mtp::MTP_K_MAX as u32).contains(&k_max),
            "a depth of 1..=MTP_K_MAX"
        );
        let cost = RoundCost::CURRENT;
        AdaptiveDepth {
            tested: [0.0; crate::engine::mtp::MTP_K_MAX],
            accepted: [0.0; crate::engine::mtp::MTP_K_MAX],
            k_max,
            last: None,
            fixed_ns: cost.fixed_ns + cost.advance_ns,
            marginal_ns: cost.row_ns + cost.draft_ns,
        }
    }

    /// The deepest round the tracker may pick.
    pub fn k_max(&self) -> u32 {
        self.k_max
    }

    /// Records one round: `drafted` of `drafts.len()` drafts stood, and the
    /// round's wall was `wall_ns` (its verify forward plus its draft chain;
    /// zero when the caller did not measure one).
    ///
    /// Position `i` was compared when `i <= drafted`, so the first draft that
    /// did not stand is a miss and the positions past it are untouched; every
    /// position ages one round toward its prior.
    pub fn observe(&mut self, drafts: usize, drafted: u32, wall_ns: u64) {
        assert!(drafts >= 1 && drafts <= self.k_max as usize);
        assert!(drafted as usize <= drafts);
        for index in 0..self.k_max as usize {
            self.tested[index] *= Self::DECAY;
            self.accepted[index] *= Self::DECAY;
        }
        let compared = (drafted as usize + 1).min(drafts);
        for index in 0..compared {
            assert!(index < self.tested.len());
            self.tested[index] += 1.0;
            if index < drafted as usize {
                self.accepted[index] += 1.0;
            }
        }
        self.observe_cost(drafts, wall_ns);
    }

    /// One round's wall prices the marginal draft from the depth transition it
    /// made, when it made one: a round at the same depth as the last says
    /// nothing about the marginal, and a round with no measured wall says
    /// nothing at all.
    ///
    /// **A round far off the model is not a price observation.** The first
    /// round of a fresh sequence measured 514 ms against a 30 ms model (cold
    /// expert fetches and a cold draft module): one such wall drove `fixed` to
    /// 504 ms and the marginal to the 40 ms ceiling, which locked the policy at
    /// k = 1 for the rest of the prompt. A wall outside a factor of three of the
    /// model (either way: a suspiciously cheap round is not a price either) is
    /// skipped, so an outlier leaves the price as it found it.
    fn observe_cost(&mut self, drafts: usize, wall_ns: u64) {
        if wall_ns == 0 {
            return;
        }
        let depth = drafts as u32;
        let wall = wall_ns as f64;
        let modelled = self.round_ns(depth);
        if !(modelled * 0.5..=modelled * 3.0).contains(&wall) {
            return;
        }
        if let Some((last_depth, last_wall)) = self.last {
            if last_depth != depth && last_wall > 0.0 {
                let slope = (wall - last_wall) / (f64::from(depth) - f64::from(last_depth));
                let clamped = slope.clamp(Self::MARGINAL_FLOOR_NS, Self::MARGINAL_CEILING_NS);
                self.marginal_ns =
                    (1.0 - Self::MARGINAL_RATE) * self.marginal_ns + Self::MARGINAL_RATE * clamped;
                assert!(
                    self.marginal_ns >= Self::MARGINAL_FLOOR_NS
                        && self.marginal_ns <= Self::MARGINAL_CEILING_NS,
                    "the measured marginal stays a positive round step"
                );
            }
        }
        self.fixed_ns = (wall - self.marginal_ns * f64::from(depth)).max(0.0);
        self.last = Some((depth, wall));
    }

    /// The acceptance of draft position `index`: its decayed acceptances over
    /// its decayed comparisons, with the prior worth [`Self::PRIOR_WEIGHT`]
    /// observations.
    pub fn position_acceptance(&self, index: usize) -> f64 {
        assert!(index < self.k_max as usize);
        let prior = Self::PRIOR_ACCEPTANCE[index];
        let accepted = self.accepted[index];
        let tested = self.tested[index];
        assert!(
            accepted >= 0.0 && tested >= 0.0 && accepted <= tested + 1e-9,
            "a position's acceptances are among its comparisons"
        );
        let p = (accepted + prior * Self::PRIOR_WEIGHT) / (tested + Self::PRIOR_WEIGHT);
        assert!(p.is_finite() && (0.0..=1.0).contains(&p));
        p
    }

    /// The expected ids a `drafts`-draft round emits: `1` for the round's own
    /// id plus, for each draft, the probability that every draft up to it stood
    /// — `1 + p_0 + p_0 p_1 + ...` (the chain product, because `p_i` is
    /// conditional on the drafts before it).
    pub fn expected_tokens(&self, drafts: u32) -> f64 {
        assert!(drafts >= 1 && drafts <= self.k_max);
        let mut total = 1.0;
        let mut reach = 1.0;
        for index in 0..drafts as usize {
            reach *= self.position_acceptance(index);
            total += reach;
        }
        assert!(total >= 1.0 && total <= f64::from(drafts) + 1.0);
        total
    }

    /// The round's wall at `drafts` drafts: the fixed part and the measured
    /// marginal draft.
    pub fn round_ns(&self, drafts: u32) -> f64 {
        assert!(drafts >= 1, "a round drafts at least one id");
        assert!(self.fixed_ns >= 0.0 && self.marginal_ns > 0.0);
        self.fixed_ns + self.marginal_ns * f64::from(drafts)
    }

    /// The measured marginal draft, in nanoseconds.
    pub fn marginal_ns(&self) -> f64 {
        self.marginal_ns
    }

    /// The round depth that minimises expected wall per emitted token over
    /// `1..=cap`, from the measured per-position acceptance and the measured
    /// round price.
    pub fn planned_depth(&self, max_drafts: u32) -> u32 {
        let cap = max_drafts.min(self.k_max);
        assert!(cap >= 1, "a round drafts at least one id");
        let mut best = 1u32;
        let mut best_rate = self.expected_tokens(1) / self.round_ns(1);
        assert!(best_rate > 0.0);
        for drafts in 2..=cap {
            let rate = self.expected_tokens(drafts) / self.round_ns(drafts);
            if rate > best_rate {
                best = drafts;
                best_rate = rate;
            }
        }
        assert!(best >= 1 && best <= cap);
        best
    }

    /// The measured per-position acceptance and the prompt's round price, for
    /// the engine's prompt-scoped memory. The price carries with the prompt for
    /// the same reason the acceptance does: both are properties of the text.
    pub fn ladder_seed(&self) -> LadderSeed {
        LadderSeed {
            tested: self.tested,
            accepted: self.accepted,
            fixed_ns: self.fixed_ns,
            marginal_ns: self.marginal_ns,
        }
    }

    /// The same tracker seeded with another request's evidence for the same
    /// prompt: its per-position acceptance and the round price it measured.
    pub fn with_ladder_seed(mut self, seed: LadderSeed) -> Self {
        self.tested = seed.tested;
        self.accepted = seed.accepted;
        if seed.marginal_ns > 0.0 {
            self.fixed_ns = seed.fixed_ns;
            self.marginal_ns = seed.marginal_ns;
        }
        self
    }
}

/// The per-position evidence and the round price the depth policy keeps across
/// requests of one prompt ([`AdaptiveDepth::ladder_seed`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LadderSeed {
    tested: [f64; crate::engine::mtp::MTP_K_MAX],
    accepted: [f64; crate::engine::mtp::MTP_K_MAX],
    fixed_ns: f64,
    marginal_ns: f64,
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

    /// A tracker whose measured acceptance sits at `positions[i]`: the
    /// tracker's own state, set directly — the rule is a function of the
    /// estimates, not of how they were reached. Each position is given the same
    /// `ROUNDS` comparisons so the prior's weight is a known fraction.
    fn tracker_with(positions: &[f64]) -> AdaptiveDepth {
        const ROUNDS: f64 = 100.0;
        let mut tracker = AdaptiveDepth::new(u32::try_from(positions.len()).expect("a depth"));
        for (index, p) in positions.iter().enumerate() {
            assert!((0.0..=1.0).contains(p));
            tracker.tested[index] = ROUNDS;
            tracker.accepted[index] = ROUNDS * p;
            let got = tracker.position_acceptance(index);
            let want = (ROUNDS * p + AdaptiveDepth::PRIOR_ACCEPTANCE[index] * 2.0) / (ROUNDS + 2.0);
            assert!(
                (got - want).abs() < 1e-12,
                "position {index}: {got} vs {want}"
            );
        }
        tracker
    }

    #[test]
    fn expected_tokens_is_the_chain_product() {
        // `p_i` is conditional on the drafts before it, so the probability a
        // draft i is reached *and* stands is the product. A head that is right
        // every time is k + 1 ids; a flat 0.5 gives 1 + .5 + .25 + ...; a head
        // whose third draft never stands is 1 + 1 + 1 + 0 = 3 for k = 3 and k = 4.
        let perfect = tracker_with(&[1.0, 1.0, 1.0, 1.0]);
        assert!(perfect.expected_tokens(1) > 1.99);
        assert!((perfect.expected_tokens(4) - 5.0).abs() < 0.08);
        // The conditional reading that would be wrong: summing them reads 2.5
        // for k = 3 here, a number no round can emit.
        let cycle = tracker_with(&[1.0, 1.0, 0.0, 0.0]);
        assert!((cycle.expected_tokens(2) - 3.0).abs() < 0.02);
        assert!((cycle.expected_tokens(4) - 3.0).abs() < 0.03);
        // A never-standing first draft: the chain product cannot exceed 1 + p0.
        let fruitless = tracker_with(&[0.0, 0.0, 0.0, 0.0]);
        assert!(fruitless.expected_tokens(4) < 1.1);
    }

    #[test]
    fn the_cost_model_reproduces_the_bracketed_window_s_verify_walls() {
        // The three walls the window measured at 2, 3 and 4 rows: the model's
        // added-row increments are the pooled first row and the pooled ratio of
        // the second to the first, and a round's wall is its verify rows plus
        // its drafts.
        let cost = RoundCost::MEASURED;
        let first = cost.added_rows_ns(2) - cost.added_rows_ns(1);
        let second = cost.added_rows_ns(3) - cost.added_rows_ns(2);
        assert!((first - cost.row_ns).abs() < 1e-6);
        assert!((second - cost.row_ns * cost.row_decay).abs() < 1e-6);
        // The window's own walls: A 43.50 / 57.63 / 61.85 ms, B 60.60 / 72.80 /
        // 87.87 ms at 2 / 3 / 4 rows (pooled first row 13.2, pooled ratio 0.73).
        assert!((first / 1e6 - 13.2).abs() < 0.05, "{first}");
        assert!((second / first - 0.73).abs() < 0.01);
        // Every added row costs something up to the engine's deepest verify.
        for rows in 2..=crate::engine::mtp::MTP_K_MAX as u32 + 1 {
            assert!(cost.added_rows_ns(rows) > cost.added_rows_ns(rows - 1));
        }
        // A round is its fixed cost, its added rows and its drafts — no more,
        // no less.
        for drafts in 1..=4u32 {
            let round = cost.round_ns(drafts);
            let parts = cost.fixed_ns
                + cost.added_rows_ns(drafts + 1)
                + cost.advance_ns
                + f64::from(drafts) * cost.draft_ns;
            assert!((round - parts).abs() < 1e-6);
        }
    }

    /// The rule is the arg-max of `E[T(k)] / R(k)` over the depth bound: at a
    /// flat acceptance `p` a higher `p` never chooses a shallower depth, and the
    /// ends are the ends.
    #[test]
    fn the_depth_rule_is_the_argument_max_of_expected_ids_per_millisecond() {
        for step in 0..=10u32 {
            let p = f64::from(step) / 10.0;
            let tracker = tracker_with(&[p; crate::engine::mtp::MTP_K_MAX]);
            let chosen = tracker.planned_depth(crate::engine::mtp::MTP_K_MAX as u32);
            assert!(chosen >= 1 && chosen as usize <= crate::engine::mtp::MTP_K_MAX);
            let rate = |d: u32| tracker.expected_tokens(d) / tracker.round_ns(d);
            for other in 1..=crate::engine::mtp::MTP_K_MAX as u32 {
                assert!(
                    rate(chosen) >= rate(other) - 1e-12,
                    "p {p}: depth {chosen} is worse than {other}"
                );
            }
            if p == 0.0 {
                assert_eq!(chosen, 1, "a head that never stands cannot fill a round");
            }
        }
        // A head that stands everything: the deepest window the bound admits.
        let perfect = tracker_with(&[1.0; crate::engine::mtp::MTP_K_MAX]);
        assert_eq!(perfect.planned_depth(4), 4);
        assert_eq!(perfect.planned_depth(2), 2, "the bound caps the choice");
    }

    /// The two latches the trunk's ladder had, as gates. **A miss at position 1
    /// must not lock the depth at k = 1**: the trunk's per-index EMA moved only
    /// for the positions a round compared, so one miss at index 1 drove it to
    /// 0.536 and, because the k = 1 rule never compared index 1 again, the
    /// estimate never recovered and k = 2 was unreachable for any p1 ≤ 1.
    #[test]
    fn a_miss_at_the_second_position_does_not_lock_the_depth_at_one() {
        let mut tracker = AdaptiveDepth::new(8);
        // A head at the measured conv acceptance: p1 .74, every later ~.63.
        let p = [0.74f64, 0.63, 0.63, 0.65, 0.64, 0.60, 0.70, 0.53];
        let mut state: u64 = 0x5EED;
        let mut next = |index: usize| -> bool {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (state >> 33) as f64 / (1u64 << 31) as f64;
            u < p[index.min(p.len() - 1)]
        };
        let mut chosen_k1 = 0usize;
        let mut chosen_deep = 0usize;
        for round in 0..400 {
            let k = tracker.planned_depth(8) as usize;
            if k == 1 {
                chosen_k1 += 1;
            } else {
                chosen_deep += 1;
            }
            let mut stood = 0u32;
            for index in 0..k {
                if next(index) {
                    stood += 1;
                } else {
                    break;
                }
            }
            tracker.observe(k, stood, 34_000_000);
            assert!(round < 400);
        }
        assert!(
            chosen_deep > 100,
            "the depth must track the measured acceptance: {chosen_k1} at k=1, {chosen_deep} deeper"
        );
        // And the estimate for a position that has gone uncompared relaxes back
        // toward its prior instead of holding its last value.
        let mut tracker = AdaptiveDepth::new(4);
        for _ in 0..20 {
            tracker.observe(3, 0, 0);
        }
        let depressed = tracker.position_acceptance(0);
        assert!(
            depressed < 0.3,
            "twenty misses drive the estimate down: {depressed}"
        );
        for _ in 0..20 {
            tracker.observe(1, 1, 0);
        }
        let recovered = tracker.position_acceptance(0);
        assert!(
            recovered > 0.6,
            "the estimate follows the rounds it is compared in: {recovered}"
        );
    }

    /// **A lucky round must not enshrine a depth.** The trunk's realized-ids
    /// table kept the *most* ids any round at depth `d` ever emitted, so one
    /// full round at depth 3 kept depth 3 forever — fixture conv under
    /// `INFERNO_HYPER_HC8=down` ran 1,986 of 3,252 rounds there at a rate below
    /// the off arm's k = 1.
    #[test]
    fn one_full_round_does_not_enshrine_a_depth() {
        let mut tracker = AdaptiveDepth::new(8);
        // A round of `k` drafts at 20 ms fixed and 8 ms a draft: the sampled
        // fixture's own measured shape.
        let wall = |k: usize| 20_000_000u64 + 8_000_000 * k as u64;
        // One perfect k = 4 round, then a head at conv's measured acceptance.
        tracker.observe(4, 4, wall(4));
        assert!(
            tracker.planned_depth(8) >= 2,
            "one perfect round is one observation, not a verdict"
        );
        let p = [0.74f64, 0.63, 0.63, 0.65, 0.64, 0.60, 0.70, 0.53];
        let mut state: u64 = 0xC0FFEE;
        for _ in 0..60 {
            let k = tracker.planned_depth(8) as usize;
            let mut stood = 0u32;
            for index in 0..k {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = (state >> 33) as f64 / (1u64 << 31) as f64;
                if u < p[index] {
                    stood += 1;
                } else {
                    break;
                }
            }
            tracker.observe(k, stood, wall(k));
        }
        let chosen = tracker.planned_depth(8);
        assert!(
            chosen < 3,
            "a depth that only ever emitted its full window once must not stick: {chosen}"
        );
    }

    /// The served cost model is the fixed-depth sweep's own shape: ~20 ms fixed,
    /// a flat ~7.7 ms per added depth, and the `R2/R1` the sweep measured.
    #[test]
    fn the_served_cost_model_has_a_flat_marginal_row_and_the_served_ratios() {
        let cost = RoundCost::SERVED;
        // A flat marginal: every added row costs exactly `row_ns`.
        for rows in 2..=crate::engine::mtp::MTP_K_MAX as u32 + 1 {
            let added = cost.added_rows_ns(rows) - cost.added_rows_ns(rows - 1);
            assert!((added - cost.row_ns).abs() < 1e-6, "rows {rows}: {added}");
        }
        let first = cost.round_ns(1) / 1e6;
        let second = cost.round_ns(2) / 1e6;
        let third = cost.round_ns(3) / 1e6;
        // 20.86 + 7.74k ms; the sweep's A/B fits are 19.89-19.96 + 7.699-7.781k.
        assert!((first - 28.6).abs() < 0.2, "R(1) {first}");
        assert!((second - 36.34).abs() < 0.2, "R(2) {second}");
        assert!((third - 44.08).abs() < 0.2, "R(3) {third}");
        assert!(((second - first) - 7.74).abs() < 0.02);
        assert!(((third - second) - 7.74).abs() < 0.02);
        // The served sweep reads R2/R1 = 1.228 (B) / 1.241 (A) / 1.268
        // (structured) and R3/R2 = 1.162-1.192.
        let r21 = second / first;
        let r32 = third / second;
        assert!(r21 > 1.22 && r21 < 1.29, "R2/R1 = {r21}");
        assert!(r32 > 1.16 && r32 < 1.22, "R3/R2 = {r32}");
        // The fit it replaces reads a cheaper second draft: 1.194 and 1.124.
        assert!(second / first > RoundCost::MEASURED.round_ns(2) / RoundCost::MEASURED.round_ns(1));
    }

    /// The default price a tracker starts with is [`RoundCost::CURRENT`]'s
    /// shape: 20.3 ms at depth zero and a 4.85 ms marginal draft.
    #[test]
    fn the_default_price_is_the_current_served_round_shape() {
        let tracker = AdaptiveDepth::new(8);
        assert!((tracker.round_ns(1) / 1e6 - 25.15).abs() < 0.01);
        assert!((tracker.round_ns(2) / 1e6 - 30.0).abs() < 0.01);
        assert!(((tracker.round_ns(2) - tracker.round_ns(1)) / 1e6 - 4.85).abs() < 0.01);
    }

    /// The price is learned from the tracker's own rounds: a round at a
    /// different depth than the last prices the marginal draft, and the fixed
    /// part follows from the last round's wall.
    #[test]
    fn the_price_is_learned_from_the_rounds_depth_transitions() {
        // A greedy served round at k = 1 of 23 ms and a k = 2 round of 27.8 ms:
        // one more draft costs 4.8 ms, and a series of those transitions learns
        // it.
        let mut tracker = AdaptiveDepth::new(8);
        tracker.observe(1, 1, 23_000_000);
        assert!((tracker.round_ns(1) / 1e6 - 23.0).abs() < 0.01);
        tracker.observe(2, 2, 27_800_000);
        assert!(
            (tracker.round_ns(2) - tracker.round_ns(1)) / 1e6 > 4.5,
            "the marginal moves toward the measured slope"
        );
        for _ in 0..24 {
            tracker.observe(1, 1, 23_000_000);
            tracker.observe(2, 2, 27_800_000);
        }
        let marginal = (tracker.round_ns(2) - tracker.round_ns(1)) / 1e6;
        assert!(
            (marginal - 4.8).abs() < 0.3,
            "the greedy marginal draft: {marginal} ms"
        );
        // A sampled round at 34 ms for k = 1 and 42 ms for k = 2 learns the
        // 8 ms marginal instead: the same policy, a different measured price.
        let mut sampled = AdaptiveDepth::new(8);
        for _ in 0..24 {
            sampled.observe(1, 1, 34_000_000);
            sampled.observe(2, 2, 42_000_000);
        }
        let marginal = (sampled.round_ns(2) - sampled.round_ns(1)) / 1e6;
        assert!(
            (marginal - 8.0).abs() < 0.3,
            "the sampled marginal draft: {marginal} ms"
        );
        assert!(
            (sampled.round_ns(1) - 34_000_000.0).abs() < 1e6,
            "the fixed part follows the measured k = 1 wall"
        );
        // A round at the same depth teaches the price nothing.
        let mut steady = AdaptiveDepth::new(8);
        steady.observe(2, 2, 40_000_000);
        let before = steady.round_ns(2) - steady.round_ns(1);
        steady.observe(2, 1, 90_000_000);
        let after = steady.round_ns(2) - steady.round_ns(1);
        assert!(
            (before - after).abs() < 1e-6,
            "a same-depth round is no slope"
        );
    }

    /// A round far off the model is not a price observation: the first round of
    /// a fresh sequence measured 514 ms against a 30 ms model, and taking it
    /// drove the fixed part to 504 ms, the marginal to the ceiling and the
    /// policy to k = 1 for the rest of the prompt.
    #[test]
    fn a_cold_round_off_the_model_does_not_move_the_price() {
        let mut tracker = AdaptiveDepth::new(8);
        let before = tracker.round_ns(1);
        let before_marginal = tracker.marginal_ns();
        tracker.observe(2, 2, 514_000_000);
        assert!(
            (tracker.round_ns(1) - before).abs() < 1e-6,
            "a cold round leaves the price alone"
        );
        assert!((tracker.marginal_ns() - before_marginal).abs() < 1e-6);
        // A suspiciously cheap round is no observation either.
        tracker.observe(2, 2, 100_000);
        assert!((tracker.round_ns(1) - before).abs() < 1e-6);
        // The observation after it prices the round as usual: the outlier did
        // not become the `last` wall the next transition is measured against.
        tracker.observe(2, 2, 27_800_000);
        assert!((tracker.round_ns(2) / 1e6 - 27.8).abs() < 0.01);
        // And the depth the price implies is not crushed to k = 1: a head at
        // the served prompt A acceptance keeps a second draft.
        let mut tracker = AdaptiveDepth::new(8);
        tracker.observe(2, 2, 514_000_000);
        assert!(tracker.planned_depth(8) >= 2);
    }

    /// The per-position table decides the depth from the *measured* acceptance
    /// and price: the conv fixture's own table picks k = 2 at its sampled price,
    /// prose's picks k = 1 at its price, and a head that stands every draft
    /// climbs while the rounds stay full.
    #[test]
    fn the_depth_follows_the_measured_table_and_price() {
        /// A tracker priced at `fixed`/`marginal` ms with measured positions.
        fn tracker_at(p: &[f64], fixed_ms: f64, marginal_ms: f64) -> AdaptiveDepth {
            let mut tracker = tracker_with(p);
            tracker.fixed_ns = fixed_ms * 1e6;
            tracker.marginal_ns = marginal_ms * 1e6;
            tracker
        }
        // conv (W21-MTPWINDOW p1..p8) at its measured round: 25.7 + 7.4k ms.
        let conv = [0.739, 0.629, 0.626, 0.654, 0.643, 0.600, 0.704, 0.526];
        assert_eq!(tracker_at(&conv, 25.7, 7.4).planned_depth(8), 2);
        // prose at its measured round: 23.3 + 7.5k ms.
        let prose = [0.633, 0.582, 0.601, 0.570, 0.574, 0.429, 0.467, 0.571];
        assert_eq!(tracker_at(&prose, 23.3, 7.5).planned_depth(8), 1);
        // struct's MTP rounds at its measured round: 16.6 + 8.7k ms (its own
        // measured optimum is k = 2: 0.0746 against k = 1's 0.0740).
        let structure = [0.764, 0.811, 0.665, 0.65, 0.65, 0.65, 0.65, 0.65];
        assert_eq!(tracker_at(&structure, 16.6, 8.7).planned_depth(8), 2);
        // Served A: p1 .75, p2 p3 = 1.0, at the measured 22.6 + 4.9k ms.
        let served_a = [0.75, 1.0, 1.0, 0.65, 0.65, 0.65, 0.65, 0.65];
        assert_eq!(tracker_at(&served_a, 17.7, 4.9).planned_depth(8), 3);
        // Served B: the first two drafts stand every time; the ladder climbs
        // while the text keeps agreeing.
        let mut b = tracker_at(&[1.0; 8], 17.7, 4.9);
        let mut chosen = b.planned_depth(8);
        assert!(
            chosen >= 3,
            "a head that stands everything goes deep: {chosen}"
        );
        for _ in 0..30 {
            let k = b.planned_depth(8) as usize;
            b.observe(k, k as u32, 17_700_000 + 4_900_000 * k as u64);
            chosen = b.planned_depth(8);
        }
        assert_eq!(chosen, 8, "an all-standing head fills the window: {chosen}");
        // And the cold start is the prior's choice: k = 2 from (0.75, 0.65…).
        let fresh = AdaptiveDepth::new(8);
        assert_eq!(fresh.planned_depth(8), 2);
        assert_eq!(fresh.planned_depth(1), 1, "the bound caps the choice");
    }

    /// The seed carries the prompt's per-position evidence and price across
    /// requests of that prompt, and a fresh tracker starts from the priors.
    #[test]
    fn a_ladder_seed_carries_the_prompts_evidence_and_price() {
        let mut first = AdaptiveDepth::new(8);
        for _ in 0..8 {
            first.observe(3, 3, 34_000_000);
        }
        let seed = first.ladder_seed();
        let second = AdaptiveDepth::new(8).with_ladder_seed(seed);
        assert!((second.position_acceptance(1) - first.position_acceptance(1)).abs() < 1e-12);
        assert!((second.round_ns(3) - first.round_ns(3)).abs() < 1e-6);
        assert!(
            second.position_acceptance(1) > 0.7,
            "the standing rounds carried"
        );
        // A fresh tracker reads the prior, not the seeded estimate.
        let fresh = AdaptiveDepth::new(8);
        assert!((fresh.position_acceptance(1) - 0.65).abs() < 1e-12);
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
