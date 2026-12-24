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
/// **The estimator is a rolling mean with a four-round memory.** Per draft index,
/// `alpha_i` is an exponential moving average of that index's acceptances over
/// the rounds that actually compared it (rate 0.25): a round compares index `i`
/// only when every earlier draft stood, so an untested index is not evidence
/// against itself, and an index never compared keeps its prior. Index 0 starts
/// at 0.5; later indices start at the **measured chain prior**, 0.714 — the
/// pooled conditional acceptance of a second draft over the served fixed-k
/// sweep's k=2/3/4 arms (`p2 = .750/.875/.545/.833/.714/.778/.667/.667/.750`,
/// W15-SERVED §2). The prior is what lets the served cost ask for a second
/// draft as soon as the first one stands on text the sweep measured the chain at
/// ~0.72, without starting every prompt deeper than 1. `mtp_measure` reports
/// the cumulative conditional α̂ beside it.
///
/// **Why a rolling mean and not a cumulative posterior.** MTP-4 measured prompt
/// A with the two: a cumulative beta posterior that counts every round equally
/// let the 18 warm-up rounds — where the draft chain is still finding the text's
/// cycle — hold `alpha_0` at 0.54 while the last 30 rounds were accepting 0.76,
/// and the rule sat at k = 1 (34.1 tok/s) against k = 2's 51.5. The acceptance
/// the rule is deciding about is the next round's, so it is the recent one.
///
/// **The rule.** Enumerate `k` in `1..=k_max` and take the smallest `k` whose
/// expected wall per emitted token, `round_ns(k) / expected_tokens(k)`, is
/// least.
///
/// **The expectation is the chain product.** `alpha_i` is conditional on the
/// drafts before it having stood, so the probability that draft `i` is reached
/// *and* stands is `alpha_0 * ... * alpha_i` and the expected ids a `k`-draft
/// round emits is `1 + alpha_0 + alpha_0*alpha_1 + ...`. Summing the conditional
/// probabilities instead counts a draft that a round only reaches one time in
/// three as if it paid on every round: on prompt B that read a 2.13-id round as
/// 2.77 and made the depth rule pick one draft deeper than the wall allowed.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveDepth {
    /// The rolling acceptance of each draft index, `0..k_max`: the per-index
    /// prior ([`Self::PRIOR_ALPHA`]) until the index is compared.
    alpha: [f64; crate::engine::mtp::MTP_K_MAX],
    /// Realized comparisons and acceptances at each draft index. Unlike the
    /// rolling `alpha` used by the served 1/2-draft base rule, these counts
    /// drive the deep ladder: a late position's own acceptance is not replaced
    /// by one early miss or by a depth's average emitted ids.
    position_tested: [u32; crate::engine::mtp::MTP_K_MAX],
    position_accepted: [u32; crate::engine::mtp::MTP_K_MAX],
    /// The deepest round the model was opened for (`mtp_rows_max - 1`).
    k_max: u32,
    /// The most ids a round at each draft depth has emitted (`1 + drafted`):
    /// index `depth - 1`. `measured` says whether the depth has run at all.
    /// The chain product predicts a round from per-index acceptances that
    /// assume the positions are independent; a depth's own realized ids are
    /// what the escalation ladder compares against.
    realized: [f64; crate::engine::mtp::MTP_K_MAX],
    measured: [bool; crate::engine::mtp::MTP_K_MAX],
    /// Whether every draft of the last observed round stood.
    last_full: bool,
}

impl AdaptiveDepth {
    /// The prior each index starts at, and the rate a round's acceptance moves
    /// the rolling mean by: a four-round memory.
    ///
    /// **Why 0.25 and not 0.1.** Prompt A's warm-up (the prompt's own tail
    /// positions) accepts at ~0.3 and the burst at 0.77: a ten-round memory takes
    /// 15-20 rounds to climb across the rule's 0.63 threshold for a second draft,
    /// which is most of a 64-id burst spent at k = 1 (measured 19:15, 21 of 31
    /// rounds at k = 1, 32.9 tok/s against 51.5). Four rounds climbs in five.
    ///
    /// **The measured chain prior: index 0 at 0.5, later indices at 0.714.**
    /// The served fixed-k sweep measures a second draft's conditional acceptance
    /// at `p2 = .750/.875/.545/.833/.714/.778/.667/.667/.750` across the k=2/3/4
    /// arms (mean 0.73). With the served cost (`R2/R1 = 1.271`, so a second draft
    /// needs `a0*a1 > 0.2706*(1+a0)`) the window that preserves prompt A's
    /// measured trace and turns prompt B to k=2 after its first stand is narrow
    /// and exact:
    ///
    /// * **A's measured trace** (W15-CHOOSER window: `M,M,A,A,A` at k=1 —
    ///   `r = 0,0,1,1,1` — then five k=2 rounds that stand both drafts) reaches
    ///   `a0 = 0.59570` after its fourth round; staying at k=1 for round 5 needs
    ///   `a1 ≤ 0.2706*(1+0.59570)/0.59570 = 0.7249`. A prior of 0.73 is 0.005
    ///   over that bound and turned A one round early (4 k=1 + 6 k=2, 75.8 tok/s
    ///   against 79.3) — the first W15-CHOOSER window measured it.
    /// * **B after its first standing draft** is at `a0 = 0.625`; turning k=2
    ///   there needs `a1 > 0.2706*1.625/0.625 = 0.7036`. With the prior in the
    ///   window B rides the 8-round `1 k=1 + 7 k=2` trace: 91.7 tok/s against
    ///   the trunk's 75.6 (W15-CHOOSER window).
    ///
    /// So the window is `a1 ∈ (0.7036, 0.7249]`, only 3 % wide (both bounds are
    /// `c` times 2.60 and 2.68 — the two states are that close), and 0.714 is
    /// its geometric middle: 1.5 % of margin on each side, inside the sweep's
    /// measured p2 range. A flat 0.5 prior sits below the window and is the
    /// reason the trunk arm paid two k=1 warm-up rounds on B; a prior at or
    /// above 0.812 would start every prompt at k=2, which the start-k=2
    /// feasible traces show costs A 3.5-8 tok/s.
    const PRIOR_ALPHA: [f64; crate::engine::mtp::MTP_K_MAX] =
        [0.5, 0.714, 0.714, 0.714, 0.714, 0.714, 0.714, 0.714];
    const RATE: f64 = 0.25;
    /// How much a deeper round must beat the best possible rate of the shallower
    /// one before the policy spends a round on it, or keeps it (`basalt`'s
    /// `margin_` in `draft_policy.hpp`).
    const PROBE_MARGIN: f64 = 0.03;

    /// A fresh request's tracker: no evidence yet, the measured per-index prior.
    pub fn new(k_max: u32) -> AdaptiveDepth {
        assert!(
            (1..=crate::engine::mtp::MTP_K_MAX as u32).contains(&k_max),
            "a depth of 1..=MTP_K_MAX"
        );
        AdaptiveDepth {
            alpha: Self::PRIOR_ALPHA,
            position_tested: [0; crate::engine::mtp::MTP_K_MAX],
            position_accepted: [0; crate::engine::mtp::MTP_K_MAX],
            k_max,
            realized: [0.0; crate::engine::mtp::MTP_K_MAX],
            measured: [false; crate::engine::mtp::MTP_K_MAX],
            last_full: false,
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
            assert!(index < self.alpha.len());
            let observed = if index < drafted as usize { 1.0 } else { 0.0 };
            self.alpha[index] = (1.0 - Self::RATE) * self.alpha[index] + Self::RATE * observed;
            self.position_tested[index] = self.position_tested[index].saturating_add(1);
            if index < drafted as usize {
                self.position_accepted[index] = self.position_accepted[index].saturating_add(1);
            }
        }
        // What the round actually emitted: its own id plus the drafts that
        // stood. `drafts` is below `MTP_K_MAX` by the assert above. A depth's
        // remembered value is the **most** a round there has emitted: the
        // ladder asks whether the depth can pay, while the chain-product base
        // rule is what reacts to a bad position (a partial round drops the
        // base's rolling alphas). `drafts` >= 1 by the assert above.
        let got = f64::from(drafted + 1);
        let slot = drafts - 1;
        self.realized[slot] = if self.measured[slot] {
            self.realized[slot].max(got)
        } else {
            got
        };
        self.measured[slot] = true;
        self.last_full = drafted as usize == drafts;
    }

    /// The rolling acceptance of draft index `index`.
    pub fn alpha(&self, index: usize) -> f64 {
        assert!(index < self.k_max as usize);
        let alpha = self.alpha[index];
        assert!(alpha.is_finite() && (0.0..=1.0).contains(&alpha));
        alpha
    }

    /// The expected ids a `drafts`-draft round emits: `1` for the round's own
    /// id plus, for each draft, the probability that every draft up to it stood
    /// — `1 + alpha_0 + alpha_0*alpha_1 + ...` (the chain product, because
    /// `alpha_i` is conditional on the drafts before it).
    pub fn expected_tokens(&self, drafts: u32) -> f64 {
        assert!(drafts >= 1 && drafts <= self.k_max);
        let mut total = 1.0;
        let mut reach = 1.0;
        for index in 0..drafts as usize {
            reach *= self.alpha(index);
            total += reach;
        }
        assert!(total >= 1.0 && total <= f64::from(drafts) + 1.0);
        total
    }

    /// Whether every draft position below `drafts` has realized evidence.
    fn position_observed(&self, drafts: u32) -> bool {
        (0..drafts as usize).all(|index| self.position_tested[index] > 0)
    }

    /// The realized acceptance at one draft index. Untested positions retain
    /// the rolling prior; a position that has been compared uses its own
    /// realized rate, so p5-p8 can stay near one without being averaged with
    /// p1's misses.
    fn position_acceptance(&self, index: usize) -> f64 {
        assert!(index < self.k_max as usize);
        let tested = self.position_tested[index];
        if tested == 0 {
            return self.alpha(index);
        }
        let accepted = self.position_accepted[index];
        assert!(accepted <= tested);
        f64::from(accepted) / f64::from(tested)
    }

    /// Expected ids from the realized per-position table. This is the deep
    /// ladder's estimate; `expected_tokens` remains the rolling base-rule
    /// estimate above.
    fn expected_tokens_position(&self, drafts: u32) -> f64 {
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

    /// The round depth that minimises expected wall per emitted token, by the
    /// chain-product rule, over `1..=max_drafts`.
    pub fn depth_within(&self, cost: &RoundCost, max_drafts: u32) -> u32 {
        assert!(
            (1..=self.k_max).contains(&max_drafts),
            "a depth of 1..={} (got {max_drafts})",
            self.k_max
        );
        let mut best = 1u32;
        let mut best_ns = cost.round_ns(1) / self.expected_tokens(1);
        for drafts in 2..=max_drafts {
            let per_token = cost.round_ns(drafts) / self.expected_tokens(drafts);
            if per_token < best_ns {
                best = drafts;
                best_ns = per_token;
            }
        }
        assert!(best >= 1 && best <= max_drafts);
        assert!(best_ns > 0.0);
        best
    }

    /// The round depth that minimises expected wall per emitted token.
    pub fn depth(&self, cost: &RoundCost) -> u32 {
        self.depth_within(cost, self.k_max)
    }

    /// The served policy's choice: the rolling chain-product rule over the
    /// 1-2 draft rounds (`base`), then the trunk's realized-ids ladder. Once
    /// the prompt has realized evidence at p5 or later, a fully observed deep
    /// window may also override that ladder: its own per-position chain product
    /// keeps late reliable positions alive after an early miss. Shallow windows
    /// retain the trunk policy, so a short prompt with no p5+ evidence does not
    /// spend extra drafts on deeper windows.
    pub fn planned_depth(&self, base: &RoundCost, current: &RoundCost, max_drafts: u32) -> u32 {
        let planned = self.planned_depth_realized(base, current, max_drafts);
        let cap = max_drafts.min(self.k_max);
        let base_k = self.depth_within(base, cap.min(2));
        let optimistic = |d: u32| f64::from(d + 1) / current.round_ns(d);
        let mut best = planned;
        let mut best_rate = if planned == base_k || !self.measured[(planned - 1) as usize] {
            optimistic(planned)
        } else {
            self.realized[(planned - 1) as usize] / current.round_ns(planned)
        };
        // p5+ is the late-window evidence: requiring it here preserves the
        // trunk's k=3/k=4 behaviour on short A/B/structured prompts while
        // allowing p5-p8 near one to protect a genuinely deep window.
        for d in 5..=cap {
            if !self.position_observed(d) {
                continue;
            }
            let rate = self.expected_tokens_position(d) / current.round_ns(d);
            if rate > best_rate * (1.0 + Self::PROBE_MARGIN) {
                best = d;
                best_rate = rate;
            }
        }
        best
    }

    /// The trunk ladder over realized ids, retained for shallow windows and as
    /// the baseline against which late-position evidence is compared.
    fn planned_depth_realized(
        &self,
        base: &RoundCost,
        current: &RoundCost,
        max_drafts: u32,
    ) -> u32 {
        let cap = max_drafts.min(self.k_max);
        let base_k = self.depth_within(base, cap.min(2));
        if cap < 2 {
            return base_k;
        }
        let optimistic = |d: u32| f64::from(d + 1) / current.round_ns(d);
        let measured = |d: u32| self.realized[(d - 1) as usize] / current.round_ns(d);
        let mut best = base_k;
        let mut best_rate = optimistic(base_k);
        if base_k < 2 && (!self.last_full || cap < 3) {
            return base_k;
        }
        for d in 3..=cap {
            let slot = (d - 1) as usize;
            let next = if best == 1 { d == 3 } else { d == best + 1 };
            if !next {
                break;
            }
            if self.measured[slot] {
                let rate = measured(d);
                if rate > best_rate * (1.0 + Self::PROBE_MARGIN) {
                    best = d;
                    best_rate = rate;
                } else {
                    break;
                }
            } else if base_k >= 2
                && self.last_full
                && optimistic(d) > best_rate * (1.0 + Self::PROBE_MARGIN)
            {
                return d;
            } else {
                break;
            }
        }
        best
    }
}

/// The realized-ids and per-position measurements the depth ladder keeps
/// across requests of one prompt. The rolling `alpha` base rule stays per
/// request; the deep ladder carries what the windows actually emitted and the
/// realized p1..p8 comparisons, so a probe that failed on this text is not
/// paid again by the next request of the same prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LadderSeed {
    realized: [f64; crate::engine::mtp::MTP_K_MAX],
    measured: [bool; crate::engine::mtp::MTP_K_MAX],
    position_tested: [u32; crate::engine::mtp::MTP_K_MAX],
    position_accepted: [u32; crate::engine::mtp::MTP_K_MAX],
}

impl AdaptiveDepth {
    /// The realized table this tracker holds, for the engine's prompt-scoped
    /// memory.
    pub fn ladder_seed(&self) -> LadderSeed {
        LadderSeed {
            realized: self.realized,
            measured: self.measured,
            position_tested: self.position_tested,
            position_accepted: self.position_accepted,
        }
    }

    /// The same tracker seeded with a prompt's realized table (its rolling
    /// `alpha` and `last_full` are untouched: those are the request's own
    /// base-rule state). The deep ladder receives the realized position table.
    pub fn with_ladder_seed(mut self, seed: LadderSeed) -> Self {
        self.realized = seed.realized;
        self.measured = seed.measured;
        self.position_tested = seed.position_tested;
        self.position_accepted = seed.position_accepted;
        self
    }

    /// The realized ids one depth emitted, when it has been measured.
    pub fn realized_ids(&self, depth: u32) -> Option<f64> {
        let slot = usize::try_from(depth - 1).expect("a depth");
        self.measured[slot].then_some(self.realized[slot])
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

    /// A tracker whose rolling means sit at `alphas[index]`: the tracker's own
    /// state, set directly — the rule is a function of the means, not of how
    /// they were reached.
    fn tracker_with(alphas: &[f64]) -> AdaptiveDepth {
        let mut tracker = AdaptiveDepth::new(u32::try_from(alphas.len()).expect("a depth"));
        for (index, alpha) in alphas.iter().enumerate() {
            tracker.alpha[index] = *alpha;
            assert!((tracker.alpha(index) - alpha).abs() < 1e-12);
        }
        tracker
    }

    #[test]
    fn expected_tokens_is_the_chain_product() {
        // `alpha_i` is conditional on the drafts before it, so the probability a
        // draft i is reached *and* stands is the product. A head that is right
        // every time is k + 1 ids; a flat 0.5 gives 1 + .5 + .25 + ...; a head
        // whose third draft never stands is 1 + 1 + 1 + 0 = 3 for k = 3 and k = 4.
        let perfect = tracker_with(&[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(perfect.expected_tokens(1), 2.0);
        assert_eq!(perfect.expected_tokens(4), 5.0);
        let flat = tracker_with(&[0.5, 0.5, 0.5, 0.5]);
        assert!((flat.expected_tokens(2) - 1.75).abs() < 1e-12);
        assert!((flat.expected_tokens(3) - 1.875).abs() < 1e-12);
        // The conditional reading that was wrong: summing them reads 2.5 for
        // k = 3 here, a number no round can emit.
        let cycle = tracker_with(&[1.0, 1.0, 0.0, 0.0]);
        assert!((cycle.expected_tokens(2) - 3.0).abs() < 1e-12);
        assert!((cycle.expected_tokens(3) - 3.0).abs() < 1e-12);
        assert!((cycle.expected_tokens(4) - 3.0).abs() < 1e-12);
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

    #[test]
    fn the_depth_rule_picks_the_argument_min_of_every_depth() {
        // A flat acceptance sweep: `depth` returns the minimum over `1..=k_max`,
        // so its choice can never be worse than any other depth at the same
        // acceptance; and the monotone ends are the ends.
        for step in 0..=10u32 {
            let p = f64::from(step) / 10.0;
            let tracker = tracker_with(&[p; crate::engine::mtp::MTP_K_MAX]);
            let chosen = tracker.depth(&RoundCost::MEASURED);
            assert!(chosen >= 1 && chosen as usize <= crate::engine::mtp::MTP_K_MAX);
            for other in 1..=crate::engine::mtp::MTP_K_MAX as u32 {
                assert!(
                    ms_per_token(&tracker, chosen) <= ms_per_token(&tracker, other) + 1e-12,
                    "alpha {p}: depth {chosen} is worse than {other}"
                );
            }
            if p <= 0.05 {
                assert_eq!(chosen, 1, "alpha {p} cannot fill a round");
            } else if p >= 0.95 {
                assert_eq!(
                    chosen as usize,
                    crate::engine::mtp::MTP_K_MAX,
                    "alpha {p} fills every row"
                );
            }
        }
    }

    #[test]
    fn the_depth_rule_does_not_overrun_a_chain_that_dies_at_the_third_draft() {
        // Prompt A's chain in MTP-3/MTP-4: drafts 0 and 1 always stand, draft 2
        // never does. A round may not spend a verify row and a draft step on an
        // id that cannot exist: the rule stops at k = 2 (the measured optimum:
        // 50.6 tok/s against k = 3's 44.2).
        let cycle = tracker_with(&[1.0, 1.0, 0.0, 0.0]);
        assert_eq!(cycle.depth(&RoundCost::MEASURED), 2);
        // And a head that never stands costs one draft a round: the marginal
        // row is dearer than the id it cannot produce.
        let fruitless = tracker_with(&[0.05, 0.05, 0.05, 0.05]);
        assert_eq!(fruitless.depth(&RoundCost::MEASURED), 1);
    }

    #[test]
    fn a_round_only_counts_the_draft_indices_it_compared() {
        let mut tracker = AdaptiveDepth::new(3);
        // An index never compared keeps its prior: 0.5 for the first draft, the
        // measured chain prior 0.714 for the later ones.
        assert_eq!(tracker.alpha(0), 0.5);
        assert_eq!(tracker.alpha(1), 0.714);
        assert_eq!(tracker.alpha(2), 0.714);
        // Three drafts proposed, none stood: index 0 moves a quarter of the way
        // to a miss, indices 1 and 2 were never compared and stay at the prior.
        tracker.observe(3, 0);
        assert!((tracker.alpha(0) - 0.375).abs() < 1e-12);
        assert_eq!(tracker.alpha(1), 0.714);
        assert_eq!(tracker.alpha(2), 0.714);
        // A round where one draft stood moves index 0 up and index 1 down.
        tracker.observe(3, 1);
        assert!((tracker.alpha(0) - 0.53125).abs() < 1e-12);
        assert!((tracker.alpha(1) - 0.5355).abs() < 1e-12);
        assert_eq!(tracker.alpha(2), 0.714);
        // Twenty rounds where every draft stood: all three approach 1. Index 2
        // started at the higher prior, so it ends above index 0.
        for _ in 0..20 {
            tracker.observe(3, 3);
        }
        for index in 0..3 {
            assert!(
                tracker.alpha(index) > 0.99 && tracker.alpha(index) < 1.0,
                "index {index}: {}",
                tracker.alpha(index)
            );
        }
        assert!(tracker.alpha(2) > tracker.alpha(0));
        // The rolling mean forgets: one miss moves it a quarter of the gap, not
        // by a trial's worth.
        let before = tracker.alpha(0);
        tracker.observe(3, 0);
        assert!((tracker.alpha(0) - (0.75 * before)).abs() < 1e-12);
        assert!((before - tracker.alpha(0)) > 0.15);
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

    /// The current cost model fits today's served walls: a ~20 ms round and a
    /// flat ~4.4 ms per added depth on A/B (`R2/R1 = 1.175`), so the ladder's
    /// optimistic ratios are right.
    #[test]
    fn the_current_cost_model_fits_the_served_walls() {
        let cost = RoundCost::CURRENT;
        let r1 = cost.round_ns(1) / 1e6;
        let r2 = cost.round_ns(2) / 1e6;
        assert!((r1 - 25.15).abs() < 0.3, "R(1) {r1}");
        assert!((r2 - 30.0).abs() < 0.3, "R(2) {r2}");
        let ratio = r2 / r1;
        assert!((1.18..1.20).contains(&ratio), "R2/R1 {ratio}");
        let marginal = r2 - r1;
        assert!((marginal - 4.85).abs() < 0.2, "marginal {marginal}");
        // The optimistic rate of a depth — a full round, d + 1 ids — must keep
        // rising while the cost is linear, or the ladder could never climb.
        for d in 1..8u32 {
            let here = f64::from(d + 1) / cost.round_ns(d);
            let next = f64::from(d + 2) / cost.round_ns(d + 1);
            assert!(
                next > here * 1.03,
                "depth {d} -> {}: {next} vs {here}",
                d + 1
            );
        }
    }

    /// The ladder: the served 1-2 draft rule is unchanged; a deeper depth is
    /// probed only after a full round, adopted only on its own measured ids,
    /// and dropped on the first round that came up short.
    #[test]
    fn the_ladder_escalates_on_full_rounds_and_drops_on_a_partial_one() {
        let mut tracker = AdaptiveDepth::new(8);
        let plan = |t: &AdaptiveDepth| t.planned_depth(&RoundCost::SERVED, &RoundCost::CURRENT, 8);
        assert_eq!(plan(&tracker), 1, "the served prior starts at k=1");
        // One standing draft turns base k=2 and, the round being full, probes 3.
        tracker.observe(1, 1);
        assert_eq!(plan(&tracker), 3, "a probe of the next depth above k=2");
        // A full k=3 round is adopted, and the next probe is k=4.
        tracker.observe(3, 3);
        assert_eq!(plan(&tracker), 4);
        // A k=4 round that emitted only 4 ids (3 drafts) is below the best
        // possible rate of k=3: the ladder stays at 3 and does not retry 4.
        tracker.observe(4, 3);
        assert_eq!(plan(&tracker), 3);
        assert_eq!(
            plan(&tracker),
            3,
            "a depth that came up short is not re-probed"
        );
        // A later partial k=3 round does not lower the depth's remembered
        // value: the ladder still prefers it over the k=2 base.
        tracker.observe(3, 1);
        assert_eq!(
            plan(&tracker),
            3,
            "the depth's remembered value is the most it emitted"
        );
        // A depth that has only ever come up short stays out: measured at two
        // ids, k=3 loses to the base and is not re-probed.
        let mut short = AdaptiveDepth::new(8);
        short.observe(3, 1);
        assert_eq!(plan(&short), 1);
        assert_eq!(plan(&short), 1, "k=3 is measured and loses; no re-probe");
    }

    /// The configured bound caps the ladder, and a fresh tracker never jumps
    /// past it.
    #[test]
    fn the_ladder_stops_at_the_configured_depth() {
        let mut tracker = AdaptiveDepth::new(3);
        tracker.observe(1, 1);
        assert_eq!(
            tracker.planned_depth(&RoundCost::SERVED, &RoundCost::CURRENT, 3),
            3
        );
        tracker.observe(3, 3);
        assert_eq!(
            tracker.planned_depth(&RoundCost::SERVED, &RoundCost::CURRENT, 3),
            3,
            "cannot probe past the configured depth"
        );
        let fresh = AdaptiveDepth::new(8);
        assert_eq!(
            fresh.planned_depth(&RoundCost::SERVED, &RoundCost::CURRENT, 8),
            1
        );
        assert_eq!(
            fresh.planned_depth(&RoundCost::SERVED, &RoundCost::CURRENT, 2),
            1
        );
    }

    /// Shallow windows keep the trunk's k=1 fallback after an early miss;
    /// only a window with late p5+ evidence gets the position-aware override.
    #[test]
    fn a_shallow_measured_depth_keeps_the_trunk_k1_fallback() {
        let plan = |t: &AdaptiveDepth| t.planned_depth(&RoundCost::SERVED, &RoundCost::CURRENT, 8);
        let mut tracker = AdaptiveDepth::new(8);
        assert_eq!(plan(&tracker), 1, "a cold start takes the base rule's k=1");
        tracker.observe(3, 3);
        tracker.observe(1, 0);
        assert_eq!(
            plan(&tracker),
            1,
            "p1..p3 evidence alone must not change the shallow ladder"
        );
        // A partial k=3 has not compared p3; it is not adopted as deep evidence.
        let mut weak = AdaptiveDepth::new(8);
        weak.observe(3, 1);
        weak.observe(1, 0);
        weak.observe(1, 1);
        assert_eq!(plan(&weak), 1);
        // No probes start from a k=1 base: an unmeasured k=3 is not tried even
        // after a full round.
        let mut unmeasured = AdaptiveDepth::new(8);
        unmeasured.observe(1, 0);
        unmeasured.observe(1, 1);
        assert_eq!(plan(&unmeasured), 1);
    }

    /// A fully observed p5 window can override a k=1 base after a later early
    /// miss: its late positions remain evidence even when p1 is weak.
    #[test]
    fn a_late_position_window_overrides_a_k1_base_after_an_early_miss() {
        let plan = |t: &AdaptiveDepth| t.planned_depth(&RoundCost::SERVED, &RoundCost::CURRENT, 8);
        let mut tracker = AdaptiveDepth::new(8);
        // Seed a fully observed p1..p8 window with p1 at .75 and every late
        // position at one, while the rolling base remains a cold k=1.
        for index in 0..8 {
            tracker.position_tested[index] = 4;
            tracker.position_accepted[index] = if index == 0 { 3 } else { 4 };
        }
        tracker.measured[7] = true;
        tracker.realized[7] = 9.0;
        assert!(
            plan(&tracker) >= 5,
            "p5+ evidence must survive an early p1 miss"
        );
    }

    /// The ladder seed carries the realized table only: the alphas stay the
    /// request's own.
    #[test]
    fn a_ladder_seed_carries_measurements_not_alphas() {
        let mut first = AdaptiveDepth::new(8);
        first.observe(3, 3);
        let seed = first.ladder_seed();
        let second = AdaptiveDepth::new(8).with_ladder_seed(seed);
        assert_eq!(second.realized_ids(3), Some(4.0));
        assert_eq!(second.realized_ids(2), None);
        assert_eq!(
            second.alpha(0),
            0.5,
            "the fresh request starts from the prior"
        );
        assert_eq!(first.realized_ids(3), Some(4.0));
    }

    /// The served rule over the measured A trace preserves the trunk's ten-round
    /// pattern, and over B's first stand it asks for a second draft at once.
    #[test]
    fn the_served_rule_preserves_the_measured_a_trace_and_turns_b_after_one_stand() {
        // Prompt A's recorded per-round trace (W15-CHOOSER served window, the
        // trunk chooser): five k=1 rounds whose accepted count is 0/0/1/1/1,
        // then five k=2 rounds that stand both drafts.
        let mut tracker = AdaptiveDepth::new(2);
        let accepted = [0u32, 0, 1, 1, 1, 2, 2, 2, 2, 2];
        let mut chosen = Vec::new();
        for drafted in accepted {
            let k = tracker.depth(&RoundCost::SERVED);
            chosen.push(k);
            assert!(drafted <= k, "a round cannot accept more than it drafted");
            tracker.observe(k as usize, drafted);
        }
        assert_eq!(
            chosen,
            vec![1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
            "prompt A's measured trace must survive the served cost"
        );
        // Prompt B's first k=1 draft stands: the next round asks for two drafts
        // (the trunk rule with the flat 0.5 prior stayed at k=1 for two rounds;
        // W13-KDEPTH §4).
        let mut tracker = AdaptiveDepth::new(2);
        assert_eq!(
            tracker.depth(&RoundCost::SERVED),
            1,
            "the prior starts at k=1"
        );
        tracker.observe(1, 1);
        assert_eq!(
            tracker.depth(&RoundCost::SERVED),
            2,
            "one standing draft turns B to k=2"
        );
        // The flat 0.5 prior under the same served cost would still be at k=1:
        // the prior, not the cost, is what closes that round.
        let mut flat = AdaptiveDepth::new(2);
        flat.alpha = [0.5; crate::engine::mtp::MTP_K_MAX];
        flat.observe(1, 1);
        assert_eq!(flat.depth(&RoundCost::SERVED), 1);
    }

    #[test]
    fn the_rolling_mean_forgets_the_warm_up_like_a_four_round_memory() {
        // Prompt A's measured shape (`w9-mtp4-adaptive-refit-2026-12-18.md` §3):
        // eighteen warm-up rounds at a miss-and-hit mix, then thirty rounds at
        // 0.76. A cumulative posterior is held down by the warm-up; the rolling
        // mean reaches the recent acceptance.
        let mut tracker = AdaptiveDepth::new(3);
        for index in 0..18 {
            tracker.observe(1, u32::from(index % 3 == 2));
        }
        let after_warm_up = tracker.alpha(0);
        // Six rounds of the burst are enough to cross the rule's threshold for a
        // second draft under the measured chain prior and served cost.
        for index in 0..6 {
            tracker.observe(1, u32::from(index % 4 != 0));
        }
        let recent = tracker.alpha(0);
        assert!(after_warm_up < 0.5, "{after_warm_up}");
        assert!(recent > 0.63, "{recent}");
        assert!(tracker.depth(&RoundCost::SERVED) >= 2);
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
