//! The drafter's window policy: **how many rows a round verifies**, and **which
//! drafter's window it is** — from the stated chance of each draft and the
//! measured cost of a window of that size.
//!
//! **The quantity the decision layer is about.** A round verifies `t = 1 +
//! drafts` rows of the target in one forward: it costs `t` verify rows (plus a
//! draft chain when the model made the drafts) and it commits `1 + p_1 +
//! p_1 p_2 + ...` tokens in expectation, where `p_j` is the chance draft `j`
//! stands. So the window is
//!
//! ```text
//! argmax_t  E(t) / cost(t),   E(t) = 1 + sum_{i < t} prod_{j <= i} q(p_j)
//! ```
//!
//! and the two things that make it a measurement rather than a guess are:
//!
//! * **`q(p)` is calibrated, not the stated chance.** The head's softmax mass is
//!   not the probability the *target* agrees with it (the verify is the only
//!   instrument that sees that). The stated chance is binned
//!   (`CHANCE_EDGE`, finest near 1 where long windows are decided), each bin
//!   keeps a decayed accepted/tested count, and `q` is that bin's observed rate
//!   with the stated chance as its prior (worth `CHANCE_PRIOR_N` drafts).
//! * **`cost(t)` is measured per window size.** A round's wall is `scale ×
//!   base(t)`: `scale` follows every round (context grows, the tiers move) and
//!   `base(t)` follows that size's own rounds slowly, so a size not taken lately
//!   is inferred from the sizes that were (interpolated between two, a line on
//!   from the two below, or scaled by the prior shape) and a size measured dear
//!   once is not ruled out for ever (`STALE`, and the probe below). The chain's
//!   own wall is a second measurement, `chain_ms(drafts)`, because a lookup
//!   window runs no chain: an MTP window of `t` rows costs `cost(t) +
//!   chain(t − 1)` and a lookup window costs `cost(t)`.
//!
//! **The chain stops where its own chances say.** Drafts come one at a time, so
//! the chain runs while the *calibrated* cumulative chance stays at or above a
//! threshold (`cum_threshold`, which falls from `CUM_BASE` toward `CUM_LOW` as the
//! round's drafts are accepted more often than the table predicted — a request
//! whose drafts run well earns longer chains). Only what is proposed changes;
//! the accept rule and the output stream are untouched.
//!
//! **The lookup (suffix) drafter competes as a whole window.** It has no stated
//! chance — its evidence is the length of the match it copied from — so its
//! acceptance is a per-match-length bucket (`PRIOR_Q`, decayed accepted/cut
//! counts) and its window is the `k` with the best `E(k)/cost(k + 1)`; it takes
//! the round only when that rate beats the MTP window's by `MARGIN`. When a
//! lookup window of an unmeasured size looks confident it is probed anyway, so a
//! guessed cost cannot keep it from ever being measured.
//!
//! **The design is basalt's** (`src/spec/draft_policy.cpp`,
//! `include/basalt/core/draft_cum.hpp`), read in
//! `.agents/tasks/MTP-DESIGN-research-2026-12-24.md` §2. What it replaces here is
//! `DrafterPortfolio`'s three heuristics — a rolling per-index acceptance ladder
//! with absorbing states, one decayed scalar for every suffix match, and a
//! per-prompt realized-ids table. Every knob is a constant at the top of this
//! file; they were tuned by measurement, not by hand.

use crate::engine::mtp::MTP_K_MAX;

/// The largest window the policy prices: `1 + MTP_K_MAX` rows, the decode form's
/// row bound (`core/src/model/exec.zig`'s `mtp_k_max`).
pub const MAX_WINDOW: usize = MTP_K_MAX + 1;

/// The prior window-time shape by window size, relative to one row (basalt's
/// `kShape`): used only where no size has been measured.
const SHAPE: [f64; MAX_WINDOW + 1] = [0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6, 3.95];

/// The draft chain's own wall by draft count as a fraction of a one-row round,
/// before any round has measured one: the shipped chain's 0.70 ms module-only
/// first step plus 1.15 ms a sampling step on a ~20 ms row. A share and not an
/// absolute, because `SHAPE` is relative: the units of `cost_ms` are whatever
/// the request's first measured round makes them, and comparing a millisecond
/// chain against a dimensionless shape would price every prior chain at 20x.
const CHAIN_SHARE_PRIOR: [f64; MAX_WINDOW] = [
    0.0, 0.0925, 0.15, 0.2075, 0.265, 0.3225, 0.38, 0.4375, 0.495,
];

/// The chance bins' upper edges (basalt's `kChanceEdge`): the head is best near
/// 1, where long windows are decided, so the bins are finest there.
const CHANCE_EDGE: [f32; 8] = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995];
/// Chance bins: one per edge plus the open one above the last edge.
const CHANCE_BINS: usize = CHANCE_EDGE.len() + 1;
/// Per-round decay of the bins' counts: older stated chances fade.
const CHANCE_DECAY: f64 = 0.98;
/// Weight of the stated chance as the bins' prior, in drafts.
const CHANCE_PRIOR_N: f64 = 10.0;

/// The joint chance at which a window one row past the best is probed when its
/// cost is only guessed (or old).
const PROBE_CHANCE: f64 = 0.85;

/// The lookup's match-length buckets: `< 6`, `< 12`, `< 24`, `>= 24` tokens.
const BUCKETS: usize = 4;
/// The acceptance each bucket starts from (llama.cpp's lookup decoding gates on
/// the same fact: the longer the match, the likelier its continuation).
const PRIOR_Q: [f64; BUCKETS] = [0.75, 0.88, 0.93, 0.96];
/// Weight of `PRIOR_Q` in observations.
const PRIOR_N: f64 = 4.0;
/// Per-round decay of the buckets' counts.
const LOOKUP_DECAY: f64 = 0.97;

/// A lookup window must beat the MTP window's expected tokens per millisecond by
/// this much to take the round (basalt's `margin`).
const MARGIN: f64 = 0.03;

/// How fast the round cost's scale follows a round, and a size's own base its
/// own rounds.
const SCALE_ALPHA: f64 = 0.2;
const COST_ALPHA: f64 = 0.1;
/// A size's first rounds start from the base the other sizes imply, worth this
/// many rounds: one cold round cannot rule a size out.
const BASE_PRIOR: f64 = 3.0;
/// A size measured fewer than `BASE_PRIOR + PROBES` times, or not for this many
/// rounds, has a cost the policy does not trust: it is probed.
const STALE: u64 = 64;
const PROBES: f64 = 3.0;
/// How fast the draft chain's own wall follows a round.
const CHAIN_ALPHA: f64 = 0.2;
/// How fast an MTP window's committed tokens (its EMA) follows a round.
const TOK_ALPHA: f64 = 0.05;

/// The chain's cumulative-chance threshold: what a request starts from, and the
/// floor it falls to as the request's drafts are accepted better than the table
/// predicted (`CUM_BASE` at a 0.9 observed/expected ratio, `CUM_LOW` at 1.1).
const CUM_BASE: f64 = 0.35;
const CUM_LOW: f64 = 0.25;
/// Per-window decay of the observed and expected accepted counts the threshold
/// ramps on.
const CUM_ADAPT_DECAY: f64 = 0.97;

/// What the policy picked for one round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pick {
    /// True when the lookup (suffix) window is the round's.
    pub lookup: bool,
    /// The window in verified rows: `1 + drafts` (`1` is a plain one-row step).
    pub t: usize,
}

/// The drafter's window policy over one request: the stated-chance bins, the
/// measured per-size cost, the lookup's match-length buckets and the chain's
/// cumulative-chance threshold.
#[derive(Debug, Clone)]
pub struct WindowPolicy {
    max_t: usize,
    /// `round_ms = scale × base(t)`; zero scale until the first measured round.
    scale: f64,
    base: [f64; MAX_WINDOW + 1],
    base_n: [f64; MAX_WINDOW + 1],
    seen: [u64; MAX_WINDOW + 1],
    round: u64,
    /// The draft chain's own wall by draft count, as a share of a one-row
    /// round, and the rounds behind it.
    chain: [f64; MAX_WINDOW],
    chain_n: [f64; MAX_WINDOW],
    /// Tokens an MTP window of each size has committed (EMA) and its rounds.
    mtp_tok: [f64; MAX_WINDOW + 1],
    mtp_n: [f64; MAX_WINDOW + 1],
    /// Lookup drafts accepted / windows cut short, by match-length bucket.
    ok: [f64; BUCKETS],
    bad: [f64; BUCKETS],
    /// Stated-chance bins: drafts accepted / tested.
    c_ok: [f64; CHANCE_BINS],
    c_n: [f64; CHANCE_BINS],
    /// The chain threshold's state: accepted and expected drafts, decayed.
    cum_obs: f64,
    cum_exp: f64,
}

impl Default for WindowPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowPolicy {
    /// A policy with nothing measured: every rate from its prior, every cost
    /// from the prior shape.
    pub fn new() -> Self {
        Self {
            max_t: MAX_WINDOW,
            scale: 0.0,
            base: [0.0; MAX_WINDOW + 1],
            base_n: [0.0; MAX_WINDOW + 1],
            seen: [0; MAX_WINDOW + 1],
            round: 0,
            chain: [0.0; MAX_WINDOW],
            chain_n: [0.0; MAX_WINDOW],
            mtp_tok: [0.0; MAX_WINDOW + 1],
            mtp_n: [0.0; MAX_WINDOW + 1],
            ok: [0.0; BUCKETS],
            bad: [0.0; BUCKETS],
            c_ok: [0.0; CHANCE_BINS],
            c_n: [0.0; CHANCE_BINS],
            cum_obs: 0.0,
            cum_exp: 0.0,
        }
    }

    /// The largest window this policy prices, in rows.
    pub fn max_window(&self) -> usize {
        self.max_t
    }

    /// The stated-chance bin of `chance`.
    fn chance_bin(chance: f32) -> usize {
        let mut bin = 0usize;
        while bin < CHANCE_BINS - 1 && chance >= CHANCE_EDGE[bin] {
            bin += 1;
        }
        assert!(bin < CHANCE_BINS);
        bin
    }

    /// The match-length bucket of a `matched`-token match.
    fn bucket(matched: usize) -> usize {
        if matched < 6 {
            0
        } else if matched < 12 {
            1
        } else if matched < 24 {
            2
        } else {
            3
        }
    }

    /// The acceptance rate a draft stated at `chance` is priced at: its bin's
    /// observed rate, with the stated chance as the prior.
    pub fn chance_rate(&self, chance: f32) -> f64 {
        let bin = Self::chance_bin(chance);
        let stated = f64::from(chance).clamp(0.0, 1.0);
        (self.c_ok[bin] + CHANCE_PRIOR_N * stated) / (self.c_n[bin] + CHANCE_PRIOR_N)
    }

    /// The highest rate any stated chance can get: each bin at its own top edge
    /// (a chance of 1 in the last bin), so no stated chance is priced above it.
    fn best_rate(&self) -> f64 {
        let mut high = 0.0f64;
        for bin in 0..CHANCE_BINS {
            let top = if bin < CHANCE_BINS - 1 {
                f64::from(CHANCE_EDGE[bin])
            } else {
                1.0
            };
            let rate = (self.c_ok[bin] + CHANCE_PRIOR_N * top) / (self.c_n[bin] + CHANCE_PRIOR_N);
            high = high.max(rate);
        }
        assert!(high > 0.0 && high <= 1.0);
        high
    }

    /// The acceptance rate of a lookup draft behind a `matched`-token match.
    pub fn lookup_rate(&self, matched: usize) -> f64 {
        let bucket = Self::bucket(matched);
        (self.ok[bucket] + PRIOR_N * PRIOR_Q[bucket])
            / (self.ok[bucket] + self.bad[bucket] + PRIOR_N)
    }

    /// Whether a window size was measured within the last `STALE` rounds.
    fn recent(&self, t: usize) -> bool {
        self.base_n[t] > 0.0 && self.round - self.seen[t] <= STALE
    }

    /// Whether a window size's cost is unproven: measured too few times, or not
    /// lately, so its cost is a guess the policy may probe.
    pub fn unmeasured(&self, t: usize) -> bool {
        self.base_n[t] < BASE_PRIOR + PROBES || !self.recent(t)
    }

    /// The cost of a `t`-row round relative to the scale: measured, or inferred.
    fn base(&self, t: usize) -> f64 {
        if self.recent(t) {
            return self.base[t];
        }
        for lately in [true, false] {
            let inferred = self.base_from(t, lately);
            if inferred > 0.0 {
                return inferred;
            }
        }
        SHAPE[t]
    }

    /// `t`'s base from the other sizes: between two, the line through them;
    /// above the largest, its line on from the two largest (the cost of a row);
    /// below the smallest, or with one measured size, the prior shape scales it.
    fn base_from(&self, t: usize, lately: bool) -> f64 {
        let mut low = 0usize;
        let mut high = 0usize;
        let mut below = 0usize;
        for u in 1..=self.max_t {
            if u == t || self.base_n[u] <= 0.0 || (lately && !self.recent(u)) {
                continue;
            }
            if u < t {
                below = low;
                low = u;
            } else if high == 0 {
                high = u;
            }
        }
        if low > 0 && high > 0 {
            let (l, h) = (low as f64, high as f64);
            return self.base[low] + (self.base[high] - self.base[low]) * (t as f64 - l) / (h - l);
        }
        if low > 0 && below > 0 {
            let slope = ((self.base[low] - self.base[below]) / (low - below) as f64).max(0.0);
            return self.base[low] + slope * (t - low) as f64;
        }
        if low > 0 {
            return self.base[low] * SHAPE[t] / SHAPE[low];
        }
        if high > 0 {
            return self.base[high] * SHAPE[t] / SHAPE[high];
        }
        -1.0
    }

    /// The wall of a round that verifies `t` rows, in ms: `scale × base(t)`.
    pub fn cost_ms(&self, t: usize) -> f64 {
        assert!((1..=self.max_t).contains(&t), "a window of {t} rows");
        let scale = if self.scale > 0.0 { self.scale } else { 1.0 };
        let cost = scale * self.base(t);
        assert!(cost > 0.0);
        cost
    }

    /// The draft chain's own wall for `drafts` drafts, in ms: its share of a
    /// one-row round, measured or from the prior.
    pub fn chain_ms(&self, drafts: usize) -> f64 {
        assert!(drafts < self.max_t, "{drafts} drafts");
        if drafts == 0 {
            return 0.0;
        }
        let share = if self.chain_n[drafts] > 0.0 {
            self.chain[drafts]
        } else {
            CHAIN_SHARE_PRIOR[drafts]
        };
        assert!(share > 0.0);
        share * self.cost_ms(1)
    }

    /// The wall of an MTP window of `drafts` drafts, in ms: its rows and its
    /// chain.
    pub fn mtp_cost_ms(&self, drafts: usize) -> f64 {
        self.cost_ms(drafts + 1) + self.chain_ms(drafts)
    }

    /// The expected tokens an MTP window of `t` rows commits whose drafts'
    /// stated chances are `chance`: `1 + Σ_i Π_{j≤i} q(p_j)`, `t − 1` terms.
    pub fn drafter_tokens(&self, chance: &[f32], t: usize) -> f64 {
        assert!(t >= 1 && t <= self.max_t);
        assert!(
            chance.len() + 1 >= t,
            "a window of {t} rows needs {} chances",
            t - 1
        );
        let mut expected = 1.0;
        let mut product = 1.0;
        for prob in chance.iter().take(t - 1) {
            product *= self.chance_rate(*prob);
            expected += product;
        }
        expected
    }

    /// The expected tokens per millisecond of an MTP window of `t` rows.
    pub fn drafter_rate(&self, chance: &[f32], t: usize) -> f64 {
        assert!(t >= 1);
        self.drafter_tokens(chance, t) / self.mtp_cost_ms(t - 1)
    }

    /// The MTP window the policy would run with no stated chance, and its rate:
    /// `mtp_tokens(t) / mtp_cost_ms(t − 1)`, maximised over the one-row step and
    /// the sizes **whose own rounds have measured** what they commit.
    ///
    /// A size that has never run is priced only from its `1 + 0.7 (t − 1)` prior
    /// — optimistic on this head (measured `T(8) = 2.96 / 2.47 / 3.54`) — so it
    /// would outbid the lookup for ever and never be measured. Before any size
    /// has run, a one-draft window at the prior stands in: the module's
    /// cheapest real window, which is what the lookup has to beat.
    pub fn mtp_baseline(&self) -> (usize, f64) {
        let measured = (2..=self.max_t).any(|t| self.mtp_n[t] > 0.0);
        let last = if measured {
            self.max_t
        } else {
            2.min(self.max_t)
        };
        let mut best_t = 1usize;
        let mut best = 1.0 / self.mtp_cost_ms(0);
        for t in 2..=last {
            if measured && self.mtp_n[t] <= 0.0 {
                continue;
            }
            let rate = self.mtp_tokens(t) / self.mtp_cost_ms(t - 1);
            if rate > best {
                best = rate;
                best_t = t;
            }
        }
        (best_t, best)
    }

    /// The tokens an MTP window of `t` rows has committed: its EMA when it has
    /// run, the prior `1 + 0.7 (t − 1)` before that.
    pub fn mtp_tokens(&self, t: usize) -> f64 {
        assert!(t >= 1 && t <= self.max_t);
        if self.mtp_n[t] > 0.0 {
            self.mtp_tok[t]
        } else {
            1.0 + 0.7 * (t as f64 - 1.0)
        }
    }

    /// The MTP window size with the most expected tokens per millisecond from
    /// the stated chances of the drafts made, `1` (no drafts) when even the
    /// first draft does not pay.
    ///
    /// A size whose cost is only guessed (or old) is probed one row past the
    /// best when the joint chance of the drafts it would carry is at least
    /// `PROBE_CHANCE`, so a guessed or stale cost cannot keep the window from
    /// ever growing.
    pub fn window(&self, chance: &[f32]) -> usize {
        let most = (chance.len() + 1).clamp(1, self.max_t);
        let mut expected = 1.0;
        let mut product = 1.0;
        let mut best = 1.0 / self.mtp_cost_ms(0);
        let mut best_t = 1usize;
        for t in 2..=most {
            product *= self.chance_rate(chance[t - 2]);
            expected += product;
            let rate = expected / self.mtp_cost_ms(t - 1);
            if rate > best {
                best = rate;
                best_t = t;
            }
        }
        if best_t < most && self.unmeasured(best_t + 1) {
            let mut joint = 1.0;
            for prob in chance.iter().take(best_t) {
                joint *= self.chance_rate(*prob);
            }
            if joint >= PROBE_CHANCE {
                best_t += 1;
            }
        }
        assert!(best_t >= 1 && best_t <= most);
        best_t
    }

    /// Whether a stack of chances can hold the next draft: `chance` is the
    /// stated chance of every draft made so far, and `most` the largest window
    /// in rows this round may verify. False means no window including one more
    /// draft beats the best window over the drafts already made, so the chain
    /// can stop here.
    ///
    /// The drafts not made yet are taken at the highest rate any stated chance
    /// gets (`best_rate`), so the answer is the most generous one the table
    /// allows — a chain that stops on it stops on evidence, not on a guess.
    pub fn may_verify(&self, chance: &[f32], most: usize) -> bool {
        assert!(!chance.is_empty());
        let most = most.clamp(1, self.max_t);
        let last = chance.len() - 1;
        if last + 2 > most {
            return false;
        }
        let mut expected = 1.0;
        let mut product = 1.0;
        let mut best = 1.0 / self.mtp_cost_ms(0);
        let mut best_t = 1usize;
        for t in 2..=last + 1 {
            product *= self.chance_rate(chance[t - 2]);
            expected += product;
            let rate = expected / self.mtp_cost_ms(t - 1);
            if rate > best {
                best = rate;
                best_t = t;
            }
        }
        let joint = product * self.chance_rate(chance[last]);
        let high = self.best_rate();
        for t in last + 2..=most {
            product *= if t == last + 2 {
                self.chance_rate(chance[last])
            } else {
                high
            };
            expected += product;
            if expected / self.mtp_cost_ms(t - 1) > best {
                return true;
            }
        }
        best_t == last + 1 && self.unmeasured(last + 2) && joint >= PROBE_CHANCE
    }

    /// The lookup (suffix) window, when it beats the MTP window `(t, base)` at
    /// `MARGIN`: `drafts` drafts proposed behind a `matched`-token match.
    ///
    /// The lookup's rate is `E(k)/cost(k + 1)` with `E(k) = 1 + q + ... + q^k`
    /// at the bucket's rate and **no** chain, since the suffix is a pure
    /// function of the history. When no window of it wins but a full lookup
    /// window would need a size whose cost is only guessed (or old) and its
    /// acceptance is at least `PROBE_CHANCE`, the full window is tried: only the
    /// one round's speed is at stake, the verify keeps the output.
    pub fn choose_lookup(&self, mtp: (usize, f64), drafts: usize, matched: usize) -> Pick {
        assert!(drafts >= 1, "a lookup proposal carries a draft");
        let (mtp_t, base) = mtp;
        let q = self.lookup_rate(matched);
        let most = drafts.min(self.max_t - 1);
        let mut expected = 1.0;
        let mut power = 1.0;
        let mut best = 0.0f64;
        let mut best_t = 0usize;
        for k in 1..=most {
            power *= q;
            expected += power;
            let rate = expected / self.cost_ms(k + 1);
            if rate > best {
                best = rate;
                best_t = k + 1;
            }
        }
        if best_t > 0 && best > base * (1.0 + MARGIN) {
            return Pick {
                lookup: true,
                t: best_t,
            };
        }
        let full = most + 1;
        if full > mtp_t && self.unmeasured(full) && q >= PROBE_CHANCE {
            return Pick {
                lookup: true,
                t: full,
            };
        }
        Pick {
            lookup: false,
            t: mtp_t,
        }
    }

    /// The cumulative-chance threshold the draft chain runs to on this round.
    pub fn cum_threshold(&self) -> f64 {
        let base = CUM_BASE;
        if self.cum_exp < 0.5 {
            return base;
        }
        let ratio = self.cum_obs / self.cum_exp;
        let ramp = ((ratio - 0.9) / 0.2).clamp(0.0, 1.0);
        base + ramp * (CUM_LOW.min(base) - base)
    }

    /// Records one MTP round: the stated chances of the drafts it made, the
    /// window it verified, the drafts the target accepted, and the two walls
    /// (`rows_ms` the round without its chain, `chain_ms` the chain's own).
    pub fn observe_window(
        &mut self,
        chance: &[f32],
        t: usize,
        accepted: usize,
        rows_ms: f64,
        chain_ms: f64,
    ) {
        assert!(t >= 1 && t <= self.max_t, "a window of {t} rows");
        assert!(
            chance.len() + 1 >= t,
            "a window of {t} rows had {} stated chances",
            chance.len()
        );
        assert!(accepted < t, "a window of {t} rows accepted {accepted}");
        // The calibrated expectation the round's accepted drafts are compared
        // against, at the rates the round itself was priced with.
        let mut expected = 0.0;
        let mut product = 1.0;
        for prob in chance.iter().take(t - 1) {
            product *= self.chance_rate(*prob);
            expected += product;
        }
        // Drafts `0..accepted-1` stood given their prefix and draft `accepted`
        // (when the window carried it) did not; the drafts past it were never
        // tested.
        let tested = (t - 1).min(accepted + 1);
        for (at, prob) in chance.iter().take(tested).enumerate() {
            let bin = Self::chance_bin(*prob);
            self.c_ok[bin] = CHANCE_DECAY * self.c_ok[bin] + f64::from(u8::from(at < accepted));
            self.c_n[bin] = CHANCE_DECAY * self.c_n[bin] + 1.0;
        }
        // The cost first: the chain's share is taken against the one-row cost
        // this round's measurement has just moved, never against the prior's
        // unit (which is not milliseconds at all).
        self.observe(false, t, accepted, 0, rows_ms);
        if t > 1 {
            self.observe_chain(t - 1, chain_ms);
            // The chain threshold's own tally: the drafts the calibrated table
            // expected against the drafts the target took.
            self.cum_exp = CUM_ADAPT_DECAY * self.cum_exp + expected;
            self.cum_obs = CUM_ADAPT_DECAY * self.cum_obs + f64::from(accepted as u32);
        }
    }

    /// Records one lookup (suffix) round: the window of `t` rows, the drafts the
    /// target accepted, the match it came from, and the round's wall.
    pub fn observe_lookup(&mut self, t: usize, accepted: usize, matched: usize, rows_ms: f64) {
        assert!(t >= 1 && t <= self.max_t, "a window of {t} rows");
        assert!(accepted < t);
        self.observe(true, t, accepted, matched, rows_ms);
    }

    /// Records one plain round (a single verified row, no drafts): the anchor of
    /// the cost model's smallest size.
    pub fn observe_plain(&mut self, rows_ms: f64) {
        self.observe(false, 1, 0, 0, rows_ms);
    }

    /// Records the chain's own wall for `drafts` drafts as a share of the
    /// round's one-row cost, the unit the whole cost model is relative to.
    fn observe_chain(&mut self, drafts: usize, chain_ms: f64) {
        assert!(drafts >= 1 && drafts < self.max_t);
        if chain_ms <= 0.0 {
            return;
        }
        let share = chain_ms / self.cost_ms(1);
        assert!(share > 0.0);
        self.chain[drafts] = if self.chain_n[drafts] > 0.0 {
            (1.0 - CHAIN_ALPHA) * self.chain[drafts] + CHAIN_ALPHA * share
        } else {
            share
        };
        self.chain_n[drafts] += 1.0;
    }

    /// One round's cost: the scale follows every round, the size's own base its
    /// own rounds.
    fn observe(&mut self, lookup: bool, t: usize, accepted: usize, matched: usize, rows_ms: f64) {
        assert!(t >= 1 && t <= self.max_t);
        assert!(accepted < t);
        self.round += 1;
        if rows_ms > 0.0 {
            if self.scale <= 0.0 {
                self.scale = rows_ms / SHAPE[t];
            }
            if !self.recent(t) {
                self.base[t] = self.base(t);
                self.base_n[t] = BASE_PRIOR;
            }
            self.scale += SCALE_ALPHA * (rows_ms / self.base[t] - self.scale);
            let weight = COST_ALPHA.max(1.0 / (self.base_n[t] + 1.0));
            self.base[t] = (1.0 - weight) * self.base[t] + weight * rows_ms / self.scale;
            self.base_n[t] += 1.0;
            self.seen[t] = self.round;
            assert!(self.base[t] > 0.0 && self.scale > 0.0);
        }
        if lookup {
            let bucket = Self::bucket(matched);
            self.ok[bucket] = LOOKUP_DECAY * self.ok[bucket] + accepted as f64;
            self.bad[bucket] =
                LOOKUP_DECAY * self.bad[bucket] + f64::from(u8::from(accepted < t - 1));
        } else if t > 1 {
            let committed = accepted as f64 + 1.0;
            self.mtp_tok[t] = if self.mtp_n[t] > 0.0 {
                (1.0 - TOK_ALPHA) * self.mtp_tok[t] + TOK_ALPHA * committed
            } else {
                committed
            };
            self.mtp_n[t] += 1.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A policy whose cost model has measured a `t`-row round at `cost_of(t)`
    /// and whose MTP head has committed `committed(t)` tokens at that size:
    /// five rounds of each size `1..=MAX_WINDOW`, so every size is measured
    /// (`unmeasured` is false for all of them).
    fn measured_with(
        cost_of: impl Fn(usize) -> f64,
        committed: impl Fn(usize) -> usize,
    ) -> WindowPolicy {
        let mut policy = WindowPolicy::new();
        for _ in 0..5 {
            for t in 1..=MAX_WINDOW {
                // The stated chances are 0.9 (a bin no test prices by): a window
                // of `t` rows that committed `committed(t)` tokens.
                let chance = vec![0.9f32; t - 1];
                let accepted = committed(t).clamp(1, t) - 1;
                policy.observe_window(&chance, t, accepted, cost_of(t), 0.0);
            }
        }
        policy
    }

    /// [`measured_with`] with a head that commits `1 + 0.4 (t − 1)` tokens:
    /// the decay the measured MTP head shows (struct `T(8) = 3.54`).
    fn measured(cost_of: impl Fn(usize) -> f64) -> WindowPolicy {
        measured_with(cost_of, |t| 1 + (t - 1) * 2 / 5)
    }

    #[test]
    fn the_argmax_picks_the_deeper_window_when_the_chance_is_high_and_the_shallower_when_it_is_low()
    {
        let policy = measured(|t| 22.0 + 7.0 * (t as f64 - 1.0));
        // Every draft stated at 0.95: the calibrated rate is the stated chance
        // (no observations in the bin), so a 4-draft window has
        // E = 1 + .95 + .9025 + .857 + .814 = 4.52 over 43 ms.
        let confident = [0.95f32; 8];
        let deep = policy.window(&confident);
        // Every draft stated at 0.35: E(2) = 1.35 over 29 ms is the best there
        // is, and a 3rd draft adds 0.0428 for 7 ms.
        let weak = [0.35f32; 8];
        let shallow = policy.window(&weak);
        assert!(
            deep > shallow,
            "a confident chain must pick a deeper window than a weak one: {deep} vs {shallow}"
        );
        assert!(
            shallow <= 2,
            "a weak first draft cannot carry a deep window: {shallow}"
        );
        assert!(deep >= 3, "a confident chain earns a deep window: {deep}");
    }

    #[test]
    fn a_window_never_exceeds_the_rows_the_chances_support() {
        let policy = measured(|t| 22.0 + 7.0 * (t as f64 - 1.0));
        assert_eq!(policy.window(&[]), 1, "no chance: a plain step");
        assert!(
            policy.window(&[0.99]) <= 2,
            "one stated chance prices at most two rows"
        );
        assert!(policy.window(&[0.99, 0.99]) <= 3);
        for len in 1..=MTP_K_MAX {
            let chance = vec![0.99f32; len];
            assert!(policy.window(&chance) <= len + 1);
        }
    }

    #[test]
    fn the_cost_follows_a_measured_round_and_interpolates_an_unmeasured_depth() {
        let mut policy = WindowPolicy::new();
        // Measure only 2-row and 5-row rounds at 30 and 45 ms, five times each.
        for _ in 0..5 {
            policy.observe(false, 2, 0, 0, 30.0);
            policy.observe(false, 5, 0, 0, 45.0);
        }
        let two = policy.base[2];
        let five = policy.base[5];
        assert!(
            (two - five).abs() > 0.1,
            "two sizes measured differently: {two} vs {five}"
        );
        // The size between them is the line through them.
        let low = policy.cost_ms(2);
        let middle = policy.cost_ms(3);
        let high = policy.cost_ms(5);
        assert!(low < middle && middle < high, "{low} < {middle} < {high}");
        // The scale moved with the rounds, so the absolute costs are near the
        // measured ones and the ratio is the interpolation's.
        assert!(
            low > 20.0 && low < 40.0,
            "the 2-row cost follows 30 ms: {low}"
        );
        assert!((middle - (low + (high - low) / 3.0)).abs() < 1e-6);
        // A size never measured at all is priced off the shape, above the
        // largest measured size.
        assert!(policy.cost_ms(8) > high);
    }

    #[test]
    fn the_chain_stops_when_the_cumulative_chance_drops() {
        let policy = WindowPolicy::new();
        // No observations: the calibrated rate is the stated chance, so the
        // cumulative product is `p^k` and the chain runs while it holds
        // `cum_threshold`'s base (0.35).
        let threshold = policy.cum_threshold();
        assert!((threshold - CUM_BASE).abs() < 1e-12);
        let mut product = 1.0f64;
        let mut held = 0usize;
        for _ in 0..MTP_K_MAX {
            product *= policy.chance_rate(0.7);
            if product >= threshold {
                held += 1;
            }
        }
        assert_eq!(
            held, 2,
            "0.7^2 = 0.49 holds a 0.35 threshold, 0.7^3 = 0.343 does not"
        );
        // A confident chain holds further than a weak one.
        let mut confident = 1.0f64;
        let mut confident_held = 0usize;
        for _ in 0..MTP_K_MAX {
            confident *= policy.chance_rate(0.98);
            if confident >= threshold {
                confident_held += 1;
            }
        }
        assert!(confident_held > held, "{confident_held} vs {held}");
        // A request whose drafts are accepted more often than the table
        // predicted lowers the threshold, so the chain runs longer.
        let mut relaxed = policy.clone();
        for _ in 0..40 {
            relaxed.observe_window(&[0.7f32; 3], 4, 3, 40.0, 3.0);
        }
        assert!(
            relaxed.cum_threshold() < threshold,
            "{} < {threshold}",
            relaxed.cum_threshold()
        );
        assert!(relaxed.cum_threshold() >= CUM_LOW - 1e-12);
    }

    #[test]
    fn a_longer_suffix_match_earns_a_wider_window_and_a_full_mtp_head_outbids_a_short_one() {
        let cost = |t: usize| 22.0 + 7.0 * (t as f64 - 1.0);
        let policy = measured(cost);
        let mtp = policy.mtp_baseline();
        // A 20-token match sits in the third bucket (prior 0.93), an 8-token
        // match in the second (0.88), a 4-token match in the first (0.75). The
        // longer the match, the wider the window it earns.
        let long = policy.choose_lookup(mtp, 8, 20);
        let medium = policy.choose_lookup(mtp, 8, 8);
        let short = policy.choose_lookup(mtp, 8, 4);
        assert!(long.lookup, "a 0.93 match bids for the round: {long:?}");
        assert!(
            long.t >= 3,
            "a 0.93 match earns a multi-draft window: {long:?}"
        );
        assert!(
            medium.t <= long.t,
            "a 0.88 match cannot earn a wider window than a 0.93 one: {medium:?} vs {long:?}"
        );
        assert!(short.t <= medium.t, "{short:?} vs {medium:?}");
        // A lookup proposal of one draft never earns more than two rows.
        let single = policy.choose_lookup(mtp, 1, 20);
        assert!(single.t <= 2, "{single:?}");
        // A full-accepting MTP head outbids a short match: the lookup takes the
        // round only when its own rate beats the window it would replace.
        let full = measured_with(cost, |t| t);
        let mtp = full.mtp_baseline();
        assert!(
            mtp.1 > policy.mtp_baseline().1,
            "a head that fills every window has the higher rate: {mtp:?}"
        );
        let short = full.choose_lookup(mtp, 8, 4);
        assert!(
            !short.lookup,
            "a 0.75 match must not outbid a head that fills its windows: {short:?}"
        );
    }

    #[test]
    fn the_lookup_bucket_learns_from_what_the_target_accepted() {
        let mut policy = measured(|t| 22.0 + 7.0 * (t as f64 - 1.0));
        let before = policy.lookup_rate(4);
        // Ten 4-token matches whose continuation was wrong: the first bucket
        // drops below the MTP window and the proposal stops being taken.
        for _ in 0..12 {
            policy.observe_lookup(2, 0, 4, 29.0);
        }
        let after = policy.lookup_rate(4);
        assert!(after < before, "{after} < {before}");
        assert!(
            after < 0.4,
            "a bucket that keeps failing is priced out: {after}"
        );
        let mtp = policy.mtp_baseline();
        assert!(
            !policy.choose_lookup(mtp, 8, 4).lookup,
            "a priced-out bucket must not take the round"
        );
        // A bucket that keeps standing keeps its window.
        for _ in 0..6 {
            policy.observe_lookup(4, 3, 20, 43.0);
        }
        assert!(policy.lookup_rate(20) > 0.9);
    }

    #[test]
    fn there_is_no_absorbing_depth_a_miss_relaxes_and_the_window_retests() {
        let mut policy = measured(|t| 22.0 + 7.0 * (t as f64 - 1.0));
        // A stated-chance bin's first rounds: a single miss at a high chance
        // must not lock the window at one row for ever, and an unmeasured size
        // must still be probed while the chances are confident.
        let chance = [0.98f32; 4];
        let first = policy.window(&chance);
        assert!(
            first >= 3,
            "a 0.98 chain earns a deep window at the prior: {first}"
        );
        // The drafts fail: the bin's rate falls and the window shortens ...
        for _ in 0..8 {
            policy.observe_window(&chance, first, 0, 40.0, 4.0);
        }
        let after_misses = policy.window(&chance);
        assert!(
            after_misses < first,
            "the window must shorten: {after_misses} vs {first}"
        );
        // ... and when they stand again it grows back: no state holds it down.
        for _ in 0..40 {
            policy.observe_window(&chance, first, first - 1, 40.0, 4.0);
        }
        let after_stands = policy.window(&chance);
        assert_eq!(
            after_stands, first,
            "the window must recover: {after_stands}"
        );
    }

    #[test]
    fn a_confident_chain_is_not_capped_by_the_sizes_measured_so_far() {
        let mut policy = WindowPolicy::new();
        // Only the plain row and a two-row window have been measured: every
        // deeper size's cost is inferred, and a confident chain still earns a
        // window past them (a guessed cost must not hold the window at what it
        // has seen).
        for _ in 0..5 {
            policy.observe_plain(22.0);
            policy.observe_window(&[0.95f32], 2, 1, 30.0, 0.0);
        }
        assert!(policy.unmeasured(3), "three rows has never been measured");
        let confident = [0.95f32; 5];
        let t = policy.window(&confident);
        assert!(
            t >= 3,
            "a 0.95 chain prices a window past the measured sizes: {t}"
        );
        // And the sizes it has measured are reported as measured.
        assert!(!policy.unmeasured(1) && !policy.unmeasured(2));
        // A chain of drafts that will not stand does not earn one.
        let weak = [0.3f32; 5];
        assert_eq!(policy.window(&weak), 1);
    }

    #[test]
    fn may_verify_stops_a_chain_no_window_could_hold() {
        let policy = measured(|t| 22.0 + 7.0 * (t as f64 - 1.0));
        // A weak first draft: no window including it beats the plain one-row
        // window, so the chain stops after it.
        assert!(!policy.may_verify(&[0.1], 9));
        // A confident first draft: a window holding it pays, so the chain runs on.
        assert!(policy.may_verify(&[0.99], 9));
        // A window bound of one draft leaves no room for a deeper one.
        assert!(!policy.may_verify(&[0.99, 0.99], 2));
        // Two confident drafts and room for more: a deeper window still pays.
        assert!(policy.may_verify(&[0.99, 0.99], 9));
    }

    #[test]
    fn the_measured_chain_wall_prices_an_mtp_window_above_a_lookup_window_of_the_same_size() {
        let mut policy = measured(|t| 22.0 + 7.0 * (t as f64 - 1.0));
        let rows_only = policy.cost_ms(4);
        let mtp = policy.mtp_cost_ms(3);
        assert!(mtp > rows_only, "{mtp} > {rows_only}");
        // The chain's prior at four drafts is 4.15 ms; a measured chain moves it.
        for _ in 0..8 {
            policy.observe_window(&[0.9f32; 3], 4, 3, 43.0, 9.0);
        }
        assert!(
            policy.chain_ms(3) > 6.0,
            "the chain's wall followed the rounds: {}",
            policy.chain_ms(3)
        );
        assert!(policy.mtp_cost_ms(3) > rows_only + 6.0);
    }
}
