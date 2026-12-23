//! The sampler: one logits row in, one token out, seeded and replayable (I-046).
//!
//! **Why it is here, and the arithmetic for keeping it here.** The head has
//! 248,320 rows, so one row is 248,320 values — 496,640 B as bf16, the dtype the
//! device returns. The decode budget at 262k is ~6.7 ms/token, so the readback
//! is 496,640 B / 6.7 ms = **74 MB/s**: 1.0 % of the 6.73 GiB/s PCIe budget and
//! 0.017 % of the 427 GB/s HBM budget. Concurrency is explicitly not a
//! requirement of this engine, so at c1 a host-side sampler costs nothing
//! measurable and is the one form that can be tested against synthetic rows
//! without a device. A GPU sampler is a *concurrency* lever: it buys back a
//! channel that is 99 % idle, so it is not built.
//!
//! **What is not free, measured on this box** (Ryzen 9 5900X, `--release`, one
//! thread, tests running in parallel so these are upper bounds;
//! `the_row_cost_at_the_real_vocabulary_is_what_the_module_doc_records` prints
//! both):
//!
//! | operation | 248,320 rows |
//! |---|---|
//! | greedy draw — one comparison pass | 0.13 ms |
//! | top-p draw — shift, `exp`, sum, descending sort, draw | 18 ms |
//!
//! The readback is free; a sampling draw is not — 18 ms is 2.7x the whole
//! 6.7 ms/token budget, and the descending sort is nearly all of it. Every mode
//! that samples pays that, because the ordered row *is* the reduction order
//! (see below). Once decode reaches that budget the row has to arrive
//! pre-truncated (a device-side top-k, or `select_nth_unstable` then sort the
//! kept prefix); at today's ~5.5 s forward, 18 ms is 0.3 % of the step, so I-050
//! wires the full-width draw and records the truncation as a later decode-speed
//! lever, deliberately not built here. Greedy — the quality gate's path — never
//! sorts and never reads the RNG.
//!
//! **Replay.** A sample is a pure function of `(row, mode, seed)`. The RNG is
//! [`SplitMix64`] held by the [`Sampler`] as ordinary state: no global, no
//! `thread_rng`, no clock. The reduction order is fixed — sort by logit
//! descending, tie-break by token id ascending — so the same seed over the same
//! row yields the same token whatever the thread count, the row's arrival order
//! or the machine. One [`Sampler`] per request, because the seed is per request.
//!
//! **Numbers.** Probabilities are fp32 after a max-subtracted softmax (the
//! subtraction is what keeps `exp` from overflowing on a row of large logits),
//! and the draw is a 24-bit uniform compared against a running sum, so the
//! kernel of the method is exact and the error is one fp32 rounding of the
//! probabilities.
//!
//! **Non-finite logits.** `+inf` is the maximum and wins, exactly as the greedy
//! argmax sees it; `-inf` and `NaN` carry zero probability; a row with no usable
//! mass at all (every entry `-inf`, or a `+inf` maximum whose subtraction is
//! `NaN`) falls back to the argmax rather than dividing by a zero sum. A
//! diverged forward therefore yields the token the greedy path would, instead
//! of a `NaN` draw.
//!
//! **The knobs compose.** `temperature`, `top_k`, `top_p` and `min_p` are four
//! independent thresholds on one ranked probability vector, not four exclusive
//! modes: a request that sets both `top_p = 0.9` and `min_p = 0.1` gets both
//! cuts, in the order the OpenAI-ish samplers apply them (temperature, then
//! `top_k`, then `top_p`, then `min_p`). See [`Mode`] for why the composed kept
//! set is the shortest of the three prefixes.
//!
//! **Refusals are named, not defaulted.** `temperature < 0`, `top_p ∉ (0, 1]`,
//! `top_k = 0` and an empty row are [`Refusal`]s: a request that asks for
//! `top_k = 0` has a caller bug, and "then no truncation" would hide it in a
//! serving log forever. `temperature = 0` is *not* a refusal — it is the greedy
//! case, in every mode, which is the acceptance criterion the quality gate's
//! bit-identical argmax relies on.
//!
//! **Where it plugs in.** [`crate::engine::generate::Generator`] owns one
//! [`Sampler`] per request and feeds it the row `Sequence::step_logits` copied
//! to the host; the id it returns is the id appended for the next step.
//!
//! **The narrow kept set** (`Mode::narrow`, W20-SAMP): a sampled mode with a
//! `top_k` inside [``SAMPLED_NARROW_MAX``] takes one insertion pass for its
//! top-k instead of ranking the whole row — 241 us against 16.6 ms at the real
//! 248,320-token vocabulary — and [`Sampler::distribution`] returns that kept
//! set as a [`Distribution`]. That type is what a sampled speculative round
//! compares (`crate::engine::sampled`): the target's `p` and the drafter's `q`
//! are both distributions over a narrow list, which is why the bound exists.
//! The narrow path sums the row's mass in token-id order (a ranking-independent
//! order) and the wide path in ranked order; the two definitions agree to fp
//! rounding, and the narrow one is shared by the unassisted and the assisted
//! paths so a round's `p` is bit-identical to the row of a plain step.
//!
//! **Three RNG streams, one seed.** The draw stream is the unassisted one
//! ([`SplitMix64::new`] on the request's seed); the accept stream (`min(1, p/q)`
//! tests) and the draft stream (a drawn proposal from `q`) are seeded from the
//! same seed under a purpose tag, so an accept test can never share a uniform
//! with the residual draw it decides.

use std::cmp::Ordering;

/// The widest sampled support [`Mode::narrow`] admits: the most tokens a
/// sampled round's `p` and `q` distributions can hold.
///
/// 64 is basalt's `kSamplerNarrowMax`, and the bound exists for the same
/// reason here as there: a sampled speculative round compares the target's
/// distribution `p` against the drafter's `q` entry by entry, so both have to
/// be narrow lists rather than the whole vocabulary. A request whose mode is
/// wide (no `top_k`, or one past the bound) keeps the unassisted sampled path.
pub const SAMPLED_NARROW_MAX: u32 = 64;

/// The four sampling knobs, composed rather than exclusive.
///
/// **The order is temperature, `top_k`, `top_p`, `min_p`** — the order the
/// OpenAI-ish samplers apply them (the same one `vLLM`'s mask pair and
/// `llama.cpp`'s candidate list are built in). Temperature scales the logits
/// before any probability exists; the three truncations are then thresholds on
/// that one ranked probability vector, and each of them keeps a *prefix* of it:
///
/// * `top_k` keeps the `k` highest ranks;
/// * `top_p` keeps the shortest prefix whose cumulative probability reaches
///   `top_p`;
/// * `min_p` keeps every rank at least `min_p` times the top token's
///   probability.
///
/// Three prefix cuts on one vector compose to the shortest of the three, and no
/// stage renormalises before the next one reads it (each threshold is on the
/// row's own probabilities), so a request that sets `top_k = 40`, `top_p = 0.9`
/// and `min_p = 0.1` gets `min(40, p_prefix, m_prefix)` ranks — what a chain of
/// those three filters would keep as well. The mass is renormalised once, over
/// the final kept set, by [`Sampler::sample`].
///
/// Every knob is an `Option`: `None` is "not asked for". That keeps the refusal
/// of a meaningless value possible — `top_k = 0` and `top_p = 0.0` truncate
/// everything and are [`Refusal`]s, so a caller has to mean *no* cut rather
/// than pass the value that would cut it all.
///
/// `temperature = 0` is greedy whatever else is set (see [`Mode::composed`] and
/// [`Sampler::sample`]), so the greedy case has one spelling and one behaviour
/// however it is reached.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mode {
    temperature: f32,
    /// `None` leaves the row untruncated; `Some(0)` is refused.
    top_k: Option<u32>,
    /// `None` leaves the row untruncated; `Some(top_p)` must be in `(0, 1]`.
    top_p: Option<f32>,
    /// `None` leaves the row untruncated; `Some(min_p)` must be in `[0, 1]`.
    min_p: Option<f32>,
}

impl Mode {
    /// The highest logit, ties to the lowest token id. No RNG, no arithmetic on
    /// the values: the quality gate's path.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            min_p: None,
        }
    }

    /// Temperature only: every token with non-zero probability can be drawn.
    pub fn temperature(temperature: f32) -> Self {
        Self {
            temperature,
            ..Self::greedy()
        }
    }

    /// Temperature, then the `top_k` highest logits.
    pub fn top_k(temperature: f32, top_k: u32) -> Self {
        Self {
            top_k: Some(top_k),
            ..Self::temperature(temperature)
        }
    }

    /// Temperature, then the shortest descending prefix reaching `top_p`.
    pub fn top_p(temperature: f32, top_p: f32) -> Self {
        Self {
            top_p: Some(top_p),
            ..Self::temperature(temperature)
        }
    }

    /// Temperature, then every token at least `min_p` times the top one.
    pub fn min_p(temperature: f32, min_p: f32) -> Self {
        Self {
            min_p: Some(min_p),
            ..Self::temperature(temperature)
        }
    }

    /// All four knobs as a request sets them, composed.
    ///
    /// `temperature = 0` is greedy and the other three are not consulted: the
    /// argmax answers a greedy request whatever truncation it asked for. Above
    /// zero each value that means "not asked for" — `top_k = 0`, `top_p = 1.0`
    /// (the whole row), `min_p = 0.0` — is left off and the rest compose in the
    /// order this type documents. A value that is set and meaningless
    /// (`top_p = 0.0`, `min_p = 1.5`) is *not* dropped here: [`Sampler::new`]
    /// refuses it by name.
    pub fn composed(temperature: f32, top_k: u32, top_p: f32, min_p: f32) -> Self {
        if temperature == 0.0 {
            return Self::greedy();
        }
        Self {
            temperature,
            top_k: (top_k > 0).then_some(top_k),
            top_p: (top_p != 1.0).then_some(top_p),
            min_p: (min_p > 0.0).then_some(min_p),
        }
    }

    /// True for the greedy case (`temperature = 0`): the device argmax answers
    /// it and no logits row needs to cross to the host for a draw.
    pub fn is_greedy(self) -> bool {
        self.temperature == 0.0
    }

    /// True when the mode samples and its kept set has a **proven** bound of at
    /// most [`SAMPLED_NARROW_MAX`] tokens: `top_k` is set inside the bound.
    ///
    /// `top_p` and `min_p` only shorten the prefix `top_k` names, so a `top_k`
    /// inside the bound bounds the kept set whatever the row; without `top_k`
    /// the support is the whole vocabulary — wide — even when a `top_p`
    /// usually cuts it. A narrow mode is the only one a sampled speculative
    /// round can carry (`crate::engine::sampled`).
    pub fn narrow(self) -> bool {
        !self.is_greedy() && matches!(self.top_k, Some(top_k) if top_k <= SAMPLED_NARROW_MAX)
    }

    /// Refuses a parameter that has no meaning. Called once, by
    /// [`Sampler::new`], so no [`Sampler`] can hold an invalid mode.
    fn validate(self) -> Result<(), Refusal> {
        if !(0.0..=f32::MAX).contains(&self.temperature) {
            return Err(Refusal::InvalidTemperature(self.temperature));
        }
        if let Some(top_k) = self.top_k
            && top_k == 0
        {
            return Err(Refusal::ZeroTopK);
        }
        // `(0, 1]`, with 0 excluded on purpose: a nucleus of zero mass is a
        // caller bug, not a greedy request (`temperature = 0` says that).
        if let Some(top_p) = self.top_p
            && (!top_p.is_finite() || top_p <= 0.0 || top_p > 1.0)
        {
            return Err(Refusal::TopPOutOfRange(top_p));
        }
        if let Some(min_p) = self.min_p
            && (!min_p.is_finite() || min_p < 0.0 || min_p > 1.0)
        {
            return Err(Refusal::MinPOutOfRange(min_p));
        }
        Ok(())
    }

    /// How many of the ranked tokens survive the composed truncations: the
    /// shortest prefix any of the three asks for.
    ///
    /// Each stage reads the prefix the previous one left. That cannot undo a
    /// cut already made (every cut only shortens the tail) and leaves the top
    /// token — the reference `min_p` is relative to — in place. The result is
    /// at least one, and greedy is answered before the draw, so the caller
    /// never sees an empty kept set.
    fn keep(self, probabilities: &[f32]) -> usize {
        let mut keep = probabilities.len();
        if let Some(top_k) = self.top_k {
            keep = keep.min(top_k as usize);
        }
        if let Some(top_p) = self.top_p {
            keep = keep.min(top_p_prefix(&probabilities[..keep], top_p));
        }
        if let Some(min_p) = self.min_p {
            keep = keep.min(min_p_prefix(&probabilities[..keep], min_p));
        }
        keep.max(1)
    }
}

/// Why a sampler could not be built, or a row could not be drawn from.
///
/// One variant per parameter with no meaning, so a log line names the caller's
/// bug instead of a generic "invalid sampling parameters".
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum Refusal {
    /// The row had no entries: there is no token to draw.
    #[error("cannot sample from a row of zero logits")]
    EmptyLogits,
    /// `temperature` was negative, infinite or `NaN`. Zero is greedy, and any
    /// positive finite value samples.
    #[error("temperature {0} is not a temperature: 0 is greedy, positive samples")]
    InvalidTemperature(f32),
    /// `top_k = 0` truncates every token, which cannot be what was meant.
    #[error("top_k must be at least 1; 0 truncates every token")]
    ZeroTopK,
    /// `top_p` outside `(0, 1]`; `1.0` means "keep everything" and is accepted.
    #[error("top_p {0} is outside (0, 1]")]
    TopPOutOfRange(f32),
    /// `min_p` outside `[0, 1]`; `0.0` keeps everything and is accepted.
    #[error("min_p {0} is outside [0, 1]")]
    MinPOutOfRange(f32),
    /// The row is wider than `u32::MAX` entries, which no token id can address.
    #[error("the logits row has more than u32::MAX entries")]
    VocabularyTooLarge,
}

/// A sampled draw's support: the mode's kept tokens of one logits row, in
/// ranked order (logit descending, token id ascending), with the probabilities
/// the draw is taken over — renormalised so they sum to one.
///
/// This is what a sampled speculative round compares: the target's `p` and the
/// drafter's `q` are both one of these (`crate::engine::sampled`), which is why
/// [`Mode::narrow`] bounds its length. A greedy row is the point mass on the
/// argmax, which is the id [`Sampler::sample`] answers for it.
#[derive(Debug, Clone, PartialEq)]
pub struct Distribution {
    ids: Vec<u32>,
    probs: Vec<f32>,
}

impl Distribution {
    /// The kept token ids, in ranked order.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// The probabilities over [`Self::ids`], summing to one.
    pub fn probs(&self) -> &[f32] {
        &self.probs
    }

    /// How many tokens the support holds.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// True for an empty support, which no distribution this module builds is.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The token's probability under this distribution, `0.0` when the token is
    /// outside the support. The linear scan is right for the narrow lists this
    /// type carries (at most [`SAMPLED_NARROW_MAX`] entries).
    pub fn probability_of(&self, token: u32) -> f32 {
        assert!(!self.is_empty());
        assert_eq!(self.ids.len(), self.probs.len());
        self.ids
            .iter()
            .position(|id| *id == token)
            .map_or(0.0, |at| self.probs[at])
    }

    /// The one-token distribution: a greedy row, or a sampled row with no
    /// usable mass (which the sampler answers with the argmax).
    fn point_mass(token: u32) -> Self {
        Self {
            ids: vec![token],
            probs: vec![1.0],
        }
    }
}

/// One request's sampler: the mode, and the RNG streams its draws advance.
///
/// **Three streams, one seed.** The draw stream is the unassisted one
/// ([`SplitMix64::new`] on the request's seed): one uniform per token, so a
/// speculative round that draws each position's token from it emits exactly
/// the unassisted stream (`crate::engine::sampled`'s compare mode). A sampled
/// round with a drawn drafter also needs an accept test and a draft draw per
/// position; those take streams of their own, seeded from the same seed under
/// a purpose tag, so an accept test can never be correlated with the residual
/// uniform the same position draws on rejection.
#[derive(Debug)]
pub struct Sampler {
    mode: Mode,
    /// The draw stream: the unassisted one, one uniform a token.
    rng: SplitMix64,
    /// The accept-test stream of a drawn draft (`min(1, p/q)`).
    keep: SplitMix64,
    /// The stream a drawn draft's proposal is drawn with.
    draft: SplitMix64,
}

/// The purpose tags the two extra streams are seeded under: `"keepspec"` and
/// `"draftspe"`. A tag is xor-ed into the request's seed and the pair is mixed
/// once, so two purposes never share a stream and no stream is the draw one.
const KEEP_STREAM: u64 = 0x6b65_6570_7370_6563;
const DRAFT_STREAM: u64 = 0x6472_6166_7473_7065;

/// The seed of one purpose stream of a request.
fn purpose_seed(seed: u64, purpose: u64) -> u64 {
    assert!(purpose != 0, "a stream has a purpose tag");
    SplitMix64::new(seed ^ purpose).next_u64()
}

impl Sampler {
    /// A sampler for one request.
    ///
    /// `seed` is the request's seed: two requests with the same mode and the
    /// same seed replay the same tokens over the same rows, which is why this
    /// is per request and not shared.
    pub fn new(mode: Mode, seed: u64) -> Result<Self, Refusal> {
        mode.validate()?;
        Ok(Self {
            mode,
            rng: SplitMix64::new(seed),
            keep: SplitMix64::new(purpose_seed(seed, KEEP_STREAM)),
            draft: SplitMix64::new(purpose_seed(seed, DRAFT_STREAM)),
        })
    }

    /// The composed mode this sampler applies.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Draws one token from one logits row.
    ///
    /// The row is ranked by logit descending with the token id breaking ties,
    /// truncated according to [`Sampler::mode`], renormalised, and drawn from
    /// with one uniform from the sampler's RNG. `temperature = 0` (in any mode)
    /// is the argmax of the raw values and consumes no randomness — and so is a
    /// sampled row with no usable mass.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, Refusal> {
        if logits.is_empty() {
            return Err(Refusal::EmptyLogits);
        }
        // One token id per entry, and every rank below is used as one.
        if u32::try_from(logits.len()).is_err() {
            return Err(Refusal::VocabularyTooLarge);
        }
        if self.mode.temperature == 0.0 {
            // Greedy: the raw comparison, no RNG, no arithmetic, so the answer
            // is bit-identical to any argmax over the same IEEE 754 values.
            return Ok(argmax(logits));
        }
        let Some(dist) = self.kept_distribution(logits) else {
            // No usable mass: every entry `-inf`/`NaN`, or a `+inf` maximum.
            // The argmax is the only deterministic answer, and it is the one
            // the greedy path gives on the same row.
            return Ok(argmax(logits));
        };
        Ok(self.draw(&dist))
    }

    /// The mode's kept set and probabilities on one logits row: what
    /// [`Self::sample`] draws from, and what a sampled round's `p` is.
    ///
    /// A narrow mode takes the one-pass top-k ([`narrow_distribution`]); a wide
    /// one ranks the whole row. Greedy is the point mass on the argmax, and a
    /// row with no usable mass is the same point mass: both are the id
    /// [`Self::sample`] answers without consuming a uniform.
    pub fn distribution(&self, logits: &[f32]) -> Result<Distribution, Refusal> {
        if logits.is_empty() {
            return Err(Refusal::EmptyLogits);
        }
        if u32::try_from(logits.len()).is_err() {
            return Err(Refusal::VocabularyTooLarge);
        }
        if self.mode.temperature == 0.0 {
            return Ok(Distribution::point_mass(argmax(logits)));
        }
        match self.kept_distribution(logits) {
            Some(dist) => Ok(dist),
            None => Ok(Distribution::point_mass(argmax(logits))),
        }
    }

    /// The kept distribution, or `None` when the row has no usable mass.
    fn kept_distribution(&self, logits: &[f32]) -> Option<Distribution> {
        if self.mode.narrow() {
            narrow_distribution(logits, self.mode)
        } else {
            wide_distribution(logits, self.mode)
        }
    }

    /// One draw from `dist`, with one uniform from the draw stream.
    pub fn draw(&mut self, dist: &Distribution) -> u32 {
        assert!(!dist.is_empty());
        assert_eq!(dist.ids.len(), dist.probs.len());
        let draw = self.rng.uniform();
        pick_from(dist.ids(), dist.probs(), draw)
    }

    /// One uniform from the **accept stream**: the test `min(1, p/q)` of a
    /// drawn draft compares against.
    pub fn accept_uniform(&mut self) -> f32 {
        self.keep.uniform()
    }

    /// One uniform from the **draw stream**: the residual draw of a rejected
    /// position, and any draw over a distribution the round builds itself.
    pub fn draw_uniform(&mut self) -> f32 {
        self.rng.uniform()
    }

    /// One draft proposal drawn from the drafter's distribution `q`, with one
    /// uniform from the **draft stream**.
    pub fn draft_draw(&mut self, q: &Distribution) -> u32 {
        assert!(!q.is_empty());
        assert_eq!(q.ids.len(), q.probs.len());
        let uniform = self.draft.uniform();
        pick_from(q.ids(), q.probs(), uniform)
    }
}

/// The categorical draw from one support and its probabilities, with the
/// uniform `[0, 1)` already drawn.
///
/// The last token takes the interval fp32 rounding leaves below 1.0, which is
/// the same rule the sampler has always used. Public because a sampled round's
/// residual draw (`engine::sampled`) is a categorical over a weight vector it
/// builds itself.
pub fn pick_from(ids: &[u32], probs: &[f32], draw: f32) -> u32 {
    assert!(!ids.is_empty());
    assert_eq!(ids.len(), probs.len());
    assert!((0.0..1.0).contains(&draw));
    let mut cumulative = 0.0f32;
    for (at, probability) in probs.iter().enumerate() {
        cumulative += probability;
        if draw < cumulative {
            return ids[at];
        }
    }
    ids[ids.len() - 1]
}

/// The narrow mode's kept distribution: the top-`top_k` logits taken in one
/// insertion pass, then the mode's truncations over that prefix.
///
/// **Same definition as the wide path, a different cost.** The kept set is a
/// prefix of the row's ranked order, so the top-`top_k` logits hold everything
/// the mode keeps; the probabilities are the same `exp((logit − max)/T)` divided
/// by the row's total mass and renormalised over the kept set. The row's mass
/// is summed **in token-id order** here (a ranking-independent order, so a
/// round's target rows cost one pass and no sort) and in ranked order on the
/// wide path; that is the only arithmetic difference, and it is why the
/// sampled speculative path and the unassisted narrow path share this function
/// — the two must compute bit-identical `p`.
///
/// The row's mass is only summed when `top_p` or `min_p` reads it: `top_k`
/// alone keeps a prefix and renormalises within it, so the total cancels.
fn narrow_distribution(logits: &[f32], mode: Mode) -> Option<Distribution> {
    let top_k = mode.top_k?;
    let width = top_k as usize;
    assert!(width >= 1 && width <= SAMPLED_NARROW_MAX as usize);
    assert!(!logits.is_empty());
    let keep_width = width.min(logits.len());
    let best = top_k_ranked(logits, keep_width);
    let max = best[0].1;
    if !max.is_finite() {
        // A `+inf` maximum (its subtraction is NaN) or a row of `-inf`/`NaN`:
        // no usable mass, which the caller answers with the argmax.
        return None;
    }
    let temperature = mode.temperature;
    let weights: Vec<f32> = best
        .iter()
        .map(|(_, logit)| {
            let shifted = (logit - max) / temperature;
            if shifted.is_nan() { 0.0 } else { shifted.exp() }
        })
        .collect();
    let total = if mode.top_p.is_some() || mode.min_p.is_some() {
        row_mass(logits, max, temperature)
    } else {
        weights.iter().sum()
    };
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let probabilities: Vec<f32> = weights.iter().map(|weight| weight / total).collect();
    let keep = mode.keep(&probabilities);
    let kept_total: f32 = probabilities[..keep].iter().sum();
    if !kept_total.is_finite() || kept_total <= 0.0 {
        return None;
    }
    let ids: Vec<u32> = best[..keep].iter().map(|(token, _)| *token).collect();
    let probs: Vec<f32> = probabilities[..keep]
        .iter()
        .map(|probability| probability / kept_total)
        .collect();
    assert!(!ids.is_empty() && ids.len() == probs.len());
    Some(Distribution { ids, probs })
}

/// The `width` best `(token id, logit)` pairs of `logits` in ranked order
/// (logit descending, token id ascending), by one insertion pass.
///
/// A candidate that does not outrank the current worst kept pair is rejected
/// by one comparison — the common case for 248,320 entries against a list of at
/// most [`SAMPLED_NARROW_MAX`] — so the cost is one scan plus ~`width` small
/// shifts, not a sort: measured 0.21 ms at top_k 20 against the full rank's
/// 16.6 ms.
fn top_k_ranked(logits: &[f32], width: usize) -> Vec<(u32, f32)> {
    assert!(width >= 1 && width <= logits.len());
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(width);
    for (token, &raw) in logits.iter().enumerate() {
        let logit = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        let id = token as u32;
        if best.len() == width {
            let (worst_id, worst) = best[width - 1];
            if !(logit > worst || (logit == worst && id < worst_id)) {
                continue;
            }
        }
        // The first kept pair this one outranks: the list is in rank order, so
        // the insertion point is found from the tail.
        let mut at = best.len();
        while at > 0 {
            let (other_id, other) = best[at - 1];
            if logit > other || (logit == other && id < other_id) {
                at -= 1;
            } else {
                break;
            }
        }
        if best.len() < width {
            best.push((id, logit));
        }
        let mut shift = best.len() - 1;
        while shift > at {
            best[shift] = best[shift - 1];
            shift -= 1;
        }
        best[at] = (id, logit);
    }
    assert_eq!(best.len(), width);
    best
}

/// The row's whole probability mass, `sum exp((logit − max)/T)` over every
/// entry, summed in token-id order.
fn row_mass(logits: &[f32], max: f32, temperature: f32) -> f32 {
    assert!(max.is_finite());
    assert!(temperature > 0.0);
    let mut total = 0.0f32;
    for &raw in logits {
        let logit = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        let shifted = (logit - max) / temperature;
        let weight = if shifted.is_nan() { 0.0 } else { shifted.exp() };
        total += weight;
    }
    total
}

/// The wide mode's kept distribution: the whole row ranked by [`ranked`], the
/// probabilities of [`probabilities`], the mode's truncations, renormalised.
fn wide_distribution(logits: &[f32], mode: Mode) -> Option<Distribution> {
    let ranked = ranked(logits);
    let probabilities = probabilities(&ranked, mode.temperature)?;
    let keep = mode.keep(&probabilities);
    let kept_total: f32 = probabilities[..keep].iter().sum();
    let ids: Vec<u32> = ranked[..keep].iter().map(|(token, _)| *token).collect();
    let probs: Vec<f32> = probabilities[..keep]
        .iter()
        .map(|probability| probability / kept_total)
        .collect();
    assert!(!ids.is_empty() && ids.len() == probs.len());
    Some(Distribution { ids, probs })
}

/// The row's tokens by logit descending, token id ascending on a tie.
///
/// This is the sampler's only reduction order, and the reason the same seed on
/// the same row gives the same token on any thread count: the comparison is
/// total (a `NaN` entry is moved to `-inf` first, and `-0.0` equals `0.0` under
/// IEEE 754, so those two tie and fall through to the id), and there is exactly
/// one order for a given row. Token ids are `u32` because [`Sampler::sample`]
/// refused rows wider than `u32::MAX`.
fn ranked(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(token, &logit)| {
            let logit = if logit.is_nan() {
                f32::NEG_INFINITY
            } else {
                logit
            };
            (token as u32, logit)
        })
        .collect();
    ranked.sort_unstable_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(Ordering::Equal)
            .then(left.0.cmp(&right.0))
    });
    ranked
}

/// The max-subtracted softmax of a ranked row, in the same order.
///
/// `None` when the row has no usable mass: every weight `0`, or a total that is
/// not finite, which only a `+inf` (or all-`-inf`) row can produce.
fn probabilities(ranked: &[(u32, f32)], temperature: f32) -> Option<Vec<f32>> {
    let max = ranked[0].1;
    let mut weights = Vec::with_capacity(ranked.len());
    let mut total = 0.0f32;
    for &(_, logit) in ranked {
        let shifted = (logit - max) / temperature;
        // `+inf - +inf` is NaN and `-inf / +inf` is NaN: a subtraction that is
        // not a number has no weight, rather than poisoning the sum.
        let weight = if shifted.is_nan() { 0.0 } else { shifted.exp() };
        total += weight;
        weights.push(weight);
    }
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    Some(weights.into_iter().map(|weight| weight / total).collect())
}

/// The shortest prefix of `probabilities` whose total reaches `top_p`, at least
/// one token.
///
/// The prefix is over the ranked order, so the same row always truncates at the
/// same point. A `top_p` larger than the row's total mass (only possible from
/// rounding) keeps everything.
fn top_p_prefix(probabilities: &[f32], top_p: f32) -> usize {
    let mut cumulative = 0.0f32;
    for (rank, &probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if cumulative >= top_p {
            return rank + 1;
        }
    }
    probabilities.len()
}

/// The longest prefix of `probabilities` whose every entry is at least
/// `min_p` times the top token's probability, at least one token.
///
/// The row is ranked descending, so the kept set is a prefix and the first
/// entry below the floor ends it. A `min_p` of `0.0` keeps everything, and
/// `1.0` keeps only tokens tied with the top one.
fn min_p_prefix(probabilities: &[f32], min_p: f32) -> usize {
    let Some(&top) = probabilities.first() else {
        return 0;
    };
    let floor = top * min_p;
    let mut keep = 0;
    for &probability in probabilities {
        if probability < floor {
            break;
        }
        keep += 1;
    }
    keep.max(1)
}

/// The highest logit, ties to the lowest token id.
///
/// Written as a comparison pass over the raw values, never through the
/// probabilities, so ties, `±inf`, `-0.0`, denormals and magnitudes near
/// `f32::MAX` compare exactly as IEEE 754 defines them. `NaN` never wins (no
/// comparison with it is true), so an all-`NaN` row answers token 0.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (token, &logit) in logits.iter().enumerate() {
        if logit > logits[best] {
            best = token;
        }
    }
    best as u32
}

/// The sampler's random number generator: SplitMix64 (Steele, Lea and Flood,
/// 2014).
///
/// Explicit state, explicit seed, no global and no `thread_rng`: the stream is a
/// pure function of the seed (including seed 0), so a request replays. One
/// 64-bit output per draw, of which the top 24 bits become a uniform in
/// `[0, 1)` — exactly `k / 2^24`, which fp32 represents without rounding, so the
/// interval is closed at 0 and open at 1 at both ends.
#[derive(Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// The stream belonging to `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 bits: the golden-ratio Weyl sequence, then two mix rounds.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// A uniform in `[0, 1)` with 24 bits of resolution — fp32's mantissa width.
    pub fn uniform(&mut self) -> f32 {
        /// `2^-24`: the largest reciprocal whose product is exact here.
        const SCALE: f32 = 1.0 / 16_777_216.0;
        (self.next_u64() >> 40) as f32 * SCALE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The seed every distribution test uses: fixed, so a run is a replay.
    const SEED: u64 = 0x5EED_1234_ABCD_0001;

    /// A fixed row whose log-probabilities are handed out explicitly, so the
    /// tests can compare against probabilities they chose rather than against
    /// the sampler's own softmax.
    fn row_with(probabilities: &[f32]) -> Vec<f32> {
        probabilities.iter().map(|p| p.ln()).collect()
    }

    fn draws(mode: Mode, logits: &[f32], count: usize) -> Vec<u32> {
        let mut sampler = Sampler::new(mode, SEED).expect("the mode is valid");
        (0..count)
            .map(|_| sampler.sample(logits).expect("the row is valid"))
            .collect()
    }

    fn frequencies(tokens: &[u32], width: usize) -> Vec<f32> {
        let mut counts = vec![0usize; width];
        for &token in tokens {
            counts[token as usize] += 1;
        }
        let total = tokens.len() as f32;
        counts.iter().map(|&count| count as f32 / total).collect()
    }

    /// Acceptance 1: `temperature = 0` is bit-identical to the argmax of the raw
    /// values on a hostile row.
    ///
    /// The expectations are hand-written per row (the hostile values are chosen
    /// so the answer is obvious), and a pseudo-random sweep of hostile rows is
    /// compared against a reference argmax written here — not the module's — so
    /// the test cannot agree with a mistake by calling the same code twice.
    #[test]
    fn temperature_zero_is_the_argmax_of_a_hostile_row() {
        let rows: [(&str, Vec<f32>, u32); 12] = [
            ("a plain maximum", vec![1.0, 3.0, 2.0], 1),
            ("ties go to the lowest id", vec![0.5, 2.0, 2.0, 2.0], 1),
            ("a row of identical values", vec![7.0; 4], 0),
            (
                "-0.0 and 0.0 tie, so the lower id wins",
                vec![-0.0, 0.0, -0.0],
                0,
            ),
            ("+inf beats finite values", vec![1.0, f32::INFINITY, 2.0], 1),
            (
                "the first +inf wins the tie",
                vec![f32::INFINITY, 1.0, f32::INFINITY],
                0,
            ),
            ("a row of -inf", vec![f32::NEG_INFINITY; 3], 0),
            (
                "-inf loses to a finite value",
                vec![f32::NEG_INFINITY, -3.0, f32::NEG_INFINITY],
                1,
            ),
            ("magnitudes near f32::MAX", vec![3.0e38, 3.4e38, 3.0e38], 1),
            ("denormals", vec![1e-45, 5e-45, 1e-45], 1),
            ("a denormal beats zero", vec![0.0, 1e-45, 0.0], 1),
            ("a huge negative loses", vec![-3.4e38, -1.0, -3.0e38], 1),
        ];

        let modes = [
            Mode::greedy(),
            Mode::temperature(0.0),
            Mode::top_k(0.0, 3),
            Mode::top_p(0.0, 0.5),
            Mode::min_p(0.0, 0.5),
        ];
        for (name, logits, expected) in &rows {
            for mode in modes {
                let mut sampler = Sampler::new(mode, SEED).expect("the mode is valid");
                // Bit-identical means the same token on every draw, not just the
                // first: a greedy path that consumed the RNG would still be a
                // sampler, and would fail here on the second draw.
                for draw in 0..16 {
                    assert_eq!(
                        sampler.sample(logits),
                        Ok(*expected),
                        "{name} under {mode:?} at draw {draw}"
                    );
                }
            }
        }

        // A hostile sweep against a reference argmax that is not the module's.
        fn reference_argmax(logits: &[f32]) -> u32 {
            let mut best = 0usize;
            for (token, &logit) in logits.iter().enumerate() {
                if logit > logits[best] {
                    best = token;
                }
            }
            best as u32
        }
        let hostile = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            1e-45,
            -1e-45,
            f32::MAX,
            f32::MIN,
            1.0,
            -1.0,
            1e30,
            -1e30,
        ];
        let mut state = 0x00C0_FFEE_1234_5678u64;
        for case in 0..200 {
            let mut logits = Vec::with_capacity(17);
            for _ in 0..17 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let value = hostile[((state >> 60) as usize) % hostile.len()];
                logits.push(value);
            }
            let mut sampler = Sampler::new(Mode::greedy(), SEED).expect("the mode is valid");
            assert_eq!(
                sampler.sample(&logits),
                Ok(reference_argmax(&logits)),
                "hostile case {case}: {logits:?}"
            );
        }
    }

    /// Acceptance 2: same seed replays 1,000 draws, a different seed does not —
    /// and the stream is not a constant.
    #[test]
    fn a_seed_replays_a_thousand_draws_and_another_seed_does_not() {
        const DRAWS: usize = 1_000;
        // A graded 32-token row, so the top-8 carries a spread of probabilities
        // rather than one dominant token.
        let logits: Vec<f32> = (0..32).map(|token| 4.0 - token as f32 * 0.2).collect();
        let mode = Mode::top_k(0.9, 8);

        let first = draws(mode, &logits, DRAWS);
        let replay = draws(mode, &logits, DRAWS);
        assert_eq!(first, replay, "the same seed must replay the same tokens");

        let mut distinct: Vec<u32> = first.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(
            distinct.len() > 1,
            "a sampler that returns a constant passes a replay test: {distinct:?}"
        );

        let other = draws(mode, &logits, DRAWS);
        let mut next_seed = Sampler::new(mode, SEED + 1).expect("the mode is valid");
        let next_seed: Vec<u32> = (0..DRAWS)
            .map(|_| next_seed.sample(&logits).expect("the row is valid"))
            .collect();
        let differing = other
            .iter()
            .zip(&next_seed)
            .filter(|(left, right)| left != right)
            .count();
        assert!(
            differing > 0,
            "seed {} and {} produced the same {DRAWS} tokens",
            SEED,
            SEED + 1
        );
    }

    /// Acceptance 3: empirical frequencies against a row whose probabilities are
    /// chosen here, plus the two limits.
    ///
    /// **The band.** 20,000 draws of a categorical whose probabilities are
    /// `[0.4, 0.3, 0.2, 0.1]`. The binomial standard error of an observed
    /// frequency is `sqrt(p(1-p)/n)`, which is at most
    /// `sqrt(0.25/20,000) = 0.00354` and is `0.00346` for the widest of these
    /// four. The band is `+/-0.012`, i.e. 3.4 standard errors at worst: wide
    /// enough that a correct sampler does not fail on the draw, narrow enough
    /// that every plausible defect is far outside it — a sampler that ignored
    /// temperature and returned the argmax would miss `0.4` by `0.6`, which is
    /// 170 standard errors.
    #[test]
    fn a_chosen_row_draws_at_its_own_probabilities() {
        const DRAWS: usize = 20_000;
        const BAND: f32 = 0.012;
        let expected = [0.4f32, 0.3, 0.2, 0.1];
        let logits = row_with(&expected);

        let observed = frequencies(
            &draws(Mode::temperature(1.0), &logits, DRAWS),
            expected.len(),
        );
        for (token, (got, want)) in observed.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= BAND,
                "token {token}: observed {got}, expected {want}, band {BAND}"
            );
        }

        // `temperature -> 0` collapses onto the argmax: with a gap of 0.105 in
        // log space the runner-up's weight underflows to exactly zero at
        // temperature 1e-3, so this is not a probabilistic claim.
        let collapsed = frequencies(
            &draws(Mode::temperature(1e-3), &logits, DRAWS),
            expected.len(),
        );
        assert_eq!(collapsed[0], 1.0, "temperature -> 0 must be the argmax");
        assert_eq!(
            collapsed[1..],
            [0.0, 0.0, 0.0],
            "temperature -> 0 left mass outside the argmax"
        );

        // A large temperature flattens: at 1000 the row is uniform to within
        // 0.3 %, so every frequency lands near 1/4 inside the same band.
        let flat = frequencies(
            &draws(Mode::temperature(1000.0), &logits, DRAWS),
            expected.len(),
        );
        for (token, got) in flat.iter().enumerate() {
            assert!(
                (got - 0.25).abs() <= BAND,
                "token {token}: temperature 1000 gave {got}, expected ~0.25"
            );
        }
    }

    /// Acceptance 4: top-p truncation on a row whose top two probabilities are
    /// 0.90 and 0.09.
    ///
    /// Token 1 is the acceptance criterion's "token 2" (ids are zero-based).
    /// `top_p = 0.5` stops after the 0.90 token, so the second token's mass is
    /// zero and it can never be drawn; `top_p = 0.99` keeps it, and it is then
    /// drawn about 9 % of the time.
    #[test]
    fn top_p_cuts_the_tail_at_the_nucleus() {
        const DRAWS: usize = 10_000;
        let logits = row_with(&[0.90, 0.09, 0.01]);

        let narrow = draws(Mode::top_p(1.0, 0.5), &logits, DRAWS);
        assert_eq!(
            narrow.iter().filter(|&&token| token == 1).count(),
            0,
            "top_p = 0.5 emitted the 0.09 token"
        );
        assert_eq!(
            narrow.iter().filter(|&&token| token == 0).count(),
            DRAWS,
            "top_p = 0.5 must keep the 0.90 token and only it"
        );

        let wide = draws(Mode::top_p(1.0, 0.99), &logits, DRAWS);
        let second = wide.iter().filter(|&&token| token == 1).count();
        assert!(
            second > 0,
            "top_p = 0.99 must keep the 0.09 token (~9 % of {DRAWS} draws), saw {second}"
        );
    }

    /// `min_p` keeps only tokens within `min_p` of the top probability.
    ///
    /// The row is `[0.90, 0.09, 0.01]`: at `min_p = 0.5` the floor is 0.45, so
    /// only the 0.90 token survives; at `min_p = 0.05` the floor is 0.045 and
    /// the 0.09 token is kept too (~9 % of draws); at `min_p = 0.0` nothing is
    /// truncated. A token exactly on the floor is kept (the comparison is
    /// "at least").
    #[test]
    fn min_p_keeps_the_tokens_above_its_relative_floor() {
        const DRAWS: usize = 10_000;
        let logits = row_with(&[0.90, 0.09, 0.01]);

        let narrow = draws(Mode::min_p(1.0, 0.5), &logits, DRAWS);
        assert_eq!(
            narrow.iter().filter(|&&token| token != 0).count(),
            0,
            "min_p = 0.5 emitted a token below its floor"
        );
        assert_eq!(narrow.len(), DRAWS);

        let wide = draws(Mode::min_p(1.0, 0.05), &logits, DRAWS);
        let second = wide.iter().filter(|&&token| token == 1).count();
        assert!(
            second > 0,
            "min_p = 0.05 must keep the 0.09 token (~9 % of {DRAWS} draws), saw {second}"
        );
        assert_eq!(
            wide.iter().filter(|&&token| token == 2).count(),
            0,
            "min_p = 0.05 emitted the 0.01 token below its floor"
        );

        // `min_p = 0.0` is no truncation at all: the frequencies are the row's.
        let all = frequencies(&draws(Mode::min_p(1.0, 0.0), &logits, DRAWS), 3);
        for (token, want) in [0.90f32, 0.09, 0.01].iter().enumerate() {
            assert!(
                (all[token] - want).abs() <= 0.012,
                "min_p = 0.0: token {token} drew {}, expected {want}",
                all[token]
            );
        }

        // A token exactly on the floor is kept: the comparison is `>=`.
        assert_eq!(min_p_prefix(&[0.5, 0.25, 0.1], 0.5), 2);
        assert_eq!(min_p_prefix(&[0.5, 0.25, 0.1], 1.0), 1);
    }

    /// `top_k` truncates too, and renormalises what it kept.
    #[test]
    fn top_k_keeps_the_highest_logits() {
        const DRAWS: usize = 10_000;
        let logits = row_with(&[0.5, 0.25, 0.125, 0.125]);
        let kept = draws(Mode::top_k(1.0, 2), &logits, DRAWS);
        let observed = frequencies(&kept, 4);
        assert_eq!(observed[2], 0.0, "top_k = 2 emitted a third token");
        assert_eq!(observed[3], 0.0, "top_k = 2 emitted a fourth token");
        // The kept two renormalise to 2/3 and 1/3.
        assert!(
            (observed[0] - 2.0 / 3.0).abs() <= 0.012,
            "the kept 0.5 renormalised to {}, expected 2/3",
            observed[0]
        );
        assert!(
            (observed[1] - 1.0 / 3.0).abs() <= 0.012,
            "the kept 0.25 renormalised to {}, expected 1/3",
            observed[1]
        );

        // A `top_k` past the row is the whole row, not a refusal.
        let whole = draws(Mode::top_k(1.0, 999), &logits, 64);
        assert_eq!(whole.len(), 64);
    }

    /// Every refusal is named, and the boundary values it must not refuse are
    /// accepted.
    #[test]
    fn each_invalid_parameter_is_refused_by_name() {
        assert_eq!(
            Sampler::new(Mode::temperature(-0.5), SEED).unwrap_err(),
            Refusal::InvalidTemperature(-0.5)
        );
        // `NaN` is carried out, so it is matched rather than compared.
        assert!(matches!(
            Sampler::new(Mode::top_k(f32::NAN, 4), SEED),
            Err(Refusal::InvalidTemperature(carried)) if carried.is_nan()
        ));
        assert_eq!(
            Sampler::new(Mode::top_k(1.0, 0), SEED).unwrap_err(),
            Refusal::ZeroTopK
        );
        for top_p in [0.0, -0.0, -0.1, 1.000_001] {
            assert_eq!(
                Sampler::new(Mode::top_p(1.0, top_p), SEED).unwrap_err(),
                Refusal::TopPOutOfRange(top_p),
                "top_p {top_p}"
            );
        }
        assert!(matches!(
            Sampler::new(Mode::top_p(1.0, f32::NAN), SEED),
            Err(Refusal::TopPOutOfRange(carried)) if carried.is_nan()
        ));
        for min_p in [-0.1, 1.000_001, f32::INFINITY] {
            assert_eq!(
                Sampler::new(Mode::min_p(1.0, min_p), SEED).unwrap_err(),
                Refusal::MinPOutOfRange(min_p),
                "min_p {min_p}"
            );
        }
        let mut sampler = Sampler::new(Mode::temperature(1.0), SEED).expect("valid");
        assert_eq!(sampler.sample(&[]).unwrap_err(), Refusal::EmptyLogits);

        // The accepted boundaries: temperature 0 is greedy, top_p 1.0 keeps
        // everything, top_k 1 keeps the argmax.
        for mode in [
            Mode::greedy(),
            Mode::temperature(0.0),
            Mode::top_k(0.0, 1),
            Mode::top_p(1.0, 1.0),
            Mode::top_p(1e-3, 0.5),
            Mode::min_p(1.0, 0.0),
            Mode::min_p(1e-3, 1.0),
        ] {
            assert!(Sampler::new(mode, 0).is_ok(), "{mode:?} must be accepted");
        }
    }

    /// `Mode::composed` is the one place a request's four knobs become a mode:
    /// a value that means "not asked for" is dropped, `temperature = 0` is
    /// greedy whatever else is set, and a value that is set and meaningless is
    /// still refused by name rather than silently dropped.
    #[test]
    fn composed_maps_a_requests_knobs_and_collapses_to_greedy() {
        // Greedy outranks every other knob.
        let greedy = Mode::composed(0.0, 4, 0.9, 0.1);
        assert_eq!(greedy, Mode::greedy());
        assert!(greedy.is_greedy());
        assert!(!Mode::composed(0.8, 0, 1.0, 0.0).is_greedy());

        // Each "not asked for" value leaves its knob off, so a request that
        // sets one knob is exactly that one-knob mode.
        assert_eq!(Mode::composed(0.8, 0, 1.0, 0.0), Mode::temperature(0.8));
        assert_eq!(Mode::composed(0.8, 4, 1.0, 0.0), Mode::top_k(0.8, 4));
        assert_eq!(Mode::composed(0.8, 0, 0.9, 0.0), Mode::top_p(0.8, 0.9));
        assert_eq!(Mode::composed(0.8, 0, 1.0, 0.1), Mode::min_p(0.8, 0.1));

        // All three set is none of the three alone.
        let all = Mode::composed(0.8, 4, 0.9, 0.1);
        assert_ne!(all, Mode::top_k(0.8, 4));
        assert_ne!(all, Mode::top_p(0.8, 0.9));
        assert_ne!(all, Mode::min_p(0.8, 0.1));

        // A set value that cannot mean anything is refused, not dropped: a
        // `top_p` of 0.0 truncates the whole row.
        assert_eq!(
            Sampler::new(Mode::composed(0.8, 0, 0.0, 0.0), SEED).unwrap_err(),
            Refusal::TopPOutOfRange(0.0)
        );
        assert_eq!(
            Sampler::new(Mode::composed(0.8, 0, 1.0, 1.5), SEED).unwrap_err(),
            Refusal::MinPOutOfRange(1.5)
        );
    }

    /// **The composition itself**: `top_k`, `top_p` and `min_p` are three prefix
    /// cuts on one ranked row, so a request that sets two or three of them keeps
    /// the shortest prefix any of them asks for — not the first knob's cut, which
    /// is what an exclusive mode gave.
    ///
    /// The row's probabilities are chosen here (`[0.40, 0.25, 0.15, 0.10, 0.06,
    /// 0.04]`), so every prefix is arithmetic a reader can check:
    ///
    /// | cut | asks for | reason |
    /// |---|---:|---|
    /// | `top_k = 4` | 4 ranks | the four highest |
    /// | `top_p = 0.9` | 4 ranks | cumulative 0.40, 0.65, 0.80, **0.90** |
    /// | `min_p = 0.3` | 3 ranks | floor 0.3 x 0.40 = 0.12; 0.10 is below it |
    ///
    /// So `composed(1.0, 4, 0.9, 0.3)` keeps three ranks, `composed(1.0, 2, 0.9,
    /// 0.3)` keeps two (`top_k` wins), `composed(1.0, 6, 0.9, 0.0)` keeps four
    /// (`top_p` wins) and `composed(1.0, 5, 0.99, 0.0)` keeps five (`top_k` wins,
    /// because 0.99 is only reached by the sixth rank's 1.00).
    #[test]
    fn the_truncations_compose_as_the_shortest_prefix() {
        const DRAWS: usize = 20_000;
        const BAND: f32 = 0.015;
        let chosen = [0.40f32, 0.25, 0.15, 0.10, 0.06, 0.04];
        let logits = row_with(&chosen);

        // All three knobs: the min_p cut (3 ranks) is the shortest.
        let composed = frequencies(
            &draws(Mode::composed(1.0, 4, 0.9, 0.3), &logits, DRAWS),
            chosen.len(),
        );
        assert_eq!(
            composed[3..],
            [0.0, 0.0, 0.0],
            "composed(1.0, 4, 0.9, 0.3) drew a rank past its shortest cut: {composed:?}"
        );
        // The kept three renormalise to their own proportions: 0.40/0.80 = 0.5.
        for (token, want) in [0.50f32, 0.3125, 0.1875].iter().enumerate() {
            assert!(
                (composed[token] - want).abs() <= BAND,
                "token {token} drew {}, expected {want} over the kept three",
                composed[token]
            );
        }

        // `top_k` is the shortest cut when it is smaller than the others.
        let capped = frequencies(
            &draws(Mode::composed(1.0, 2, 0.9, 0.3), &logits, DRAWS),
            chosen.len(),
        );
        assert_eq!(
            capped[2..],
            [0.0, 0.0, 0.0, 0.0],
            "top_k = 2 did not compose with top_p and min_p: {capped:?}"
        );
        assert!(
            (capped[0] - 0.40 / 0.65).abs() <= BAND,
            "the kept two must renormalise to 8/13 and 5/13: {capped:?}"
        );

        // `top_p` is the shortest cut when it is the tightest of the three:
        // `top_k = 6` alone is the whole row, and the nucleus cuts it at four.
        let nucleus = frequencies(
            &draws(Mode::composed(1.0, 6, 0.9, 0.0), &logits, DRAWS),
            chosen.len(),
        );
        assert_eq!(
            nucleus[4..],
            [0.0, 0.0],
            "top_p = 0.9 asks for four ranks of the six: {nucleus:?}"
        );
        assert!(
            nucleus[3] > 0.0,
            "the fourth rank is inside the 0.9 nucleus, so it must be drawable: {nucleus:?}"
        );

        // `top_k = 5` under `top_p = 0.99` keeps five: the nucleus would take all
        // six, so the `top_k` cut is the one that binds.
        let five = frequencies(
            &draws(Mode::composed(1.0, 5, 0.99, 0.0), &logits, DRAWS),
            chosen.len(),
        );
        assert_eq!(five[5], 0.0, "top_k = 5 must still cut the sixth: {five:?}");
        assert!(
            five[4] > 0.0,
            "the fifth rank is inside top_k = 5: {five:?}"
        );

        // And a request that sets `top_p` and `min_p` — the pair the exclusive
        // modes used to drop — gets both cuts: `top_p = 0.9` asks for four ranks
        // and `min_p = 0.3` for three, so three survive.
        let pair_mode = Mode::composed(1.0, 0, 0.9, 0.3);
        let pair = frequencies(&draws(pair_mode, &logits, DRAWS), chosen.len());
        assert!(
            pair[3..].iter().all(|&frequency| frequency == 0.0),
            "top_p = 0.9 (four ranks) and min_p = 0.3 (three) must both bind: {pair:?}"
        );
        assert!(
            pair[2] > 0.0,
            "min_p = 0.3 keeps the third rank, so it must be drawable: {pair:?}"
        );
        // A composed mode replays like any other: the seed is the whole state.
        assert_eq!(
            draws(pair_mode, &logits, 64),
            draws(pair_mode, &logits, 64),
            "the composed mode must replay"
        );
    }

    /// The RNG is uniform enough for the bands above: in `[0, 1)`, mean 0.5, and
    /// seeds are not the same stream.
    #[test]
    fn the_rng_is_a_uniform_stream() {
        const DRAWS: usize = 100_000;
        let mut rng = SplitMix64::new(0);
        let mut sum = 0.0f64;
        let mut smallest = f32::INFINITY;
        let mut largest = f32::NEG_INFINITY;
        for _ in 0..DRAWS {
            let uniform = rng.uniform();
            assert!((0.0..1.0).contains(&uniform), "out of range: {uniform}");
            sum += f64::from(uniform);
            smallest = smallest.min(uniform);
            largest = largest.max(uniform);
        }
        let mean = sum / DRAWS as f64;
        // 3.3 standard errors of the mean of 100,000 uniforms.
        assert!((mean - 0.5).abs() < 0.003, "mean {mean} is not 0.5");
        assert!(smallest < 0.001 && largest > 0.999, "{smallest}..{largest}");

        assert_ne!(
            SplitMix64::new(SEED).next_u64(),
            SplitMix64::new(SEED + 1).next_u64()
        );
        assert_eq!(
            SplitMix64::new(SEED).next_u64(),
            SplitMix64::new(SEED).next_u64()
        );
    }

    /// The measurement the module doc records, reproducible: at the real
    /// 248,320-row width a greedy draw is one comparison pass and a sampling
    /// draw pays the descending sort. The bound is loose — it only has to
    /// separate "one pass" from "a sort", and this suite runs its tests in
    /// parallel — so a loaded machine cannot fail it with a correct sampler.
    #[test]
    fn the_row_cost_at_the_real_vocabulary_is_what_the_module_doc_records() {
        const WIDTH: usize = 248_320;
        const DRAW_CEILING: std::time::Duration = std::time::Duration::from_millis(50);
        let logits: Vec<f32> = (0..WIDTH)
            .map(|token| ((token * 2_654_435_761) % 10_007) as f32 / 1_000.0)
            .collect();

        let mut sampler = Sampler::new(Mode::greedy(), SEED).expect("valid");
        let start = std::time::Instant::now();
        for _ in 0..8 {
            assert!(sampler.sample(&logits).is_ok());
        }
        let greedy = start.elapsed() / 8;
        assert!(
            greedy < DRAW_CEILING,
            "a greedy draw over {WIDTH} tokens took {greedy:?}: the greedy path is sorting"
        );

        let mut sampler = Sampler::new(Mode::top_p(0.8, 0.95), SEED).expect("valid");
        let start = std::time::Instant::now();
        for _ in 0..8 {
            assert!(sampler.sample(&logits).is_ok());
        }
        let sorted = start.elapsed() / 8;
        eprintln!("row cost at {WIDTH} tokens: greedy {greedy:?}, top-p {sorted:?}");
    }

    /// `top_k_ranked` is the ranked order's own prefix: the same ids, in the
    /// same order, as a full descending sort — ties to the lower id, `NaN` at
    /// `-inf`, and a row shorter than `top_k`.
    #[test]
    fn the_narrow_top_k_is_the_ranked_order_s_prefix() {
        // A row with a tie, a NaN, a -inf and a distinct maximum.
        let row = vec![
            1.0f32,
            3.0,
            2.0,
            3.0,
            f32::NAN,
            2.0,
            f32::NEG_INFINITY,
            4.0,
            0.5,
            3.0,
        ];
        let reference = ranked(&row);
        for width in 1..=row.len() {
            let got = top_k_ranked(&row, width);
            assert_eq!(got.len(), width);
            assert_eq!(
                got.as_slice(),
                &reference[..width],
                "width {width}: the narrow top-k must be the ranked order's prefix"
            );
        }
        // A width at the bound on a wide row, over a hostile pattern.
        let wide: Vec<f32> = (0..4_096)
            .map(|token| ((token * 2_654_435_761u32) % 97) as f32 / 7.0)
            .collect();
        let reference = ranked(&wide);
        let got = top_k_ranked(&wide, SAMPLED_NARROW_MAX as usize);
        assert_eq!(got.as_slice(), &reference[..SAMPLED_NARROW_MAX as usize]);
    }

    /// A nucleus threshold alone is not a request-level narrow bound. On a
    /// flat 128-token row, `top_p = 0.95` keeps 122 ranks, past the 64-token
    /// bound, so admitting every `top_p <= 0.95` request would change the
    /// sampling path without proving its support is narrow.
    #[test]
    fn top_p_alone_does_not_prove_the_narrow_support_bound() {
        let mode = Mode::top_p(1.0, 0.95);
        assert!(!mode.narrow());
        let distribution = Sampler::new(mode, SEED)
            .expect("a valid mode")
            .distribution(&vec![0.0; 128])
            .expect("a uniform row has mass");
        assert!(distribution.len() > SAMPLED_NARROW_MAX as usize);
    }

    /// `sample` is `distribution` + `draw` on the same stream: one uniform a
    /// token, the same ids — which is what lets a sampled speculative round
    /// reproduce the unassisted stream (`engine::sampled`).
    #[test]
    fn sampling_is_the_distribution_then_one_draw_on_the_same_stream() {
        let logits: Vec<f32> = (0..48).map(|token| 3.0 - token as f32 * 0.07).collect();
        for mode in [
            Mode::temperature(0.8),
            Mode::top_k(0.8, 8),
            Mode::top_p(0.9, 0.95),
            Mode::top_k(0.8, 12),
            Mode::composed(0.7, 20, 0.9, 0.05),
        ] {
            let mut direct = Sampler::new(mode, SEED).expect("a valid mode");
            let mut split = Sampler::new(mode, SEED).expect("a valid mode");
            for draw in 0..64 {
                let expected = direct.sample(&logits).expect("a valid row");
                let dist = split.distribution(&logits).expect("a valid row");
                let got = split.draw(&dist);
                assert_eq!(got, expected, "{mode:?} at draw {draw}");
            }
        }
    }

    /// The narrow distribution keeps the mode's kept set and its probabilities:
    /// over a row of 64 tokens the whole-row reference (`ranked` +
    /// `probabilities`) agrees with the narrow path on every id, and on every
    /// probability to fp rounding.
    #[test]
    fn the_narrow_distribution_is_the_whole_rows_over_the_kept_set() {
        let logits: Vec<f32> = (0..64).map(|token| 2.5 - token as f32 * 0.05).collect();
        let modes = [
            Mode::top_k(1.0, 8),
            Mode::top_k(0.8, 20),
            Mode::composed(1.0, 16, 0.9, 0.0),
            Mode::composed(0.7, 12, 0.95, 0.02),
        ];
        for mode in modes {
            let sampler = Sampler::new(mode, SEED).expect("a valid mode");
            let narrow = sampler.distribution(&logits).expect("a valid row");
            // The reference: the whole row ranked and truncated.
            let reference = ranked(&logits);
            let probabilities = probabilities(&reference, mode.temperature).expect("mass");
            let keep = mode.keep(&probabilities);
            let kept_total: f32 = probabilities[..keep].iter().sum();
            let ids: Vec<u32> = reference[..keep].iter().map(|(token, _)| *token).collect();
            assert_eq!(narrow.ids(), ids.as_slice(), "{mode:?}: kept set differs");
            assert_eq!(narrow.ids().len(), keep);
            for (at, probability) in probabilities[..keep].iter().enumerate() {
                let want = probability / kept_total;
                let got = narrow.probs()[at];
                assert!(
                    (got - want).abs() <= 1e-5 * want.max(1e-3),
                    "{mode:?} token {}: {got} against {want}",
                    ids[at]
                );
            }
            let total: f32 = narrow.probs().iter().sum();
            assert!(
                (total - 1.0).abs() < 1e-5,
                "{mode:?}: probabilities sum to {total}"
            );
        }
    }

    /// A narrow mode's draw is the kept distribution: 20,000 draws over a
    /// top-2 row land at the renormalised probabilities, not the row's own.
    #[test]
    fn a_narrow_mode_draws_its_kept_set_at_its_own_probabilities() {
        const DRAWS: usize = 20_000;
        const BAND: f32 = 0.012;
        // The row's own probabilities are [0.5, 0.25, 0.125, 0.125]; `top_k = 2`
        // renormalises the kept two to 2/3 and 1/3.
        let logits = row_with(&[0.5, 0.25, 0.125, 0.125]);
        let mode = Mode::top_k(1.0, 2);
        let mut sampler = Sampler::new(mode, SEED).expect("a valid mode");
        let mut counts = [0usize; 4];
        for _ in 0..DRAWS {
            let token = sampler.sample(&logits).expect("a valid row");
            counts[token as usize] += 1;
        }
        assert_eq!(counts[2], 0, "a token outside the kept set was drawn");
        assert_eq!(counts[3], 0, "a token outside the kept set was drawn");
        for (token, want) in [2.0f32 / 3.0, 1.0 / 3.0].iter().enumerate() {
            let got = counts[token] as f32 / DRAWS as f32;
            assert!(
                (got - want).abs() <= BAND,
                "token {token}: {got}, expected {want}"
            );
        }
    }

    /// The narrow path over the real vocabulary is a scan, not a sort: the
    /// same 248,320-token row a wide top-p draw sorts in ~17 ms is a top-k
    /// distribution in a few hundred microseconds. A loose ceiling, so a
    /// loaded box cannot fail it with a correct implementation.
    #[test]
    fn the_narrow_row_cost_at_the_real_vocabulary_is_a_scan() {
        const WIDTH: usize = 248_320;
        const CEILING: std::time::Duration = std::time::Duration::from_millis(20);
        let logits: Vec<f32> = (0..WIDTH)
            .map(|token| ((token * 2_654_435_761) % 10_007) as f32 / 1_000.0)
            .collect();
        let sampler = Sampler::new(Mode::top_k(0.8, 20), SEED).expect("a valid mode");
        let start = std::time::Instant::now();
        let mut dist = sampler.distribution(&logits).expect("a valid row");
        let first = start.elapsed();
        let start = std::time::Instant::now();
        for _ in 0..8 {
            dist = sampler.distribution(&logits).expect("a valid row");
        }
        let narrow = start.elapsed() / 8;
        assert_eq!(dist.len(), 20);
        assert!(
            first < CEILING && narrow < CEILING,
            "a narrow distribution over {WIDTH} tokens took {narrow:?} (first {first:?})"
        );
        eprintln!("narrow row cost at {WIDTH} tokens: top_k 20 {narrow:?}");
    }

    /// The purpose streams are not the draw stream and not each other: an
    /// accept test or a draft draw never shares a uniform with the draw it
    /// decides.
    #[test]
    fn the_purpose_streams_are_distinct() {
        let mode = Mode::top_k(0.8, 4);
        let seed = 0x1234_5678_9ABC_DEF0u64;
        let mut sampler = Sampler::new(mode, seed).expect("a valid mode");
        let first = sampler.draw_uniform();
        let keep = sampler.accept_uniform();
        let draft = SplitMix64::new(purpose_seed(seed, DRAFT_STREAM)).uniform();
        let second = sampler.draw_uniform();
        assert_ne!(first, keep);
        assert_ne!(first, draft);
        assert_ne!(keep, draft);
        assert_ne!(first, second);
        // The draw stream is the unassisted one: `SplitMix64::new(seed)`.
        let mut plain = SplitMix64::new(seed);
        assert_eq!(first, plain.uniform());
        assert_eq!(second, plain.uniform());
        // A second sampler over the same seed replays all three streams.
        let mut replay = Sampler::new(mode, seed).expect("a valid mode");
        assert_eq!(replay.draw_uniform(), first);
        assert_eq!(replay.accept_uniform(), keep);
    }
}
