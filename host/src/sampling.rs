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
//! **Refusals are named, not defaulted.** `temperature < 0`, `top_p ∉ (0, 1]`,
//! `top_k = 0` and an empty row are [`Refusal`]s: a request that asks for
//! `top_k = 0` has a caller bug, and "then no truncation" would hide it in a
//! serving log forever. `temperature = 0` is *not* a refusal — it is the greedy
//! case, in every mode, which is the acceptance criterion the quality gate's
//! bit-identical argmax relies on.
//!
//! **Where it plugs in.** [`crate::engine::generate::Generator`] owns one
//! [`Sampler`] per request and feeds it the row `Sequence::step_logits` copied
//! to the host; the id it returns is the id appended for the next step. That
//! wiring (I-050) deliberately keeps the full-width host draw: at today's
//! measured ~5.5 s forward the 18 ms sort is 0.3 % of the step, so a device-side
//! top-k is a decode-speed lever for later, not a correctness change here. Do
//! not move the sort to the device in this lane: [`Sampler::sample`] takes a
//! full row and returns an index into it, so a truncated path also needs a row
//! type that carries its token ids, and it must be measured first.

use std::cmp::Ordering;

/// The four sampling modes, as a type rather than a set of flags.
///
/// `temperature = 0` collapses every mode to [`Mode::Greedy`] (see
/// [`Sampler::sample`]), so the greedy case has one spelling and one behaviour
/// however it is reached.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    /// The highest logit, ties to the lowest token id. No RNG, no arithmetic on
    /// the values: the quality gate's path.
    Greedy,
    /// Temperature only: every token with non-zero probability can be drawn.
    Temperature {
        /// Positive divisor of the max-subtracted logits.
        temperature: f32,
    },
    /// Temperature, then the `top_k` highest logits.
    TopK {
        /// Positive divisor of the max-subtracted logits.
        temperature: f32,
        /// How many of the highest logits survive; refused when 0.
        top_k: u32,
    },
    /// Temperature, then the shortest descending prefix whose probability
    /// reaches `top_p`.
    TopP {
        /// Positive divisor of the max-subtracted logits.
        temperature: f32,
        /// Nucleus threshold in `(0, 1]`; `1.0` keeps everything.
        top_p: f32,
    },
    /// Temperature, then every token whose probability is at least `min_p`
    /// times the top token's.
    MinP {
        /// Positive divisor of the max-subtracted logits.
        temperature: f32,
        /// Relative floor in `(0, 1]`; `0.0` keeps everything.
        min_p: f32,
    },
}

impl Mode {
    /// The divisor this mode applies to the max-subtracted logits; `0.0` is the
    /// greedy case.
    fn temperature(self) -> f32 {
        match self {
            Mode::Greedy => 0.0,
            Mode::Temperature { temperature } => temperature,
            Mode::TopK { temperature, .. } => temperature,
            Mode::TopP { temperature, .. } => temperature,
            Mode::MinP { temperature, .. } => temperature,
        }
    }

    /// Refuses a parameter that has no meaning. Called once, by
    /// [`Sampler::new`], so no [`Sampler`] can hold an invalid mode.
    fn validate(self) -> Result<(), Refusal> {
        let temperature = self.temperature();
        if !(0.0..=f32::MAX).contains(&temperature) {
            return Err(Refusal::InvalidTemperature(temperature));
        }
        match self {
            Mode::Greedy | Mode::Temperature { .. } => Ok(()),
            Mode::TopK { top_k: 0, .. } => Err(Refusal::ZeroTopK),
            Mode::TopK { .. } => Ok(()),
            // `(0, 1]`, with 0 excluded on purpose: a nucleus of zero mass is a
            // caller bug, not a greedy request (`temperature = 0` says that).
            Mode::TopP { top_p, .. } if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 => {
                Err(Refusal::TopPOutOfRange(top_p))
            }
            Mode::TopP { .. } => Ok(()),
            Mode::MinP { min_p, .. } if !min_p.is_finite() || min_p < 0.0 || min_p > 1.0 => {
                Err(Refusal::MinPOutOfRange(min_p))
            }
            Mode::MinP { .. } => Ok(()),
        }
    }

    /// How many of the ranked tokens survive truncation.
    ///
    /// Every arm is at least one, and greedy is answered before the draw, so
    /// the caller never sees an empty kept set.
    fn keep(self, probabilities: &[f32]) -> usize {
        match self {
            Mode::Greedy | Mode::Temperature { .. } => probabilities.len(),
            Mode::TopK { top_k, .. } => (top_k as usize).min(probabilities.len()),
            Mode::TopP { top_p, .. } => top_p_prefix(probabilities, top_p),
            Mode::MinP { min_p, .. } => min_p_prefix(probabilities, min_p),
        }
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

/// One request's sampler: the mode, and the RNG state its draws advance.
#[derive(Debug)]
pub struct Sampler {
    mode: Mode,
    rng: SplitMix64,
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
        })
    }

    /// The mode this sampler applies.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Draws one token from one logits row.
    ///
    /// The row is ranked by logit descending with the token id breaking ties,
    /// truncated according to [`Sampler::mode`], renormalised, and drawn from
    /// with one uniform from the sampler's RNG. `temperature = 0` (in any mode)
    /// is the argmax of the raw values and consumes no randomness.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, Refusal> {
        if logits.is_empty() {
            return Err(Refusal::EmptyLogits);
        }
        // One token id per entry, and every rank below is used as one.
        if u32::try_from(logits.len()).is_err() {
            return Err(Refusal::VocabularyTooLarge);
        }
        let temperature = self.mode.temperature();
        if temperature == 0.0 {
            // Greedy: the raw comparison, no RNG, no arithmetic, so the answer
            // is bit-identical to any argmax over the same IEEE 754 values.
            return Ok(argmax(logits));
        }

        let ranked = ranked(logits);
        let Some(probabilities) = probabilities(&ranked, temperature) else {
            // No usable mass: every entry `-inf`/`NaN`, or a `+inf` maximum.
            // The argmax is the only deterministic answer, and it is the one
            // the greedy path gives on the same row.
            return Ok(argmax(logits));
        };

        let keep = self.mode.keep(&probabilities);
        let kept_total: f32 = probabilities[..keep].iter().sum();
        let draw = self.rng.uniform();
        let mut cumulative = 0.0f32;
        for (rank, probability) in probabilities[..keep].iter().enumerate() {
            cumulative += probability / kept_total;
            if draw < cumulative {
                return Ok(ranked[rank].0);
            }
        }
        // fp32 rounding leaves the last cumulative a hair below 1.0; the rest of
        // the interval belongs to the last kept token.
        Ok(ranked[keep - 1].0)
    }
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
            Mode::Greedy,
            Mode::Temperature { temperature: 0.0 },
            Mode::TopK {
                temperature: 0.0,
                top_k: 3,
            },
            Mode::TopP {
                temperature: 0.0,
                top_p: 0.5,
            },
            Mode::MinP {
                temperature: 0.0,
                min_p: 0.5,
            },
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
            let mut sampler = Sampler::new(Mode::Greedy, SEED).expect("the mode is valid");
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
        let mode = Mode::TopK {
            temperature: 0.9,
            top_k: 8,
        };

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
            &draws(Mode::Temperature { temperature: 1.0 }, &logits, DRAWS),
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
            &draws(Mode::Temperature { temperature: 1e-3 }, &logits, DRAWS),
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
            &draws(
                Mode::Temperature {
                    temperature: 1000.0,
                },
                &logits,
                DRAWS,
            ),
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

        let narrow = draws(
            Mode::TopP {
                temperature: 1.0,
                top_p: 0.5,
            },
            &logits,
            DRAWS,
        );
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

        let wide = draws(
            Mode::TopP {
                temperature: 1.0,
                top_p: 0.99,
            },
            &logits,
            DRAWS,
        );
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

        let narrow = draws(
            Mode::MinP {
                temperature: 1.0,
                min_p: 0.5,
            },
            &logits,
            DRAWS,
        );
        assert_eq!(
            narrow.iter().filter(|&&token| token != 0).count(),
            0,
            "min_p = 0.5 emitted a token below its floor"
        );
        assert_eq!(narrow.len(), DRAWS);

        let wide = draws(
            Mode::MinP {
                temperature: 1.0,
                min_p: 0.05,
            },
            &logits,
            DRAWS,
        );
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
        let all = frequencies(
            &draws(
                Mode::MinP {
                    temperature: 1.0,
                    min_p: 0.0,
                },
                &logits,
                DRAWS,
            ),
            3,
        );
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
        let kept = draws(
            Mode::TopK {
                temperature: 1.0,
                top_k: 2,
            },
            &logits,
            DRAWS,
        );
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
        let whole = draws(
            Mode::TopK {
                temperature: 1.0,
                top_k: 999,
            },
            &logits,
            64,
        );
        assert_eq!(whole.len(), 64);
    }

    /// Every refusal is named, and the boundary values it must not refuse are
    /// accepted.
    #[test]
    fn each_invalid_parameter_is_refused_by_name() {
        assert_eq!(
            Sampler::new(Mode::Temperature { temperature: -0.5 }, SEED).unwrap_err(),
            Refusal::InvalidTemperature(-0.5)
        );
        // `NaN` is carried out, so it is matched rather than compared.
        assert!(matches!(
            Sampler::new(Mode::TopK { temperature: f32::NAN, top_k: 4 }, SEED),
            Err(Refusal::InvalidTemperature(carried)) if carried.is_nan()
        ));
        assert_eq!(
            Sampler::new(
                Mode::TopK {
                    temperature: 1.0,
                    top_k: 0
                },
                SEED
            )
            .unwrap_err(),
            Refusal::ZeroTopK
        );
        for top_p in [0.0, -0.0, -0.1, 1.000_001] {
            assert_eq!(
                Sampler::new(
                    Mode::TopP {
                        temperature: 1.0,
                        top_p
                    },
                    SEED
                )
                .unwrap_err(),
                Refusal::TopPOutOfRange(top_p),
                "top_p {top_p}"
            );
        }
        assert!(matches!(
            Sampler::new(Mode::TopP { temperature: 1.0, top_p: f32::NAN }, SEED),
            Err(Refusal::TopPOutOfRange(carried)) if carried.is_nan()
        ));
        for min_p in [-0.1, 1.000_001, f32::INFINITY] {
            assert_eq!(
                Sampler::new(
                    Mode::MinP {
                        temperature: 1.0,
                        min_p
                    },
                    SEED
                )
                .unwrap_err(),
                Refusal::MinPOutOfRange(min_p),
                "min_p {min_p}"
            );
        }
        let mut sampler =
            Sampler::new(Mode::Temperature { temperature: 1.0 }, SEED).expect("valid");
        assert_eq!(sampler.sample(&[]).unwrap_err(), Refusal::EmptyLogits);

        // The accepted boundaries: temperature 0 is greedy, top_p 1.0 keeps
        // everything, top_k 1 keeps the argmax.
        for mode in [
            Mode::Greedy,
            Mode::Temperature { temperature: 0.0 },
            Mode::TopK {
                temperature: 0.0,
                top_k: 1,
            },
            Mode::TopP {
                temperature: 1.0,
                top_p: 1.0,
            },
            Mode::TopP {
                temperature: 1e-3,
                top_p: 0.5,
            },
            Mode::MinP {
                temperature: 1.0,
                min_p: 0.0,
            },
            Mode::MinP {
                temperature: 1e-3,
                min_p: 1.0,
            },
        ] {
            assert!(Sampler::new(mode, 0).is_ok(), "{mode:?} must be accepted");
        }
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

        let mut sampler = Sampler::new(Mode::Greedy, SEED).expect("valid");
        let start = std::time::Instant::now();
        for _ in 0..8 {
            assert!(sampler.sample(&logits).is_ok());
        }
        let greedy = start.elapsed() / 8;
        assert!(
            greedy < DRAW_CEILING,
            "a greedy draw over {WIDTH} tokens took {greedy:?}: the greedy path is sorting"
        );

        let mut sampler = Sampler::new(
            Mode::TopP {
                temperature: 0.8,
                top_p: 0.95,
            },
            SEED,
        )
        .expect("valid");
        let start = std::time::Instant::now();
        for _ in 0..8 {
            assert!(sampler.sample(&logits).is_ok());
        }
        let sorted = start.elapsed() / 8;
        eprintln!("row cost at {WIDTH} tokens: greedy {greedy:?}, top-p {sorted:?}");
    }
}
