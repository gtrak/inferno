//! Sample summaries: median, p10 and p90, and the refusal that makes them mean
//! something.
//!
//! The minimum is not a convention. With five samples a median hides which side
//! of it a noisy run fell on, and the campaign's ground rule is six. The same
//! function is used by the harness and by the tests, so there is no second path
//! that can print a median from one run.

use serde::{Deserialize, Serialize};

/// The smallest sample count a median may be reported from.
pub const MIN_SAMPLES: usize = 6;

/// Median, 10th and 90th percentiles of one run, in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Percentiles {
    /// The middle sample (the mean of the two middle samples for even counts).
    pub median_ms: f64,
    /// The 10th percentile.
    pub p10_ms: f64,
    /// The 90th percentile.
    pub p90_ms: f64,
}

/// Why a sample set cannot be summarised.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SummaryError {
    /// Too few samples for the project's median.
    #[error("refusing a median from {samples} samples; at least {minimum} are required")]
    TooFewSamples {
        /// The count the caller supplied.
        samples: usize,
        /// The harness minimum.
        minimum: usize,
    },
    /// A duration that is not a measurement.
    #[error("sample {index} is not a finite, non-negative duration: {value}")]
    InvalidSample {
        /// Index in the caller's order, not the sorted order.
        index: usize,
        /// The offending value, rendered so the error is self-contained.
        value: String,
    },
}

/// Median, p10 and p90 of `samples_ms`, or a refusal.
///
/// Percentiles use linear interpolation between neighbouring sorted samples
/// (`position = q * (n - 1)`). The median therefore equals the usual definition
/// for both even and odd counts, and p10/p90 do not collapse to the extremes at
/// `n = 6`.
pub fn summarize(samples_ms: &[f64]) -> Result<Percentiles, SummaryError> {
    if samples_ms.len() < MIN_SAMPLES {
        return Err(SummaryError::TooFewSamples {
            samples: samples_ms.len(),
            minimum: MIN_SAMPLES,
        });
    }
    for (index, value) in samples_ms.iter().enumerate() {
        if !value.is_finite() || *value < 0.0 {
            return Err(SummaryError::InvalidSample {
                index,
                value: value.to_string(),
            });
        }
    }

    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    Ok(Percentiles {
        median_ms: percentile(&sorted, 0.50),
        p10_ms: percentile(&sorted, 0.10),
        p90_ms: percentile(&sorted, 0.90),
    })
}

/// One interpolated percentile of a sorted, non-empty slice.
fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    debug_assert!((0.0..=1.0).contains(&quantile));
    let position = quantile * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        return sorted[lower];
    }
    let fraction = position - lower as f64;
    sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIX: [f64; 6] = [10.0, 60.0, 20.0, 50.0, 30.0, 40.0];

    #[test]
    fn a_median_is_refused_below_six_samples() {
        for count in 0..MIN_SAMPLES {
            match summarize(&SIX[..count]) {
                Err(SummaryError::TooFewSamples { samples, minimum }) => {
                    assert_eq!(count, samples);
                    assert_eq!(MIN_SAMPLES, minimum);
                }
                other => panic!("{count} samples must be refused, got {other:?}"),
            }
        }
        // Non-vacuity: the same code path reports at exactly six.
        let reported = summarize(&SIX).expect("six samples are enough");
        assert_eq!(35.0, reported.median_ms);
        assert_eq!(15.0, reported.p10_ms);
        assert_eq!(55.0, reported.p90_ms);
    }

    #[test]
    fn odd_counts_use_the_middle_sample() {
        let reported = summarize(&[5.0, 1.0, 3.0, 2.0, 4.0, 9.0, 8.0]).expect("seven samples");
        assert_eq!(4.0, reported.median_ms);
    }

    #[test]
    fn a_non_finite_or_negative_sample_is_refused() {
        assert!(matches!(
            summarize(&[1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN]),
            Err(SummaryError::InvalidSample { index: 5, .. })
        ));
        assert!(matches!(
            summarize(&[1.0, 2.0, 3.0, 4.0, 5.0, -1.0]),
            Err(SummaryError::InvalidSample { index: 5, .. })
        ));
    }
}
