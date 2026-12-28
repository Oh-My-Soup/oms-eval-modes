//! Pure-Rust Student-t 95% confidence interval gate and guardrail evaluation for Ratchet.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    error::EvalModesError,
    ratchet::state::{MAX_CASES, RatchetGoal, SplitPairDelta},
};

/// Two-sided 95% Student-t critical values (`t_{0.975, df}`) for degrees of freedom `1..=30`.
const STUDENT_T_CRITICAL_95: [f64; 30] = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
    2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
    2.052, 2.048, 2.045, 2.042,
];

/// Large-sample normal quantile `z_{0.975}` used when `df > 30`.
const NORMAL_CRITICAL_95: f64 = 1.96;

/// Optimization direction of a metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// Larger values are better (e.g. accuracy, pass rate).
    Higher,
    /// Smaller values are better (e.g. `cost_usd`, `latency_s`).
    Lower,
}

/// Statistical significance verdict of a paired metric delta under the 95% Student-t gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricVerdict {
    /// Improvement strictly above the 95% CI half-width.
    Up,
    /// Regression strictly below the negative 95% CI half-width.
    Down,
    /// Change lies within the 95% noise floor or has fewer than 2 paired observations.
    Flat,
}

/// Summary statistics over one evaluation split (train or test).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SplitSummary {
    /// Number of cases carrying at least one scored observation.
    pub n: usize,
    /// Arithmetic mean over case means (`None` when `n == 0`).
    pub mean: Option<f64>,
    /// Two-sided 95% Student-t CI half-width (`None` when `n < 2`).
    pub half: Option<f64>,
}

impl SplitSummary {
    /// Returns `true` when at least 2 finite observations produced a mean and CI half-width.
    pub const fn is_measured(&self) -> bool {
        self.n >= 2 && self.mean.is_some() && self.half.is_some()
    }
}

/// Paired per-case difference summary (`candidate - reference`) with its Student-t 95% verdict.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PairedDelta {
    /// Number of paired cases present in both candidate and reference.
    pub n: usize,
    /// Mean paired difference `candidate - reference` (`None` when `n == 0`).
    pub mean: Option<f64>,
    /// Two-sided 95% Student-t CI half-width over paired differences (`None` when `n < 2`).
    pub half: Option<f64>,
    /// Direction-aware significance verdict (`Up`, `Down`, or `Flat`).
    pub verdict: MetricVerdict,
}

impl PairedDelta {
    /// Returns `true` when at least 2 paired cases were measured.
    pub const fn is_measured(&self) -> bool {
        self.n >= 2 && self.mean.is_some() && self.half.is_some()
    }

    /// Borrow the underlying [`SplitSummary`] representation.
    pub const fn as_summary(&self) -> SplitSummary {
        SplitSummary {
            n: self.n,
            mean: self.mean,
            half: self.half,
        }
    }
}

/// Fail-closed verdict across all configured guardrail metrics (`goal.hold`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum GuardrailVerdict {
    /// Every guardrail has `>= 2` paired cases on both train and test and none regressed.
    Passed,
    /// At least one guardrail regressed outside the 95% noise floor on train or test.
    Regressed {
        /// Names of guardrails that regressed.
        metrics: Vec<String>,
    },
    /// At least one guardrail lacked `< 2` paired observations on train or test (fail-closed).
    Unmeasured {
        /// Names of guardrails that could not be measured.
        metrics: Vec<String>,
    },
}

/// Return the two-sided 95% Student-t critical value for `df` degrees of freedom.
///
/// Exact tabulated values are used for `df` in `1..=30`, falling back to `1.96` for larger sample
/// sizes (`df > 30`) and `f64::INFINITY` if `df == 0`.
pub fn student_t_critical_95(df: usize) -> f64 {
    let Some(idx) = df.checked_sub(1) else {
        return f64::INFINITY;
    };
    STUDENT_T_CRITICAL_95
        .get(idx)
        .copied()
        .unwrap_or(NORMAL_CRITICAL_95)
}

/// Compute mean and two-sided 95% Student-t CI half-width over finite `values`.
///
/// Fails closed if any value is non-finite (`NaN` or `±Inf`) or if `values.len() > MAX_CASES`.
pub fn summarize_values(values: &[f64]) -> Result<SplitSummary, EvalModesError> {
    if values.len() > MAX_CASES {
        return Err(EvalModesError::CapacityExceeded(format!(
            "split sample count {} exceeds max {MAX_CASES}",
            values.len()
        )));
    }
    if values.iter().any(|val| !val.is_finite()) {
        return Err(EvalModesError::InvalidArgument(
            "split observations must all be finite floating-point numbers".to_owned(),
        ));
    }

    let n = values.len();
    if n == 0 {
        return Ok(SplitSummary {
            n: 0,
            mean: None,
            half: None,
        });
    }

    let sample_count = u32::try_from(n).map_err(|_| {
        EvalModesError::CapacityExceeded(format!("sample count {n} exceeds u32 range"))
    })?;
    let count_f64 = f64::from(sample_count);
    let mean = values.iter().copied().sum::<f64>() / count_f64;
    if !mean.is_finite() {
        return Err(EvalModesError::InvalidArgument(
            "computed split mean overflowed finite floating-point range".to_owned(),
        ));
    }

    let Some(df) = n.checked_sub(1).filter(|&deg| deg >= 1) else {
        return Ok(SplitSummary {
            n,
            mean: Some(mean),
            half: None,
        });
    };

    let df_u32 = u32::try_from(df).map_err(|_| {
        EvalModesError::CapacityExceeded(format!("degrees of freedom {df} exceeds u32 range"))
    })?;
    let sum_sq = values
        .iter()
        .map(|val| {
            let delta = val - mean;
            delta * delta
        })
        .sum::<f64>();
    let variance = (sum_sq / f64::from(df_u32)).max(0.0);
    let stderr = (variance / count_f64).sqrt();
    let half = student_t_critical_95(df) * stderr;
    if !half.is_finite() {
        return Err(EvalModesError::InvalidArgument(
            "computed Student-t half-width overflowed finite floating-point range".to_owned(),
        ));
    }

    Ok(SplitSummary {
        n,
        mean: Some(mean),
        half: Some(half),
    })
}

/// Pure-Rust two-sided 95% Student-t confidence interval gate over paired per-case differences
/// (`candidate - reference`).
///
/// - Rejects non-finite (`NaN`/`±Inf`) inputs fail-closed.
/// - Returns [`MetricVerdict::Flat`] whenever fewer than 2 paired cases exist (`n < 2`).
/// - Returns [`MetricVerdict::Up`] iff `gain - half > 0.0`, where `gain = mean` for
///   [`Direction::Higher`] and `gain = -mean` for [`Direction::Lower`].
/// - Returns [`MetricVerdict::Down`] iff `gain + half < 0.0`.
pub fn student_t_95_gate(
    diffs: &[f64],
    direction: Direction,
) -> Result<PairedDelta, EvalModesError> {
    let summary = summarize_values(diffs)?;
    let verdict = match (summary.mean, summary.half) {
        (Some(mean), Some(half)) => {
            let gain = match direction {
                Direction::Higher => mean,
                Direction::Lower => -mean,
            };
            if gain - half > 0.0 {
                MetricVerdict::Up
            } else if gain + half < 0.0 {
                MetricVerdict::Down
            } else {
                MetricVerdict::Flat
            }
        }
        _ => MetricVerdict::Flat,
    };

    Ok(PairedDelta {
        n: summary.n,
        mean: summary.mean,
        half: summary.half,
        verdict,
    })
}

/// Evaluate all guardrail metrics in `goal.hold` fail-closed.
///
/// Any guardrail missing `>= 2` paired observations on either train or test produces
/// [`GuardrailVerdict::Unmeasured`] so an unmeasured guardrail can never pass silently.
pub fn evaluate_guardrails(
    goal: &RatchetGoal,
    deltas: &BTreeMap<String, SplitPairDelta>,
) -> GuardrailVerdict {
    let mut unmeasured = Vec::new();
    let mut regressed = Vec::new();

    for metric in &goal.hold {
        match deltas.get(metric) {
            Some(pair) if pair.train.is_measured() && pair.test.is_measured() => {
                if pair.train.verdict == MetricVerdict::Down
                    || pair.test.verdict == MetricVerdict::Down
                {
                    regressed.push(metric.clone());
                }
            }
            _ => unmeasured.push(metric.clone()),
        }
    }

    if !unmeasured.is_empty() {
        GuardrailVerdict::Unmeasured {
            metrics: unmeasured,
        }
    } else if !regressed.is_empty() {
        GuardrailVerdict::Regressed { metrics: regressed }
    } else {
        GuardrailVerdict::Passed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t_critical_table_matches_exact_95_percent_quantiles() {
        assert!((student_t_critical_95(1) - 12.706).abs() < 1e-9);
        assert!((student_t_critical_95(2) - 4.303).abs() < 1e-9);
        assert!((student_t_critical_95(5) - 2.571).abs() < 1e-9);
        assert!((student_t_critical_95(30) - 2.042).abs() < 1e-9);
        assert!((student_t_critical_95(120) - 1.96).abs() < 1e-9);
    }

    #[test]
    fn student_t_95_gate_distinguishes_significant_gain_regression_and_noise() {
        let strong_gain = student_t_95_gate(&[0.20, 0.22, 0.19, 0.21, 0.18], Direction::Higher)
            .expect("finite gain diffs should succeed");
        assert_eq!(strong_gain.verdict, MetricVerdict::Up);

        let lower_is_better_gain =
            student_t_95_gate(&[-0.30, -0.25, -0.28, -0.32], Direction::Lower)
                .expect("finite lower-is-better diffs should succeed");
        assert_eq!(lower_is_better_gain.verdict, MetricVerdict::Up);

        let noisy = student_t_95_gate(&[0.5, -0.4, 0.3, -0.2], Direction::Higher)
            .expect("finite noisy diffs should succeed");
        assert_eq!(noisy.verdict, MetricVerdict::Flat);

        let regression = student_t_95_gate(&[-0.15, -0.14, -0.16, -0.15], Direction::Higher)
            .expect("finite regression diffs should succeed");
        assert_eq!(regression.verdict, MetricVerdict::Down);

        let single = student_t_95_gate(&[1.0], Direction::Higher)
            .expect("single observation should succeed as flat");
        assert_eq!(single.verdict, MetricVerdict::Flat);
        assert!(single.half.is_none());
    }

    #[test]
    fn student_t_95_gate_rejects_non_finite_observations() {
        assert!(student_t_95_gate(&[0.1, f64::NAN, 0.2], Direction::Higher).is_err());
        assert!(student_t_95_gate(&[0.1, f64::INFINITY, 0.2], Direction::Lower).is_err());
    }
}
