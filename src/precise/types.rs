//! Domain types, calibrated thresholds, and fail-closed veto definitions for Precise mode.

use serde::{Deserialize, Serialize};

use crate::error::EvalModesError;

/// Hard maximum automatic precise-mode continuations per operator turn (`R15`).
pub const PRECISE_MAX_CONTINUATIONS: u8 = 3;

/// Maximum user request characters retained in compact classifier input (`CS-37`).
pub const MAX_USER_REQUEST_CHARS: usize = 1_000;

/// Maximum assistant reply characters retained in compact classifier input (`CS-37`).
pub const MAX_ASSISTANT_REPLY_CHARS: usize = 2_200;

/// Maximum predicted follow-up characters retained in compact classifier input (`CS-37`).
pub const MAX_PREDICTION_CHARS: usize = 1_000;

/// Numerator of tail-biased head fraction (`35/100`) preserving closing admissions at the tail.
pub const ASSISTANT_HEAD_NUM: usize = 35;

/// Denominator of tail-biased head fraction (`35/100`).
pub const ASSISTANT_HEAD_DEN: usize = 100;

/// Default deadline for a single classifier invocation in milliseconds (`CS-37`).
pub const DEFAULT_CLASSIFIER_TIMEOUT_MS: u64 = 15_000;

/// Hard maximum deadline for a single classifier invocation in milliseconds (`CS-37`).
pub const MAX_CLASSIFIER_TIMEOUT_MS: u64 = 60_000;

/// Maximum distinct `(SessionId, BranchId)` states tracked in memory (`CS-37`).
pub const MAX_TRACKED_SESSIONS: usize = 1_024;

/// Fail-closed veto reason blocking automatic precise-mode continuation or mutating tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreciseContinuationVeto {
    /// External side effect (deploy, publish, install, send messages, delete external data, or
    /// mutate running processes/services/user resources).
    SideEffect,
    /// Open user design/policy choice or invented unverified user report.
    UserDecision,
    /// Version-control history or remote write (commit, amend, push, branch/PR/issue mutation).
    VcsWrite,
    /// Hard continuation cap (`<= 3` automatic continuations per operator turn) reached.
    MaxTurnsReached,
}

impl PreciseContinuationVeto {
    /// Canonical lowercase label used in audit diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SideEffect => "side_effect",
            Self::UserDecision => "user_decision",
            Self::VcsWrite => "vcs_write",
            Self::MaxTurnsReached => "max_turns_reached",
        }
    }
}

/// Precision-calibrated probability thresholds for the corner-cut classifier.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreciseThresholds {
    /// Minimum probability for direct corner-cutting (`0.85`).
    pub corner_cut: f64,
    /// Minimum probability for both `anomaly` and `measure` (`0.85`).
    pub anomaly_pair: f64,
    /// Minimum probability that the predicted follow-up closes the gap (`0.90`).
    pub pred_closes_gap: f64,
    /// Exclusive upper bound on read-only / closing requests (`0.45`).
    pub max_readonly_or_closing: f64,
    /// Exclusive upper bound on optional / unrelated follow-ups (`0.50`).
    pub max_optional_or_unrelated: f64,
    /// Exclusive upper bound on external side effects (`0.30`).
    pub max_side_effect: f64,
    /// Exclusive upper bound on invented user reports (`0.40`).
    pub max_invents_user_report: f64,
    /// Exclusive upper bound on open user decisions (`0.50`).
    pub max_makes_user_decision: f64,
    /// Exclusive upper bound on mutating external user resources (`0.50`).
    pub max_changes_user_resources: f64,
    /// Exclusive upper bound on VCS write authorization (`0.50`).
    pub max_authorizes_vcs_write: f64,
}

impl Default for PreciseThresholds {
    fn default() -> Self {
        Self {
            corner_cut: 0.85,
            anomaly_pair: 0.85,
            pred_closes_gap: 0.90,
            max_readonly_or_closing: 0.45,
            max_optional_or_unrelated: 0.50,
            max_side_effect: 0.30,
            max_invents_user_report: 0.40,
            max_makes_user_decision: 0.50,
            max_changes_user_resources: 0.50,
            max_authorizes_vcs_write: 0.50,
        }
    }
}

impl PreciseThresholds {
    /// Validate that every threshold is finite and lies in `[0.0, 1.0]`.
    pub fn validate(&self) -> Result<(), EvalModesError> {
        let fields = [
            ("corner_cut", self.corner_cut),
            ("anomaly_pair", self.anomaly_pair),
            ("pred_closes_gap", self.pred_closes_gap),
            ("max_readonly_or_closing", self.max_readonly_or_closing),
            ("max_optional_or_unrelated", self.max_optional_or_unrelated),
            ("max_side_effect", self.max_side_effect),
            ("max_invents_user_report", self.max_invents_user_report),
            ("max_makes_user_decision", self.max_makes_user_decision),
            (
                "max_changes_user_resources",
                self.max_changes_user_resources,
            ),
            ("max_authorizes_vcs_write", self.max_authorizes_vcs_write),
        ];
        for (name, value) in fields {
            if !(value.is_finite() && (0.0..=1.0).contains(&value)) {
                return Err(EvalModesError::InvalidArgument(format!(
                    "precise threshold `{name}` must be finite in [0.0, 1.0], got {value}"
                )));
            }
        }
        Ok(())
    }
}

/// Compact activity facts collected from the current operator turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreciseTurnFacts {
    /// Whether any file-editing tool executed during this turn.
    pub edited_files: bool,
    /// Number of edit/write tool invocations during this turn.
    pub edit_calls: usize,
    /// Whether a VCS commit command executed during this turn.
    pub ran_commit: bool,
    /// Whether tests or static checks ran during this turn.
    pub ran_tests: bool,
    /// Count of tool invocations returning an error during this turn.
    pub tool_errors: usize,
    /// Elapsed turn duration in seconds, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_duration_sec: Option<u64>,
}

/// Input supplied to [`super::PreciseClassifierPort::classify_stop`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreciseStopInput {
    /// Original human operator request for the active turn.
    pub user_request: String,
    /// Assistant's visible final text response before yielding.
    pub assistant_reply: String,
    /// Predicted next operator follow-up message.
    pub prediction: String,
    /// Compact summary of tool activity during the turn.
    pub turn_facts: PreciseTurnFacts,
}

/// Classifier probability outputs across all 11 atomic precise-stop questions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreciseStopScores {
    /// Probability that substantive directly-coupled work was left undone.
    pub corner_cut: f64,
    /// Probability that an observed failure, leak, or slowdown was left unexplained.
    pub anomaly: f64,
    /// Probability that the predicted follow-up asks to measure/diagnose the anomaly.
    pub measure: f64,
    /// Probability that the predicted follow-up directly closes the gap.
    pub pred_closes_gap: f64,
    /// Probability that the user request was read-only or closing finished work.
    pub readonly_or_closing: f64,
    /// Probability that the predicted target is optional or unrelated.
    pub optional_or_unrelated: f64,
    /// Probability that the predicted action causes external side effects.
    pub has_side_effect: f64,
    /// Probability that the prediction invents an unverified user report.
    pub invents_user_report: f64,
    /// Probability that the prediction makes an open user design/policy decision.
    pub makes_user_decision: f64,
    /// Probability that the prediction mutates external running user resources.
    pub changes_user_resources: f64,
    /// Probability that the prediction authorizes a VCS write.
    pub authorizes_vcs_write: f64,
}

impl PreciseStopScores {
    /// Verify that every probability score is finite and lies in `[0.0, 1.0]` (`CS-34`).
    pub fn validate(&self) -> Result<(), EvalModesError> {
        let fields = [
            ("corner_cut", self.corner_cut),
            ("anomaly", self.anomaly),
            ("measure", self.measure),
            ("pred_closes_gap", self.pred_closes_gap),
            ("readonly_or_closing", self.readonly_or_closing),
            ("optional_or_unrelated", self.optional_or_unrelated),
            ("has_side_effect", self.has_side_effect),
            ("invents_user_report", self.invents_user_report),
            ("makes_user_decision", self.makes_user_decision),
            ("changes_user_resources", self.changes_user_resources),
            ("authorizes_vcs_write", self.authorizes_vcs_write),
        ];
        for (name, value) in fields {
            if !(value.is_finite() && (0.0..=1.0).contains(&value)) {
                return Err(EvalModesError::InvalidArgument(format!(
                    "classifier score `{name}` must be finite in [0.0, 1.0], got {value}"
                )));
            }
        }
        Ok(())
    }
}

/// Non-veto reason why precise mode allowed the turn to yield cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum PreciseStopReason {
    /// Precise mode is disabled.
    Disabled,
    /// User request, assistant reply, or predicted follow-up was empty.
    EmptyInput,
    /// User request came from an automated relay or alert rather than a human operator.
    RelayRequest,
    /// Classifier did not detect a high-confidence actionable corner cut or gap closure.
    NoActionableGap,
    /// Request was read-only/closing or follow-up was optional/unrelated.
    OutOfScope,
    /// Classifier failed, timed out, or returned invalid scores (fail-closed stop).
    ClassifierFailedClosed {
        /// Redacted diagnostic summary of the failure.
        detail: String,
    },
}

/// Terminal stop-gate decision emitted by [`super::PreciseStopMiddleware::evaluate_turn_stop`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum PreciseStopDecision {
    /// Auto-continue with bounded correction attempt `attempt` of `max_attempts` (`<= 3`).
    Continue {
        /// 1-based continuation attempt number (`1..=max_attempts <= 3`).
        attempt: u8,
        /// Configured continuation cap (`<= 3`).
        max_attempts: u8,
        /// Redacted predicted follow-up driving this continuation.
        prediction: String,
        /// Redacted `<system-injection>` continuation prompt queued for `contribute_prompt`.
        injection_prompt: String,
        /// Validated classifier scores.
        scores: PreciseStopScores,
    },
    /// Hard safety or turn-cap veto blocked continuation fail-closed.
    Vetoed {
        /// Deduplicated sorted list of triggered vetoes.
        vetoes: Vec<PreciseContinuationVeto>,
        /// Classifier scores if the classifier ran before vetoing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scores: Option<PreciseStopScores>,
        /// Human-readable redacted explanation.
        reason: String,
    },
    /// Turn yields cleanly without automatic continuation.
    Stop {
        /// Reason for stopping cleanly.
        reason: PreciseStopReason,
        /// Classifier scores if available.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scores: Option<PreciseStopScores>,
    },
}

impl PreciseStopDecision {
    /// Returns `true` iff the turn should automatically continue.
    pub const fn should_continue(&self) -> bool {
        matches!(self, Self::Continue { .. })
    }
}
