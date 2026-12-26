//! Serializable Ratchet state, approval hash check records, and bounded dataset types.

use std::collections::BTreeMap;

use oms_contracts::{ContentDigest, RelativeResourcePath};
use serde::{Deserialize, Serialize};

use crate::{
    error::EvalModesError,
    ratchet::stats::{Direction, GuardrailVerdict, PairedDelta, SplitSummary},
};

/// Ordered list of all three Ratchet approval stages.
pub const RATCHET_STAGES: [RatchetStage; 3] = [
    RatchetStage::Inputs,
    RatchetStage::Grader,
    RatchetStage::Plan,
];

/// Maximum length of a Ratchet flow slug (`[a-z0-9][a-z0-9_-]{0,63}`).
pub const MAX_FLOW_NAME_LEN: usize = 64;

/// Maximum number of evaluation cases tracked in a flow (`CS-37`).
pub const MAX_CASES: usize = 50_000;

/// Maximum number of gated rounds persisted in a single flow (`CS-37`).
pub const MAX_ROUNDS: usize = 10_000;

/// Maximum number of guardrail metrics held simultaneously (`CS-37`).
pub const MAX_HOLD_METRICS: usize = 64;

/// Maximum repetitions per evaluation case (`CS-37`).
pub const MAX_REPS: usize = 100;

/// Maximum size in bytes of `_state.json` (`CS-37`).
pub const MAX_STATE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum size in bytes of a variant JSONL file (`CS-37`).
pub const MAX_JSONL_BYTES: usize = 32 * 1024 * 1024;

/// Maximum entries allowed in any single path list (`cases_paths`, `harness_paths`, etc.).
pub const MAX_PATHS_PER_LIST: usize = 256;

/// Maximum single file size hashed when computing stage approval digests (`CS-37`).
pub const MAX_HASH_FILE_BYTES: usize = 8 * 1024 * 1024;

/// Maximum total files hashed across a single approval stage (`CS-37`).
pub const MAX_HASH_FILES: usize = 4_096;

/// Approval stage bound to a SHA-256 content digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RatchetStage {
    /// Frozen case inputs (`cases_paths`).
    Inputs,
    /// Evaluation runner and grader harness (`harness_paths`).
    Grader,
    /// Optimization goal, repetitions, stop policy, paths, split, and price overrides.
    Plan,
}

impl RatchetStage {
    /// Canonical lowercase label for serialization and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inputs => "inputs",
            Self::Grader => "grader",
            Self::Plan => "plan",
        }
    }
}

/// Round gate decision returned by [`super::RatchetController::gate_variant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoundDecision {
    /// Initial baseline round establishing the reference variant.
    Baseline,
    /// Candidate improved target on both train and test with all guardrails passing.
    Keep,
    /// Candidate regressed, overfit train only, or showed no change outside noise.
    Revert,
    /// Candidate needs additional reps or resolution of error-only slots before final gating.
    Rerun,
}

/// Optimization goal and guardrail specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RatchetGoal {
    /// Primary metric being optimized (e.g. `"score"`, `"cost_usd"`, `"latency_s"`).
    pub target: String,
    /// Desired direction for `target`.
    pub direction: Direction,
    /// Guardrail metrics that must remain measured and non-regressing on train and test.
    #[serde(default)]
    pub hold: Vec<String>,
    /// Explicit direction overrides for guardrail metrics.
    #[serde(default)]
    pub directions: BTreeMap<String, Direction>,
}

impl RatchetGoal {
    /// Resolve the optimization direction of `metric` (`cost_usd` and `latency_s` default to
    /// [`Direction::Lower`]; all other metrics default to [`Direction::Higher`]).
    pub fn metric_direction(&self, metric: &str) -> Direction {
        if metric == self.target {
            return self.direction;
        }
        if let Some(&dir) = self.directions.get(metric) {
            return dir;
        }
        if matches!(metric, "cost_usd" | "latency_s") {
            Direction::Lower
        } else {
            Direction::Higher
        }
    }
}

/// Per-million-token pricing override for a model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RatchetPrice {
    /// Input cost per 1M tokens in USD.
    pub input_per_million: f64,
    /// Output cost per 1M tokens in USD.
    pub output_per_million: f64,
    /// Optional cache-read cost per 1M tokens in USD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_million: Option<f64>,
    /// Optional cache-write cost per 1M tokens in USD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_million: Option<f64>,
}

/// Stopping criteria for a Ratchet loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopPolicy {
    /// Consecutive reverted/flat rounds before signaling plateau (`>= 2`).
    pub plateau: usize,
    /// Optional hard maximum number of post-baseline candidate rounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rounds: Option<usize>,
}

impl Default for StopPolicy {
    fn default() -> Self {
        Self {
            plateau: 3,
            max_rounds: None,
        }
    }
}

/// Cryptographic approval record binding a stage to its SHA-256 digest (`CS-27`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageApprovalRecord {
    /// Content SHA-256 digest verified at approval time.
    pub sha256: ContentDigest,
    /// Approval timestamp in Unix milliseconds.
    pub approved_at_unix_ms: u64,
}

/// Best variant observed so far in a Ratchet flow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BestVariant {
    /// Round index that produced this variant.
    pub round: usize,
    /// Variant name (`"baseline"` or `"v<N>"`).
    pub variant: String,
    /// Mean test-split target score, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_score: Option<f64>,
}

/// Recorded history entry for one gated Ratchet round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RatchetRound {
    /// Monotonic round index (`0` for baseline).
    pub round: usize,
    /// Variant identifier (`"baseline"` or `"v<N>"`).
    pub variant: String,
    /// Redacted human description of the candidate change.
    pub change: String,
    /// Gate decision.
    pub decision: RoundDecision,
    /// Structured explanation lines for the decision.
    pub reasons: Vec<String>,
    /// Per-metric train split summaries.
    pub train: BTreeMap<String, SplitSummary>,
    /// Per-metric test split summaries.
    pub test: BTreeMap<String, SplitSummary>,
    /// Count of infrastructure error rows in `errors.jsonl`.
    pub errors: usize,
    /// Count of truncated rows excluded from quality means.
    pub truncated: usize,
    /// Timestamp in Unix milliseconds.
    pub recorded_at_unix_ms: u64,
}

/// Persistent host-owned state of a Ratchet flow (`_state.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RatchetState {
    /// Schema version (`1`).
    pub version: u32,
    /// Validated flow slug.
    pub flow: String,
    /// Workspace-relative paths holding evaluation cases.
    pub cases_paths: Vec<RelativeResourcePath>,
    /// Workspace-relative paths holding runner and grader harness files.
    pub harness_paths: Vec<RelativeResourcePath>,
    /// Workspace-relative paths the candidate is allowed to tune.
    pub change_paths: Vec<RelativeResourcePath>,
    /// Additional workspace-relative paths explicitly frozen off-limits.
    #[serde(default)]
    pub off_limits: Vec<RelativeResourcePath>,
    /// Optional runner command template (`{variant}` and `{flow_dir}` placeholders).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Target metric and guardrails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal: Option<RatchetGoal>,
    /// Repetitions per case.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reps: Option<usize>,
    /// Plateau and round-budget stop policy.
    pub stop: StopPolicy,
    /// Sorted frozen train-split case IDs.
    #[serde(default)]
    pub train_ids: Vec<String>,
    /// Sorted frozen held-out test-split case IDs.
    #[serde(default)]
    pub test_ids: Vec<String>,
    /// Deterministic PRNG seed used to build the train/test split.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_seed: Option<u64>,
    /// Inputs digest locked when the baseline was gated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_inputs_sha: Option<ContentDigest>,
    /// Stage approval digests keyed by [`RatchetStage`].
    #[serde(default)]
    pub approvals: BTreeMap<RatchetStage, StageApprovalRecord>,
    /// Chronological list of gated rounds.
    #[serde(default)]
    pub rounds: Vec<RatchetRound>,
    /// Current best accepted variant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<BestVariant>,
    /// Most recent round index.
    pub current_round: usize,
    /// Consecutive flat/reverted rounds since last improvement.
    pub flat_rounds: usize,
    /// Optional per-model token price overrides.
    #[serde(default)]
    pub prices: BTreeMap<String, RatchetPrice>,
}

/// Approval freshness status for a single [`RatchetStage`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ApprovalStageStatus {
    /// Stage has never been approved.
    Missing,
    /// Recorded digest matches current workspace/plan content.
    Current {
        /// Matching SHA-256 digest.
        digest: ContentDigest,
    },
    /// Workspace or plan content changed (or became invalid) after approval.
    Stale {
        /// Digest captured when the stage was approved.
        recorded: ContentDigest,
        /// Current computed digest (`None` if the stage is currently incomplete).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        current: Option<ContentDigest>,
    },
}

/// Result of checking approval hash freshness across all Ratchet stages (`inputs`, `grader`,
/// `plan`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalHashCheck {
    /// Per-stage freshness verdict.
    pub stages: BTreeMap<RatchetStage, ApprovalStageStatus>,
}

impl ApprovalHashCheck {
    /// Returns `true` iff every required stage (`inputs`, `grader`, `plan`) is [`ApprovalStageStatus::Current`].
    pub fn is_all_current(&self) -> bool {
        RATCHET_STAGES.iter().all(|stage| {
            matches!(
                self.stages.get(stage),
                Some(ApprovalStageStatus::Current { .. })
            )
        })
    }

    /// Return every stage whose approval is missing or stale.
    pub fn blocked_stages(&self) -> Vec<(RatchetStage, ApprovalStageStatus)> {
        RATCHET_STAGES
            .iter()
            .filter_map(|&stage| match self.stages.get(&stage) {
                Some(ApprovalStageStatus::Current { .. }) => None,
                Some(other) => Some((stage, other.clone())),
                None => Some((stage, ApprovalStageStatus::Missing)),
            })
            .collect()
    }

    /// Fail closed with [`EvalModesError::ApprovalMissing`] or [`EvalModesError::ApprovalStale`]
    /// if any stage is not current.
    pub fn require_current(&self) -> Result<(), EvalModesError> {
        for stage in RATCHET_STAGES {
            match self.stages.get(&stage) {
                Some(ApprovalStageStatus::Current { .. }) => {}
                Some(ApprovalStageStatus::Missing) | None => {
                    return Err(EvalModesError::ApprovalMissing {
                        stage: stage.as_str().to_owned(),
                        detail: format!(
                            "stage `{}` must be explicitly approved before gating",
                            stage.as_str()
                        ),
                    });
                }
                Some(ApprovalStageStatus::Stale { recorded, current }) => {
                    let current_text = current
                        .as_ref()
                        .map_or_else(|| "incomplete".to_owned(), ToString::to_string);
                    return Err(EvalModesError::ApprovalStale {
                        stage: stage.as_str().to_owned(),
                        detail: format!(
                            "recorded digest {recorded} does not match current digest {current_text}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Paired train and test deltas for one metric.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SplitPairDelta {
    /// Paired delta over train cases.
    pub train: PairedDelta,
    /// Paired delta over held-out test cases.
    pub test: PairedDelta,
}

/// Parsed single row from a variant's `results.jsonl` or `errors.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalResultRow {
    /// Evaluation case identifier matching `train_ids` or `test_ids`.
    pub prompt_id: String,
    /// Zero-based repetition index (`0..reps`).
    #[serde(default)]
    pub rep: usize,
    /// Optional status (`"truncated"` excludes the row from quality means).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Optional grade payload (bool, number, or key->bool/number map).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grade: Option<serde_json::Value>,
    /// Optional explicit per-row cost in USD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Additional numeric metrics recorded on the row (e.g. `latency_s`).
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
}

/// Complete variant observation bundle (results, infra errors, and trace filenames).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VariantDataset {
    /// Scored rows from `results.jsonl`.
    pub rows: Vec<EvalResultRow>,
    /// Infrastructure error rows from `errors.jsonl`.
    pub errors: Vec<EvalResultRow>,
    /// Filenames present in `<variant>/traces/` (checked for held-out test leakage).
    pub trace_files: Vec<String>,
}

/// Outcome returned by gating a baseline or candidate variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateOutcome {
    /// Variant name (`"baseline"` or `"v<N>"`).
    pub variant: String,
    /// Round decision (`Baseline`, `Keep`, `Revert`, or `Rerun`).
    pub decision: RoundDecision,
    /// Guardrail evaluation verdict across `goal.hold`.
    pub guardrail_verdict: GuardrailVerdict,
    /// Decision explanation strings.
    pub reasons: Vec<String>,
    /// Non-fatal diagnostic warnings.
    pub warnings: Vec<String>,
    /// Paired train/test deltas per metric (empty on `baseline` or error-only `rerun`).
    pub deltas: BTreeMap<String, SplitPairDelta>,
    /// Best accepted variant after this round.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<BestVariant>,
    /// Whether consecutive flat/reverted rounds reached `stop.plateau`.
    pub plateau: bool,
    /// Whether the loop reached `plateau` or `stop.max_rounds`.
    pub done: bool,
    /// Rendered Markdown status table across all gated rounds.
    pub status_table: String,
}
