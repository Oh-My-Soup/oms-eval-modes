//! Host-side Ratchet eval hillclimbing controller, statistics, approval freshness, and keep/revert
//! gate.
//!
//! All evaluation invariants live in host Rust code outside model control:
//! - SHA-256 stage approval hashes (`inputs`, `grader`, `plan`) verified via [`ApprovalHashCheck`].
//! - Deterministic tag-stratified train/test splits frozen once a baseline is gated.
//! - Completeness checks and held-out trace leakage refusal.
//! - Pure-Rust two-sided 95% Student-t confidence interval gating via [`student_t_95_gate`].
//! - Fail-closed guardrail evaluation via [`GuardrailVerdict`].

mod controller;
mod gate;
mod state;
mod stats;

pub use self::{
    controller::{InitFlowOptions, PlanOptions, PreflightCheck, RatchetController},
    gate::render_status_table,
    state::{
        ApprovalHashCheck, ApprovalStageStatus, BestVariant, EvalResultRow, GateOutcome, MAX_CASES,
        MAX_FLOW_NAME_LEN, MAX_HASH_FILE_BYTES, MAX_HASH_FILES, MAX_HOLD_METRICS, MAX_JSONL_BYTES,
        MAX_PATHS_PER_LIST, MAX_REPS, MAX_ROUNDS, MAX_STATE_BYTES, RATCHET_STAGES, RatchetGoal,
        RatchetPrice, RatchetRound, RatchetStage, RatchetState, RoundDecision, SplitPairDelta,
        StageApprovalRecord, StopPolicy, VariantDataset,
    },
    stats::{
        Direction, GuardrailVerdict, MetricVerdict, PairedDelta, SplitSummary, evaluate_guardrails,
        student_t_95_gate, student_t_critical_95, summarize_values,
    },
};
