//! Precise-mode corner-cut stop classifier and fail-closed auto-continuation middleware (`R15`).
//!
//! Enforces:
//! - Hard `<= 3` automatic continuation cap per operator turn ([`PRECISE_MAX_CONTINUATIONS`]).
//! - Fail-closed vetoes ([`PreciseContinuationVeto::SideEffect`],
//!   [`PreciseContinuationVeto::UserDecision`], [`PreciseContinuationVeto::VcsWrite`],
//!   [`PreciseContinuationVeto::MaxTurnsReached`]) both before issuing a continuation and during
//!   [`oms_sdk::Middleware::before_tool_authorize`] while an automatic continuation is active.
//! - Immutable, redacted [`oms_contracts::PromptContribution`]s placed strictly in
//!   [`oms_contracts::PromptRegion::VolatileTail`] (never mutating `SystemInstructions`).

mod classifier;
mod middleware;
mod types;

pub use self::{
    classifier::{
        PreciseClassifierPort, ScoreEvaluation, build_compact_stop_input, detect_command_veto,
        detect_prediction_vetoes, evaluate_precise_stop_scores, is_relay_request,
    },
    middleware::{PreciseConfig, PreciseStopMiddleware},
    types::{
        ASSISTANT_HEAD_DEN, ASSISTANT_HEAD_NUM, DEFAULT_CLASSIFIER_TIMEOUT_MS,
        MAX_ASSISTANT_REPLY_CHARS, MAX_CLASSIFIER_TIMEOUT_MS, MAX_PREDICTION_CHARS,
        MAX_TRACKED_SESSIONS, MAX_USER_REQUEST_CHARS, PRECISE_MAX_CONTINUATIONS,
        PreciseContinuationVeto, PreciseStopDecision, PreciseStopInput, PreciseStopReason,
        PreciseStopScores, PreciseThresholds, PreciseTurnFacts,
    },
};
