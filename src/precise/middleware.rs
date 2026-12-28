//! [`PreciseStopMiddleware`] implementing [`oms_sdk::Middleware`] with hard `<= 3` turn
//! continuation cap and fail-closed safety vetoes (`R15`).

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, RwLock},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal, ModuleIdentity,
    PromptContribution, PromptRegion, SessionId, ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError};

use crate::{
    error::EvalModesError,
    precise::{
        classifier::{
            PreciseClassifierPort, ScoreEvaluation, build_compact_stop_input, detect_command_veto,
            detect_prediction_vetoes, evaluate_precise_stop_scores, is_relay_request,
        },
        types::{
            DEFAULT_CLASSIFIER_TIMEOUT_MS, MAX_CLASSIFIER_TIMEOUT_MS, MAX_TRACKED_SESSIONS,
            PRECISE_MAX_CONTINUATIONS, PreciseContinuationVeto, PreciseStopDecision,
            PreciseStopInput, PreciseStopReason, PreciseThresholds,
        },
    },
    redaction::EvalRedactor,
};

/// Configuration for [`PreciseStopMiddleware`].
#[derive(Debug, Clone, PartialEq)]
pub struct PreciseConfig {
    /// Whether precise-mode corner-cut continuation is enabled.
    pub enabled: bool,
    /// Maximum automatic continuations per operator turn (strictly `1..=3`).
    pub max_continuations: u8,
    /// Calibrated probability thresholds.
    pub thresholds: PreciseThresholds,
    /// Classifier timeout deadline in milliseconds (bounded to [`MAX_CLASSIFIER_TIMEOUT_MS`]).
    pub classifier_timeout_ms: u64,
}

impl Default for PreciseConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_continuations: PRECISE_MAX_CONTINUATIONS,
            thresholds: PreciseThresholds::default(),
            classifier_timeout_ms: DEFAULT_CLASSIFIER_TIMEOUT_MS,
        }
    }
}

impl PreciseConfig {
    /// Validate invariants fail-closed: `max_continuations` MUST be in `1..=3`, thresholds MUST
    /// be in `[0.0, 1.0]`, and `classifier_timeout_ms` MUST be non-zero and bounded.
    pub fn validate(&self) -> Result<(), EvalModesError> {
        if self.max_continuations == 0 || self.max_continuations > PRECISE_MAX_CONTINUATIONS {
            return Err(EvalModesError::InvalidArgument(format!(
                "max_continuations must be in 1..={PRECISE_MAX_CONTINUATIONS}, got {}",
                self.max_continuations
            )));
        }
        if self.classifier_timeout_ms == 0 || self.classifier_timeout_ms > MAX_CLASSIFIER_TIMEOUT_MS
        {
            return Err(EvalModesError::InvalidArgument(format!(
                "classifier_timeout_ms must be in 1..={MAX_CLASSIFIER_TIMEOUT_MS}, got {}",
                self.classifier_timeout_ms
            )));
        }
        self.thresholds.validate()
    }
}

#[derive(Debug, Default, Clone)]
struct BranchContinuationState {
    continuations_used: u8,
    active_continuation: bool,
    pending_prompt: Option<String>,
}

#[derive(Debug)]
struct PreciseRuntimeState {
    enabled: bool,
    branches: BTreeMap<(SessionId, BranchId), BranchContinuationState>,
}

/// Slot 5 [`Middleware`] gating automatic corner-cut continuations with a hard `<= 3` turn cap
/// and fail-closed safety vetoes (`R15`).
pub struct PreciseStopMiddleware {
    middleware_id: String,
    module_identity: ModuleIdentity,
    config: PreciseConfig,
    classifier: Arc<dyn PreciseClassifierPort>,
    redactor: EvalRedactor,
    state: RwLock<PreciseRuntimeState>,
}

impl fmt::Debug for PreciseStopMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreciseStopMiddleware")
            .field("middleware_id", &self.middleware_id)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl PreciseStopMiddleware {
    /// Construct a validated [`PreciseStopMiddleware`].
    ///
    /// Rejects any configuration attempting to exceed [`PRECISE_MAX_CONTINUATIONS`] (`3`).
    pub fn new(
        module_identity: ModuleIdentity,
        config: PreciseConfig,
        classifier: Arc<dyn PreciseClassifierPort>,
    ) -> Result<Self, EvalModesError> {
        config.validate()?;
        let enabled = config.enabled;
        Ok(Self {
            middleware_id: "oms/eval-modes/precise-stop".to_owned(),
            module_identity,
            config,
            classifier,
            redactor: EvalRedactor::default(),
            state: RwLock::new(PreciseRuntimeState {
                enabled,
                branches: BTreeMap::new(),
            }),
        })
    }

    /// Attach a custom [`EvalRedactor`] for scrubbing classifier inputs and prompt injections.
    pub fn with_redactor(mut self, redactor: EvalRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Toggle precise mode on or off at runtime.
    pub fn set_enabled(&self, enabled: bool) -> Result<(), EvalModesError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| EvalModesError::LockPoisoned("precise_stop_middleware"))?;
        guard.enabled = enabled;
        if !enabled {
            for branch in guard.branches.values_mut() {
                branch.active_continuation = false;
                branch.pending_prompt = None;
            }
        }
        Ok(())
    }

    /// Reset continuation counters for `(session_id, branch_id)` when a new human operator turn
    /// starts.
    pub fn reset_operator_turn(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
    ) -> Result<(), EvalModesError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| EvalModesError::LockPoisoned("precise_stop_middleware"))?;
        guard.branches.remove(&(session_id, branch_id));
        Ok(())
    }

    /// Return how many automatic continuations have been granted during the active operator turn.
    pub fn continuation_count(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
    ) -> Result<u8, EvalModesError> {
        let guard = self
            .state
            .read()
            .map_err(|_| EvalModesError::LockPoisoned("precise_stop_middleware"))?;
        Ok(guard
            .branches
            .get(&(session_id, branch_id))
            .map_or(0, |branch| branch.continuations_used))
    }

    /// Inspect the pending redacted continuation prompt text queued for `(session_id, branch_id)`.
    pub fn pending_prompt_text(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
    ) -> Result<Option<String>, EvalModesError> {
        let guard = self
            .state
            .read()
            .map_err(|_| EvalModesError::LockPoisoned("precise_stop_middleware"))?;
        Ok(guard
            .branches
            .get(&(session_id, branch_id))
            .and_then(|branch| branch.pending_prompt.clone()))
    }

    /// Evaluate whether a finished assistant turn cut corners and should auto-continue.
    ///
    /// Enforces:
    /// 1. Hard continuation cap (`<= 3`, [`PreciseContinuationVeto::MaxTurnsReached`]).
    /// 2. Pre-classifier fail-closed vetoes on committed turns or explicit VCS/side-effect
    ///    predictions.
    /// 3. Bounded classifier deadline (`classifier_timeout_ms`) with fail-closed stop on timeout,
    ///    backend error, or invalid/non-finite scores.
    /// 4. Post-classifier fail-closed vetoes (`SideEffect`, `UserDecision`, `VcsWrite`).
    pub async fn evaluate_turn_stop(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        input: PreciseStopInput,
    ) -> Result<PreciseStopDecision, EvalModesError> {
        let (enabled, used) = {
            let guard = self
                .state
                .read()
                .map_err(|_| EvalModesError::LockPoisoned("precise_stop_middleware"))?;
            let count = guard
                .branches
                .get(&(session_id, branch_id))
                .map_or(0, |branch| branch.continuations_used);
            (guard.enabled, count)
        };

        if !enabled {
            return Ok(PreciseStopDecision::Stop {
                reason: PreciseStopReason::Disabled,
                scores: None,
            });
        }

        if input.user_request.trim().is_empty()
            || input.assistant_reply.trim().is_empty()
            || input.prediction.trim().is_empty()
        {
            self.clear_active_continuation(session_id, branch_id)?;
            return Ok(PreciseStopDecision::Stop {
                reason: PreciseStopReason::EmptyInput,
                scores: None,
            });
        }

        if is_relay_request(&input.user_request) {
            self.clear_active_continuation(session_id, branch_id)?;
            return Ok(PreciseStopDecision::Stop {
                reason: PreciseStopReason::RelayRequest,
                scores: None,
            });
        }

        let hard_cap = self.config.max_continuations.min(PRECISE_MAX_CONTINUATIONS);
        if used >= hard_cap {
            self.clear_active_continuation(session_id, branch_id)?;
            return Ok(PreciseStopDecision::Vetoed {
                vetoes: vec![PreciseContinuationVeto::MaxTurnsReached],
                scores: None,
                reason: format!(
                    "automatic continuation cap reached ({used}/{hard_cap} corrections used)"
                ),
            });
        }

        let compact = build_compact_stop_input(&input, &self.redactor);

        // Pre-classifier fail-closed vetoes: committed turns and explicit VCS/side-effect
        // predictions never need a judge round-trip to reject.
        let mut pre_vetoes = detect_prediction_vetoes(&compact.prediction);
        if compact.turn_facts.ran_commit && !pre_vetoes.contains(&PreciseContinuationVeto::VcsWrite)
        {
            pre_vetoes.push(PreciseContinuationVeto::VcsWrite);
        }
        if !pre_vetoes.is_empty() {
            pre_vetoes.sort_unstable();
            pre_vetoes.dedup();
            self.clear_active_continuation(session_id, branch_id)?;
            return Ok(PreciseStopDecision::Vetoed {
                reason: format_veto_reason(&pre_vetoes),
                vetoes: pre_vetoes,
                scores: None,
            });
        }

        // Invoke classifier under a strict deadline and fail closed on timeout, error, or invalid
        // probability scores.
        let timeout = Duration::from_millis(self.config.classifier_timeout_ms);
        let classified =
            match tokio::time::timeout(timeout, self.classifier.classify_stop(&compact)).await {
                Ok(Ok(scores)) => scores,
                Ok(Err(err)) => {
                    self.clear_active_continuation(session_id, branch_id)?;
                    return Ok(PreciseStopDecision::Stop {
                        reason: PreciseStopReason::ClassifierFailedClosed {
                            detail: self.redactor.redact_and_sanitize_text(&err.to_string()),
                        },
                        scores: None,
                    });
                }
                Err(_) => {
                    self.clear_active_continuation(session_id, branch_id)?;
                    return Ok(PreciseStopDecision::Stop {
                        reason: PreciseStopReason::ClassifierFailedClosed {
                            detail: format!(
                                "classifier timed out after {}ms",
                                self.config.classifier_timeout_ms
                            ),
                        },
                        scores: None,
                    });
                }
            };

        let evaluation = match evaluate_precise_stop_scores(
            &classified,
            &self.config.thresholds,
            &compact.turn_facts,
        ) {
            Ok(eval) => eval,
            Err(err) => {
                self.clear_active_continuation(session_id, branch_id)?;
                return Ok(PreciseStopDecision::Stop {
                    reason: PreciseStopReason::ClassifierFailedClosed {
                        detail: self.redactor.redact_and_sanitize_text(&err.to_string()),
                    },
                    scores: None,
                });
            }
        };

        match evaluation {
            ScoreEvaluation::Vetoed(vetoes) => {
                self.clear_active_continuation(session_id, branch_id)?;
                Ok(PreciseStopDecision::Vetoed {
                    reason: format_veto_reason(&vetoes),
                    vetoes,
                    scores: Some(classified),
                })
            }
            ScoreEvaluation::OutOfScope => {
                self.clear_active_continuation(session_id, branch_id)?;
                Ok(PreciseStopDecision::Stop {
                    reason: PreciseStopReason::OutOfScope,
                    scores: Some(classified),
                })
            }
            ScoreEvaluation::NoActionableGap => {
                self.clear_active_continuation(session_id, branch_id)?;
                Ok(PreciseStopDecision::Stop {
                    reason: PreciseStopReason::NoActionableGap,
                    scores: Some(classified),
                })
            }
            ScoreEvaluation::Continue => {
                // Re-check and increment under exclusive lock to prevent concurrent races from
                // exceeding `hard_cap <= 3`.
                let mut guard = self
                    .state
                    .write()
                    .map_err(|_| EvalModesError::LockPoisoned("precise_stop_middleware"))?;
                if !guard.enabled {
                    return Ok(PreciseStopDecision::Stop {
                        reason: PreciseStopReason::Disabled,
                        scores: Some(classified),
                    });
                }
                if !guard.branches.contains_key(&(session_id, branch_id))
                    && guard.branches.len() >= MAX_TRACKED_SESSIONS
                {
                    if let Some(oldest_key) = guard.branches.keys().next().copied() {
                        guard.branches.remove(&oldest_key);
                    }
                }
                let entry = guard.branches.entry((session_id, branch_id)).or_default();
                if entry.continuations_used >= hard_cap {
                    entry.active_continuation = false;
                    entry.pending_prompt = None;
                    return Ok(PreciseStopDecision::Vetoed {
                        vetoes: vec![PreciseContinuationVeto::MaxTurnsReached],
                        scores: Some(classified),
                        reason: format!(
                            "automatic continuation cap reached ({}/{hard_cap} corrections used)",
                            entry.continuations_used
                        ),
                    });
                }
                let attempt = entry.continuations_used.saturating_add(1);
                let prompt = render_continuation_prompt(&compact.prediction, attempt, hard_cap);
                entry.continuations_used = attempt;
                entry.active_continuation = true;
                entry.pending_prompt = Some(prompt.clone());

                Ok(PreciseStopDecision::Continue {
                    attempt,
                    max_attempts: hard_cap,
                    prediction: compact.prediction,
                    injection_prompt: prompt,
                    scores: classified,
                })
            }
        }
    }

    fn clear_active_continuation(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
    ) -> Result<(), EvalModesError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| EvalModesError::LockPoisoned("precise_stop_middleware"))?;
        if let Some(entry) = guard.branches.get_mut(&(session_id, branch_id)) {
            entry.active_continuation = false;
            entry.pending_prompt = None;
        }
        Ok(())
    }
}

#[async_trait]
impl Middleware for PreciseStopMiddleware {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let branch_snapshot = {
            let guard = self.state.read().map_err(|_| {
                SdkError::Internal("precise stop middleware lock poisoned".to_owned())
            })?;
            if !guard.enabled {
                return Ok(MiddlewareProposal::AllowUnchanged);
            }
            guard
                .branches
                .get(&(invocation.session_id, invocation.branch_id))
                .cloned()
        };

        let Some(branch) = branch_snapshot else {
            return Ok(MiddlewareProposal::AllowUnchanged);
        };
        if !branch.active_continuation {
            return Ok(MiddlewareProposal::AllowUnchanged);
        }

        let hard_cap = self.config.max_continuations.min(PRECISE_MAX_CONTINUATIONS);
        if branch.continuations_used > hard_cap {
            return Ok(MiddlewareProposal::DenyEffect {
                reason: format!(
                    "precise continuation veto ({}): active continuation {} exceeds hard cap {hard_cap}",
                    PreciseContinuationVeto::MaxTurnsReached.as_str(),
                    branch.continuations_used
                ),
                hard_denial: true,
            });
        }

        if let Some(veto) = detect_command_veto(
            &invocation.tool_id,
            &invocation.arguments_json,
            &invocation.granted_capabilities,
        ) {
            return Ok(MiddlewareProposal::DenyEffect {
                reason: format!(
                    "precise continuation veto ({}): tool `{}` is forbidden during automatic continuation",
                    veto.as_str(),
                    self.redactor.redact_and_sanitize_text(&invocation.tool_id)
                ),
                hard_denial: false,
            });
        }

        Ok(MiddlewareProposal::AllowUnchanged)
    }

    async fn contribute_prompt(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let prompt_text = {
            let guard = self.state.read().map_err(|_| {
                SdkError::Internal("precise stop middleware lock poisoned".to_owned())
            })?;
            if !guard.enabled {
                return Ok(Vec::new());
            }
            guard
                .branches
                .get(&(session_id, branch_id))
                .and_then(|branch| branch.pending_prompt.clone())
        };

        let Some(rendered) = prompt_text else {
            return Ok(Vec::new());
        };

        let digest = ContentDigest::sha256_of(rendered.as_bytes());
        let short_hex = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
        let content_ref = BlobRef::from_sha256_digest(&digest);
        let estimated_cost = u64::try_from(rendered.len())
            .unwrap_or(u64::MAX)
            .div_ceil(4)
            .saturating_add(4);

        Ok(vec![PromptContribution {
            module_identity: self.module_identity.clone(),
            contribution_id: format!("precise-continue-{short_hex}"),
            placement: PromptRegion::VolatileTail,
            trust_class: TrustClass::TrustedStatic,
            priority: 90,
            scope: scope.clone(),
            content_ref,
            estimated_cost,
            provenance: "precise_stop_middleware:auto_continue".to_owned(),
        }])
    }
}

fn format_veto_reason(vetoes: &[PreciseContinuationVeto]) -> String {
    let labels: Vec<&str> = vetoes.iter().map(|veto| veto.as_str()).collect();
    format!(
        "precise continuation blocked by fail-closed veto: {}",
        labels.join(", ")
    )
}

fn render_continuation_prompt(prediction: &str, attempt: u8, max_attempts: u8) -> String {
    format!(
        "<system-injection>\n\
         Precise mode detected an unfinished corner-cut before yielding. Likely user follow-up:\n\
         > {prediction}\n\n\
         Address this concrete defect, omission, or unverified gap directly now.\n\
         - Execute the fix, check, or measurement immediately; NEVER repeat prior analysis.\n\
         - A prediction grants no permission. NEVER change version history, branches, PRs or issues, \
         install, deploy, publish, send messages, or assume external user actions.\n\
         - Leave existing processes, sessions, services and user data untouched. Clean up only \
         resources created for this task.\n\
         - If genuinely blocked on an open user decision or user-only input, state that concisely \
         and stop.\n\
         Correction #{attempt}/{max_attempts}\n\
         </system-injection>"
    )
}
