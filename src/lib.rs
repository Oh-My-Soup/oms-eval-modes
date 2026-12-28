//! `oms-eval-modes` — Standalone opt-in evaluation hillclimbing (`ratchet`), corner-cut stop
//! gating (`precise`), continual refinement harness (`refine`), and hardened Skillshare registry
//! installer (`skillshare`) for OMS.
//!
//! # Security Invariants
//! - `#![forbid(unsafe_code)]` across every module.
//! - Secret redaction via `oms-redaction-kernel` ([`EvalRedactor`]) before local persistence,
//!   prompt contributions, diagnostics, and outbound requests (`CS-55`).
//! - Confined filesystem persistence and `.tar.gz` extraction strictly beneath
//!   [`oms_platform_fs_safe::ConfinedRoot`].
//! - Outbound Skillshare HTTP requests dispatch strictly through
//!   [`oms_sdk::HttpCredentialBroker::execute_http_pinned`] with
//!   [`oms_contracts::RedirectPolicy::DenyAll`] and fail closed if socket-address pinning is
//!   unavailable (`R19`, `B5`).
//! - Skillshare tarballs verify constant-time SRI SHA-512 digests BEFORE unpacking and require
//!   explicit [`oms_sdk::TrustedApprovalChannel`] approval when executable scripts are present
//!   (`R16`, `R22`).

#![forbid(unsafe_code)]
#![warn(clippy::arithmetic_side_effects)]

pub mod error;
#[cfg(feature = "precise")]
pub mod precise;
#[cfg(feature = "ratchet")]
pub mod ratchet;
pub mod redaction;
#[cfg(feature = "refine")]
pub mod refine;
#[cfg(feature = "skillshare")]
pub mod skillshare;
pub mod text;

pub use error::{EvalModesError, SsrfViolationKind};
#[cfg(feature = "precise")]
pub use precise::{
    PRECISE_MAX_CONTINUATIONS, PreciseClassifierPort, PreciseConfig, PreciseContinuationVeto,
    PreciseStopDecision, PreciseStopInput, PreciseStopMiddleware, PreciseStopReason,
    PreciseStopScores, PreciseThresholds, PreciseTurnFacts,
};
#[cfg(feature = "ratchet")]
pub use ratchet::{
    ApprovalHashCheck, ApprovalStageStatus, BestVariant, Direction, EvalResultRow, GateOutcome,
    GuardrailVerdict, InitFlowOptions, MetricVerdict, PairedDelta, PlanOptions, PreflightCheck,
    RATCHET_STAGES, RatchetController, RatchetGoal, RatchetPrice, RatchetRound, RatchetStage,
    RatchetState, RoundDecision, SplitPairDelta, SplitSummary, StageApprovalRecord, StopPolicy,
    VariantDataset, evaluate_guardrails, render_status_table, student_t_95_gate,
    student_t_critical_95, summarize_values,
};
pub use redaction::{
    EvalRedactor, MAX_LITERAL_SECRET_BYTES, MAX_REDACTED_LITERALS, MIN_REDACTED_LITERAL_BYTES,
    REDACTION_SENTINEL,
};
#[cfg(feature = "refine")]
pub use refine::{
    AppliedRefinementOp, RefinementAction, RefinementEntrySnapshot, RefinementFileSnapshot,
    RefinementKind, RefinementLog, RefinementLogEntry, RefinementOp, RefinementPlanRequest,
    RefinementPlanner, RefinementProposal, RefinementStoreDirs, RefinementStoreRoots,
    RefinementTrigger, RefinerModelPort, SubagentSpec, apply_and_snapshot,
    is_base_system_prompt_id, parse_refinement_proposal, rollback_refinement,
    validate_refinement_op,
};
#[cfg(feature = "skillshare")]
pub use skillshare::{
    DEFAULT_SKILLS_REGISTRY_URL, DnsResolver, PackEntry, SRI_SHA512_PREFIX, ScriptApprovalContext,
    ScriptFlagReason, SkillFile, SkillHome, SkillId, SkillInstallOutcome, SkillLockEntry,
    SkillLockfile, SkillManifest, SkillPackument, SkillPublishOptions, SkillPublishResponse,
    SkillReportedProvenance, SkillResolution, SkillScriptEntry, SkillScriptInspection,
    SkillSearchHit, SkillSearchResponse, SkillSearchSort, SkillSpec, SkillTarInstaller,
    SkillTarLimits, SkillUser, SkillVersionManifest, SkillVersionSummary, SkillshareClient,
    SkillshareClientConfig, SriSha512Verifier, SsrfGuard, SsrfPolicy, StaticDnsResolver,
    TokioDnsResolver, ValidatedEndpoint, pack_skill_tar_gz, parse_skill_spec,
    resolve_skill_version,
};

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const MODULE_ID: &str = "oms/eval-modes";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-eval-modes`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Embedded `oms-module.toml` manifest for this opt-in crate.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}

#[cfg(test)]
mod tests {
    use oms_contracts::{ContractSlot, ModuleManifest};

    use super::*;

    #[test]
    fn embedded_module_manifest_validates_for_middleware_slot() {
        let manifest = ModuleManifest::from_toml_str(module_manifest_toml()).unwrap();
        assert_eq!(manifest.module_id.as_str(), MODULE_ID);
        assert_eq!(manifest.publisher_id.as_str(), PUBLISHER_ID);
        assert_eq!(manifest.module_package_version.to_string(), MODULE_VERSION);
        manifest.check_host_compatibility().unwrap();
        assert!(
            manifest
                .compatible_interface(ContractSlot::Middleware)
                .is_ok()
        );
    }
}
