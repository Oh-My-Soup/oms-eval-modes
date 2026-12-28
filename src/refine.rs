//! Continual harness trajectory refinement planner, confined store backends, append-only
//! `refinements.jsonl` audit log, and atomic rollback (`R15`).
//!
//! Enforces:
//! - Immutable base system prompt: any op attempting to alter or remove the base system prompt is
//!   rejected fail-closed with [`crate::EvalModesError::BasePromptImmutable`] before any write.
//! - Immutable revalidated proposals: [`RefinementPlanner`] produces [`RefinementProposal`] values
//!   without mutating disk; [`apply_and_snapshot`] revalidates every op and records lossless
//!   before/after entry and file snapshots into `refinements.jsonl`.
//! - Atomic rollback via [`rollback_refinement`]: restores byte-exact pre-pass snapshots when no
//!   later edits intervened, or falls back to entry-wise inverse ops while preserving unrelated
//!   edits.

mod apply;
mod formats;
mod log;
mod planner;
mod store;
mod types;

pub use self::{
    apply::{apply_and_snapshot, rollback_refinement},
    log::{REFINEMENT_LOG_FILENAME, RefinementLog},
    planner::{
        RefinementPlanRequest, RefinementPlanner, RefinerModelPort, extract_json_object,
        is_base_system_prompt_id, parse_refinement_proposal, validate_refinement_op,
    },
    store::{
        MANAGED_SKILL_FILENAME, MEMORY_NOTES_FILENAME, PROMPT_NOTES_FILENAME,
        REFINEMENT_LOCK_FILENAME, RefinementStoreDirs, RefinementStoreRoots,
        SUBAGENT_SPECS_FILENAME,
    },
    types::{
        AppliedRefinementOp, MAX_CONTENT_BYTES, MAX_CONVERSATION_TAIL_CHARS, MAX_ENTRY_ID_LEN,
        MAX_LOG_BYTES, MAX_LOG_ENTRIES, MAX_MEMORY_LESSONS, MAX_OPS_PER_PROPOSAL, MAX_PROMPT_NOTES,
        MAX_SUBAGENT_SPECS, MAX_TITLE_BYTES, REFINEMENT_KINDS, RefinementAction,
        RefinementEntrySnapshot, RefinementFileSnapshot, RefinementKind, RefinementLogEntry,
        RefinementOp, RefinementProposal, RefinementTrigger, SubagentSpec,
    },
};
