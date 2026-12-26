//! Typed data structures and bounds for the `/refine` continual harness (`CS-37`).

use std::collections::BTreeMap;

use oms_contracts::ContentDigest;
use serde::{Deserialize, Serialize};

/// Ordered list of all four editable continual-harness entry kinds.
pub const REFINEMENT_KINDS: [RefinementKind; 4] = [
    RefinementKind::PromptNote,
    RefinementKind::Memory,
    RefinementKind::SkillDescription,
    RefinementKind::SubagentSpec,
];

/// Maximum CRUD ops accepted in a single [`RefinementProposal`] (`CS-37`).
pub const MAX_OPS_PER_PROPOSAL: usize = 64;

/// Maximum UTF-8 byte length of a normalized entry identifier (`CS-37`).
pub const MAX_ENTRY_ID_LEN: usize = 80;

/// Maximum UTF-8 byte length of an entry title/description (`CS-37`).
pub const MAX_TITLE_BYTES: usize = 256;

/// Maximum UTF-8 byte length of an entry body/content (`CS-37`).
pub const MAX_CONTENT_BYTES: usize = 64 * 1024;

/// Maximum size in bytes of `refinements.jsonl` (`CS-37`).
pub const MAX_LOG_BYTES: usize = 16 * 1024 * 1024;

/// Maximum total entries retained in `refinements.jsonl` (`CS-37`).
pub const MAX_LOG_ENTRIES: usize = 10_000;

/// Maximum trailing conversation characters included in a refiner planning request (`CS-37`).
pub const MAX_CONVERSATION_TAIL_CHARS: usize = 80_000;

/// Maximum managed prompt notes allowed in `.oms/AGENTS.md` (`CS-37`).
pub const MAX_PROMPT_NOTES: usize = 256;

/// Maximum tagged learned lessons managed in `learned.md` (`CS-37`).
pub const MAX_MEMORY_LESSONS: usize = 1_000;

/// Maximum reusable subagent specs persisted in `subagent-specs.json` (`CS-37`).
pub const MAX_SUBAGENT_SPECS: usize = 256;

/// Backing continual-harness store targeted by a [`RefinementOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RefinementKind {
    /// Supplemental prompt note inside the managed block of project `.oms/AGENTS.md`.
    #[serde(rename = "promptNote")]
    PromptNote,
    /// Durable learned lesson line inside local memories `learned.md`.
    #[serde(rename = "memory")]
    Memory,
    /// Isolated managed skill description and body (`managed-skills/<name>/SKILL.md`).
    #[serde(rename = "skillDescription")]
    SkillDescription,
    /// Reusable delegation task template (`subagent-specs.json`).
    #[serde(rename = "subagentSpec")]
    SubagentSpec,
}

impl RefinementKind {
    /// Canonical camelCase wire label matching the refiner JSON schema.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PromptNote => "promptNote",
            Self::Memory => "memory",
            Self::SkillDescription => "skillDescription",
            Self::SubagentSpec => "subagentSpec",
        }
    }
}

/// CRUD action proposed by the refiner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefinementAction {
    /// Create a new entry (fails if `id` already exists).
    Add,
    /// Replace an existing entry (fails if `id` does not exist).
    Update,
    /// Delete an existing entry (fails if `id` does not exist).
    Remove,
}

impl RefinementAction {
    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Update => "update",
            Self::Remove => "remove",
        }
    }
}

/// Trigger source recorded on each [`RefinementLogEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RefinementTrigger {
    /// Operator invoked `/refine` explicitly.
    #[serde(rename = "manual")]
    Manual,
    /// Automatic post-compaction refinement pass.
    #[serde(rename = "auto:compact")]
    AutoCompact,
    /// Automatic periodic turn-interval refinement pass.
    #[serde(rename = "auto:turnInterval")]
    AutoTurnInterval,
    /// Rollback pass reversing an earlier refinement entry.
    #[serde(rename = "rollback")]
    Rollback,
}

impl RefinementTrigger {
    /// Returns `true` for automatic background triggers subject to cooldown throttling.
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::AutoCompact | Self::AutoTurnInterval)
    }

    /// Canonical wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::AutoCompact => "auto:compact",
            Self::AutoTurnInterval => "auto:turnInterval",
            Self::Rollback => "rollback",
        }
    }
}

/// Single CRUD operation proposed by [`super::RefinementPlanner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefinementOp {
    /// CRUD action (`add`, `update`, or `remove`).
    pub action: RefinementAction,
    /// Target store kind.
    pub kind: RefinementKind,
    /// Stable entry slug (required for `update`/`remove`, optional for `add`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Note heading, skill description, or subagent spec description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Entry body text (`SKILL.md` markdown body, note body, memory lesson, or subagent prompt).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Optional preferred model (used only for `subagentSpec`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Short rationale linking this op to trajectory evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Immutable validated proposal produced by [`super::RefinementPlanner`] (`R15`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefinementProposal {
    /// One-sentence summary of the refinement pass.
    pub summary: String,
    /// Trajectory evidence backing the proposed ops.
    pub rationale: String,
    /// Optional expected improvement and validation criteria.
    #[serde(
        rename = "expectedOutcome",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub expected_outcome: Option<String>,
    /// Ordered bounded list of proposed CRUD operations.
    #[serde(default)]
    pub ops: Vec<RefinementOp>,
}

/// Full lossless state of one entry as stored in its backing store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefinementEntrySnapshot {
    /// Stable normalized slug identifier.
    pub id: String,
    /// Optional entry title/description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Entry content body.
    pub content: String,
    /// Optional model pin (for `subagentSpec`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// Outcome of applying one [`RefinementOp`], preserving before/after entry snapshots for reversal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedRefinementOp {
    /// Action executed.
    pub action: RefinementAction,
    /// Target store kind.
    pub kind: RefinementKind,
    /// Normalized entry slug.
    pub id: String,
    /// Whether the op succeeded and mutated the store.
    pub applied: bool,
    /// Failure reason when `applied == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Redacted op rationale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Entry state prior to the op (`None` for `add`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<RefinementEntrySnapshot>,
    /// Entry state after the op (`None` for `remove`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<RefinementEntrySnapshot>,
}

/// Byte-exact file snapshot captured around a refinement pass (`None` means file absent).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefinementFileSnapshot {
    /// File UTF-8 text prior to the pass (`None` if absent).
    pub before: Option<String>,
    /// File UTF-8 text after the pass (`None` if deleted).
    pub after: Option<String>,
    /// Optional SHA-256 digest of `before` bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_digest: Option<ContentDigest>,
    /// Optional SHA-256 digest of `after` bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_digest: Option<ContentDigest>,
}

/// One append-only JSON line persisted in `refinements.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefinementLogEntry {
    /// Unique pass identifier (e.g. `refine_<timestamp_ms>_<seq>`).
    pub id: String,
    /// Pass timestamp in Unix milliseconds.
    pub timestamp_unix_ms: u64,
    /// Trigger source.
    pub trigger: RefinementTrigger,
    /// Redacted summary.
    pub summary: String,
    /// Redacted trajectory rationale.
    pub evidence: String,
    /// Optional expected outcome.
    #[serde(
        rename = "expectedOutcome",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub expected_outcome: Option<String>,
    /// Applied and skipped ops with lossless entry before/after snapshots.
    pub ops: Vec<AppliedRefinementOp>,
    /// Byte-exact file snapshots keyed by confined logical coordinates (`<store>:<rel_path>`).
    pub files: BTreeMap<String, RefinementFileSnapshot>,
    /// Target pass ID reversed when `trigger == RefinementTrigger::Rollback`.
    #[serde(
        rename = "rollbackOf",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub rollback_of: Option<String>,
}

/// Reusable subagent delegation specification stored in `subagent-specs.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentSpec {
    /// Normalized spec slug.
    pub name: String,
    /// Short delegation description.
    pub description: String,
    /// Subagent prompt body.
    pub prompt: String,
    /// Optional preferred model selector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}
