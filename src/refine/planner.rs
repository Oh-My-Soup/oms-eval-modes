//! [`RefinementPlanner`], strict JSON extraction, and base-system-prompt immutability checks
//! (`R15`).

use std::{fmt, sync::Arc};

use async_trait::async_trait;

use crate::{
    error::EvalModesError,
    redaction::EvalRedactor,
    refine::{
        formats::validate_prompt_note_fields,
        store::{RefinementStoreReadGuard, RefinementStoreRoots},
        types::{
            MAX_CONTENT_BYTES, MAX_CONVERSATION_TAIL_CHARS, MAX_OPS_PER_PROPOSAL, MAX_TITLE_BYTES,
            REFINEMENT_KINDS, RefinementAction, RefinementEntrySnapshot, RefinementKind,
            RefinementLogEntry, RefinementOp, RefinementProposal,
        },
    },
    text::{compact_single_line, slugify_ascii, tail_chars},
};

/// Identifiers that target the immutable base system prompt and MUST NEVER be mutated (`R15`).
const BASE_SYSTEM_PROMPT_IDS: &[&str] = &[
    "base-system-prompt",
    "base_system_prompt",
    "system-prompt",
    "system_prompt",
    "base-prompt",
    "base_prompt",
    "system-instructions",
    "system_instructions",
    "core-system-prompt",
    "core_system_prompt",
];

const TRUNCATED_JSON_MESSAGE: &str =
    "refiner stopped before completing its JSON object (output budget exhausted)";

/// Input passed to a pluggable [`RefinerModelPort`] to plan an immutable [`RefinementProposal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefinementPlanRequest {
    /// Compact overview of existing entries across all four continual-harness kinds.
    pub state_overview: String,
    /// Compact summary of recent refinement passes.
    pub history_text: String,
    /// Redacted, tail-bounded conversation trajectory.
    pub conversation_text: String,
    /// Optional redacted operator refinement instructions.
    pub instructions: Option<String>,
}

/// Async model seam producing a raw JSON proposal string without mutating harness state.
#[async_trait]
pub trait RefinerModelPort: Send + Sync + fmt::Debug {
    /// Generate a refinement proposal JSON payload from `request`.
    async fn generate_proposal_json(
        &self,
        request: &RefinementPlanRequest,
    ) -> Result<String, EvalModesError>;
}

/// Planner producing immutable, validated [`RefinementProposal`] values from trajectory history
/// (`R15`).
///
/// Never mutates disk state; all writes flow through [`super::apply_and_snapshot`].
#[derive(Clone)]
pub struct RefinementPlanner {
    redactor: EvalRedactor,
    model_port: Option<Arc<dyn RefinerModelPort>>,
}

impl fmt::Debug for RefinementPlanner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RefinementPlanner")
            .field("has_model_port", &self.model_port.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for RefinementPlanner {
    fn default() -> Self {
        Self::new(EvalRedactor::default())
    }
}

impl RefinementPlanner {
    /// Create a [`RefinementPlanner`] backed by `redactor`.
    pub fn new(redactor: EvalRedactor) -> Self {
        Self {
            redactor,
            model_port: None,
        }
    }

    /// Attach a pluggable [`RefinerModelPort`] for async proposal generation.
    pub fn with_model_port(mut self, port: Arc<dyn RefinerModelPort>) -> Self {
        self.model_port = Some(port);
        self
    }

    /// Borrow the planner's [`EvalRedactor`].
    pub const fn redactor(&self) -> &EvalRedactor {
        &self.redactor
    }

    /// Build a compact, redacted overview of current harness state for model planning.
    pub fn build_state_overview(
        &self,
        roots: &RefinementStoreRoots,
    ) -> Result<String, EvalModesError> {
        let guard = roots.lock_shared()?;
        self.build_state_overview_locked(&guard)
    }

    /// Plan an immutable, validated [`RefinementProposal`] via the configured [`RefinerModelPort`].
    ///
    /// Performs zero disk writes.
    pub async fn plan(
        &self,
        roots: &RefinementStoreRoots,
        conversation_text: &str,
        instructions: Option<&str>,
    ) -> Result<RefinementProposal, EvalModesError> {
        let port = self.model_port.as_ref().ok_or_else(|| {
            EvalModesError::InvalidState(
                "RefinementPlanner has no RefinerModelPort configured".to_owned(),
            )
        })?;
        // Capture history and state overview under one consistent shared snapshot lock, releasing
        // the lock before awaiting the async model call.
        let (history, state_overview) = {
            let guard = roots.lock_shared()?;
            let history = guard.load_log()?;
            let state_overview = self.build_state_overview_locked(&guard)?;
            (history, state_overview)
        };
        let request = RefinementPlanRequest {
            state_overview,
            history_text: format_history_for_prompt(&history, &self.redactor),
            conversation_text: tail_chars(
                &self.redactor.redact_text(conversation_text),
                MAX_CONVERSATION_TAIL_CHARS,
            )
            .to_owned(),
            instructions: instructions.map(|text| self.redactor.redact_text(text)),
        };

        let raw_reply = port.generate_proposal_json(&request).await?;
        parse_refinement_proposal(&raw_reply)
    }

    /// Parse and validate a raw refiner reply into an immutable [`RefinementProposal`].
    pub fn parse_proposal(&self, raw_text: &str) -> Result<RefinementProposal, EvalModesError> {
        parse_refinement_proposal(raw_text)
    }

    fn build_state_overview_locked(
        &self,
        guard: &RefinementStoreReadGuard<'_>,
    ) -> Result<String, EvalModesError> {
        let mut lines = Vec::new();
        for kind in REFINEMENT_KINDS {
            let entries = guard.list_entries(kind)?;
            lines.push(format!("{}: {}", kind.as_str(), entries.len()));
            for entry in entries.iter().take(40) {
                let title_part = entry.title.as_deref().map_or_default(|val| {
                    format!(
                        " {}",
                        compact_single_line(&self.redactor.redact_text(val), 120)
                    )
                });
                let preview = compact_single_line(&self.redactor.redact_text(&entry.content), 240);
                lines.push(format!("- [{}]{title_part}: {preview}", entry.id));
            }
            if entries.len() > 40 {
                lines.push(format!(
                    "- +{} more {} entries",
                    entries.len().saturating_sub(40),
                    kind.as_str()
                ));
            }
        }
        Ok(lines.join("\n"))
    }
}

/// Returns `true` if `candidate` targets the immutable base system prompt (`R15`).
pub fn is_base_system_prompt_id(candidate: &str) -> bool {
    let trimmed = candidate.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return false;
    }
    let slug = slugify_ascii(&trimmed, "", 80);
    BASE_SYSTEM_PROMPT_IDS
        .iter()
        .any(|&reserved| trimmed == reserved || slug == reserved)
}

/// Extract the JSON object from a bare, Markdown-fenced, or prose-wrapped refiner reply.
pub fn extract_json_object(text: &str) -> Result<serde_json::Value, EvalModesError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(EvalModesError::Serialization(
            "refiner returned an empty reply".to_owned(),
        ));
    }
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        return parse_json_candidate(trimmed);
    }

    if let Some(fenced) = extract_fenced_block(trimmed) {
        return parse_json_candidate(fenced.trim());
    }

    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end > start {
            if let Some(slice) = trimmed.get(start..=end) {
                if let Ok(value) = serde_json::from_str::<serde_json::Value>(slice) {
                    return Ok(value);
                }
            }
            if let Some(from_start) = trimmed.get(start..) {
                return parse_json_candidate(from_start);
            }
        }
    }

    if is_incomplete_json(trimmed) {
        return Err(EvalModesError::Serialization(
            TRUNCATED_JSON_MESSAGE.to_owned(),
        ));
    }
    Err(EvalModesError::Serialization(
        "refiner did not return a JSON object".to_owned(),
    ))
}

/// Parse and strictly validate a raw refiner reply into an immutable [`RefinementProposal`].
///
/// Rejects oversized op lists, oversized fields, and any op targeting the immutable base system
/// prompt (`R15`).
pub fn parse_refinement_proposal(text: &str) -> Result<RefinementProposal, EvalModesError> {
    let value = extract_json_object(text)?;
    let proposal: RefinementProposal = serde_json::from_value(value).map_err(|err| {
        EvalModesError::Serialization(format!("refiner JSON failed schema validation: {err}"))
    })?;
    validate_proposal_structure(&proposal)?;
    Ok(proposal)
}

/// Validate structural bounds and base-system-prompt immutability across a [`RefinementProposal`].
pub(crate) fn validate_proposal_structure(
    proposal: &RefinementProposal,
) -> Result<(), EvalModesError> {
    if proposal.ops.len() > MAX_OPS_PER_PROPOSAL {
        return Err(EvalModesError::CapacityExceeded(format!(
            "refinement proposal has {} ops, exceeding max {MAX_OPS_PER_PROPOSAL}",
            proposal.ops.len()
        )));
    }
    for op in &proposal.ops {
        check_op_immutability_and_bounds(op)?;
    }
    Ok(())
}

/// Check that a single op respects field bounds and NEVER targets the immutable base system
/// prompt (`R15`).
pub(crate) fn check_op_immutability_and_bounds(op: &RefinementOp) -> Result<(), EvalModesError> {
    if let Some(raw_id) = &op.id {
        if is_base_system_prompt_id(raw_id) {
            return Err(EvalModesError::BasePromptImmutable(format!(
                "refinement op `{}` targeting `{raw_id}` is forbidden",
                op.action.as_str()
            )));
        }
    }
    if op.kind == RefinementKind::PromptNote {
        if let Some(title) = &op.title {
            if is_base_system_prompt_id(title) {
                return Err(EvalModesError::BasePromptImmutable(format!(
                    "promptNote title `{title}` targets the immutable base system prompt"
                )));
            }
        }
        validate_prompt_note_fields(op.title.as_deref(), op.content.as_deref())?;
    }
    if let Some(title) = &op.title {
        if title.len() > MAX_TITLE_BYTES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "op title ({} bytes) exceeds max {MAX_TITLE_BYTES} bytes",
                title.len()
            )));
        }
    }
    if let Some(content) = &op.content {
        if content.len() > MAX_CONTENT_BYTES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "op content ({} bytes) exceeds max {MAX_CONTENT_BYTES} bytes",
                content.len()
            )));
        }
    }
    Ok(())
}

/// Validate one [`RefinementOp`] against base-system-prompt immutability and per-kind CRUD
/// preconditions.
pub fn validate_refinement_op(
    op: &RefinementOp,
    normalized_id: &str,
    before: Option<&RefinementEntrySnapshot>,
) -> Result<(), EvalModesError> {
    check_op_immutability_and_bounds(op)?;
    if is_base_system_prompt_id(normalized_id) {
        return Err(EvalModesError::BasePromptImmutable(format!(
            "normalized entry id `{normalized_id}` targets the immutable base system prompt"
        )));
    }
    if op.action != RefinementAction::Add && op.id.as_deref().is_none_or(|id| id.trim().is_empty())
    {
        return Err(EvalModesError::InvalidArgument(format!(
            "`{}` requires an explicit `id`",
            op.action.as_str()
        )));
    }
    if op.action == RefinementAction::Add && before.is_some() {
        return Err(EvalModesError::InvalidState(format!(
            "entry `{normalized_id}` already exists"
        )));
    }
    if op.action != RefinementAction::Add && before.is_none() {
        return Err(EvalModesError::InvalidState(format!(
            "entry `{normalized_id}` not found"
        )));
    }
    if op.action != RefinementAction::Remove
        && op
            .content
            .as_deref()
            .is_none_or(|val| val.trim().is_empty())
        && before.is_none_or(|prev| prev.content.trim().is_empty())
    {
        return Err(EvalModesError::InvalidArgument(format!(
            "`{}` requires non-empty content",
            op.action.as_str()
        )));
    }
    if op.action == RefinementAction::Add
        && matches!(
            op.kind,
            RefinementKind::PromptNote
                | RefinementKind::SkillDescription
                | RefinementKind::SubagentSpec
        )
        && op.title.as_deref().is_none_or(|val| val.trim().is_empty())
    {
        return Err(EvalModesError::InvalidArgument(format!(
            "add `{}` requires a non-empty `title`",
            op.kind.as_str()
        )));
    }
    Ok(())
}

fn format_history_for_prompt(history: &[RefinementLogEntry], redactor: &EvalRedactor) -> String {
    if history.is_empty() {
        return "No prior refinement history.".to_owned();
    }
    let start = history.len().saturating_sub(20);
    let recent = history.get(start..).unwrap_or_default();
    let chunks: Vec<String> = recent
        .iter()
        .map(|entry| {
            let ops: Vec<String> = entry
                .ops
                .iter()
                .map(|op| {
                    let status = if op.applied { "applied" } else { "failed" };
                    format!(
                        "{status} {} {}:{}",
                        op.action.as_str(),
                        op.kind.as_str(),
                        op.id
                    )
                })
                .collect();
            let ops_line = if ops.is_empty() {
                "no ops".to_owned()
            } else {
                ops.join(", ")
            };
            let rollback = entry
                .rollback_of
                .as_deref()
                .map_or_else(String::new, |id| format!(" rollbackOf={id}"));
            format!(
                "[{}]{rollback} {}\n{ops_line}",
                entry.id,
                redactor.redact_text(&entry.summary)
            )
        })
        .collect();
    chunks.join("\n\n")
}

fn extract_fenced_block(text: &str) -> Option<&str> {
    let fence_start = text.find("```")?;
    let after_fence = text.get(fence_start.saturating_add(3)..)?;
    let line_end = after_fence.find('\n')?;
    let lang = after_fence.get(..line_end)?.trim();
    if !lang.is_empty() && !lang.eq_ignore_ascii_case("json") {
        return None;
    }
    let body_start = line_end.saturating_add(1);
    let body = after_fence.get(body_start..)?;
    let close_idx = body.find("```")?;
    body.get(..close_idx)
}

fn parse_json_candidate(candidate: &str) -> Result<serde_json::Value, EvalModesError> {
    serde_json::from_str(candidate).map_err(|err| {
        if is_incomplete_json(candidate) {
            EvalModesError::Serialization(TRUNCATED_JSON_MESSAGE.to_owned())
        } else {
            EvalModesError::Serialization(format!("refiner did not return valid JSON: {err}"))
        }
    })
}

fn is_incomplete_json(candidate: &str) -> bool {
    let mut depth = 0i64;
    let mut in_string = false;
    let mut escaped = false;
    for ch in candidate.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_string {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' | '[' => depth = depth.saturating_add(1),
            '}' | ']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    in_string || depth > 0
}
