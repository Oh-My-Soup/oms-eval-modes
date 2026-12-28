//! Append-only audit log manager ([`RefinementLog`]) for `refinements.jsonl` backed by
//! [`oms_platform_fs_safe::ConfinedRoot`] (`CS-49`, `CS-37`).

use std::collections::BTreeSet;

use oms_platform_fs_safe::ConfinedRoot;
use serde::Deserialize;

use crate::{
    error::EvalModesError,
    refine::{
        store::{RefinementStoreRoots, read_utf8_optional},
        types::{MAX_LOG_BYTES, MAX_LOG_ENTRIES, RefinementLogEntry},
    },
    text::compact_single_line,
};

/// Filename of the append-only refinement audit log inside `state_dir`.
pub const REFINEMENT_LOG_FILENAME: &str = "refinements.jsonl";

#[derive(Deserialize)]
struct LogEntryIdOnly {
    id: String,
}

/// Append-only audit log manager for `refinements.jsonl` backed by [`RefinementStoreRoots`].
///
/// All reads and appends synchronize through the store's per-store in-process and cross-process
/// advisory lock so concurrent refinement passes and rollbacks never lose lines or observe torn
/// multi-file transactions.
#[derive(Debug, Clone, Copy)]
pub struct RefinementLog<'root> {
    pub(super) roots: &'root RefinementStoreRoots,
}

impl RefinementLog<'_> {
    /// Load every valid [`RefinementLogEntry`] from `refinements.jsonl` in chronological order.
    ///
    /// Returns an empty list if `refinements.jsonl` does not exist yet. Rejects oversized logs
    /// exceeding [`MAX_LOG_BYTES`] (`CS-37`).
    pub fn load(&self) -> Result<Vec<RefinementLogEntry>, EvalModesError> {
        let guard = self.roots.lock_shared()?;
        guard.load_log()
    }

    /// Atomically append `entry` to `refinements.jsonl` under the store's exclusive transaction
    /// lock using `ConfinedRoot::write_file_atomic` (`sync_all` + atomic rename, `CS-49`).
    pub fn append(&self, entry: &RefinementLogEntry) -> Result<(), EvalModesError> {
        let txn = self.roots.lock_exclusive()?;
        txn.append_log(entry)
    }

    /// Look up a single refinement pass by its `id`.
    pub fn find(&self, target_id: &str) -> Result<Option<RefinementLogEntry>, EvalModesError> {
        Ok(self.load()?.into_iter().find(|entry| entry.id == target_id))
    }

    /// Returns `true` if a later rollback entry already reversed `target_id`.
    pub fn is_rolled_back(&self, target_id: &str) -> Result<bool, EvalModesError> {
        Ok(self
            .load()?
            .iter()
            .any(|entry| entry.rollback_of.as_deref() == Some(target_id)))
    }

    /// Render a compact human-readable listing of recent refinement passes (newest first).
    pub fn format_history(entries: &[RefinementLogEntry], limit: usize) -> String {
        if entries.is_empty() {
            return "No refinements recorded for this project.".to_owned();
        }
        let mut lines = Vec::new();
        for entry in entries.iter().rev().take(limit) {
            let applied: Vec<String> = entry
                .ops
                .iter()
                .filter(|op| op.applied)
                .map(|op| format!("{} {}:{}", op.action.as_str(), op.kind.as_str(), op.id))
                .collect();
            let failed = entry.ops.len().saturating_sub(applied.len());
            let ops_summary = if applied.is_empty() {
                "no applied ops".to_owned()
            } else {
                applied.join(", ")
            };
            let fail_suffix = if failed > 0 {
                format!(" ({failed} failed)")
            } else {
                String::new()
            };
            let rollback_tag = entry
                .rollback_of
                .as_deref()
                .map_or_else(String::new, |orig| format!(" [rollback of {orig}]"));
            lines.push(format!(
                "{} -- {} ({}){rollback_tag}",
                entry.id,
                entry.timestamp_unix_ms,
                entry.trigger.as_str()
            ));
            lines.push(format!("  {}", compact_single_line(&entry.summary, 160)));
            lines.push(format!("  ops: {ops_summary}{fail_suffix}"));
        }
        if entries.len() > limit {
            lines.push(format!(
                "... {} older entries (see {REFINEMENT_LOG_FILENAME})",
                entries.len().saturating_sub(limit)
            ));
        }
        lines.join("\n")
    }

    /// Check whether `cooldown_ms` has elapsed since the most recent automatic refinement pass.
    pub fn auto_cooldown_elapsed(
        entries: &[RefinementLogEntry],
        cooldown_ms: u64,
        now_unix_ms: u64,
    ) -> bool {
        for entry in entries.iter().rev() {
            if !entry.trigger.is_auto() {
                continue;
            }
            return now_unix_ms.saturating_sub(entry.timestamp_unix_ms) >= cooldown_ms;
        }
        true
    }
}

pub(super) fn load_log_unlocked(
    state_root: &ConfinedRoot,
) -> Result<Vec<RefinementLogEntry>, EvalModesError> {
    let Some(text) = read_utf8_optional(state_root, REFINEMENT_LOG_FILENAME, MAX_LOG_BYTES)? else {
        return Ok(Vec::new());
    };
    let mut entries = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if entries.len() >= MAX_LOG_ENTRIES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "`{REFINEMENT_LOG_FILENAME}` exceeds max {MAX_LOG_ENTRIES} entries"
            )));
        }
        let entry: RefinementLogEntry = serde_json::from_str(trimmed).map_err(|err| {
            EvalModesError::Serialization(format!(
                "`{REFINEMENT_LOG_FILENAME}` line {} is malformed: {err}",
                idx.saturating_add(1)
            ))
        })?;
        entries.push(entry);
    }
    Ok(entries)
}

pub(super) fn existing_log_ids_unlocked(
    state_root: &ConfinedRoot,
) -> Result<BTreeSet<String>, EvalModesError> {
    let Some(text) = read_utf8_optional(state_root, REFINEMENT_LOG_FILENAME, MAX_LOG_BYTES)? else {
        return Ok(BTreeSet::new());
    };
    let mut ids = BTreeSet::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if ids.len() >= MAX_LOG_ENTRIES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "`{REFINEMENT_LOG_FILENAME}` exceeds max {MAX_LOG_ENTRIES} entries"
            )));
        }
        let parsed: LogEntryIdOnly = serde_json::from_str(trimmed).map_err(|err| {
            EvalModesError::Serialization(format!(
                "`{REFINEMENT_LOG_FILENAME}` line {} is malformed: {err}",
                idx.saturating_add(1)
            ))
        })?;
        ids.insert(parsed.id);
    }
    Ok(ids)
}

pub(super) fn append_log_unlocked(
    state_root: &ConfinedRoot,
    entry: &RefinementLogEntry,
) -> Result<(), EvalModesError> {
    let existing =
        read_utf8_optional(state_root, REFINEMENT_LOG_FILENAME, MAX_LOG_BYTES)?.unwrap_or_default();
    let existing_lines = existing
        .lines()
        .filter(|line| !line.trim().is_empty())
        .count();
    if existing_lines >= MAX_LOG_ENTRIES {
        return Err(EvalModesError::CapacityExceeded(format!(
            "`{REFINEMENT_LOG_FILENAME}` reached max {MAX_LOG_ENTRIES} entries"
        )));
    }
    let encoded = serde_json::to_string(entry)
        .map_err(|err| EvalModesError::Serialization(err.to_string()))?;

    let mut next = String::with_capacity(
        existing
            .len()
            .saturating_add(encoded.len())
            .saturating_add(2),
    );
    next.push_str(&existing);
    if !next.is_empty() && !next.ends_with('\n') {
        next.push('\n');
    }
    next.push_str(&encoded);
    next.push('\n');

    if next.len() > MAX_LOG_BYTES {
        return Err(EvalModesError::CapacityExceeded(format!(
            "`{REFINEMENT_LOG_FILENAME}` ({} bytes) would exceed max {MAX_LOG_BYTES} bytes",
            next.len()
        )));
    }

    state_root.write_file_atomic(REFINEMENT_LOG_FILENAME, next.as_bytes(), true, true)?;
    Ok(())
}
