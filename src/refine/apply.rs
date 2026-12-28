//! Atomic refinement application ([`apply_and_snapshot`]) and lossless rollback
//! ([`rollback_refinement`]) persisted through `refinements.jsonl` (`R15`, `CS-49`, `CS-55`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::atomic::{AtomicU64, Ordering},
};

use oms_contracts::ContentDigest;
use oms_sdk::Clock;

use crate::{
    error::EvalModesError,
    redaction::EvalRedactor,
    refine::{
        planner::{validate_proposal_structure, validate_refinement_op},
        store::{RefinementStoreRoots, RefinementStoreTxn},
        types::{
            AppliedRefinementOp, RefinementAction, RefinementEntrySnapshot, RefinementFileSnapshot,
            RefinementLogEntry, RefinementOp, RefinementProposal, RefinementTrigger,
        },
    },
};

/// Monotonic per-process suffix preventing duplicate pass IDs when multiple refinements occur
/// within the same clock tick (`CS-21`).
static PASS_ID_SEQ: AtomicU64 = AtomicU64::new(1);

/// Revalidate an immutable [`RefinementProposal`], scrub secrets through `oms-redaction-kernel`,
/// capture pristine pre-pass file snapshots, apply every valid op beneath confined roots, and
/// append the audit record atomically to `refinements.jsonl`.
///
/// The entire read-apply-snapshot-log sequence executes under the store's exclusive per-store and
/// cross-process advisory lock so concurrent passes produce a strictly serial snapshot history.
///
/// Fails closed with [`EvalModesError::BasePromptImmutable`] (performing zero disk writes) if ANY
/// op in `proposal` attempts to modify or delete the base system prompt.
pub fn apply_and_snapshot(
    roots: &RefinementStoreRoots,
    proposal: &RefinementProposal,
    trigger: RefinementTrigger,
    clock: &dyn Clock,
    redactor: &EvalRedactor,
) -> Result<RefinementLogEntry, EvalModesError> {
    // Revalidate proposal structure and base-system-prompt immutability BEFORE acquiring any lock
    // or touching disk.
    validate_proposal_structure(proposal)?;
    let txn = roots.lock_exclusive()?;
    apply_and_snapshot_locked(&txn, proposal, trigger, None, clock, redactor)
}

/// Atomically reverse the refinement pass recorded under `target_id` in `refinements.jsonl`.
///
/// Executes the entire history lookup, double-rollback check, file restoration or entry-wise
/// inverse application, and audit-log append under a single exclusive store transaction lock.
///
/// - **Byte-exact fast path**: when every logical file touched by `target_id` still matches its
///   recorded `after` content and SHA-256 digest, restores exact `before` bytes atomically (or
///   deletes newly created files).
/// - **Entry-wise fallback**: when later unrelated edits modified a touched file, reconstructs
///   inverse CRUD ops in reverse order from recorded entry snapshots so unrelated edits survive.
///
/// Rejects unknown or already-rolled-back pass IDs fail-closed (`EvalModesError::RollbackError`).
pub fn rollback_refinement(
    roots: &RefinementStoreRoots,
    target_id: &str,
    clock: &dyn Clock,
    redactor: &EvalRedactor,
) -> Result<RefinementLogEntry, EvalModesError> {
    let txn = roots.lock_exclusive()?;
    let history = txn.load_log()?;
    let target = history
        .iter()
        .find(|entry| entry.id == target_id)
        .ok_or_else(|| {
            EvalModesError::RollbackError(format!("refinement `{target_id}` not found"))
        })?
        .clone();

    if history
        .iter()
        .any(|entry| entry.rollback_of.as_deref() == Some(target_id))
    {
        return Err(EvalModesError::RollbackError(format!(
            "refinement `{target_id}` was already rolled back"
        )));
    }

    let mut byte_exact = !target.files.is_empty();
    for (file_key, snapshot) in &target.files {
        let current = txn.read_logical_file(file_key)?;
        let digest_matches = match (&current, &snapshot.after_digest) {
            (Some(text), Some(expected)) => ContentDigest::sha256_of(text.as_bytes()) == *expected,
            (None | Some(_), None) => true,
            (None, Some(_)) => false,
        };
        if current != snapshot.after || !digest_matches {
            byte_exact = false;
            break;
        }
    }

    if byte_exact {
        let mut rollback_files = BTreeMap::new();
        let mut written: Vec<(&str, Option<&str>)> = Vec::new();
        for (file_key, snapshot) in &target.files {
            if let Err(err) = txn.write_logical_file(file_key, snapshot.before.as_deref()) {
                // Undo any files already restored in this pass before propagating the error.
                restore_written_files(&txn, &written);
                return Err(err);
            }
            written.push((file_key.as_str(), snapshot.after.as_deref()));
            rollback_files.insert(
                file_key.clone(),
                RefinementFileSnapshot {
                    before: snapshot.after.clone(),
                    after: snapshot.before.clone(),
                    before_digest: snapshot.after_digest.clone(),
                    after_digest: snapshot.before_digest.clone(),
                },
            );
        }

        let reversed_ops: Vec<AppliedRefinementOp> = target
            .ops
            .iter()
            .rev()
            .filter(|op| op.applied)
            .map(reverse_applied_op)
            .collect();

        let existing_ids: BTreeSet<String> = history.into_iter().map(|item| item.id).collect();
        let now = clock.now_unix_ms();
        let entry = RefinementLogEntry {
            id: next_unique_pass_id(&existing_ids, now),
            timestamp_unix_ms: now,
            trigger: RefinementTrigger::Rollback,
            summary: format!("Rollback refinement {target_id} (byte-exact file restore)"),
            evidence: format!(
                "Restored recorded pre-pass bytes for {} file(s).",
                target.files.len()
            ),
            expected_outcome: Some("Prior byte-identical harness state restored.".to_owned()),
            ops: reversed_ops,
            files: rollback_files,
            rollback_of: Some(target_id.to_owned()),
        };
        if let Err(err) = txn.append_log(&entry) {
            restore_written_files(&txn, &written);
            return Err(err);
        }
        return Ok(entry);
    }

    // Entry-wise fallback: build inverse CRUD ops from recorded before/after entry snapshots so
    // later unrelated edits in the same backing files are preserved.
    let mut inverse_ops = Vec::new();
    for op in target.ops.iter().rev() {
        if !op.applied {
            continue;
        }
        if let Some(before) = &op.before {
            inverse_ops.push(RefinementOp {
                action: if op.action == RefinementAction::Remove {
                    RefinementAction::Add
                } else {
                    RefinementAction::Update
                },
                kind: op.kind,
                id: Some(op.id.clone()),
                title: before.title.clone(),
                content: Some(before.content.clone()),
                model: before.model.clone(),
                reason: Some(format!("Rollback {target_id}")),
            });
        } else if op.after.is_some() {
            inverse_ops.push(RefinementOp {
                action: RefinementAction::Remove,
                kind: op.kind,
                id: Some(op.id.clone()),
                title: None,
                content: None,
                model: None,
                reason: Some(format!("Rollback {target_id}")),
            });
        }
    }

    let rollback_proposal = RefinementProposal {
        summary: format!("Rollback refinement {target_id}"),
        rationale: format!("Reverse-applies recorded entry states from refinement {target_id}."),
        expected_outcome: Some("Faulty refinement entries are reverted cleanly.".to_owned()),
        ops: inverse_ops,
    };

    apply_and_snapshot_locked(
        &txn,
        &rollback_proposal,
        RefinementTrigger::Rollback,
        Some(target_id.to_owned()),
        clock,
        redactor,
    )
}

fn apply_and_snapshot_locked(
    txn: &RefinementStoreTxn<'_>,
    proposal: &RefinementProposal,
    trigger: RefinementTrigger,
    rollback_of: Option<String>,
    clock: &dyn Clock,
    redactor: &EvalRedactor,
) -> Result<RefinementLogEntry, EvalModesError> {
    // Revalidate proposal structure and base-system-prompt immutability BEFORE any disk I/O.
    validate_proposal_structure(proposal)?;

    let mut applied_ops = Vec::with_capacity(proposal.ops.len());
    let mut before_files: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut touched_keys: BTreeSet<String> = BTreeSet::new();

    for op in &proposal.ops {
        let raw_id_source = match (&op.id, op.action) {
            (Some(explicit), _) => explicit.as_str(),
            (None, RefinementAction::Add) => op.title.as_deref().unwrap_or(op.kind.as_str()),
            (None, RefinementAction::Update | RefinementAction::Remove) => "",
        };

        let normalized_id = match RefinementStoreRoots::normalize_entry_id(op.kind, raw_id_source) {
            Ok(id) => id,
            Err(err) => {
                applied_ops.push(AppliedRefinementOp {
                    action: op.action,
                    kind: op.kind,
                    id: op.id.clone().unwrap_or_default(),
                    applied: false,
                    error: Some(err.to_string()),
                    reason: op.reason.as_deref().map(|val| redactor.redact_text(val)),
                    before: None,
                    after: None,
                });
                continue;
            }
        };

        let before = txn.read_entry(op.kind, &normalized_id)?;
        if let Err(err) = validate_refinement_op(op, &normalized_id, before.as_ref()) {
            // Base system prompt immutability is a hard security violation: abort whole pass.
            if matches!(err, EvalModesError::BasePromptImmutable(_)) {
                restore_captured_files(txn, &before_files);
                return Err(err);
            }
            applied_ops.push(AppliedRefinementOp {
                action: op.action,
                kind: op.kind,
                id: normalized_id,
                applied: false,
                error: Some(err.to_string()),
                reason: op.reason.as_deref().map(|val| redactor.redact_text(val)),
                before,
                after: None,
            });
            continue;
        }

        let file_key = RefinementStoreRoots::logical_file_key(op.kind, &normalized_id)?;
        if !before_files.contains_key(&file_key) {
            before_files.insert(file_key.clone(), txn.read_logical_file(&file_key)?);
        }
        touched_keys.insert(file_key);

        let clean_reason = op.reason.as_deref().map(|val| redactor.redact_text(val));
        match op.action {
            RefinementAction::Remove => match txn.remove_entry(op.kind, &normalized_id) {
                Ok(()) => {
                    applied_ops.push(AppliedRefinementOp {
                        action: op.action,
                        kind: op.kind,
                        id: normalized_id,
                        applied: true,
                        error: None,
                        reason: clean_reason,
                        before,
                        after: None,
                    });
                }
                Err(err) => {
                    restore_captured_files(txn, &before_files);
                    return Err(err);
                }
            },
            RefinementAction::Add | RefinementAction::Update => {
                let after = RefinementEntrySnapshot {
                    id: normalized_id.clone(),
                    title: op
                        .title
                        .as_deref()
                        .map(|val| redactor.redact_and_sanitize_text(val))
                        .or_else(|| before.as_ref().and_then(|prev| prev.title.clone())),
                    content: op
                        .content
                        .as_deref()
                        .map(|val| redactor.redact_text(val))
                        .or_else(|| before.as_ref().map(|prev| prev.content.clone()))
                        .unwrap_or_default(),
                    model: op
                        .model
                        .as_deref()
                        .map(|val| redactor.redact_and_sanitize_text(val))
                        .or_else(|| before.as_ref().and_then(|prev| prev.model.clone())),
                };
                if let Err(err) = txn.write_entry(op.kind, &after) {
                    restore_captured_files(txn, &before_files);
                    return Err(err);
                }
                applied_ops.push(AppliedRefinementOp {
                    action: op.action,
                    kind: op.kind,
                    id: normalized_id,
                    applied: true,
                    error: None,
                    reason: clean_reason,
                    before,
                    after: Some(after),
                });
            }
        }
    }

    let mut files = BTreeMap::new();
    for key in touched_keys {
        let before_text = before_files.get(&key).cloned().flatten();
        let after_text = txn.read_logical_file(&key)?;
        let before_digest = before_text
            .as_deref()
            .map(|text| ContentDigest::sha256_of(text.as_bytes()));
        let after_digest = after_text
            .as_deref()
            .map(|text| ContentDigest::sha256_of(text.as_bytes()));
        files.insert(
            key,
            RefinementFileSnapshot {
                before: before_text,
                after: after_text,
                before_digest,
                after_digest,
            },
        );
    }

    let existing_ids = match txn.existing_log_ids() {
        Ok(ids) => ids,
        Err(err) => {
            restore_captured_files(txn, &before_files);
            return Err(err);
        }
    };
    let now = clock.now_unix_ms();
    let entry = RefinementLogEntry {
        id: next_unique_pass_id(&existing_ids, now),
        timestamp_unix_ms: now,
        trigger,
        summary: redactor.redact_and_sanitize_text(&proposal.summary),
        evidence: redactor.redact_text(&proposal.rationale),
        expected_outcome: proposal
            .expected_outcome
            .as_deref()
            .map(|val| redactor.redact_text(val)),
        ops: applied_ops,
        files,
        rollback_of,
    };

    if let Err(err) = txn.append_log(&entry) {
        restore_captured_files(txn, &before_files);
        return Err(err);
    }

    Ok(entry)
}

fn restore_captured_files(
    txn: &RefinementStoreTxn<'_>,
    before_files: &BTreeMap<String, Option<String>>,
) {
    for (key, prior) in before_files {
        if let Err(_err) = txn.write_logical_file(key, prior.as_deref()) {}
    }
}

fn restore_written_files(txn: &RefinementStoreTxn<'_>, written: &[(&str, Option<&str>)]) {
    for &(prev_key, orig_after) in written.iter().rev() {
        if let Err(_undo_err) = txn.write_logical_file(prev_key, orig_after) {}
    }
}

fn reverse_applied_op(op: &AppliedRefinementOp) -> AppliedRefinementOp {
    if op.action == RefinementAction::Remove {
        return AppliedRefinementOp {
            action: RefinementAction::Add,
            kind: op.kind,
            id: op.id.clone(),
            applied: true,
            error: None,
            reason: None,
            before: None,
            after: op.before.clone(),
        };
    }
    if op.before.is_some() {
        return AppliedRefinementOp {
            action: RefinementAction::Update,
            kind: op.kind,
            id: op.id.clone(),
            applied: true,
            error: None,
            reason: None,
            before: op.after.clone(),
            after: op.before.clone(),
        };
    }
    AppliedRefinementOp {
        action: RefinementAction::Remove,
        kind: op.kind,
        id: op.id.clone(),
        applied: true,
        error: None,
        reason: None,
        before: op.after.clone(),
        after: None,
    }
}

fn next_unique_pass_id(existing_ids: &BTreeSet<String>, timestamp_unix_ms: u64) -> String {
    loop {
        let candidate = next_pass_id(timestamp_unix_ms);
        if !existing_ids.contains(&candidate) {
            return candidate;
        }
    }
}

fn next_pass_id(timestamp_unix_ms: u64) -> String {
    let seq = PASS_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("refine_{timestamp_unix_ms}_{seq:04}")
}
