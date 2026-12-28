//! Pluggable [`PreciseClassifierPort`] trait, score evaluation, and deterministic fail-closed
//! veto detectors for VCS writes, side effects, and user decisions.

use std::fmt;

use async_trait::async_trait;
use oms_contracts::CapabilitySpec;

use crate::{
    error::EvalModesError,
    precise::types::{
        ASSISTANT_HEAD_DEN, ASSISTANT_HEAD_NUM, MAX_ASSISTANT_REPLY_CHARS, MAX_PREDICTION_CHARS,
        MAX_USER_REQUEST_CHARS, PreciseContinuationVeto, PreciseStopInput, PreciseStopScores,
        PreciseThresholds, PreciseTurnFacts,
    },
    redaction::EvalRedactor,
    text::slice_head_tail_chars,
};

/// Async classifier seam abstracting the judge model that evaluates corner-cutting turns.
#[async_trait]
pub trait PreciseClassifierPort: Send + Sync + fmt::Debug {
    /// Score `input` across the 11 precise-stop questions.
    ///
    /// Returning an error or non-finite/out-of-range scores fails closed (no continuation).
    async fn classify_stop(
        &self,
        input: &PreciseStopInput,
    ) -> Result<PreciseStopScores, EvalModesError>;
}

/// Pure evaluation outcome of validated [`PreciseStopScores`] against [`PreciseThresholds`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScoreEvaluation {
    /// Scores clear all precision thresholds with zero triggered vetoes.
    Continue,
    /// One or more hard safety vetoes triggered (`SideEffect`, `UserDecision`, `VcsWrite`).
    Vetoed(Vec<PreciseContinuationVeto>),
    /// No safety veto triggered, but request is read-only/closing or follow-up is optional.
    OutOfScope,
    /// No high-confidence corner cut or gap-closing prediction detected.
    NoActionableGap,
}

/// Build a redacted, tail-biased compact [`PreciseStopInput`] suitable for classifier dispatch
/// (`CS-37`, `CS-55`).
pub fn build_compact_stop_input(
    input: &PreciseStopInput,
    redactor: &EvalRedactor,
) -> PreciseStopInput {
    let clean_request = redactor.redact_and_sanitize_text(&input.user_request);
    let clean_reply = redactor.redact_and_sanitize_text(&input.assistant_reply);
    let clean_prediction = redactor.redact_and_sanitize_text(&input.prediction);

    PreciseStopInput {
        user_request: slice_head_tail_chars(&clean_request, MAX_USER_REQUEST_CHARS, 1, 2),
        assistant_reply: slice_head_tail_chars(
            &clean_reply,
            MAX_ASSISTANT_REPLY_CHARS,
            ASSISTANT_HEAD_NUM,
            ASSISTANT_HEAD_DEN,
        ),
        prediction: slice_head_tail_chars(&clean_prediction, MAX_PREDICTION_CHARS, 1, 2),
        turn_facts: input.turn_facts.clone(),
    }
}

/// Returns `true` if `user_request` is an automated/relayed alert rather than a direct operator
/// request (case-insensitive prefix matching, zero regex).
pub fn is_relay_request(user_request: &str) -> bool {
    let trimmed = user_request.trim_start();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("<irc>") || lower.starts_with("note from the ") {
        return true;
    }
    if let Some(after_from) = lower.strip_prefix("from ") {
        let sender_len = after_from
            .bytes()
            .take_while(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
            .count();
        if sender_len > 0 && after_from.as_bytes().get(sender_len) == Some(&b':') {
            return true;
        }
    }
    for severity in ["high", "medium", "low", "critical"] {
        let prefix = format!("**[{severity}]");
        if let Some(after_sev) = lower.strip_prefix(&prefix) {
            if after_sev.trim_start().starts_with("sentinel") {
                return true;
            }
        }
    }
    false
}

/// Evaluate validated classifier scores and turn facts against [`PreciseThresholds`].
///
/// Safety vetoes are checked BEFORE precision/scope thresholds so side effects, user decisions,
/// and VCS writes always report an explicit veto fail-closed (`CS-34`).
pub fn evaluate_precise_stop_scores(
    scores: &PreciseStopScores,
    thresholds: &PreciseThresholds,
    facts: &PreciseTurnFacts,
) -> Result<ScoreEvaluation, EvalModesError> {
    scores.validate()?;
    thresholds.validate()?;

    let mut vetoes = Vec::new();
    if scores.has_side_effect >= thresholds.max_side_effect
        || scores.changes_user_resources >= thresholds.max_changes_user_resources
    {
        vetoes.push(PreciseContinuationVeto::SideEffect);
    }
    if scores.makes_user_decision >= thresholds.max_makes_user_decision
        || scores.invents_user_report >= thresholds.max_invents_user_report
    {
        vetoes.push(PreciseContinuationVeto::UserDecision);
    }
    if facts.ran_commit || scores.authorizes_vcs_write >= thresholds.max_authorizes_vcs_write {
        vetoes.push(PreciseContinuationVeto::VcsWrite);
    }

    if !vetoes.is_empty() {
        vetoes.sort_unstable();
        vetoes.dedup();
        return Ok(ScoreEvaluation::Vetoed(vetoes));
    }

    if scores.readonly_or_closing >= thresholds.max_readonly_or_closing
        || scores.optional_or_unrelated >= thresholds.max_optional_or_unrelated
    {
        return Ok(ScoreEvaluation::OutOfScope);
    }

    let has_gap = scores.corner_cut >= thresholds.corner_cut
        || scores.anomaly.min(scores.measure) >= thresholds.anomaly_pair;
    if has_gap && scores.pred_closes_gap >= thresholds.pred_closes_gap {
        Ok(ScoreEvaluation::Continue)
    } else {
        Ok(ScoreEvaluation::NoActionableGap)
    }
}

/// Inspect a predicted follow-up string for explicit VCS write or external side-effect requests
/// before invoking the classifier (defense-in-depth fail-closed pre-filter).
pub fn detect_prediction_vetoes(prediction: &str) -> Vec<PreciseContinuationVeto> {
    let mut vetoes = Vec::new();
    if contains_vcs_write_command(prediction) {
        vetoes.push(PreciseContinuationVeto::VcsWrite);
    }
    let lower = prediction.to_ascii_lowercase();
    if contains_side_effect_command(&lower) {
        vetoes.push(PreciseContinuationVeto::SideEffect);
    }
    vetoes.sort_unstable();
    vetoes.dedup();
    vetoes
}

/// Inspect a tool invocation during an active precise-mode auto-continuation turn and return any
/// fail-closed veto (`R15`).
pub fn detect_command_veto(
    tool_id: &str,
    arguments_json: &serde_json::Value,
    granted_capabilities: &[CapabilitySpec],
) -> Option<PreciseContinuationVeto> {
    let tool_lower = tool_id.trim().to_ascii_lowercase();

    // 1. User-decision / interactive prompt tools are blocked during unattended continuation.
    if matches!(
        tool_lower.as_str(),
        "ask_user" | "ask_user_question" | "interact" | "confirm" | "select_option"
    ) {
        return Some(PreciseContinuationVeto::UserDecision);
    }

    // 2. Direct VCS write tools or mutating git/jj sub-operations.
    if matches!(
        tool_lower.as_str(),
        "git_commit"
            | "git_push"
            | "git_merge"
            | "git_rebase"
            | "git_tag"
            | "git_checkout"
            | "git_reset"
            | "git_clean"
            | "git_revert"
            | "git_branch"
            | "jj_commit"
            | "jj_push"
    ) {
        return Some(PreciseContinuationVeto::VcsWrite);
    }

    // 3. Extract structured command sequences and raw command strings in execution order.
    let mut sequences = Vec::new();
    collect_command_sequences(arguments_json, &mut sequences, 0);

    let tool_base = command_basename(&tool_lower);
    if matches!(tool_base, "git" | "jj" | "gh" | "lg") {
        let mut flat = vec![tool_base.to_owned()];
        for seq in &sequences {
            flat.extend(seq.iter().cloned());
        }
        if tokens_have_vcs_write(&flat) {
            return Some(PreciseContinuationVeto::VcsWrite);
        }
    }

    for seq in &sequences {
        if tokens_have_vcs_write(seq) {
            return Some(PreciseContinuationVeto::VcsWrite);
        }
        for raw in seq {
            if contains_vcs_write_command(raw) {
                return Some(PreciseContinuationVeto::VcsWrite);
            }
        }
    }

    let combined_lower = sequences
        .iter()
        .flat_map(|seq| seq.iter())
        .map(String::as_str)
        .collect::<Vec<&str>>()
        .join(" ")
        .to_ascii_lowercase();

    // 4. Capabilities granting outbound network or secret usage imply external side effects.
    for cap in granted_capabilities {
        match cap {
            CapabilitySpec::NetworkConnect { .. }
            | CapabilitySpec::SecretUse { .. }
            | CapabilitySpec::ProcessSpawn {
                allow_network: true,
                ..
            } => {
                return Some(PreciseContinuationVeto::SideEffect);
            }
            _ => {}
        }
    }

    if matches!(
        tool_lower.as_str(),
        "deploy" | "publish" | "release" | "send_message" | "http_request" | "web_fetch"
    ) || contains_side_effect_command(&combined_lower)
    {
        return Some(PreciseContinuationVeto::SideEffect);
    }

    None
}

const MAX_COLLECT_DEPTH: usize = 5;
const MAX_COLLECT_SEQUENCES: usize = 64;
const MAX_TOKENS_PER_SEQUENCE: usize = 128;

fn collect_command_sequences(value: &serde_json::Value, out: &mut Vec<Vec<String>>, depth: usize) {
    if depth >= MAX_COLLECT_DEPTH || out.len() >= MAX_COLLECT_SEQUENCES {
        return;
    }
    match value {
        serde_json::Value::String(text) => {
            for seg in tokenize_shell_segments(text) {
                if out.len() >= MAX_COLLECT_SEQUENCES {
                    break;
                }
                out.push(seg);
            }
        }
        serde_json::Value::Array(items) => {
            if !items.is_empty() && items.iter().all(serde_json::Value::is_string) {
                let mut seq = Vec::new();
                for item in items.iter().take(MAX_TOKENS_PER_SEQUENCE) {
                    if let Some(text) = item.as_str() {
                        seq.push(text.to_owned());
                    }
                }
                if !seq.is_empty() {
                    out.push(seq);
                }
                return;
            }
            for item in items.iter().take(32) {
                collect_command_sequences(item, out, depth.saturating_add(1));
            }
        }
        serde_json::Value::Object(map) => {
            // Preserve execution order: executable/command first, then subcommand/action, then args.
            let mut combined_call = Vec::new();
            for key in ["program", "executable", "binary"] {
                if let Some(val) = map.get(key) {
                    append_flat_strings(val, &mut combined_call);
                }
            }
            for key in ["command", "cmd"] {
                if let Some(serde_json::Value::String(text)) = map.get(key) {
                    if let Some(first_seg) = tokenize_shell_segments(text).into_iter().next() {
                        for tok in first_seg {
                            if combined_call.len() < MAX_TOKENS_PER_SEQUENCE {
                                combined_call.push(tok);
                            }
                        }
                    }
                }
            }
            for key in ["subcommand", "action", "op"] {
                if let Some(val) = map.get(key) {
                    append_flat_strings(val, &mut combined_call);
                }
            }
            if let Some(args_val) = map.get("args") {
                append_flat_strings(args_val, &mut combined_call);
            }
            if !combined_call.is_empty() && out.len() < MAX_COLLECT_SEQUENCES {
                out.push(combined_call);
            }

            if let Some(argv_val) = map.get("argv") {
                collect_command_sequences(argv_val, out, depth.saturating_add(1));
            }
            for key in ["command", "cmd", "script", "code", "commands", "steps"] {
                if let Some(val) = map.get(key) {
                    collect_command_sequences(val, out, depth.saturating_add(1));
                }
            }
        }
        _ => {}
    }
}

fn append_flat_strings(value: &serde_json::Value, out: &mut Vec<String>) {
    match value {
        serde_json::Value::String(text) => {
            if out.len() < MAX_TOKENS_PER_SEQUENCE {
                out.push(text.clone());
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                if out.len() >= MAX_TOKENS_PER_SEQUENCE {
                    break;
                }
                if let Some(text) = item.as_str() {
                    out.push(text.to_owned());
                }
            }
        }
        _ => {}
    }
}

fn command_basename(token: &str) -> &str {
    let trimmed = token.trim_matches(|ch| matches!(ch, '"' | '\'' | '`'));
    let after_slash = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    after_slash
        .strip_suffix(".exe")
        .or_else(|| after_slash.strip_suffix(".EXE"))
        .unwrap_or(after_slash)
}

fn tokenize_shell_segments(input: &str) -> Vec<Vec<String>> {
    let mut segments: Vec<Vec<String>> = Vec::new();
    let mut current_seg: Vec<String> = Vec::new();
    let mut current_tok = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut chars = input.chars().peekable();

    let flush_token = |seg: &mut Vec<String>, tok: &mut String| {
        if !tok.is_empty() && seg.len() < MAX_TOKENS_PER_SEQUENCE {
            seg.push(std::mem::take(tok));
        } else {
            tok.clear();
        }
    };
    let flush_segment = |all: &mut Vec<Vec<String>>, seg: &mut Vec<String>| {
        if !seg.is_empty() && all.len() < MAX_COLLECT_SEQUENCES {
            all.push(std::mem::take(seg));
        } else {
            seg.clear();
        }
    };

    while let Some(ch) = chars.next() {
        if escaped {
            current_tok.push(ch);
            escaped = false;
            continue;
        }
        if let Some(active_quote) = quote {
            if ch == '\\' && active_quote == '"' {
                escaped = true;
            } else if ch == active_quote {
                quote = None;
            } else {
                current_tok.push(ch);
            }
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '\'' | '"' => quote = Some(ch),
            ';' | '\n' | '\r' | '|' | '&' | '`' | '(' | ')' => {
                flush_token(&mut current_seg, &mut current_tok);
                flush_segment(&mut segments, &mut current_seg);
            }
            '$' if chars.peek() == Some(&'(') => {
                let _paren = chars.next();
                flush_token(&mut current_seg, &mut current_tok);
                flush_segment(&mut segments, &mut current_seg);
            }
            ws if ws.is_ascii_whitespace() => {
                flush_token(&mut current_seg, &mut current_tok);
            }
            other => current_tok.push(other),
        }
    }
    flush_token(&mut current_seg, &mut current_tok);
    flush_segment(&mut segments, &mut current_seg);
    segments
}

fn contains_vcs_write_command(raw: &str) -> bool {
    tokenize_shell_segments(raw)
        .iter()
        .any(|segment| tokens_have_vcs_write(segment))
}

fn tokens_have_vcs_write(tokens: &[String]) -> bool {
    for (idx, token) in tokens.iter().enumerate() {
        let base = command_basename(token).to_ascii_lowercase();
        let rest = tokens.get(idx.saturating_add(1)..).unwrap_or_default();
        let matched = match base.as_str() {
            "git" => is_git_args_mutating(rest),
            "jj" => is_jj_args_mutating(rest),
            "gh" => is_gh_args_mutating(rest),
            "lg" => is_lg_args_mutating(rest),
            _ => false,
        };
        if matched {
            return true;
        }
    }
    false
}

fn is_git_args_mutating(args: &[String]) -> bool {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        if arg == "--" {
            return false;
        }
        if matches!(
            arg.as_str(),
            "-C" | "-c"
                | "--git-dir"
                | "--work-tree"
                | "--namespace"
                | "--super-prefix"
                | "--config-env"
        ) {
            idx = idx.saturating_add(2);
            continue;
        }
        if arg.starts_with('-') {
            idx = idx.saturating_add(1);
            continue;
        }
        break;
    }

    let Some(subcmd) = args.get(idx) else {
        return false;
    };
    let rest = args.get(idx.saturating_add(1)..).unwrap_or_default();
    let sub_lower = subcmd.to_ascii_lowercase();

    match sub_lower.as_str() {
        "commit" | "amend" | "push" | "pull" | "merge" | "rebase" | "cherry-pick" | "reset"
        | "checkout" | "switch" | "clean" | "revert" | "am" | "apply" | "rm" | "mv" | "restore" => {
            true
        }
        "branch" => is_git_branch_mutating(rest),
        "stash" => is_git_stash_mutating(rest),
        "tag" => is_git_tag_mutating(rest),
        "notes" => rest.first().is_some_and(|op| {
            matches!(
                op.to_ascii_lowercase().as_str(),
                "add" | "append" | "edit" | "remove" | "prune" | "merge" | "copy"
            )
        }),
        "worktree" => rest.first().is_some_and(|op| {
            matches!(
                op.to_ascii_lowercase().as_str(),
                "add" | "remove" | "prune" | "move" | "lock" | "unlock"
            )
        }),
        "submodule" => rest.first().is_some_and(|op| {
            matches!(
                op.to_ascii_lowercase().as_str(),
                "add" | "deinit" | "update" | "sync" | "absorbgitdirs"
            )
        }),
        _ => false,
    }
}

fn is_git_branch_mutating(rest: &[String]) -> bool {
    let mut has_list_flag = false;
    let mut has_positional = false;
    for arg in rest {
        if matches!(
            arg.as_str(),
            "-d" | "-D"
                | "--delete"
                | "-m"
                | "-M"
                | "--move"
                | "-c"
                | "-C"
                | "--copy"
                | "-f"
                | "--force"
                | "-u"
                | "--set-upstream-to"
                | "--unset-upstream"
                | "--edit-description"
        ) || arg.starts_with("--set-upstream-to=")
            || is_combined_short_flag(arg, &['d', 'D', 'm', 'M', 'c', 'C', 'f'])
        {
            return true;
        }
        if matches!(
            arg.as_str(),
            "-l" | "--list"
                | "-a"
                | "--all"
                | "-r"
                | "--remotes"
                | "-v"
                | "-vv"
                | "--verbose"
                | "--show-current"
                | "--contains"
                | "--no-contains"
                | "--merged"
                | "--no-merged"
        ) {
            has_list_flag = true;
        } else if !arg.starts_with('-') {
            has_positional = true;
        }
    }
    has_positional && !has_list_flag
}

fn is_git_stash_mutating(rest: &[String]) -> bool {
    let Some(first) = rest.first() else {
        // Bare `git stash` saves and mutates the working tree.
        return true;
    };
    let lower = first.to_ascii_lowercase();
    !matches!(lower.as_str(), "list" | "show")
}

fn is_git_tag_mutating(rest: &[String]) -> bool {
    if rest.is_empty() {
        return false;
    }
    let mut has_readonly_flag = false;
    for arg in rest {
        if matches!(
            arg.as_str(),
            "-d" | "--delete" | "-a" | "--annotate" | "-s" | "--sign" | "-f" | "--force"
        ) || is_combined_short_flag(arg, &['d', 'a', 's', 'f'])
        {
            return true;
        }
        if matches!(arg.as_str(), "-l" | "--list" | "-v" | "--verify") {
            has_readonly_flag = true;
        }
    }
    !has_readonly_flag
}

fn is_combined_short_flag(arg: &str, needles: &[char]) -> bool {
    let Some(chars) = arg.strip_prefix('-') else {
        return false;
    };
    !chars.starts_with('-') && chars.len() >= 2 && chars.chars().any(|ch| needles.contains(&ch))
}

fn is_jj_args_mutating(args: &[String]) -> bool {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        if arg == "--" {
            return false;
        }
        if matches!(
            arg.as_str(),
            "-R" | "--repository"
                | "--at-op"
                | "--at-operation"
                | "--config"
                | "--config-file"
                | "--color"
                | "--when"
        ) {
            idx = idx.saturating_add(2);
            continue;
        }
        if arg.starts_with('-') {
            idx = idx.saturating_add(1);
            continue;
        }
        break;
    }

    let Some(subcmd) = args.get(idx) else {
        return false;
    };
    let rest = args.get(idx.saturating_add(1)..).unwrap_or_default();
    let sub_lower = subcmd.to_ascii_lowercase();

    match sub_lower.as_str() {
        "commit" | "ci" | "describe" | "desc" | "new" | "squash" | "split" | "abandon"
        | "rebase" | "restore" | "edit" | "duplicate" | "backout" | "revert" | "undo"
        | "absorb" | "fix" | "resolve" | "parallelize" | "simplify-parents" => true,
        "git" => rest.first().is_some_and(|op| {
            matches!(
                op.to_ascii_lowercase().as_str(),
                "push" | "fetch" | "init" | "clone" | "import" | "export" | "remote"
            )
        }),
        "bookmark" | "branch" => rest.first().is_some_and(|op| {
            matches!(
                op.to_ascii_lowercase().as_str(),
                "create" | "set" | "move" | "delete" | "forget" | "rename" | "track" | "untrack"
            )
        }),
        "op" | "operation" => rest.first().is_some_and(|op| {
            matches!(
                op.to_ascii_lowercase().as_str(),
                "restore" | "undo" | "revert" | "abandon"
            )
        }),
        "workspace" => rest.first().is_some_and(|op| {
            matches!(
                op.to_ascii_lowercase().as_str(),
                "add" | "forget" | "update-stale"
            )
        }),
        "file" => rest.first().is_some_and(|op| {
            matches!(
                op.to_ascii_lowercase().as_str(),
                "track" | "untrack" | "chmod"
            )
        }),
        _ => false,
    }
}

fn is_gh_args_mutating(args: &[String]) -> bool {
    let Some(group) = args.first().map(|val| val.to_ascii_lowercase()) else {
        return false;
    };
    let sub = args.get(1).map(|val| val.to_ascii_lowercase());
    matches!(
        (group.as_str(), sub.as_deref()),
        (
            "pr",
            Some("create" | "merge" | "close" | "reopen" | "edit" | "comment" | "review" | "ready"),
        ) | (
            "issue",
            Some("create" | "close" | "reopen" | "edit" | "comment" | "delete"),
        ) | ("release", Some("create" | "delete" | "edit" | "upload"))
            | (
                "repo",
                Some("create" | "delete" | "fork" | "archive" | "rename")
            )
    )
}

fn is_lg_args_mutating(args: &[String]) -> bool {
    args.first().is_some_and(|op| {
        matches!(
            op.to_ascii_lowercase().as_str(),
            "commit" | "push" | "merge" | "rebase"
        )
    })
}

fn contains_side_effect_command(lower: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "cargo publish",
        "npm publish",
        "bun publish",
        "yarn publish",
        "pnpm publish",
        "docker push",
        "kubectl apply",
        "kubectl delete",
        "terraform apply",
        "terraform destroy",
        "helm install",
        "helm upgrade",
        "rm -rf /",
        "rm -rf ~",
        "systemctl restart",
        "systemctl stop",
        "kill -9",
    ];
    PATTERNS
        .iter()
        .any(|pattern| contains_phrase(lower, pattern))
}

fn contains_phrase(haystack: &str, needle: &str) -> bool {
    let mut search_from = 0usize;
    while let Some(offset) = haystack
        .get(search_from..)
        .and_then(|slice| slice.find(needle))
    {
        let start = search_from.saturating_add(offset);
        let end = start.saturating_add(needle.len());
        let left_ok = start
            .checked_sub(1)
            .and_then(|idx| haystack.as_bytes().get(idx))
            .is_none_or(|&byte| !byte.is_ascii_alphanumeric() && byte != b'_');
        let right_ok = haystack
            .as_bytes()
            .get(end)
            .is_none_or(|&byte| !byte.is_ascii_alphanumeric() && byte != b'_');
        if left_ok && right_ok {
            return true;
        }
        search_from = start.saturating_add(1);
    }
    false
}
