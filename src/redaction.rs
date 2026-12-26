//! Pre-persistence, pre-prompt, and pre-egress secret redaction powered by `oms-redaction-kernel`
//! (`CS-54`, `CS-55`).
//!
//! Combines:
//! 1. Verified multi-literal scrubbing via [`oms_redaction_kernel::redact_multi_whole_exec`]
//!    (longest-first matching with deterministic replacement guarantees) for caller-registered
//!    literal secrets.
//! 2. Zero-regex deterministic scrubbing for PEM private keys, `Bearer`/`Basic` auth schemes,
//!    sensitive key/value/JSON/header assignments, and well-known provider/cloud token prefixes.
//! 3. Terminal control and bidirectional-override sanitization via
//!    [`oms_sdk::sanitize_terminal_text`].

use std::fmt;

use oms_redaction_kernel::{LiteralRule, redact_multi_whole_exec};
use oms_sdk::sanitize_terminal_text;

/// Canonical replacement sentinel written whenever sensitive material is scrubbed.
pub const REDACTION_SENTINEL: &str = "[REDACTED]";

/// Minimum length in bytes required for caller-registered literal secrets (`CS-55`).
pub const MIN_REDACTED_LITERAL_BYTES: usize = 8;

/// Hard upper bound on caller-registered literal secrets stored in an [`EvalRedactor`] (`CS-37`).
pub const MAX_REDACTED_LITERALS: usize = 1_024;

/// Maximum length in bytes of a single registered literal secret (`CS-37`).
pub const MAX_LITERAL_SECRET_BYTES: usize = 4_096;

/// Minimum token suffix length after a short provider prefix (e.g. `sk-abcdefgh`).
const MIN_PREFIX_SECRET_SUFFIX_BYTES: usize = 8;

/// Minimum credential value length for `Bearer` / `Basic` auth schemes.
const MIN_AUTH_SCHEME_TOKEN_BYTES: usize = 6;

/// Minimum value length for sensitive key/value assignments.
const MIN_ASSIGNMENT_VALUE_BYTES: usize = 4;

/// Maximum quoted key byte length inspected during assignment scanning.
const MAX_QUOTED_KEY_BYTES: usize = 128;

/// Longest-first well-known provider, registry, and cloud credential token prefixes.
const KNOWN_SECRET_PREFIXES: &[&str] = &[
    "github_pat_",
    "sk-proj-",
    "sk-live-",
    "sk-test-",
    "sk-ant-",
    "glpat-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "sks_",
    "xai-",
    "gsk_",
    "AIza",
    "AKIA",
    "ASIA",
    "sk-",
    "hf_",
];

/// Longest-first sensitive assignment, JSON field, environment variable, and HTTP header names.
const SENSITIVE_ASSIGNMENT_KEYS: &[&str] = &[
    "aws_secret_access_key",
    "awssecretaccesskey",
    "proxy-authorization",
    "aws_access_key_id",
    "awsaccesskeyid",
    "aws_session_token",
    "awssessiontoken",
    "secret_access_key",
    "secretaccesskey",
    "dpop_private_key",
    "dpop-private-key",
    "dpopprivatekey",
    "x-access-token",
    "x-secret-key",
    "x-auth-token",
    "authorization",
    "refresh_token",
    "refresh-token",
    "refreshtoken",
    "client_secret",
    "client-secret",
    "clientsecret",
    "session_token",
    "session-token",
    "sessiontoken",
    "access_token",
    "access-token",
    "accesstoken",
    "bearer_token",
    "bearer-token",
    "bearertoken",
    "skills_token",
    "private_key",
    "private-key",
    "privatekey",
    "secret_key",
    "secret-key",
    "secretkey",
    "auth_token",
    "auth-token",
    "authtoken",
    "api_secret",
    "api-secret",
    "apisecret",
    "signing_key",
    "signing-key",
    "signingkey",
    "x-api-key",
    "password",
    "api_key",
    "api-key",
    "apikey",
    "passwd",
    "secret",
    "token",
];

/// Deterministic, zero-regex secret redactor backed by `oms-redaction-kernel`.
///
/// Implements a redacted [`fmt::Debug`] that never prints registered literal secrets (`CS-54`).
#[derive(Clone, Default)]
pub struct EvalRedactor {
    rules: Vec<LiteralRule>,
}

impl fmt::Debug for EvalRedactor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EvalRedactor")
            .field("literal_rule_count", &self.rules.len())
            .finish()
    }
}

impl EvalRedactor {
    /// Construct an [`EvalRedactor`] with built-in credential scrubbers plus optional
    /// caller-registered literal secrets.
    ///
    /// Literals shorter than [`MIN_REDACTED_LITERAL_BYTES`] or longer than
    /// [`MAX_LITERAL_SECRET_BYTES`] are ignored, duplicates are removed, and at most
    /// [`MAX_REDACTED_LITERALS`] distinct literals are retained (ordered longest-first).
    pub fn new(extra_literals: Vec<String>) -> Self {
        let mut filtered: Vec<String> = extra_literals
            .into_iter()
            .filter(|lit| {
                lit.len() >= MIN_REDACTED_LITERAL_BYTES && lit.len() <= MAX_LITERAL_SECRET_BYTES
            })
            .collect();
        filtered.sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
        filtered.dedup();
        filtered.truncate(MAX_REDACTED_LITERALS);

        let replacement = REDACTION_SENTINEL.as_bytes().to_vec();
        let rules = filtered
            .into_iter()
            .map(|lit| LiteralRule::new(lit.into_bytes(), replacement.clone()))
            .collect();
        Self { rules }
    }

    /// Number of verified literal rules registered with `oms-redaction-kernel`.
    pub fn literal_rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Redact registered literal secrets via `oms-redaction-kernel` and scrub generic secret
    /// patterns, returning `(redacted_text, redaction_count)`.
    pub fn redact(&self, input: &str) -> (String, usize) {
        let (after_literals, literal_hits) = self.redact_literals(input);
        let (after_pem, pem_hits) = redact_pem_private_keys(&after_literals);
        let (after_url, url_hits) = redact_url_userinfo(&after_pem);
        let (clean, pattern_hits) = redact_text_tokens(&after_url);
        let total = literal_hits
            .saturating_add(pem_hits)
            .saturating_add(url_hits)
            .saturating_add(pattern_hits);
        (clean, total)
    }

    /// Sanitize terminal control/bidi sequences and redact all secrets, returning
    /// `(clean_text, redaction_count)`.
    pub fn redact_and_sanitize(&self, input: &str) -> (String, usize) {
        let sanitized = sanitize_terminal_text(input);
        self.redact(&sanitized)
    }

    /// Convenience helper returning only the redacted string.
    pub fn redact_text(&self, input: &str) -> String {
        self.redact(input).0
    }

    /// Convenience helper returning terminal-sanitized and secret-redacted text.
    pub fn redact_and_sanitize_text(&self, input: &str) -> String {
        self.redact_and_sanitize(input).0
    }

    fn redact_literals(&self, input: &str) -> (String, usize) {
        if self.rules.is_empty() || input.is_empty() {
            return (input.to_owned(), 0);
        }
        let Ok(redacted_bytes) = redact_multi_whole_exec(&self.rules, input.as_bytes()) else {
            // Fail closed: never return unredacted input if the redaction kernel errors.
            return (REDACTION_SENTINEL.to_owned(), 1);
        };
        let redacted =
            String::from_utf8(redacted_bytes).unwrap_or_else(|_| REDACTION_SENTINEL.to_owned());
        let before_sentinels = input.matches(REDACTION_SENTINEL).count();
        let after_sentinels = redacted.matches(REDACTION_SENTINEL).count();
        let added = after_sentinels.saturating_sub(before_sentinels);
        let hits = if added > 0 {
            added
        } else {
            usize::from(redacted != input)
        };
        (redacted, hits)
    }
}

fn redact_pem_private_keys(text: &str) -> (String, usize) {
    const BEGIN_MARKER: &str = "-----BEGIN ";
    const END_DASHER: &str = "-----";

    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut count = 0usize;

    while let Some(begin_pos) = rest.find(BEGIN_MARKER) {
        let before = rest.get(..begin_pos).unwrap_or_default();
        let from_begin = rest.get(begin_pos..).unwrap_or_default();
        let after_begin = from_begin.get(BEGIN_MARKER.len()..).unwrap_or_default();
        let line_limit = after_begin.find(['\n', '\r']).unwrap_or(after_begin.len());
        let header_segment = after_begin.get(..line_limit).unwrap_or_default();

        let matched_header = header_segment.find(END_DASHER).and_then(|close_pos| {
            let candidate = header_segment.get(..close_pos).unwrap_or_default().trim();
            is_private_key_pem_label(candidate).then_some((candidate, close_pos))
        });

        let Some((label, close_pos)) = matched_header else {
            out.push_str(before);
            out.push_str(BEGIN_MARKER);
            rest = after_begin;
            continue;
        };

        out.push_str(before);
        out.push_str(REDACTION_SENTINEL);
        count = count.saturating_add(1);

        let expected_end = format!("-----END {label}-----");
        let body_start = BEGIN_MARKER
            .len()
            .saturating_add(close_pos)
            .saturating_add(END_DASHER.len());
        let after_header = from_begin.get(body_start..).unwrap_or_default();

        if let Some(end_pos) = after_header.find(&expected_end) {
            let tail_start = end_pos.saturating_add(expected_end.len());
            rest = after_header.get(tail_start..).unwrap_or_default();
        } else {
            // Unterminated PEM private key block: fail closed through end of input.
            rest = "";
            break;
        }
    }

    out.push_str(rest);
    (out, count)
}

fn is_private_key_pem_label(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= 64
        && label.contains("PRIVATE KEY")
        && label.bytes().all(|byte| {
            byte.is_ascii_uppercase() || byte.is_ascii_digit() || matches!(byte, b' ' | b'-')
        })
}

fn redact_url_userinfo(text: &str) -> (String, usize) {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut hits = 0usize;
    let mut cursor = 0usize;

    while let Some(rel_sep) = text.get(cursor..).and_then(|slice| slice.find("://")) {
        let sep_idx = cursor.saturating_add(rel_sep);
        let auth_start = sep_idx.saturating_add(3);
        let valid_scheme = find_url_scheme_start(bytes, sep_idx).is_some();
        if !valid_scheme {
            if let Some(chunk) = text.get(cursor..auth_start) {
                out.push_str(chunk);
            }
            cursor = auth_start;
            continue;
        }

        let auth_end = find_url_authority_end(bytes, auth_start);
        let authority = text.get(auth_start..auth_end).unwrap_or_default();
        if let Some(at_rel) = authority.rfind('@') {
            let userinfo = authority.get(..at_rel).unwrap_or_default();
            let host_part = authority
                .get(at_rel.saturating_add(1)..)
                .unwrap_or_default();
            if !userinfo.is_empty() && !host_part.is_empty() && userinfo != REDACTION_SENTINEL {
                if let Some(prefix) = text.get(cursor..auth_start) {
                    out.push_str(prefix);
                }
                out.push_str(REDACTION_SENTINEL);
                out.push('@');
                out.push_str(host_part);
                hits = hits.saturating_add(1);
                cursor = auth_end;
                continue;
            }
        }

        if let Some(chunk) = text.get(cursor..auth_end) {
            out.push_str(chunk);
        }
        cursor = auth_end;
    }

    if let Some(tail) = text.get(cursor..) {
        out.push_str(tail);
    }
    (out, hits)
}

fn find_url_scheme_start(bytes: &[u8], sep_idx: usize) -> Option<usize> {
    let mut idx = sep_idx;
    while idx > 0 {
        let prev_idx = idx.saturating_sub(1);
        let byte = bytes.get(prev_idx).copied()?;
        if !(byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.')) {
            break;
        }
        if ends_with_ansi_csi(bytes.get(..idx).unwrap_or_default()) {
            break;
        }
        idx = prev_idx;
    }
    if idx == sep_idx {
        return None;
    }
    let first = bytes.get(idx).copied()?;
    first.is_ascii_alphabetic().then_some(idx)
}

fn find_url_authority_end(bytes: &[u8], auth_start: usize) -> usize {
    let mut idx = auth_start;
    let mut in_brackets = false;
    while let Some(&byte) = bytes.get(idx) {
        if byte == b'[' {
            in_brackets = true;
            idx = idx.saturating_add(1);
            continue;
        }
        if byte == b']' {
            if in_brackets {
                in_brackets = false;
                idx = idx.saturating_add(1);
                continue;
            }
            break;
        }
        if byte <= 0x20
            || byte == 0x7f
            || matches!(
                byte,
                b'/' | b'?'
                    | b'#'
                    | b'"'
                    | b'\''
                    | b'`'
                    | b'<'
                    | b'>'
                    | b'('
                    | b')'
                    | b','
                    | b';'
                    | b'\\'
            )
        {
            break;
        }
        idx = idx.saturating_add(1);
    }
    idx
}

/// Returns `true` when `prefix` ends immediately with an ANSI CSI escape sequence
/// (`ESC [ <params 0x30..=0x3f>* <intermediates 0x20..=0x2f>* <final 0x40..=0x7e>`).
fn ends_with_ansi_csi(prefix: &[u8]) -> bool {
    let Some(&final_byte) = prefix.last() else {
        return false;
    };
    if !(0x40..=0x7e).contains(&final_byte) {
        return false;
    }
    let mut idx = prefix.len().saturating_sub(1);
    while idx > 0 {
        let prev = prefix.get(idx.saturating_sub(1)).copied().unwrap_or(0);
        if (0x20..=0x2f).contains(&prev) {
            idx = idx.saturating_sub(1);
        } else {
            break;
        }
    }
    while idx > 0 {
        let prev = prefix.get(idx.saturating_sub(1)).copied().unwrap_or(0);
        if (0x30..=0x3f).contains(&prev) {
            idx = idx.saturating_sub(1);
        } else {
            break;
        }
    }
    idx >= 2
        && prefix.get(idx.saturating_sub(1)) == Some(&b'[')
        && prefix.get(idx.saturating_sub(2)) == Some(&0x1b)
}

fn redact_text_tokens(text: &str) -> (String, usize) {
    let mut out = String::with_capacity(text.len());
    let mut hits = 0usize;
    let bytes = text.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let Some(remaining) = text.get(pos..) else {
            break;
        };
        let preceded_by_ansi_csi = ends_with_ansi_csi(bytes.get(..pos).unwrap_or_default());
        let prev_byte = if preceded_by_ansi_csi {
            None
        } else {
            pos.checked_sub(1).and_then(|idx| bytes.get(idx).copied())
        };
        let at_word_boundary = prev_byte.is_none_or(|prev| !prev.is_ascii_alphanumeric());

        if let Some((prefix_len, secret_len)) = match_sensitive_assignment(remaining, prev_byte) {
            if let Some(prefix) = remaining.get(..prefix_len) {
                out.push_str(prefix);
            }
            out.push_str(REDACTION_SENTINEL);
            hits = hits.saturating_add(1);
            pos = pos.saturating_add(prefix_len).saturating_add(secret_len);
            continue;
        }

        if at_word_boundary {
            if let Some((prefix_len, secret_len)) = match_auth_scheme(remaining) {
                if let Some(prefix) = remaining.get(..prefix_len) {
                    out.push_str(prefix);
                }
                out.push_str(REDACTION_SENTINEL);
                hits = hits.saturating_add(1);
                pos = pos.saturating_add(prefix_len).saturating_add(secret_len);
                continue;
            }
            if let Some(secret_len) = match_known_secret_prefix(remaining) {
                out.push_str(REDACTION_SENTINEL);
                hits = hits.saturating_add(1);
                pos = pos.saturating_add(secret_len);
                continue;
            }
            if let Some(secret_len) = match_jwt_token(remaining) {
                out.push_str(REDACTION_SENTINEL);
                hits = hits.saturating_add(1);
                pos = pos.saturating_add(secret_len);
                continue;
            }
        }

        if let Some(ch) = remaining.chars().next() {
            out.push(ch);
            pos = pos.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }

    (out, hits)
}

/// Match a compact 3-segment JSON Web Token (`eyJ<header>.<payload>.<signature>`).
fn match_jwt_token(text: &str) -> Option<usize> {
    if !text.starts_with("eyJ") {
        return None;
    }
    let bytes = text.as_bytes();
    let seg1_len = take_base64url_segment(bytes, 0);
    if seg1_len < 8 || bytes.get(seg1_len) != Some(&b'.') {
        return None;
    }
    let seg2_start = seg1_len.saturating_add(1);
    let seg2_len = take_base64url_segment(bytes, seg2_start);
    let dot2_pos = seg2_start.saturating_add(seg2_len);
    if seg2_len < 8 || bytes.get(dot2_pos) != Some(&b'.') {
        return None;
    }
    let seg3_start = dot2_pos.saturating_add(1);
    let seg3_len = take_base64url_segment(bytes, seg3_start);
    if seg3_len < 6 {
        return None;
    }
    Some(seg3_start.saturating_add(seg3_len))
}

fn take_base64url_segment(bytes: &[u8], start: usize) -> usize {
    let mut len = 0usize;
    while let Some(&byte) = bytes.get(start.saturating_add(len)) {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'=') {
            len = len.saturating_add(1);
        } else {
            break;
        }
    }
    len
}

fn match_auth_scheme(tail: &str) -> Option<(usize, usize)> {
    for scheme in ["bearer", "basic"] {
        if tail.len() <= scheme.len() {
            continue;
        }
        if !tail
            .get(..scheme.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(scheme))
        {
            continue;
        }
        let rest = tail.get(scheme.len()..)?;
        let ws_len = rest
            .bytes()
            .take_while(|byte| matches!(byte, b' ' | b'\t'))
            .count();
        if ws_len == 0 {
            continue;
        }
        let mut prefix_len = scheme.len().saturating_add(ws_len);
        let quote_byte = tail
            .as_bytes()
            .get(prefix_len)
            .copied()
            .filter(|byte| matches!(byte, b'"' | b'\''));
        if quote_byte.is_some() {
            prefix_len = prefix_len.saturating_add(1);
        }
        let val_tail = tail.get(prefix_len..)?;
        let token_len = match quote_byte {
            Some(quote) => take_quoted_value_len(val_tail, quote),
            None => take_unquoted_token_len(val_tail),
        };
        let raw_token = val_tail.get(..token_len)?;
        if raw_token.trim() == REDACTION_SENTINEL {
            return None;
        }
        if token_len >= MIN_AUTH_SCHEME_TOKEN_BYTES {
            return Some((prefix_len, token_len));
        }
    }
    None
}

fn match_known_secret_prefix(text: &str) -> Option<usize> {
    for &prefix in KNOWN_SECRET_PREFIXES {
        if text.starts_with(prefix) {
            let token_len = take_unquoted_token_len(text);
            let min_len = if prefix == "AKIA" || prefix == "ASIA" {
                20
            } else {
                prefix.len().saturating_add(MIN_PREFIX_SECRET_SUFFIX_BYTES)
            };
            if token_len >= min_len {
                return Some(token_len);
            }
        }
    }
    None
}

const fn is_quoted_key_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'/')
}

const fn is_sensitive_prefix_boundary(prev: u8, first: u8, second: Option<u8>) -> bool {
    !prev.is_ascii_alphanumeric()
        || ((prev.is_ascii_lowercase() || prev.is_ascii_digit()) && first.is_ascii_uppercase())
        || (prev.is_ascii_uppercase()
            && first.is_ascii_uppercase()
            && matches!(second, Some(byte) if byte.is_ascii_lowercase()))
}

fn match_sensitive_key_suffix(raw_key: &str) -> Option<&'static str> {
    let raw_bytes = raw_key.as_bytes();
    for &key in SENSITIVE_ASSIGNMENT_KEYS {
        if raw_key.len() < key.len() {
            continue;
        }
        let prefix_len = raw_key.len().saturating_sub(key.len());
        let suffix = raw_key.get(prefix_len..)?;
        if !suffix.eq_ignore_ascii_case(key) {
            continue;
        }
        if prefix_len == 0 {
            return Some(key);
        }
        let prev = raw_bytes.get(prefix_len.saturating_sub(1)).copied()?;
        let first = suffix.as_bytes().first().copied()?;
        let second = suffix.as_bytes().get(1).copied();
        if is_sensitive_prefix_boundary(prev, first, second) {
            return Some(key);
        }
    }
    None
}

fn match_sensitive_assignment(remaining: &str, prev_byte: Option<u8>) -> Option<(usize, usize)> {
    let key_quote = remaining
        .as_bytes()
        .first()
        .copied()
        .filter(|byte| matches!(byte, b'"' | b'\''));
    let (matched_key, mut consumed) =
        if let Some(quote) = key_quote {
            let key_slice = remaining.get(1..)?;
            let key_len = key_slice
                .bytes()
                .take(MAX_QUOTED_KEY_BYTES.saturating_add(1))
                .take_while(|&byte| is_quoted_key_byte(byte))
                .count();
            if key_len == 0 || key_len > MAX_QUOTED_KEY_BYTES {
                return None;
            }
            let close_pos = 1usize.saturating_add(key_len);
            if remaining.as_bytes().get(close_pos).copied() != Some(quote) {
                return None;
            }
            let raw_key = key_slice.get(..key_len)?;
            let matched = match_sensitive_key_suffix(raw_key)?;
            (matched, close_pos.saturating_add(1))
        } else {
            let first_byte = remaining.as_bytes().first().copied()?;
            if let Some(prev) = prev_byte {
                let second = remaining.as_bytes().get(1).copied();
                if !is_sensitive_prefix_boundary(prev, first_byte, second) {
                    return None;
                }
            }
            let mut found = None;
            for &key in SENSITIVE_ASSIGNMENT_KEYS {
                if remaining.len() < key.len() {
                    continue;
                }
                let Some(candidate) = remaining.get(..key.len()) else {
                    continue;
                };
                if !candidate.eq_ignore_ascii_case(key) {
                    continue;
                }
                if remaining.as_bytes().get(key.len()).is_some_and(|next| {
                    next.is_ascii_alphanumeric() || *next == b'_' || *next == b'-'
                }) {
                    continue;
                }
                found = Some((key, key.len()));
                break;
            }
            found?
        };

    let ws_before_sep = remaining
        .get(consumed..)?
        .bytes()
        .take_while(|byte| matches!(byte, b' ' | b'\t'))
        .count();
    consumed = consumed.saturating_add(ws_before_sep);

    let sep = remaining.as_bytes().get(consumed).copied()?;
    if sep != b'=' && sep != b':' {
        return None;
    }
    consumed = consumed.saturating_add(1);

    let ws_after_sep = remaining
        .get(consumed..)?
        .bytes()
        .take_while(|byte| matches!(byte, b' ' | b'\t'))
        .count();
    consumed = consumed.saturating_add(ws_after_sep);

    let val_quote = remaining
        .as_bytes()
        .get(consumed)
        .copied()
        .filter(|byte| matches!(byte, b'"' | b'\''));
    if val_quote.is_some() {
        consumed = consumed.saturating_add(1);
    }

    let val_tail = remaining.get(consumed..)?;
    let is_auth_header = matches!(matched_key, "authorization" | "proxy-authorization");
    let val_len = match val_quote {
        Some(quote) => take_quoted_value_len(val_tail, quote),
        None if is_auth_header => take_auth_header_value_len(val_tail),
        None => take_unquoted_assignment_len(val_tail),
    };
    let val_slice = val_tail.get(..val_len)?;
    if val_slice.trim() == REDACTION_SENTINEL || val_len < MIN_ASSIGNMENT_VALUE_BYTES {
        return None;
    }
    Some((consumed, val_len))
}

fn take_quoted_value_len(text: &str, quote: u8) -> usize {
    let bytes = text.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        let Some(&byte) = bytes.get(idx) else {
            break;
        };
        if matches!(byte, b'\n' | b'\r') {
            return text.get(..idx).map_or(0, |slice| slice.trim_end().len());
        }
        if byte == b'\\' {
            idx = advance_escaped_char(text, idx);
            continue;
        }
        if byte == quote {
            return idx;
        }
        idx = idx.saturating_add(1);
    }
    text.trim_end_matches(['\r', '\n']).len()
}

fn advance_escaped_char(text: &str, backslash_idx: usize) -> usize {
    let next_idx = backslash_idx.saturating_add(1);
    match text.get(next_idx..).and_then(|slice| slice.chars().next()) {
        Some(ch) => next_idx.saturating_add(ch.len_utf8()),
        None => text.len(),
    }
}

fn take_unquoted_token_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if text
            .get(idx..)
            .is_some_and(|rest| rest.starts_with(REDACTION_SENTINEL))
        {
            idx = idx.saturating_add(REDACTION_SENTINEL.len());
            continue;
        }
        let Some(&byte) = bytes.get(idx) else {
            break;
        };
        if !is_token_byte(byte) {
            break;
        }
        idx = idx.saturating_add(1);
    }
    idx
}

fn take_unquoted_assignment_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if text
            .get(idx..)
            .is_some_and(|rest| rest.starts_with(REDACTION_SENTINEL))
        {
            idx = idx.saturating_add(REDACTION_SENTINEL.len());
            continue;
        }
        let Some(&byte) = bytes.get(idx) else {
            break;
        };
        if !is_assignment_value_byte(byte) {
            break;
        }
        idx = idx.saturating_add(1);
    }
    idx
}

fn take_auth_header_value_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        let Some(&byte) = bytes.get(idx) else {
            break;
        };
        if matches!(byte, b'\r' | b'\n' | b',' | b';' | b'}' | b']') {
            break;
        }
        idx = idx.saturating_add(1);
    }
    text.get(..idx).map_or(0, |slice| slice.trim_end().len())
}

const fn is_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'+' | b'/' | b'=')
}

const fn is_assignment_value_byte(byte: u8) -> bool {
    is_token_byte(byte) || matches!(byte, b':' | b'@' | b'~' | b'%' | b'$')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redactor_scrubs_registered_literals_tokens_and_hides_secrets_in_debug() {
        let literal = "fake-eval-secret-0123456789".to_owned();
        let redactor = EvalRedactor::new(vec![literal.clone()]);
        let debug_repr = format!("{redactor:?}");
        assert!(!debug_repr.contains(&literal));

        let input = format!(
            "token={literal} key=sk-test-eval-0123456789 registry=sks_fake_0123456789 \
             Authorization: Bearer fake-bearer-987654"
        );
        let (clean, hits) = redactor.redact(&input);
        assert!(hits >= 4);
        assert!(!clean.contains(&literal));
        assert!(!clean.contains("sk-test-eval-0123456789"));
        assert!(!clean.contains("sks_fake_0123456789"));
        assert!(!clean.contains("fake-bearer-987654"));
    }

    #[test]
    fn redactor_scrubs_url_userinfo_jwts_and_ansi_colored_secrets_while_preserving_emails() {
        let redactor = EvalRedactor::default();
        let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.\
                   eyJzdWIiOiIxMjM0NTY3ODkwIn0.\
                   SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
        let input = format!(
            "remote=https://ci:ghp_secret0123456789@github.com/org/repo.git \
             atpw=https://alice:p@ssword@host.example/repo \
             v6=https://user:pass@[::1]:8080/api \
             idempotent=https://[REDACTED]@github.com/org/repo.git \
             email=alice@example.com pkg=https://skills.omp.sh/@alice/demo \
             jwt={jwt} \
             \x1b[31msk-ant-colored0123456789\x1b[0m \
             \x1b[31mBearer colored-bearer-987654\x1b[0m \
             \x1b[31mtoken=colored-secret-987654\x1b[0m \
             \x1b[31mhttps://u:coloredpass@example.com/r\x1b[0m"
        );
        let (clean, hits) = redactor.redact(&input);
        assert!(hits >= 8);
        assert!(clean.contains("remote=https://[REDACTED]@github.com/org/repo.git"));
        assert!(clean.contains("atpw=https://[REDACTED]@host.example/repo"));
        assert!(clean.contains("v6=https://[REDACTED]@[::1]:8080/api"));
        assert!(clean.contains("idempotent=https://[REDACTED]@github.com/org/repo.git"));
        assert!(clean.contains("email=alice@example.com"));
        assert!(clean.contains("pkg=https://skills.omp.sh/@alice/demo"));
        assert!(!clean.contains("ghp_secret0123456789"));
        assert!(!clean.contains("p@ssword"));
        assert!(!clean.contains(jwt));
        assert!(!clean.contains("sk-ant-colored0123456789"));
        assert!(!clean.contains("colored-bearer-987654"));
        assert!(!clean.contains("colored-secret-987654"));
        assert!(!clean.contains("coloredpass"));
        assert!(clean.contains("\x1b[31m[REDACTED]\x1b[0m"));
        assert!(clean.contains("\x1b[31mBearer [REDACTED]\x1b[0m"));
        assert!(clean.contains("\x1b[31mtoken=[REDACTED]\x1b[0m"));
        assert!(clean.contains("\x1b[31mhttps://[REDACTED]@example.com/r\x1b[0m"));

        // Second pass on already-redacted URL userinfo is idempotent.
        let (second, second_hits) = redactor.redact("https://[REDACTED]@github.com/org/repo.git");
        assert_eq!(second, "https://[REDACTED]@github.com/org/repo.git");
        assert_eq!(second_hits, 0);
    }
}
