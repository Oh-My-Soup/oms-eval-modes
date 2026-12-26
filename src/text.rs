//! Shared UTF-8 char-boundary-safe text helpers and slug normalizers (`CS-35`, `CS-85`).

/// Truncate `text` to at most `max_bytes` UTF-8 bytes without splitting any multi-byte character.
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or_default()
}

/// Truncate `text` to at most `max_chars` Unicode scalar values.
pub fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => text.get(..byte_idx).unwrap_or_default(),
        None => text,
    }
}

/// Keep the trailing `max_chars` Unicode scalar values of `text`.
pub fn tail_chars(text: &str, max_chars: usize) -> &str {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text;
    }
    let skip = total_chars.saturating_sub(max_chars);
    match text.char_indices().nth(skip) {
        Some((byte_idx, _)) => text.get(byte_idx..).unwrap_or_default(),
        None => "",
    }
}

/// Compact `text` by keeping a leading prefix and trailing suffix separated by `marker` when the
/// character count exceeds `max_chars`.
pub fn slice_head_tail_chars(
    text: &str,
    max_chars: usize,
    ratio_num: usize,
    ratio_den: usize,
) -> String {
    const MARKER: &str = "\n...[cut]...\n";
    let trimmed = text.trim();
    let total_chars = trimmed.chars().count();
    if total_chars <= max_chars {
        return trimmed.to_owned();
    }
    let marker_chars = MARKER.chars().count();
    if max_chars <= marker_chars {
        return truncate_chars(trimmed, max_chars).to_owned();
    }
    let budget = max_chars.saturating_sub(marker_chars);
    let divisor = ratio_den.max(1);
    let prefix_chars = budget
        .saturating_mul(ratio_num)
        .checked_div(divisor)
        .unwrap_or(0);
    let suffix_chars = budget.saturating_sub(prefix_chars);

    let head = truncate_chars(trimmed, prefix_chars);
    let tail = tail_chars(trimmed, suffix_chars);
    format!("{head}{MARKER}{tail}")
}

/// Normalize whitespace runs into single spaces and bound the result to `max_chars` characters.
pub fn compact_single_line(text: &str, max_chars: usize) -> String {
    let mut normalized = String::new();
    for word in text.split_whitespace() {
        if !normalized.is_empty() {
            normalized.push(' ');
        }
        normalized.push_str(word);
    }
    let char_count = normalized.chars().count();
    if char_count <= max_chars {
        return normalized;
    }
    if max_chars <= 3 {
        return truncate_chars(&normalized, max_chars).to_owned();
    }
    let prefix = truncate_chars(&normalized, max_chars.saturating_sub(3));
    format!("{prefix}...")
}

/// Derive a lowercase ASCII hyphenated slug (`[a-z0-9-]+`, max `max_len` bytes) from `raw`.
pub fn slugify_ascii(raw: &str, fallback: &str, max_len: usize) -> String {
    let mut out = String::new();
    let mut prev_dash = true;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            if out.len() >= max_len {
                break;
            }
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && out.len() < max_len {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        truncate_utf8_bytes(fallback, max_len).to_owned()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_truncation_never_splits_multibyte_scalars() {
        let sample = "alpha-\u{1F980}-omega";
        let cut = truncate_utf8_bytes(sample, 8);
        assert_eq!(cut, "alpha-");
        assert_eq!(truncate_chars(sample, 7), "alpha-\u{1F980}");
        assert_eq!(tail_chars(sample, 5), "omega");
    }

    #[test]
    fn head_tail_slicing_preserves_closing_admission_tail() {
        let body = format!("{}{}", "a".repeat(80), "TAIL_ADMISSION");
        let sliced = slice_head_tail_chars(&body, 36, 35, 100);
        assert!(sliced.contains("...[cut]..."));
        assert!(sliced.ends_with("TAIL_ADMISSION"));
    }

    #[test]
    fn slugify_ascii_produces_clean_lowercase_identifiers() {
        assert_eq!(
            slugify_ascii("  Fix Cargo Build / Tests!! ", "note", 80),
            "fix-cargo-build-tests"
        );
        assert_eq!(slugify_ascii("!!!", "fallback", 80), "fallback");
    }
}
