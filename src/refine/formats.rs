//! Parsers and renderers for managed prompt notes (`AGENTS.md`), learned memories (`learned.md`),
//! managed skill definitions (`SKILL.md`), and subagent specifications (`subagent-specs.json`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    error::EvalModesError,
    refine::types::{MAX_CONTENT_BYTES, RefinementEntrySnapshot, SubagentSpec},
    text::compact_single_line,
};

const NOTES_BEGIN: &str = "<!-- oms-refine:notes:begin -->";
const NOTES_END: &str = "<!-- oms-refine:notes:end -->";
const NOTE_MARKER_PREFIX: &str = "<!-- oms-refine:note:";
const NOTE_MARKER_SUFFIX: &str = " -->";
const MANAGED_MARKER_PREFIX_LOWER: &str = "<!-- oms-refine:";

const MEMORY_TAG_PREFIX: &str = " _(context: refine:";
const MEMORY_TAG_SUFFIX: &str = ")_";

/// Fail closed if a managed `PromptNote` `title` or `content` attempts to inject managed
/// `<!-- oms-refine:` HTML comment markers or multiline headings into `AGENTS.md`.
pub(super) fn validate_prompt_note_fields(
    title: Option<&str>,
    content: Option<&str>,
) -> Result<(), EvalModesError> {
    if let Some(title_text) = title {
        if title_text.contains(['\n', '\r']) {
            return Err(EvalModesError::InvalidArgument(
                "promptNote title must not contain newline characters".to_owned(),
            ));
        }
        if title_text
            .to_ascii_lowercase()
            .contains(MANAGED_MARKER_PREFIX_LOWER)
        {
            return Err(EvalModesError::InvalidArgument(
                "promptNote title must not contain managed `<!-- oms-refine:` markers".to_owned(),
            ));
        }
    }
    if let Some(content_text) = content {
        if content_text
            .to_ascii_lowercase()
            .contains(MANAGED_MARKER_PREFIX_LOWER)
        {
            return Err(EvalModesError::InvalidArgument(
                "promptNote content must not contain managed `<!-- oms-refine:` markers".to_owned(),
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct SubagentSpecsFile {
    pub(super) schema: u32,
    pub(super) specs: BTreeMap<String, SubagentSpec>,
}

impl Default for SubagentSpecsFile {
    fn default() -> Self {
        Self {
            schema: 1,
            specs: BTreeMap::new(),
        }
    }
}

pub(super) fn render_specs_file(
    file: &SubagentSpecsFile,
) -> Result<Option<String>, EvalModesError> {
    if file.specs.is_empty() {
        return Ok(None);
    }
    let mut text = serde_json::to_string_pretty(file)
        .map_err(|err| EvalModesError::Serialization(err.to_string()))?;
    text.push('\n');
    Ok(Some(text))
}

pub(super) fn spec_to_entry(spec: SubagentSpec) -> RefinementEntrySnapshot {
    RefinementEntrySnapshot {
        id: spec.name,
        title: Some(spec.description),
        content: spec.prompt,
        model: spec.model,
    }
}

pub(super) fn parse_notes_block(text: &str) -> Vec<RefinementEntrySnapshot> {
    let Some(begin) = text.find(NOTES_BEGIN) else {
        return Vec::new();
    };
    let after_begin = begin.saturating_add(NOTES_BEGIN.len());
    let Some(end_offset) = text
        .get(after_begin..)
        .and_then(|rest| rest.find(NOTES_END))
    else {
        return Vec::new();
    };
    let inner = text
        .get(after_begin..after_begin.saturating_add(end_offset))
        .unwrap_or_default();

    let mut notes = Vec::new();
    let mut current_id: Option<String> = None;
    let mut current_title: Option<String> = None;
    let mut current_lines: Vec<&str> = Vec::new();

    let flush = |notes: &mut Vec<RefinementEntrySnapshot>,
                 cid: &mut Option<String>,
                 ctitle: &mut Option<String>,
                 clines: &mut Vec<&str>| {
        if let Some(id) = cid.take() {
            notes.push(RefinementEntrySnapshot {
                id,
                title: ctitle.take(),
                content: clines.join("\n").trim().to_owned(),
                model: None,
            });
            clines.clear();
        }
    };

    for line in inner.lines() {
        if let Some(id_part) = line
            .strip_prefix(NOTE_MARKER_PREFIX)
            .and_then(|rest| rest.strip_suffix(NOTE_MARKER_SUFFIX))
        {
            if !id_part.is_empty()
                && id_part
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
            {
                flush(
                    &mut notes,
                    &mut current_id,
                    &mut current_title,
                    &mut current_lines,
                );
                current_id = Some(id_part.to_owned());
                continue;
            }
        }
        if current_id.is_none() {
            continue;
        }
        if current_title.is_none() {
            if let Some(heading) = line.strip_prefix("### ") {
                current_title = Some(heading.trim().to_owned());
                continue;
            }
        }
        current_lines.push(line);
    }
    flush(
        &mut notes,
        &mut current_id,
        &mut current_title,
        &mut current_lines,
    );
    notes
}

pub(super) fn with_notes_block(
    existing: Option<&str>,
    notes: &[RefinementEntrySnapshot],
) -> Result<Option<String>, EvalModesError> {
    if notes.is_empty() {
        let Some(text) = existing else {
            return Ok(None);
        };
        let Some(begin) = text.find(NOTES_BEGIN) else {
            return Ok(Some(text.to_owned()));
        };
        let after_begin = begin.saturating_add(NOTES_BEGIN.len());
        let Some(end_offset) = text
            .get(after_begin..)
            .and_then(|rest| rest.find(NOTES_END))
        else {
            return Ok(Some(text.to_owned()));
        };
        let end_after = after_begin
            .saturating_add(end_offset)
            .saturating_add(NOTES_END.len());
        let prefix = text.get(..begin).unwrap_or_default().trim_end_matches('\n');
        let suffix = text
            .get(end_after..)
            .unwrap_or_default()
            .trim_start_matches('\n');
        let mut combined = String::new();
        if !prefix.is_empty() {
            combined.push_str(prefix);
            combined.push('\n');
        }
        if !suffix.is_empty() {
            combined.push_str(suffix);
            if !combined.ends_with('\n') {
                combined.push('\n');
            }
        }
        return Ok(if combined.trim().is_empty() {
            None
        } else {
            Some(combined)
        });
    }

    let block = render_notes_block(notes)?;
    let Some(text) = existing else {
        return Ok(Some(format!("{block}\n")));
    };
    if let Some(begin) = text.find(NOTES_BEGIN) {
        let after_begin = begin.saturating_add(NOTES_BEGIN.len());
        if let Some(end_offset) = text
            .get(after_begin..)
            .and_then(|rest| rest.find(NOTES_END))
        {
            let end_after = after_begin
                .saturating_add(end_offset)
                .saturating_add(NOTES_END.len());
            let prefix = text.get(..begin).unwrap_or_default();
            let suffix = text.get(end_after..).unwrap_or_default();
            return Ok(Some(format!("{prefix}{block}{suffix}")));
        }
    }
    let trimmed_head = text.trim_end();
    if trimmed_head.is_empty() {
        Ok(Some(format!("{block}\n")))
    } else {
        Ok(Some(format!("{trimmed_head}\n\n{block}\n")))
    }
}

pub(super) fn render_memory_line(entry: &RefinementEntrySnapshot) -> String {
    let flat = compact_single_line(&entry.content, MAX_CONTENT_BYTES);
    format!("- {flat}{MEMORY_TAG_PREFIX}{}{MEMORY_TAG_SUFFIX}", entry.id)
}

pub(super) fn parse_memory_line(line: &str) -> Option<(String, String)> {
    let body = line.strip_prefix("- ")?;
    let without_suffix = body.strip_suffix(MEMORY_TAG_SUFFIX)?;
    let (content, id) = without_suffix.rsplit_once(MEMORY_TAG_PREFIX)?;
    if id.is_empty()
        || !id
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return None;
    }
    Some((id.to_owned(), content.to_owned()))
}

pub(super) fn parse_memory_lines(text: &str) -> BTreeMap<String, RefinementEntrySnapshot> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        if let Some((id, content)) = parse_memory_line(line) {
            out.insert(
                id.clone(),
                RefinementEntrySnapshot {
                    id,
                    title: None,
                    content,
                    model: None,
                },
            );
        }
    }
    out
}

pub(super) fn parse_skill_file(text: &str, fallback_name: &str) -> RefinementEntrySnapshot {
    let mut name = fallback_name.to_owned();
    let mut description = None;
    let mut body_start = 0usize;

    if let Some(after_open) = text.strip_prefix("---\n") {
        if let Some(close_idx) = after_open.find("\n---\n") {
            let frontmatter = after_open.get(..close_idx).unwrap_or_default();
            for line in frontmatter.lines() {
                if let Some(val) = line.strip_prefix("name:") {
                    let clean = unquote_yaml_scalar(val.trim());
                    if !clean.is_empty() {
                        name = clean;
                    }
                } else if let Some(val) = line.strip_prefix("description:") {
                    description = Some(unquote_yaml_scalar(val.trim()));
                }
            }
            body_start = 4usize.saturating_add(close_idx).saturating_add(5);
        }
    }

    let body = text.get(body_start..).unwrap_or(text).trim().to_owned();
    RefinementEntrySnapshot {
        id: name,
        title: description,
        content: body,
        model: None,
    }
}

pub(super) fn render_skill_file(entry: &RefinementEntrySnapshot) -> String {
    let desc_raw = compact_single_line(entry.title.as_deref().unwrap_or_default(), 200);
    let desc_escaped = desc_raw.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        "---\nname: {}\ndescription: \"{desc_escaped}\"\n---\n\n{}\n",
        entry.id,
        entry.content.trim()
    )
}

fn render_prompt_note(note: &RefinementEntrySnapshot) -> Result<String, EvalModesError> {
    validate_prompt_note_fields(note.title.as_deref(), Some(&note.content))?;
    let title = note
        .title
        .as_deref()
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .unwrap_or(&note.id);
    Ok(format!(
        "{NOTE_MARKER_PREFIX}{}{NOTE_MARKER_SUFFIX}\n### {title}\n\n{}",
        note.id,
        note.content.trim()
    ))
}

fn render_notes_block(notes: &[RefinementEntrySnapshot]) -> Result<String, EvalModesError> {
    let mut sorted = notes.to_vec();
    sorted.sort_by(|left, right| left.id.cmp(&right.id));
    let mut rendered = Vec::with_capacity(sorted.len());
    for note in &sorted {
        rendered.push(render_prompt_note(note)?);
    }
    Ok(format!(
        "{NOTES_BEGIN}\n\n{}\n\n{NOTES_END}",
        rendered.join("\n\n")
    ))
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let stripped = raw
        .strip_prefix('"')
        .and_then(|val| val.strip_suffix('"'))
        .or_else(|| {
            raw.strip_prefix('\'')
                .and_then(|val| val.strip_suffix('\''))
        })
        .unwrap_or(raw);
    stripped.replace("\\\"", "\"").replace("\\\\", "\\")
}
