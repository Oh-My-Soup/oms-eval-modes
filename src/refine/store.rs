//! Confined backing stores ([`RefinementStoreRoots`]) built strictly over
//! [`oms_platform_fs_safe::ConfinedRoot`] (`CS-19`, `CS-49`) with per-store in-process and
//! cross-process advisory file locking (`CS-37`).

use std::{
    collections::BTreeSet,
    fs::{File, TryLockError},
    io,
    path::{Path, PathBuf},
    sync::{RwLock, RwLockReadGuard, RwLockWriteGuard},
    thread,
    time::{Duration, Instant},
};

use oms_contracts::RelativeResourcePath;
use oms_platform_fs_safe::{ConfinedRoot, EntryKind, FsSafeError};
use oms_platform_user::private;

use crate::{
    error::EvalModesError,
    refine::{
        formats::{
            SubagentSpecsFile, parse_memory_line, parse_memory_lines, parse_notes_block,
            parse_skill_file, render_memory_line, render_skill_file, render_specs_file,
            spec_to_entry, validate_prompt_note_fields, with_notes_block,
        },
        log::{RefinementLog, append_log_unlocked, existing_log_ids_unlocked, load_log_unlocked},
        types::{
            MAX_CONTENT_BYTES, MAX_ENTRY_ID_LEN, MAX_MEMORY_LESSONS, MAX_PROMPT_NOTES,
            MAX_SUBAGENT_SPECS, RefinementEntrySnapshot, RefinementKind, RefinementLogEntry,
            SubagentSpec,
        },
    },
    text::slugify_ascii,
};

/// Filename of the reusable subagent specifications store inside `state_dir`.
pub const SUBAGENT_SPECS_FILENAME: &str = "subagent-specs.json";

/// Filename of the advisory lock file inside `state_dir` serializing refinement transactions
/// across handles and processes (`CS-37`, `CS-49`).
pub const REFINEMENT_LOCK_FILENAME: &str = ".refinement.lock";

/// Filename of project supplemental instructions inside `prompt_notes_dir`.
pub const PROMPT_NOTES_FILENAME: &str = "AGENTS.md";

/// Filename of local learned memory notes inside `memory_dir`.
pub const MEMORY_NOTES_FILENAME: &str = "learned.md";

/// Filename of each isolated managed skill definition inside `managed_skills_dir/<name>/`.
pub const MANAGED_SKILL_FILENAME: &str = "SKILL.md";

const MAX_STORE_FILE_BYTES: usize = 4 * 1024 * 1024;
const MAX_MANAGED_SKILLS_LIST: usize = 512;

/// Maximum duration to wait for the refinement store OS lock before failing closed (`CS-37`).
const REFINEMENT_LOCK_TIMEOUT: Duration = Duration::from_secs(30);

/// Initial polling interval while waiting on a contended cross-handle or cross-process lock.
const REFINEMENT_LOCK_INITIAL_POLL: Duration = Duration::from_millis(1);

/// Maximum polling interval while waiting on a contended cross-handle or cross-process lock.
const REFINEMENT_LOCK_MAX_POLL: Duration = Duration::from_millis(10);

const LOCK_POISON_LABEL: &str = "refinement store transaction lock";

/// Filesystem directory locations backing the four continual-harness stores.
#[derive(Debug, Clone)]
pub struct RefinementStoreDirs {
    /// Directory storing `refinements.jsonl` and `subagent-specs.json`.
    pub state_dir: PathBuf,
    /// Directory storing project supplemental `AGENTS.md` (e.g. `<workspace>/.oms`).
    pub prompt_notes_dir: PathBuf,
    /// Directory storing project `learned.md`.
    pub memory_dir: PathBuf,
    /// Directory storing isolated managed skills (`<name>/SKILL.md`).
    pub managed_skills_dir: PathBuf,
}

impl RefinementStoreDirs {
    /// Build isolated store directories underneath a single `base_dir` (convenience helper for
    /// tests and self-contained harness roots).
    pub fn under(base_dir: &Path) -> Self {
        Self {
            state_dir: base_dir.join("refinement-state"),
            prompt_notes_dir: base_dir.join("prompt-notes"),
            memory_dir: base_dir.join("memories"),
            managed_skills_dir: base_dir.join("managed-skills"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogicalStore {
    State,
    PromptNotes,
    Memory,
    ManagedSkills,
}

impl LogicalStore {
    const fn prefix(self) -> &'static str {
        match self {
            Self::State => "state",
            Self::PromptNotes => "prompt_notes",
            Self::Memory => "memory",
            Self::ManagedSkills => "managed_skills",
        }
    }

    fn from_prefix(prefix: &str) -> Result<Self, EvalModesError> {
        match prefix {
            "state" => Ok(Self::State),
            "prompt_notes" => Ok(Self::PromptNotes),
            "memory" => Ok(Self::Memory),
            "managed_skills" => Ok(Self::ManagedSkills),
            other => Err(EvalModesError::RollbackError(format!(
                "unknown logical refinement store `{other}`"
            ))),
        }
    }
}

/// Open [`ConfinedRoot`] handles for all four continual-harness stores.
///
/// Every file read, write, deletion, and rollback operates strictly beneath these open directory
/// handles (never dereferencing symlinks or touching ambient host paths) and serializes through
/// an in-process per-store lock plus a confined OS advisory file lock on `.refinement.lock`.
#[derive(Debug)]
pub struct RefinementStoreRoots {
    state: ConfinedRoot,
    prompt_notes: ConfinedRoot,
    memory: ConfinedRoot,
    managed_skills: ConfinedRoot,
    txn_lock: RwLock<()>,
}

/// RAII read guard holding the in-process shared lock and confined OS shared lock on
/// `.refinement.lock`, ensuring consistent point-in-time reads across all four stores and
/// `refinements.jsonl`.
pub(super) struct RefinementStoreReadGuard<'root> {
    roots: &'root RefinementStoreRoots,
    lock_file: Option<File>,
    _in_process: RwLockReadGuard<'root, ()>,
}

impl Drop for RefinementStoreReadGuard<'_> {
    fn drop(&mut self) {
        if let Some(file) = self.lock_file.take() {
            // Release OS lock and close descriptor before dropping the in-process guard.
            drop(file.unlock());
            drop(file);
        }
    }
}

impl RefinementStoreReadGuard<'_> {
    pub(super) fn list_entries(
        &self,
        kind: RefinementKind,
    ) -> Result<Vec<RefinementEntrySnapshot>, EvalModesError> {
        self.roots.list_entries_unlocked(kind)
    }

    pub(super) fn read_entry(
        &self,
        kind: RefinementKind,
        id: &str,
    ) -> Result<Option<RefinementEntrySnapshot>, EvalModesError> {
        self.roots.read_entry_unlocked(kind, id)
    }

    pub(super) fn list_subagent_specs(&self) -> Result<Vec<SubagentSpec>, EvalModesError> {
        self.roots.list_subagent_specs_unlocked()
    }

    pub(super) fn load_log(&self) -> Result<Vec<RefinementLogEntry>, EvalModesError> {
        load_log_unlocked(&self.roots.state)
    }
}

/// RAII exclusive transaction guard holding both the in-process per-store write lock and the
/// confined OS exclusive lock on `.refinement.lock`.
///
/// Every store mutation and `refinements.jsonl` append requires `&RefinementStoreTxn<'_>` so
/// apply/snapshot/log and rollback transactions form a strictly serial history across threads,
/// independent handles, and processes.
pub(super) struct RefinementStoreTxn<'root> {
    roots: &'root RefinementStoreRoots,
    lock_file: Option<File>,
    _in_process: RwLockWriteGuard<'root, ()>,
}

impl Drop for RefinementStoreTxn<'_> {
    fn drop(&mut self) {
        if let Some(file) = self.lock_file.take() {
            // Release OS lock and close descriptor before dropping the in-process guard.
            drop(file.unlock());
            drop(file);
        }
    }
}

impl RefinementStoreTxn<'_> {
    pub(super) fn read_entry(
        &self,
        kind: RefinementKind,
        id: &str,
    ) -> Result<Option<RefinementEntrySnapshot>, EvalModesError> {
        self.roots.read_entry_unlocked(kind, id)
    }

    pub(super) fn read_logical_file(&self, key: &str) -> Result<Option<String>, EvalModesError> {
        self.roots.read_logical_file_unlocked(key)
    }

    pub(super) fn write_logical_file(
        &self,
        key: &str,
        content: Option<&str>,
    ) -> Result<(), EvalModesError> {
        self.roots.write_logical_file_unlocked(key, content)
    }

    pub(super) fn write_entry(
        &self,
        kind: RefinementKind,
        entry: &RefinementEntrySnapshot,
    ) -> Result<(), EvalModesError> {
        self.roots.write_entry_unlocked(kind, entry)
    }

    pub(super) fn remove_entry(
        &self,
        kind: RefinementKind,
        id: &str,
    ) -> Result<(), EvalModesError> {
        self.roots.remove_entry_unlocked(kind, id)
    }

    pub(super) fn load_log(&self) -> Result<Vec<RefinementLogEntry>, EvalModesError> {
        load_log_unlocked(&self.roots.state)
    }

    pub(super) fn existing_log_ids(&self) -> Result<BTreeSet<String>, EvalModesError> {
        existing_log_ids_unlocked(&self.roots.state)
    }

    pub(super) fn append_log(&self, entry: &RefinementLogEntry) -> Result<(), EvalModesError> {
        append_log_unlocked(&self.roots.state, entry)
    }
}

impl RefinementStoreRoots {
    /// Create missing private directories via `oms-platform-user::private` and open all four
    /// [`ConfinedRoot`] handles.
    pub fn open(dirs: &RefinementStoreDirs) -> Result<Self, EvalModesError> {
        for (label, dir) in [
            ("state_dir", &dirs.state_dir),
            ("prompt_notes_dir", &dirs.prompt_notes_dir),
            ("memory_dir", &dirs.memory_dir),
            ("managed_skills_dir", &dirs.managed_skills_dir),
        ] {
            private::create_dir_all(dir)
                .map_err(|err| EvalModesError::io(format!("create refinement {label}"), err))?;
        }
        Ok(Self {
            state: ConfinedRoot::open(&dirs.state_dir)?,
            prompt_notes: ConfinedRoot::open(&dirs.prompt_notes_dir)?,
            memory: ConfinedRoot::open(&dirs.memory_dir)?,
            managed_skills: ConfinedRoot::open(&dirs.managed_skills_dir)?,
            txn_lock: RwLock::new(()),
        })
    }

    /// Borrow a [`RefinementLog`] handle operating on `refinements.jsonl` inside `state_root`.
    pub const fn log(&self) -> RefinementLog<'_> {
        RefinementLog { roots: self }
    }

    /// List all entries stored for `kind`, sorted by identifier.
    pub fn list_entries(
        &self,
        kind: RefinementKind,
    ) -> Result<Vec<RefinementEntrySnapshot>, EvalModesError> {
        let guard = self.lock_shared()?;
        guard.list_entries(kind)
    }

    /// Read one entry by normalized `id` from `kind`, or `None` if absent.
    pub fn read_entry(
        &self,
        kind: RefinementKind,
        id: &str,
    ) -> Result<Option<RefinementEntrySnapshot>, EvalModesError> {
        let guard = self.lock_shared()?;
        guard.read_entry(kind, id)
    }

    /// List stored reusable [`SubagentSpec`] templates sorted by name.
    pub fn list_subagent_specs(&self) -> Result<Vec<SubagentSpec>, EvalModesError> {
        let guard = self.lock_shared()?;
        guard.list_subagent_specs()
    }

    /// Normalize and validate an identifier for `kind`.
    pub fn normalize_entry_id(kind: RefinementKind, raw: &str) -> Result<String, EvalModesError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(EvalModesError::InvalidArgument(format!(
                "empty identifier for refinement kind `{}`",
                kind.as_str()
            )));
        }
        let fallback = match kind {
            RefinementKind::PromptNote => "note",
            RefinementKind::Memory => "memory",
            RefinementKind::SkillDescription => "skill",
            RefinementKind::SubagentSpec => "subagent",
        };
        let slug = slugify_ascii(trimmed, fallback, MAX_ENTRY_ID_LEN);
        if slug.is_empty() || slug.len() > MAX_ENTRY_ID_LEN {
            return Err(EvalModesError::InvalidArgument(format!(
                "invalid identifier `{raw}` for `{}`",
                kind.as_str()
            )));
        }
        if kind == RefinementKind::SkillDescription {
            validate_skill_slug(&slug)?;
        }
        Ok(slug)
    }

    pub(crate) fn logical_file_key(
        kind: RefinementKind,
        id: &str,
    ) -> Result<String, EvalModesError> {
        let (store, rel) = match kind {
            RefinementKind::PromptNote => {
                (LogicalStore::PromptNotes, PROMPT_NOTES_FILENAME.to_owned())
            }
            RefinementKind::Memory => (LogicalStore::Memory, MEMORY_NOTES_FILENAME.to_owned()),
            RefinementKind::SkillDescription => (LogicalStore::ManagedSkills, skill_rel_path(id)?),
            RefinementKind::SubagentSpec => {
                (LogicalStore::State, SUBAGENT_SPECS_FILENAME.to_owned())
            }
        };
        Ok(format!("{}:{rel}", store.prefix()))
    }

    pub(super) fn lock_shared(&self) -> Result<RefinementStoreReadGuard<'_>, EvalModesError> {
        let in_process = self
            .txn_lock
            .read()
            .map_err(|_| EvalModesError::LockPoisoned(LOCK_POISON_LABEL))?;
        let lock_file = open_confined_lock_file(&self.state)?;
        try_lock_with_deadline(&lock_file, false, REFINEMENT_LOCK_TIMEOUT)?;
        Ok(RefinementStoreReadGuard {
            roots: self,
            lock_file: Some(lock_file),
            _in_process: in_process,
        })
    }

    pub(super) fn lock_exclusive(&self) -> Result<RefinementStoreTxn<'_>, EvalModesError> {
        let in_process = self
            .txn_lock
            .write()
            .map_err(|_| EvalModesError::LockPoisoned(LOCK_POISON_LABEL))?;
        let lock_file = open_confined_lock_file(&self.state)?;
        try_lock_with_deadline(&lock_file, true, REFINEMENT_LOCK_TIMEOUT)?;
        Ok(RefinementStoreTxn {
            roots: self,
            lock_file: Some(lock_file),
            _in_process: in_process,
        })
    }

    fn list_entries_unlocked(
        &self,
        kind: RefinementKind,
    ) -> Result<Vec<RefinementEntrySnapshot>, EvalModesError> {
        match kind {
            RefinementKind::PromptNote => self.list_prompt_notes(),
            RefinementKind::Memory => self.list_memory_entries(),
            RefinementKind::SkillDescription => self.list_skill_entries(),
            RefinementKind::SubagentSpec => Ok(self
                .list_subagent_specs_unlocked()?
                .into_iter()
                .map(spec_to_entry)
                .collect()),
        }
    }

    fn read_entry_unlocked(
        &self,
        kind: RefinementKind,
        id: &str,
    ) -> Result<Option<RefinementEntrySnapshot>, EvalModesError> {
        match kind {
            RefinementKind::PromptNote => Ok(self
                .list_prompt_notes()?
                .into_iter()
                .find(|entry| entry.id == id)),
            RefinementKind::Memory => Ok(self
                .list_memory_entries()?
                .into_iter()
                .find(|entry| entry.id == id)),
            RefinementKind::SkillDescription => {
                let rel = skill_rel_path(id)?;
                match read_utf8_optional(&self.managed_skills, &rel, MAX_STORE_FILE_BYTES)? {
                    Some(text) => Ok(Some(parse_skill_file(&text, id))),
                    None => Ok(None),
                }
            }
            RefinementKind::SubagentSpec => {
                let file = self.read_specs_file()?;
                Ok(file.specs.get(id).cloned().map(spec_to_entry))
            }
        }
    }

    fn list_subagent_specs_unlocked(&self) -> Result<Vec<SubagentSpec>, EvalModesError> {
        let file = self.read_specs_file()?;
        Ok(file.specs.into_values().collect())
    }

    fn read_logical_file_unlocked(&self, key: &str) -> Result<Option<String>, EvalModesError> {
        let (store, rel) = parse_logical_file_key(key)?;
        read_utf8_optional(self.root_for(store), rel.as_str(), MAX_STORE_FILE_BYTES)
    }

    fn write_logical_file_unlocked(
        &self,
        key: &str,
        content: Option<&str>,
    ) -> Result<(), EvalModesError> {
        let (store, rel) = parse_logical_file_key(key)?;
        let root = self.root_for(store);
        match content {
            Some(text) => {
                if text.len() > MAX_STORE_FILE_BYTES {
                    return Err(EvalModesError::CapacityExceeded(format!(
                        "refinement store file `{key}` ({} bytes) exceeds max {MAX_STORE_FILE_BYTES}",
                        text.len()
                    )));
                }
                root.write_file_atomic(rel.as_str(), text.as_bytes(), true, true)?;
                Ok(())
            }
            None => match root.remove_file(rel.as_str()) {
                Ok(()) | Err(FsSafeError::NotFound { .. }) => Ok(()),
                Err(err) => Err(EvalModesError::FsSafe(err)),
            },
        }
    }

    fn write_entry_unlocked(
        &self,
        kind: RefinementKind,
        entry: &RefinementEntrySnapshot,
    ) -> Result<(), EvalModesError> {
        if entry.content.len() > MAX_CONTENT_BYTES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "entry `{}` content ({} bytes) exceeds max {MAX_CONTENT_BYTES}",
                entry.id,
                entry.content.len()
            )));
        }
        match kind {
            RefinementKind::PromptNote => self.write_prompt_note(entry),
            RefinementKind::Memory => self.write_memory_entry(entry),
            RefinementKind::SkillDescription => self.write_skill_entry(entry),
            RefinementKind::SubagentSpec => self.write_subagent_spec(entry),
        }
    }

    fn remove_entry_unlocked(&self, kind: RefinementKind, id: &str) -> Result<(), EvalModesError> {
        match kind {
            RefinementKind::PromptNote => self.remove_prompt_note(id),
            RefinementKind::Memory => self.remove_memory_entry(id),
            RefinementKind::SkillDescription => {
                let rel = skill_rel_path(id)?;
                match self.managed_skills.remove_file(&rel) {
                    Ok(()) | Err(FsSafeError::NotFound { .. }) => Ok(()),
                    Err(err) => Err(EvalModesError::FsSafe(err)),
                }
            }
            RefinementKind::SubagentSpec => self.remove_subagent_spec(id),
        }
    }

    const fn root_for(&self, store: LogicalStore) -> &ConfinedRoot {
        match store {
            LogicalStore::State => &self.state,
            LogicalStore::PromptNotes => &self.prompt_notes,
            LogicalStore::Memory => &self.memory,
            LogicalStore::ManagedSkills => &self.managed_skills,
        }
    }

    fn list_prompt_notes(&self) -> Result<Vec<RefinementEntrySnapshot>, EvalModesError> {
        let Some(text) = read_utf8_optional(
            &self.prompt_notes,
            PROMPT_NOTES_FILENAME,
            MAX_STORE_FILE_BYTES,
        )?
        else {
            return Ok(Vec::new());
        };
        Ok(parse_notes_block(&text))
    }

    fn write_prompt_note(&self, entry: &RefinementEntrySnapshot) -> Result<(), EvalModesError> {
        validate_prompt_note_fields(entry.title.as_deref(), Some(&entry.content))?;
        let existing = read_utf8_optional(
            &self.prompt_notes,
            PROMPT_NOTES_FILENAME,
            MAX_STORE_FILE_BYTES,
        )?;
        let mut notes = existing.as_deref().map_or_else(Vec::new, parse_notes_block);
        notes.retain(|note| note.id != entry.id);
        if notes.len() >= MAX_PROMPT_NOTES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "promptNote count exceeds max {MAX_PROMPT_NOTES}"
            )));
        }
        notes.push(entry.clone());
        let updated = with_notes_block(existing.as_deref(), &notes)?;
        self.write_logical_file_unlocked("prompt_notes:AGENTS.md", updated.as_deref())
    }

    fn remove_prompt_note(&self, id: &str) -> Result<(), EvalModesError> {
        let existing = read_utf8_optional(
            &self.prompt_notes,
            PROMPT_NOTES_FILENAME,
            MAX_STORE_FILE_BYTES,
        )?;
        let Some(text) = existing else {
            return Ok(());
        };
        let mut notes = parse_notes_block(&text);
        notes.retain(|note| note.id != id);
        let updated = with_notes_block(Some(&text), &notes)?;
        self.write_logical_file_unlocked("prompt_notes:AGENTS.md", updated.as_deref())
    }

    fn list_memory_entries(&self) -> Result<Vec<RefinementEntrySnapshot>, EvalModesError> {
        let Some(text) =
            read_utf8_optional(&self.memory, MEMORY_NOTES_FILENAME, MAX_STORE_FILE_BYTES)?
        else {
            return Ok(Vec::new());
        };
        Ok(parse_memory_lines(&text).into_values().collect())
    }

    fn write_memory_entry(&self, entry: &RefinementEntrySnapshot) -> Result<(), EvalModesError> {
        let existing =
            read_utf8_optional(&self.memory, MEMORY_NOTES_FILENAME, MAX_STORE_FILE_BYTES)?;
        let rendered_line = render_memory_line(entry);
        let updated = match existing {
            None => format!("{rendered_line}\n"),
            Some(text) => {
                let mut lines: Vec<String> = text.lines().map(ToOwned::to_owned).collect();
                let existing_idx = lines
                    .iter()
                    .position(|line| parse_memory_line(line).is_some_and(|(id, _)| id == entry.id));
                if let Some(idx) = existing_idx {
                    if let Some(slot) = lines.get_mut(idx) {
                        *slot = rendered_line;
                    }
                } else {
                    if lines.len() >= MAX_MEMORY_LESSONS {
                        return Err(EvalModesError::CapacityExceeded(format!(
                            "memory entry count exceeds max {MAX_MEMORY_LESSONS}"
                        )));
                    }
                    lines.insert(0, rendered_line);
                }
                let mut joined = lines.join("\n");
                if !joined.ends_with('\n') {
                    joined.push('\n');
                }
                joined
            }
        };
        self.write_logical_file_unlocked("memory:learned.md", Some(&updated))
    }

    fn remove_memory_entry(&self, id: &str) -> Result<(), EvalModesError> {
        let Some(text) =
            read_utf8_optional(&self.memory, MEMORY_NOTES_FILENAME, MAX_STORE_FILE_BYTES)?
        else {
            return Ok(());
        };
        let kept: Vec<&str> = text
            .lines()
            .filter(|line| parse_memory_line(line).is_none_or(|(entry_id, _)| entry_id != id))
            .collect();
        let next = kept.join("\n");
        if next.trim().is_empty() {
            self.write_logical_file_unlocked("memory:learned.md", None)
        } else {
            let mut formatted = next;
            formatted.push('\n');
            self.write_logical_file_unlocked("memory:learned.md", Some(&formatted))
        }
    }

    fn list_skill_entries(&self) -> Result<Vec<RefinementEntrySnapshot>, EvalModesError> {
        let dir_entries = self
            .managed_skills
            .list_dir_bounded("", MAX_MANAGED_SKILLS_LIST)?;
        let mut entries = Vec::new();
        for dir in dir_entries {
            if dir.kind != EntryKind::Directory {
                continue;
            }
            if validate_skill_slug(&dir.name).is_err() {
                continue;
            }
            let rel = format!("{}/{MANAGED_SKILL_FILENAME}", dir.name);
            if let Some(text) =
                read_utf8_optional(&self.managed_skills, &rel, MAX_STORE_FILE_BYTES)?
            {
                entries.push(parse_skill_file(&text, &dir.name));
            }
        }
        entries.sort_by(|left, right| left.id.cmp(&right.id));
        Ok(entries)
    }

    fn write_skill_entry(&self, entry: &RefinementEntrySnapshot) -> Result<(), EvalModesError> {
        let rel = skill_rel_path(&entry.id)?;
        let rendered = render_skill_file(entry);
        self.managed_skills
            .write_file_atomic(&rel, rendered.as_bytes(), true, true)?;
        Ok(())
    }

    fn read_specs_file(&self) -> Result<SubagentSpecsFile, EvalModesError> {
        let Some(text) =
            read_utf8_optional(&self.state, SUBAGENT_SPECS_FILENAME, MAX_STORE_FILE_BYTES)?
        else {
            return Ok(SubagentSpecsFile::default());
        };
        serde_json::from_str::<SubagentSpecsFile>(&text).map_err(|err| {
            EvalModesError::Serialization(format!("corrupt `{SUBAGENT_SPECS_FILENAME}`: {err}"))
        })
    }

    fn write_subagent_spec(&self, entry: &RefinementEntrySnapshot) -> Result<(), EvalModesError> {
        let mut file = self.read_specs_file()?;
        if !file.specs.contains_key(&entry.id) && file.specs.len() >= MAX_SUBAGENT_SPECS {
            return Err(EvalModesError::CapacityExceeded(format!(
                "subagentSpec count exceeds max {MAX_SUBAGENT_SPECS}"
            )));
        }
        file.specs.insert(
            entry.id.clone(),
            SubagentSpec {
                name: entry.id.clone(),
                description: entry.title.clone().unwrap_or_default(),
                prompt: entry.content.clone(),
                model: entry.model.clone(),
            },
        );
        let serialized = render_specs_file(&file)?;
        self.write_logical_file_unlocked("state:subagent-specs.json", serialized.as_deref())
    }

    fn remove_subagent_spec(&self, id: &str) -> Result<(), EvalModesError> {
        let mut file = self.read_specs_file()?;
        file.specs.remove(id);
        let serialized = render_specs_file(&file)?;
        self.write_logical_file_unlocked("state:subagent-specs.json", serialized.as_deref())
    }
}

fn open_confined_lock_file(state: &ConfinedRoot) -> Result<File, EvalModesError> {
    for _ in 0..4 {
        match state.open_file_readonly(REFINEMENT_LOCK_FILENAME) {
            Ok(file) => return Ok(file),
            Err(FsSafeError::NotFound { .. }) => {
                match state.write_file_atomic(REFINEMENT_LOCK_FILENAME, b"", false, false) {
                    Ok(()) | Err(FsSafeError::AlreadyExists { .. }) => {}
                    Err(err) => return Err(EvalModesError::FsSafe(err)),
                }
            }
            Err(err) => return Err(EvalModesError::FsSafe(err)),
        }
    }
    state
        .open_file_readonly(REFINEMENT_LOCK_FILENAME)
        .map_err(EvalModesError::FsSafe)
}

fn try_lock_with_deadline(
    lock_file: &File,
    exclusive: bool,
    timeout: Duration,
) -> Result<(), EvalModesError> {
    let started = Instant::now();
    let mut poll = REFINEMENT_LOCK_INITIAL_POLL;
    let mode = if exclusive { "exclusive" } else { "shared" };
    loop {
        let attempt = if exclusive {
            lock_file.try_lock()
        } else {
            lock_file.try_lock_shared()
        };
        match attempt {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => {
                let elapsed = started.elapsed();
                if elapsed >= timeout {
                    return Err(EvalModesError::TimedOut(format!(
                        "timed out after {timeout:?} waiting for {mode} refinement store lock `{REFINEMENT_LOCK_FILENAME}`"
                    )));
                }
                let remaining = timeout.saturating_sub(elapsed);
                thread::sleep(remaining.min(poll));
                poll = poll.saturating_mul(2).min(REFINEMENT_LOCK_MAX_POLL);
            }
            Err(TryLockError::Error(source)) if source.kind() == io::ErrorKind::Interrupted => {
                if started.elapsed() >= timeout {
                    return Err(EvalModesError::TimedOut(format!(
                        "timed out after {timeout:?} waiting for {mode} refinement store lock `{REFINEMENT_LOCK_FILENAME}`"
                    )));
                }
            }
            Err(TryLockError::Error(source)) => {
                return Err(EvalModesError::io(
                    format!("acquire {mode} OS lock on `{REFINEMENT_LOCK_FILENAME}`"),
                    source,
                ));
            }
        }
    }
}

pub(super) fn read_utf8_optional(
    root: &ConfinedRoot,
    rel: &str,
    max_bytes: usize,
) -> Result<Option<String>, EvalModesError> {
    match root.read_file_bounded(rel, max_bytes) {
        Ok(read) => {
            if read.truncated {
                return Err(EvalModesError::CapacityExceeded(format!(
                    "file `{rel}` exceeds max {max_bytes} bytes"
                )));
            }
            let text = String::from_utf8(read.bytes).map_err(|err| {
                EvalModesError::Serialization(format!("file `{rel}` is not valid UTF-8: {err}"))
            })?;
            Ok(Some(text))
        }
        Err(FsSafeError::NotFound { .. }) => Ok(None),
        Err(err) => Err(EvalModesError::FsSafe(err)),
    }
}

fn parse_logical_file_key(
    key: &str,
) -> Result<(LogicalStore, RelativeResourcePath), EvalModesError> {
    let Some((prefix, raw_rel)) = key.split_once(':') else {
        return Err(EvalModesError::RollbackError(format!(
            "invalid logical file key `{key}` (missing `<store>:<rel_path>` separator)"
        )));
    };
    let store = LogicalStore::from_prefix(prefix)?;
    let rel = RelativeResourcePath::parse(raw_rel)?;
    if rel.is_root() {
        return Err(EvalModesError::RollbackError(format!(
            "logical file key `{key}` must target a file, not a root directory"
        )));
    }
    Ok((store, rel))
}

fn validate_skill_slug(slug: &str) -> Result<(), EvalModesError> {
    if slug.is_empty()
        || slug.len() > 64
        || slug.starts_with('-')
        || slug.ends_with('-')
        || slug.contains("--")
        || !slug
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(EvalModesError::InvalidArgument(format!(
            "invalid managed skill slug `{slug}`: expected ASCII kebab-case [a-z0-9-]+"
        )));
    }
    Ok(())
}

fn skill_rel_path(slug: &str) -> Result<String, EvalModesError> {
    validate_skill_slug(slug)?;
    Ok(format!("{slug}/{MANAGED_SKILL_FILENAME}"))
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn confined_file_lock_times_out_while_held_and_succeeds_after_release() {
        let temp = TempDir::new().unwrap();
        let root = ConfinedRoot::open(temp.path()).unwrap();
        let holder = open_confined_lock_file(&root).unwrap();
        let contender = open_confined_lock_file(&root).unwrap();

        try_lock_with_deadline(&holder, true, Duration::from_millis(100)).unwrap();

        let exclusive_err =
            try_lock_with_deadline(&contender, true, Duration::from_millis(25)).unwrap_err();
        assert!(matches!(exclusive_err, EvalModesError::TimedOut(_)));

        let shared_err =
            try_lock_with_deadline(&contender, false, Duration::from_millis(25)).unwrap_err();
        assert!(matches!(shared_err, EvalModesError::TimedOut(_)));

        holder.unlock().unwrap();
        drop(holder);

        try_lock_with_deadline(&contender, true, Duration::from_millis(100)).unwrap();
        contender.unlock().unwrap();
    }
}
