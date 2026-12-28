//! Validated Skillshare package identifiers, `skills.json` ([`SkillManifest`]), and
//! `skills.lock.json` ([`SkillLockfile`]) persisted atomically beneath [`ConfinedRoot`].

use std::{collections::BTreeMap, fmt};

use oms_platform_fs_safe::{ConfinedRoot, FsSafeError};
use semver::Version;
use serde::{Deserialize, Serialize};

use crate::{error::EvalModesError, skillshare::integrity::SriSha512Verifier};

/// Manifest filename declaring desired `@scope/name` -> range/tag entries.
pub const SKILLS_MANIFEST_FILE: &str = "skills.json";

/// Lockfile filename pinning exact versions, SRI SHA-512 digests, and resolved routes.
pub const SKILLS_LOCK_FILE: &str = "skills.lock.json";

/// Current lockfile schema version.
pub const SKILLS_LOCK_VERSION: u32 = 1;

/// Integrity sentinel written inside an unpacked store version directory after extraction.
pub const STORE_INTEGRITY_FILE: &str = ".skillshare-integrity";

/// Maximum length of a registry skill name (`1..=64` ASCII kebab-case).
pub const SKILL_NAME_MAX: usize = 64;

/// Maximum byte size accepted when reading or writing `skills.json` (`CS-37`).
pub const MAX_MANIFEST_BYTES: usize = 1024 * 1024;

/// Maximum byte size accepted when reading or writing `skills.lock.json` (`CS-37`).
pub const MAX_LOCKFILE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum entries permitted in a single manifest or lockfile (`CS-37`).
const MAX_SKILLS_PER_MANIFEST: usize = 2_048;

/// Validated scoped Skillshare package identifier (`@scope/name`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SkillId {
    scope: String,
    name: String,
}

impl SkillId {
    /// Construct a validated [`SkillId`] from separate `scope` and `name` components.
    pub fn new(scope: &str, name: &str) -> Result<Self, EvalModesError> {
        validate_scope(scope)?;
        validate_skill_name(name)?;
        Ok(Self {
            scope: scope.to_owned(),
            name: name.to_owned(),
        })
    }

    /// Parse a `@scope/name` identifier fail-closed.
    pub fn parse(raw: &str) -> Result<Self, EvalModesError> {
        let Some(rest) = raw.strip_prefix('@') else {
            return Err(EvalModesError::InvalidArgument(format!(
                "invalid skill id `{raw}`: expected `@scope/name`"
            )));
        };
        let Some((scope, name)) = rest.split_once('/') else {
            return Err(EvalModesError::InvalidArgument(format!(
                "invalid skill id `{raw}`: missing `/` separator"
            )));
        };
        if name.contains('/') {
            return Err(EvalModesError::InvalidArgument(format!(
                "invalid skill id `{raw}`: extra `/` separator"
            )));
        }
        Self::new(scope, name)
    }

    /// Registry scope without leading `@`.
    pub fn scope(&self) -> &str {
        &self.scope
    }

    /// Package kebab-case name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Canonical `@scope/name` formatting.
    pub fn canonical(&self) -> String {
        format!("@{}/{}", self.scope, self.name)
    }

    /// Store-relative directory path `@scope/name/version` after strict semver validation.
    pub fn store_rel_dir(&self, version: &Version) -> Result<String, EvalModesError> {
        let ver_str = version.to_string();
        if ver_str.contains("..") || ver_str.contains('/') || ver_str.contains('\\') {
            return Err(EvalModesError::InvalidArgument(format!(
                "version `{ver_str}` is not path-safe"
            )));
        }
        Ok(format!("@{}/{}/{ver_str}", self.scope, self.name))
    }
}

impl fmt::Display for SkillId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "@{}/{}", self.scope, self.name)
    }
}

/// Parsed package install specifier (`@scope/name[@range]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillSpec {
    /// Validated package identifier.
    pub id: SkillId,
    /// Optional version, semver range, or dist-tag after the second `@`.
    pub range: Option<String>,
}

/// Parse `@scope/name[@range]` into a validated [`SkillSpec`].
pub fn parse_skill_spec(spec: &str) -> Result<SkillSpec, EvalModesError> {
    let trimmed = spec.trim();
    let Some(after_leading_at) = trimmed.strip_prefix('@') else {
        return Err(EvalModesError::InvalidArgument(format!(
            "invalid skill spec `{spec}`: expected `@scope/name[@range]`"
        )));
    };
    let (id_body, range) = match after_leading_at.split_once('@') {
        Some((pkg, rng)) => {
            if rng.is_empty() {
                return Err(EvalModesError::InvalidArgument(format!(
                    "invalid skill spec `{spec}`: empty range after `@`"
                )));
            }
            (pkg, Some(rng.to_owned()))
        }
        None => (after_leading_at, None),
    };
    let id = SkillId::parse(&format!("@{id_body}"))?;
    Ok(SkillSpec { id, range })
}

/// Project or user-global `skills.json` manifest mapping `@scope/name` -> semver range/tag.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillManifest {
    /// Sorted map of validated `@scope/name` IDs to non-empty range/version/tag selectors.
    #[serde(default)]
    pub skills: BTreeMap<String, String>,
}

impl SkillManifest {
    /// Validate every skill identifier and selector in this manifest fail-closed.
    pub fn validate(&self) -> Result<(), EvalModesError> {
        if self.skills.len() > MAX_SKILLS_PER_MANIFEST {
            return Err(EvalModesError::CapacityExceeded(format!(
                "manifest entry count {} exceeds max {MAX_SKILLS_PER_MANIFEST}",
                self.skills.len()
            )));
        }
        for (id, range) in &self.skills {
            SkillId::parse(id)?;
            if range.trim().is_empty() {
                return Err(EvalModesError::InvalidArgument(format!(
                    "manifest entry `{id}` has an empty version range"
                )));
            }
        }
        Ok(())
    }

    /// Parse and validate `skills.json` text.
    pub fn parse_json(text: &str) -> Result<Self, EvalModesError> {
        if text.len() > MAX_MANIFEST_BYTES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "manifest JSON ({} bytes) exceeds max {MAX_MANIFEST_BYTES}",
                text.len()
            )));
        }
        let parsed: Self = serde_json::from_str(text).map_err(|err| {
            EvalModesError::Serialization(format!("invalid {SKILLS_MANIFEST_FILE}: {err}"))
        })?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Serialize this manifest to deterministic pretty JSON (`BTreeMap` key ordering).
    pub fn to_json_pretty(&self) -> Result<String, EvalModesError> {
        self.validate()?;
        let mut text = serde_json::to_string_pretty(self)
            .map_err(|err| EvalModesError::Serialization(err.to_string()))?;
        text.push('\n');
        Ok(text)
    }

    /// Read `skills.json` beneath `root`; returns an empty manifest when absent.
    pub fn read_from_confined(root: &ConfinedRoot) -> Result<Self, EvalModesError> {
        match root.read_file_bounded(SKILLS_MANIFEST_FILE, MAX_MANIFEST_BYTES) {
            Ok(read) => {
                if read.truncated {
                    return Err(EvalModesError::CapacityExceeded(format!(
                        "`{SKILLS_MANIFEST_FILE}` exceeds max {MAX_MANIFEST_BYTES} bytes"
                    )));
                }
                let text = std::str::from_utf8(&read.bytes).map_err(|err| {
                    EvalModesError::Serialization(format!(
                        "`{SKILLS_MANIFEST_FILE}` is not UTF-8: {err}"
                    ))
                })?;
                Self::parse_json(text)
            }
            Err(FsSafeError::NotFound { .. }) => Ok(Self::default()),
            Err(err) => Err(EvalModesError::FsSafe(err)),
        }
    }

    /// Atomically persist `skills.json` beneath `root` (`CS-49`).
    pub fn write_to_confined(&self, root: &ConfinedRoot) -> Result<(), EvalModesError> {
        let json = self.to_json_pretty()?;
        root.write_file_atomic(SKILLS_MANIFEST_FILE, json.as_bytes(), true, true)?;
        Ok(())
    }
}

/// Pinned lock entry for one installed Skillshare package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillLockEntry {
    /// Exact semantic version (`x.y.z...`).
    pub version: String,
    /// Strict SRI `sha512-<base64>` digest of the `.tar.gz` archive.
    pub integrity: String,
    /// Registry-relative tarball download route.
    pub resolved: String,
}

/// Project or user-global `skills.lock.json` pinning exact versions and SRI SHA-512 hashes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillLockfile {
    /// Lockfile schema version (must equal [`SKILLS_LOCK_VERSION`]).
    pub version: u32,
    /// Sorted map of validated `@scope/name` IDs to exact pinned entries.
    #[serde(default)]
    pub skills: BTreeMap<String, SkillLockEntry>,
}

impl Default for SkillLockfile {
    fn default() -> Self {
        Self {
            version: SKILLS_LOCK_VERSION,
            skills: BTreeMap::new(),
        }
    }
}

impl SkillLockfile {
    /// Validate lockfile schema version, every [`SkillId`], every [`Version`], and every SRI
    /// SHA-512 digest format fail-closed.
    pub fn validate(&self) -> Result<(), EvalModesError> {
        if self.version != SKILLS_LOCK_VERSION {
            return Err(EvalModesError::InvalidArgument(format!(
                "unsupported {SKILLS_LOCK_FILE} version {} (expected {SKILLS_LOCK_VERSION})",
                self.version
            )));
        }
        if self.skills.len() > MAX_SKILLS_PER_MANIFEST {
            return Err(EvalModesError::CapacityExceeded(format!(
                "lockfile entry count {} exceeds max {MAX_SKILLS_PER_MANIFEST}",
                self.skills.len()
            )));
        }
        for (id, entry) in &self.skills {
            SkillId::parse(id)?;
            Version::parse(&entry.version).map_err(|err| {
                EvalModesError::InvalidArgument(format!(
                    "lockfile entry `{id}` has invalid semver `{}`: {err}",
                    entry.version
                ))
            })?;
            SriSha512Verifier::parse_expected(&entry.integrity)?;
            if entry.resolved.trim().is_empty() {
                return Err(EvalModesError::InvalidArgument(format!(
                    "lockfile entry `{id}` has empty `resolved` route"
                )));
            }
        }
        Ok(())
    }

    /// Parse and validate `skills.lock.json` text.
    pub fn parse_json(text: &str) -> Result<Self, EvalModesError> {
        if text.len() > MAX_LOCKFILE_BYTES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "lockfile JSON ({} bytes) exceeds max {MAX_LOCKFILE_BYTES}",
                text.len()
            )));
        }
        let parsed: Self = serde_json::from_str(text).map_err(|err| {
            EvalModesError::Serialization(format!("invalid {SKILLS_LOCK_FILE}: {err}"))
        })?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Serialize this lockfile to deterministic pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, EvalModesError> {
        self.validate()?;
        let mut text = serde_json::to_string_pretty(self)
            .map_err(|err| EvalModesError::Serialization(err.to_string()))?;
        text.push('\n');
        Ok(text)
    }

    /// Read `skills.lock.json` beneath `root`; returns an empty lockfile when absent.
    pub fn read_from_confined(root: &ConfinedRoot) -> Result<Self, EvalModesError> {
        match root.read_file_bounded(SKILLS_LOCK_FILE, MAX_LOCKFILE_BYTES) {
            Ok(read) => {
                if read.truncated {
                    return Err(EvalModesError::CapacityExceeded(format!(
                        "`{SKILLS_LOCK_FILE}` exceeds max {MAX_LOCKFILE_BYTES} bytes"
                    )));
                }
                let text = std::str::from_utf8(&read.bytes).map_err(|err| {
                    EvalModesError::Serialization(format!(
                        "`{SKILLS_LOCK_FILE}` is not UTF-8: {err}"
                    ))
                })?;
                Self::parse_json(text)
            }
            Err(FsSafeError::NotFound { .. }) => Ok(Self::default()),
            Err(err) => Err(EvalModesError::FsSafe(err)),
        }
    }

    /// Atomically persist `skills.lock.json` beneath `root` (`CS-49`).
    pub fn write_to_confined(&self, root: &ConfinedRoot) -> Result<(), EvalModesError> {
        let json = self.to_json_pretty()?;
        root.write_file_atomic(SKILLS_LOCK_FILE, json.as_bytes(), true, true)?;
        Ok(())
    }
}

fn validate_scope(scope: &str) -> Result<(), EvalModesError> {
    let bytes = scope.as_bytes();
    let valid_len = (3..=32).contains(&bytes.len());
    let valid_first = bytes
        .first()
        .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit());
    let valid_rest = bytes
        .iter()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_');
    if !valid_len || !valid_first || !valid_rest {
        return Err(EvalModesError::InvalidArgument(format!(
            "invalid skill scope `{scope}`: expected [a-z0-9][a-z0-9_]{{2,31}}"
        )));
    }
    Ok(())
}

fn validate_skill_name(name: &str) -> Result<(), EvalModesError> {
    if name.is_empty()
        || name.len() > SKILL_NAME_MAX
        || name.starts_with('-')
        || name.ends_with('-')
        || name.contains("--")
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(EvalModesError::InvalidArgument(format!(
            "invalid skill name `{name}`: expected ASCII kebab-case 1..={SKILL_NAME_MAX} chars"
        )));
    }
    Ok(())
}
