//! Wire DTOs and semver range resolution for the Skillshare registry API.

use std::collections::BTreeMap;

use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};

use crate::{error::EvalModesError, skillshare::manifest::SkillId};

/// Public identity of a Skillshare account.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillUser {
    /// Current username.
    pub username: String,
    /// Deterministic avatar seed.
    #[serde(default)]
    pub avatar: String,
}

/// Single file entry listed in a [`SkillVersionManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillFile {
    /// Archive-relative POSIX path.
    pub path: String,
    /// File size in bytes.
    pub size: u64,
    /// Hex SHA-256 digest of the file payload.
    #[serde(default)]
    pub sha256: String,
    /// Whether the file carries Unix execute bits.
    #[serde(default)]
    pub executable: bool,
}

/// Summary metadata for one version inside a [`SkillPackument`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillVersionSummary {
    /// Exact semantic version string.
    pub version: String,
    /// Publication timestamp in Unix milliseconds.
    #[serde(default)]
    pub published_at: u64,
    /// Publisher account info.
    #[serde(default)]
    pub publisher: Option<SkillUser>,
    /// SRI `sha512-<base64>` digest of the tarball.
    pub integrity: String,
    /// Compressed tarball size in bytes.
    #[serde(default)]
    pub size: u64,
    /// Unpacked size in bytes.
    #[serde(default)]
    pub unpacked_size: u64,
    /// File count inside the archive.
    #[serde(default)]
    pub file_count: usize,
    /// Whether the version advertises scripts or executables.
    #[serde(default)]
    pub has_scripts: bool,
    /// Whether this version was yanked.
    #[serde(default)]
    pub yanked: bool,
    /// Optional deprecation notice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecated: Option<String>,
}

/// Full package document returned by `GET /api/v1/skills/@<scope>/<name>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillPackument {
    /// Registry scope without leading `@`.
    pub scope: String,
    /// Kebab-case package name.
    pub name: String,
    /// Package description.
    #[serde(default)]
    pub description: String,
    /// Discovery keywords.
    #[serde(default)]
    pub keywords: Vec<String>,
    /// Dist-tag map (e.g. `latest` -> `1.2.0`).
    #[serde(default)]
    pub dist_tags: BTreeMap<String, String>,
    /// Published versions keyed by exact semver string.
    #[serde(default)]
    pub versions: BTreeMap<String, SkillVersionSummary>,
}

/// Detailed version manifest returned by `GET /api/v1/skills/@<scope>/<name>/versions/<ver>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillVersionManifest {
    /// Registry scope without leading `@`.
    pub scope: String,
    /// Package name.
    pub name: String,
    /// Exact semantic version.
    pub version: String,
    /// Description from `SKILL.md`.
    #[serde(default)]
    pub description: String,
    /// SRI `sha512-<base64>` integrity digest.
    pub integrity: String,
    /// Whether the version ships executables or files under `scripts/`.
    #[serde(default)]
    pub has_scripts: bool,
    /// Whether this version is yanked.
    #[serde(default)]
    pub yanked: bool,
    /// Optional deprecation message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecated: Option<String>,
    /// Complete file listing for the version.
    #[serde(default)]
    pub files: Vec<SkillFile>,
}

/// Search hit returned by `GET /api/v1/search`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillSearchHit {
    /// Registry scope.
    pub scope: String,
    /// Package name.
    pub name: String,
    /// Description.
    #[serde(default)]
    pub description: String,
    /// Latest version string.
    pub version: String,
    /// Weekly download count.
    #[serde(default)]
    pub weekly_downloads: u64,
}

/// Search sort order accepted by `/api/v1/search`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillSearchSort {
    /// Rank by text relevance.
    Relevance,
    /// Rank by download volume.
    Downloads,
    /// Rank by most recently updated.
    Recent,
}

impl SkillSearchSort {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Relevance => "relevance",
            Self::Downloads => "downloads",
            Self::Recent => "recent",
        }
    }
}

/// Search response returned by `GET /api/v1/search`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillSearchResponse {
    /// Total matching packages.
    pub total: usize,
    /// 1-based page number.
    pub page: usize,
    /// Page size.
    pub per_page: usize,
    /// Hits on this page.
    #[serde(default)]
    pub hits: Vec<SkillSearchHit>,
}

/// Registry homepage summary returned by `GET /api/v1/home`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillHome {
    /// Recently published packages.
    #[serde(default)]
    pub recent: Vec<SkillSearchHit>,
    /// Popular packages.
    #[serde(default)]
    pub popular: Vec<SkillSearchHit>,
    /// Trending packages.
    #[serde(default)]
    pub trending: Vec<SkillSearchHit>,
}

/// Optional self-reported provenance attached on publish.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillReportedProvenance {
    /// Publishing client version string.
    pub omp_version: String,
    /// Optional remote repository URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_remote: Option<String>,
    /// Optional commit SHA.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
}

/// Options for [`super::SkillshareClient::publish`].
#[derive(Debug, Clone, Default)]
pub struct SkillPublishOptions {
    /// Optional dist-tag to update.
    pub tag: Option<String>,
    /// Optional reported provenance metadata.
    pub provenance: Option<SkillReportedProvenance>,
}

/// Publish response returned by `PUT /api/v1/skills/@<scope>/<name>/versions/<ver>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillPublishResponse {
    /// Registry scope.
    pub scope: String,
    /// Package name.
    pub name: String,
    /// Published version.
    pub version: String,
    /// Verified SRI `sha512-<base64>` integrity digest.
    pub integrity: String,
    /// Package URL.
    #[serde(default)]
    pub url: String,
    /// Dist-tags now pointing at this version.
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Resolution outcome produced by [`resolve_skill_version`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillResolution {
    /// Resolved exact semantic version.
    pub version: Version,
    /// Corresponding version summary from the packument.
    pub summary: SkillVersionSummary,
    /// Yanked or deprecation notices.
    pub warnings: Vec<String>,
}

/// Resolve an exact version, dist-tag, or semver range against a [`SkillPackument`].
pub fn resolve_skill_version(
    packument: &SkillPackument,
    request: &str,
) -> Result<SkillResolution, EvalModesError> {
    let id = SkillId::new(&packument.scope, &packument.name)?;
    let trimmed = request.trim();
    let stripped = trimmed.strip_prefix('v').unwrap_or(trimmed);

    let chosen_key = if let Ok(exact) = Version::parse(stripped) {
        let exact_str = exact.to_string();
        if !packument.versions.contains_key(&exact_str) {
            return Err(EvalModesError::InvalidState(format!(
                "{id}@{exact_str} does not exist in packument"
            )));
        }
        exact_str
    } else if let Some(tagged) = packument.dist_tags.get(trimmed) {
        tagged.clone()
    } else {
        let req = VersionReq::parse(trimmed).map_err(|err| {
            EvalModesError::InvalidArgument(format!(
                "invalid version range or unknown dist-tag `{trimmed}` for {id}: {err}"
            ))
        })?;
        let mut best: Option<(Version, String)> = None;
        for (ver_key, summary) in &packument.versions {
            if summary.yanked {
                continue;
            }
            let Ok(parsed) = Version::parse(ver_key) else {
                continue;
            };
            if !req.matches(&parsed) {
                continue;
            }
            if best.as_ref().is_none_or(|(cur, _)| parsed > *cur) {
                best = Some((parsed, ver_key.clone()));
            }
        }
        best.map(|(_, key)| key).ok_or_else(|| {
            EvalModesError::InvalidState(format!(
                "no non-yanked version of {id} matches `{trimmed}`"
            ))
        })?
    };

    let summary = packument
        .versions
        .get(&chosen_key)
        .cloned()
        .ok_or_else(|| {
            EvalModesError::InvalidState(format!(
                "{id}: dist-tag `{trimmed}` points to unknown version `{chosen_key}`"
            ))
        })?;
    let version = Version::parse(&chosen_key).map_err(|err| {
        EvalModesError::InvalidArgument(format!("invalid version `{chosen_key}`: {err}"))
    })?;

    let mut warnings = Vec::new();
    if summary.yanked {
        warnings.push(format!("{id}@{version} is yanked"));
    }
    if let Some(deprecated) = &summary.deprecated {
        warnings.push(format!("{id}@{version} is deprecated: {deprecated}"));
    }

    Ok(SkillResolution {
        version,
        summary,
        warnings,
    })
}
