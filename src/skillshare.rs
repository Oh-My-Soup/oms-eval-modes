//! Hardened Skillshare registry client, SRI SHA-512 verifier, confined `.tar.gz` installer,
//! and R16 executable script inspector (`R16`, `R19`, `R22`, `B5`).
//!
//! Security invariants:
//! - [`SkillshareClient`] validates every URL and DNS resolution fresh through [`SsrfGuard`] and
//!   dispatches strictly over [`oms_sdk::HttpCredentialBroker::execute_http_pinned`] with
//!   [`oms_contracts::RedirectPolicy::DenyAll`]. It NEVER falls back to unpinned `execute_http`.
//! - [`SriSha512Verifier`] checks constant-time `sha512-<base64>` integrity BEFORE decompression
//!   or disk extraction.
//! - [`SkillTarInstaller`] unpacks strictly beneath [`oms_platform_fs_safe::ConfinedRoot`],
//!   rejecting `..`, absolute paths, symlinks, hardlinks, devices, reserved metadata, and
//!   decompression bombs.
//! - [`SkillScriptInspection`] flags any executable bits, `scripts/` files, script extensions, or
//!   `#!` shebangs and gates installation on explicit [`oms_sdk::TrustedApprovalChannel`]
//!   approval (`R16`).

mod client;
mod installer;
mod integrity;
mod manifest;
mod scripts;
mod ssrf;
mod types;

pub use self::{
    client::{
        DEFAULT_MAX_JSON_BYTES, DEFAULT_MAX_TARBALL_BYTES, DEFAULT_SKILLS_REGISTRY_URL,
        DEFAULT_TIMEOUT_MS, MAX_TIMEOUT_MS, SkillshareClient, SkillshareClientConfig,
    },
    installer::{
        DEFAULT_MAX_COMPRESSED_BYTES, DEFAULT_MAX_COMPRESSION_RATIO, DEFAULT_MAX_ENTRIES,
        DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_PATH_BYTES, DEFAULT_MAX_PATH_DEPTH,
        DEFAULT_MAX_UNPACKED_BYTES, PackEntry, ScriptApprovalContext, SkillInstallOutcome,
        SkillTarInstaller, SkillTarLimits, pack_skill_tar_gz,
    },
    integrity::{SRI_SHA512_PREFIX, SriSha512Verifier},
    manifest::{
        MAX_LOCKFILE_BYTES, MAX_MANIFEST_BYTES, SKILL_NAME_MAX, SKILLS_LOCK_FILE,
        SKILLS_LOCK_VERSION, SKILLS_MANIFEST_FILE, STORE_INTEGRITY_FILE, SkillId, SkillLockEntry,
        SkillLockfile, SkillManifest, SkillSpec, parse_skill_spec,
    },
    scripts::{ScriptFlagReason, SkillScriptEntry, SkillScriptInspection},
    ssrf::{
        DEFAULT_DNS_TIMEOUT, DnsResolver, HARD_MAX_DNS_TIMEOUT, MAX_RESOLVED_ADDRS, SsrfGuard,
        SsrfPolicy, StaticDnsResolver, TokioDnsResolver, ValidatedEndpoint, validate_hostname,
        validate_ip,
    },
    types::{
        SkillFile, SkillHome, SkillPackument, SkillPublishOptions, SkillPublishResponse,
        SkillReportedProvenance, SkillResolution, SkillSearchHit, SkillSearchResponse,
        SkillSearchSort, SkillUser, SkillVersionManifest, SkillVersionSummary,
        resolve_skill_version,
    },
};
