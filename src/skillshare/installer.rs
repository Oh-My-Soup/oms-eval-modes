//! Hardened [`SkillTarInstaller`] performing pre-unpack SRI SHA-512 verification, zero-write
//! archive & decompression-bomb validation, `R16` script approval gating, and confined extraction
//! strictly through [`oms_platform_fs_safe::ConfinedRoot`] (`R16`, `R22`, `CS-37`, `CS-48`,
//! `CS-49`).

use std::{
    io::Write,
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

use flate2::{Compression, write::GzEncoder};
use oms_contracts::{ApprovalDecision, AuthorizationBinding, ResourceHandleId};
use oms_platform_fs_safe::{
    ConfinedRoot, EntryKind, ExtractLimits, FsSafeError, TarEntryMeta, extract_tar_gz_confined,
    inspect_tar_gz_entries_bounded,
};
use oms_platform_user::private;
use oms_sdk::TrustedApprovalChannel;
use semver::Version;
use serde::{Deserialize, Serialize};

use crate::{
    error::EvalModesError,
    redaction::EvalRedactor,
    skillshare::{
        integrity::SriSha512Verifier,
        manifest::{STORE_INTEGRITY_FILE, SkillId},
        scripts::{InspectedTarFile, SkillScriptInspection},
    },
};

/// Default compressed `.tar.gz` byte limit matching Skillshare registry limits (5 MiB, `CS-37`).
pub const DEFAULT_MAX_COMPRESSED_BYTES: usize = 5 * 1024 * 1024;

/// Default total unpacked regular-file byte limit (20 MiB, `CS-37`).
pub const DEFAULT_MAX_UNPACKED_BYTES: u64 = 20 * 1024 * 1024;

/// Default maximum entry count per Skillshare tarball (1,000 files, `CS-37`).
pub const DEFAULT_MAX_ENTRIES: usize = 1_000;

/// Default maximum single regular-file byte size (10 MiB, `CS-37`).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;

/// Default maximum directory nesting depth (`CS-37`).
pub const DEFAULT_MAX_PATH_DEPTH: usize = 16;

/// Default maximum archive-relative path byte length (255 bytes, matching POSIX ustar).
pub const DEFAULT_MAX_PATH_BYTES: usize = 255;

/// Default maximum unpacked-to-compressed inflation ratio beyond the 64 KiB small-archive floor.
pub const DEFAULT_MAX_COMPRESSION_RATIO: u64 = 100;

/// Minimum decompressed allowance for tiny archives whose tar headers compress tightly.
const SMALL_ARCHIVE_DECOMPRESSED_FLOOR: u64 = 64 * 1024;

/// Monotonic staging suffix counter avoiding collisions between concurrent installs (`CS-21`).
static STAGING_SEQ: AtomicU64 = AtomicU64::new(1);

/// Bounded archive and decompression-bomb limits enforced by [`SkillTarInstaller`] (`CS-37`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillTarLimits {
    /// Maximum compressed `.tar.gz` size accepted prior to decompression.
    pub max_compressed_bytes: usize,
    /// Maximum cumulative unpacked file payload bytes across the archive.
    pub max_unpacked_bytes: u64,
    /// Maximum tar entry count (files + directories).
    pub max_entries: usize,
    /// Maximum single regular-file payload size.
    pub max_file_bytes: u64,
    /// Maximum relative path nesting depth.
    pub max_path_depth: usize,
    /// Maximum UTF-8 byte length of any archive-relative path.
    pub max_path_bytes: usize,
    /// Maximum unpacked-to-compressed ratio permitted above 64 KiB (decompression bomb defense).
    pub max_compression_ratio: u64,
}

impl Default for SkillTarLimits {
    fn default() -> Self {
        Self {
            max_compressed_bytes: DEFAULT_MAX_COMPRESSED_BYTES,
            max_unpacked_bytes: DEFAULT_MAX_UNPACKED_BYTES,
            max_entries: DEFAULT_MAX_ENTRIES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_path_depth: DEFAULT_MAX_PATH_DEPTH,
            max_path_bytes: DEFAULT_MAX_PATH_BYTES,
            max_compression_ratio: DEFAULT_MAX_COMPRESSION_RATIO,
        }
    }
}

impl SkillTarLimits {
    fn to_extract_limits(&self, allow_executable_files: bool) -> ExtractLimits {
        ExtractLimits {
            max_entries: self.max_entries,
            max_file_bytes: self.max_file_bytes,
            max_total_bytes: self.max_unpacked_bytes,
            max_path_depth: self.max_path_depth,
            max_path_bytes: self.max_path_bytes,
            allow_executable_files,
            extra_reserved_names: vec![STORE_INTEGRITY_FILE.to_owned()],
        }
    }

    fn max_decompressed_stream_bytes(&self, compressed_len: usize) -> u64 {
        let header_overhead = (self.max_entries as u64)
            .saturating_mul(2048)
            .saturating_add(65_536);
        let absolute_cap = self.max_unpacked_bytes.saturating_add(header_overhead);
        let ratio_cap = (compressed_len as u64)
            .saturating_mul(self.max_compression_ratio.max(1))
            .max(SMALL_ARCHIVE_DECOMPRESSED_FLOOR);
        absolute_cap.min(ratio_cap)
    }
}

/// Summary of a verified, confined Skillshare tarball installation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillInstallOutcome {
    /// Scoped package identifier (`@scope/name`).
    pub package_id: String,
    /// Installed exact semantic version.
    pub version: String,
    /// Verified SRI `sha512-<base64>` digest.
    pub integrity: String,
    /// Store-relative installation directory (`@scope/name/version`).
    pub store_rel_path: String,
    /// Number of regular files extracted.
    pub files_extracted: usize,
    /// Total unpacked regular-file bytes written.
    pub total_bytes_extracted: u64,
    /// Script inspection report produced prior to extraction.
    pub script_inspection: SkillScriptInspection,
    /// Explicit `R16` approval decision when scripts were present and approved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r16_approval: Option<ApprovalDecision>,
}

/// Optional explicit `R16` operator approval context for installing skills that ship scripts.
pub struct ScriptApprovalContext<'ctx> {
    /// Trusted operator approval UI channel (`R16`).
    pub channel: &'ctx dyn TrustedApprovalChannel,
    /// TOCTOU-free authorization binding tuple for this installation.
    pub binding: AuthorizationBinding,
    /// Opaque resource handle identifying the skill store root.
    pub store_root_handle: ResourceHandleId,
}

/// Confined Skillshare `.tar.gz` installer verifying SRI SHA-512 BEFORE unpacking, rejecting
/// hostile archives (`..`, absolute paths, symlinks, hardlinks, devices, bombs), enforcing `R16`
/// script approval, and extracting strictly beneath [`ConfinedRoot`].
#[derive(Debug)]
pub struct SkillTarInstaller {
    store_root_path: PathBuf,
    store_root: ConfinedRoot,
    limits: SkillTarLimits,
    redactor: EvalRedactor,
}

impl SkillTarInstaller {
    /// Open a [`SkillTarInstaller`] confined beneath `store_root`.
    pub fn open(store_root: &Path, limits: SkillTarLimits) -> Result<Self, EvalModesError> {
        private::create_dir_all(store_root)
            .map_err(|err| EvalModesError::io("create skillshare store root", err))?;
        let canonical_root = oms_platform_user::canonicalize(store_root)
            .map_err(|err| EvalModesError::io("canonicalize skillshare store root", err))?;
        let confined = ConfinedRoot::open(&canonical_root)?;
        Ok(Self {
            store_root_path: canonical_root,
            store_root: confined,
            limits,
            redactor: EvalRedactor::default(),
        })
    }

    /// Attach a custom [`EvalRedactor`] for approval summary and diagnostic scrubbing.
    pub fn with_redactor(mut self, redactor: EvalRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Borrow the active [`SkillTarLimits`].
    pub const fn limits(&self) -> &SkillTarLimits {
        &self.limits
    }

    /// Read the verified `.skillshare-integrity` marker for an installed version, if present.
    pub fn read_stored_integrity(
        &self,
        package: &SkillId,
        version: &Version,
    ) -> Result<Option<String>, EvalModesError> {
        let rel = format!("{}/{STORE_INTEGRITY_FILE}", package.store_rel_dir(version)?);
        match self.store_root.read_file_bounded(&rel, 512) {
            Ok(read) => {
                if read.truncated {
                    return Err(EvalModesError::CapacityExceeded(format!(
                        "integrity marker `{rel}` exceeds 512 bytes"
                    )));
                }
                let text = std::str::from_utf8(&read.bytes)
                    .map_err(|err| EvalModesError::Serialization(err.to_string()))?;
                Ok(Some(text.trim().to_owned()))
            }
            Err(FsSafeError::NotFound { .. } | FsSafeError::NotADirectory { .. }) => Ok(None),
            Err(err) => Err(EvalModesError::FsSafe(err)),
        }
    }

    /// Verify, inspect, approve (if scripts are present), and extract `tar_gz_bytes` into the
    /// confined skill store.
    ///
    /// Security pipeline executed in strict fail-closed order:
    /// 1. Constant-time [`SriSha512Verifier::verify`] BEFORE decompression or disk I/O.
    /// 2. Compressed byte cap check (`max_compressed_bytes`).
    /// 3. Zero-write two-pass validation via [`inspect_tar_gz_entries_bounded`] + compression-ratio
    ///    bomb check + mandatory root `SKILL.md` check.
    /// 4. Zero-write [`SkillScriptInspection::inspect_tar_gz`] scanning executable bits,
    ///    `scripts/`, script extensions, and `#!` shebangs.
    /// 5. Explicit `R16` [`TrustedApprovalChannel`] approval if `requires_r16_approval == true`
    ///    (fails closed BEFORE creating any directory or file on disk).
    /// 6. Confined extraction via [`extract_tar_gz_confined`] into a private staging directory
    ///    followed by atomic `.skillshare-integrity` write and directory publish.
    pub async fn install_tarball(
        &self,
        package: &SkillId,
        version: &Version,
        tar_gz_bytes: &[u8],
        expected_sri: &str,
        approval_ctx: Option<ScriptApprovalContext<'_>>,
    ) -> Result<SkillInstallOutcome, EvalModesError> {
        // 1. Pre-unpack constant-time SRI SHA-512 verification (zero decompression on mismatch!).
        let verified_sri = SriSha512Verifier::verify(tar_gz_bytes, expected_sri)?;

        // 2. Enforce compressed payload size limit before touching gzip decoder.
        if tar_gz_bytes.is_empty() {
            return Err(EvalModesError::UnsafeArchive {
                reason: "empty skill tarball".to_owned(),
            });
        }
        if tar_gz_bytes.len() > self.limits.max_compressed_bytes {
            return Err(EvalModesError::CapacityExceeded(format!(
                "compressed tarball ({} bytes) exceeds max {} bytes",
                tar_gz_bytes.len(),
                self.limits.max_compressed_bytes
            )));
        }

        // 3. Zero-write bounded archive validation (zip-slip, absolute paths, symlinks, hardlinks,
        //    devices, reserved metadata, case collisions, total/file/entry caps, gzip bomb).
        let inspect_limits = self.limits.to_extract_limits(false);
        let entries =
            inspect_tar_gz_entries_bounded(tar_gz_bytes, &inspect_limits).map_err(|err| {
                EvalModesError::UnsafeArchive {
                    reason: err.to_string(),
                }
            })?;

        let total_unpacked: u64 = entries
            .iter()
            .filter(|entry| !entry.is_dir)
            .fold(0u64, |acc, entry| acc.saturating_add(entry.size_bytes));
        let max_stream_bytes = self
            .limits
            .max_decompressed_stream_bytes(tar_gz_bytes.len());
        if total_unpacked > max_stream_bytes {
            return Err(EvalModesError::UnsafeArchive {
                reason: format!(
                    "decompression bomb rejected: unpacked payload ({total_unpacked} bytes) exceeds ratio cap ({max_stream_bytes} bytes)"
                ),
            });
        }

        let has_skill_md = entries
            .iter()
            .any(|entry| !entry.is_dir && entry.normalized_rel_path == "SKILL.md");
        if !has_skill_md {
            return Err(EvalModesError::UnsafeArchive {
                reason: format!("{package}@{version} archive is missing required root `SKILL.md`"),
            });
        }

        // 4. Zero-write executable script inspection (enforces ratio-capped decompressed stream
        //    ceiling through EOF and cross-checks exact parser agreement against Pass 1).
        let pkg_id_str = package.canonical();
        let ver_str = version.to_string();
        let (inspection, inspected_files) = SkillScriptInspection::inspect_tar_gz_with_files(
            &pkg_id_str,
            &ver_str,
            tar_gz_bytes,
            max_stream_bytes,
        )?;
        verify_tar_inspection_agreement(&entries, &inspected_files)?;

        // 5. Explicit R16 approval gate BEFORE any filesystem mutation.
        let r16_approval = if inspection.requires_r16_approval {
            let scripts: Vec<String> = inspection
                .flagged_files
                .iter()
                .map(|entry| entry.path.clone())
                .collect();
            let Some(ctx) = approval_ctx else {
                return Err(EvalModesError::ScriptApprovalRequired {
                    package_id: format!("{pkg_id_str}@{ver_str}"),
                    scripts,
                });
            };
            let req = inspection.build_r16_approval_request(
                ctx.binding,
                ctx.store_root_handle,
                &self.redactor,
            );
            Some(inspection.verify_r16_approval(ctx.channel, req).await?)
        } else {
            None
        };

        // 6. Verify store parent hierarchy has no symlinks and extract strictly via ConfinedRoot.
        let store_rel = package.store_rel_dir(version)?;
        let scope_dir_name = format!("@{}", package.scope());
        let name_dir_rel = format!("{scope_dir_name}/{}", package.name());
        self.verify_no_symlink_prefix(&scope_dir_name)?;
        self.verify_no_symlink_prefix(&name_dir_rel)?;
        self.verify_no_symlink_prefix(&store_rel)?;

        let pkg_parent_dir = self
            .store_root_path
            .join(&scope_dir_name)
            .join(package.name());
        private::create_dir_all(&pkg_parent_dir)
            .map_err(|err| EvalModesError::io("create skill package parent dir", err))?;

        let target_dir = pkg_parent_dir.join(&ver_str);
        if self.read_stored_integrity(package, version)?.as_deref() == Some(verified_sri.as_str()) {
            let file_count = entries.iter().filter(|entry| !entry.is_dir).count();
            return Ok(SkillInstallOutcome {
                package_id: pkg_id_str,
                version: ver_str,
                integrity: verified_sri,
                store_rel_path: store_rel,
                files_extracted: file_count,
                total_bytes_extracted: total_unpacked,
                script_inspection: inspection,
                r16_approval,
            });
        }

        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let staging_dir =
            pkg_parent_dir.join(format!(".staging-{ver_str}-{}-{seq}", process::id()));

        let extract_limits = self
            .limits
            .to_extract_limits(inspection.requires_r16_approval);
        let report = match extract_tar_gz_confined(tar_gz_bytes, &staging_dir, extract_limits) {
            Ok(rep) => rep,
            Err(err) => {
                cleanup_dir_best_effort(&staging_dir);
                return Err(EvalModesError::UnsafeArchive {
                    reason: err.to_string(),
                });
            }
        };

        // Write `.skillshare-integrity` atomically inside the confined staging root, then drop
        // the directory handle before renaming (Windows compatibility, CS-49).
        let marker_result = (|| -> Result<(), EvalModesError> {
            let staging_root = ConfinedRoot::open(&staging_dir)?;
            let marker = format!("{verified_sri}\n");
            staging_root.write_file_atomic(STORE_INTEGRITY_FILE, marker.as_bytes(), false, true)?;
            Ok(())
        })();
        if let Err(err) = marker_result {
            cleanup_dir_best_effort(&staging_dir);
            return Err(err);
        }

        if target_dir.exists() {
            if let Err(err) = std::fs::remove_dir_all(&target_dir) {
                cleanup_dir_best_effort(&staging_dir);
                return Err(EvalModesError::io(
                    "remove stale unverified skill version dir",
                    err,
                ));
            }
        }
        if let Err(err) = oms_platform_user::rename(&staging_dir, &target_dir) {
            cleanup_dir_best_effort(&staging_dir);
            return Err(EvalModesError::io(
                "publish verified skill version dir",
                err,
            ));
        }

        Ok(SkillInstallOutcome {
            package_id: pkg_id_str,
            version: ver_str,
            integrity: verified_sri,
            store_rel_path: store_rel,
            files_extracted: report.files_extracted,
            total_bytes_extracted: report.total_bytes_extracted,
            script_inspection: inspection,
            r16_approval,
        })
    }

    fn verify_no_symlink_prefix(&self, rel: &str) -> Result<(), EvalModesError> {
        match self.store_root.stat_entry(rel) {
            Ok(info) if info.kind == EntryKind::Symlink => Err(EvalModesError::UnsafeArchive {
                reason: format!("store path `{rel}` is a symlink and cannot be trusted"),
            }),
            Ok(_) | Err(FsSafeError::NotFound { .. }) => Ok(()),
            Err(err) => Err(EvalModesError::FsSafe(err)),
        }
    }
}

/// Deterministic tar entry specification for [`pack_skill_tar_gz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackEntry {
    /// Normalized relative POSIX path (no leading `/`, no `..`, no `\`).
    pub path: String,
    /// Raw file content bytes.
    pub content: Vec<u8>,
    /// Whether the file carries Unix execute bits (`0o755` vs `0o644`).
    pub executable: bool,
}

/// Deterministically pack regular files into a gzipped POSIX USTAR `.tar.gz` archive and compute
/// its canonical SRI `sha512-<base64>` digest.
pub fn pack_skill_tar_gz(entries: &[PackEntry]) -> Result<(Vec<u8>, String), EvalModesError> {
    let mut sorted = entries.to_vec();
    sorted.sort_by(|left, right| left.path.as_bytes().cmp(right.path.as_bytes()));

    let mut tar_bytes = Vec::new();
    for entry in &sorted {
        append_ustar_file(
            &mut tar_bytes,
            &entry.path,
            &entry.content,
            entry.executable,
        )?;
    }
    // Two 512-byte zero blocks terminate a POSIX tar archive.
    tar_bytes.extend_from_slice(&[0u8; 1024]);

    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(&tar_bytes)
        .map_err(|err| EvalModesError::io("compress skill tarball", err))?;
    let mut tgz = encoder
        .finish()
        .map_err(|err| EvalModesError::io("finalize skill tarball gzip", err))?;
    // Pin RFC 1952 gzip OS header byte (offset 9) to 255 ("unknown") for deterministic digests.
    if let Some(os_byte) = tgz.get_mut(9) {
        *os_byte = 255;
    }
    let sri = SriSha512Verifier::compute(&tgz);
    Ok((tgz, sri))
}

fn append_ustar_file(
    out: &mut Vec<u8>,
    rel_path: &str,
    content: &[u8],
    executable: bool,
) -> Result<(), EvalModesError> {
    let path_bytes = rel_path.as_bytes();
    if path_bytes.is_empty() || path_bytes.len() > 255 {
        return Err(EvalModesError::InvalidArgument(format!(
            "tar path `{rel_path}` must be 1..=255 bytes"
        )));
    }
    let (prefix, name) = split_ustar_path(path_bytes, rel_path)?;
    let mut header = [0u8; 512];
    if let Some(dest) = header.get_mut(..name.len()) {
        dest.copy_from_slice(name);
    }
    write_octal_field(&mut header, 100, 8, if executable { 0o755 } else { 0o644 })?;
    write_octal_field(&mut header, 108, 8, 0)?;
    write_octal_field(&mut header, 116, 8, 0)?;
    write_octal_field(&mut header, 124, 12, content.len() as u64)?;
    write_octal_field(&mut header, 136, 12, 0)?;
    if let Some(slot) = header.get_mut(156) {
        *slot = b'0';
    }
    if let Some(magic) = header.get_mut(257..263) {
        magic.copy_from_slice(b"ustar\0");
    }
    if let Some(ver) = header.get_mut(263..265) {
        ver.copy_from_slice(b"00");
    }
    if let Some(dest) = header.get_mut(345..345usize.saturating_add(prefix.len())) {
        dest.copy_from_slice(prefix);
    }
    // Compute header checksum with checksum field filled by ASCII spaces.
    if let Some(chk) = header.get_mut(148..156) {
        chk.fill(b' ');
    }
    let sum: u64 = header
        .iter()
        .fold(0u64, |acc, &byte| acc.saturating_add(u64::from(byte)));
    let chk_text = format!("{sum:06o}\0 ");
    if let Some(chk) = header.get_mut(148..156) {
        chk.copy_from_slice(chk_text.as_bytes());
    }

    out.extend_from_slice(&header);
    out.extend_from_slice(content);
    let remainder = content.len() % 512;
    if remainder != 0 {
        let pad = 512usize.saturating_sub(remainder);
        out.extend(std::iter::repeat_n(0u8, pad));
    }
    Ok(())
}

fn split_ustar_path<'a>(
    bytes: &'a [u8],
    raw: &str,
) -> Result<(&'a [u8], &'a [u8]), EvalModesError> {
    if bytes.len() <= 100 {
        return Ok((&[], bytes));
    }
    let min_slash = bytes.len().saturating_sub(101);
    let max_slash = 155usize.min(bytes.len().saturating_sub(1));
    for slash in min_slash..=max_slash {
        if slash > 0 && bytes.get(slash) == Some(&b'/') {
            let prefix = bytes.get(..slash).unwrap_or_default();
            let name = bytes.get(slash.saturating_add(1)..).unwrap_or_default();
            if prefix.len() <= 155 && name.len() <= 100 {
                return Ok((prefix, name));
            }
        }
    }
    Err(EvalModesError::InvalidArgument(format!(
        "path `{raw}` cannot be split into POSIX ustar prefix/name fields"
    )))
}

fn write_octal_field(
    header: &mut [u8; 512],
    offset: usize,
    width: usize,
    value: u64,
) -> Result<(), EvalModesError> {
    let digit_width = width.saturating_sub(1);
    let formatted = format!("{value:0digit_width$o}");
    if formatted.len() > digit_width {
        return Err(EvalModesError::InvalidArgument(format!(
            "tar octal value {value} exceeds {digit_width} digits"
        )));
    }
    let end = offset.saturating_add(digit_width);
    if let Some(dest) = header.get_mut(offset..end) {
        dest.copy_from_slice(formatted.as_bytes());
    }
    if let Some(nul) = header.get_mut(end) {
        *nul = 0;
    }
    Ok(())
}

fn verify_tar_inspection_agreement(
    entries: &[TarEntryMeta],
    inspected_files: &[InspectedTarFile],
) -> Result<(), EvalModesError> {
    let expected_files: Vec<(&str, u64)> = entries
        .iter()
        .filter(|entry| !entry.is_dir)
        .map(|entry| (entry.raw_path.as_str(), entry.size_bytes))
        .collect();
    if expected_files.len() != inspected_files.len() {
        return Err(EvalModesError::UnsafeArchive {
            reason: format!(
                "tar parser disagreement: entry validator observed {} file(s) while script inspector observed {}",
                expected_files.len(),
                inspected_files.len()
            ),
        });
    }
    for (expected, observed) in expected_files.iter().zip(inspected_files.iter()) {
        if expected.0 != observed.raw_path || expected.1 != observed.size_bytes {
            return Err(EvalModesError::UnsafeArchive {
                reason: format!(
                    "tar parser disagreement on entry `{}` vs `{}`",
                    expected.0, observed.raw_path
                ),
            });
        }
    }
    Ok(())
}

fn cleanup_dir_best_effort(dir: &Path) {
    if let Err(_err) = std::fs::remove_dir_all(dir) {}
}
