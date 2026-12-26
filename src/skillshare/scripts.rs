//! Zero-write executable script inspection and `R16` explicit approval gating for Skillshare
//! packages (`R16`, `R22`, `CS-37`).

use std::{
    io::{self, Read},
    mem,
};

use flate2::read::GzDecoder;
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ApprovalSeverity, AuthorizationBinding, CapabilitySpec,
    ResourceHandleId, SpeculationClass,
};
use oms_sdk::TrustedApprovalChannel;
use serde::{Deserialize, Serialize};

use crate::{error::EvalModesError, redaction::EvalRedactor};

const TAR_BLOCK_SIZE: usize = 512;
const MAX_PAX_BYTES: u64 = 64 * 1024;
const MAX_SCRIPT_INSPECT_ENTRIES: usize = 4_096;
const PAX_SPARSE_PREFIX: &str = "GNU.sparse.";

/// Regular file entry observed during zero-write script inspection, used to cross-check parser
/// agreement with `oms_platform_fs_safe::inspect_tar_gz_entries_bounded`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InspectedTarFile {
    /// Raw archive path resolved after per-entry PAX / GNU `LongName` overrides.
    pub(crate) raw_path: String,
    /// Uncompressed file payload size in bytes.
    pub(crate) size_bytes: u64,
}

/// Known script and native executable filename extensions flagged for `R16` review.
const EXECUTABLE_EXTENSIONS: &[&str] = &[
    "sh", "bash", "zsh", "fish", "ksh", "csh", "py", "pyw", "rb", "pl", "pm", "php", "js", "mjs",
    "cjs", "ts", "mts", "cts", "ps1", "psm1", "bat", "cmd", "vbs", "wsf", "awk", "lua", "exe",
    "dll", "so", "dylib", "wasm", "com", "msi",
];

/// Reason why a file inside a Skillshare tarball was flagged as an executable script.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptFlagReason {
    /// Tar header declares at least one Unix execute bit (`mode & 0o111 != 0`).
    ExecutableBit,
    /// File resides beneath `scripts/` (case-insensitive prefix).
    UnderScriptsDirectory,
    /// File carries a recognized script or binary executable extension.
    ScriptFileExtension,
    /// File payload begins with a POSIX `#!` shebang interpreter line.
    ShebangHeader,
}

/// Single flagged executable or script file detected inside a Skillshare package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillScriptEntry {
    /// Validated archive-relative POSIX path.
    pub path: String,
    /// Uncompressed file payload size in bytes.
    pub size_bytes: u64,
    /// All reasons this entry was flagged for explicit `R16` operator approval.
    pub reasons: Vec<ScriptFlagReason>,
}

/// Result of inspecting a validated Skillshare `.tar.gz` for executable scripts prior to disk
/// extraction (`R16`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillScriptInspection {
    /// Scoped package identifier (`@scope/name`).
    pub package_id: String,
    /// Package semantic version.
    pub version: String,
    /// `true` whenever at least one script or executable file was detected (`R16` gate).
    pub requires_r16_approval: bool,
    /// Flagged files in deterministic sorted order.
    pub flagged_files: Vec<SkillScriptEntry>,
    /// Total regular files inspected inside the archive.
    pub total_files_inspected: usize,
}

impl SkillScriptInspection {
    /// Inspect a `.tar.gz` stream strictly in memory (zero disk writes) within
    /// `max_decompressed_bytes` to identify every executable or script entry (`R16`).
    ///
    /// Enforces header checksums, strict per-entry PAX / GNU `LongName` scoping (no header leak
    /// across entries), forbidden global PAX overrides, non-empty link target / sparse rejection,
    /// and full gzip EOF draining under `max_decompressed_bytes`.
    pub fn inspect_tar_gz(
        package_id: &str,
        version: &str,
        tar_gz_bytes: &[u8],
        max_decompressed_bytes: u64,
    ) -> Result<Self, EvalModesError> {
        let (inspection, _) = Self::inspect_tar_gz_with_files(
            package_id,
            version,
            tar_gz_bytes,
            max_decompressed_bytes,
        )?;
        Ok(inspection)
    }

    /// Inspect a `.tar.gz` stream strictly in memory and return both the [`SkillScriptInspection`]
    /// and the ordered list of regular files observed for cross-checking against
    /// `oms_platform_fs_safe::inspect_tar_gz_entries_bounded`.
    pub(crate) fn inspect_tar_gz_with_files(
        package_id: &str,
        version: &str,
        tar_gz_bytes: &[u8],
        max_decompressed_bytes: u64,
    ) -> Result<(Self, Vec<InspectedTarFile>), EvalModesError> {
        if tar_gz_bytes.is_empty() {
            return Err(EvalModesError::UnsafeArchive {
                reason: "empty tar.gz input".to_owned(),
            });
        }

        let mut stream = BoundedDecompressReader::new(tar_gz_bytes, max_decompressed_bytes);
        let mut flagged_files = Vec::new();
        let mut inspected_files = Vec::new();
        let mut extended = ExtendedHeaders::default();
        let mut seen_entries = 0usize;

        while let Some(block) = read_tar_header_block(&mut stream)? {
            seen_entries = seen_entries.saturating_add(1);
            if seen_entries > MAX_SCRIPT_INSPECT_ENTRIES {
                return Err(EvalModesError::UnsafeArchive {
                    reason: format!(
                        "tar stream exceeded max {MAX_SCRIPT_INSPECT_ENTRIES} inspected headers"
                    ),
                });
            }

            verify_tar_header_checksum(&block)?;
            let typeflag = block.get(156).copied().unwrap_or(0);
            let header_size = parse_tar_number(&block, 124, 12)?;
            let mode = parse_tar_number(&block, 100, 8)?;
            let header_path = decode_ustar_path(&block)?;
            let has_header_link =
                !read_c_string(block.get(157..257).unwrap_or_default())?.is_empty();

            match typeflag {
                b'x' => {
                    if extended.pax.is_some() {
                        return Err(EvalModesError::UnsafeArchive {
                            reason: "consecutive PAX 'x' headers without target entry".to_owned(),
                        });
                    }
                    if header_size > MAX_PAX_BYTES {
                        return Err(EvalModesError::UnsafeArchive {
                            reason: format!("PAX header size {header_size} exceeds cap"),
                        });
                    }
                    let data = read_padded_bytes(&mut stream, header_size)?;
                    extended.pax = Some(PaxOverrides::parse(&data)?);
                }
                b'g' => {
                    if header_size > MAX_PAX_BYTES {
                        return Err(EvalModesError::UnsafeArchive {
                            reason: format!("global PAX header size {header_size} exceeds cap"),
                        });
                    }
                    let data = read_padded_bytes(&mut stream, header_size)?;
                    validate_global_pax(&data)?;
                }
                b'L' => {
                    if extended.gnu_name.is_some() {
                        return Err(EvalModesError::UnsafeArchive {
                            reason: "consecutive GNU LongName 'L' headers".to_owned(),
                        });
                    }
                    if header_size > MAX_PAX_BYTES {
                        return Err(EvalModesError::UnsafeArchive {
                            reason: format!("GNU LongName size {header_size} exceeds cap"),
                        });
                    }
                    let mut data = read_padded_bytes(&mut stream, header_size)?;
                    if data.last() == Some(&0) {
                        data.pop();
                    }
                    let name =
                        String::from_utf8(data).map_err(|_| EvalModesError::UnsafeArchive {
                            reason: "GNU LongName path is not valid UTF-8".to_owned(),
                        })?;
                    extended.gnu_name = Some(name);
                }
                b'5' => {
                    // Unconditionally consume and clear all per-entry extended headers.
                    let entry_ext = mem::take(&mut extended);
                    let (raw_path, pax) = entry_ext.resolve(header_path);
                    reject_link_or_sparse(&raw_path, has_header_link, &pax)?;
                    let size = pax.size.unwrap_or(header_size);
                    if size != 0 {
                        return Err(EvalModesError::UnsafeArchive {
                            reason: format!(
                                "directory entry `{raw_path}` has non-zero payload size {size}"
                            ),
                        });
                    }
                }
                b'0' | b'\0' => {
                    // Unconditionally consume and clear all per-entry extended headers so a PAX
                    // override can never leave a GNU LongName behind for the next entry.
                    let entry_ext = mem::take(&mut extended);
                    let (raw_path, pax) = entry_ext.resolve(header_path);
                    reject_link_or_sparse(&raw_path, has_header_link, &pax)?;
                    let size = pax.size.unwrap_or(header_size);
                    let normalized = normalize_archive_rel_path(&raw_path);
                    let prefix = read_prefix_and_skip(&mut stream, size)?;

                    inspected_files.push(InspectedTarFile {
                        raw_path,
                        size_bytes: size,
                    });
                    let reasons = classify_script_reasons(&normalized, mode, &prefix);
                    if !reasons.is_empty() {
                        flagged_files.push(SkillScriptEntry {
                            path: normalized,
                            size_bytes: size,
                            reasons,
                        });
                    }
                }
                other => {
                    return Err(EvalModesError::UnsafeArchive {
                        reason: format!(
                            "unsupported tar entry typeflag 0x{other:02x} during script inspection"
                        ),
                    });
                }
            }
        }

        if !extended.is_empty() {
            return Err(EvalModesError::UnsafeArchive {
                reason: "dangling extended tar header at end of archive".to_owned(),
            });
        }

        // Drain all remaining bytes through EOF under `max_decompressed_bytes` to verify gzip
        // trailer integrity and catch trailing zero-bombs after the archive end marker.
        stream.drain_to_eof()?;

        flagged_files.sort_by(|left, right| left.path.cmp(&right.path));
        let requires_r16_approval = !flagged_files.is_empty();
        let total_files_inspected = inspected_files.len();
        Ok((
            Self {
                package_id: package_id.to_owned(),
                version: version.to_owned(),
                requires_r16_approval,
                flagged_files,
                total_files_inspected,
            },
            inspected_files,
        ))
    }

    /// Render a redacted, terminal-sanitized summary listing every flagged script file.
    pub fn format_approval_summary(&self, redactor: &EvalRedactor) -> String {
        let mut lines = vec![format!(
            "Skill {}@{} contains {} executable/script file(s) requiring explicit R16 approval:",
            redactor.redact_and_sanitize_text(&self.package_id),
            redactor.redact_and_sanitize_text(&self.version),
            self.flagged_files.len()
        )];
        for entry in &self.flagged_files {
            let reason_tags: Vec<&str> = entry
                .reasons
                .iter()
                .map(|reason| match reason {
                    ScriptFlagReason::ExecutableBit => "executable_bit",
                    ScriptFlagReason::UnderScriptsDirectory => "scripts_dir",
                    ScriptFlagReason::ScriptFileExtension => "script_ext",
                    ScriptFlagReason::ShebangHeader => "shebang",
                })
                .collect();
            lines.push(format!(
                "  - {} ({} bytes; {})",
                redactor.redact_and_sanitize_text(&entry.path),
                entry.size_bytes,
                reason_tags.join(", ")
            ));
        }
        lines.join("\n")
    }

    /// Construct a typed [`ApprovalRequest`] destined exclusively for [`TrustedApprovalChannel`]
    /// (`R16`).
    pub fn build_r16_approval_request(
        &self,
        binding: AuthorizationBinding,
        store_root_handle: ResourceHandleId,
        redactor: &EvalRedactor,
    ) -> ApprovalRequest {
        let total_script_bytes: u64 = self
            .flagged_files
            .iter()
            .fold(0u64, |acc, item| acc.saturating_add(item.size_bytes));
        ApprovalRequest {
            approval_id: format!(
                "skillshare-scripts:{}:{}:{}",
                self.package_id,
                self.version,
                binding
                    .finalized_op_digest
                    .as_hex()
                    .get(..12)
                    .unwrap_or("0")
            ),
            severity: ApprovalSeverity::High,
            summary: self.format_approval_summary(redactor),
            requested_capabilities: vec![CapabilitySpec::FsWrite {
                root_handle: store_root_handle,
                subpath: None,
                max_write_bytes: Some(total_script_bytes),
            }],
            binding,
            speculation_class: SpeculationClass::None,
        }
    }

    /// Request and verify explicit `R16` operator approval through `channel` before unpacking a
    /// script-bearing skill.
    ///
    /// Fails closed on channel error, [`ApprovalDecision::Denied`], or any mismatched
    /// [`AuthorizationBinding`].
    pub async fn verify_r16_approval(
        &self,
        channel: &dyn TrustedApprovalChannel,
        request: ApprovalRequest,
    ) -> Result<ApprovalDecision, EvalModesError> {
        let expected_binding = request.binding.clone();
        let decision = channel.request_approval(request).await?;
        let scripts: Vec<String> = self
            .flagged_files
            .iter()
            .map(|entry| entry.path.clone())
            .collect();
        let pkg_label = format!("{}@{}", self.package_id, self.version);

        match &decision {
            ApprovalDecision::ApprovedOnce { binding, .. }
            | ApprovalDecision::ApprovedForScope { binding, .. } => {
                if binding != &expected_binding {
                    return Err(EvalModesError::ScriptApprovalRequired {
                        package_id: pkg_label,
                        scripts,
                    });
                }
                Ok(decision)
            }
            ApprovalDecision::Denied { .. } => Err(EvalModesError::ScriptApprovalRequired {
                package_id: pkg_label,
                scripts,
            }),
        }
    }
}

#[derive(Debug, Default)]
struct PaxOverrides {
    path: Option<String>,
    size: Option<u64>,
    has_link_target: bool,
    is_sparse: bool,
}

impl PaxOverrides {
    fn parse(data: &[u8]) -> Result<Self, EvalModesError> {
        let mut overrides = Self::default();
        parse_pax_records(data, |key, value| match key {
            "path" => {
                let path =
                    std::str::from_utf8(value).map_err(|_| EvalModesError::UnsafeArchive {
                        reason: "PAX 'path' value is not valid UTF-8".to_owned(),
                    })?;
                if overrides.path.replace(path.to_owned()).is_some() {
                    return Err(EvalModesError::UnsafeArchive {
                        reason: "duplicate 'path' record in PAX extended header".to_owned(),
                    });
                }
                Ok(())
            }
            "linkpath" => {
                overrides.has_link_target = true;
                Ok(())
            }
            "size" => {
                let size =
                    parse_digits(value, 10).ok_or_else(|| EvalModesError::UnsafeArchive {
                        reason: "invalid PAX size override".to_owned(),
                    })?;
                overrides.size = Some(size);
                Ok(())
            }
            other if other.starts_with(PAX_SPARSE_PREFIX) => {
                overrides.is_sparse = true;
                Ok(())
            }
            _ => Ok(()),
        })?;
        Ok(overrides)
    }
}

#[derive(Debug, Default)]
struct ExtendedHeaders {
    pax: Option<PaxOverrides>,
    gnu_name: Option<String>,
}

impl ExtendedHeaders {
    const fn is_empty(&self) -> bool {
        self.pax.is_none() && self.gnu_name.is_none()
    }

    fn resolve(mut self, header_path: String) -> (String, PaxOverrides) {
        let mut pax = self.pax.unwrap_or_default();
        let path = pax
            .path
            .take()
            .or_else(|| self.gnu_name.take())
            .unwrap_or(header_path);
        (path, pax)
    }
}

fn validate_global_pax(data: &[u8]) -> Result<(), EvalModesError> {
    parse_pax_records(data, |key, _| {
        if matches!(key, "path" | "linkpath" | "size") || key.starts_with(PAX_SPARSE_PREFIX) {
            return Err(EvalModesError::UnsafeArchive {
                reason: format!("PAX global header must not override '{key}'"),
            });
        }
        Ok(())
    })
}

fn reject_link_or_sparse(
    raw_path: &str,
    has_header_link: bool,
    pax: &PaxOverrides,
) -> Result<(), EvalModesError> {
    if has_header_link || pax.has_link_target {
        return Err(EvalModesError::UnsafeArchive {
            reason: format!("link target is forbidden on regular entry `{raw_path}`"),
        });
    }
    if pax.is_sparse {
        return Err(EvalModesError::UnsafeArchive {
            reason: format!("sparse tar entry `{raw_path}` is forbidden"),
        });
    }
    Ok(())
}

fn classify_script_reasons(path: &str, mode: u64, head_bytes: &[u8]) -> Vec<ScriptFlagReason> {
    let mut reasons = Vec::new();
    if (mode & 0o111) != 0 {
        reasons.push(ScriptFlagReason::ExecutableBit);
    }
    let lower = path.to_ascii_lowercase();
    let segments: Vec<&str> = lower.split('/').filter(|seg| !seg.is_empty()).collect();
    if segments
        .get(..segments.len().saturating_sub(1))
        .is_some_and(|parents| parents.contains(&"scripts"))
    {
        reasons.push(ScriptFlagReason::UnderScriptsDirectory);
    }
    if let Some(filename) = segments.last() {
        if let Some((_, ext)) = filename.rsplit_once('.') {
            if EXECUTABLE_EXTENSIONS.contains(&ext) {
                reasons.push(ScriptFlagReason::ScriptFileExtension);
            }
        }
    }
    if head_bytes.starts_with(b"#!") {
        reasons.push(ScriptFlagReason::ShebangHeader);
    }
    reasons
}

struct BoundedDecompressReader<'a> {
    decoder: io::Take<GzDecoder<&'a [u8]>>,
    max_bytes: u64,
    bytes_read: u64,
}

impl<'a> BoundedDecompressReader<'a> {
    fn new(compressed: &'a [u8], max_decompressed_bytes: u64) -> Self {
        Self {
            decoder: GzDecoder::new(compressed).take(max_decompressed_bytes.saturating_add(1)),
            max_bytes: max_decompressed_bytes,
            bytes_read: 0,
        }
    }

    fn read_chunk(&mut self, buf: &mut [u8]) -> Result<usize, EvalModesError> {
        let read = loop {
            match self.decoder.read(buf) {
                Ok(got) => break got,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => {
                    return Err(EvalModesError::UnsafeArchive {
                        reason: format!("gzip stream error during script inspection: {err}"),
                    });
                }
            }
        };
        self.bytes_read = self.bytes_read.saturating_add(read as u64);
        if self.bytes_read > self.max_bytes {
            return Err(EvalModesError::UnsafeArchive {
                reason: "decompression bomb: gzip stream exceeded maximum decompressed byte cap"
                    .to_owned(),
            });
        }
        Ok(read)
    }

    fn fill(&mut self, buf: &mut [u8]) -> Result<usize, EvalModesError> {
        let mut offset = 0usize;
        while offset < buf.len() {
            let tail = buf.get_mut(offset..).unwrap_or_default();
            let got = self.read_chunk(tail)?;
            if got == 0 {
                break;
            }
            offset = offset.saturating_add(got);
        }
        Ok(offset)
    }

    fn drain_to_eof(&mut self) -> Result<(), EvalModesError> {
        let mut scratch = [0u8; 4096];
        while self.read_chunk(&mut scratch)? > 0 {}
        Ok(())
    }
}

fn read_tar_header_block(
    stream: &mut BoundedDecompressReader<'_>,
) -> Result<Option<[u8; TAR_BLOCK_SIZE]>, EvalModesError> {
    let mut block = [0u8; TAR_BLOCK_SIZE];
    match stream.fill(&mut block)? {
        0 => Ok(None),
        TAR_BLOCK_SIZE => {
            if block.iter().all(|&byte| byte == 0) {
                Ok(None)
            } else {
                Ok(Some(block))
            }
        }
        _ => Err(EvalModesError::UnsafeArchive {
            reason: "truncated 512-byte tar header block".to_owned(),
        }),
    }
}

fn padded_len(size: u64) -> Result<u64, EvalModesError> {
    size.checked_next_multiple_of(TAR_BLOCK_SIZE as u64)
        .ok_or_else(|| EvalModesError::UnsafeArchive {
            reason: "tar payload padded length overflow".to_owned(),
        })
}

fn read_padded_bytes(
    stream: &mut BoundedDecompressReader<'_>,
    size: u64,
) -> Result<Vec<u8>, EvalModesError> {
    let len = usize::try_from(size).map_err(|_| EvalModesError::UnsafeArchive {
        reason: "tar metadata size exceeds addressable memory".to_owned(),
    })?;
    let mut data = vec![0u8; len];
    if stream.fill(&mut data)? != len {
        return Err(EvalModesError::UnsafeArchive {
            reason: "unexpected EOF while reading tar metadata".to_owned(),
        });
    }
    let padding = padded_len(size)?.saturating_sub(size);
    skip_exact(stream, padding)?;
    Ok(data)
}

fn read_prefix_and_skip(
    stream: &mut BoundedDecompressReader<'_>,
    size: u64,
) -> Result<Vec<u8>, EvalModesError> {
    let prefix_len = usize::try_from(size.min(16)).unwrap_or(0);
    let mut prefix = vec![0u8; prefix_len];
    if prefix_len > 0 && stream.fill(&mut prefix)? != prefix_len {
        return Err(EvalModesError::UnsafeArchive {
            reason: "unexpected EOF while reading tar entry prefix".to_owned(),
        });
    }
    let remaining_padded = padded_len(size)?.saturating_sub(prefix_len as u64);
    skip_exact(stream, remaining_padded)?;
    Ok(prefix)
}

fn skip_exact(
    stream: &mut BoundedDecompressReader<'_>,
    mut remaining: u64,
) -> Result<(), EvalModesError> {
    let mut scratch = [0u8; 4096];
    while remaining > 0 {
        let want = usize::try_from(remaining).map_or(scratch.len(), |rem| rem.min(scratch.len()));
        let slice = scratch.get_mut(..want).unwrap_or_default();
        let got = stream.read_chunk(slice)?;
        if got == 0 {
            return Err(EvalModesError::UnsafeArchive {
                reason: "unexpected EOF while advancing tar payload".to_owned(),
            });
        }
        remaining = remaining.saturating_sub(got as u64);
    }
    Ok(())
}

fn verify_tar_header_checksum(block: &[u8; TAR_BLOCK_SIZE]) -> Result<(), EvalModesError> {
    let expected = parse_tar_number(block, 148, 8)?;
    let mut unsigned_sum = 0u64;
    let mut signed_sum = 0i64;
    for (idx, &raw_byte) in block.iter().enumerate() {
        let byte = if (148..156).contains(&idx) {
            b' '
        } else {
            raw_byte
        };
        unsigned_sum = unsigned_sum.saturating_add(u64::from(byte));
        signed_sum = signed_sum.saturating_add(i64::from(byte.cast_signed()));
    }
    if unsigned_sum == expected || u64::try_from(signed_sum) == Ok(expected) {
        Ok(())
    } else {
        Err(EvalModesError::UnsafeArchive {
            reason: format!(
                "tar header checksum mismatch (expected {expected}, computed {unsigned_sum})"
            ),
        })
    }
}

fn parse_tar_number(
    block: &[u8; TAR_BLOCK_SIZE],
    offset: usize,
    width: usize,
) -> Result<u64, EvalModesError> {
    let end = offset.saturating_add(width);
    let field = block.get(offset..end).unwrap_or_default();
    let Some((&lead, tail)) = field.split_first() else {
        return Err(EvalModesError::UnsafeArchive {
            reason: "empty numeric tar header field".to_owned(),
        });
    };
    if (lead & 0x80) != 0 {
        if (lead & 0x40) != 0 {
            return Err(EvalModesError::UnsafeArchive {
                reason: "negative base-256 tar header value is not allowed".to_owned(),
            });
        }
        let mut acc = u64::from(lead & 0x7f);
        for &byte in tail {
            acc = acc
                .checked_mul(256)
                .ok_or_else(|| EvalModesError::UnsafeArchive {
                    reason: "base-256 tar field overflow".to_owned(),
                })?
                | u64::from(byte);
        }
        return Ok(acc);
    }
    let nul_pos = field
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(field.len());
    let digits = field.get(..nul_pos).unwrap_or_default().trim_ascii();
    if digits.is_empty() {
        return Ok(0);
    }
    parse_digits(digits, 8).ok_or_else(|| EvalModesError::UnsafeArchive {
        reason: "invalid octal tar header field".to_owned(),
    })
}

fn parse_digits(digits: &[u8], radix: u32) -> Option<u64> {
    if digits.is_empty() {
        return None;
    }
    let mut acc = 0u64;
    for &byte in digits {
        let digit = char::from(byte).to_digit(radix)?;
        acc = acc
            .checked_mul(u64::from(radix))?
            .checked_add(u64::from(digit))?;
    }
    Some(acc)
}

fn decode_ustar_path(block: &[u8; TAR_BLOCK_SIZE]) -> Result<String, EvalModesError> {
    let name = read_c_string(block.get(0..100).unwrap_or_default())?;
    let magic = block.get(257..263).unwrap_or_default();
    let prefix = if magic == b"ustar\0" || magic == b"ustar " {
        read_c_string(block.get(345..500).unwrap_or_default())?
    } else {
        String::new()
    };
    if prefix.is_empty() {
        Ok(name)
    } else {
        Ok(format!("{prefix}/{name}"))
    }
}

fn read_c_string(field: &[u8]) -> Result<String, EvalModesError> {
    let end = field
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(field.len());
    String::from_utf8(field.get(..end).unwrap_or_default().to_vec()).map_err(|_| {
        EvalModesError::UnsafeArchive {
            reason: "non-UTF-8 tar entry path".to_owned(),
        }
    })
}

fn parse_pax_records(
    mut data: &[u8],
    mut visit: impl FnMut(&str, &[u8]) -> Result<(), EvalModesError>,
) -> Result<(), EvalModesError> {
    while !data.is_empty() {
        let Some(space) = data.iter().position(|&byte| byte == b' ') else {
            return Err(EvalModesError::UnsafeArchive {
                reason: "malformed PAX record (missing length delimiter)".to_owned(),
            });
        };
        let digits = data.get(..space).unwrap_or_default();
        let record_len = parse_digits(digits, 10).ok_or_else(|| EvalModesError::UnsafeArchive {
            reason: "invalid PAX record length".to_owned(),
        })?;
        let Some((record, rest)) = usize::try_from(record_len)
            .ok()
            .and_then(|len| data.split_at_checked(len))
        else {
            return Err(EvalModesError::UnsafeArchive {
                reason: "PAX record length out of bounds".to_owned(),
            });
        };
        let body = record
            .strip_prefix(digits)
            .and_then(|tail| tail.strip_prefix(b" "))
            .filter(|tail| tail.len() > 1)
            .ok_or_else(|| EvalModesError::UnsafeArchive {
                reason: "PAX record length out of bounds".to_owned(),
            })?
            .strip_suffix(b"\n")
            .ok_or_else(|| EvalModesError::UnsafeArchive {
                reason: "PAX record missing trailing newline".to_owned(),
            })?;
        let Some(eq_pos) = body.iter().position(|&byte| byte == b'=') else {
            return Err(EvalModesError::UnsafeArchive {
                reason: "malformed PAX record (missing '=')".to_owned(),
            });
        };
        let key = std::str::from_utf8(body.get(..eq_pos).unwrap_or_default()).map_err(|_| {
            EvalModesError::UnsafeArchive {
                reason: "non-UTF-8 PAX key".to_owned(),
            }
        })?;
        let value = body.get(eq_pos.saturating_add(1)..).unwrap_or_default();
        visit(key, value)?;
        data = rest;
    }
    Ok(())
}

fn normalize_archive_rel_path(raw: &str) -> String {
    let mut current = raw;
    while let Some(stripped) = current.strip_prefix("./") {
        current = stripped;
    }
    current.to_owned()
}
