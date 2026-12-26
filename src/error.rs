//! Typed error hierarchy for `oms-eval-modes` (`CS-32`, `CS-34`).

use oms_contracts::ContractError;
use oms_platform_fs_safe::FsSafeError;
use oms_sdk::SdkError;
use thiserror::Error;

/// Classification of fail-closed SSRF and DNS-pinning rejections (`B5`, `CS-34`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SsrfViolationKind {
    /// Non-HTTPS (or disallowed HTTP) URL scheme.
    DisallowedScheme,
    /// Embedded `user:pass@host` credentials in a URL.
    EmbeddedUserinfo,
    /// Missing host, invalid port (`0`), or malformed authority.
    InvalidAuthority,
    /// Blocked local, internal, or cloud-metadata hostname.
    BlockedHostname,
    /// Unspecified address (`0.0.0.0/8`, `::`).
    UnspecifiedAddress,
    /// Loopback address (`127.0.0.0/8`, `::1`).
    LoopbackAddress,
    /// Private RFC 1918 / ULA / site-local address.
    PrivateAddress,
    /// Link-local or cloud instance metadata address (`169.254.0.0/16`, `fe80::/10`).
    LinkLocalOrMetadata,
    /// Carrier-grade NAT range (`100.64.0.0/10`).
    CgnatAddress,
    /// Multicast address.
    MulticastAddress,
    /// Broadcast, documentation, benchmarking, or other non-global reserved range.
    ReservedAddress,
    /// IPv4-mapped, IPv4-translated, IPv4-compatible, NAT64, 6to4, or Teredo IPv6 bypass.
    Ipv4MappedIpv6Bypass,
    /// DNS lookup failed, timed out, or returned zero addresses.
    DnsResolutionFailed,
}

/// Typed error returned by all public APIs in `oms-eval-modes`.
#[derive(Debug, Error)]
pub enum EvalModesError {
    /// Caller provided an invalid argument, identifier, or configuration value.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Operation violates state-machine invariants or preconditions.
    #[error("invalid state: {0}")]
    InvalidState(String),

    /// Configured resource, entry, or byte ceiling was exceeded (`CS-37`).
    #[error("capacity limit exceeded: {0}")]
    CapacityExceeded(String),

    /// Required Ratchet stage approval is missing.
    #[error("missing approval for ratchet stage `{stage}`: {detail}")]
    ApprovalMissing {
        /// Ratchet stage lacking an approval record.
        stage: String,
        /// Actionable explanation of what must be approved.
        detail: String,
    },

    /// Recorded Ratchet stage approval hash no longer matches workspace or plan content.
    #[error("stale approval for ratchet stage `{stage}`: {detail}")]
    ApprovalStale {
        /// Ratchet stage whose content changed after approval.
        stage: String,
        /// Diagnostic summary of the mismatch.
        detail: String,
    },

    /// Held-out test-split trace leaked into a variant's trace directory.
    #[error("held-out test trace leakage detected: {0}")]
    HeldOutLeakage(String),

    /// A configured Ratchet guardrail metric lacks sufficient paired observations (`< 2`).
    #[error("unmeasured guardrail metric(s): {0}")]
    GuardrailUnmeasured(String),

    /// Refinement op attempted to mutate or delete the immutable base system prompt (`R15`).
    #[error("base system prompt is immutable: {0}")]
    BasePromptImmutable(String),

    /// Refinement rollback failed because the pass was missing, already rolled back, or invalid.
    #[error("refinement rollback failed: {0}")]
    RollbackError(String),

    /// Skillshare tarball failed SRI SHA-512 verification before unpacking (`R22`).
    #[error("SRI SHA-512 mismatch (expected `{expected}`, actual `{actual}`)")]
    SriIntegrityMismatch {
        /// Expected SRI digest (`sha512-<base64>`).
        expected: String,
        /// Observed SRI digest computed over the tarball bytes.
        actual: String,
    },

    /// Malformed or unsupported SRI integrity string (must be strict `sha512-<base64>`).
    #[error("invalid SRI SHA-512 format: {0}")]
    InvalidSriFormat(String),

    /// Untrusted archive violated confinement, entry-type, path, or decompression-bomb limits.
    #[error("unsafe skill archive rejected: {reason}")]
    UnsafeArchive {
        /// Specific policy or format violation.
        reason: String,
    },

    /// Skill contains executable scripts and requires explicit `R16` operator approval.
    #[error(
        "explicit R16 approval required for `{package_id}` containing {} script(s): {}",
        scripts.len(),
        scripts.join(", ")
    )]
    ScriptApprovalRequired {
        /// Scoped skill identifier and version (`@scope/name@version`).
        package_id: String,
        /// Relative paths of flagged executable or script files.
        scripts: Vec<String>,
    },

    /// Outbound URL or resolved IP violated fail-closed SSRF rules.
    #[error("SSRF policy blocked request ({kind:?}): {detail}")]
    SsrfBlocked {
        /// Structured reason category.
        kind: SsrfViolationKind,
        /// Redacted diagnostic detail.
        detail: String,
    },

    /// HTTP credential broker does not support socket-address pinning or zero addresses resolved.
    #[error("DNS-pinned HTTP dispatch denied: {0}")]
    PinningDenied(String),

    /// Upstream attempted an HTTP redirect forbidden by `RedirectPolicy::DenyAll`.
    #[error("HTTP redirect denied: {0}")]
    RedirectDenied(String),

    /// Upstream HTTP endpoint returned a non-2xx status code.
    #[error("HTTP {status} during `{operation}`: {detail}")]
    HttpStatus {
        /// Logical operation name.
        operation: String,
        /// Upstream HTTP status code.
        status: u16,
        /// Redacted, length-bounded diagnostic excerpt.
        detail: String,
    },

    /// Bounded deadline expired before completion (`CS-37`).
    #[error("operation timed out: {0}")]
    TimedOut(String),

    /// JSON or structured payload serialization/deserialization failure.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Confined filesystem or archive extraction failure from `oms-platform-fs-safe`.
    #[error("confined filesystem error: {0}")]
    FsSafe(#[from] FsSafeError),

    /// Underlying OMS SDK error.
    #[error("OMS SDK error: {0}")]
    Sdk(#[from] SdkError),

    /// Underlying OMS contract validation error.
    #[error("OMS contract error: {0}")]
    Contract(#[from] ContractError),

    /// Operating system I/O error with context.
    #[error("I/O error during {context}: {source}")]
    Io {
        /// Operation description.
        context: String,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Internal synchronization lock was poisoned by a panic in another thread.
    #[error("internal lock poisoned: {0}")]
    LockPoisoned(&'static str),
}

impl EvalModesError {
    /// Construct a typed [`Self::SsrfBlocked`] error.
    pub fn ssrf(kind: SsrfViolationKind, detail: impl Into<String>) -> Self {
        Self::SsrfBlocked {
            kind,
            detail: detail.into(),
        }
    }

    /// Construct a typed [`Self::Io`] error with operation context.
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}
