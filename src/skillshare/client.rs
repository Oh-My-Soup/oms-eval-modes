//! Strictly DNS-pinned HTTP client for the Skillshare registry (`R19`, `B5`, `CS-34`, `CS-55`).
//!
//! Security invariants:
//! - Every outbound HTTP request resolves and validates DNS fresh through [`SsrfGuard`] and
//!   dispatches exclusively via [`oms_sdk::HttpCredentialBroker::execute_http_pinned`] with
//!   [`oms_contracts::RedirectPolicy::DenyAll`].
//! - Never falls back to unpinned [`oms_sdk::HttpCredentialBroker::execute_http`]; fails closed
//!   with [`EvalModesError::PinningDenied`] if the broker does not support socket-address pinning.
//! - Rejects any HTTP `3xx` response or non-zero redirect hop count with
//!   [`EvalModesError::RedirectDenied`].
//! - Authentication uses strictly opaque [`oms_contracts::SecretHandleId`] handles (never raw
//!   bearer tokens).
//! - Diagnostic error excerpts and outbound query text pass through [`EvalRedactor`]
//!   (`oms-redaction-kernel`).

use std::{collections::BTreeMap, fmt, sync::Arc};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use oms_contracts::{CredentialScope, HttpBrokerRequest, RedirectPolicy, SecretHandleId};
use oms_sdk::{EpochProvider, HttpCredentialBroker, SdkError, StaticEpochProvider};
use semver::Version;
use serde::de::DeserializeOwned;
use url::Url;

use crate::{
    error::EvalModesError,
    redaction::EvalRedactor,
    skillshare::{
        integrity::SriSha512Verifier,
        manifest::SkillId,
        ssrf::{DnsResolver, SsrfGuard, SsrfPolicy},
        types::{
            SkillHome, SkillPackument, SkillPublishOptions, SkillPublishResponse,
            SkillReportedProvenance, SkillSearchResponse, SkillSearchSort, SkillVersionManifest,
        },
    },
    text::truncate_utf8_bytes,
};

/// Default Skillshare registry base URL.
pub const DEFAULT_SKILLS_REGISTRY_URL: &str = "https://skills.omp.sh";

/// Default per-request HTTP timeout in milliseconds (`CS-37`).
pub const DEFAULT_TIMEOUT_MS: u64 = 15_000;

/// Hard maximum per-request HTTP timeout in milliseconds (`CS-37`).
pub const MAX_TIMEOUT_MS: u64 = 60_000;

/// Default maximum JSON response body size (4 MiB, `CS-37`).
pub const DEFAULT_MAX_JSON_BYTES: usize = 4 * 1024 * 1024;

/// Default maximum downloaded tarball size (5 MiB, matching registry upload limit).
pub const DEFAULT_MAX_TARBALL_BYTES: usize = 5 * 1024 * 1024;

/// Maximum bytes copied from an upstream error body into [`EvalModesError::HttpStatus`].
const MAX_ERROR_DETAIL_BYTES: usize = 1_024;

/// Maximum UTF-8 byte length permitted for an outbound `x-skill-tag` header (`CS-37`).
const MAX_DIST_TAG_BYTES: usize = 128;

/// Maximum UTF-8 byte length permitted for the serialized `x-skill-provenance` payload (`CS-37`).
const MAX_PROVENANCE_JSON_BYTES: usize = 8 * 1024;

/// Configuration for [`SkillshareClient`].
#[derive(Debug, Clone)]
pub struct SkillshareClientConfig {
    /// Registry base URL (must be `https://` under [`SsrfPolicy::strict`]).
    pub registry_url: String,
    /// Optional opaque credential handle injected by [`HttpCredentialBroker`] for mutations.
    pub secret_handle: Option<SecretHandleId>,
    /// Header name for credential injection (defaults to `"authorization"` when handle is set).
    pub credential_header: Option<String>,
    /// Optional prefix prepended to the injected credential (defaults to `"Bearer "`).
    pub credential_prefix: Option<String>,
    /// Optional provider/account scope bound to the credential handle.
    pub credential_scope: Option<CredentialScope>,
    /// Fail-closed SSRF and DNS validation policy.
    pub ssrf_policy: SsrfPolicy,
    /// Request timeout in milliseconds (clamped to `1..=MAX_TIMEOUT_MS`).
    pub timeout_ms: u64,
    /// Maximum JSON response size in bytes.
    pub max_json_bytes: usize,
    /// Maximum compressed tarball download/upload size in bytes.
    pub max_tarball_bytes: usize,
    /// `User-Agent` header sent to the registry.
    pub user_agent: String,
}

impl Default for SkillshareClientConfig {
    fn default() -> Self {
        Self {
            registry_url: DEFAULT_SKILLS_REGISTRY_URL.to_owned(),
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: None,
            ssrf_policy: SsrfPolicy::strict(),
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_json_bytes: DEFAULT_MAX_JSON_BYTES,
            max_tarball_bytes: DEFAULT_MAX_TARBALL_BYTES,
            user_agent: format!("oms-eval-modes/{}", env!("CARGO_PKG_VERSION")),
        }
    }
}

struct PinnedCall<'a> {
    method: &'a str,
    route: &'a str,
    query: &'a [(&'a str, &'a str)],
    extra_headers: &'a [(String, String)],
    content_type: Option<&'a str>,
    body: Vec<u8>,
    require_auth: bool,
    max_response_bytes: usize,
    operation: &'a str,
}

/// Strictly DNS-pinned Skillshare registry client over [`HttpCredentialBroker`] (`R19`, `B5`).
#[derive(Clone)]
pub struct SkillshareClient {
    config: SkillshareClientConfig,
    base_url: Url,
    broker: Arc<dyn HttpCredentialBroker>,
    ssrf_guard: SsrfGuard,
    epochs: Arc<dyn EpochProvider>,
    redactor: EvalRedactor,
}

impl fmt::Debug for SkillshareClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SkillshareClient")
            .field("registry_url", &self.base_url.as_str())
            .field("ssrf_policy", self.ssrf_guard.policy())
            .finish_non_exhaustive()
    }
}

impl SkillshareClient {
    /// Construct a validated [`SkillshareClient`] backed by `broker` and the production DNS
    /// resolver.
    pub fn new(
        config: SkillshareClientConfig,
        broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, EvalModesError> {
        let guard = SsrfGuard::new(config.ssrf_policy);
        Self::with_guard(
            config,
            broker,
            guard,
            Arc::new(StaticEpochProvider::default()),
            EvalRedactor::default(),
        )
    }

    /// Construct a validated [`SkillshareClient`] with an explicit [`DnsResolver`] (for offline
    /// DNS-rebinding and pinning tests).
    pub fn with_dns_resolver(
        config: SkillshareClientConfig,
        broker: Arc<dyn HttpCredentialBroker>,
        resolver: Arc<dyn DnsResolver>,
    ) -> Result<Self, EvalModesError> {
        let guard = SsrfGuard::with_resolver(config.ssrf_policy, resolver);
        Self::with_guard(
            config,
            broker,
            guard,
            Arc::new(StaticEpochProvider::default()),
            EvalRedactor::default(),
        )
    }

    /// Construct a validated [`SkillshareClient`] with explicit SSRF guard, fencing epoch
    /// provider, and pre-egress [`EvalRedactor`].
    pub fn with_guard(
        mut config: SkillshareClientConfig,
        broker: Arc<dyn HttpCredentialBroker>,
        ssrf_guard: SsrfGuard,
        epochs: Arc<dyn EpochProvider>,
        redactor: EvalRedactor,
    ) -> Result<Self, EvalModesError> {
        if config.max_json_bytes == 0 || config.max_tarball_bytes == 0 {
            return Err(EvalModesError::InvalidArgument(
                "max_json_bytes and max_tarball_bytes must be non-zero".to_owned(),
            ));
        }
        let mut parsed = ssrf_guard.validate_url_syntax(&config.registry_url)?;
        if parsed.query().is_some() || parsed.fragment().is_some() {
            return Err(EvalModesError::InvalidArgument(
                "Skillshare registry_url must not contain query parameters or fragments".to_owned(),
            ));
        }
        let trimmed = parsed.path().trim_end_matches('/').to_owned();
        parsed.set_path(&trimmed);

        config.timeout_ms = if config.timeout_ms == 0 {
            DEFAULT_TIMEOUT_MS
        } else {
            config.timeout_ms.min(MAX_TIMEOUT_MS)
        };
        if config.secret_handle.is_some()
            && config.credential_header.is_none()
            && config.credential_prefix.is_none()
        {
            config.credential_header = Some("authorization".to_owned());
            config.credential_prefix = Some("Bearer ".to_owned());
        }

        Ok(Self {
            config,
            base_url: parsed,
            broker,
            ssrf_guard,
            epochs,
            redactor,
        })
    }

    /// Attach a custom [`EpochProvider`] supplying live fencing epochs to brokered HTTP calls.
    pub fn with_epochs(mut self, epochs: Arc<dyn EpochProvider>) -> Self {
        self.epochs = epochs;
        self
    }

    /// Attach a custom [`EvalRedactor`] used on outbound queries and upstream error excerpts.
    pub fn with_redactor(mut self, redactor: EvalRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Normalized registry base URL.
    pub fn registry_url(&self) -> &str {
        self.base_url.as_str()
    }

    /// Fetch the registry home feed (`GET /api/v1/home`).
    pub async fn home(&self) -> Result<SkillHome, EvalModesError> {
        let bytes = self
            .send_pinned(PinnedCall {
                method: "GET",
                route: "/api/v1/home",
                query: &[],
                extra_headers: &[],
                content_type: None,
                body: Vec::new(),
                require_auth: false,
                max_response_bytes: self.config.max_json_bytes,
                operation: "home",
            })
            .await?;
        self.parse_json(&bytes, "home")
    }

    /// Search registry packages (`GET /api/v1/search`), redacting the query string prior to
    /// egress.
    pub async fn search(
        &self,
        query: &str,
        sort: Option<SkillSearchSort>,
        page: Option<usize>,
    ) -> Result<SkillSearchResponse, EvalModesError> {
        let clean_query = self.redactor.redact_text(query);
        let page_str = page.map(|num| num.to_string());
        let mut params = vec![("q", clean_query.as_str())];
        if let Some(order) = sort {
            params.push(("sort", order.as_str()));
        }
        if let Some(ref pg) = page_str {
            params.push(("page", pg.as_str()));
        }
        let bytes = self
            .send_pinned(PinnedCall {
                method: "GET",
                route: "/api/v1/search",
                query: &params,
                extra_headers: &[],
                content_type: None,
                body: Vec::new(),
                require_auth: false,
                max_response_bytes: self.config.max_json_bytes,
                operation: "search",
            })
            .await?;
        self.parse_json(&bytes, "search")
    }

    /// Fetch the packument for `package` (`GET /api/v1/skills/@<scope>/<name>`).
    pub async fn packument(&self, package: &SkillId) -> Result<SkillPackument, EvalModesError> {
        let route = format!("/api/v1/skills/@{}/{}", package.scope(), package.name());
        let bytes = self
            .send_pinned(PinnedCall {
                method: "GET",
                route: &route,
                query: &[],
                extra_headers: &[],
                content_type: None,
                body: Vec::new(),
                require_auth: false,
                max_response_bytes: self.config.max_json_bytes,
                operation: "packument",
            })
            .await?;
        self.parse_json(&bytes, "packument")
    }

    /// Fetch a specific version manifest or dist-tag (`GET .../versions/<ver_or_tag>`).
    pub async fn version(
        &self,
        package: &SkillId,
        version_or_tag: &str,
    ) -> Result<SkillVersionManifest, EvalModesError> {
        let encoded = encode_path_segment(version_or_tag, "version_or_tag")?;
        let route = format!(
            "/api/v1/skills/@{}/{}/versions/{encoded}",
            package.scope(),
            package.name()
        );
        let bytes = self
            .send_pinned(PinnedCall {
                method: "GET",
                route: &route,
                query: &[],
                extra_headers: &[],
                content_type: None,
                body: Vec::new(),
                require_auth: false,
                max_response_bytes: self.config.max_json_bytes,
                operation: "version",
            })
            .await?;
        self.parse_json(&bytes, "version")
    }

    /// Download the compressed `.tar.gz` bytes for `package@version` via DNS-pinned HTTP with
    /// `RedirectPolicy::DenyAll`.
    pub async fn download_tarball(
        &self,
        package: &SkillId,
        version: &Version,
    ) -> Result<Vec<u8>, EvalModesError> {
        let encoded = encode_path_segment(&version.to_string(), "version")?;
        let route = format!(
            "/api/v1/skills/@{}/{}/versions/{encoded}/tarball",
            package.scope(),
            package.name()
        );
        self.send_pinned(PinnedCall {
            method: "GET",
            route: &route,
            query: &[],
            extra_headers: &[],
            content_type: None,
            body: Vec::new(),
            require_auth: false,
            max_response_bytes: self.config.max_tarball_bytes,
            operation: "download_tarball",
        })
        .await
    }

    /// Download `package@version` over DNS-pinned HTTP and immediately verify its SRI SHA-512
    /// digest before returning the tarball bytes (`R22`).
    pub async fn download_verified_tarball(
        &self,
        package: &SkillId,
        version: &Version,
        expected_sri: &str,
    ) -> Result<Vec<u8>, EvalModesError> {
        let _parsed = SriSha512Verifier::parse_expected(expected_sri)?;
        let bytes = self.download_tarball(package, version).await?;
        let _verified = SriSha512Verifier::verify(&bytes, expected_sri)?;
        Ok(bytes)
    }

    /// Publish a deterministic `.tar.gz` archive using the brokered opaque `secret_handle`.
    pub async fn publish(
        &self,
        package: &SkillId,
        version: &Version,
        tar_gz_bytes: &[u8],
        options: &SkillPublishOptions,
    ) -> Result<SkillPublishResponse, EvalModesError> {
        if tar_gz_bytes.len() > self.config.max_tarball_bytes {
            return Err(EvalModesError::CapacityExceeded(format!(
                "publish tarball ({} bytes) exceeds max {} bytes",
                tar_gz_bytes.len(),
                self.config.max_tarball_bytes
            )));
        }
        let sri = SriSha512Verifier::compute(tar_gz_bytes);
        let mut extra_headers = vec![("x-skill-integrity".to_owned(), sri)];
        if let Some(tag) = &options.tag {
            let clean_tag = validate_and_scrub_dist_tag(tag, &self.redactor)?;
            extra_headers.push(("x-skill-tag".to_owned(), clean_tag));
        }
        if let Some(prov) = &options.provenance {
            let scrubbed_prov = SkillReportedProvenance {
                omp_version: self.redactor.redact_and_sanitize_text(&prov.omp_version),
                git_remote: prov
                    .git_remote
                    .as_deref()
                    .map(|val| self.redactor.redact_and_sanitize_text(val)),
                git_commit: prov
                    .git_commit
                    .as_deref()
                    .map(|val| self.redactor.redact_and_sanitize_text(val)),
            };
            let encoded_json = serde_json::to_vec(&scrubbed_prov)
                .map_err(|err| EvalModesError::Serialization(err.to_string()))?;
            if encoded_json.len() > MAX_PROVENANCE_JSON_BYTES {
                return Err(EvalModesError::CapacityExceeded(format!(
                    "serialized provenance ({} bytes) exceeds max {MAX_PROVENANCE_JSON_BYTES} bytes",
                    encoded_json.len()
                )));
            }
            extra_headers.push((
                "x-skill-provenance".to_owned(),
                STANDARD.encode(encoded_json),
            ));
        }
        let encoded_ver = encode_path_segment(&version.to_string(), "version")?;
        let route = format!(
            "/api/v1/skills/@{}/{}/versions/{encoded_ver}",
            package.scope(),
            package.name()
        );
        let bytes = self
            .send_pinned(PinnedCall {
                method: "PUT",
                route: &route,
                query: &[],
                extra_headers: &extra_headers,
                content_type: Some("application/gzip"),
                body: tar_gz_bytes.to_vec(),
                require_auth: true,
                max_response_bytes: self.config.max_json_bytes,
                operation: "publish",
            })
            .await?;
        self.parse_json(&bytes, "publish")
    }

    /// Core DNS-pinned HTTP dispatch.
    ///
    /// Resolves DNS fresh, checks every returned address against [`SsrfPolicy`], and dispatches
    /// strictly via [`HttpCredentialBroker::execute_http_pinned`] with
    /// [`RedirectPolicy::DenyAll`]. Never falls back to unpinned `execute_http`.
    async fn send_pinned(&self, call: PinnedCall<'_>) -> Result<Vec<u8>, EvalModesError> {
        if call.require_auth && self.config.secret_handle.is_none() {
            return Err(EvalModesError::InvalidState(format!(
                "operation `{}` requires an opaque SecretHandleId configured on SkillshareClient",
                call.operation
            )));
        }

        let mut target_url = self.base_url.clone();
        let base_path = target_url.path().trim_end_matches('/').to_owned();
        target_url.set_path(&format!("{base_path}{}", call.route));
        if !call.query.is_empty() {
            let mut pairs = target_url.query_pairs_mut();
            for &(qkey, qval) in call.query {
                pairs.append_pair(qkey, qval);
            }
        }

        // Fresh per-request DNS resolution and full IP validation defends against DNS rebinding
        // and multi-record SSRF smuggling.
        let validated = self.ssrf_guard.validate_and_resolve(&target_url).await?;
        if validated.pinned_addrs.is_empty() {
            return Err(EvalModesError::PinningDenied(format!(
                "refusing unpinned Skillshare HTTP call `{}`: zero pinned addresses",
                call.operation
            )));
        }

        let mut headers = BTreeMap::new();
        headers.insert("accept".to_owned(), "application/json".to_owned());
        headers.insert("user-agent".to_owned(), self.config.user_agent.clone());
        if let Some(ctype) = call.content_type {
            headers.insert("content-type".to_owned(), ctype.to_owned());
        }
        for (key, val) in call.extra_headers {
            headers.insert(key.clone(), val.clone());
        }

        let epochs = self.epochs.current_epochs();
        let secret_handle = if call.require_auth {
            self.config.secret_handle.clone()
        } else {
            None
        };
        let broker_request = HttpBrokerRequest {
            method: call.method.to_owned(),
            url: validated.url.to_string(),
            headers,
            body: call.body,
            secret_handle,
            credential_header: if call.require_auth {
                self.config.credential_header.clone()
            } else {
                None
            },
            credential_prefix: if call.require_auth {
                self.config.credential_prefix.clone()
            } else {
                None
            },
            credential_scope: if call.require_auth {
                self.config.credential_scope.clone()
            } else {
                None
            },
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        };

        let response = self
            .broker
            .execute_http_pinned(broker_request, &validated.pinned_addrs)
            .await
            .map_err(|sdk_err| match sdk_err {
                SdkError::CapabilityDenied(reason) => {
                    EvalModesError::PinningDenied(self.redactor.redact_text(&reason))
                }
                SdkError::TimedOut(reason) => {
                    EvalModesError::TimedOut(self.redactor.redact_text(&reason))
                }
                other => EvalModesError::Sdk(other),
            })?;

        if response.redirect_count > 0 || (300..=399).contains(&response.status) {
            return Err(EvalModesError::RedirectDenied(format!(
                "Skillshare `{}` received forbidden redirect (status {}, hops {})",
                call.operation, response.status, response.redirect_count
            )));
        }

        if response.body.len() > call.max_response_bytes {
            return Err(EvalModesError::CapacityExceeded(format!(
                "Skillshare `{}` response ({} bytes) exceeds max {} bytes",
                call.operation,
                response.body.len(),
                call.max_response_bytes
            )));
        }

        if !(200..=299).contains(&response.status) {
            let detail = extract_redacted_error_detail(&response.body, &self.redactor);
            return Err(EvalModesError::HttpStatus {
                operation: call.operation.to_owned(),
                status: response.status,
                detail,
            });
        }

        Ok(response.body)
    }

    fn parse_json<T: DeserializeOwned>(
        &self,
        bytes: &[u8],
        operation: &str,
    ) -> Result<T, EvalModesError> {
        serde_json::from_slice(bytes).map_err(|err| {
            let scrubbed = self.redactor.redact_text(&err.to_string());
            EvalModesError::Serialization(format!(
                "failed parsing Skillshare `{operation}` JSON: {scrubbed}"
            ))
        })
    }
}

fn validate_and_scrub_dist_tag(
    raw_tag: &str,
    redactor: &EvalRedactor,
) -> Result<String, EvalModesError> {
    if raw_tag.chars().any(char::is_control) {
        return Err(EvalModesError::InvalidArgument(
            "skill publish dist-tag must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw_tag.trim();
    if trimmed.is_empty() {
        return Err(EvalModesError::InvalidArgument(
            "skill publish dist-tag must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_DIST_TAG_BYTES {
        return Err(EvalModesError::InvalidArgument(format!(
            "skill publish dist-tag ({} bytes) exceeds max {MAX_DIST_TAG_BYTES} bytes",
            trimmed.len()
        )));
    }
    let scrubbed = redactor.redact_and_sanitize_text(trimmed);
    let clean = scrubbed.trim();
    if clean.is_empty() || clean.len() > MAX_DIST_TAG_BYTES || clean.chars().any(char::is_control) {
        return Err(EvalModesError::InvalidArgument(
            "skill publish dist-tag failed header validation after sanitization".to_owned(),
        ));
    }
    Ok(clean.to_owned())
}

fn extract_redacted_error_detail(body: &[u8], redactor: &EvalRedactor) -> String {
    if body.is_empty() {
        return "empty response body".to_owned();
    }
    let raw_text = String::from_utf8_lossy(body);
    let extracted = serde_json::from_str::<serde_json::Value>(&raw_text)
        .ok()
        .and_then(|val| {
            val.get("error")
                .or_else(|| val.get("message"))
                .map(|field| match field {
                    serde_json::Value::String(text) => text.clone(),
                    other => other.to_string(),
                })
        })
        .unwrap_or_else(|| raw_text.into_owned());
    let scrubbed = redactor.redact_and_sanitize_text(&extracted);
    truncate_utf8_bytes(&scrubbed, MAX_ERROR_DETAIL_BYTES).to_owned()
}

fn encode_path_segment(value: &str, field: &str) -> Result<String, EvalModesError> {
    if value.is_empty() {
        return Err(EvalModesError::InvalidArgument(format!(
            "`{field}` must not be empty"
        )));
    }
    if value.bytes().any(|byte| byte == 0) {
        return Err(EvalModesError::InvalidArgument(format!(
            "`{field}` must not contain NUL bytes"
        )));
    }
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(upper_hex_nibble(byte >> 4));
            encoded.push(upper_hex_nibble(byte & 0x0f));
        }
    }
    Ok(encoded)
}

const fn upper_hex_nibble(nibble: u8) -> char {
    match nibble {
        0 => '0',
        1 => '1',
        2 => '2',
        3 => '3',
        4 => '4',
        5 => '5',
        6 => '6',
        7 => '7',
        8 => '8',
        9 => '9',
        10 => 'A',
        11 => 'B',
        12 => 'C',
        13 => 'D',
        14 => 'E',
        _ => 'F',
    }
}
