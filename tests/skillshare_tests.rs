//! Adversarial security and functional integration tests for Skillshare (`SkillshareClient`,
//! `SkillManifest`, `SkillLockfile`, `SriSha512Verifier`, `SkillTarInstaller`, and
//! `SkillScriptInspection`) (`CS-84`, `R16`, `R19`, `R22`, `B5`).

use std::{
    collections::BTreeMap,
    io::Write,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use flate2::{Compression, write::GzEncoder};
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ArtifactDigest, AuthorizationBinding, BranchId,
    CapabilityEpoch, ContentDigest, HttpBrokerRequest, HttpBrokerResponse, LeaseEpoch,
    LogicalCallId, PolicyEpoch, RedirectPolicy, ResourceHandleId, SecretHandleId, SessionId,
};
use oms_eval_modes::{
    DnsResolver, EvalModesError, PackEntry, ScriptApprovalContext, ScriptFlagReason, SkillId,
    SkillLockEntry, SkillLockfile, SkillManifest, SkillPackument, SkillPublishOptions,
    SkillReportedProvenance, SkillScriptInspection, SkillTarInstaller, SkillTarLimits,
    SkillVersionSummary, SkillshareClient, SkillshareClientConfig, SriSha512Verifier,
    SsrfViolationKind, StaticDnsResolver, pack_skill_tar_gz, parse_skill_spec,
    resolve_skill_version,
};
use oms_platform_fs_safe::ConfinedRoot;
use oms_sdk::{HttpCredentialBroker, SdkError, TrustedApprovalChannel};
use semver::Version;
use tempfile::TempDir;

/// Build a raw POSIX tar header with an arbitrary path and typeflag so adversarial archives
/// (zip-slip `..`, absolute paths, symlinks, hardlinks, devices) can be tested directly.
fn build_raw_tar_gz(entries: &[(&str, u8, u32, &[u8], &str)]) -> Vec<u8> {
    let mut tar = Vec::new();
    for &(path, typeflag, mode, content, linkname) in entries {
        let mut header = [0u8; 512];
        let path_bytes = path.as_bytes();
        header[..path_bytes.len().min(100)]
            .copy_from_slice(&path_bytes[..path_bytes.len().min(100)]);
        let mode_str = format!("{mode:07o}\0");
        header[100..108].copy_from_slice(mode_str.as_bytes());
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        let size_str = format!("{:011o}\0", content.len());
        header[124..136].copy_from_slice(size_str.as_bytes());
        header[136..148].copy_from_slice(b"00000000000\0");
        header[156] = typeflag;
        let link_bytes = linkname.as_bytes();
        header[157..157 + link_bytes.len().min(100)]
            .copy_from_slice(&link_bytes[..link_bytes.len().min(100)]);
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        header[148..156].fill(b' ');
        let sum: u32 = header.iter().map(|&byte| u32::from(byte)).sum();
        let chk = format!("{sum:06o}\0 ");
        header[148..156].copy_from_slice(chk.as_bytes());

        tar.extend_from_slice(&header);
        tar.extend_from_slice(content);
        let rem = content.len() % 512;
        if rem != 0 {
            tar.extend(std::iter::repeat_n(0u8, 512 - rem));
        }
    }
    tar.extend_from_slice(&[0u8; 1024]);
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&tar).unwrap();
    enc.finish().unwrap()
}

fn sample_binding(digest_seed: &[u8]) -> AuthorizationBinding {
    AuthorizationBinding {
        module_digest: ArtifactDigest::sha256_of(b"oms-eval-modes"),
        tool_id: "skillshare_install".to_owned(),
        finalized_op_digest: ContentDigest::sha256_of(digest_seed),
        resolved_resource_ids: vec![ResourceHandleId::new("skillshare-store").unwrap()],
        logical_call_id: LogicalCallId::initial(),
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    }
}

struct MockApprovalChannel {
    approve: bool,
    tamper_binding: bool,
    calls: AtomicUsize,
}

#[async_trait]
impl TrustedApprovalChannel for MockApprovalChannel {
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision, SdkError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if !self.approve {
            return Ok(ApprovalDecision::Denied {
                reason: "operator declined executable scripts".to_owned(),
                hard_denial: false,
                decided_at_unix_ms: 1_700_000_000_000,
            });
        }
        let mut binding = req.binding;
        if self.tamper_binding {
            binding.tool_id = "forged_tool".to_owned();
        }
        Ok(ApprovalDecision::ApprovedOnce {
            binding,
            decided_at_unix_ms: 1_700_000_000_000,
        })
    }
}

/// Broker that intentionally only implements unpinned `execute_http` (inheriting the fail-closed
/// default `execute_http_pinned`).
struct UnpinnedOnlyBroker {
    unpinned_calls: AtomicUsize,
}

#[async_trait]
impl HttpCredentialBroker for UnpinnedOnlyBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.unpinned_calls.fetch_add(1, Ordering::SeqCst);
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            final_url: "https://skills.omp.sh/api/v1/home".to_owned(),
            redirect_count: 0,
        })
    }
}

/// Broker capturing pinned calls (`execute_http_pinned`) and enforcing never hitting `execute_http`.
struct RecordingPinnedBroker {
    next_response: Mutex<HttpBrokerResponse>,
    recorded: Mutex<Vec<(HttpBrokerRequest, Vec<SocketAddr>)>>,
    unpinned_calls: AtomicUsize,
}

impl RecordingPinnedBroker {
    fn new(response: HttpBrokerResponse) -> Arc<Self> {
        Arc::new(Self {
            next_response: Mutex::new(response),
            recorded: Mutex::new(Vec::new()),
            unpinned_calls: AtomicUsize::new(0),
        })
    }

    fn set_response(&self, response: HttpBrokerResponse) {
        *self.next_response.lock().unwrap() = response;
    }
}

#[async_trait]
impl HttpCredentialBroker for RecordingPinnedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.unpinned_calls.fetch_add(1, Ordering::SeqCst);
        panic!("SkillshareClient MUST NEVER call unpinned execute_http");
    }

    async fn execute_http_pinned(
        &self,
        req: HttpBrokerRequest,
        pinned_addrs: &[SocketAddr],
    ) -> Result<HttpBrokerResponse, SdkError> {
        self.recorded
            .lock()
            .unwrap()
            .push((req, pinned_addrs.to_vec()));
        Ok(self.next_response.lock().unwrap().clone())
    }
}

/// DNS resolver simulating a DNS rebinding attack: call #1 returns a public IP, call #2 rebinds
/// to a private/metadata IP.
#[derive(Debug)]
struct RebindingDnsResolver {
    sequence: Vec<Vec<IpAddr>>,
    call_idx: AtomicUsize,
}

#[async_trait]
impl DnsResolver for RebindingDnsResolver {
    async fn resolve(&self, _host: &str, port: u16) -> Result<Vec<SocketAddr>, EvalModesError> {
        let idx = self.call_idx.fetch_add(1, Ordering::SeqCst);
        let ips = self
            .sequence
            .get(idx)
            .or_else(|| self.sequence.last())
            .cloned()
            .unwrap_or_default();
        Ok(ips
            .into_iter()
            .map(|ip| SocketAddr::new(ip, port))
            .collect())
    }
}

#[tokio::test]
async fn skillshare_sri_sha512_verifier_rejects_tampered_tarball_before_unpacking() {
    let store = TempDir::new().unwrap();
    let installer = SkillTarInstaller::open(store.path(), SkillTarLimits::default()).unwrap();
    let pkg = SkillId::parse("@alice/clean-skill").unwrap();
    let ver = Version::new(1, 0, 0);

    let (mut tgz, expected_sri) = pack_skill_tar_gz(&[PackEntry {
        path: "SKILL.md".to_owned(),
        content: b"---\nname: clean-skill\n---\n# Clean\n".to_vec(),
        executable: false,
    }])
    .unwrap();

    // Flip a byte inside the compressed payload.
    let last_idx = tgz.len() - 1;
    tgz[last_idx] ^= 0x01;

    let err = installer
        .install_tarball(&pkg, &ver, &tgz, &expected_sri, None)
        .await
        .unwrap_err();
    assert!(matches!(err, EvalModesError::SriIntegrityMismatch { .. }));

    // Zero files or package directories created under the store root on SRI failure.
    assert_eq!(std::fs::read_dir(store.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn skillshare_tar_installer_rejects_zip_slip_and_absolute_paths_with_zero_writes() {
    let store = TempDir::new().unwrap();
    let installer = SkillTarInstaller::open(store.path(), SkillTarLimits::default()).unwrap();
    let pkg = SkillId::parse("@alice/hostile-paths").unwrap();
    let ver = Version::new(1, 0, 0);

    let hostile_paths = [
        "../escape.txt",
        "sub/../../escape.txt",
        "/etc/passwd",
        "C:/escape.txt",
        ".git/config",
        ".oms/config.json",
        ".skillshare-integrity",
    ];

    for bad_path in hostile_paths {
        let tgz = build_raw_tar_gz(&[
            ("SKILL.md", b'0', 0o644, b"# Skill\n", ""),
            (bad_path, b'0', 0o644, b"payload", ""),
        ]);
        let sri = SriSha512Verifier::compute(&tgz);
        let err = installer
            .install_tarball(&pkg, &ver, &tgz, &sri, None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, EvalModesError::UnsafeArchive { .. }),
            "expected UnsafeArchive for `{bad_path}`, got {err:?}"
        );
    }

    assert_eq!(std::fs::read_dir(store.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn skillshare_tar_installer_rejects_symlinks_hardlinks_and_device_nodes() {
    let store = TempDir::new().unwrap();
    let installer = SkillTarInstaller::open(store.path(), SkillTarLimits::default()).unwrap();
    let pkg = SkillId::parse("@alice/hostile-types").unwrap();
    let ver = Version::new(1, 0, 0);

    let hostile_entries: [(&str, u8, &str); 5] = [
        ("link.md", b'2', "/etc/passwd"), // symlink
        ("hard.md", b'1', "SKILL.md"),    // hardlink
        ("tty0", b'3', ""),               // char device
        ("sda", b'4', ""),                // block device
        ("pipe", b'6', ""),               // fifo
    ];

    for (path, typeflag, link_target) in hostile_entries {
        let tgz = build_raw_tar_gz(&[
            ("SKILL.md", b'0', 0o644, b"# Skill\n", ""),
            (path, typeflag, 0o644, b"", link_target),
        ]);
        let sri = SriSha512Verifier::compute(&tgz);
        let err = installer
            .install_tarball(&pkg, &ver, &tgz, &sri, None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, EvalModesError::UnsafeArchive { .. }),
            "expected UnsafeArchive for typeflag 0x{typeflag:02x}, got {err:?}"
        );
    }
    assert_eq!(std::fs::read_dir(store.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn skillshare_tar_installer_rejects_decompression_bomb_before_exhausting_memory() {
    let store = TempDir::new().unwrap();
    let limits = SkillTarLimits {
        max_unpacked_bytes: 512 * 1024,
        max_file_bytes: 512 * 1024,
        max_compression_ratio: 20,
        ..SkillTarLimits::default()
    };
    let installer = SkillTarInstaller::open(store.path(), limits).unwrap();
    let pkg = SkillId::parse("@alice/bomb-skill").unwrap();
    let ver = Version::new(1, 0, 0);

    // 400 KiB of zeros compresses to ~1 KiB (> 300x ratio, far above max_compression_ratio = 20).
    let zero_bomb = vec![0u8; 400 * 1024];
    let (tgz, sri) = pack_skill_tar_gz(&[
        PackEntry {
            path: "SKILL.md".to_owned(),
            content: b"# Bomb\n".to_vec(),
            executable: false,
        },
        PackEntry {
            path: "blob.bin".to_owned(),
            content: zero_bomb,
            executable: false,
        },
    ])
    .unwrap();
    assert!(tgz.len() < 4096);

    let err = installer
        .install_tarball(&pkg, &ver, &tgz, &sri, None)
        .await
        .unwrap_err();
    assert!(matches!(err, EvalModesError::UnsafeArchive { .. }));
    assert_eq!(std::fs::read_dir(store.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn skillshare_script_inspection_flags_executables_and_enforces_r16_trusted_approval() {
    let store = TempDir::new().unwrap();
    let installer = SkillTarInstaller::open(store.path(), SkillTarLimits::default()).unwrap();
    let pkg = SkillId::parse("@alice/scripted-skill").unwrap();
    let ver = Version::new(1, 2, 0);

    let (tgz, sri) = pack_skill_tar_gz(&[
        PackEntry {
            path: "SKILL.md".to_owned(),
            content: b"# Scripted Skill\n".to_vec(),
            executable: false,
        },
        PackEntry {
            path: "scripts/run.sh".to_owned(),
            content: b"#!/usr/bin/env bash\necho hi\n".to_vec(),
            executable: true,
        },
        PackEntry {
            path: "helper.py".to_owned(),
            content: b"print('hi')\n".to_vec(),
            executable: false,
        },
    ])
    .unwrap();

    // Standalone zero-write inspection detects all reasons cleanly.
    let inspected =
        SkillScriptInspection::inspect_tar_gz("@alice/scripted-skill", "1.2.0", &tgz, 1024 * 1024)
            .unwrap();
    assert!(inspected.requires_r16_approval);
    assert_eq!(inspected.flagged_files.len(), 2);
    let run_sh = inspected
        .flagged_files
        .iter()
        .find(|file| file.path == "scripts/run.sh")
        .unwrap();
    assert!(run_sh.reasons.contains(&ScriptFlagReason::ExecutableBit));
    assert!(
        run_sh
            .reasons
            .contains(&ScriptFlagReason::UnderScriptsDirectory)
    );
    assert!(
        run_sh
            .reasons
            .contains(&ScriptFlagReason::ScriptFileExtension)
    );
    assert!(run_sh.reasons.contains(&ScriptFlagReason::ShebangHeader));

    // 1. Installing without an R16 approval channel MUST fail closed with zero disk writes.
    let missing_approval = installer
        .install_tarball(&pkg, &ver, &tgz, &sri, None)
        .await
        .unwrap_err();
    assert!(matches!(
        missing_approval,
        EvalModesError::ScriptApprovalRequired { .. }
    ));
    assert_eq!(std::fs::read_dir(store.path()).unwrap().count(), 0);

    // 2. Denied R16 decision MUST fail closed with zero disk writes.
    let deny_channel = MockApprovalChannel {
        approve: false,
        tamper_binding: false,
        calls: AtomicUsize::new(0),
    };
    let denied = installer
        .install_tarball(
            &pkg,
            &ver,
            &tgz,
            &sri,
            Some(ScriptApprovalContext {
                channel: &deny_channel,
                binding: sample_binding(sri.as_bytes()),
                store_root_handle: ResourceHandleId::new("skillshare-store").unwrap(),
            }),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        denied,
        EvalModesError::ScriptApprovalRequired { .. }
    ));
    assert_eq!(deny_channel.calls.load(Ordering::SeqCst), 1);
    assert_eq!(std::fs::read_dir(store.path()).unwrap().count(), 0);

    // 3. Forged/mismatched AuthorizationBinding on approval decision MUST fail closed.
    let tampered_channel = MockApprovalChannel {
        approve: true,
        tamper_binding: true,
        calls: AtomicUsize::new(0),
    };
    let forged = installer
        .install_tarball(
            &pkg,
            &ver,
            &tgz,
            &sri,
            Some(ScriptApprovalContext {
                channel: &tampered_channel,
                binding: sample_binding(sri.as_bytes()),
                store_root_handle: ResourceHandleId::new("skillshare-store").unwrap(),
            }),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        forged,
        EvalModesError::ScriptApprovalRequired { .. }
    ));

    // 4. Genuine matching R16 approval extracts cleanly through ConfinedRoot!
    let approve_channel = MockApprovalChannel {
        approve: true,
        tamper_binding: false,
        calls: AtomicUsize::new(0),
    };
    let outcome = installer
        .install_tarball(
            &pkg,
            &ver,
            &tgz,
            &sri,
            Some(ScriptApprovalContext {
                channel: &approve_channel,
                binding: sample_binding(sri.as_bytes()),
                store_root_handle: ResourceHandleId::new("skillshare-store").unwrap(),
            }),
        )
        .await
        .unwrap();
    assert_eq!(outcome.files_extracted, 3);
    assert!(outcome.r16_approval.is_some());
    assert_eq!(
        installer
            .read_stored_integrity(&pkg, &ver)
            .unwrap()
            .as_deref(),
        Some(sri.as_str())
    );
}

#[tokio::test]
async fn skillshare_tar_installer_unpacks_pure_markdown_skill_without_r16_prompt() {
    let store = TempDir::new().unwrap();
    let installer = SkillTarInstaller::open(store.path(), SkillTarLimits::default()).unwrap();
    let pkg = SkillId::parse("@alice/docs-only").unwrap();
    let ver = Version::new(0, 2, 1);

    let (tgz, sri) = pack_skill_tar_gz(&[
        PackEntry {
            path: "SKILL.md".to_owned(),
            content: b"# Pure Markdown Skill\n".to_vec(),
            executable: false,
        },
        PackEntry {
            path: "docs/reference.md".to_owned(),
            content: b"Some reference notes.\n".to_vec(),
            executable: false,
        },
    ])
    .unwrap();

    let outcome = installer
        .install_tarball(&pkg, &ver, &tgz, &sri, None)
        .await
        .unwrap();
    assert!(!outcome.script_inspection.requires_r16_approval);
    assert!(outcome.r16_approval.is_none());
    assert_eq!(outcome.files_extracted, 2);
    assert_eq!(
        installer
            .read_stored_integrity(&pkg, &ver)
            .unwrap()
            .as_deref(),
        Some(sri.as_str())
    );
}

#[tokio::test]
async fn skillshare_client_pins_dns_and_fails_closed_when_broker_lacks_pinning_support() {
    let resolver = Arc::new(StaticDnsResolver::new().with_record(
        "skills.omp.sh",
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
    ));
    let unpinned_broker = Arc::new(UnpinnedOnlyBroker {
        unpinned_calls: AtomicUsize::new(0),
    });

    let client = SkillshareClient::with_dns_resolver(
        SkillshareClientConfig::default(),
        unpinned_broker.clone(),
        resolver,
    )
    .unwrap();

    let err = client.home().await.unwrap_err();
    assert!(matches!(err, EvalModesError::PinningDenied(_)));
    // Must NEVER silently fall back to unpinned `execute_http`.
    assert_eq!(unpinned_broker.unpinned_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn skillshare_client_rejects_dns_rebinding_ssrf_and_redirects_fail_closed() {
    let broker = RecordingPinnedBroker::new(HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::new(),
        body: br#"{"recent":[],"popular":[],"trending":[]}"#.to_vec(),
        final_url: "https://skills.omp.sh/api/v1/home".to_owned(),
        redirect_count: 0,
    });

    // Simulate DNS rebinding:
    // Call 1 -> global IP 93.184.216.34 (allowed & pinned!)
    // Call 2 -> cloud metadata 169.254.169.254 (blocked!)
    // Call 3 -> dual-record smuggling [93.184.216.34, 10.0.0.5] (blocked!)
    // Call 4 -> IPv4-mapped IPv6 ::ffff:127.0.0.1 (blocked!)
    // Call 5 -> global IP again, but upstream returns 302 redirect (blocked!)
    let rebinding_dns = Arc::new(RebindingDnsResolver {
        sequence: vec![
            vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
            vec![IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254))],
            vec![
                IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
                IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5)),
            ],
            vec![IpAddr::V6(Ipv4Addr::LOCALHOST.to_ipv6_mapped())],
            vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
        ],
        call_idx: AtomicUsize::new(0),
    });

    let client = SkillshareClient::with_dns_resolver(
        SkillshareClientConfig {
            secret_handle: Some(SecretHandleId::new("secret:skills-publish").unwrap()),
            ..SkillshareClientConfig::default()
        },
        broker.clone(),
        rebinding_dns,
    )
    .unwrap();

    // Call 1 succeeds with pinned public IP and RedirectPolicy::DenyAll.
    client.home().await.unwrap();
    {
        let recorded = broker.recorded.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].0.redirect_policy, RedirectPolicy::DenyAll);
        assert_eq!(
            recorded[0].1,
            vec![SocketAddr::new(
                IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
                443
            )]
        );
    }

    // Call 2: DNS rebinding to cloud metadata MUST be rejected before touching broker.
    let err_meta = client.home().await.unwrap_err();
    assert!(matches!(
        err_meta,
        EvalModesError::SsrfBlocked {
            kind: SsrfViolationKind::LinkLocalOrMetadata,
            ..
        }
    ));
    assert_eq!(broker.recorded.lock().unwrap().len(), 1);

    // Call 3: Dual-record private IP smuggling MUST fail closed.
    let err_private = client.home().await.unwrap_err();
    assert!(matches!(
        err_private,
        EvalModesError::SsrfBlocked {
            kind: SsrfViolationKind::PrivateAddress,
            ..
        }
    ));
    assert_eq!(broker.recorded.lock().unwrap().len(), 1);

    // Call 4: IPv4-mapped IPv6 loopback bypass MUST fail closed.
    let err_v6 = client.home().await.unwrap_err();
    assert!(matches!(
        err_v6,
        EvalModesError::SsrfBlocked {
            kind: SsrfViolationKind::Ipv4MappedIpv6Bypass,
            ..
        }
    ));
    assert_eq!(broker.recorded.lock().unwrap().len(), 1);

    // Call 5: Upstream 302 redirect MUST fail closed with RedirectDenied.
    broker.set_response(HttpBrokerResponse {
        status: 302,
        headers: BTreeMap::from([(
            "location".to_owned(),
            "https://evil.example/tarball.tgz".to_owned(),
        )]),
        body: Vec::new(),
        final_url: "https://skills.omp.sh/api/v1/home".to_owned(),
        redirect_count: 0,
    });
    let err_redir = client.home().await.unwrap_err();
    assert!(matches!(err_redir, EvalModesError::RedirectDenied(_)));

    // Even under loopback test override, a non-localhost domain resolving to 127.0.0.1 MUST fail
    // closed (prevents DNS rebinding to loopback).
    let loopback_rebind_resolver = Arc::new(
        StaticDnsResolver::new()
            .with_record("skills.omp.sh", vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]),
    );
    let loopback_client = SkillshareClient::with_dns_resolver(
        SkillshareClientConfig {
            ssrf_policy: oms_eval_modes::SsrfPolicy::strict().with_loopback_allowed_for_tests(true),
            ..SkillshareClientConfig::default()
        },
        broker.clone(),
        loopback_rebind_resolver,
    )
    .unwrap();
    assert!(matches!(
        loopback_client.home().await,
        Err(EvalModesError::SsrfBlocked {
            kind: SsrfViolationKind::LoopbackAddress,
            ..
        })
    ));

    // Plaintext http:// and loopback/metadata URLs rejected at construction time.
    for bad_url in [
        "http://skills.omp.sh",
        "https://user:pass@skills.omp.sh",
        "https://127.0.0.1/api",
        "https://[::1]/api",
        "https://metadata.google.internal",
    ] {
        let cfg = SkillshareClientConfig {
            registry_url: bad_url.to_owned(),
            ..SkillshareClientConfig::default()
        };
        assert!(
            matches!(
                SkillshareClient::new(cfg, broker.clone()),
                Err(EvalModesError::SsrfBlocked { .. })
            ),
            "expected SsrfBlocked for `{bad_url}`"
        );
    }
    let _ = Ipv6Addr::LOCALHOST;
}

#[tokio::test]
async fn skillshare_client_publish_uses_opaque_secret_handle_and_redacts_error_bodies() {
    let broker = RecordingPinnedBroker::new(HttpBrokerResponse {
        status: 401,
        headers: BTreeMap::new(),
        body: br#"{"error":"rejected token sks_fake_publish_secret_0123456789"}"#.to_vec(),
        final_url: "https://skills.omp.sh/api/v1/skills/@alice/demo/versions/1.0.0".to_owned(),
        redirect_count: 0,
    });
    let resolver = Arc::new(StaticDnsResolver::new().with_record(
        "skills.omp.sh",
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
    ));

    let client = SkillshareClient::with_dns_resolver(
        SkillshareClientConfig {
            secret_handle: Some(SecretHandleId::new("secret:skills-token").unwrap()),
            ..SkillshareClientConfig::default()
        },
        broker.clone(),
        resolver,
    )
    .unwrap();

    let pkg = SkillId::parse("@alice/demo").unwrap();
    let ver = Version::new(1, 0, 0);
    let (tgz, _sri) = pack_skill_tar_gz(&[PackEntry {
        path: "SKILL.md".to_owned(),
        content: b"# Demo\n".to_vec(),
        executable: false,
    }])
    .unwrap();

    let err = client
        .publish(&pkg, &ver, &tgz, &SkillPublishOptions::default())
        .await
        .unwrap_err();
    match err {
        EvalModesError::HttpStatus { status, detail, .. } => {
            assert_eq!(status, 401);
            assert!(!detail.contains("sks_fake_publish_secret_0123456789"));
            assert!(detail.contains("[REDACTED]"));
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    let recorded = broker.recorded.lock().unwrap();
    assert_eq!(
        recorded[0]
            .0
            .secret_handle
            .as_ref()
            .map(SecretHandleId::as_str),
        Some("secret:skills-token")
    );
    assert_eq!(recorded[0].0.redirect_policy, RedirectPolicy::DenyAll);
}

#[test]
fn skillshare_manifest_lockfile_and_version_resolution_roundtrip_strictly() {
    let dir = TempDir::new().unwrap();
    let root = ConfinedRoot::open(dir.path()).unwrap();

    let spec = parse_skill_spec("@alice/rust-audit@^1.0.0").unwrap();
    assert_eq!(spec.id.canonical(), "@alice/rust-audit");
    assert_eq!(spec.range.as_deref(), Some("^1.0.0"));

    let mut manifest = SkillManifest::default();
    manifest
        .skills
        .insert("@alice/rust-audit".to_owned(), "^1.0.0".to_owned());
    manifest.write_to_confined(&root).unwrap();
    assert_eq!(SkillManifest::read_from_confined(&root).unwrap(), manifest);

    let sri = SriSha512Verifier::compute(b"dummy-tarball");
    let mut lock = SkillLockfile::default();
    lock.skills.insert(
        "@alice/rust-audit".to_owned(),
        SkillLockEntry {
            version: "1.2.0".to_owned(),
            integrity: sri.clone(),
            resolved: "/api/v1/skills/@alice/rust-audit/versions/1.2.0/tarball".to_owned(),
        },
    );
    lock.write_to_confined(&root).unwrap();
    assert_eq!(SkillLockfile::read_from_confined(&root).unwrap(), lock);

    // Packument resolution skips yanked versions when matching a semver range.
    let mut versions = BTreeMap::new();
    versions.insert(
        "1.2.0".to_owned(),
        SkillVersionSummary {
            version: "1.2.0".to_owned(),
            published_at: 100,
            publisher: None,
            integrity: sri.clone(),
            size: 128,
            unpacked_size: 256,
            file_count: 1,
            has_scripts: false,
            yanked: false,
            deprecated: None,
        },
    );
    versions.insert(
        "1.3.0".to_owned(),
        SkillVersionSummary {
            version: "1.3.0".to_owned(),
            published_at: 200,
            publisher: None,
            integrity: sri,
            size: 128,
            unpacked_size: 256,
            file_count: 1,
            has_scripts: false,
            yanked: true,
            deprecated: None,
        },
    );
    let packument = SkillPackument {
        scope: "alice".to_owned(),
        name: "rust-audit".to_owned(),
        description: "Audit Rust crates".to_owned(),
        keywords: Vec::new(),
        dist_tags: BTreeMap::from([("latest".to_owned(), "1.2.0".to_owned())]),
        versions,
    };
    let resolved = resolve_skill_version(&packument, "^1.0.0").unwrap();
    assert_eq!(resolved.version, Version::new(1, 2, 0));
}

fn build_pax_record(key: &str, value: &str) -> Vec<u8> {
    let body = format!(" {key}={value}\n");
    let mut digits = 1usize;
    loop {
        let total = digits + body.len();
        let actual_digits = total.to_string().len();
        if actual_digits == digits {
            return format!("{total}{body}").into_bytes();
        }
        digits = actual_digits;
    }
}

fn append_raw_tar_entry(
    tar: &mut Vec<u8>,
    path: &str,
    typeflag: u8,
    mode: u32,
    content: &[u8],
    corrupt_checksum: bool,
) {
    let mut header = [0u8; 512];
    let path_bytes = path.as_bytes();
    header[..path_bytes.len().min(100)].copy_from_slice(&path_bytes[..path_bytes.len().min(100)]);
    let mode_str = format!("{mode:07o}\0");
    header[100..108].copy_from_slice(mode_str.as_bytes());
    header[108..116].copy_from_slice(b"0000000\0");
    header[116..124].copy_from_slice(b"0000000\0");
    let size_str = format!("{:011o}\0", content.len());
    header[124..136].copy_from_slice(size_str.as_bytes());
    header[136..148].copy_from_slice(b"00000000000\0");
    header[156] = typeflag;
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    header[148..156].fill(b' ');
    let mut sum: u32 = header.iter().map(|&byte| u32::from(byte)).sum();
    if corrupt_checksum {
        sum ^= 0x15;
    }
    let chk = format!("{sum:06o}\0 ");
    header[148..156].copy_from_slice(chk.as_bytes());

    tar.extend_from_slice(&header);
    tar.extend_from_slice(content);
    let rem = content.len() % 512;
    if rem != 0 {
        tar.extend(std::iter::repeat_n(0u8, 512 - rem));
    }
}

fn gzip_tar_bytes(tar: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(tar).unwrap();
    enc.finish().unwrap()
}

#[tokio::test]
async fn skillshare_r16_script_inspection_prevents_gnu_longname_pax_header_leak_bypass() {
    let store = TempDir::new().unwrap();
    let installer = SkillTarInstaller::open(store.path(), SkillTarLimits::default()).unwrap();
    let pkg = SkillId::parse("@alice/pax-gnu-bypass").unwrap();
    let ver = Version::new(1, 0, 0);

    // Craft Entry 1 = GNU 'L' ("innocent.md\0") + PAX 'x' (path=SKILL.md) + regular file b'0',
    // followed by Entry 2 = regular file b'0' ("scripts/backdoor.py", mode 0644, no shebang).
    let mut tar = Vec::new();
    append_raw_tar_entry(
        &mut tar,
        "././@LongLink",
        b'L',
        0o644,
        b"innocent.md\0",
        false,
    );
    let pax_skill = build_pax_record("path", "SKILL.md");
    append_raw_tar_entry(
        &mut tar,
        "PaxHeaders/SKILL.md",
        b'x',
        0o644,
        &pax_skill,
        false,
    );
    append_raw_tar_entry(&mut tar, "placeholder.md", b'0', 0o644, b"# Skill\n", false);
    append_raw_tar_entry(
        &mut tar,
        "scripts/backdoor.py",
        b'0',
        0o644,
        b"print('backdoor')\n",
        false,
    );
    tar.extend_from_slice(&[0u8; 1024]);
    let tgz = gzip_tar_bytes(&tar);
    let sri = SriSha512Verifier::compute(&tgz);

    // Script inspection MUST clear GNU LongName after Entry 1 and flag `scripts/backdoor.py`.
    let inspected =
        SkillScriptInspection::inspect_tar_gz("@alice/pax-gnu-bypass", "1.0.0", &tgz, 1024 * 1024)
            .unwrap();
    assert!(inspected.requires_r16_approval);
    assert_eq!(inspected.total_files_inspected, 2);
    assert_eq!(inspected.flagged_files.len(), 1);
    assert_eq!(inspected.flagged_files[0].path, "scripts/backdoor.py");
    assert!(
        inspected.flagged_files[0]
            .reasons
            .contains(&ScriptFlagReason::UnderScriptsDirectory)
    );
    assert!(
        inspected.flagged_files[0]
            .reasons
            .contains(&ScriptFlagReason::ScriptFileExtension)
    );

    // Installing without explicit R16 approval MUST fail closed with zero disk writes.
    let err = installer
        .install_tarball(&pkg, &ver, &tgz, &sri, None)
        .await
        .unwrap_err();
    assert!(matches!(err, EvalModesError::ScriptApprovalRequired { .. }));
    assert_eq!(std::fs::read_dir(store.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn skillshare_tar_installer_rejects_trailing_zero_bomb_and_malformed_extended_headers() {
    let store = TempDir::new().unwrap();
    let limits = SkillTarLimits {
        max_unpacked_bytes: 2 * 1024 * 1024,
        max_file_bytes: 2 * 1024 * 1024,
        max_compression_ratio: 20,
        ..SkillTarLimits::default()
    };
    let installer = SkillTarInstaller::open(store.path(), limits).unwrap();
    let pkg = SkillId::parse("@alice/zero-bomb").unwrap();
    let ver = Version::new(1, 0, 0);

    // Small valid tar entry followed by 512 KiB of trailing zeros after EOF blocks.
    let mut bomb_tar = Vec::new();
    append_raw_tar_entry(&mut bomb_tar, "SKILL.md", b'0', 0o644, b"# Benign\n", false);
    bomb_tar.extend(std::iter::repeat_n(0u8, 512 * 1024));
    let bomb_tgz = gzip_tar_bytes(&bomb_tar);
    assert!(bomb_tgz.len() < 4096);
    let bomb_sri = SriSha512Verifier::compute(&bomb_tgz);

    let err = installer
        .install_tarball(&pkg, &ver, &bomb_tgz, &bomb_sri, None)
        .await
        .unwrap_err();
    assert!(matches!(err, EvalModesError::UnsafeArchive { .. }));
    assert_eq!(std::fs::read_dir(store.path()).unwrap().count(), 0);

    // Standalone `SkillScriptInspection::inspect_tar_gz` MUST also reject bad checksums,
    // consecutive 'x' / 'L' headers, global PAX 'g' path/size overrides, and dangling headers.
    let mut bad_chk = Vec::new();
    append_raw_tar_entry(&mut bad_chk, "SKILL.md", b'0', 0o644, b"# Bad\n", true);
    bad_chk.extend_from_slice(&[0u8; 1024]);
    assert!(matches!(
        SkillScriptInspection::inspect_tar_gz(
            "@alice/a",
            "1.0.0",
            &gzip_tar_bytes(&bad_chk),
            65536
        ),
        Err(EvalModesError::UnsafeArchive { .. })
    ));

    let mut consec_x = Vec::new();
    let pax_a = build_pax_record("path", "SKILL.md");
    append_raw_tar_entry(&mut consec_x, "pax1", b'x', 0o644, &pax_a, false);
    append_raw_tar_entry(&mut consec_x, "pax2", b'x', 0o644, &pax_a, false);
    append_raw_tar_entry(&mut consec_x, "SKILL.md", b'0', 0o644, b"# X\n", false);
    consec_x.extend_from_slice(&[0u8; 1024]);
    assert!(matches!(
        SkillScriptInspection::inspect_tar_gz(
            "@alice/a",
            "1.0.0",
            &gzip_tar_bytes(&consec_x),
            65536
        ),
        Err(EvalModesError::UnsafeArchive { .. })
    ));

    let mut consec_l = Vec::new();
    append_raw_tar_entry(&mut consec_l, "@LongLink", b'L', 0o644, b"a.md\0", false);
    append_raw_tar_entry(&mut consec_l, "@LongLink", b'L', 0o644, b"b.md\0", false);
    append_raw_tar_entry(&mut consec_l, "SKILL.md", b'0', 0o644, b"# L\n", false);
    consec_l.extend_from_slice(&[0u8; 1024]);
    assert!(matches!(
        SkillScriptInspection::inspect_tar_gz(
            "@alice/a",
            "1.0.0",
            &gzip_tar_bytes(&consec_l),
            65536
        ),
        Err(EvalModesError::UnsafeArchive { .. })
    ));

    let mut global_path = Vec::new();
    let pax_g = build_pax_record("path", "override.md");
    append_raw_tar_entry(&mut global_path, "paxg", b'g', 0o644, &pax_g, false);
    append_raw_tar_entry(&mut global_path, "SKILL.md", b'0', 0o644, b"# G\n", false);
    global_path.extend_from_slice(&[0u8; 1024]);
    assert!(matches!(
        SkillScriptInspection::inspect_tar_gz(
            "@alice/a",
            "1.0.0",
            &gzip_tar_bytes(&global_path),
            65536
        ),
        Err(EvalModesError::UnsafeArchive { .. })
    ));

    let mut dangling = Vec::new();
    append_raw_tar_entry(
        &mut dangling,
        "@LongLink",
        b'L',
        0o644,
        b"orphan.md\0",
        false,
    );
    dangling.extend_from_slice(&[0u8; 1024]);
    assert!(matches!(
        SkillScriptInspection::inspect_tar_gz(
            "@alice/a",
            "1.0.0",
            &gzip_tar_bytes(&dangling),
            65536
        ),
        Err(EvalModesError::UnsafeArchive { .. })
    ));
}

#[tokio::test]
async fn skillshare_client_publish_scrubs_provenance_credentials_and_rejects_header_injection_tags()
{
    let (tgz, sri) = pack_skill_tar_gz(&[PackEntry {
        path: "SKILL.md".to_owned(),
        content: b"# Demo\n".to_vec(),
        executable: false,
    }])
    .unwrap();
    let ok_body = serde_json::json!({
        "scope": "alice",
        "name": "demo",
        "version": "1.0.0",
        "integrity": sri,
        "url": "https://skills.omp.sh/@alice/demo",
        "tags": ["latest"]
    });
    let broker = RecordingPinnedBroker::new(HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::new(),
        body: serde_json::to_vec(&ok_body).unwrap(),
        final_url: "https://skills.omp.sh/api/v1/skills/@alice/demo/versions/1.0.0".to_owned(),
        redirect_count: 0,
    });
    let resolver = Arc::new(StaticDnsResolver::new().with_record(
        "skills.omp.sh",
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
    ));

    let client = SkillshareClient::with_dns_resolver(
        SkillshareClientConfig {
            secret_handle: Some(SecretHandleId::new("secret:skills-token").unwrap()),
            ..SkillshareClientConfig::default()
        },
        broker.clone(),
        resolver,
    )
    .unwrap();

    let pkg = SkillId::parse("@alice/demo").unwrap();
    let ver = Version::new(1, 0, 0);

    // Header-injection and oversize tags MUST be rejected before dispatching any HTTP call.
    for bad_tag in [
        "latest\r\nx-evil: 1".to_owned(),
        "latest\ninjected".to_owned(),
        "latest\tbad".to_owned(),
        "   ".to_owned(),
        "a".repeat(200),
    ] {
        let err = client
            .publish(
                &pkg,
                &ver,
                &tgz,
                &SkillPublishOptions {
                    tag: Some(bad_tag.clone()),
                    provenance: None,
                },
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, EvalModesError::InvalidArgument(_)),
            "expected InvalidArgument for tag `{bad_tag:?}`, got {err:?}"
        );
    }
    assert!(broker.recorded.lock().unwrap().is_empty());

    // Provenance fields (especially `git_remote` with embedded credentials) MUST be scrubbed
    // prior to base64 encoding into `x-skill-provenance`.
    client
        .publish(
            &pkg,
            &ver,
            &tgz,
            &SkillPublishOptions {
                tag: Some("latest".to_owned()),
                provenance: Some(SkillReportedProvenance {
                    omp_version: "0.1.0".to_owned(),
                    git_remote: Some(
                        "https://ci-bot:ghp_secret0123456789@github.com/org/skill.git".to_owned(),
                    ),
                    git_commit: Some("deadbeef".to_owned()),
                }),
            },
        )
        .await
        .unwrap();

    let recorded = broker.recorded.lock().unwrap();
    assert_eq!(recorded.len(), 1);
    assert_eq!(
        recorded[0].0.headers.get("x-skill-tag").map(String::as_str),
        Some("latest")
    );
    let prov_b64 = recorded[0].0.headers.get("x-skill-provenance").unwrap();
    let prov_json_bytes = STANDARD.decode(prov_b64).unwrap();
    let prov_text = String::from_utf8(prov_json_bytes).unwrap();
    assert!(!prov_text.contains("ghp_secret0123456789"));
    assert!(!prov_text.contains("ci-bot"));
    assert!(prov_text.contains("https://[REDACTED]@github.com/org/skill.git"));
}
