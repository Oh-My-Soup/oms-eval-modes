# oms-eval-modes

Standalone opt-in Rust crate providing evaluation hillclimbing (`ratchet`), corner-cut stop gating
(`precise`), audited continual refinement (`refine`), and hardened Skillshare registry installation
(`skillshare`) for OMS.

## Cargo Features

Every subsystem is independently opt-in (all four are enabled by default in this standalone crate):

- `ratchet`: Host-side eval hillclimb controller (`RatchetController`), frozen stratified
  train/test splits, SHA-256 stage approval hash freshness (`ApprovalHashCheck`), held-out trace
  leakage detection, pure-Rust Student-t 95% confidence interval gating (`student_t_95_gate`), and
  fail-closed guardrail verdicts (`GuardrailVerdict`).
- `precise`: `oms_sdk::Middleware` corner-cut stop gate (`PreciseStopMiddleware`), pluggable
  classifier seam (`PreciseClassifierPort`), hard `<= 3` turn auto-continuation cap, and
  fail-closed runtime vetoes (`PreciseContinuationVeto::SideEffect | UserDecision | VcsWrite |
  MaxTurnsReached`).
- `refine`: Continual harness trajectory planner (`RefinementPlanner`), immutable proposals
  (`RefinementProposal` / `RefinementOp`), base-system-prompt immutability enforcement, confined
  snapshot application (`apply_and_snapshot`), append-only audit log (`RefinementLog` over
  `refinements.jsonl`), and byte-exact / entry-wise atomic rollback (`rollback_refinement`).
- `skillshare`: Strictly DNS-pinned registry client (`SkillshareClient` dispatching exclusively
  through `oms_sdk::HttpCredentialBroker::execute_http_pinned` with `RedirectPolicy::DenyAll`),
  manifest and lockfile management (`SkillManifest`, `SkillLockfile`), pre-unpack constant-time SRI
  SHA-512 verification (`SriSha512Verifier`), confined `.tar.gz` extraction (`SkillTarInstaller`
  over `oms_platform_fs_safe::ConfinedRoot`), and executable script inspection
  (`SkillScriptInspection`) gated by `TrustedApprovalChannel`.

## Security Invariants

- `#![forbid(unsafe_code)]` across the entire crate.
- Zero ambient `std::fs` path joining on untrusted inputs: state persistence and archive extraction
  execute strictly beneath `ConfinedRoot` directory handles.
- Secret redaction via `oms-redaction-kernel` is enforced before disk persistence, prompt
  contributions, diagnostic error excerpts, and outbound requests.
- Outbound Skillshare HTTP requests pin fresh validated socket addresses via
  `HttpCredentialBroker::execute_http_pinned` with `RedirectPolicy::DenyAll` and fail closed if the
  broker does not support socket-address pinning or if any resolved IP is non-global.
- Skillshare tarballs verify SRI SHA-512 digests before decompression or disk writes, reject path
  traversal (`..`), absolute paths, symlinks, hardlinks, devices, reserved metadata, and
  decompression bombs, and require explicit `TrustedApprovalChannel` approval whenever a skill
  contains executable scripts.

## Local Verification

```bash
taplo fmt --check
cargo +nightly-2026-11-22 fmt --all -- --check
cargo clippy --workspace --all-targets -- --deny warnings
cargo clippy --workspace --all-targets --all-features -- --deny warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --all-features
```
