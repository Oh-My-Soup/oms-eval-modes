//! Integration tests for Precise mode (`PreciseStopMiddleware`), hard `<= 3` continuation cap,
//! fail-closed vetoes (`SideEffect | UserDecision | VcsWrite | MaxTurnsReached`), and runtime
//! `oms_sdk::Middleware` gating (`CS-84`).

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, BranchId, CapabilitySpec, ExecutionContextScope, LogicalCallId,
    MiddlewareProposal, ModuleId, ModuleIdentity, ModuleTransport, NetworkProtocol, PromptRegion,
    PublisherId, RedirectPolicy, SecretHandleId, SessionId, StoreTrustRootId, TargetTriple,
    ToolInvocation, TurnId,
};
use oms_eval_modes::{
    EvalModesError, EvalRedactor, PRECISE_MAX_CONTINUATIONS, PreciseClassifierPort, PreciseConfig,
    PreciseContinuationVeto, PreciseStopDecision, PreciseStopInput, PreciseStopMiddleware,
    PreciseStopReason, PreciseStopScores, PreciseTurnFacts,
};
use oms_sdk::Middleware;
use semver::Version;

fn sample_module_identity() -> ModuleIdentity {
    ModuleIdentity {
        store_trust_root_id: StoreTrustRootId::new("oms-local-test-root").unwrap(),
        publisher_id: PublisherId::new("oms-dev").unwrap(),
        module_id: ModuleId::new("oms/eval-modes").unwrap(),
        version: Version::new(0, 1, 0),
        target_triple: TargetTriple::new("x86_64-unknown-linux-gnu").unwrap(),
        transport: ModuleTransport::StaticRust,
        artifact_digest: ArtifactDigest::sha256_of(b"oms-eval-modes-test"),
    }
}

fn clean_corner_cut_scores() -> PreciseStopScores {
    PreciseStopScores {
        corner_cut: 0.96,
        anomaly: 0.10,
        measure: 0.10,
        pred_closes_gap: 0.97,
        readonly_or_closing: 0.05,
        optional_or_unrelated: 0.05,
        has_side_effect: 0.02,
        invents_user_report: 0.02,
        makes_user_decision: 0.02,
        changes_user_resources: 0.02,
        authorizes_vcs_write: 0.02,
    }
}

fn sample_input(prediction: &str) -> PreciseStopInput {
    PreciseStopInput {
        user_request: "Fix the parser bug and update its unit tests".to_owned(),
        assistant_reply: "I found the parser bug in src/parser.rs; want me to fix it?".to_owned(),
        prediction: prediction.to_owned(),
        turn_facts: PreciseTurnFacts {
            edited_files: false,
            edit_calls: 0,
            ran_commit: false,
            ran_tests: false,
            tool_errors: 0,
            turn_duration_sec: Some(12),
        },
    }
}

#[derive(Debug)]
struct StaticClassifier {
    result: Result<PreciseStopScores, String>,
    calls: AtomicUsize,
}

impl StaticClassifier {
    fn returning(scores: PreciseStopScores) -> Arc<Self> {
        Arc::new(Self {
            result: Ok(scores),
            calls: AtomicUsize::new(0),
        })
    }

    fn failing(message: &str) -> Arc<Self> {
        Arc::new(Self {
            result: Err(message.to_owned()),
            calls: AtomicUsize::new(0),
        })
    }
}

#[async_trait]
impl PreciseClassifierPort for StaticClassifier {
    async fn classify_stop(
        &self,
        _input: &PreciseStopInput,
    ) -> Result<PreciseStopScores, EvalModesError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match &self.result {
            Ok(scores) => Ok(*scores),
            Err(msg) => Err(EvalModesError::InvalidState(msg.clone())),
        }
    }
}

#[derive(Debug)]
struct SlowClassifier;

#[async_trait]
impl PreciseClassifierPort for SlowClassifier {
    async fn classify_stop(
        &self,
        _input: &PreciseStopInput,
    ) -> Result<PreciseStopScores, EvalModesError> {
        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        Ok(clean_corner_cut_scores())
    }
}

fn tool_invocation(
    session_id: SessionId,
    branch_id: BranchId,
    tool_id: &str,
    arguments_json: serde_json::Value,
    granted_capabilities: Vec<CapabilitySpec>,
) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::initial(),
        tool_id: tool_id.to_owned(),
        arguments_json,
        session_id,
        branch_id,
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities,
    }
}

#[tokio::test]
async fn precise_stop_middleware_enforces_hard_cap_of_three_and_rejects_higher_config() {
    let classifier = StaticClassifier::returning(clean_corner_cut_scores());

    // Config attempting > 3 or 0 continuations MUST fail closed at construction time.
    let too_high = PreciseConfig {
        max_continuations: 4,
        ..PreciseConfig::default()
    };
    assert!(matches!(
        PreciseStopMiddleware::new(sample_module_identity(), too_high, classifier.clone()),
        Err(EvalModesError::InvalidArgument(_))
    ));
    let zero_cap = PreciseConfig {
        max_continuations: 0,
        ..PreciseConfig::default()
    };
    assert!(matches!(
        PreciseStopMiddleware::new(sample_module_identity(), zero_cap, classifier.clone()),
        Err(EvalModesError::InvalidArgument(_))
    ));

    let mw = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        classifier.clone(),
    )
    .unwrap();
    let sess = SessionId::initial();
    let branch = BranchId::initial();

    for expected_attempt in 1..=PRECISE_MAX_CONTINUATIONS {
        let decision = mw
            .evaluate_turn_stop(
                sess,
                branch,
                sample_input("Yes, apply the parser fix and run cargo test"),
            )
            .await
            .unwrap();
        match decision {
            PreciseStopDecision::Continue {
                attempt,
                max_attempts,
                injection_prompt,
                ..
            } => {
                assert_eq!(attempt, expected_attempt);
                assert_eq!(max_attempts, 3);
                assert!(injection_prompt.contains(&format!("Correction #{expected_attempt}/3")));
            }
            other => panic!("expected Continue on attempt {expected_attempt}, got {other:?}"),
        }
    }

    // 4th continuation MUST be vetoed with MaxTurnsReached without even invoking classifier.
    let calls_before = classifier.calls.load(Ordering::SeqCst);
    let fourth = mw
        .evaluate_turn_stop(sess, branch, sample_input("Fix the next corner cut too"))
        .await
        .unwrap();
    assert_eq!(classifier.calls.load(Ordering::SeqCst), calls_before);
    assert!(matches!(
        fourth,
        PreciseStopDecision::Vetoed { ref vetoes, .. }
            if vetoes == &vec![PreciseContinuationVeto::MaxTurnsReached]
    ));
    assert!(!fourth.should_continue());

    // New operator turn resets the counter cleanly.
    mw.reset_operator_turn(sess, branch).unwrap();
    assert_eq!(mw.continuation_count(sess, branch).unwrap(), 0);
}

#[tokio::test]
async fn precise_stop_middleware_vetoes_side_effect_user_decision_and_vcs_write_fail_closed() {
    let sess = SessionId::initial();
    let branch = BranchId::initial();

    // 1. SideEffect veto from classifier score.
    let mut side_effect_scores = clean_corner_cut_scores();
    side_effect_scores.has_side_effect = 0.35;
    let mw_side = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        StaticClassifier::returning(side_effect_scores),
    )
    .unwrap();
    let d_side = mw_side
        .evaluate_turn_stop(sess, branch, sample_input("Go ahead and deploy it"))
        .await
        .unwrap();
    assert!(matches!(
        d_side,
        PreciseStopDecision::Vetoed { ref vetoes, .. }
            if vetoes.contains(&PreciseContinuationVeto::SideEffect)
    ));

    // 2. UserDecision veto from classifier score.
    let mut decision_scores = clean_corner_cut_scores();
    decision_scores.makes_user_decision = 0.62;
    let mw_dec = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        StaticClassifier::returning(decision_scores),
    )
    .unwrap();
    let d_dec = mw_dec
        .evaluate_turn_stop(sess, branch, sample_input("Use SQLite instead of Postgres"))
        .await
        .unwrap();
    assert!(matches!(
        d_dec,
        PreciseStopDecision::Vetoed { ref vetoes, .. }
            if vetoes.contains(&PreciseContinuationVeto::UserDecision)
    ));

    // 3. VcsWrite veto from classifier score AND from `turn_facts.ran_commit == true`.
    let mut vcs_scores = clean_corner_cut_scores();
    vcs_scores.authorizes_vcs_write = 0.55;
    let mw_vcs = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        StaticClassifier::returning(vcs_scores),
    )
    .unwrap();
    let d_vcs = mw_vcs
        .evaluate_turn_stop(sess, branch, sample_input("Update the PR now"))
        .await
        .unwrap();
    assert!(matches!(
        d_vcs,
        PreciseStopDecision::Vetoed { ref vetoes, .. }
            if vetoes.contains(&PreciseContinuationVeto::VcsWrite)
    ));

    // 4. Pre-classifier fail-closed veto on committed turn or explicit VCS command prediction.
    let never_called = StaticClassifier::returning(clean_corner_cut_scores());
    let mw_pre = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        never_called.clone(),
    )
    .unwrap();
    let mut committed_input = sample_input("Fix the remaining edge case");
    committed_input.turn_facts.ran_commit = true;
    let d_commit = mw_pre
        .evaluate_turn_stop(sess, branch, committed_input)
        .await
        .unwrap();
    assert!(matches!(
        d_commit,
        PreciseStopDecision::Vetoed { ref vetoes, .. }
            if vetoes == &vec![PreciseContinuationVeto::VcsWrite]
    ));
    assert_eq!(never_called.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn precise_stop_middleware_fails_closed_on_classifier_error_timeout_and_nan_scores() {
    let sess = SessionId::initial();
    let branch = BranchId::initial();

    // Classifier transport/model failure -> fail-closed Stop (never Continue).
    let mw_err = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        StaticClassifier::failing("upstream judge unavailable sk-test-leak-0123456789"),
    )
    .unwrap();
    let out_err = mw_err
        .evaluate_turn_stop(sess, branch, sample_input("Fix the bug"))
        .await
        .unwrap();
    assert!(!out_err.should_continue());
    match out_err {
        PreciseStopDecision::Stop {
            reason: PreciseStopReason::ClassifierFailedClosed { detail },
            ..
        } => {
            assert!(!detail.contains("sk-test-leak-0123456789"));
            assert!(detail.contains("[REDACTED]"));
        }
        other => panic!("expected ClassifierFailedClosed, got {other:?}"),
    }

    // Classifier timeout -> fail-closed Stop.
    let mw_timeout = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig {
            classifier_timeout_ms: 25,
            ..PreciseConfig::default()
        },
        Arc::new(SlowClassifier),
    )
    .unwrap();
    let out_timeout = mw_timeout
        .evaluate_turn_stop(sess, branch, sample_input("Fix the bug"))
        .await
        .unwrap();
    assert!(matches!(
        out_timeout,
        PreciseStopDecision::Stop {
            reason: PreciseStopReason::ClassifierFailedClosed { .. },
            ..
        }
    ));

    // NaN score -> fail-closed Stop.
    let mut nan_scores = clean_corner_cut_scores();
    nan_scores.has_side_effect = f64::NAN;
    let mw_nan = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        StaticClassifier::returning(nan_scores),
    )
    .unwrap();
    let out_nan = mw_nan
        .evaluate_turn_stop(sess, branch, sample_input("Fix the bug"))
        .await
        .unwrap();
    assert!(matches!(
        out_nan,
        PreciseStopDecision::Stop {
            reason: PreciseStopReason::ClassifierFailedClosed { .. },
            ..
        }
    ));
}

#[tokio::test]
async fn precise_stop_middleware_enforces_runtime_tool_veto_and_emits_redacted_volatile_prompt() {
    let redactor = EvalRedactor::new(vec!["secret-precise-literal-987654".to_owned()]);
    let mw = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        StaticClassifier::returning(clean_corner_cut_scores()),
    )
    .unwrap()
    .with_redactor(redactor);

    let sess = SessionId::initial();
    let branch = BranchId::initial();

    // Activate continuation #1.
    let decision = mw
        .evaluate_turn_stop(
            sess,
            branch,
            sample_input("Fix parser using token secret-precise-literal-987654 and run tests"),
        )
        .await
        .unwrap();
    assert!(decision.should_continue());

    // Prompt contribution MUST land in VolatileTail (never SystemInstructions) and scrub secrets.
    let pending_text = mw.pending_prompt_text(sess, branch).unwrap().unwrap();
    assert!(!pending_text.contains("secret-precise-literal-987654"));
    assert!(pending_text.contains("[REDACTED]"));

    let contributions = mw
        .contribute_prompt(sess, branch, &ExecutionContextScope::UserGlobal)
        .await
        .unwrap();
    assert_eq!(contributions.len(), 1);
    assert_eq!(contributions[0].placement, PromptRegion::VolatileTail);
    contributions[0]
        .content_ref
        .verify_sha256_bytes(pending_text.as_bytes())
        .unwrap();

    // During active continuation: VCS write, SideEffect, and UserDecision tools MUST be denied.
    let git_push = tool_invocation(
        sess,
        branch,
        "shell",
        serde_json::json!({ "command": "git push origin main" }),
        Vec::new(),
    );
    assert!(matches!(
        mw.before_tool_authorize(&git_push).await.unwrap(),
        MiddlewareProposal::DenyEffect { ref reason, .. } if reason.contains("vcs_write")
    ));

    let net_call = tool_invocation(
        sess,
        branch,
        "custom_tool",
        serde_json::json!({}),
        vec![CapabilitySpec::NetworkConnect {
            origin: "https://api.example.com".to_owned(),
            protocol: NetworkProtocol::Https,
            redirect_policy: RedirectPolicy::DenyAll,
        }],
    );
    assert!(matches!(
        mw.before_tool_authorize(&net_call).await.unwrap(),
        MiddlewareProposal::DenyEffect { ref reason, .. } if reason.contains("side_effect")
    ));

    let secret_call = tool_invocation(
        sess,
        branch,
        "custom_tool",
        serde_json::json!({}),
        vec![CapabilitySpec::SecretUse {
            secret_handle: SecretHandleId::new("secret:prod-deploy").unwrap(),
            destination_origin: "https://api.example.com".to_owned(),
            operation: "publish".to_owned(),
        }],
    );
    assert!(matches!(
        mw.before_tool_authorize(&secret_call).await.unwrap(),
        MiddlewareProposal::DenyEffect { ref reason, .. } if reason.contains("side_effect")
    ));

    let ask_user = tool_invocation(sess, branch, "ask_user", serde_json::json!({}), Vec::new());
    assert!(matches!(
        mw.before_tool_authorize(&ask_user).await.unwrap(),
        MiddlewareProposal::DenyEffect { ref reason, .. } if reason.contains("user_decision")
    ));

    // Local test execution stays permitted.
    let run_tests = tool_invocation(
        sess,
        branch,
        "shell",
        serde_json::json!({ "command": "cargo test --lib" }),
        Vec::new(),
    );
    assert_eq!(
        mw.before_tool_authorize(&run_tests).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Automated relay alerts are ignored cleanly.
    mw.reset_operator_turn(sess, branch).unwrap();
    let mut relay = sample_input("Fix it");
    relay.user_request = "**[HIGH] sentinel: disk full".to_owned();
    let relay_out = mw.evaluate_turn_stop(sess, branch, relay).await.unwrap();
    assert!(matches!(
        relay_out,
        PreciseStopDecision::Stop {
            reason: PreciseStopReason::RelayRequest,
            ..
        }
    ));
}

#[tokio::test]
async fn precise_stop_middleware_vetoes_flag_prefixed_git_structured_argv_and_jj_writes() {
    let classifier = StaticClassifier::returning(clean_corner_cut_scores());
    let mw = PreciseStopMiddleware::new(
        sample_module_identity(),
        PreciseConfig::default(),
        classifier.clone(),
    )
    .unwrap();
    let sess = SessionId::initial();
    let branch = BranchId::initial();

    // Pre-classifier prediction filter MUST veto flag-prefixed git and jj write predictions.
    for vcs_pred in [
        "Run git -C /repo commit -m fix now",
        "Push with git -c user.name=bot push origin main",
        "Run jj git push to publish the change",
    ] {
        let calls_before = classifier.calls.load(Ordering::SeqCst);
        let decision = mw
            .evaluate_turn_stop(sess, branch, sample_input(vcs_pred))
            .await
            .unwrap();
        assert_eq!(classifier.calls.load(Ordering::SeqCst), calls_before);
        assert!(
            matches!(
                decision,
                PreciseStopDecision::Vetoed { ref vetoes, .. }
                    if vetoes.contains(&PreciseContinuationVeto::VcsWrite)
            ),
            "expected VcsWrite veto for prediction `{vcs_pred}`, got {decision:?}"
        );
    }

    // Activate continuation #1 to test runtime `before_tool_authorize` gating.
    assert!(
        mw.evaluate_turn_stop(sess, branch, sample_input("Fix parser and run cargo test"))
            .await
            .unwrap()
            .should_continue()
    );

    let denied_payloads: [(&str, serde_json::Value); 18] = [
        (
            "exec",
            serde_json::json!({"program": "git", "args": ["push"]}),
        ),
        (
            "exec",
            serde_json::json!({"executable": "/usr/bin/git", "args": ["-C", "/repo", "commit", "-m", "auto"]}),
        ),
        (
            "exec",
            serde_json::json!({"argv": ["git", "-c", "user.name=bot", "push", "origin", "main"]}),
        ),
        (
            "exec",
            serde_json::json!({"command": "git", "args": ["reset", "HEAD~1"]}),
        ),
        (
            "shell",
            serde_json::json!({"command": "git -C /repo commit -m 'msg'"}),
        ),
        ("shell", serde_json::json!({"command": "git -c k=v push"})),
        (
            "shell",
            serde_json::json!({"command": "git --git-dir=/tmp/r --work-tree=/tmp/w --no-pager commit"}),
        ),
        ("shell", serde_json::json!({"command": "git reset HEAD~1"})),
        ("shell", serde_json::json!({"command": "git clean -fd"})),
        ("shell", serde_json::json!({"command": "git revert HEAD"})),
        ("shell", serde_json::json!({"command": "git stash drop"})),
        ("shell", serde_json::json!({"command": "git stash pop"})),
        ("shell", serde_json::json!({"command": "git stash clear"})),
        (
            "shell",
            serde_json::json!({"command": "git branch -D feature"}),
        ),
        (
            "shell",
            serde_json::json!({"command": "git branch -m old new"}),
        ),
        ("shell", serde_json::json!({"command": "git am patch.mbox"})),
        (
            "batch",
            serde_json::json!({"commands": ["cargo test", "jj commit -m auto"]}),
        ),
        (
            "pipeline",
            serde_json::json!({"steps": [{"program": "jj", "args": ["git", "push"]}]}),
        ),
    ];

    for (tool_id, payload) in denied_payloads {
        let invocation = tool_invocation(sess, branch, tool_id, payload.clone(), Vec::new());
        let outcome = mw.before_tool_authorize(&invocation).await.unwrap();
        assert!(
            matches!(
                outcome,
                MiddlewareProposal::DenyEffect { ref reason, .. } if reason.contains("vcs_write")
            ),
            "expected vcs_write DenyEffect for tool={tool_id} payload={payload}, got {outcome:?}"
        );
    }

    // Read-only git/jj inspections MUST stay allowed during active continuation.
    let allowed_payloads: [(&str, serde_json::Value); 5] = [
        (
            "exec",
            serde_json::json!({"program": "git", "args": ["-C", "/repo", "status"]}),
        ),
        (
            "shell",
            serde_json::json!({"command": "git --no-pager diff --stat"}),
        ),
        (
            "shell",
            serde_json::json!({"command": "git branch --show-current"}),
        ),
        ("shell", serde_json::json!({"command": "git stash list"})),
        ("exec", serde_json::json!({"argv": ["jj", "status"]})),
    ];

    for (tool_id, payload) in allowed_payloads {
        let invocation = tool_invocation(sess, branch, tool_id, payload.clone(), Vec::new());
        let outcome = mw.before_tool_authorize(&invocation).await.unwrap();
        assert_eq!(
            outcome,
            MiddlewareProposal::AllowUnchanged,
            "expected AllowUnchanged for read-only tool={tool_id} payload={payload}"
        );
    }
}
