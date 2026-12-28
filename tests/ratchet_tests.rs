//! Integration tests for Ratchet eval hillclimbing, Student-t 95% CI gating, guardrails,
//! stage approval hash freshness, and held-out trace isolation (`CS-84`).

use std::{collections::BTreeMap, sync::Arc};

use oms_contracts::RelativeResourcePath;
use oms_eval_modes::{
    ApprovalStageStatus, Direction, EvalModesError, EvalRedactor, EvalResultRow, GuardrailVerdict,
    InitFlowOptions, MetricVerdict, PlanOptions, RatchetController, RatchetGoal, RatchetStage,
    RatchetState, RoundDecision, StopPolicy, VariantDataset, student_t_95_gate,
};
use oms_sdk::FixedClock;
use tempfile::TempDir;

fn make_case_ids(count: usize) -> BTreeMap<String, String> {
    let mut cases = BTreeMap::new();
    for idx in 0..count {
        let tag = if idx % 2 == 0 { "alpha" } else { "beta" };
        cases.insert(format!("case-{idx:02}"), tag.to_owned());
    }
    cases
}

fn setup_approved_flow(
    workspace: &TempDir,
    state_dir: &TempDir,
    goal: RatchetGoal,
    reps: usize,
) -> (RatchetController, RatchetState) {
    std::fs::create_dir_all(workspace.path().join("eval/cases")).unwrap();
    std::fs::create_dir_all(workspace.path().join("eval/harness")).unwrap();
    std::fs::create_dir_all(workspace.path().join("prompts")).unwrap();
    std::fs::write(
        workspace.path().join("eval/cases/cases.jsonl"),
        "{\"id\":\"c1\"}\n",
    )
    .unwrap();
    std::fs::write(
        workspace.path().join("eval/harness/grader.py"),
        "def grade(x): return True\n",
    )
    .unwrap();
    std::fs::write(workspace.path().join("prompts/system.md"), "initial\n").unwrap();

    let redactor = EvalRedactor::new(vec!["super-secret-eval-token-9999".to_owned()]);
    let controller = RatchetController::open(workspace.path(), state_dir.path())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)))
        .with_redactor(redactor);

    let mut state = controller
        .init_flow(
            "prompt-tune",
            InitFlowOptions {
                cases_paths: vec![RelativeResourcePath::parse("eval/cases").unwrap()],
                harness_paths: vec![RelativeResourcePath::parse("eval/harness").unwrap()],
                change_paths: vec![RelativeResourcePath::parse("prompts/system.md").unwrap()],
                off_limits: Vec::new(),
                command: Some("python eval/harness/run.py {variant} {flow_dir}".to_owned()),
            },
        )
        .unwrap();

    controller
        .apply_plan(
            &mut state,
            PlanOptions {
                goal: Some(goal),
                reps: Some(reps),
                stop: Some(StopPolicy {
                    plateau: 2,
                    max_rounds: Some(10),
                }),
                command: None,
                prices: BTreeMap::new(),
            },
        )
        .unwrap();
    RatchetController::split_cases(&mut state, &make_case_ids(20), 0.5, 42).unwrap();

    for stage in [
        RatchetStage::Inputs,
        RatchetStage::Grader,
        RatchetStage::Plan,
    ] {
        controller.approve_stage(&mut state, stage).unwrap();
    }
    (controller, state)
}

fn build_dataset(
    state: &RatchetState,
    reps: usize,
    train_score: f64,
    test_score: f64,
    latency_train: Option<f64>,
    latency_test: Option<f64>,
) -> VariantDataset {
    let mut rows = Vec::new();
    for (idx, id) in state.train_ids.iter().enumerate() {
        let jitter = f64::from(u32::try_from(idx % 3).unwrap()) * 0.005;
        for rep in 0..reps {
            let mut metrics = BTreeMap::new();
            if let Some(lat) = latency_train {
                metrics.insert("latency_s".to_owned(), lat + jitter);
            }
            rows.push(EvalResultRow {
                prompt_id: id.clone(),
                rep,
                status: None,
                grade: Some(serde_json::json!(train_score + jitter)),
                cost_usd: Some(0.01),
                metrics,
            });
        }
    }
    for (idx, id) in state.test_ids.iter().enumerate() {
        let jitter = f64::from(u32::try_from(idx % 3).unwrap()) * 0.005;
        for rep in 0..reps {
            let mut metrics = BTreeMap::new();
            if let Some(lat) = latency_test {
                metrics.insert("latency_s".to_owned(), lat + jitter);
            }
            rows.push(EvalResultRow {
                prompt_id: id.clone(),
                rep,
                status: None,
                grade: Some(serde_json::json!(test_score + jitter)),
                cost_usd: Some(0.01),
                metrics,
            });
        }
    }
    VariantDataset {
        rows,
        errors: Vec::new(),
        trace_files: Vec::new(),
    }
}

#[test]
fn ratchet_init_rejects_overlapping_change_and_frozen_paths() {
    let workspace = TempDir::new().unwrap();
    let state_dir = TempDir::new().unwrap();
    std::fs::create_dir_all(workspace.path().join("eval/cases")).unwrap();
    std::fs::create_dir_all(workspace.path().join("eval/harness")).unwrap();

    let controller = RatchetController::open(workspace.path(), state_dir.path()).unwrap();
    let err = controller
        .init_flow(
            "overlap-test",
            InitFlowOptions {
                cases_paths: vec![RelativeResourcePath::parse("eval/cases").unwrap()],
                harness_paths: vec![RelativeResourcePath::parse("eval/harness").unwrap()],
                change_paths: vec![RelativeResourcePath::parse("eval/cases/sub.json").unwrap()],
                off_limits: Vec::new(),
                command: None,
            },
        )
        .unwrap_err();
    assert!(matches!(err, EvalModesError::InvalidArgument(_)));
}

#[test]
fn ratchet_split_is_deterministic_stratified_and_freezes_after_baseline() {
    let workspace = TempDir::new().unwrap();
    let state_dir = TempDir::new().unwrap();
    let goal = RatchetGoal {
        target: "score".to_owned(),
        direction: Direction::Higher,
        hold: Vec::new(),
        directions: BTreeMap::new(),
    };
    let (controller, mut state) = setup_approved_flow(&workspace, &state_dir, goal, 1);

    let mut clone_state = state.clone();
    RatchetController::split_cases(&mut clone_state, &make_case_ids(20), 0.5, 42).unwrap();
    assert_eq!(state.train_ids, clone_state.train_ids);
    assert_eq!(state.test_ids, clone_state.test_ids);
    assert_eq!(state.train_ids.len(), 10);
    assert_eq!(state.test_ids.len(), 10);

    let baseline = build_dataset(&state, 1, 0.50, 0.50, None, None);
    let outcome = controller
        .gate_variant(&mut state, "baseline", "baseline", &baseline, None)
        .unwrap();
    assert_eq!(outcome.decision, RoundDecision::Baseline);

    // Re-splitting after baseline is gated MUST fail closed.
    let resplit = RatchetController::split_cases(&mut state, &make_case_ids(20), 0.5, 99);
    assert!(matches!(resplit, Err(EvalModesError::InvalidState(_))));
}

#[test]
fn ratchet_approval_hash_check_detects_missing_current_and_stale_inputs_or_plan() {
    let workspace = TempDir::new().unwrap();
    let state_dir = TempDir::new().unwrap();
    let goal = RatchetGoal {
        target: "score".to_owned(),
        direction: Direction::Higher,
        hold: Vec::new(),
        directions: BTreeMap::new(),
    };
    let (controller, mut state) = setup_approved_flow(&workspace, &state_dir, goal, 1);

    let check_ok = controller.check_approvals(&state).unwrap();
    assert!(check_ok.is_all_current());
    check_ok.require_current().unwrap();

    // Tampering with an input case file after approval MUST immediately mark `inputs` stale.
    std::fs::write(
        workspace.path().join("eval/cases/cases.jsonl"),
        "{\"id\":\"c1\",\"edited\":true}\n",
    )
    .unwrap();
    let check_stale = controller.check_approvals(&state).unwrap();
    assert!(!check_stale.is_all_current());
    assert!(matches!(
        check_stale.stages.get(&RatchetStage::Inputs),
        Some(ApprovalStageStatus::Stale { .. })
    ));
    let stale_dataset = build_dataset(&state, 1, 0.5, 0.5, None, None);
    let gate_err = controller
        .gate_variant(&mut state, "baseline", "baseline", &stale_dataset, None)
        .unwrap_err();
    assert!(matches!(gate_err, EvalModesError::ApprovalStale { .. }));

    // Re-approving inputs restores freshness; removing plan approval reports Missing.
    controller
        .approve_stage(&mut state, RatchetStage::Inputs)
        .unwrap();
    assert!(controller.check_approvals(&state).unwrap().is_all_current());
    state.approvals.remove(&RatchetStage::Plan);
    let missing_err = controller
        .check_approvals(&state)
        .unwrap()
        .require_current()
        .unwrap_err();
    assert!(matches!(
        missing_err,
        EvalModesError::ApprovalMissing { .. }
    ));
}

#[test]
fn ratchet_student_t_95_gate_keeps_dual_split_improvement_and_reverts_overfit_or_noise() {
    let workspace = TempDir::new().unwrap();
    let state_dir = TempDir::new().unwrap();
    let goal = RatchetGoal {
        target: "score".to_owned(),
        direction: Direction::Higher,
        hold: Vec::new(),
        directions: BTreeMap::new(),
    };
    let (controller, mut state) = setup_approved_flow(&workspace, &state_dir, goal, 1);

    let baseline = build_dataset(&state, 1, 0.50, 0.50, None, None);
    let base_out = controller
        .gate_variant(&mut state, "baseline", "baseline", &baseline, None)
        .unwrap();
    assert_eq!(base_out.decision, RoundDecision::Baseline);

    // v1 improves strongly on both train and test -> Keep.
    let v1 = build_dataset(&state, 1, 0.72, 0.71, None, None);
    let v1_out = controller
        .gate_variant(
            &mut state,
            "v1",
            "tighten rubric token=super-secret-eval-token-9999",
            &v1,
            Some(&baseline),
        )
        .unwrap();
    assert_eq!(v1_out.decision, RoundDecision::Keep);
    assert_eq!(v1_out.best.as_ref().unwrap().variant, "v1");
    assert_eq!(
        v1_out.deltas.get("score").unwrap().train.verdict,
        MetricVerdict::Up
    );
    assert_eq!(
        v1_out.deltas.get("score").unwrap().test.verdict,
        MetricVerdict::Up
    );
    // Secret in `change` description MUST be scrubbed in persisted state and rendered status table.
    assert!(!v1_out.status_table.contains("super-secret-eval-token-9999"));
    assert!(v1_out.status_table.contains("[REDACTED]"));

    // v2 improves train only while test stays flat -> Revert (overfit suspect).
    let v2 = build_dataset(&state, 1, 0.90, 0.71, None, None);
    let v2_out = controller
        .gate_variant(&mut state, "v2", "memorize train examples", &v2, Some(&v1))
        .unwrap();
    assert_eq!(v2_out.decision, RoundDecision::Revert);
    assert!(!v2_out.plateau);

    // v3 is flat noise on both splits -> Revert and hits plateau (plateau = 2).
    let v3 = build_dataset(&state, 1, 0.72, 0.71, None, None);
    let v3_out = controller
        .gate_variant(&mut state, "v3", "no-op tweak", &v3, Some(&v1))
        .unwrap();
    assert_eq!(v3_out.decision, RoundDecision::Revert);
    assert!(v3_out.plateau);
    assert!(v3_out.done);

    // Direct pure-Rust Student-t gate check on lower-is-better latency improvement.
    let lat_delta =
        student_t_95_gate(&[-0.4, -0.45, -0.38, -0.42, -0.41], Direction::Lower).unwrap();
    assert_eq!(lat_delta.verdict, MetricVerdict::Up);
}

#[test]
fn ratchet_guardrail_verdict_reverts_regression_and_fails_closed_when_unmeasured() {
    let workspace = TempDir::new().unwrap();
    let state_dir = TempDir::new().unwrap();
    let goal = RatchetGoal {
        target: "score".to_owned(),
        direction: Direction::Higher,
        hold: vec!["latency_s".to_owned()],
        directions: BTreeMap::new(),
    };
    let (controller, mut state) = setup_approved_flow(&workspace, &state_dir, goal, 1);

    // Unmeasured guardrail on baseline MUST fail closed rather than passing as flat.
    let missing_guardrail = build_dataset(&state, 1, 0.50, 0.50, None, None);
    let unmeasured_err = controller
        .gate_variant(&mut state, "baseline", "baseline", &missing_guardrail, None)
        .unwrap_err();
    assert!(matches!(
        unmeasured_err,
        EvalModesError::GuardrailUnmeasured(_)
    ));

    // With latency measured on both splits, baseline succeeds.
    let baseline = build_dataset(&state, 1, 0.50, 0.50, Some(1.0), Some(1.0));
    controller
        .gate_variant(&mut state, "baseline", "baseline", &baseline, None)
        .unwrap();

    // Candidate boosts score on both splits, but regresses latency_s (higher latency = worse).
    let slower = build_dataset(&state, 1, 0.85, 0.84, Some(2.5), Some(2.4));
    let out = controller
        .gate_variant(
            &mut state,
            "v1",
            "expensive chain",
            &slower,
            Some(&baseline),
        )
        .unwrap();
    assert_eq!(out.decision, RoundDecision::Revert);
    assert_eq!(
        out.guardrail_verdict,
        GuardrailVerdict::Regressed {
            metrics: vec!["latency_s".to_owned()],
        }
    );
}

#[test]
fn ratchet_rejects_held_out_test_trace_leakage_and_duplicate_or_missing_slots() {
    let workspace = TempDir::new().unwrap();
    let state_dir = TempDir::new().unwrap();
    let goal = RatchetGoal {
        target: "score".to_owned(),
        direction: Direction::Higher,
        hold: Vec::new(),
        directions: BTreeMap::new(),
    };
    let (controller, mut state) = setup_approved_flow(&workspace, &state_dir, goal, 1);

    // Leaking a held-out test case trace MUST be rejected with HeldOutLeakage.
    let mut leaked = build_dataset(&state, 1, 0.5, 0.5, None, None);
    let leaked_test_id = state.test_ids.first().unwrap().clone();
    leaked
        .trace_files
        .push(format!("{leaked_test_id}_rep0.json"));
    let leak_err = controller
        .gate_variant(&mut state, "baseline", "baseline", &leaked, None)
        .unwrap_err();
    assert!(matches!(leak_err, EvalModesError::HeldOutLeakage(_)));

    // Duplicate (case, rep) row MUST be rejected.
    let mut dup = build_dataset(&state, 1, 0.5, 0.5, None, None);
    let first_row = dup.rows.first().unwrap().clone();
    dup.rows.push(first_row);
    let dup_err = controller
        .gate_variant(&mut state, "baseline", "baseline", &dup, None)
        .unwrap_err();
    assert!(matches!(dup_err, EvalModesError::InvalidArgument(_)));

    // Missing (case, rep) slot MUST be rejected.
    let mut incomplete = build_dataset(&state, 1, 0.5, 0.5, None, None);
    incomplete.rows.pop();
    let miss_err = controller
        .gate_variant(&mut state, "baseline", "baseline", &incomplete, None)
        .unwrap_err();
    assert!(matches!(miss_err, EvalModesError::InvalidArgument(_)));

    // Train-only traces are permitted and gate cleanly.
    let mut valid_with_train_trace = build_dataset(&state, 1, 0.5, 0.5, None, None);
    let train_id = state.train_ids.first().unwrap().clone();
    valid_with_train_trace
        .trace_files
        .push(format!("{train_id}_rep0.json"));
    let ok = controller
        .gate_variant(
            &mut state,
            "baseline",
            "baseline",
            &valid_with_train_trace,
            None,
        )
        .unwrap();
    assert_eq!(ok.decision, RoundDecision::Baseline);
}

#[test]
fn ratchet_stage_hash_detects_dotfiles_rejects_symlinks_and_redacts_plan_command() {
    let workspace = TempDir::new().unwrap();
    let state_dir = TempDir::new().unwrap();
    let goal = RatchetGoal {
        target: "score".to_owned(),
        direction: Direction::Higher,
        hold: Vec::new(),
        directions: BTreeMap::new(),
    };
    let (controller, mut state) = setup_approved_flow(&workspace, &state_dir, goal, 1);

    // Add a hidden dotfile inside harness_paths AND a `.git` metadata dir (which is skipped).
    std::fs::write(
        workspace.path().join("eval/harness/.grader_helper.py"),
        "HELPER = 1\n",
    )
    .unwrap();
    std::fs::create_dir_all(workspace.path().join("eval/harness/.git")).unwrap();
    std::fs::write(
        workspace.path().join("eval/harness/.git/HEAD"),
        "ref: refs/heads/main\n",
    )
    .unwrap();

    // Hidden dotfile change MUST invalidate the previously approved Grader digest.
    let stale_after_dotfile = controller.check_approvals(&state).unwrap();
    assert!(matches!(
        stale_after_dotfile.stages.get(&RatchetStage::Grader),
        Some(ApprovalStageStatus::Stale { .. })
    ));

    // Re-approve Grader, then verify modifying `.grader_helper.py` invalidates it again while
    // mutating `.git/HEAD` does not.
    controller
        .approve_stage(&mut state, RatchetStage::Grader)
        .unwrap();
    assert!(controller.check_approvals(&state).unwrap().is_all_current());
    std::fs::write(
        workspace.path().join("eval/harness/.git/HEAD"),
        "ref: refs/heads/other\n",
    )
    .unwrap();
    assert!(controller.check_approvals(&state).unwrap().is_all_current());
    std::fs::write(
        workspace.path().join("eval/harness/.grader_helper.py"),
        "HELPER = 2\n",
    )
    .unwrap();
    assert!(matches!(
        controller
            .check_approvals(&state)
            .unwrap()
            .stages
            .get(&RatchetStage::Grader),
        Some(ApprovalStageStatus::Stale { .. })
    ));

    // `apply_plan` MUST redact both pattern secrets AND controller-registered literal secrets
    // immediately so custom literals never survive in `state.command`, `preflight_variant`,
    // persisted state, or plan digests.
    controller
        .apply_plan(
            &mut state,
            PlanOptions {
                command: Some(
                    "python eval/harness/run.py --key=sk-test-plan-secret-0123456789 \
                     --remote=https://ci:pass123@git.example/repo \
                     --lit=super-secret-eval-token-9999 {variant} {flow_dir}"
                        .to_owned(),
                ),
                ..PlanOptions::default()
            },
        )
        .unwrap();
    let in_mem_cmd = state.command.as_deref().unwrap();
    assert!(!in_mem_cmd.contains("sk-test-plan-secret-0123456789"));
    assert!(!in_mem_cmd.contains("ci:pass123"));
    assert!(!in_mem_cmd.contains("super-secret-eval-token-9999"));
    assert!(in_mem_cmd.contains("[REDACTED]"));

    controller
        .approve_stage(&mut state, RatchetStage::Grader)
        .unwrap();
    controller
        .approve_stage(&mut state, RatchetStage::Plan)
        .unwrap();
    let preflight = controller.preflight_variant(&state, "baseline").unwrap();
    assert!(!preflight.command.contains("sk-test-plan-secret-0123456789"));
    assert!(!preflight.command.contains("ci:pass123"));
    assert!(!preflight.command.contains("super-secret-eval-token-9999"));
    assert!(preflight.command.contains("[REDACTED]"));
    assert!(preflight.command.contains("baseline"));
    assert!(preflight.command.contains(".oms/ratchet/prompt-tune"));

    let persisted_raw =
        std::fs::read_to_string(state_dir.path().join("prompt-tune/_state.json")).unwrap();
    assert!(!persisted_raw.contains("sk-test-plan-secret-0123456789"));
    assert!(!persisted_raw.contains("ci:pass123"));
    assert!(!persisted_raw.contains("super-secret-eval-token-9999"));
    let reloaded = controller.load_state("prompt-tune").unwrap().unwrap();
    assert!(
        controller
            .check_approvals(&reloaded)
            .unwrap()
            .is_all_current()
    );

    // Replacing a harness file with a symlink MUST fail closed rather than silently omitting it.
    #[cfg(unix)]
    {
        let grader_path = workspace.path().join("eval/harness/grader.py");
        let outside_target = workspace.path().join("prompts/system.md");
        std::fs::remove_file(&grader_path).unwrap();
        std::os::unix::fs::symlink(&outside_target, &grader_path).unwrap();

        let digest_err = controller
            .stage_digest(&state, RatchetStage::Grader)
            .unwrap_err();
        assert!(matches!(digest_err, EvalModesError::InvalidArgument(_)));

        let check_err = controller.check_approvals(&state).unwrap_err();
        assert!(matches!(check_err, EvalModesError::InvalidArgument(_)));
    }
}

#[test]
fn ratchet_apply_plan_and_preflight_scrub_custom_registered_literals() {
    let workspace = TempDir::new().unwrap();
    let state_dir = TempDir::new().unwrap();
    std::fs::create_dir_all(workspace.path().join("eval/cases")).unwrap();
    std::fs::create_dir_all(workspace.path().join("eval/harness")).unwrap();
    std::fs::create_dir_all(workspace.path().join("prompts")).unwrap();
    std::fs::write(
        workspace.path().join("eval/cases/cases.jsonl"),
        "{\"id\":\"c1\"}\n",
    )
    .unwrap();
    std::fs::write(
        workspace.path().join("eval/harness/grader.py"),
        "def grade(x): return True\n",
    )
    .unwrap();
    std::fs::write(workspace.path().join("prompts/system.md"), "initial\n").unwrap();

    // Use opaque custom literals that do NOT match any built-in secret prefix or assignment key.
    let primary_literal = "opaque-canary-alpha-987654321";
    let secondary_literal = "opaque-canary-beta-123456789";
    let controller = RatchetController::open(workspace.path(), state_dir.path())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)))
        .with_redactor(EvalRedactor::new(vec![
            primary_literal.to_owned(),
            secondary_literal.to_owned(),
        ]));

    let mut state = controller
        .init_flow(
            "custom-redact",
            InitFlowOptions {
                cases_paths: vec![RelativeResourcePath::parse("eval/cases").unwrap()],
                harness_paths: vec![RelativeResourcePath::parse("eval/harness").unwrap()],
                change_paths: vec![RelativeResourcePath::parse("prompts/system.md").unwrap()],
                off_limits: Vec::new(),
                command: None,
            },
        )
        .unwrap();

    // Apply plan with custom literal in command (note: neither `save_state` nor `approve_stage`
    // has run yet, so `apply_plan` itself MUST scrub `state.command`).
    controller
        .apply_plan(
            &mut state,
            PlanOptions {
                goal: Some(RatchetGoal {
                    target: "score".to_owned(),
                    direction: Direction::Higher,
                    hold: Vec::new(),
                    directions: BTreeMap::new(),
                }),
                reps: Some(1),
                stop: Some(StopPolicy {
                    plateau: 2,
                    max_rounds: Some(5),
                }),
                command: Some(format!(
                    "python eval/harness/run.py --arg {primary_literal} {{variant}} {{flow_dir}}"
                )),
                prices: BTreeMap::new(),
            },
        )
        .unwrap();

    let applied_cmd = state.command.as_deref().unwrap();
    assert!(
        !applied_cmd.contains(primary_literal),
        "apply_plan leaked custom literal into state.command: {applied_cmd}"
    );
    assert!(applied_cmd.contains("[REDACTED]"));

    RatchetController::split_cases(&mut state, &make_case_ids(8), 0.5, 7).unwrap();
    for stage in [
        RatchetStage::Inputs,
        RatchetStage::Grader,
        RatchetStage::Plan,
    ] {
        controller.approve_stage(&mut state, stage).unwrap();
    }

    let preflight = controller.preflight_variant(&state, "baseline").unwrap();
    assert!(
        !preflight.command.contains(primary_literal),
        "preflight_variant leaked custom literal: {}",
        preflight.command
    );
    assert_eq!(
        preflight.command,
        "python eval/harness/run.py --arg [REDACTED] baseline .oms/ratchet/custom-redact"
    );

    // Defense-in-depth: even if `state.command` already carried a newly registered custom literal
    // from an earlier unredacted state (matching the approved redacted plan digest),
    // `preflight_variant` MUST still scrub it before returning.
    state.command = Some(format!(
        "python eval/harness/run.py --arg {secondary_literal} {{variant}} {{flow_dir}}"
    ));
    let defense_preflight = controller.preflight_variant(&state, "baseline").unwrap();
    assert!(!defense_preflight.command.contains(secondary_literal));
    assert_eq!(
        defense_preflight.command,
        "python eval/harness/run.py --arg [REDACTED] baseline .oms/ratchet/custom-redact"
    );
}
