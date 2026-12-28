//! Confined [`RatchetController`] implementing flow setup, deterministic stratified splitting,
//! SHA-256 stage approval hashing, and variant preflight verification.

use std::{collections::BTreeMap, fmt, path::Path, sync::Arc};

use oms_contracts::{ContentDigest, RelativeResourcePath};
use oms_platform_fs_safe::{ConfinedRoot, EntryKind, FsSafeError, WalkConfig, walk_confined_from};
use oms_platform_user::private;
use oms_sdk::{Clock, SystemClock};
use sha2::{Digest, Sha256};

use crate::{
    error::EvalModesError,
    ratchet::state::{
        ApprovalHashCheck, ApprovalStageStatus, MAX_CASES, MAX_FLOW_NAME_LEN, MAX_HASH_FILE_BYTES,
        MAX_HASH_FILES, MAX_HOLD_METRICS, MAX_PATHS_PER_LIST, MAX_REPS, MAX_ROUNDS,
        MAX_STATE_BYTES, RATCHET_STAGES, RatchetGoal, RatchetPrice, RatchetStage, RatchetState,
        RoundDecision, StageApprovalRecord, StopPolicy,
    },
    redaction::EvalRedactor,
};

/// Initialization options for [`RatchetController::init_flow`].
#[derive(Debug, Clone)]
pub struct InitFlowOptions {
    /// Workspace-relative paths holding evaluation case inputs.
    pub cases_paths: Vec<RelativeResourcePath>,
    /// Workspace-relative paths holding runner and grader harness files.
    pub harness_paths: Vec<RelativeResourcePath>,
    /// Workspace-relative paths forming the editable surface being tuned.
    pub change_paths: Vec<RelativeResourcePath>,
    /// Additional workspace-relative paths explicitly frozen off-limits.
    pub off_limits: Vec<RelativeResourcePath>,
    /// Optional runner command template (`{variant}`, `{flow_dir}`).
    pub command: Option<String>,
}

/// Plan update options for [`RatchetController::apply_plan`].
#[derive(Debug, Clone, Default)]
pub struct PlanOptions {
    /// Target metric and guardrail configuration.
    pub goal: Option<RatchetGoal>,
    /// Repetitions per evaluation case (`1..=MAX_REPS`).
    pub reps: Option<usize>,
    /// Plateau and round-budget stop policy.
    pub stop: Option<StopPolicy>,
    /// Optional runner command template.
    pub command: Option<String>,
    /// Additional per-model token price overrides.
    pub prices: BTreeMap<String, RatchetPrice>,
}

/// Preflight summary returned before executing or gating a variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightCheck {
    /// Validated variant identifier (`"baseline"` or `"v<N>"`).
    pub variant: String,
    /// Substituted runner command string.
    pub command: String,
    /// Total cases across train and test splits.
    pub cases: usize,
    /// Configured repetitions per case.
    pub reps: usize,
    /// Expected scored rows (`cases * reps`).
    pub expected_rows: usize,
    /// State-relative output directory for this variant.
    pub out_dir: String,
}

/// Host-side Ratchet controller confined to open [`ConfinedRoot`] handles for workspace inputs and
/// flow state persistence (`CS-19`, `CS-49`, `CS-55`).
pub struct RatchetController {
    workspace_root: ConfinedRoot,
    pub(super) state_root: ConfinedRoot,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) redactor: EvalRedactor,
}

impl fmt::Debug for RatchetController {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RatchetController")
            .field("redactor", &self.redactor)
            .finish_non_exhaustive()
    }
}

impl RatchetController {
    /// Open a [`RatchetController`] rooted at `workspace_root` (read-only input/harness hashing)
    /// and `state_root` (private state persistence, e.g. `<workspace>/.oms/ratchet`).
    pub fn open(workspace_root: &Path, state_root: &Path) -> Result<Self, EvalModesError> {
        private::create_dir_all(state_root)
            .map_err(|err| EvalModesError::io("create ratchet state root", err))?;
        let workspace = ConfinedRoot::open(workspace_root)?;
        let state = ConfinedRoot::open(state_root)?;
        Ok(Self {
            workspace_root: workspace,
            state_root: state,
            clock: Arc::new(SystemClock),
            redactor: EvalRedactor::default(),
        })
    }

    /// Inject a deterministic [`Clock`] (such as `oms_sdk::FixedClock` in tests, `CS-52`).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Inject an [`EvalRedactor`] used to scrub persisted round descriptions and diagnostics.
    pub fn with_redactor(mut self, redactor: EvalRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Initialize or update a Ratchet flow after verifying existence of case/harness paths and
    /// strict non-overlap with the tuned `change_paths`.
    pub fn init_flow(
        &self,
        flow: &str,
        options: InitFlowOptions,
    ) -> Result<RatchetState, EvalModesError> {
        validate_flow_name(flow)?;
        validate_path_list("cases_paths", &options.cases_paths, false)?;
        validate_path_list("harness_paths", &options.harness_paths, false)?;
        validate_path_list("change_paths", &options.change_paths, false)?;
        validate_path_list("off_limits", &options.off_limits, true)?;

        for rel in options
            .cases_paths
            .iter()
            .chain(options.harness_paths.iter())
        {
            let entry = self.workspace_root.stat_entry(rel.as_str())?;
            if !matches!(entry.kind, EntryKind::File | EntryKind::Directory) {
                return Err(EvalModesError::InvalidArgument(format!(
                    "cases/harness path `{}` must be a regular file or directory",
                    rel.as_str()
                )));
            }
        }

        let flow_state_prefix = format!(".oms/ratchet/{flow}");
        for target in &options.change_paths {
            let target_str = target.as_str();
            for frozen in options
                .cases_paths
                .iter()
                .chain(options.harness_paths.iter())
                .chain(options.off_limits.iter())
                .map(RelativeResourcePath::as_str)
                .chain(std::iter::once(flow_state_prefix.as_str()))
            {
                if paths_overlap(target_str, frozen) {
                    return Err(EvalModesError::InvalidArgument(format!(
                        "change path `{target_str}` overlaps frozen path `{frozen}`"
                    )));
                }
            }
        }

        let mut state = self.load_state(flow)?.unwrap_or_else(|| RatchetState {
            version: 1,
            flow: flow.to_owned(),
            cases_paths: Vec::new(),
            harness_paths: Vec::new(),
            change_paths: Vec::new(),
            off_limits: Vec::new(),
            command: None,
            goal: None,
            reps: None,
            stop: StopPolicy::default(),
            train_ids: Vec::new(),
            test_ids: Vec::new(),
            split_seed: None,
            baseline_inputs_sha: None,
            approvals: BTreeMap::new(),
            rounds: Vec::new(),
            best: None,
            current_round: 0,
            flat_rounds: 0,
            prices: BTreeMap::new(),
        });

        state.cases_paths = options.cases_paths;
        state.harness_paths = options.harness_paths;
        state.change_paths = options.change_paths;
        state.off_limits = options.off_limits;
        if let Some(command) = options.command {
            state.command = Some(self.redactor.redact_text(&command));
        }

        self.save_state(&state)?;
        Ok(state)
    }

    /// Load `_state.json` for `flow` strictly beneath the confined state root.
    pub fn load_state(&self, flow: &str) -> Result<Option<RatchetState>, EvalModesError> {
        validate_flow_name(flow)?;
        let rel = format!("{flow}/_state.json");
        match self.state_root.read_file_bounded(&rel, MAX_STATE_BYTES) {
            Ok(read) => {
                if read.truncated {
                    return Err(EvalModesError::CapacityExceeded(format!(
                        "ratchet state `{rel}` exceeds max {MAX_STATE_BYTES} bytes"
                    )));
                }
                let parsed: RatchetState = serde_json::from_slice(&read.bytes)
                    .map_err(|err| EvalModesError::Serialization(err.to_string()))?;
                Ok(Some(parsed))
            }
            Err(FsSafeError::NotFound { .. }) => Ok(None),
            Err(err) => Err(EvalModesError::FsSafe(err)),
        }
    }

    /// Persist `_state.json` atomically beneath the confined state root (`CS-49`).
    ///
    /// Redacts `command` through the controller's [`EvalRedactor`] prior to persistence (`CS-55`).
    pub fn save_state(&self, state: &RatchetState) -> Result<(), EvalModesError> {
        validate_flow_name(&state.flow)?;
        let mut to_persist = state.clone();
        self.scrub_state_command(&mut to_persist);
        let mut bytes = serde_json::to_vec_pretty(&to_persist)
            .map_err(|err| EvalModesError::Serialization(err.to_string()))?;
        bytes.push(b'\n');
        if bytes.len() > MAX_STATE_BYTES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "serialized ratchet state ({} bytes) exceeds max {MAX_STATE_BYTES} bytes",
                bytes.len()
            )));
        }
        let rel = format!("{}/_state.json", to_persist.flow);
        self.state_root
            .write_file_atomic(&rel, &bytes, true, true)?;
        Ok(())
    }

    /// Validate and apply plan updates (goal, reps, stop policy, command, price overrides).
    ///
    /// Redacts `command` through the controller's configured [`EvalRedactor`] (`CS-55`).
    pub fn apply_plan(
        &self,
        state: &mut RatchetState,
        options: PlanOptions,
    ) -> Result<(), EvalModesError> {
        let baseline_taken = !state.rounds.is_empty();
        if let Some(goal) = options.goal {
            if goal.target.trim().is_empty() {
                return Err(EvalModesError::InvalidArgument(
                    "goal.target must not be empty".to_owned(),
                ));
            }
            if goal.hold.len() > MAX_HOLD_METRICS {
                return Err(EvalModesError::CapacityExceeded(format!(
                    "goal.hold count {} exceeds max {MAX_HOLD_METRICS}",
                    goal.hold.len()
                )));
            }
            if goal.hold.iter().any(|metric| metric == &goal.target) {
                return Err(EvalModesError::InvalidArgument(
                    "goal.hold must not include goal.target".to_owned(),
                ));
            }
            state.goal = Some(goal);
        }

        if let Some(reps) = options.reps {
            if reps == 0 || reps > MAX_REPS {
                return Err(EvalModesError::InvalidArgument(format!(
                    "reps must be in 1..={MAX_REPS}, got {reps}"
                )));
            }
            if baseline_taken && state.reps.is_some_and(|existing| reps < existing) {
                return Err(EvalModesError::InvalidState(
                    "reps cannot shrink after baseline is gated".to_owned(),
                ));
            }
            state.reps = Some(reps);
        }

        if let Some(stop) = options.stop {
            if stop.plateau < 2 {
                return Err(EvalModesError::InvalidArgument(
                    "stop.plateau must be >= 2".to_owned(),
                ));
            }
            if let Some(max_rounds) = stop.max_rounds {
                if max_rounds == 0 || max_rounds > MAX_ROUNDS {
                    return Err(EvalModesError::InvalidArgument(format!(
                        "stop.max_rounds must be in 1..={MAX_ROUNDS}"
                    )));
                }
            }
            state.stop = stop;
        }

        if let Some(command) = options.command {
            if command.trim().is_empty() {
                return Err(EvalModesError::InvalidArgument(
                    "command must not be empty".to_owned(),
                ));
            }
            state.command = Some(self.redactor.redact_text(&command));
        }

        for (model, price) in options.prices {
            validate_price(&model, price)?;
            state.prices.insert(model, price);
        }

        Ok(())
    }

    /// Deterministically partition cases into stratified train/test splits using `seed`.
    ///
    /// Fails closed once the baseline has been gated so historical rounds remain comparable.
    pub fn split_cases(
        state: &mut RatchetState,
        cases: &BTreeMap<String, String>,
        test_fraction: f64,
        seed: u64,
    ) -> Result<(), EvalModesError> {
        if !(test_fraction > 0.0 && test_fraction < 1.0 && test_fraction.is_finite()) {
            return Err(EvalModesError::InvalidArgument(
                "test_fraction must be strictly between 0 and 1".to_owned(),
            ));
        }
        if cases.len() < 4 {
            return Err(EvalModesError::InvalidArgument(
                "split_cases requires at least 4 cases".to_owned(),
            ));
        }
        if cases.len() > MAX_CASES {
            return Err(EvalModesError::CapacityExceeded(format!(
                "case count {} exceeds max {MAX_CASES}",
                cases.len()
            )));
        }
        if !state.rounds.is_empty() {
            return Err(EvalModesError::InvalidState(
                "train/test split is frozen once the baseline is gated".to_owned(),
            ));
        }

        let mut by_tag: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for (case_id, tag) in cases {
            by_tag
                .entry(tag.as_str())
                .or_default()
                .push(case_id.clone());
        }

        let mut rng = SplitMix64::new(seed);
        let mut train = Vec::new();
        let mut test = Vec::new();

        for bucket in by_tag.values_mut() {
            fisher_yates_shuffle(bucket, &mut rng);
            let test_count = rounded_fraction_count(bucket.len(), test_fraction);
            let split_at = test_count.min(bucket.len());
            for (idx, id) in bucket.drain(..).enumerate() {
                if idx < split_at {
                    test.push(id);
                } else {
                    train.push(id);
                }
            }
        }

        if test.is_empty() {
            if let Some(moved) = train.pop() {
                test.push(moved);
            }
        }
        if train.is_empty() {
            if let Some(moved) = test.pop() {
                train.push(moved);
            }
        }

        train.sort();
        test.sort();
        state.train_ids = train;
        state.test_ids = test;
        state.split_seed = Some(seed);
        Ok(())
    }

    /// Compute the canonical SHA-256 [`ContentDigest`] bound to `target_stage`.
    pub fn stage_digest(
        &self,
        state: &RatchetState,
        target_stage: RatchetStage,
    ) -> Result<ContentDigest, EvalModesError> {
        match target_stage {
            RatchetStage::Inputs => self.hash_workspace_paths(&state.cases_paths),
            RatchetStage::Grader => self.hash_workspace_paths(&state.harness_paths),
            RatchetStage::Plan => compute_plan_digest(state, &self.redactor),
        }
    }

    /// Approve `target_stage` against its current SHA-256 digest and persist `_state.json`.
    pub fn approve_stage(
        &self,
        state: &mut RatchetState,
        target_stage: RatchetStage,
    ) -> Result<StageApprovalRecord, EvalModesError> {
        self.scrub_state_command(state);
        let digest = self.stage_digest(state, target_stage)?;
        let record = StageApprovalRecord {
            sha256: digest,
            approved_at_unix_ms: self.clock.now_unix_ms(),
        };
        state.approvals.insert(target_stage, record.clone());
        self.save_state(state)?;
        Ok(record)
    }

    /// Verify freshness of all three stage approvals against current workspace files and plan.
    pub fn check_approvals(
        &self,
        state: &RatchetState,
    ) -> Result<ApprovalHashCheck, EvalModesError> {
        let mut stages = BTreeMap::new();
        for stage in RATCHET_STAGES {
            let Some(recorded) = state.approvals.get(&stage) else {
                stages.insert(stage, ApprovalStageStatus::Missing);
                continue;
            };
            let current = match self.stage_digest(state, stage) {
                Ok(digest) => Some(digest),
                Err(EvalModesError::InvalidState(_)) if stage == RatchetStage::Plan => None,
                Err(err) => return Err(err),
            };
            let status = if current.as_ref() == Some(&recorded.sha256) {
                ApprovalStageStatus::Current {
                    digest: recorded.sha256.clone(),
                }
            } else {
                ApprovalStageStatus::Stale {
                    recorded: recorded.sha256.clone(),
                    current,
                }
            };
            stages.insert(stage, status);
        }
        Ok(ApprovalHashCheck { stages })
    }

    /// Preflight `variant`: verifies all approvals are current, inputs match
    /// `baseline_inputs_sha`, and `variant` follows the strict sequence (`baseline`, `v1`, ...).
    pub fn preflight_variant(
        &self,
        state: &RatchetState,
        variant: &str,
    ) -> Result<PreflightCheck, EvalModesError> {
        validate_variant_name(variant)?;
        self.check_approvals(state)?.require_current()?;

        if let Some(baseline_sha) = &state.baseline_inputs_sha {
            let current_sha = self.stage_digest(state, RatchetStage::Inputs)?;
            if &current_sha != baseline_sha {
                return Err(EvalModesError::ApprovalStale {
                    stage: RatchetStage::Inputs.as_str().to_owned(),
                    detail: "cases changed after baseline was gated; start a new flow".to_owned(),
                });
            }
        }

        let last = state.rounds.last();
        let is_rerun = last.is_some_and(|round| {
            round.variant == variant && round.decision == RoundDecision::Rerun
        });
        let expected = expected_next_variant(state);
        if !is_rerun && variant != expected {
            return Err(EvalModesError::InvalidState(format!(
                "expected next variant `{expected}`, got `{variant}`"
            )));
        }

        let reps = state.reps.ok_or_else(|| {
            EvalModesError::InvalidState("plan.reps is not configured".to_owned())
        })?;
        let command_template = state.command.as_deref().ok_or_else(|| {
            EvalModesError::InvalidState("plan.command is not configured".to_owned())
        })?;
        let cases = state
            .train_ids
            .len()
            .checked_add(state.test_ids.len())
            .ok_or_else(|| EvalModesError::CapacityExceeded("case count overflow".to_owned()))?;
        let expected_rows = cases.checked_mul(reps).ok_or_else(|| {
            EvalModesError::CapacityExceeded("expected row count overflow".to_owned())
        })?;

        let flow_dir = format!(".oms/ratchet/{}", state.flow);
        let command = self.redactor.redact_text(
            &command_template
                .replace("{variant}", variant)
                .replace("{flow_dir}", &flow_dir),
        );

        Ok(PreflightCheck {
            variant: variant.to_owned(),
            command,
            cases,
            reps,
            expected_rows,
            out_dir: format!("{}/{variant}", state.flow),
        })
    }

    fn hash_workspace_paths(
        &self,
        paths: &[RelativeResourcePath],
    ) -> Result<ContentDigest, EvalModesError> {
        let mut sorted: Vec<&str> = paths.iter().map(RelativeResourcePath::as_str).collect();
        sorted.sort_unstable();
        sorted.dedup();

        let mut hasher = Sha256::new();
        let mut files_hashed = 0usize;

        for rel in sorted {
            let entry = match self.workspace_root.stat_entry(rel) {
                Ok(info) => info,
                Err(FsSafeError::NotFound { .. }) => {
                    hasher.update(b"missing:");
                    hasher.update(rel.as_bytes());
                    hasher.update([0]);
                    continue;
                }
                Err(err) => return Err(EvalModesError::FsSafe(err)),
            };

            match entry.kind {
                EntryKind::File => {
                    files_hashed = checked_increment_file_count(files_hashed)?;
                    self.hash_single_file(rel, &mut hasher)?;
                }
                EntryKind::Directory => {
                    let walk_cfg = WalkConfig {
                        max_depth: 32,
                        max_entries: MAX_HASH_FILES.saturating_mul(2),
                        include_hidden: true,
                        exclude_patterns: vec![".git".to_owned(), "**/.git".to_owned()],
                        respect_gitignore_names: false,
                        ..WalkConfig::default()
                    };
                    let report = walk_confined_from(&self.workspace_root, rel, &walk_cfg)?;
                    if report.truncated {
                        return Err(EvalModesError::CapacityExceeded(format!(
                            "ratchet stage walk under `{rel}` was truncated ({:?})",
                            report.limit_reason
                        )));
                    }
                    if !report.problems.is_empty() || report.omitted_problems > 0 {
                        let total_problems = report
                            .problems
                            .len()
                            .saturating_add(report.omitted_problems);
                        let first_detail = report.problems.first().map_or_else(
                            || "omitted walk problem".to_owned(),
                            |prob| format!("`{}` ({:?})", prob.rel_path, prob.reason),
                        );
                        return Err(EvalModesError::InvalidState(format!(
                            "ratchet stage walk under `{rel}` failed closed with {total_problems} problem(s); first: {first_detail}"
                        )));
                    }
                    let mut file_paths = Vec::new();
                    for item in report.entries {
                        match item.file_type {
                            EntryKind::File => file_paths.push(item.rel_path),
                            EntryKind::Directory => {}
                            EntryKind::Symlink | EntryKind::Other => {
                                return Err(EvalModesError::InvalidArgument(format!(
                                    "symlink or special file `{}` is forbidden in ratchet paths",
                                    item.rel_path
                                )));
                            }
                        }
                    }
                    file_paths.sort();
                    for file_rel in file_paths {
                        files_hashed = checked_increment_file_count(files_hashed)?;
                        self.hash_single_file(&file_rel, &mut hasher)?;
                    }
                }
                EntryKind::Symlink | EntryKind::Other => {
                    return Err(EvalModesError::InvalidArgument(format!(
                        "symlink or special file `{rel}` is forbidden in ratchet paths"
                    )));
                }
            }
        }

        let hex = hex_encode_sha256(hasher.finalize());
        ContentDigest::from_hex(hex).map_err(EvalModesError::Contract)
    }

    fn scrub_state_command(&self, state: &mut RatchetState) {
        if let Some(command) = &mut state.command {
            *command = self.redactor.redact_text(command);
        }
    }

    fn hash_single_file(&self, rel: &str, hasher: &mut Sha256) -> Result<(), EvalModesError> {
        let read = self
            .workspace_root
            .read_file_bounded(rel, MAX_HASH_FILE_BYTES)?;
        if read.truncated {
            return Err(EvalModesError::CapacityExceeded(format!(
                "file `{rel}` exceeds max {MAX_HASH_FILE_BYTES} bytes for stage hash"
            )));
        }
        hasher.update(rel.as_bytes());
        hasher.update([0]);
        hasher.update(&read.bytes);
        hasher.update([0]);
        Ok(())
    }
}

pub(super) fn validate_flow_name(flow: &str) -> Result<(), EvalModesError> {
    if flow.is_empty() || flow.len() > MAX_FLOW_NAME_LEN {
        return Err(EvalModesError::InvalidArgument(format!(
            "flow name `{flow}` must be 1..={MAX_FLOW_NAME_LEN} ASCII characters"
        )));
    }
    let mut bytes = flow.bytes();
    let Some(first) = bytes.next() else {
        return Err(EvalModesError::InvalidArgument(
            "flow name must not be empty".to_owned(),
        ));
    };
    let valid_first = first.is_ascii_lowercase() || first.is_ascii_digit();
    let valid_rest = bytes.all(|byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_')
    });
    if !valid_first || !valid_rest {
        return Err(EvalModesError::InvalidArgument(format!(
            "invalid flow name `{flow}`: expected [a-z0-9][a-z0-9_-]*"
        )));
    }
    Ok(())
}

pub(super) fn validate_variant_name(variant: &str) -> Result<(), EvalModesError> {
    if variant == "baseline" {
        return Ok(());
    }
    if let Some(num_part) = variant.strip_prefix('v') {
        let valid_digits = !num_part.is_empty()
            && num_part.bytes().all(|byte| byte.is_ascii_digit())
            && !num_part.starts_with('0')
            && num_part.len() <= 8;
        if valid_digits {
            return Ok(());
        }
    }
    Err(EvalModesError::InvalidArgument(format!(
        "variant must be `baseline` or `v<N>` (N >= 1), got `{variant}`"
    )))
}

fn compute_plan_digest(
    state: &RatchetState,
    redactor: &EvalRedactor,
) -> Result<ContentDigest, EvalModesError> {
    let Some(goal) = &state.goal else {
        return Err(EvalModesError::InvalidState(
            "plan requires goal before approval".to_owned(),
        ));
    };
    let Some(reps) = state.reps else {
        return Err(EvalModesError::InvalidState(
            "plan requires reps before approval".to_owned(),
        ));
    };
    let Some(command) = &state.command else {
        return Err(EvalModesError::InvalidState(
            "plan requires command before approval".to_owned(),
        ));
    };
    if state.train_ids.is_empty() || state.test_ids.is_empty() {
        return Err(EvalModesError::InvalidState(
            "plan requires a non-empty train/test split before approval".to_owned(),
        ));
    }

    let clean_command = redactor.redact_text(command);
    let canonical = serde_json::json!({
        "goal": goal,
        "reps": reps,
        "stop": state.stop,
        "command": clean_command,
        "change_paths": state.change_paths,
        "off_limits": state.off_limits,
        "train_ids": state.train_ids,
        "test_ids": state.test_ids,
        "prices": state.prices,
    });
    let bytes = serde_json::to_vec(&canonical)
        .map_err(|err| EvalModesError::Serialization(err.to_string()))?;
    Ok(ContentDigest::sha256_of(&bytes))
}

fn expected_next_variant(state: &RatchetState) -> String {
    match state.rounds.last() {
        None => "baseline".to_owned(),
        Some(last) => format!("v{}", last.round.saturating_add(1)),
    }
}

fn validate_path_list(
    field: &str,
    paths: &[RelativeResourcePath],
    allow_empty: bool,
) -> Result<(), EvalModesError> {
    if !allow_empty && paths.is_empty() {
        return Err(EvalModesError::InvalidArgument(format!(
            "`{field}` must contain at least one workspace-relative path"
        )));
    }
    if paths.len() > MAX_PATHS_PER_LIST {
        return Err(EvalModesError::CapacityExceeded(format!(
            "`{field}` count {} exceeds max {MAX_PATHS_PER_LIST}",
            paths.len()
        )));
    }
    for path in paths {
        if path.is_root() {
            return Err(EvalModesError::InvalidArgument(format!(
                "`{field}` must not contain the empty workspace root"
            )));
        }
    }
    Ok(())
}

fn paths_overlap(left: &str, right: &str) -> bool {
    left == right
        || left
            .strip_prefix(right)
            .is_some_and(|rest| rest.starts_with('/'))
        || right
            .strip_prefix(left)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn validate_price(model: &str, price: RatchetPrice) -> Result<(), EvalModesError> {
    let all_valid = [
        Some(price.input_per_million),
        Some(price.output_per_million),
        price.cache_read_per_million,
        price.cache_write_per_million,
    ]
    .into_iter()
    .flatten()
    .all(|rate| rate.is_finite() && rate >= 0.0);
    if !all_valid {
        return Err(EvalModesError::InvalidArgument(format!(
            "price override for model `{model}` must use finite non-negative numbers"
        )));
    }
    Ok(())
}

fn checked_increment_file_count(count: usize) -> Result<usize, EvalModesError> {
    let next = count.checked_add(1).ok_or_else(|| {
        EvalModesError::CapacityExceeded("hashed file counter overflow".to_owned())
    })?;
    if next > MAX_HASH_FILES {
        return Err(EvalModesError::CapacityExceeded(format!(
            "stage file count exceeds max {MAX_HASH_FILES}"
        )));
    }
    Ok(next)
}

fn hex_encode_sha256(bytes: impl AsRef<[u8]>) -> String {
    let slice = bytes.as_ref();
    let mut out = String::with_capacity(slice.len().saturating_mul(2));
    for &byte in slice {
        out.push(lower_hex_nibble(byte >> 4));
        out.push(lower_hex_nibble(byte & 0x0f));
    }
    out
}

const fn lower_hex_nibble(nibble: u8) -> char {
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
        10 => 'a',
        11 => 'b',
        12 => 'c',
        13 => 'd',
        14 => 'e',
        _ => 'f',
    }
}

/// Pure-Rust deterministic `SplitMix64` PRNG for cross-platform reproducible splits.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    fn next_bounded(&mut self, bound: usize) -> usize {
        let bound_u64 = u64::try_from(bound).unwrap_or(1).max(1);
        let reduced = self.next_u64().checked_rem(bound_u64).unwrap_or(0);
        usize::try_from(reduced).unwrap_or(0)
    }
}

fn fisher_yates_shuffle<T>(items: &mut [T], rng: &mut SplitMix64) {
    let mut idx = items.len();
    while idx > 1 {
        idx = idx.saturating_sub(1);
        let swap = rng.next_bounded(idx.saturating_add(1));
        items.swap(idx, swap);
    }
}

fn rounded_fraction_count(len: usize, fraction: f64) -> usize {
    let len_u32 = u32::try_from(len).unwrap_or(u32::MAX);
    let scaled = (f64::from(len_u32) * fraction).round().max(0.0);
    let mut count = 0usize;
    while count < len {
        let next = count.saturating_add(1);
        if let Ok(next_u32) = u32::try_from(next) {
            if f64::from(next_u32) <= scaled + 1e-9 {
                count = next;
                continue;
            }
        }
        break;
    }
    count
}
