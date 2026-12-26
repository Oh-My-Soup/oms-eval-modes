//! Ratchet variant gating, completeness and held-out trace checks, JSONL loading, and Markdown
//! status table rendering.

use std::collections::{BTreeMap, BTreeSet};

use oms_platform_fs_safe::FsSafeError;

use crate::{
    error::EvalModesError,
    ratchet::{
        controller::{RatchetController, validate_flow_name, validate_variant_name},
        state::{
            BestVariant, EvalResultRow, GateOutcome, MAX_CASES, MAX_JSONL_BYTES, MAX_ROUNDS,
            RatchetGoal, RatchetRound, RatchetStage, RatchetState, RoundDecision, SplitPairDelta,
            VariantDataset,
        },
        stats::{
            Direction, GuardrailVerdict, MetricVerdict, PairedDelta, SplitSummary,
            evaluate_guardrails, student_t_95_gate, summarize_values,
        },
    },
};

type CaseMeans = BTreeMap<String, BTreeMap<String, f64>>;

impl RatchetController {
    /// Gate a variant from an in-memory [`VariantDataset`] (with `reference_dataset` supplied for
    /// candidate variants `v<N>`), persisting updated state and `status.md` atomically.
    pub fn gate_variant(
        &self,
        state: &mut RatchetState,
        variant: &str,
        change: &str,
        dataset: &VariantDataset,
        reference_dataset: Option<&VariantDataset>,
    ) -> Result<GateOutcome, EvalModesError> {
        let _preflight = self.preflight_variant(state, variant)?;
        let goal = state.goal.clone().ok_or_else(|| {
            EvalModesError::InvalidState("plan.goal is not configured".to_owned())
        })?;
        let reps = state.reps.ok_or_else(|| {
            EvalModesError::InvalidState("plan.reps is not configured".to_owned())
        })?;

        let split_ids: Vec<String> = state
            .train_ids
            .iter()
            .chain(state.test_ids.iter())
            .cloned()
            .collect();
        let known: BTreeSet<&str> = split_ids.iter().map(String::as_str).collect();
        let test_set: BTreeSet<&str> = state.test_ids.iter().map(String::as_str).collect();

        // 1. Reject held-out test trace leakage immediately.
        let leaked_traces: Vec<String> = dataset
            .trace_files
            .iter()
            .filter(|filename| {
                trace_case_id(filename).is_some_and(|case_id| test_set.contains(case_id))
            })
            .take(5)
            .cloned()
            .collect();
        if !leaked_traces.is_empty() {
            return Err(EvalModesError::HeldOutLeakage(format!(
                "{variant}/traces contains held-out test trace(s): {}",
                leaked_traces.join(", ")
            )));
        }

        // 2. Reject duplicate (prompt_id, rep) rows and verify slot completeness.
        let errored_only = validate_slot_completeness(variant, &split_ids, reps, dataset)?;

        let mut warnings = Vec::new();
        let stray_ids: BTreeSet<&str> = dataset
            .rows
            .iter()
            .filter(|row| !known.contains(row.prompt_id.as_str()))
            .map(|row| row.prompt_id.as_str())
            .collect();
        if !stray_ids.is_empty() {
            warnings.push(format!(
                "{} result case id(s) are outside the frozen split and were ignored",
                stray_ids.len()
            ));
        }

        let scored: Vec<&EvalResultRow> = dataset
            .rows
            .iter()
            .filter(|row| known.contains(row.prompt_id.as_str()))
            .collect();
        let means = compute_case_means(&scored)?;
        let metrics = collect_tracked_metrics(&goal);

        let mut train_summaries = BTreeMap::new();
        let mut test_summaries = BTreeMap::new();
        for metric in &metrics {
            train_summaries.insert(
                metric.clone(),
                summarize_case_metric(&means, &state.train_ids, metric)?,
            );
            test_summaries.insert(
                metric.clone(),
                summarize_case_metric(&means, &state.test_ids, metric)?,
            );
        }

        let target_train_n = train_summaries.get(&goal.target).map_or(0, |sum| sum.n);
        let target_test_n = test_summaries.get(&goal.target).map_or(0, |sum| sum.n);
        if target_train_n == 0 && target_test_n == 0 {
            return Err(EvalModesError::InvalidArgument(format!(
                "no scored row carries target metric `{}`",
                goal.target
            )));
        }

        let truncated_count = scored
            .iter()
            .filter(|row| row.status.as_deref() == Some("truncated"))
            .count();
        if truncated_count > 0 {
            warnings.push(format!(
                "{truncated_count} truncated row(s) excluded from quality means"
            ));
        }
        if !dataset.errors.is_empty() {
            warnings.push(format!(
                "{} infra error row(s) recorded in errors.jsonl",
                dataset.errors.len()
            ));
        }

        let unmeasured_hold: Vec<String> = goal
            .hold
            .iter()
            .filter(|metric| {
                !train_summaries
                    .get(metric.as_str())
                    .is_some_and(SplitSummary::is_measured)
                    || !test_summaries
                        .get(metric.as_str())
                        .is_some_and(SplitSummary::is_measured)
            })
            .cloned()
            .collect();
        if !unmeasured_hold.is_empty() {
            return Err(EvalModesError::GuardrailUnmeasured(format!(
                "guardrail(s) {} have fewer than 2 measured cases on train or test in `{variant}`",
                unmeasured_hold.join(", ")
            )));
        }

        let is_rerun = state.rounds.last().is_some_and(|round| {
            round.variant == variant && round.decision == RoundDecision::Rerun
        });
        let round_number = if is_rerun {
            state.rounds.last().map_or(0, |round| round.round)
        } else {
            state.rounds.last().map_or(Ok(0), |round| {
                round.round.checked_add(1).ok_or_else(|| {
                    EvalModesError::CapacityExceeded("round index overflow".to_owned())
                })
            })?
        };
        if round_number > MAX_ROUNDS {
            return Err(EvalModesError::CapacityExceeded(format!(
                "round count {round_number} exceeds max {MAX_ROUNDS}"
            )));
        }

        let decision_ctx = RoundDecisionContext {
            state,
            goal: &goal,
            variant,
            errored_only: &errored_only,
            known: &known,
            metrics: &metrics,
            means: &means,
            test_summaries: &test_summaries,
            reference_dataset,
        };
        let (decision, guardrail_verdict, reasons, deltas) = decide_variant_round(&decision_ctx)?;

        let clean_change = if variant == "baseline" {
            "baseline".to_owned()
        } else {
            self.redactor.redact_and_sanitize_text(change)
        };
        let round_entry = RatchetRound {
            round: round_number,
            variant: variant.to_owned(),
            change: clean_change,
            decision,
            reasons: reasons.clone(),
            train: train_summaries,
            test: test_summaries.clone(),
            errors: dataset.errors.len(),
            truncated: truncated_count,
            recorded_at_unix_ms: self.clock.now_unix_ms(),
        };

        if is_rerun {
            if let Some(last_mut) = state.rounds.last_mut() {
                *last_mut = round_entry;
            }
        } else {
            state.rounds.push(round_entry);
        }

        state.current_round = round_number;
        if decision == RoundDecision::Baseline {
            state.baseline_inputs_sha = Some(self.stage_digest(state, RatchetStage::Inputs)?);
        }
        if matches!(decision, RoundDecision::Baseline | RoundDecision::Keep) {
            state.best = Some(BestVariant {
                round: round_number,
                variant: variant.to_owned(),
                test_score: test_summaries.get(&goal.target).and_then(|sum| sum.mean),
            });
            state.flat_rounds = 0;
        } else if decision == RoundDecision::Revert {
            state.flat_rounds = state.flat_rounds.saturating_add(1);
        }

        let plateau = state.flat_rounds >= state.stop.plateau;
        let climbed = state
            .rounds
            .iter()
            .filter(|entry| entry.variant != "baseline")
            .count();
        let done = plateau || state.stop.max_rounds.is_some_and(|cap| climbed >= cap);

        self.save_state(state)?;
        let status_table = render_status_table(state);
        let status_md = format!("# {}\n\n{status_table}\n", state.flow);
        self.state_root.write_file_atomic(
            &format!("{}/status.md", state.flow),
            status_md.as_bytes(),
            true,
            true,
        )?;

        Ok(GateOutcome {
            variant: variant.to_owned(),
            decision,
            guardrail_verdict,
            reasons,
            warnings,
            deltas,
            best: state.best.clone(),
            plateau,
            done,
            status_table,
        })
    }

    /// Read a variant's `results.jsonl`, optional `errors.jsonl`, and `traces/` listing from the
    /// confined state root and gate it.
    pub fn gate_variant_from_disk(
        &self,
        state: &mut RatchetState,
        variant: &str,
        change: &str,
    ) -> Result<GateOutcome, EvalModesError> {
        let dataset = self.load_variant_dataset(&state.flow, variant)?;
        let reference = if variant == "baseline" {
            None
        } else {
            let best_variant = state
                .best
                .as_ref()
                .ok_or_else(|| {
                    EvalModesError::InvalidState(
                        "baseline must be gated before candidate variants".to_owned(),
                    )
                })?
                .variant
                .clone();
            Some(self.load_variant_dataset(&state.flow, &best_variant)?)
        };
        self.gate_variant(state, variant, change, &dataset, reference.as_ref())
    }

    /// Load a variant's dataset (`results.jsonl`, optional `errors.jsonl`, `traces/`) via
    /// `ConfinedRoot`.
    pub fn load_variant_dataset(
        &self,
        flow: &str,
        variant: &str,
    ) -> Result<VariantDataset, EvalModesError> {
        validate_flow_name(flow)?;
        validate_variant_name(variant)?;
        let results_path = format!("{flow}/{variant}/results.jsonl");
        let results_read = self
            .state_root
            .read_file_bounded(&results_path, MAX_JSONL_BYTES)?;
        if results_read.truncated {
            return Err(EvalModesError::CapacityExceeded(format!(
                "`{results_path}` exceeds max {MAX_JSONL_BYTES} bytes"
            )));
        }
        let rows = parse_result_jsonl(&results_read.bytes, &results_path)?;

        let errors_path = format!("{flow}/{variant}/errors.jsonl");
        let errors = match self
            .state_root
            .read_file_bounded(&errors_path, MAX_JSONL_BYTES)
        {
            Ok(read) => {
                if read.truncated {
                    return Err(EvalModesError::CapacityExceeded(format!(
                        "`{errors_path}` exceeds max {MAX_JSONL_BYTES} bytes"
                    )));
                }
                parse_result_jsonl(&read.bytes, &errors_path)?
            }
            Err(FsSafeError::NotFound { .. }) => Vec::new(),
            Err(err) => return Err(EvalModesError::FsSafe(err)),
        };

        let traces_dir = format!("{flow}/{variant}/traces");
        let trace_files = match self.state_root.list_dir_bounded(&traces_dir, MAX_CASES) {
            Ok(entries) => entries.into_iter().map(|entry| entry.name).collect(),
            Err(FsSafeError::NotFound { .. }) => Vec::new(),
            Err(err) => return Err(EvalModesError::FsSafe(err)),
        };

        Ok(VariantDataset {
            rows,
            errors,
            trace_files,
        })
    }
}

/// Render a Markdown summary table across all gated rounds of `state`.
pub fn render_status_table(state: &RatchetState) -> String {
    let Some(goal) = &state.goal else {
        return "(no rounds gated yet)".to_owned();
    };
    if state.rounds.is_empty() {
        return "(no rounds gated yet)".to_owned();
    }

    let metrics = collect_tracked_metrics(goal);
    let mut headers = vec![
        "round".to_owned(),
        "variant".to_owned(),
        "change".to_owned(),
        "decision".to_owned(),
    ];
    for metric in &metrics {
        headers.push(format!("train {metric}"));
        headers.push(format!("test {metric}"));
    }

    let mut lines = Vec::with_capacity(state.rounds.len().saturating_add(2));
    lines.push(format!("| {} |", headers.join(" | ")));
    let divider = vec!["---"; headers.len()].join("|");
    lines.push(format!("|{divider}|"));

    for round in &state.rounds {
        let best_marker = if state
            .best
            .as_ref()
            .is_some_and(|best| best.variant == round.variant)
        {
            " *"
        } else {
            ""
        };
        let mut cells = vec![
            round.round.to_string(),
            format!("{}{best_marker}", round.variant),
            round.change.replace('|', "\\|"),
            format!("{:?}", round.decision).to_ascii_lowercase(),
        ];
        for metric in &metrics {
            cells.push(format_summary(round.train.get(metric), metric));
            cells.push(format_summary(round.test.get(metric), metric));
        }
        lines.push(format!("| {} |", cells.join(" | ")));
    }
    lines.join("\n")
}

struct RoundDecisionContext<'a> {
    state: &'a RatchetState,
    goal: &'a RatchetGoal,
    variant: &'a str,
    errored_only: &'a [String],
    known: &'a BTreeSet<&'a str>,
    metrics: &'a [String],
    means: &'a CaseMeans,
    test_summaries: &'a BTreeMap<String, SplitSummary>,
    reference_dataset: Option<&'a VariantDataset>,
}

type RoundDecisionTuple = (
    RoundDecision,
    GuardrailVerdict,
    Vec<String>,
    BTreeMap<String, SplitPairDelta>,
);

fn decide_variant_round(
    ctx: &RoundDecisionContext<'_>,
) -> Result<RoundDecisionTuple, EvalModesError> {
    let mut reasons = Vec::new();
    let mut deltas = BTreeMap::new();
    let mut guardrail_verdict = GuardrailVerdict::Passed;
    let decision;

    if ctx.variant == "baseline" {
        decision = RoundDecision::Baseline;
        if let Some(half) = ctx
            .test_summaries
            .get(&ctx.goal.target)
            .and_then(|sum| sum.half)
        {
            reasons.push(format!(
                "test noise floor on {}: +/-{half:.3}",
                ctx.goal.target
            ));
        }
        return Ok((decision, guardrail_verdict, reasons, deltas));
    }

    if !ctx.errored_only.is_empty() {
        decision = RoundDecision::Rerun;
        let sample: Vec<&str> = ctx
            .errored_only
            .iter()
            .take(5)
            .map(String::as_str)
            .collect();
        reasons.push(format!(
            "{} slot(s) only errored ({}); resume `{}` then re-gate",
            ctx.errored_only.len(),
            sample.join(", "),
            ctx.variant
        ));
        return Ok((decision, guardrail_verdict, reasons, deltas));
    }

    let reference = ctx
        .state
        .best
        .as_ref()
        .ok_or_else(|| {
            EvalModesError::InvalidState(
                "cannot gate candidate before baseline establishes best variant".to_owned(),
            )
        })?
        .variant
        .clone();
    let ref_data = ctx.reference_dataset.ok_or_else(|| {
        EvalModesError::InvalidState(format!(
            "reference dataset for `{reference}` is required to gate `{}`",
            ctx.variant
        ))
    })?;
    let ref_scored: Vec<&EvalResultRow> = ref_data
        .rows
        .iter()
        .filter(|row| ctx.known.contains(row.prompt_id.as_str()))
        .collect();
    let ref_means = compute_case_means(&ref_scored)?;

    for metric in ctx.metrics {
        let direction = ctx.goal.metric_direction(metric);
        let train_delta = paired_case_delta(
            ctx.means,
            &ref_means,
            &ctx.state.train_ids,
            metric,
            direction,
        )?;
        let test_delta = paired_case_delta(
            ctx.means,
            &ref_means,
            &ctx.state.test_ids,
            metric,
            direction,
        )?;
        deltas.insert(
            metric.clone(),
            SplitPairDelta {
                train: train_delta,
                test: test_delta,
            },
        );
    }

    guardrail_verdict = evaluate_guardrails(ctx.goal, &deltas);
    match &guardrail_verdict {
        GuardrailVerdict::Unmeasured { metrics: missing } => {
            return Err(EvalModesError::GuardrailUnmeasured(format!(
                "guardrail(s) {} have fewer than 2 paired cases vs `{reference}`",
                missing.join(", ")
            )));
        }
        GuardrailVerdict::Regressed { metrics: regressed } => {
            decision = RoundDecision::Revert;
            reasons.push(format!(
                "guardrail regressed vs {reference}: {}",
                regressed.join(", ")
            ));
        }
        GuardrailVerdict::Passed => {
            let target_delta = deltas.get(&ctx.goal.target).ok_or_else(|| {
                EvalModesError::InvalidState(format!(
                    "missing paired delta for target `{}`",
                    ctx.goal.target
                ))
            })?;
            if target_delta.train.verdict == MetricVerdict::Down
                || target_delta.test.verdict == MetricVerdict::Down
            {
                decision = RoundDecision::Revert;
                reasons.push(format!("{} regressed vs {reference}", ctx.goal.target));
            } else if target_delta.train.verdict == MetricVerdict::Up
                && target_delta.test.verdict == MetricVerdict::Up
            {
                decision = RoundDecision::Keep;
                reasons.push(format!(
                    "{} improved on train and test vs {reference}",
                    ctx.goal.target
                ));
            } else if target_delta.train.verdict == MetricVerdict::Up {
                decision = RoundDecision::Revert;
                reasons.push(format!(
                    "overfit suspect: train improved but test is flat vs {reference}"
                ));
            } else if target_delta.test.verdict == MetricVerdict::Up {
                decision = RoundDecision::Rerun;
                reasons.push(format!(
                    "test improved but train did not; append reps to `{}` and `{reference}` then re-gate",
                    ctx.variant
                ));
            } else {
                decision = RoundDecision::Revert;
                reasons.push(format!("no change outside 95% CI noise vs {reference}"));
            }
        }
    }

    Ok((decision, guardrail_verdict, reasons, deltas))
}

fn validate_slot_completeness(
    variant: &str,
    split_ids: &[String],
    reps: usize,
    dataset: &VariantDataset,
) -> Result<Vec<String>, EvalModesError> {
    let mut result_slots = BTreeSet::new();
    let mut duplicates = Vec::new();
    for row in &dataset.rows {
        let slot = (row.prompt_id.as_str(), row.rep);
        if !result_slots.insert(slot) {
            duplicates.push(format!("{}#{}", row.prompt_id, row.rep));
        }
    }
    if !duplicates.is_empty() {
        duplicates.truncate(10);
        return Err(EvalModesError::InvalidArgument(format!(
            "{variant} contains duplicate (case, rep) rows: {}",
            duplicates.join(", ")
        )));
    }

    let error_slots: BTreeSet<(&str, usize)> = dataset
        .errors
        .iter()
        .map(|row| (row.prompt_id.as_str(), row.rep))
        .collect();
    let mut missing_slots = Vec::new();
    let mut errored_only = Vec::new();
    for id in split_ids {
        for rep in 0..reps {
            let slot = (id.as_str(), rep);
            if result_slots.contains(&slot) {
                continue;
            }
            if error_slots.contains(&slot) {
                errored_only.push(format!("{id}#{rep}"));
            } else {
                missing_slots.push(format!("{id}#{rep}"));
            }
        }
    }
    if !missing_slots.is_empty() {
        let total = missing_slots.len();
        missing_slots.truncate(10);
        return Err(EvalModesError::InvalidArgument(format!(
            "{variant} is incomplete: {total} missing (case, rep) slot(s) ({})",
            missing_slots.join(", ")
        )));
    }
    if variant == "baseline" && !errored_only.is_empty() {
        let total = errored_only.len();
        errored_only.truncate(10);
        return Err(EvalModesError::InvalidArgument(format!(
            "baseline has {total} error-only slot(s) ({})",
            errored_only.join(", ")
        )));
    }
    Ok(errored_only)
}

fn format_summary(summary: Option<&SplitSummary>, metric: &str) -> String {
    let Some(sum) = summary else {
        return "-".to_owned();
    };
    let Some(mean) = sum.mean else {
        return "-".to_owned();
    };
    let precision = if metric == "cost_usd" { 4 } else { 3 };
    match sum.half {
        Some(half) => format!("{mean:.precision$} +/-{half:.precision$}"),
        None => format!("{mean:.precision$}"),
    }
}

fn parse_result_jsonl(bytes: &[u8], label: &str) -> Result<Vec<EvalResultRow>, EvalModesError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|err| EvalModesError::Serialization(format!("{label}: invalid UTF-8: {err}")))?;
    let mut rows = Vec::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(trimmed).map_err(|err| {
            EvalModesError::Serialization(format!(
                "{label} line {}: malformed JSON: {err}",
                line_idx.saturating_add(1)
            ))
        })?;
        let Some(obj) = value.as_object() else {
            return Err(EvalModesError::InvalidArgument(format!(
                "{label} line {}: row must be a JSON object",
                line_idx.saturating_add(1)
            )));
        };
        let prompt_id = obj
            .get("prompt_id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                EvalModesError::InvalidArgument(format!(
                    "{label} line {}: missing string `prompt_id`",
                    line_idx.saturating_add(1)
                ))
            })?
            .to_owned();
        let rep = match obj.get("rep") {
            None => 0,
            Some(val) => {
                let raw_rep = val.as_u64().ok_or_else(|| {
                    EvalModesError::InvalidArgument(format!(
                        "{label} line {}: invalid integer `rep`",
                        line_idx.saturating_add(1)
                    ))
                })?;
                usize::try_from(raw_rep).map_err(|_| {
                    EvalModesError::CapacityExceeded(format!(
                        "{label} line {}: `rep` exceeds usize range",
                        line_idx.saturating_add(1)
                    ))
                })?
            }
        };
        let status = obj
            .get("status")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned);
        let grade = obj.get("grade").cloned();
        let cost_usd = obj
            .get("cost_usd")
            .and_then(serde_json::Value::as_f64)
            .filter(|val| val.is_finite());

        let mut metrics = BTreeMap::new();
        for (key, val) in obj {
            if matches!(
                key.as_str(),
                "prompt_id" | "rep" | "status" | "grade" | "cost_usd"
            ) {
                continue;
            }
            if let Some(num) = val.as_f64().filter(|num| num.is_finite()) {
                metrics.insert(key.clone(), num);
            }
        }
        rows.push(EvalResultRow {
            prompt_id,
            rep,
            status,
            grade,
            cost_usd,
            metrics,
        });
    }
    Ok(rows)
}

fn extract_row_metrics(row: &EvalResultRow) -> BTreeMap<String, f64> {
    let mut metrics = BTreeMap::new();
    for (key, &value) in &row.metrics {
        if value.is_finite() {
            metrics.insert(key.clone(), value);
        }
    }
    if row.status.as_deref() != Some("truncated") {
        if let Some(grade) = &row.grade {
            match grade {
                serde_json::Value::Bool(flag) => {
                    metrics.insert("score".to_owned(), if *flag { 1.0 } else { 0.0 });
                }
                serde_json::Value::Number(num) => {
                    if let Some(val) = num.as_f64().filter(|val| val.is_finite()) {
                        metrics.insert("score".to_owned(), val);
                    }
                }
                serde_json::Value::Object(map) => {
                    for (key, val) in map {
                        match val {
                            serde_json::Value::Bool(flag) => {
                                metrics.insert(key.clone(), if *flag { 1.0 } else { 0.0 });
                            }
                            serde_json::Value::Number(num) => {
                                if let Some(val_f64) = num.as_f64().filter(|val| val.is_finite()) {
                                    metrics.insert(key.clone(), val_f64);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(cost) = row.cost_usd.filter(|val| val.is_finite()) {
        metrics.insert("cost_usd".to_owned(), cost);
    }
    metrics
}

fn compute_case_means(rows: &[&EvalResultRow]) -> Result<CaseMeans, EvalModesError> {
    let mut accum: BTreeMap<&str, BTreeMap<String, (f64, u32)>> = BTreeMap::new();
    for row in rows {
        let per_case = accum.entry(row.prompt_id.as_str()).or_default();
        for (metric, value) in extract_row_metrics(row) {
            let entry = per_case.entry(metric).or_insert((0.0, 0));
            entry.0 += value;
            entry.1 = entry.1.checked_add(1).ok_or_else(|| {
                EvalModesError::CapacityExceeded("per-case rep counter overflow".to_owned())
            })?;
        }
    }

    let mut means = CaseMeans::new();
    for (case_id, per_metric) in accum {
        let mut avg_map = BTreeMap::new();
        for (metric, (sum, count)) in per_metric {
            if count > 0 {
                avg_map.insert(metric, sum / f64::from(count));
            }
        }
        means.insert(case_id.to_owned(), avg_map);
    }
    Ok(means)
}

fn summarize_case_metric(
    means: &CaseMeans,
    ids: &[String],
    metric: &str,
) -> Result<SplitSummary, EvalModesError> {
    let values: Vec<f64> = ids
        .iter()
        .filter_map(|id| means.get(id)?.get(metric).copied())
        .collect();
    summarize_values(&values)
}

fn paired_case_delta(
    candidate: &CaseMeans,
    reference: &CaseMeans,
    ids: &[String],
    metric: &str,
    direction: Direction,
) -> Result<PairedDelta, EvalModesError> {
    let diffs: Vec<f64> = ids
        .iter()
        .filter_map(|id| {
            let cand = candidate.get(id)?.get(metric)?;
            let base = reference.get(id)?.get(metric)?;
            Some(cand - base)
        })
        .collect();
    student_t_95_gate(&diffs, direction)
}

fn collect_tracked_metrics(goal: &RatchetGoal) -> Vec<String> {
    let mut metrics = vec![goal.target.clone()];
    for metric in &goal.hold {
        if !metrics.contains(metric) {
            metrics.push(metric.clone());
        }
    }
    if !metrics.iter().any(|metric| metric == "cost_usd") {
        metrics.push("cost_usd".to_owned());
    }
    metrics
}

fn trace_case_id(filename: &str) -> Option<&str> {
    let without_ext = filename.strip_suffix(".json")?;
    let (case_id, rep_str) = without_ext.rsplit_once("_rep")?;
    if !case_id.is_empty()
        && !rep_str.is_empty()
        && rep_str.bytes().all(|byte| byte.is_ascii_digit())
    {
        Some(case_id)
    } else {
        None
    }
}
