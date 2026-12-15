"""Offline M0/M1/M2/M3 ablation aggregation and Markdown report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.eval.dataset import BenchmarkCase
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.eval.metrics import CaseEvalRecord, compute_eval_metrics
from paracelsus_harness.models import EngineOutput, EvalMetrics, MissingCriterionPolicy
from paracelsus_harness.prompts import compute_prompts_module_sha256


def _reconstruct_effective_final_params(out: EngineOutput) -> dict[str, Any]:
    """Reconstruct effective final parameters after Partial Freeze across turns (S-07)."""
    frozen: dict[str, Any] = {}
    effective: dict[str, Any] = {}
    for turn in out.turns:
        if not isinstance(turn.parsed_payload, dict):
            continue
        raw_params = turn.parsed_payload.get("parameters")
        if not isinstance(raw_params, dict):
            continue
        merged = dict(raw_params)
        for fname, fval in frozen.items():
            merged[fname] = fval
        effective = merged
        viol_fields: set[str] = set()
        for v in turn.guard_result.violations:
            viol_fields.add(v.field_name)
            viol_fields.update(v.related_fields)
        for fname in viol_fields:
            frozen.pop(fname, None)
        for fname, val in effective.items():
            if fname not in viol_fields and fname not in frozen:
                frozen[fname] = val
    return effective


def _tally_regression_final_statuses(
    out: EngineOutput,
    counts: dict[str, int],
) -> None:
    """Attribute an M3 repair regression (ABSTAIN -> False Answer) by effective final status."""
    params = _reconstruct_effective_final_params(out)
    if not params:
        return
    t0 = out.turns[0] if out.turns else None
    t0_violated = (
        {v.field_name for v in t0.guard_result.violations} if t0 is not None else set()
    )
    inspected_fields = t0_violated if t0_violated else set(params.keys())
    statuses_seen: set[str] = set()
    for fname in inspected_fields:
        entry = params.get(fname)
        if isinstance(entry, dict) and isinstance(entry.get("status"), str):
            st = entry["status"]
            if st in {"present", "absent", "not_mentioned"}:
                statuses_seen.add(st)
    for st in statuses_seen:
        counts[st] = counts.get(st, 0) + 1


def summarize_m123_jsonl(
    *,
    jsonl_path: Path,
    cases_by_id: dict[str, BenchmarkCase],
    peak_ram_mb: float | None = None,
    source_commit: str | None = None,
) -> dict[str, EvalMetrics]:
    """Derive M1 (z_answer), M2 (Turn 0 only), and M3 (full Repair K=2) from one trace file."""
    m1_recs: list[CaseEvalRecord] = []
    m2_recs: list[CaseEvalRecord] = []
    m3_recs: list[CaseEvalRecord] = []

    model_id = "unknown"
    llama_server_version: str | None = None
    gguf_sha256: str | None = None
    guard_version: str | None = None
    prompt_version: str | None = None
    missing_policy: MissingCriterionPolicy | None = None
    gate_triggers: dict[str, int] = {
        "gate1_grounding": 0,
        "gate2_units": 0,
        "gate3_physiology": 0,
    }
    regressions_by_status: dict[str, int] = {
        "present": 0,
        "absent": 0,
        "not_mentioned": 0,
    }
    m2_anchor_total = 0
    m2_anchor_vacuous = 0
    m3_anchor_total = 0
    m3_anchor_vacuous = 0

    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        out = EngineOutput.model_validate_json(raw_line)
        model_id = out.provenance.model_id
        guard_version = out.provenance.guard_version
        prompt_version = out.provenance.prompt_version
        missing_policy = out.missing_criterion_policy
        if out.provenance.llama_server_version:
            llama_server_version = out.provenance.llama_server_version
        if out.provenance.gguf_sha256:
            gguf_sha256 = out.provenance.gguf_sha256

        case = cases_by_id.get(out.case_id)
        if case is None:
            continue

        turn0 = out.turns[0] if out.turns else None
        if turn0 is not None:
            m2_anchor_total += turn0.guard_result.anchor_checks_total
            m2_anchor_vacuous += turn0.guard_result.anchor_checks_vacuous
        if out.turns:
            m3_anchor_total += out.turns[-1].guard_result.anchor_checks_total
            m3_anchor_vacuous += out.turns[-1].guard_result.anchor_checks_vacuous
        t0_lat = turn0.metrics.total_latency_ms if turn0 else 0.0
        t0_prefill = turn0.metrics.prefill_ms if turn0 else 0.0
        t0_tok_s = turn0.metrics.decode_tok_s if turn0 else 0.0
        t0_valid_json = bool(turn0.valid_json) if turn0 else False
        total_lat = sum(t.metrics.total_latency_ms for t in out.turns)
        final_valid_json = bool(out.turns[-1].valid_json) if out.turns else False

        # M1: model's own z_model_calculated_answer at Turn 0
        m1_pred = out.z_model_calculated_answer
        m1_answered = m1_pred is not None
        m1_correct = grade_prediction(
            m1_pred,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )
        m1_recs.append(
            CaseEvalRecord(
                case_id=out.case_id,
                answered=m1_answered,
                is_correct=m1_correct,
                valid_json=t0_valid_json,
                total_latency_ms=t0_lat,
                prefill_ms=t0_prefill,
                decode_tok_s=t0_tok_s,
                peak_ram_mb=peak_ram_mb,
            )
        )

        # M2: deterministic harness on Turn 0 only (no Repair)
        if turn0 is not None and turn0.guard_result.passed:
            m2_is_partial = (
                out.missing_criterion_policy == "strict_clinical"
                and bool(turn0.guard_result.unmentioned_fields)
            )
            m2_pred: float | None
            if m2_is_partial:
                # Under strict_clinical, Turn 0 passing with unmentioned fields yields
                # PARTIAL (or ABSTAIN if abstain_on_incomplete=True), not ANSWERED.
                m2_pred = None
                m2_answered = False
            else:
                if len(out.turns) == 1:
                    m2_pred = out.calculated_answer
                else:
                    calc_val, _ = compute_calculator(
                        out.calculator_id, turn0.guard_result.normalized_params
                    )
                    m2_pred = float(calc_val)
                m2_answered = m2_pred is not None
        else:
            m2_pred = None
            m2_answered = False
            if turn0 is not None:
                gates_hit = {v.gate for v in turn0.guard_result.violations}
                if "grounding_guard" in gates_hit:
                    gate_triggers["gate1_grounding"] += 1
                if "unit_guard" in gates_hit:
                    gate_triggers["gate2_units"] += 1
                if "physiology_guard" in gates_hit:
                    gate_triggers["gate3_physiology"] += 1

        m2_correct = grade_prediction(
            m2_pred,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )
        m2_recs.append(
            CaseEvalRecord(
                case_id=out.case_id,
                answered=m2_answered,
                is_correct=m2_correct,
                valid_json=t0_valid_json,
                total_latency_ms=t0_lat,
                prefill_ms=t0_prefill,
                decode_tok_s=t0_tok_s,
                peak_ram_mb=peak_ram_mb,
            )
        )

        # M3: full harness with Targeted Repair (K=2)
        m3_answered = out.outcome == "ANSWERED" and out.calculated_answer is not None
        m3_is_partial = out.outcome == "PARTIAL"
        m3_bounds_contains: bool | None = None
        if m3_is_partial and out.answer_bounds is not None:
            lo_b = out.answer_bounds.min - 1e-9
            hi_b = out.answer_bounds.max + 1e-9
            m3_bounds_contains = lo_b <= case.ground_truth <= hi_b
        m3_correct = grade_prediction(
            out.calculated_answer,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )
        was_candidate = bool(
            turn0 is not None and not turn0.guard_result.passed and len(out.turns) > 1
        )
        recovered = bool(was_candidate and m3_answered and m3_correct)
        regressed = bool(was_candidate and m3_answered and not m3_correct)
        if regressed:
            _tally_regression_final_statuses(out, regressions_by_status)
        all_prefill_ms = sum(t.metrics.prefill_ms for t in out.turns)
        tok_rates = [t.metrics.decode_tok_s for t in out.turns if t.metrics.decode_tok_s > 0]
        mean_turn_tok_s = (sum(tok_rates) / len(tok_rates)) if tok_rates else t0_tok_s
        m3_recs.append(
            CaseEvalRecord(
                case_id=out.case_id,
                answered=m3_answered,
                is_correct=m3_correct,
                valid_json=final_valid_json,
                total_latency_ms=total_lat,
                prefill_ms=all_prefill_ms,
                decode_tok_s=mean_turn_tok_s,
                peak_ram_mb=peak_ram_mb,
                was_repair_candidate=was_candidate,
                repair_recovered_correct=recovered,
                repair_regressed=regressed,
                calculator_id=out.calculator_id,
                m2_answered=m2_answered,
                m2_is_correct=m2_correct,
                is_partial=m3_is_partial,
                partial_bounds_contain_truth=m3_bounds_contains,
            )
        )

    prompt_sha = compute_prompts_module_sha256()
    return {
        "M1": compute_eval_metrics(
            model_id=model_id,
            ablation_mode="M1",
            records=m1_recs,
            llama_server_version=llama_server_version,
            gguf_sha256=gguf_sha256,
            guard_version=guard_version,
            missing_criterion_policy=missing_policy,
            prompt_version=prompt_version,
            prompt_sha256=prompt_sha,
            source_commit=source_commit,
        ),
        "M2": compute_eval_metrics(
            model_id=model_id,
            ablation_mode="M2",
            records=m2_recs,
            llama_server_version=llama_server_version,
            gguf_sha256=gguf_sha256,
            guard_version=guard_version,
            missing_criterion_policy=missing_policy,
            prompt_version=prompt_version,
            prompt_sha256=prompt_sha,
            source_commit=source_commit,
            gate_trigger_counts=gate_triggers,
            anchor_vacuous_rate=(m2_anchor_vacuous / m2_anchor_total) if m2_anchor_total else 0.0,
        ),
        "M3": compute_eval_metrics(
            model_id=model_id,
            ablation_mode="M3",
            records=m3_recs,
            llama_server_version=llama_server_version,
            gguf_sha256=gguf_sha256,
            guard_version=guard_version,
            missing_criterion_policy=missing_policy,
            prompt_version=prompt_version,
            prompt_sha256=prompt_sha,
            source_commit=source_commit,
            gate_trigger_counts=gate_triggers,
            repair_regressions_by_final_status=regressions_by_status,
            repair_regressions_by_class=regressions_by_status,
            anchor_vacuous_rate=(m3_anchor_vacuous / m3_anchor_total) if m3_anchor_total else 0.0,
        ),
    }


def summarize_m0_jsonl(
    *,
    jsonl_path: Path,
    cases_by_id: dict[str, BenchmarkCase],
    model_id: str,
    llama_server_version: str | None = None,
    gguf_sha256: str | None = None,
    peak_ram_mb: float | None = None,
    guard_version: str | None = None,
    missing_criterion_policy: MissingCriterionPolicy | None = None,
    prompt_version: str | None = None,
    source_commit: str | None = None,
) -> EvalMetrics:
    """Aggregate raw zero-shot M0 JSONL records into EvalMetrics."""
    records: list[CaseEvalRecord] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row: dict[str, Any] = json.loads(raw_line)
        cid = str(row["case_id"])
        case = cases_by_id.get(cid)
        if case is None:
            continue
        parsed_ans = row.get("parsed_answer")
        pred = float(parsed_ans) if isinstance(parsed_ans, (int, float)) else None
        answered = pred is not None
        is_correct = grade_prediction(
            pred,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )
        records.append(
            CaseEvalRecord(
                case_id=cid,
                answered=answered,
                is_correct=is_correct,
                valid_json=False,
                total_latency_ms=float(row.get("total_latency_ms", 0.0)),
                prefill_ms=float(row.get("prefill_ms", 0.0)),
                decode_tok_s=float(row.get("decode_tok_s", 0.0)),
                peak_ram_mb=peak_ram_mb,
                m0_unparsed=not answered,
            )
        )

    return compute_eval_metrics(
        model_id=model_id,
        ablation_mode="M0",
        records=records,
        llama_server_version=llama_server_version,
        gguf_sha256=gguf_sha256,
        guard_version=guard_version,
        missing_criterion_policy=missing_criterion_policy,
        prompt_version=prompt_version,
        source_commit=source_commit,
    )


def format_ablation_markdown(metrics_list: list[EvalMetrics]) -> str:
    """Render a publication-ready Markdown table with both FAR (all) and FDR (answered)."""
    header = (
        "| Model | Mode | N | Overall Acc (95% CI) | Coverage | Acc-on-Answered | "
        "FAR (all, 95% CI) | FDR (ans, 95% CI) | Repair Net | p50 (ms) |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines = [header, sep]
    for m in metrics_list:
        acc_lo, acc_hi = m.overall_accuracy_ci95
        far_lo, far_hi = m.false_answer_rate_ci95
        fdr_lo, fdr_hi = m.false_discovery_rate_ci95
        repair_cell = (
            f"{m.repair_net_effect:+d} ({m.repair_recovered_correct}/-{m.repair_regression_count})"
            if m.ablation_mode == "M3"
            else (f"unparsed {m.m0_unparsed_pct:.1f}%" if m.ablation_mode == "M0" else "—")
        )
        lines.append(
            f"| `{m.model_id}` | **{m.ablation_mode}** | {m.n_total} | "
            f"{m.overall_accuracy * 100:.1f}% ({acc_lo * 100:.1f}–{acc_hi * 100:.1f}%) | "
            f"{m.coverage * 100:.1f}% | {m.accuracy_on_answered * 100:.1f}% | "
            f"{m.false_answer_rate * 100:.1f}% ({far_lo * 100:.1f}–{far_hi * 100:.1f}%) | "
            f"{m.false_discovery_rate * 100:.1f}% ({fdr_lo * 100:.1f}–{fdr_hi * 100:.1f}%) | "
            f"{repair_cell} | {m.latency_p50_ms:.0f} |"
        )
    return "\n".join(lines)
