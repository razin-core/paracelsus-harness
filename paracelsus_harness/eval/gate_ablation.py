"""Offline per-gate ablation replay over saved Turn-0 JSONL traces (zero GPU cost)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import CalculatorSpec, get_calculator_spec
from paracelsus_harness.eval.dataset import BenchmarkCase
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.eval.metrics import wilson_ci95
from paracelsus_harness.guards.grounding import run_grounding_guard
from paracelsus_harness.guards.physiology import run_physiology_guard
from paracelsus_harness.guards.units import (
    parse_compound_height_to_cm,
    resolve_unit_conversion,
    run_unit_guard,
)
from paracelsus_harness.models import EngineOutput, MissingCriterionPolicy


@dataclass(frozen=True, slots=True)
class GateStageSummary:
    """Metrics for a single offline replay stage (M2_no_guards / M2_G1 / M2_G1_G2 / M2_full)."""

    stage: str
    n_total: int
    n_answered: int
    n_correct: int
    n_false_answers: int
    overall_accuracy: float
    coverage: float
    accuracy_on_answered: float
    false_answer_rate: float
    false_discovery_rate: float
    false_discovery_rate_ci95: tuple[float, float]


@dataclass(frozen=True, slots=True)
class OfflineGateAblationReport:
    """Complete per-gate ablation & repair-regression status breakdown for one model trace."""

    model_id: str
    n_total: int
    stages: dict[str, GateStageSummary]
    gate_trigger_counts: dict[str, int]
    gate_false_reject_counts: dict[str, int]
    repair_regressions_by_final_status: dict[str, int]
    repair_regressions_by_class: dict[str, int]
    anchor_vacuous_rate: float = 0.0


def _extract_unguarded_params(
    spec: CalculatorSpec,
    raw_params: dict[str, Any],
    *,
    convert_units: bool,
    missing_criterion_policy: MissingCriterionPolicy,
) -> dict[str, float | int | bool | str] | None:
    """Convert raw Turn-0 parameters directly to calculator inputs without Gate 1-3 blocking."""
    result: dict[str, float | int | bool | str] = {}
    for policy in spec.fields:
        entry = raw_params.get(policy.name)
        if not isinstance(entry, dict):
            if policy.allow_not_mentioned and policy.default_value is not None:
                result[policy.name] = policy.default_value
                continue
            return None

        status = entry.get("status")
        val = entry.get("value")
        raw_quote = entry.get("raw_quote")
        raw_unit = entry.get("unit")

        if policy.field_kind == "numeric_measurement":
            if status != "present":
                return None
            if convert_units and policy.analyte_id is not None:
                rule = resolve_unit_conversion(policy.analyte_id, raw_unit)
                if rule is not None and rule.parser == "parse_compound_height_to_cm":
                    if not isinstance(raw_quote, str):
                        return None
                    try:
                        result[policy.name] = parse_compound_height_to_cm(raw_quote)
                    except ValueError:
                        return None
                    continue
                if rule is not None and rule.scale is not None and isinstance(val, (int, float)):
                    if isinstance(val, bool):
                        return None
                    result[policy.name] = float(val) * rule.scale + rule.offset
                    continue
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return None
            result[policy.name] = float(val)
        else:
            if status == "not_mentioned":
                if not policy.allow_not_mentioned:
                    return None
                if (
                    missing_criterion_policy == "strict_clinical"
                    and policy.strict_abstain_if_missing
                ):
                    return None
                if policy.default_value is not None:
                    result[policy.name] = policy.default_value
                    continue
                return None
            if status == "absent":
                if policy.value_type == "bool":
                    result[policy.name] = False
                elif isinstance(val, str) and policy.enum_values and val in policy.enum_values:
                    result[policy.name] = val
                elif policy.default_value is not None:
                    result[policy.name] = policy.default_value
                else:
                    return None
                continue
            if policy.value_type == "bool":
                if not isinstance(val, bool):
                    return None
                result[policy.name] = val
            elif policy.value_type == "enum":
                if (
                    not isinstance(val, str)
                    or not policy.enum_values
                    or val not in policy.enum_values
                ):
                    return None
                result[policy.name] = val
    return result


def _try_compute(
    slug: str,
    params: dict[str, float | int | bool | str] | None,
) -> float | int | None:
    if params is None:
        return None
    try:
        ans, _flags = compute_calculator(slug, params)
        return ans
    except (ValueError, KeyError, ZeroDivisionError, OverflowError):
        return None


def _build_stage_summary(
    stage: str,
    n_total: int,
    n_answered: int,
    n_correct: int,
) -> GateStageSummary:
    n_false = n_answered - n_correct
    return GateStageSummary(
        stage=stage,
        n_total=n_total,
        n_answered=n_answered,
        n_correct=n_correct,
        n_false_answers=n_false,
        overall_accuracy=(n_correct / n_total) if n_total else 0.0,
        coverage=(n_answered / n_total) if n_total else 0.0,
        accuracy_on_answered=(n_correct / n_answered) if n_answered else 0.0,
        false_answer_rate=(n_false / n_total) if n_total else 0.0,
        false_discovery_rate=(n_false / n_answered) if n_answered else 0.0,
        false_discovery_rate_ci95=wilson_ci95(n_false, n_answered) if n_answered else (0.0, 0.0),
    )


def run_offline_gate_ablation(
    *,
    jsonl_path: Path,
    cases_by_id: dict[str, BenchmarkCase],
) -> OfflineGateAblationReport:
    """Replay Turn-0 JSONL traces through M2_raw -> M2_convert -> M2_G1 -> M2_G1_G2 -> M2_full."""
    stage_names = ("M2_raw", "M2_convert", "M2_G1", "M2_G1_G2", "M2_full")
    answered_counts = {s: 0 for s in stage_names}
    correct_counts = {s: 0 for s in stage_names}
    gate_triggers = {"gate1_grounding": 0, "gate2_units": 0, "gate3_physiology": 0}
    gate_false_rejects = {"gate1_grounding": 0, "gate2_units": 0, "gate3_physiology": 0}
    reg_by_status = {"present": 0, "absent": 0, "not_mentioned": 0}
    anchor_total = 0
    anchor_vacuous = 0

    model_id = "unknown"
    n_total = 0

    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        out = EngineOutput.model_validate_json(raw_line)
        model_id = out.provenance.model_id
        case = cases_by_id.get(out.case_id)
        if case is None:
            continue
        n_total += 1
        spec = get_calculator_spec(out.calculator_id)
        t0 = out.turns[0] if out.turns else None
        raw_params = (
            t0.parsed_payload.get("parameters")
            if t0 is not None
            and t0.valid_json
            and isinstance(t0.parsed_payload, dict)
            and isinstance(t0.parsed_payload.get("parameters"), dict)
            else None
        )

        # Stage 1: M2_raw (Python arithmetic directly on Turn-0 extracted numbers, no unit conv)
        no_guard_params = (
            _extract_unguarded_params(
                spec,
                raw_params,
                convert_units=False,
                missing_criterion_policy=out.missing_criterion_policy,
            )
            if raw_params is not None
            else None
        )
        ans_raw = _try_compute(spec.slug, no_guard_params)
        corr_raw = grade_prediction(
            ans_raw,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )
        if ans_raw is not None:
            answered_counts["M2_raw"] += 1
            if corr_raw:
                correct_counts["M2_raw"] += 1

        # Stage 2: M2_convert (deterministic unit conversion without Gate 1-3 blocking)
        oracle_conv_params = (
            _extract_unguarded_params(
                spec,
                raw_params,
                convert_units=True,
                missing_criterion_policy=out.missing_criterion_policy,
            )
            if raw_params is not None
            else None
        )
        ans_convert = _try_compute(spec.slug, oracle_conv_params)
        oracle_correct = grade_prediction(
            ans_convert,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )
        if ans_convert is not None:
            answered_counts["M2_convert"] += 1
            if oracle_correct:
                correct_counts["M2_convert"] += 1

        # Stages 3-5: Gate 1 -> Gate 2 -> Gate 3
        if raw_params is not None and case.patient_note is not None:
            g1 = run_grounding_guard(
                spec,
                case.patient_note,
                raw_params,
                temporal_mode=out.temporal_mode,
                missing_criterion_policy=out.missing_criterion_policy,
            )
            anchor_total += g1.anchor_checks_total
            anchor_vacuous += g1.anchor_checks_vacuous
            g2 = run_unit_guard(spec, raw_params, g1)
            g3 = run_physiology_guard(
                spec,
                g2,
                missing_criterion_policy=out.missing_criterion_policy,
            )

            if not g1.passed:
                gate_triggers["gate1_grounding"] += 1
                if oracle_correct:
                    gate_false_rejects["gate1_grounding"] += 1
            else:
                g1_partial = (
                    out.missing_criterion_policy == "strict_clinical"
                    and bool(g1.unmentioned_fields)
                )
                ans_g1 = None if g1_partial else _try_compute(spec.slug, g1.normalized_params)
                if ans_g1 is not None:
                    answered_counts["M2_G1"] += 1
                    if grade_prediction(
                        ans_g1,
                        ground_truth=case.ground_truth,
                        lower_limit=case.lower_limit,
                        upper_limit=case.upper_limit,
                    ):
                        correct_counts["M2_G1"] += 1

                if not g2.passed:
                    gate_triggers["gate2_units"] += 1
                    if oracle_correct:
                        gate_false_rejects["gate2_units"] += 1
                else:
                    g2_partial = (
                        out.missing_criterion_policy == "strict_clinical"
                        and bool(g2.unmentioned_fields)
                    )
                    ans_g2 = None if g2_partial else _try_compute(spec.slug, g2.normalized_params)
                    if ans_g2 is not None:
                        answered_counts["M2_G1_G2"] += 1
                        if grade_prediction(
                            ans_g2,
                            ground_truth=case.ground_truth,
                            lower_limit=case.lower_limit,
                            upper_limit=case.upper_limit,
                        ):
                            correct_counts["M2_G1_G2"] += 1

                    if not g3.passed:
                        gate_triggers["gate3_physiology"] += 1
                        if oracle_correct:
                            gate_false_rejects["gate3_physiology"] += 1
                    else:
                        g3_partial = (
                            out.missing_criterion_policy == "strict_clinical"
                            and bool(g3.unmentioned_fields)
                        )
                        ans_g3 = (
                            None if g3_partial else _try_compute(spec.slug, g3.normalized_params)
                        )
                        if ans_g3 is not None:
                            answered_counts["M2_full"] += 1
                            if grade_prediction(
                                ans_g3,
                                ground_truth=case.ground_truth,
                                lower_limit=case.lower_limit,
                                upper_limit=case.upper_limit,
                            ):
                                correct_counts["M2_full"] += 1

        # M3 repair regression breakdown by final status (from saved trace)
        was_candidate = bool(
            t0 is not None and not t0.guard_result.passed and len(out.turns) > 1
        )
        m3_answered = out.outcome == "ANSWERED" and out.calculated_answer is not None
        m3_correct = grade_prediction(
            out.calculated_answer,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )
        if was_candidate and m3_answered and not m3_correct:
            from paracelsus_harness.eval.report import _reconstruct_effective_final_params

            fparams = _reconstruct_effective_final_params(out)
            if fparams:
                t0_viol = {v.field_name for v in t0.guard_result.violations} if t0 else set()
                seen: set[str] = set()
                for fname in t0_viol or set(fparams.keys()):
                    entry = fparams.get(fname)
                    if isinstance(entry, dict) and entry.get("status") in reg_by_status:
                        seen.add(str(entry["status"]))
                for st in seen:
                    reg_by_status[st] += 1

    stages = {
        s: _build_stage_summary(s, n_total, answered_counts[s], correct_counts[s])
        for s in stage_names
    }
    return OfflineGateAblationReport(
        model_id=model_id,
        n_total=n_total,
        stages=stages,
        gate_trigger_counts=gate_triggers,
        gate_false_reject_counts=gate_false_rejects,
        repair_regressions_by_final_status=reg_by_status,
        repair_regressions_by_class=dict(reg_by_status),
        anchor_vacuous_rate=(anchor_vacuous / anchor_total) if anchor_total else 0.0,
    )
