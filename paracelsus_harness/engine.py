"""Core Paracelsus orchestration engine: Infer -> Verify -> Targeted Repair (K=2) -> ABSTAIN."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from paracelsus_harness import (
    GUARD_VERSION,
    PROMPT_VERSION,
    REGULATORY_DISCLAIMER,
)
from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.calculators.base import (
    DISCRETE_NUMERIC_BOUND_PROBES,
    DecisionThreshold,
)
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import CalculatorSpec, get_calculator_spec
from paracelsus_harness.derivation import DERIVATION_RULES_SHA256
from paracelsus_harness.guards.confounders import evaluate_confounders
from paracelsus_harness.guards.grounding import (
    detect_multi_value_conflicts,
    detect_panel_alignment_ambiguous,
)
from paracelsus_harness.guards.physiology import run_physiology_guard
from paracelsus_harness.guards.pipeline import run_all_guards
from paracelsus_harness.guards.units import (
    compute_guard_status,
    normalize_unit_token,
    run_unit_guard,
)
from paracelsus_harness.models import (
    AbstainReason,
    AnswerBounds,
    ClinicalFlag,
    ConflictResolution,
    EngineOutput,
    GuardResult,
    GuardViolation,
    MissingCriterionPolicy,
    MultiValueConflict,
    OutcomeType,
    ParameterSource,
    PartialReason,
    ProvenanceMeta,
    ResultCompleteness,
    TemporalMode,
    TurnMetrics,
    TurnTrace,
    ViolationCode,
)
from paracelsus_harness.prompts import (
    build_repair_feedback,
    build_system_prompt,
    build_user_prompt,
    compute_prefix_sha256,
)
from paracelsus_harness.schemas import SchemaMode, build_extraction_schema, serialize_schema

_TERMINAL_MISSING_CODES = frozenset(
    {
        "missing_required",
        "incomplete_criteria_strict",
        "population_mismatch_strict",
    }
)


def compute_input_hash(calculator_slug: str, patient_note: str) -> str:
    """Deterministic SHA-256 of calculator_id + Patient Note for ProvenanceMeta."""
    payload = f"{calculator_slug}\n{patient_note}".encode()
    return hashlib.sha256(payload).hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _parse_model_json(raw_text: str) -> tuple[bool, dict[str, Any] | None]:
    try:
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError):
        return False, None
    if not isinstance(parsed, dict):
        return False, None
    return True, parsed


def _extract_z_answer(parsed: dict[str, Any] | None, mode: SchemaMode) -> float | None:
    if mode != "eval" or parsed is None:
        return None
    raw_val = parsed.get("z_model_calculated_answer")
    if isinstance(raw_val, bool) or raw_val is None:
        return None
    if isinstance(raw_val, (int, float)):
        return float(raw_val)
    return None


def _adapter_terminal_guard_result(error_code: str) -> GuardResult:
    return GuardResult(
        status="ABSTAIN_MISSING",
        passed=False,
        violations=[
            GuardViolation(
                gate="grounding_guard",
                field_name="__root__",
                code="adapter_terminal_error",
                message=f"Adapter terminated fail-closed with terminal error: {error_code}.",
            )
        ],
    )


def _invalid_json_guard_result(message: str) -> GuardResult:
    return GuardResult(
        status="REJECT_REPAIRABLE",
        passed=False,
        violations=[
            GuardViolation(
                gate="grounding_guard",
                field_name="__root__",
                code="invalid_json",
                message=message,
            )
        ],
    )


def _resolve_outcome_and_completeness(
    *,
    guard_passed: bool,
    unmentioned_fields: list[str],
    missing_criterion_policy: MissingCriterionPolicy,
    abstain_on_incomplete: bool,
    has_unfillable_fields: bool = False,
) -> tuple[OutcomeType, ResultCompleteness]:
    if not guard_passed:
        return "ABSTAIN", "incomplete"
    if not unmentioned_fields:
        return "ANSWERED", "complete"
    if missing_criterion_policy == "benchmark_zero_fill" and not has_unfillable_fields:
        return "ANSWERED", "zero_filled"
    if abstain_on_incomplete:
        return "ABSTAIN", "incomplete"
    return "PARTIAL", "incomplete"


def _build_initial_provenance(
    normalized_params: dict[str, float | int | bool | str],
    unmentioned_fields: list[str],
) -> dict[str, ParameterSource]:
    unmentioned_set = set(unmentioned_fields)
    return {
        name: ("default_zero_fill" if name in unmentioned_set else "extracted")
        for name in normalized_params
    }


def _zero_turn_metrics() -> TurnMetrics:
    return TurnMetrics(
        prompt_tokens=0,
        completion_tokens=0,
        cached_tokens=0,
        prefill_ms=0.0,
        decode_ms=0.0,
        total_latency_ms=0.0,
        decode_tok_s=0.0,
    )


_NEGATIVE_WEIGHT_BOOL_FIELDS: dict[str, frozenset[str]] = {
    "wells_dvt": frozenset({"alternative_dx_as_likely"}),
}
_MONOTONE_ANALYTICAL_BOUND_CALCULATORS: frozenset[str] = frozenset(
    {"heart_score", "wells_dvt", "wells_pe", "cha2ds2_vasc", "curb_65"}
)


def _has_unfillable_partial_fields(
    spec: CalculatorSpec,
    normalized_params: dict[str, float | int | bool | str],
    unmentioned_fields: list[str],
) -> bool:
    """True if any unmentioned field is clinical_judgment or absent from normalized_params."""
    for fname in unmentioned_fields:
        policy = spec.field_map.get(fname)
        if policy is not None and policy.field_kind == "clinical_judgment":
            return True
        if fname not in normalized_params:
            return True
    return False


_VIOLATION_TO_ABSTAIN_REASON: dict[ViolationCode, AbstainReason] = {
    "invalid_json": "invalid_json",
    "missing_required": "missing_required",
    "incomplete_criteria_strict": "incomplete_criteria",
    "negated_criterion_marked_true": "negation",
    "absent_without_negation_evidence": "negation",
    "family_history_disallowed": "family_history",
    "unknown_or_incompatible_unit": "unit_scale",
    "unit_not_in_quote": "unit_scale",
    "hard_impossible_bound": "physiology",
    "cross_field_inconsistency": "physiology",
    "population_mismatch_strict": "physiology",
    "result_out_of_range": "physiology",
    "applicability_violation": "applicability",
    "qualitative_normal_numeric_not_allowed": "qualitative_normal",
    "conflicting_evidence": "grounding_violation",
    "quote_not_found": "grounding_violation",
    "value_not_in_quote": "grounding_violation",
    "analyte_anchor_mismatch": "grounding_violation",
    "temporal_mismatch": "grounding_violation",
    "non_patient_target_value": "grounding_violation",
    "adapter_terminal_error": "grounding_violation",
}

_FLAG_TO_PARTIAL_REASON: dict[str, PartialReason] = {
    "qualitative_normal_abstains_numeric": "qualitative_normal",
    "unassessable_airway_or_not_assessed": "unassessable_airway_or_not_assessed",
    "pending_or_unperformed": "pending_or_unperformed",
    "unperformed_or_absent_not_normal": "pending_or_unperformed",
    "observed_vs_derived": "observed_vs_derived",
    "multi_value_conflict": "multi_value_conflict",
    "panel_alignment_ambiguous": "panel_alignment_ambiguous",
    "confounded_by": "confounded_by",
    "subjective_operator_only": "subjective_operator_only",
}

_FLAG_TO_ABSTAIN_REASON: dict[str, AbstainReason] = {
    "qualitative_normal_abstains_numeric": "qualitative_normal",
    "observed_vs_derived": "observed_vs_derived",
    "multi_value_conflict": "multi_value_conflict",
    "panel_alignment_ambiguous": "panel_alignment_ambiguous",
    "confounded_by": "confounded_by",
    "subjective_operator_only": "subjective_operator_only",
}

# Explicit opt-in allowlist for operator_only_subjective=True (PR #54).
# Objective bedside/exam scales (gcs, centor_mcisaac) are intentionally excluded.
SUBJECTIVE_OPERATOR_ONLY_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("heart_score", "suspicion_history"),
        ("wells_pe", "pe_most_likely"),
        ("wells_dvt", "alternative_dx_as_likely"),
        ("child_pugh", "ascites"),
        ("child_pugh", "encephalopathy"),
    }
)


def _resolve_outcome_reasons(
    spec: CalculatorSpec,
    outcome: OutcomeType,
    unmentioned_fields: list[str],
    violations: list[GuardViolation],
    clinical_flags: list[ClinicalFlag],
) -> tuple[list[PartialReason], list[AbstainReason]]:
    """Deterministically map outcome, violations, flags, and missing fields to closed enums."""
    if outcome == "ANSWERED":
        return [], []

    if outcome == "PARTIAL":
        reasons: set[PartialReason] = set()
        explained_fields: set[str] = set()
        for fl in clinical_flags:
            mapped = _FLAG_TO_PARTIAL_REASON.get(fl.flag_code)
            if mapped is not None:
                reasons.add(mapped)
                explained_fields.add(fl.field_name)
        for fname in unmentioned_fields:
            if fname in explained_fields:
                continue
            policy = spec.field_map.get(fname)
            if policy is not None and not policy.allow_not_mentioned:
                reasons.add("missing_required")
            else:
                reasons.add("incomplete_criteria")
        if not reasons:
            reasons.add("incomplete_criteria")
        return sorted(reasons), []

    abstain: set[AbstainReason] = set()
    for v in violations:
        abstain.add(_VIOLATION_TO_ABSTAIN_REASON.get(v.code, "grounding_violation"))
    for fl in clinical_flags:
        mapped_abstain = _FLAG_TO_ABSTAIN_REASON.get(fl.flag_code)
        if mapped_abstain is not None:
            abstain.add(mapped_abstain)
    if not abstain:
        if unmentioned_fields:
            abstain.add("incomplete_criteria")
        else:
            abstain.add("grounding_violation")
    return [], sorted(abstain)


def _meets_threshold(score: float, threshold: DecisionThreshold) -> bool:
    if threshold.operator == "ge":
        return score >= threshold.value
    if threshold.operator == "gt":
        return score > threshold.value
    if threshold.operator == "le":
        return score <= threshold.value
    return score < threshold.value


def _resolve_sex_key(params: dict[str, float | int | bool | str]) -> str | None:
    raw = params.get("sex")
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"male", "female"}:
            return low
    return None


def _compute_partial_bounds_and_sensitivity(
    spec: CalculatorSpec,
    normalized_params: dict[str, float | int | bool | str],
    unmentioned_fields: list[str],
) -> tuple[AnswerBounds | None, list[str]]:
    """Compute exact PARTIAL [min, max] bounds and decision_sensitive_fields in one pass."""
    if not unmentioned_fields:
        return None, []
    domains: list[tuple[bool | str | float, ...]] = []
    domain_product = 1
    for fname in unmentioned_fields:
        policy = spec.field_map.get(fname)
        if policy is None:
            return None, []
        if policy.value_type == "bool":
            dom: tuple[bool | str | float, ...] = (False, True)
        elif policy.value_type == "enum" and policy.enum_values:
            dom = tuple(policy.enum_values)
        elif policy.value_type == "float":
            probes = DISCRETE_NUMERIC_BOUND_PROBES.get((spec.slug, fname))
            if not probes:
                return None, []
            dom = probes
        else:
            return None, []
        domains.append(dom)
        domain_product *= len(dom)

    field_order = {p.name: idx for idx, p in enumerate(spec.fields)}

    if domain_product <= 256:
        min_val: float | None = None
        max_val: float | None = None
        eval_rows: list[tuple[tuple[bool | str | float, ...], float, str | None]] = []
        for combo in itertools.product(*domains):
            candidate = dict(normalized_params)
            for fname, val_choice in zip(unmentioned_fields, combo, strict=True):
                candidate[fname] = val_choice
            val, _ = compute_calculator(spec.slug, candidate)
            fval = float(val)
            if min_val is None or fval < min_val:
                min_val = fval
            if max_val is None or fval > max_val:
                max_val = fval
            eval_rows.append((combo, fval, _resolve_sex_key(candidate)))
        if min_val is None or max_val is None:
            return None, []
        bounds = AnswerBounds(min=min_val, max=max_val)
        if not spec.decision_thresholds:
            return bounds, []

        sensitive: list[str] = []
        for idx, fname in enumerate(unmentioned_fields):
            groups: dict[tuple[bool | str | float, ...], list[tuple[float, str | None]]] = {}
            for combo, fval, sex_key in eval_rows:
                other_key = combo[:idx] + combo[idx + 1 :]
                groups.setdefault(other_key, []).append((fval, sex_key))

            is_sensitive = False
            for group_vals in groups.values():
                if fname != "sex":
                    sex_key = group_vals[0][1]
                    applicable = [
                        t
                        for t in spec.decision_thresholds
                        if t.sex is None or t.sex == sex_key
                    ]
                    for thresh in applicable:
                        states = {_meets_threshold(sc, thresh) for sc, _ in group_vals}
                        if len(states) > 1:
                            is_sensitive = True
                            break
                else:
                    # Sex varies inside this group: check sex-neutral thresholds and sex-tier count
                    for thresh in spec.decision_thresholds:
                        if thresh.sex is None:
                            states = {_meets_threshold(sc, thresh) for sc, _ in group_vals}
                            if len(states) > 1:
                                is_sensitive = True
                                break
                    if not is_sensitive:
                        tier_counts = {
                            sum(
                                1
                                for t in spec.decision_thresholds
                                if t.sex is not None and t.sex == sk and _meets_threshold(sc, t)
                            )
                            for sc, sk in group_vals
                        }
                        if len(tier_counts) > 1:
                            is_sensitive = True
                if is_sensitive:
                    break
            if is_sensitive:
                sensitive.append(fname)

        sensitive.sort(key=lambda f: field_order.get(f, 10_000))
        return bounds, sensitive

    if spec.slug not in _MONOTONE_ANALYTICAL_BOUND_CALCULATORS:
        return None, []

    neg_fields = _NEGATIVE_WEIGHT_BOOL_FIELDS.get(spec.slug, frozenset())
    min_params = dict(normalized_params)
    max_params = dict(normalized_params)
    field_min_choice: dict[str, bool | str | float] = {}
    field_max_choice: dict[str, bool | str | float] = {}
    for fname, dom in zip(unmentioned_fields, domains, strict=True):
        policy = spec.field_map[fname]
        if policy.value_type == "bool":
            if fname in neg_fields:
                lo_c: bool | str | float = True
                hi_c: bool | str | float = False
            else:
                lo_c = False
                hi_c = True
        else:
            lo_c = dom[0]
            hi_c = dom[-1]
        min_params[fname] = lo_c
        max_params[fname] = hi_c
        field_min_choice[fname] = lo_c
        field_max_choice[fname] = hi_c

    lo_raw, _ = compute_calculator(spec.slug, min_params)
    hi_raw, _ = compute_calculator(spec.slug, max_params)
    lo, hi = min(float(lo_raw), float(hi_raw)), max(float(lo_raw), float(hi_raw))
    bounds = AnswerBounds(min=lo, max=hi)

    if not spec.decision_thresholds:
        return bounds, []

    sex_key = _resolve_sex_key(normalized_params)
    applicable = [
        t for t in spec.decision_thresholds if t.sex is None or sex_key is None or t.sex == sex_key
    ]
    straddled = [
        t for t in applicable if _meets_threshold(lo, t) != _meets_threshold(hi, t)
    ]
    if not straddled:
        return bounds, []

    sensitive_large: list[str] = []
    for fname in unmentioned_fields:
        lo_c = field_min_choice[fname]
        hi_c = field_max_choice[fname]
        # Measure contribution at both min and max corners (handles saturated risk factors)
        p_min_hi = dict(min_params)
        p_min_hi[fname] = hi_c
        s_min_hi = float(compute_calculator(spec.slug, p_min_hi)[0])
        p_max_lo = dict(max_params)
        p_max_lo[fname] = lo_c
        s_max_lo = float(compute_calculator(spec.slug, p_max_lo)[0])
        delta_at_min = abs(s_min_hi - lo)
        delta_at_max = abs(hi - s_max_lo)
        if max(delta_at_min, delta_at_max) > 0.0:
            sensitive_large.append(fname)

    sensitive_large.sort(key=lambda f: field_order.get(f, 10_000))
    return bounds, sensitive_large


def _compute_partial_bounds(
    spec: CalculatorSpec,
    normalized_params: dict[str, float | int | bool | str],
    unmentioned_fields: list[str],
) -> AnswerBounds | None:
    """Compute exact PARTIAL [min, max] bounds over unmentioned bool/enum criteria."""
    bounds, _ = _compute_partial_bounds_and_sensitivity(
        spec, normalized_params, unmentioned_fields
    )
    return bounds


def _compute_conflict_risk_class_invariant(
    spec: CalculatorSpec,
    conflict: MultiValueConflict,
    normalized_params: dict[str, float | int | bool | str],
    unmentioned_fields: list[str],
) -> bool:
    """Return True iff every candidate in ``conflict`` gives the same risk-threshold vector."""
    if not spec.decision_thresholds or not conflict.candidates:
        return False
    other_unmentioned = [f for f in unmentioned_fields if f != conflict.field_name]
    vectors: set[tuple[bool, ...]] = set()
    for cand in conflict.candidates:
        cand_params = dict(normalized_params)
        cand_params[conflict.field_name] = cand.canonical_value
        if not other_unmentioned:
            try:
                score = float(compute_calculator(spec.slug, cand_params)[0])
            except (KeyError, ValueError, TypeError):
                return False
            sex_key = _resolve_sex_key(cand_params)
            applicable = [
                t for t in spec.decision_thresholds if t.sex is None or t.sex == sex_key
            ]
            vectors.add(tuple(_meets_threshold(score, t) for t in applicable))
        else:
            bounds, _ = _compute_partial_bounds_and_sensitivity(
                spec, cand_params, other_unmentioned
            )
            if bounds is None:
                return False
            sex_key = _resolve_sex_key(cand_params)
            applicable = [
                t for t in spec.decision_thresholds if t.sex is None or t.sex == sex_key
            ]
            vec_min = tuple(_meets_threshold(bounds.min, t) for t in applicable)
            vec_max = tuple(_meets_threshold(bounds.max, t) for t in applicable)
            if vec_min != vec_max:
                return False
            vectors.add(vec_min)
    return len(vectors) == 1


_GATE1_FLAG_CODES: frozenset[str] = frozenset(
    {
        "documented_assumption",
        "incomplete_score_unmentioned_criteria",
        "temporally_unresolved",
        "boolean_anchor_unverified",
        "unassessable_airway_or_not_assessed",
        "pending_or_unperformed",
        "unperformed_or_absent_not_normal",
        "qualitative_normal_abstains_numeric",
        "multi_value_conflict",
        "panel_alignment_ambiguous",
        "subjective_operator_only",
    }
)


def _sanitize_json_payload(obj: Any) -> Any:
    """Replace non-finite floats with their string representation for strict JSON traces."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_payload(v) for v in obj]
    return obj


def _normalize_operator_entry(
    spec: CalculatorSpec,
    field_name: str,
    raw_val: Any,
    *,
    assume_canonical_units: bool = False,
) -> tuple[dict[str, Any] | None, float | int | bool | str | None, GuardViolation | None]:
    """Validate an operator-supplied input for Gate 2 (numeric) or direct typed merge (S-08.1)."""
    policy = spec.field_map[field_name]
    if policy.field_kind == "numeric_measurement":
        if isinstance(raw_val, dict):
            val = raw_val.get("value")
            if "unit" not in raw_val or (
                raw_val.get("unit") is None and policy.analyte_id != "inr"
            ):
                if assume_canonical_units:
                    unit = policy.canonical_unit
                else:
                    raise ValueError(
                        f"Operator numeric input for '{field_name}' requires an explicit 'unit' "
                        "key (e.g. {'value': ..., 'unit': ...}) or assume_canonical_units=True."
                    )
            else:
                unit = raw_val.get("unit")
            raw_quote = raw_val.get("raw_quote")
            is_ft_in = (
                policy.analyte_id == "height"
                and normalize_unit_token(unit if isinstance(unit, str) else None) == "ft_in"
            )
            if not is_ft_in:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                ):
                    return (
                        None,
                        None,
                        GuardViolation(
                            gate="unit_guard",
                            field_name=field_name,
                            code="hard_impossible_bound",
                            message=(
                                f"Operator numeric input for '{field_name}' must be a finite "
                                f"number (got {val!r})."
                            ),
                            extracted_value=None,
                            extracted_unit=unit if isinstance(unit, str) else None,
                        ),
                    )
        elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            if not assume_canonical_units:
                raise ValueError(
                    f"Bare numeric operator input for '{field_name}' is disallowed without unit; "
                    "pass {'value': ..., 'unit': ...} or set assume_canonical_units=True."
                )
            val = float(raw_val)
            if not math.isfinite(val):
                return (
                    None,
                    None,
                    GuardViolation(
                        gate="unit_guard",
                        field_name=field_name,
                        code="hard_impossible_bound",
                        message=(
                            f"Operator numeric input for '{field_name}' must be a finite "
                            f"number (got {raw_val!r})."
                        ),
                        extracted_value=None,
                        extracted_unit=policy.canonical_unit,
                    ),
                )
            unit = policy.canonical_unit
            raw_quote = None
        else:
            return (
                None,
                None,
                GuardViolation(
                    gate="unit_guard",
                    field_name=field_name,
                    code="value_not_in_quote",
                    message=(
                        f"Operator input for numeric field '{field_name}' must be "
                        "{'value': ..., 'unit': ...}."
                    ),
                ),
            )
        return (
            {
                "status": "present",
                "raw_quote": raw_quote,
                "value": val,
                "unit": unit,
            },
            None,
            None,
        )

    unwrapped = raw_val.get("value") if isinstance(raw_val, dict) else raw_val
    if policy.value_type == "bool":
        if not isinstance(unwrapped, bool):
            return (
                None,
                None,
                GuardViolation(
                    gate="grounding_guard",
                    field_name=field_name,
                    code="value_not_in_quote",
                    message=f"Operator input for '{field_name}' must be bool.",
                ),
            )
        return None, unwrapped, None

    if policy.value_type == "enum":
        if (
            not isinstance(unwrapped, str)
            or policy.enum_values is None
            or unwrapped not in policy.enum_values
        ):
            return (
                None,
                None,
                GuardViolation(
                    gate="grounding_guard",
                    field_name=field_name,
                    code="value_not_in_quote",
                    message=(
                        f"Operator input for '{field_name}' must be one of {policy.enum_values!r}."
                    ),
                ),
            )
        return None, unwrapped, None

    return None, None, None


class ParacelsusEngine:
    """Deterministic clinical verification orchestrator over any ModelAdapter."""

    def __init__(
        self,
        adapter: ModelAdapter,
        *,
        model_id: str,
        max_repair_turns: int = 2,
        include_max_length: bool = True,
        gguf_sha256: str | None = None,
        abstain_on_incomplete: bool = False,
    ) -> None:
        if max_repair_turns < 0 or max_repair_turns > 5:
            raise ValueError("max_repair_turns must be between 0 and 5.")
        self.adapter = adapter
        self.model_id = model_id
        self.max_repair_turns = max_repair_turns
        self.include_max_length = include_max_length
        self.gguf_sha256 = gguf_sha256
        self.abstain_on_incomplete = abstain_on_incomplete

    def run_case(
        self,
        *,
        case_id: str,
        calculator_id: str | int,
        patient_note: str,
        question: str | None = None,
        temporal_mode: TemporalMode = "admission_baseline",
        missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
        mode: SchemaMode = "run",
        max_tokens: int = 2048,
        abstain_on_incomplete: bool | None = None,
        strict_confounders: bool = False,
        operator_only_subjective: bool = False,
        on_turn_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> EngineOutput:
        """Execute Turn 0 -> Verify -> Targeted Repair (K=2) -> ANSWERED / ABSTAIN."""
        spec = get_calculator_spec(calculator_id)
        schema = build_extraction_schema(
            spec.slug,
            mode=mode,
            include_max_length=self.include_max_length,
        )
        schema_json = serialize_schema(schema)
        system_prompt = build_system_prompt(spec.slug, temporal_mode=temporal_mode, mode=mode)
        prefix_sha = compute_prefix_sha256(system_prompt, schema_json)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_prompt(patient_note, question=question)},
        ]

        turns: list[TurnTrace] = []
        last_guard: GuardResult | None = None
        last_multi_value_conflicts: list[MultiValueConflict] = []
        last_server_version: str | None = None
        effective_model_sha256: str | None = self.gguf_sha256
        terminal_error_code: str | None = None
        turn0_z_answer: float | None = None
        prev_parameters: dict[str, Any] | None = None
        frozen_raw_fields: dict[str, Any] = {}
        prev_violation_fields: set[str] = set()
        prev_violation_pairs: set[tuple[str, str]] | None = None

        set_context_fn = getattr(self.adapter, "set_context", None)
        max_turns = self.max_repair_turns + 1
        last_violations_count = 0

        def _emit_turn_progress(
            *,
            turn_index: int,
            phase: str,
            violations_count: int,
        ) -> None:
            if on_turn_progress is None:
                return
            try:
                on_turn_progress(
                    {
                        "calculator_id": spec.slug,
                        "turn_index": turn_index,
                        "max_turns": max_turns,
                        "phase": phase,
                        "violations_count": violations_count,
                    }
                )
            except Exception:
                # Observer errors must never abort verification or mutate EngineOutput.
                pass

        for turn_index in range(max_turns):
            if callable(set_context_fn):
                set_context_fn(case_id, turn_index)

            _emit_turn_progress(
                turn_index=turn_index,
                phase="extracting" if turn_index == 0 else "repairing",
                violations_count=last_violations_count,
            )

            response = self.adapter.complete(
                messages,
                json_schema=schema,
                schema_name=spec.slug,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            if response.llama_server_version is not None:
                last_server_version = response.llama_server_version
            if effective_model_sha256 is None and response.model_sha256 is not None:
                effective_model_sha256 = response.model_sha256

            is_terminal_adapter_error = response.terminal_error_code is not None
            if is_terminal_adapter_error:
                terminal_error_code = response.terminal_error_code

            valid_json, parsed = _parse_model_json(response.raw_text)
            if turn_index == 0:
                turn0_z_answer = _extract_z_answer(parsed, mode)

            overwrites_blocked = 0
            effective_parameters: dict[str, Any] | None = None

            if is_terminal_adapter_error and response.terminal_error_code is not None:
                guard_result = _adapter_terminal_guard_result(response.terminal_error_code)
            elif not valid_json or parsed is None:
                guard_result = _invalid_json_guard_result(
                    "Model output is not a valid JSON object."
                )
            elif not isinstance(parsed.get("parameters"), dict):
                guard_result = _invalid_json_guard_result(
                    "Model JSON output is missing required object key 'parameters'."
                )
            else:
                raw_params = parsed["parameters"]
                if turn_index > 0 and frozen_raw_fields:
                    merged_params: dict[str, Any] = {}
                    for policy in spec.fields:
                        fname = policy.name
                        if fname in frozen_raw_fields:
                            frozen_val = frozen_raw_fields[fname]
                            if fname in raw_params and raw_params[fname] != frozen_val:
                                overwrites_blocked += 1
                            merged_params[fname] = frozen_val
                        elif fname in prev_violation_fields or fname in raw_params:
                            if fname in raw_params:
                                merged_params[fname] = raw_params[fname]
                    effective_parameters = merged_params
                else:
                    effective_parameters = dict(raw_params)

                guard_result = run_all_guards(
                    spec,
                    patient_note,
                    effective_parameters,
                    temporal_mode=temporal_mode,
                    missing_criterion_policy=missing_criterion_policy,
                )

            # PR #54: Narrow panel_alignment_ambiguous check (k != m explicit slash panels)
            turn_panel_flags = detect_panel_alignment_ambiguous(
                spec,
                patient_note,
                guard_result.normalized_params,
                guard_result.verified_spans,
            )
            panel_terminal_abstain = False
            if turn_panel_flags:
                p_norm = dict(guard_result.normalized_params)
                p_unm = list(guard_result.unmentioned_fields)
                p_flags = list(guard_result.clinical_flags)
                p_viols = list(guard_result.violations)
                existing_pf = {(fl.field_name, fl.flag_code) for fl in p_flags}
                for pf in turn_panel_flags:
                    if (pf.field_name, pf.flag_code) not in existing_pf:
                        p_flags.append(pf)
                        existing_pf.add((pf.field_name, pf.flag_code))
                    p_norm.pop(pf.field_name, None)
                    if (spec.slug, pf.field_name) in DISCRETE_NUMERIC_BOUND_PROBES:
                        if pf.field_name not in p_unm:
                            p_unm.append(pf.field_name)
                        p_viols = [
                            v
                            for v in p_viols
                            if v.field_name != pf.field_name
                        ]
                    else:
                        panel_terminal_abstain = True
                p_st, p_passed = compute_guard_status(p_viols, bool(p_flags))
                if panel_terminal_abstain:
                    p_passed = False
                    p_st = "ABSTAIN_MISSING"
                guard_result = guard_result.model_copy(
                    update={
                        "status": p_st,
                        "passed": p_passed,
                        "normalized_params": p_norm,
                        "unmentioned_fields": p_unm,
                        "violations": p_viols,
                        "clinical_flags": p_flags,
                    }
                )

            # PR #54: Intra-note multi_value_conflict check (canonical post-Gate-2)
            turn_mv_conflicts: list[MultiValueConflict] = []
            mv_terminal_abstain = False
            if guard_result.passed:
                raw_conflicts = detect_multi_value_conflicts(
                    spec,
                    patient_note,
                    guard_result.normalized_params,
                    guard_result.verified_spans,
                    temporal_mode=temporal_mode,
                    raw_parameters=effective_parameters,
                )
                if raw_conflicts:
                    c_norm = dict(guard_result.normalized_params)
                    c_unm = list(guard_result.unmentioned_fields)
                    c_flags = list(guard_result.clinical_flags)
                    existing_cf = {(fl.field_name, fl.flag_code) for fl in c_flags}
                    for conf in raw_conflicts:
                        c_norm.pop(conf.field_name, None)
                        if conf.field_name not in c_unm:
                            c_unm.append(conf.field_name)
                    for conf in raw_conflicts:
                        rci = _compute_conflict_risk_class_invariant(
                            spec, conf, c_norm, c_unm
                        )
                        enriched_conf = conf.model_copy(
                            update={"risk_class_invariant": rci}
                        )
                        turn_mv_conflicts.append(enriched_conf)
                        if (conf.field_name, "multi_value_conflict") not in existing_cf:
                            c_flags.append(
                                ClinicalFlag(
                                    field_name=conf.field_name,
                                    analyte_id=conf.analyte_id,
                                    flag_code="multi_value_conflict",
                                    severity="warning",
                                    message=(
                                        f"Conflicting intra-note values detected for "
                                        f"'{conf.field_name}' ({len(conf.candidates)} candidates); "
                                        "requires structured operator resolution."
                                    ),
                                )
                            )
                            existing_cf.add((conf.field_name, "multi_value_conflict"))
                    can_partial = False
                    if spec.category == "score":
                        probe_b, _ = _compute_partial_bounds_and_sensitivity(
                            spec, c_norm, c_unm
                        )
                        can_partial = probe_b is not None
                    if not can_partial:
                        mv_terminal_abstain = True
                    c_st, c_passed = compute_guard_status(
                        guard_result.violations, bool(c_flags)
                    )
                    if mv_terminal_abstain:
                        c_passed = False
                        c_st = "ABSTAIN_MISSING"
                    guard_result = guard_result.model_copy(
                        update={
                            "status": c_st,
                            "passed": c_passed,
                            "normalized_params": c_norm,
                            "unmentioned_fields": c_unm,
                            "clinical_flags": c_flags,
                        }
                    )

            # PR #54: Opt-in operator_only_subjective policy
            if operator_only_subjective and guard_result.passed:
                s_norm = dict(guard_result.normalized_params)
                s_unm = list(guard_result.unmentioned_fields)
                s_flags = list(guard_result.clinical_flags)
                existing_sf = {(fl.field_name, fl.flag_code) for fl in s_flags}
                subj_changed = False
                for policy in spec.fields:
                    if (spec.slug, policy.name) in SUBJECTIVE_OPERATOR_ONLY_FIELDS:
                        if policy.name in s_norm:
                            s_norm.pop(policy.name, None)
                            subj_changed = True
                        if policy.name not in s_unm:
                            s_unm.append(policy.name)
                            subj_changed = True
                        if (policy.name, "subjective_operator_only") not in existing_sf:
                            s_flags.append(
                                ClinicalFlag(
                                    field_name=policy.name,
                                    analyte_id=policy.analyte_id or policy.name,
                                    flag_code="subjective_operator_only",
                                    severity="warning",
                                    message=(
                                        f"Subjective field '{policy.name}' withheld for "
                                        "clinician confirmation (operator_only_subjective=True)."
                                    ),
                                )
                            )
                            existing_sf.add((policy.name, "subjective_operator_only"))
                            subj_changed = True
                if subj_changed:
                    s_st, s_passed = compute_guard_status(
                        guard_result.violations, bool(s_flags)
                    )
                    guard_result = guard_result.model_copy(
                        update={
                            "status": s_st,
                            "passed": s_passed,
                            "normalized_params": s_norm,
                            "unmentioned_fields": s_unm,
                            "clinical_flags": s_flags,
                        }
                    )

            last_guard = guard_result
            last_multi_value_conflicts = turn_mv_conflicts

            # Freeze every field that passed Gates 1-3 with zero violations on this turn.
            # S-06: also exclude cross-field related_fields (e.g. 'dbp' for 'sbp <= dbp')
            # and unfreeze any previously frozen field implicated by a cross-field violation.
            current_violation_fields: set[str] = set()
            for v in guard_result.violations:
                if v.field_name in spec.field_map:
                    current_violation_fields.add(v.field_name)
                for rf in v.related_fields:
                    if rf in spec.field_map:
                        current_violation_fields.add(rf)
            for fname in current_violation_fields:
                frozen_raw_fields.pop(fname, None)
            if effective_parameters is not None:
                for policy in spec.fields:
                    fname = policy.name
                    if (
                        fname in effective_parameters
                        and fname not in current_violation_fields
                        and fname not in frozen_raw_fields
                    ):
                        frozen_raw_fields[fname] = effective_parameters[fname]
            prev_violation_fields = current_violation_fields

            # Early exit on confirmed missing required criterion at Turn >= 1
            is_confirmed_missing = (
                turn_index >= 1
                and guard_result.status == "ABSTAIN_MISSING"
                and bool(guard_result.violations)
                and all(v.code in _TERMINAL_MISSING_CODES for v in guard_result.violations)
            )
            current_parameters = effective_parameters
            is_stalled_repeat = (
                turn_index >= 1
                and not guard_result.passed
                and current_parameters is not None
                and prev_parameters is not None
                and current_parameters == prev_parameters
            )
            current_violation_pairs: set[tuple[str, str]] = {
                (v.field_name, str(v.code)) for v in guard_result.violations
            }
            is_repeated_violation = (
                turn_index >= 1
                and not guard_result.passed
                and prev_violation_pairs is not None
                and bool(current_violation_pairs & prev_violation_pairs)
            )

            # Immediate Turn-0 ABSTAIN when all violations are Gate-1-verified applicability
            # violations (e.g. Friedewald LDL with verified TG >= 400 mg/dL) or honest
            # qualitative-normal numeric abstentions with value=None: no repair needed.
            verified_span_fields = {s.field_name for s in guard_result.verified_spans}
            is_terminal_applicability = (
                not guard_result.passed
                and bool(guard_result.violations)
                and all(
                    (
                        v.code == "applicability_violation"
                        and v.field_name in verified_span_fields
                    )
                    or (
                        v.code == "qualitative_normal_numeric_not_allowed"
                        and v.extracted_value is None
                    )
                    for v in guard_result.violations
                )
            )

            feedback: str | None = None
            if (
                not guard_result.passed
                and not is_terminal_adapter_error
                and not is_confirmed_missing
                and not is_terminal_applicability
                and not panel_terminal_abstain
                and not mv_terminal_abstain
                and not is_stalled_repeat
                and not is_repeated_violation
                and turn_index < self.max_repair_turns
            ):
                feedback = build_repair_feedback(
                    guard_result.violations,
                    frozen_fields=sorted(frozen_raw_fields.keys()),
                )

            last_violations_count = len(guard_result.violations)
            if feedback is not None:
                _emit_turn_progress(
                    turn_index=turn_index,
                    phase="repair_queued",
                    violations_count=last_violations_count,
                )

            turns.append(
                TurnTrace(
                    turn_index=turn_index,
                    prompt_sha256_prefix=prefix_sha,
                    raw_response_text=response.raw_text,
                    valid_json=valid_json,
                    parsed_payload=parsed,
                    guard_result=guard_result,
                    repair_feedback_sent=feedback,
                    frozen_field_overwrites_blocked=overwrites_blocked,
                    metrics=response.metrics,
                )
            )

            if guard_result.passed:
                effective_abstain = (
                    self.abstain_on_incomplete
                    if abstain_on_incomplete is None
                    else abstain_on_incomplete
                )
                unfillable_fields = _has_unfillable_partial_fields(
                    spec,
                    guard_result.normalized_params,
                    guard_result.unmentioned_fields,
                )
                outcome, completeness = _resolve_outcome_and_completeness(
                    guard_passed=True,
                    unmentioned_fields=guard_result.unmentioned_fields,
                    missing_criterion_policy=missing_criterion_policy,
                    abstain_on_incomplete=effective_abstain,
                    has_unfillable_fields=unfillable_fields,
                )
                all_flags: list[ClinicalFlag] = list(guard_result.clinical_flags)
                existing_flag_keys = {(fl.field_name, fl.flag_code) for fl in all_flags}
                confounder_flags = evaluate_confounders(
                    spec, patient_note, guard_result.normalized_params
                )
                for cfl in confounder_flags:
                    if (cfl.field_name, cfl.flag_code) not in existing_flag_keys:
                        all_flags.append(cfl)
                        existing_flag_keys.add((cfl.field_name, cfl.flag_code))

                if strict_confounders and confounder_flags:
                    if spec.category == "score":
                        probe_cb, _ = _compute_partial_bounds_and_sensitivity(
                            spec,
                            guard_result.normalized_params,
                            guard_result.unmentioned_fields,
                        )
                        outcome = "PARTIAL" if probe_cb is not None else "ABSTAIN"
                    else:
                        outcome = "ABSTAIN"
                    completeness = "incomplete"

                calculated_answer: float | int | None = None
                provisional_answer: float | int | None = None
                answer_bounds: AnswerBounds | None = None
                decision_sensitive: list[str] = []
                if outcome == "ANSWERED":
                    calculated_answer, calc_flags = compute_calculator(
                        spec.slug, guard_result.normalized_params
                    )
                    all_flags.extend(calc_flags)
                elif outcome == "PARTIAL":
                    if not _has_unfillable_partial_fields(
                        spec,
                        guard_result.normalized_params,
                        guard_result.unmentioned_fields,
                    ):
                        provisional_answer, calc_flags = compute_calculator(
                            spec.slug, guard_result.normalized_params
                        )
                        all_flags.extend(calc_flags)
                    answer_bounds, decision_sensitive = _compute_partial_bounds_and_sensitivity(
                        spec,
                        guard_result.normalized_params,
                        guard_result.unmentioned_fields,
                    )
                partial_reasons, abstain_reasons = _resolve_outcome_reasons(
                    spec,
                    outcome,
                    guard_result.unmentioned_fields,
                    guard_result.violations,
                    all_flags,
                )
                param_prov = _build_initial_provenance(
                    guard_result.normalized_params, guard_result.unmentioned_fields
                )
                return EngineOutput(
                    regulatory_disclaimer=REGULATORY_DISCLAIMER,
                    provenance=ProvenanceMeta(
                        model_id=self.model_id,
                        prompt_version=PROMPT_VERSION,
                        calculator_version=spec.version,
                        guard_version=GUARD_VERSION,
                        input_hash=compute_input_hash(spec.slug, patient_note),
                        llama_server_version=last_server_version,
                        gguf_sha256=effective_model_sha256,
                        derivation_rules_sha256=DERIVATION_RULES_SHA256,
                        research_only=True,
                    ),
                    case_id=case_id,
                    calculator_id=spec.slug,
                    temporal_mode=temporal_mode,
                    temporal_resolution=guard_result.temporal_resolution,
                    missing_criterion_policy=missing_criterion_policy,
                    result_completeness=completeness,
                    outcome=outcome,
                    partial_reasons=partial_reasons,
                    abstain_reasons=abstain_reasons,
                    decision_sensitive_fields=decision_sensitive,
                    calculated_answer=calculated_answer,
                    provisional_answer=provisional_answer,
                    answer_bounds=answer_bounds,
                    z_model_calculated_answer=turn0_z_answer,
                    unmentioned_fields=list(guard_result.unmentioned_fields),
                    parameter_provenance=param_prov,
                    multi_value_conflicts=list(turn_mv_conflicts),
                    clinical_flags=all_flags,
                    turns=turns,
                )

            if (
                is_terminal_adapter_error
                or is_confirmed_missing
                or panel_terminal_abstain
                or mv_terminal_abstain
                or is_stalled_repeat
                or is_repeated_violation
                or feedback is None
            ):
                break

            prev_parameters = current_parameters
            prev_violation_pairs = current_violation_pairs
            messages.append({"role": "assistant", "content": response.raw_text})
            messages.append({"role": "user", "content": feedback})

        final_unmentioned = list(last_guard.unmentioned_fields) if last_guard else []
        final_flags = list(last_guard.clinical_flags) if last_guard else []
        final_violations = list(last_guard.violations) if last_guard else []
        final_partial_reasons, final_abstain_reasons = _resolve_outcome_reasons(
            spec,
            "ABSTAIN",
            final_unmentioned,
            final_violations,
            final_flags,
        )
        return EngineOutput(
            regulatory_disclaimer=REGULATORY_DISCLAIMER,
            provenance=ProvenanceMeta(
                model_id=self.model_id,
                prompt_version=PROMPT_VERSION,
                calculator_version=spec.version,
                guard_version=GUARD_VERSION,
                input_hash=compute_input_hash(spec.slug, patient_note),
                llama_server_version=last_server_version,
                gguf_sha256=self.gguf_sha256,
                derivation_rules_sha256=DERIVATION_RULES_SHA256,
                research_only=True,
            ),
            case_id=case_id,
            calculator_id=spec.slug,
            temporal_mode=temporal_mode,
            temporal_resolution=last_guard.temporal_resolution if last_guard else "resolved",
            missing_criterion_policy=missing_criterion_policy,
            result_completeness="incomplete",
            outcome="ABSTAIN",
            partial_reasons=final_partial_reasons,
            abstain_reasons=final_abstain_reasons,
            decision_sensitive_fields=[],
            calculated_answer=None,
            z_model_calculated_answer=turn0_z_answer,
            unmentioned_fields=final_unmentioned,
            parameter_provenance=_build_initial_provenance(
                last_guard.normalized_params if last_guard else {},
                final_unmentioned,
            ),
            multi_value_conflicts=list(last_multi_value_conflicts),
            clinical_flags=final_flags,
            terminal_error_code=terminal_error_code,
            turns=turns,
        )

    def resume_with_operator_inputs(
        self,
        previous_output: EngineOutput,
        operator_inputs: dict[str, Any],
        *,
        allow_overwrite_grounded: bool = False,
        abstain_on_incomplete: bool | None = None,
        assume_canonical_units: bool = False,
        patient_note: str | None = None,
        conflict_resolutions: Sequence[ConflictResolution] | None = None,
        strict_confounders: bool = False,
    ) -> EngineOutput:
        """Deterministically complete a PARTIAL or ABSTAIN output using clinician-supplied values.

        Never re-invokes the LLM. Runs operator values through Gate 2 (units) and Gate 3
        (physiology), stamps 'operator_supplied' provenance, and recomputes the calculator.
        """
        if not previous_output.turns:
            raise ValueError("previous_output must contain at least one TurnTrace.")
        spec = get_calculator_spec(previous_output.calculator_id)
        last_turn = previous_output.turns[-1]
        base_guard = last_turn.guard_result

        effective_op_inputs: dict[str, Any] = dict(operator_inputs)
        updated_mv_conflicts: list[MultiValueConflict] = [
            c.model_copy(deep=True) for c in previous_output.multi_value_conflicts
        ]
        resolved_conflict_fields: set[str] = set()

        for raw_res in conflict_resolutions or ():
            res = (
                raw_res
                if isinstance(raw_res, ConflictResolution)
                else ConflictResolution.model_validate(raw_res)
            )
            if res.field_name not in spec.field_map:
                raise ValueError(
                    f"Unknown field {res.field_name!r} in conflict_resolutions "
                    f"for calculator '{spec.slug}'."
                )
            matched = False
            for mv_conf in updated_mv_conflicts:
                if mv_conf.field_name != res.field_name:
                    continue
                for cand in mv_conf.candidates:
                    if cand.candidate_id == res.candidate_id:
                        mv_conf.resolved_candidate_id = res.candidate_id
                        mv_conf.resolution_reason = res.reason
                        effective_op_inputs[res.field_name] = {
                            "value": cand.canonical_value,
                            "unit": cand.canonical_unit,
                        }
                        resolved_conflict_fields.add(res.field_name)
                        matched = True
                        break
                if matched:
                    break

            if not matched:
                for d_conf in previous_output.derivation_conflicts:
                    if d_conf.field_name != res.field_name:
                        continue
                    policy = spec.field_map[res.field_name]
                    if res.candidate_id in {"observed", f"{d_conf.field_name}:observed"}:
                        if policy.field_kind == "numeric_measurement":
                            effective_op_inputs[res.field_name] = {
                                "value": d_conf.observed_value,
                                "unit": d_conf.observed_unit or policy.canonical_unit,
                            }
                        else:
                            effective_op_inputs[res.field_name] = d_conf.observed_value
                        resolved_conflict_fields.add(res.field_name)
                        matched = True
                        break
                    if res.candidate_id in {"derived", f"{d_conf.field_name}:derived"}:
                        if policy.field_kind == "numeric_measurement":
                            effective_op_inputs[res.field_name] = {
                                "value": d_conf.derived_value,
                                "unit": d_conf.derived_unit or policy.canonical_unit,
                            }
                        else:
                            effective_op_inputs[res.field_name] = d_conf.derived_value
                        resolved_conflict_fields.add(res.field_name)
                        matched = True
                        break

            if not matched:
                raise ValueError(
                    f"Unknown candidate_id {res.candidate_id!r} for conflict on field "
                    f"{res.field_name!r} in calculator '{spec.slug}'."
                )

        base_params = dict(base_guard.normalized_params)
        base_unmentioned = list(base_guard.unmentioned_fields)
        unmentioned_set = set(base_unmentioned)
        violated_fields: set[str] = set()
        for v in base_guard.violations:
            violated_fields.add(v.field_name)
            violated_fields.update(v.related_fields)
        missing_or_unmentioned = (
            unmentioned_set
            | {f.name for f in spec.fields if f.name not in base_params}
            | violated_fields
            | resolved_conflict_fields
        )

        for field_name in effective_op_inputs:
            if field_name not in spec.field_map:
                raise ValueError(f"Unknown field {field_name!r} for calculator '{spec.slug}'.")
            if field_name not in missing_or_unmentioned and not allow_overwrite_grounded:
                raise ValueError(
                    f"Field {field_name!r} is already grounded; "
                    "pass allow_overwrite_grounded=True to override."
                )

        superseded_fields = set(effective_op_inputs.keys())
        violations: list[GuardViolation] = [
            v
            for v in base_guard.violations
            if v.gate != "physiology_guard"
            and v.field_name not in superseded_fields
            and not (set(v.related_fields) & superseded_fields)
        ]

        op_numeric_raw: dict[str, Any] = {}
        for field_name, raw_val in effective_op_inputs.items():
            num_payload, direct_val, err = _normalize_operator_entry(
                spec,
                field_name,
                raw_val,
                assume_canonical_units=assume_canonical_units,
            )
            if err is not None:
                violations.append(err)
                base_params.pop(field_name, None)
            elif num_payload is not None:
                op_numeric_raw[field_name] = num_payload
            elif direct_val is not None:
                base_params[field_name] = direct_val

        remaining_unmentioned = [f for f in base_unmentioned if f not in superseded_fields]
        kept_flags = [
            fl
            for fl in base_guard.clinical_flags
            if fl.flag_code in _GATE1_FLAG_CODES and fl.field_name not in superseded_fields
        ]

        st_pre, passed_pre = compute_guard_status(violations, bool(kept_flags))
        pre_guard = GuardResult(
            status=st_pre,
            passed=passed_pre,
            normalized_params=base_params,
            verified_spans=list(base_guard.verified_spans),
            unmentioned_fields=remaining_unmentioned,
            violations=violations,
            clinical_flags=kept_flags,
            age_profile=base_guard.age_profile,
        )

        g2 = run_unit_guard(spec, op_numeric_raw, pre_guard)
        g3 = run_physiology_guard(
            spec,
            g2,
            missing_criterion_policy=previous_output.missing_criterion_policy,
            patient_note=patient_note,
            fallback_age_profile=base_guard.age_profile,
        )

        final_violations = list(g3.violations)
        for policy in spec.fields:
            if (
                not policy.allow_not_mentioned
                and policy.name not in g3.normalized_params
                and policy.name not in g3.unmentioned_fields
            ):
                if not any(
                    v.field_name == policy.name
                    and v.code in {"missing_required", "qualitative_normal_numeric_not_allowed"}
                    for v in final_violations
                ):
                    final_violations.append(
                        GuardViolation(
                            gate="grounding_guard",
                            field_name=policy.name,
                            code="missing_required",
                            message=f"Required field '{policy.name}' is still missing.",
                        )
                    )
        if spec.slug in {"qtc_bazett", "qtc_fridericia"}:
            if (
                "heart_rate" not in g3.normalized_params
                and "rr_interval" not in g3.normalized_params
                and not any(
                    v.field_name in {"heart_rate", "rr_interval"} for v in final_violations
                )
            ):
                final_violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name="heart_rate",
                        code="missing_required",
                        message=(
                            f"Calculator '{spec.slug}' requires either 'heart_rate' or "
                            "'rr_interval' (both are missing)."
                        ),
                        related_fields=["rr_interval"],
                    )
                )
        if spec.slug == "anc":
            if (
                "neutrophils_percent" not in g3.normalized_params
                and "segmented_neutrophils_percent" not in g3.normalized_params
                and not any(
                    v.field_name
                    in {"neutrophils_percent", "segmented_neutrophils_percent"}
                    for v in final_violations
                )
            ):
                final_violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name="neutrophils_percent",
                        code="missing_required",
                        message=(
                            "Calculator 'anc' requires either 'neutrophils_percent' or "
                            "'segmented_neutrophils_percent' (both are missing)."
                        ),
                        related_fields=["segmented_neutrophils_percent"],
                    )
                )
        unresolved_mv = [c for c in updated_mv_conflicts if c.resolved_candidate_id is None]
        final_status, final_passed = compute_guard_status(final_violations, bool(g3.clinical_flags))
        if unresolved_mv and spec.category == "formula":
            final_passed = False
            final_status = "ABSTAIN_MISSING"
        final_guard = GuardResult(
            status=final_status,
            passed=final_passed,
            normalized_params=dict(g3.normalized_params),
            verified_spans=list(g3.verified_spans),
            unmentioned_fields=list(g3.unmentioned_fields),
            violations=final_violations,
            clinical_flags=list(g3.clinical_flags),
            age_profile=g3.age_profile,
        )

        resume_payload: dict[str, Any] = {
            "operator_inputs": _sanitize_json_payload(dict(effective_op_inputs))
        }
        if conflict_resolutions:
            resume_payload["conflict_resolutions"] = [
                (
                    r.model_dump(mode="json")
                    if isinstance(r, ConflictResolution)
                    else ConflictResolution.model_validate(r).model_dump(mode="json")
                )
                for r in conflict_resolutions
            ]
        resume_trace = TurnTrace(
            turn_index=len(previous_output.turns),
            prompt_sha256_prefix=last_turn.prompt_sha256_prefix,
            raw_response_text="[operator_resume]",
            valid_json=True,
            parsed_payload=resume_payload,
            guard_result=final_guard,
            repair_feedback_sent=None,
            metrics=_zero_turn_metrics(),
        )
        all_turns = [*previous_output.turns, resume_trace]

        param_prov: dict[str, ParameterSource] = dict(previous_output.parameter_provenance)
        if not param_prov:
            param_prov = _build_initial_provenance(base_guard.normalized_params, base_unmentioned)
        for field_name in effective_op_inputs:
            if field_name in final_guard.normalized_params:
                param_prov[field_name] = "operator_supplied"

        effective_abstain = (
            self.abstain_on_incomplete
            if abstain_on_incomplete is None
            else abstain_on_incomplete
        )
        unfillable_fields = _has_unfillable_partial_fields(
            spec,
            final_guard.normalized_params,
            final_guard.unmentioned_fields,
        )
        outcome, completeness = _resolve_outcome_and_completeness(
            guard_passed=final_guard.passed,
            unmentioned_fields=final_guard.unmentioned_fields,
            missing_criterion_policy=previous_output.missing_criterion_policy,
            abstain_on_incomplete=effective_abstain,
            has_unfillable_fields=unfillable_fields,
        )

        all_flags = list(final_guard.clinical_flags)
        if patient_note is not None and final_guard.passed:
            existing_fkeys = {(fl.field_name, fl.flag_code) for fl in all_flags}
            conf_flags = evaluate_confounders(spec, patient_note, final_guard.normalized_params)
            for cfl in conf_flags:
                if (cfl.field_name, cfl.flag_code) not in existing_fkeys:
                    all_flags.append(cfl)
                    existing_fkeys.add((cfl.field_name, cfl.flag_code))
            if strict_confounders and conf_flags:
                if spec.category == "score":
                    probe_cb, _ = _compute_partial_bounds_and_sensitivity(
                        spec,
                        final_guard.normalized_params,
                        final_guard.unmentioned_fields,
                    )
                    outcome = "PARTIAL" if probe_cb is not None else "ABSTAIN"
                else:
                    outcome = "ABSTAIN"
                completeness = "incomplete"

        calculated_answer: float | int | None = None
        provisional_answer: float | int | None = None
        answer_bounds: AnswerBounds | None = None
        decision_sensitive: list[str] = []
        if outcome == "ANSWERED":
            calculated_answer, calc_flags = compute_calculator(
                spec.slug, final_guard.normalized_params
            )
            all_flags.extend(calc_flags)
        elif outcome == "PARTIAL":
            if not _has_unfillable_partial_fields(
                spec,
                final_guard.normalized_params,
                final_guard.unmentioned_fields,
            ):
                provisional_answer, calc_flags = compute_calculator(
                    spec.slug, final_guard.normalized_params
                )
                all_flags.extend(calc_flags)
            answer_bounds, decision_sensitive = _compute_partial_bounds_and_sensitivity(
                spec,
                final_guard.normalized_params,
                final_guard.unmentioned_fields,
            )

        resumed_partial_reasons, resumed_abstain_reasons = _resolve_outcome_reasons(
            spec,
            outcome,
            final_guard.unmentioned_fields,
            final_guard.violations,
            all_flags,
        )

        kept_derived_params = [
            dp.model_copy(deep=True)
            for dp in previous_output.derived_parameters
            if dp.field_name not in effective_op_inputs
        ]
        kept_deriv_conflicts = [
            dc.model_copy(deep=True)
            for dc in previous_output.derivation_conflicts
            if dc.field_name not in resolved_conflict_fields
            and dc.field_name not in effective_op_inputs
        ]

        return EngineOutput(
            regulatory_disclaimer=previous_output.regulatory_disclaimer,
            provenance=previous_output.provenance.model_copy(
                update={
                    "derivation_rules_sha256": (
                        previous_output.provenance.derivation_rules_sha256
                        or DERIVATION_RULES_SHA256
                    )
                }
            ),
            case_id=previous_output.case_id,
            calculator_id=previous_output.calculator_id,
            temporal_mode=previous_output.temporal_mode,
            missing_criterion_policy=previous_output.missing_criterion_policy,
            result_completeness=completeness,
            outcome=outcome,
            partial_reasons=resumed_partial_reasons,
            abstain_reasons=resumed_abstain_reasons,
            decision_sensitive_fields=decision_sensitive,
            calculated_answer=calculated_answer,
            provisional_answer=provisional_answer,
            answer_bounds=answer_bounds,
            z_model_calculated_answer=previous_output.z_model_calculated_answer,
            unmentioned_fields=list(final_guard.unmentioned_fields),
            parameter_provenance=param_prov,
            derived_parameters=kept_derived_params,
            derivation_conflicts=kept_deriv_conflicts,
            multi_value_conflicts=updated_mv_conflicts,
            clinical_flags=all_flags,
            turns=all_turns,
        )


_REDACT_ALLOWLIST_SCALAR_KEYS: frozenset[str] = frozenset(
    {
        "regulatory_disclaimer",
        "case_id",
        "calculator_id",
        "temporal_mode",
        "temporal_resolution",
        "missing_criterion_policy",
        "result_completeness",
        "outcome",
        "model_id",
        "input_hash",
        "status",
        "unit",
        "code",
        "gate",
        "field_name",
        "analyte_id",
        "flag_code",
        "canonical_unit",
        "severity",
        "rule_id",
        "observed_unit",
        "derived_unit",
        "candidate_id",
        "temporal_hint",
        "resolved_candidate_id",
        "resolution_reason",
    }
)

_REDACT_ALLOWLIST_STRING_MAP_KEYS: frozenset[str] = frozenset(
    {
        "parameter_provenance",
        "normalized_params",
    }
)

_REDACT_ALLOWLIST_STRING_LIST_KEYS: frozenset[str] = frozenset(
    {
        "unmentioned_fields",
        "related_fields",
        "partial_reasons",
        "abstain_reasons",
        "decision_sensitive_fields",
        "derived_from",
        "blocked_downstream_fields",
    }
)


def _is_allowlisted_scalar_key(key: str) -> bool:
    return (
        key in _REDACT_ALLOWLIST_SCALAR_KEYS
        or key.endswith("_version")
        or "sha256" in key
    )


def _redact_string(text: str) -> dict[str, Any]:
    return {
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "len": len(text),
    }


def _redact_trace_obj(obj: Any, *, _parent_key: str | None = None) -> Any:
    """Deny-by-default allowlist redaction for JSONL traces.

    Every string outside the explicit structural/metadata allowlist is replaced
    with ``{"sha256": ..., "len": ...}`` so verbatim quotes, extraction notes,
    rationales, repair feedback, and violation messages never leak PHI.
    """
    if isinstance(obj, dict):
        redacted: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str):
                if _parent_key in _REDACT_ALLOWLIST_STRING_MAP_KEYS or _is_allowlisted_scalar_key(
                    k
                ):
                    redacted[k] = v
                else:
                    redacted[k] = _redact_string(v)
            elif isinstance(v, list):
                if k in _REDACT_ALLOWLIST_STRING_LIST_KEYS:
                    redacted[k] = list(v)
                else:
                    redacted[k] = [_redact_trace_obj(item, _parent_key=k) for item in v]
            elif isinstance(v, dict):
                redacted[k] = _redact_trace_obj(v, _parent_key=k)
            else:
                redacted[k] = v
        return redacted
    if isinstance(obj, list):
        return [_redact_trace_obj(item, _parent_key=_parent_key) for item in obj]
    if isinstance(obj, str):
        if _parent_key in _REDACT_ALLOWLIST_STRING_LIST_KEYS:
            return obj
        return _redact_string(obj)
    return obj


def append_trace_jsonl(
    output: EngineOutput,
    path: Path,
    *,
    redact_quotes: bool = False,
) -> None:
    """Append a single EngineOutput JSON line with flush + fsync for crash safety."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if redact_quotes:
        payload = _redact_trace_obj(output.model_dump(mode="json"))
        line = json.dumps(payload, ensure_ascii=False) + "\n"
    else:
        line = output.model_dump_json() + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
