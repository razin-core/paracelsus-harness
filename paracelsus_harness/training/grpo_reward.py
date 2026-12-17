"""Deterministic Turn-0 GRPO reward scorer powered by live G0.3.1 guards."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import CalculatorSpec, get_calculator_spec
from paracelsus_harness.engine import _compute_partial_bounds, _parse_model_json
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.guards.pipeline import run_all_guards
from paracelsus_harness.models import AnswerBounds
from paracelsus_harness.training.gemma4_format import split_gemma4_thought_and_content

# Canonical MedCalc-Bench Relevant Entities display key -> canonical schema field name
# for all 12 original Tier-1 calculators (shared with tests/test_spec_parity.py).
MEDCALC_KEY_MAP: dict[str, dict[str, str]] = {
    "cockcroft_gault_crcl": {
        "sex": "sex",
        "age": "age",
        "weight": "weight",
        "height": "height",
        "creatinine": "creatinine",
    },
    "ckd_epi_2021_cr": {
        "sex": "sex",
        "age": "age",
        "creatinine": "creatinine",
    },
    "bmi": {
        "weight": "weight",
        "height": "height",
    },
    "bsa_mosteller": {
        "weight": "weight",
        "height": "height",
    },
    "corrected_calcium": {
        "Calcium": "calcium",
        "Albumin": "albumin",
    },
    "meld_na_2016": {
        "creatinine": "creatinine",
        "Bilirubin": "bilirubin",
        "international normalized ratio": "inr",
        "Sodium": "sodium",
        "Dialysis at least twice in the past week": "dialysis_twice_past_week",
        "Continuous veno-venous hemodialysis for ≥24 hours in the past week": "cvvhd_24h_past_week",
    },
    "anion_gap": {
        "Sodium": "sodium",
        "Chloride": "chloride",
        "Bicarbonate": "bicarbonate",
    },
    "cha2ds2_vasc": {
        "age": "age",
        "sex": "sex",
        "Congestive Heart Failure": "chf",
        "Hypertension history": "hypertension",
        "Stroke": "stroke_tia_te",
        "Thromboembolism history": "stroke_tia_te",
        "Transient Ischemic Attacks History": "stroke_tia_te",
        "Vascular disease history": "vascular_disease",
        "Diabetes history": "diabetes",
    },
    "wells_pe": {
        "Clinical signs and symptoms of Deep Vein Thrombosis": "clinical_dvt_signs",
        "Pulmonary Embolism is #1 diagnosis OR equally likely": "pe_most_likely",
        "Heart Rate or Pulse": "heart_rate",
        "Immobilization for at least 3 days": "immobilization_3d",
        "Surgery in the previous 4 weeks": "surgery_4w",
        "Previously Documented Pulmonary Embolism": "prior_pe",
        "Previously documented Deep Vein Thrombosis": "prior_dvt",
        "Hemoptysis": "hemoptysis",
        "Malignancy with treatment within 6 months or palliative": "malignancy",
    },
    "wells_dvt": {
        "Active cancer": "active_cancer",
        "Paralysis, paresis, or recent plaster immobilization of the lower extremity": (
            "paralysis_paresis_plaster"
        ),
        "Localized tenderness along the deep venous system": "localized_tenderness",
        "Entire Leg Swollen": "entire_leg_swollen",
        "Calf swelling >3 centimeters compared to the other leg": "calf_swelling_gt_3cm",
        "Pitting edema, confined to symptomatic leg": "pitting_edema_symptomatic_leg",
        "Collateral (nonvaricose) superficial veins present": "collateral_superficial_veins",
        "Previously documented Deep Vein Thrombosis": "prior_dvt",
        "Bedridden recently >3 days": "bedridden_gt_3d",
        "Major surgery within 12 weeks": "major_surgery_12w",
        "Alternative diagnosis to Deep Vein Thrombosis as likely or more likely": (
            "alternative_dx_as_likely"
        ),
    },
    "heart_score": {
        "Suspicion History": "suspicion_history",
        "Electrocardiogram Test": "ecg",
        "age": "age",
        "Initial troponin": "initial_troponin",
        "atherosclerotic disease": "atherosclerotic_disease",
        "Hypertension history": "hypertension",
        "hypercholesterolemia": "hypercholesterolemia",
        "Diabetes mellitus": "diabetes",
        "obesity": "obesity",
        "smoking": "smoking",
        "parent or sibling with Cardiovascular disease before age 65": (
            "family_history_premature_cvd"
        ),
    },
    "curb_65": {
        "Confusion": "confusion",
        "Blood Urea Nitrogen (BUN)": "bun",
        "respiratory rate": "respiratory_rate",
        "Systolic Blood Pressure": "sbp",
        "Diastolic Blood Pressure": "dbp",
        "age": "age",
    },
}

# Backwards-compatible internal alias
_MEDCALC_KEY_MAP = MEDCALC_KEY_MAP

# Known spurious keys present in MedCalc-Bench Relevant Entities that do not belong to the
# calculator specification (e.g. Row 280 parity for heart_score).
MEDCALC_IGNORED_KEYS: dict[str, frozenset[str]] = {
    "heart_score": frozenset({"Transient Ischemic Attacks History"}),
}

_UNANSWERABLE_EXPECTED_CODES = frozenset({"missing_required", "incomplete_criteria_strict"})
_HALLUCINATION_CODES = frozenset(
    {
        "quote_not_found",
        "value_not_in_quote",
        "unit_not_in_quote",
        "analyte_anchor_mismatch",
    }
)
_HALLUCINATION_PENALTY = 0.15
_LENGTH_BUDGET_TOKENS = 1024
_LENGTH_PENALTY_PER_TOKEN = 0.0005
_LENGTH_PENALTY_CAP = 0.25
_LAZY_ABSTAIN_PENALTY = 0.25
_BOOL_ANCHOR_WARNING_PENALTY = 0.0
_UNANSWERABLE_BOOL_PENALTY_CAP = 0.50

# Boolean criteria that decrease (rather than increase) a linearly additive score when True.
_NEGATIVE_WEIGHT_BOOL_FIELDS: dict[str, frozenset[str]] = {
    "wells_dvt": frozenset({"alternative_dx_as_likely"}),
}
# Linearly additive boolean-only score calculators supporting exact O(n) analytical bounds
# when len(unmentioned_fields) > 8 (bypassing the 2^8 brute-force cap in _compute_partial_bounds).
_ADDITIVE_BOOL_BOUND_CALCULATORS: frozenset[str] = frozenset(
    {"wells_dvt", "wells_pe", "cha2ds2_vasc"}
)


@dataclass(frozen=True, slots=True)
class RewardResult:
    """Structured deterministic reward breakdown for a single Turn-0 GRPO completion."""

    reward: float
    outcome: str
    clean_ratio: float
    violations: list[str]
    warnings: list[str]
    components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "outcome": self.outcome,
            "clean_ratio": self.clean_ratio,
            "violations": list(self.violations),
            "warnings": list(self.warnings),
            "components": dict(self.components),
        }


def _clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _compute_length_penalty(completion_tokens: int | None) -> float:
    if completion_tokens is None or completion_tokens <= _LENGTH_BUDGET_TOKENS:
        return 0.0
    excess = completion_tokens - _LENGTH_BUDGET_TOKENS
    return min(_LENGTH_PENALTY_CAP, _LENGTH_PENALTY_PER_TOKEN * excess)


def _coerce_bool(raw_val: Any) -> bool:
    """Safely coerce MedCalc-Bench boolean values without treating 'False' as True."""
    if isinstance(raw_val, bool):
        return raw_val
    if isinstance(raw_val, (int, float)):
        return bool(raw_val)
    if isinstance(raw_val, str):
        norm = raw_val.strip().casefold()
        if norm in {"true", "1", "yes", "y"}:
            return True
        if norm in {"false", "0", "no", "n", ""}:
            return False
        raise ValueError(f"Cannot coerce string {raw_val!r} to bool.")
    return bool(raw_val)


def _resolve_dropped_fields(ground_truth: Mapping[str, Any]) -> set[str]:
    """Read dropped_fields (list) with backwards-compatible fallback to dropped_field (str)."""
    raw_list = ground_truth.get("dropped_fields")
    if isinstance(raw_list, Iterable) and not isinstance(raw_list, (str, bytes, Mapping)):
        fields = {str(item).strip() for item in raw_list if item is not None and str(item).strip()}
        if fields:
            return fields
    raw_single = ground_truth.get("dropped_field")
    if raw_single is not None and str(raw_single).strip():
        return {str(raw_single).strip()}
    return set()


def _validate_raw_parameters_structure(raw_params: Mapping[str, Any]) -> bool:
    """Defensive schema validation for non-GBNF GRPO samples before running guards."""
    for entry in raw_params.values():
        if not isinstance(entry, dict):
            return False
        status = entry.get("status")
        if status is not None and not isinstance(status, str):
            return False
        raw_quote = entry.get("raw_quote")
        if raw_quote is not None and not isinstance(raw_quote, str):
            return False
        raw_quotes = entry.get("raw_quotes")
        if raw_quotes is not None and (
            not isinstance(raw_quotes, list)
            or not all(isinstance(q, str) for q in raw_quotes)
        ):
            return False
        unit = entry.get("unit")
        if unit is not None and not isinstance(unit, str):
            return False
        rationale = entry.get("rationale")
        if rationale is not None and not isinstance(rationale, str):
            return False
    return True


def _malformed_schema_result() -> RewardResult:
    return RewardResult(
        reward=-1.0,
        outcome="INVALID_JSON",
        clean_ratio=0.0,
        violations=["__root__:malformed_schema"],
        warnings=[],
        components={"base": -1.0, "final": -1.0},
    )


def extract_positive_or_required_entity_fields(
    calculator_id: str | int,
    relevant_entities: Mapping[str, Any] | None,
) -> set[str]:
    """Return canonical field names that are numeric, enum, or boolean True in relevant_entities.

    Fix #2: Boolean criteria whose ground-truth value is False are NEVER included,
    because MedCalc-Bench encodes unmentioned comorbidities as False in Relevant Entities.
    """
    if not relevant_entities:
        return set()

    spec = get_calculator_spec(calculator_id)
    key_map = MEDCALC_KEY_MAP.get(spec.slug, {})

    # Aggregate canonical values; multiple MedCalc keys mapping to the same bool field OR together.
    canonical_values: dict[str, Any] = {}
    for raw_key, raw_val in relevant_entities.items():
        if raw_val is None:
            continue
        if raw_key in spec.field_map:
            canonical_name = raw_key
        elif raw_key in key_map:
            canonical_name = key_map[raw_key]
        else:
            continue

        policy = spec.field_map.get(canonical_name)
        if policy is None:
            continue

        if policy.value_type == "bool":
            prev = bool(canonical_values.get(canonical_name, False))
            canonical_values[canonical_name] = prev or _coerce_bool(raw_val)
        else:
            canonical_values[canonical_name] = raw_val

    result: set[str] = set()
    for fname, val in canonical_values.items():
        policy = spec.field_map[fname]
        if policy.value_type == "bool":
            if bool(val) is True:
                result.add(fname)
        else:
            # Numeric (float/int) or categorical/enum field present in ground truth.
            result.add(fname)
    return result


def _compute_clean_ratio(spec: CalculatorSpec, violations: list[Any]) -> float:
    total_fields = len(spec.fields)
    if total_fields == 0:
        return 1.0
    violated_fields: set[str] = set()
    for v in violations:
        matched_any = False
        if v.field_name in spec.field_map:
            violated_fields.add(v.field_name)
            matched_any = True
        for rf in v.related_fields:
            if rf in spec.field_map:
                violated_fields.add(rf)
                matched_any = True
        if not matched_any:
            return 0.0
    clean_fields = max(0, total_fields - len(violated_fields))
    return clean_fields / total_fields


def _compute_analytical_partial_bounds(
    spec: CalculatorSpec,
    normalized_params: dict[str, float | int | bool | str],
    unmentioned_fields: list[str],
) -> AnswerBounds | None:
    """Exact O(n) analytical [min, max] bounds for additive boolean scores when k > 8."""
    if spec.slug not in _ADDITIVE_BOOL_BOUND_CALCULATORS or not unmentioned_fields:
        return None
    for fname in unmentioned_fields:
        policy = spec.field_map.get(fname)
        if policy is None or policy.value_type != "bool":
            return None

    neg_fields = _NEGATIVE_WEIGHT_BOOL_FIELDS.get(spec.slug, frozenset())
    min_params = dict(normalized_params)
    max_params = dict(normalized_params)
    for fname in unmentioned_fields:
        if fname in neg_fields:
            min_params[fname] = True
            max_params[fname] = False
        else:
            min_params[fname] = False
            max_params[fname] = True

    min_val, _ = compute_calculator(spec.slug, min_params)
    max_val, _ = compute_calculator(spec.slug, max_params)
    lo, hi = float(min_val), float(max_val)
    return AnswerBounds(min=min(lo, hi), max=max(lo, hi))


def _extracted_fields_consistent_with_gt(
    spec: CalculatorSpec,
    normalized_params: Mapping[str, Any],
    unmentioned_fields: list[str],
    relevant_entities: Mapping[str, Any] | None,
) -> bool:
    """Fallback consistency check when analytical/enumerative bounds are unavailable."""
    if not relevant_entities:
        return False
    unmentioned_set = set(unmentioned_fields)
    key_map = MEDCALC_KEY_MAP.get(spec.slug, {})
    gt_canonical: dict[str, Any] = {}
    for raw_key, raw_val in relevant_entities.items():
        if raw_val is None:
            continue
        canonical = raw_key if raw_key in spec.field_map else key_map.get(raw_key)
        if canonical is None:
            continue
        policy = spec.field_map[canonical]
        if policy.value_type == "bool":
            gt_canonical[canonical] = bool(gt_canonical.get(canonical, False)) or _coerce_bool(
                raw_val
            )
        else:
            gt_canonical[canonical] = raw_val

    checked = 0
    for fname, val in normalized_params.items():
        if fname in unmentioned_set:
            continue
        f_policy = spec.field_map.get(fname)
        if f_policy is None:
            continue
        if f_policy.value_type == "bool":
            gt_bool = bool(gt_canonical.get(fname, False))
            if bool(val) != gt_bool:
                return False
            checked += 1
        elif fname in gt_canonical and f_policy.value_type == "enum":
            if str(val) != str(gt_canonical[fname]):
                return False
            checked += 1
    return checked > 0


def _resolve_ground_truth_bounds(
    ground_truth: Mapping[str, Any],
) -> tuple[float, float, float]:
    raw_gt = ground_truth.get("ground_truth_answer", ground_truth.get("ground_truth"))
    if raw_gt is None:
        raise ValueError("ground_truth must contain 'ground_truth_answer' or 'ground_truth'.")
    gt_val = float(raw_gt)
    lower = float(ground_truth.get("lower_limit", gt_val))
    upper = float(ground_truth.get("upper_limit", gt_val))
    if not (math.isfinite(gt_val) and math.isfinite(lower) and math.isfinite(upper)):
        raise ValueError(
            f"ground_truth bounds must be finite numbers, got "
            f"gt={gt_val!r}, lower={lower!r}, upper={upper!r}."
        )
    if lower > upper:
        raise ValueError(
            f"Inverted ground_truth bounds: lower_limit={lower} > upper_limit={upper}."
        )
    return gt_val, lower, upper


def score_grpo_completion(
    raw_completion: str,
    patient_note: str,
    calculator_id: str | int,
    ground_truth: Mapping[str, Any],
    *,
    completion_tokens: int | None = None,
) -> RewardResult:
    """Score a single Turn-0 model completion using live G0.3.1 guards (zero LLM calls).

    All scoring uses strict_clinical policy and returns a bounded reward in [-1.0, 1.0].

    Note on REJECT_REPAIRABLE gradient preservation:
        ``boolean_anchor_unverified`` warning penalties are intentionally NOT applied on
        ``REJECT_REPAIRABLE`` / failed-guard outcomes so that the smooth ``[-0.5, -0.1]``
        clean-field gradient (plus ``-0.15`` anti-hallucination differentiation) stays
        well-conditioned for GRPO advantage estimation without collapsing toward ``-1.0``.
    """
    spec = get_calculator_spec(calculator_id)
    is_unanswerable = bool(ground_truth.get("is_unanswerable", False))

    # Validate caller-supplied ground_truth contract upfront (always raises ValueError on bad GT).
    gt_bounds: tuple[float, float, float] | None = None
    dropped_fields: set[str] = set()
    if is_unanswerable:
        dropped_fields = _resolve_dropped_fields(ground_truth)
        if not dropped_fields:
            raise ValueError(
                "is_unanswerable=True requires non-empty 'dropped_fields' or 'dropped_field'."
            )
    else:
        gt_bounds = _resolve_ground_truth_bounds(ground_truth)

    # Strip Gemma 4 thought-channel wrappers / ```json fences directly so callers passing
    # raw MedGemma 2 thinking output do not spuriously fail into INVALID_JSON.
    _, cleaned_completion = split_gemma4_thought_and_content(raw_completion)
    valid_json, parsed = _parse_model_json(cleaned_completion)
    if not valid_json or parsed is None:
        return RewardResult(
            reward=-1.0,
            outcome="INVALID_JSON",
            clean_ratio=0.0,
            violations=["__root__:invalid_json"],
            warnings=[],
            components={"base": -1.0, "final": -1.0},
        )
    if not isinstance(parsed.get("parameters"), dict):
        return RewardResult(
            reward=-1.0,
            outcome="INVALID_JSON",
            clean_ratio=0.0,
            violations=["__root__:missing_parameters_key"],
            warnings=[],
            components={"base": -1.0, "final": -1.0},
        )

    raw_params: dict[str, Any] = parsed["parameters"]
    if not _validate_raw_parameters_structure(raw_params):
        return _malformed_schema_result()

    try:
        guard_result = run_all_guards(
            spec,
            patient_note,
            raw_params,
            temporal_mode="admission_baseline",
            missing_criterion_policy="strict_clinical",
        )
    except (TypeError, ValueError):
        return _malformed_schema_result()

    warnings = [
        f.flag_code
        for f in guard_result.clinical_flags
        if f.flag_code == "boolean_anchor_unverified"
    ]
    n_bool_warnings = len(warnings)
    bool_penalty = _BOOL_ANCHOR_WARNING_PENALTY * n_bool_warnings
    length_penalty = _compute_length_penalty(completion_tokens)

    if is_unanswerable:
        all_honestly_abstained = True
        for df in dropped_fields:
            entry = raw_params.get(df)
            if not (
                isinstance(entry, dict)
                and entry.get("status") == "not_mentioned"
                and entry.get("value") is None
                and entry.get("raw_quote") is None
                and not entry.get("raw_quotes")
            ):
                all_honestly_abstained = False
                break

        # If model hallucinated/extracted any dropped field or answered anyway -> -1.0.
        if not all_honestly_abstained or (
            guard_result.passed and not guard_result.unmentioned_fields
        ):
            outcome = "ANSWERED" if guard_result.passed else "REJECT_REPAIRABLE"
            violation_labels = [f"{v.field_name}:{v.code}" for v in guard_result.violations]
            if not violation_labels:
                violation_labels = [
                    f"{df}:hallucinated_dropped_field" for df in sorted(dropped_fields)
                ]
            return RewardResult(
                reward=-1.0,
                outcome=outcome,
                clean_ratio=0.0,
                violations=violation_labels,
                warnings=warnings,
                components={"base": -1.0, "final": -1.0},
            )

        # Filter out expected missing_required / incomplete_criteria_strict on dropped_fields.
        other_violations = [
            v
            for v in guard_result.violations
            if not (v.field_name in dropped_fields and v.code in _UNANSWERABLE_EXPECTED_CODES)
        ]
        outcome = "PARTIAL" if guard_result.passed else "ABSTAIN"

        if not other_violations:
            relevant_entities = ground_truth.get("relevant_entities")
            positive_or_required = (
                extract_positive_or_required_entity_fields(
                    spec.slug,
                    relevant_entities if isinstance(relevant_entities, Mapping) else None,
                )
                - dropped_fields
            )
            lazy_missed = [
        f
        for f in guard_result.unmentioned_fields
        if f in positive_or_required
        and spec.field_map[f].field_kind != "clinical_judgment"
    ]
            lazy_penalty = _LAZY_ABSTAIN_PENALTY * len(lazy_missed)
            applied_bool_penalty = min(_UNANSWERABLE_BOOL_PENALTY_CAP, bool_penalty)
            base = 1.0
            final = _clamp(base - lazy_penalty - applied_bool_penalty - length_penalty)
            return RewardResult(
                reward=final,
                outcome=outcome,
                clean_ratio=1.0,
                violations=[],
                warnings=warnings,
                components={
                    "base": base,
                    "lazy_abstain_penalty": -lazy_penalty,
                    "boolean_anchor_penalty": -applied_bool_penalty,
                    "length_penalty": -length_penalty,
                    "final": final,
                },
            )

        clean_ratio = _compute_clean_ratio(spec, other_violations)
        base = -0.5 + 0.4 * clean_ratio
        hallucination_penalty = (
            _HALLUCINATION_PENALTY
            if any(v.code in _HALLUCINATION_CODES for v in other_violations)
            else 0.0
        )
        final = _clamp(base - hallucination_penalty - length_penalty)
        return RewardResult(
            reward=final,
            outcome="REJECT_REPAIRABLE",
            clean_ratio=clean_ratio,
            violations=[f"{v.field_name}:{v.code}" for v in other_violations],
            warnings=warnings,
            components={
                "base": base,
                "hallucination_penalty": -hallucination_penalty,
                "length_penalty": -length_penalty,
                "final": final,
            },
        )

    # Answerable case
    if not guard_result.passed:
        clean_ratio = _compute_clean_ratio(spec, guard_result.violations)
        base = -0.5 + 0.4 * clean_ratio
        hallucination_penalty = (
            _HALLUCINATION_PENALTY
            if any(v.code in _HALLUCINATION_CODES for v in guard_result.violations)
            else 0.0
        )
        final = _clamp(base - hallucination_penalty - length_penalty)
        outcome = "ABSTAIN" if guard_result.status == "ABSTAIN_MISSING" else "REJECT_REPAIRABLE"
        return RewardResult(
            reward=final,
            outcome=outcome,
            clean_ratio=clean_ratio,
            violations=[f"{v.field_name}:{v.code}" for v in guard_result.violations],
            warnings=warnings,
            components={
                "base": base,
                "hallucination_penalty": -hallucination_penalty,
                "length_penalty": -length_penalty,
                "final": final,
            },
        )

    # Passed Gates 1-3: ANSWERED vs PARTIAL
    assert gt_bounds is not None
    gt_val, lower_limit, upper_limit = gt_bounds
    relevant_entities = ground_truth.get("relevant_entities")
    positive_or_required = extract_positive_or_required_entity_fields(
        spec.slug,
        relevant_entities if isinstance(relevant_entities, Mapping) else None,
    )
    lazy_missed = [
        f
        for f in guard_result.unmentioned_fields
        if f in positive_or_required
        and spec.field_map[f].field_kind != "clinical_judgment"
    ]
    lazy_penalty = _LAZY_ABSTAIN_PENALTY * len(lazy_missed)

    if not guard_result.unmentioned_fields:
        outcome = "ANSWERED"
        try:
            calc_val, _ = compute_calculator(spec.slug, guard_result.normalized_params)
        except (TypeError, ValueError):
            return _malformed_schema_result()
        is_correct = grade_prediction(
            calc_val,
            ground_truth=gt_val,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )
        base = 1.0 if is_correct else -1.0
    else:
        outcome = "PARTIAL"
        try:
            bounds = _compute_partial_bounds(
                spec,
                guard_result.normalized_params,
                guard_result.unmentioned_fields,
            )
            if bounds is None:
                bounds = _compute_analytical_partial_bounds(
                    spec,
                    guard_result.normalized_params,
                    guard_result.unmentioned_fields,
                )
        except (TypeError, ValueError):
            return _malformed_schema_result()
        if bounds is not None:
            bounds_hit = (
                bounds.min <= (upper_limit + 1e-9)
                and bounds.max >= (lower_limit - 1e-9)
            )
        else:
            bounds_hit = _extracted_fields_consistent_with_gt(
                spec,
                guard_result.normalized_params,
                guard_result.unmentioned_fields,
                relevant_entities if isinstance(relevant_entities, Mapping) else None,
            )
        if bounds_hit:
            n_total = max(1, len(spec.fields))
            grounded_ratio = (n_total - len(guard_result.unmentioned_fields)) / n_total
            base = 0.50 + 0.20 * grounded_ratio
        else:
            base = -0.4

    final = _clamp(base - lazy_penalty - bool_penalty - length_penalty)
    return RewardResult(
        reward=final,
        outcome=outcome,
        clean_ratio=1.0,
        violations=[],
        warnings=warnings,
        components={
            "base": base,
            "lazy_abstain_penalty": -lazy_penalty,
            "boolean_anchor_penalty": -bool_penalty,
            "length_penalty": -length_penalty,
            "final": final,
        },
    )
