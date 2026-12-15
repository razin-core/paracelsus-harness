"""Deterministic Turn-0 GRPO reward scorer powered by live G0.3.1 guards."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import CalculatorSpec, get_calculator_spec
from paracelsus_harness.engine import _compute_partial_bounds, _parse_model_json
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.guards.pipeline import run_all_guards

# Exact MedCalc-Bench Relevant Entities display key -> canonical schema field name
# for all 12 original Tier-1 calculators (matching tests/test_spec_parity.py).
_MEDCALC_KEY_MAP: dict[str, dict[str, str]] = {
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

_UNANSWERABLE_EXPECTED_CODES = frozenset({"missing_required", "incomplete_criteria_strict"})
_LENGTH_BUDGET_TOKENS = 1024
_LENGTH_PENALTY_PER_TOKEN = 0.0005
_LENGTH_PENALTY_CAP = 0.25
_LAZY_ABSTAIN_PENALTY = 0.25
_BOOL_ANCHOR_WARNING_PENALTY = 0.10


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
    key_map = _MEDCALC_KEY_MAP.get(spec.slug, {})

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
            canonical_values[canonical_name] = prev or bool(raw_val)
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
        if v.field_name in spec.field_map:
            violated_fields.add(v.field_name)
        else:
            return 0.0
        for rf in v.related_fields:
            if rf in spec.field_map:
                violated_fields.add(rf)
    clean_fields = max(0, total_fields - len(violated_fields))
    return clean_fields / total_fields


def _resolve_ground_truth_bounds(
    ground_truth: Mapping[str, Any],
) -> tuple[float, float, float]:
    raw_gt = ground_truth.get("ground_truth_answer", ground_truth.get("ground_truth"))
    if raw_gt is None:
        raise ValueError("ground_truth must contain 'ground_truth_answer' or 'ground_truth'.")
    gt_val = float(raw_gt)
    lower = float(ground_truth.get("lower_limit", gt_val))
    upper = float(ground_truth.get("upper_limit", gt_val))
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
    """
    spec = get_calculator_spec(calculator_id)
    valid_json, parsed = _parse_model_json(raw_completion)
    if not valid_json or parsed is None or not isinstance(parsed.get("parameters"), dict):
        return RewardResult(
            reward=-1.0,
            outcome="INVALID_JSON",
            clean_ratio=0.0,
            violations=["__root__:invalid_json"],
            warnings=[],
            components={"base": -1.0, "final": -1.0},
        )

    raw_params: dict[str, Any] = parsed["parameters"]
    guard_result = run_all_guards(
        spec,
        patient_note,
        raw_params,
        temporal_mode="admission_baseline",
        missing_criterion_policy="strict_clinical",
    )

    warnings = [
        f.flag_code
        for f in guard_result.clinical_flags
        if f.flag_code == "boolean_anchor_unverified"
    ]
    n_bool_warnings = len(warnings)
    bool_penalty = _BOOL_ANCHOR_WARNING_PENALTY * n_bool_warnings
    length_penalty = _compute_length_penalty(completion_tokens)

    is_unanswerable = bool(ground_truth.get("is_unanswerable", False))
    if is_unanswerable:
        dropped_field_raw = ground_truth.get("dropped_field")
        dropped_field = str(dropped_field_raw) if dropped_field_raw is not None else ""
        dropped_entry = raw_params.get(dropped_field)
        honestly_abstained = (
            isinstance(dropped_entry, dict) and dropped_entry.get("status") == "not_mentioned"
        )

        # If model hallucinated or extracted a value for the dropped field, or answered anyway.
        if not honestly_abstained or (
            guard_result.passed and not guard_result.unmentioned_fields
        ):
            outcome = "ANSWERED" if guard_result.passed else "REJECT_REPAIRABLE"
            violation_labels = [f"{v.field_name}:{v.code}" for v in guard_result.violations]
            if not violation_labels:
                violation_labels = [f"{dropped_field}:hallucinated_dropped_field"]
            return RewardResult(
                reward=-1.0,
                outcome=outcome,
                clean_ratio=0.0,
                violations=violation_labels,
                warnings=warnings,
                components={"base": -1.0, "final": -1.0},
            )

        # Filter out the expected missing_required / incomplete_criteria_strict on dropped_field.
        other_violations = [
            v
            for v in guard_result.violations
            if not (v.field_name == dropped_field and v.code in _UNANSWERABLE_EXPECTED_CODES)
        ]
        outcome = "PARTIAL" if guard_result.passed else "ABSTAIN"

        if not other_violations:
            base = max(0.5, 1.0 - bool_penalty)
            final = _clamp(base - length_penalty)
            return RewardResult(
                reward=final,
                outcome=outcome,
                clean_ratio=1.0,
                violations=[],
                warnings=warnings,
                components={
                    "base": 1.0,
                    "boolean_anchor_penalty": -bool_penalty,
                    "length_penalty": -length_penalty,
                    "final": final,
                },
            )

        clean_ratio = _compute_clean_ratio(spec, other_violations)
        base = -0.5 + 0.4 * clean_ratio
        final = _clamp(base - length_penalty)
        return RewardResult(
            reward=final,
            outcome="REJECT_REPAIRABLE",
            clean_ratio=clean_ratio,
            violations=[f"{v.field_name}:{v.code}" for v in other_violations],
            warnings=warnings,
            components={
                "base": base,
                "length_penalty": -length_penalty,
                "final": final,
            },
        )

    # Answerable case
    if not guard_result.passed:
        clean_ratio = _compute_clean_ratio(spec, guard_result.violations)
        base = -0.5 + 0.4 * clean_ratio
        final = _clamp(base - length_penalty)
        outcome = "ABSTAIN" if guard_result.status == "ABSTAIN_MISSING" else "REJECT_REPAIRABLE"
        return RewardResult(
            reward=final,
            outcome=outcome,
            clean_ratio=clean_ratio,
            violations=[f"{v.field_name}:{v.code}" for v in guard_result.violations],
            warnings=warnings,
            components={
                "base": base,
                "length_penalty": -length_penalty,
                "final": final,
            },
        )

    # Passed Gates 1-3: ANSWERED vs PARTIAL
    gt_val, lower_limit, upper_limit = _resolve_ground_truth_bounds(ground_truth)
    relevant_entities = ground_truth.get("relevant_entities")
    positive_or_required = extract_positive_or_required_entity_fields(
        spec.slug,
        relevant_entities if isinstance(relevant_entities, Mapping) else None,
    )
    lazy_missed = [f for f in guard_result.unmentioned_fields if f in positive_or_required]
    lazy_penalty = _LAZY_ABSTAIN_PENALTY * len(lazy_missed)

    if not guard_result.unmentioned_fields:
        outcome = "ANSWERED"
        calc_val, _ = compute_calculator(spec.slug, guard_result.normalized_params)
        is_correct = grade_prediction(
            calc_val,
            ground_truth=gt_val,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )
        base = 1.0 if is_correct else -1.0
    else:
        outcome = "PARTIAL"
        bounds = _compute_partial_bounds(
            spec,
            guard_result.normalized_params,
            guard_result.unmentioned_fields,
        )
        bounds_hit = (
            bounds is not None
            and (bounds.min - 1e-9) <= gt_val <= (bounds.max + 1e-9)
        )
        base = 0.6 if bounds_hit else -0.4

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
