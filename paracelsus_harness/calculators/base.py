"""Shared calculator domain contracts, parameter readers, and field policy builders."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from paracelsus_harness import CALCULATOR_VERSION
from paracelsus_harness.models import AgeGroup, ClinicalFlag, FieldKind

ValueType = Literal["float", "bool", "enum"]
SexLiteral = Literal["Male", "Female"]
ParamValue = float | int | bool | str
CalculationResult = tuple[float | int, list[ClinicalFlag]]
CalculatorHandler = Callable[[Mapping[str, ParamValue]], CalculationResult]


@dataclass(frozen=True, slots=True)
class FieldPolicy:
    """Python-side metadata for a single calculator input field (never emitted in LLM JSON)."""

    name: str
    field_kind: FieldKind
    value_type: ValueType
    description: str
    analyte_id: str | None = None
    canonical_unit: str | None = None
    enum_values: tuple[str, ...] | None = None
    allow_not_mentioned: bool = False
    default_value: float | bool | str | None = None
    allow_family_history: bool = False
    strict_abstain_if_missing: bool = False
    anchor_terms: tuple[str, ...] = ()
    normal_antonym_patterns: tuple[str, ...] = ()
    require_explicit_negation_for_absent: bool = True


@dataclass(frozen=True, slots=True)
class DecisionThreshold:
    """Published clinical risk threshold for PARTIAL decision-sensitivity analysis."""

    value: float
    operator: Literal["ge", "gt", "le", "lt"] = "ge"
    sex: Literal["male", "female"] | None = None
    label: str = ""


# Representative canonical-unit probe values spanning every scoring bin for discrete
# score calculators when a numeric criterion is withheld via qualitative_normal.
DISCRETE_NUMERIC_BOUND_PROBES: dict[tuple[str, str], tuple[float, ...]] = {
    ("sirs", "temperature"): (37.0, 39.0),
    ("sirs", "heart_rate"): (75.0, 100.0),
    ("sirs", "respiratory_rate"): (16.0, 24.0),
    ("sirs", "wbc"): (7.0, 15.0),
    ("qsofa", "respiratory_rate"): (16.0, 24.0),
    ("qsofa", "sbp"): (120.0, 90.0),
    ("curb_65", "bun"): (14.0, 25.0),
    ("curb_65", "respiratory_rate"): (18.0, 32.0),
    ("curb_65", "sbp"): (120.0, 85.0),
    ("curb_65", "dbp"): (75.0, 55.0),
    ("curb_65", "age"): (50.0, 70.0),
    ("bisap", "bun"): (15.0, 30.0),
    ("bisap", "age"): (50.0, 65.0),
    ("wells_pe", "heart_rate"): (80.0, 110.0),
    ("cha2ds2_vasc", "age"): (50.0, 70.0, 80.0),
    ("heart_score", "age"): (40.0, 55.0, 70.0),
    ("has_bled", "age"): (55.0, 70.0),
    ("isth_dic", "platelets"): (150.0, 75.0, 40.0),
    ("isth_dic", "pt_prolongation"): (1.0, 4.0, 7.0),
    ("isth_dic", "fibrinogen"): (250.0, 80.0),
    ("child_pugh", "bilirubin"): (1.0, 2.5, 4.0),
    ("child_pugh", "albumin"): (4.0, 3.0, 2.5),
    ("child_pugh", "inr"): (1.2, 2.0, 2.5),
    ("glasgow_blatchford", "bun"): (15.0, 20.0, 25.0, 40.0, 75.0),
    ("glasgow_blatchford", "hemoglobin"): (14.0, 12.5, 11.0, 9.0),
    ("glasgow_blatchford", "sbp"): (120.0, 105.0, 95.0, 85.0),
    ("glasgow_blatchford", "heart_rate"): (80.0, 110.0),
    ("centor_mcisaac", "temperature"): (37.0, 39.0),
    ("centor_mcisaac", "age"): (10.0, 30.0, 50.0),
}


@dataclass(frozen=True, slots=True)
class CalculatorSpec:
    """Metadata and ordered field policies for a versioned clinical calculator."""

    slug: str
    medcalc_id: int
    display_name: str
    category: Literal["formula", "score"]
    adult_validated: bool
    age_group_default: AgeGroup
    fields: tuple[FieldPolicy, ...]
    version: str = CALCULATOR_VERSION
    superseded_by: str | None = None
    decision_thresholds: tuple[DecisionThreshold, ...] = ()

    @property
    def field_map(self) -> dict[str, FieldPolicy]:
        return {f.name: f for f in self.fields}


@dataclass(frozen=True, slots=True)
class DomainCalculator:
    """Single 1-to-1 calculator registration unit (strictly 1 slug = 1 formula)."""

    spec: CalculatorSpec
    handler: CalculatorHandler
    analyte_anchors: dict[str, tuple[re.Pattern[str], ...]] = field(default_factory=dict)


def make_num(name: str, analyte_id: str, canonical_unit: str, desc: str) -> FieldPolicy:
    return FieldPolicy(
        name=name,
        field_kind="numeric_measurement",
        value_type="float",
        description=desc,
        analyte_id=analyte_id,
        canonical_unit=canonical_unit,
        allow_not_mentioned=False,
    )


def make_sex() -> FieldPolicy:
    return FieldPolicy(
        name="sex",
        field_kind="clinical_criterion",
        value_type="enum",
        description="Patient biological sex ('Male' or 'Female').",
        enum_values=("Male", "Female"),
        allow_not_mentioned=False,
    )


def make_crit(
    name: str,
    desc: str,
    *,
    allow_family_history: bool = False,
    normal_antonym_patterns: tuple[str, ...] = (),
    require_explicit_negation_for_absent: bool = True,
    anchor_terms: tuple[str, ...] = (),
) -> FieldPolicy:
    return FieldPolicy(
        name=name,
        field_kind="clinical_criterion",
        value_type="bool",
        description=desc,
        allow_not_mentioned=True,
        default_value=False,
        allow_family_history=allow_family_history,
        anchor_terms=anchor_terms,
        normal_antonym_patterns=normal_antonym_patterns,
        require_explicit_negation_for_absent=require_explicit_negation_for_absent,
    )


def make_judg_bool(name: str, desc: str, *, strict_abstain_if_missing: bool = False) -> FieldPolicy:
    return FieldPolicy(
        name=name,
        field_kind="clinical_judgment",
        value_type="bool",
        description=desc,
        allow_not_mentioned=True,
        default_value=False,
        strict_abstain_if_missing=strict_abstain_if_missing,
    )


def make_judg_enum(
    name: str,
    desc: str,
    enum_values: tuple[str, ...],
    default_value: str,
    *,
    strict_abstain_if_missing: bool = True,
) -> FieldPolicy:
    return FieldPolicy(
        name=name,
        field_kind="clinical_judgment",
        value_type="enum",
        description=desc,
        enum_values=enum_values,
        allow_not_mentioned=True,
        default_value=default_value,
        strict_abstain_if_missing=strict_abstain_if_missing,
    )


def require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def req_float(params: Mapping[str, ParamValue], key: str) -> float:
    if key not in params:
        raise ValueError(f"Missing required numeric parameter: {key!r}")
    raw = params[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Parameter {key!r} must be numeric, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Parameter {key!r} must be finite, got {raw!r}")
    return val


def req_sex(params: Mapping[str, ParamValue], key: str = "sex") -> SexLiteral:
    if key not in params:
        raise ValueError(f"Missing required sex parameter: {key!r}")
    raw = params[key]
    if raw == "Male":
        return "Male"
    if raw == "Female":
        return "Female"
    raise ValueError(f"Parameter {key!r} must be 'Male' or 'Female', got {raw!r}")


def req_str(params: Mapping[str, ParamValue], key: str) -> str:
    if key not in params:
        raise ValueError(f"Missing required string parameter: {key!r}")
    raw = params[key]
    if not isinstance(raw, str):
        raise ValueError(f"Parameter {key!r} must be str, got {type(raw).__name__}")
    return raw


def opt_bool(params: Mapping[str, ParamValue], key: str, default: bool = False) -> bool:
    if key not in params:
        return default
    raw = params[key]
    if not isinstance(raw, bool):
        raise ValueError(f"Parameter {key!r} must be bool, got {type(raw).__name__}")
    return raw
