"""Multi-calculator clinical bundles, canonical scalar mapping, and RAM-only bundle state.

Architectural invariants:
1. Each calculator in a bundle executes independently through ``ParacelsusEngine`` (Gates 1-3).
2. Cross-calculator sharing is strictly restricted to objective canonical scalars/demographics
   defined in ``CANONICAL_SCALAR_CONCEPTS`` (zero boolean or clinical-judgment criteria).
3. Bundle runs are kept strictly in RAM (LRU + TTL) so patient notes are never written to disk.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import CalculatorSpec, get_calculator_spec
from paracelsus_harness.derivation import (
    DERIVATION_RULES,
    DERIVATION_RULES_BY_ID,
    DERIVATION_RULES_SHA256,
    derive_bisap_sirs_from_sirs,
    derive_bmi,
    derive_heart_obesity,
    derive_hr_from_rr_interval,
    derive_map,
    derive_qsofa_altered_mentation_from_gcs,
    downstream_dependents,
    is_observed_vs_derived_conflict,
)
from paracelsus_harness.engine import (
    ParacelsusEngine,
    _compute_partial_bounds_and_sensitivity,
    _has_unfillable_partial_fields,
    _resolve_outcome_and_completeness,
    _resolve_outcome_reasons,
)
from paracelsus_harness.guards.units import compute_guard_status, resolve_unit_conversion
from paracelsus_harness.models import (
    AnswerBounds,
    ClinicalFlag,
    ConflictResolution,
    DerivedParameterProvenance,
    EngineOutput,
    MissingCriterionPolicy,
    ObservedVsDerivedConflict,
    TemporalMode,
)

MAX_BUNDLE_CALCULATORS = 6
DEFAULT_BUNDLE_STORE_MAX_ENTRIES = 50
DEFAULT_BUNDLE_STORE_TTL_SEC = 2 * 60 * 60  # 2 hours


class ClinicalBundlePreset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundle_id: str
    calculator_ids: tuple[str, ...]
    title_en: str
    title_uk: str
    title_ru: str
    description_en: str
    description_uk: str
    description_ru: str
    clinical_note_en: str | None = None
    clinical_note_uk: str | None = None
    clinical_note_ru: str | None = None


CLINICAL_BUNDLES: tuple[ClinicalBundlePreset, ...] = (
    ClinicalBundlePreset(
        bundle_id="afib_anticoag",
        calculator_ids=("cha2ds2_vasc", "has_bled", "cockcroft_gault_crcl"),
        title_en="AFib / Anticoagulation",
        title_uk="ФП / Антикоагуляція",
        title_ru="ФП / Антикоагуляция",
        description_en="Stroke risk, bleeding risk, and renal dosing clearance.",
        description_uk="Ризик інсульту, кровотечі та кліренс креатиніну для дозування.",
        description_ru="Риск инсульта, кровотечения и клиренс креатинина для дозирования.",
    ),
    ClinicalBundlePreset(
        bundle_id="sepsis_icu",
        calculator_ids=("qsofa", "sirs", "map", "gcs"),
        title_en="Sepsis / ICU",
        title_uk="Сепсис / ВІТ",
        title_ru="Сепсис / ОРИТ",
        description_en="Bedside organ dysfunction, inflammatory response, perfusion, and coma.",
        description_uk="Скринінг органної дисфункції, ССЗВ, перфузії та рівня свідомості.",
        description_ru="Скрининг органной дисфункции, ССВР, перфузии и уровня сознания.",
    ),
    ClinicalBundlePreset(
        bundle_id="cardio_chest_pain",
        calculator_ids=("heart_score", "qtc_bazett", "map"),
        title_en="Chest Pain / Cardiology",
        title_uk="Біль у грудях / Кардіологія",
        title_ru="Боль в груди / Кардиология",
        description_en="ACS risk stratification, QTc interval, and mean arterial pressure.",
        description_uk="Стратифікація ризику ГКС, інтервал QTc та середній АТ.",
        description_ru="Стратификация риска ОКС, интервал QTc и среднее АД.",
    ),
    ClinicalBundlePreset(
        bundle_id="renal_electrolytes",
        calculator_ids=("fena", "anion_gap", "corrected_calcium", "corrected_sodium"),
        title_en="Renal & Electrolytes",
        title_uk="Нирки та електроліти",
        title_ru="Почки и электролиты",
        description_en="Acute renal handling and core acid-base / electrolyte corrections.",
        description_uk="Гострі ниркові показники та базові електролітні корекції.",
        description_ru="Острые почечные показатели и базовые электролитные коррекции.",
        clinical_note_en=(
            "CKD-EPI 2021 eGFR requires steady-state serum creatinine and is excluded "
            "from acute renal presets; select ckd_epi_2021_cr manually for chronic CKD."
        ),
        clinical_note_uk=(
            "CKD-EPI 2021 eGFR валідний лише при стабільному креатиніні й виключений із "
            "гострого набору; для ХХН додайте ckd_epi_2021_cr вручну."
        ),
        clinical_note_ru=(
            "CKD-EPI 2021 eGFR валиден только при стабильном креатинине и исключён из "
            "острого пресета; для ХБП добавьте ckd_epi_2021_cr вручную."
        ),
    ),
)

CLINICAL_BUNDLES_BY_ID: dict[str, ClinicalBundlePreset] = {
    b.bundle_id: b for b in CLINICAL_BUNDLES
}


class CanonicalScalarConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str
    value_type: Literal["float", "enum"]
    canonical_unit: str | None = None
    analyte_id: str | None = None
    enum_values: tuple[str, ...] = ()
    qualifier_en: str | None = None
    mappings: tuple[tuple[str, str], ...]


# Explicit (calculator_id, param_name) allowlist for objective cross-calculator scalar sharing.
# Boolean and clinical_judgment fields are strictly forbidden here.
CANONICAL_SCALAR_CONCEPTS: tuple[CanonicalScalarConcept, ...] = (
    CanonicalScalarConcept(
        concept_id="age",
        value_type="float",
        canonical_unit="years",
        analyte_id="age",
        mappings=(
            ("bisap", "age"),
            ("centor_mcisaac", "age"),
            ("cha2ds2_vasc", "age"),
            ("ckd_epi_2021_cr", "age"),
            ("cockcroft_gault_crcl", "age"),
            ("curb_65", "age"),
            ("fib_4", "age"),
            ("free_water_deficit", "age"),
            ("has_bled", "age"),
            ("heart_score", "age"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="sex",
        value_type="enum",
        enum_values=("Male", "Female"),
        mappings=(
            ("cha2ds2_vasc", "sex"),
            ("ckd_epi_2021_cr", "sex"),
            ("cockcroft_gault_crcl", "sex"),
            ("free_water_deficit", "sex"),
            ("glasgow_blatchford", "sex"),
            ("meld_3_0", "sex"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="actual_weight",
        value_type="float",
        canonical_unit="kg",
        analyte_id="weight",
        qualifier_en="Actual Body Weight",
        mappings=(
            ("bmi", "weight"),
            ("bsa_mosteller", "weight"),
            ("cockcroft_gault_crcl", "weight"),
            ("free_water_deficit", "weight"),
            ("maintenance_fluids_421", "weight"),
            ("parkland_burns", "weight"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="height",
        value_type="float",
        canonical_unit="cm",
        analyte_id="height",
        mappings=(
            ("bmi", "height"),
            ("bsa_mosteller", "height"),
            ("cockcroft_gault_crcl", "height"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="sbp",
        value_type="float",
        canonical_unit="mmHg",
        analyte_id="sbp",
        qualifier_en="Current / admission vitals",
        mappings=(
            ("curb_65", "sbp"),
            ("glasgow_blatchford", "sbp"),
            ("map", "sbp"),
            ("qsofa", "sbp"),
            ("shock_index", "sbp"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="dbp",
        value_type="float",
        canonical_unit="mmHg",
        analyte_id="dbp",
        qualifier_en="Current / admission vitals",
        mappings=(("curb_65", "dbp"), ("map", "dbp")),
    ),
    CanonicalScalarConcept(
        concept_id="heart_rate",
        value_type="float",
        canonical_unit="bpm",
        analyte_id="heart_rate",
        qualifier_en="Current / admission vitals",
        mappings=(
            ("glasgow_blatchford", "heart_rate"),
            ("qtc_bazett", "heart_rate"),
            ("qtc_fridericia", "heart_rate"),
            ("shock_index", "heart_rate"),
            ("sirs", "heart_rate"),
            ("wells_pe", "heart_rate"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="respiratory_rate",
        value_type="float",
        canonical_unit="breaths/min",
        analyte_id="respiratory_rate",
        qualifier_en="Current / admission vitals",
        mappings=(
            ("curb_65", "respiratory_rate"),
            ("qsofa", "respiratory_rate"),
            ("sirs", "respiratory_rate"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="temperature",
        value_type="float",
        canonical_unit="degC",
        analyte_id="temperature",
        qualifier_en="Current / admission vitals",
        mappings=(("centor_mcisaac", "temperature"), ("sirs", "temperature")),
    ),
    CanonicalScalarConcept(
        concept_id="serum_creatinine",
        value_type="float",
        canonical_unit="mg/dL",
        analyte_id="creatinine",
        qualifier_en="Serum creatinine (not urine)",
        mappings=(
            ("ckd_epi_2021_cr", "creatinine"),
            ("cockcroft_gault_crcl", "creatinine"),
            ("fena", "creatinine"),
            ("meld_3_0", "creatinine"),
            ("meld_na_2016", "creatinine"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="serum_sodium",
        value_type="float",
        canonical_unit="mEq/L",
        analyte_id="sodium",
        qualifier_en="Measured serum sodium (not urine or corrected)",
        mappings=(
            ("albumin_corrected_anion_gap", "sodium"),
            ("anion_gap", "sodium"),
            ("corrected_sodium", "sodium"),
            ("delta_gap", "sodium"),
            ("fena", "sodium"),
            ("free_water_deficit", "sodium"),
            ("meld_3_0", "sodium"),
            ("meld_na_2016", "sodium"),
            ("serum_osmolality", "sodium"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="serum_chloride",
        value_type="float",
        canonical_unit="mEq/L",
        analyte_id="chloride",
        mappings=(
            ("albumin_corrected_anion_gap", "chloride"),
            ("anion_gap", "chloride"),
            ("delta_gap", "chloride"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="serum_bicarbonate",
        value_type="float",
        canonical_unit="mEq/L",
        analyte_id="bicarbonate",
        mappings=(
            ("albumin_corrected_anion_gap", "bicarbonate"),
            ("anion_gap", "bicarbonate"),
            ("delta_gap", "bicarbonate"),
            ("winter_formula", "bicarbonate"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="serum_albumin",
        value_type="float",
        canonical_unit="g/dL",
        analyte_id="albumin",
        mappings=(
            ("albumin_corrected_anion_gap", "albumin"),
            ("child_pugh", "albumin"),
            ("corrected_calcium", "albumin"),
            ("meld_3_0", "albumin"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="total_bilirubin",
        value_type="float",
        canonical_unit="mg/dL",
        analyte_id="bilirubin",
        mappings=(
            ("child_pugh", "bilirubin"),
            ("meld_3_0", "bilirubin"),
            ("meld_na_2016", "bilirubin"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="platelets",
        value_type="float",
        canonical_unit="10^9/L",
        analyte_id="platelets",
        mappings=(
            ("apri", "platelets"),
            ("fib_4", "platelets"),
            ("isth_dic", "platelets"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="inr",
        value_type="float",
        canonical_unit="dimensionless",
        analyte_id="inr",
        mappings=(
            ("child_pugh", "inr"),
            ("meld_3_0", "inr"),
            ("meld_na_2016", "inr"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="bun",
        value_type="float",
        canonical_unit="mg/dL",
        analyte_id="bun",
        mappings=(
            ("bisap", "bun"),
            ("curb_65", "bun"),
            ("glasgow_blatchford", "bun"),
            ("serum_osmolality", "bun"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="serum_glucose",
        value_type="float",
        canonical_unit="mg/dL",
        analyte_id="glucose",
        mappings=(
            ("corrected_sodium", "glucose"),
            ("serum_osmolality", "glucose"),
        ),
    ),
    CanonicalScalarConcept(
        concept_id="ast",
        value_type="float",
        canonical_unit="U/L",
        analyte_id="ast",
        mappings=(("apri", "ast"), ("fib_4", "ast")),
    ),
    CanonicalScalarConcept(
        concept_id="qt_interval",
        value_type="float",
        canonical_unit="ms",
        analyte_id="qt_interval",
        mappings=(("qtc_bazett", "qt_interval"), ("qtc_fridericia", "qt_interval")),
    ),
    CanonicalScalarConcept(
        concept_id="rr_interval",
        value_type="float",
        canonical_unit="s",
        analyte_id="rr_interval",
        mappings=(("qtc_bazett", "rr_interval"), ("qtc_fridericia", "rr_interval")),
    ),
    CanonicalScalarConcept(
        concept_id="pao2",
        value_type="float",
        canonical_unit="mmHg",
        analyte_id="pao2",
        mappings=(("a_a_gradient", "pao2"), ("pao2_fio2", "pao2")),
    ),
    CanonicalScalarConcept(
        concept_id="fio2",
        value_type="float",
        canonical_unit="fraction",
        analyte_id="fio2",
        mappings=(("a_a_gradient", "fio2"), ("pao2_fio2", "fio2")),
    ),
    CanonicalScalarConcept(
        concept_id="paco2",
        value_type="float",
        canonical_unit="mmHg",
        analyte_id="paco2",
        mappings=(("a_a_gradient", "paco2"), ("sirs", "paco2")),
    ),
    CanonicalScalarConcept(
        concept_id="wbc",
        value_type="float",
        canonical_unit="10^9/L",
        analyte_id="wbc",
        mappings=(("anc", "wbc"), ("sirs", "wbc")),
    ),
    CanonicalScalarConcept(
        concept_id="bands_percent",
        value_type="float",
        canonical_unit="%",
        analyte_id="bands_percent",
        mappings=(("anc", "bands_percent"), ("sirs", "bands_percent")),
    ),
)

CONCEPTS_BY_ID: dict[str, CanonicalScalarConcept] = {
    c.concept_id: c for c in CANONICAL_SCALAR_CONCEPTS
}
FIELD_TO_CONCEPT_ID: dict[tuple[str, str], str] = {
    pair: concept.concept_id
    for concept in CANONICAL_SCALAR_CONCEPTS
    for pair in concept.mappings
}


class CrossCardScalarConflict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flag_code: Literal["cross_card_scalar_conflict"] = "cross_card_scalar_conflict"
    concept_id: str
    canonical_unit: str | None = None
    values_by_calculator: dict[str, float | int | str]
    message: str


class SharedMissingScalarItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str
    value_type: Literal["float", "enum"]
    canonical_unit: str | None = None
    accepted_units: list[str] = Field(default_factory=list)
    enum_values: list[str] = Field(default_factory=list)
    qualifier_en: str | None = None
    calculator_ids: list[str]


class FollowUpChecklistItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: str
    concept_id: str | None = None
    calculator_ids: list[str]
    value_type: str
    description: str
    canonical_unit: str | None = None
    accepted_units: list[str] = Field(default_factory=list)
    enum_values: list[str] = Field(default_factory=list)
    impacted_bounds: dict[str, AnswerBounds] = Field(default_factory=dict)
    is_decision_sensitive: bool = False
    threshold_crossing_calculators: list[str] = Field(default_factory=list)


def _accepted_units_map() -> dict[str, list[str]]:
    from paracelsus_harness.specs import load_spec_json

    raw = load_spec_json("units.json")
    analytes = raw.get("analytes", {})
    out: dict[str, list[str]] = {}
    if isinstance(analytes, dict):
        for analyte_id, entry in analytes.items():
            if not isinstance(entry, dict):
                continue
            conversions = entry.get("conversions", {})
            if isinstance(conversions, dict):
                out[str(analyte_id)] = [
                    str(k)
                    for k, cfg in conversions.items()
                    if isinstance(cfg, dict)
                    and cfg.get("scale") is not None
                    and not cfg.get("parser")
                ]
    return out


def resolve_bundle_calculators(
    *,
    bundle_id: str | None = None,
    calculator_ids: Sequence[str] | None = None,
) -> tuple[str, list[str]]:
    """Resolve and validate 1..MAX_BUNDLE_CALCULATORS unique calculator slugs."""
    resolved_bundle_id = bundle_id.strip() if bundle_id and bundle_id.strip() else "custom"
    raw_ids: list[str] = []

    if resolved_bundle_id != "custom":
        preset = CLINICAL_BUNDLES_BY_ID.get(resolved_bundle_id)
        if preset is None:
            raise ValueError(f"Unknown clinical bundle_id: {resolved_bundle_id!r}.")
        raw_ids.extend(preset.calculator_ids)
        if calculator_ids:
            raw_ids.extend(calculator_ids)
    else:
        if not calculator_ids:
            raise ValueError("Provide either a preset 'bundle_id' or non-empty 'calculator_ids'.")
        raw_ids.extend(calculator_ids)

    deduped: list[str] = []
    seen: set[str] = set()
    for cid in raw_ids:
        spec = get_calculator_spec(cid)
        if spec.slug not in seen:
            seen.add(spec.slug)
            deduped.append(spec.slug)

    if not deduped:
        raise ValueError("Bundle must contain at least 1 calculator.")
    if len(deduped) > MAX_BUNDLE_CALCULATORS:
        raise ValueError(
            f"Bundle contains {len(deduped)} calculators; maximum allowed is "
            f"{MAX_BUNDLE_CALCULATORS}."
        )
    return resolved_bundle_id, deduped


def _normalize_scalar_to_concept_unit(
    concept: CanonicalScalarConcept,
    raw_value: float,
    source_unit: str | None,
) -> float:
    """Convert a calculator's canonical float value into the concept's canonical unit."""
    if (
        concept.value_type != "float"
        or not concept.canonical_unit
        or not source_unit
        or source_unit == concept.canonical_unit
        or not concept.analyte_id
    ):
        return float(raw_value)
    rule = resolve_unit_conversion(concept.analyte_id, source_unit)
    if rule is None or rule.scale is None:
        return float(raw_value)
    return float(raw_value) * rule.scale + rule.offset


def detect_cross_card_scalar_conflicts(
    cards: Mapping[str, EngineOutput],
) -> list[CrossCardScalarConflict]:
    """Detect conflicting accepted canonical scalar values across calculators in a bundle."""
    observed: dict[str, dict[str, float | int | str]] = {}

    for calc_id, output in cards.items():
        if not output.turns:
            continue
        spec = get_calculator_spec(calc_id)
        last_guard = output.turns[-1].guard_result
        unmentioned = set(output.unmentioned_fields)
        violated: set[str] = set()
        for v in last_guard.violations:
            violated.add(v.field_name)
            violated.update(v.related_fields)
        for field_name, value in last_guard.normalized_params.items():
            if field_name in unmentioned or field_name in violated:
                continue
            if isinstance(value, bool):
                continue
            concept_id = FIELD_TO_CONCEPT_ID.get((calc_id, field_name))
            if concept_id is None:
                continue
            concept = CONCEPTS_BY_ID[concept_id]
            if concept.value_type == "float" and isinstance(value, (int, float)):
                policy = spec.field_map.get(field_name)
                src_unit = policy.canonical_unit if policy is not None else None
                norm_val: float | int | str = _normalize_scalar_to_concept_unit(
                    concept, float(value), src_unit
                )
            else:
                norm_val = value
            observed.setdefault(concept_id, {})[calc_id] = norm_val

    conflicts: list[CrossCardScalarConflict] = []
    for concept_id in sorted(observed):
        vals_map = observed[concept_id]
        if len(vals_map) < 2:
            continue
        concept = CONCEPTS_BY_ID[concept_id]
        if concept.value_type == "float":
            nums = [float(v) for v in vals_map.values()]
            max_abs = max(abs(x) for x in nums)
            tol = max(1e-6, 0.01 * max_abs)
            if (max(nums) - min(nums)) > tol:
                summary = ", ".join(f"{k}={v}" for k, v in sorted(vals_map.items()))
                unit_suffix = f" {concept.canonical_unit}" if concept.canonical_unit else ""
                conflicts.append(
                    CrossCardScalarConflict(
                        concept_id=concept_id,
                        canonical_unit=concept.canonical_unit,
                        values_by_calculator=dict(sorted(vals_map.items())),
                        message=(
                            f"Cross-card scalar conflict on '{concept_id}'{unit_suffix}: "
                            f"{summary}. Verify source quotes before clinical interpretation."
                        ),
                    )
                )
        else:
            unique_vals = {str(v) for v in vals_map.values()}
            if len(unique_vals) > 1:
                summary = ", ".join(f"{k}={v}" for k, v in sorted(vals_map.items()))
                conflicts.append(
                    CrossCardScalarConflict(
                        concept_id=concept_id,
                        canonical_unit=None,
                        values_by_calculator=dict(sorted(vals_map.items())),
                        message=(
                            f"Cross-card conflict on '{concept_id}': {summary}. "
                            "Verify source quotes before clinical interpretation."
                        ),
                    )
                )
    return conflicts


def _is_qtc_alternate_rate_satisfied(
    spec_fields: Mapping[str, Any],
    field_name: str,
    norm_params: Mapping[str, Any],
) -> bool:
    """Return True if a QTc calculator's heart_rate/rr_interval pair is already satisfied."""
    if (
        "qt_interval" not in spec_fields
        or "heart_rate" not in spec_fields
        or "rr_interval" not in spec_fields
    ):
        return False
    if field_name == "heart_rate" and "rr_interval" in norm_params:
        return True
    if field_name == "rr_interval" and "heart_rate" in norm_params:
        return True
    return False


def build_bundle_follow_up(
    cards: Mapping[str, EngineOutput],
) -> tuple[list[SharedMissingScalarItem], list[FollowUpChecklistItem]]:
    """Build deterministic 0ms shared missing scalars & follow-up checklist across a bundle."""
    units_map = _accepted_units_map()

    missing_by_concept: dict[str, list[str]] = {}
    checklist_by_key: dict[str, FollowUpChecklistItem] = {}

    for calc_id, output in cards.items():
        spec = get_calculator_spec(calc_id)
        last_guard = output.turns[-1].guard_result if output.turns else None
        norm_params = dict(last_guard.normalized_params) if last_guard else {}
        violated_fields: set[str] = set()
        if last_guard is not None:
            for v in last_guard.violations:
                violated_fields.add(v.field_name)
                violated_fields.update(v.related_fields)

        missing_fields: list[str] = []
        seen_f: set[str] = set()
        for fname in output.unmentioned_fields:
            if fname not in seen_f and fname in spec.field_map:
                seen_f.add(fname)
                missing_fields.append(fname)
        for policy in spec.fields:
            if policy.name in seen_f:
                continue
            is_violated = policy.name in violated_fields
            is_missing = policy.name not in norm_params
            if not is_missing and not is_violated:
                continue
            if not is_violated:
                if _is_qtc_alternate_rate_satisfied(spec.field_map, policy.name, norm_params):
                    continue
                if output.outcome == "ANSWERED" and policy.allow_not_mentioned:
                    continue
            seen_f.add(policy.name)
            missing_fields.append(policy.name)

        for fname in missing_fields:
            policy = spec.field_map[fname]
            concept_id = FIELD_TO_CONCEPT_ID.get((calc_id, fname))
            accepted = (
                units_map.get(policy.analyte_id, []) if policy.analyte_id else []
            )
            if concept_id is not None:
                missing_by_concept.setdefault(concept_id, []).append(calc_id)

            # Group shared canonical scalars together; keep bool/judgment/non-shared per-calculator.
            key = f"concept:{concept_id}" if concept_id is not None else f"{calc_id}:{fname}"
            if key not in checklist_by_key:
                checklist_by_key[key] = FollowUpChecklistItem(
                    field_name=fname,
                    concept_id=concept_id,
                    calculator_ids=[calc_id],
                    value_type=policy.value_type,
                    description=policy.description,
                    canonical_unit=policy.canonical_unit,
                    accepted_units=list(accepted),
                    enum_values=list(policy.enum_values or ()),
                    impacted_bounds=(
                        {calc_id: output.answer_bounds}
                        if output.answer_bounds is not None
                        else {}
                    ),
                )
            else:
                item = checklist_by_key[key]
                if calc_id not in item.calculator_ids:
                    item.calculator_ids.append(calc_id)
                if output.answer_bounds is not None:
                    item.impacted_bounds[calc_id] = output.answer_bounds

    shared_missing: list[SharedMissingScalarItem] = []
    for concept_id, calc_ids in sorted(missing_by_concept.items()):
        concept = CONCEPTS_BY_ID[concept_id]
        accepted = units_map.get(concept.analyte_id, []) if concept.analyte_id else []
        shared_missing.append(
            SharedMissingScalarItem(
                concept_id=concept_id,
                value_type=concept.value_type,
                canonical_unit=concept.canonical_unit,
                accepted_units=list(accepted),
                enum_values=list(concept.enum_values),
                qualifier_en=concept.qualifier_en,
                calculator_ids=calc_ids,
            )
        )

    checklist_items = list(checklist_by_key.values())
    for item in checklist_items:
        crossing = sorted(
            cid
            for cid in item.calculator_ids
            if cid in cards and item.field_name in cards[cid].decision_sensitive_fields
        )
        item.threshold_crossing_calculators = crossing
        item.is_decision_sensitive = bool(crossing)
    checklist_items.sort(
        key=lambda it: (
            0 if it.is_decision_sensitive else 1,
            it.concept_id or "",
            it.field_name,
            tuple(it.calculator_ids),
        )
    )

    return shared_missing, checklist_items


@dataclass(frozen=True, slots=True)
class CachedScalarEntity:
    """Gate 1-3 verified scalar measurement cached for 0-LLM full-hit bundle reuse."""

    concept_id: str
    raw_value: float | int | str
    raw_unit: str | None
    raw_quote: str
    canonical_value: float | int | str
    canonical_unit: str | None
    source_calculator_id: str


class SharedEntityCache:
    """Deterministic per-bundle cache of Gate 1-3 verified canonical scalars (Q2).

    Strict safety invariant:
    - Caches ONLY verified ``extracted`` canonical scalars/sex from ``CANONICAL_SCALAR_CONCEPTS``
      (never booleans, clinical judgments, confounded cards/fields, or conflicting values).
    - Full-hit fast-path (``0 LLM``, ``< 2 ms``) is allowed ONLY when 100% of ALL fields in
      ``spec.fields`` (including optional ``allow_not_mentioned=True`` fields) are present
      and non-conflicting in cache, AND still runs full Gate 1-3 verification with automatic
      fallback to the live LLM adapter if the outcome is not ``ANSWERED``.
    """

    def __init__(self) -> None:
        self._entries: dict[str, CachedScalarEntity] = {}
        self._conflicted_concepts: set[str] = set()

    def get(self, concept_id: str) -> CachedScalarEntity | None:
        if concept_id in self._conflicted_concepts:
            return None
        return self._entries.get(concept_id)

    @property
    def conflicted_concepts(self) -> frozenset[str]:
        return frozenset(self._conflicted_concepts)

    @property
    def cached_concepts(self) -> frozenset[str]:
        return frozenset(self._entries.keys())

    @staticmethod
    def _values_agree(
        a: float | int | str,
        b: float | int | str,
    ) -> bool:
        if isinstance(a, str) or isinstance(b, str):
            return str(a) == str(b)
        fa, fb = float(a), float(b)
        tol = max(0.05, 0.02 * max(abs(fa), abs(fb)))
        return abs(fa - fb) <= tol

    def record_from_output(self, output: EngineOutput) -> list[str]:
        """Record Gate 1-3 verified extracted scalars from ``output``; return cached concept IDs."""
        if not output.turns:
            return []
        spec = get_calculator_spec(output.calculator_id)

        # Fail-closed: never cache scalars from a card flagged as confounded at the card level
        # (e.g., BMI confounded by pregnancy/anasarca/amputation).
        card_confounded = any(
            fl.flag_code == "confounded_by" and fl.field_name == spec.slug
            for fl in output.clinical_flags
        )
        if card_confounded:
            return []

        last_turn = output.turns[-1]
        guard = last_turn.guard_result
        parsed_params: Mapping[str, Any] = (
            last_turn.parsed_payload.get("parameters", {})
            if isinstance(last_turn.parsed_payload, Mapping)
            and isinstance(last_turn.parsed_payload.get("parameters"), Mapping)
            else {}
        )

        violated_fields: set[str] = set()
        for v in guard.violations:
            violated_fields.add(v.field_name)
            violated_fields.update(v.related_fields)
        unmentioned_set = set(output.unmentioned_fields)
        conflict_fields = {mc.field_name for mc in output.multi_value_conflicts} | {
            dc.field_name for dc in output.derivation_conflicts
        }
        confounded_fields = {
            fl.field_name for fl in output.clinical_flags if fl.flag_code == "confounded_by"
        }
        confounded_analytes = {
            fl.analyte_id for fl in output.clinical_flags if fl.flag_code == "confounded_by"
        }
        spans_by_field = {sp.field_name: sp for sp in guard.verified_spans}

        recorded: list[str] = []
        for policy in spec.fields:
            fname = policy.name
            concept_id = FIELD_TO_CONCEPT_ID.get((spec.slug, fname))
            if concept_id is None:
                continue
            concept = CONCEPTS_BY_ID[concept_id]
            if policy.value_type == "bool" or policy.field_kind == "clinical_judgment":
                continue
            if policy.field_kind != "numeric_measurement" and concept.value_type != "enum":
                continue
            if output.parameter_provenance.get(fname) != "extracted":
                continue
            if (
                fname in unmentioned_set
                or fname in violated_fields
                or fname in conflict_fields
                or fname in confounded_fields
                or (policy.analyte_id is not None and policy.analyte_id in confounded_analytes)
            ):
                continue
            if fname not in guard.normalized_params or fname not in spans_by_field:
                continue

            raw_entry = parsed_params.get(fname)
            if not isinstance(raw_entry, Mapping) or raw_entry.get("status") != "present":
                continue
            raw_val = raw_entry.get("value")
            raw_quote = spans_by_field[fname].raw_quote
            if not isinstance(raw_quote, str) or not raw_quote.strip():
                continue
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float, str)):
                continue
            if concept.value_type == "enum" and str(raw_val) not in concept.enum_values:
                continue

            raw_unit_obj = raw_entry.get("unit")
            raw_unit = raw_unit_obj if isinstance(raw_unit_obj, str) else None
            canon_raw = guard.normalized_params[fname]
            if isinstance(canon_raw, bool):
                continue
            canon_val: float | int | str | None
            if concept.value_type == "enum":
                canon_val = str(canon_raw)
            elif isinstance(canon_raw, (int, float)):
                canon_val = _normalize_scalar_to_concept_unit(
                    concept, float(canon_raw), policy.canonical_unit
                )
            else:
                canon_val = None
            if canon_val is None:
                continue

            if concept_id in self._conflicted_concepts:
                continue
            existing = self._entries.get(concept_id)
            if existing is not None:
                if not self._values_agree(existing.canonical_value, canon_val):
                    self._entries.pop(concept_id, None)
                    self._conflicted_concepts.add(concept_id)
                continue

            self._entries[concept_id] = CachedScalarEntity(
                concept_id=concept_id,
                raw_value=raw_val,
                raw_unit=raw_unit,
                raw_quote=raw_quote,
                canonical_value=canon_val,
                canonical_unit=concept.canonical_unit,
                source_calculator_id=spec.slug,
            )
            recorded.append(concept_id)

        return recorded

    def can_satisfy_full_hit(self, spec: CalculatorSpec) -> bool:
        """Return True strictly when 100% of ALL spec.fields (including optional) are cached."""
        if not spec.fields:
            return False
        for policy in spec.fields:
            if policy.value_type == "bool" or policy.field_kind == "clinical_judgment":
                return False
            concept_id = FIELD_TO_CONCEPT_ID.get((spec.slug, policy.name))
            if concept_id is None:
                return False
            if concept_id in self._conflicted_concepts or concept_id not in self._entries:
                return False
        return True

    def try_run_cached_card(
        self,
        *,
        case_id: str,
        calculator_id: str,
        patient_note: str,
        model_id: str,
        temporal_mode: TemporalMode = "admission_baseline",
        missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
        abstain_on_incomplete: bool | None = None,
        strict_confounders: bool = False,
        operator_only_subjective: bool = False,
    ) -> EngineOutput | None:
        """Synthesize Turn-0 payload from cached verbatim quotes and verify through Gates 1-3.

        Returns verified ``EngineOutput`` strictly when ``outcome == 'ANSWERED'``; otherwise
        returns ``None`` so caller falls back to the real LLM adapter.
        """
        spec = get_calculator_spec(calculator_id)
        if not self.can_satisfy_full_hit(spec):
            return None

        params_payload: dict[str, Any] = {}
        for policy in spec.fields:
            concept_id = FIELD_TO_CONCEPT_ID[(spec.slug, policy.name)]
            ent = self._entries[concept_id]
            if policy.field_kind == "numeric_measurement":
                params_payload[policy.name] = {
                    "status": "present",
                    "value": ent.raw_value,
                    "unit": ent.raw_unit,
                    "raw_quote": ent.raw_quote,
                }
            else:
                params_payload[policy.name] = {
                    "status": "present",
                    "value": ent.raw_value,
                    "raw_quote": ent.raw_quote,
                }

        from paracelsus_harness.adapters.replay import ReplayAdapter

        raw_json = json.dumps(
            {
                "extraction_notes": "shared_entity_cache_full_hit",
                "parameters": params_payload,
            },
            ensure_ascii=False,
        )
        engine = ParacelsusEngine(
            adapter=ReplayAdapter(responses=[raw_json]),
            model_id=model_id,
            max_repair_turns=0,
        )
        out = engine.run_case(
            case_id=case_id,
            calculator_id=spec.slug,
            patient_note=patient_note,
            temporal_mode=temporal_mode,
            missing_criterion_policy=missing_criterion_policy,
            abstain_on_incomplete=abstain_on_incomplete,
            strict_confounders=strict_confounders,
            operator_only_subjective=operator_only_subjective,
        )
        if out.outcome != "ANSWERED":
            return None
        return out


def _validate_shared_scalar_value(concept: CanonicalScalarConcept, raw_val: Any) -> Any:
    """Enforce explicit {value, unit} for numeric shared scalars (SI-safe, S-08.1)."""
    if concept.value_type == "enum":
        if not isinstance(raw_val, str) or raw_val not in concept.enum_values:
            raise ValueError(
                f"Shared concept {concept.concept_id!r} requires one of "
                f"{list(concept.enum_values)!r}, got {raw_val!r}."
            )
        return raw_val

    if not isinstance(raw_val, dict):
        raise ValueError(
            f"Shared numeric scalar {concept.concept_id!r} requires an explicit "
            '{"value": <number>, "unit": "<unit>"} object (bare numbers are disallowed).'
        )
    val = raw_val.get("value")
    unit = raw_val.get("unit")
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(
            f"Shared numeric scalar {concept.concept_id!r} has invalid 'value': {val!r}."
        )
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError(
            f"Shared numeric scalar {concept.concept_id!r} requires a non-empty 'unit'."
        )
    cleaned_unit = unit.strip()
    if concept.analyte_id:
        rule = resolve_unit_conversion(concept.analyte_id, cleaned_unit)
        if rule is None:
            raise ValueError(
                f"Unsupported or incompatible unit {cleaned_unit!r} for shared scalar "
                f"{concept.concept_id!r} (analyte {concept.analyte_id!r})."
            )
    return {"value": float(val), "unit": cleaned_unit}


def resume_bundle_with_operator_inputs(
    cards: Mapping[str, EngineOutput],
    *,
    shared_scalar_inputs: Mapping[str, Any] | None = None,
    per_calc_inputs: Mapping[str, Mapping[str, Any]] | None = None,
    conflict_resolutions: Mapping[str, Sequence[ConflictResolution]]
    | Sequence[ConflictResolution]
    | None = None,
    allow_overwrite_grounded: bool = False,
    patient_note: str | None = None,
) -> dict[str, EngineOutput]:
    """Synchronously (0 ms, 0 LLM) resume all affected calculators in a bundle.

    Enforces:
    - ``shared_scalar_inputs`` only accepts canonical concepts in ``CONCEPTS_BY_ID``
      (boolean / clinical-judgment criteria are rejected with ``ValueError``).
    - Numeric shared scalars require explicit ``{"value", "unit"}`` and run through
      Gate 2 (SI conversion) + Gate 3 (physiology) via ``ParacelsusEngine``.
    - ``conflict_resolutions`` accepts only structured ``ConflictResolution`` records
      strictly by ``candidate_id`` and closed ``ResolutionReason``.
    """
    shared = dict(shared_scalar_inputs or {})
    per_calc = {k: dict(v) for k, v in (per_calc_inputs or {}).items()}
    per_calc_resolutions: dict[str, list[ConflictResolution]] = {}
    resolved_derivation_fields: set[str] = set()

    if conflict_resolutions is not None:
        if isinstance(conflict_resolutions, Mapping):
            for calc_id, res_list in conflict_resolutions.items():
                if calc_id not in cards:
                    raise ValueError(f"Calculator {calc_id!r} is not part of this bundle run.")
                validated_list = [
                    r if isinstance(r, ConflictResolution) else ConflictResolution.model_validate(r)
                    for r in res_list
                ]
                if validated_list:
                    per_calc_resolutions[calc_id] = validated_list
                    for r in validated_list:
                        if any(
                            dc.field_name == r.field_name
                            for dc in cards[calc_id].derivation_conflicts
                        ):
                            resolved_derivation_fields.add(r.field_name)
        else:
            flat_list = [
                r if isinstance(r, ConflictResolution) else ConflictResolution.model_validate(r)
                for r in conflict_resolutions
            ]
            for r in flat_list:
                matched_any = False
                for calc_id, prev_out in cards.items():
                    has_mv = any(
                        mc.field_name == r.field_name
                        and any(c.candidate_id == r.candidate_id for c in mc.candidates)
                        for mc in prev_out.multi_value_conflicts
                    )
                    has_dv = any(
                        dc.field_name == r.field_name
                        and r.candidate_id
                        in {
                            "observed",
                            "derived",
                            f"{dc.field_name}:observed",
                            f"{dc.field_name}:derived",
                        }
                        for dc in prev_out.derivation_conflicts
                    )
                    if has_mv or has_dv:
                        per_calc_resolutions.setdefault(calc_id, []).append(r)
                        if has_dv:
                            resolved_derivation_fields.add(r.field_name)
                        matched_any = True
                if not matched_any:
                    raise ValueError(
                        f"ConflictResolution for field {r.field_name!r} / candidate_id "
                        f"{r.candidate_id!r} did not match any active conflict in bundle."
                    )

    if not shared and not per_calc and not per_calc_resolutions:
        raise ValueError(
            "Provide at least one entry in shared_scalar_inputs, per_calc_inputs, "
            "or conflict_resolutions."
        )

    validated_shared: dict[str, Any] = {}
    for concept_id, raw_val in shared.items():
        concept = CONCEPTS_BY_ID.get(concept_id)
        if concept is None:
            raise ValueError(
                f"Field/concept {concept_id!r} is not shareable across calculators "
                "(only canonical objective scalars are allowed in shared_scalar_inputs)."
            )
        validated_shared[concept_id] = _validate_shared_scalar_value(concept, raw_val)

    for calc_id in per_calc:
        if calc_id not in cards:
            raise ValueError(f"Calculator {calc_id!r} is not part of this bundle run.")

    updated_cards: dict[str, EngineOutput] = dict(cards)
    applied_any = False

    for calc_id, prev_output in cards.items():
        spec = get_calculator_spec(calc_id)
        last_guard = prev_output.turns[-1].guard_result if prev_output.turns else None
        norm_params = dict(last_guard.normalized_params) if last_guard else {}
        violated_fields: set[str] = set()
        if last_guard is not None:
            for v in last_guard.violations:
                violated_fields.add(v.field_name)
                violated_fields.update(v.related_fields)
        missing_or_unmentioned = (
            set(prev_output.unmentioned_fields)
            | {
                f.name
                for f in spec.fields
                if f.name not in norm_params
                and not _is_qtc_alternate_rate_satisfied(spec.field_map, f.name, norm_params)
                and not (prev_output.outcome == "ANSWERED" and f.allow_not_mentioned)
            }
            | violated_fields
        )

        merged_inputs: dict[str, Any] = {}
        for concept_id, val_payload in validated_shared.items():
            concept = CONCEPTS_BY_ID[concept_id]
            for mapped_calc, mapped_field in concept.mappings:
                if mapped_calc != calc_id:
                    continue
                if allow_overwrite_grounded or mapped_field in missing_or_unmentioned:
                    merged_inputs[mapped_field] = val_payload

        if calc_id in per_calc:
            for fname, raw_val in per_calc[calc_id].items():
                merged_inputs[fname] = raw_val

        calc_resolutions = per_calc_resolutions.get(calc_id)
        if not merged_inputs and not calc_resolutions:
            continue

        engine = ParacelsusEngine(
            adapter=ReplayAdapter(responses=[]),
            model_id=prev_output.provenance.model_id,
        )
        updated_cards[calc_id] = engine.resume_with_operator_inputs(
            prev_output,
            merged_inputs,
            allow_overwrite_grounded=allow_overwrite_grounded,
            assume_canonical_units=False,
            patient_note=patient_note,
            conflict_resolutions=calc_resolutions,
        )
        applied_any = True

    if not applied_any:
        raise ValueError(
            "No target calculators required the supplied inputs "
            "(pass allow_overwrite_grounded=True to override already grounded values)."
        )
    return apply_bundle_derivations(
        updated_cards,
        patient_note=patient_note,
        resolved_derivation_fields=resolved_derivation_fields,
    )


def _collect_card_quotes(output: EngineOutput, field_name: str) -> list[str]:
    if not output.turns:
        return []
    spans = output.turns[-1].guard_result.verified_spans
    return [sp.raw_quote for sp in spans if sp.field_name == field_name]


def apply_bundle_derivations(
    cards: Mapping[str, EngineOutput],
    *,
    patient_note: str | None = None,
    observed_scalars: Mapping[str, tuple[float, str | None] | float] | None = None,
    resolved_derivation_fields: set[str] | frozenset[str] | None = None,
) -> dict[str, EngineOutput]:
    """Deterministically evaluate the Derivation DAG & observed_vs_derived Conflict Guard.

    Pure functional full recomputation (< 1 ms, 0 LLM calls):
    - Never mutates input ``EngineOutput``, ``GuardResult``, or ``VerifiedEvidenceSpan``.
    - Never overwrites grounded ``extracted`` or ``operator_supplied`` fields.
    - Blocks derivations whose input analyte has an unresolved ``multi_value_conflict``.
    - Order-independent and idempotent across repeated invocations.
    """
    if not cards:
        return {}

    resolved_deriv_set = set(resolved_derivation_fields or ())

    # 1. Gather primary observed scalars (extracted / operator_supplied only -> idempotent)
    obs_values: dict[str, float] = {}
    obs_units: dict[str, str | None] = {}
    obs_quotes: dict[str, list[str]] = {}
    confounded_fields: set[str] = set()
    unresolved_mv_analytes: set[str] = set()
    age_profile: str | None = None
    age_years: float | None = None

    for calc_id in sorted(cards):
        out = cards[calc_id]
        for mc in out.multi_value_conflicts:
            if mc.resolved_candidate_id is None:
                unresolved_mv_analytes.add(mc.field_name)
                if mc.analyte_id:
                    unresolved_mv_analytes.add(mc.analyte_id)

    for calc_id in sorted(cards):
        out = cards[calc_id]
        spec = get_calculator_spec(calc_id)
        for fl in out.clinical_flags:
            if fl.flag_code == "confounded_by" or fl.flag_code.startswith("confounded_by_"):
                confounded_fields.add(fl.field_name)
                if fl.analyte_id:
                    confounded_fields.add(fl.analyte_id)
        if not out.turns:
            continue
        last_guard = out.turns[-1].guard_result
        if last_guard.age_profile == "pediatric":
            age_profile = "pediatric"
        elif last_guard.age_profile == "adult" and age_profile is None:
            age_profile = "adult"

        unmentioned_set = set(out.unmentioned_fields)
        violated_set: set[str] = set()
        for v in last_guard.violations:
            violated_set.add(v.field_name)
            violated_set.update(v.related_fields)

        for fname in sorted(last_guard.normalized_params):
            if fname in unmentioned_set or fname in violated_set:
                continue
            prov = out.parameter_provenance.get(fname, "extracted")
            if prov not in {"extracted", "operator_supplied"}:
                continue
            val = last_guard.normalized_params[fname]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            policy = spec.field_map.get(fname)
            analyte_key = policy.analyte_id if policy and policy.analyte_id else fname
            if fname in unresolved_mv_analytes or analyte_key in unresolved_mv_analytes:
                continue
            unit_val = policy.canonical_unit if policy else None
            if analyte_key == "age" and age_years is None:
                age_years = float(val)
                if age_years < 18.0:
                    age_profile = "pediatric"
            if analyte_key not in obs_values:
                obs_values[analyte_key] = float(val)
                obs_units[analyte_key] = unit_val
            quotes_here = _collect_card_quotes(out, fname)
            if quotes_here:
                existing_q = obs_quotes.setdefault(analyte_key, [])
                for q in quotes_here:
                    if q not in existing_q:
                        existing_q.append(q)

    # Merge explicit observed_scalars (e.g. directly stated BMI/MAP/HR from clinical note)
    explicit_observed: dict[str, tuple[float, str | None]] = {}
    if observed_scalars:
        for key, raw_entry in sorted(observed_scalars.items()):
            if isinstance(raw_entry, tuple):
                val_f, unit_s = float(raw_entry[0]), raw_entry[1]
            else:
                val_f, unit_s = float(raw_entry), None
            explicit_observed[key] = (val_f, unit_s)

    # 2. Evaluate DERIVATION_RULES strictly in topological order
    derived_scalars: dict[str, tuple[float, str | None, str, str, list[str], list[str]]] = {}
    target_field_derivations: dict[tuple[str, str], DerivedParameterProvenance] = {}
    conflicts_by_key: dict[str, ObservedVsDerivedConflict] = {}
    advisory_flags_by_calc: dict[str, list[ClinicalFlag]] = {}

    for rule in DERIVATION_RULES:
        if rule.rule_id == "derive_bmi_from_weight_height":
            if "weight" in obs_values and "height" in obs_values:
                bmi_val = derive_bmi(obs_values["weight"], obs_values["height"])
                if bmi_val is not None:
                    quotes = sorted(
                        set(obs_quotes.get("weight", []) + obs_quotes.get("height", []))
                    )
                    if "bmi" in explicit_observed and "bmi" not in resolved_deriv_set:
                        obs_bmi, obs_bmi_u = explicit_observed["bmi"]
                        is_conf, tol = is_observed_vs_derived_conflict(obs_bmi, bmi_val)
                        if is_conf:
                            conflicts_by_key["bmi"] = ObservedVsDerivedConflict(
                                field_name="bmi",
                                rule_id=rule.rule_id,
                                observed_value=obs_bmi,
                                observed_unit=obs_bmi_u or "kg/m^2",
                                derived_value=round(bmi_val, 4),
                                derived_unit=rule.output_unit,
                                tolerance=round(tol, 4),
                                blocked_downstream_fields=downstream_dependents("bmi"),
                            )
                            continue
                    derived_scalars["bmi"] = (
                        bmi_val,
                        rule.output_unit,
                        rule.rule_id,
                        rule.rule_version,
                        list(rule.inputs),
                        quotes,
                    )

        elif rule.rule_id == "derive_heart_obesity_from_bmi":
            if "bmi" in conflicts_by_key or (unresolved_mv_analytes & {"bmi", "weight", "height"}):
                continue
            bmi_source_val: float | None = None
            bmi_quotes: list[str] = []
            if "bmi" in derived_scalars:
                bmi_source_val = derived_scalars["bmi"][0]
                bmi_quotes = list(derived_scalars["bmi"][5])
            elif "bmi" in explicit_observed:
                bmi_source_val = explicit_observed["bmi"][0]
            elif "bmi" in cards and cards["bmi"].outcome == "ANSWERED":
                ans = cards["bmi"].calculated_answer
                if isinstance(ans, (int, float)) and not isinstance(ans, bool):
                    bmi_source_val = float(ans)
                    bmi_quotes = sorted(
                        set(
                            _collect_card_quotes(cards["bmi"], "weight")
                            + _collect_card_quotes(cards["bmi"], "height")
                        )
                    )
            if bmi_source_val is not None:
                is_confounded = bool(confounded_fields & {"bmi", "weight", "height"})
                obese = derive_heart_obesity(
                    bmi_source_val,
                    age_profile=age_profile,
                    age_years=age_years,
                    confounded=is_confounded,
                    has_conflict="bmi" in conflicts_by_key,
                )
                if obese is not None:
                    target_field_derivations[("heart_score", "obesity")] = (
                        DerivedParameterProvenance(
                            field_name="obesity",
                            rule_id=rule.rule_id,
                            rule_version=rule.rule_version,
                            derived_from=["bmi"],
                            derived_value=obese,
                            derived_unit=None,
                            source_quotes=bmi_quotes,
                        )
                    )

        elif rule.rule_id == "derive_map_from_sbp_dbp":
            if "sbp" in obs_values and "dbp" in obs_values:
                map_val = derive_map(obs_values["sbp"], obs_values["dbp"])
                if map_val is not None:
                    quotes = sorted(
                        set(obs_quotes.get("sbp", []) + obs_quotes.get("dbp", []))
                    )
                    if "map" in explicit_observed and "map" not in resolved_deriv_set:
                        obs_map, obs_map_u = explicit_observed["map"]
                        is_conf, tol = is_observed_vs_derived_conflict(obs_map, map_val)
                        if is_conf:
                            conflicts_by_key["map"] = ObservedVsDerivedConflict(
                                field_name="map",
                                rule_id=rule.rule_id,
                                observed_value=obs_map,
                                observed_unit=obs_map_u or "mmHg",
                                derived_value=round(map_val, 4),
                                derived_unit=rule.output_unit,
                                tolerance=round(tol, 4),
                                blocked_downstream_fields=downstream_dependents("map"),
                            )
                            continue
                    derived_scalars["map"] = (
                        map_val,
                        rule.output_unit,
                        rule.rule_id,
                        rule.rule_version,
                        list(rule.inputs),
                        quotes,
                    )

        elif rule.rule_id == "derive_hr_from_rr_interval":
            # Strictly from rr_interval (never respiratory_rate)
            if "rr_interval" in obs_values:
                hr_val = derive_hr_from_rr_interval(
                    obs_values["rr_interval"],
                    population_scope=age_profile or "all_ages",
                )
                if hr_val is not None:
                    quotes = list(obs_quotes.get("rr_interval", []))
                    obs_hr = (
                        explicit_observed["heart_rate"][0]
                        if "heart_rate" in explicit_observed
                        else obs_values.get("heart_rate")
                    )
                    if obs_hr is not None and "heart_rate" not in resolved_deriv_set:
                        is_conf, tol = is_observed_vs_derived_conflict(obs_hr, hr_val)
                        if is_conf:
                            conflicts_by_key["heart_rate"] = ObservedVsDerivedConflict(
                                field_name="heart_rate",
                                rule_id=rule.rule_id,
                                observed_value=obs_hr,
                                observed_unit="bpm",
                                derived_value=round(hr_val, 4),
                                derived_unit=rule.output_unit,
                                tolerance=round(tol, 4),
                                blocked_downstream_fields=downstream_dependents("heart_rate"),
                            )
                            continue
                    derived_scalars["heart_rate"] = (
                        hr_val,
                        rule.output_unit,
                        rule.rule_id,
                        rule.rule_version,
                        list(rule.inputs),
                        quotes,
                    )

        elif rule.rule_id == "derive_qsofa_mentation_from_gcs":
            gcs_card = cards.get("gcs")
            if gcs_card is not None:
                gcs_flags = [fl.flag_code for fl in gcs_card.clinical_flags]
                gcs_max = gcs_card.answer_bounds.max if gcs_card.answer_bounds else None
                mentation = derive_qsofa_altered_mentation_from_gcs(
                    gcs_outcome=gcs_card.outcome,
                    gcs_answer=gcs_card.calculated_answer,
                    gcs_bounds_max=gcs_max,
                    gcs_flag_codes=gcs_flags,
                    patient_note=patient_note,
                    age_profile=age_profile,
                    age_years=age_years,
                )
                if mentation is not None:
                    gcs_quotes = sorted(
                        {
                            sp.raw_quote
                            for sp in (
                                gcs_card.turns[-1].guard_result.verified_spans
                                if gcs_card.turns
                                else []
                            )
                        }
                    )
                    target_field_derivations[("qsofa", "altered_mentation")] = (
                        DerivedParameterProvenance(
                            field_name="altered_mentation",
                            rule_id=rule.rule_id,
                            rule_version=rule.rule_version,
                            derived_from=["gcs"],
                            derived_value=mentation,
                            derived_unit=None,
                            source_quotes=gcs_quotes,
                        )
                    )
                # Prohibited auto-derivation guard for CURB-65 confusion: operator hint only
                if (
                    "curb_65" in cards
                    and "confusion" in cards["curb_65"].unmentioned_fields
                    and (
                        (
                            gcs_card.outcome == "ANSWERED"
                            and gcs_card.calculated_answer is not None
                            and float(gcs_card.calculated_answer) < 15.0
                        )
                        or (gcs_max is not None and float(gcs_max) < 15.0)
                    )
                ):
                    advisory_flags_by_calc.setdefault("curb_65", []).append(
                        ClinicalFlag(
                            field_name="confusion",
                            analyte_id="confusion",
                            flag_code="curb65_confusion_requires_new_onset_review",
                            severity="warning",
                            message=(
                                "GCS < 15 observed in bundle; CURB-65 requires confirmed "
                                "new-onset confusion (left PARTIAL for operator confirmation)."
                            ),
                        )
                    )

        elif rule.rule_id == "derive_bisap_sirs_from_sirs":
            sirs_card = cards.get("sirs")
            if sirs_card is not None:
                sirs_min = sirs_card.answer_bounds.min if sirs_card.answer_bounds else None
                sirs_max = sirs_card.answer_bounds.max if sirs_card.answer_bounds else None
                sirs_met = derive_bisap_sirs_from_sirs(
                    sirs_outcome=sirs_card.outcome,
                    sirs_answer=sirs_card.calculated_answer,
                    sirs_bounds_min=sirs_min,
                    sirs_bounds_max=sirs_max,
                    age_profile=age_profile,
                    age_years=age_years,
                )
                if sirs_met is not None:
                    sirs_quotes = sorted(
                        {
                            sp.raw_quote
                            for sp in (
                                sirs_card.turns[-1].guard_result.verified_spans
                                if sirs_card.turns
                                else []
                            )
                        }
                    )
                    target_field_derivations[("bisap", "sirs_criteria_met")] = (
                        DerivedParameterProvenance(
                            field_name="sirs_criteria_met",
                            rule_id=rule.rule_id,
                            rule_version=rule.rule_version,
                            derived_from=["sirs"],
                            derived_value=sirs_met,
                            derived_unit=None,
                            source_quotes=sirs_quotes,
                        )
                    )

    # Prohibited auto-derivation guard: SBP > 160 NEVER auto-derives has_bled.hypertension
    if (
        "has_bled" in cards
        and "hypertension" in cards["has_bled"].unmentioned_fields
        and "sbp" in obs_values
        and obs_values["sbp"] > 160.0
    ):
        advisory_flags_by_calc.setdefault("has_bled", []).append(
            ClinicalFlag(
                field_name="hypertension",
                analyte_id="hypertension",
                flag_code="has_bled_sbp_hypertension_requires_review",
                severity="warning",
                message=(
                    "Single SBP > 160 mmHg observed in bundle; HAS-BLED requires confirmed "
                    "uncontrolled hypertension (not auto-derived)."
                ),
            )
        )

    # Propagate derived heart_rate (from rr_interval) to eligible cards missing heart_rate
    if "heart_rate" in derived_scalars:
        hr_val, hr_unit, hr_rid, hr_rver, hr_from, hr_quotes = derived_scalars["heart_rate"]
        for calc_id in sorted(cards):
            spec = get_calculator_spec(calc_id)
            if "heart_rate" not in spec.field_map:
                continue
            out = cards[calc_id]
            orig_norm = out.turns[-1].guard_result.normalized_params if out.turns else {}
            if _is_qtc_alternate_rate_satisfied(spec.field_map, "heart_rate", orig_norm):
                continue
            hr_prov = out.parameter_provenance.get("heart_rate")
            if hr_prov in {"extracted", "operator_supplied"}:
                continue
            target_field_derivations[(calc_id, "heart_rate")] = DerivedParameterProvenance(
                field_name="heart_rate",
                rule_id=hr_rid,
                rule_version=hr_rver,
                derived_from=hr_from,
                derived_value=round(hr_val, 4),
                derived_unit=hr_unit,
                source_quotes=hr_quotes,
            )

    # 3. Rebuild affected cards purely functionally without mutating inputs
    result_cards: dict[str, EngineOutput] = {}
    for calc_id, orig_out in cards.items():
        spec = get_calculator_spec(calc_id)
        card_derivations: dict[str, DerivedParameterProvenance] = {
            fname: prov
            for (cid, fname), prov in target_field_derivations.items()
            if cid == calc_id
        }
        card_conflicts: list[ObservedVsDerivedConflict] = []
        orig_norm = (
            orig_out.turns[-1].guard_result.normalized_params if orig_out.turns else {}
        )
        for conf_key, conf in sorted(conflicts_by_key.items()):
            if (
                conf_key == "heart_rate"
                and _is_qtc_alternate_rate_satisfied(spec.field_map, "heart_rate", orig_norm)
            ):
                continue
            affects_direct = conf_key == calc_id or conf_key in spec.field_map
            affects_downstream = any(
                blk.startswith(f"{calc_id}.") for blk in conf.blocked_downstream_fields
            )
            if affects_direct or affects_downstream:
                card_conflicts.append(conf)

        card_advisory = advisory_flags_by_calc.get(calc_id, [])

        # Skip heavy recompute if nothing changed and provenance already pinned
        if (
            not card_derivations
            and not card_conflicts
            and not card_advisory
            and orig_out.provenance.derivation_rules_sha256 == DERIVATION_RULES_SHA256
        ):
            result_cards[calc_id] = orig_out.model_copy(deep=True)
            continue

        cloned = orig_out.model_copy(deep=True)
        cloned.provenance = cloned.provenance.model_copy(
            update={"derivation_rules_sha256": DERIVATION_RULES_SHA256}
        )

        # Merge advisory flags (deduplicated by (field_name, flag_code))
        existing_flag_keys = {(fl.field_name, fl.flag_code) for fl in cloned.clinical_flags}
        for fl in card_advisory:
            if (fl.field_name, fl.flag_code) not in existing_flag_keys:
                cloned.clinical_flags.append(fl)
                existing_flag_keys.add((fl.field_name, fl.flag_code))

        # Attach observed_vs_derived conflicts and flags without mutating existing spans
        existing_conf_keys = {(c.field_name, c.rule_id) for c in cloned.derivation_conflicts}
        for conf in card_conflicts:
            if (conf.field_name, conf.rule_id) not in existing_conf_keys:
                cloned.derivation_conflicts.append(conf)
                existing_conf_keys.add((conf.field_name, conf.rule_id))
            flag_key = (conf.field_name, "observed_vs_derived")
            if flag_key not in existing_flag_keys:
                cloned.clinical_flags.append(
                    ClinicalFlag(
                        field_name=conf.field_name,
                        analyte_id=conf.field_name,
                        flag_code="observed_vs_derived",
                        severity="warning",
                        message=(
                            f"Observed {conf.field_name}={conf.observed_value} disagrees with "
                            f"derived {conf.derived_value} (tol={conf.tolerance}) via "
                            f"{conf.rule_id}; downstream fields blocked pending operator choice."
                        ),
                    )
                )
                existing_flag_keys.add(flag_key)

        # Apply derived fields that do not overwrite extracted/operator_supplied inputs
        applied_derivations: list[DerivedParameterProvenance] = []
        card_last_guard = cloned.turns[-1].guard_result if cloned.turns else None
        norm_params: dict[str, float | int | bool | str] = (
            dict(card_last_guard.normalized_params) if card_last_guard else {}
        )
        unmentioned = list(cloned.unmentioned_fields)
        violations = list(card_last_guard.violations) if card_last_guard else []

        for fname, dprov in sorted(card_derivations.items()):
            existing_src = cloned.parameter_provenance.get(fname)
            if existing_src in {"extracted", "operator_supplied"}:
                continue
            # Also skip if blocked by a conflict on this card
            if any(
                f"{calc_id}.{fname}" in c.blocked_downstream_fields or c.field_name == fname
                for c in cloned.derivation_conflicts
            ):
                continue
            norm_params[fname] = dprov.derived_value
            if fname in unmentioned:
                unmentioned.remove(fname)
            violations = [
                v
                for v in violations
                if not (v.field_name == fname and v.code == "missing_required")
            ]
            cloned.parameter_provenance[fname] = "derived"
            applied_derivations.append(dprov)

        if applied_derivations:
            existing_d_keys = {
                (d.field_name, d.rule_id) for d in cloned.derived_parameters
            }
            for dprov in applied_derivations:
                if (dprov.field_name, dprov.rule_id) not in existing_d_keys:
                    cloned.derived_parameters.append(dprov)
                    existing_d_keys.add((dprov.field_name, dprov.rule_id))

        # Recompute outcome/bounds/reasons cleanly if derivations or conflicts touched this card
        if applied_derivations or card_conflicts:
            # Fail-closed on direct observed_vs_derived conflict for both formula and score cards
            direct_conflict_fields = [
                c.field_name
                for c in cloned.derivation_conflicts
                if c.field_name in spec.field_map
            ]
            has_direct_conflict = any(
                c.field_name == calc_id or c.field_name in spec.field_map
                for c in cloned.derivation_conflicts
            )
            if has_direct_conflict and spec.category == "score":
                for cfield in direct_conflict_fields:
                    norm_params.pop(cfield, None)
                    if cfield not in unmentioned:
                        unmentioned.append(cfield)
            st, passed = compute_guard_status(violations, bool(cloned.clinical_flags))
            if has_direct_conflict:
                if spec.category == "formula":
                    passed = False
                elif spec.category == "score":
                    probe_bounds, _ = _compute_partial_bounds_and_sensitivity(
                        spec, norm_params, unmentioned
                    )
                    if probe_bounds is None:
                        passed = False
            if card_last_guard is not None:
                # Keep original verified_spans untouched; update normalized_params/unmentioned
                cloned.turns[-1] = cloned.turns[-1].model_copy(
                    update={
                        "guard_result": card_last_guard.model_copy(
                            update={
                                "status": st,
                                "passed": passed,
                                "normalized_params": norm_params,
                                "unmentioned_fields": list(unmentioned),
                                "violations": violations,
                                "clinical_flags": list(cloned.clinical_flags),
                            }
                        )
                    }
                )

            unfillable = _has_unfillable_partial_fields(spec, norm_params, unmentioned)
            outcome, completeness = _resolve_outcome_and_completeness(
                guard_passed=passed,
                unmentioned_fields=unmentioned,
                missing_criterion_policy=cloned.missing_criterion_policy,
                abstain_on_incomplete=False,
                has_unfillable_fields=unfillable,
            )
            if has_direct_conflict and spec.category == "score" and outcome == "ANSWERED":
                outcome = "PARTIAL"
                completeness = "incomplete"

            calculated_answer: float | int | None = None
            provisional_answer: float | int | None = None
            answer_bounds: AnswerBounds | None = None
            decision_sensitive: list[str] = []
            all_flags = list(cloned.clinical_flags)

            if outcome == "ANSWERED":
                calculated_answer, calc_flags = compute_calculator(spec.slug, norm_params)
                for cf in calc_flags:
                    if (cf.field_name, cf.flag_code) not in existing_flag_keys:
                        all_flags.append(cf)
                        existing_flag_keys.add((cf.field_name, cf.flag_code))
            elif outcome == "PARTIAL":
                if not unfillable:
                    provisional_answer, calc_flags = compute_calculator(spec.slug, norm_params)
                    for cf in calc_flags:
                        if (cf.field_name, cf.flag_code) not in existing_flag_keys:
                            all_flags.append(cf)
                            existing_flag_keys.add((cf.field_name, cf.flag_code))
                answer_bounds, decision_sensitive = _compute_partial_bounds_and_sensitivity(
                    spec, norm_params, unmentioned
                )

            p_reasons, a_reasons = _resolve_outcome_reasons(
                spec, outcome, unmentioned, violations, all_flags
            )
            cloned.outcome = outcome
            cloned.result_completeness = completeness
            cloned.calculated_answer = calculated_answer
            cloned.provisional_answer = provisional_answer
            cloned.answer_bounds = answer_bounds
            cloned.decision_sensitive_fields = decision_sensitive
            cloned.partial_reasons = p_reasons
            cloned.abstain_reasons = a_reasons
            cloned.unmentioned_fields = list(unmentioned)
            cloned.clinical_flags = all_flags

        result_cards[calc_id] = cloned

    return result_cards


_DERIVATION_RULE_IDS_EXPORT = tuple(DERIVATION_RULES_BY_ID.keys())


@dataclass
class BundleRunRecord:
    bundle_run_id: str
    bundle_id: str
    calculator_ids: list[str]
    patient_note: str
    temporal_mode: TemporalMode
    endpoint_url: str
    backend: str
    model_id: str
    litert_model_path: str | None = None
    litert_device: Literal["cpu", "gpu", "npu"] = "cpu"
    litert_max_num_tokens: int | None = None
    cards: dict[str, EngineOutput] = field(default_factory=dict)
    created_at_monotonic: float = field(default_factory=time.monotonic)
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )


class InMemoryBundleStore:
    """Thread-safe RAM-only LRU + TTL store for active bundle runs (never writes PHI to disk)."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_BUNDLE_STORE_MAX_ENTRIES,
        ttl_sec: float = DEFAULT_BUNDLE_STORE_TTL_SEC,
        clock: Any | None = None,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._ttl_sec = max(1.0, float(ttl_sec))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, BundleRunRecord] = OrderedDict()

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            rid
            for rid, rec in self._entries.items()
            if (now - rec.created_at_monotonic) > self._ttl_sec
        ]
        for rid in expired:
            self._entries.pop(rid, None)

    def put(self, record: BundleRunRecord) -> None:
        now = float(self._clock())
        with self._lock:
            self._prune_expired_locked(now)
            record.created_at_monotonic = now
            self._entries[record.bundle_run_id] = record
            self._entries.move_to_end(record.bundle_run_id)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def get(self, bundle_run_id: str) -> BundleRunRecord | None:
        now = float(self._clock())
        with self._lock:
            self._prune_expired_locked(now)
            rec = self._entries.get(bundle_run_id)
            if rec is None:
                return None
            self._entries.move_to_end(bundle_run_id)
            return rec

    def update_card(self, bundle_run_id: str, calculator_id: str, output: EngineOutput) -> None:
        now = float(self._clock())
        with self._lock:
            self._prune_expired_locked(now)
            rec = self._entries.get(bundle_run_id)
            if rec is not None:
                rec.cards[calculator_id] = output
                self._entries.move_to_end(bundle_run_id)

    def update_cards(
        self, bundle_run_id: str, cards: Mapping[str, EngineOutput]
    ) -> BundleRunRecord | None:
        now = float(self._clock())
        with self._lock:
            self._prune_expired_locked(now)
            rec = self._entries.get(bundle_run_id)
            if rec is None:
                return None
            rec.cards = dict(cards)
            self._entries.move_to_end(bundle_run_id)
            return rec

    def __len__(self) -> int:
        now = float(self._clock())
        with self._lock:
            self._prune_expired_locked(now)
            return len(self._entries)
