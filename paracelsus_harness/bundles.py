"""Multi-calculator clinical bundles, canonical scalar mapping, and RAM-only bundle state.

Architectural invariants:
1. Each calculator in a bundle executes independently through ``ParacelsusEngine`` (Gates 1-3).
2. Cross-calculator sharing is strictly restricted to objective canonical scalars/demographics
   defined in ``CANONICAL_SCALAR_CONCEPTS`` (zero boolean or clinical-judgment criteria).
3. Bundle runs are kept strictly in RAM (LRU + TTL) so patient notes are never written to disk.
"""

from __future__ import annotations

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
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.guards.units import resolve_unit_conversion
from paracelsus_harness.models import AnswerBounds, EngineOutput, TemporalMode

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
        ),
    ),
    CanonicalScalarConcept(
        concept_id="total_bilirubin",
        value_type="float",
        canonical_unit="mg/dL",
        analyte_id="bilirubin",
        mappings=(("child_pugh", "bilirubin"), ("meld_na_2016", "bilirubin")),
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
        mappings=(("child_pugh", "inr"), ("meld_na_2016", "inr")),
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

    return shared_missing, list(checklist_by_key.values())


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
    allow_overwrite_grounded: bool = False,
    patient_note: str | None = None,
) -> dict[str, EngineOutput]:
    """Synchronously (0 ms, 0 LLM) resume all affected calculators in a bundle.

    Enforces:
    - ``shared_scalar_inputs`` only accepts canonical concepts in ``CONCEPTS_BY_ID``
      (boolean / clinical-judgment criteria are rejected with ``ValueError``).
    - Numeric shared scalars require explicit ``{"value", "unit"}`` and run through
      Gate 2 (SI conversion) + Gate 3 (physiology) via ``ParacelsusEngine``.
    """
    shared = dict(shared_scalar_inputs or {})
    per_calc = {k: dict(v) for k, v in (per_calc_inputs or {}).items()}

    if not shared and not per_calc:
        raise ValueError("Provide at least one entry in shared_scalar_inputs or per_calc_inputs.")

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

        if not merged_inputs:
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
        )
        applied_any = True

    if not applied_any:
        raise ValueError(
            "No target calculators required the supplied inputs "
            "(pass allow_overwrite_grounded=True to override already grounded values)."
        )
    return updated_cards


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
