"""240/240 MedCalc-Bench-Verified Tier-1 spec parity tests (prompt-blind: no Patient Note read)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from paracelsus_harness.calculators.dispatch import ParamValue, compute_calculator
from paracelsus_harness.eval.dataset import BenchmarkCase, load_holdout_cases
from paracelsus_harness.eval.grader import grade_prediction

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = REPO_ROOT / "data" / "medcalc_bench_verified" / "test_data.csv"
MANIFEST_PATH = REPO_ROOT / "paracelsus_harness" / "specs" / "dataset_manifest.json"
UNITS_SPEC_PATH = REPO_ROOT / "paracelsus_harness" / "specs" / "units.json"


def _normalize_unit_key(raw_unit: str) -> str:
    return raw_unit.strip().replace("\u00b5", "u").replace("\u03bc", "u").casefold()


def _load_unit_table() -> dict[str, dict[str, tuple[float, float]]]:
    raw_spec = json.loads(UNITS_SPEC_PATH.read_text(encoding="utf-8"))
    table: dict[str, dict[str, tuple[float, float]]] = {}
    for analyte_id, analyte_cfg in raw_spec["analytes"].items():
        alias_map: dict[str, tuple[float, float]] = {}
        for canonical_from, conv in analyte_cfg["conversions"].items():
            scale = conv.get("scale")
            if scale is None:
                continue
            offset = float(conv.get("offset", 0.0))
            pair = (float(scale), offset)
            alias_map[_normalize_unit_key(canonical_from)] = pair
            for alias in conv.get("aliases", []):
                alias_map[_normalize_unit_key(alias)] = pair
        table[analyte_id] = alias_map
    return table


UNIT_TABLE = _load_unit_table()


def _convert_entity(analyte_id: str, raw_entity: Any) -> float:
    if isinstance(raw_entity, (int, float)) and not isinstance(raw_entity, bool):
        return float(raw_entity)
    if isinstance(raw_entity, list):
        if len(raw_entity) == 2:
            val, unit = float(raw_entity[0]), str(raw_entity[1])
            scale, offset = UNIT_TABLE[analyte_id][_normalize_unit_key(unit)]
            return val * scale + offset
        if len(raw_entity) == 4 and analyte_id == "height":
            ft_val = float(raw_entity[0])
            in_val = float(raw_entity[2])
            return (ft_val * 12.0 + in_val) * 2.54
    raise ValueError(f"Unsupported entity format for {analyte_id!r}: {raw_entity!r}")


def _map_entities_to_params(case: BenchmarkCase) -> dict[str, ParamValue]:
    ent = case.relevant_entities
    slug = case.calculator_id

    if slug == "cockcroft_gault_crcl":
        return {
            "sex": str(ent["sex"]),
            "age": _convert_entity("age", ent["age"]),
            "weight": _convert_entity("weight", ent["weight"]),
            "height": _convert_entity("height", ent["height"]),
            "creatinine": _convert_entity("creatinine", ent["creatinine"]),
        }

    if slug == "ckd_epi_2021_cr":
        return {
            "sex": str(ent["sex"]),
            "age": _convert_entity("age", ent["age"]),
            "creatinine": _convert_entity("creatinine", ent["creatinine"]),
        }

    if slug in ("bmi", "bsa_mosteller"):
        return {
            "weight": _convert_entity("weight", ent["weight"]),
            "height": _convert_entity("height", ent["height"]),
        }

    if slug == "corrected_calcium":
        return {
            "calcium": _convert_entity("calcium", ent["Calcium"]),
            "albumin": _convert_entity("albumin", ent["Albumin"]),
        }

    if slug == "meld_na_2016":
        return {
            "creatinine": _convert_entity("creatinine", ent["creatinine"]),
            "bilirubin": _convert_entity("bilirubin", ent["Bilirubin"]),
            "inr": float(ent["international normalized ratio"]),
            "sodium": _convert_entity("sodium", ent["Sodium"]),
            "dialysis_twice_past_week": bool(
                ent.get("Dialysis at least twice in the past week", False)
            ),
            "cvvhd_24h_past_week": bool(
                ent.get(
                    "Continuous veno-venous hemodialysis for ≥24 hours in the past week",
                    False,
                )
            ),
        }

    if slug == "anion_gap":
        return {
            "sodium": _convert_entity("sodium", ent["Sodium"]),
            "chloride": _convert_entity("chloride", ent["Chloride"]),
            "bicarbonate": _convert_entity("bicarbonate", ent["Bicarbonate"]),
        }

    if slug == "cha2ds2_vasc":
        return {
            "age": _convert_entity("age", ent["age"]),
            "sex": str(ent["sex"]),
            "chf": bool(ent.get("Congestive Heart Failure", False)),
            "hypertension": bool(ent.get("Hypertension history", False)),
            "stroke_tia_te": bool(ent.get("Stroke", False))
            or bool(ent.get("Thromboembolism history", False)),
            "vascular_disease": bool(ent.get("Vascular disease history", False)),
            "diabetes": bool(ent.get("Diabetes history", False)),
        }

    if slug == "wells_pe":
        return {
            "clinical_dvt_signs": bool(
                ent.get("Clinical signs and symptoms of Deep Vein Thrombosis", False)
            ),
            "pe_most_likely": bool(
                ent.get("Pulmonary Embolism is #1 diagnosis OR equally likely", False)
            ),
            "heart_rate": _convert_entity("heart_rate", ent["Heart Rate or Pulse"]),
            "immobilization_3d": bool(ent.get("Immobilization for at least 3 days", False)),
            "surgery_4w": bool(ent.get("Surgery in the previous 4 weeks", False)),
            "prior_pe": bool(ent.get("Previously Documented Pulmonary Embolism", False)),
            "prior_dvt": bool(ent.get("Previously documented Deep Vein Thrombosis", False)),
            "hemoptysis": bool(ent.get("Hemoptysis", False)),
            "malignancy": bool(
                ent.get("Malignancy with treatment within 6 months or palliative", False)
            ),
        }

    if slug == "wells_dvt":
        return {
            "active_cancer": bool(ent.get("Active cancer", False)),
            "paralysis_paresis_plaster": bool(
                ent.get(
                    "Paralysis, paresis, or recent plaster immobilization of the lower extremity",
                    False,
                )
            ),
            "localized_tenderness": bool(
                ent.get("Localized tenderness along the deep venous system", False)
            ),
            "entire_leg_swollen": bool(ent.get("Entire Leg Swollen", False)),
            "calf_swelling_gt_3cm": bool(
                ent.get("Calf swelling >3 centimeters compared to the other leg", False)
            ),
            "pitting_edema_symptomatic_leg": bool(
                ent.get("Pitting edema, confined to symptomatic leg", False)
            ),
            "collateral_superficial_veins": bool(
                ent.get("Collateral (nonvaricose) superficial veins present", False)
            ),
            "prior_dvt": bool(ent.get("Previously documented Deep Vein Thrombosis", False)),
            "bedridden_gt_3d": bool(ent.get("Bedridden recently >3 days", False)),
            "major_surgery_12w": bool(ent.get("Major surgery within 12 weeks", False)),
            "alternative_dx_as_likely": bool(
                ent.get(
                    "Alternative diagnosis to Deep Vein Thrombosis as likely or more likely",
                    False,
                )
            ),
        }

    if slug == "heart_score":
        # Explicitly ignore spurious 'Transient Ischemic Attacks History' key (Row 280 parity).
        return {
            "suspicion_history": str(ent.get("Suspicion History", "Slightly suspicious")),
            "ecg": str(ent.get("Electrocardiogram Test", "Normal")),
            "age": _convert_entity("age", ent["age"]),
            "initial_troponin": str(
                ent.get("Initial troponin", "less than or equal to normal limit")
            ),
            "atherosclerotic_disease": bool(ent.get("atherosclerotic disease", False)),
            "hypertension": bool(ent.get("Hypertension history", False)),
            "hypercholesterolemia": bool(ent.get("hypercholesterolemia", False)),
            "diabetes": bool(ent.get("Diabetes mellitus", False)),
            "obesity": bool(ent.get("obesity", False)),
            "smoking": bool(ent.get("smoking", False)),
            "family_history_premature_cvd": bool(
                ent.get("parent or sibling with Cardiovascular disease before age 65", False)
            ),
        }

    if slug == "curb_65":
        return {
            "confusion": bool(ent.get("Confusion", False)),
            "bun": _convert_entity("bun", ent["Blood Urea Nitrogen (BUN)"]),
            "respiratory_rate": _convert_entity("respiratory_rate", ent["respiratory rate"]),
            "sbp": _convert_entity("sbp", ent["Systolic Blood Pressure"]),
            "dbp": _convert_entity("dbp", ent["Diastolic Blood Pressure"]),
            "age": _convert_entity("age", ent["age"]),
        }

    raise ValueError(f"Unhandled calculator slug: {slug!r}")


HAS_TEST_CSV = TEST_CSV.exists()
HOLDOUT_CASES: list[BenchmarkCase] = (
    load_holdout_cases(
        test_csv=TEST_CSV,
        manifest_path=MANIFEST_PATH,
        include_note=False,
    )
    if HAS_TEST_CSV
    else []
)


@pytest.mark.skipif(
    not HAS_TEST_CSV,
    reason="Local MedCalc-Bench-Verified test_data.csv not present",
)
def test_holdout_slice_loaded_prompt_blind() -> None:
    """Verify exactly 240 Tier-1 holdout cases loaded without Patient Note text."""
    assert len(HOLDOUT_CASES) == 240
    assert all(case.patient_note is None for case in HOLDOUT_CASES)


@pytest.mark.skipif(
    not HAS_TEST_CSV,
    reason="Local MedCalc-Bench-Verified test_data.csv not present",
)
@pytest.mark.parametrize(
    "case",
    HOLDOUT_CASES,
    ids=[f"{c.calculator_id}_row{c.row_number}" for c in HOLDOUT_CASES],
)
def test_spec_parity_240(case: BenchmarkCase) -> None:
    """All 240 MedCalc-Bench-Verified Tier-1 holdout cases must achieve 100.0% spec parity."""
    params = _map_entities_to_params(case)
    answer, _flags = compute_calculator(case.calculator_id, params)
    assert grade_prediction(
        answer,
        ground_truth=case.ground_truth,
        lower_limit=case.lower_limit,
        upper_limit=case.upper_limit,
    ), (
        f"Parity mismatch on {case.calculator_id} row {case.row_number}: "
        f"got {answer!r}, expected {case.ground_truth!r} "
        f"[{case.lower_limit}, {case.upper_limit}]"
    )


def test_corrected_calcium_normoalbuminemia_flag() -> None:
    """Albumin >= 4.0 g/dL emits normoalbuminemia_payne_extrapolation warning flag."""
    answer, flags = compute_calculator("corrected_calcium", {"calcium": 9.2, "albumin": 4.4})
    assert answer == pytest.approx(8.88)
    assert len(flags) == 1
    assert flags[0].flag_code == "normoalbuminemia_payne_extrapolation"
    assert flags[0].severity == "warning"
    assert flags[0].canonical_value == 4.4
    assert flags[0].canonical_unit == "g/dL"


def test_boundary_inequalities() -> None:
    """Verify strict vs non-strict threshold edges across score scales."""
    # Wells PE: HR > 100 strictly
    assert compute_calculator("wells_pe", {"heart_rate": 100.0})[0] == 0.0
    assert compute_calculator("wells_pe", {"heart_rate": 100.1})[0] == 1.5

    # CURB-65: BUN > 19, RR >= 30, SBP < 90 or DBP <= 60, Age >= 65
    base_curb = {"bun": 19.0, "respiratory_rate": 29.0, "sbp": 90.0, "dbp": 61.0, "age": 64.0}
    assert compute_calculator("curb_65", base_curb)[0] == 0
    assert compute_calculator("curb_65", {**base_curb, "bun": 19.1})[0] == 1
    assert compute_calculator("curb_65", {**base_curb, "respiratory_rate": 30.0})[0] == 1
    assert compute_calculator("curb_65", {**base_curb, "sbp": 89.0})[0] == 1
    assert compute_calculator("curb_65", {**base_curb, "dbp": 60.0})[0] == 1
    assert compute_calculator("curb_65", {**base_curb, "age": 65.0})[0] == 1
