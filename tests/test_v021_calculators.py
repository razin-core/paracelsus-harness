"""Unit & MedCalc-Bench-Verified spec_parity tests for the 8 new v0.2.1 calculators."""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path

import pytest

from paracelsus_harness.calculators.cardiology import (
    has_bled,
    ldl_friedewald,
    mean_arterial_pressure,
    qtc_bazett,
    qtc_fridericia,
)
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.nephrology import (
    corrected_sodium,
    fena,
    serum_osmolality,
)
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.guards.grounding import run_grounding_guard
from paracelsus_harness.guards.physiology import run_physiology_guard
from paracelsus_harness.guards.units import resolve_unit_conversion, run_unit_guard


def test_qtc_bazett_and_fridericia_hr_and_rr() -> None:
    # HR = 60 bpm => RR = 1.0 s => QTc == QT for both formulas
    assert math.isclose(qtc_bazett(qt_interval_ms=420.0, heart_rate_bpm=60.0), 420.0)
    assert math.isclose(qtc_fridericia(qt_interval_ms=420.0, heart_rate_bpm=60.0), 420.0)
    # Direct RR in seconds matches equivalent HR
    assert math.isclose(
        qtc_bazett(qt_interval_ms=400.0, rr_interval_sec=0.8),
        qtc_bazett(qt_interval_ms=400.0, heart_rate_bpm=75.0),
        rel_tol=1e-9,
    )
    assert math.isclose(
        qtc_fridericia(qt_interval_ms=400.0, rr_interval_sec=0.8),
        qtc_fridericia(qt_interval_ms=400.0, heart_rate_bpm=75.0),
        rel_tol=1e-9,
    )
    # Dispatch supports rr_interval directly
    val, _ = compute_calculator("qtc_bazett", {"qt_interval": 400.0, "rr_interval": 0.8})
    assert math.isclose(float(val), 400.0 / math.sqrt(0.8), rel_tol=1e-9)

    with pytest.raises(ValueError):
        qtc_bazett(qt_interval_ms=400.0)


def test_map_and_sbp_gt_dbp_invariant() -> None:
    assert math.isclose(mean_arterial_pressure(sbp_mmhg=120.0, dbp_mmhg=75.0), 90.0)
    spec = get_calculator_spec("map")
    raw = {
        "sbp": {"status": "present", "raw_quote": "BP 80/100 mmHg", "value": 80.0, "unit": "mmHg"},
        "dbp": {"status": "present", "raw_quote": "BP 80/100 mmHg", "value": 100.0, "unit": "mmHg"},
    }
    g1 = run_grounding_guard(spec, "Vitals: BP 80/100 mmHg.", raw)
    g2 = run_unit_guard(spec, raw, g1)
    g3 = run_physiology_guard(spec, g2)
    assert g3.passed is False
    assert g3.violations[0].field_name == "sbp"
    assert g3.violations[0].related_fields == ["dbp"]


def test_has_bled_and_labile_inr_judgment() -> None:
    assert has_bled(age_years=65.0) == 0
    assert has_bled(age_years=66.0, hypertension=True, labile_inr=True) == 3
    spec = get_calculator_spec("has_bled")
    assert spec.field_map["labile_inr"].field_kind == "clinical_judgment"
    assert spec.field_map["labile_inr"].strict_abstain_if_missing is True


def test_corrected_sodium_katz_and_cyrillic_glucose() -> None:
    assert math.isclose(corrected_sodium(sodium_meq=130.0, glucose_mgdl=400.0), 134.8)
    rule = resolve_unit_conversion("glucose", "ммоль/л")
    assert rule is not None and math.isclose(rule.scale or 0.0, 18.0182)


def test_ldl_friedewald_gate3_applicability_mgdl_and_mmol() -> None:
    assert math.isclose(
        ldl_friedewald(
            total_cholesterol_mgdl=200.0, hdl_cholesterol_mgdl=50.0, triglycerides_mgdl=150.0
        ),
        120.0,
    )
    with pytest.raises(ValueError, match="400"):
        ldl_friedewald(
            total_cholesterol_mgdl=250.0, hdl_cholesterol_mgdl=40.0, triglycerides_mgdl=400.0
        )

    # Gate 3 rejects TG = 5.0 mmol/L (= 442.85 mg/dL >= 400 mg/dL)
    spec = get_calculator_spec("ldl_friedewald")
    note = "Lipids: total cholesterol 6.0 mmol/L, HDL 1.2 mmol/L, triglycerides 5.0 mmol/L."
    raw = {
        "total_cholesterol": {
            "status": "present",
            "raw_quote": "total cholesterol 6.0 mmol/L",
            "value": 6.0,
            "unit": "mmol/L",
        },
        "hdl_cholesterol": {
            "status": "present",
            "raw_quote": "HDL 1.2 mmol/L",
            "value": 1.2,
            "unit": "mmol/L",
        },
        "triglycerides": {
            "status": "present",
            "raw_quote": "triglycerides 5.0 mmol/L",
            "value": 5.0,
            "unit": "mmol/L",
        },
    }
    g1 = run_grounding_guard(spec, note, raw)
    g2 = run_unit_guard(spec, raw, g1)
    g3 = run_physiology_guard(spec, g2)
    assert g3.passed is False
    assert any(
        v.field_name == "triglycerides" and v.code == "applicability_violation"
        for v in g3.violations
    )


def test_serum_osmolality_and_fena_units_and_div_zero() -> None:
    assert math.isclose(
        serum_osmolality(sodium_meq=140.0, glucose_mgdl=90.0, bun_mgdl=14.0),
        290.0,
    )
    assert math.isclose(
        fena(
            urine_sodium_meq=40.0,
            serum_creatinine_mgdl=4.0,
            serum_sodium_meq=138.0,
            urine_creatinine_mgdl=43.0,
        ),
        2.696326255,
        rel_tol=1e-5,
    )
    with pytest.raises(ValueError, match="urine_creatinine_mgdl"):
        fena(
            urine_sodium_meq=20.0,
            serum_creatinine_mgdl=1.0,
            serum_sodium_meq=140.0,
            urine_creatinine_mgdl=0.0,
        )
    ucr_rule = resolve_unit_conversion("urine_creatinine", "мкмоль/л")
    assert ucr_rule is not None and math.isclose(ucr_rule.scale or 0.0, 0.011312)


def test_medcalc_bench_spec_parity_for_8_new_calculators() -> None:
    """Verify formula parity on MedCalc-Bench-Verified metadata (no Patient Note text read)."""
    csv_path = Path("data/medcalc_bench_verified/test_data.csv")
    if not csv_path.exists():
        pytest.skip("MedCalc-Bench test_data.csv not present locally")

    def _conv(analyte: str, pair: list[object]) -> float:
        val = float(pair[0])  # type: ignore[arg-type]
        unit = str(pair[1])
        rule = resolve_unit_conversion(analyte, unit)
        assert rule is not None and rule.scale is not None, f"No rule for {analyte} {unit}"
        return val * rule.scale + rule.offset

    counts: dict[int, tuple[int, int]] = {}
    with csv_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cid = int(row["Calculator ID"])
            if cid not in {5, 11, 25, 26, 30, 40, 44, 56}:
                continue
            ent = ast.literal_eval(row["Relevant Entities"])
            lo, hi = float(row["Lower Limit"]), float(row["Upper Limit"])
            params: dict[str, float | int | bool | str]
            if cid == 5:
                params = {
                    "sbp": _conv("sbp", ent["Systolic Blood Pressure"]),
                    "dbp": _conv("dbp", ent["Diastolic Blood Pressure"]),
                }
            elif cid in {11, 56}:
                params = {
                    "qt_interval": _conv("qt_interval", ent["QT Interval"]),
                    "heart_rate": _conv("heart_rate", ent["Heart Rate or Pulse"]),
                }
            elif cid == 25:
                drinks = ent.get("Number of Alcoholic Drinks Per Week", 0)
                params = {
                    "age": _conv("age", ent["age"]),
                    "hypertension": bool(ent.get("Hypertension", False)),
                    "renal_disease": bool(
                        ent.get("Renal disease criteria for the HAS-BLED rule", False)
                    ),
                    "liver_disease": bool(
                        ent.get("Liver disease criteria for the HAS-BLED rule", False)
                    ),
                    "stroke_history": bool(ent.get("Stroke", False)),
                    "prior_bleeding": bool(
                        ent.get("Prior major bleeding or predisposition to bleeding", False)
                    ),
                    "labile_inr": bool(ent.get("Labile international normalized ratio", False)),
                    "medication_usage_bleeding": bool(
                        ent.get("Medication usage predisposing to bleeding", False)
                    ),
                    "alcohol_use": (int(drinks) >= 8)
                    if isinstance(drinks, (int, float))
                    else bool(drinks),
                }
            elif cid == 26:
                params = {
                    "sodium": _conv("sodium", ent["Sodium"]),
                    "glucose": _conv("glucose", ent["Glucose"]),
                }
            elif cid == 30:
                params = {
                    "sodium": _conv("sodium", ent["Sodium"]),
                    "glucose": _conv("glucose", ent["Glucose"]),
                    "bun": _conv("bun", ent["Blood Urea Nitrogen (BUN)"]),
                }
            elif cid == 40:
                params = {
                    "sodium": _conv("sodium", ent["Sodium"]),
                    "creatinine": _conv("creatinine", ent["creatinine"]),
                    "urine_sodium": _conv("urine_sodium", ent["Urine sodium"]),
                    "urine_creatinine": _conv("urine_creatinine", ent["Urine creatinine"]),
                }
            else:  # cid == 44
                params = {
                    "total_cholesterol": _conv("total_cholesterol", ent["Total cholesterol"]),
                    "hdl_cholesterol": _conv(
                        "hdl_cholesterol", ent["high-density lipoprotein cholesterol"]
                    ),
                    "triglycerides": _conv("triglycerides", ent["Triglycerides"]),
                }
            val, _ = compute_calculator(cid, params)
            passed, total = counts.get(cid, (0, 0))
            counts[cid] = (passed + (1 if lo <= float(val) <= hi else 0), total + 1)

    for cid, (passed, total) in sorted(counts.items()):
        assert total == 20
        if cid == 26:
            # Katz (+1.6) matches 19/20; 1 extreme (>1000 mg/dL) uses Hillier (+2.4) in MedCalc
            assert passed >= 19, f"ID=26 Katz parity {passed}/{total}"
        else:
            assert passed == 20, f"ID={cid} parity {passed}/{total}"
