"""Deterministic unit & guard integration tests for the 15 new v0.4.3 calculators."""

from __future__ import annotations

import json
import math

import pytest

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.engine import ParacelsusEngine


def _run_replay(calculator_id: str, note: str, parameters: dict[str, object]):
    adapter = ReplayAdapter(responses=[json.dumps({"parameters": parameters})])
    engine = ParacelsusEngine(adapter, model_id="replay/v043-test", max_repair_turns=0)
    return engine.run_case(
        case_id=f"test_{calculator_id}",
        calculator_id=calculator_id,
        patient_note=note,
    )


def test_batch1_formula_calculators_math() -> None:
    assert compute_calculator("shock_index", {"heart_rate": 120.0, "sbp": 100.0})[
        0
    ] == pytest.approx(1.2)
    assert compute_calculator("pao2_fio2", {"pao2": 90.0, "fio2": 0.45})[0] == pytest.approx(200.0)
    assert compute_calculator("mentzer_index", {"mcv": 65.0, "rbc": 5.5})[0] == pytest.approx(
        65.0 / 5.5
    )
    assert compute_calculator("fib_4", {"age": 55.0, "ast": 80.0, "alt": 64.0, "platelets": 150.0})[
        0
    ] == pytest.approx((55.0 * 80.0) / (150.0 * math.sqrt(64.0)))
    assert compute_calculator(
        "albumin_corrected_anion_gap",
        {"sodium": 140.0, "chloride": 100.0, "bicarbonate": 24.0, "albumin": 2.0},
    )[0] == pytest.approx(21.0)
    assert compute_calculator(
        "delta_gap", {"sodium": 140.0, "chloride": 100.0, "bicarbonate": 16.0}
    )[0] == pytest.approx(12.0)
    assert compute_calculator("parkland_burns", {"weight": 70.0, "tbsa": 30.0})[0] == pytest.approx(
        8400.0
    )
    # Holliday-Segar 4-2-1 boundaries
    assert compute_calculator("maintenance_fluids_421", {"weight": 8.0})[0] == pytest.approx(32.0)
    assert compute_calculator("maintenance_fluids_421", {"weight": 15.0})[0] == pytest.approx(50.0)
    assert compute_calculator("maintenance_fluids_421", {"weight": 75.0})[0] == pytest.approx(115.0)


def test_batch2_score_calculators_math_and_sex_thresholds() -> None:
    # SIRS: T>38, HR>90, RR<=20 but PaCO2<32, WBC normal but bands>10 -> 4/4
    assert (
        compute_calculator(
            "sirs",
            {
                "temperature": 38.5,
                "heart_rate": 105.0,
                "respiratory_rate": 18.0,
                "paco2": 29.0,
                "wbc": 9.0,
                "bands_percent": 12.0,
            },
        )[0]
        == 4
    )
    # qSOFA: RR>=22, SBP<=100, altered_mentation=True -> 3/3
    assert (
        compute_calculator(
            "qsofa", {"respiratory_rate": 24.0, "sbp": 95.0, "altered_mentation": True}
        )[0]
        == 3
    )
    # GCS: 4 + 5 + 6 = 15; 1 + 1 + 1 = 3
    assert (
        compute_calculator(
            "gcs", {"eye_opening": "4", "verbal_response": "5", "motor_response": "6"}
        )[0]
        == 15
    )
    assert (
        compute_calculator(
            "gcs", {"eye_opening": "1", "verbal_response": "1", "motor_response": "1"}
        )[0]
        == 3
    )
    # BISAP: BUN>25, age>60, pleural_effusion=True -> 3/5
    assert (
        compute_calculator(
            "bisap",
            {
                "bun": 30.0,
                "age": 65.0,
                "impaired_mental_status": False,
                "sirs_criteria_met": False,
                "pleural_effusion": True,
            },
        )[0]
        == 3
    )
    # ISTH DIC: plt 45 (+2), strong_increase (+3), pt 7 (+2), fib 80 (+1) -> 8/8
    assert (
        compute_calculator(
            "isth_dic",
            {
                "platelets": 45.0,
                "fibrin_marker_elevation": "strong_increase",
                "pt_prolongation": 7.0,
                "fibrinogen": 80.0,
            },
        )[0]
        == 8
    )
    # Child-Pugh: bili 2.5 (+2), alb 3.0 (+2), inr 2.0 (+2), mild_mod (+2), grade_1_2 (+2) -> 10
    assert (
        compute_calculator(
            "child_pugh",
            {
                "bilirubin": 2.5,
                "albumin": 3.0,
                "inr": 2.0,
                "ascites": "mild_moderate",
                "encephalopathy": "grade_1_2",
            },
        )[0]
        == 10
    )
    # Glasgow-Blatchford sex-specific hemoglobin thresholds
    base_gbs = {
        "bun": 15.0,
        "sbp": 120.0,
        "heart_rate": 80.0,
        "melena": False,
        "syncope": False,
        "hepatic_disease": False,
        "cardiac_failure": False,
    }
    # Hgb 12.5: Male (+1), Female (0)
    assert (
        compute_calculator("glasgow_blatchford", {**base_gbs, "sex": "Male", "hemoglobin": 12.5})[0]
        == 1
    )
    assert (
        compute_calculator("glasgow_blatchford", {**base_gbs, "sex": "Female", "hemoglobin": 12.5})[
            0
        ]
        == 0
    )
    # Hgb 11.0: Male (+3), Female (+1)
    assert (
        compute_calculator("glasgow_blatchford", {**base_gbs, "sex": "Male", "hemoglobin": 11.0})[0]
        == 3
    )
    assert (
        compute_calculator("glasgow_blatchford", {**base_gbs, "sex": "Female", "hemoglobin": 11.0})[
            0
        ]
        == 1
    )
    # Hgb 9.5: both (+6)
    assert (
        compute_calculator("glasgow_blatchford", {**base_gbs, "sex": "Male", "hemoglobin": 9.5})[0]
        == 6
    )
    assert (
        compute_calculator("glasgow_blatchford", {**base_gbs, "sex": "Female", "hemoglobin": 9.5})[
            0
        ]
        == 6
    )


def test_maintenance_fluids_421_pediatric_weight_all_ages_gate3() -> None:
    """Pediatric note without explicit age and weight 8 kg must pass Gate 3 under all_ages."""
    out = _run_replay(
        "maintenance_fluids_421",
        "Patient weighs 8 kg and requires maintenance IV fluids.",
        {"weight": {"status": "present", "raw_quote": "weighs 8 kg", "value": 8.0, "unit": "kg"}},
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == pytest.approx(32.0)


def test_unit_conversions_end_to_end() -> None:
    # PaO2 in kPa (12 kPa * 7.50062 = 90.00744 mmHg) + FiO2 in % (50% -> 0.5) => ~180.01
    out_pf = _run_replay(
        "pao2_fio2",
        "ABG shows PaO2 12 kPa on FiO2 50%.",
        {
            "pao2": {"status": "present", "raw_quote": "PaO2 12 kPa", "value": 12.0, "unit": "kPa"},
            "fio2": {"status": "present", "raw_quote": "FiO2 50%", "value": 50.0, "unit": "%"},
        },
    )
    assert out_pf.outcome == "ANSWERED"
    assert out_pf.calculated_answer == pytest.approx((12.0 * 7.50062) / 0.5, rel=1e-4)

    # SIRS with °F temperature, /uL WBC, and optional paco2/bands_percent not_mentioned
    out_sirs = _run_replay(
        "sirs",
        "Temp 101.3 °F, HR 102 bpm, RR 24 /min, WBC 15000 /uL.",
        {
            "temperature": {
                "status": "present",
                "raw_quote": "Temp 101.3 °F",
                "value": 101.3,
                "unit": "degF",
            },
            "heart_rate": {
                "status": "present",
                "raw_quote": "HR 102 bpm",
                "value": 102.0,
                "unit": "bpm",
            },
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "RR 24 /min",
                "value": 24.0,
                "unit": "/min",
            },
            "paco2": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
            "wbc": {
                "status": "present",
                "raw_quote": "WBC 15000 /uL",
                "value": 15000.0,
                "unit": "/uL",
            },
            "bands_percent": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
        },
    )
    assert out_sirs.outcome == "ANSWERED"
    assert out_sirs.calculated_answer == 4

    # ISTH DIC: fibrinogen 0.8 g/L -> 80 mg/dL (+1), platelets 45000 /uL -> 45 (+2)
    out_dic = _run_replay(
        "isth_dic",
        (
            "Platelets 45000 /uL, D-dimer markedly elevated, "
            "PT prolongation 4 sec, fibrinogen 0.8 g/L."
        ),
        {
            "platelets": {
                "status": "present",
                "raw_quote": "Platelets 45000 /uL",
                "value": 45000.0,
                "unit": "/uL",
            },
            "fibrin_marker_elevation": {
                "status": "present",
                "raw_quotes": ["D-dimer markedly elevated"],
                "rationale": "Markedly elevated D-dimer indicates strong increase.",
                "value": "strong_increase",
            },
            "pt_prolongation": {
                "status": "present",
                "raw_quote": "PT prolongation 4 sec",
                "value": 4.0,
                "unit": "sec",
            },
            "fibrinogen": {
                "status": "present",
                "raw_quote": "fibrinogen 0.8 g/L",
                "value": 0.8,
                "unit": "g/L",
            },
        },
    )
    assert out_dic.outcome == "ANSWERED"
    assert out_dic.calculated_answer == 7


def test_partial_bounds_for_gcs_and_child_pugh() -> None:
    # GCS with verbal_response not_mentioned: eye=4, motor=6 -> [11, 15]
    out_gcs = _run_replay(
        "gcs",
        "Patient opens eyes spontaneously and obeys commands; verbal exam not documented.",
        {
            "eye_opening": {
                "status": "present",
                "raw_quote": "opens eyes spontaneously",
                "value": "4",
            },
            "verbal_response": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "motor_response": {"status": "present", "raw_quote": "obeys commands", "value": "6"},
        },
    )
    assert out_gcs.outcome == "PARTIAL"
    assert out_gcs.answer_bounds is not None
    assert out_gcs.answer_bounds.min == 11.0
    assert out_gcs.answer_bounds.max == 15.0

    # Child-Pugh with ascites & enceph not_mentioned: bili=1.2, alb=4.0, inr=1.1 -> [5, 9]
    out_cp = _run_replay(
        "child_pugh",
        "Labs: total bilirubin 1.2 mg/dL, albumin 4.0 g/dL, INR 1.1.",
        {
            "bilirubin": {
                "status": "present",
                "raw_quote": "bilirubin 1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
            "albumin": {
                "status": "present",
                "raw_quote": "albumin 4.0 g/dL",
                "value": 4.0,
                "unit": "g/dL",
            },
            "inr": {
                "status": "present",
                "raw_quote": "INR 1.1",
                "value": 1.1,
                "unit": "dimensionless",
            },
            "ascites": {
                "status": "not_mentioned",
                "raw_quotes": [],
                "rationale": "Not mentioned.",
                "value": None,
            },
            "encephalopathy": {
                "status": "not_mentioned",
                "raw_quotes": [],
                "rationale": "Not mentioned.",
                "value": None,
            },
        },
    )
    assert out_cp.outcome == "PARTIAL"
    assert out_cp.answer_bounds is not None
    assert out_cp.answer_bounds.min == 5.0
    assert out_cp.answer_bounds.max == 9.0


def test_abstain_on_impossible_values() -> None:
    out_fio2 = _run_replay(
        "pao2_fio2",
        "PaO2 90 mmHg on FiO2 150%.",
        {
            "pao2": {
                "status": "present",
                "raw_quote": "PaO2 90 mmHg",
                "value": 90.0,
                "unit": "mmHg",
            },
            "fio2": {
                "status": "present",
                "raw_quote": "FiO2 150%",
                "value": 150.0,
                "unit": "%",
            },
        },
    )
    assert out_fio2.outcome == "ABSTAIN"
    assert any(
        v.code == "hard_impossible_bound" and v.field_name == "fio2"
        for v in out_fio2.turns[0].guard_result.violations
    )

    out_tbsa = _run_replay(
        "parkland_burns",
        "Weight 70 kg, TBSA 120%.",
        {
            "weight": {
                "status": "present",
                "raw_quote": "Weight 70 kg",
                "value": 70.0,
                "unit": "kg",
            },
            "tbsa": {"status": "present", "raw_quote": "TBSA 120%", "value": 120.0, "unit": "%"},
        },
    )
    assert out_tbsa.outcome == "ABSTAIN"
    assert any(
        v.code == "hard_impossible_bound" and v.field_name == "tbsa"
        for v in out_tbsa.turns[0].guard_result.violations
    )
