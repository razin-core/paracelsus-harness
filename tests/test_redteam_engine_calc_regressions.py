"""Red-team Engine, Resume & Calculator regression tests (PR10-FP-1, RT-08, RT-10, RT-16, RT-17)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.nephrology import cockcroft_gault_crcl
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.models import EngineOutput, MissingCriterionPolicy
from paracelsus_harness.ui.server import create_app


def _run(
    calc: str,
    note: str,
    params: dict[str, Any],
    *,
    policy: MissingCriterionPolicy = "strict_clinical",
    case_id: str = "rt-b",
) -> EngineOutput:
    adapter = ReplayAdapter(responses=[json.dumps({"parameters": params})])
    engine = ParacelsusEngine(adapter, model_id="audit", max_repair_turns=0)
    return engine.run_case(
        case_id=case_id,
        calculator_id=calc,
        patient_note=note,
        missing_criterion_policy=policy,
    )


def _v_codes(out: EngineOutput) -> list[str]:
    return [v.code for v in out.turns[-1].guard_result.violations]


# ---------------------------------------------------------------------------
# PR10-FP-1: Symptom durations & 'грудній клітці' must not trigger pediatric
# ---------------------------------------------------------------------------


def test_pr10_fp1_adult_cyrillic_durations_and_chest_pain_pass() -> None:
    o_qsofa = _run(
        "qsofa",
        "Кашель 3 дні, ЧД 24/хв, АТ 95/60 мм рт. ст., у свідомості (GCS 15).",
        {
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "ЧД 24/хв",
                "value": 24,
                "unit": "/хв",
            },
            "sbp": {
                "status": "present",
                "raw_quote": "АТ 95/60 мм рт. ст.",
                "value": 95,
                "unit": "мм рт. ст.",
            },
            "altered_mentation": {
                "status": "absent",
                "raw_quote": "GCS 15",
                "value": False,
            },
        },
    )
    assert o_qsofa.outcome == "ANSWERED"
    assert o_qsofa.calculated_answer == 2.0
    assert _v_codes(o_qsofa) == []

    o_shock = _run(
        "shock_index",
        "Біль у грудній клітці 2 год., ЧСС 110 уд/хв, АТ 85/55 мм рт. ст.",
        {
            "heart_rate": {
                "status": "present",
                "raw_quote": "ЧСС 110 уд/хв",
                "value": 110,
                "unit": "уд/хв",
            },
            "sbp": {
                "status": "present",
                "raw_quote": "АТ 85/55 мм рт. ст.",
                "value": 85,
                "unit": "мм рт. ст.",
            },
        },
    )
    assert o_shock.outcome == "ANSWERED"
    assert o_shock.calculated_answer == pytest.approx(110.0 / 85.0, rel=1e-3)
    assert _v_codes(o_shock) == []

    o_wells = _run(
        "wells_pe",
        "Операція 2 тижні тому, ЧСС 110 уд/хв, ТЕЛА найбільш імовірна.",
        {
            "clinical_dvt_signs": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "pe_most_likely": {
                "status": "present",
                "raw_quotes": ["ТЕЛА найбільш імовірна"],
                "rationale": "most likely",
                "value": True,
            },
            "heart_rate": {
                "status": "present",
                "raw_quote": "ЧСС 110 уд/хв",
                "value": 110,
                "unit": "уд/хв",
            },
            "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "surgery_4w": {
                "status": "present",
                "raw_quote": "Операція 2 тижні тому",
                "value": True,
            },
            "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hemoptysis": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_wells.outcome == "ANSWERED"
    assert _v_codes(o_wells) == []


@pytest.mark.parametrize(
    "note",
    [
        "Хлопчик віком 10 днів, ЧД 36/хв, АТ 80/50 мм рт. ст., GCS 15.",
        "24 години життя, ЧД 40/хв, АТ 75/45 мм рт. ст., GCS 15.",
    ],
)
def test_pr10_fp1_true_pediatric_subyear_still_blocked(note: str) -> None:
    rr_q = "ЧД 36/хв" if "36" in note else "ЧД 40/хв"
    rr_v = 36 if "36" in note else 40
    bp_q = "АТ 80/50 мм рт. ст." if "80/50" in note else "АТ 75/45 мм рт. ст."
    sbp_v = 80 if "80/50" in note else 75
    out = _run(
        "qsofa",
        note,
        {
            "respiratory_rate": {
                "status": "present",
                "raw_quote": rr_q,
                "value": rr_v,
                "unit": "/хв",
            },
            "sbp": {"status": "present", "raw_quote": bp_q, "value": sbp_v, "unit": "мм рт. ст."},
            "altered_mentation": {
                "status": "absent",
                "raw_quote": "GCS 15",
                "value": False,
            },
        },
    )
    assert out.outcome == "ABSTAIN"
    assert "population_mismatch_strict" in _v_codes(out)


# ---------------------------------------------------------------------------
# RT-08: IEEE-754 NaN / +Inf / -Inf rejected in resume & HTTP /api/resume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_rt08_non_finite_operator_inputs_blocked_in_engine(bad_val: float) -> None:
    eng = ParacelsusEngine(ReplayAdapter(responses=[]), model_id="audit", max_repair_turns=0)

    prev_cha = _run(
        "cha2ds2_vasc",
        "male with htn.",
        {
            "age": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "present", "raw_quote": "htn", "value": True},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    res_cha = eng.resume_with_operator_inputs(
        prev_cha, {"age": {"value": bad_val, "unit": "years"}}
    )
    assert res_cha.outcome == "ABSTAIN"
    assert "hard_impossible_bound" in _v_codes(res_cha)

    prev_meld = _run(
        "meld_na_2016",
        "Bilirubin 1.5 mg/dL, INR 1.3, Na 136 mEq/L, no dialysis.",
        {
            "creatinine": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
            "bilirubin": {
                "status": "present",
                "raw_quote": "Bilirubin 1.5 mg/dL",
                "value": 1.5,
                "unit": "mg/dL",
            },
            "inr": {"status": "present", "raw_quote": "INR 1.3", "value": 1.3, "unit": "ratio"},
            "sodium": {
                "status": "present",
                "raw_quote": "Na 136 mEq/L",
                "value": 136,
                "unit": "mEq/L",
            },
            "dialysis_twice_past_week": {
                "status": "absent",
                "raw_quote": "no dialysis",
                "value": False,
            },
            "cvvhd_24h_past_week": {
                "status": "absent",
                "raw_quote": "no dialysis",
                "value": False,
            },
        },
    )
    res_meld = eng.resume_with_operator_inputs(
        prev_meld, {"creatinine": {"value": bad_val, "unit": "mg/dL"}}
    )
    assert res_meld.outcome == "ABSTAIN"

    prev_bmi = _run(
        "bmi",
        "height 175 cm.",
        {
            "weight": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
            "height": {
                "status": "present",
                "raw_quote": "height 175 cm",
                "value": 175,
                "unit": "cm",
            },
        },
    )
    res_bmi = eng.resume_with_operator_inputs(
        prev_bmi, {"weight": {"value": bad_val, "unit": "kg"}}
    )
    assert res_bmi.outcome == "ABSTAIN"


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_rt08_http_post_resume_rejects_non_finite_json(token: str) -> None:
    prev_bmi = _run(
        "bmi",
        "height 175 cm.",
        {
            "weight": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
            "height": {
                "status": "present",
                "raw_quote": "height 175 cm",
                "value": 175,
                "unit": "cm",
            },
        },
    )
    with tempfile.TemporaryDirectory() as td:
        client = TestClient(create_app(runs_dir=Path(td) / "r", data_dir=Path(td) / "d"))
        body = (
            '{"previous_output": '
            + prev_bmi.model_dump_json()
            + ', "operator_inputs": {"weight": {"value": '
            + token
            + ', "unit": "kg"}}}'
        )
        resp = client.post(
            "/api/resume",
            content=body,
            headers={"Content-Type": "application/json", "Host": "localhost"},
        )
    assert resp.status_code in {400, 422}


# ---------------------------------------------------------------------------
# RT-10: Negative Cockcroft-Gault CrCl blocked; short stature 148 cm still passes
# ---------------------------------------------------------------------------


def test_rt10_cockcroft_gault_negative_ibw_blocked_and_short_stature_passes() -> None:
    o_bad = _run(
        "cockcroft_gault_crcl",
        "50 yo Female with achondroplasia, weight 22 kg, height 95 cm, serum creatinine 1.0 mg/dL.",
        {
            "sex": {"status": "present", "raw_quote": "Female", "value": "Female"},
            "age": {"status": "present", "raw_quote": "50 yo", "value": 50, "unit": "yo"},
            "weight": {"status": "present", "raw_quote": "weight 22 kg", "value": 22, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "height 95 cm", "value": 95, "unit": "cm"},
            "creatinine": {
                "status": "present",
                "raw_quote": "creatinine 1.0 mg/dL",
                "value": 1.0,
                "unit": "mg/dL",
            },
        },
    )
    assert o_bad.outcome == "ABSTAIN"
    assert "applicability_violation" in _v_codes(o_bad)

    with pytest.raises(ValueError, match="calc_weight must be positive"):
        cockcroft_gault_crcl(
            sex="Female",
            age_years=50.0,
            weight_kg=22.0,
            height_cm=95.0,
            creatinine_mgdl=1.0,
        )

    o_short_ok = _run(
        "cockcroft_gault_crcl",
        "70 yo Female, weight 52 kg, height 148 cm, serum creatinine 1.0 mg/dL.",
        {
            "sex": {"status": "present", "raw_quote": "Female", "value": "Female"},
            "age": {"status": "present", "raw_quote": "70 yo", "value": 70, "unit": "yo"},
            "weight": {"status": "present", "raw_quote": "weight 52 kg", "value": 52, "unit": "kg"},
            "height": {
                "status": "present",
                "raw_quote": "height 148 cm",
                "value": 148,
                "unit": "cm",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "creatinine 1.0 mg/dL",
                "value": 1.0,
                "unit": "mg/dL",
            },
        },
    )
    assert o_short_ok.outcome == "ANSWERED"
    assert o_short_ok.calculated_answer is not None and o_short_ok.calculated_answer > 0.0


# ---------------------------------------------------------------------------
# RT-16: resume_with_operator_inputs full state integrity (5 scenarios)
# ---------------------------------------------------------------------------


def test_rt16_resume_state_integrity_all_scenarios() -> None:
    eng = ParacelsusEngine(ReplayAdapter(responses=[]), model_id="audit", max_repair_turns=0)

    # 1. Fix DBP after sbp <= dbp cross-field violation (related_fields cleared)
    prev_bp = _run(
        "map",
        "SBP 95 mmHg, DBP 100 mmHg.",
        {
            "sbp": {"status": "present", "raw_quote": "SBP 95 mmHg", "value": 95, "unit": "mmHg"},
            "dbp": {"status": "present", "raw_quote": "DBP 100 mmHg", "value": 100, "unit": "mmHg"},
        },
    )
    assert prev_bp.outcome == "ABSTAIN"
    res_bp = eng.resume_with_operator_inputs(
        prev_bp, {"dbp": {"value": 60, "unit": "mmHg"}}, allow_overwrite_grounded=True
    )
    assert res_bp.outcome == "ANSWERED"
    assert res_bp.calculated_answer == pytest.approx((95.0 + 2.0 * 60.0) / 3.0, rel=1e-4)

    # 2 & 3. No duplicate flags on resume; stale hypotension_shock cleared when SBP corrected
    prev_q = _run(
        "qsofa",
        "65 yo male, RR 24/min, SBP 75 mmHg.",
        {
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "RR 24/min",
                "value": 24,
                "unit": "/min",
            },
            "sbp": {"status": "present", "raw_quote": "SBP 75 mmHg", "value": 75, "unit": "mmHg"},
            "altered_mentation": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
    )
    res_dup = eng.resume_with_operator_inputs(prev_q, {"altered_mentation": True})
    assert res_dup.outcome == "ANSWERED"
    assert [f.flag_code for f in res_dup.clinical_flags].count("hypotension_shock") == 1

    res_stale = eng.resume_with_operator_inputs(
        prev_q,
        {"sbp": {"value": 120, "unit": "mmHg"}, "altered_mentation": False},
        allow_overwrite_grounded=True,
    )
    assert res_stale.outcome == "ANSWERED"
    assert all(f.flag_code != "hypotension_shock" for f in res_stale.clinical_flags)

    # 4. Field with Gate-3 hard_impossible_bound can be fixed with allow_overwrite_grounded=False
    prev_g3 = _run(
        "bmi",
        "45 yo male, weight 70 kg, height 500 cm.",
        {
            "weight": {"status": "present", "raw_quote": "weight 70 kg", "value": 70, "unit": "kg"},
            "height": {
                "status": "present",
                "raw_quote": "height 500 cm",
                "value": 500,
                "unit": "cm",
            },
        },
    )
    assert prev_g3.outcome == "ABSTAIN"
    res_g3 = eng.resume_with_operator_inputs(
        prev_g3,
        {"height": {"value": 175, "unit": "cm"}},
        allow_overwrite_grounded=False,
    )
    assert res_g3.outcome == "ANSWERED"

    # 5. Adult age_profile preserved on resume without passing patient_note
    prev_adult_bmi = _run(
        "bmi",
        "45 yo male, height 175 cm.",
        {
            "weight": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
            "height": {
                "status": "present",
                "raw_quote": "height 175 cm",
                "value": 175,
                "unit": "cm",
            },
        },
    )
    assert prev_adult_bmi.turns[-1].guard_result.age_profile == "adult"
    res_impossible_wt = eng.resume_with_operator_inputs(
        prev_adult_bmi, {"weight": {"value": 10, "unit": "kg"}}
    )
    assert res_impossible_wt.outcome == "ABSTAIN"
    assert "hard_impossible_bound" in _v_codes(res_impossible_wt)


# ---------------------------------------------------------------------------
# RT-17: qtc_bazett & qtc_fridericia accept QT + RR without HR; block neither
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        ("qtc_bazett", 420.0 / (0.80**0.5)),
        ("qtc_fridericia", 420.0 / (0.80 ** (1.0 / 3.0))),
    ],
)
def test_rt17_qtc_qt_plus_rr_without_hr_passes(slug: str, expected: float) -> None:
    out = _run(
        slug,
        "ECG: QT interval 420 ms, RR interval 0.80 s.",
        {
            "qt_interval": {
                "status": "present",
                "raw_quote": "QT interval 420 ms",
                "value": 420,
                "unit": "ms",
            },
            "heart_rate": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
            "rr_interval": {
                "status": "present",
                "raw_quote": "RR interval 0.80 s",
                "value": 0.80,
                "unit": "s",
            },
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("slug", ["qtc_bazett", "qtc_fridericia"])
def test_rt17_qtc_both_hr_and_rr_missing_abstains_and_inconsistent_abstains(slug: str) -> None:
    o_missing = _run(
        slug,
        "ECG: QT interval 420 ms.",
        {
            "qt_interval": {
                "status": "present",
                "raw_quote": "QT interval 420 ms",
                "value": 420,
                "unit": "ms",
            },
            "heart_rate": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
            "rr_interval": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
        },
    )
    assert o_missing.outcome == "ABSTAIN"
    assert "missing_required" in _v_codes(o_missing)

    o_inconsistent = _run(
        slug,
        "ECG: QT interval 420 ms, HR 60 bpm, RR interval 0.50 s.",
        {
            "qt_interval": {
                "status": "present",
                "raw_quote": "QT interval 420 ms",
                "value": 420,
                "unit": "ms",
            },
            "heart_rate": {
                "status": "present",
                "raw_quote": "HR 60 bpm",
                "value": 60,
                "unit": "bpm",
            },
            "rr_interval": {
                "status": "present",
                "raw_quote": "RR interval 0.50 s",
                "value": 0.50,
                "unit": "s",
            },
        },
    )
    assert o_inconsistent.outcome == "ABSTAIN"
    assert "cross_field_inconsistency" in _v_codes(o_inconsistent)
