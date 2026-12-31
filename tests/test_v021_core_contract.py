"""Unit tests for v0.2.1 core contract (GUARD_VERSION 0.3.0, S-01..S-08.1, early-stop, presets)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from paracelsus_harness import GUARD_VERSION
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.base import CalculatorSpec, make_crit
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.cli import app
from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
from paracelsus_harness.eval.metrics import (
    CaseEvalRecord,
    compute_mcnemar_test,
    mcnemar_exact_pvalue,
)
from paracelsus_harness.eval.report import _reconstruct_effective_final_params
from paracelsus_harness.guards.anchors import check_analyte_anchor_detail
from paracelsus_harness.guards.grounding import run_grounding_guard
from paracelsus_harness.guards.negation import (
    has_explicit_negation_evidence,
    has_post_negation,
)
from paracelsus_harness.models import AnswerBounds


def test_guard_version_bumped_to_0_3_0() -> None:
    assert tuple(int(p) for p in GUARD_VERSION.split(".")) >= (0, 3, 0)


def test_repair_early_stop_on_repeated_field_code_pair() -> None:
    """Repeating the same (field_name, code) on Turn 1 exits immediately without Turn 2."""
    note = "Patient weighs 80 kg and height is 1.80 m."
    bad1 = json.dumps(
        {
            "extraction_notes": "Attempt 0",
            "parameters": {
                "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
                "height": {
                    "status": "present",
                    "raw_quote": "1.80 m",
                    "value": 1.80,
                    "unit": "cm",  # unit_not_in_quote
                },
            },
        }
    )
    bad2 = json.dumps(
        {
            "extraction_notes": "Attempt 1 still wrong unit on height (different value)",
            "parameters": {
                "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
                "height": {
                    "status": "present",
                    "raw_quote": "height is 1.80 m",
                    "value": 1.80,
                    "unit": "in",  # same (height, unit_not_in_quote) violation!
                },
            },
        }
    )
    good_never_reached = json.dumps(
        {
            "extraction_notes": "Attempt 2",
            "parameters": {
                "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
                "height": {"status": "present", "raw_quote": "1.80 m", "value": 1.80, "unit": "m"},
            },
        }
    )
    engine = ParacelsusEngine(
        ReplayAdapter(responses=[bad1, bad2, good_never_reached]),
        model_id="m",
        max_repair_turns=2,
    )
    out = engine.run_case(case_id="c_early", calculator_id="bmi", patient_note=note)
    assert out.outcome == "ABSTAIN"
    assert len(out.turns) == 2  # Turn 0 + Turn 1, exited before Turn 2!
    assert out.turns[1].repair_feedback_sent is None


def test_s05_partial_bounds_k_le_8_and_k_gt_8() -> None:
    """S-05: PARTIAL sets calculated_answer=None, provisional_answer, and bounds when k<=8."""
    # k = 9 unmentioned booleans in wells_dvt -> answer_bounds must be None
    note = "60 yo male with active cancer. Alternative diagnosis is less likely than DVT."
    payload = json.dumps(
        {
            "extraction_notes": "Only active_cancer and alternative_dx documented.",
            "parameters": {
                "active_cancer": {"status": "present", "raw_quote": "active cancer", "value": True},
                "paralysis_paresis_plaster": {"status": "not_mentioned"},
                "localized_tenderness": {"status": "not_mentioned"},
                "entire_leg_swollen": {"status": "not_mentioned"},
                "calf_swelling_gt_3cm": {"status": "not_mentioned"},
                "pitting_edema_symptomatic_leg": {"status": "not_mentioned"},
                "collateral_superficial_veins": {"status": "not_mentioned"},
                "prior_dvt": {"status": "not_mentioned"},
                "bedridden_gt_3d": {"status": "not_mentioned"},
                "major_surgery_12w": {"status": "not_mentioned"},
                "alternative_dx_as_likely": {
                    "status": "absent",
                    "raw_quotes": ["Alternative diagnosis is less likely than DVT"],
                    "rationale": "DVT more likely.",
                    "value": False,
                },
            },
        }
    )
    engine = ParacelsusEngine(ReplayAdapter(responses=[payload]), model_id="m")
    out = engine.run_case(
        case_id="c_k9",
        calculator_id="wells_dvt",
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )
    assert out.outcome == "PARTIAL"
    assert out.calculated_answer is None
    assert out.provisional_answer == 1
    assert len(out.unmentioned_fields) == 9
    assert out.answer_bounds == AnswerBounds(min=1.0, max=9.0)

    # Resume 2 fields -> k=7 (<=8) -> answer_bounds populated!
    resumed = engine.resume_with_operator_inputs(
        out,
        {"paralysis_paresis_plaster": False, "localized_tenderness": True},
    )
    assert resumed.outcome == "PARTIAL"
    assert resumed.calculated_answer is None
    assert resumed.provisional_answer == 2
    assert resumed.answer_bounds == AnswerBounds(min=2.0, max=8.0)


def _bp_curb_payload(sbp: float, dbp: float, note: str) -> str:
    return json.dumps(
        {
            "extraction_notes": note,
            "parameters": {
                "confusion": {"status": "absent", "raw_quote": "alert", "value": False},
                "bun": {
                    "status": "present",
                    "raw_quote": "BUN 22 mg/dL",
                    "value": 22,
                    "unit": "mg/dL",
                },
                "respiratory_rate": {
                    "status": "present",
                    "raw_quote": "RR 20 breaths/min",
                    "value": 20,
                    "unit": "breaths/min",
                },
                "sbp": {
                    "status": "present",
                    "raw_quote": "BP 120/70 mmHg",
                    "value": sbp,
                    "unit": "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "BP 120/70 mmHg",
                    "value": dbp,
                    "unit": "mmHg",
                },
                "age": {
                    "status": "present",
                    "raw_quote": "70-year-old",
                    "value": 70,
                    "unit": "years",
                },
            },
        }
    )


def test_s06_cross_field_related_fields_unfreezes_dbp() -> None:
    """S-06: sbp <= dbp sets related_fields=['dbp'] so dbp is NOT frozen during repair."""
    note = "70-year-old male, alert, BUN 22 mg/dL, RR 20 breaths/min, BP 120/70 mmHg."
    # Turn 0 swaps SBP/DBP -> physiology_guard fires on sbp with related_fields=['dbp']
    t0 = _bp_curb_payload(70, 120, "Swapped BP.")
    # Turn 1 fixes BOTH sbp=120 and dbp=70 -> must NOT be blocked by Partial Freeze on dbp!
    t1 = _bp_curb_payload(120, 70, "Fixed BP.")
    engine = ParacelsusEngine(ReplayAdapter(responses=[t0, t1]), model_id="m", max_repair_turns=2)
    out = engine.run_case(case_id="c_s06", calculator_id="curb_65", patient_note=note)
    assert out.turns[0].guard_result.violations[0].related_fields == ["dbp"]
    assert out.outcome == "ANSWERED"
    assert out.turns[1].frozen_field_overwrites_blocked == 0
    assert out.calculated_answer == 2  # BUN>19 + age>=65


def test_s08_1_operator_numeric_requires_explicit_unit_unless_canonical_flag() -> None:
    """S-08.1: bare numeric operator input raises ValueError unless assume_canonical_units=True."""
    note = "Patient weighs 80 kg."
    missing_ht = json.dumps(
        {
            "extraction_notes": "Height missing.",
            "parameters": {
                "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
                "height": {"status": "not_mentioned"},
            },
        }
    )
    engine = ParacelsusEngine(
        ReplayAdapter(responses=[missing_ht]), model_id="m", max_repair_turns=0
    )
    abstain_out = engine.run_case(case_id="c_s08", calculator_id="bmi", patient_note=note)
    assert abstain_out.outcome == "ABSTAIN"

    with pytest.raises(ValueError, match="Bare numeric operator input"):
        engine.resume_with_operator_inputs(abstain_out, {"height": 180.0})

    with pytest.raises(ValueError, match="requires an explicit 'unit'"):
        engine.resume_with_operator_inputs(abstain_out, {"height": {"value": 180.0}})

    # Explicit unit dict works and converts m -> cm
    ok_dict = engine.resume_with_operator_inputs(
        abstain_out, {"height": {"value": 1.80, "unit": "m"}}
    )
    assert ok_dict.outcome == "ANSWERED"
    assert ok_dict.calculated_answer is not None
    assert math.isclose(float(ok_dict.calculated_answer), 80.0 / (1.8**2), rel_tol=1e-5)

    # Explicit assume_canonical_units=True accepts bare number
    ok_bare = engine.resume_with_operator_inputs(
        abstain_out, {"height": 180.0}, assume_canonical_units=True
    )
    assert ok_bare.outcome == "ANSWERED"
    assert ok_bare.calculated_answer is not None
    assert math.isclose(float(ok_bare.calculated_answer), 80.0 / (1.8**2), rel_tol=1e-5)


def test_s03_anchor_after_number_and_post_negation_clause_and_vacuous_rate() -> None:
    """S-03: no anchor across another number/clause, clause-scoped post_negation, vacuous flag."""
    note = "0.8 mg/dl bilirubin, creatinine 1.2 mg/dl."
    # Citing 0.8 as creatinine must FAIL even though 'creatinine' appears later in quote
    passed, vacuous = check_analyte_anchor_detail(
        note, 0, len(note), "creatinine", 0.8
    )
    assert passed is False
    assert vacuous is False

    # Legitimate post-number anchor without intervening number/clause passes non-vacuously
    note2 = "1.2 mg/dl creatinine"
    passed2, vacuous2 = check_analyte_anchor_detail(note2, 0, len(note2), "creatinine", 1.2)
    assert passed2 is True
    assert vacuous2 is False

    # Vacuous pass when no anchor exists anywhere
    note3 = "lab value 1.2 mg/dl"
    passed3, vacuous3 = check_analyte_anchor_detail(note3, 0, len(note3), "creatinine", 1.2)
    assert passed3 is True
    assert vacuous3 is True

    # Post-negation restricted to current clause
    assert has_post_negation(", diabetes, ana negative.") is False
    assert has_post_negation(" ruled out, diabetes present.") is True


def test_s01_and_s02_behavior() -> None:
    """S-01 rejects generic standalone normal/not; S-02 emits non-blocking warning flag."""
    assert has_explicit_negation_evidence("", "normal vitals", "") is False
    assert has_explicit_negation_evidence("", "not", "") is False
    assert has_explicit_negation_evidence("no ", "hypertension", "") is True

    # S-02 warning-only flag on custom spec with anchor_terms
    custom_spec = CalculatorSpec(
        slug="test_s02",
        medcalc_id=0,
        display_name="Test S-02",
        category="score",
        adult_validated=True,
        age_group_default="adult",
        fields=(
            make_crit(
                "hypertension",
                "Hypertension history.",
                anchor_terms=("hypertension", "htn"),
            ),
        ),
    )
    g1 = run_grounding_guard(
        custom_spec,
        "Patient takes lisinopril daily.",
        {"hypertension": {"status": "present", "raw_quote": "lisinopril daily", "value": True}},
    )
    assert g1.passed is True  # Warning-only, NOT fail-closed!
    assert any(f.flag_code == "boolean_anchor_unverified" for f in g1.clinical_flags)


def test_s07_mcnemar_and_effective_params_reconstruction() -> None:
    assert mcnemar_exact_pvalue(0, 0) == 1.0
    assert math.isclose(mcnemar_exact_pvalue(10, 0), 2.0 / 1024.0, rel_tol=1e-9)

    recs_a = [
        CaseEvalRecord("1", True, True, True, 10, 1, 10),
        CaseEvalRecord("2", True, False, True, 10, 1, 10),
        CaseEvalRecord("3", True, True, True, 10, 1, 10),
    ]
    recs_b = [
        CaseEvalRecord("1", True, True, True, 10, 1, 10),
        CaseEvalRecord("2", True, True, True, 10, 1, 10),
        CaseEvalRecord("3", True, False, True, 10, 1, 10),
    ]
    mc = compute_mcnemar_test(recs_a, recs_b)
    assert mc.b_only_a_correct == 1
    assert mc.c_only_b_correct == 1
    assert mc.n_paired == 3
    assert mc.p_value == 1.0

    # Verify _reconstruct_effective_final_params respects Partial Freeze
    note = "Patient weighs 80 kg and height is 1.80 m."
    t0 = json.dumps(
        {
            "extraction_notes": "t0",
            "parameters": {
                "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
                "height": {"status": "present", "raw_quote": "1.80 m", "value": 1.80, "unit": "cm"},
            },
        }
    )
    t1 = json.dumps(
        {
            "extraction_notes": "t1 tries to mutate frozen weight",
            "parameters": {
                "weight": {"status": "not_mentioned"},
                "height": {"status": "present", "raw_quote": "1.80 m", "value": 1.80, "unit": "m"},
            },
        }
    )
    out = ParacelsusEngine(ReplayAdapter(responses=[t0, t1]), model_id="m").run_case(
        case_id="c_eff", calculator_id="bmi", patient_note=note
    )
    eff = _reconstruct_effective_final_params(out)
    assert eff["weight"]["status"] == "present"  # Frozen from Turn 0, NOT Turn 1's not_mentioned!
    assert eff["height"]["unit"] == "m"


def test_cli_preset_validation(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app,
        ["run", "-c", "bmi", "--note", "80 kg, 180 cm", "--preset", "invalid_preset"],
    )
    assert res.exit_code == 2
    assert "invalid --preset" in res.output

    # Verify --preset safety accepted by eval --report path
    note = "Patient weighs 80 kg and height is 1.80 m."
    p = json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
                "height": {"status": "present", "raw_quote": "1.80 m", "value": 1.80, "unit": "m"},
            },
        }
    )
    out = ParacelsusEngine(ReplayAdapter(responses=[p]), model_id="m").run_case(
        case_id="1", calculator_id="bmi", patient_note=note
    )
    trace = tmp_path / "t.jsonl"
    append_trace_jsonl(out, trace)
    res2 = CliRunner().invoke(
        app, ["eval", "--preset", "safety", "--external-ood", "--report", str(trace)]
    )
    assert res2.exit_code == 0

    # Ensure get_calculator_spec still works
    assert get_calculator_spec("bmi").slug == "bmi"


def test_clinical_judgment_delegates_to_operator_partial_and_resumes() -> None:
    # 1. wells_pe missing objective heart_rate -> ABSTAIN even when pe_most_likely not_mentioned
    p_no_hr = json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "clinical_dvt_signs": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "pe_most_likely": {
                    "status": "not_mentioned",
                    "raw_quotes": [],
                    "rationale": "",
                    "value": None,
                },
                "heart_rate": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                    "unit": None,
                },
                "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "surgery_4w": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "prior_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "hemoptysis": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
            },
        }
    )
    out_abstain = ParacelsusEngine(
        ReplayAdapter(responses=[p_no_hr, p_no_hr]), model_id="m"
    ).run_case(
        case_id="pe_no_hr",
        calculator_id="wells_pe",
        patient_note="Patient presented with dyspnea.",
        missing_criterion_policy="strict_clinical",
    )
    assert out_abstain.outcome == "ABSTAIN"

    # 2. wells_pe with heart_rate=110 and pe_most_likely=not_mentioned -> PARTIAL + resume
    p_pe_partial = json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "clinical_dvt_signs": {
                    "status": "absent",
                    "raw_quote": "no signs of DVT",
                    "value": False,
                },
                "pe_most_likely": {
                    "status": "not_mentioned",
                    "raw_quotes": [],
                    "rationale": "",
                    "value": None,
                },
                "heart_rate": {
                    "status": "present",
                    "raw_quote": "HR 110 bpm",
                    "value": 110.0,
                    "unit": "bpm",
                },
                "immobilization_3d": {
                    "status": "absent",
                    "raw_quote": "no immobilization",
                    "value": False,
                },
                "surgery_4w": {"status": "absent", "raw_quote": "no surgery", "value": False},
                "prior_pe": {"status": "absent", "raw_quote": "no prior PE", "value": False},
                "prior_dvt": {"status": "absent", "raw_quote": "no prior DVT", "value": False},
                "hemoptysis": {"status": "absent", "raw_quote": "no hemoptysis", "value": False},
                "malignancy": {"status": "absent", "raw_quote": "no malignancy", "value": False},
            },
        }
    )
    note_pe = (
        "HR 110 bpm. No signs of DVT, no immobilization, no surgery, "
        "no prior PE, no prior DVT, no hemoptysis, no malignancy."
    )
    eng_pe = ParacelsusEngine(ReplayAdapter(responses=[p_pe_partial]), model_id="m")
    out_pe = eng_pe.run_case(
        case_id="pe_part",
        calculator_id="wells_pe",
        patient_note=note_pe,
        missing_criterion_policy="strict_clinical",
    )
    assert out_pe.outcome == "PARTIAL"
    assert out_pe.calculated_answer is None
    assert out_pe.provisional_answer is None
    assert out_pe.answer_bounds == AnswerBounds(min=1.5, max=4.5)
    resumed_pe = eng_pe.resume_with_operator_inputs(out_pe, {"pe_most_likely": True})
    assert resumed_pe.outcome == "ANSWERED"
    assert resumed_pe.calculated_answer == 4.5

    # 3. heart_score with age=66 and missing all 3 clinical_judgment -> PARTIAL + bounds + resume
    p_heart = json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "suspicion_history": {
                    "status": "not_mentioned",
                    "raw_quotes": [],
                    "rationale": "",
                    "value": None,
                },
                "ecg": {
                    "status": "not_mentioned",
                    "raw_quotes": [],
                    "rationale": "",
                    "value": None,
                },
                "age": {
                    "status": "present",
                    "raw_quote": "66-year-old",
                    "value": 66.0,
                    "unit": "years",
                },
                "initial_troponin": {
                    "status": "not_mentioned",
                    "raw_quotes": [],
                    "rationale": "",
                    "value": None,
                },
                "atherosclerotic_disease": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                },
                "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
                "hypercholesterolemia": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                },
                "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "obesity": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "smoking": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "family_history_premature_cvd": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                },
            },
        }
    )
    eng_h = ParacelsusEngine(ReplayAdapter(responses=[p_heart]), model_id="m")
    out_h = eng_h.run_case(
        case_id="heart_part",
        calculator_id="heart_score",
        patient_note="A 66-year-old male with hypertension.",
        missing_criterion_policy="strict_clinical",
    )
    assert out_h.outcome == "PARTIAL"
    assert out_h.calculated_answer is None
    assert out_h.provisional_answer is None
    assert out_h.answer_bounds == AnswerBounds(min=3.0, max=10.0)
    resumed_h = eng_h.resume_with_operator_inputs(
        out_h,
        {
            "suspicion_history": "Moderately suspicious",
            "ecg": "Normal",
            "initial_troponin": "less than or equal to normal limit",
        },
    )
    assert resumed_h.outcome == "PARTIAL"
    assert resumed_h.answer_bounds == AnswerBounds(min=4.0, max=5.0)
