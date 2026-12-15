"""Offline tests for M0/M1/M2/M3 ablation report aggregation and Markdown formatting."""

from __future__ import annotations

import json
from pathlib import Path

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
from paracelsus_harness.eval.dataset import BenchmarkCase
from paracelsus_harness.eval.report import (
    format_ablation_markdown,
    summarize_m0_jsonl,
    summarize_m123_jsonl,
)


def _bmi_eval_payload(
    weight_val: float,
    weight_unit: str,
    weight_quote: str,
    height_val: float,
    height_unit: str,
    height_quote: str,
    z_answer: float | None,
) -> str:
    return json.dumps(
        {
            "extraction_notes": "Admission vitals.",
            "parameters": {
                "weight": {
                    "status": "present",
                    "raw_quote": weight_quote,
                    "value": weight_val,
                    "unit": weight_unit,
                },
                "height": {
                    "status": "present",
                    "raw_quote": height_quote,
                    "value": height_val,
                    "unit": height_unit,
                },
            },
            "z_model_calculated_answer": z_answer,
        }
    )


def test_summarize_m123_and_m0_and_markdown(tmp_path: Path) -> None:
    note = "Patient weighs 80 kg and height is 1.80 m."
    case1 = BenchmarkCase(
        row_number=1,
        medcalc_id=6,
        calculator_id="bmi",
        calculator_name="Body Mass Index (BMI)",
        note_id="n1",
        question="Compute BMI.",
        patient_note=note,
        ground_truth=24.69136,
        lower_limit=23.45679,
        upper_limit=25.92593,
        relevant_entities={},
        note_sha256="abc",
    )
    case2 = BenchmarkCase(
        row_number=2,
        medcalc_id=6,
        calculator_id="bmi",
        calculator_name="Body Mass Index (BMI)",
        note_id="n2",
        question="Compute BMI.",
        patient_note=note,
        ground_truth=24.69136,
        lower_limit=23.45679,
        upper_limit=25.92593,
        relevant_entities={},
        note_sha256="def",
    )

    # Case 1: Turn 0 fails unit_not_in_quote, Turn 1 recovers -> M1 wrong, M2 ABSTAIN, M3 EXACT
    # Case 2: Turn 0 passes immediately -> M1 wrong (12.0), M2 EXACT, M3 EXACT
    adapter = ReplayAdapter(
        responses=[
            _bmi_eval_payload(80.0, "kg", "80 kg", 1.80, "cm", "1.80 m", 99.0),
            _bmi_eval_payload(80.0, "kg", "80 kg", 1.80, "m", "1.80 m", 99.0),
            _bmi_eval_payload(80.0, "kg", "80 kg", 1.80, "m", "1.80 m", 12.0),
        ]
    )
    engine = ParacelsusEngine(adapter, model_id="medgemma-2-E4B", max_repair_turns=2)

    m123_path = tmp_path / "m123.jsonl"
    for c in (case1, case2):
        out = engine.run_case(
            case_id=str(c.row_number),
            calculator_id=c.calculator_id,
            patient_note=c.patient_note or "",
            question=c.question,
            mode="eval",
        )
        append_trace_jsonl(out, m123_path)

    cases_by_id = {"1": case1, "2": case2}
    res = summarize_m123_jsonl(jsonl_path=m123_path, cases_by_id=cases_by_id)

    assert res["M1"].n_total == 2
    assert res["M1"].n_correct == 0
    assert res["M1"].n_false_answers == 2

    assert res["M2"].n_answered == 1
    assert res["M2"].n_correct == 1
    assert res["M2"].n_abstain == 1

    assert res["M3"].n_answered == 2
    assert res["M3"].n_correct == 2
    assert res["M3"].false_answer_rate == 0.0
    assert res["M3"].repair_recovered_correct == 1
    assert res["M3"].repair_regression_count == 0
    assert res["M3"].repair_net_effect == 1
    assert res["M3"].repair_transitions.abstain_to_correct == 1
    assert res["M3"].repair_transitions.abstain_to_false_answer == 0
    assert res["M3"].repair_regressions_by_calculator == {}

    m0_path = tmp_path / "m0.jsonl"
    m0_path.write_text(
        json.dumps({"case_id": "1", "parsed_answer": 24.7, "total_latency_ms": 100.0})
        + "\n"
        + json.dumps({"case_id": "2", "parsed_answer": None, "total_latency_ms": 120.0})
        + "\n",
        encoding="utf-8",
    )
    m0 = summarize_m0_jsonl(
        jsonl_path=m0_path,
        cases_by_id=cases_by_id,
        model_id="medgemma-2-E4B",
    )
    assert m0.n_correct == 1
    assert m0.m0_unparsed_pct == 50.0

    md = format_ablation_markdown([m0, res["M1"], res["M2"], res["M3"]])
    assert "| `medgemma-2-E4B` | **M3** |" in md
    assert "FDR (ans, 95% CI)" in md
    assert "+1 (1/-0)" in md
    assert "unparsed 50.0%" in md
    assert res["M2"].guard_version is not None
    assert res["M2"].missing_criterion_policy == "strict_clinical"
    assert res["M2"].gate_trigger_counts["gate1_grounding"] == 1

    from paracelsus_harness.eval.gate_ablation import run_offline_gate_ablation

    gate_report = run_offline_gate_ablation(jsonl_path=m123_path, cases_by_id=cases_by_id)
    assert gate_report.n_total == 2
    assert set(gate_report.stages.keys()) == {
        "M2_raw",
        "M2_convert",
        "M2_G1",
        "M2_G1_G2",
        "M2_full",
    }
    assert gate_report.stages["M2_full"].n_answered == 1
    assert gate_report.stages["M2_full"].n_correct == 1
    assert gate_report.gate_trigger_counts["gate1_grounding"] == 1


def test_m2_partial_not_counted_as_answered_under_strict_clinical(tmp_path: Path) -> None:
    """Under strict_clinical, Turn 0 passing with unmentioned_fields is PARTIAL (not ANSWERED)."""
    note = "A 70-year-old female with hypertension and atrial fibrillation."
    case = BenchmarkCase(
        row_number=101,
        medcalc_id=4,
        calculator_id="cha2ds2_vasc",
        calculator_name="CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk",
        note_id="n101",
        question="Compute CHA2DS2-VASc.",
        patient_note=note,
        ground_truth=3.0,
        lower_limit=3.0,
        upper_limit=3.0,
        relevant_entities={},
        note_sha256="ghi",
    )
    payload = json.dumps(
        {
            "extraction_notes": "Age 70, female, hypertension; other criteria not mentioned.",
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "70-year-old",
                    "value": 70,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                "chf": {"status": "not_mentioned"},
                "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
                "stroke_tia_te": {"status": "not_mentioned"},
                "vascular_disease": {"status": "not_mentioned"},
                "diabetes": {"status": "not_mentioned"},
            },
            "z_model_calculated_answer": 3.0,
        }
    )
    engine = ParacelsusEngine(
        ReplayAdapter(responses=[payload]), model_id="test-model", max_repair_turns=2
    )
    out = engine.run_case(
        case_id="101",
        calculator_id="cha2ds2_vasc",
        patient_note=note,
        question=case.question,
        missing_criterion_policy="strict_clinical",
        mode="eval",
    )
    assert out.outcome == "PARTIAL"
    assert out.calculated_answer is None
    assert out.provisional_answer == 3
    assert out.answer_bounds is not None
    assert out.answer_bounds.min == 3.0
    assert out.answer_bounds.max == 8.0
    assert out.unmentioned_fields

    m123_path = tmp_path / "strict_partial.jsonl"
    append_trace_jsonl(out, m123_path)

    res = summarize_m123_jsonl(jsonl_path=m123_path, cases_by_id={"101": case})
    assert res["M2"].n_answered == 0
    assert res["M2"].n_abstain == 1
    assert res["M2"].coverage == 0.0
    assert res["M3"].n_answered == 0
    assert res["M3"].n_abstain == 1

    from paracelsus_harness.eval.gate_ablation import run_offline_gate_ablation

    gate_report = run_offline_gate_ablation(jsonl_path=m123_path, cases_by_id={"101": case})
    assert gate_report.stages["M2_full"].n_answered == 0
    assert gate_report.stages["M2_G1_G2"].n_answered == 0
    assert gate_report.stages["M2_G1"].n_answered == 0
