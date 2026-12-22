"""Integration tests for ParacelsusEngine, Targeted Repair, JSONL traces, and CLI (T015)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.cli import app
from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
from paracelsus_harness.models import EngineOutput

runner = CliRunner()


def _bmi_payload(weight_val: float | None, weight_unit: str | None, weight_quote: str | None,
                 height_val: float | None, height_unit: str | None, height_quote: str | None,
                 *, z_answer: float | None = None, include_z: bool = False) -> str:
    body: dict[str, object] = {
        "extraction_notes": "Admission anthropometry.",
        "parameters": {
            "weight": {
                "status": "present" if weight_quote is not None else "not_mentioned",
                "raw_quote": weight_quote,
                "value": weight_val,
                "unit": weight_unit,
            },
            "height": {
                "status": "present" if height_quote is not None else "not_mentioned",
                "raw_quote": height_quote,
                "value": height_val,
                "unit": height_unit,
            },
        },
    }
    if include_z:
        body["z_model_calculated_answer"] = z_answer
    return json.dumps(body)


def test_engine_turn0_pass_and_default_strict_clinical(tmp_path: Path) -> None:
    note = "Patient weighs 80 kg and height is 180 cm."
    adapter = ReplayAdapter(
        responses=[_bmi_payload(80.0, "kg", "80 kg", 180.0, "cm", "180 cm")]
    )
    engine = ParacelsusEngine(adapter, model_id="replay-test", gguf_sha256="deadbeef")
    out = engine.run_case(case_id="case_1", calculator_id="bmi", patient_note=note)

    assert out.outcome == "ANSWERED"
    assert out.missing_criterion_policy == "strict_clinical"
    assert out.result_completeness == "complete"
    assert out.calculated_answer is not None
    assert round(float(out.calculated_answer), 2) == 24.69
    assert out.provenance.research_only is True
    assert out.provenance.gguf_sha256 == "deadbeef"
    assert len(out.turns) == 1

    trace_path = tmp_path / "trace.jsonl"
    append_trace_jsonl(out, trace_path)
    reloaded = EngineOutput.model_validate_json(trace_path.read_text(encoding="utf-8").strip())
    assert reloaded.case_id == "case_1"
    assert reloaded.provenance.research_only is True


def test_engine_targeted_repair_recovers_on_turn1() -> None:
    note = "Patient weighs 80 kg and height is 1.80 m."
    # unit_not_in_quote + hard bound on Turn 0
    bad_turn0 = _bmi_payload(80.0, "kg", "80 kg", 1.80, "cm", "1.80 m")
    good_turn1 = _bmi_payload(80.0, "kg", "80 kg", 1.80, "m", "1.80 m")
    adapter = ReplayAdapter(responses=[bad_turn0, good_turn1])
    engine = ParacelsusEngine(adapter, model_id="replay-test", max_repair_turns=2)

    out = engine.run_case(case_id="case_repair", calculator_id="bmi", patient_note=note)
    assert out.outcome == "ANSWERED"
    assert len(out.turns) == 2
    assert out.turns[0].repair_feedback_sent is not None
    assert "height" in out.turns[0].repair_feedback_sent
    assert "Do NOT convert units yourself" in out.turns[0].repair_feedback_sent
    assert out.calculated_answer is not None
    assert round(float(out.calculated_answer), 2) == 24.69


def test_engine_early_exit_on_confirmed_missing_required() -> None:
    note = "Patient weighs 80 kg. Height was not recorded."
    missing = _bmi_payload(80.0, "kg", "80 kg", None, None, None)
    adapter = ReplayAdapter(responses=[missing, missing, missing])
    engine = ParacelsusEngine(adapter, model_id="replay-test", max_repair_turns=2)

    out = engine.run_case(case_id="case_missing", calculator_id="bmi", patient_note=note)
    assert out.outcome == "ABSTAIN"
    assert out.result_completeness == "incomplete"
    # Turn 0 asks to double-check, Turn 1 confirms not_mentioned -> early exit (no Turn 2)
    assert len(out.turns) == 2


def test_engine_early_exit_on_identical_repeat_parameters() -> None:
    note = "Patient weighs 80 kg and height is 180 foo."
    bad_unit = _bmi_payload(80.0, "kg", "80 kg", 180.0, "foo", "180 foo")
    adapter = ReplayAdapter(responses=[bad_unit, bad_unit, bad_unit])
    engine = ParacelsusEngine(adapter, model_id="replay-test", max_repair_turns=2)

    out = engine.run_case(case_id="case_repeat", calculator_id="bmi", patient_note=note)
    assert out.outcome == "ABSTAIN"
    # Turn 1 repeated identical parameters -> early exit without burning Turn 2
    assert len(out.turns) == 2
    assert out.turns[1].repair_feedback_sent is None


def test_engine_result_completeness_zero_filled_vs_incomplete() -> None:
    note = "70-year-old male admitted for AFib evaluation."
    payload = json.dumps(
        {
            "extraction_notes": "Only age and sex documented.",
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "70-year-old",
                    "value": 70.0,
                    "unit": "year-old",
                },
                "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
                "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
            },
        }
    )

    out_bench = ParacelsusEngine(ReplayAdapter(responses=[payload]), model_id="m").run_case(
        case_id="c_bench",
        calculator_id="cha2ds2_vasc",
        patient_note=note,
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert out_bench.outcome == "ANSWERED"
    assert out_bench.result_completeness == "zero_filled"
    assert out_bench.calculated_answer == 1
    assert "chf" in out_bench.unmentioned_fields

    out_strict = ParacelsusEngine(ReplayAdapter(responses=[payload]), model_id="m").run_case(
        case_id="c_strict",
        calculator_id="cha2ds2_vasc",
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )
    assert out_strict.outcome == "PARTIAL"
    assert out_strict.result_completeness == "incomplete"
    assert out_strict.calculated_answer is None
    assert out_strict.provisional_answer == 1
    assert out_strict.answer_bounds is not None
    assert out_strict.answer_bounds.min == 1.0
    assert out_strict.answer_bounds.max == 7.0
    assert out_strict.parameter_provenance["age"] == "extracted"
    assert out_strict.parameter_provenance["chf"] == "default_zero_fill"

    out_strict_abstain = ParacelsusEngine(
        ReplayAdapter(responses=[payload]),
        model_id="m",
        abstain_on_incomplete=True,
    ).run_case(
        case_id="c_strict_abstain",
        calculator_id="cha2ds2_vasc",
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )
    assert out_strict_abstain.outcome == "ABSTAIN"
    assert out_strict_abstain.calculated_answer is None
    assert out_strict_abstain.result_completeness == "incomplete"


def test_resume_with_operator_inputs_upgrades_partial_and_enforces_gates_2_3() -> None:
    import pytest

    note = "70-year-old male admitted for AFib evaluation."
    payload = json.dumps(
        {
            "extraction_notes": "Only age and sex documented.",
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "70-year-old",
                    "value": 70.0,
                    "unit": "year-old",
                },
                "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
                "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
            },
        }
    )
    adapter = ReplayAdapter(responses=[payload])
    engine = ParacelsusEngine(adapter, model_id="m")
    partial = engine.run_case(
        case_id="c_resume",
        calculator_id="cha2ds2_vasc",
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )
    assert partial.outcome == "PARTIAL"
    assert len(adapter.calls) == 1

    completed = engine.resume_with_operator_inputs(
        partial,
        {
            "chf": True,
            "hypertension": True,
            "stroke_tia_te": False,
            "vascular_disease": False,
            "diabetes": False,
        },
    )
    # Zero LLM calls on resume
    assert len(adapter.calls) == 1
    assert completed.outcome == "ANSWERED"
    assert completed.result_completeness == "complete"
    assert completed.unmentioned_fields == []
    assert completed.calculated_answer == 3  # age 70 (+1) + chf (+1) + htn (+1)
    assert completed.parameter_provenance["chf"] == "operator_supplied"
    assert completed.parameter_provenance["age"] == "extracted"

    # Rejects unknown field or silent overwrite of grounded field
    with pytest.raises(ValueError, match="Unknown field"):
        engine.resume_with_operator_inputs(partial, {"nonexistent": True})
    with pytest.raises(ValueError, match="already grounded"):
        engine.resume_with_operator_inputs(partial, {"age": 50.0})

    # Numeric ABSTAIN -> operator supplies valid converted unit (m -> cm) vs impossible bound
    bmi_adapter = ReplayAdapter(
        responses=[
            _bmi_payload(80.0, "kg", "80 kg", None, None, None),
            _bmi_payload(80.0, "kg", "80 kg", None, None, None),
        ]
    )
    bmi_engine = ParacelsusEngine(bmi_adapter, model_id="m")
    abstained = bmi_engine.run_case(
        case_id="bmi_missing",
        calculator_id="bmi",
        patient_note="Patient weighs 80 kg.",
    )
    assert abstained.outcome == "ABSTAIN"

    # Impossible height (1.8 cm) blocked by Gate 3
    bad_resume = bmi_engine.resume_with_operator_inputs(
        abstained, {"height": {"value": 1.8, "unit": "cm"}}
    )
    assert bad_resume.outcome == "ABSTAIN"
    assert bad_resume.calculated_answer is None

    # Valid height in meters converted by Gate 2 -> ANSWERED
    good_resume = bmi_engine.resume_with_operator_inputs(
        abstained, {"height": {"value": 1.8, "unit": "m"}}
    )
    assert good_resume.outcome == "ANSWERED"
    assert good_resume.result_completeness == "complete"
    assert good_resume.parameter_provenance["height"] == "operator_supplied"
    assert round(float(good_resume.calculated_answer or 0.0), 2) == 24.69


def test_cli_eval_requires_explicit_missing_policy() -> None:
    res = runner.invoke(app, ["eval", "--split", "dev"])
    assert res.exit_code == 2
    assert "--missing-policy" in res.output


def test_cli_doctor_reports_profile_and_specs() -> None:
    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["calculators_registered"] == 35
    assert payload["specs_present"]["units.json"] is True
    assert payload["specs_present"]["physiology_bounds.json"] is True
    assert payload["specs_present"]["conformance_tests.json"] is True
    assert "NON-DIAGNOSTIC" in payload["regulatory_disclaimer"]


def test_parse_model_json_rejects_nan_and_infinity() -> None:
    from paracelsus_harness.engine import _parse_model_json

    for bad_raw in (
        '{"extraction_notes": "x", "parameters": {"a": NaN}}',
        '{"extraction_notes": "x", "parameters": {"a": Infinity}}',
        '{"extraction_notes": "x", "parameters": {"a": -Infinity}}',
    ):
        valid, parsed = _parse_model_json(bad_raw)
        assert valid is False
        assert parsed is None


def test_partial_freeze_blocks_unsolicited_overwrites_during_repair() -> None:
    note = "70-year-old male admitted with BP 120/75 mmHg and history of hypertension."
    # Turn 0: age (70) valid, chf valid not_mentioned, sex has fabricated quote -> violates sex only
    turn0 = json.dumps(
        {
            "extraction_notes": "Turn 0",
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "70-year-old",
                    "value": 70.0,
                    "unit": "year-old",
                },
                "sex": {"status": "present", "raw_quote": "woman", "value": "Female"},
                "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "hypertension": {
                    "status": "present",
                    "raw_quote": "history of hypertension",
                    "value": True,
                },
                "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
            },
        }
    )
    # Turn 1: fixes sex, but tries to mutate frozen age (70 -> 80) and chf (not_mentioned -> True)
    turn1 = json.dumps(
        {
            "extraction_notes": "Turn 1",
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "70-year-old",
                    "value": 80.0,
                    "unit": "year-old",
                },
                "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
                "chf": {
                    "status": "present",
                    "raw_quote": "admitted",
                    "value": True,
                },
                "hypertension": {
                    "status": "present",
                    "raw_quote": "history of hypertension",
                    "value": True,
                },
                "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
            },
        }
    )
    adapter = ReplayAdapter(responses=[turn0, turn1])
    engine = ParacelsusEngine(adapter, model_id="replay-test", max_repair_turns=2)
    out = engine.run_case(
        case_id="c_freeze",
        calculator_id="cha2ds2_vasc",
        patient_note=note,
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert out.outcome == "ANSWERED"
    assert len(out.turns) == 2
    assert out.turns[0].repair_feedback_sent is not None
    assert "DO NOT MODIFY" in out.turns[0].repair_feedback_sent
    assert "age" in out.turns[0].repair_feedback_sent
    assert "chf" in out.turns[0].repair_feedback_sent
    assert out.turns[1].frozen_field_overwrites_blocked == 2
    # Frozen age=70 (+1) + htn (+1) = 2 (NOT 80 (+2) + chf (+1) + htn (+1) = 4)
    assert out.calculated_answer == 2
    assert "chf" in out.unmentioned_fields


def test_append_trace_jsonl_redact_quotes(tmp_path: Path) -> None:
    note = "Patient weighs 80 kg and height is 180 cm."
    adapter = ReplayAdapter(
        responses=[_bmi_payload(80.0, "kg", "80 kg", 180.0, "cm", "180 cm")]
    )
    out = ParacelsusEngine(adapter, model_id="m").run_case(
        case_id="c_redact", calculator_id="bmi", patient_note=note
    )
    redacted_path = tmp_path / "redacted.jsonl"
    append_trace_jsonl(out, redacted_path, redact_quotes=True)
    raw_line = redacted_path.read_text(encoding="utf-8").strip()
    assert "80 kg" not in raw_line
    assert "180 cm" not in raw_line
    parsed = json.loads(raw_line)
    turn0 = parsed["turns"][0]
    assert isinstance(turn0["raw_response_text"], dict)
    assert "sha256" in turn0["raw_response_text"]
    assert isinstance(turn0["raw_response_text"]["len"], int)
    span0 = turn0["guard_result"]["verified_spans"][0]
    assert isinstance(span0["raw_quote"], dict)
    assert span0["raw_quote"]["sha256"]


def test_redact_traces_deny_by_default_blocks_sentinels_everywhere(tmp_path: Path) -> None:
    """Sentinels in quotes, extraction_notes, rationale, repair_feedback, and violation messages."""
    note = (
        "Patient ZZ-NAME-ZZ (MRN ZZ-MRN-ZZ) weighs 80 kg and height is 1.80 m. "
        "Moderately suspicious chest pain."
    )
    # Turn 0 fails grounding (quote_not_found + bad_quote containing sentinel),
    # triggering repair_feedback_sent & GuardViolation.message with sentinel text.
    bad_turn = json.dumps(
        {
            "extraction_notes": "Patient ZZ-NAME-ZZ MRN ZZ-MRN-ZZ admission note.",
            "parameters": {
                "weight": {
                    "status": "present",
                    "raw_quote": "ZZ-NAME-ZZ 80 kg",
                    "value": 80.0,
                    "unit": "kg",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "ZZ-MRN-ZZ 1.80 m",
                    "value": 1.80,
                    "unit": "m",
                },
            },
        }
    )
    good_turn = json.dumps(
        {
            "extraction_notes": "Corrected extraction for ZZ-NAME-ZZ (ZZ-MRN-ZZ).",
            "parameters": {
                "weight": {
                    "status": "present",
                    "raw_quote": "weighs 80 kg",
                    "value": 80.0,
                    "unit": "kg",
                    "rationale": "Found next to ZZ-NAME-ZZ",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "height is 1.80 m",
                    "value": 1.80,
                    "unit": "m",
                },
            },
        }
    )
    # Remove extra key from good_turn? Keep rationale in a clinical_judgment test or test directly:
    adapter = ReplayAdapter(responses=[bad_turn, good_turn])
    out = ParacelsusEngine(adapter, model_id="m", max_repair_turns=2).run_case(
        case_id="c_sentinel", calculator_id="bmi", patient_note=note
    )
    assert out.outcome == "ANSWERED"
    assert len(out.turns) == 2
    assert out.turns[0].repair_feedback_sent is not None
    assert "ZZ-NAME-ZZ" in out.turns[0].repair_feedback_sent

    redacted_path = tmp_path / "redacted_sentinels.jsonl"
    append_trace_jsonl(out, redacted_path, redact_quotes=True)
    raw_line = redacted_path.read_text(encoding="utf-8")
    assert "ZZ-NAME-ZZ" not in raw_line
    assert "ZZ-MRN-ZZ" not in raw_line

    parsed = json.loads(raw_line)
    # Structural/metadata allowlist fields remain readable
    assert parsed["case_id"] == "c_sentinel"
    assert parsed["calculator_id"] == "bmi"
    assert parsed["outcome"] == "ANSWERED"
    assert parsed["provenance"]["model_id"] == "m"
    assert parsed["parameter_provenance"] == {"weight": "extracted", "height": "extracted"}
    # Free-text fields are replaced with {sha256, len}
    t0 = parsed["turns"][0]
    assert isinstance(t0["repair_feedback_sent"], dict)
    assert "sha256" in t0["repair_feedback_sent"]
    assert isinstance(t0["parsed_payload"]["extraction_notes"], dict)
    assert isinstance(t0["guard_result"]["violations"][0]["message"], dict)
    assert t0["guard_result"]["violations"][0]["code"] == "quote_not_found"
