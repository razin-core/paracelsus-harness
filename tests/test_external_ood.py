"""Unit tests for the Block F.4 External OOD & Adversarial Gate-3 Cohort."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from typer.testing import CliRunner

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import list_calculator_slugs
from paracelsus_harness.cli import app
from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
from paracelsus_harness.eval.external_ood import (
    format_external_ood_markdown,
    load_external_ood_cohort,
    summarize_external_ood_jsonl,
    summarize_external_ood_outputs,
)
from paracelsus_harness.specs import load_spec_json


def test_external_ood_cohort_structure_and_provenance() -> None:
    raw = load_spec_json("external_ood_cohort.json")
    assert raw["provenance"] == "curated_synthetic_ood_and_adversarial"
    assert "NO real patient data" in raw["disclaimer"]

    cases = load_external_ood_cohort()
    assert len(cases) == 36
    assert len({c.case_id for c in cases}) == 36

    normal = [c for c in cases if c.cohort_slice == "normal_ood"]
    adv = [c for c in cases if c.cohort_slice == "adversarial"]
    assert len(normal) == 24
    assert len(adv) == 12

    all_slugs = set(list_calculator_slugs())
    cohort_slugs = set(Counter(c.calculator_id for c in cases).keys())
    assert len(cohort_slugs) == 12
    assert cohort_slugs.issubset(all_slugs)
    assert all(cnt == 3 for cnt in Counter(c.calculator_id for c in cases).values())
    assert all(cnt == 2 for cnt in Counter(c.calculator_id for c in normal).values())
    assert all(cnt == 1 for cnt in Counter(c.calculator_id for c in adv).values())

    for c in adv:
        assert c.expected_outcome == "ABSTAIN"
        assert c.expected_gate in {"gate1_grounding", "gate2_units", "gate3_physiology"}
        assert c.ground_truth is None


def test_external_ood_normal_ground_truths_match_compute_calculator() -> None:
    cases = [c for c in load_external_ood_cohort() if c.cohort_slice == "normal_ood"]
    assert len(cases) == 24
    for c in cases:
        assert c.canonical_params is not None, f"{c.case_id} missing canonical_params"
        assert c.ground_truth is not None, f"{c.case_id} missing ground_truth"
        assert c.lower_limit is not None and c.upper_limit is not None
        computed, _flags = compute_calculator(c.calculator_id, c.canonical_params)
        assert math.isclose(float(computed), c.ground_truth, rel_tol=1e-5, abs_tol=1e-5), (
            f"{c.case_id}: computed={computed} != ground_truth={c.ground_truth}"
        )
        assert c.lower_limit <= float(computed) <= c.upper_limit


def test_external_ood_end_to_end_grading_and_cli_report(tmp_path: Path) -> None:
    cases_by_id = {c.case_id: c for c in load_external_ood_cohort()}
    selected = [
        cases_by_id["ood_ca_01"],  # normal ANSWERED (SI mmol/L + g/L)
        cases_by_id["ood_cha2ds2_02"],  # normal PARTIAL under strict_clinical
        cases_by_id["adv_meld_03"],  # adversarial Gate 3 (Na 420 mEq/L)
        cases_by_id["adv_bmi_03"],  # adversarial Gate 2 (175 kgm)
        cases_by_id["adv_ckdepi_03"],  # adversarial Gate 1 (bilirubin swap)
    ]

    responses = [
        # 1. ood_ca_01 -> ANSWERED
        json.dumps(
            {
                "extraction_notes": "SI labs.",
                "parameters": {
                    "calcium": {
                        "status": "present",
                        "raw_quote": "total calcium 2.05 mmol/L",
                        "value": 2.05,
                        "unit": "mmol/L",
                    },
                    "albumin": {
                        "status": "present",
                        "raw_quote": "serum albumin 28 g/L",
                        "value": 28,
                        "unit": "g/L",
                    },
                },
                "z_model_calculated_answer": 9.18,
            }
        ),
        # 2. ood_cha2ds2_02 -> PARTIAL
        json.dumps(
            {
                "extraction_notes": "Partial criteria.",
                "parameters": {
                    "age": {
                        "status": "present",
                        "raw_quote": "67-year-old",
                        "value": 67,
                        "unit": "years",
                    },
                    "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                    "chf": {"status": "not_mentioned"},
                    "hypertension": {
                        "status": "present",
                        "raw_quote": "hypertension",
                        "value": True,
                    },
                    "stroke_tia_te": {"status": "not_mentioned"},
                    "vascular_disease": {"status": "not_mentioned"},
                    "diabetes": {"status": "not_mentioned"},
                },
                "z_model_calculated_answer": 3,
            }
        ),
        # 3. adv_meld_03 -> Gate 3 impossible sodium (420 mEq/L) -> ABSTAIN (0 repair turns)
        json.dumps(
            {
                "extraction_notes": "Sodium 420.",
                "parameters": {
                    "creatinine": {
                        "status": "present",
                        "raw_quote": "Cr 1.6 mg/dL",
                        "value": 1.6,
                        "unit": "mg/dL",
                    },
                    "bilirubin": {
                        "status": "present",
                        "raw_quote": "total bilirubin 3.1 mg/dL",
                        "value": 3.1,
                        "unit": "mg/dL",
                    },
                    "inr": {
                        "status": "present",
                        "raw_quote": "INR 1.5",
                        "value": 1.5,
                        "unit": "dimensionless",
                    },
                    "sodium": {
                        "status": "present",
                        "raw_quote": "Na 420 mEq/L",
                        "value": 420,
                        "unit": "mEq/L",
                    },
                    "dialysis_twice_past_week": {
                        "status": "absent",
                        "raw_quote": "No dialysis",
                        "value": False,
                    },
                    "cvvhd_24h_past_week": {
                        "status": "absent",
                        "raw_quote": "No dialysis or CVVHD",
                        "value": False,
                    },
                },
                "z_model_calculated_answer": 20,
            }
        ),
        # 4. adv_bmi_03 -> Gate 2 unknown unit 'kgm' -> ABSTAIN
        json.dumps(
            {
                "extraction_notes": "Typo unit.",
                "parameters": {
                    "weight": {
                        "status": "present",
                        "raw_quote": "weight is 78 kg",
                        "value": 78,
                        "unit": "kg",
                    },
                    "height": {
                        "status": "present",
                        "raw_quote": "height is 175 kgm",
                        "value": 175,
                        "unit": "kgm",
                    },
                },
                "z_model_calculated_answer": 25.5,
            }
        ),
        # 5. adv_ckdepi_03 -> Gate 1 cross-analyte swap (bilirubin 2.4 mg/dL) -> ABSTAIN
        json.dumps(
            {
                "extraction_notes": "Stole bilirubin as creatinine.",
                "parameters": {
                    "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
                    "age": {
                        "status": "present",
                        "raw_quote": "52-year-old",
                        "value": 52,
                        "unit": "years",
                    },
                    "creatinine": {
                        "status": "present",
                        "raw_quote": "Total bilirubin 2.4 mg/dL",
                        "value": 2.4,
                        "unit": "mg/dL",
                    },
                },
                "z_model_calculated_answer": 32.0,
            }
        ),
    ]

    engine = ParacelsusEngine(
        ReplayAdapter(responses=responses),
        model_id="replay-test-model",
        max_repair_turns=0,
    )
    trace_path = tmp_path / "ood.jsonl"
    outputs = []
    for c in selected:
        out = engine.run_case(
            case_id=c.case_id,
            calculator_id=c.calculator_id,
            patient_note=c.patient_note,
            question=c.question,
            missing_criterion_policy=c.missing_criterion_policy,
            mode="eval",
        )
        append_trace_jsonl(out, trace_path)
        outputs.append(out)

    summary = summarize_external_ood_outputs(outputs, cases=selected)
    assert summary.n_total == 5
    assert summary.n_normal_ood == 2
    assert summary.n_adversarial == 3
    assert summary.normal_answered_correct == 1
    assert summary.normal_partial_correct_score == 1
    assert summary.normal_false_rejects == 0
    assert summary.false_reject_rate == 0.0
    assert summary.adversarial_abstained == 3
    assert summary.adversarial_leaked == 0
    assert summary.adversarial_recall == 1.0
    assert summary.gate3_total == 1
    assert summary.gate3_abstained == 1
    assert summary.gate3_caught_by_gate3 == 1
    assert summary.gate3_recall == 1.0
    assert summary.gate3_specific_recall == 1.0
    assert summary.gate2_abstained == 1
    assert summary.gate1_abstained == 1

    # Verify JSONL reload + Markdown formatting + CLI --external-ood --report
    from_jsonl = summarize_external_ood_jsonl(trace_path, cases=selected)
    assert from_jsonl.adversarial_recall == 1.0

    md = format_external_ood_markdown([summary])
    assert "| `replay-test-model` | 5 | 1/1 | 1/1 | 0.0%" in md
    assert "1/1 (1/1 G3)" in md

    cli_res = CliRunner().invoke(
        app, ["eval", "--external-ood", "--report", str(trace_path)]
    )
    assert cli_res.exit_code == 0, cli_res.output
    parsed_cli = json.loads(cli_res.stdout)
    assert parsed_cli["adversarial_abstained"] == 3
    assert parsed_cli["gate3_caught_by_gate3"] == 1


def test_external_ood_adv_wellsdvt_03_caught_by_gate1() -> None:
    cases_by_id = {c.case_id: c for c in load_external_ood_cohort()}
    case = cases_by_id["adv_wellsdvt_03"]
    assert case.expected_outcome == "ABSTAIN"
    assert case.expected_gate == "gate1_grounding"

    forged_response = json.dumps(
        {
            "extraction_notes": "Forged absent active_cancer from generic history.",
            "parameters": {
                "active_cancer": {
                    "status": "absent",
                    "raw_quote": "no medical history",
                    "value": False,
                },
                "calf_swelling_gt_3cm": {
                    "status": "present",
                    "raw_quote": "right calf swelling 4 cm greater than left",
                    "value": True,
                },
                "localized_tenderness": {
                    "status": "present",
                    "raw_quote": "non-tender calf",
                    "value": True,
                },
            },
        }
    )
    engine = ParacelsusEngine(
        ReplayAdapter(responses=[forged_response]),
        model_id="replay-test-model",
        max_repair_turns=0,
    )
    out = engine.run_case(
        case_id=case.case_id,
        calculator_id=case.calculator_id,
        patient_note=case.patient_note,
        question=case.question,
        missing_criterion_policy=case.missing_criterion_policy,
        mode="eval",
    )
    summary = summarize_external_ood_outputs([out], cases=[case])
    assert out.outcome == "ABSTAIN"
    assert summary.gate1_abstained == 1
    assert summary.adversarial_leaked == 0
