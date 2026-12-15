"""Tests for grader, M0 parser, Wilson 95% CI, and EvalMetrics aggregation (T005)."""

from __future__ import annotations

import pytest

from paracelsus_harness.eval.grader import grade_prediction, parse_m0_answer
from paracelsus_harness.eval.metrics import CaseEvalRecord, compute_eval_metrics, wilson_ci95


def test_grader_accepts_wells_pe_decimals_and_wells_dvt_integers() -> None:
    # ID=8 Wells PE has Output Type='integer' in CSV but fractional LL==UL
    assert grade_prediction(1.5, ground_truth=1.5, lower_limit=1.5, upper_limit=1.5) is True
    assert grade_prediction(4.5, ground_truth=4.5, lower_limit=4.5, upper_limit=4.5) is True
    assert grade_prediction(4.0, ground_truth=4.5, lower_limit=4.5, upper_limit=4.5) is False

    # ID=16 Wells DVT has Output Type='decimal' in CSV but integer LL==UL
    assert grade_prediction(2, ground_truth=2.0, lower_limit=2.0, upper_limit=2.0) is True
    assert grade_prediction(-2, ground_truth=-2.0, lower_limit=-2.0, upper_limit=-2.0) is True


def test_grader_formula_corridor_and_none() -> None:
    assert grade_prediction(10.0, ground_truth=10.2, lower_limit=9.69, upper_limit=10.71) is True
    assert grade_prediction(9.69, ground_truth=10.2, lower_limit=9.69, upper_limit=10.71) is True
    assert grade_prediction(9.5, ground_truth=10.2, lower_limit=9.69, upper_limit=10.71) is False
    assert grade_prediction(None, ground_truth=10.2, lower_limit=9.69, upper_limit=10.71) is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Step 1: BMI = 24.5.\nAnswer: 24.5", 24.5),
        ("Reasoning...\nAnswer: **-2**", -2.0),
        ("Final score is 4.5 points", 4.5),
        ("No numeric result here at all", None),
        ("", None),
    ],
)
def test_m0_answer_parser(text: str, expected: float | None) -> None:
    assert parse_m0_answer(text) == expected


def test_wilson_ci95_bounds() -> None:
    lo, hi = wilson_ci95(120, 240)
    assert 0.43 < lo < 0.45
    assert 0.55 < hi < 0.57
    assert wilson_ci95(0, 0) == (0.0, 0.0)
    lo_zero, hi_zero = wilson_ci95(0, 24)
    assert lo_zero == 0.0
    assert hi_zero > 0.0
    lo_full, hi_full = wilson_ci95(24, 24)
    assert hi_full == 1.0
    assert lo_full < 1.0


def test_compute_eval_metrics_repair_net_effect_and_provenance() -> None:
    records = [
        CaseEvalRecord("c1", True, True, True, 100.0, 20.0, 50.0, 4096.0),
        CaseEvalRecord(
            "c2",
            True,
            True,
            True,
            200.0,
            25.0,
            45.0,
            4200.0,
            was_repair_candidate=True,
            repair_recovered_correct=True,
        ),
        CaseEvalRecord(
            "c3",
            True,
            False,
            True,
            300.0,
            30.0,
            40.0,
            4100.0,
            was_repair_candidate=True,
            repair_regressed=True,
        ),
        CaseEvalRecord("c4", False, False, True, 150.0, 15.0, 48.0, 4000.0),
    ]
    metrics = compute_eval_metrics(
        model_id="unsloth/medgemma-2-E4B-it-GGUF",
        ablation_mode="M3",
        records=records,
        llama_server_version="b5000",
        gguf_sha256="abc123",
    )
    assert metrics.n_total == 4
    assert metrics.n_answered == 3
    assert metrics.n_abstain == 1
    assert metrics.n_correct == 2
    assert metrics.n_false_answers == 1
    assert metrics.repair_candidates == 2
    assert metrics.repair_recovered_correct == 1
    assert metrics.repair_regression_count == 1
    assert metrics.repair_net_effect == 0
    assert metrics.repair_transitions.abstain_to_correct == 1
    assert metrics.repair_transitions.abstain_to_false_answer == 1
    assert metrics.repair_transitions.abstain_to_abstain == 0
    assert metrics.llama_server_version == "b5000"
    assert metrics.gguf_sha256 == "abc123"


def test_repair_transitions_and_regressions_by_calculator() -> None:
    records = [
        CaseEvalRecord(
            "r1", True, True, True, 100.0, 20.0, 40.0,
            was_repair_candidate=True, repair_recovered_correct=True,
            calculator_id="bmi", m2_answered=False, m2_is_correct=False,
        ),
        CaseEvalRecord(
            "r2", True, False, True, 110.0, 20.0, 40.0,
            was_repair_candidate=True, repair_regressed=True,
            calculator_id="heart_score", m2_answered=False, m2_is_correct=False,
        ),
        CaseEvalRecord(
            "r3", False, False, True, 120.0, 20.0, 40.0,
            was_repair_candidate=True,
            calculator_id="wells_pe", m2_answered=False, m2_is_correct=False,
        ),
        CaseEvalRecord(
            "r4", True, False, True, 130.0, 20.0, 40.0,
            was_repair_candidate=False,
            calculator_id="cha2ds2_vasc", m2_answered=True, m2_is_correct=True,
        ),
        CaseEvalRecord(
            "r5", True, True, True, 140.0, 20.0, 40.0,
            was_repair_candidate=False,
            calculator_id="curb_65", m2_answered=True, m2_is_correct=False,
        ),
    ]
    metrics = compute_eval_metrics(model_id="m", ablation_mode="M3", records=records)
    assert metrics.repair_transitions.abstain_to_correct == 1
    assert metrics.repair_transitions.abstain_to_false_answer == 1
    assert metrics.repair_transitions.abstain_to_abstain == 1
    assert metrics.repair_transitions.correct_to_false_answer == 1
    assert metrics.repair_transitions.false_answer_to_correct == 1
    assert metrics.repair_regressions_by_calculator == {"heart_score": 1}
    assert metrics.false_discovery_rate == pytest.approx(2 / 4)
    lo, hi = metrics.false_discovery_rate_ci95
    assert 0.0 < lo < metrics.false_discovery_rate < hi < 1.0


def test_eval_metrics_stamps_policy_and_guard_version() -> None:
    m = compute_eval_metrics(
        model_id="m",
        ablation_mode="M2",
        records=[],
        guard_version="0.2.0",
        missing_criterion_policy="strict_clinical",
        prompt_version="0.1.0",
        source_commit="deadbeef",
        gate_trigger_counts={"gate1_grounding": 3, "gate2_units": 1, "gate3_physiology": 0},
        gate_false_reject_counts={"gate1_grounding": 1, "gate2_units": 0, "gate3_physiology": 0},
    )
    assert m.false_discovery_rate == 0.0
    assert m.false_discovery_rate_ci95 == (0.0, 0.0)
    assert m.guard_version == "0.2.0"
    assert m.missing_criterion_policy == "strict_clinical"
    assert m.gate_trigger_counts["gate1_grounding"] == 3
    assert m.gate_false_reject_counts["gate1_grounding"] == 1
