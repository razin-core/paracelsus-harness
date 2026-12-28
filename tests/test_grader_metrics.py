"""Tests for grader, M0 parser, Wilson 95% CI, and EvalMetrics aggregation (T005)."""

from __future__ import annotations

import pytest

from paracelsus_harness.eval.grader import grade_prediction, parse_m0_answer
from paracelsus_harness.eval.metrics import (
    CaseEvalRecord,
    compute_eval_metrics,
    compute_mcnemar_test,
    compute_partial_bounds_summary,
    partial_bounds_cover_truth,
    wilson_ci95,
)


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


def test_grader_negative_inverted_bounds_and_non_finite_limits() -> None:
    # Negative formula answers in MedCalc-Bench have lower_limit = 0.95*gt > upper_limit = 1.05*gt
    assert grade_prediction(-10.0, ground_truth=-10.0, lower_limit=-9.5, upper_limit=-10.5) is True
    assert grade_prediction(-9.6, ground_truth=-10.0, lower_limit=-9.5, upper_limit=-10.5) is True
    assert grade_prediction(-8.0, ground_truth=-10.0, lower_limit=-9.5, upper_limit=-10.5) is False
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert (
            grade_prediction(-10.0, ground_truth=bad, lower_limit=-9.5, upper_limit=-10.5)
            is False
        )
        assert (
            grade_prediction(-10.0, ground_truth=-10.0, lower_limit=bad, upper_limit=-10.5)
            is False
        )
        assert (
            grade_prediction(-10.0, ground_truth=-10.0, lower_limit=-9.5, upper_limit=bad)
            is False
        )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Answer: 1.2e3", 1200.0),
        ("Answer: -2.5E-2", -0.025),
        ("Estimated CrCl is 45mL/min", 45.0),
        ("Patient weighs 72kg.", 72.0),
        ("The final score is 45.", 45.0),
        ("2nd", None),
        ("3rd", None),
        ("CKD2", None),
        ("v0.4.1", None),
        ("0.4.1", None),
    ],
)
def test_m0_answer_parser_scientific_glued_and_rejects_ordinals_versions(
    text: str, expected: float | None
) -> None:
    assert parse_m0_answer(text) == expected


def test_compute_eval_metrics_filters_zero_speed_but_keeps_error_latency() -> None:
    records = [
        CaseEvalRecord("ok1", True, True, True, 100.0, 20.0, 50.0),
        CaseEvalRecord("ok2", True, True, True, 200.0, 40.0, 70.0),
        CaseEvalRecord("timeout", False, False, False, 600000.0, 0.0, 0.0),
    ]
    metrics = compute_eval_metrics(model_id="m", ablation_mode="M3", records=records)
    assert metrics.mean_prefill_ms == pytest.approx(30.0)
    assert metrics.mean_decode_tok_s == pytest.approx(60.0)
    assert metrics.latency_p50_ms == pytest.approx(200.0)
    assert metrics.latency_p95_ms > 500000.0


def test_compute_mcnemar_test_strict_duplicates_and_mismatch() -> None:
    r_a1 = CaseEvalRecord("c1", True, True, True, 100.0, 10.0, 50.0)
    r_a2 = CaseEvalRecord("c2", True, False, True, 100.0, 10.0, 50.0)
    r_b1 = CaseEvalRecord("c1", True, False, True, 100.0, 10.0, 50.0)
    r_b2 = CaseEvalRecord("c2", True, True, True, 100.0, 10.0, 50.0)
    r_b3 = CaseEvalRecord("c3", True, True, True, 100.0, 10.0, 50.0)

    with pytest.raises(ValueError, match="Duplicate case_id.*records_a"):
        compute_mcnemar_test([r_a1, r_a1], [r_b1, r_b2])

    with pytest.raises(ValueError, match="Duplicate case_id.*records_b"):
        compute_mcnemar_test([r_a1, r_a2], [r_b1, r_b1])

    with pytest.raises(ValueError, match="Mismatched case_id sets"):
        compute_mcnemar_test([r_a1, r_a2], [r_b1, r_b2, r_b3])

    res = compute_mcnemar_test([r_a1, r_a2], [r_b1, r_b2, r_b3], strict=False)
    assert res.n_paired == 2
    assert res.b_only_a_correct == 1
    assert res.c_only_b_correct == 1


def test_compute_mcnemar_test_modes_and_partial_bounds_summary() -> None:
    unans_a = [
        CaseEvalRecord(
            f"u{i}",
            answered=(i == 0),
            is_correct=(i != 0),
            valid_json=True,
            total_latency_ms=100.0,
            prefill_ms=10.0,
            decode_tok_s=30.0,
            outcome="ANSWERED" if i == 0 else "ABSTAIN",
            is_unanswerable=True,
        )
        for i in range(12)
    ]
    unans_b = [
        CaseEvalRecord(
            f"u{i}",
            answered=False,
            is_correct=True,
            valid_json=True,
            total_latency_ms=100.0,
            prefill_ms=10.0,
            decode_tok_s=30.0,
            outcome="ABSTAIN",
            is_unanswerable=True,
        )
        for i in range(12)
    ]
    mc_acc = compute_mcnemar_test(unans_a, unans_b, strict=True)
    assert (mc_acc.b_only_a_correct, mc_acc.c_only_b_correct) == (0, 0)
    mc_abs = compute_mcnemar_test(unans_a, unans_b, strict=True, mode="unanswerable_abstain")
    assert (mc_abs.b_only_a_correct, mc_abs.c_only_b_correct, mc_abs.n_paired) == (0, 1, 12)

    mixed_a = [
        unans_a[0],
        CaseEvalRecord(
            "h545",
            answered=True,
            is_correct=False,
            valid_json=True,
            total_latency_ms=100.0,
            prefill_ms=10.0,
            decode_tok_s=30.0,
            outcome="ANSWERED",
            is_unanswerable=False,
            ground_truth=2.0,
        ),
        CaseEvalRecord(
            "h_ok",
            answered=True,
            is_correct=True,
            valid_json=True,
            total_latency_ms=100.0,
            prefill_ms=10.0,
            decode_tok_s=30.0,
            outcome="ANSWERED",
            ground_truth=5.0,
        ),
    ]
    mixed_b = [
        unans_b[0],
        CaseEvalRecord(
            "h545",
            answered=False,
            is_correct=False,
            valid_json=True,
            total_latency_ms=100.0,
            prefill_ms=10.0,
            decode_tok_s=30.0,
            outcome="ABSTAIN",
            is_unanswerable=False,
            ground_truth=2.0,
        ),
        mixed_a[2],
    ]
    mc_nfa = compute_mcnemar_test(mixed_a, mixed_b, strict=True, mode="non_false_answer")
    assert (mc_nfa.b_only_a_correct, mc_nfa.c_only_b_correct, mc_nfa.p_value) == (0, 2, 0.5)

    util_a = [
        CaseEvalRecord(
            "c1", True, True, True, 100.0, 10.0, 30.0, outcome="ANSWERED", ground_truth=4.0
        ),
        CaseEvalRecord(
            "c2",
            False,
            False,
            True,
            100.0,
            10.0,
            30.0,
            is_partial=True,
            outcome="PARTIAL",
            ground_truth=4.0,
            partial_min=2.0,
            partial_max=6.0,
        ),
        CaseEvalRecord(
            "c3",
            False,
            False,
            True,
            100.0,
            10.0,
            30.0,
            is_partial=True,
            outcome="PARTIAL",
            ground_truth=1.0,
            partial_min=2.0,
            partial_max=6.0,
        ),
    ]
    util_b = [
        util_a[0],
        CaseEvalRecord(
            "c2", False, False, True, 100.0, 10.0, 30.0, outcome="ABSTAIN", ground_truth=4.0
        ),
        CaseEvalRecord(
            "c3",
            False,
            False,
            True,
            100.0,
            10.0,
            30.0,
            is_partial=True,
            outcome="PARTIAL",
            ground_truth=1.0,
            partial_min=1.0,
            partial_max=3.0,
        ),
    ]
    mc_util = compute_mcnemar_test(util_a, util_b, strict=True, mode="clinical_utility")
    assert (mc_util.b_only_a_correct, mc_util.c_only_b_correct) == (1, 1)

    pb_records = [
        util_a[1],
        util_a[2],
        CaseEvalRecord(
            "c4",
            False,
            False,
            True,
            100.0,
            10.0,
            30.0,
            is_partial=True,
            outcome="PARTIAL",
            ground_truth=9.0,
            partial_min=3.0,
            partial_max=5.0,
        ),
    ]
    summary = compute_partial_bounds_summary(pb_records)
    assert summary.n_partial == 3
    assert summary.n_checked == 3
    assert summary.n_covered == 1
    assert summary.coverage_rate == pytest.approx(1 / 3)
    assert summary.median_width == pytest.approx(4.0)
    assert summary.n_under_min == 1
    assert summary.n_over_max == 1
    assert partial_bounds_cover_truth(2.0, 6.0, 4.0) is True
    assert partial_bounds_cover_truth(2.0, 6.0, 1.0) is False
    assert partial_bounds_cover_truth(None, 6.0, 4.0) is None
