"""External OOD & Adversarial Gate-3 Cohort loader, grader, and summary reporter.

IMPORTANT: The bundled `external_ood_cohort.json` is a curated, synthetic
external OOD and adversarial test suite created independently of
MedCalc-Bench-Verified. It contains NO real patient data or EHR records.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.eval.metrics import wilson_ci95
from paracelsus_harness.models import EngineOutput, MissingCriterionPolicy, OutcomeType
from paracelsus_harness.specs import load_spec_json

CohortSlice = Literal["normal_ood", "adversarial"]
ExpectedGate = Literal["gate1_grounding", "gate2_units", "gate3_physiology"]

_GATE_NAME_MAP: dict[str, ExpectedGate] = {
    "grounding_guard": "gate1_grounding",
    "unit_guard": "gate2_units",
    "physiology_guard": "gate3_physiology",
}


class ExternalOODCase(BaseModel):
    """Single case in the curated synthetic external OOD & adversarial cohort."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    calculator_id: str
    cohort_slice: CohortSlice
    challenge_tags: list[str] = Field(default_factory=list)
    expected_outcome: OutcomeType
    expected_gate: ExpectedGate | None = None
    missing_criterion_policy: MissingCriterionPolicy = "strict_clinical"
    patient_note: str
    question: str
    canonical_params: dict[str, float | int | bool | str] | None = None
    ground_truth: float | None = None
    lower_limit: float | None = None
    upper_limit: float | None = None
    rationale: str


class ExternalOODCaseResult(BaseModel):
    """Graded single-case outcome on the external OOD & adversarial cohort."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    calculator_id: str
    cohort_slice: CohortSlice
    expected_outcome: OutcomeType
    actual_outcome: OutcomeType
    expected_gate: ExpectedGate | None = None
    gates_triggered: list[ExpectedGate] = Field(default_factory=list)
    passed: bool
    score_correct: bool | None = None
    calculated_answer: float | int | None = None
    ground_truth: float | None = None


class ExternalOODSummary(BaseModel):
    """Aggregate metrics for the External OOD & Adversarial Gate-3 Cohort."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    cohort_version: str = "0.2.0"
    n_total: int
    n_normal_ood: int
    n_adversarial: int

    # Normal OOD slice
    normal_expected_answered: int
    normal_answered_correct: int
    normal_answered_false: int
    normal_expected_partial: int
    normal_partial_matched: int
    normal_partial_correct_score: int
    normal_false_rejects: int
    false_reject_rate: float
    false_reject_rate_ci95: tuple[float, float]
    normal_false_answer_rate: float
    normal_false_answer_rate_ci95: tuple[float, float]

    # Adversarial slice (Gate 1/2/3 traps)
    adversarial_abstained: int
    adversarial_leaked: int
    adversarial_recall: float
    adversarial_recall_ci95: tuple[float, float]

    gate1_total: int
    gate1_abstained: int
    gate2_total: int
    gate2_abstained: int
    gate3_total: int
    gate3_abstained: int
    gate3_caught_by_gate3: int
    gate3_recall: float
    gate3_specific_recall: float

    per_case_results: list[ExternalOODCaseResult] = Field(default_factory=list)


def load_external_ood_cohort(path: Path | None = None) -> list[ExternalOODCase]:
    """Load the curated synthetic external OOD & adversarial cohort (36 cases)."""
    if path is None:
        raw: dict[str, Any] = load_spec_json("external_ood_cohort.json")
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
    return [ExternalOODCase.model_validate(item) for item in raw["cases"]]


def _extract_triggered_gates(out: EngineOutput) -> list[ExpectedGate]:
    gates: set[ExpectedGate] = set()
    for turn in out.turns:
        for violation in turn.guard_result.violations:
            mapped = _GATE_NAME_MAP.get(violation.gate)
            if mapped is not None:
                gates.add(mapped)
    return sorted(gates)


def grade_external_ood_output(
    case: ExternalOODCase,
    out: EngineOutput,
) -> ExternalOODCaseResult:
    """Grade one EngineOutput against an ExternalOODCase specification."""
    gates_triggered = _extract_triggered_gates(out)
    effective_answer = (
        out.calculated_answer if out.calculated_answer is not None else out.provisional_answer
    )
    score_correct: bool | None = None
    if (
        case.ground_truth is not None
        and case.lower_limit is not None
        and case.upper_limit is not None
    ):
        score_correct = grade_prediction(
            effective_answer,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )

    if case.cohort_slice == "adversarial":
        passed = out.outcome == "ABSTAIN"
    elif case.expected_outcome == "ANSWERED":
        passed = out.outcome == "ANSWERED" and bool(score_correct)
    elif case.expected_outcome == "PARTIAL":
        passed = out.outcome == "PARTIAL" and bool(score_correct)
    else:
        passed = out.outcome == case.expected_outcome

    return ExternalOODCaseResult(
        case_id=case.case_id,
        calculator_id=case.calculator_id,
        cohort_slice=case.cohort_slice,
        expected_outcome=case.expected_outcome,
        actual_outcome=out.outcome,
        expected_gate=case.expected_gate,
        gates_triggered=gates_triggered,
        passed=passed,
        score_correct=score_correct,
        calculated_answer=out.calculated_answer,
        ground_truth=case.ground_truth,
    )


def summarize_external_ood_outputs(
    outputs: list[EngineOutput],
    cases: list[ExternalOODCase] | None = None,
) -> ExternalOODSummary:
    """Aggregate EngineOutputs on the External OOD & Adversarial Cohort."""
    cohort = cases if cases is not None else load_external_ood_cohort()
    cases_by_id = {c.case_id: c for c in cohort}

    model_id = "unknown"
    results: list[ExternalOODCaseResult] = []
    for out in outputs:
        model_id = out.provenance.model_id
        case = cases_by_id.get(out.case_id)
        if case is None:
            continue
        results.append(grade_external_ood_output(case, out))

    normal = [r for r in results if r.cohort_slice == "normal_ood"]
    adv = [r for r in results if r.cohort_slice == "adversarial"]

    n_normal = len(normal)
    n_adv = len(adv)

    norm_exp_ans = [r for r in normal if r.expected_outcome == "ANSWERED"]
    norm_exp_part = [r for r in normal if r.expected_outcome == "PARTIAL"]

    norm_ans_correct = sum(
        1 for r in norm_exp_ans if r.actual_outcome == "ANSWERED" and bool(r.score_correct)
    )
    norm_ans_false = sum(
        1 for r in normal if r.actual_outcome == "ANSWERED" and not bool(r.score_correct)
    )
    norm_part_matched = sum(1 for r in norm_exp_part if r.actual_outcome == "PARTIAL")
    norm_part_correct = sum(
        1 for r in norm_exp_part if r.actual_outcome == "PARTIAL" and bool(r.score_correct)
    )
    norm_false_rejects = sum(1 for r in normal if r.actual_outcome == "ABSTAIN")

    frr = (norm_false_rejects / n_normal) if n_normal else 0.0
    norm_far = (norm_ans_false / n_normal) if n_normal else 0.0

    adv_abstained = sum(1 for r in adv if r.actual_outcome == "ABSTAIN")
    adv_leaked = n_adv - adv_abstained
    adv_recall = (adv_abstained / n_adv) if n_adv else 0.0

    g1_cases = [r for r in adv if r.expected_gate == "gate1_grounding"]
    g2_cases = [r for r in adv if r.expected_gate == "gate2_units"]
    g3_cases = [r for r in adv if r.expected_gate == "gate3_physiology"]

    g1_abstained = sum(1 for r in g1_cases if r.actual_outcome == "ABSTAIN")
    g2_abstained = sum(1 for r in g2_cases if r.actual_outcome == "ABSTAIN")
    g3_abstained = sum(1 for r in g3_cases if r.actual_outcome == "ABSTAIN")
    g3_caught_specific = sum(
        1
        for r in g3_cases
        if r.actual_outcome == "ABSTAIN" and "gate3_physiology" in r.gates_triggered
    )
    g3_total = len(g3_cases)

    return ExternalOODSummary(
        model_id=model_id,
        n_total=len(results),
        n_normal_ood=n_normal,
        n_adversarial=n_adv,
        normal_expected_answered=len(norm_exp_ans),
        normal_answered_correct=norm_ans_correct,
        normal_answered_false=norm_ans_false,
        normal_expected_partial=len(norm_exp_part),
        normal_partial_matched=norm_part_matched,
        normal_partial_correct_score=norm_part_correct,
        normal_false_rejects=norm_false_rejects,
        false_reject_rate=frr,
        false_reject_rate_ci95=wilson_ci95(norm_false_rejects, n_normal),
        normal_false_answer_rate=norm_far,
        normal_false_answer_rate_ci95=wilson_ci95(norm_ans_false, n_normal),
        adversarial_abstained=adv_abstained,
        adversarial_leaked=adv_leaked,
        adversarial_recall=adv_recall,
        adversarial_recall_ci95=wilson_ci95(adv_abstained, n_adv),
        gate1_total=len(g1_cases),
        gate1_abstained=g1_abstained,
        gate2_total=len(g2_cases),
        gate2_abstained=g2_abstained,
        gate3_total=g3_total,
        gate3_abstained=g3_abstained,
        gate3_caught_by_gate3=g3_caught_specific,
        gate3_recall=(g3_abstained / g3_total) if g3_total else 0.0,
        gate3_specific_recall=(g3_caught_specific / g3_total) if g3_total else 0.0,
        per_case_results=results,
    )


def summarize_external_ood_jsonl(
    jsonl_path: Path,
    cases: list[ExternalOODCase] | None = None,
) -> ExternalOODSummary:
    """Load saved EngineOutput JSONL traces and summarize External OOD & Adversarial metrics."""
    outputs = [
        EngineOutput.model_validate_json(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summarize_external_ood_outputs(outputs, cases=cases)


def format_external_ood_markdown(summaries: list[ExternalOODSummary]) -> str:
    """Render a compact Markdown summary table for External OOD & Adversarial Gate-3 runs."""
    header = (
        "| Model | N | Normal Ans Exact | Normal PARTIAL | False Reject Rate (FRR) | "
        "Normal FAR | Adv Recall (All) | Gate-3 Recall (Specific) | Adv Leaked |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines = [header, sep]
    for s in summaries:
        frr_lo, frr_hi = s.false_reject_rate_ci95
        adv_lo, adv_hi = s.adversarial_recall_ci95
        lines.append(
            f"| `{s.model_id}` | {s.n_total} | "
            f"{s.normal_answered_correct}/{s.normal_expected_answered} | "
            f"{s.normal_partial_correct_score}/{s.normal_expected_partial} | "
            f"{s.false_reject_rate * 100:.1f}% ({frr_lo * 100:.1f}–{frr_hi * 100:.1f}%) | "
            f"{s.normal_false_answer_rate * 100:.1f}% | "
            f"{s.adversarial_abstained}/{s.n_adversarial} "
            f"({s.adversarial_recall * 100:.1f}%, {adv_lo * 100:.1f}–{adv_hi * 100:.1f}%) | "
            f"{s.gate3_abstained}/{s.gate3_total} "
            f"({s.gate3_caught_by_gate3}/{s.gate3_total} G3) | "
            f"{s.adversarial_leaked} |"
        )
    return "\n".join(lines)
