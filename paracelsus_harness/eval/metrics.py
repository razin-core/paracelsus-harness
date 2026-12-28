"""Evaluation metrics aggregation, 95% Wilson CI, and repair net effect."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Literal

from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.models import (
    EvalMetrics,
    MissingCriterionPolicy,
    RepairTransitions,
)

WILSON_Z_95 = 1.959963984540054


def wilson_ci95(successes: int, total: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError(f"Invalid binomial counts: successes={successes}, total={total}")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    lo = 0.0 if successes == 0 else max(0.0, center - margin)
    hi = 1.0 if successes == total else min(1.0, center + margin)
    return (lo, hi)


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


@dataclass(frozen=True, slots=True)
class CaseEvalRecord:
    """Single-case graded outcome for metric aggregation."""

    case_id: str
    answered: bool
    is_correct: bool
    valid_json: bool
    total_latency_ms: float
    prefill_ms: float
    decode_tok_s: float
    peak_ram_mb: float | None = None
    m0_unparsed: bool = False
    was_repair_candidate: bool = False
    repair_recovered_correct: bool = False
    repair_regressed: bool = False
    calculator_id: str | None = None
    m2_answered: bool | None = None
    m2_is_correct: bool | None = None
    is_partial: bool = False
    partial_bounds_contain_truth: bool | None = None
    outcome: str | None = None
    is_unanswerable: bool = False
    ground_truth: float | None = None
    partial_min: float | None = None
    partial_max: float | None = None
    lower_limit: float | None = None
    upper_limit: float | None = None


McNemarMode = Literal[
    "strict_accuracy",
    "unanswerable_abstain",
    "non_false_answer",
    "clinical_utility",
]


@dataclass(frozen=True, slots=True)
class PartialBoundsSummary:
    """Summary of PARTIAL interval coverage and width across a suite."""

    n_partial: int
    n_checked: int
    n_covered: int
    coverage_rate: float | None
    median_width: float | None
    mean_width: float | None
    n_under_min: int
    n_over_max: int


def partial_bounds_cover_truth(
    partial_min: float | None,
    partial_max: float | None,
    ground_truth: float | None,
    *,
    lower_limit: float | None = None,
    upper_limit: float | None = None,
) -> bool | None:
    """Return whether [partial_min, partial_max] covers ground_truth (with grader tolerance)."""
    if partial_min is None or partial_max is None or ground_truth is None:
        return None
    if (partial_min - 1e-9) <= ground_truth <= (partial_max + 1e-9):
        return True
    if lower_limit is not None and upper_limit is not None:
        if not (partial_max < lower_limit - 1e-9 or partial_min > upper_limit + 1e-9):
            return True
        return grade_prediction(
            partial_min,
            ground_truth=ground_truth,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        ) or grade_prediction(
            partial_max,
            ground_truth=ground_truth,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )
    return False


def _record_outcome(r: CaseEvalRecord) -> str:
    if r.outcome is not None:
        return r.outcome
    if r.answered:
        return "ANSWERED"
    if r.is_partial:
        return "PARTIAL"
    return "ABSTAIN"


def _record_partial_covered(r: CaseEvalRecord) -> bool | None:
    if r.partial_bounds_contain_truth is not None:
        return r.partial_bounds_contain_truth
    return partial_bounds_cover_truth(
        r.partial_min,
        r.partial_max,
        r.ground_truth,
        lower_limit=r.lower_limit,
        upper_limit=r.upper_limit,
    )


def compute_partial_bounds_summary(records: list[CaseEvalRecord]) -> PartialBoundsSummary:
    """Aggregate PARTIAL bounds coverage, interval widths, and directional miss counts."""
    n_partial = 0
    n_checked = 0
    n_covered = 0
    n_under_min = 0
    n_over_max = 0
    widths: list[float] = []

    for r in records:
        if _record_outcome(r) != "PARTIAL":
            continue
        n_partial += 1
        if r.partial_min is not None and r.partial_max is not None:
            widths.append(r.partial_max - r.partial_min)
        covered = _record_partial_covered(r)
        if covered is not None:
            n_checked += 1
            if covered:
                n_covered += 1
            elif (
                r.ground_truth is not None
                and r.partial_min is not None
                and r.partial_max is not None
            ):
                if r.ground_truth < r.partial_min - 1e-9:
                    n_under_min += 1
                elif r.ground_truth > r.partial_max + 1e-9:
                    n_over_max += 1

    return PartialBoundsSummary(
        n_partial=n_partial,
        n_checked=n_checked,
        n_covered=n_covered,
        coverage_rate=(n_covered / n_checked) if n_checked > 0 else None,
        median_width=statistics.median(widths) if widths else None,
        mean_width=statistics.mean(widths) if widths else None,
        n_under_min=n_under_min,
        n_over_max=n_over_max,
    )


def _mcnemar_success(r: CaseEvalRecord, mode: McNemarMode) -> bool:
    if mode == "strict_accuracy":
        return r.answered and r.is_correct
    if mode == "unanswerable_abstain":
        return _record_outcome(r) == "ABSTAIN"
    if mode == "non_false_answer":
        if r.is_unanswerable:
            return not r.answered
        return not (r.answered and not r.is_correct)
    if mode == "clinical_utility":
        if r.answered:
            return r.is_correct
        if _record_outcome(r) == "PARTIAL":
            return bool(_record_partial_covered(r))
        return False
    raise ValueError(f"Unsupported McNemar mode: {mode!r}")


@dataclass(frozen=True, slots=True)
class McNemarResult:
    """Exact two-sided McNemar test over paired binary outcomes (S-07)."""

    b_only_a_correct: int
    c_only_b_correct: int
    p_value: float
    n_paired: int


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pair counts (b, c)."""
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative: b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def compute_mcnemar_test(
    records_a: list[CaseEvalRecord],
    records_b: list[CaseEvalRecord],
    *,
    strict: bool = True,
    mode: McNemarMode = "strict_accuracy",
) -> McNemarResult:
    """Compute exact two-sided McNemar test for shared case_ids under the selected mode."""
    a_rec_by_id: dict[str, CaseEvalRecord] = {}
    dup_a: list[str] = []
    for r in records_a:
        if r.case_id in a_rec_by_id:
            dup_a.append(r.case_id)
        else:
            a_rec_by_id[r.case_id] = r
    if dup_a:
        raise ValueError(
            f"Duplicate case_id(s) in records_a: {sorted(set(dup_a))[:10]}"
        )

    b_rec_by_id: dict[str, CaseEvalRecord] = {}
    dup_b: list[str] = []
    for r in records_b:
        if r.case_id in b_rec_by_id:
            dup_b.append(r.case_id)
        else:
            b_rec_by_id[r.case_id] = r
    if dup_b:
        raise ValueError(
            f"Duplicate case_id(s) in records_b: {sorted(set(dup_b))[:10]}"
        )

    keys_a = set(a_rec_by_id.keys())
    keys_b = set(b_rec_by_id.keys())
    if strict and keys_a != keys_b:
        missing_in_b = sorted(keys_a - keys_b)
        missing_in_a = sorted(keys_b - keys_a)
        raise ValueError(
            "Mismatched case_id sets in compute_mcnemar_test (strict=True): "
            f"{len(missing_in_b)} missing in records_b ({missing_in_b[:5]}), "
            f"{len(missing_in_a)} missing in records_a ({missing_in_a[:5]})."
        )

    shared = sorted(keys_a & keys_b)
    if mode == "unanswerable_abstain":
        filtered: list[str] = []
        for cid in shared:
            ra = a_rec_by_id[cid]
            rb = b_rec_by_id[cid]
            if ra.is_unanswerable != rb.is_unanswerable:
                raise ValueError(
                    f"Mismatched is_unanswerable flag for case_id={cid!r} "
                    f"({ra.is_unanswerable} vs {rb.is_unanswerable})."
                )
            if ra.is_unanswerable:
                filtered.append(cid)
        shared = filtered
        if not shared:
            return McNemarResult(
                b_only_a_correct=0,
                c_only_b_correct=0,
                p_value=1.0,
                n_paired=0,
            )

    only_a = 0
    only_b = 0
    for cid in shared:
        ca = _mcnemar_success(a_rec_by_id[cid], mode)
        cb = _mcnemar_success(b_rec_by_id[cid], mode)
        if ca and not cb:
            only_a += 1
        elif cb and not ca:
            only_b += 1
    return McNemarResult(
        b_only_a_correct=only_a,
        c_only_b_correct=only_b,
        p_value=mcnemar_exact_pvalue(only_a, only_b),
        n_paired=len(shared),
    )


def compute_eval_metrics(
    *,
    model_id: str,
    ablation_mode: Literal["M0", "M1", "M2", "M3"],
    records: list[CaseEvalRecord],
    llama_server_version: str | None = None,
    gguf_sha256: str | None = None,
    guard_version: str | None = None,
    missing_criterion_policy: MissingCriterionPolicy | None = None,
    prompt_version: str | None = None,
    prompt_sha256: str | None = None,
    source_commit: str | None = None,
    gate_trigger_counts: dict[str, int] | None = None,
    gate_false_reject_counts: dict[str, int] | None = None,
    repair_regressions_by_final_status: dict[str, int] | None = None,
    repair_regressions_by_class: dict[str, int] | None = None,
    anchor_vacuous_rate: float = 0.0,
) -> EvalMetrics:
    """Aggregate case-level records into EvalMetrics with Wilson CIs and repair net effect."""
    n_total = len(records)
    n_answered = sum(1 for r in records if r.answered)
    n_abstain = n_total - n_answered
    n_partial = sum(1 for r in records if r.is_partial)
    partial_checked = [
        r.partial_bounds_contain_truth
        for r in records
        if r.is_partial and r.partial_bounds_contain_truth is not None
    ]
    n_partial_bounds_checked = len(partial_checked)
    partial_bounds_contain_truth_rate: float | None = (
        (sum(1 for ok in partial_checked if ok) / n_partial_bounds_checked)
        if n_partial_bounds_checked > 0
        else None
    )
    n_correct = sum(1 for r in records if r.answered and r.is_correct)
    n_false_answers = sum(1 for r in records if r.answered and not r.is_correct)

    overall_accuracy = (n_correct / n_total) if n_total else 0.0
    coverage = (n_answered / n_total) if n_total else 0.0
    accuracy_on_answered = (n_correct / n_answered) if n_answered else 0.0
    false_answer_rate = (n_false_answers / n_total) if n_total else 0.0
    false_discovery_rate = (n_false_answers / n_answered) if n_answered else 0.0
    false_discovery_rate_ci95 = (
        wilson_ci95(n_false_answers, n_answered) if n_answered else (0.0, 0.0)
    )

    repair_candidates = sum(1 for r in records if r.was_repair_candidate)
    repair_recovered = sum(1 for r in records if r.repair_recovered_correct)
    repair_regressions = sum(1 for r in records if r.repair_regressed)
    repair_net_effect = repair_recovered - repair_regressions
    repair_recovery_rate = (
        repair_recovered / max(1, repair_candidates) if repair_candidates else 0.0
    )
    repair_regression_rate = (
        repair_regressions / max(1, repair_candidates) if repair_candidates else 0.0
    )

    abstain_to_correct = 0
    abstain_to_false_answer = 0
    correct_to_false_answer = 0
    false_answer_to_correct = 0
    abstain_to_abstain = 0
    regressions_by_calc: dict[str, int] = {}

    for r in records:
        if not r.was_repair_candidate and r.m2_answered is None:
            continue
        if r.m2_answered is None:
            m2_state = "abstain"
        elif not r.m2_answered:
            m2_state = "abstain"
        elif r.m2_is_correct:
            m2_state = "correct"
        else:
            m2_state = "false_answer"

        if not r.answered:
            m3_state = "abstain"
        elif r.is_correct:
            m3_state = "correct"
        else:
            m3_state = "false_answer"

        if m2_state == "abstain" and m3_state == "correct":
            abstain_to_correct += 1
        elif m2_state == "abstain" and m3_state == "false_answer":
            abstain_to_false_answer += 1
            if r.calculator_id is not None:
                regressions_by_calc[r.calculator_id] = (
                    regressions_by_calc.get(r.calculator_id, 0) + 1
                )
        elif m2_state == "correct" and m3_state == "false_answer":
            correct_to_false_answer += 1
        elif m2_state == "false_answer" and m3_state == "correct":
            false_answer_to_correct += 1
        elif m2_state == "abstain" and m3_state == "abstain":
            abstain_to_abstain += 1

    repair_transitions = RepairTransitions(
        abstain_to_correct=abstain_to_correct,
        abstain_to_false_answer=abstain_to_false_answer,
        correct_to_false_answer=correct_to_false_answer,
        false_answer_to_correct=false_answer_to_correct,
        abstain_to_abstain=abstain_to_abstain,
    )

    m0_unparsed_pct = (
        (100.0 * sum(1 for r in records if r.m0_unparsed) / n_total) if n_total else 0.0
    )
    valid_json_pct = (
        (100.0 * sum(1 for r in records if r.valid_json) / n_total) if n_total else 0.0
    )

    latencies = [r.total_latency_ms for r in records]
    prefills = [r.prefill_ms for r in records if r.prefill_ms > 0.0]
    tok_s = [r.decode_tok_s for r in records if r.decode_tok_s > 0.0]
    ram_values = [r.peak_ram_mb for r in records if r.peak_ram_mb is not None]

    return EvalMetrics(
        model_id=model_id,
        ablation_mode=ablation_mode,
        llama_server_version=llama_server_version,
        gguf_sha256=gguf_sha256,
        guard_version=guard_version,
        missing_criterion_policy=missing_criterion_policy,
        prompt_version=prompt_version,
        prompt_sha256=prompt_sha256,
        source_commit=source_commit,
        n_total=n_total,
        n_answered=n_answered,
        n_abstain=n_abstain,
        n_partial=n_partial,
        n_partial_bounds_checked=n_partial_bounds_checked,
        partial_bounds_contain_truth_rate=partial_bounds_contain_truth_rate,
        n_correct=n_correct,
        n_false_answers=n_false_answers,
        overall_accuracy=overall_accuracy,
        overall_accuracy_ci95=wilson_ci95(n_correct, n_total),
        coverage=coverage,
        accuracy_on_answered=accuracy_on_answered,
        false_answer_rate=false_answer_rate,
        false_answer_rate_ci95=wilson_ci95(n_false_answers, n_total),
        false_discovery_rate=false_discovery_rate,
        false_discovery_rate_ci95=false_discovery_rate_ci95,
        gate_trigger_counts=dict(gate_trigger_counts or {}),
        gate_false_reject_counts=dict(gate_false_reject_counts or {}),
        repair_candidates=repair_candidates,
        repair_recovered_correct=repair_recovered,
        repair_regression_count=repair_regressions,
        repair_net_effect=repair_net_effect,
        repair_recovery_rate=repair_recovery_rate,
        repair_regression_rate=repair_regression_rate,
        repair_transitions=repair_transitions,
        repair_regressions_by_calculator=dict(sorted(regressions_by_calc.items())),
        repair_regressions_by_final_status=dict(repair_regressions_by_final_status or {}),
        repair_regressions_by_class=dict(repair_regressions_by_class or {}),
        anchor_vacuous_rate=anchor_vacuous_rate,
        m0_unparsed_pct=m0_unparsed_pct,
        valid_json_pct=valid_json_pct,
        latency_p50_ms=percentile(latencies, 50.0),
        latency_p95_ms=percentile(latencies, 95.0),
        mean_prefill_ms=(sum(prefills) / len(prefills)) if prefills else 0.0,
        mean_decode_tok_s=(sum(tok_s) / len(tok_s)) if tok_s else 0.0,
        peak_ram_mb=max(ram_values) if ram_values else None,
    )
