"""Unit tests for Stage 2B on-policy DPO pair builder, audit summary, and Decision Gate."""

from __future__ import annotations

import json

import pytest

from paracelsus_harness.training.dpo_pairs import (
    build_dpo_pairs,
    classify_rollout_error,
    evaluate_decision_gate,
    summarize_rollout_audit,
)


def _sample(
    case_id: str,
    *,
    calculator_id: str = "anion_gap",
    is_unanswerable: bool = False,
    outcome: str = "ANSWERED",
    reward: float = 1.0,
    violations: list[str] | None = None,
    lazy_pen: float = 0.0,
    completion: str = '{"parameters":{}}',
    note_id: str | None = None,
    note_sha256: str | None = None,
    dropped_fields: list[str] | None = None,
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "note_id": note_id or f"note_{case_id}",
        "note_sha256": note_sha256 or f"sha_{case_id}",
        "calculator_id": calculator_id,
        "is_unanswerable": is_unanswerable,
        "dropped_fields": dropped_fields or ([] if not is_unanswerable else ["bicarbonate"]),
        "outcome": outcome,
        "reward": reward,
        "violations": violations or [],
        "components": {"lazy_abstain_penalty": lazy_pen},
        "prompt_messages": [{"role": "user", "content": f"note {case_id}"}],
        "completion": completion,
    }


def test_classify_rollout_error_taxonomy() -> None:
    dirty_comp = json.dumps(
        {
            "parameters": {
                "bicarbonate": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                    "unit": "mEq/L",
                }
            }
        }
    )
    assert (
        classify_rollout_error(
            _sample(
                "c1",
                is_unanswerable=True,
                outcome="REJECT_REPAIRABLE",
                reward=-1.0,
                completion=dirty_comp,
            )
        )
        == "dirty_unit_on_unanswerable"
    )
    assert (
        classify_rollout_error(
            _sample(
                "c2",
                is_unanswerable=True,
                outcome="ANSWERED",
                reward=-1.0,
                violations=["bicarbonate:hallucinated_dropped_field"],
            )
        )
        == "hallucination_on_unanswerable"
    )
    assert (
        classify_rollout_error(
            _sample("c3", is_unanswerable=False, outcome="ABSTAIN", reward=-0.5)
        )
        == "false_abstain_on_answerable"
    )
    assert (
        classify_rollout_error(
            _sample("c4", is_unanswerable=False, outcome="PARTIAL", reward=0.5, lazy_pen=-0.25)
        )
        == "lazy_abstain"
    )
    assert classify_rollout_error(_sample("c5", reward=1.0)) is None


def test_build_dpo_pairs_on_policy_cap_and_two_sided_balance() -> None:
    rollouts: list[dict[str, object]] = []
    # 10 unanswerable cases with 1 chosen + 3 distinct rejected each -> cap 2/case = 20 raw bucket1
    for i in range(10):
        cid = f"u_{i}"
        rollouts.append(
            _sample(
                cid,
                calculator_id="anion_gap" if i % 2 == 0 else "curb_65",
                is_unanswerable=True,
                outcome="ABSTAIN",
                reward=1.0,
                completion=f'{{"ok": {i}}}',
            )
        )
        rollouts.append(
            _sample(
                cid,
                calculator_id="anion_gap" if i % 2 == 0 else "curb_65",
                is_unanswerable=True,
                outcome="ANSWERED",
                reward=-1.0,
                violations=["bicarbonate:hallucinated_dropped_field"],
                completion=f'{{"hall": {i}}}',
            )
        )
        rollouts.append(
            _sample(
                cid,
                calculator_id="anion_gap" if i % 2 == 0 else "curb_65",
                is_unanswerable=True,
                outcome="REJECT_REPAIRABLE",
                reward=-0.2,
                violations=["sodium:unit_not_in_quote"],
                completion=f'{{"unit": {i}}}',
            )
        )
        rollouts.append(
            _sample(
                cid,
                calculator_id="anion_gap" if i % 2 == 0 else "curb_65",
                is_unanswerable=True,
                outcome="INVALID_JSON",
                reward=-1.0,
                completion=f"bad json {i}",
            )
        )

    # 4 answerable cases with 1 chosen + 1 rejected -> 4 raw bucket2
    for i in range(4):
        cid = f"a_{i}"
        rollouts.append(
            _sample(cid, calculator_id="ckd_epi_2021_cr", reward=1.0, completion=f'{{"ans": {i}}}')
        )
        rollouts.append(
            _sample(
                cid,
                calculator_id="ckd_epi_2021_cr",
                outcome="ABSTAIN",
                reward=-0.5,
                completion=f'{{"false_abs": {i}}}',
            )
        )

    pairs, stats = build_dpo_pairs(
        rollouts,
        max_pairs_per_case=2,
        max_bucket1_ratio=0.60,
        max_bucket2_ratio=0.75,
        seed=42,
    )
    assert stats["raw_bucket1_count"] == 20  # capped at 2/case (not 30)
    assert stats["raw_bucket2_count"] == 4
    # Bucket 1 downsampled so bucket1 / total <= 0.60 -> with 4 bucket2, max bucket1 = 6
    assert stats["bucket1_count"] == 6
    assert stats["bucket2_count"] == 4
    assert stats["bucket1_ratio"] <= 0.60
    assert len(pairs) == 10
    # Priority check: hallucination_on_unanswerable & unit_not_in_quote beat invalid_json
    assert all(p["error_type"] != "invalid_json" for p in pairs)
    # Per-case cap check
    from collections import Counter

    assert max(Counter(p["case_id"] for p in pairs).values()) <= 2


def test_build_dpo_pairs_rejects_split_leakage() -> None:
    rollouts = [
        _sample("leaked_case", note_id="n1", note_sha256="h1", reward=1.0),
        _sample("leaked_case", note_id="n1", note_sha256="h1", reward=-1.0, outcome="INVALID_JSON"),
    ]
    with pytest.raises(ValueError, match="case_id"):
        build_dpo_pairs(rollouts, forbidden_case_ids={"leaked_case"})
    with pytest.raises(ValueError, match="note_id"):
        build_dpo_pairs(rollouts, forbidden_note_ids={"n1"})
    with pytest.raises(ValueError, match="note_sha256"):
        build_dpo_pairs(rollouts, forbidden_note_hashes={"h1"})


def test_summarize_rollout_audit_and_decision_gate() -> None:
    # Branch A: low fail rate and low pairs -> SKIP_DPO
    clean_rollouts = [_sample(f"c{i}", reward=1.0) for i in range(10)]
    audit_clean = summarize_rollout_audit(clean_rollouts)
    gate_skip = evaluate_decision_gate(
        audit_clean, {"total_pairs": 5, "bucket1_count": 2, "bucket2_count": 3}
    )
    assert gate_skip["branch"] == "SKIP_DPO"
    assert gate_skip["should_run_dpo"] is False

    # Branch A: enough total pairs (50) and high fail rate, but Bucket 2 < 10 -> SKIP_DPO
    gate_unbalanced = evaluate_decision_gate(
        {"block_a_fail_rate": 0.12, "hallucination_on_unanswerable_rate": 0.08},
        {"total_pairs": 50, "bucket1_count": 42, "bucket2_count": 8},
    )
    assert gate_unbalanced["branch"] == "SKIP_DPO"
    assert any("bucket2_count" in r for r in gate_unbalanced["skip_reasons"])

    # Branch B: >= 40 pairs, Bucket 2 >= 10, fail_rate >= 5% -> RUN_DPO
    gate_run = evaluate_decision_gate(
        {"block_a_fail_rate": 0.09, "hallucination_on_unanswerable_rate": 0.04},
        {"total_pairs": 48, "bucket1_count": 24, "bucket2_count": 24},
    )
    assert gate_run["branch"] == "RUN_DPO"
    assert gate_run["should_run_dpo"] is True
