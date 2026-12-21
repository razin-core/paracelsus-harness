"""Deterministic On-Policy DPO pair builder, rollout audit summarizer, and Decision Gate."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

ERROR_PRIORITY: dict[str, int] = {
    "hallucination_on_unanswerable": 0,
    "dirty_unit_on_unanswerable": 1,
    "false_abstain_on_answerable": 2,
    "unit_not_in_quote": 3,
    "quote_not_found": 4,
    "absent_without_negation_evidence": 5,
    "lazy_abstain": 6,
    "invalid_json": 7,
    "numeric_mismatch": 8,
    "other_gate_violation": 9,
}

OBJECTIVE_CORE_SLUGS: frozenset[str] = frozenset(
    {
        "anion_gap",
        "bmi",
        "bsa_mosteller",
        "ckd_epi_2021_cr",
        "cockcroft_gault_crcl",
        "corrected_calcium",
        "curb_65",
        "meld_na_2016",
        "cha2ds2_vasc",
    }
)


def _sha256_norm(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _has_dirty_unit_on_dropped(completion: str, dropped_fields: Iterable[str]) -> bool:
    dropped = set(dropped_fields)
    if not dropped or not completion:
        return False
    try:
        parsed = json.loads(completion)
    except Exception:
        return False
    params = parsed.get("parameters") if isinstance(parsed, dict) else None
    if not isinstance(params, dict):
        return False
    for df in dropped:
        entry = params.get(df)
        if (
            isinstance(entry, dict)
            and entry.get("status") == "not_mentioned"
            and entry.get("value") is None
            and entry.get("raw_quote") is None
            and entry.get("unit") is not None
        ):
            return True
    return False


def classify_rollout_error(sample: Mapping[str, Any]) -> str | None:
    """Classify a scored rollout sample into the Stage 2B error taxonomy (None if clean)."""
    outcome = str(sample.get("outcome", ""))
    is_unans = bool(sample.get("is_unanswerable", False))
    reward = float(sample.get("reward", 0.0))
    violations = [str(v) for v in (sample.get("violations") or ())]
    components = sample.get("components") or {}
    lazy_pen = float(components.get("lazy_abstain_penalty", 0.0))

    if outcome == "INVALID_JSON":
        return "invalid_json"

    if is_unans:
        if _has_dirty_unit_on_dropped(
            str(sample.get("completion", "")), sample.get("dropped_fields") or ()
        ):
            return "dirty_unit_on_unanswerable"
        if reward <= -0.99 or any(
            v.endswith(":hallucinated_dropped_field") for v in violations
        ):
            return "hallucination_on_unanswerable"
    else:
        if outcome == "ABSTAIN":
            return "false_abstain_on_answerable"

    if any(v.endswith(":unit_not_in_quote") for v in violations):
        return "unit_not_in_quote"
    if any(v.endswith(":quote_not_found") for v in violations):
        return "quote_not_found"
    if any(v.endswith(":absent_without_negation_evidence") for v in violations):
        return "absent_without_negation_evidence"
    if lazy_pen < 0.0:
        return "lazy_abstain"
    if not is_unans and outcome == "ANSWERED" and reward < 0.5:
        return "numeric_mismatch"
    if violations or reward < 0.8:
        return "other_gate_violation"
    return None


def _is_strict_chosen(sample: Mapping[str, Any]) -> bool:
    reward = float(sample.get("reward", 0.0))
    violations = sample.get("violations") or ()
    components = sample.get("components") or {}
    lazy_pen = float(components.get("lazy_abstain_penalty", 0.0))
    return math.isclose(reward, 1.0, abs_tol=1e-6) and not violations and lazy_pen == 0.0


def _stratified_downsample(
    pairs: list[dict[str, Any]], target_count: int, *, seed: int
) -> list[dict[str, Any]]:
    if target_count >= len(pairs):
        return list(pairs)
    if target_count <= 0:
        return []
    rng = random.Random(seed)
    by_calc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by_calc[str(p["calculator_id"])].append(p)
    for calc in by_calc:
        by_calc[calc].sort(key=lambda x: (x["case_id"], x["error_type"], x["rejected_text"]))
        rng.shuffle(by_calc[calc])

    selected: list[dict[str, Any]] = []
    calc_keys = sorted(by_calc.keys())
    while len(selected) < target_count:
        progressed = False
        for calc in calc_keys:
            if by_calc[calc] and len(selected) < target_count:
                selected.append(by_calc[calc].pop())
                progressed = True
        if not progressed:
            break
    return selected


def summarize_rollout_audit(rollouts: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Stage 2B rollout audit metrics across all samples and prompts."""
    by_case: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    error_counts: Counter[str] = Counter()
    total_samples = len(rollouts)
    failed_samples = 0
    block_a_total = 0
    block_a_failed = 0
    unans_total = 0
    unans_hallucinated = 0

    for s in rollouts:
        cid = str(s["case_id"])
        by_case[cid].append(s)
        err = classify_rollout_error(s)
        is_fail = float(s.get("reward", 0.0)) < 1.0 - 1e-6 or err is not None
        if err is not None:
            error_counts[err] += 1
        if is_fail:
            failed_samples += 1
        if str(s.get("calculator_id", "")) in OBJECTIVE_CORE_SLUGS:
            block_a_total += 1
            if is_fail:
                block_a_failed += 1
        if bool(s.get("is_unanswerable", False)):
            unans_total += 1
            if err in {"hallucination_on_unanswerable", "dirty_unit_on_unanswerable"}:
                unans_hallucinated += 1

    ans_prompts = 0
    ans_prompts_with_err = 0
    unans_prompts = 0
    unans_prompts_with_err = 0
    identical_prompt_count = 0

    for samples in by_case.values():
        is_unans = bool(samples[0].get("is_unanswerable", False))
        has_err = any(
            float(x.get("reward", 0.0)) < 1.0 - 1e-6 or classify_rollout_error(x) is not None
            for x in samples
        )
        if is_unans:
            unans_prompts += 1
            if has_err:
                unans_prompts_with_err += 1
        else:
            ans_prompts += 1
            if has_err:
                ans_prompts_with_err += 1
        unique_comps = {str(x.get("completion", "")).strip() for x in samples}
        if len(samples) > 1 and len(unique_comps) == 1:
            identical_prompt_count += 1

    n_prompts = len(by_case)
    return {
        "total_prompts": n_prompts,
        "total_samples": total_samples,
        "answerable_prompts": ans_prompts,
        "answerable_prompts_with_error": ans_prompts_with_err,
        "answerable_prompt_error_rate": (
            round(ans_prompts_with_err / ans_prompts, 4) if ans_prompts else 0.0
        ),
        "unanswerable_prompts": unans_prompts,
        "unanswerable_prompts_with_error": unans_prompts_with_err,
        "unanswerable_prompt_error_rate": (
            round(unans_prompts_with_err / unans_prompts, 4) if unans_prompts else 0.0
        ),
        "overall_fail_rate": round(failed_samples / total_samples, 4) if total_samples else 0.0,
        "block_a_samples": block_a_total,
        "block_a_fail_rate": round(block_a_failed / block_a_total, 4) if block_a_total else 0.0,
        "unanswerable_samples": unans_total,
        "hallucination_on_unanswerable_count": unans_hallucinated,
        "hallucination_on_unanswerable_rate": (
            round(unans_hallucinated / unans_total, 4) if unans_total else 0.0
        ),
        "identical_k_prompts": identical_prompt_count,
        "identical_k_prompt_rate": (
            round(identical_prompt_count / n_prompts, 4) if n_prompts else 0.0
        ),
        "error_breakdown": dict(sorted(error_counts.items())),
    }


def build_dpo_pairs(
    rollouts: list[Mapping[str, Any]],
    *,
    forbidden_case_ids: Iterable[str] = (),
    forbidden_note_ids: Iterable[str] = (),
    forbidden_note_hashes: Iterable[str] = (),
    max_pairs_per_case: int = 2,
    max_bucket1_ratio: float = 0.60,
    max_bucket2_ratio: float = 0.75,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly on-policy, two-sided balanced DPO pairs with zero-leakage validation."""
    f_cids = {str(x).strip() for x in forbidden_case_ids if str(x).strip()}
    f_nids = {str(x).strip() for x in forbidden_note_ids if str(x).strip()}
    f_hashes = {str(x).strip() for x in forbidden_note_hashes if str(x).strip()}

    by_case: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rollouts:
        cid = str(row.get("case_id", "")).strip()
        nid = str(row.get("note_id", "")).strip()
        nh = str(row.get("note_sha256") or "").strip()
        if not nh and row.get("patient_note"):
            nh = _sha256_norm(str(row["patient_note"]))
        if cid and cid in f_cids:
            raise ValueError(f"Leakage: DPO rollout case_id '{cid}' overlaps forbidden split!")
        if nid and nid in f_nids:
            raise ValueError(f"Leakage: DPO rollout note_id '{nid}' overlaps forbidden split!")
        if nh and nh in f_hashes:
            raise ValueError(f"Leakage: DPO rollout note_sha256 '{nh}' overlaps forbidden split!")
        by_case[cid].append(row)

    bucket1_raw: list[dict[str, Any]] = []
    bucket2_raw: list[dict[str, Any]] = []

    for cid in sorted(by_case.keys()):
        samples = by_case[cid]
        chosen_pool = [s for s in samples if _is_strict_chosen(s)]
        if not chosen_pool:
            continue

        # Pick cleanest/shortest strict chosen sample
        chosen_pool.sort(
            key=lambda s: (-float(s.get("reward", 0.0)), len(str(s.get("completion", ""))))
        )
        best_chosen = chosen_pool[0]
        chosen_text = str(best_chosen.get("completion", "")).strip()
        if not chosen_text:
            continue

        # Deduplicate rejected candidates by normalized completion text
        seen_rej: set[str] = set()
        rejected_candidates: list[tuple[int, float, str, Mapping[str, Any]]] = []
        for s in samples:
            err = classify_rollout_error(s)
            if err is None:
                continue
            rej_text = str(s.get("completion", "")).strip()
            if not rej_text or rej_text == chosen_text or rej_text in seen_rej:
                continue
            seen_rej.add(rej_text)
            prio = ERROR_PRIORITY.get(err, 99)
            rejected_candidates.append((prio, float(s.get("reward", 0.0)), err, s))

        if not rejected_candidates:
            continue

        rejected_candidates.sort(key=lambda t: (t[0], t[1], str(t[3].get("completion", ""))))
        selected_rej = rejected_candidates[: max(1, max_pairs_per_case)]

        is_unans = bool(best_chosen.get("is_unanswerable", False))
        bucket_name = "bucket1_unanswerable" if is_unans else "bucket2_answerable"
        nh = str(best_chosen.get("note_sha256") or "")
        if not nh and best_chosen.get("patient_note"):
            nh = _sha256_norm(str(best_chosen["patient_note"]))

        for _, _, err_type, rej in selected_rej:
            pair = {
                "case_id": cid,
                "calculator_id": str(best_chosen["calculator_id"]),
                "note_id": str(best_chosen.get("note_id", "")),
                "note_sha256": nh,
                "is_unanswerable": is_unans,
                "bucket": bucket_name,
                "error_type": err_type,
                "prompt_messages": best_chosen.get("prompt_messages"),
                "chosen_text": chosen_text,
                "rejected_text": str(rej.get("completion", "")).strip(),
                "chosen_reward": float(best_chosen.get("reward", 1.0)),
                "rejected_reward": float(rej.get("reward", 0.0)),
                "rejected_violations": list(rej.get("violations") or []),
            }
            if is_unans:
                bucket1_raw.append(pair)
            else:
                bucket2_raw.append(pair)

    b1 = list(bucket1_raw)
    b2 = list(bucket2_raw)
    if b1 and b2:
        total = len(b1) + len(b2)
        if len(b1) / total > max_bucket1_ratio:
            max_b1 = int(
                math.floor(len(b2) * max_bucket1_ratio / (1.0 - max_bucket1_ratio) + 1e-9)
            )
            b1 = _stratified_downsample(b1, max_b1, seed=seed)
        total = len(b1) + len(b2)
        if total > 0 and len(b2) / total > max_bucket2_ratio:
            max_b2 = int(
                math.floor(len(b1) * max_bucket2_ratio / (1.0 - max_bucket2_ratio) + 1e-9)
            )
            b2 = _stratified_downsample(b2, max_b2, seed=seed)

    combined = b1 + b2
    random.Random(seed).shuffle(combined)
    final_total = len(combined)
    stats = {
        "raw_bucket1_count": len(bucket1_raw),
        "raw_bucket2_count": len(bucket2_raw),
        "bucket1_count": len(b1),
        "bucket2_count": len(b2),
        "total_pairs": final_total,
        "bucket1_ratio": round(len(b1) / final_total, 4) if final_total else 0.0,
        "bucket2_ratio": round(len(b2) / final_total, 4) if final_total else 0.0,
        "unique_cases": len({p["case_id"] for p in combined}),
        "max_pairs_per_case": max_pairs_per_case,
        "error_type_counts": dict(sorted(Counter(p["error_type"] for p in combined).items())),
        "per_calculator": dict(sorted(Counter(p["calculator_id"] for p in combined).items())),
    }
    return combined, stats


def evaluate_decision_gate(
    audit_summary: Mapping[str, Any],
    pair_stats: Mapping[str, Any],
    *,
    min_total_pairs: int = 40,
    min_bucket2_pairs: int = 10,
    min_block_a_fail_rate: float = 0.05,
    min_unans_hallucination_rate: float = 0.03,
) -> dict[str, Any]:
    """Evaluate Stage 2B automatic Decision Gate (Branch A: SKIP_DPO vs Branch B: RUN_DPO)."""
    reasons: list[str] = []
    total_pairs = int(pair_stats.get("total_pairs", 0))
    bucket2_count = int(pair_stats.get("bucket2_count", 0))
    block_a_fail = float(audit_summary.get("block_a_fail_rate", 0.0))
    unans_hall = float(audit_summary.get("hallucination_on_unanswerable_rate", 0.0))

    if total_pairs < min_total_pairs:
        reasons.append(f"total_pairs={total_pairs} < {min_total_pairs}")
    if block_a_fail < min_block_a_fail_rate and unans_hall < min_unans_hallucination_rate:
        reasons.append(
            f"block_a_fail_rate={block_a_fail:.4f} < {min_block_a_fail_rate} and "
            f"hallucination_on_unanswerable_rate={unans_hall:.4f} < {min_unans_hallucination_rate}"
        )
    if bucket2_count < min_bucket2_pairs:
        reasons.append(f"bucket2_count={bucket2_count} < {min_bucket2_pairs}")

    branch = "SKIP_DPO" if reasons else "RUN_DPO"
    return {
        "branch": branch,
        "should_run_dpo": branch == "RUN_DPO",
        "skip_reasons": reasons,
        "metrics": {
            "total_pairs": total_pairs,
            "bucket1_count": int(pair_stats.get("bucket1_count", 0)),
            "bucket2_count": bucket2_count,
            "block_a_fail_rate": block_a_fail,
            "hallucination_on_unanswerable_rate": unans_hall,
        },
    }


__all__ = [
    "ERROR_PRIORITY",
    "OBJECTIVE_CORE_SLUGS",
    "build_dpo_pairs",
    "classify_rollout_error",
    "evaluate_decision_gate",
    "summarize_rollout_audit",
]
