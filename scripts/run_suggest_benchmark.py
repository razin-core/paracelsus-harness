#!/usr/bin/env python3
"""Deterministic 0-CU Arm A Baseline runner for suggest_router_benchmark_v1 (PR #60).

Evaluates frozen paracelsus_harness.ui.suggest.suggest_calculators() across EN/UK/RU
clinical vignettes, paired clinical variants, and negative administrative controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.calculators.registry import list_calculator_slugs
from paracelsus_harness.ui.suggest import suggest_calculators

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "eval" / "suggest_router_benchmark_v1.jsonl"


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_suggest_benchmark_cases(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        cid = str(row["case_id"])
        if cid in seen:
            raise ValueError(f"Duplicate case_id {cid!r} at {path}:{lineno}")
        seen.add(cid)
        cases.append(row)
    return cases


def _pct(num: int, den: int) -> float:
    return round((100.0 * num / den), 2) if den > 0 else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 3)


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in records if r["split"] == "positive"]
    neg = [r for r in records if r["split"] == "negative"]
    paired = [r for r in pos if r["is_paired_variant"]]

    n_pos = len(pos)
    n_neg = len(neg)
    n_paired = len(paired)

    top1_hits = sum(1 for r in pos if r["top1_hit"])
    acc_top1_hits = sum(1 for r in pos if r["acceptable_top1_hit"])
    top3_hits = sum(1 for r in pos if r["top3_hit"])
    top5_hits = sum(1 for r in pos if r["top5_hit"])
    top8_hits = sum(1 for r in pos if r["top8_hit"])

    auto_triggered_all = [r for r in records if r["auto_select_id"] is not None]
    auto_correct = sum(1 for r in auto_triggered_all if r["auto_select_correct"])
    auto_pos_cov = sum(1 for r in pos if r["auto_select_id"] is not None)

    paired_top1 = sum(1 for r in paired if r["top1_hit"])
    paired_top3 = sum(1 for r in paired if r["top3_hit"])
    paired_peer_conf = sum(1 for r in paired if r["peer_confused"])

    neg_auto_fp = sum(1 for r in neg if r["auto_select_id"] is not None)
    neg_any_sug = sum(1 for r in neg if len(r["ranked"]) > 0)

    latencies = [float(r["latency_ms"]) for r in records]
    return {
        "n_cases": len(records),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "top1_hits": top1_hits,
        "top1_recall": _pct(top1_hits, n_pos),
        "acceptable_top1_hits": acc_top1_hits,
        "acceptable_top1_recall": _pct(acc_top1_hits, n_pos),
        "top3_hits": top3_hits,
        "top3_recall": _pct(top3_hits, n_pos),
        "top5_hits": top5_hits,
        "top5_recall": _pct(top5_hits, n_pos),
        "top8_hits": top8_hits,
        "top8_recall": _pct(top8_hits, n_pos),
        "auto_select_triggered_total": len(auto_triggered_all),
        "auto_select_correct_total": auto_correct,
        "auto_select_precision": _pct(auto_correct, len(auto_triggered_all)),
        "auto_select_positive_triggered": auto_pos_cov,
        "auto_select_coverage": _pct(auto_pos_cov, n_pos),
        "n_paired_variants": n_paired,
        "paired_variant_top1_hits": paired_top1,
        "paired_variant_top1_accuracy": _pct(paired_top1, n_paired),
        "paired_variant_top3_hits": paired_top3,
        "paired_variant_top3_recall": _pct(paired_top3, n_paired),
        "paired_variant_peer_confusions": paired_peer_conf,
        "paired_variant_peer_confusion_rate": _pct(paired_peer_conf, n_paired),
        "negative_auto_select_false_triggers": neg_auto_fp,
        "negative_auto_select_false_trigger_rate": _pct(neg_auto_fp, n_neg),
        "negative_any_suggestion_count": neg_any_sug,
        "negative_any_suggestion_rate": _pct(neg_any_sug, n_neg),
        "latency_median_ms": round(statistics.median(latencies), 3) if latencies else 0.0,
        "latency_p95_ms": _p95(latencies),
    }


def evaluate_suggest_benchmark(
    dataset_path: Path = DEFAULT_DATASET,
    *,
    limit: int = 8,
) -> dict[str, Any]:
    """Run deterministic Arm A Auto-Suggest benchmark (0 LLM, 0 CU)."""
    cases = load_suggest_benchmark_cases(dataset_path)
    dataset_sha256 = compute_file_sha256(dataset_path)
    eff_limit = max(8, int(limit))

    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    for case in cases:
        t0 = time.perf_counter()
        sugs, auto_id = suggest_calculators(str(case["patient_note"]), limit=eff_limit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ranked = [s.calculator_id for s in sugs]
        expected = case["expected_calculator"]
        acceptable = list(case["acceptable_calculators"])
        peer = case.get("confusable_peer")
        is_pos = case["split"] == "positive"

        top1_hit = bool(is_pos and ranked and ranked[0] == expected)
        acc_top1_hit = bool(is_pos and ranked and ranked[0] in acceptable)
        top3_hit = bool(is_pos and expected in ranked[:3])
        top5_hit = bool(is_pos and expected in ranked[:5])
        top8_hit = bool(is_pos and expected in ranked[:8])
        auto_ok = bool(is_pos and auto_id is not None and auto_id in acceptable)
        peer_confused = bool(
            is_pos and case.get("is_paired_variant") and peer and ranked and ranked[0] == peer
        )
        records.append(
            {
                "case_id": case["case_id"],
                "language": case["language"],
                "split": case["split"],
                "is_paired_variant": bool(case.get("is_paired_variant", False)),
                "expected": expected,
                "acceptable": acceptable,
                "confusable_peer": peer,
                "ranked": ranked,
                "auto_select_id": auto_id,
                "top1_hit": top1_hit,
                "acceptable_top1_hit": acc_top1_hit,
                "top3_hit": top3_hit,
                "top5_hit": top5_hit,
                "top8_hit": top8_hit,
                "auto_select_correct": auto_ok,
                "peer_confused": peer_confused,
                "latency_ms": round(elapsed_ms, 3),
            }
        )
    total_elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    overall = _aggregate_records(records)
    by_language = {
        lang: _aggregate_records([r for r in records if r["language"] == lang])
        for lang in ("en", "uk", "ru")
    }
    paired_summary = {
        "n_paired_variants": overall["n_paired_variants"],
        "paired_variant_top1_hits": overall["paired_variant_top1_hits"],
        "paired_variant_top1_accuracy": overall["paired_variant_top1_accuracy"],
        "paired_variant_top3_hits": overall["paired_variant_top3_hits"],
        "paired_variant_top3_recall": overall["paired_variant_top3_recall"],
        "paired_variant_peer_confusions": overall["paired_variant_peer_confusions"],
        "paired_variant_peer_confusion_rate": overall["paired_variant_peer_confusion_rate"],
    }
    negative_summary = {
        "n_negative": overall["n_negative"],
        "negative_auto_select_false_triggers": overall["negative_auto_select_false_triggers"],
        "negative_auto_select_false_trigger_rate": overall[
            "negative_auto_select_false_trigger_rate"
        ],
        "negative_any_suggestion_count": overall["negative_any_suggestion_count"],
        "negative_any_suggestion_rate": overall["negative_any_suggestion_rate"],
    }
    top8_misses = [
        {
            "case_id": r["case_id"],
            "language": r["language"],
            "expected": r["expected"],
            "top3": r["ranked"][:3],
        }
        for r in records
        if r["split"] == "positive" and not r["top8_hit"]
    ]

    return {
        "arm": "A_deterministic_auto_suggest",
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "limit": int(limit),
        "paracelsus_version": __version__,
        "guard_version": GUARD_VERSION,
        "calculators_count": len(list_calculator_slugs()),
        "total_elapsed_ms": total_elapsed_ms,
        "latency_median_ms": overall["latency_median_ms"],
        "latency_p95_ms": overall["latency_p95_ms"],
        "overall": overall,
        "by_language": by_language,
        "paired_variants": paired_summary,
        "negative": negative_summary,
        "top8_misses": top8_misses,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    ov = summary["overall"]
    lines = [
        "# Suggest Router Benchmark v1 — Arm A Baseline (`Auto-Suggest`, `0 CU`)",
        "",
        f"- **Arm:** `{summary['arm']}`",
        f"- **Paracelsus / Guard / Calculators:** `{summary['paracelsus_version']}` / "
        f"`{summary['guard_version']}` / `{summary['calculators_count']}`",
        f"- **Dataset SHA-256:** `{summary['dataset_sha256']}`",
        f"- **Latency:** median `{summary['latency_median_ms']} ms`, "
        f"p95 `{summary['latency_p95_ms']} ms`, total `{summary['total_elapsed_ms']} ms`",
        "",
        (
            "| Split | Pos/Neg | Top-1 | Acc Top-1 | Top-3 | Top-5 | Top-8 "
            "| Auto Prec | Auto Cov | Neg Auto-FP | Neg Any-Sug |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in [
        ("**TOTAL**", ov),
        ("EN", summary["by_language"]["en"]),
        ("UK", summary["by_language"]["uk"]),
        ("RU", summary["by_language"]["ru"]),
    ]:
        n_pos = row["n_positive"]
        n_neg = row["n_negative"]
        lines.append(
            f"| {label} | {n_pos}/{n_neg} | "
            f"{row['top1_hits']}/{n_pos} ({row['top1_recall']:.2f}%) | "
            f"{row['acceptable_top1_hits']}/{n_pos} ({row['acceptable_top1_recall']:.2f}%) | "
            f"{row['top3_hits']}/{n_pos} ({row['top3_recall']:.2f}%) | "
            f"{row['top5_hits']}/{n_pos} ({row['top5_recall']:.2f}%) | "
            f"{row['top8_hits']}/{n_pos} ({row['top8_recall']:.2f}%) | "
            f"{row['auto_select_correct_total']}/{row['auto_select_triggered_total']} "
            f"({row['auto_select_precision']:.2f}%) | "
            f"{row['auto_select_positive_triggered']}/{n_pos} "
            f"({row['auto_select_coverage']:.2f}%) | "
            f"{row['negative_auto_select_false_triggers']}/{n_neg} "
            f"({row['negative_auto_select_false_trigger_rate']:.2f}%) | "
            f"{row['negative_any_suggestion_count']}/{n_neg} "
            f"({row['negative_any_suggestion_rate']:.2f}%) |"
        )
    pv = summary["paired_variants"]
    n_pv = pv["n_paired_variants"]
    lines.extend(
        [
            "",
            "## Paired Clinical Variants",
            f"- **Top-1 Accuracy:** `{pv['paired_variant_top1_hits']}/{n_pv} "
            f"({pv['paired_variant_top1_accuracy']:.2f}%)`",
            f"- **Top-3 Recall:** `{pv['paired_variant_top3_hits']}/{n_pv} "
            f"({pv['paired_variant_top3_recall']:.2f}%)`",
            f"- **Peer Confusion Rate:** `{pv['paired_variant_peer_confusions']}/{n_pv} "
            f"({pv['paired_variant_peer_confusion_rate']:.2f}%)`",
            "",
            f"## Top-8 Misses (`{len(summary['top8_misses'])}`)",
        ]
    )
    if summary["top8_misses"]:
        for m in summary["top8_misses"]:
            lines.append(
                f"- `{m['case_id']}` ({m['language']}): expected `{m['expected']}`, "
                f"top3={m['top3']}"
            )
    else:
        lines.append("- None (`0` misses)")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 0-CU deterministic Arm A Auto-Suggest benchmark."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    summary = evaluate_suggest_benchmark(args.dataset, limit=args.limit)
    md = render_markdown_report(summary)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "suggest_benchmark_arm_a.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (args.output_dir / "suggest_benchmark_arm_a.md").write_text(md, encoding="utf-8")

    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
