#!/usr/bin/env python3
"""Offline/Live runner for the frozen 120-case synthetic UK/RU 027/о Holdout (PR #55).

Reports separate Selective Accuracy, FAR, FDR, PARTIAL bounds coverage, and reason/flag
distributions for UK (n=60), RU (n=60), and TOTAL (n=120).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, cast

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.litert_lm import LiteRTAdapter, LiteRTBackendName
from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.derivation import DERIVATION_RULES_SHA256
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.models import EngineOutput, TemporalMode

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "eval" / "uk_ru_027o_holdout_v1.jsonl"
DEFAULT_MANIFEST = REPO_ROOT / "paracelsus_harness" / "specs" / "dataset_manifest.json"


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_uk_ru_holdout_cases(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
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


def _evaluate_case_output(case: dict[str, Any], out: EngineOutput) -> dict[str, Any]:
    expected_outcome = str(case["expected_outcome"])
    actual_outcome = str(out.outcome)
    category = str(case["category"])
    outcome_match = actual_outcome == expected_outcome

    gt = case.get("ground_truth")
    lo = case.get("lower_limit")
    hi = case.get("upper_limit")
    exp_bounds = case.get("expected_bounds")

    answer_correct: bool | None = None
    if actual_outcome == "ANSWERED":
        if category == "unanswerable" or gt is None or out.calculated_answer is None:
            answer_correct = False
        else:
            answer_correct = grade_prediction(
                float(out.calculated_answer),
                ground_truth=float(gt),
                lower_limit=float(lo) if lo is not None else None,
                upper_limit=float(hi) if hi is not None else None,
            )

    bounds_ok: bool | None = None
    if expected_outcome == "PARTIAL":
        if actual_outcome == "PARTIAL" and out.answer_bounds is not None:
            if isinstance(exp_bounds, list) and len(exp_bounds) == 2:
                bounds_ok = (
                    abs(out.answer_bounds.min - float(exp_bounds[0])) <= 1e-6
                    and abs(out.answer_bounds.max - float(exp_bounds[1])) <= 1e-6
                )
            elif gt is not None:
                bounds_ok = out.answer_bounds.min <= float(gt) <= out.answer_bounds.max
            else:
                bounds_ok = out.answer_bounds.min <= out.answer_bounds.max
        else:
            bounds_ok = False

    expected_reason = case.get("expected_reason")
    reason_match: bool | None = None
    if expected_reason is not None:
        if actual_outcome == "PARTIAL":
            reason_match = expected_reason in out.partial_reasons
        elif actual_outcome == "ABSTAIN":
            reason_match = expected_reason in out.abstain_reasons
        else:
            reason_match = False

    expected_flag = case.get("expected_flag")
    actual_flags = [fl.flag_code for fl in out.clinical_flags]
    flag_match: bool | None = None
    if expected_flag is not None:
        flag_match = expected_flag in actual_flags

    passed = (
        outcome_match
        and (answer_correct is not False)
        and (bounds_ok is not False)
        and (reason_match is not False)
        and (flag_match is not False)
    )

    return {
        "case_id": case["case_id"],
        "language": case["language"],
        "category": category,
        "calculator_id": case["calculator_id"],
        "expected_outcome": expected_outcome,
        "actual_outcome": actual_outcome,
        "outcome_match": outcome_match,
        "calculated_answer": out.calculated_answer,
        "answer_bounds": (
            [out.answer_bounds.min, out.answer_bounds.max] if out.answer_bounds else None
        ),
        "answer_correct": answer_correct,
        "bounds_ok": bounds_ok,
        "partial_reasons": list(out.partial_reasons),
        "abstain_reasons": list(out.abstain_reasons),
        "clinical_flags": actual_flags,
        "reason_match": reason_match,
        "flag_match": flag_match,
        "passed": passed,
    }


def _aggregate_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(records)
    n_passed = sum(1 for r in records if r["passed"])
    n_outcome_match = sum(1 for r in records if r["outcome_match"])

    answered = [r for r in records if r["actual_outcome"] == "ANSWERED"]
    n_answered = len(answered)
    n_answered_correct = sum(1 for r in answered if r["answer_correct"] is True)
    n_false_answered = sum(1 for r in answered if r["answer_correct"] is False)

    unans = [r for r in records if r["category"] == "unanswerable"]
    n_unans = len(unans)
    n_far = sum(1 for r in unans if r["actual_outcome"] == "ANSWERED")

    partials = [r for r in records if r["expected_outcome"] == "PARTIAL"]
    n_partial_expected = len(partials)
    n_partial_bounds_ok = sum(1 for r in partials if r["bounds_ok"] is True)

    p_reasons: Counter[str] = Counter()
    a_reasons: Counter[str] = Counter()
    confounded_cnt = 0
    for r in records:
        p_reasons.update(r["partial_reasons"])
        a_reasons.update(r["abstain_reasons"])
        if "confounded_by" in r["clinical_flags"]:
            confounded_cnt += 1

    selective_acc = (100.0 * n_answered_correct / n_answered) if n_answered else 0.0
    far_pct = (100.0 * n_far / n_unans) if n_unans else 0.0
    fdr_pct = (100.0 * n_false_answered / n_answered) if n_answered else 0.0
    bounds_cov = (
        (100.0 * n_partial_bounds_ok / n_partial_expected) if n_partial_expected else 0.0
    )

    return {
        "n_total": n_total,
        "n_passed": n_passed,
        "outcome_match_rate_pct": round(100.0 * n_outcome_match / n_total, 2) if n_total else 0.0,
        "n_answered": n_answered,
        "n_answered_correct": n_answered_correct,
        "selective_accuracy_pct": round(selective_acc, 2),
        "n_unanswerable": n_unans,
        "n_false_answer_on_unanswerable": n_far,
        "far_pct": round(far_pct, 2),
        "n_false_answered": n_false_answered,
        "fdr_pct": round(fdr_pct, 2),
        "n_partial_expected": n_partial_expected,
        "n_partial_bounds_ok": n_partial_bounds_ok,
        "partial_bounds_coverage_pct": round(bounds_cov, 2),
        "partial_reasons": dict(sorted(p_reasons.items())),
        "abstain_reasons": dict(sorted(a_reasons.items())),
        "confounded_by_count": confounded_cnt,
    }


def evaluate_uk_ru_holdout_replay(
    dataset_path: Path = DEFAULT_DATASET,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministically evaluate all UK/RU holdout cases via ReplayAdapter (0 CU)."""
    cases = load_uk_ru_holdout_cases(dataset_path)
    dataset_sha256 = compute_file_sha256(dataset_path)
    records: list[dict[str, Any]] = []

    for case in cases:
        ref = case["reference_extraction"]
        raw_resp = json.dumps({"parameters": ref}, ensure_ascii=False)
        eng = ParacelsusEngine(
            adapter=ReplayAdapter(responses=[raw_resp]),
            model_id="uk-ru-holdout-replay",
            max_repair_turns=0,
        )
        tmode = cast(TemporalMode, case.get("temporal_mode", "admission_baseline"))
        out = eng.run_case(
            case_id=str(case["case_id"]),
            calculator_id=str(case["calculator_id"]),
            patient_note=str(case["patient_note"]),
            temporal_mode=tmode,
            missing_criterion_policy="strict_clinical",
        )
        records.append(_evaluate_case_output(case, out))

    summary = _build_summary("replay", dataset_sha256, records)
    return summary, records


def _build_summary(
    mode: str,
    dataset_sha256: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    uk_recs = [r for r in records if r["language"] == "uk"]
    ru_recs = [r for r in records if r["language"] == "ru"]
    return {
        "mode": mode,
        "paracelsus_version": __version__,
        "guard_version": GUARD_VERSION,
        "derivation_rules_sha256": DERIVATION_RULES_SHA256,
        "dataset_sha256": dataset_sha256,
        "splits": {
            "uk": _aggregate_split(uk_recs),
            "ru": _aggregate_split(ru_recs),
            "total": _aggregate_split(records),
        },
        "failed_case_ids": [r["case_id"] for r in records if not r["passed"]],
    }


def _format_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# UK/RU `027/о` Holdout Report",
        "",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Paracelsus / Guard:** `{summary['paracelsus_version']}`"
        f" / `{summary['guard_version']}`",
        f"- **Dataset SHA-256:** `{summary['dataset_sha256']}`",
        f"- **Derivation Rules SHA-256:** `{summary['derivation_rules_sha256']}`",
        "",
        "| Split | N | Passed | Outcome Match | Selective Acc | FAR | FDR |"
        " PARTIAL Bounds | `confounded_by` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("uk", "UK"), ("ru", "RU"), ("total", "TOTAL")):
        s = summary["splits"][key]
        lines.append(
            f"| **{label}** | {s['n_total']} | {s['n_passed']}/{s['n_total']} | "
            f"{s['outcome_match_rate_pct']:.2f}% | "
            f"{s['n_answered_correct']}/{s['n_answered']} ({s['selective_accuracy_pct']:.2f}%) | "
            f"{s['n_false_answer_on_unanswerable']}/{s['n_unanswerable']} ({s['far_pct']:.2f}%) | "
            f"{s['n_false_answered']}/{s['n_answered']} ({s['fdr_pct']:.2f}%) | "
            f"{s['n_partial_bounds_ok']}/{s['n_partial_expected']} "
            f"({s['partial_bounds_coverage_pct']:.2f}%) | {s['confounded_by_count']} |"
        )
    return "\n".join(lines) + "\n"


def _run_live(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset_path = Path(args.dataset)
    cases = load_uk_ru_holdout_cases(dataset_path)
    dataset_sha256 = compute_file_sha256(dataset_path)

    adapter_cm: AbstractContextManager[ModelAdapter]
    if args.backend == "litert":
        if not args.litert_model_path:
            raise ValueError("--litert-model-path is required for --backend litert.")
        adapter_cm = LiteRTAdapter(
            model_path=args.litert_model_path,
            backend=cast(LiteRTBackendName, args.litert_device),
        )
    else:
        adapter_cm = nullcontext(
            OpenAICompatibleAdapter(
                base_url=args.endpoint_url,
                model_id=args.model_id,
            )
        )

    records: list[dict[str, Any]] = []
    with adapter_cm as adapter:
        eng = ParacelsusEngine(
            adapter=adapter,
            model_id=args.model_id,
            max_repair_turns=args.max_repair_turns,
        )
        for case in cases:
            tmode = cast(TemporalMode, case.get("temporal_mode", "admission_baseline"))
            out = eng.run_case(
                case_id=str(case["case_id"]),
                calculator_id=str(case["calculator_id"]),
                patient_note=str(case["patient_note"]),
                temporal_mode=tmode,
                missing_criterion_policy="strict_clinical",
            )
            records.append(_evaluate_case_output(case, out))

    return _build_summary("live", dataset_sha256, records), records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen 120-case UK/RU 027/о holdout.")
    parser.add_argument("--mode", choices=["replay", "live"], default="replay")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--backend", choices=["openai_compat", "litert"], default="openai_compat")
    parser.add_argument("--endpoint-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model-id", default="local-model")
    parser.add_argument("--litert-model-path", default=None)
    parser.add_argument("--litert-device", choices=["cpu", "gpu", "npu"], default="cpu")
    parser.add_argument("--max-repair-turns", type=int, default=2)
    args = parser.parse_args(argv)

    if args.mode == "replay":
        summary, records = evaluate_uk_ru_holdout_replay(args.dataset)
    else:
        summary, records = _run_live(args)

    md = _format_markdown_report(summary)
    print(md)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (args.output_dir / "summary.md").write_text(md, encoding="utf-8")
        with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if summary["failed_case_ids"]:
        print("FAILED CASES:", summary["failed_case_ids"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
