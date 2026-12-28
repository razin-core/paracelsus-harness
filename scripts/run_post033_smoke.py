#!/usr/bin/env python3
"""Runner for the 18-case Post-v0.3.3 Live Smoke Suite (v0.4.1 -> v0.4.5).

Verifies new calculators, Cyrillic Gate 1-3 hardening, negative-bound grading,
PARTIAL interval bounds, ClinicalFlags, and applicability_violation end-to-end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, cast

from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.litert_lm import LiteRTAdapter, LiteRTBackendName
from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.models import EngineOutput

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "eval" / "post_v033_live_smoke.jsonl"


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_post033_smoke_cases(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        cid = str(row["case_id"])
        if cid in seen:
            raise ValueError(f"Duplicate case_id {cid!r} in {path}:{lineno}")
        seen.add(cid)
        cases.append(row)
    return cases


def _load_existing_records(path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    if not path.is_file():
        return [], set()
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupt or truncated JSONL at {path}:{lineno} ({exc.msg})."
                ) from exc
            if not isinstance(row, dict) or not row.get("case_id"):
                raise ValueError(f"Invalid JSONL record without case_id at {path}:{lineno}.")
            cid = str(row["case_id"])
            if cid in seen:
                raise ValueError(f"Duplicate case_id {cid!r} in {path}:{lineno}.")
            seen.add(cid)
            records.append(row)
    return records, seen


def evaluate_post033_case(
    *,
    case: dict[str, Any],
    out: EngineOutput,
    wall_time_sec: float,
) -> dict[str, Any]:
    expected_outcome = str(case["expected_outcome"])
    actual_outcome = str(out.outcome)
    outcome_match = actual_outcome == expected_outcome

    gt = case.get("ground_truth")
    lo = case.get("lower_limit")
    hi = case.get("upper_limit")
    value_within_tolerance: bool | None = None
    if expected_outcome == "ANSWERED" and gt is not None:
        if actual_outcome == "ANSWERED" and out.calculated_answer is not None:
            value_within_tolerance = grade_prediction(
                float(out.calculated_answer),
                ground_truth=float(gt),
                lower_limit=float(lo) if lo is not None else None,
                upper_limit=float(hi) if hi is not None else None,
            )
        else:
            value_within_tolerance = False
    elif expected_outcome == "PARTIAL":
        if actual_outcome == "PARTIAL" and out.answer_bounds is not None:
            value_within_tolerance = (
                out.answer_bounds.min <= out.answer_bounds.max
                and (lo is None or abs(out.answer_bounds.min - float(lo)) <= 1e-6)
                and (hi is None or abs(out.answer_bounds.max - float(hi)) <= 1e-6)
            )
        else:
            value_within_tolerance = False

    expected_viols = set(case.get("expected_violation_codes") or [])
    all_viol_codes = {
        v.code for t in out.turns for v in t.guard_result.violations
    }
    violation_match: bool | None = None
    if expected_viols:
        violation_match = bool(all_viol_codes & expected_viols)

    expected_flags = set(case.get("expected_flags") or [])
    actual_flags = {f.flag_code for f in out.clinical_flags}
    flag_match: bool | None = None
    if expected_flags:
        flag_match = expected_flags.issubset(actual_flags)

    t0 = out.turns[0] if out.turns else None
    prompt_tokens = t0.metrics.prompt_tokens if t0 else 0
    cached_tokens = t0.metrics.cached_tokens if t0 else 0
    completion_tokens = sum(t.metrics.completion_tokens for t in out.turns)
    total_latency_ms = sum(t.metrics.total_latency_ms for t in out.turns)
    prefill_ms = t0.metrics.prefill_ms if t0 else 0.0
    decode_tok_s = t0.metrics.decode_tok_s if t0 else 0.0

    passed = (
        outcome_match
        and (value_within_tolerance is not False)
        and (violation_match is not False)
        and (flag_match is not False)
    )

    return {
        "case_id": out.case_id,
        "feature_tag": str(case["feature_tag"]),
        "calculator_id": str(case["calculator_id"]),
        "expected_outcome": expected_outcome,
        "actual_outcome": actual_outcome,
        "outcome_match": outcome_match,
        "calculated_answer": out.calculated_answer,
        "ground_truth": gt,
        "value_within_tolerance": value_within_tolerance,
        "answer_bounds": (
            {"min": out.answer_bounds.min, "max": out.answer_bounds.max}
            if out.answer_bounds is not None
            else None
        ),
        "violation_codes": sorted(all_viol_codes),
        "violation_match": violation_match,
        "clinical_flags": sorted(actual_flags),
        "flag_match": flag_match,
        "passed": passed,
        "num_turns_used": len(out.turns),
        "terminal_error_code": out.terminal_error_code,
        "guard_version": out.provenance.guard_version,
        "llama_server_version": out.provenance.llama_server_version,
        "gguf_sha256": out.provenance.gguf_sha256,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "prompt_ge_cached": prompt_tokens >= cached_tokens,
        "completion_tokens": completion_tokens,
        "total_latency_ms": round(total_latency_ms, 3),
        "prefill_ms": round(prefill_ms, 3),
        "decode_tok_s": round(decode_tok_s, 3),
        "wall_time_sec": round(wall_time_sec, 3),
        "raw_turns": [
            {
                "turn": t.turn_index,
                "raw_response": t.raw_response_text,
                "guard_status": t.guard_result.status,
                "violations": [f"{v.field_name}:{v.code}" for v in t.guard_result.violations],
            }
            for t in out.turns
        ],
    }


def summarize_post033_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_tag[str(r["feature_tag"])].append(r)
    tag_summary: dict[str, dict[str, int]] = {}
    for tag, rows in sorted(by_tag.items()):
        tag_summary[tag] = {
            "passed": sum(1 for r in rows if r.get("passed")),
            "total": len(rows),
        }
    return {
        "total": len(records),
        "passed": sum(1 for r in records if r.get("passed")),
        "by_feature_tag": tag_summary,
        "gguf_sha256_populated": sum(1 for r in records if r.get("gguf_sha256")),
        "prompt_ge_cached_ok": sum(1 for r in records if r.get("prompt_ge_cached")),
    }


def _build_adapter(args: argparse.Namespace) -> AbstractContextManager[ModelAdapter]:
    if args.backend == "openai":
        return OpenAICompatibleAdapter(
            base_url=args.base_url,
            model=args.model,
            timeout_sec=args.timeout_sec,
            backend_profile="llama_server",
        )
    if args.backend == "litert":
        model_path = args.litert_model or Path(args.model)
        ngram_size = None if args.litert_ngram_size == 0 else int(args.litert_ngram_size)
        return LiteRTAdapter(
            model_path=model_path,
            backend=cast(LiteRTBackendName, args.litert_device),
            max_num_tokens=int(args.litert_max_num_tokens),
            cache_dir=args.litert_cache_dir,
            no_repeat_ngram_size=ngram_size,
            no_repeat_ngram_window=int(args.litert_ngram_window),
            compute_sha256=not bool(args.skip_model_sha256),
        )
    raise ValueError(f"Unsupported backend: {args.backend!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 18-case Post-v0.3.3 Live Smoke Suite.")
    parser.add_argument("--backend", choices=("openai", "litert"), default="openai")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="medgemma-2-E4B-it")
    parser.add_argument("--model-label", default="medgemma_post033_smoke")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gguf-path", type=Path, default=None)
    parser.add_argument("--skip-model-sha256", action="store_true")
    parser.add_argument("--max-repair-turns", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--include-max-length",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--litert-model", type=Path, default=None)
    parser.add_argument("--litert-device", choices=("cpu", "gpu", "npu"), default="cpu")
    parser.add_argument("--litert-max-num-tokens", type=int, default=8192)
    parser.add_argument("--litert-ngram-size", type=int, default=6)
    parser.add_argument("--litert-ngram-window", type=int, default=16)
    parser.add_argument("--litert-cache-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    eff_max_tokens = (
        (1024 if args.backend == "litert" else 2048)
        if args.max_tokens is None
        else int(args.max_tokens)
    )
    eff_include_max_length = (
        (args.backend != "litert")
        if args.include_max_length is None
        else bool(args.include_max_length)
    )

    cases = load_post033_smoke_cases(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.resume:
        records, seen_ids = _load_existing_records(args.output)
    else:
        if args.output.exists():
            args.output.unlink()
        records, seen_ids = [], set()

    pending = [c for c in cases if str(c["case_id"]) not in seen_ids]
    gguf_sha = None if args.skip_model_sha256 else _sha256_file(args.gguf_path)

    if pending:
        with _build_adapter(args) as adapter:
            engine = ParacelsusEngine(
                adapter=adapter,
                model_id=args.model_label,
                max_repair_turns=args.max_repair_turns,
                include_max_length=eff_include_max_length,
                gguf_sha256=getattr(adapter, "model_sha256", None) or gguf_sha,
            )
            with args.output.open("a", encoding="utf-8") as fh:
                for idx, case in enumerate(pending, start=1):
                    t0 = time.perf_counter()
                    out = engine.run_case(
                        case_id=str(case["case_id"]),
                        calculator_id=str(case["calculator_id"]),
                        patient_note=str(case["patient_note"]),
                        question=str(case.get("question") or ""),
                        temporal_mode="admission_baseline",
                        missing_criterion_policy="strict_clinical",
                        mode="eval",
                        max_tokens=eff_max_tokens,
                    )
                    dt = time.perf_counter() - t0
                    rec = evaluate_post033_case(case=case, out=out, wall_time_sec=dt)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                    records.append(rec)
                    status_lbl = "PASS" if rec["passed"] else "FAIL"
                    print(
                        f"[post033 {idx:02d}/{len(pending):02d}] {rec['case_id']} "
                        f"({rec['feature_tag']}/{rec['calculator_id']}): {status_lbl} "
                        f"out={rec['actual_outcome']} ans={rec['calculated_answer']} dt={dt:.1f}s",
                        flush=True,
                    )
    else:
        print("[resume] All Post-v0.3.3 smoke cases already completed (0 new calls).", flush=True)

    summary = summarize_post033_records(records)
    print("\n=== Post-v0.3.3 Live Smoke Summary ===", flush=True)
    for tag, counts in summary["by_feature_tag"].items():
        print(f"  {tag}: {counts['passed']}/{counts['total']}", flush=True)
    print(
        f"  TOTAL: {summary['passed']}/{summary['total']} | "
        f"gguf_sha256={summary['gguf_sha256_populated']}/{summary['total']} | "
        f"prompt>=cached={summary['prompt_ge_cached_ok']}/{summary['total']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
