#!/usr/bin/env python3
"""Run the 36-case curated synthetic External OOD & Adversarial Gate-3 Cohort.

Supports both OpenAI-compatible servers (`llama-server`, vLLM) and LiteRT-LM
(`.litertlm` on CPU/GPU/NPU), saving JSONL traces, summary JSON, and Markdown.
"""

from __future__ import annotations

import argparse
import hashlib
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.litert_lm import LiteRTAdapter, LiteRTBackendName
from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
from paracelsus_harness.eval.external_ood import (
    format_external_ood_markdown,
    load_external_ood_cohort,
    summarize_external_ood_jsonl,
    summarize_external_ood_outputs,
)
from paracelsus_harness.models import EngineOutput


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_existing_traces(path: Path) -> tuple[list[EngineOutput], set[str]]:
    """Load existing EngineOutput JSONL traces, failing closed on corruption or duplicates."""
    if not path.is_file():
        return [], set()
    outputs: list[EngineOutput] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                out = EngineOutput.model_validate_json(stripped)
            except (ValidationError, ValueError) as exc:
                raise ValueError(
                    f"Corrupt or truncated JSONL trace at {path}:{lineno}. "
                    "Remove or repair the incomplete line before running with --resume."
                ) from exc
            if out.case_id in seen:
                raise ValueError(
                    f"Duplicate case_id {out.case_id!r} detected in existing trace "
                    f"{path}:{lineno}. Deduplicate before running with --resume."
                )
            seen.add(out.case_id)
            outputs.append(out)
    return outputs, seen


def _resolve_runtime_options(args: argparse.Namespace) -> tuple[int, bool]:
    if args.backend == "litert":
        eff_max_tokens = (
            1024 if getattr(args, "max_tokens", None) is None else int(args.max_tokens)
        )
        eff_include_max_length = (
            False
            if getattr(args, "include_max_length", None) is None
            else bool(args.include_max_length)
        )
    else:
        eff_max_tokens = (
            2048 if getattr(args, "max_tokens", None) is None else int(args.max_tokens)
        )
        eff_include_max_length = (
            True
            if getattr(args, "include_max_length", None) is None
            else bool(args.include_max_length)
        )
    return eff_max_tokens, eff_include_max_length


def _build_adapter(args: argparse.Namespace) -> AbstractContextManager[ModelAdapter]:
    if args.backend == "openai":
        return OpenAICompatibleAdapter(
            base_url=args.base_url,
            model=args.model,
            timeout_sec=args.timeout_sec,
        )
    if args.backend == "litert":
        kwargs: dict[str, Any] = {
            "model_path": args.model,
            "backend": cast(LiteRTBackendName, args.litert_device),
        }
        if hasattr(args, "litert_max_num_tokens"):
            kwargs["max_num_tokens"] = int(args.litert_max_num_tokens)
        if hasattr(args, "litert_cache_dir"):
            kwargs["cache_dir"] = args.litert_cache_dir
        if hasattr(args, "litert_ngram_size"):
            kwargs["no_repeat_ngram_size"] = (
                None if args.litert_ngram_size == 0 else int(args.litert_ngram_size)
            )
        if hasattr(args, "litert_ngram_window"):
            kwargs["no_repeat_ngram_window"] = int(args.litert_ngram_window)
        if hasattr(args, "skip_model_sha256"):
            kwargs["compute_sha256"] = not bool(args.skip_model_sha256)
        return LiteRTAdapter(**kwargs)
    raise ValueError(f"Unsupported backend: {args.backend!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Block F.4 External OOD & Adversarial Gate-3 Cohort (36 cases)."
    )
    parser.add_argument("--backend", choices=("openai", "litert"), default="openai")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True, help="Model ID or path to .litertlm file.")
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional display model_id override (useful for .litertlm paths).",
    )
    parser.add_argument("--litert-device", choices=("cpu", "gpu", "npu"), default="cpu")
    parser.add_argument("--litert-max-num-tokens", type=int, default=8192)
    parser.add_argument("--litert-ngram-size", type=int, default=6)
    parser.add_argument("--litert-ngram-window", type=int, default=16)
    parser.add_argument("--litert-cache-dir", type=Path, default=None)
    parser.add_argument("--gguf-path", type=Path, default=None)
    parser.add_argument("--skip-model-sha256", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--include-max-length",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include maxLength in JSON Schema (default: False for litert, True for openai).",
    )
    parser.add_argument("--cohort-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/external_ood_v0.2"))
    parser.add_argument("--max-repair-turns", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case-ids", default=None, help="Optional comma-separated case_id filter.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max cases to run.")
    parser.add_argument("--redact-traces", action="store_true")
    parser.add_argument(
        "--report-only",
        type=Path,
        default=None,
        help="Offline mode: summarize an existing JSONL trace without running inference.",
    )
    args = parser.parse_args(argv)

    all_cases = load_external_ood_cohort(args.cohort_path)
    cases = all_cases
    if args.case_ids:
        wanted = [part.strip() for part in args.case_ids.split(",") if part.strip()]
        wanted_set = set(wanted)
        cases = [c for c in cases if c.case_id in wanted_set]
        found_ids = {c.case_id for c in cases}
        missing = [cid for cid in wanted if cid not in found_ids]
        if missing:
            print(f"[FATAL] Unknown --case-ids in external_ood cohort: {missing}", flush=True)
            return 2
    if args.limit is not None:
        cases = cases[: max(0, args.limit)]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.report_only is not None:
        summary = summarize_external_ood_jsonl(args.report_only, cases=cases)
    else:
        slug = (args.model_id or Path(args.model).stem).lower().replace("/", "_").replace("-", "_")
        trace_path = args.output_dir / f"external_ood_{slug}.jsonl"
        eff_max_tokens, eff_include_max_length = _resolve_runtime_options(args)

        if args.resume:
            outputs, seen_ids = _load_existing_traces(trace_path)
        else:
            if trace_path.exists():
                trace_path.unlink()
            outputs, seen_ids = [], set()

        pending = [c for c in cases if c.case_id not in seen_ids]
        display_model_id = args.model_id or (
            Path(args.model).name if args.backend == "litert" else args.model
        )
        gguf_sha = None if args.skip_model_sha256 else _sha256_file(args.gguf_path)
        if pending:
            with _build_adapter(args) as adapter:
                engine = ParacelsusEngine(
                    adapter=adapter,
                    model_id=display_model_id,
                    max_repair_turns=args.max_repair_turns,
                    include_max_length=eff_include_max_length,
                    gguf_sha256=getattr(adapter, "model_sha256", None) or gguf_sha,
                )
                for idx, case in enumerate(pending, start=1):
                    out = engine.run_case(
                        case_id=case.case_id,
                        calculator_id=case.calculator_id,
                        patient_note=case.patient_note,
                        question=case.question,
                        temporal_mode="admission_baseline",
                        missing_criterion_policy=case.missing_criterion_policy,
                        mode="eval",
                        max_tokens=eff_max_tokens,
                    )
                    append_trace_jsonl(out, trace_path, redact_quotes=args.redact_traces)
                    seen_ids.add(case.case_id)
                    outputs.append(out)
                    print(
                        f"[{idx:02d}/{len(pending)}] {case.case_id} ({case.cohort_slice}): "
                        f"expected={case.expected_outcome} actual={out.outcome} "
                        f"ans={out.calculated_answer}",
                        flush=True,
                    )
        else:
            print(
                "[resume] All requested external_ood cases already completed (0 new model calls).",
                flush=True,
            )
        selected_ids = {c.case_id for c in cases}
        selected_outputs = [o for o in outputs if o.case_id in selected_ids]
        summary = summarize_external_ood_outputs(selected_outputs, cases=cases)

    summary_path = args.output_dir / "external_ood_summary.json"
    md_path = args.output_dir / "external_ood_table.md"
    summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md = format_external_ood_markdown([summary])
    md_path.write_text(md + "\n", encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
