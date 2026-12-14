#!/usr/bin/env python3
"""Run the 36-case curated synthetic External OOD & Adversarial Gate-3 Cohort.

Supports both OpenAI-compatible servers (`llama-server`, vLLM) and LiteRT-LM
(`.litertlm` on CPU/GPU/NPU), saving JSONL traces, summary JSON, and Markdown.
"""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from pathlib import Path
from typing import cast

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


def _build_adapter(args: argparse.Namespace) -> AbstractContextManager[ModelAdapter]:
    if args.backend == "openai":
        return OpenAICompatibleAdapter(
            base_url=args.base_url,
            model=args.model,
            timeout_sec=args.timeout_sec,
        )
    if args.backend == "litert":
        return LiteRTAdapter(
            model_path=args.model,
            backend=cast(LiteRTBackendName, args.litert_device),
            model_id=args.model_id or Path(args.model).name,
        )
    raise ValueError(f"Unsupported backend: {args.backend!r}")


def main() -> None:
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
    parser.add_argument("--litert-device", choices=("cpu", "gpu", "npu"), default="gpu")
    parser.add_argument("--cohort-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/external_ood_v0.2"))
    parser.add_argument("--max-repair-turns", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--redact-traces", action="store_true")
    parser.add_argument(
        "--report-only",
        type=Path,
        default=None,
        help="Offline mode: summarize an existing JSONL trace without running inference.",
    )
    args = parser.parse_args()

    cases = load_external_ood_cohort(args.cohort_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.report_only is not None:
        summary = summarize_external_ood_jsonl(args.report_only, cases=cases)
    else:
        slug = (args.model_id or Path(args.model).stem).lower().replace("/", "_").replace("-", "_")
        trace_path = args.output_dir / f"external_ood_{slug}.jsonl"
        if trace_path.exists():
            trace_path.unlink()

        outputs: list[EngineOutput] = []
        display_model_id = args.model_id or (
            Path(args.model).name if args.backend == "litert" else args.model
        )
        with _build_adapter(args) as adapter:
            engine = ParacelsusEngine(
                adapter=adapter,
                model_id=display_model_id,
                max_repair_turns=args.max_repair_turns,
            )
            for idx, case in enumerate(cases, start=1):
                out = engine.run_case(
                    case_id=case.case_id,
                    calculator_id=case.calculator_id,
                    patient_note=case.patient_note,
                    question=case.question,
                    temporal_mode="admission_baseline",
                    missing_criterion_policy=case.missing_criterion_policy,
                    mode="eval",
                )
                append_trace_jsonl(out, trace_path, redact_quotes=args.redact_traces)
                outputs.append(out)
                print(
                    f"[{idx:02d}/{len(cases)}] {case.case_id} ({case.cohort_slice}): "
                    f"expected={case.expected_outcome} actual={out.outcome} "
                    f"ans={out.calculated_answer}",
                    flush=True,
                )
        summary = summarize_external_ood_outputs(outputs, cases=cases)

    summary_path = args.output_dir / "external_ood_summary.json"
    md_path = args.output_dir / "external_ood_table.md"
    summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md = format_external_ood_markdown([summary])
    md_path.write_text(md + "\n", encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
