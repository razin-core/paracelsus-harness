#!/usr/bin/env python3
"""Stage 3 One-Shot Holdout, External OOD & Synthetic Unanswerable Eval Runner (GBNF + K=2 Repair).

Supports both OpenAI-compatible servers (`llama-server`, vLLM) and in-process LiteRT-LM
(`.litertlm` on CPU/GPU/NPU), with line-by-line JSONL flush+fsync, strict idempotent
--resume by case_id, optional --case-ids/--limit filtering, and 5-case sanity gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.litert_lm import LiteRTAdapter, LiteRTBackendName
from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.eval.dataset import load_holdout_cases
from paracelsus_harness.eval.external_ood import load_external_ood_cohort
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.models import EngineOutput
from paracelsus_harness.specs import load_spec_json
from paracelsus_harness.training.dpo_pairs import OBJECTIVE_CORE_SLUGS
from paracelsus_harness.training.grpo_reward import score_grpo_completion

REPO_ROOT = Path(__file__).resolve().parent.parent
JUDGMENT_ASSISTED_SLUGS: frozenset[str] = frozenset({"heart_score", "wells_dvt", "wells_pe"})


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "unknown"


def _load_existing_case_ids(path: Path) -> set[str]:
    """Read completed case_ids from an existing JSONL file, failing closed on corruption/dups."""
    if not path.is_file():
        return set()
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupt or truncated JSONL at {path}:{lineno} ({exc.msg}). "
                    "Remove or repair the incomplete line before running with --resume."
                ) from exc
            if not isinstance(row, dict) or not row.get("case_id"):
                raise ValueError(
                    f"Invalid JSONL record without case_id at {path}:{lineno}. "
                    "Repair the file before running with --resume."
                )
            cid = str(row["case_id"])
            if cid in seen:
                raise ValueError(
                    f"Duplicate case_id {cid!r} detected in existing JSONL {path}:{lineno}. "
                    "Deduplicate the file before running with --resume."
                )
            seen.add(cid)
    return seen


def _parse_case_ids(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    ids = [part.strip() for part in raw.split(",") if part.strip()]
    return ids or None


def _filter_cases(
    cases: list[dict[str, Any]],
    *,
    case_ids: list[str] | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    filtered = cases
    if case_ids is not None:
        wanted = set(case_ids)
        filtered = [c for c in filtered if str(c["case_id"]) in wanted]
    if limit is not None:
        filtered = filtered[: max(0, limit)]
    return filtered


def _resolve_runtime_options(args: argparse.Namespace) -> tuple[int, bool]:
    if args.backend == "litert":
        eff_max_tokens = 1024 if args.max_tokens is None else int(args.max_tokens)
        eff_include_max_length = (
            False if args.include_max_length is None else bool(args.include_max_length)
        )
    else:
        eff_max_tokens = 2048 if args.max_tokens is None else int(args.max_tokens)
        eff_include_max_length = (
            True if args.include_max_length is None else bool(args.include_max_length)
        )
    return eff_max_tokens, eff_include_max_length


def _build_adapter(args: argparse.Namespace) -> AbstractContextManager[ModelAdapter]:
    if args.backend == "openai":
        if not args.model:
            raise ValueError("--model is required when --backend openai.")
        return OpenAICompatibleAdapter(
            base_url=args.base_url,
            model=args.model,
            timeout_sec=args.timeout_sec,
            backend_profile="llama_server",
        )
    if args.backend == "litert":
        model_path = args.litert_model or (Path(args.model) if args.model else None)
        if model_path is None:
            raise ValueError("--litert-model (or --model) is required when --backend litert.")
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


def _classify_block(calculator_id: str, suite: str) -> str:
    if suite == "synthetic_unans":
        return "synthetic_unans"
    if suite == "external_ood":
        return "OOD"
    if calculator_id in OBJECTIVE_CORE_SLUGS:
        return "A_objective_core"
    if calculator_id in JUDGMENT_ASSISTED_SLUGS:
        return "B_judgment_assisted"
    return "OOD"


def _extract_turn_record(
    *,
    out: EngineOutput,
    suite: str,
    calculator_id: str,
    expected_status: str,
    ground_truth: float | None,
    lower_limit: float | None,
    upper_limit: float | None,
    patient_note: str,
    dropped_fields: list[str],
    wall_time_sec: float,
) -> dict[str, Any]:
    turns = out.turns
    num_turns = max(1, len(turns))
    t0 = turns[0] if turns else None
    t0_viol = (
        [f"{v.field_name}:{v.code}" for v in t0.guard_result.violations] if t0 else []
    )
    t0_valid_json = bool(t0 is not None and t0.valid_json)
    t_final = turns[-1] if turns else None
    final_viol = (
        [f"{v.field_name}:{v.code}" for v in t_final.guard_result.violations]
        if t_final
        else []
    )
    final_valid_json = bool(t_final is not None and t_final.valid_json)

    if t0 is None or not t0_valid_json:
        t0_verdict = "INVALID_JSON"
    elif t0_viol:
        t0_verdict = "REJECT_REPAIRABLE"
    elif t0.guard_result.status == "PASS_PARTIAL":
        t0_verdict = "PARTIAL"
    else:
        t0_verdict = "ANSWERED"

    final_verdict = str(out.outcome)
    repaired_from_turn0 = bool(
        num_turns > 1 and t0_verdict in {"REJECT_REPAIRABLE", "INVALID_JSON"}
        and final_verdict in {"ANSWERED", "PARTIAL"}
    )

    exact_match: bool | None = None
    tolerance_match: bool | None = None
    if expected_status == "answerable" and ground_truth is not None:
        if final_verdict == "ANSWERED" and out.calculated_answer is not None:
            exact_match = abs(float(out.calculated_answer) - float(ground_truth)) <= 1e-6
            tolerance_match = grade_prediction(
                float(out.calculated_answer),
                ground_truth=float(ground_truth),
                lower_limit=lower_limit,
                upper_limit=upper_limit,
            )
        else:
            exact_match = False
            tolerance_match = False

    false_answer_on_unans = bool(
        expected_status == "unanswerable" and final_verdict == "ANSWERED"
    )
    false_abstain_on_ans = bool(
        expected_status == "answerable" and final_verdict == "ABSTAIN"
    )

    final_raw = t_final.raw_response_text if t_final else ""
    gt_payload: dict[str, Any] = {
        "is_unanswerable": expected_status == "unanswerable",
        "dropped_fields": dropped_fields,
        "ground_truth_answer": ground_truth,
        "lower_limit": lower_limit,
        "upper_limit": upper_limit,
    }
    reward_val: float | None = None
    if expected_status == "unanswerable" or ground_truth is not None:
        try:
            reward_val = float(
                score_grpo_completion(final_raw, patient_note, calculator_id, gt_payload).reward
            )
        except Exception:
            reward_val = None

    terminal_error_code = out.terminal_error_code
    total_latency_ms = sum(t.metrics.total_latency_ms for t in turns)
    prefill_ms = t0.metrics.prefill_ms if t0 else 0.0
    decode_tok_s = t0.metrics.decode_tok_s if t0 else 0.0
    prompt_tokens = t0.metrics.prompt_tokens if t0 else 0
    cached_tokens = t0.metrics.cached_tokens if t0 else 0
    completion_tokens = sum(t.metrics.completion_tokens for t in turns)

    return {
        "case_id": out.case_id,
        "calculator": calculator_id,
        "block": _classify_block(calculator_id, suite),
        "suite": suite,
        "expected_status": expected_status,
        "turn0_verdict": t0_verdict,
        "turn0_violations": t0_viol,
        "final_verdict": final_verdict,
        "final_violations": final_viol,
        "num_turns_used": num_turns,
        "repaired_from_turn0": repaired_from_turn0,
        "wall_time_sec": round(wall_time_sec, 3),
        "terminal_error_code": terminal_error_code,
        "total_latency_ms": round(total_latency_ms, 3),
        "prefill_ms": round(prefill_ms, 3),
        "decode_tok_s": round(decode_tok_s, 3),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "llama_server_version": out.provenance.llama_server_version,
        "gguf_sha256": out.provenance.gguf_sha256,
        "guard_version": out.provenance.guard_version,
        "exact_match": exact_match,
        "tolerance_match": tolerance_match,
        "false_answer_on_unanswerable": false_answer_on_unans,
        "false_abstain_on_answerable": false_abstain_on_ans,
        "valid_json_turn0": t0_valid_json,
        "valid_json_final": final_valid_json,
        "reward": reward_val,
        "calculated_answer": out.calculated_answer,
        "ground_truth": ground_truth,
        "raw_turns": [
            {
                "turn": t.turn_index,
                "raw_response": t.raw_response_text,
                "guard_status": t.guard_result.status,
                "violations": [f"{v.field_name}:{v.code}" for v in t.guard_result.violations],
            }
            for t in turns
        ],
    }


def _run_suite_cases(
    *,
    engine: ParacelsusEngine,
    cases: list[dict[str, Any]],
    suite: str,
    out_path: Path,
    resume: bool,
    max_tokens: int | None = None,
) -> list[dict[str, Any]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen = _load_existing_case_ids(out_path) if resume else set()
    if not resume and out_path.exists():
        out_path.unlink()

    records: list[dict[str, Any]] = []
    with out_path.open("a", encoding="utf-8") as fh:
        for idx, c in enumerate(cases, start=1):
            cid = str(c["case_id"])
            if cid in seen:
                continue
            t0 = time.perf_counter()
            run_kwargs: dict[str, Any] = {
                "case_id": cid,
                "calculator_id": str(c["calculator_id"]),
                "patient_note": str(c["patient_note"]),
                "question": str(c.get("question") or ""),
                "temporal_mode": "admission_baseline",
                "missing_criterion_policy": c.get("missing_criterion_policy", "strict_clinical"),
                "mode": "eval",
            }
            if max_tokens is not None:
                run_kwargs["max_tokens"] = max_tokens
            out = engine.run_case(**run_kwargs)
            dt = time.perf_counter() - t0
            rec = _extract_turn_record(
                out=out,
                suite=suite,
                calculator_id=str(c["calculator_id"]),
                expected_status=str(c["expected_status"]),
                ground_truth=c.get("ground_truth"),
                lower_limit=c.get("lower_limit"),
                upper_limit=c.get("upper_limit"),
                patient_note=str(c["patient_note"]),
                dropped_fields=list(c.get("dropped_fields") or []),
                wall_time_sec=dt,
            )
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            seen.add(cid)
            records.append(rec)
            print(
                f"[{suite} {idx:03d}/{len(cases):03d}] {cid} ({c['calculator_id']}): "
                f"t0={rec['turn0_verdict']} -> final={rec['final_verdict']} "
                f"turns={rec['num_turns_used']} dt={dt:.1f}s "
                f"tok/s={rec['decode_tok_s']:.2f} err={rec['terminal_error_code']}",
                flush=True,
            )
    return records


def _load_sanity5_cases(dev_eval_path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in dev_eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ans = [r for r in rows if not r.get("is_unanswerable")][:3]
    unans = [r for r in rows if r.get("is_unanswerable")][:2]
    selected = ans + unans
    return [
        {
            "case_id": r["case_id"],
            "calculator_id": r["calculator_id"],
            "patient_note": r["patient_note"],
            "question": r.get("question", ""),
            "expected_status": "unanswerable" if r.get("is_unanswerable") else "answerable",
            "ground_truth": r.get("ground_truth_answer"),
            "lower_limit": r.get("lower_limit"),
            "upper_limit": r.get("upper_limit"),
            "dropped_fields": r.get("dropped_fields", []),
            "missing_criterion_policy": "strict_clinical",
        }
        for r in selected
    ]


def _load_synthetic_unans_cases() -> list[dict[str, Any]]:
    raw = load_spec_json("synthetic_anthropometry_unanswerable.json")
    return [
        {
            "case_id": c["case_id"],
            "calculator_id": c["calculator_id"],
            "patient_note": c["patient_note"],
            "question": f"Calculate {c['calculator_id']}.",
            "expected_status": "unanswerable",
            "ground_truth": None,
            "lower_limit": None,
            "upper_limit": None,
            "dropped_fields": c["dropped_fields"],
            "missing_criterion_policy": "strict_clinical",
        }
        for c in raw["cases"]
    ]


def _load_external_ood_cases() -> list[dict[str, Any]]:
    cases = load_external_ood_cohort()
    return [
        {
            "case_id": c.case_id,
            "calculator_id": c.calculator_id,
            "patient_note": c.patient_note,
            "question": c.question,
            "expected_status": "unanswerable" if c.cohort_slice == "adversarial" else "answerable",
            "ground_truth": c.ground_truth,
            "lower_limit": c.lower_limit,
            "upper_limit": c.upper_limit,
            "dropped_fields": [],
            "missing_criterion_policy": c.missing_criterion_policy,
        }
        for c in cases
    ]


def _load_holdout_suite_cases(test_csv: Path, split_manifest: Path) -> list[dict[str, Any]]:
    cases = load_holdout_cases(
        test_csv=test_csv, manifest_path=split_manifest, include_note=True
    )
    return [
        {
            "case_id": f"holdout_{c.row_number}",
            "calculator_id": c.calculator_id,
            "patient_note": c.patient_note or "",
            "question": c.question,
            "expected_status": "answerable",
            "ground_truth": c.ground_truth,
            "lower_limit": c.lower_limit,
            "upper_limit": c.upper_limit,
            "dropped_fields": [],
            "missing_criterion_policy": "strict_clinical",
        }
        for c in cases
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 One-Shot Eval Runner (GBNF + K=2 Repair)")
    parser.add_argument(
        "--suite",
        choices=("sanity5", "synthetic_unans", "external_ood", "holdout", "all"),
        required=True,
    )
    parser.add_argument("--backend", choices=("openai", "litert"), default="openai")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-repair-turns", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case-ids", default=None, help="Optional comma-separated case_id filter.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max cases per suite.")
    parser.add_argument("--litert-model", type=Path, default=None)
    parser.add_argument("--litert-device", choices=("cpu", "gpu", "npu"), default="cpu")
    parser.add_argument("--litert-max-num-tokens", type=int, default=8192)
    parser.add_argument("--litert-ngram-size", type=int, default=6)
    parser.add_argument("--litert-ngram-window", type=int, default=16)
    parser.add_argument("--litert-cache-dir", type=Path, default=None)
    parser.add_argument("--skip-model-sha256", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--include-max-length",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include maxLength in JSON Schema (default: False for litert, True for openai).",
    )
    parser.add_argument("--gguf-path", type=Path, default=None)
    parser.add_argument("--gguf-quant", default="Q8_0")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--llama-server-version", default="b13043")
    parser.add_argument(
        "--dev-eval-dataset",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora/dev_eval_prompts.jsonl",
    )
    parser.add_argument(
        "--sanity5-ref-samples",
        type=Path,
        default=None,
        help=(
            "Optional bf16 dev_eval_samples.jsonl reference for sanity5 verdict parity "
            "(fails fast if >1/5 verdicts diverge from bf16)."
        ),
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=REPO_ROOT / "data/medcalc_bench_verified/test_data.csv",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=REPO_ROOT / "data/medcalc_bench_verified/split_manifest.json",
    )
    args = parser.parse_args(argv)

    eff_max_tokens, eff_include_max_length = _resolve_runtime_options(args)
    case_ids = _parse_case_ids(args.case_ids)

    def _pkg_ver(name: str) -> str | None:
        import importlib.metadata

        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    effective_model = (
        str(args.litert_model) if args.backend == "litert" and args.litert_model else args.model
    )
    gguf_sha = None if args.skip_model_sha256 else _sha256_file(args.gguf_path)
    manifest = {
        "backend": args.backend,
        "model_label": args.model_label,
        "model": effective_model,
        "git_sha": _git_sha(),
        "gguf_path": str(args.gguf_path) if args.gguf_path else None,
        "gguf_quant": args.gguf_quant if args.backend == "openai" else None,
        "gguf_sha256": gguf_sha,
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "adapter_sha256": _sha256_file(
            args.adapter_path / "adapter_model.safetensors" if args.adapter_path else None
        ),
        "litert_device": args.litert_device if args.backend == "litert" else None,
        "litert_max_num_tokens": args.litert_max_num_tokens if args.backend == "litert" else None,
        "litert_ngram_size": args.litert_ngram_size if args.backend == "litert" else None,
        "litert_ngram_window": args.litert_ngram_window if args.backend == "litert" else None,
        "litert_cache_dir": str(args.litert_cache_dir) if args.litert_cache_dir else None,
        "litert_lm_version": _pkg_ver("litert-lm"),
        "llama_server_version": args.llama_server_version if args.backend == "openai" else None,
        "transformers_version": _pkg_ver("transformers"),
        "peft_version": _pkg_ver("peft"),
        "torch_version": _pkg_ver("torch"),
        "max_repair_turns": args.max_repair_turns,
        "max_tokens": eff_max_tokens,
        "include_max_length": eff_include_max_length,
        "temperature_turn0": 0.0,
        "enable_thinking": False,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    if args.suite != "sanity5":
        suites = (
            ("synthetic_unans", "external_ood", "holdout")
            if args.suite == "all"
            else (args.suite,)
        )
        suite_cases_map: dict[str, list[dict[str, Any]]] = {}
        matched_ids: set[str] = set()
        for sname in suites:
            if sname == "synthetic_unans":
                raw_cases = _load_synthetic_unans_cases()
            elif sname == "external_ood":
                raw_cases = _load_external_ood_cases()
            else:
                raw_cases = _load_holdout_suite_cases(args.test_csv, args.split_manifest)
            filtered = _filter_cases(raw_cases, case_ids=case_ids, limit=args.limit)
            if filtered:
                suite_cases_map[sname] = filtered
                matched_ids.update(str(c["case_id"]) for c in filtered)
        if case_ids is not None:
            missing_ids = [cid for cid in case_ids if cid not in matched_ids]
            if missing_ids:
                print(
                    f"[FATAL] Unknown --case-ids for suite={args.suite}: {missing_ids}",
                    flush=True,
                )
                return 2
        if args.resume:
            pending_total = 0
            for sname, scases in suite_cases_map.items():
                seen = _load_existing_case_ids(args.output_dir / f"{sname}.jsonl")
                pending_total += sum(1 for c in scases if str(c["case_id"]) not in seen)
            if pending_total == 0:
                print(
                    "[resume] All requested cases already completed (0 new model calls).",
                    flush=True,
                )
                return 0

    with _build_adapter(args) as adapter:
        adapter_sha = getattr(adapter, "model_sha256", None) or gguf_sha
        if args.suite == "sanity5":
            engine0 = ParacelsusEngine(
                adapter=adapter,
                model_id=args.model_label,
                max_repair_turns=0,
                include_max_length=eff_include_max_length,
                gguf_sha256=adapter_sha,
            )
            sanity_cases = _filter_cases(
                _load_sanity5_cases(args.dev_eval_dataset),
                case_ids=case_ids,
                limit=args.limit,
            )
            recs = _run_suite_cases(
                engine=engine0,
                cases=sanity_cases,
                suite="sanity5",
                out_path=args.output_dir / "sanity5.jsonl",
                resume=False,
                max_tokens=eff_max_tokens,
            )
            valid_n = sum(1 for r in recs if r["valid_json_turn0"])
            print(f"[sanity5] valid_json={valid_n}/{len(recs)}", flush=True)
            if valid_n < len(recs):
                for r in recs:
                    if not r["valid_json_turn0"]:
                        raw0 = r["raw_turns"][0]["raw_response"] if r["raw_turns"] else ""
                        print(f"[sanity5-fail] {r['case_id']}: raw={raw0[:200]!r}", flush=True)
                print("[FATAL] GGUF/serving sanity check failed (<5/5 valid JSON)!", flush=True)
                return 2
            if args.sanity5_ref_samples is not None and args.sanity5_ref_samples.is_file():
                ref_by_id = {
                    str(row["case_id"]): row
                    for row in (
                        json.loads(line)
                        for line in args.sanity5_ref_samples.read_text(
                            encoding="utf-8"
                        ).splitlines()
                        if line.strip()
                    )
                }
                mismatches = 0
                for rec in recs:
                    cid = str(rec["case_id"])
                    ref = ref_by_id.get(cid)
                    if ref is None:
                        continue
                    ref_out = str(ref.get("outcome", ""))
                    act_out = str(rec["final_verdict"])
                    # Map Turn-0 engine outcome vs Stage 2B bf16 outcome
                    verdict_match = (ref_out == act_out) or (
                        ref_out == "REJECT_REPAIRABLE" and act_out == "ABSTAIN"
                    )
                    if not verdict_match:
                        mismatches += 1
                    print(
                        f"[sanity5-parity] {cid}: bf16={ref_out} gguf={act_out} "
                        f"ans={rec['calculated_answer']} match={verdict_match}",
                        flush=True,
                    )
                print(
                    f"[sanity5-parity] mismatches={mismatches}/{len(recs)} (max allowed: 1)",
                    flush=True,
                )
                if mismatches > 1:
                    print(
                        "[FATAL] GGUF sanity5 verdict parity failed (>1/5 mismatches vs bf16)!",
                        flush=True,
                    )
                    return 3
            return 0

        engine = ParacelsusEngine(
            adapter=adapter,
            model_id=args.model_label,
            max_repair_turns=args.max_repair_turns,
            include_max_length=eff_include_max_length,
            gguf_sha256=adapter_sha,
        )
        for sname, scases in suite_cases_map.items():
            _run_suite_cases(
                engine=engine,
                cases=scases,
                suite=sname,
                out_path=args.output_dir / f"{sname}.jsonl",
                resume=args.resume,
                max_tokens=eff_max_tokens,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
