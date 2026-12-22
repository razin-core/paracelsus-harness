#!/usr/bin/env python3
"""Stage 3 One-Shot Holdout, External OOD & Synthetic Unanswerable Eval Runner (GBNF + K=2 Repair).

Runs against an OpenAI-compatible `llama-server` endpoint with strict GBNF JSON schema,
--no-enable-thinking, temperature=0.0, line-by-line JSONL flush, --resume by case_id,
and mandatory 5-case eval_dev GGUF sanity gate before holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    if not path.is_file():
        return set()
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row.get("case_id"):
                seen.add(str(row["case_id"]))
        except Exception:
            continue
    return seen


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
            out = engine.run_case(
                case_id=cid,
                calculator_id=str(c["calculator_id"]),
                patient_note=str(c["patient_note"]),
                question=str(c.get("question") or ""),
                temporal_mode="admission_baseline",
                missing_criterion_policy=c.get("missing_criterion_policy", "strict_clinical"),
                mode="eval",
            )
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
            records.append(rec)
            print(
                f"[{suite} {idx:03d}/{len(cases):03d}] {cid} ({c['calculator_id']}): "
                f"t0={rec['turn0_verdict']} -> final={rec['final_verdict']} "
                f"turns={rec['num_turns_used']} dt={dt:.1f}s",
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
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-repair-turns", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--resume", action="store_true")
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

    def _pkg_ver(name: str) -> str | None:
        import importlib.metadata

        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_label": args.model_label,
        "model": args.model,
        "git_sha": _git_sha(),
        "gguf_path": str(args.gguf_path) if args.gguf_path else None,
        "gguf_quant": args.gguf_quant,
        "gguf_sha256": _sha256_file(args.gguf_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "adapter_sha256": _sha256_file(
            args.adapter_path / "adapter_model.safetensors" if args.adapter_path else None
        ),
        "llama_server_version": args.llama_server_version,
        "transformers_version": _pkg_ver("transformers"),
        "peft_version": _pkg_ver("peft"),
        "torch_version": _pkg_ver("torch"),
        "max_repair_turns": args.max_repair_turns,
        "temperature_turn0": 0.0,
        "enable_thinking": False,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    with OpenAICompatibleAdapter(
        base_url=args.base_url,
        model=args.model,
        timeout_sec=args.timeout_sec,
        backend_profile="llama_server",
    ) as adapter:
        if args.suite == "sanity5":
            engine0 = ParacelsusEngine(
                adapter=adapter, model_id=args.model_label, max_repair_turns=0
            )
            recs = _run_suite_cases(
                engine=engine0,
                cases=_load_sanity5_cases(args.dev_eval_dataset),
                suite="sanity5",
                out_path=args.output_dir / "sanity5.jsonl",
                resume=False,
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
        )
        suites = (
            ("synthetic_unans", "external_ood", "holdout")
            if args.suite == "all"
            else (args.suite,)
        )
        for sname in suites:
            if sname == "synthetic_unans":
                cases = _load_synthetic_unans_cases()
            elif sname == "external_ood":
                cases = _load_external_ood_cases()
            else:
                cases = _load_holdout_suite_cases(args.test_csv, args.split_manifest)
            _run_suite_cases(
                engine=engine,
                cases=cases,
                suite=sname,
                out_path=args.output_dir / f"{sname}.jsonl",
                resume=args.resume,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
