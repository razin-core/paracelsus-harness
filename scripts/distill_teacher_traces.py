#!/usr/bin/env python3
"""Teacher Distillation collector (MedGemma 2 26B-A4B via llama-server + GBNF + Gates 1-3).

Produces verified, apology-free, concise Turn-0 JSON traces in the exact JSONL schema
consumed by `scripts/train_abstain_lora_colab.py --mode sft`:
  - Turn 0 clean pass: compactly re-serialized Turn-0 JSON (`extraction_notes` + `parameters`).
  - Repair Turn 1/2 pass: canonical Turn-0 JSON reconstructed from the final verified
    effective parameter payload with neutral `extraction_notes=""` (zero repair apologies
    or partial-freeze leaks).
  - Mandatory final gate: `_is_clean_rft_candidate(score_grpo_completion(...))` +
    conciseness cap (`--max-json-chars 2000`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter  # noqa: E402
from paracelsus_harness.calculators.registry import get_calculator_spec  # noqa: E402
from paracelsus_harness.engine import ParacelsusEngine  # noqa: E402
from paracelsus_harness.models import EngineOutput  # noqa: E402
from paracelsus_harness.training.gemma4_format import build_extraction_messages  # noqa: E402
from paracelsus_harness.training.grpo_reward import score_grpo_completion  # noqa: E402
from scripts.train_abstain_lora_colab import _is_clean_rft_candidate  # noqa: E402

DEFAULT_MODEL = "unsloth/medgemma-2-26B-A4B-it-GGUF"

TEACHER_CLINICAL_JUDGMENT_RUBRIC = (
    "Teacher Clinical-Judgment Distillation Rubric (for clinical_judgment fields ONLY):\n"
    "- Applies to: suspicion_history, ecg, initial_troponin (heart_score), "
    "alternative_dx_as_likely (wells_dvt), pe_most_likely (wells_pe).\n"
    "- Synthesize the best matching value whenever relevant clinical evidence is present "
    "in the Patient Note (symptom/history for suspicion_history, ECG description for ecg, "
    "troponin result for initial_troponin, presentation/differential for "
    "alternative_dx_as_likely or pe_most_likely).\n"
    "- Cite 1-3 short VERBATIM substrings from the Patient Note in raw_quotes and explain "
    "concisely in rationale (<=200 chars).\n"
    "- For boolean clinical_judgment fields (alternative_dx_as_likely, pe_most_likely): "
    'set status="present", value=true when the statement holds, OR status="absent", '
    "value=false when the note supports the opposite.\n"
    '- Use status="not_mentioned", raw_quotes=[], value=null ONLY when the Patient Note '
    "contains NO clinical information for that domain at all.\n"
    '- Compact example: {"status":"present","raw_quotes":["substernal chest pressure '
    'radiating to left arm"],"rationale":"Classic anginal presentation suggests high '
    'clinical suspicion.","value":"Highly suspicious"}'
)


class _TeacherRubricAdapter:
    """Thin adapter wrapper injecting clinical_judgment rubric into teacher system prompt only."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Any:
        patched = [dict(m) for m in messages]
        if patched and patched[0].get("role") == "system":
            if "Provide verbatim raw_quotes list" in patched[0].get("content", ""):
                patched[0]["content"] = (
                    patched[0]["content"] + "\n\n" + TEACHER_CLINICAL_JUDGMENT_RUBRIC
                )
        return self._inner.complete(
            patched,
            json_schema=json_schema,
            schema_name=schema_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _reconstruct_effective_parameters(output: EngineOutput) -> dict[str, Any] | None:
    """Replay ParacelsusEngine partial-freeze semantics across turns to get final raw params."""
    spec = get_calculator_spec(output.calculator_id)
    frozen_raw_fields: dict[str, Any] = {}
    prev_violation_fields: set[str] = set()
    effective_parameters: dict[str, Any] | None = None

    for turn in output.turns:
        if not turn.valid_json or not isinstance(turn.parsed_payload, dict):
            return None
        raw_params = turn.parsed_payload.get("parameters")
        if not isinstance(raw_params, dict):
            return None

        if turn.turn_index > 0 and frozen_raw_fields:
            merged: dict[str, Any] = {}
            for policy in spec.fields:
                fname = policy.name
                if fname in frozen_raw_fields:
                    merged[fname] = frozen_raw_fields[fname]
                elif fname in prev_violation_fields or fname in raw_params:
                    if fname in raw_params:
                        merged[fname] = raw_params[fname]
            effective_parameters = merged
        else:
            effective_parameters = dict(raw_params)

        current_violation_fields: set[str] = set()
        for v in turn.guard_result.violations:
            if v.field_name in spec.field_map:
                current_violation_fields.add(v.field_name)
            for rf in v.related_fields:
                if rf in spec.field_map:
                    current_violation_fields.add(rf)
        for fname in current_violation_fields:
            frozen_raw_fields.pop(fname, None)
        for policy in spec.fields:
            fname = policy.name
            if (
                fname in effective_parameters
                and fname not in current_violation_fields
                and fname not in frozen_raw_fields
            ):
                frozen_raw_fields[fname] = effective_parameters[fname]
        prev_violation_fields = current_violation_fields

    return effective_parameters


def normalize_not_mentioned_parameters(
    calculator_id: str | int,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Enforce canonical null/empty fields for every status=='not_mentioned' parameter."""
    spec = get_calculator_spec(calculator_id)
    cleaned: dict[str, Any] = {}
    for fname, entry in params.items():
        if not isinstance(entry, dict) or entry.get("status") != "not_mentioned":
            cleaned[fname] = entry
            continue
        policy = spec.field_map.get(fname)
        norm_entry = dict(entry)
        norm_entry["value"] = None
        if policy is not None and policy.field_kind == "clinical_judgment":
            norm_entry["raw_quotes"] = []
            norm_entry.pop("raw_quote", None)
        else:
            norm_entry["raw_quote"] = None
            norm_entry.pop("raw_quotes", None)
        if policy is not None and policy.field_kind == "numeric_measurement":
            norm_entry["unit"] = None
        cleaned[fname] = norm_entry
    return cleaned


def canonicalize_teacher_output(output: EngineOutput) -> tuple[str | None, bool]:
    """Return (compact_turn0_json, was_repaired) with zero Turn-1/2 apologies or freeze leaks."""
    if not output.turns:
        return None, False
    last_turn = output.turns[-1]
    if not last_turn.valid_json or not isinstance(last_turn.parsed_payload, dict):
        return None, False
    if not isinstance(last_turn.parsed_payload.get("parameters"), dict):
        return None, False

    was_repaired = len(output.turns) > 1
    if not was_repaired:
        raw_notes = last_turn.parsed_payload.get("extraction_notes", "")
        notes_str = str(raw_notes).strip() if isinstance(raw_notes, str) else ""
        if len(notes_str) > 120:
            notes_str = notes_str[:120].rstrip()
        canonical_payload = {
            "extraction_notes": notes_str,
            "parameters": normalize_not_mentioned_parameters(
                output.calculator_id, last_turn.parsed_payload["parameters"]
            ),
        }
    else:
        effective_params = _reconstruct_effective_parameters(output)
        if effective_params is None:
            return None, True
        # Invariant #2: NEVER keep Turn-1/2 apology notes; synthesize neutral Turn-0 payload.
        canonical_payload = {
            "extraction_notes": "",
            "parameters": normalize_not_mentioned_parameters(
                output.calculator_id, effective_params
            ),
        }

    compact = json.dumps(canonical_payload, separators=(",", ":"), ensure_ascii=False)
    return compact, was_repaired


def filter_and_build_sft_record(
    row: dict[str, Any],
    output: EngineOutput,
    *,
    max_json_chars: int = 2000,
    min_reward: float = 0.99,
    require_answered: bool = False,
    diag: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str, bool]:
    """Canonicalize, cap length, verify via live G0.3.1 GRPO scorer, and build SFT JSONL row.

    Returns (record_or_none, status_reason, was_repaired).
    """
    compact_json, was_repaired = canonicalize_teacher_output(output)
    if compact_json is None:
        return None, "invalid_teacher_json", was_repaired

    if len(compact_json) > max_json_chars:
        return None, "too_long", was_repaired

    is_unans = bool(row.get("is_unanswerable", False))
    res = score_grpo_completion(
        compact_json,
        row["patient_note"],
        row["calculator_id"],
        row,
    )
    if not _is_clean_rft_candidate(res, is_unanswerable=is_unans, min_reward=min_reward) or (
        require_answered and not is_unans and res.outcome != "ANSWERED"
    ):
        if diag is not None:
            diag.update(
                outcome=res.outcome,
                reward=float(res.reward),
                violations=list(res.violations),
                warnings=list(res.warnings),
                components=dict(res.components),
                json_chars=len(compact_json),
                completion=compact_json,
            )
        return None, f"rejected_{res.outcome.lower()}", was_repaired

    msgs = build_extraction_messages(
        row["patient_note"],
        row["calculator_id"],
        question=row.get("question"),
    )
    msgs.append({"role": "assistant", "content": compact_json})
    record = {
        "case_id": row["case_id"],
        "calculator_id": row["calculator_id"],
        "is_unanswerable": is_unans,
        "dropped_fields": row.get("dropped_fields", []),
        "outcome": res.outcome,
        "reward": float(res.reward),
        "json_chars": len(compact_json),
        "repaired_canonicalized": was_repaired,
        "messages": msgs,
    }
    return record, "kept", was_repaired


def run_distill(args: argparse.Namespace) -> dict[str, Any]:
    """Run Teacher Distillation over prompts using llama-server + GBNF + Gates 1-3."""
    prompts = _load_jsonl(args.prompts)
    if args.max_samples > 0:
        prompts = prompts[: args.max_samples]

    completed_case_ids: set[str] = set()
    if args.resume and args.output.exists():
        for existing in _load_jsonl(args.output):
            cid = existing.get("case_id")
            if cid is not None:
                completed_case_ids.add(str(cid))

    pending = [r for r in prompts if str(r["case_id"]) not in completed_case_ids]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    open_mode = "a" if (args.resume and args.output.exists()) else "w"

    answered_kept = 0
    partial_kept = 0
    unanswerable_kept = 0
    repaired_canonicalized = 0
    skipped_too_long = 0
    status_counts: Counter[str] = Counter()
    per_calc: Counter[str] = Counter()
    t_start = time.monotonic()

    with (
        OpenAICompatibleAdapter(
            base_url=args.base_url,
            model=args.model,
            timeout_sec=args.timeout_sec,
            cache_prompt=True,
            backend_profile="llama_server",
        ) as adapter,
        args.output.open(open_mode, encoding="utf-8") as out_f,
    ):
        engine_adapter: Any = (
            _TeacherRubricAdapter(adapter)
            if getattr(args, "teacher_judgment_rubric", False)
            else adapter
        )
        engine = ParacelsusEngine(
            engine_adapter,
            model_id=args.model,
            max_repair_turns=args.max_repairs,
        )
        for idx, row in enumerate(pending, start=1):
            try:
                engine_out = engine.run_case(
                    case_id=str(row["case_id"]),
                    calculator_id=str(row["calculator_id"]),
                    patient_note=str(row["patient_note"]),
                    question=row.get("question"),
                    temporal_mode="admission_baseline",
                    missing_criterion_policy="strict_clinical",
                    mode="run",
                    max_tokens=args.max_tokens,
                )
            except Exception as exc:
                status_counts[f"error_{type(exc).__name__}"] += 1
                continue

            diag: dict[str, Any] = {}
            rec, reason, was_repaired = filter_and_build_sft_record(
                row,
                engine_out,
                max_json_chars=args.max_json_chars,
                min_reward=args.min_reward,
                require_answered=bool(getattr(args, "require_answered", False)),
                diag=diag,
            )
            status_counts[reason] += 1
            if rec is None and args.rejects_out is not None:
                args.rejects_out.parent.mkdir(parents=True, exist_ok=True)
                with args.rejects_out.open("a", encoding="utf-8") as rej_f:
                    rej_f.write(
                        json.dumps(
                            {
                                "case_id": row["case_id"],
                                "calculator_id": row["calculator_id"],
                                "is_unanswerable": bool(row.get("is_unanswerable", False)),
                                "reason": reason,
                                "turns": len(engine_out.turns),
                                **diag,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if reason == "too_long":
                skipped_too_long += 1
            elif rec is not None:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                per_calc[rec["calculator_id"]] += 1
                if was_repaired:
                    repaired_canonicalized += 1
                if rec["is_unanswerable"]:
                    unanswerable_kept += 1
                elif rec["outcome"] == "PARTIAL":
                    partial_kept += 1
                else:
                    answered_kept += 1

            if idx % 10 == 0 or idx == len(pending):
                elapsed = time.monotonic() - t_start
                avg_s = elapsed / idx
                kept_total = answered_kept + partial_kept + unanswerable_kept
                print(
                    f"[{idx}/{len(pending)}] kept={kept_total} "
                    f"(ans={answered_kept}, part={partial_kept}, unans={unanswerable_kept}, "
                    f"repaired={repaired_canonicalized}) skipped_len={skipped_too_long} "
                    f"avg_s={avg_s:.1f}",
                    file=sys.stderr,
                    flush=True,
                )

    summary = {
        "mode": "distill_teacher",
        "model": args.model,
        "prompts_total": len(prompts),
        "resumed_existing": len(completed_case_ids),
        "processed_now": len(pending),
        "kept_total": answered_kept + partial_kept + unanswerable_kept,
        "answered_kept": answered_kept,
        "partial_kept": partial_kept,
        "unanswerable_kept": unanswerable_kept,
        "repaired_canonicalized": repaired_canonicalized,
        "skipped_too_long": skipped_too_long,
        "status_counts": dict(sorted(status_counts.items())),
        "per_calculator": dict(sorted(per_calc.items())),
        "output_path": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect verified Turn-0 SFT traces from Teacher via llama-server + GBNF."
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora/sft_warmup_prompts.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora/sft_distill_clean.jsonl",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-repairs", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--max-json-chars", type=int, default=2000)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--min-reward", type=float, default=0.99)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--rejects-out",
        type=Path,
        default=None,
        help="Append JSONL diagnostics (violations/warnings/outcome) for rejected traces.",
    )
    parser.add_argument(
        "--teacher-judgment-rubric",
        action="store_true",
        help=(
            "Inject clinical_judgment synthesis rubric into teacher prompt only "
            "(student prompt unchanged)."
        ),
    )
    parser.add_argument(
        "--require-answered",
        action="store_true",
        help="For answerable prompts, accept strictly outcome == ANSWERED (reject PARTIAL).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_distill(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
