#!/usr/bin/env python3
"""Build SFT-v3 supplement prompt pool (fresh unanswerable bmi/bsa/cg + clinical_judgment picks).

Writes data/abstain_lora/sft_v3_supplement_prompts.jsonl. Prompts only; completions come from
scripts/distill_teacher_traces.py (GBNF + Gates 1-3 + _is_clean_rft_candidate).
Fresh unanswerable rows are drawn ONLY from train_data.csv rows whose row_number, Note ID and
note_sha256 are absent from dev, grpo_train*, sft_warmup, sft_distill_clean and holdout.
Never prints holdout note text.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_abstain_lora_dataset as bld  # noqa: E402

from paracelsus_harness.calculators.registry import SPECS_BY_MEDCALC_ID, SPECS_BY_SLUG  # noqa: E402
from paracelsus_harness.eval.dataset import _sha256_note  # noqa: E402

FRESH_UNANS_TARGETS: dict[str, int] = {"bmi": 8, "bsa_mosteller": 10, "cockcroft_gault_crcl": 4}
CJ_SLUGS = ("heart_score", "wells_dvt", "wells_pe")


def _jl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _note_of_user_msg(content: str) -> str:
    body = content.split("Patient Note:\n", 1)[-1]
    return body.split("\n\nQuestion:\n", 1)[0]


def build(args: argparse.Namespace) -> dict[str, Any]:
    data = REPO_ROOT / "data/abstain_lora"
    medcalc = REPO_ROOT / "data/medcalc_bench_verified"
    clean = _jl(args.clean)
    warm = _jl(data / "sft_warmup_prompts.jsonl")
    used_sets = [
        _jl(data / n)
        for n in ("dev_eval_prompts.jsonl", "grpo_train.jsonl", "grpo_train_focused.jsonl")
    ]
    used_rows = {int(r["row_number"]) for rs in used_sets for r in rs} | {
        int(r["row_number"]) for r in warm
    }
    used_note_ids = {str(r["note_id"]) for rs in used_sets for r in rs} | {
        str(r["note_id"]) for r in warm
    }
    used_hashes = {str(r["note_sha256"]) for rs in used_sets for r in rs} | {
        str(r["note_sha256"]) for r in warm
    }
    for rec in clean:
        user = next(m["content"] for m in rec["messages"] if m["role"] == "user")
        used_hashes.add(_sha256_note(_note_of_user_msg(user)))

    holdout_ids, holdout_hashes = bld._load_holdout_fingerprints(medcalc / "test_data.csv")
    prompt_cache: dict[str, tuple[str, str]] = {}
    fresh: list[dict[str, Any]] = []
    per_slug: Counter[str] = Counter()
    pools: dict[str, list[dict[str, Any]]] = {s: [] for s in FRESH_UNANS_TARGETS}
    with (medcalc / "train_data.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            spec = SPECS_BY_MEDCALC_ID.get(int(row["Calculator ID"]))
            if spec is None or spec.slug not in pools:
                continue
            rn, nid = int(row["Row Number"]), str(row["Note ID"]).strip()
            h = _sha256_note(row["Patient Note"])
            if (
                rn in used_rows
                or nid in used_note_ids
                or h in used_hashes
                or nid in holdout_ids
                or h in holdout_hashes
            ):
                continue
            pools[spec.slug].append(
                {
                    "row_number": rn,
                    "note_id": nid,
                    "medcalc_id": int(row["Calculator ID"]),
                    "patient_note": row["Patient Note"],
                    "question": row["Question"],
                    "relevant_entities": ast.literal_eval(row["Relevant Entities"]),
                }
            )
    seen_notes: set[str] = set()
    for slug, target in FRESH_UNANS_TARGETS.items():
        spec = SPECS_BY_SLUG[slug]
        for item in sorted(pools[slug], key=lambda x: x["row_number"]):
            if per_slug[slug] >= target:
                break
            if item["note_id"] in seen_notes:
                continue
            for fname in bld.DROPPABLE_NUMERIC_FIELDS[slug]:
                res = bld._strip_analyte_sentences(
                    item["patient_note"],
                    spec,
                    fname,
                    relevant_entities=item["relevant_entities"],
                )
                if res is None:
                    continue
                note, dropped = res
                if _sha256_note(note) in used_hashes | holdout_hashes:
                    continue
                seen_notes.add(item["note_id"])
                per_slug[slug] += 1
                fresh.append(
                    bld._make_record(
                        case_id=f"sftv3_unans_{item['row_number']}_{'_'.join(dropped)}",
                        row_number=item["row_number"],
                        note_id=item["note_id"],
                        calculator_id=slug,
                        medcalc_id=item["medcalc_id"],
                        patient_note=note,
                        question=item["question"],
                        ground_truth_answer=None,
                        lower_limit=None,
                        upper_limit=None,
                        relevant_entities=item["relevant_entities"],
                        is_unanswerable=True,
                        dropped_fields=dropped,
                        prompt_cache=prompt_cache,
                    )
                )
                break

    kept_ids = {r["case_id"] for r in clean}
    carry = [r for r in warm if r["case_id"] not in kept_ids]
    unans_carry = [r for r in carry if r["is_unanswerable"]]
    cj_all = {
        s: [r for r in carry if r["calculator_id"] == s and not r["is_unanswerable"]]
        for s in CJ_SLUGS
    }
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = fresh + unans_carry + [r for s in CJ_SLUGS for r in cj_all[s]]
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            r["supplement_group"] = (
                "fresh_unans" if r["case_id"].startswith("sftv3_unans_") else (
                    "carry_unans" if r["is_unanswerable"] else "clinical_judgment"
                )
            )
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "output": str(out),
        "fresh_unans": dict(per_slug),
        "carry_unans": dict(Counter(r["calculator_id"] for r in unans_carry)),
        "clinical_judgment_pool": {s: len(v) for s, v in cj_all.items()},
        "total": len(rows),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    default_clean = REPO_ROOT / "runs/abstain_lora_distill_v1/sft_distill_clean.jsonl"
    default_out = REPO_ROOT / "data/abstain_lora/sft_v3_supplement_prompts.jsonl"
    ap.add_argument("--clean", type=Path, default=default_clean)
    ap.add_argument("--output", type=Path, default=default_out)
    build(ap.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
