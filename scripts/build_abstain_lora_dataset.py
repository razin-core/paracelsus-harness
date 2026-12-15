#!/usr/bin/env python3
"""Offline RLVR dataset builder and Turn-0 GRPO reward dry-run replay.

Reads strictly from data/medcalc_bench_verified/train_data.csv (with zero-overlap
verification against test_data.csv and dev split) and builds:
  - data/abstain_lora/sft_warmup_prompts.jsonl
  - data/abstain_lora/grpo_train.jsonl
  - data/abstain_lora/dataset_manifest.json

Never prints or logs holdout Patient Note text from test_data.csv.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Allow running directly via `uv run python scripts/build_abstain_lora_dataset.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paracelsus_harness import GUARD_VERSION, PROMPT_VERSION  # noqa: E402
from paracelsus_harness.calculators.registry import (  # noqa: E402
    SPECS_BY_MEDCALC_ID,
    SPECS_BY_SLUG,
    CalculatorSpec,
)
from paracelsus_harness.eval.dataset import _sha256_file, _sha256_note  # noqa: E402
from paracelsus_harness.guards.anchors import (  # noqa: E402
    _SELF_ANCHORING_UNIT_RE,
    ANALYTE_ANCHOR_PATTERNS,
    has_analyte_numeric_mention,
)
from paracelsus_harness.guards.grounding import normalize_with_mapping  # noqa: E402
from paracelsus_harness.prompts import (  # noqa: E402
    build_system_prompt,
    build_user_prompt,
    compute_prefix_sha256,
)
from paracelsus_harness.schemas import build_extraction_schema, serialize_schema  # noqa: E402
from paracelsus_harness.training.grpo_reward import score_grpo_completion  # noqa: E402

# 12 original Tier-1 calculators (strictly excluding all 8 v0.2.1 OOD calculators).
TIER1_12_SLUGS: tuple[str, ...] = (
    "cockcroft_gault_crcl",
    "ckd_epi_2021_cr",
    "cha2ds2_vasc",
    "bmi",
    "corrected_calcium",
    "wells_pe",
    "wells_dvt",
    "heart_score",
    "meld_na_2016",
    "anion_gap",
    "curb_65",
    "bsa_mosteller",
)

V021_EXCLUDED_SLUGS: frozenset[str] = frozenset(
    {
        "qtc_bazett",
        "qtc_fridericia",
        "map",
        "has_bled",
        "corrected_sodium",
        "ldl_friedewald",
        "serum_osmolality",
        "fena",
    }
)

TIER1_12_MEDCALC_IDS: frozenset[int] = frozenset(
    SPECS_BY_SLUG[slug].medcalc_id for slug in TIER1_12_SLUGS
)

# Mandatory numeric analyte fields eligible for sentence-level stripping to create
# synthetic unanswerable cases (prefer lab/anthropometric fields over age/sex).
DROPPABLE_NUMERIC_FIELDS: dict[str, tuple[str, ...]] = {
    "cockcroft_gault_crcl": ("creatinine", "weight", "height"),
    "ckd_epi_2021_cr": ("creatinine",),
    "bmi": ("weight", "height"),
    "bsa_mosteller": ("weight", "height"),
    "corrected_calcium": ("calcium", "albumin"),
    "meld_na_2016": ("creatinine", "bilirubin", "inr", "sodium"),
    "anion_gap": ("sodium", "chloride", "bicarbonate"),
    "curb_65": ("bun", "respiratory_rate", "sbp", "dbp"),
    "wells_pe": ("heart_rate",),
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _load_holdout_fingerprints(test_csv: Path) -> tuple[set[str], set[str]]:
    """Read ONLY Note ID and note_sha256 from test_data.csv (prompt-blind).

    Note: Row Number is an independent 1-based row index inside each CSV file,
    so train-vs-test leakage prevention MUST key on Note ID and note_sha256
    (matching paracelsus_harness.eval.dataset.build_split_manifest).
    """
    note_ids: set[str] = set()
    note_hashes: set[str] = set()
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            note_ids.add(str(row["Note ID"]).strip())
            note_hashes.add(_sha256_note(row["Patient Note"]))
    return note_ids, note_hashes


def _load_dev_row_numbers(manifest_path: Path) -> set[int]:
    if not manifest_path.exists():
        return set()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_rows = data.get("dev", {}).get("row_numbers", [])
    return {int(r) for r in dev_rows}


def _strip_analyte_sentences(
    patient_note: str,
    spec: CalculatorSpec,
    field_name: str,
) -> str | None:
    """Remove all sentences mentioning the target numeric analyte and verify total absence."""
    policy = spec.field_map.get(field_name)
    if policy is None or policy.analyte_id is None:
        return None
    analyte_id = policy.analyte_id
    patterns = ANALYTE_ANCHOR_PATTERNS.get(analyte_id, ())
    if not patterns:
        return None

    self_unit_re = _SELF_ANCHORING_UNIT_RE.get(analyte_id)

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(patient_note) if s.strip()]
    if len(sentences) < 3:
        return None

    kept: list[str] = []
    removed = 0
    for sent in sentences:
        norm_sent, _ = normalize_with_mapping(sent)
        has_mention = has_analyte_numeric_mention(norm_sent, analyte_id)
        has_anchor = any(pat.search(norm_sent) is not None for pat in patterns)
        has_self_unit = self_unit_re is not None and self_unit_re.search(norm_sent) is not None
        if has_mention or has_anchor or has_self_unit:
            removed += 1
        else:
            kept.append(sent)

    if removed == 0 or not kept:
        return None

    candidate = " ".join(kept).strip()
    if len(candidate) < 120 or len(candidate) < int(0.45 * len(patient_note)):
        return None

    # Strict post-check: Gate 1 numeric mention detector, analyte anchors, and self-anchoring units
    # must all be absent from the stripped note.
    norm_cand, _ = normalize_with_mapping(candidate)
    if has_analyte_numeric_mention(norm_cand, analyte_id):
        return None
    if any(pat.search(norm_cand) is not None for pat in patterns):
        return None
    if self_unit_re is not None and self_unit_re.search(norm_cand) is not None:
        return None
    return candidate


def _make_record(
    *,
    case_id: str,
    row_number: int,
    note_id: str,
    calculator_id: str,
    medcalc_id: int,
    patient_note: str,
    question: str,
    ground_truth_answer: float | None,
    lower_limit: float | None,
    upper_limit: float | None,
    relevant_entities: dict[str, Any],
    is_unanswerable: bool,
    dropped_field: str | None,
    prompt_cache: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    if calculator_id not in prompt_cache:
        schema = build_extraction_schema(calculator_id, mode="run", include_max_length=True)
        schema_json = serialize_schema(schema)
        sys_prompt = build_system_prompt(
            calculator_id,
            temporal_mode="admission_baseline",
            mode="run",
        )
        prefix_sha = compute_prefix_sha256(sys_prompt, schema_json)
        prompt_cache[calculator_id] = (sys_prompt, prefix_sha)

    sys_prompt, prefix_sha = prompt_cache[calculator_id]
    user_prompt = build_user_prompt(patient_note, question=question)
    return {
        "case_id": case_id,
        "row_number": row_number,
        "note_id": note_id,
        "note_sha256": _sha256_note(patient_note),
        "calculator_id": calculator_id,
        "medcalc_id": medcalc_id,
        "prompt_version": PROMPT_VERSION,
        "guard_version": GUARD_VERSION,
        "prompt_sha256_prefix": prefix_sha,
        "system_prompt": sys_prompt,
        "user_prompt": user_prompt,
        "patient_note": patient_note,
        "question": question,
        "ground_truth_answer": ground_truth_answer,
        "lower_limit": lower_limit,
        "upper_limit": upper_limit,
        "relevant_entities": relevant_entities,
        "is_unanswerable": is_unanswerable,
        "dropped_field": dropped_field,
    }


def build_abstain_lora_dataset(
    *,
    train_csv: Path,
    test_csv: Path,
    split_manifest: Path,
    output_dir: Path,
    seed: int = 42,
    sft_max_per_calc: int = 30,
    grpo_max_per_calc: int = 115,
    target_unanswerable: int = 150,
) -> dict[str, Any]:
    """Build deterministic SFT warmup + GRPO train JSONL datasets with zero holdout leakage."""
    holdout_note_ids, holdout_note_hashes = _load_holdout_fingerprints(test_csv)
    dev_rows = _load_dev_row_numbers(split_manifest)

    pools_by_slug: dict[str, list[dict[str, Any]]] = {slug: [] for slug in TIER1_12_SLUGS}
    excluded_holdout_overlap = 0
    excluded_dev_overlap = 0

    with train_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            medcalc_id = int(row["Calculator ID"])
            if medcalc_id not in TIER1_12_MEDCALC_IDS:
                continue
            spec = SPECS_BY_MEDCALC_ID[medcalc_id]
            assert spec.slug not in V021_EXCLUDED_SLUGS

            row_num = int(row["Row Number"])
            note_id = str(row["Note ID"]).strip()
            note_text = row["Patient Note"]
            note_hash = _sha256_note(note_text)

            if note_id in holdout_note_ids or note_hash in holdout_note_hashes:
                excluded_holdout_overlap += 1
                continue
            if row_num in dev_rows:
                excluded_dev_overlap += 1
                continue

            entities = ast.literal_eval(row["Relevant Entities"])
            if not isinstance(entities, dict):
                continue

            pools_by_slug[spec.slug].append(
                {
                    "row_number": row_num,
                    "note_id": note_id,
                    "note_sha256": note_hash,
                    "medcalc_id": medcalc_id,
                    "calculator_id": spec.slug,
                    "patient_note": note_text,
                    "question": row["Question"],
                    "ground_truth_answer": float(row["Ground Truth Answer"]),
                    "lower_limit": float(row["Lower Limit"]),
                    "upper_limit": float(row["Upper Limit"]),
                    "relevant_entities": entities,
                }
            )

    rng = random.Random(seed)
    prompt_cache: dict[str, tuple[str, str]] = {}

    sft_records: list[dict[str, Any]] = []
    grpo_answerable: list[dict[str, Any]] = []
    unanswerable_candidates: dict[str, list[dict[str, Any]]] = {}

    for slug in TIER1_12_SLUGS:
        pool = list(pools_by_slug[slug])
        rng.shuffle(pool)

        # Deduplicate by note_sha256 within each calculator to maximize clinical diversity.
        seen_hashes: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for item in pool:
            if item["note_sha256"] in seen_hashes:
                continue
            seen_hashes.add(item["note_sha256"])
            deduped.append(item)

        n_sft = min(sft_max_per_calc, max(12, len(deduped) // 3))
        sft_slice = deduped[:n_sft]
        rem_slice = deduped[n_sft:]
        grpo_slice = rem_slice[:grpo_max_per_calc]
        leftover_slice = rem_slice[grpo_max_per_calc:]

        for item in sft_slice:
            sft_records.append(
                _make_record(
                    case_id=f"sft_{item['row_number']}",
                    row_number=item["row_number"],
                    note_id=item["note_id"],
                    calculator_id=slug,
                    medcalc_id=item["medcalc_id"],
                    patient_note=item["patient_note"],
                    question=item["question"],
                    ground_truth_answer=item["ground_truth_answer"],
                    lower_limit=item["lower_limit"],
                    upper_limit=item["upper_limit"],
                    relevant_entities=item["relevant_entities"],
                    is_unanswerable=False,
                    dropped_field=None,
                    prompt_cache=prompt_cache,
                )
            )

        for item in grpo_slice:
            grpo_answerable.append(
                _make_record(
                    case_id=f"grpo_{item['row_number']}",
                    row_number=item["row_number"],
                    note_id=item["note_id"],
                    calculator_id=slug,
                    medcalc_id=item["medcalc_id"],
                    patient_note=item["patient_note"],
                    question=item["question"],
                    ground_truth_answer=item["ground_truth_answer"],
                    lower_limit=item["lower_limit"],
                    upper_limit=item["upper_limit"],
                    relevant_entities=item["relevant_entities"],
                    is_unanswerable=False,
                    dropped_field=None,
                    prompt_cache=prompt_cache,
                )
            )

        if slug in DROPPABLE_NUMERIC_FIELDS:
            # Prefer unused leftover rows first, then fall back to grpo_slice for small calcs.
            unanswerable_candidates[slug] = leftover_slice + grpo_slice

    # Generate ~target_unanswerable balanced synthetic unanswerable examples.
    grpo_unanswerable: list[dict[str, Any]] = []
    droppable_slugs = list(DROPPABLE_NUMERIC_FIELDS.keys())
    per_slug_quota = math.ceil(target_unanswerable / len(droppable_slugs))
    used_unans_pairs: set[tuple[int, str]] = set()

    for slug in droppable_slugs:
        spec = SPECS_BY_SLUG[slug]
        drop_fields = DROPPABLE_NUMERIC_FIELDS[slug]
        candidates = list(unanswerable_candidates.get(slug, []))
        added_for_slug = 0
        for idx, item in enumerate(candidates):
            if added_for_slug >= per_slug_quota or len(grpo_unanswerable) >= target_unanswerable:
                break
            field_name = drop_fields[idx % len(drop_fields)]
            pair = (item["row_number"], field_name)
            if pair in used_unans_pairs:
                continue
            stripped_note = _strip_analyte_sentences(item["patient_note"], spec, field_name)
            if stripped_note is None:
                continue
            used_unans_pairs.add(pair)
            grpo_unanswerable.append(
                _make_record(
                    case_id=f"unans_{item['row_number']}_{field_name}",
                    row_number=item["row_number"],
                    note_id=item["note_id"],
                    calculator_id=slug,
                    medcalc_id=item["medcalc_id"],
                    patient_note=stripped_note,
                    question=item["question"],
                    ground_truth_answer=None,
                    lower_limit=None,
                    upper_limit=None,
                    relevant_entities={},
                    is_unanswerable=True,
                    dropped_field=field_name,
                    prompt_cache=prompt_cache,
                )
            )
            added_for_slug += 1

    grpo_records = grpo_answerable + grpo_unanswerable
    rng.shuffle(sft_records)
    rng.shuffle(grpo_records)

    # Hard zero-leakage assertions before writing.
    all_records = sft_records + grpo_records
    all_row_nums = {r["row_number"] for r in all_records}
    all_note_ids = {r["note_id"] for r in all_records}
    all_note_hashes = {r["note_sha256"] for r in all_records}
    all_calcs = {r["calculator_id"] for r in all_records}

    assert not (all_note_ids & holdout_note_ids), "Leakage: note_id overlaps test_data.csv!"
    assert not (all_note_hashes & holdout_note_hashes), "Leakage: note_sha256 overlaps test_data!"
    assert not (all_row_nums & dev_rows), "Leakage: row_number overlaps dev split!"
    assert not (all_calcs & V021_EXCLUDED_SLUGS), "Leakage: v0.2.1 OOD calculator found!"
    missing_calcs = set(TIER1_12_SLUGS) - all_calcs
    assert not missing_calcs, f"Missing calculators: {missing_calcs}"

    sft_rows_set = {r["row_number"] for r in sft_records}
    grpo_ans_rows_set = {r["row_number"] for r in grpo_answerable}
    assert not (sft_rows_set & grpo_ans_rows_set), "Overlap between SFT and GRPO answerable!"

    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "sft_warmup_prompts.jsonl"
    grpo_path = output_dir / "grpo_train.jsonl"
    manifest_path = output_dir / "dataset_manifest.json"

    with sft_path.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with grpo_path.open("w", encoding="utf-8") as f:
        for rec in grpo_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest: dict[str, Any] = {
        "seed": seed,
        "prompt_version": PROMPT_VERSION,
        "guard_version": GUARD_VERSION,
        "train_csv_sha256": _sha256_file(train_csv),
        "test_csv_sha256": _sha256_file(test_csv),
        "included_calculators": list(TIER1_12_SLUGS),
        "excluded_ood_calculators": sorted(V021_EXCLUDED_SLUGS),
        "zero_overlap_verified": {
            "test_note_id_overlap": 0,
            "test_note_sha256_overlap": 0,
            "dev_row_overlap": 0,
            "sft_vs_grpo_answerable_row_overlap": 0,
            "excluded_from_train_due_to_test_overlap": excluded_holdout_overlap,
            "excluded_from_train_due_to_dev_overlap": excluded_dev_overlap,
        },
        "sft_warmup": {
            "path": str(sft_path.relative_to(REPO_ROOT)),
            "count": len(sft_records),
            "sha256": _sha256_file(sft_path),
            "per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in sft_records).items())
            ),
        },
        "grpo_train": {
            "path": str(grpo_path.relative_to(REPO_ROOT)),
            "total_count": len(grpo_records),
            "answerable_count": len(grpo_answerable),
            "unanswerable_count": len(grpo_unanswerable),
            "sha256": _sha256_file(grpo_path),
            "answerable_per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in grpo_answerable).items())
            ),
            "unanswerable_per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in grpo_unanswerable).items())
            ),
            "unanswerable_per_dropped_field": dict(
                sorted(Counter(str(r["dropped_field"]) for r in grpo_unanswerable).items())
            ),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def run_dry_run_replay(replay_jsonl: Path, test_csv: Path) -> dict[str, Any]:
    """Score Turn-0 completions from an existing ablation JSONL with live G0.3.1 GRPO reward.

    Never prints or logs holdout Patient Note text.
    """
    cases_by_row: dict[str, dict[str, Any]] = {}
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["Calculator ID"]) not in TIER1_12_MEDCALC_IDS:
                continue
            row_id = str(row["Row Number"]).strip()
            cases_by_row[row_id] = {
                "patient_note": row["Patient Note"],
                "ground_truth_answer": float(row["Ground Truth Answer"]),
                "lower_limit": float(row["Lower Limit"]),
                "upper_limit": float(row["Upper Limit"]),
                "relevant_entities": ast.literal_eval(row["Relevant Entities"]),
            }

    rewards: list[float] = []
    outcomes: Counter[str] = Counter()
    warning_cases = 0
    lazy_penalty_cases = 0
    smooth_band_count = 0

    with replay_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            case_id = str(row["case_id"])
            calc_id = str(row["calculator_id"])
            case_info = cases_by_row.get(case_id)
            if case_info is None:
                continue
            turns = row.get("turns", [])
            if not turns:
                continue
            t0 = turns[0]
            raw_text = str(t0.get("raw_response_text", ""))
            tokens = t0.get("metrics", {}).get("completion_tokens")

            res = score_grpo_completion(
                raw_text,
                case_info["patient_note"],
                calc_id,
                {
                    "ground_truth_answer": case_info["ground_truth_answer"],
                    "lower_limit": case_info["lower_limit"],
                    "upper_limit": case_info["upper_limit"],
                    "relevant_entities": case_info["relevant_entities"],
                    "is_unanswerable": False,
                },
                completion_tokens=int(tokens) if tokens is not None else None,
            )
            rewards.append(res.reward)
            outcomes[res.outcome] += 1
            if res.warnings:
                warning_cases += 1
            if res.components.get("lazy_abstain_penalty", 0.0) < 0.0:
                lazy_penalty_cases += 1
            if -0.5001 <= res.reward <= -0.0999:
                smooth_band_count += 1

    sorted_r = sorted(rewards)
    n = len(rewards)
    summary: dict[str, Any] = {
        "replay_file": str(replay_jsonl),
        "count": n,
        "mean": round(statistics.mean(rewards), 4) if n else 0.0,
        "std": round(statistics.pstdev(rewards), 4) if n else 0.0,
        "min": round(sorted_r[0], 4) if n else 0.0,
        "p25": round(_percentile(sorted_r, 0.25), 4),
        "p50": round(_percentile(sorted_r, 0.50), 4),
        "p75": round(_percentile(sorted_r, 0.75), 4),
        "max": round(sorted_r[-1], 4) if n else 0.0,
        "pct_at_neg1": round(100.0 * sum(1 for r in rewards if r <= -0.9999) / n, 2) if n else 0.0,
        "pct_in_smooth_reject_band": round(100.0 * smooth_band_count / n, 2) if n else 0.0,
        "pct_positive": round(100.0 * sum(1 for r in rewards if r > 0.0) / n, 2) if n else 0.0,
        "pct_exact_pos1": (
            round(100.0 * sum(1 for r in rewards if r >= 0.9999) / n, 2) if n else 0.0
        ),
        "outcomes": dict(sorted(outcomes.items())),
        "bool_anchor_warning_cases": warning_cases,
        "lazy_abstain_penalty_cases": lazy_penalty_cases,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Abstain-LoRA RLVR dataset & dry-run replay."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=REPO_ROOT / "data/medcalc_bench_verified/train_data.csv",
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-max-per-calc", type=int, default=30)
    parser.add_argument("--grpo-max-per-calc", type=int, default=115)
    parser.add_argument("--target-unanswerable", type=int, default=150)
    parser.add_argument(
        "--dry-run-replay",
        action="store_true",
        help="Also run Turn-0 GRPO reward dry-run over E4B ablation JSONL.",
    )
    parser.add_argument(
        "--replay-jsonl",
        type=Path,
        default=REPO_ROOT
        / "runs/ablation_v0.2_strict_clinical/ablation_medgemma_2_e4b_m123.jsonl",
    )
    args = parser.parse_args(argv)

    manifest = build_abstain_lora_dataset(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        split_manifest=args.split_manifest,
        output_dir=args.output_dir,
        seed=args.seed,
        sft_max_per_calc=args.sft_max_per_calc,
        grpo_max_per_calc=args.grpo_max_per_calc,
        target_unanswerable=args.target_unanswerable,
    )
    print("=== Abstain-LoRA Dataset Manifest ===")
    print(json.dumps(manifest, indent=2))

    if args.dry_run_replay:
        summary = run_dry_run_replay(args.replay_jsonl, args.test_csv)
        print("\n=== Turn-0 GRPO Reward Dry-Run Replay (MedGemma-2-E4B) ===")
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
