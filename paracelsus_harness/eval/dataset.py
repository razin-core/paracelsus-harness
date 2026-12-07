"""Dataset loader and split-manifest freeze for MedCalc-Bench-Verified Tier-1."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paracelsus_harness.calculators.registry import SPECS_BY_MEDCALC_ID

MEDCALC_DATASET_REPO = "nsk7153/MedCalc-Bench-Verified"
MEDCALC_DATASET_SHA = "58fc3de568bfc53a68f32327e58f60dc6eaa17f8"
TIER1_MEDCALC_IDS: frozenset[int] = frozenset(SPECS_BY_MEDCALC_ID.keys())


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Single row from MedCalc-Bench-Verified Tier-1 slice."""

    row_number: int
    medcalc_id: int
    calculator_id: str
    calculator_name: str
    note_id: str
    question: str
    ground_truth: float
    lower_limit: float
    upper_limit: float
    relevant_entities: dict[str, Any]
    patient_note: str | None = None
    note_sha256: str = ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_note(note_text: str) -> str:
    normalized = " ".join(note_text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _parse_entities(raw: str) -> dict[str, Any]:
    parsed = ast.literal_eval(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected dict for Relevant Entities, got {type(parsed).__name__}")
    return parsed


def _row_to_case(row: dict[str, str], *, include_note: bool) -> BenchmarkCase:
    medcalc_id = int(row["Calculator ID"])
    spec = SPECS_BY_MEDCALC_ID[medcalc_id]
    note_text = row["Patient Note"]
    return BenchmarkCase(
        row_number=int(row["Row Number"]),
        medcalc_id=medcalc_id,
        calculator_id=spec.slug,
        calculator_name=row["Calculator Name"],
        note_id=str(row["Note ID"]).strip(),
        question=row["Question"],
        ground_truth=float(row["Ground Truth Answer"]),
        lower_limit=float(row["Lower Limit"]),
        upper_limit=float(row["Upper Limit"]),
        relevant_entities=_parse_entities(row["Relevant Entities"]),
        patient_note=note_text if include_note else None,
        note_sha256=_sha256_note(note_text),
    )


def build_split_manifest(
    *,
    train_csv: Path,
    test_csv: Path,
    dev_per_calculator: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Build deterministic frozen manifest for dev (36) and prompt-blind holdout (240).

    Never logs or returns holdout Patient Note text.
    """
    holdout_rows: list[int] = []
    holdout_note_ids: set[str] = set()
    holdout_note_hashes: set[str] = set()
    holdout_counts: dict[str, int] = {}

    with test_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            medcalc_id = int(row["Calculator ID"])
            if medcalc_id not in TIER1_MEDCALC_IDS:
                continue
            slug = SPECS_BY_MEDCALC_ID[medcalc_id].slug
            row_num = int(row["Row Number"])
            holdout_rows.append(row_num)
            holdout_note_ids.add(str(row["Note ID"]).strip())
            holdout_note_hashes.add(_sha256_note(row["Patient Note"]))
            holdout_counts[slug] = holdout_counts.get(slug, 0) + 1

    holdout_rows.sort()

    train_candidates: dict[int, list[tuple[int, str, str]]] = {cid: [] for cid in TIER1_MEDCALC_IDS}
    with train_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            medcalc_id = int(row["Calculator ID"])
            if medcalc_id not in TIER1_MEDCALC_IDS:
                continue
            note_id = str(row["Note ID"]).strip()
            note_hash = _sha256_note(row["Patient Note"])
            if note_id in holdout_note_ids or note_hash in holdout_note_hashes:
                continue
            train_candidates[medcalc_id].append((int(row["Row Number"]), note_id, note_hash))

    rng = random.Random(seed)
    dev_rows: list[int] = []
    dev_note_ids: set[str] = set()
    dev_note_hashes: set[str] = set()
    dev_counts: dict[str, int] = {}

    for medcalc_id in sorted(TIER1_MEDCALC_IDS):
        slug = SPECS_BY_MEDCALC_ID[medcalc_id].slug
        pool = list(train_candidates[medcalc_id])
        rng.shuffle(pool)
        picked = 0
        for row_num, note_id, note_hash in pool:
            if note_id in dev_note_ids or note_hash in dev_note_hashes:
                continue
            dev_rows.append(row_num)
            dev_note_ids.add(note_id)
            dev_note_hashes.add(note_hash)
            picked += 1
            if picked == dev_per_calculator:
                break
        if picked != dev_per_calculator:
            raise RuntimeError(
                f"Insufficient leak-free dev cases for {slug}: got {picked}/{dev_per_calculator}"
            )
        dev_counts[slug] = picked

    dev_rows.sort()

    holdout_slice_digest = hashlib.sha256(
        json.dumps(
            {
                "rows": holdout_rows,
                "note_hashes": sorted(holdout_note_hashes),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    dev_slice_digest = hashlib.sha256(
        json.dumps(
            {
                "rows": dev_rows,
                "note_hashes": sorted(dev_note_hashes),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "dataset_repo": MEDCALC_DATASET_REPO,
        "dataset_sha": MEDCALC_DATASET_SHA,
        "seed": seed,
        "train_csv_sha256": _sha256_file(train_csv),
        "test_csv_sha256": _sha256_file(test_csv),
        "dev": {
            "count": len(dev_rows),
            "per_calculator": dev_counts,
            "row_numbers": dev_rows,
            "slice_sha256": dev_slice_digest,
        },
        "holdout": {
            "status": "prompt_blind_holdout",
            "count": len(holdout_rows),
            "per_calculator": holdout_counts,
            "row_numbers": holdout_rows,
            "slice_sha256": holdout_slice_digest,
        },
    }


def save_split_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Write split manifest deterministically to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def load_dev_cases(
    *,
    train_csv: Path,
    manifest_path: Path,
    include_note: bool = True,
) -> list[BenchmarkCase]:
    """Load the frozen 36-case stratified dev slice from train_data.csv."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_rows = set(manifest["dev"]["row_numbers"])
    cases: list[BenchmarkCase] = []
    with train_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["Row Number"]) in target_rows:
                cases.append(_row_to_case(row, include_note=include_note))
    cases.sort(key=lambda c: c.row_number)
    return cases


def load_holdout_cases(
    *,
    test_csv: Path,
    manifest_path: Path,
    include_note: bool = False,
) -> list[BenchmarkCase]:
    """Load the frozen 240-case Tier-1 holdout slice from test_data.csv.

    Defaults to `include_note=False` to enforce prompt-blind holdout hygiene offline.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_rows = set(manifest["holdout"]["row_numbers"])
    cases: list[BenchmarkCase] = []
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["Row Number"]) in target_rows:
                cases.append(_row_to_case(row, include_note=include_note))
    cases.sort(key=lambda c: c.row_number)
    return cases
