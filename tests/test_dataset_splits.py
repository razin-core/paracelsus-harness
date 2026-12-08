"""Tests for MedCalc-Bench-Verified dev vs prompt-blind holdout split hygiene (T004)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paracelsus_harness.eval.dataset import (
    MEDCALC_DATASET_SHA,
    load_dev_cases,
    load_holdout_cases,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "paracelsus_harness" / "specs" / "dataset_manifest.json"
DATA_DIR = REPO_ROOT / "data" / "medcalc_bench_verified"


def test_manifest_counts_and_sha() -> None:
    assert MANIFEST_PATH.exists(), "paracelsus_harness/specs/dataset_manifest.json must be frozen"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["dataset_sha"] == MEDCALC_DATASET_SHA
    assert manifest["dev"]["count"] == 36
    assert manifest["holdout"]["count"] == 240
    assert manifest["holdout"]["status"] == "prompt_blind_holdout"
    assert all(v == 3 for v in manifest["dev"]["per_calculator"].values())
    assert all(v == 20 for v in manifest["holdout"]["per_calculator"].values())


@pytest.mark.skipif(
    not (DATA_DIR / "train_data.csv").exists() or not (DATA_DIR / "test_data.csv").exists(),
    reason="Local MedCalc-Bench-Verified CSVs not present",
)
def test_zero_overlap_between_dev_and_holdout() -> None:
    dev = load_dev_cases(train_csv=DATA_DIR / "train_data.csv", manifest_path=MANIFEST_PATH)
    holdout = load_holdout_cases(
        test_csv=DATA_DIR / "test_data.csv",
        manifest_path=MANIFEST_PATH,
        include_note=False,
    )
    assert len(dev) == 36
    assert len(holdout) == 240
    assert all(case.patient_note is None for case in holdout)

    dev_note_ids = {c.note_id for c in dev}
    holdout_note_ids = {c.note_id for c in holdout}
    assert dev_note_ids.isdisjoint(holdout_note_ids)

    dev_hashes = {c.note_sha256 for c in dev}
    holdout_hashes = {c.note_sha256 for c in holdout}
    assert dev_hashes.isdisjoint(holdout_hashes)
