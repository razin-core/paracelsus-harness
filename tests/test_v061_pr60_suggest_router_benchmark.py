"""PR #60 (v0.6.1 Stage 4): PR #59 review fixes & frozen suggest_router_benchmark_v1."""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.registry import list_calculator_slugs
from paracelsus_harness.specs import load_spec_json
from paracelsus_harness.ui.server import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_suggest_benchmark import (  # noqa: E402
    DEFAULT_DATASET,
    compute_file_sha256,
    evaluate_suggest_benchmark,
    load_suggest_benchmark_cases,
)


def _nm(val: float, unit: str | None, quote: str) -> dict[str, Any]:
    return {"status": "present", "value": val, "unit": unit, "raw_quote": quote}


def _cr(val: bool | str, quote: str) -> dict[str, Any]:
    return {"status": "present", "value": val, "raw_quote": quote}


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_ev = ""
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and cur_ev:
            events.append((cur_ev, json.loads(line.split(":", 1)[1].strip())))
            cur_ev = ""
    return events


def test_pr59_fix1_bundle_completed_cards_preserves_cache_reused() -> None:
    note = "60yo male, weight 80 kg, height 180 cm, creatinine 1.2 mg/dL."
    cg_payload = {
        "parameters": {
            "age": _nm(60.0, "years", "60yo"),
            "sex": _cr("Male", "male"),
            "weight": _nm(80.0, "kg", "weight 80 kg"),
            "height": _nm(180.0, "cm", "height 180 cm"),
            "creatinine": _nm(1.2, "mg/dL", "creatinine 1.2 mg/dL"),
        }
    }

    @contextmanager
    def _factory(_req: Any, _ep: str, _model: str) -> Iterator[ModelAdapter]:
        yield ReplayAdapter(responses=[json.dumps(cg_payload)])

    with TestClient(create_app(adapter_factory=_factory)) as client:
        resp = client.post(
            "/api/live/bundle/stream",
            json={
                "patient_note": note,
                "calculator_ids": ["cockcroft_gault_crcl", "ckd_epi_2021_cr"],
                "model_id": "pr60-unit",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

    card_events = {d["calculator_id"]: d for ev, d in events if ev == "card_completed"}
    assert card_events["cockcroft_gault_crcl"]["cache_reused"] is False
    assert card_events["ckd_epi_2021_cr"]["cache_reused"] is True

    completed = [d for ev, d in events if ev == "bundle_completed"][0]
    by_final = {c["calculator_id"]: c for c in completed["cards"]}
    assert by_final["cockcroft_gault_crcl"]["cache_reused"] is False
    assert by_final["ckd_epi_2021_cr"]["cache_reused"] is True


def test_suggest_router_benchmark_v1_frozen_dataset_contract() -> None:
    manifest = load_spec_json("dataset_manifest.json")
    entry = manifest["suggest_router_benchmark_v1"]
    assert DEFAULT_DATASET.exists()
    assert compute_file_sha256(DEFAULT_DATASET) == entry["file_sha256"]

    cases = load_suggest_benchmark_cases(DEFAULT_DATASET)
    assert len(cases) == 120
    pos = [c for c in cases if c["split"] == "positive"]
    neg = [c for c in cases if c["split"] == "negative"]
    assert len(pos) == 100
    assert len(neg) == 20

    valid_slugs = set(list_calculator_slugs())
    assert len(valid_slugs) >= 42

    cov = Counter(c["expected_calculator"] for c in pos)
    assert len(cov) >= 42 and set(cov.keys()) <= valid_slugs
    assert all(count >= 2 for count in cov.values())

    en_covered = {c["expected_calculator"] for c in pos if c["language"] == "en"}
    cyr_covered = {c["expected_calculator"] for c in pos if c["language"] in {"uk", "ru"}}
    assert len(en_covered) >= 42
    assert len(cyr_covered) >= 42

    pos_langs = Counter(c["language"] for c in pos)
    neg_langs = Counter(c["language"] for c in neg)
    for lang in ("en", "uk", "ru"):
        assert pos_langs[lang] >= 28
        assert neg_langs[lang] >= 6

    paired = [c for c in pos if c["is_paired_variant"]]
    assert len(paired) >= 14
    formula_leak_re = re.compile(
        r"friderici|фрідеріч|фридерич|bazett|базетт|"
        r"meld\s*3|ckd-?epi|cockcroft|кокрофт|wells|уэллс|веллс|"
        r"qsofa|sirs|mosteller|мостеллер",
        re.IGNORECASE,
    )
    for c in paired:
        assert formula_leak_re.search(str(c["patient_note"])) is None, c["case_id"]
    pairs_covered = {
        frozenset((str(c["expected_calculator"]), str(c["confusable_peer"]))) for c in paired
    }
    expected_pairs = {
        frozenset(("qtc_bazett", "qtc_fridericia")),
        frozenset(("meld_na_2016", "meld_3_0")),
        frozenset(("ckd_epi_2021_cr", "cockcroft_gault_crcl")),
        frozenset(("pao2_fio2", "a_a_gradient")),
        frozenset(("wells_pe", "wells_dvt")),
        frozenset(("qsofa", "sirs")),
        frozenset(("anion_gap", "albumin_corrected_anion_gap")),
    }
    assert expected_pairs.issubset(pairs_covered)

    for c in cases:
        if c["split"] == "positive":
            assert c["expected_calculator"] in valid_slugs
            assert c["acceptable_calculators"][0] == c["expected_calculator"]
            assert all(s in valid_slugs for s in c["acceptable_calculators"])
            if c["is_paired_variant"]:
                assert c["acceptable_calculators"] == [c["expected_calculator"]]
                assert c["confusable_peer"] in valid_slugs
                assert c["confusable_peer"] != c["expected_calculator"]
        else:
            assert c["expected_calculator"] is None
            assert c["acceptable_calculators"] == []

    # Zero duplicate notes and zero overlap with UK/RU holdout & live smoke datasets
    norm_notes = {" ".join(str(c["patient_note"]).lower().split()) for c in cases}
    assert len(norm_notes) == 120
    for other_name in ("uk_ru_027o_holdout_v1.jsonl", "post_v033_live_smoke.jsonl"):
        other_path = REPO_ROOT / "data" / "eval" / other_name
        if other_path.exists():
            other_notes = {
                " ".join(json.loads(line)["patient_note"].lower().split())
                for line in other_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            assert norm_notes.isdisjoint(other_notes), f"Overlap with {other_name}"


def test_run_suggest_benchmark_arm_a_ci_contract() -> None:
    t0 = time.perf_counter()
    summary = evaluate_suggest_benchmark(DEFAULT_DATASET, limit=8)
    wall_sec = time.perf_counter() - t0

    assert wall_sec < 2.0
    assert summary["arm"] == "A_deterministic_auto_suggest"
    assert summary["calculators_count"] == len(list_calculator_slugs())
    assert summary["latency_p95_ms"] < 50.0
    assert set(summary["by_language"].keys()) == {"en", "uk", "ru"}
    assert "overall" in summary
    assert "paired_variants" in summary
    assert "negative" in summary
    assert summary["negative"]["negative_auto_select_false_trigger_rate"] == 0.0
