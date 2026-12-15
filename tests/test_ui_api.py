"""Tests for the optional Evidence Workbench FastAPI backend (`paracelsus-harness[ui]`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.ui.replay_store import SYNTHETIC_DEMO_RUN_ID
from paracelsus_harness.ui.server import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
    )
    return TestClient(app)


def test_health_and_calculators(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["paracelsus_version"] == __version__
    assert body["guard_version"] == GUARD_VERSION
    assert body["calculators_count"] == 20
    assert SYNTHETIC_DEMO_RUN_ID in body["available_runs"]

    calcs = client.get("/api/calculators")
    assert calcs.status_code == 200
    cdata = calcs.json()
    assert cdata["total"] == 20
    by_slug = {c["slug"]: c for c in cdata["calculators"]}
    assert by_slug["meld_na_2016"]["superseded_by"] == "meld_3_0"
    assert by_slug["cockcroft_gault_crcl"]["domain"] == "nephrology"
    cr_field = next(
        f for f in by_slug["cockcroft_gault_crcl"]["fields"] if f["name"] == "creatinine"
    )
    assert cr_field["canonical_unit"] == "mg/dL"
    assert "umol/L" in cr_field["accepted_units"]


def test_runs_and_case_filters(client: TestClient) -> None:
    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    runs = runs_resp.json()["runs"]
    assert len(runs) == 1
    demo = runs[0]
    assert demo["run_id"] == SYNTHETIC_DEMO_RUN_ID
    assert demo["is_synthetic_demo"] is True
    assert demo["n_answered"] >= 3
    assert demo["n_partial"] >= 2
    assert demo["n_abstain"] >= 2
    assert demo["n_repaired"] >= 1

    partial_resp = client.get(
        f"/api/runs/{SYNTHETIC_DEMO_RUN_ID}/cases",
        params={"outcome": "PARTIAL"},
    )
    assert partial_resp.status_code == 200
    partial_ids = {item["case_id"] for item in partial_resp.json()["items"]}
    assert "ood_cha2ds2_02" in partial_ids
    assert "ood_wellspe_02" in partial_ids

    repaired_resp = client.get(
        f"/api/runs/{SYNTHETIC_DEMO_RUN_ID}/cases",
        params={"only_repaired": "true"},
    )
    assert repaired_resp.status_code == 200
    repaired_ids = {item["case_id"] for item in repaired_resp.json()["items"]}
    assert "ood_ckdepi_01" in repaired_ids

    abstain_resp = client.get(
        f"/api/runs/{SYNTHETIC_DEMO_RUN_ID}/cases",
        params={"outcome": "ABSTAIN", "calculator_id": "cockcroft_gault_crcl"},
    )
    assert abstain_resp.status_code == 200
    assert [i["case_id"] for i in abstain_resp.json()["items"]] == ["adv_cg_03"]


def test_case_detail_verified_spans_and_bounds(client: TestClient) -> None:
    resp = client.get(f"/api/runs/{SYNTHETIC_DEMO_RUN_ID}/cases/ood_cha2ds2_02")
    assert resp.status_code == 200
    detail = resp.json()
    assert detail["outcome"] == "PARTIAL"
    assert detail["calculated_answer"] is None
    assert detail["provisional_answer"] == 3
    assert detail["answer_bounds"] == {"min": 3.0, "max": 8.0}
    assert set(detail["unmentioned_fields"]) == {
        "chf",
        "stroke_tia_te",
        "vascular_disease",
        "diabetes",
    }
    assert detail["note_available"] is True
    note = detail["patient_note"]
    assert len(detail["verified_spans"]) >= 2
    for span in detail["verified_spans"]:
        assert note[span["start_offset"] : span["end_offset"]].lower() == span["raw_quote"].lower()


def test_resume_partial_to_answered_and_s08_1_validation(client: TestClient) -> None:
    # 1. Promote PARTIAL -> ANSWERED by completing all 4 unmentioned booleans
    resume_resp = client.post(
        "/api/resume",
        json={
            "run_id": SYNTHETIC_DEMO_RUN_ID,
            "case_id": "ood_cha2ds2_02",
            "operator_inputs": {
                "chf": True,
                "stroke_tia_te": False,
                "vascular_disease": False,
                "diabetes": True,
            },
        },
    )
    assert resume_resp.status_code == 200
    body = resume_resp.json()
    assert body["outcome"] == "ANSWERED"
    assert body["result_completeness"] == "complete"
    assert body["calculated_answer"] == 5
    assert body["unmentioned_fields"] == []
    assert body["parameter_provenance"]["chf"] == "operator_supplied"
    assert body["parameter_provenance"]["diabetes"] == "operator_supplied"
    assert body["parameter_provenance"]["hypertension"] == "extracted"
    assert body["turns"][-1]["raw_response_text"] == "[operator_resume]"

    # 2. S-08.1: bare numeric input without {"value", "unit"} must fail with 422
    bare_num_resp = client.post(
        "/api/resume",
        json={
            "run_id": SYNTHETIC_DEMO_RUN_ID,
            "case_id": "ood_cg_01",
            "operator_inputs": {"creatinine": 1.0},
            "allow_overwrite_grounded": True,
        },
    )
    assert bare_num_resp.status_code == 422
    assert "unit" in bare_num_resp.json()["detail"].lower()

    # 3. Grounded overwrite blocked when allow_overwrite_grounded=False
    blocked_resp = client.post(
        "/api/resume",
        json={
            "run_id": SYNTHETIC_DEMO_RUN_ID,
            "case_id": "ood_cg_01",
            "operator_inputs": {"creatinine": {"value": 1.0, "unit": "mg/dL"}},
            "allow_overwrite_grounded": False,
        },
    )
    assert blocked_resp.status_code == 422

    # 4. Inline operator override of grounded numeric field with explicit {value, unit} succeeds
    override_resp = client.post(
        "/api/resume",
        json={
            "run_id": SYNTHETIC_DEMO_RUN_ID,
            "case_id": "ood_cg_01",
            "operator_inputs": {"creatinine": {"value": 88.4, "unit": "umol/L"}},
            "allow_overwrite_grounded": True,
        },
    )
    assert override_resp.status_code == 200
    obody = override_resp.json()
    assert obody["outcome"] == "ANSWERED"
    assert obody["parameter_provenance"]["creatinine"] == "operator_supplied"
    assert obody["calculated_answer"] is not None
    assert obody["calculated_answer"] > 60.0


def test_local_runs_autodiscovery_and_redacted_fallback(tmp_path: Path) -> None:
    # Seed a synthetic JSONL trace under runs/ablation_v0.2_strict_clinical/
    seed_app = create_app(runs_dir=tmp_path / "empty_runs", data_dir=tmp_path / "empty_data")
    seed_client = TestClient(seed_app)
    demo_detail = seed_client.get(f"/api/runs/{SYNTHETIC_DEMO_RUN_ID}/cases/ood_cg_01").json()
    trace_obj = dict(demo_detail["output"])
    trace_obj["case_id"] = "999999"  # Not in cohort or local CSV -> tests redacted fallback

    run_subdir = tmp_path / "runs" / "ablation_v0.2_strict_clinical"
    run_subdir.mkdir(parents=True)
    jsonl_file = run_subdir / "ablation_test_m123.jsonl"
    jsonl_file.write_text(json.dumps(trace_obj) + "\n", encoding="utf-8")

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "no_csv_data",
        static_dir=tmp_path / "no_static",
    )
    client = TestClient(app)
    runs = client.get("/api/runs").json()["runs"]
    run_ids = [r["run_id"] for r in runs]
    expected_id = "ablation_v0.2_strict_clinical__ablation_test_m123"
    assert expected_id in run_ids

    detail = client.get(f"/api/runs/{expected_id}/cases/999999").json()
    assert detail["note_available"] is False
    assert "unavailable" in detail["patient_note"].lower()
