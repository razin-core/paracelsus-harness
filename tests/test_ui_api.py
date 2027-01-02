"""Tests for the optional Evidence Workbench FastAPI backend (`paracelsus-harness[ui]`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.calculators.dispatch import CALCULATOR_DISPATCH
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
    assert body["calculators_count"] == 42
    assert SYNTHETIC_DEMO_RUN_ID in body["available_runs"]

    calcs = client.get("/api/calculators")
    assert calcs.status_code == 200
    cdata = calcs.json()
    assert cdata["total"] == 42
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


def test_live_status_and_local_model_discovery(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "medgemma-2-e4b-it.litertlm").write_bytes(b"0" * 1024)
    (models_dir / "medgemma-2-e4b-q4.gguf").write_bytes(b"0" * 2048)
    (models_dir / "ignore.txt").write_text("ignore", encoding="utf-8")

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        models_dir=models_dir,
        allow_remote_endpoints=False,
    )
    client = TestClient(app)

    resp = client.get("/api/live/status", params={"endpoint_url": "http://127.0.0.1:59999"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["default_endpoint_url"] == "http://127.0.0.1:59999"
    assert body["llama_server_reachable"] is False
    assert body["allow_remote_endpoints"] is False
    filenames = {m["filename"] for m in body["local_models"]}
    assert filenames == {"medgemma-2-e4b-it.litertlm", "medgemma-2-e4b-q4.gguf"}
    assert len(body["sample_presets"]) >= 4

    # SSRF guard blocks non-loopback host on /api/live/status
    ssrf_resp = client.get(
        "/api/live/status", params={"endpoint_url": "http://169.254.169.254/latest"}
    )
    assert ssrf_resp.status_code == 400
    assert "ssrf" in ssrf_resp.json()["detail"].lower()


def test_live_run_ssrf_guard_and_resume_chain(tmp_path: Path) -> None:
    from contextlib import nullcontext

    from paracelsus_harness.adapters.replay import ReplayAdapter

    scripted_partial = json.dumps(
        {
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "67-year-old female",
                    "value": 67,
                    "unit": "years",
                },
                "sex": {
                    "status": "present",
                    "raw_quote": "67-year-old female",
                    "value": "Female",
                },
                "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "hypertension": {
                    "status": "present",
                    "raw_quote": "hypertension",
                    "value": True,
                },
                "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
            }
        }
    )

    def fake_factory(_req: object, _ep: str, _model: str) -> object:
        return nullcontext(ReplayAdapter(responses=[scripted_partial]))

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        allow_remote_endpoints=False,
        adapter_factory=fake_factory,  # type: ignore[arg-type]
    )
    client = TestClient(app)
    note = "67-year-old female with newly diagnosed atrial fibrillation and hypertension."

    # 1. SSRF / host guard rejects external hosts and non-http schemes
    for bad_url in (
        "http://169.254.169.254/latest/meta-data",
        "https://evil.example.com",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:8080",
    ):
        bad = client.post(
            "/api/live/run",
            json={
                "patient_note": note,
                "calculator_id": "cha2ds2_vasc",
                "endpoint_url": bad_url,
            },
        )
        assert bad.status_code == 400, f"Expected 400 for {bad_url}, got {bad.status_code}"

    # 2. Valid local live run returns normalized PARTIAL detail with verified_spans & bounds
    live_resp = client.post(
        "/api/live/run",
        json={
            "patient_note": note,
            "calculator_id": "cha2ds2_vasc",
            "backend": "openai_compat",
            "preset": "safety",
            "abstain_on_incomplete": False,
            "endpoint_url": "http://127.0.0.1:8080",
        },
    )
    assert live_resp.status_code == 200
    detail = live_resp.json()
    assert detail["run_id"] == "live"
    assert detail["outcome"] == "PARTIAL"
    assert detail["provisional_answer"] == 3
    assert detail["answer_bounds"] == {"min": 3.0, "max": 8.0}
    assert len(detail["verified_spans"]) >= 2

    # 3. Seamless chain into POST /api/resume (0 LLM calls) -> ANSWERED
    resume_resp = client.post(
        "/api/resume",
        json={
            "previous_output": detail["output"],
            "operator_inputs": {
                "chf": False,
                "stroke_tia_te": False,
                "vascular_disease": False,
                "diabetes": True,
            },
        },
    )
    assert resume_resp.status_code == 200
    resumed = resume_resp.json()
    assert resumed["outcome"] == "ANSWERED"
    assert resumed["calculated_answer"] == 4
    assert resumed["parameter_provenance"]["diabetes"] == "operator_supplied"

    # 4. abstain_on_incomplete=True routes PARTIAL -> ABSTAIN
    abstain_resp = client.post(
        "/api/live/run",
        json={
            "patient_note": note,
            "calculator_id": "cha2ds2_vasc",
            "backend": "openai_compat",
            "preset": "safety",
            "abstain_on_incomplete": True,
            "endpoint_url": "http://localhost:8080",
        },
    )
    assert abstain_resp.status_code == 200
    assert abstain_resp.json()["outcome"] == "ABSTAIN"


def test_dns_rebinding_trusted_host_blocks_foreign_host(tmp_path: Path) -> None:
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        allowed_hosts=["100.119.36.33"],
    )
    client = TestClient(app)

    # T-12-1: foreign Host header rejected with 400 (DNS rebinding guard)
    evil = client.get("/api/health", headers={"Host": "evil.example"})
    assert evil.status_code == 400

    # Loopback and explicitly configured bind/Tailscale host succeed
    ok_local = client.get("/api/health", headers={"Host": "127.0.0.1:8080"})
    assert ok_local.status_code == 200
    ok_ts = client.get("/api/health", headers={"Host": "100.119.36.33:8080"})
    assert ok_ts.status_code == 200


def test_post_origin_guard_blocks_foreign_origin(tmp_path: Path) -> None:
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
    )
    client = TestClient(app)

    # T-12-2: cross-origin POST to /api/resume and /api/live/run blocked with 403
    evil_resume = client.post(
        "/api/resume",
        headers={"Origin": "https://evil.example"},
        json={
            "run_id": SYNTHETIC_DEMO_RUN_ID,
            "case_id": "ood_cha2ds2_02",
            "operator_inputs": {"chf": False},
        },
    )
    assert evil_resume.status_code == 403

    evil_live = client.post(
        "/api/live/run",
        headers={"Origin": "https://evil.example"},
        json={
            "patient_note": "72 yo male, Wt 80 kg, Ht 180 cm.",
            "calculator_id": "bmi",
        },
    )
    assert evil_live.status_code == 403

    # Allowed loopback Origin passes Origin guard cleanly
    ok_resume = client.post(
        "/api/resume",
        headers={"Origin": "http://127.0.0.1:5173"},
        json={
            "run_id": SYNTHETIC_DEMO_RUN_ID,
            "case_id": "ood_cha2ds2_02",
            "operator_inputs": {
                "chf": False,
                "stroke_tia_te": False,
                "vascular_disease": False,
                "diabetes": False,
            },
        },
    )
    assert ok_resume.status_code == 200
    assert ok_resume.json()["outcome"] == "ANSWERED"


def test_live_suggest_ranking_demographics_and_security(tmp_path: Path) -> None:
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
    )
    client = TestClient(app)

    # 1. Lipid panel -> top-1 ldl_friedewald (3/3, all_required_matched=True, auto_select_id)
    lipid_resp = client.post(
        "/api/live/suggest",
        json={
            "patient_note": (
                "52 yo male, fasting lipid panel: total cholesterol 5.8 mmol/L, "
                "HDL cholesterol 1.2 mmol/L, triglycerides 4.8 mmol/L."
            )
        },
    )
    assert lipid_resp.status_code == 200
    lbody = lipid_resp.json()
    assert len(lbody["suggestions"]) >= 1
    top = lbody["suggestions"][0]
    assert top["calculator_id"] == "ldl_friedewald"
    assert top["matched_count"] == 3
    assert top["total_required"] == 3
    assert top["all_required_matched"] is True
    assert lbody["auto_select_id"] == "ldl_friedewald"

    # 2. Demographics only (age + sex) -> ZERO suggestions (Rule 1)
    demo_resp = client.post(
        "/api/live/suggest",
        json={"patient_note": "65-year-old female with no labs mentioned."},
    )
    assert demo_resp.status_code == 200
    assert demo_resp.json()["suggestions"] == []
    assert demo_resp.json()["auto_select_id"] is None

    # 3. Foreign Origin -> 403 Forbidden (S-12)
    evil_origin = client.post(
        "/api/live/suggest",
        headers={"Origin": "https://evil.example"},
        json={"patient_note": "Na 140, Cl 104, HCO3 24"},
    )
    assert evil_origin.status_code == 403

    # 4. Payload > 20,000 chars -> 422 Unprocessable
    too_long = client.post(
        "/api/live/suggest",
        json={"patient_note": "a" * 20_001},
    )
    assert too_long.status_code == 422


def test_litert_adapter_cache_reuses_instance() -> None:
    from paracelsus_harness.adapters.replay import ReplayAdapter
    from paracelsus_harness.ui.server import _LiteRTAdapterCache

    created: list[tuple[str, str]] = []

    def builder(model_path: str, device: str) -> ReplayAdapter:
        created.append((model_path, device))
        return ReplayAdapter(responses=[])

    cache = _LiteRTAdapterCache(builder=builder)  # type: ignore[arg-type]
    with cache.acquire("/models/medgemma.litertlm", "cpu") as first:
        pass
    with cache.acquire("/models/medgemma.litertlm", "cpu") as second:
        pass
    with cache.acquire("/models/medgemma.litertlm", "gpu") as third:
        pass

    assert first is second
    assert third is not first
    assert created == [
        ("/models/medgemma.litertlm", "cpu"),
        ("/models/medgemma.litertlm", "gpu"),
    ]


def test_live_sessions_save_list_delete_and_readonly_guards(tmp_path: Path) -> None:
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
    )
    client = TestClient(app)

    # Grab a valid EngineOutput from the synthetic demo run
    demo_case = client.get(f"/api/runs/{SYNTHETIC_DEMO_RUN_ID}/cases/ood_cg_01").json()
    live_output = dict(demo_case["output"])
    live_output["case_id"] = "live_test_01"

    # 1. Save live session -> 201 Created
    save_resp = client.post(
        "/api/runs/live_sessions",
        json={
            "case_id": "live_test_01",
            "patient_note": demo_case["patient_note"],
            "output": live_output,
        },
    )
    assert save_resp.status_code == 201
    assert save_resp.json()["run_id"] == "live_sessions"
    assert save_resp.json()["case_id"] == "live_test_01"

    # 2. Appears in /api/runs with deletable=True (while demo_synthetic_v02 is deletable=False)
    runs = {r["run_id"]: r for r in client.get("/api/runs").json()["runs"]}
    assert runs["live_sessions"]["deletable"] is True
    assert runs["live_sessions"]["n_cases"] == 1
    assert runs[SYNTHETIC_DEMO_RUN_ID]["deletable"] is False

    # 3. Read-only benchmark / demo deletion rejected with 403
    ro_del = client.delete(f"/api/runs/{SYNTHETIC_DEMO_RUN_ID}/ood_cg_01")
    assert ro_del.status_code == 403

    # 4. Path traversal / invalid case_id rejected with 400
    bad_save = client.post(
        "/api/runs/live_sessions",
        json={
            "case_id": "../escape",
            "patient_note": demo_case["patient_note"],
            "output": live_output,
        },
    )
    assert bad_save.status_code == 400
    bad_del = client.delete("/api/runs/live_sessions/..%2Fescape")
    assert bad_del.status_code in {400, 404}

    # 5. Foreign Origin on save/delete rejected with 403
    evil_del = client.delete(
        "/api/runs/live_sessions/live_test_01",
        headers={"Origin": "https://evil.example"},
    )
    assert evil_del.status_code == 403

    # 6. Valid delete removes saved live session cleanly
    ok_del = client.delete("/api/runs/live_sessions/live_test_01")
    assert ok_del.status_code == 200
    assert ok_del.json()["deleted"] is True
    runs_after = {r["run_id"]: r for r in client.get("/api/runs").json()["runs"]}
    assert "live_sessions" not in runs_after


def test_suggest_calculators_supports_star_stem_boolean_anchors() -> None:
    from paracelsus_harness.ui.suggest import suggest_calculators

    suggestions, _ = suggest_calculators(
        "58-year-old male with unilateral leg enlargement and clotting history, heart rate 112 bpm."
    )
    slugs = {s.calculator_id for s in suggestions}
    assert slugs & {"wells_dvt", "wells_pe"}


@pytest.mark.parametrize("slug", sorted(CALCULATOR_DISPATCH.keys()))
def test_calculator_source_endpoint_allowlist_and_bounds(
    client: TestClient, slug: str
) -> None:
    resp = client.get(f"/api/calculators/{slug}/source")
    assert resp.status_code == 200
    body = resp.json()
    assert body["slug"] == slug
    assert body["guard_version"] == GUARD_VERSION
    assert body["source_available"] is True
    assert "def " in body["formula_source"]
    assert "def " in body["dispatch_source"]
    assert body["formula_source"] != body["dispatch_source"]
    assert len(body["source_sha256"]) == 64
    assert len(body["gate_snippets"]) == 3
    if slug == "map":
        assert "def mean_arterial_pressure" in body["formula_source"]
        assert "def _run_map" in body["dispatch_source"]
    if slug == "bmi":
        weight_field = next(f for f in body["fields"] if f["name"] == "weight")
        profiles = weight_field["bounds"]["profiles"]
        assert profiles["adult"]["hard_impossible_bounds"] == [20.0, 450.0]
        assert "all_ages" in profiles


def test_calculator_source_rejects_unknown_and_traversal(client: TestClient) -> None:
    assert client.get("/api/calculators/unknown_calc/source").status_code == 404
    for bad in ("..%2Fetc%2Fpasswd", "../etc/passwd", "bmi%00", "BMI"):
        resp = client.get(f"/api/calculators/{bad}/source")
        assert resp.status_code in {400, 404}
    # TrustedHostMiddleware blocks foreign Host header (DNS rebinding guard)
    evil_host = client.get("/api/calculators/bmi/source", headers={"Host": "evil.example"})
    assert evil_host.status_code == 400


def test_case_detail_direct_model_answer_terminal_error_and_v040_compat(
    tmp_path: Path,
) -> None:
    seed_app = create_app(runs_dir=tmp_path / "empty", data_dir=tmp_path / "empty_d")
    seed_client = TestClient(seed_app)
    base_detail = seed_client.get(f"/api/runs/{SYNTHETIC_DEMO_RUN_ID}/cases/ood_cg_01").json()

    # 1. Old v0.4.0 JSONL without terminal_error_code key loads cleanly with None
    v040_trace = dict(base_detail["output"])
    v040_trace.pop("terminal_error_code", None)
    v040_trace["case_id"] = "v040_legacy_01"
    v040_trace["z_model_calculated_answer"] = 99.5

    # 2. v0.4.1 trace with terminal_error_code + non_patient_target_value violation
    v041_trace = dict(base_detail["output"])
    v041_trace["case_id"] = "v041_term_01"
    v041_trace["outcome"] = "ABSTAIN"
    v041_trace["calculated_answer"] = None
    v041_trace["terminal_error_code"] = "DEADLINE_EXCEEDED"
    v041_trace["z_model_calculated_answer"] = None

    v041_wt_trace = dict(base_detail["output"])
    v041_wt_trace["case_id"] = "v041_wt_01"
    v041_wt_trace["outcome"] = "ABSTAIN"
    v041_wt_trace["calculated_answer"] = None
    v041_wt_trace["terminal_error_code"] = None
    turns_copy = json.loads(json.dumps(v041_wt_trace["turns"]))
    turns_copy[-1]["guard_result"]["passed"] = False
    turns_copy[-1]["guard_result"]["violations"] = [
        {
            "gate": "grounding_guard",
            "field_name": "weight",
            "code": "non_patient_target_value",
            "message": "Quote refers to weight loss delta.",
            "extracted_value": 5.0,
            "extracted_unit": "kg",
            "raw_quote": "5 kg",
            "related_fields": [],
        }
    ]
    v041_wt_trace["turns"] = turns_copy

    sub = tmp_path / "runs" / "ablation_v0.2_strict_clinical"
    sub.mkdir(parents=True)
    (sub / "compat_test.jsonl").write_text(
        "\n".join(json.dumps(x) for x in (v040_trace, v041_trace, v041_wt_trace)) + "\n",
        encoding="utf-8",
    )

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "empty_d",
        static_dir=tmp_path / "no_static",
    )
    c = TestClient(app)
    rid = "ablation_v0.2_strict_clinical__compat_test"

    d0 = c.get(f"/api/runs/{rid}/cases/v040_legacy_01").json()
    assert d0["terminal_error_code"] is None
    assert d0["direct_model_answer"] == 99.5

    d1 = c.get(f"/api/runs/{rid}/cases/v041_term_01").json()
    assert d1["terminal_error_code"] == "DEADLINE_EXCEEDED"
    assert d1["direct_model_answer"] is None

    d2 = c.get(f"/api/runs/{rid}/cases/v041_wt_01").json()
    assert any(v["code"] == "non_patient_target_value" for v in d2["violations"])


def test_resume_preserves_extracted_absent_status_and_excludes_rejected_turn0(
    tmp_path: Path,
) -> None:
    from contextlib import nullcontext

    from paracelsus_harness.adapters.replay import ReplayAdapter

    note = (
        "76-year-old female admitted with new-onset atrial fibrillation and "
        "history of hypertension. Denies diabetes mellitus."
    )
    turn0_reject_chf = json.dumps(
        {
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "76-year-old",
                    "value": 76,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                "hypertension": {
                    "status": "present",
                    "raw_quote": "history of hypertension",
                    "value": True,
                },
                "diabetes": {
                    "status": "absent",
                    "raw_quote": "Denies diabetes mellitus",
                    "value": False,
                },
                "chf": {
                    "status": "absent",
                    "raw_quote": "new-onset atrial fibrillation",
                    "value": False,
                },
                "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            }
        }
    )
    turn1_pass = json.dumps(
        {
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "76-year-old",
                    "value": 76,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                "hypertension": {
                    "status": "present",
                    "raw_quote": "history of hypertension",
                    "value": True,
                },
                "diabetes": {
                    "status": "absent",
                    "raw_quote": "Denies diabetes mellitus",
                    "value": False,
                },
                "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            }
        }
    )

    def fake_factory(_req: object, _ep: str, _model: str) -> object:
        return nullcontext(ReplayAdapter(responses=[turn0_reject_chf, turn1_pass]))

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        adapter_factory=fake_factory,
    )
    client = TestClient(app)

    # 1. Live run (M3: Turn 0 rejects chf -> Turn 1 passes as PARTIAL)
    live_resp = client.post(
        "/api/live/run",
        json={
            "calculator_id": "cha2ds2_vasc",
            "patient_note": note,
            "preset": "coverage",
        },
    )
    assert live_resp.status_code == 200
    detail = live_resp.json()
    assert detail["outcome"] == "PARTIAL"
    assert detail["effective_criterion_status"]["diabetes"] == "absent"
    assert detail["effective_criterion_status"]["hypertension"] == "present"
    assert detail["effective_criterion_status"]["chf"] == "not_mentioned"

    # 2. Resume with chf=True: diabetes MUST stay 'absent' (not flip to 'present'!)
    resume_true = client.post(
        "/api/resume",
        json={
            "previous_output": detail["output"],
            "operator_inputs": {"chf": True},
        },
    )
    assert resume_true.status_code == 200
    r1 = resume_true.json()
    assert r1["outcome"] == "PARTIAL"
    assert r1["effective_criterion_status"]["diabetes"] == "absent"
    assert r1["effective_criterion_status"]["chf"] == "present"
    assert r1["parameter_provenance"]["chf"] == "operator_supplied"
    assert r1["effective_criterion_status"]["stroke_tia_te"] == "not_mentioned"

    # 3. Resume with stroke_tia_te=False: operator-supplied False -> status 'absent'
    resume_false = client.post(
        "/api/resume",
        json={
            "previous_output": r1["output"],
            "operator_inputs": {"stroke_tia_te": False},
        },
    )
    assert resume_false.status_code == 200
    r2 = resume_false.json()
    assert r2["effective_criterion_status"]["diabetes"] == "absent"
    assert r2["effective_criterion_status"]["chf"] == "present"
    assert r2["effective_criterion_status"]["stroke_tia_te"] == "absent"
    assert r2["parameter_provenance"]["stroke_tia_te"] == "operator_supplied"

    # 4. Rejected Turn 0 without repair (safety preset -> ABSTAIN) must NOT leak chf='absent'
    def fake_abstain_factory(_req: object, _ep: str, _model: str) -> object:
        return nullcontext(ReplayAdapter(responses=[turn0_reject_chf]))

    app_abstain = create_app(
        runs_dir=tmp_path / "runs2",
        data_dir=tmp_path / "data2",
        static_dir=tmp_path / "no_static2",
        adapter_factory=fake_abstain_factory,
    )
    c_abstain = TestClient(app_abstain)
    abstain_resp = c_abstain.post(
        "/api/live/run",
        json={
            "calculator_id": "cha2ds2_vasc",
            "patient_note": note,
            "preset": "safety",
        },
    )
    assert abstain_resp.status_code == 200
    ab_detail = abstain_resp.json()
    assert ab_detail["outcome"] == "ABSTAIN"
    assert "chf" not in ab_detail["effective_criterion_status"]
    assert ab_detail["effective_criterion_status"]["diabetes"] == "absent"


def test_pr38_sse_keepalive_both_streams(tmp_path: Path) -> None:
    """PR #38: Both bundle/stream and chat/commentary emit `: keepalive` during slow inference."""
    import asyncio
    import time
    from collections.abc import AsyncIterator
    from contextlib import nullcontext
    from typing import Any

    from paracelsus_harness.adapters.base import AdapterResponse
    from paracelsus_harness.adapters.replay import ReplayAdapter

    valid_map_json = json.dumps(
        {
            "extraction_notes": "slow map",
            "parameters": {
                "sbp": {
                    "status": "present",
                    "raw_quote": "BP 120/80 mmHg",
                    "value": 120.0,
                    "unit": "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "BP 120/80 mmHg",
                    "value": 80.0,
                    "unit": "mmHg",
                },
            },
        }
    )

    class _SlowAdapter(ReplayAdapter):
        def complete(
            self,
            messages: list[dict[str, str]],
            *,
            json_schema: dict[str, Any] | None = None,
            schema_name: str | None = None,
            max_tokens: int = 1024,
            temperature: float = 0.0,
        ) -> AdapterResponse:
            time.sleep(0.14)
            return super().complete(
                messages,
                json_schema=json_schema,
                schema_name=schema_name,
                max_tokens=max_tokens,
                temperature=temperature,
            )

    def slow_adapter_factory(_req: object, _ep: str, _model: str) -> object:
        return nullcontext(_SlowAdapter(responses=[valid_map_json]))

    async def slow_commentary_stream(
        _ep: str, _payload: dict[str, Any]
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        await asyncio.sleep(0.14)
        yield ("content_delta", {"delta": "ok", "unverified_plane": True})
        yield ("commentary_completed", {"unverified_plane": True, "finish_reason": "stop"})

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        adapter_factory=slow_adapter_factory,  # type: ignore[arg-type]
        commentary_stream_factory=slow_commentary_stream,
        sse_keepalive_sec=0.05,
    )
    tc = TestClient(app)

    # 1. Plane 1 bundle SSE keepalive
    b_resp = tc.post(
        "/api/live/bundle/stream",
        json={
            "patient_note": "BP 120/80 mmHg.",
            "calculator_ids": ["map"],
            "backend": "openai_compat",
            "preset": "safety",
        },
    )
    assert b_resp.status_code == 200
    assert b_resp.headers["cache-control"] == "no-cache"
    assert b_resp.headers["x-accel-buffering"] == "no"
    assert ": keepalive\n\n" in b_resp.text
    assert "event: card_completed" in b_resp.text
    assert "event: bundle_completed" in b_resp.text

    # Extract bundle_run_id from bundle_started frame
    bundle_run_id: str | None = None
    for block in b_resp.text.split("\n\n"):
        if "event: bundle_started" in block:
            for line in block.splitlines():
                if line.startswith("data:"):
                    bundle_run_id = json.loads(line[5:].strip())["bundle_run_id"]
    assert bundle_run_id

    # 2. Plane 2 commentary SSE keepalive
    c_resp = tc.post(
        "/api/live/chat/commentary",
        json={
            "bundle_run_id": bundle_run_id,
            "user_question": "What caveats?",
            "language": "ru",
        },
    )
    assert c_resp.status_code == 200
    assert c_resp.headers["cache-control"] == "no-cache"
    assert c_resp.headers["x-accel-buffering"] == "no"
    assert ": keepalive\n\n" in c_resp.text
    assert "event: content_delta" in c_resp.text
    assert "event: commentary_completed" in c_resp.text


def test_pr41_ui_static_dir_priority_and_missing_fallback(tmp_path: Path) -> None:
    """PR #41: Packaged ui/static beats workbench/dist; missing bundle degrades cleanly."""
    from paracelsus_harness.ui.server import _resolve_ui_static_dir

    pkg_dir = tmp_path / "pkg_static"
    dev_dir = tmp_path / "dev_dist"
    pkg_dir.mkdir()
    dev_dir.mkdir()
    (dev_dir / "index.html").write_text("<html><body>dev-dist</body></html>", encoding="utf-8")

    # 1. When packaged static is absent, dev fallback workbench/dist is selected
    assert _resolve_ui_static_dir(packaged_dir=pkg_dir, dev_dist_dir=dev_dir) == dev_dir

    # 2. When packaged static has index.html, it wins over dev workbench/dist
    (pkg_dir / "index.html").write_text(
        "<html><body><div id=\"root\">packaged</div></body></html>", encoding="utf-8"
    )
    assert _resolve_ui_static_dir(packaged_dir=pkg_dir, dev_dist_dir=dev_dir) == pkg_dir

    app_pkg = create_app(
        runs_dir=tmp_path / "runs1",
        data_dir=tmp_path / "data1",
        static_dir=pkg_dir,
    )
    with TestClient(app_pkg) as tc_pkg:
        root_ok = tc_pkg.get("/")
        assert root_ok.status_code == 200
        assert '<div id="root">packaged</div>' in root_ok.text
        doc_ok = tc_pkg.get("/api/doctor")
        assert doc_ok.status_code == 200
        assert doc_ok.json()["paracelsus_version"] == __version__

    # 3. When neither exists, app starts cleanly: /api/doctor == 200, GET / == 503 with guidance
    missing_dir = tmp_path / "missing_static"
    assert _resolve_ui_static_dir(packaged_dir=missing_dir, dev_dist_dir=missing_dir) is None
    app_missing = create_app(
        runs_dir=tmp_path / "runs2",
        data_dir=tmp_path / "data2",
        static_dir=missing_dir,
    )
    with TestClient(app_missing) as tc_missing:
        doc_resp = tc_missing.get("/api/doctor")
        assert doc_resp.status_code == 200
        assert doc_resp.json()["guard_version"] == GUARD_VERSION
        root_missing = tc_missing.get("/")
        assert root_missing.status_code == 503
        body = root_missing.json()
        assert body["status"] == "ui_bundle_missing"
        assert "npm run build" in body["detail"]
