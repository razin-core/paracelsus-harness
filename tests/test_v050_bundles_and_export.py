"""Offline tests for v0.5.0-b (PR 2): bundles, canonical scalars, SSE, export, Plane 2."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from paracelsus_harness.adapters.openai_compat import (
    OpenAICompatibleAdapter,
    resolve_backend_profile,
)
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.bundles import (
    CANONICAL_SCALAR_CONCEPTS,
    CLINICAL_BUNDLES_BY_ID,
    FIELD_TO_CONCEPT_ID,
    MAX_BUNDLE_CALCULATORS,
    BundleRunRecord,
    InMemoryBundleStore,
    detect_cross_card_scalar_conflicts,
    resolve_bundle_calculators,
)
from paracelsus_harness.calculators.registry import CALCULATOR_SPECS
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.export import render_clinical_summary
from paracelsus_harness.ui.commentary import (
    ChatHistoryTurn,
    CommentaryRequest,
    CommentaryStreamEvent,
    build_commentary_payload,
)
from paracelsus_harness.ui.server import LiveRunRequest, create_app


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = "message"
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = current_event
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_plane1_openai_compat_reasoning_budget_gating_and_leak_guard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_llama: dict[str, Any] = {}

    def llama_handler(request: httpx.Request) -> httpx.Response:
        captured_llama.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"parameters": {}}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    with OpenAICompatibleAdapter(
        "http://127.0.0.1:8080",
        "medgemma-2-e4b",
        backend_profile="llama_server",
        client=httpx.Client(transport=httpx.MockTransport(llama_handler)),
    ) as adapter:
        adapter.complete([{"role": "user", "content": "hi"}], json_schema={"type": "object"})

    assert captured_llama["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured_llama["reasoning_budget_tokens"] == 0
    assert captured_llama["thinking_budget_tokens"] == 0

    captured_strict: dict[str, Any] = {}

    def strict_handler(request: httpx.Request) -> httpx.Response:
        captured_strict.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"parameters": {}}'}}]},
        )

    with OpenAICompatibleAdapter(
        "http://127.0.0.1:8080",
        "gpt-4o-mini",
        backend_profile="openai_strict",
        client=httpx.Client(transport=httpx.MockTransport(strict_handler)),
    ) as strict_adapter:
        strict_adapter.complete([{"role": "user", "content": "hi"}], json_schema={"type": "object"})

    for forbidden in (
        "chat_template_kwargs",
        "reasoning_budget_tokens",
        "thinking_budget_tokens",
        "cache_prompt",
    ):
        assert forbidden not in captured_strict

    # Defensive Plane 1 check: reasoning_content with empty content fails closed
    def leak_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "", "reasoning_content": "secret thought leak"}}
                ]
            },
        )

    with caplog.at_level(logging.WARNING):
        with OpenAICompatibleAdapter(
            "http://127.0.0.1:8080",
            "medgemma-2-e4b",
            client=httpx.Client(transport=httpx.MockTransport(leak_handler)),
        ) as leak_adapter:
            with pytest.raises(ValueError, match="reasoning_content"):
                leak_adapter.complete(
                    [{"role": "user", "content": "hi"}], json_schema={"type": "object"}
                )
    assert any("reasoning_content" in rec.message for rec in caplog.records)


def test_canonical_scalar_concepts_and_presets_invariants() -> None:
    specs_by_slug = {s.slug: s for s in CALCULATOR_SPECS}

    # Preset clinical hygiene: no ckd_epi_2021_cr inside acute renal preset
    assert "aki_nephrology" not in CLINICAL_BUNDLES_BY_ID
    renal = CLINICAL_BUNDLES_BY_ID["renal_electrolytes"]
    assert "ckd_epi_2021_cr" not in renal.calculator_ids

    # Max calculators validation
    with pytest.raises(ValueError, match=str(MAX_BUNDLE_CALCULATORS)):
        resolve_bundle_calculators(
            calculator_ids=[
                "cha2ds2_vasc",
                "has_bled",
                "cockcroft_gault_crcl",
                "qsofa",
                "sirs",
                "map",
                "gcs",
            ]
        )

    # Strict canonical mapping audit against CALCULATOR_SPECS
    for concept in CANONICAL_SCALAR_CONCEPTS:
        assert concept.value_type in {"float", "enum"}
        for calc_id, field_name in concept.mappings:
            assert calc_id in specs_by_slug, f"Unknown calculator {calc_id!r}"
            spec = specs_by_slug[calc_id]
            assert field_name in spec.field_map, f"Missing {calc_id}.{field_name}"
            policy = spec.field_map[field_name]
            assert policy.value_type != "bool", (
                f"Boolean leaked into shared scalars: {calc_id}.{field_name}"
            )
            assert policy.field_kind != "clinical_judgment", (
                f"Clinical judgment field leaked into shared scalars: {calc_id}.{field_name}"
            )
            assert policy.value_type == concept.value_type
            if concept.value_type == "float":
                assert policy.canonical_unit == concept.canonical_unit

    # Urine electrolytes must NEVER be mapped to serum concepts; hypertension must NEVER be shared
    assert ("fena", "urine_sodium") not in FIELD_TO_CONCEPT_ID
    assert ("fena", "urine_creatinine") not in FIELD_TO_CONCEPT_ID
    assert ("cha2ds2_vasc", "hypertension") not in FIELD_TO_CONCEPT_ID
    assert ("has_bled", "hypertension") not in FIELD_TO_CONCEPT_ID


def test_cross_card_scalar_conflict_and_ram_only_store_lru_ttl() -> None:
    note = "Blood pressure initially 140/80 mmHg, later 88/54 mmHg, RR 24/min, alert."
    map_resp = json.dumps(
        {
            "parameters": {
                "sbp": {
                    "status": "present",
                    "raw_quote": "140/80 mmHg",
                    "value": 140,
                    "unit": "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "140/80 mmHg",
                    "value": 80,
                    "unit": "mmHg",
                },
            }
        }
    )
    qsofa_resp = json.dumps(
        {
            "parameters": {
                "sbp": {
                    "status": "present",
                    "raw_quote": "88/54 mmHg",
                    "value": 88,
                    "unit": "mmHg",
                },
                "respiratory_rate": {
                    "status": "present",
                    "raw_quote": "RR 24/min",
                    "value": 24,
                    "unit": "breaths/min",
                },
                "altered_mentation": {"status": "absent", "raw_quote": "alert", "value": False},
            }
        }
    )
    out_map = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[map_resp]), model_id="t"
    ).run_case(case_id="c_map", calculator_id="map", patient_note=note)
    out_qsofa = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[qsofa_resp]), model_id="t"
    ).run_case(case_id="c_qsofa", calculator_id="qsofa", patient_note=note)
    conflicts = detect_cross_card_scalar_conflicts({"map": out_map, "qsofa": out_qsofa})
    assert len(conflicts) == 1
    assert conflicts[0].flag_code == "cross_card_scalar_conflict"
    assert conflicts[0].concept_id == "sbp"
    assert conflicts[0].values_by_calculator == {"map": 140.0, "qsofa": 88.0}

    # RAM-only LRU + TTL store
    now = [1000.0]
    store = InMemoryBundleStore(max_entries=2, ttl_sec=60.0, clock=lambda: now[0])
    for bid in ("b1", "b2", "b3"):
        store.put(
            BundleRunRecord(
                bundle_run_id=bid,
                bundle_id="custom",
                calculator_ids=["map"],
                patient_note="BP 120/80",
                temporal_mode="admission_baseline",
                endpoint_url="http://127.0.0.1:8080",
                backend="openai_compat",
                model_id="t",
            )
        )
    assert store.get("b1") is None  # LRU evicted
    assert store.get("b2") is not None
    assert store.get("b3") is not None
    now[0] += 120.0
    assert store.get("b2") is None  # TTL expired
    assert len(store) == 0


def test_bundle_sse_sync_resume_export_and_plane2_commentary_api(tmp_path: Path) -> None:
    note = (
        "76-year-old female admitted with new-onset atrial fibrillation and "
        "history of hypertension. Denies diabetes mellitus."
    )
    cha_resp = json.dumps(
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
    cg_resp = json.dumps(
        {
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "76-year-old",
                    "value": 76,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                "weight": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "height": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "creatinine": {"status": "not_mentioned", "raw_quote": None, "value": None},
            }
        }
    )

    def fake_adapter_factory(req: LiveRunRequest, _ep: str, _model: str) -> Any:
        if req.calculator_id == "cha2ds2_vasc":
            return nullcontext(ReplayAdapter(responses=[cha_resp]))
        if req.calculator_id == "cockcroft_gault_crcl":
            return nullcontext(ReplayAdapter(responses=[cg_resp]))
        raise AssertionError(f"Unexpected calculator {req.calculator_id}")

    captured_commentary_reqs: list[tuple[str, dict[str, Any]]] = []

    async def fake_commentary_stream(
        endpoint_url: str, payload: dict[str, Any]
    ) -> AsyncIterator[CommentaryStreamEvent]:
        captured_commentary_reqs.append((endpoint_url, payload))
        if payload.get("reasoning_budget_tokens", 0) > 0:
            yield (
                "reasoning_delta",
                {"delta": "Checking CrCl missing labs...", "unverified_plane": True},
            )
        yield (
            "content_delta",
            {"delta": "Consider asking about prior stroke/TIA.", "unverified_plane": True},
        )
        yield ("commentary_completed", {"unverified_plane": True, "finish_reason": "stop"})

    bundle_store = InMemoryBundleStore()
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        adapter_factory=fake_adapter_factory,
        bundle_store=bundle_store,
        commentary_stream_factory=fake_commentary_stream,
    )
    client = TestClient(app)

    # 1. GET /api/bundles
    cat_resp = client.get("/api/bundles")
    assert cat_resp.status_code == 200
    cat_body = cat_resp.json()
    assert cat_body["max_calculators"] == MAX_BUNDLE_CALCULATORS
    bundle_ids = {b["bundle_id"] for b in cat_body["bundles"]}
    assert {"afib_anticoag", "sepsis_icu", "cardio_chest_pain", "renal_electrolytes"} <= bundle_ids

    # 2. POST /api/live/bundle/stream (SSE)
    stream_resp = client.post(
        "/api/live/bundle/stream",
        json={
            "patient_note": note,
            "calculator_ids": ["cha2ds2_vasc", "cockcroft_gault_crcl"],
            "preset": "safety",
        },
    )
    assert stream_resp.status_code == 200
    assert stream_resp.headers["cache-control"] == "no-cache"
    assert stream_resp.headers["x-accel-buffering"] == "no"
    events = _parse_sse(stream_resp.text)
    ev_names = [e[0] for e in events]
    assert ev_names[0] == "bundle_started"
    assert ev_names[-1] == "bundle_completed"
    assert ev_names.count("card_completed") == 2
    bundle_run_id = events[0][1]["bundle_run_id"]
    completed_payload = events[-1][1]
    shared_missing_ids = {s["concept_id"] for s in completed_payload["shared_missing_scalars"]}
    assert {"serum_creatinine", "actual_weight", "height"} <= shared_missing_ids

    # 3. POST /api/bundle/resume rejects boolean sharing & bare numerics (422), unknown id (404)
    assert (
        client.post(
            "/api/bundle/resume",
            json={"bundle_run_id": "bundle_missing", "shared_scalar_inputs": {"sex": "Female"}},
        ).status_code
        == 404
    )
    bool_share_resp = client.post(
        "/api/bundle/resume",
        json={"bundle_run_id": bundle_run_id, "shared_scalar_inputs": {"hypertension": True}},
    )
    assert bool_share_resp.status_code == 422
    bare_num_resp = client.post(
        "/api/bundle/resume",
        json={"bundle_run_id": bundle_run_id, "shared_scalar_inputs": {"serum_creatinine": 1.0}},
    )
    assert bare_num_resp.status_code == 422

    # 4. Sync 0ms bundle resume with SI units + per-calc boolean
    resume_resp = client.post(
        "/api/bundle/resume",
        json={
            "bundle_run_id": bundle_run_id,
            "shared_scalar_inputs": {
                "serum_creatinine": {"value": 88.4, "unit": "umol/L"},
                "actual_weight": {"value": 68, "unit": "kg"},
                "height": {"value": 165, "unit": "cm"},
            },
            "per_calc_inputs": {
                "cha2ds2_vasc": {"chf": True, "stroke_tia_te": False, "vascular_disease": False}
            },
        },
    )
    assert resume_resp.status_code == 200
    rbody = resume_resp.json()
    cards_by_id = {c["calculator_id"]: c for c in rbody["cards"]}
    assert cards_by_id["cha2ds2_vasc"]["outcome"] == "ANSWERED"
    assert cards_by_id["cha2ds2_vasc"]["calculated_answer"] == 5
    assert cards_by_id["cha2ds2_vasc"]["effective_criterion_status"]["diabetes"] == "absent"
    assert cards_by_id["cha2ds2_vasc"]["effective_criterion_status"]["chf"] == "present"
    assert cards_by_id["cockcroft_gault_crcl"]["outcome"] == "ANSWERED"
    assert cards_by_id["cockcroft_gault_crcl"]["calculated_answer"] > 40.0
    cg_prov = cards_by_id["cockcroft_gault_crcl"]["parameter_provenance"]
    assert cg_prov["creatinine"] == "operator_supplied"

    # 5. Deterministic /api/export/summary (normal, redacted, Plane 2 isolation)
    exp_default = client.post(
        "/api/export/summary",
        json={
            "bundle_run_id": bundle_run_id,
            "format": "markdown",
            "language": "ru",
            "include_unverified_notes": False,
            "unverified_notes": "SECRET_PLANE2_NOTE",
        },
    )
    assert exp_default.status_code == 200
    md = exp_default.json()["content"]
    assert "NON-DIAGNOSTIC / RESEARCH-ONLY" in md
    assert "Denies diabetes mellitus" in md
    assert "SECRET_PLANE2_NOTE" not in md

    exp_redacted = client.post(
        "/api/export/summary",
        json={
            "bundle_run_id": bundle_run_id,
            "format": "markdown",
            "language": "uk",
            "redact": True,
            "include_unverified_notes": True,
            "unverified_notes": "Plane 2 note text.",
        },
    )
    assert exp_redacted.status_code == 200
    md_red = exp_redacted.json()["content"]
    assert "Denies diabetes mellitus" not in md_red
    assert "[REDACTED sha256=" in md_red
    assert "> [!WARNING]" in md_red
    assert "Plane 2 note text." in md_red

    # Stateless fallback export works without bundle_run_id
    stateless_md = render_clinical_summary(
        [bundle_store.get(bundle_run_id).cards["cha2ds2_vasc"]],  # type: ignore[union-attr]
        export_format="plain_text",
        language="en",
    )
    assert "cha2ds2_vasc" in stateless_md

    # 6. Plane 2 /api/live/chat/commentary (Deep Think clamp, strict gating, SSRF, read-only)
    before_snapshot = {
        k: v.model_dump() for k, v in bundle_store.get(bundle_run_id).cards.items()  # type: ignore[union-attr]
    }
    ssrf_resp = client.post(
        "/api/live/chat/commentary",
        json={
            "bundle_run_id": bundle_run_id,
            "endpoint_url": "http://169.254.169.254/latest",
        },
    )
    assert ssrf_resp.status_code == 400

    history_12 = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}
        for i in range(12)
    ]
    comm_resp = client.post(
        "/api/live/chat/commentary",
        json={
            "bundle_run_id": bundle_run_id,
            "user_question": "What else should I ask?",
            "history": history_12,
            "language": "ru",
            "deep_think": True,
            "reasoning_budget_tokens": 9999,
            "backend_profile": "llama_server",
        },
    )
    assert comm_resp.status_code == 200
    assert comm_resp.headers["x-accel-buffering"] == "no"
    c_events = _parse_sse(comm_resp.text)
    assert all(ev[1].get("unverified_plane") is True for ev in c_events)
    assert c_events[0][0] == "commentary_started"
    assert c_events[0][1]["reasoning_budget_tokens"] == 512
    assert any(ev[0] == "reasoning_delta" for ev in c_events)
    assert any(ev[0] == "content_delta" for ev in c_events)
    assert c_events[-1][0] == "commentary_completed"

    # Verify llama_server payload details, clean reasoning_budget_message, & 8-turn history cap
    _, sent_payload = captured_commentary_reqs[-1]
    assert sent_payload["reasoning_budget_tokens"] == 512
    assert sent_payload["thinking_budget_tokens"] == 512
    rbm = sent_payload["reasoning_budget_message"]
    assert isinstance(rbm, str) and rbm.strip() and rbm.endswith("\n")
    for forbidden_tag in ("</thought>", "</think>", "<|", ">"):
        assert forbidden_tag not in rbm
    assert sent_payload["chat_template_kwargs"] == {"enable_thinking": True}
    # system + snapshot + 8 history turns + user_question = 11 messages
    assert len(sent_payload["messages"]) == 11

    # Verify openai_strict (and remote HTTPS auto-detection) omits all llama.cpp-specific keys
    strict_payload, strict_budget = build_commentary_payload(
        bundle_store.get(bundle_run_id),  # type: ignore[arg-type]
        CommentaryRequest(
            bundle_run_id=bundle_run_id,
            deep_think=True,
            endpoint_url="https://api.openai.com/v1",
            history=[ChatHistoryTurn(role="user", content="hello")],
        ),
        model_id="gpt-4o-mini",
    )
    assert strict_budget == 0
    for k in (
        "chat_template_kwargs",
        "reasoning_budget_tokens",
        "thinking_budget_tokens",
        "reasoning_budget_message",
        "cache_prompt",
    ):
        assert k not in strict_payload

    # Verify deep_think=False on loopback llama_server sends explicit 0 budgets
    no_think_payload, no_think_budget = build_commentary_payload(
        bundle_store.get(bundle_run_id),  # type: ignore[arg-type]
        CommentaryRequest(
            bundle_run_id=bundle_run_id,
            deep_think=False,
            endpoint_url="http://127.0.0.1:8080",
        ),
        model_id="medgemma-2-e4b",
    )
    assert no_think_budget == 0
    assert no_think_payload["reasoning_budget_tokens"] == 0
    assert no_think_payload["thinking_budget_tokens"] == 0
    assert no_think_payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_budget_message" not in no_think_payload

    # Plane 1 store was NOT mutated by Plane 2 commentary
    after_snapshot = {
        k: v.model_dump() for k, v in bundle_store.get(bundle_run_id).cards.items()  # type: ignore[union-attr]
    }
    assert after_snapshot == before_snapshot


def test_pr35_audit_units_backend_profile_and_history_char_budget(tmp_path: Path) -> None:
    from paracelsus_harness.bundles import resume_bundle_with_operator_inputs
    from paracelsus_harness.ui.commentary import MAX_COMMENTARY_HISTORY_CHARS

    # 1. SI vs US parity in detect_cross_card_scalar_conflicts (1.5 mg/dL == 132.6 umol/L -> 0)
    note_parity = (
        "65-year-old female, serum creatinine 1.5 mg/dL (132.6 umol/L), "
        "weight 65 kg, height 165 cm."
    )
    ckd_mg = json.dumps(
        {
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "65-year-old",
                    "value": 65,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                "creatinine": {
                    "status": "present",
                    "raw_quote": "creatinine 1.5 mg/dL",
                    "value": 1.5,
                    "unit": "mg/dL",
                },
            }
        }
    )
    cg_si = json.dumps(
        {
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "65-year-old",
                    "value": 65,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                "weight": {
                    "status": "present",
                    "raw_quote": "weight 65 kg",
                    "value": 65,
                    "unit": "kg",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "height 165 cm",
                    "value": 165,
                    "unit": "cm",
                },
                "creatinine": {
                    "status": "present",
                    "raw_quote": "132.6 umol/L",
                    "value": 132.6,
                    "unit": "umol/L",
                },
            }
        }
    )
    out_ckd = ParacelsusEngine(adapter=ReplayAdapter(responses=[ckd_mg]), model_id="t").run_case(
        case_id="c1", calculator_id="ckd_epi_2021_cr", patient_note=note_parity
    )
    out_cg = ParacelsusEngine(adapter=ReplayAdapter(responses=[cg_si]), model_id="t").run_case(
        case_id="c2", calculator_id="cockcroft_gault_crcl", patient_note=note_parity
    )
    assert detect_cross_card_scalar_conflicts(
        {"ckd_epi_2021_cr": out_ckd, "cockcroft_gault_crcl": out_cg}
    ) == []

    # Real discrepancy (1.2 mg/dL vs 212 umol/L ~= 2.4 mg/dL) -> conflict flagged
    note_diff = "65-year-old female, creatinine 1.2 mg/dL earlier, later 212 umol/L, 65 kg, 165 cm."
    out_ckd_low = ParacelsusEngine(
        adapter=ReplayAdapter(
            responses=[
                json.dumps(
                    {
                        "parameters": {
                            "age": {
                                "status": "present",
                                "raw_quote": "65-year-old",
                                "value": 65,
                                "unit": "years",
                            },
                            "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                            "creatinine": {
                                "status": "present",
                                "raw_quote": "creatinine 1.2 mg/dL",
                                "value": 1.2,
                                "unit": "mg/dL",
                            },
                        }
                    }
                )
            ]
        ),
        model_id="t",
    ).run_case(case_id="c3", calculator_id="ckd_epi_2021_cr", patient_note=note_diff)
    out_cg_high = ParacelsusEngine(
        adapter=ReplayAdapter(
            responses=[
                json.dumps(
                    {
                        "parameters": {
                            "age": {
                                "status": "present",
                                "raw_quote": "65-year-old",
                                "value": 65,
                                "unit": "years",
                            },
                            "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
                            "weight": {
                                "status": "present",
                                "raw_quote": "65 kg",
                                "value": 65,
                                "unit": "kg",
                            },
                            "height": {
                                "status": "present",
                                "raw_quote": "165 cm",
                                "value": 165,
                                "unit": "cm",
                            },
                            "creatinine": {
                                "status": "present",
                                "raw_quote": "212 umol/L",
                                "value": 212,
                                "unit": "umol/L",
                            },
                        }
                    }
                )
            ]
        ),
        model_id="t",
    ).run_case(
        case_id="c4",
        calculator_id="cockcroft_gault_crcl",
        patient_note=note_diff,
        temporal_mode="latest_current",
    )
    conflicts = detect_cross_card_scalar_conflicts(
        {"ckd_epi_2021_cr": out_ckd_low, "cockcroft_gault_crcl": out_cg_high}
    )
    assert len(conflicts) == 1
    assert conflicts[0].concept_id == "serum_creatinine"

    # 2. Incompatible unit (unit="kg" for serum_creatinine) rejected cleanly with ValueError
    with pytest.raises(ValueError, match="incompatible unit"):
        resume_bundle_with_operator_inputs(
            {"ckd_epi_2021_cr": out_ckd},
            shared_scalar_inputs={"serum_creatinine": {"value": 1.5, "unit": "kg"}},
            allow_overwrite_grounded=True,
        )

    # SI conversion in resume_bundle_with_operator_inputs (mmol/L glucose + BUN)
    out_osmo = ParacelsusEngine(
        adapter=ReplayAdapter(
            responses=[
                json.dumps(
                    {
                        "parameters": {
                            "sodium": {
                                "status": "present",
                                "raw_quote": "Na 140 mEq/L",
                                "value": 140,
                                "unit": "mEq/L",
                            },
                            "glucose": {
                                "status": "not_mentioned",
                                "raw_quote": None,
                                "value": None,
                            },
                            "bun": {"status": "not_mentioned", "raw_quote": None, "value": None},
                        }
                    }
                )
            ]
        ),
        model_id="t",
        max_repair_turns=0,
    ).run_case(case_id="c5", calculator_id="serum_osmolality", patient_note="Na 140 mEq/L.")
    resumed_si = resume_bundle_with_operator_inputs(
        {"serum_osmolality": out_osmo},
        shared_scalar_inputs={
            "serum_glucose": {"value": 10.0, "unit": "mmol/L"},
            "bun": {"value": 5.0, "unit": "mmol/L"},
        },
    )
    assert resumed_si["serum_osmolality"].outcome == "ANSWERED"
    assert resumed_si["serum_osmolality"].calculated_answer is not None
    assert 290.0 <= float(resumed_si["serum_osmolality"].calculated_answer) <= 300.0

    # 3. backend_profile auto-resolution never treats remote HTTPS APIs as llama_server
    assert resolve_backend_profile("http://127.0.0.1:8080") == "llama_server"
    assert resolve_backend_profile("http://localhost:18080") == "llama_server"
    assert resolve_backend_profile("https://api.openai.com/v1") == "openai_strict"
    assert resolve_backend_profile("https://openrouter.ai/api/v1") == "openai_strict"
    assert resolve_backend_profile("https://my-llama.example.com", "llama_server") == "llama_server"

    # 4. Plane 2 history total character cap (<= MAX_COMMENTARY_HISTORY_CHARS)
    rec = BundleRunRecord(
        bundle_run_id="b_hist",
        bundle_id="custom",
        calculator_ids=["serum_osmolality"],
        patient_note="Na 140 mEq/L.",
        temporal_mode="admission_baseline",
        endpoint_url="http://127.0.0.1:8080",
        backend="openai_compat",
        model_id="t",
        cards=resumed_si,
    )
    long_history = [
        ChatHistoryTurn(role="user" if i % 2 == 0 else "assistant", content=("x" * 1800))
        for i in range(8)
    ]
    hist_payload, _ = build_commentary_payload(
        rec,
        CommentaryRequest(
            bundle_run_id="b_hist",
            history=long_history,
            user_question="Short Q",
        ),
        model_id="t",
    )
    # History messages sit between snapshot (idx 1) and user_question (idx -1)
    hist_msgs = hist_payload["messages"][2:-1]
    assert sum(len(m["content"]) for m in hist_msgs) <= MAX_COMMENTARY_HISTORY_CHARS
    assert len(hist_msgs) == 3  # 3 * 1800 = 5400 <= 6000, 4th would exceed 6000


def test_pr36_commentary_deep_think_max_tokens_budget_and_cap() -> None:
    """PR #38: Plane 2 default max_tokens=768, Deep Think +256->1024, hard ceiling <= 1536."""
    from paracelsus_harness.ui.commentary import (
        DEFAULT_COMMENTARY_MAX_TOKENS,
        MAX_COMMENTARY_TOKENS,
    )

    rec = BundleRunRecord(
        bundle_run_id="b_budget",
        bundle_id="custom",
        calculator_ids=["gcs"],
        patient_note="Intubated, E4 M6.",
        temporal_mode="admission_baseline",
        endpoint_url="http://127.0.0.1:18080",
        backend="openai_compat",
        model_id="medgemma-2-e4b",
        cards={},
    )

    # deep_think=False -> defaults to 768 (Cyrillic headroom)
    off_payload, off_budget = build_commentary_payload(
        rec,
        CommentaryRequest(
            bundle_run_id="b_budget",
            deep_think=False,
            reasoning_budget_tokens=256,
        ),
        model_id="medgemma-2-e4b",
    )
    assert off_budget == 0
    assert off_payload["max_tokens"] == DEFAULT_COMMENTARY_MAX_TOKENS == 768

    # deep_think=True, reasoning_budget_tokens=256 -> 768 + 256 == 1024
    on_payload, on_budget = build_commentary_payload(
        rec,
        CommentaryRequest(
            bundle_run_id="b_budget",
            deep_think=True,
            reasoning_budget_tokens=256,
        ),
        model_id="medgemma-2-e4b",
    )
    assert on_budget == 256
    assert on_payload["max_tokens"] == 1024
    assert on_payload["reasoning_budget_tokens"] == 256

    # Hard ceiling <= 1536 even with larger base max_tokens + budget
    cap_payload, cap_budget = build_commentary_payload(
        rec,
        CommentaryRequest(
            bundle_run_id="b_budget",
            deep_think=True,
            reasoning_budget_tokens=9999,
            max_tokens=1400,
        ),
        model_id="medgemma-2-e4b",
    )
    assert cap_budget == 512
    assert cap_payload["max_tokens"] == MAX_COMMENTARY_TOKENS == 1536

    # openai_strict omits reasoning budget and keeps base max_tokens (768)
    strict_payload, strict_budget = build_commentary_payload(
        rec,
        CommentaryRequest(
            bundle_run_id="b_budget",
            deep_think=True,
            reasoning_budget_tokens=256,
            endpoint_url="https://api.openai.com/v1",
        ),
        model_id="gpt-4o-mini",
    )
    assert strict_budget == 0
    assert strict_payload["max_tokens"] == 768


def test_pr38_commentary_stream_uses_http_timeout_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """PR #38: Plane 2 stream_openai_commentary_events reads PARACELSUS_HTTP_TIMEOUT_SEC."""
    import asyncio

    from paracelsus_harness.ui import commentary as commentary_mod

    seen_timeouts: list[float | None] = []

    class _DummyStreamResp:
        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self) -> Any:
            yield 'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}'
            yield "data: [DONE]"

        async def __aenter__(self) -> _DummyStreamResp:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    class _CapturingAsyncClient:
        def __init__(self, *, timeout: httpx.Timeout, follow_redirects: bool = False) -> None:
            seen_timeouts.append(timeout.read)

        def stream(self, *_args: object, **_kwargs: object) -> _DummyStreamResp:
            return _DummyStreamResp()

        async def __aenter__(self) -> _CapturingAsyncClient:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(commentary_mod.httpx, "AsyncClient", _CapturingAsyncClient)

    async def _drain(explicit: float | None) -> list[tuple[str, dict[str, Any]]]:
        out: list[tuple[str, dict[str, Any]]] = []
        async for ev in commentary_mod.stream_openai_commentary_events(
            "http://127.0.0.1:8080", {"model": "m"}, timeout_sec=explicit
        ):
            out.append(ev)
        return out

    monkeypatch.setenv("PARACELSUS_HTTP_TIMEOUT_SEC", "240")
    evs1 = asyncio.run(_drain(None))
    assert any(name == "content_delta" for name, _ in evs1)
    assert seen_timeouts[-1] == 240.0

    # Explicit timeout_sec overrides env var
    asyncio.run(_drain(55.0))
    assert seen_timeouts[-1] == 55.0
