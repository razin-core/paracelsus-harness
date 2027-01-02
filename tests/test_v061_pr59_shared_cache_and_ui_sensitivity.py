"""PR #59 (v0.6.1 Stage 3): SharedEntityCache, UI decision_sensitive_fields & 3 PR #58 fixes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp import Client

from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.bundles import (
    SharedEntityCache,
    build_bundle_follow_up,
)
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.mcp.server import (
    McpServerConfig,
    _resolve_mode_b_engine_params,
    _resolve_mode_b_model_label,
    create_mcp_server,
)
from paracelsus_harness.models import EngineOutput
from paracelsus_harness.ui.server import create_app


def _nm(val: float, unit: str | None, quote: str) -> dict[str, Any]:
    return {"status": "present", "value": val, "unit": unit, "raw_quote": quote}


def _cr(val: bool | str, quote: str, status: str = "present") -> dict[str, Any]:
    return {"status": status, "value": val, "raw_quote": quote}


def _unm(kind: str = "crit") -> dict[str, Any]:
    if kind == "num":
        return {"status": "not_mentioned", "value": None, "unit": None, "raw_quote": None}
    return {"status": "not_mentioned", "value": None, "raw_quote": None}


def _run(calc_id: str, note: str, params: dict[str, Any]) -> EngineOutput:
    eng = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[json.dumps({"parameters": params}, ensure_ascii=False)]),
        model_id="pr59-unit",
        max_repair_turns=0,
    )
    return eng.run_case(
        case_id=f"pr59_{calc_id}",
        calculator_id=calc_id,
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )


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


# ---------------------------------------------------------------------------
# 1. Three PR #58 review micro-fixes
# ---------------------------------------------------------------------------


def test_pr58_fix1_mcp_mode_b_reuses_single_adapter_and_litert_profile() -> None:
    cfg_litert = McpServerConfig(
        backend="litert",
        litert_model_path="/models/medgemma-2-e4b-it.litertlm",
        litert_device="cpu",
    )
    assert _resolve_mode_b_model_label(cfg_litert) == "medgemma-2-e4b-it.litertlm"
    assert _resolve_mode_b_engine_params(cfg_litert) == (False, 1024)

    note = "Weight 80 kg, height 180 cm. BP 120/80 mmHg."
    bmi_resp = json.dumps(
        {
            "parameters": {
                "weight": _nm(80.0, "kg", "Weight 80 kg"),
                "height": _nm(180.0, "cm", "height 180 cm"),
            }
        }
    )
    map_resp = json.dumps(
        {
            "parameters": {
                "sbp": _nm(120.0, "mmHg", "BP 120/80 mmHg"),
                "dbp": _nm(80.0, "mmHg", "BP 120/80 mmHg"),
            }
        }
    )
    factory_opens = 0
    llm_calls = 0

    class _CountingReplay(ReplayAdapter):
        def complete(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal llm_calls
            llm_calls += 1
            return super().complete(*args, **kwargs)

    @contextmanager
    def _factory(_cfg: McpServerConfig, _scope: str) -> Iterator[ModelAdapter]:
        nonlocal factory_opens
        factory_opens += 1
        yield _CountingReplay(responses=[bmi_resp, map_resp])

    srv = create_mcp_server(
        McpServerConfig(backend="none", model="test-4b"),
        adapter_factory=_factory,
    )

    async def _run_async() -> dict[str, Any]:
        async with Client(srv) as client:
            res = await client.call_tool(
                "run_bundle",
                {"patient_note": note, "calculator_ids": ["bmi", "bsa_mosteller", "map"]},
            )
            assert not res.is_error, res.content
            assert isinstance(res.structured_content, dict)
            return res.structured_content

    data = asyncio.run(_run_async())
    # Adapter opened strictly ONCE for the whole 3-card bundle; bsa_mosteller reused cache (2 LLM)
    assert factory_opens == 1
    assert llm_calls == 2
    assert data["cache_reused_calculators"] == ["bsa_mosteller"]
    assert data["cards"]["bsa_mosteller"]["engine_output"]["outcome"] == "ANSWERED"
    assert data["cards"]["bmi"]["engine_output"]["provenance"]["model_id"] == "test-4b"


def test_pr58_fix2_mcp_mode_a_run_bundle_rejects_unknown_keys() -> None:
    srv = create_mcp_server(McpServerConfig())

    async def _run_async() -> None:
        async with Client(srv) as client:
            res = await client.call_tool(
                "run_bundle",
                {
                    "patient_note": "RR 24 breaths/min, SBP 90 mmHg.",
                    "calculator_ids": ["qsofa"],
                    "extracted_parameters_by_calculator": {"qSOFA": {}},
                },
            )
            assert res.is_error
            assert "Unknown calculator keys" in res.content[0].text

    asyncio.run(_run_async())


def test_pr58_fix3_tabular_cyrillic_birth_weight_filtered() -> None:
    note = (
        "Параметр | Значение | Ед.\n"
        "Вес | 72 | кг\n"
        "Масса при рождении | 3.2 | кг\n"
        "Рост | 175 | см\n"
    )
    out = _run(
        "bmi",
        note,
        {
            "weight": _nm(72.0, "кг", "Вес | 72 | кг"),
            "height": _nm(175.0, "см", "Рост | 175 | см"),
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.multi_value_conflicts == []


# ---------------------------------------------------------------------------
# 2. SharedEntityCache (full-hit Q2 contract + strict anti-tests)
# ---------------------------------------------------------------------------


def test_shared_entity_cache_stream_and_mcp_full_hit_parity() -> None:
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
    adapter_calls = 0

    @contextmanager
    def _live_factory(_req: Any, _ep: str, _model: str) -> Iterator[ModelAdapter]:
        nonlocal adapter_calls
        adapter_calls += 1
        yield ReplayAdapter(responses=[json.dumps(cg_payload)])

    app = create_app(adapter_factory=_live_factory)
    with TestClient(app) as client:
        resp = client.post(
            "/api/live/bundle/stream",
            json={
                "patient_note": note,
                "calculator_ids": ["cockcroft_gault_crcl", "ckd_epi_2021_cr"],
                "model_id": "pr59-unit",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

    # Strictly 1 LLM adapter invocation across 2 calculators; ckd_epi_2021_cr reused cache!
    assert adapter_calls == 1
    card_events = [d for ev, d in events if ev == "card_completed"]
    by_calc = {c["calculator_id"]: c for c in card_events}
    assert by_calc["cockcroft_gault_crcl"]["cache_reused"] is False
    assert by_calc["ckd_epi_2021_cr"]["cache_reused"] is True
    assert by_calc["ckd_epi_2021_cr"]["detail"]["cache_reused"] is True
    ckd_out = EngineOutput.model_validate(by_calc["ckd_epi_2021_cr"]["detail"]["output"])
    standalone_ckd = ParacelsusEngine(
        adapter=ReplayAdapter(
            responses=[
                json.dumps(
                    {
                        "parameters": {
                            "age": _nm(60.0, "years", "60yo"),
                            "sex": _cr("Male", "male"),
                            "creatinine": _nm(1.2, "mg/dL", "creatinine 1.2 mg/dL"),
                        }
                    }
                )
            ]
        ),
        model_id=ckd_out.provenance.model_id,
        max_repair_turns=0,
    ).run_case(
        case_id=ckd_out.case_id,
        calculator_id="ckd_epi_2021_cr",
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )
    assert ckd_out.outcome == "ANSWERED"
    assert ckd_out.calculated_answer == standalone_ckd.calculated_answer
    assert ckd_out.answer_bounds == standalone_ckd.answer_bounds
    assert ckd_out.clinical_flags == standalone_ckd.clinical_flags
    assert (
        ckd_out.turns[-1].guard_result.normalized_params
        == standalone_ckd.turns[-1].guard_result.normalized_params
    )
    assert (
        ckd_out.turns[-1].guard_result.verified_spans
        == standalone_ckd.turns[-1].guard_result.verified_spans
    )
    assert len(ckd_out.verdict_sha256()) == 64
    assert len(ckd_out.turns[-1].guard_result.verified_spans) == 3


def test_shared_entity_cache_q2_anti_tests_optional_confounded_and_conflicts() -> None:
    # 1. apri MUST NOT fast-path after fib_4 because apri has optional ast_uln!
    note_fib = "50yo male. AST 70 U/L, ALT 40 U/L, platelets 140 10^9/L, AST ULN 35 U/L."
    fib_out = _run(
        "fib_4",
        note_fib,
        {
            "age": _nm(50.0, "years", "50yo"),
            "ast": _nm(70.0, "U/L", "AST 70 U/L"),
            "alt": _nm(40.0, "U/L", "ALT 40 U/L"),
            "platelets": _nm(140.0, "10^9/L", "platelets 140 10^9/L"),
        },
    )
    cache = SharedEntityCache()
    cache.record_from_output(fib_out)
    assert cache.get("ast") is not None and cache.get("platelets") is not None
    assert cache.can_satisfy_full_hit(get_calculator_spec("apri")) is False

    # Verify via stream that apri actually calls LLM and picks up AST ULN 35 U/L (APRI = 1.4286)
    apri_payload = {
        "parameters": {
            "ast": _nm(70.0, "U/L", "AST 70 U/L"),
            "ast_uln": _nm(35.0, "U/L", "AST ULN 35 U/L"),
            "platelets": _nm(140.0, "10^9/L", "platelets 140 10^9/L"),
        }
    }
    fib_payload = {
        "parameters": {
            "age": _nm(50.0, "years", "50yo"),
            "ast": _nm(70.0, "U/L", "AST 70 U/L"),
            "alt": _nm(40.0, "U/L", "ALT 40 U/L"),
            "platelets": _nm(140.0, "10^9/L", "platelets 140 10^9/L"),
        }
    }
    stream_calls = 0

    @contextmanager
    def _fib_apri_factory(req: Any, _ep: str, _m: str) -> Iterator[ModelAdapter]:
        nonlocal stream_calls
        stream_calls += 1
        p = fib_payload if req.calculator_id == "fib_4" else apri_payload
        yield ReplayAdapter(responses=[json.dumps(p)])

    with TestClient(create_app(adapter_factory=_fib_apri_factory)) as client:
        resp = client.post(
            "/api/live/bundle/stream",
            json={"patient_note": note_fib, "calculator_ids": ["fib_4", "apri"]},
        )
        evs = _parse_sse(resp.text)
    assert stream_calls == 2
    apri_card = [d for ev, d in evs if ev == "card_completed" and d["calculator_id"] == "apri"][0]
    assert apri_card["cache_reused"] is False
    assert float(apri_card["detail"]["calculated_answer"]) == pytest.approx(1.4286, abs=1e-2)

    # 2. Other optional/boolean calculators MUST NEVER fast-path
    for forbidden_slug in ("a_a_gradient", "anc", "meld_3_0", "sirs", "heart_score"):
        assert cache.can_satisfy_full_hit(get_calculator_spec(forbidden_slug)) is False

    # 3. Confounded BMI (pregnancy) MUST NOT populate cache
    preg_bmi = _run(
        "bmi",
        "30yo female admitted at 38 weeks gestation, weight 68 kg, height 160 cm.",
        {"weight": _nm(68.0, "kg", "weight 68 kg"), "height": _nm(160.0, "cm", "height 160 cm")},
    )
    assert any(fl.flag_code == "confounded_by" for fl in preg_bmi.clinical_flags)
    preg_cache = SharedEntityCache()
    assert preg_cache.record_from_output(preg_bmi) == []
    assert preg_cache.get("actual_weight") is None

    # 4. Conflicting value across cards invalidates cached concept
    c_disagree = SharedEntityCache()
    bmi_1 = _run(
        "bmi",
        "Weight 70 kg, height 170 cm.",
        {"weight": _nm(70.0, "kg", "Weight 70 kg"), "height": _nm(170.0, "cm", "height 170 cm")},
    )
    bmi_2 = _run(
        "bmi",
        "Weight 95 kg, height 170 cm.",
        {"weight": _nm(95.0, "kg", "Weight 95 kg"), "height": _nm(170.0, "cm", "height 170 cm")},
    )
    c_disagree.record_from_output(bmi_1)
    assert c_disagree.get("actual_weight") is not None
    c_disagree.record_from_output(bmi_2)
    assert c_disagree.get("actual_weight") is None
    assert "actual_weight" in c_disagree.conflicted_concepts


# ---------------------------------------------------------------------------
# 3. UI decision_sensitive_fields & answer_bounds backend contract
# ---------------------------------------------------------------------------


def test_follow_up_and_stream_expose_and_sort_decision_sensitive_fields() -> None:
    # qSOFA with RR 24 (+1), SBP 120 (0), altered_mentation unmentioned -> PARTIAL [1, 2]
    # Threshold >= 2 is crossed by altered_mentation ->
    # decision_sensitive_fields == ['altered_mentation']
    # CHA2DS2-VASc: 76yo (+2) female (+1) -> already >= 3 (threshold crossed regardless of missing!)
    note = "76yo female. RR 24 breaths/min, SBP 120 mmHg."
    qsofa_out = _run(
        "qsofa",
        note,
        {
            "respiratory_rate": _nm(24.0, "breaths/min", "RR 24 breaths/min"),
            "sbp": _nm(120.0, "mmHg", "SBP 120 mmHg"),
            "altered_mentation": _unm("crit"),
        },
    )
    cha_out = _run(
        "cha2ds2_vasc",
        note,
        {
            "age": _nm(76.0, "years", "76yo"),
            "sex": _cr("Female", "female"),
            "chf": _unm("crit"),
            "hypertension": _unm("crit"),
            "stroke_tia_te": _unm("crit"),
            "vascular_disease": _unm("crit"),
            "diabetes": _unm("crit"),
        },
    )
    assert qsofa_out.decision_sensitive_fields == ["altered_mentation"]
    assert cha_out.decision_sensitive_fields == []

    _shared, checklist = build_bundle_follow_up({"cha2ds2_vasc": cha_out, "qsofa": qsofa_out})
    assert checklist[0].field_name == "altered_mentation"
    assert checklist[0].is_decision_sensitive is True
    assert checklist[0].threshold_crossing_calculators == ["qsofa"]
    assert all(not it.is_decision_sensitive for it in checklist[1:])

    # Verify via /api/live/bundle/stream SSE payload
    q_payload = {
        "parameters": {
            "respiratory_rate": _nm(24.0, "breaths/min", "RR 24 breaths/min"),
            "sbp": _nm(120.0, "mmHg", "SBP 120 mmHg"),
            "altered_mentation": _unm("crit"),
        }
    }
    c_payload = {
        "parameters": {
            "age": _nm(76.0, "years", "76yo"),
            "sex": _cr("Female", "female"),
            "chf": _unm("crit"),
            "hypertension": _unm("crit"),
            "stroke_tia_te": _unm("crit"),
            "vascular_disease": _unm("crit"),
            "diabetes": _unm("crit"),
        }
    }

    @contextmanager
    def _sens_factory(req: Any, _ep: str, _m: str) -> Iterator[ModelAdapter]:
        yield ReplayAdapter(
            responses=[json.dumps(q_payload if req.calculator_id == "qsofa" else c_payload)]
        )

    with TestClient(create_app(adapter_factory=_sens_factory)) as client:
        resp = client.post(
            "/api/live/bundle/stream",
            json={"patient_note": note, "calculator_ids": ["cha2ds2_vasc", "qsofa"]},
        )
        evs = _parse_sse(resp.text)

    q_card = [d for ev, d in evs if ev == "card_completed" and d["calculator_id"] == "qsofa"][0]
    assert q_card["detail"]["decision_sensitive_fields"] == ["altered_mentation"]
    assert q_card["detail"]["answer_bounds"] == {"min": 1.0, "max": 2.0}
    completed = [d for ev, d in evs if ev == "bundle_completed"][0]
    fu = completed["follow_up_checklist"]
    assert fu[0]["field_name"] == "altered_mentation"
    assert fu[0]["is_decision_sensitive"] is True
    assert fu[0]["threshold_crossing_calculators"] == ["qsofa"]
