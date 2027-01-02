"""PR #58 (v0.6.1 Stage 2): paracelsus-mcp (mcp>=2.0,<3.0, 7 tools) & 3 PR #57 tabular fixes."""

from __future__ import annotations

import asyncio
import builtins
import json
import re
import time
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from typer.testing import CliRunner

from paracelsus_harness import GUARD_VERSION, REGULATORY_DISCLAIMER
from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.cli import app as cli_app
from paracelsus_harness.derivation import DERIVATION_RULES_SHA256
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.guards.tabular import parse_tabular_lab_sheet
from paracelsus_harness.mcp.server import McpServerConfig, create_mcp_server
from paracelsus_harness.models import EngineOutput

_EXPECTED_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "verify_extraction",
        "verify_and_calculate",
        "run_bundle",
        "suggest_calculators",
        "list_calculators",
        "get_calculator_spec",
        "explain_result",
    }
)
_FORBIDDEN_TOOL_ARGS: frozenset[str] = frozenset(
    {
        "operator_inputs",
        "conflict_resolutions",
        "previous_verified_fields",
        "endpoint_url",
        "litert_model_path",
        "litert_device",
        "allow_remote",
        "api_key",
    }
)


def _nm(val: float, unit: str | None, quote: str | None) -> dict[str, Any]:
    return {"status": "present", "value": val, "unit": unit, "raw_quote": quote}


def _cr(val: bool | str, quote: str, status: str = "present") -> dict[str, Any]:
    return {"status": status, "value": val, "raw_quote": quote}


def _unm(kind: str = "crit") -> dict[str, Any]:
    if kind == "num":
        return {"status": "not_mentioned", "value": None, "unit": None, "raw_quote": None}
    return {"status": "not_mentioned", "value": None, "raw_quote": None}


def _run_engine(calc_id: str, note: str, params: dict[str, Any]) -> EngineOutput:
    eng = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[json.dumps({"parameters": params}, ensure_ascii=False)]),
        model_id="pr58-unit",
        max_repair_turns=0,
    )
    return eng.run_case(
        case_id=f"pr58_{calc_id}",
        calculator_id=calc_id,
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )


# ---------------------------------------------------------------------------
# 1. Three PR #57 review micro-fixes (tabular compartment, col_index, col 0)
# ---------------------------------------------------------------------------


def test_pr57_fix1_tabular_compartment_and_blood_gas_filters() -> None:
    na_table = (
        "Мужчина 60 лет, вес 70 кг.\n"
        "Параметр | Значение | Ед. | Референс\n"
        "Na сыворотки | 150 | ммоль/л | 136-145\n"
        "Na мочи | 15 | ммоль/л | 20-110\n"
    )
    out_na = _run_engine(
        "free_water_deficit",
        na_table,
        {
            "age": _nm(60.0, "лет", "60 лет"),
            "sex": _cr("Male", "Мужчина"),
            "weight": _nm(70.0, "кг", "вес 70 кг"),
            "sodium": _nm(150.0, "ммоль/л", "Na сыворотки | 150 | ммоль/л"),
        },
    )
    assert out_na.outcome == "ANSWERED"
    assert out_na.multi_value_conflicts == []

    hco3_table = (
        "Мужчина 55 лет.\n"
        "Параметр | Значение | Ед. | Референс\n"
        "Na сыворотки | 140 | ммоль/л | 136-145\n"
        "Хлор | 102 | ммоль/л | 98-107\n"
        "HCO3 сыворотки | 18 | ммоль/л | 22-26\n"
        "ABG HCO3 | 13.5 | ммоль/л | 22-26\n"
    )
    out_ag = _run_engine(
        "anion_gap",
        hco3_table,
        {
            "sodium": _nm(140.0, "ммоль/л", "Na сыворотки | 140 | ммоль/л"),
            "chloride": _nm(102.0, "ммоль/л", "Хлор | 102 | ммоль/л"),
            "bicarbonate": _nm(18.0, "ммоль/л", "HCO3 сыворотки | 18 | ммоль/л"),
        },
    )
    assert out_ag.outcome == "ANSWERED"
    assert out_ag.multi_value_conflicts == []


def test_pr57_fix2_empty_column_preserves_col_index_and_col0_never_masked() -> None:
    for ref_hdr, ref_val in (("Референс", "62–106"), ("Норма", "115")):
        note = (
            "Мужчина 55 лет.\n"
            f"Параметр | Значение | Флаг | {ref_hdr}\n"
            f"Креатинин | 142 мкмоль/л | | {ref_val}\n"
        )
        info = parse_tabular_lab_sheet(note)
        data_row = [r for r in info.rows if not r.is_header][0]
        ref_cells = [c for c in data_row.cells if c.is_reference]
        assert len(ref_cells) == 1
        assert ref_cells[0].col_index == 3
        assert ref_cells[0].text == ref_val

        out = _run_engine(
            "ckd_epi_2021_cr",
            note,
            {
                "age": _nm(55.0, "лет", "55 лет"),
                "sex": _cr("Male", "Мужчина"),
                "creatinine": _nm(142.0, "мкмоль/л", "Креатинин | 142 мкмоль/л"),
            },
        )
        assert out.outcome == "ANSWERED"
        assert out.multi_value_conflicts == []

    # Column 0 header matching "Интервал" MUST NOT mark column 0 as reference
    qt_note = "Интервал QT | Значение | Ед.\nQT | 420 | мс\n"
    qt_info = parse_tabular_lab_sheet(qt_note)
    assert qt_info.reference_spans == ()
    qt_data_row = [r for r in qt_info.rows if not r.is_header][0]
    assert qt_data_row.cells[0].col_index == 0
    assert not qt_data_row.cells[0].is_reference


# ---------------------------------------------------------------------------
# 2. Official MCP SDK v2 in-process Client E2E & security contract tests
# ---------------------------------------------------------------------------


def _call_json(res: Any) -> dict[str, Any]:
    assert not res.is_error, f"Unexpected MCP tool error: {res.content}"
    if isinstance(res.structured_content, dict):
        return res.structured_content
    return json.loads(res.content[0].text)


def test_mcp_tools_list_and_schema_security_invariants() -> None:
    server = create_mcp_server(McpServerConfig())

    async def _run() -> None:
        async with Client(server) as client:
            listed = await client.list_tools()
            names = {t.name for t in listed.tools}
            assert names == _EXPECTED_MCP_TOOLS
            for tool in listed.tools:
                assert not tool.name.startswith(("resume", "simulate"))
                props = set((tool.input_schema or {}).get("properties", {}).keys())
                leaked = props & _FORBIDDEN_TOOL_ARGS
                assert not leaked, f"Forbidden args on {tool.name}: {leaked}"

    asyncio.run(_run())


def test_mcp_mode_a_verify_extraction_latency_bare_number_and_redact_log(
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = create_mcp_server(McpServerConfig(redact_log=True))
    secret_note = "Patient Ivan Petrenko (DOB 1970-01-01): Weight 80 kg, height 180 cm."

    async def _run() -> None:
        async with Client(server) as client:
            # (a) Valid grounded extraction -> ANSWERED + exact verdict_sha256 + < 50 ms
            t0 = time.perf_counter()
            res_ok = await client.call_tool(
                "verify_extraction",
                {
                    "calculator_id": "bmi",
                    "patient_note": secret_note,
                    "extracted_parameters": {
                        "weight": _nm(80.0, "kg", "Weight 80 kg"),
                        "height": _nm(180.0, "cm", "height 180 cm"),
                    },
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            data_ok = _call_json(res_ok)
            assert data_ok["outcome"] == "ANSWERED"
            assert float(data_ok["calculated_answer"]) == pytest.approx(24.6914, abs=1e-2)
            parsed = EngineOutput.model_validate(data_ok["engine_output"])
            assert data_ok["verdict_sha256"] == parsed.verdict_sha256()
            assert data_ok["repair_feedback"] is None
            assert elapsed_ms < 250.0  # generous CI ceiling; < 6 ms in core engine

            # (b) Bare number without raw_quote -> fail-closed ABSTAIN + repair_feedback
            res_bare = await client.call_tool(
                "verify_extraction",
                {
                    "calculator_id": "bmi",
                    "patient_note": secret_note,
                    "extracted_parameters": {
                        "weight": _nm(80.0, "kg", None),
                        "height": _nm(180.0, "cm", "height 180 cm"),
                    },
                },
            )
            data_bare = _call_json(res_bare)
            assert data_bare["outcome"] == "ABSTAIN"
            assert data_bare["calculated_answer"] is None
            assert data_bare["repair_feedback"]

    asyncio.run(_run())
    captured = capsys.readouterr()
    assert "Ivan Petrenko" not in captured.err
    assert "Weight 80 kg" not in captured.err
    assert "verify_extraction" in captured.err


def test_mcp_run_bundle_mode_a_executes_derivation_dag() -> None:
    server = create_mcp_server(McpServerConfig())
    note = (
        "No sedation. Eyes open to verbal (3), confused speech (4), localizes pain (5). "
        "RR 24 breaths/min, SBP 90 mmHg."
    )

    async def _run() -> None:
        async with Client(server) as client:
            res = await client.call_tool(
                "run_bundle",
                {
                    "patient_note": note,
                    "calculator_ids": ["gcs", "qsofa"],
                    "extracted_parameters_by_calculator": {
                        "gcs": {
                            "eye_opening": _cr("3", "Eyes open to verbal (3)"),
                            "verbal_response": _cr("4", "confused speech (4)"),
                            "motor_response": _cr("5", "localizes pain (5)"),
                        },
                        "qsofa": {
                            "respiratory_rate": _nm(24.0, "breaths/min", "RR 24 breaths/min"),
                            "sbp": _nm(90.0, "mmHg", "SBP 90 mmHg"),
                            "altered_mentation": _unm("crit"),
                        },
                    },
                },
            )
            data = _call_json(res)
            assert data["calculator_ids"] == ["gcs", "qsofa"]
            assert data["derivation_rules_sha256"] == DERIVATION_RULES_SHA256
            qsofa_out = EngineOutput.model_validate(data["cards"]["qsofa"]["engine_output"])
            assert qsofa_out.outcome == "ANSWERED"
            assert qsofa_out.calculated_answer == 3
            assert any(dp.field_name == "altered_mentation" for dp in qsofa_out.derived_parameters)

    asyncio.run(_run())


def test_mcp_mode_b_verify_and_calculate_and_ssrf_guard() -> None:
    # (a) Unconfigured backend fails closed
    srv_none = create_mcp_server(McpServerConfig(backend="none"))

    async def _run_none() -> None:
        async with Client(srv_none) as client:
            res = await client.call_tool(
                "verify_and_calculate",
                {"calculator_id": "bmi", "patient_note": "Weight 80 kg, height 180 cm."},
            )
            assert res.is_error
            assert "Mode B" in res.content[0].text

    asyncio.run(_run_none())

    # (b) Configured test adapter_factory succeeds
    @contextmanager
    def _fake_factory(_cfg: McpServerConfig, _cid: str) -> Iterator[ModelAdapter]:
        payload = {
            "parameters": {
                "weight": _nm(80.0, "kg", "Weight 80 kg"),
                "height": _nm(180.0, "cm", "height 180 cm"),
            }
        }
        yield ReplayAdapter(responses=[json.dumps(payload)])

    srv_b = create_mcp_server(McpServerConfig(backend="none"), adapter_factory=_fake_factory)

    async def _run_b() -> None:
        async with Client(srv_b) as client:
            res = await client.call_tool(
                "verify_and_calculate",
                {"calculator_id": "bmi", "patient_note": "Weight 80 kg, height 180 cm."},
            )
            data = _call_json(res)
            assert data["outcome"] == "ANSWERED"
            assert float(data["calculated_answer"]) == pytest.approx(24.6914, abs=1e-2)

    asyncio.run(_run_b())

    # (c) SSRF protection blocks non-loopback endpoint when allow_remote=False
    with pytest.raises(ValueError, match="SSRF"):
        McpServerConfig(
            backend="openai",
            endpoint_url="https://example.com/v1",
            model="test-model",
            allow_remote=False,
        ).validate()

    # Path traversal blocked on litert_model_path
    with pytest.raises(ValueError, match="traversal"):
        McpServerConfig(
            backend="litert",
            litert_model_path="../evil.litertlm",
        ).validate()


def test_mcp_catalog_suggest_spec_and_explain_result() -> None:
    server = create_mcp_server(McpServerConfig())

    async def _run() -> None:
        async with Client(server) as client:
            # suggest_calculators
            s_res = await client.call_tool(
                "suggest_calculators",
                {"patient_note": "Кімнатне повітря, PaO2 78 мм рт. ст., PaCO2 38 мм рт. ст."},
            )
            s_data = _call_json(s_res)
            assert "a_a_gradient" in {s["calculator_id"] for s in s_data["suggestions"]}

            # list_calculators
            l_res = await client.call_tool("list_calculators", {})
            l_data = _call_json(l_res)
            assert l_data["calculators_count"] >= 42
            assert l_data["guard_version"] == GUARD_VERSION
            assert l_data["derivation_rules_sha256"] == DERIVATION_RULES_SHA256

            # get_calculator_spec (including extraction_json_schema + a_a_gradient sea-level note)
            sp_res = await client.call_tool(
                "get_calculator_spec", {"calculator_id": "a_a_gradient"}
            )
            sp_data = _call_json(sp_res)
            assert sp_data["slug"] == "a_a_gradient"
            assert "760.0 mmHg" in sp_data["documented_assumptions"]["atmospheric_pressure"]
            assert "parameters" in sp_data["extraction_json_schema"]["properties"]

            # Verify a PARTIAL qsofa -> explain_result with matching & mismatched sha256
            v_res = await client.call_tool(
                "verify_extraction",
                {
                    "calculator_id": "qsofa",
                    "patient_note": "RR 24 breaths/min, SBP 90 mmHg.",
                    "extracted_parameters": {
                        "respiratory_rate": _nm(24.0, "breaths/min", "RR 24 breaths/min"),
                        "sbp": _nm(90.0, "mmHg", "SBP 90 mmHg"),
                        "altered_mentation": _unm("crit"),
                    },
                },
            )
            v_data = _call_json(v_res)
            assert v_data["outcome"] == "PARTIAL"
            assert v_data["answer_bounds"] is not None

            ex_ok = await client.call_tool(
                "explain_result",
                {
                    "engine_output": v_data["engine_output"],
                    "expected_verdict_sha256": v_data["verdict_sha256"],
                    "language": "en",
                },
            )
            ex_data = _call_json(ex_ok)
            assert ex_data["verdict_sha256"] == v_data["verdict_sha256"]
            assert ex_data["answer_bounds"] == v_data["answer_bounds"]
            assert REGULATORY_DISCLAIMER in ex_data["markdown"]

            ex_bad = await client.call_tool(
                "explain_result",
                {
                    "engine_output": v_data["engine_output"],
                    "expected_verdict_sha256": "0" * 64,
                },
            )
            assert ex_bad.is_error
            assert "verdict_sha256 mismatch" in ex_bad.content[0].text

    asyncio.run(_run())


def test_mcp_cli_help_missing_dep_and_pyproject_core_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["mcp", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert help_res.exit_code == 0
    clean_help = re.sub(r"\x1b\[[0-9;]*m", "", help_res.stdout)
    assert "--backend" in clean_help

    # Simulate missing optional [mcp] dependency via monkeypatched __import__
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "paracelsus_harness.mcp.server" or name.startswith("mcp"):
            raise ImportError("No module named 'mcp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    miss_res = runner.invoke(cli_app, ["mcp"])
    assert miss_res.exit_code == 1
    assert "paracelsus-harness[mcp]" in (miss_res.stderr or miss_res.output)
    monkeypatch.undo()

    # Core dependencies in pyproject.toml MUST NOT contain mcp; optional-dependencies.mcp MUST
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    )
    core_deps = [d.lower() for d in pyproject["project"]["dependencies"]]
    assert not any(d.startswith("mcp") for d in core_deps)
    mcp_extra = pyproject["project"]["optional-dependencies"]["mcp"]
    assert any("mcp>=2.0,<3.0" in d for d in mcp_extra)
