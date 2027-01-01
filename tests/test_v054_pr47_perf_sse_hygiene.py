"""Tests for PR #47: B1 LiteRT cold-start SHA-256, B2 SSE progress, PR #46 guard tail."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.adapters.litert_lm import LiteRTAdapter
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.export import render_clinical_summary
from paracelsus_harness.guards.pipeline import run_all_guards
from paracelsus_harness.models import TurnMetrics


class _SequencedAdapter:
    """Minimal ModelAdapter returning pre-canned JSON turns."""

    def __init__(self, responses: list[str], *, model_sha256: str | None = None) -> None:
        self._responses = list(responses)
        self._idx = 0
        self.model_sha256 = model_sha256

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any],
        schema_name: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> AdapterResponse:
        del messages, json_schema, schema_name, temperature, max_tokens
        text = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return AdapterResponse(
            raw_text=text,
            metrics=TurnMetrics(
                prompt_tokens=16,
                completion_tokens=12,
                prefill_ms=0.5,
                decode_ms=0.5,
                total_latency_ms=1.0,
                decode_tok_s=24.0,
            ),
            model_sha256=self.model_sha256,
        )


# ---------------------------------------------------------------------------
# B1: LiteRT UI cold-start compute_sha256=False & safe None export rendering
# ---------------------------------------------------------------------------


def test_b1_litert_cache_defaults_to_compute_sha256_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("fastapi")
    import paracelsus_harness.ui.server as srv

    monkeypatch.delenv("PARACELSUS_UI_COMPUTE_MODEL_SHA256", raising=False)
    fake_model = tmp_path / "demo.litertlm"
    fake_model.write_bytes(b"litert-dummy-bytes")

    captured: list[dict[str, Any]] = []

    class _DummyLiteRT:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)
            self.model_sha256 = "a" * 64 if kwargs.get("compute_sha256") else None

        def close(self) -> None:
            pass

    monkeypatch.setattr(srv, "LiteRTAdapter", _DummyLiteRT)
    cache = srv._LiteRTAdapterCache()
    with cache.acquire(str(fake_model), "cpu", max_num_tokens=4096) as adapter:
        assert getattr(adapter, "model_sha256", "MISSING") is None

    assert len(captured) == 1
    assert captured[0]["compute_sha256"] is False
    assert captured[0]["backend"] == "cpu"
    assert captured[0]["max_num_tokens"] == 4096
    cache.close_all()


@pytest.mark.parametrize("env_val", ["1", "true", "YES", "On"])
def test_b1_litert_cache_respects_env_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env_val: str
) -> None:
    pytest.importorskip("fastapi")
    import paracelsus_harness.ui.server as srv

    monkeypatch.setenv("PARACELSUS_UI_COMPUTE_MODEL_SHA256", env_val)
    fake_model = tmp_path / "demo.litertlm"
    fake_model.write_bytes(b"litert-dummy-bytes")

    captured: list[dict[str, Any]] = []

    class _DummyLiteRT:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)
            self.model_sha256 = "b" * 64 if kwargs.get("compute_sha256") else None

        def close(self) -> None:
            pass

    monkeypatch.setattr(srv, "LiteRTAdapter", _DummyLiteRT)
    cache = srv._LiteRTAdapterCache()
    with cache.acquire(str(fake_model), "cpu") as adapter:
        assert getattr(adapter, "model_sha256", None) == "b" * 64

    assert captured[0]["compute_sha256"] is True
    cache.close_all()


def test_b1_direct_litert_adapter_keeps_compute_sha256_true_by_default(tmp_path: Path) -> None:
    fake_model = tmp_path / "eval_model.litertlm"
    fake_model.write_bytes(b"cli-eval-sha256-content")
    adapter = LiteRTAdapter(fake_model, engine=object())
    assert adapter.model_sha256 is not None
    assert len(adapter.model_sha256) == 64


def test_b1_export_renders_none_gguf_sha256_safely() -> None:
    note = "Blood pressure 120/80 mmHg."
    ok_json = json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "sbp": {
                    "status": "present",
                    "raw_quote": "120/80 mmHg",
                    "value": 120.0,
                    "unit": "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "120/80 mmHg",
                    "value": 80.0,
                    "unit": "mmHg",
                },
            },
        }
    )
    engine = ParacelsusEngine(
        _SequencedAdapter([ok_json], model_sha256=None),
        model_id="medgemma-4b.litertlm",
        gguf_sha256=None,
    )
    out = engine.run_case(case_id="b1_export", calculator_id="map", patient_note=note)
    assert out.provenance.gguf_sha256 is None

    for fmt in ("markdown", "plain_text"):
        rendered = render_clinical_summary(
            [out],
            export_format=fmt,  # type: ignore[arg-type]
            language="en",
            patient_note=note,
        )
        assert "not computed" in rendered
        assert "skipped (interactive)" not in rendered
        assert "(`None`)" not in rendered
        assert "(`null`)" not in rendered
        assert "(None)" not in rendered
        assert "(null)" not in rendered


# ---------------------------------------------------------------------------
# B2: Per-turn SSE progress (engine.py callback + /api/live/bundle/stream)
# ---------------------------------------------------------------------------


def _two_turn_map_responses() -> tuple[str, list[str]]:
    note = "Blood pressure 120/80 mmHg on admission."
    turn0_bad = json.dumps(
        {
            "extraction_notes": "Turn 0 with two repairable violations",
            "parameters": {
                "sbp": {
                    "status": "present",
                    "raw_quote": "120",
                    "value": 120.0,
                    "unit": "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "80",
                    "value": 80.0,
                    "unit": "mmHg",
                },
            },
        }
    )
    turn1_ok = json.dumps(
        {
            "extraction_notes": "Turn 1 repaired",
            "parameters": {
                "sbp": {
                    "status": "present",
                    "raw_quote": "120/80 mmHg",
                    "value": 120.0,
                    "unit": "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "120/80 mmHg",
                    "value": 80.0,
                    "unit": "mmHg",
                },
            },
        }
    )
    return note, [turn0_bad, turn1_ok]


def test_b2_engine_on_turn_progress_sequence_and_invariance() -> None:
    note, responses = _two_turn_map_responses()
    events: list[dict[str, Any]] = []

    engine_with_cb = ParacelsusEngine(
        _SequencedAdapter(responses), model_id="mock-model", max_repair_turns=2
    )
    out_with_cb = engine_with_cb.run_case(
        case_id="b2_seq",
        calculator_id="map",
        patient_note=note,
        on_turn_progress=events.append,
    )

    engine_plain = ParacelsusEngine(
        _SequencedAdapter(responses), model_id="mock-model", max_repair_turns=2
    )
    out_plain = engine_plain.run_case(
        case_id="b2_seq",
        calculator_id="map",
        patient_note=note,
    )

    assert out_with_cb.outcome == "ANSWERED"
    assert out_with_cb.calculated_answer == out_plain.calculated_answer
    assert (
        out_with_cb.turns[-1].guard_result.normalized_params
        == out_plain.turns[-1].guard_result.normalized_params
    )
    assert out_with_cb.model_dump() == out_plain.model_dump()
    assert len(out_with_cb.turns) == len(out_plain.turns) == 2

    expected_keys = {"calculator_id", "turn_index", "max_turns", "phase", "violations_count"}
    assert len(events) == 3
    for ev in events:
        assert set(ev.keys()) == expected_keys
        serialized = json.dumps(ev)
        assert "120/80" not in serialized
        assert "admission" not in serialized

    assert events[0] == {
        "calculator_id": "map",
        "turn_index": 0,
        "max_turns": 3,
        "phase": "extracting",
        "violations_count": 0,
    }
    assert events[1] == {
        "calculator_id": "map",
        "turn_index": 0,
        "max_turns": 3,
        "phase": "repair_queued",
        "violations_count": 2,
    }
    assert events[2] == {
        "calculator_id": "map",
        "turn_index": 1,
        "max_turns": 3,
        "phase": "repairing",
        "violations_count": 2,
    }


def test_b2_engine_on_turn_progress_exception_is_swallowed() -> None:
    note, responses = _two_turn_map_responses()

    def _boom(_payload: dict[str, Any]) -> None:
        raise RuntimeError("observer exploded")

    engine = ParacelsusEngine(
        _SequencedAdapter(responses), model_id="mock-model", max_repair_turns=2
    )
    out = engine.run_case(
        case_id="b2_boom",
        calculator_id="map",
        patient_note=note,
        on_turn_progress=_boom,
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == pytest.approx(93.333333, rel=1e-4)


def test_b2_sse_bundle_stream_emits_turn_progress_without_raw_text_leak(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from paracelsus_harness.ui.server import create_app

    note, responses = _two_turn_map_responses()

    def _factory(_req: Any, _ep: str, _model: str) -> Any:
        @contextmanager
        def _cm() -> Any:
            yield _SequencedAdapter(responses)

        return _cm()

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        adapter_factory=_factory,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/live/bundle/stream",
            json={
                "patient_note": note,
                "calculator_ids": ["map"],
                "backend": "openai_compat",
                "preset": "coverage",
            },
        )
        assert resp.status_code == 200, resp.text
        parsed_events: list[tuple[str, dict[str, Any]]] = []
        for block in resp.text.split("\n\n"):
            ev_name = ""
            data_lines: list[str] = []
            for line in block.splitlines():
                if line.startswith("event:"):
                    ev_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_lines.append(line.split(":", 1)[1].strip())
            if ev_name and data_lines:
                parsed_events.append((ev_name, json.loads("\n".join(data_lines))))

    names = [e[0] for e in parsed_events]
    assert "card_started" in names
    assert "card_completed" in names
    tp_events = [e[1] for e in parsed_events if e[0] == "turn_progress"]
    assert [e["phase"] for e in tp_events] == ["extracting", "repair_queued", "repairing"]
    assert tp_events[1]["violations_count"] == 2
    # Must arrive strictly between card_started and card_completed
    idx_start = names.index("card_started")
    idx_end = names.index("card_completed")
    tp_indices = [i for i, n in enumerate(names) if n == "turn_progress"]
    assert all(idx_start < i < idx_end for i in tp_indices)
    # Zero raw text / PHI leak in turn_progress
    for ev in tp_events:
        assert set(ev.keys()) == {
            "calculator_id",
            "turn_index",
            "max_turns",
            "phase",
            "violations_count",
        }
        raw_dump = json.dumps(ev)
        assert "120/80" not in raw_dump
        assert "Turn 0 with two" not in raw_dump


# ---------------------------------------------------------------------------
# PR #46 Guard Tail: P1-10 right-context hardening, "per minute", ci- anti-FP, en-dash
# ---------------------------------------------------------------------------


def _guard_codes(calc_id: str, note: str, overrides: dict[str, Any], field: str) -> list[str]:
    spec = get_calculator_spec(calc_id)
    raw: dict[str, Any] = {f.name: {"status": "not_mentioned"} for f in spec.fields}
    raw.update(overrides)
    res = run_all_guards(spec, note, raw)
    return [v.code for v in res.violations if v.field_name == field]


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote", "val", "unit"),
    [
        (
            "qsofa",
            "respiratory_rate",
            "O2 flow RR 24 L/min via mask.",
            "RR 24 L/min",
            24.0,
            "breaths/min",
        ),
        (
            "qsofa",
            "respiratory_rate",
            "Подача O2 RR 24 л/хв.",
            "RR 24 л/хв",
            24.0,
            "breaths/min",
        ),
        ("sirs", "heart_rate", "Vitals: HR 80 mmHg recorded.", "HR 80 mmHg", 80.0, "bpm"),
        ("map", "sbp", "Vitals: BP 120/80 bpm on monitor.", "BP 120/80 bpm", 120.0, "mmHg"),
        ("map", "dbp", "Vitals: BP 120/80 bpm on monitor.", "BP 120/80 bpm", 80.0, "mmHg"),
        ("map", "sbp", "Vitals: BP 120/80 bpm on monitor.", "BP 120/80", 120.0, "mmHg"),
        ("map", "dbp", "Vitals: BP 120/80 bpm on monitor.", "BP 120/80", 80.0, "mmHg"),
        ("qsofa", "respiratory_rate", "Bolus RR 20 mL/kg IV.", "RR 20 mL/kg", 20.0, "breaths/min"),
        ("sirs", "heart_rate", "Pressure HR 90 kPa.", "HR 90 kPa", 90.0, "bpm"),
        ("sirs", "heart_rate", "Symptom onset 72 hr ago, HR 72 hr.", "HR 72 hr", 72.0, "bpm"),
        ("qsofa", "respiratory_rate", "ECG interval RR 800 ms.", "RR 800 ms", 800.0, "breaths/min"),
        ("qsofa", "respiratory_rate", "Наблюдение ЧД 24 ч.", "ЧД 24 ч", 24.0, "breaths/min"),
    ],
)
def test_p1_10_tail_rejects_slash_and_cross_analyte_units(
    calc_id: str, field: str, note: str, quote: str, val: float, unit: str
) -> None:
    codes = _guard_codes(
        calc_id,
        note,
        {field: {"status": "present", "raw_quote": quote, "value": val, "unit": unit}},
        field,
    )
    assert "unit_not_in_quote" in codes, f"Expected unit_not_in_quote for {note!r}, got {codes}"


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote", "val", "unit"),
    [
        (
            "sirs",
            "heart_rate",
            "Vitals: pulse rate 96 per minute.",
            "pulse rate 96 per minute",
            96.0,
            "bpm",
        ),
        (
            "qsofa",
            "respiratory_rate",
            "Vitals: respiratory rate 22 per minute.",
            "respiratory rate 22 per minute",
            22.0,
            "breaths/min",
        ),
        ("sirs", "heart_rate", "Vitals: pulse of 60.", "pulse of 60", 60.0, "bpm"),
        ("sirs", "heart_rate", "Vitals: heart rate 75.", "heart rate 75", 75.0, "bpm"),
        ("map", "sbp", "Об'єктивно: АТ 140/85.", "АТ 140/85", 140.0, "mmHg"),
        ("map", "dbp", "Об'єктивно: АТ 140/85.", "АТ 140/85", 85.0, "mmHg"),
        ("sirs", "heart_rate", "Осмотр: ЧСС 105.", "ЧСС 105", 105.0, "bpm"),
        ("qsofa", "respiratory_rate", "Осмотр: ЧДД 24.", "ЧДД 24", 24.0, "breaths/min"),
        ("map", "sbp", "Vitals: BP 120/80 torr.", "BP 120/80 torr", 120.0, "mmHg"),
    ],
)
def test_p1_10_tail_passes_legitimate_vitals_and_per_minute(
    calc_id: str, field: str, note: str, quote: str, val: float, unit: str
) -> None:
    codes = _guard_codes(
        calc_id,
        note,
        {field: {"status": "present", "raw_quote": quote, "value": val, "unit": unit}},
        field,
    )
    assert "unit_not_in_quote" not in codes, f"Unexpected unit_not_in_quote for {note!r}: {codes}"


def test_chloride_ci_ocr_anchor_and_cardiac_index_anti_fp() -> None:
    from paracelsus_harness.guards.anchors import (
        ANALYTE_ANCHOR_PATTERNS,
        has_analyte_numeric_mention,
    )

    cl_patterns = ANALYTE_ANCHOR_PATTERNS["chloride"]
    assert any(p.search("ci- 101 meq/l") for p in cl_patterns)
    assert has_analyte_numeric_mention("labs: ci- 101 meq/l", "chloride") is True

    # Anti-FP: Cardiac Index ("CI 2.5 L/min/m2") and "CI-AKI" must NEVER match chloride anchor.
    assert not any(p.search("ci 2.5 l/min/m2") for p in cl_patterns)
    assert has_analyte_numeric_mention("hemodynamics: ci 2.5 l/min/m2", "chloride") is False
    assert not any(p.search("ci-aki stage 1 (98 meq/l)") for p in cl_patterns)
    assert has_analyte_numeric_mention("assessment: ci-aki stage 1 (98 meq/l)", "chloride") is False

    ok_codes = _guard_codes(
        "anion_gap",
        "Labs: Na 140 mEq/L, CI- 101 mEq/L, HCO3 24 mEq/L.",
        {
            "chloride": {
                "status": "present",
                "raw_quote": "CI- 101 mEq/L",
                "value": 101.0,
                "unit": "mEq/L",
            }
        },
        "chloride",
    )
    assert ok_codes == []

    ci_cardiac_codes = _guard_codes(
        "anion_gap",
        "Labs: Na 140 mEq/L; CI 2.5 L/min/m2.",
        {
            "chloride": {
                "status": "present",
                "raw_quote": "CI 2.5 L/min/m2",
                "value": 2.5,
                "unit": "mEq/L",
            }
        },
        "chloride",
    )
    assert "unit_not_in_quote" in ci_cardiac_codes

    ci_aki_codes = _guard_codes(
        "anion_gap",
        "Labs: Na 140 mEq/L, CI-AKI stage 1 (98 mEq/L).",
        {
            "chloride": {
                "status": "present",
                "raw_quote": "CI-AKI stage 1 (98 mEq/L)",
                "value": 98.0,
                "unit": "mEq/L",
            }
        },
        "chloride",
    )
    assert "analyte_anchor_mismatch" in ci_aki_codes


def test_en_dash_normalization_passes_grounding() -> None:
    note = "Біохімія: Na \u2013 132 ммоль/л, K \u2013 4.2 ммоль/л."
    codes = _guard_codes(
        "anion_gap",
        note,
        {
            "sodium": {
                "status": "present",
                "raw_quote": "Na - 132 ммоль/л",
                "value": 132.0,
                "unit": "mmol/L",
            }
        },
        "sodium",
    )
    assert codes == []
