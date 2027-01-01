"""PR #51 tests: GUARD_VERSION 0.3.9, 10^n/ alias guard, doctor & export tails."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from typer.testing import CliRunner

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.adapters.litert_lm import (
    DEFAULT_LITERT_MAX_NUM_TOKENS,
    resolve_litert_max_num_tokens,
)
from paracelsus_harness.calculators.registry import get_calculator_spec, list_calculator_slugs
from paracelsus_harness.cli import app
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.export import render_clinical_summary
from paracelsus_harness.guards.grounding import _alias_in_quote, normalize_for_grounding
from paracelsus_harness.guards.pipeline import run_all_guards
from paracelsus_harness.models import TurnMetrics

runner = CliRunner()


class _StaticAdapter:
    def __init__(self, payload: str, *, model_sha256: str | None = None) -> None:
        self._payload = payload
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
        return AdapterResponse(
            raw_text=self._payload,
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


def _blank_payload(calc_id: str) -> dict[str, Any]:
    spec = get_calculator_spec(calc_id)
    return {
        f.name: {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None}
        for f in spec.fields
    }


def test_pr51_version_contract() -> None:
    semver_re = re.compile(r"^\d+\.\d+\.\d+$")
    assert semver_re.fullmatch(GUARD_VERSION) is not None
    assert tuple(int(p) for p in GUARD_VERSION.split(".")) >= (0, 3, 9)
    assert semver_re.fullmatch(__version__) is not None
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 5, 4)


# ---------------------------------------------------------------------------
# Step 1: 10^n/ exponent guard in _alias_in_quote (grounding.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_quote", "alias"),
    [
        ("WBC 14.2 x 10^3/uL", "/ul"),
        ("WBC 14.2×10³/uL", "/ul"),
        ("Plt 150 x 10^3 /uL", "/ul"),
        ("WBC 14.2 x 10*3/uL", "/ul"),
        ("WBC 12.0 x 10^9/L", "/l"),
        ("RBC 4.5×10¹²/л", "/л"),
        ("Тромбоцити 150×10^9/л", "/л"),
    ],
)
def test_alias_in_quote_rejects_base10_exponent_before_slash_alias(
    raw_quote: str, alias: str
) -> None:
    norm_quote = normalize_for_grounding(raw_quote)
    assert _alias_in_quote(norm_quote, alias) is False


@pytest.mark.parametrize(
    ("raw_quote", "alias"),
    [
        ("Platelets 180,000 /uL", "/ul"),
        ("WBC 14200 /uL", "/ul"),
        ("Тромбоцити 180 000 /мкл", "/мкл"),
        ("WBC 14.2 x 10^3/uL", "10^3/ul"),
        ("WBC 12.0 x 10^9/L", "10^9/l"),
    ],
)
def test_alias_in_quote_allows_valid_non_exponent_slash_and_scaled_aliases(
    raw_quote: str, alias: str
) -> None:
    norm_quote = normalize_for_grounding(raw_quote)
    assert _alias_in_quote(norm_quote, alias) is True


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote", "value", "bad_unit"),
    [
        ("sirs", "wbc", "WBC 14.2 x 10^3/uL on admission.", "WBC 14.2 x 10^3/uL", 14.2, "/uL"),
        ("sirs", "wbc", "WBC 14.2×10³/uL on admission.", "WBC 14.2×10³/uL", 14.2, "/uL"),
        ("sirs", "wbc", "WBC 14.2 x 10*3/uL on admission.", "WBC 14.2 x 10*3/uL", 14.2, "/uL"),
        (
            "isth_dic",
            "platelets",
            "Plt 150 x 10^3 /uL today.",
            "Plt 150 x 10^3 /uL",
            150.0,
            "/uL",
        ),
    ],
)
def test_pipeline_rejects_hallucinated_bare_slash_unit_on_base10_exponent(
    calc_id: str, field: str, note: str, quote: str, value: float, bad_unit: str
) -> None:
    spec = get_calculator_spec(calc_id)
    params = _blank_payload(calc_id)
    params[field] = {"status": "present", "raw_quote": quote, "value": value, "unit": bad_unit}
    res = run_all_guards(spec, note, params)
    codes = [v.code for v in res.violations if v.field_name == field]
    assert "unit_not_in_quote" in codes


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote", "value", "unit"),
    [
        (
            "isth_dic",
            "platelets",
            "Platelets 180,000 /uL.",
            "Platelets 180,000 /uL",
            180000.0,
            "/uL",
        ),
        ("sirs", "wbc", "WBC 14200 /uL.", "WBC 14200 /uL", 14200.0, "/uL"),
        (
            "isth_dic",
            "platelets",
            "Тромбоцити 180 000 /мкл.",
            "Тромбоцити 180 000 /мкл",
            180000.0,
            "/мкл",
        ),
        ("sirs", "wbc", "WBC 14.2 x 10^3/uL.", "WBC 14.2 x 10^3/uL", 14.2, "10^3/uL"),
        ("sirs", "wbc", "WBC 14.2 x 10^3/uL.", "WBC 14.2 x 10^3/uL", 14.2, "K/uL"),
        ("sirs", "wbc", "WBC 14.2 x 10^3/uL.", "WBC 14.2 x 10^3/uL", 14.2, "10^9/L"),
    ],
)
def test_pipeline_allows_valid_bare_slash_and_scaled_cell_counts(
    calc_id: str, field: str, note: str, quote: str, value: float, unit: str
) -> None:
    spec = get_calculator_spec(calc_id)
    params = _blank_payload(calc_id)
    params[field] = {"status": "present", "raw_quote": quote, "value": value, "unit": unit}
    res = run_all_guards(spec, note, params)
    codes = [v.code for v in res.violations if v.field_name == field]
    assert codes == []


# ---------------------------------------------------------------------------
# Step 2: paracelsus doctor (5/5 specs + low-RAM GPU warning) & export.py
# ---------------------------------------------------------------------------


def test_doctor_reports_five_specs_including_boolean_anchors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PARACELSUS_LITERT_MAX_TOKENS", raising=False)
    assert DEFAULT_LITERT_MAX_NUM_TOKENS == 8192
    assert resolve_litert_max_num_tokens() == 8192

    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["paracelsus_version"] == __version__
    assert payload["guard_version"] == GUARD_VERSION
    assert payload["calculators_registered"] == len(list_calculator_slugs())
    assert payload["litert_default_max_num_tokens"] == 8192
    assert set(payload["specs_present"].keys()) == {
        "units.json",
        "physiology_bounds.json",
        "conformance_tests.json",
        "model_compatibility.json",
        "boolean_anchors.json",
    }
    assert all(payload["specs_present"].values())


def test_doctor_low_ram_litert_warning_triggers_only_when_ram_le_8_5_and_kv_gt_2048(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. 7.21 GB RAM + default 8192 -> warning present
    monkeypatch.delenv("PARACELSUS_LITERT_MAX_TOKENS", raising=False)
    monkeypatch.setattr("paracelsus_harness.cli._detect_total_ram_gb", lambda: 7.21)
    res_warn = runner.invoke(app, ["doctor"])
    assert res_warn.exit_code == 0
    payload_warn = json.loads(res_warn.stdout)
    assert payload_warn["litert_default_max_num_tokens"] == 8192
    assert any("PARACELSUS_LITERT_MAX_TOKENS=2048" in w for w in payload_warn["warnings"])

    # 2. 7.21 GB RAM + PARACELSUS_LITERT_MAX_TOKENS=2048 -> no warning
    monkeypatch.setenv("PARACELSUS_LITERT_MAX_TOKENS", "2048")
    res_ok_low = runner.invoke(app, ["doctor"])
    assert res_ok_low.exit_code == 0
    payload_ok_low = json.loads(res_ok_low.stdout)
    assert payload_ok_low["litert_default_max_num_tokens"] == 2048
    assert payload_ok_low["warnings"] == []

    # 3. 16.0 GB RAM + default 8192 -> no warning
    monkeypatch.delenv("PARACELSUS_LITERT_MAX_TOKENS", raising=False)
    monkeypatch.setattr("paracelsus_harness.cli._detect_total_ram_gb", lambda: 16.0)
    res_ok_high = runner.invoke(app, ["doctor"])
    assert res_ok_high.exit_code == 0
    payload_ok_high = json.loads(res_ok_high.stdout)
    assert payload_ok_high["litert_default_max_num_tokens"] == 8192
    assert payload_ok_high["warnings"] == []


@pytest.mark.parametrize("lang", ["en", "uk", "ru"])
@pytest.mark.parametrize("fmt", ["markdown", "plain_text"])
def test_export_renders_not_computed_when_gguf_sha256_is_none(lang: str, fmt: str) -> None:
    note = "Blood pressure 120/80 mmHg on admission."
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
        _StaticAdapter(ok_json, model_sha256=None),
        model_id="medgemma-2-e4b-it.litertlm",
        gguf_sha256=None,
    )
    out = engine.run_case(case_id="pr51_export", calculator_id="map", patient_note=note)
    assert out.provenance.gguf_sha256 is None

    rendered = render_clinical_summary(
        [out],
        export_format=fmt,  # type: ignore[arg-type]
        language=lang,  # type: ignore[arg-type]
        patient_note=note,
    )
    assert "not computed" in rendered
    assert "skipped (interactive)" not in rendered
    assert "(`None`)" not in rendered
    assert "(`null`)" not in rendered
    assert "(None)" not in rendered
    assert "(null)" not in rendered
