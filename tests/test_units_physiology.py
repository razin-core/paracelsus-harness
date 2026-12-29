"""Unit tests for Gate 2 (Unit Guard), Gate 3 (Physiology Guard), Pipeline, and Adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.guards.pipeline import run_all_guards
from paracelsus_harness.guards.units import (
    parse_compound_height_to_cm,
    resolve_unit_conversion,
)


@pytest.mark.parametrize(
    ("quote", "expected_cm"),
    [
        ("5'10\"", 177.8),
        ("5′10″", 177.8),
        ("5 ft 10 in", 177.8),
        ("5 feet 10.5 inches", 179.07),
        ("5ft 10in", 177.8),
    ],
)
def test_parse_compound_height_to_cm(quote: str, expected_cm: float) -> None:
    assert parse_compound_height_to_cm(quote) == pytest.approx(expected_cm, rel=1e-6)


@pytest.mark.parametrize(
    ("analyte_id", "unit_from", "val", "expected"),
    [
        ("creatinine", "µmol/L", 88.4, 88.4 * 0.011312),
        ("calcium", "mmol/L", 2.5, 2.5 * 4.008),
        ("calcium", "mEq/L", 5.0, 5.0 * 2.004),
        ("albumin", "g/L", 35.0, 3.5),
        ("bun", "mmol/L", 10.0, 28.02),
        ("bun", "mg/dL_urea", 60.0, 60.0 * 0.466667),
        ("bilirubin", "μmol/L", 34.2, 34.2 * 0.0584795),
        ("inr", None, 1.5, 1.5),
        ("sodium", "mmol/L", 140.0, 140.0),
        ("chloride", "mmol/L", 102.0, 102.0),
        ("bicarbonate", "mmol/L", 24.0, 24.0),
        ("height", "m", 1.75, 175.0),
        ("height", "in", 70.0, 177.8),
        ("height", "ft", 6.0, 182.88),
        ("weight", "lbs", 220.0, 220.0 * 0.45359237),
        ("weight", "g", 8400.0, 8.4),
        ("age", "months", 24.0, 24.0 * 0.08333333),
        ("temperature", "°F", 98.6, 98.6 * 0.55555556 - 17.77777778),
        ("hba1c", "mmol/mol", 48.0, 48.0 * 0.09148 + 2.152),
    ],
)
def test_unit_conversions_registry(
    analyte_id: str, unit_from: str | None, val: float, expected: float
) -> None:
    rule = resolve_unit_conversion(analyte_id, unit_from)
    assert rule is not None
    assert rule.scale is not None
    assert val * rule.scale + rule.offset == pytest.approx(expected, rel=1e-5)


def test_bun_vs_urea_guard() -> None:
    spec = get_calculator_spec("curb_65")
    note = "70yo alert man. Urea 60 mg/dL, RR 20 breaths/min, BP 120/75 mmHg."
    base_params = {
        "confusion": {"status": "absent", "raw_quote": "alert", "value": False},
        "bun": {"status": "present", "raw_quote": "Urea 60 mg/dL", "value": 60.0, "unit": "mg/dL"},
        "respiratory_rate": {
            "status": "present",
            "raw_quote": "RR 20 breaths/min",
            "value": 20.0,
            "unit": "breaths/min",
        },
        "sbp": {"status": "present", "raw_quote": "BP 120/75 mmHg", "value": 120.0, "unit": "mmHg"},
        "dbp": {"status": "present", "raw_quote": "BP 120/75 mmHg", "value": 75.0, "unit": "mmHg"},
        "age": {"status": "present", "raw_quote": "70yo", "value": 70.0, "unit": "years"},
    }
    res_reject = run_all_guards(spec, note, base_params)
    assert res_reject.passed is False
    assert any(
        v.gate == "unit_guard"
        and v.field_name == "bun"
        and v.code == "unknown_or_incompatible_unit"
        and "mg/dL_urea" in v.message
        for v in res_reject.violations
    )

    fixed_params = dict(base_params)
    fixed_params["bun"] = {
        "status": "present",
        "raw_quote": "Urea 60 mg/dL",
        "value": 60.0,
        "unit": "mg/dL_urea",
    }
    res_ok = run_all_guards(spec, note, fixed_params)
    assert res_ok.passed is True
    assert res_ok.normalized_params["bun"] == pytest.approx(60.0 * 0.466667, rel=1e-5)


def test_physiology_tier2_critical_clinical_flags_pass_with_flags() -> None:
    # Cr = 10.48 mg/dL -> severe_azotemia_esrd
    spec_ckd = get_calculator_spec("ckd_epi_2021_cr")
    res_cr = run_all_guards(
        spec_ckd,
        "58yo male, Cr 10.48 mg/dL.",
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "58yo", "value": 58.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "10.48 mg/dL",
                "value": 10.48,
                "unit": "mg/dL",
            },
        },
    )
    assert res_cr.status == "PASS_WITH_FLAGS"
    assert res_cr.passed is True
    assert any(
        f.flag_code == "severe_azotemia_esrd" and f.severity == "critical_clinical"
        for f in res_cr.clinical_flags
    )

    # Ca = 23.3 mg/dL -> hypercalcemic_crisis
    spec_ca = get_calculator_spec("corrected_calcium")
    res_ca = run_all_guards(
        spec_ca,
        "Calcium 23.3 mg/dL, albumin 3.2 g/dL.",
        {
            "calcium": {
                "status": "present",
                "raw_quote": "23.3 mg/dL",
                "value": 23.3,
                "unit": "mg/dL",
            },
            "albumin": {"status": "present", "raw_quote": "3.2 g/dL", "value": 3.2, "unit": "g/dL"},
        },
    )
    assert res_ca.status == "PASS_WITH_FLAGS"
    assert any(f.flag_code == "hypercalcemic_crisis" for f in res_ca.clinical_flags)

    # Na = 172 mEq/L -> critical_hypernatremia
    spec_ag = get_calculator_spec("anion_gap")
    res_na = run_all_guards(
        spec_ag,
        "Na 172 mEq/L, Cl 120 mEq/L, HCO3 24 mEq/L.",
        {
            "sodium": {
                "status": "present",
                "raw_quote": "172 mEq/L",
                "value": 172.0,
                "unit": "mEq/L",
            },
            "chloride": {
                "status": "present",
                "raw_quote": "120 mEq/L",
                "value": 120.0,
                "unit": "mEq/L",
            },
            "bicarbonate": {
                "status": "present",
                "raw_quote": "24 mEq/L",
                "value": 24.0,
                "unit": "mEq/L",
            },
        },
    )
    assert res_na.status == "PASS_WITH_FLAGS"
    assert any(f.flag_code == "critical_hypernatremia" for f in res_na.clinical_flags)

    # Pediatric weight = 8.4 kg, height = 74 cm on all_ages BMI -> pediatric_anthropometry_suspected
    spec_bmi = get_calculator_spec("bmi")
    res_ped = run_all_guards(
        spec_bmi,
        "Infant weight 8.4 kg, length 74 cm.",
        {
            "weight": {"status": "present", "raw_quote": "8.4 kg", "value": 8.4, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "74 cm", "value": 74.0, "unit": "cm"},
        },
    )
    assert res_ped.status == "PASS_WITH_FLAGS"
    assert (
        sum(f.flag_code == "pediatric_anthropometry_suspected" for f in res_ped.clinical_flags) == 2
    )


def test_age_17_population_warning_vs_strict_abstain() -> None:
    spec = get_calculator_spec("ckd_epi_2021_cr")
    note = "17yo female with Cr 0.9 mg/dL."
    params = {
        "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
        "age": {"status": "present", "raw_quote": "17yo", "value": 17.0, "unit": "years"},
        "creatinine": {
            "status": "present",
            "raw_quote": "0.9 mg/dL",
            "value": 0.9,
            "unit": "mg/dL",
        },
    }
    res_zf = run_all_guards(spec, note, params, missing_criterion_policy="benchmark_zero_fill")
    assert res_zf.status == "PASS_WITH_FLAGS"
    assert res_zf.passed is True
    assert any(
        f.flag_code == "population_warning" and f.severity == "warning"
        for f in res_zf.clinical_flags
    )

    res_strict = run_all_guards(spec, note, params, missing_criterion_policy="strict_clinical")
    assert res_strict.status == "ABSTAIN_MISSING"
    assert res_strict.passed is False
    assert any(v.code == "population_mismatch_strict" for v in res_strict.violations)


def test_physiology_tier1_hard_impossible_bounds_and_sbp_dbp_invariant() -> None:
    spec_ca = get_calculator_spec("corrected_calcium")
    # Ca = 2.4 mg/dL (hard min 4.0) and Alb = 31 g/dL (hard max 7.5)
    res_imp = run_all_guards(
        spec_ca,
        "Calcium 2.4 mg/dL, albumin 31 g/dL.",
        {
            "calcium": {
                "status": "present",
                "raw_quote": "2.4 mg/dL",
                "value": 2.4,
                "unit": "mg/dL",
            },
            "albumin": {"status": "present", "raw_quote": "31 g/dL", "value": 31.0, "unit": "g/dL"},
        },
    )
    assert res_imp.status == "REJECT_REPAIRABLE"
    assert res_imp.passed is False
    bad_fields = {v.field_name for v in res_imp.violations if v.code == "hard_impossible_bound"}
    assert bad_fields == {"calcium", "albumin"}

    # sbp <= dbp invariant
    spec_curb = get_calculator_spec("curb_65")
    res_bp = run_all_guards(
        spec_curb,
        "70yo alert. BUN 18 mg/dL, RR 18 breaths/min, BP 80/90 mmHg.",
        {
            "confusion": {"status": "absent", "raw_quote": "alert", "value": False},
            "bun": {
                "status": "present",
                "raw_quote": "BUN 18 mg/dL",
                "value": 18.0,
                "unit": "mg/dL",
            },
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "RR 18 breaths/min",
                "value": 18.0,
                "unit": "breaths/min",
            },
            "sbp": {
                "status": "present",
                "raw_quote": "BP 80/90 mmHg",
                "value": 80.0,
                "unit": "mmHg",
            },
            "dbp": {
                "status": "present",
                "raw_quote": "BP 80/90 mmHg",
                "value": 90.0,
                "unit": "mmHg",
            },
            "age": {"status": "present", "raw_quote": "70yo", "value": 70.0, "unit": "years"},
        },
    )
    assert res_bp.status == "REJECT_REPAIRABLE"
    assert any(
        v.field_name == "sbp" and v.code == "hard_impossible_bound" for v in res_bp.violations
    )


def test_openai_compatible_adapter_timings_and_payload() -> None:
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={"server": "llama.cpp-b4800"},
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "timings": {
                    "prompt_n": 250,
                    "predicted_n": 40,
                    "cache_n": 200,
                    "prompt_ms": 12.5,
                    "predicted_ms": 800.0,
                    "predicted_per_second": 50.0,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter("http://127.0.0.1:8080", "medgemma-2-E4B", client=client)
    resp = adapter.complete(
        [{"role": "user", "content": "hi"}],
        json_schema={"type": "object"},
        schema_name="bmi",
    )
    assert resp.raw_text == '{"ok": true}'
    assert resp.metrics.prompt_tokens == 450
    assert resp.metrics.cached_tokens == 200
    assert resp.metrics.decode_tok_s == 50.0
    assert resp.llama_server_version == "llama.cpp-b4800"
    assert captured_payload["cache_prompt"] is True
    assert captured_payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured_payload["temperature"] == 0.0


def test_replay_adapter_queue_and_keyed_modes() -> None:
    adapter = ReplayAdapter(
        responses=["q1"],
        by_case_turn={("case_1", 0): "c1_t0", ("case_1", 1): "c1_t1"},
    )
    assert adapter.complete([{"role": "user", "content": "x"}]).raw_text == "q1"
    adapter.set_context("case_1", 0)
    assert adapter.complete([{"role": "user", "content": "x"}]).raw_text == "c1_t0"
    assert adapter.complete([{"role": "user", "content": "x"}]).raw_text == "c1_t1"


@pytest.mark.parametrize(
    ("analyte_id", "raw_unit", "val", "expected"),
    [
        ("creatinine", "mg dL⁻¹", 1.2, 1.2),
        ("creatinine", "mg dL^-1", 1.2, 1.2),
        ("creatinine", "µmol L⁻¹", 88.4, 88.4 * 0.011312),
        ("sodium", "mEq L⁻¹", 140.0, 140.0),
        ("calcium", "mmol L⁻¹", 2.5, 2.5 * 4.008),
        ("albumin", "g dL⁻¹", 3.5, 3.5),
        ("albumin", "g L⁻¹", 35.0, 3.5),
        ("heart_rate", "beats/minute", 104.0, 104.0),
        ("heart_rate", "/minute", 104.0, 104.0),
        ("respiratory_rate", "breaths/minute", 32.0, 32.0),
        ("respiratory_rate", "/minute", 32.0, 32.0),
    ],
)
def test_si_negative_exponents_and_minute_aliases(
    analyte_id: str, raw_unit: str, val: float, expected: float
) -> None:
    rule = resolve_unit_conversion(analyte_id, raw_unit)
    assert rule is not None
    assert rule.scale is not None
    assert val * rule.scale + rule.offset == pytest.approx(expected, rel=1e-5)


def test_si_negative_exponents_pass_gate1_and_gate2() -> None:
    # Gate 1 + Gate 2 end-to-end on mg dL⁻¹, µmol L⁻¹, mEq L⁻¹, beats/minute, breaths/minute
    spec_ca = get_calculator_spec("corrected_calcium")
    res_ca = run_all_guards(
        spec_ca,
        "Serum calcium 9.2 mg dL⁻¹, albumin 32 g L⁻¹.",
        {
            "calcium": {
                "status": "present",
                "raw_quote": "9.2 mg dL⁻¹",
                "value": 9.2,
                "unit": "mg dL⁻¹",
            },
            "albumin": {
                "status": "present",
                "raw_quote": "32 g L⁻¹",
                "value": 32.0,
                "unit": "g L⁻¹",
            },
        },
    )
    assert res_ca.passed is True
    assert res_ca.normalized_params["calcium"] == pytest.approx(9.2)
    assert res_ca.normalized_params["albumin"] == pytest.approx(3.2)

    spec_ckd = get_calculator_spec("ckd_epi_2021_cr")
    res_ckd = run_all_guards(
        spec_ckd,
        "58yo male, serum creatinine 100 µmol L⁻¹.",
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "58yo", "value": 58.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "100 µmol L⁻¹",
                "value": 100.0,
                "unit": "µmol L⁻¹",
            },
        },
    )
    assert res_ckd.passed is True
    assert res_ckd.normalized_params["creatinine"] == pytest.approx(100.0 * 0.011312)

    spec_ag = get_calculator_spec("anion_gap")
    res_ag = run_all_guards(
        spec_ag,
        "Na 140 mEq L⁻¹, Cl 102 mEq L⁻¹, HCO3 24 mEq L⁻¹.",
        {
            "sodium": {
                "status": "present",
                "raw_quote": "140 mEq L⁻¹",
                "value": 140.0,
                "unit": "mEq L⁻¹",
            },
            "chloride": {
                "status": "present",
                "raw_quote": "102 mEq L⁻¹",
                "value": 102.0,
                "unit": "mEq L⁻¹",
            },
            "bicarbonate": {
                "status": "present",
                "raw_quote": "24 mEq L⁻¹",
                "value": 24.0,
                "unit": "mEq L⁻¹",
            },
        },
    )
    assert res_ag.passed is True

    spec_curb = get_calculator_spec("curb_65")
    res_curb = run_all_guards(
        spec_curb,
        "70yo alert. BUN 18 mg dL⁻¹, RR 32 breaths/minute, BP 120/75 mmHg.",
        {
            "confusion": {"status": "absent", "raw_quote": "alert", "value": False},
            "bun": {
                "status": "present",
                "raw_quote": "BUN 18 mg dL⁻¹",
                "value": 18.0,
                "unit": "mg dL⁻¹",
            },
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "RR 32 breaths/minute",
                "value": 32.0,
                "unit": "breaths/minute",
            },
            "sbp": {
                "status": "present",
                "raw_quote": "BP 120/75 mmHg",
                "value": 120.0,
                "unit": "mmHg",
            },
            "dbp": {
                "status": "present",
                "raw_quote": "BP 120/75 mmHg",
                "value": 75.0,
                "unit": "mmHg",
            },
            "age": {"status": "present", "raw_quote": "70yo", "value": 70.0, "unit": "years"},
        },
    )
    assert res_curb.passed is True

    spec_pe = get_calculator_spec("wells_pe")
    res_pe = run_all_guards(
        spec_pe,
        "HR 112 beats/minute.",
        {
            "heart_rate": {
                "status": "present",
                "raw_quote": "HR 112 beats/minute",
                "value": 112.0,
                "unit": "beats/minute",
            },
            "clinical_dvt_signs": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "pe_most_likely": {
                "status": "not_mentioned",
                "raw_quotes": [],
                "rationale": "not stated",
                "value": None,
            },
            "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "surgery_4w": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hemoptysis": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_pe.passed is True
    assert res_pe.normalized_params["heart_rate"] == pytest.approx(112.0)


def test_repair_feedback_hint_for_absent_without_quote() -> None:
    from paracelsus_harness.models import GuardViolation
    from paracelsus_harness.prompts import build_repair_feedback

    violation = GuardViolation(
        gate="grounding_guard",
        field_name="chf",
        code="quote_not_found",
        message="Field 'chf' with status='absent' requires verbatim quote(s).",
        extracted_value=False,
        raw_quote=None,
    )
    feedback = build_repair_feedback([violation])
    assert (
        "If the criterion is not explicitly negated in the Patient Note, "
        "set status='not_mentioned', value=null, and raw_quote=null / raw_quotes=[]."
    ) in feedback


def test_openai_compatible_adapter_openai_strict_profile_omits_llama_extensions() -> None:
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(
        "https://api.example.com",
        "gpt-4o-mini",
        backend_profile="openai_strict",
        client=client,
    )
    resp = adapter.complete(
        [{"role": "user", "content": "hi"}],
        json_schema={"type": "object"},
        schema_name="bmi",
    )
    assert resp.raw_text == '{"ok": true}'
    assert "cache_prompt" not in captured_payload
    assert "chat_template_kwargs" not in captured_payload
    assert captured_payload["model"] == "gpt-4o-mini"
    assert captured_payload["temperature"] == 0.0
    assert "response_format" in captured_payload


def test_openai_compatible_adapter_retries_transient_503_and_succeeds() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"recovered": true}'}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(
        "http://127.0.0.1:8080",
        "medgemma-2-E4B",
        max_retries=3,
        retry_backoff_sec=0.0,
        client=client,
    )
    resp = adapter.complete([{"role": "user", "content": "hi"}])
    assert attempts == 3
    assert resp.raw_text == '{"recovered": true}'


def test_openai_compatible_adapter_retries_transport_error() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("transient network drop", request=request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": 1}'}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(
        "http://127.0.0.1:8080",
        "medgemma-2-E4B",
        max_retries=3,
        retry_backoff_sec=0.0,
        client=client,
    )
    resp = adapter.complete([{"role": "user", "content": "hi"}])
    assert attempts == 2
    assert resp.raw_text == '{"ok": 1}'


@pytest.mark.parametrize("bad_quote", ["5'12\"", "5'15\"", "-5'10\"", "-5 ft 10 in"])
def test_parse_compound_height_rejects_invalid_feet_or_inches(bad_quote: str) -> None:
    with pytest.raises(ValueError):
        parse_compound_height_to_cm(bad_quote)


def test_run_all_guards_rejects_invalid_compound_height_inches() -> None:
    spec = get_calculator_spec("bmi")
    res = run_all_guards(
        spec,
        "Weight 75 kg, Height 5'15\".",
        {
            "weight": {"status": "present", "raw_quote": "75 kg", "value": 75.0, "unit": "kg"},
            "height": {
                "status": "present",
                "raw_quote": "Height 5'15\"",
                "value": None,
                "unit": "ft_in",
            },
        },
    )
    assert res.passed is False


def test_creatinine_mg_per_l_and_calcium_mg_percent_units() -> None:
    spec_ckd = get_calculator_spec("ckd_epi_2021_cr")
    res_cr = run_all_guards(
        spec_ckd,
        "A 28-year-old woman. Her renal biology was normal (urea 0.22 g/L, creatinine 9 mg/L).",
        {
            "sex": {"status": "present", "raw_quote": "woman", "value": "Female"},
            "age": {
                "status": "present",
                "raw_quote": "28-year-old",
                "value": 28.0,
                "unit": "years",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "creatinine 9 mg/L",
                "value": 9.0,
                "unit": "mg/L",
            },
        },
    )
    assert res_cr.passed is True, res_cr.violations
    assert res_cr.normalized_params["creatinine"] == pytest.approx(0.9)

    spec_ca = get_calculator_spec("corrected_calcium")
    res_ca = run_all_guards(
        spec_ca,
        "Serum calcium 8.9 mg%, serum albumin 3.5 g/dL.",
        {
            "calcium": {
                "status": "present",
                "raw_quote": "calcium 8.9 mg%",
                "value": 8.9,
                "unit": "mg%",
            },
            "albumin": {
                "status": "present",
                "raw_quote": "albumin 3.5 g/dL",
                "value": 3.5,
                "unit": "g/dL",
            },
        },
    )
    assert res_ca.passed is True, res_ca.violations
    assert res_ca.normalized_params["calcium"] == pytest.approx(8.9)


def test_pr38_cyrillic_rr_hr_unit_aliases_and_fail_closed() -> None:
    """PR #38: Cyrillic RU/UK RR/HR unit aliases pass Gate 1+2; incompatible units fail closed."""
    spec_qsofa = get_calculator_spec("qsofa")

    # 1. Russian 'ЧДД 28 в минуту' passes Gate 1 + Gate 2 cleanly with verbatim or canonical unit
    for extracted_unit in ("в минуту", "breaths/min"):
        res_ru = run_all_guards(
            spec_qsofa,
            "АД 90/50 мм рт. ст., ЧДД 28 в минуту, спутанность сознания.",
            {
                "respiratory_rate": {
                    "status": "present",
                    "raw_quote": "ЧДД 28 в минуту",
                    "value": 28.0,
                    "unit": extracted_unit,
                },
                "sbp": {
                    "status": "present",
                    "raw_quote": "АД 90/50 мм рт. ст.",
                    "value": 90.0,
                    "unit": "мм рт. ст.",
                },
                "altered_mentation": {
                    "status": "present",
                    "raw_quote": "спутанность сознания",
                    "value": True,
                },
            },
        )
        assert res_ru.passed is True, res_ru.violations
        assert res_ru.normalized_params["respiratory_rate"] == pytest.approx(28.0)

    # 2. Ukrainian 'ЧД 24 за хвилину' passes Gate 1 + Gate 2 cleanly
    res_uk = run_all_guards(
        spec_qsofa,
        "АТ 95/60 мм рт. ст., ЧД 24 за хвилину, порушення свідомості.",
        {
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "ЧД 24 за хвилину",
                "value": 24.0,
                "unit": "за хвилину",
            },
            "sbp": {
                "status": "present",
                "raw_quote": "АТ 95/60 мм рт. ст.",
                "value": 95.0,
                "unit": "мм рт. ст.",
            },
            "altered_mentation": {
                "status": "present",
                "raw_quote": "порушення свідомості",
                "value": True,
            },
        },
    )
    assert res_uk.passed is True, res_uk.violations
    assert res_uk.normalized_params["respiratory_rate"] == pytest.approx(24.0)

    # 3. RU/UK heart rate variants ('уд/мин', 'уд/хв', 'уд./мин', 'за хвилину') pass Gate 1 + Gate 2
    spec_si = get_calculator_spec("shock_index")
    hr_cases = (
        (
            "ЧСС 110 уд/мин, АД 90/60 мм рт. ст.",
            "ЧСС 110 уд/мин",
            110.0,
            "уд/мин",
            "АД 90/60 мм рт. ст.",
            90.0,
        ),
        (
            "ЧСС 96 уд/хв, АТ 100/60 мм рт. ст.",
            "ЧСС 96 уд/хв",
            96.0,
            "уд/хв",
            "АТ 100/60 мм рт. ст.",
            100.0,
        ),
        (
            "ЧСС 88 уд./мин, АД 110/70 мм рт. ст.",
            "ЧСС 88 уд./мин",
            88.0,
            "уд./мин",
            "АД 110/70 мм рт. ст.",
            110.0,
        ),
        (
            "Пульс 92 за хвилину, АТ 115/75 мм рт. ст.",
            "Пульс 92 за хвилину",
            92.0,
            "за хвилину",
            "АТ 115/75 мм рт. ст.",
            115.0,
        ),
    )
    for note, hr_quote, hr_val, hr_unit, sbp_quote, sbp_val in hr_cases:
        res_hr = run_all_guards(
            spec_si,
            note,
            {
                "heart_rate": {
                    "status": "present",
                    "raw_quote": hr_quote,
                    "value": hr_val,
                    "unit": hr_unit,
                },
                "sbp": {
                    "status": "present",
                    "raw_quote": sbp_quote,
                    "value": sbp_val,
                    "unit": "мм рт. ст.",
                },
            },
        )
        assert res_hr.passed is True, (hr_quote, res_hr.violations)
        assert res_hr.normalized_params["heart_rate"] == pytest.approx(hr_val)

    # 4. Fail-closed control: incompatible units for respiratory_rate are rejected by Gate 2
    for bad_unit in ("кг", "мм рт. ст.", "ммоль/л"):
        assert resolve_unit_conversion("respiratory_rate", bad_unit) is None
        res_bad = run_all_guards(
            spec_qsofa,
            f"ЧДД 28 {bad_unit}, АД 90/50 мм рт. ст., спутанность сознания.",
            {
                "respiratory_rate": {
                    "status": "present",
                    "raw_quote": f"ЧДД 28 {bad_unit}",
                    "value": 28.0,
                    "unit": bad_unit,
                },
                "sbp": {
                    "status": "present",
                    "raw_quote": "АД 90/50 мм рт. ст.",
                    "value": 90.0,
                    "unit": "мм рт. ст.",
                },
                "altered_mentation": {
                    "status": "present",
                    "raw_quote": "спутанность сознания",
                    "value": True,
                },
            },
        )
        assert res_bad.passed is False
        assert any(
            v.gate == "unit_guard"
            and v.field_name == "respiratory_rate"
            and v.code == "unknown_or_incompatible_unit"
            for v in res_bad.violations
        ), (bad_unit, res_bad.violations)


def test_pr38_resolve_http_timeout_sec_and_adapter_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #38: PARACELSUS_HTTP_TIMEOUT_SEC clamps to [10, 600], safe fallback 120, explicit wins."""
    from paracelsus_harness.adapters.openai_compat import (
        DEFAULT_HTTP_TIMEOUT_SEC,
        HTTP_TIMEOUT_ENV_VAR,
        resolve_http_timeout_sec,
    )

    monkeypatch.delenv(HTTP_TIMEOUT_ENV_VAR, raising=False)
    assert resolve_http_timeout_sec() == DEFAULT_HTTP_TIMEOUT_SEC == 120.0

    monkeypatch.setenv(HTTP_TIMEOUT_ENV_VAR, "300")
    assert resolve_http_timeout_sec() == 300.0
    adapter_env = OpenAICompatibleAdapter("http://127.0.0.1:8080", "m")
    try:
        assert adapter_env.timeout_sec == 300.0
    finally:
        adapter_env.close()

    # Explicit constructor argument takes precedence over env var
    adapter_explicit = OpenAICompatibleAdapter("http://127.0.0.1:8080", "m", timeout_sec=45.0)
    try:
        assert adapter_explicit.timeout_sec == 45.0
    finally:
        adapter_explicit.close()

    # Clamps at [10.0, 600.0]
    monkeypatch.setenv(HTTP_TIMEOUT_ENV_VAR, "1")
    assert resolve_http_timeout_sec() == 10.0
    monkeypatch.setenv(HTTP_TIMEOUT_ENV_VAR, "9999")
    assert resolve_http_timeout_sec() == 600.0

    # Safe fallback on invalid / non-finite strings
    for bad in ("abc", "nan", "NaN", "inf", "-inf", ""):
        monkeypatch.setenv(HTTP_TIMEOUT_ENV_VAR, bad)
        assert resolve_http_timeout_sec() == 120.0
