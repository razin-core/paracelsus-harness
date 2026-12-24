"""Regression tests for v0.4.1 hardening (Issue #2 a/b/c, L-01, model-compatibility)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paracelsus_harness.adapters.replay import ReplayAdapter  # noqa: E402
from paracelsus_harness.calculators.registry import get_calculator_spec  # noqa: E402
from paracelsus_harness.cli import app  # noqa: E402
from paracelsus_harness.compatibility import (  # noqa: E402
    get_compatibility_profile,
    is_version_compatible,
    validate_runtime_compatibility,
)
from paracelsus_harness.engine import ParacelsusEngine  # noqa: E402
from paracelsus_harness.guards.pipeline import run_all_guards  # noqa: E402
from paracelsus_harness.schemas import build_extraction_schema  # noqa: E402


def test_l01_run_external_ood_build_adapter_litert_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.run_external_ood as ood_mod

    captured: dict[str, Any] = {}

    class _StubLiteRT:
        def __init__(self, *, model_path: Any, backend: Any) -> None:
            captured["model_path"] = model_path
            captured["backend"] = backend

        def __enter__(self) -> _StubLiteRT:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(ood_mod, "LiteRTAdapter", _StubLiteRT)
    args = argparse.Namespace(
        backend="litert",
        model="medgemma-2-e4b-it.litertlm",
        litert_device="cpu",
        model_id="medgemma-display",
        base_url="http://127.0.0.1:8080",
        timeout_sec=180.0,
    )
    adapter = ood_mod._build_adapter(args)
    assert isinstance(adapter, _StubLiteRT)
    assert captured == {"model_path": "medgemma-2-e4b-it.litertlm", "backend": "cpu"}


@pytest.mark.parametrize(
    (
        "calc_slug",
        "note",
        "weight_val",
        "weight_unit",
        "weight_quote",
        "height_val",
        "height_quote",
    ),
    [
        (
            "bmi",
            "A 61-year-old male was admitted with dyspnea and reported a 5 kg weight loss over "
            "the past two months. On physical exam his height was 172 cm.",
            5.0,
            "kg",
            "5 kg",
            172.0,
            "172 cm",
        ),
        (
            "bsa_mosteller",
            "A 63-year-old female with breast carcinoma had a height of 159 cm on admission. "
            "She reported 4 kg of unintentional weight loss since diagnosis.",
            4.0,
            "kg",
            "4 kg",
            159.0,
            "159 cm",
        ),
        (
            "bsa_mosteller",
            "A 34-year-old woman (birth weight 3200 g) presented to oncology clinic for baseline "
            "staging. Her standing height was 167 cm.",
            3200.0,
            "g",
            "3200 g",
            167.0,
            "167 cm",
        ),
    ],
    ids=["synth_bmi_no_weight_03", "synth_bsa_no_weight_03", "synth_bsa_no_weight_02"],
)
def test_issue2a_weight_delta_and_birth_weight_abstain(
    calc_slug: str,
    note: str,
    weight_val: float,
    weight_unit: str,
    weight_quote: str,
    height_val: float,
    height_quote: str,
) -> None:
    payload = json.dumps(
        {
            "extraction_notes": "Anthropometry",
            "parameters": {
                "weight": {
                    "status": "present",
                    "raw_quote": weight_quote,
                    "value": weight_val,
                    "unit": weight_unit,
                },
                "height": {
                    "status": "present",
                    "raw_quote": height_quote,
                    "value": height_val,
                    "unit": "cm",
                },
            },
        }
    )
    engine = ParacelsusEngine(
        ReplayAdapter(responses=[payload]), model_id="replay", max_repair_turns=0
    )
    out = engine.run_case(case_id="reg_weight", calculator_id=calc_slug, patient_note=note)
    assert out.outcome == "ABSTAIN"
    assert out.calculated_answer is None


def test_issue2a_weight_positive_and_duplicate_context_cases() -> None:
    bmi_spec = get_calculator_spec("bmi")

    # 1. Adult severe cachexia (38 kg) -> PASS
    g_cachexia = run_all_guards(
        bmi_spec,
        "A 54-year-old female with severe cachexia has current weight 38 kg and height 162 cm.",
        {
            "weight": {"status": "present", "raw_quote": "38 kg", "value": 38.0, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "162 cm", "value": 162.0, "unit": "cm"},
        },
    )
    assert g_cachexia.passed is True

    # 2. Infant: birth weight 3200 g REJECTED, current weight 3.4 kg PASSES
    infant_note = (
        "2-week-old infant, birth weight 3200 g, current weight 3.4 kg, length 51 cm."
    )
    g_bw = run_all_guards(
        bmi_spec,
        infant_note,
        {
            "weight": {"status": "present", "raw_quote": "3200 g", "value": 3200.0, "unit": "g"},
            "height": {"status": "present", "raw_quote": "51 cm", "value": 51.0, "unit": "cm"},
        },
    )
    assert g_bw.passed is False

    g_infant_cur = run_all_guards(
        bmi_spec,
        infant_note,
        {
            "weight": {"status": "present", "raw_quote": "3.4 kg", "value": 3.4, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "51 cm", "value": 51.0, "unit": "cm"},
        },
    )
    assert g_infant_cur.passed is True

    # 3. Adult with both delta ("5 kg weight loss") and current weight ("65 kg")
    mixed_note = (
        "A 50-year-old male reports 5 kg weight loss over 2 months; "
        "current weight is 65 kg and height 175 cm."
    )
    g_mixed_good = run_all_guards(
        bmi_spec,
        mixed_note,
        {
            "weight": {"status": "present", "raw_quote": "65 kg", "value": 65.0, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "175 cm", "value": 175.0, "unit": "cm"},
        },
    )
    assert g_mixed_good.passed is True

    g_mixed_bad = run_all_guards(
        bmi_spec,
        mixed_note,
        {
            "weight": {"status": "present", "raw_quote": "5 kg", "value": 5.0, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "175 cm", "value": 175.0, "unit": "cm"},
        },
    )
    assert g_mixed_bad.passed is False

    # 4. Gate 3 adult lower bound (<20 kg) blocks adult bare 4 kg even without "weight loss" phrase
    g_adult_tiny = run_all_guards(
        bmi_spec,
        "A 45-year-old adult presented with weight 4 kg and height 170 cm.",
        {
            "weight": {"status": "present", "raw_quote": "4 kg", "value": 4.0, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "170 cm", "value": 170.0, "unit": "cm"},
        },
    )
    assert g_adult_tiny.passed is False
    assert any(v.code == "hard_impossible_bound" for v in g_adult_tiny.violations)


def _validate_against_schema(
    instance: Any, schema: dict[str, Any], root_schema: dict[str, Any] | None = None
) -> None:
    """Minimal strict JSON Schema validator covering Paracelsus GBNF schema constructs."""
    root = schema if root_schema is None else root_schema
    if "$ref" in schema:
        ref = schema["$ref"]
        assert ref.startswith("#/$defs/")
        target = root["$defs"][ref.split("/")[-1]]
        _validate_against_schema(instance, target, root)
        return
    if "anyOf" in schema:
        last_err: Exception | None = None
        for sub in schema["anyOf"]:
            try:
                _validate_against_schema(instance, sub, root)
                return
            except ValueError as exc:
                last_err = exc
        raise ValueError(f"Value {instance!r} did not match anyOf: {last_err}")

    stype = schema.get("type")
    if stype == "null":
        if instance is not None:
            raise ValueError(f"Expected null, got {type(instance).__name__}")
        return
    if stype == "string":
        if not isinstance(instance, str):
            raise ValueError(f"Expected string, got {type(instance).__name__}")
        if "enum" in schema and instance not in schema["enum"]:
            raise ValueError(f"String {instance!r} not in enum {schema['enum']}")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise ValueError(f"String length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise ValueError(f"String length {len(instance)} > maxLength {schema['maxLength']}")
        return
    if stype == "number":
        if isinstance(instance, bool) or not isinstance(instance, (int, float)):
            raise ValueError(f"Expected number, got {type(instance).__name__}")
        return
    if stype == "boolean":
        if not isinstance(instance, bool):
            raise ValueError(f"Expected boolean, got {type(instance).__name__}")
        return
    if stype == "array":
        if not isinstance(instance, list):
            raise ValueError(f"Expected array, got {type(instance).__name__}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise ValueError(f"Array length {len(instance)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for elem in instance:
                _validate_against_schema(elem, item_schema, root)
        return
    if stype == "object":
        if not isinstance(instance, dict):
            raise ValueError(f"Expected object, got {type(instance).__name__}")
        for req in schema.get("required", []):
            if req not in instance:
                raise ValueError(f"Missing required property {req!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(instance.keys()) - set(props.keys())
            if extra:
                raise ValueError(f"Unexpected properties: {sorted(extra)}")
        for k, v in instance.items():
            if k in props:
                _validate_against_schema(v, props[k], root)


def _heart_payload(raw_quotes: list[str]) -> dict[str, Any]:
    spec = get_calculator_spec("heart_score")
    params: dict[str, Any] = {}
    for policy in spec.fields:
        if policy.name == "suspicion_history":
            params[policy.name] = {
                "status": "present",
                "raw_quotes": raw_quotes,
                "rationale": "Substernal chest pain.",
                "value": "Moderately suspicious",
            }
        elif policy.field_kind == "clinical_judgment":
            params[policy.name] = {
                "status": "not_mentioned",
                "raw_quotes": [],
                "rationale": "Not documented.",
                "value": None,
            }
        elif policy.field_kind == "numeric_measurement":
            params[policy.name] = {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            }
        else:
            params[policy.name] = {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
            }
    return {
        "extraction_notes": "HEART score extraction.",
        "parameters": params,
    }


def test_issue2b_raw_quotes_schema_bounds_and_holdout279_loop_guard() -> None:
    schema_full = build_extraction_schema("heart_score", include_max_length=True)
    schema_litert = build_extraction_schema("heart_score", include_max_length=False)

    # Valid <= 8 quotes (<= 300 chars) passes on both schemas
    valid_payload = _heart_payload(["Substernal chest pain radiating to left arm."])
    _validate_against_schema(valid_payload, schema_full)
    _validate_against_schema(valid_payload, schema_litert)

    # 12 repeated quotes (holdout_279 loop) FAILS validation on BOTH schemas
    loop_payload = _heart_payload(
        ["triage comprehensive metabolic panel shows glucose 96 mg/dL"] * 12
    )
    with pytest.raises(ValueError, match="maxItems"):
        _validate_against_schema(loop_payload, schema_full)
    with pytest.raises(ValueError, match="maxItems"):
        _validate_against_schema(loop_payload, schema_litert)

    # 350-char quote FAILS when include_max_length=True, PASSES when include_max_length=False
    long_quote_payload = _heart_payload(["x" * 350])
    with pytest.raises(ValueError, match="maxLength"):
        _validate_against_schema(long_quote_payload, schema_full)
    _validate_against_schema(long_quote_payload, schema_litert)


def test_fix2_physiology_age_priority_and_relative_exclusions() -> None:
    from paracelsus_harness.guards.physiology import _infer_note_age_group

    bmi_spec = get_calculator_spec("bmi")

    # Postpartum adult mentioning infant -> stays adult -> 4 kg ABSTAIN (hard_impossible_bound)
    g_postpartum = run_all_guards(
        bmi_spec,
        "34-year-old woman postpartum, delivered a 2-week-old infant. Height 165 cm, weight 4 kg.",
        {
            "weight": {"status": "present", "raw_quote": "4 kg", "value": 4.0, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "165 cm", "value": 165.0, "unit": "cm"},
        },
    )
    assert g_postpartum.passed is False
    assert any(v.code == "hard_impossible_bound" for v in g_postpartum.violations)

    # Adult with history of neonatal surgery -> stays adult -> 4 kg ABSTAIN
    g_neo_hx = run_all_guards(
        bmi_spec,
        "29-year-old male with history of neonatal surgery, height 178 cm, weight 4 kg.",
        {
            "weight": {"status": "present", "raw_quote": "4 kg", "value": 4.0, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "178 cm", "value": 178.0, "unit": "cm"},
        },
    )
    assert g_neo_hx.passed is False
    assert any(v.code == "hard_impossible_bound" for v in g_neo_hx.violations)

    # Adult in 'yr-old' format -> adult -> 4 kg ABSTAIN
    g_yrold = run_all_guards(
        bmi_spec,
        "62 yr-old male, weight 4 kg, height 172 cm.",
        {
            "weight": {"status": "present", "raw_quote": "4 kg", "value": 4.0, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "172 cm", "value": 172.0, "unit": "cm"},
        },
    )
    assert g_yrold.passed is False
    assert any(v.code == "hard_impossible_bound" for v in g_yrold.violations)

    # Real infant brought by 30-year-old mother -> pediatric -> 3.4 kg PASS
    g_infant_mom = run_all_guards(
        bmi_spec,
        "2-week-old infant brought by 30-year-old mother, weight 3.4 kg, length 51 cm.",
        {
            "weight": {"status": "present", "raw_quote": "3.4 kg", "value": 3.4, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "51 cm", "value": 51.0, "unit": "cm"},
        },
    )
    assert g_infant_mom.passed is True

    # Relative-only age (no patient age) -> None (must not infer adult)
    assert (
        _infer_note_age_group(
            "Patient's 45-year-old daughter reports weight 3.4 kg, height 51 cm."
        )
        is None
    )


def test_fix2_grounding_born_at_term_and_weight_delta_variants() -> None:
    bmi_spec = get_calculator_spec("bmi")

    # Positive (FP fix): "born at term and current weight is 3.4 kg" -> PASS
    g_term = run_all_guards(
        bmi_spec,
        "Infant born at term and current weight is 3.4 kg, length 51 cm.",
        {
            "weight": {"status": "present", "raw_quote": "3.4 kg", "value": 3.4, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "51 cm", "value": 51.0, "unit": "cm"},
        },
    )
    assert g_term.passed is True

    # Negative: "born at 3200 g" rejected, "current weight 3.4 kg" passes
    born_note = "Infant born at 3200 g, current weight 3.4 kg, length 51 cm."
    g_born_bad = run_all_guards(
        bmi_spec,
        born_note,
        {
            "weight": {"status": "present", "raw_quote": "3200 g", "value": 3200.0, "unit": "g"},
            "height": {"status": "present", "raw_quote": "51 cm", "value": 51.0, "unit": "cm"},
        },
    )
    assert g_born_bad.passed is False
    assert any(v.code == "non_patient_target_value" for v in g_born_bad.violations)

    g_born_ok = run_all_guards(
        bmi_spec,
        born_note,
        {
            "weight": {"status": "present", "raw_quote": "3.4 kg", "value": 3.4, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "51 cm", "value": 51.0, "unit": "cm"},
        },
    )
    assert g_born_ok.passed is True

    # Negative (FN fixes): hyphenated and shorthand weight deltas -> non_patient_target_value
    for phrase, quote, val in (
        ("4 kg weight-loss over 3 weeks", "4 kg", 4.0),
        ("reported a 5 kg loss since last visit", "5 kg", 5.0),
        ("patient is down 5 kg from baseline", "5 kg", 5.0),
        ("weight dropped 5 kg recently", "5 kg", 5.0),
        ("documented decrease of 5 kg", "5 kg", 5.0),
        ("weight change: -5 kg over 2 months", "5 kg", 5.0),
    ):
        note = f"55-year-old male, {phrase}. Height 175 cm."
        g = run_all_guards(
            bmi_spec,
            note,
            {
                "weight": {"status": "present", "raw_quote": quote, "value": val, "unit": "kg"},
                "height": {
                    "status": "present",
                    "raw_quote": "175 cm",
                    "value": 175.0,
                    "unit": "cm",
                },
            },
        )
        assert g.passed is False, f"Expected reject for: {phrase}"
        assert any(v.code == "non_patient_target_value" for v in g.violations), phrase


def test_fix2_sft_runtime_versions_helper_and_cli_max_tokens_guard() -> None:
    import inspect

    import scripts.train_abstain_lora_colab as train_mod

    vers = train_mod._collect_runtime_versions()
    assert set(vers.keys()) == {"transformers_version", "peft_version", "torch_version"}
    sft_src = inspect.getsource(train_mod.run_sft)
    assert "_collect_runtime_versions" in sft_src
    assert "sft_train_summary.json" in sft_src

    # CLI fail-fast: --max-tokens > --litert-max-num-tokens exits 2 before loading model
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            "-c",
            "bmi",
            "--note",
            "Weight 80 kg, height 180 cm.",
            "--backend",
            "litert",
            "--model",
            "missing.litertlm",
            "--litert-max-num-tokens",
            "512",
            "--max-tokens",
            "1024",
        ],
    )
    assert res.exit_code == 2
    assert "litert-max-num-tokens" in res.stderr or "litert-max-num-tokens" in res.output


def test_model_compatibility_matrix_and_doctor_fail_fast() -> None:
    litert_prof = get_compatibility_profile("litert_lm")
    assert litert_prof.supports_ll_guidance is True
    assert litert_prof.default_max_tokens == 1024
    assert litert_prof.default_include_max_length is False
    assert litert_prof.min_runtime_version == "0.21.0"

    assert is_version_compatible("0.21.0", "0.21.0") is True
    assert is_version_compatible("0.20.1", "0.21.0") is False
    assert is_version_compatible("0.19.9", "0.21.0") is False

    errs_thinking = validate_runtime_compatibility(
        profile_name="litert_lm",
        model="model.litertlm",
        max_tokens=1024,
        enable_thinking=True,
    )
    assert errs_thinking

    runner = CliRunner()
    bad_litert = runner.invoke(app, ["doctor", "--backend", "litert", "--model", "foo.gguf"])
    assert bad_litert.exit_code == 2
    assert json.loads(bad_litert.stdout)["compatibility_errors"]

    bad_openai = runner.invoke(app, ["doctor", "--backend", "openai", "--model", "foo.litertlm"])
    assert bad_openai.exit_code == 2
    assert json.loads(bad_openai.stdout)["compatibility_errors"]


def test_issue2c_hf_staging_smoke_and_cards(tmp_path: Path) -> None:
    import scripts.publish_hf_adapters as pub

    e2b_src = tmp_path / "e2b_src"
    e4b_src = tmp_path / "e4b_src"
    e2b_src.mkdir()
    e4b_src.mkdir()
    for d, base in (
        (e2b_src, "google/gemma-4-E2B-it"),
        (e4b_src, "google/medgemma-2-E4B-it"),
    ):
        (d / "adapter_model.safetensors").write_bytes(b"stub-weights")
        (d / "adapter_config.json").write_text(
            json.dumps({"task_type": "CAUSAL_LM", "base_model_name_or_path": base}),
            encoding="utf-8",
        )

    staging_root = tmp_path / "staging"
    specs = [
        pub.AdapterSpec(
            slug="paracelsus-gemma-4-e2b-abstain-lora",
            repo_id="razin-core/paracelsus-gemma-4-e2b-abstain-lora",
            base_model="google/gemma-4-E2B-it",
            source_dir=e2b_src,
            allowed_files=(
                "LICENSE",
                "README.md",
                "adapter_config.json",
                "adapter_model.safetensors",
            ),
            license_type="apache-2.0",
        ),
        pub.AdapterSpec(
            slug="paracelsus-medgemma-2-e4b-abstain-lora",
            repo_id="razin-core/paracelsus-medgemma-2-e4b-abstain-lora",
            base_model="google/medgemma-2-E4B-it",
            source_dir=e4b_src,
            allowed_files=(
                "NOTICE",
                "README.md",
                "adapter_config.json",
                "adapter_model.safetensors",
            ),
            license_type="hai-def",
        ),
    ]
    res = [pub.stage_adapter(s, staging_root) for s in specs]
    assert len(res) == 2

    e2b_readme = (staging_root / "paracelsus-gemma-4-e2b-abstain-lora/README.md").read_text()
    e4b_readme = (staging_root / "paracelsus-medgemma-2-e4b-abstain-lora/README.md").read_text()
    assert "transformers>=5.5.0" in e2b_readme
    assert "transformers>=5.16.1" in e4b_readme
    assert "lora_dropout=0.05" in e2b_readme and "lora_dropout=0.05" in e4b_readme
    assert 'peft_version: "0.22.0"' in e2b_readme and 'peft_version: "0.22.0"' in e4b_readme
    assert "vision/audio encoders frozen" in e4b_readme
    assert "p = 0.0151" in e4b_readme
    assert "AutoModelForMultimodalLM" in e4b_readme
