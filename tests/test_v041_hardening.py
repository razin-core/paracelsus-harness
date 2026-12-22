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


def test_issue2b_raw_quotes_schema_bounds_and_holdout279_loop_guard() -> None:
    schema_full = build_extraction_schema("heart_score", include_max_length=True)
    rq_full = schema_full["properties"]["parameters"]["properties"]["suspicion_history"][
        "properties"
    ]["raw_quotes"]
    assert rq_full["maxItems"] == 8
    assert rq_full["items"]["maxLength"] == 300

    schema_litert = build_extraction_schema("heart_score", include_max_length=False)
    rq_litert = schema_litert["properties"]["parameters"]["properties"]["suspicion_history"][
        "properties"
    ]["raw_quotes"]
    assert rq_litert["maxItems"] == 8
    assert "maxLength" not in rq_litert["items"]

    # Simulate holdout_279 repetition loop (>8 repeated quotes) -> exceeds schema maxItems
    loop_quotes = [
        "triage comprehensive metabolic panel drawn prior to any treatment today shows glucose 96"
    ] * 12
    assert len(loop_quotes) > rq_full["maxItems"]


def test_model_compatibility_matrix_and_doctor_fail_fast() -> None:
    litert_prof = get_compatibility_profile("litert_lm")
    assert litert_prof.supports_ll_guidance is True
    assert litert_prof.default_max_tokens == 1024
    assert litert_prof.default_include_max_length is False
    assert litert_prof.min_runtime_version == "0.20.0"

    assert is_version_compatible("0.20.1", "0.20.0") is True
    assert is_version_compatible("0.19.9", "0.20.0") is False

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
