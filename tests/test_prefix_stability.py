"""Byte-for-byte KV-cache prefix stability tests across all 12 Tier-1 calculators."""

from __future__ import annotations

import pytest

from paracelsus_harness.calculators.registry import list_calculator_slugs
from paracelsus_harness.prompts import (
    build_m0_prompt,
    build_system_prompt,
    compute_prefix_sha256,
)
from paracelsus_harness.schemas import build_extraction_schema, serialize_schema


@pytest.mark.parametrize("slug", list_calculator_slugs())
def test_prefix_stability_100_calls_all_12_calculators(slug: str) -> None:
    baseline_prompt = build_system_prompt(slug, temporal_mode="admission_baseline", mode="eval")
    baseline_schema = serialize_schema(build_extraction_schema(slug, mode="eval"))
    baseline_sha = compute_prefix_sha256(baseline_prompt, baseline_schema)

    assert "160 cm (5 ft 3 in)" in baseline_prompt

    for _ in range(100):
        prompt = build_system_prompt(slug, temporal_mode="admission_baseline", mode="eval")
        schema = serialize_schema(build_extraction_schema(slug, mode="eval"))
        sha = compute_prefix_sha256(prompt, schema)
        assert prompt == baseline_prompt
        assert schema == baseline_schema
        assert sha == baseline_sha


def test_prefix_differs_between_run_and_eval_modes() -> None:
    slug = "corrected_calcium"
    sha_run = compute_prefix_sha256(
        build_system_prompt(slug, mode="run"),
        serialize_schema(build_extraction_schema(slug, mode="run")),
    )
    sha_eval = compute_prefix_sha256(
        build_system_prompt(slug, mode="eval"),
        serialize_schema(build_extraction_schema(slug, mode="eval")),
    )
    assert sha_run != sha_eval


def test_m0_prompt_includes_answer_format_instruction() -> None:
    prompt = build_m0_prompt("bmi", "Patient weight 70 kg, height 175 cm.")
    assert "Answer: <number>" in prompt
    assert "Patient weight 70 kg, height 175 cm." in prompt
