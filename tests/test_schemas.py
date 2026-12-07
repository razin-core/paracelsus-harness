"""Tests for deterministic GBNF JSON Schema generation (T003)."""

from __future__ import annotations

import json

import pytest

from paracelsus_harness.calculators.registry import list_calculator_slugs
from paracelsus_harness.schemas import build_extraction_schema, serialize_schema


@pytest.mark.parametrize("slug", list_calculator_slugs())
def test_run_schema_excludes_eval_answer_and_field_kind(slug: str) -> None:
    schema = build_extraction_schema(slug, mode="run")
    raw = serialize_schema(schema)
    assert "field_kind" not in raw
    assert "start_offset" not in raw
    assert "end_offset" not in raw
    assert "z_model_calculated_answer" not in schema["properties"]
    assert list(schema["properties"].keys()) == ["extraction_notes", "parameters"]
    assert schema["required"] == ["extraction_notes", "parameters"]


@pytest.mark.parametrize("slug", list_calculator_slugs())
def test_eval_schema_key_order_is_lexicographically_stable(slug: str) -> None:
    schema = build_extraction_schema(slug, mode="eval")
    keys = list(schema["properties"].keys())
    assert keys == ["extraction_notes", "parameters", "z_model_calculated_answer"]
    assert keys == sorted(keys)
    assert schema["required"] == keys


def test_field_property_order_places_status_and_quote_first() -> None:
    schema = build_extraction_schema("heart_score", mode="eval")
    num_props = list(schema["$defs"]["NumericMeasurementField"]["properties"].keys())
    assert num_props == ["status", "raw_quote", "value", "unit"]

    params_props = schema["properties"]["parameters"]["properties"]
    crit_props = list(params_props["hypertension"]["properties"].keys())
    assert crit_props == ["status", "raw_quote", "value"]

    judg_props = list(schema["properties"]["parameters"]["properties"]["ecg"]["properties"].keys())
    assert judg_props == ["status", "raw_quotes", "rationale", "value"]


def test_schema_serialization_is_byte_deterministic() -> None:
    first = serialize_schema(build_extraction_schema("meld_na_2016", mode="eval"))
    second = serialize_schema(build_extraction_schema("meld_na_2016", mode="eval"))
    assert first == second
    assert json.loads(first)["properties"]["extraction_notes"]["maxLength"] == 360


def test_schema_without_max_length_strips_all_string_length_constraints() -> None:
    raw = serialize_schema(
        build_extraction_schema("heart_score", mode="eval", include_max_length=False)
    )
    assert "maxLength" not in raw
    assert "minLength" not in raw
