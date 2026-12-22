"""Deterministic GBNF-compatible JSON Schema generator for Paracelsus."""

from __future__ import annotations

import json
from typing import Any, Literal

from paracelsus_harness.calculators.registry import FieldPolicy, get_calculator_spec

SchemaMode = Literal["run", "eval"]


def _numeric_field_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "raw_quote", "value", "unit"],
        "properties": {
            "status": {
                "type": "string",
                "enum": ["present", "not_mentioned", "conflicting"],
            },
            "raw_quote": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
            "value": {
                "anyOf": [{"type": "number"}, {"type": "null"}],
            },
            "unit": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
        },
    }


def _value_schema(policy: FieldPolicy) -> dict[str, Any]:
    if policy.value_type == "bool":
        return {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
    if policy.value_type == "enum" and policy.enum_values is not None:
        return {
            "anyOf": [
                {"type": "string", "enum": list(policy.enum_values)},
                {"type": "null"},
            ]
        }
    return {"anyOf": [{"type": "number"}, {"type": "null"}]}


def _criterion_field_schema(policy: FieldPolicy) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "raw_quote", "value"],
        "properties": {
            "status": {
                "type": "string",
                "enum": ["present", "absent", "not_mentioned", "conflicting"],
            },
            "raw_quote": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
            "value": _value_schema(policy),
        },
    }


_RAW_QUOTES_MAX_ITEMS = 8
_RAW_QUOTES_ITEM_MAX_LENGTH = 300


def _judgment_field_schema(
    policy: FieldPolicy, *, include_max_length: bool = True
) -> dict[str, Any]:
    rationale_schema: dict[str, Any] = {"type": "string"}
    raw_quote_item_schema: dict[str, Any] = {"type": "string"}
    if include_max_length:
        rationale_schema["maxLength"] = 200
        raw_quote_item_schema["maxLength"] = _RAW_QUOTES_ITEM_MAX_LENGTH
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "raw_quotes", "rationale", "value"],
        "properties": {
            "status": {
                "type": "string",
                "enum": ["present", "absent", "not_mentioned", "conflicting"],
            },
            "raw_quotes": {
                "type": "array",
                "maxItems": _RAW_QUOTES_MAX_ITEMS,
                "items": raw_quote_item_schema,
            },
            "rationale": rationale_schema,
            "value": _value_schema(policy),
        },
    }


def build_extraction_schema(
    calculator_id: str | int,
    *,
    mode: SchemaMode = "run",
    include_max_length: bool = True,
) -> dict[str, Any]:
    """Build deterministic GBNF-compatible JSON Schema for a calculator.

    Guarantees:
    - No internal `field_kind` tag in LLM output schema.
    - No character offset fields (`start_offset`/`end_offset`).
    - Root key order is strictly:
      1. `extraction_notes`
      2. `parameters`
      3. `z_model_calculated_answer` (ONLY in `mode="eval"`, lexicographically last).
    """
    spec = get_calculator_spec(calculator_id)

    defs: dict[str, Any] = {}
    param_properties: dict[str, Any] = {}
    param_required: list[str] = []

    has_numeric = any(f.field_kind == "numeric_measurement" for f in spec.fields)
    if has_numeric:
        defs["NumericMeasurementField"] = _numeric_field_schema()

    for policy in spec.fields:
        param_required.append(policy.name)
        if policy.field_kind == "numeric_measurement":
            param_properties[policy.name] = {"$ref": "#/$defs/NumericMeasurementField"}
        elif policy.field_kind == "clinical_criterion":
            param_properties[policy.name] = _criterion_field_schema(policy)
        elif policy.field_kind == "clinical_judgment":
            param_properties[policy.name] = _judgment_field_schema(
                policy, include_max_length=include_max_length
            )
        else:
            raise ValueError(f"Unsupported field_kind: {policy.field_kind}")

    notes_schema: dict[str, Any] = {"type": "string"}
    if include_max_length:
        notes_schema["minLength"] = 1
        notes_schema["maxLength"] = 360

    root_properties: dict[str, Any] = {
        "extraction_notes": notes_schema,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": param_required,
            "properties": param_properties,
        },
    }
    root_required: list[str] = ["extraction_notes", "parameters"]

    if mode == "eval":
        root_properties["z_model_calculated_answer"] = {
            "anyOf": [{"type": "number"}, {"type": "null"}],
        }
        root_required.append("z_model_calculated_answer")

    schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": root_required,
        "properties": root_properties,
    }
    if defs:
        schema["$defs"] = defs
    return schema


def serialize_schema(schema: dict[str, Any]) -> str:
    """Serialize schema preserving exact key declaration order for KV-prefix stability."""
    return json.dumps(schema, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
