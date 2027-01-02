"""Frozen CI JSON Schema snapshot & backward-compatibility tests for EngineOutput (PR #52)."""

from __future__ import annotations

import json
from typing import get_args

from paracelsus_harness.models import (
    AbstainReason,
    EngineOutput,
    GuardResult,
    PartialReason,
    ProvenanceMeta,
    ResolutionReason,
    TurnMetrics,
    TurnTrace,
)
from paracelsus_harness.specs import get_spec_resource


def test_engine_output_schema_matches_frozen_snapshot() -> None:
    snapshot_res = get_spec_resource("engine_output.schema.json")
    assert snapshot_res.is_file(), (
        "Missing frozen schema snapshot paracelsus_harness/specs/engine_output.schema.json"
    )
    raw_text = snapshot_res.read_text(encoding="utf-8")
    expected = json.loads(raw_text)
    actual = EngineOutput.model_json_schema()
    assert actual == expected, (
        "EngineOutput JSON Schema drifted from paracelsus_harness/specs/engine_output.schema.json. "
        "If this contract change is intentional, review backward compatibility and regenerate "
        "paracelsus_harness/specs/engine_output.schema.json."
    )
    canonical_text = json.dumps(actual, indent=2, sort_keys=True) + "\n"
    assert raw_text == canonical_text, (
        "paracelsus_harness/specs/engine_output.schema.json must be serialized with "
        "json.dumps(schema, indent=2, sort_keys=True) + '\\n' to prevent noisy key-order diffs."
    )


def test_frozen_schema_contains_pr52_contract_fields_and_enums() -> None:
    schema = json.loads(
        get_spec_resource("engine_output.schema.json").read_text(encoding="utf-8")
    )
    props = schema["properties"]
    for key in (
        "partial_reasons",
        "abstain_reasons",
        "decision_sensitive_fields",
        "derived_parameters",
        "derivation_conflicts",
        "multi_value_conflicts",
    ):
        assert key in props, f"Missing contract property {key!r} in schema"

    partial_enum = set(props["partial_reasons"]["items"]["enum"])
    abstain_enum = set(props["abstain_reasons"]["items"]["enum"])
    assert partial_enum == set(get_args(PartialReason))
    assert abstain_enum == set(get_args(AbstainReason))

    assert "MultiValueConflict" in schema["$defs"]
    assert "MultiValueCandidate" in schema["$defs"]
    mv_props = schema["$defs"]["MultiValueConflict"]["properties"]
    res_reason_anyof = mv_props["resolution_reason"]["anyOf"]
    res_enum = {
        val
        for branch in res_reason_anyof
        if isinstance(branch, dict) and "enum" in branch
        for val in branch["enum"]
    }
    assert res_enum == set(get_args(ResolutionReason))

    prov_props = schema["$defs"]["ProvenanceMeta"]["properties"]
    assert "derivation_rules_sha256" in prov_props
    param_src_enum = set(props["parameter_provenance"]["additionalProperties"]["enum"])
    assert "derived" in param_src_enum


def test_engine_output_deserializes_legacy_payload_without_pr52_fields() -> None:
    legacy = {
        "provenance": ProvenanceMeta(
            model_id="medgemma-2-e4b",
            prompt_version="0.2.0",
            calculator_version="0.1.0",
            guard_version="0.3.8",
            input_hash="a" * 64,
        ).model_dump(mode="json"),
        "case_id": "legacy_001",
        "calculator_id": "map",
        "temporal_mode": "admission_baseline",
        "outcome": "ANSWERED",
        "calculated_answer": 93.33,
        "turns": [
            TurnTrace(
                turn_index=0,
                prompt_sha256_prefix="b" * 64,
                raw_response_text="{}",
                valid_json=True,
                guard_result=GuardResult(status="PASS", passed=True),
                metrics=TurnMetrics(
                    prompt_tokens=10,
                    completion_tokens=10,
                    prefill_ms=1.0,
                    decode_ms=1.0,
                    total_latency_ms=2.0,
                    decode_tok_s=10.0,
                ),
            ).model_dump(mode="json")
        ],
    }
    parsed = EngineOutput.model_validate(legacy)
    assert parsed.partial_reasons == []
    assert parsed.abstain_reasons == []
    assert parsed.decision_sensitive_fields == []
    assert parsed.derived_parameters == []
    assert parsed.derivation_conflicts == []
    assert parsed.multi_value_conflicts == []
    assert parsed.provenance.derivation_rules_sha256 is None
