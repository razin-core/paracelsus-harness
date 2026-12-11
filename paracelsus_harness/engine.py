"""Core Paracelsus orchestration engine: Infer -> Verify -> Targeted Repair (K=2) -> ABSTAIN."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from paracelsus_harness import (
    GUARD_VERSION,
    PROMPT_VERSION,
    REGULATORY_DISCLAIMER,
)
from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.guards.pipeline import run_all_guards
from paracelsus_harness.models import (
    ClinicalFlag,
    EngineOutput,
    GuardResult,
    GuardViolation,
    MissingCriterionPolicy,
    ProvenanceMeta,
    ResultCompleteness,
    TemporalMode,
    TurnTrace,
)
from paracelsus_harness.prompts import (
    build_repair_feedback,
    build_system_prompt,
    build_user_prompt,
    compute_prefix_sha256,
)
from paracelsus_harness.schemas import SchemaMode, build_extraction_schema, serialize_schema

_TERMINAL_MISSING_CODES = frozenset(
    {
        "missing_required",
        "incomplete_criteria_strict",
        "population_mismatch_strict",
    }
)


def compute_input_hash(calculator_slug: str, patient_note: str) -> str:
    """Deterministic SHA-256 of calculator_id + Patient Note for ProvenanceMeta."""
    payload = f"{calculator_slug}\n{patient_note}".encode()
    return hashlib.sha256(payload).hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _parse_model_json(raw_text: str) -> tuple[bool, dict[str, Any] | None]:
    try:
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError):
        return False, None
    if not isinstance(parsed, dict):
        return False, None
    return True, parsed


def _extract_z_answer(parsed: dict[str, Any] | None, mode: SchemaMode) -> float | None:
    if mode != "eval" or parsed is None:
        return None
    raw_val = parsed.get("z_model_calculated_answer")
    if isinstance(raw_val, bool) or raw_val is None:
        return None
    if isinstance(raw_val, (int, float)):
        return float(raw_val)
    return None


def _invalid_json_guard_result(message: str) -> GuardResult:
    return GuardResult(
        status="REJECT_REPAIRABLE",
        passed=False,
        violations=[
            GuardViolation(
                gate="grounding_guard",
                field_name="__root__",
                code="invalid_json",
                message=message,
            )
        ],
    )


def _compute_completeness(
    *,
    outcome: str,
    unmentioned_fields: list[str],
    missing_criterion_policy: MissingCriterionPolicy,
) -> ResultCompleteness:
    if outcome != "ANSWERED":
        return "incomplete"
    if not unmentioned_fields:
        return "complete"
    if missing_criterion_policy == "benchmark_zero_fill":
        return "zero_filled"
    return "incomplete"


class ParacelsusEngine:
    """Deterministic clinical verification orchestrator over any ModelAdapter."""

    def __init__(
        self,
        adapter: ModelAdapter,
        *,
        model_id: str,
        max_repair_turns: int = 2,
        include_max_length: bool = True,
        gguf_sha256: str | None = None,
    ) -> None:
        if max_repair_turns < 0 or max_repair_turns > 5:
            raise ValueError("max_repair_turns must be between 0 and 5.")
        self.adapter = adapter
        self.model_id = model_id
        self.max_repair_turns = max_repair_turns
        self.include_max_length = include_max_length
        self.gguf_sha256 = gguf_sha256

    def run_case(
        self,
        *,
        case_id: str,
        calculator_id: str | int,
        patient_note: str,
        question: str | None = None,
        temporal_mode: TemporalMode = "admission_baseline",
        missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
        mode: SchemaMode = "run",
        max_tokens: int = 2048,
    ) -> EngineOutput:
        """Execute Turn 0 -> Verify -> Targeted Repair (K=2) -> ANSWERED / ABSTAIN."""
        spec = get_calculator_spec(calculator_id)
        schema = build_extraction_schema(
            spec.slug,
            mode=mode,
            include_max_length=self.include_max_length,
        )
        schema_json = serialize_schema(schema)
        system_prompt = build_system_prompt(spec.slug, temporal_mode=temporal_mode, mode=mode)
        prefix_sha = compute_prefix_sha256(system_prompt, schema_json)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_prompt(patient_note, question=question)},
        ]

        turns: list[TurnTrace] = []
        last_guard: GuardResult | None = None
        last_server_version: str | None = None
        turn0_z_answer: float | None = None
        prev_parameters: dict[str, Any] | None = None

        set_context_fn = getattr(self.adapter, "set_context", None)

        for turn_index in range(self.max_repair_turns + 1):
            if callable(set_context_fn):
                set_context_fn(case_id, turn_index)

            response = self.adapter.complete(
                messages,
                json_schema=schema,
                schema_name=spec.slug,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            if response.llama_server_version is not None:
                last_server_version = response.llama_server_version

            valid_json, parsed = _parse_model_json(response.raw_text)
            if turn_index == 0:
                turn0_z_answer = _extract_z_answer(parsed, mode)

            if not valid_json or parsed is None:
                guard_result = _invalid_json_guard_result(
                    "Model output is not a valid JSON object."
                )
            elif not isinstance(parsed.get("parameters"), dict):
                guard_result = _invalid_json_guard_result(
                    "Model JSON output is missing required object key 'parameters'."
                )
            else:
                guard_result = run_all_guards(
                    spec,
                    patient_note,
                    parsed["parameters"],
                    temporal_mode=temporal_mode,
                    missing_criterion_policy=missing_criterion_policy,
                )

            last_guard = guard_result

            # Early exit on confirmed missing required criterion at Turn >= 1
            is_confirmed_missing = (
                turn_index >= 1
                and guard_result.status == "ABSTAIN_MISSING"
                and bool(guard_result.violations)
                and all(v.code in _TERMINAL_MISSING_CODES for v in guard_result.violations)
            )
            current_parameters = (
                parsed.get("parameters")
                if isinstance(parsed, dict) and isinstance(parsed.get("parameters"), dict)
                else None
            )
            is_stalled_repeat = (
                turn_index >= 1
                and not guard_result.passed
                and current_parameters is not None
                and prev_parameters is not None
                and current_parameters == prev_parameters
            )

            feedback: str | None = None
            if (
                not guard_result.passed
                and not is_confirmed_missing
                and not is_stalled_repeat
                and turn_index < self.max_repair_turns
            ):
                feedback = build_repair_feedback(guard_result.violations)

            turns.append(
                TurnTrace(
                    turn_index=turn_index,
                    prompt_sha256_prefix=prefix_sha,
                    raw_response_text=response.raw_text,
                    valid_json=valid_json,
                    parsed_payload=parsed,
                    guard_result=guard_result,
                    repair_feedback_sent=feedback,
                    metrics=response.metrics,
                )
            )

            if guard_result.passed:
                calculated_answer, calc_flags = compute_calculator(
                    spec.slug, guard_result.normalized_params
                )
                all_flags: list[ClinicalFlag] = [*guard_result.clinical_flags, *calc_flags]
                completeness = _compute_completeness(
                    outcome="ANSWERED",
                    unmentioned_fields=guard_result.unmentioned_fields,
                    missing_criterion_policy=missing_criterion_policy,
                )
                return EngineOutput(
                    regulatory_disclaimer=REGULATORY_DISCLAIMER,
                    provenance=ProvenanceMeta(
                        model_id=self.model_id,
                        prompt_version=PROMPT_VERSION,
                        calculator_version=spec.version,
                        guard_version=GUARD_VERSION,
                        input_hash=compute_input_hash(spec.slug, patient_note),
                        llama_server_version=last_server_version,
                        gguf_sha256=self.gguf_sha256,
                        research_only=True,
                    ),
                    case_id=case_id,
                    calculator_id=spec.slug,
                    temporal_mode=temporal_mode,
                    missing_criterion_policy=missing_criterion_policy,
                    result_completeness=completeness,
                    outcome="ANSWERED",
                    calculated_answer=calculated_answer,
                    z_model_calculated_answer=turn0_z_answer,
                    unmentioned_fields=list(guard_result.unmentioned_fields),
                    clinical_flags=all_flags,
                    turns=turns,
                )

            if is_confirmed_missing or is_stalled_repeat or feedback is None:
                break

            prev_parameters = current_parameters
            messages.append({"role": "assistant", "content": response.raw_text})
            messages.append({"role": "user", "content": feedback})

        final_unmentioned = list(last_guard.unmentioned_fields) if last_guard else []
        final_flags = list(last_guard.clinical_flags) if last_guard else []
        return EngineOutput(
            regulatory_disclaimer=REGULATORY_DISCLAIMER,
            provenance=ProvenanceMeta(
                model_id=self.model_id,
                prompt_version=PROMPT_VERSION,
                calculator_version=spec.version,
                guard_version=GUARD_VERSION,
                input_hash=compute_input_hash(spec.slug, patient_note),
                llama_server_version=last_server_version,
                gguf_sha256=self.gguf_sha256,
                research_only=True,
            ),
            case_id=case_id,
            calculator_id=spec.slug,
            temporal_mode=temporal_mode,
            missing_criterion_policy=missing_criterion_policy,
            result_completeness="incomplete",
            outcome="ABSTAIN",
            calculated_answer=None,
            z_model_calculated_answer=turn0_z_answer,
            unmentioned_fields=final_unmentioned,
            clinical_flags=final_flags,
            turns=turns,
        )


def append_trace_jsonl(output: EngineOutput, path: Path) -> None:
    """Append a single EngineOutput JSON line with flush + fsync for crash safety."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = output.model_dump_json() + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
