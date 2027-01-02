"""FastAPI backend for the Paracelsus Evidence Workbench UI (Replay + Live Modes)."""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import inspect
import ipaddress
import json
import logging
import math
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from paracelsus_harness import (
    CALCULATOR_VERSION,
    GUARD_VERSION,
    PROMPT_VERSION,
    REGULATORY_DISCLAIMER,
    __version__,
)
from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.litert_lm import (
    DEFAULT_LITERT_MAX_NUM_TOKENS,
    MAX_LITERT_MAX_NUM_TOKENS,
    MIN_LITERT_MAX_NUM_TOKENS,
    LiteRTAdapter,
    resolve_litert_max_num_tokens,
)
from paracelsus_harness.adapters.openai_compat import (
    OpenAICompatibleAdapter,
    resolve_backend_profile,
    resolve_http_timeout_sec,
)
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.bundles import (
    CANONICAL_SCALAR_CONCEPTS,
    CLINICAL_BUNDLES,
    MAX_BUNDLE_CALCULATORS,
    BundleRunRecord,
    CanonicalScalarConcept,
    ClinicalBundlePreset,
    CrossCardScalarConflict,
    FollowUpChecklistItem,
    InMemoryBundleStore,
    SharedEntityCache,
    SharedMissingScalarItem,
    apply_bundle_derivations,
    build_bundle_follow_up,
    detect_cross_card_scalar_conflicts,
    resolve_bundle_calculators,
    resume_bundle_with_operator_inputs,
)
from paracelsus_harness.calculators.registry import CALCULATOR_SPECS, get_calculator_spec
from paracelsus_harness.compatibility import get_compatibility_profile
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.eval.external_ood import load_external_ood_cohort
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.export import ExportFormat, ExportLanguage, render_clinical_summary
from paracelsus_harness.models import (
    AnswerBounds,
    ClinicalFlag,
    EngineOutput,
    GuardViolation,
    OutcomeType,
    ParameterSource,
    TemporalMode,
    TurnTrace,
    VerifiedEvidenceSpan,
)
from paracelsus_harness.ui.commentary import (
    CommentaryRequest,
    CommentaryStreamEvent,
    build_commentary_payload,
    build_litert_commentary_inputs,
    stream_litert_commentary_events,
    stream_openai_commentary_events,
)
from paracelsus_harness.ui.replay_store import (
    LIVE_SESSIONS_RUN_ID,
    ReplayStore,
    StoredCase,
    StoredRun,
    extract_final_spans_and_diagnostics,
    get_analyte_accepted_units,
    get_calculator_domains,
)
from paracelsus_harness.ui.source_inspector import (
    CalculatorSourceResponse,
    get_calculator_source_payload,
)
from paracelsus_harness.ui.suggest import suggest_calculators

_DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
    "http://127.0.0.1:8080",
    "http://localhost:8080",
]

_DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = (
    "127.0.0.1",
    "localhost",
    "[::1]",
    "testserver",
)


def _resolve_allowed_hosts(extra_hosts: list[str] | None = None) -> list[str]:
    hosts: list[str] = list(_DEFAULT_ALLOWED_HOSTS)
    env_hosts = os.environ.get("PARACELSUS_UI_ALLOWED_HOSTS", "")
    candidates: list[str] = []
    if extra_hosts:
        candidates.extend(extra_hosts)
    if env_hosts.strip():
        candidates.extend(part.strip() for part in env_hosts.split(","))
    for raw in candidates:
        cleaned = raw.strip()
        if not cleaned or cleaned in {"0.0.0.0", "::", "[::]"}:
            continue
        if ":" in cleaned and not cleaned.startswith("["):
            cleaned = f"[{cleaned}]"
        if cleaned not in hosts:
            hosts.append(cleaned)
    return hosts


def _verify_post_origin(request: Request, allowed_hostnames: frozenset[str]) -> None:
    """Reject cross-site POST requests whose Origin host is not in allowed_hosts (S-12)."""
    origin = request.headers.get("origin")
    if not origin:
        return
    if "*" in allowed_hostnames:
        return
    parsed = urlparse(origin.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid Origin header.",
        )
    host = parsed.hostname.strip("[]").lower()
    if host not in allowed_hostnames:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Origin host {host!r} is not allowed.",
        )


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    paracelsus_version: str
    guard_version: str
    calculator_version: str
    prompt_version: str
    regulatory_disclaimer: str
    calculators_count: int
    available_runs: list[str]
    litert_default_max_num_tokens: int = DEFAULT_LITERT_MAX_NUM_TOKENS


class CalculatorFieldInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    field_kind: str
    value_type: str
    description: str
    analyte_id: str | None = None
    canonical_unit: str | None = None
    accepted_units: list[str] = Field(default_factory=list)
    enum_values: list[str] | None = None
    allow_not_mentioned: bool = False
    strict_abstain_if_missing: bool = False


class CalculatorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str
    medcalc_id: int
    display_name: str
    domain: str
    category: str
    version: str
    adult_validated: bool
    superseded_by: str | None = None
    fields: list[CalculatorFieldInfo]


class CalculatorsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    calculators: list[CalculatorInfo]


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    label: str
    source_dir: str
    is_synthetic_demo: bool
    deletable: bool = False
    model_id: str
    missing_criterion_policy: str
    n_cases: int
    n_answered: int
    n_partial: int
    n_abstain: int
    n_errors: int
    n_repaired: int
    n_warnings: int


class RunsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    runs: list[RunSummary]


class CaseListItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    calculator_id: str
    outcome: OutcomeType
    result_completeness: str
    inferred_mode: str
    n_turns: int
    was_repaired: bool
    has_warnings: bool
    has_error: bool
    is_correct: bool | None = None
    calculated_answer: float | int | None = None
    provisional_answer: float | int | None = None
    answer_bounds: AnswerBounds | None = None
    ground_truth: float | None = None
    unmentioned_count: int = 0
    violations_count: int = 0


class CaseListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    total: int
    items: list[CaseListItem]


EffectiveCriterionStatus = Literal["present", "absent", "not_mentioned"]


def _compute_effective_criterion_status(
    output: EngineOutput,
) -> dict[str, EffectiveCriterionStatus]:
    """Compute effective per-field criterion status from accepted final state only.

    Never pulls rejected Gate 1 turn statuses into the effective status and preserves
    earlier extracted statuses (e.g. ``absent``) across subsequent ``[operator_resume]`` turns.
    """
    last_guard = output.turns[-1].guard_result if output.turns else None
    final_norm_params = dict(last_guard.normalized_params) if last_guard is not None else {}
    final_unmentioned = set(output.unmentioned_fields)
    provenance = dict(output.parameter_provenance)
    final_violation_fields: set[str] = (
        {v.field_name for v in last_guard.violations} if last_guard is not None else set()
    )

    accepted_turn_status: dict[str, EffectiveCriterionStatus] = {}
    for turn in output.turns:
        if turn.raw_response_text == "[operator_resume]":
            continue
        payload = turn.parsed_payload
        if not isinstance(payload, dict):
            continue
        raw_params = payload.get("parameters")
        if not isinstance(raw_params, dict):
            continue

        turn_violations: set[str] = set()
        for v in turn.guard_result.violations:
            turn_violations.add(v.field_name)
            for rf in v.related_fields:
                turn_violations.add(rf)

        turn_norm = turn.guard_result.normalized_params
        turn_unmentioned = set(turn.guard_result.unmentioned_fields)
        for field_name, raw_entry in raw_params.items():
            if field_name in turn_violations or not isinstance(raw_entry, dict):
                continue
            raw_status = raw_entry.get("status")
            if raw_status not in ("present", "absent", "not_mentioned"):
                continue
            if field_name not in turn_norm and field_name not in turn_unmentioned:
                continue
            if turn.frozen_field_overwrites_blocked > 0 and field_name in accepted_turn_status:
                continue
            accepted_turn_status[field_name] = raw_status

    effective: dict[str, EffectiveCriterionStatus] = {}
    all_fields = set(final_norm_params) | final_unmentioned | set(provenance)
    for field_name in sorted(all_fields):
        prov = provenance.get(field_name)
        if prov == "operator_supplied":
            if field_name in final_norm_params:
                val = final_norm_params[field_name]
                effective[field_name] = (
                    ("present" if val else "absent") if isinstance(val, bool) else "present"
                )
            continue

        if field_name in final_unmentioned or prov == "default_zero_fill":
            effective[field_name] = "not_mentioned"
            continue

        if field_name in final_violation_fields:
            continue

        if field_name in final_norm_params:
            val = final_norm_params[field_name]
            if isinstance(val, bool):
                effective[field_name] = "present" if val else "absent"
            else:
                turn_st = accepted_turn_status.get(field_name)
                effective[field_name] = turn_st if turn_st in ("present", "absent") else "present"

    return effective


class CaseDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    case_id: str
    calculator_id: str
    patient_note: str
    note_available: bool
    question: str | None = None
    inferred_mode: str
    outcome: OutcomeType
    result_completeness: str
    missing_criterion_policy: str
    temporal_mode: str
    temporal_resolution: str
    calculated_answer: float | int | None = None
    provisional_answer: float | int | None = None
    answer_bounds: AnswerBounds | None = None
    z_model_calculated_answer: float | None = None
    direct_model_answer: float | int | None = None
    terminal_error_code: str | None = None
    ground_truth: float | None = None
    lower_limit: float | None = None
    upper_limit: float | None = None
    is_correct: bool | None = None
    unmentioned_fields: list[str] = Field(default_factory=list)
    decision_sensitive_fields: list[str] = Field(default_factory=list)
    cache_reused: bool = False
    parameter_provenance: dict[str, ParameterSource] = Field(default_factory=dict)
    effective_criterion_status: dict[str, EffectiveCriterionStatus] = Field(default_factory=dict)
    normalized_params: dict[str, float | int | bool | str] = Field(default_factory=dict)
    verified_spans: list[VerifiedEvidenceSpan] = Field(default_factory=list)
    violations: list[GuardViolation] = Field(default_factory=list)
    warnings: list[ClinicalFlag] = Field(default_factory=list)
    turns: list[TurnTrace] = Field(default_factory=list)
    output: EngineOutput


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed.")


def _assert_finite_json_values(obj: Any) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float value ({obj!r}) is not allowed.")
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_finite_json_values(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_finite_json_values(v)


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    run_id: str | None = None
    case_id: str | None = None
    previous_output: EngineOutput | None = None
    operator_inputs: dict[str, Any] = Field(min_length=1)
    allow_overwrite_grounded: bool = False
    assume_canonical_units: bool = False

    @field_validator("operator_inputs")
    @classmethod
    def _reject_non_finite_operator_inputs(cls, value: dict[str, Any]) -> dict[str, Any]:
        _assert_finite_json_values(value)
        return value


class ResumeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: OutcomeType
    result_completeness: str
    calculated_answer: float | int | None = None
    provisional_answer: float | int | None = None
    answer_bounds: AnswerBounds | None = None
    unmentioned_fields: list[str] = Field(default_factory=list)
    decision_sensitive_fields: list[str] = Field(default_factory=list)
    parameter_provenance: dict[str, ParameterSource] = Field(default_factory=dict)
    effective_criterion_status: dict[str, EffectiveCriterionStatus] = Field(default_factory=dict)
    normalized_params: dict[str, float | int | bool | str] = Field(default_factory=dict)
    verified_spans: list[VerifiedEvidenceSpan] = Field(default_factory=list)
    violations: list[GuardViolation] = Field(default_factory=list)
    warnings: list[ClinicalFlag] = Field(default_factory=list)
    turns: list[TurnTrace] = Field(default_factory=list)
    is_correct: bool | None = None
    output: EngineOutput


LiveBackendName = Literal["openai_compat", "litert"]
LivePresetName = Literal["safety", "coverage"]


class LocalModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    filename: str
    path: str
    format: Literal["litertlm", "gguf"]
    size_mb: float


class LiveSamplePreset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    calculator_id: str
    cohort_slice: str
    label: str
    patient_note: str


class LiveStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_endpoint_url: str
    llama_server_reachable: bool
    llama_server_status: str
    litert_lm_available: bool
    litert_default_max_num_tokens: int = DEFAULT_LITERT_MAX_NUM_TOKENS
    local_models: list[LocalModelInfo] = Field(default_factory=list)
    allow_remote_endpoints: bool = False
    sample_presets: list[LiveSamplePreset] = Field(default_factory=list)


class LiveRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_note: str = Field(min_length=1, max_length=20_000)
    calculator_id: str = Field(min_length=1)
    backend: LiveBackendName = "openai_compat"
    preset: LivePresetName = "coverage"
    abstain_on_incomplete: bool = False
    endpoint_url: str | None = None
    model_id: str | None = None
    litert_model_path: str | None = None
    litert_device: Literal["cpu", "gpu", "npu"] = "cpu"
    litert_max_num_tokens: int | None = Field(
        default=None,
        ge=MIN_LITERT_MAX_NUM_TOKENS,
        le=MAX_LITERT_MAX_NUM_TOKENS,
    )
    temporal_mode: TemporalMode = "admission_baseline"


class LiveSuggestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_note: str = Field(max_length=20_000)


class LiveSuggestionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calculator_id: str
    display_name: str
    matched_fields: list[str]
    matched_count: int
    total_required: int
    all_required_matched: bool
    specific_matched_count: int


class LiveSuggestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suggestions: list[LiveSuggestionItem] = Field(default_factory=list)
    auto_select_id: str | None = None


class SaveLiveSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1, max_length=80)
    patient_note: str = Field(min_length=1, max_length=20_000)
    output: EngineOutput


class DeleteLiveSessionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deleted: bool
    run_id: str
    case_id: str


class BundlesCatalogResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundles: list[ClinicalBundlePreset]
    scalar_concepts: list[CanonicalScalarConcept]
    max_calculators: int


class BundleStreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_note: str = Field(min_length=1, max_length=20_000)
    bundle_id: str | None = None
    calculator_ids: list[str] | None = None
    backend: LiveBackendName = "openai_compat"
    preset: LivePresetName = "coverage"
    abstain_on_incomplete: bool = False
    endpoint_url: str | None = None
    model_id: str | None = None
    litert_model_path: str | None = None
    litert_device: Literal["cpu", "gpu", "npu"] = "cpu"
    litert_max_num_tokens: int | None = Field(
        default=None,
        ge=MIN_LITERT_MAX_NUM_TOKENS,
        le=MAX_LITERT_MAX_NUM_TOKENS,
    )
    temporal_mode: TemporalMode = "admission_baseline"


class BundleResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bundle_run_id: str = Field(min_length=1, max_length=80)
    shared_scalar_inputs: dict[str, Any] = Field(default_factory=dict)
    per_calc_inputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    allow_overwrite_grounded: bool = False

    @field_validator("shared_scalar_inputs", "per_calc_inputs")
    @classmethod
    def _reject_non_finite_bundle_inputs(cls, value: dict[str, Any]) -> dict[str, Any]:
        _assert_finite_json_values(value)
        return value


class BundleResumeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundle_run_id: str
    bundle_id: str
    cards: list[CaseDetailResponse]
    conflicts: list[CrossCardScalarConflict] = Field(default_factory=list)
    shared_missing_scalars: list[SharedMissingScalarItem] = Field(default_factory=list)
    follow_up_checklist: list[FollowUpChecklistItem] = Field(default_factory=list)


class ExportSummaryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundle_run_id: str | None = Field(default=None, max_length=80)
    case_outputs: list[EngineOutput] | None = None
    format: ExportFormat = "markdown"
    language: ExportLanguage = "en"
    redact: bool = False
    include_unverified_notes: bool = False
    unverified_notes: str | None = Field(default=None, max_length=20_000)
    patient_note: str | None = Field(default=None, max_length=20_000)


class ExportSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: ExportFormat
    language: ExportLanguage
    redacted: bool
    include_unverified_notes: bool
    filename: str
    content: str


DEFAULT_LITERT_CACHE_SIZE = 1
LITERT_CACHE_SIZE_ENV_VAR = "PARACELSUS_LITERT_CACHE_SIZE"


def resolve_litert_cache_size(explicit: int | None = None) -> int:
    """Resolve LiteRT engine cache capacity (default 1, clamped to [1, 8])."""
    if explicit is not None:
        return max(1, min(8, int(explicit)))
    raw = os.environ.get(LITERT_CACHE_SIZE_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_LITERT_CACHE_SIZE
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_LITERT_CACHE_SIZE
    return max(1, min(8, parsed))


_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
logger = logging.getLogger(__name__)


def _resolve_ui_compute_model_sha256() -> bool:
    """Whether interactive Live UI LiteRT cache computes full model SHA-256.

    Defaults to ``False`` to avoid a ~39 s blocking hash over ~4.4 GB ``.litertlm``
    archives on cold start; set ``PARACELSUS_UI_COMPUTE_MODEL_SHA256=1`` (or
    ``true``/``yes``/``on``) to opt back into full SHA-256 hashing.
    """
    raw = os.environ.get("PARACELSUS_UI_COMPUTE_MODEL_SHA256", "").strip().lower()
    return raw in _TRUTHY_ENV_VALUES


class LiteRTEngineBusyError(RuntimeError):
    """Raised when a cached LiteRT-LM Engine lock cannot be acquired within timeout."""


@dataclass
class _CachedLiteRTEntry:
    adapter: ModelAdapter
    engine_lock: threading.Lock
    closed: bool = False


class _LiteRTAdapterCache:
    """Thread-safe LRU cache for in-process LiteRTAdapter instances.

    Keyed by ``(model_path, device, effective_max_num_tokens)`` with default
    ``max_entries=1`` so switching models or KV-cache budgets evicts and closes
    the previous ``Engine`` (strictly under ``old_entry.engine_lock`` + ``gc.collect()``)
    BEFORE allocating the new ``Engine`` (preventing OpenCL OOM and C++ crashes).
    """

    def __init__(
        self,
        builder: Callable[..., ModelAdapter] | None = None,
        *,
        max_entries: int | None = None,
    ) -> None:
        self._map_lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str, int], _CachedLiteRTEntry] = OrderedDict()
        self._builder = builder
        self._max_entries = resolve_litert_cache_size(max_entries)

    def _invoke_builder(
        self,
        model_path: str,
        device: Literal["cpu", "gpu", "npu"],
        effective_max_num_tokens: int,
    ) -> ModelAdapter:
        if self._builder is None:
            compute_sha256 = _resolve_ui_compute_model_sha256()
            try:
                st = os.stat(model_path)
                logger.info(
                    "Initializing LiteRTAdapter cache entry: model=%s device=%s "
                    "max_num_tokens=%d compute_sha256=%s size_bytes=%d mtime_ns=%d",
                    Path(model_path).name,
                    device,
                    effective_max_num_tokens,
                    compute_sha256,
                    st.st_size,
                    st.st_mtime_ns,
                )
            except OSError:
                logger.info(
                    "Initializing LiteRTAdapter cache entry: model=%s device=%s "
                    "max_num_tokens=%d compute_sha256=%s",
                    Path(model_path).name,
                    device,
                    effective_max_num_tokens,
                    compute_sha256,
                )
            return LiteRTAdapter(
                model_path=model_path,
                backend=device,
                max_num_tokens=effective_max_num_tokens,
                compute_sha256=compute_sha256,
            )
        try:
            sig = inspect.signature(self._builder)
            positional_params = [
                p
                for p in sig.parameters.values()
                if p.kind
                in {
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                }
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
            )
            if has_varargs or len(positional_params) >= 3:
                return self._builder(model_path, device, effective_max_num_tokens)
        except (TypeError, ValueError):
            pass
        return self._builder(model_path, device)

    def _get_or_create_entry(
        self,
        model_path: str,
        device: Literal["cpu", "gpu", "npu"],
        *,
        max_num_tokens: int | None = None,
        busy_timeout_sec: float = 2.0,
    ) -> _CachedLiteRTEntry:
        effective_max = resolve_litert_max_num_tokens(max_num_tokens)
        key = (model_path, device, effective_max)
        with self._map_lock:
            entry = self._cache.get(key)
            if entry is not None and not entry.closed:
                self._cache.move_to_end(key)
                return entry

            # Safe eviction strictly BEFORE allocating a new Engine (OpenCL/RAM protection)
            while len(self._cache) >= self._max_entries:
                old_key, old_entry = next(iter(self._cache.items()))
                acquired = old_entry.engine_lock.acquire(
                    timeout=max(0.0, float(busy_timeout_sec))
                )
                if not acquired:
                    raise LiteRTEngineBusyError(
                        "Local LiteRT-LM engine is currently busy with another request; "
                        "cannot switch model or KV-cache budget until it finishes."
                    )
                try:
                    old_entry.closed = True
                    close_fn = getattr(old_entry.adapter, "close", None)
                    if callable(close_fn):
                        with suppress(Exception):
                            close_fn()
                    self._cache.pop(old_key, None)
                finally:
                    old_entry.engine_lock.release()
                del old_entry
                gc.collect()

            adapter = self._invoke_builder(model_path, device, effective_max)
            entry = _CachedLiteRTEntry(adapter=adapter, engine_lock=threading.Lock())
            self._cache[key] = entry
            return entry

    @contextmanager
    def acquire(
        self,
        model_path: str,
        device: Literal["cpu", "gpu", "npu"],
        *,
        max_num_tokens: int | None = None,
        timeout_sec: float = 2.0,
    ) -> Iterator[ModelAdapter]:
        while True:
            entry = self._get_or_create_entry(
                model_path,
                device,
                max_num_tokens=max_num_tokens,
                busy_timeout_sec=timeout_sec,
            )
            acquired = entry.engine_lock.acquire(timeout=max(0.0, float(timeout_sec)))
            if not acquired:
                raise LiteRTEngineBusyError(
                    "Local LiteRT-LM engine is currently busy with another request."
                )
            if entry.closed:
                entry.engine_lock.release()
                continue
            try:
                yield entry.adapter
            finally:
                entry.engine_lock.release()
            return

    def acquire_locked_for_stream(
        self,
        model_path: str,
        device: Literal["cpu", "gpu", "npu"],
        *,
        max_num_tokens: int | None = None,
        timeout_sec: float = 2.0,
    ) -> tuple[ModelAdapter, threading.Lock]:
        """Acquire a cached adapter's ``engine_lock`` with bounded timeout for Plane 2 SSE.

        Caller owns the acquired ``engine_lock`` upon return and MUST release it strictly
        after closing the active Conversation.
        """
        while True:
            entry = self._get_or_create_entry(
                model_path,
                device,
                max_num_tokens=max_num_tokens,
                busy_timeout_sec=timeout_sec,
            )
            acquired = entry.engine_lock.acquire(timeout=max(0.0, float(timeout_sec)))
            if not acquired:
                raise LiteRTEngineBusyError(
                    "Local LiteRT-LM engine is currently busy with another request."
                )
            if entry.closed:
                entry.engine_lock.release()
                continue
            return entry.adapter, entry.engine_lock

    def close_all(self) -> None:
        """Close all cached LiteRT adapters after acquiring each per-engine lock."""
        with self._map_lock:
            entries = list(self._cache.values())
            self._cache.clear()
        for entry in entries:
            entry.engine_lock.acquire()
            try:
                entry.closed = True
                close_fn = getattr(entry.adapter, "close", None)
                if callable(close_fn):
                    with suppress(Exception):
                        close_fn()
            finally:
                entry.engine_lock.release()
        entries.clear()
        gc.collect()


def _resolve_and_validate_litert_model_path(raw_path: str | None) -> Path:
    """Validate local `.litertlm` model path consistently across Plane 1 and Plane 2."""
    if raw_path is None or not raw_path.strip():
        raise HTTPException(
            status_code=400,
            detail="Provide 'litert_model_path' pointing to a local .litertlm model file.",
        )
    cleaned = raw_path.strip()
    if "\x00" in cleaned:
        raise HTTPException(
            status_code=400,
            detail="Invalid 'litert_model_path': null byte is disallowed.",
        )
    raw_obj = Path(cleaned)
    if ".." in raw_obj.parts:
        raise HTTPException(
            status_code=400,
            detail="Invalid 'litert_model_path': path traversal ('..') is disallowed.",
        )
    model_file = raw_obj.expanduser().resolve()
    if model_file.suffix.lower() != ".litertlm":
        raise HTTPException(
            status_code=400,
            detail=(
                f"LiteRT model file must have '.litertlm' extension, got: {model_file.name!r}"
            ),
        )
    if not model_file.is_file():
        raise HTTPException(
            status_code=400,
            detail=f"LiteRT model file not found: {str(model_file)!r}",
        )
    return model_file


LiveAdapterFactory = Callable[[LiveRunRequest, str, str], AbstractContextManager[ModelAdapter]]
CommentaryStreamFactory = Callable[
    [str, dict[str, Any]],
    AsyncIterator[CommentaryStreamEvent],
]

_SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}
_SSE_KEEPALIVE = ": keepalive\n\n"
_DEFAULT_SSE_KEEPALIVE_SEC = 10.0


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _output_to_live_case_detail(
    out: EngineOutput,
    *,
    patient_note: str,
    run_id: str = "live",
    cache_reused: bool = False,
) -> CaseDetailResponse:
    spans, violations, flags = extract_final_spans_and_diagnostics(out)
    norm_params = dict(out.turns[-1].guard_result.normalized_params) if out.turns else {}
    inferred_mode = "M3" if len(out.turns) > 1 else "M2"
    return CaseDetailResponse(
        run_id=run_id,
        case_id=out.case_id,
        calculator_id=out.calculator_id,
        patient_note=patient_note,
        note_available=True,
        question=None,
        inferred_mode=inferred_mode,
        outcome=out.outcome,
        result_completeness=out.result_completeness,
        missing_criterion_policy=out.missing_criterion_policy,
        temporal_mode=out.temporal_mode,
        temporal_resolution=out.temporal_resolution,
        calculated_answer=out.calculated_answer,
        provisional_answer=out.provisional_answer,
        answer_bounds=out.answer_bounds,
        z_model_calculated_answer=out.z_model_calculated_answer,
        direct_model_answer=out.z_model_calculated_answer,
        terminal_error_code=out.terminal_error_code,
        ground_truth=None,
        lower_limit=None,
        upper_limit=None,
        is_correct=None,
        unmentioned_fields=list(out.unmentioned_fields),
        decision_sensitive_fields=list(out.decision_sensitive_fields),
        cache_reused=cache_reused,
        parameter_provenance=dict(out.parameter_provenance),
        effective_criterion_status=_compute_effective_criterion_status(out),
        normalized_params=norm_params,
        verified_spans=spans,
        violations=violations,
        warnings=flags,
        turns=list(out.turns),
        output=out,
    )

_DEFAULT_LIVE_ENDPOINT = "http://127.0.0.1:8080"
_DEFAULT_LIVE_MODEL = "unsloth/medgemma-2-E4B-it-GGUF"
_LIVE_PRESET_IDS: tuple[str, ...] = (
    "ood_cg_01",
    "ood_cha2ds2_02",
    "ood_wellspe_02",
    "ood_ckdepi_01",
    "adv_cg_03",
    "ood_bmi_01",
)


def _validate_endpoint_url(url: str, *, allow_remote: bool) -> str:
    """Validate endpoint URL against SSRF (loopback-only unless allow_remote=True)."""
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported endpoint URL scheme: {parsed.scheme!r} (only http/https allowed).",
        )
    if not parsed.hostname:
        raise HTTPException(status_code=400, detail="Endpoint URL must include a valid hostname.")
    if parsed.username or parsed.password:
        raise HTTPException(
            status_code=400,
            detail="Embedded credentials in endpoint URL are not allowed.",
        )

    host = parsed.hostname.strip("[]").lower()
    is_loopback = host in {"localhost", "127.0.0.1", "::1"}
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False

    if not is_loopback and not allow_remote:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Remote endpoint host {host!r} is blocked by default SSRF protection. "
                "Use localhost/127.0.0.1 or set PARACELSUS_UI_ALLOW_REMOTE=1 explicitly."
            ),
        )
    return cleaned


def _discover_local_models(models_dir: Path) -> list[LocalModelInfo]:
    if not models_dir.is_dir():
        return []
    found: list[LocalModelInfo] = []
    for path in sorted(models_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".litertlm", ".gguf"}:
            continue
        fmt: Literal["litertlm", "gguf"] = "litertlm" if suffix == ".litertlm" else "gguf"
        try:
            size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 1)
        except OSError:
            size_mb = 0.0
        found.append(
            LocalModelInfo(
                name=path.stem,
                filename=path.name,
                path=str(path),
                format=fmt,
                size_mb=size_mb,
            )
        )
    return found


def _build_live_sample_presets() -> list[LiveSamplePreset]:
    cohort = {c.case_id: c for c in load_external_ood_cohort()}
    presets: list[LiveSamplePreset] = []
    for cid in _LIVE_PRESET_IDS:
        item = cohort.get(cid)
        if item is None:
            continue
        tag = "Adversarial" if item.cohort_slice == "adversarial" else item.expected_outcome
        presets.append(
            LiveSamplePreset(
                case_id=item.case_id,
                calculator_id=item.calculator_id,
                cohort_slice=item.cohort_slice,
                label=f"{item.case_id} · {item.calculator_id} ({tag})",
                patient_note=item.patient_note,
            )
        )
    return presets


def _resolve_ui_static_dir(
    *,
    static_dir: Path | None = None,
    packaged_dir: Path | None = None,
    dev_dist_dir: Path | None = None,
) -> Path | None:
    """Resolve the Evidence Workbench frontend directory with deterministic priority.

    Priority:
    1. Explicit ``static_dir`` override (when provided).
    2. Packaged wheel/sdist static directory (``paracelsus_harness/ui/static``).
    3. Local git-checkout dev build (``workbench/dist``).
    Returns ``None`` if no built ``index.html`` is present (API-only fallback).
    """
    if static_dir is not None:
        return (
            static_dir
            if (static_dir.is_dir() and (static_dir / "index.html").is_file())
            else None
        )

    pkg_candidate = (
        packaged_dir
        if packaged_dir is not None
        else Path(__file__).resolve().parent / "static"
    )
    if pkg_candidate.is_dir() and (pkg_candidate / "index.html").is_file():
        return pkg_candidate

    dev_candidate = (
        dev_dist_dir
        if dev_dist_dir is not None
        else Path(__file__).resolve().parents[2] / "workbench" / "dist"
    )
    if dev_candidate.is_dir() and (dev_candidate / "index.html").is_file():
        return dev_candidate

    return None


def _make_default_live_adapter_factory(
    litert_cache: _LiteRTAdapterCache,
    *,
    busy_timeout_sec: float = 2.0,
) -> LiveAdapterFactory:
    def _factory(
        req: LiveRunRequest,
        resolved_endpoint: str,
        resolved_model: str,
    ) -> AbstractContextManager[ModelAdapter]:
        if req.backend == "openai_compat":
            return OpenAICompatibleAdapter(
                base_url=resolved_endpoint,
                model=resolved_model,
                timeout_sec=resolve_http_timeout_sec(),
                backend_profile=resolve_backend_profile(resolved_endpoint),
            )
        if litert_cache._builder is None and importlib.util.find_spec("litert_lm") is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "LiteRT-LM backend is not installed. "
                    "Install with: pip install 'paracelsus-harness[litert]' "
                    "(or `uv sync --extra litert`)."
                ),
            )
        model_file = _resolve_and_validate_litert_model_path(req.litert_model_path)
        return litert_cache.acquire(
            str(model_file),
            req.litert_device,
            max_num_tokens=req.litert_max_num_tokens,
            timeout_sec=busy_timeout_sec,
        )

    return _factory


def _resolve_live_engine_params(backend: LiveBackendName) -> tuple[bool, int]:
    """Return ``(include_max_length, max_tokens)`` matching CLI compatibility profiles."""
    if backend == "litert":
        profile = get_compatibility_profile("litert_lm")
        return profile.default_include_max_length, profile.default_max_tokens
    return True, 2048


def _summarize_run(run: StoredRun) -> RunSummary:
    n_answered = sum(1 for c in run.cases if c.output.outcome == "ANSWERED")
    n_partial = sum(1 for c in run.cases if c.output.outcome == "PARTIAL")
    n_abstain = sum(1 for c in run.cases if c.output.outcome == "ABSTAIN")
    n_errors = sum(1 for c in run.cases if c.has_error)
    n_repaired = sum(1 for c in run.cases if c.was_repaired)
    n_warnings = sum(1 for c in run.cases if c.has_warnings)
    return RunSummary(
        run_id=run.run_id,
        label=run.label,
        source_dir=run.source_dir,
        is_synthetic_demo=run.is_synthetic_demo,
        deletable=run.deletable,
        model_id=run.model_id,
        missing_criterion_policy=run.missing_criterion_policy,
        n_cases=len(run.cases),
        n_answered=n_answered,
        n_partial=n_partial,
        n_abstain=n_abstain,
        n_errors=n_errors,
        n_repaired=n_repaired,
        n_warnings=n_warnings,
    )


def _to_case_list_item(stored: StoredCase) -> CaseListItem:
    out = stored.output
    last_violations = len(out.turns[-1].guard_result.violations) if out.turns else 0
    return CaseListItem(
        case_id=stored.case_id,
        calculator_id=out.calculator_id,
        outcome=out.outcome,
        result_completeness=out.result_completeness,
        inferred_mode=stored.inferred_mode,
        n_turns=len(out.turns),
        was_repaired=stored.was_repaired,
        has_warnings=stored.has_warnings,
        has_error=stored.has_error,
        is_correct=stored.is_correct,
        calculated_answer=out.calculated_answer,
        provisional_answer=out.provisional_answer,
        answer_bounds=out.answer_bounds,
        ground_truth=stored.ground_truth,
        unmentioned_count=len(out.unmentioned_fields),
        violations_count=last_violations,
    )


def _to_case_detail(run_id: str, stored: StoredCase) -> CaseDetailResponse:
    out = stored.output
    spans, violations, flags = extract_final_spans_and_diagnostics(out)
    norm_params = dict(out.turns[-1].guard_result.normalized_params) if out.turns else {}
    return CaseDetailResponse(
        run_id=run_id,
        case_id=stored.case_id,
        calculator_id=out.calculator_id,
        patient_note=stored.patient_note,
        note_available=stored.note_available,
        question=stored.question,
        inferred_mode=stored.inferred_mode,
        outcome=out.outcome,
        result_completeness=out.result_completeness,
        missing_criterion_policy=out.missing_criterion_policy,
        temporal_mode=out.temporal_mode,
        temporal_resolution=out.temporal_resolution,
        calculated_answer=out.calculated_answer,
        provisional_answer=out.provisional_answer,
        answer_bounds=out.answer_bounds,
        z_model_calculated_answer=out.z_model_calculated_answer,
        direct_model_answer=out.z_model_calculated_answer,
        terminal_error_code=out.terminal_error_code,
        ground_truth=stored.ground_truth,
        lower_limit=stored.lower_limit,
        upper_limit=stored.upper_limit,
        is_correct=stored.is_correct,
        unmentioned_fields=list(out.unmentioned_fields),
        decision_sensitive_fields=list(out.decision_sensitive_fields),
        cache_reused=False,
        parameter_provenance=dict(out.parameter_provenance),
        effective_criterion_status=_compute_effective_criterion_status(out),
        normalized_params=norm_params,
        verified_spans=spans,
        violations=violations,
        warnings=flags,
        turns=list(out.turns),
        output=out,
    )


def create_app(
    *,
    runs_dir: Path | None = None,
    data_dir: Path | None = None,
    static_dir: Path | None = None,
    models_dir: Path | None = None,
    allow_remote_endpoints: bool | None = None,
    allowed_hosts: list[str] | None = None,
    adapter_factory: LiveAdapterFactory | None = None,
    bundle_store: InMemoryBundleStore | None = None,
    commentary_stream_factory: CommentaryStreamFactory | None = None,
    sse_keepalive_sec: float = _DEFAULT_SSE_KEEPALIVE_SEC,
    litert_cache: _LiteRTAdapterCache | None = None,
    litert_busy_timeout_sec: float = 2.0,
) -> FastAPI:
    """Create the Evidence Workbench FastAPI application."""
    store = ReplayStore(runs_dir=runs_dir, data_dir=data_dir)
    domains = get_calculator_domains()
    accepted_units_map = get_analyte_accepted_units()
    resolved_models_dir = (
        models_dir
        if models_dir is not None
        else Path.home() / ".cache" / "paracelsus" / "models"
    )
    resolved_allow_remote = (
        allow_remote_endpoints
        if allow_remote_endpoints is not None
        else os.environ.get("PARACELSUS_UI_ALLOW_REMOTE", "").strip().lower()
        in {"1", "true", "yes"}
    )
    resolved_allowed_hosts = _resolve_allowed_hosts(allowed_hosts)
    allowed_origin_hostnames = frozenset(
        h.strip("[]").lower() for h in resolved_allowed_hosts
    )
    active_litert_cache = litert_cache if litert_cache is not None else _LiteRTAdapterCache()
    resolved_litert_busy_timeout_sec = max(0.0, float(litert_busy_timeout_sec))
    resolved_adapter_factory = (
        adapter_factory
        if adapter_factory is not None
        else _make_default_live_adapter_factory(
            active_litert_cache,
            busy_timeout_sec=resolved_litert_busy_timeout_sec,
        )
    )
    active_bundle_store = bundle_store if bundle_store is not None else InMemoryBundleStore()
    resolved_commentary_stream = (
        commentary_stream_factory
        if commentary_stream_factory is not None
        else stream_openai_commentary_events
    )
    resolved_keepalive_sec = max(0.01, float(sse_keepalive_sec))
    sample_presets = _build_live_sample_presets()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await asyncio.to_thread(active_litert_cache.close_all)

    app = FastAPI(
        title="Paracelsus Evidence Workbench API",
        version=__version__,
        description=REGULATORY_DISCLAIMER,
        lifespan=_lifespan,
    )

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=resolved_allowed_hosts,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_DEFAULT_ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    @app.get("/api/doctor", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        runs = store.list_runs()
        return HealthResponse(
            paracelsus_version=__version__,
            guard_version=GUARD_VERSION,
            calculator_version=CALCULATOR_VERSION,
            prompt_version=PROMPT_VERSION,
            regulatory_disclaimer=REGULATORY_DISCLAIMER,
            calculators_count=len(CALCULATOR_SPECS),
            available_runs=[r.run_id for r in runs],
            litert_default_max_num_tokens=resolve_litert_max_num_tokens(),
        )

    @app.get("/api/calculators", response_model=CalculatorsResponse)
    def get_calculators() -> CalculatorsResponse:
        items: list[CalculatorInfo] = []
        for spec in CALCULATOR_SPECS:
            field_infos: list[CalculatorFieldInfo] = []
            for f in spec.fields:
                units: list[str] = []
                if f.analyte_id and f.analyte_id in accepted_units_map:
                    units = list(accepted_units_map[f.analyte_id])
                elif f.canonical_unit:
                    units = [f.canonical_unit]
                field_infos.append(
                    CalculatorFieldInfo(
                        name=f.name,
                        field_kind=f.field_kind,
                        value_type=f.value_type,
                        description=f.description,
                        analyte_id=f.analyte_id,
                        canonical_unit=f.canonical_unit,
                        accepted_units=units,
                        enum_values=list(f.enum_values) if f.enum_values else None,
                        allow_not_mentioned=f.allow_not_mentioned,
                        strict_abstain_if_missing=f.strict_abstain_if_missing,
                    )
                )
            items.append(
                CalculatorInfo(
                    slug=spec.slug,
                    medcalc_id=spec.medcalc_id,
                    display_name=spec.display_name,
                    domain=domains.get(spec.slug, "general"),
                    category=spec.category,
                    version=spec.version,
                    adult_validated=spec.adult_validated,
                    superseded_by=spec.superseded_by,
                    fields=field_infos,
                )
            )
        return CalculatorsResponse(total=len(items), calculators=items)

    @app.get(
        "/api/calculators/{slug}/source",
        response_model=CalculatorSourceResponse,
    )
    def get_calculator_source(slug: str) -> CalculatorSourceResponse:
        try:
            return get_calculator_source_payload(slug)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown calculator slug: {slug!r}",
            ) from exc

    @app.get("/api/runs", response_model=RunsResponse)
    def get_runs() -> RunsResponse:
        runs = store.list_runs()
        return RunsResponse(total=len(runs), runs=[_summarize_run(r) for r in runs])

    @app.get("/api/runs/{run_id}/cases", response_model=CaseListResponse)
    def get_run_cases(
        run_id: str,
        outcome: Annotated[OutcomeType | None, Query()] = None,
        calculator_id: Annotated[str | None, Query()] = None,
        mode: Annotated[str | None, Query()] = None,
        only_errors: Annotated[bool, Query()] = False,
        only_repaired: Annotated[bool, Query()] = False,
        only_warnings: Annotated[bool, Query()] = False,
        search: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 250,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> CaseListResponse:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run not found: {run_id!r}",
            )
        matched = store.filter_cases(
            run,
            outcome=outcome,
            calculator_id=calculator_id,
            mode=mode,
            only_errors=only_errors,
            only_repaired=only_repaired,
            only_warnings=only_warnings,
            search=search,
        )
        sliced = matched[offset : offset + limit]
        return CaseListResponse(
            run_id=run.run_id,
            total=len(matched),
            items=[_to_case_list_item(c) for c in sliced],
        )

    @app.get("/api/runs/{run_id}/cases/{case_id}", response_model=CaseDetailResponse)
    def get_run_case_detail(run_id: str, case_id: str) -> CaseDetailResponse:
        stored = store.get_case(run_id, case_id)
        if stored is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Case {case_id!r} not found in run {run_id!r}",
            )
        return _to_case_detail(run_id, stored)

    @app.post(
        "/api/runs/live_sessions",
        response_model=CaseDetailResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def post_save_live_session(
        payload: SaveLiveSessionRequest, request: Request
    ) -> CaseDetailResponse:
        _verify_post_origin(request, allowed_origin_hostnames)
        try:
            saved = store.save_live_session(
                case_id=payload.case_id,
                patient_note=payload.patient_note,
                output=payload.output,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _to_case_detail(LIVE_SESSIONS_RUN_ID, saved)

    @app.delete("/api/runs/{run_id}/{case_id}", response_model=DeleteLiveSessionResponse)
    def delete_run_case(
        run_id: str, case_id: str, request: Request
    ) -> DeleteLiveSessionResponse:
        _verify_post_origin(request, allowed_origin_hostnames)
        if run_id != LIVE_SESSIONS_RUN_ID:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Run {run_id!r} is read-only and cannot be deleted.",
            )
        try:
            deleted = store.delete_live_session(case_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Live session {case_id!r} not found.",
            )
        return DeleteLiveSessionResponse(
            deleted=True,
            run_id=LIVE_SESSIONS_RUN_ID,
            case_id=case_id,
        )

    @app.post("/api/resume", response_model=ResumeResponse)
    async def post_resume(request: Request) -> ResumeResponse:
        _verify_post_origin(request, allowed_origin_hostnames)
        raw_body = await request.body()
        try:
            parsed_body = json.loads(raw_body, parse_constant=_reject_json_constant)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid JSON payload: {exc}",
            ) from exc
        try:
            payload = ResumeRequest.model_validate(parsed_body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=exc.errors(include_input=False),
            ) from exc
        stored_case: StoredCase | None = None
        if payload.previous_output is not None:
            prev_output = payload.previous_output
            if payload.run_id and payload.case_id:
                stored_case = store.get_case(payload.run_id, payload.case_id)
        elif payload.run_id and payload.case_id:
            stored_case = store.get_case(payload.run_id, payload.case_id)
            if stored_case is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Case {payload.case_id!r} not found in run {payload.run_id!r}",
                )
            prev_output = stored_case.output
        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'previous_output' or both 'run_id' and 'case_id'.",
            )

        try:
            get_calculator_spec(prev_output.calculator_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        engine = ParacelsusEngine(
            adapter=ReplayAdapter(responses=[]),
            model_id=prev_output.provenance.model_id,
        )
        try:
            resumed = engine.resume_with_operator_inputs(
                prev_output,
                payload.operator_inputs,
                allow_overwrite_grounded=payload.allow_overwrite_grounded,
                assume_canonical_units=payload.assume_canonical_units,
                patient_note=stored_case.patient_note if stored_case is not None else None,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        spans, violations, flags = extract_final_spans_and_diagnostics(resumed)
        norm_params = (
            dict(resumed.turns[-1].guard_result.normalized_params) if resumed.turns else {}
        )
        is_correct: bool | None = None
        if (
            stored_case is not None
            and resumed.outcome == "ANSWERED"
            and stored_case.ground_truth is not None
            and stored_case.lower_limit is not None
            and stored_case.upper_limit is not None
        ):
            is_correct = grade_prediction(
                resumed.calculated_answer,
                ground_truth=stored_case.ground_truth,
                lower_limit=stored_case.lower_limit,
                upper_limit=stored_case.upper_limit,
            )

        return ResumeResponse(
            outcome=resumed.outcome,
            result_completeness=resumed.result_completeness,
            calculated_answer=resumed.calculated_answer,
            provisional_answer=resumed.provisional_answer,
            answer_bounds=resumed.answer_bounds,
            unmentioned_fields=list(resumed.unmentioned_fields),
            decision_sensitive_fields=list(resumed.decision_sensitive_fields),
            parameter_provenance=dict(resumed.parameter_provenance),
            effective_criterion_status=_compute_effective_criterion_status(resumed),
            normalized_params=norm_params,
            verified_spans=spans,
            violations=violations,
            warnings=flags,
            turns=list(resumed.turns),
            is_correct=is_correct,
            output=resumed,
        )

    @app.get("/api/live/status", response_model=LiveStatusResponse)
    def get_live_status(
        endpoint_url: Annotated[str | None, Query()] = None,
    ) -> LiveStatusResponse:
        default_ep = os.environ.get("PARACELSUS_ENDPOINT_URL", _DEFAULT_LIVE_ENDPOINT)
        raw_ep = endpoint_url if endpoint_url else default_ep
        validated_ep = _validate_endpoint_url(raw_ep, allow_remote=resolved_allow_remote)

        reachable = False
        server_status = "unreachable"
        try:
            resp = httpx.get(f"{validated_ep}/health", timeout=1.5, follow_redirects=False)
            reachable = resp.status_code == 200
            server_status = f"http_{resp.status_code}"
        except httpx.HTTPError as exc:
            server_status = f"unreachable ({type(exc).__name__})"

        return LiveStatusResponse(
            default_endpoint_url=validated_ep,
            llama_server_reachable=reachable,
            llama_server_status=server_status,
            litert_lm_available=importlib.util.find_spec("litert_lm") is not None,
            litert_default_max_num_tokens=resolve_litert_max_num_tokens(),
            local_models=_discover_local_models(resolved_models_dir),
            allow_remote_endpoints=resolved_allow_remote,
            sample_presets=sample_presets,
        )

    @app.post("/api/live/suggest", response_model=LiveSuggestResponse)
    def post_live_suggest(
        payload: LiveSuggestRequest, request: Request
    ) -> LiveSuggestResponse:
        _verify_post_origin(request, allowed_origin_hostnames)
        suggestions, auto_select_id = suggest_calculators(payload.patient_note, limit=3)
        return LiveSuggestResponse(
            suggestions=[
                LiveSuggestionItem(
                    calculator_id=s.calculator_id,
                    display_name=s.display_name,
                    matched_fields=list(s.matched_fields),
                    matched_count=s.matched_count,
                    total_required=s.total_required,
                    all_required_matched=s.all_required_matched,
                    specific_matched_count=s.specific_matched_count,
                )
                for s in suggestions
            ],
            auto_select_id=auto_select_id,
        )

    @app.post("/api/live/run", response_model=None)
    def post_live_run(payload: LiveRunRequest, request: Request) -> CaseDetailResponse | Response:
        _verify_post_origin(request, allowed_origin_hostnames)
        try:
            spec = get_calculator_spec(payload.calculator_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        default_ep = os.environ.get("PARACELSUS_ENDPOINT_URL", _DEFAULT_LIVE_ENDPOINT)
        raw_ep = payload.endpoint_url if payload.endpoint_url else default_ep
        validated_ep = (
            _validate_endpoint_url(raw_ep, allow_remote=resolved_allow_remote)
            if payload.backend == "openai_compat"
            else raw_ep
        )
        resolved_model = (
            payload.model_id.strip()
            if payload.model_id and payload.model_id.strip()
            else (
                Path(payload.litert_model_path).name
                if payload.backend == "litert" and payload.litert_model_path
                else _DEFAULT_LIVE_MODEL
            )
        )
        max_repair_turns = 0 if payload.preset == "safety" else 2
        case_id = f"live_{uuid.uuid4().hex[:8]}"
        include_max_length, run_max_tokens = _resolve_live_engine_params(payload.backend)

        try:
            adapter_cm = resolved_adapter_factory(payload, validated_ep, resolved_model)
            with adapter_cm as adapter:
                engine = ParacelsusEngine(
                    adapter=adapter,
                    model_id=resolved_model,
                    max_repair_turns=max_repair_turns,
                    include_max_length=include_max_length,
                    abstain_on_incomplete=payload.abstain_on_incomplete,
                )
                out = engine.run_case(
                    case_id=case_id,
                    calculator_id=spec.slug,
                    patient_note=payload.patient_note,
                    temporal_mode=payload.temporal_mode,
                    missing_criterion_policy="strict_clinical",
                    mode="run",
                    max_tokens=run_max_tokens,
                )
        except LiteRTEngineBusyError as exc:
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={"code": "engine_busy", "detail": str(exc)},
            )
        except HTTPException:
            raise
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Could not reach local inference endpoint {validated_ep}: "
                    f"{type(exc).__name__}"
                ),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Live inference failed: {exc}",
            ) from exc

        return _output_to_live_case_detail(out, patient_note=payload.patient_note, run_id="live")

    @app.get("/api/bundles", response_model=BundlesCatalogResponse)
    def get_bundles_catalog() -> BundlesCatalogResponse:
        return BundlesCatalogResponse(
            bundles=list(CLINICAL_BUNDLES),
            scalar_concepts=list(CANONICAL_SCALAR_CONCEPTS),
            max_calculators=MAX_BUNDLE_CALCULATORS,
        )

    @app.post("/api/live/bundle/stream")
    async def post_live_bundle_stream(
        payload: BundleStreamRequest, request: Request
    ) -> StreamingResponse:
        _verify_post_origin(request, allowed_origin_hostnames)
        try:
            resolved_bundle_id, calc_ids = resolve_bundle_calculators(
                bundle_id=payload.bundle_id,
                calculator_ids=payload.calculator_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        default_ep = os.environ.get("PARACELSUS_ENDPOINT_URL", _DEFAULT_LIVE_ENDPOINT)
        raw_ep = payload.endpoint_url if payload.endpoint_url else default_ep
        validated_ep = (
            _validate_endpoint_url(raw_ep, allow_remote=resolved_allow_remote)
            if payload.backend == "openai_compat"
            else raw_ep
        )
        resolved_model = (
            payload.model_id.strip()
            if payload.model_id and payload.model_id.strip()
            else (
                Path(payload.litert_model_path).name
                if payload.backend == "litert" and payload.litert_model_path
                else _DEFAULT_LIVE_MODEL
            )
        )
        max_repair_turns = 0 if payload.preset == "safety" else 2
        bundle_run_id = f"bundle_{uuid.uuid4().hex[:12]}"

        record = BundleRunRecord(
            bundle_run_id=bundle_run_id,
            bundle_id=resolved_bundle_id,
            calculator_ids=list(calc_ids),
            patient_note=payload.patient_note,
            temporal_mode=payload.temporal_mode,
            endpoint_url=validated_ep,
            backend=payload.backend,
            model_id=resolved_model,
            litert_model_path=payload.litert_model_path,
            litert_device=payload.litert_device,
            litert_max_num_tokens=payload.litert_max_num_tokens,
        )
        active_bundle_store.put(record)
        include_max_length, run_max_tokens = _resolve_live_engine_params(payload.backend)
        entity_cache = SharedEntityCache()
        reused_cards: set[str] = set()

        def _run_single_calc(
            calc_id: str,
            on_turn_progress: Callable[[dict[str, Any]], None] | None = None,
        ) -> tuple[EngineOutput, bool]:
            cached_out = entity_cache.try_run_cached_card(
                case_id=f"{bundle_run_id}_{calc_id}",
                calculator_id=calc_id,
                patient_note=payload.patient_note,
                model_id=resolved_model,
                temporal_mode=payload.temporal_mode,
                missing_criterion_policy="strict_clinical",
                abstain_on_incomplete=payload.abstain_on_incomplete,
            )
            if cached_out is not None:
                return cached_out, True

            live_req = LiveRunRequest(
                patient_note=payload.patient_note,
                calculator_id=calc_id,
                backend=payload.backend,
                preset=payload.preset,
                abstain_on_incomplete=payload.abstain_on_incomplete,
                endpoint_url=payload.endpoint_url,
                model_id=payload.model_id,
                litert_model_path=payload.litert_model_path,
                litert_device=payload.litert_device,
                litert_max_num_tokens=payload.litert_max_num_tokens,
                temporal_mode=payload.temporal_mode,
            )
            adapter_cm = resolved_adapter_factory(live_req, validated_ep, resolved_model)
            with adapter_cm as adapter:
                engine = ParacelsusEngine(
                    adapter=adapter,
                    model_id=resolved_model,
                    max_repair_turns=max_repair_turns,
                    include_max_length=include_max_length,
                    abstain_on_incomplete=payload.abstain_on_incomplete,
                )
                out_live = engine.run_case(
                    case_id=f"{bundle_run_id}_{calc_id}",
                    calculator_id=calc_id,
                    patient_note=payload.patient_note,
                    temporal_mode=payload.temporal_mode,
                    missing_criterion_policy="strict_clinical",
                    mode="run",
                    max_tokens=run_max_tokens,
                    on_turn_progress=on_turn_progress,
                )
            entity_cache.record_from_output(out_live)
            return out_live, False

        async def _event_generator() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            yield _format_sse(
                "bundle_started",
                {
                    "bundle_run_id": bundle_run_id,
                    "bundle_id": resolved_bundle_id,
                    "calculator_ids": calc_ids,
                    "total": len(calc_ids),
                },
            )
            loop = asyncio.get_running_loop()
            for idx, calc_id in enumerate(calc_ids):
                if await request.is_disconnected():
                    return
                yield _format_sse(
                    "card_started",
                    {"calculator_id": calc_id, "index": idx, "total": len(calc_ids)},
                )
                progress_queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(
                    maxsize=64
                )

                def _enqueue_progress(
                    ev_payload: dict[str, Any],
                    _q: asyncio.Queue[tuple[str, dict[str, Any]]] = progress_queue,
                ) -> None:
                    def _put() -> None:
                        try:
                            _q.put_nowait(("turn_progress", ev_payload))
                        except asyncio.QueueFull:
                            pass

                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(_put)

                try:
                    calc_task = asyncio.create_task(
                        asyncio.to_thread(_run_single_calc, calc_id, _enqueue_progress)
                    )
                    last_keepalive = time.monotonic()
                    poll_step = min(1.0, resolved_keepalive_sec)
                    get_task: asyncio.Task[tuple[str, dict[str, Any]]] | None = None
                    try:
                        while not calc_task.done():
                            if get_task is None:
                                get_task = asyncio.create_task(progress_queue.get())
                            done, _ = await asyncio.wait(
                                {calc_task, get_task},
                                timeout=poll_step,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if get_task in done:
                                ev_name, ev_payload = get_task.result()
                                get_task = None
                                yield _format_sse(ev_name, ev_payload)
                                while not progress_queue.empty():
                                    ev_name, ev_payload = progress_queue.get_nowait()
                                    yield _format_sse(ev_name, ev_payload)
                                continue
                            if calc_task in done:
                                break
                            if await request.is_disconnected():
                                calc_task.cancel()
                                calc_task.add_done_callback(
                                    lambda t: t.exception() if not t.cancelled() else None
                                )
                                return
                            now = time.monotonic()
                            if (now - last_keepalive) >= resolved_keepalive_sec:
                                yield _SSE_KEEPALIVE
                                last_keepalive = now
                    finally:
                        if get_task is not None and not get_task.done():
                            get_task.cancel()
                            with suppress(asyncio.CancelledError):
                                await get_task
                    if get_task is not None and get_task.done() and not get_task.cancelled():
                        ev_name, ev_payload = get_task.result()
                        yield _format_sse(ev_name, ev_payload)
                    while not progress_queue.empty():
                        ev_name, ev_payload = progress_queue.get_nowait()
                        yield _format_sse(ev_name, ev_payload)
                    out, was_reused = await calc_task
                except LiteRTEngineBusyError as exc:
                    yield _format_sse(
                        "bundle_error",
                        {
                            "calculator_id": calc_id,
                            "code": "engine_busy",
                            "message": str(exc),
                        },
                    )
                    return
                except httpx.HTTPError as exc:
                    yield _format_sse(
                        "bundle_error",
                        {
                            "calculator_id": calc_id,
                            "message": (
                                f"Inference endpoint unreachable: {type(exc).__name__}"
                            ),
                        },
                    )
                    return
                except Exception as exc:
                    yield _format_sse(
                        "bundle_error",
                        {
                            "calculator_id": calc_id,
                            "message": f"Calculator failed: {type(exc).__name__}",
                        },
                    )
                    return

                if was_reused:
                    reused_cards.add(calc_id)
                active_bundle_store.update_card(bundle_run_id, calc_id, out)
                detail = _output_to_live_case_detail(
                    out,
                    patient_note=payload.patient_note,
                    run_id=bundle_run_id,
                    cache_reused=was_reused,
                )
                yield _format_sse(
                    "card_completed",
                    {
                        "calculator_id": calc_id,
                        "index": idx,
                        "cache_reused": was_reused,
                        "detail": detail.model_dump(mode="json"),
                    },
                )

            final_rec = active_bundle_store.get(bundle_run_id)
            raw_cards_map = dict(final_rec.cards) if final_rec is not None else {}
            cards_map = apply_bundle_derivations(
                raw_cards_map, patient_note=payload.patient_note
            )
            if final_rec is not None:
                active_bundle_store.update_cards(bundle_run_id, cards_map)
            for idx, cid in enumerate(calc_ids):
                raw_out = raw_cards_map.get(cid)
                derived_out = cards_map.get(cid)
                if (
                    raw_out is not None
                    and derived_out is not None
                    and derived_out.verdict_sha256() != raw_out.verdict_sha256()
                ):
                    updated_detail = _output_to_live_case_detail(
                        derived_out,
                        patient_note=payload.patient_note,
                        run_id=bundle_run_id,
                        cache_reused=cid in reused_cards,
                    )
                    yield _format_sse(
                        "card_completed",
                        {
                            "calculator_id": cid,
                            "index": idx,
                            "cache_reused": cid in reused_cards,
                            "detail": updated_detail.model_dump(mode="json"),
                        },
                    )
            conflicts = detect_cross_card_scalar_conflicts(cards_map)
            shared_missing, checklist = build_bundle_follow_up(cards_map)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            final_cards_details = [
                _output_to_live_case_detail(
                    cards_map[cid],
                    patient_note=payload.patient_note,
                    run_id=bundle_run_id,
                    cache_reused=cid in reused_cards,
                ).model_dump(mode="json")
                for cid in calc_ids
                if cid in cards_map
            ]
            yield _format_sse(
                "bundle_completed",
                {
                    "bundle_run_id": bundle_run_id,
                    "bundle_id": resolved_bundle_id,
                    "cards": final_cards_details,
                    "conflicts": [c.model_dump(mode="json") for c in conflicts],
                    "shared_missing_scalars": [
                        s.model_dump(mode="json") for s in shared_missing
                    ],
                    "follow_up_checklist": [
                        item.model_dump(mode="json") for item in checklist
                    ],
                    "elapsed_ms": elapsed_ms,
                },
            )

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @app.post("/api/bundle/resume", response_model=BundleResumeResponse)
    async def post_bundle_resume(request: Request) -> BundleResumeResponse:
        _verify_post_origin(request, allowed_origin_hostnames)
        raw_body = await request.body()
        try:
            parsed_body = json.loads(raw_body, parse_constant=_reject_json_constant)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid JSON payload: {exc}"
            ) from exc
        try:
            payload = BundleResumeRequest.model_validate(parsed_body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail=exc.errors(include_input=False)
            ) from exc

        record = active_bundle_store.get(payload.bundle_run_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Bundle run {payload.bundle_run_id!r} not found or expired.",
            )

        try:
            updated_cards = resume_bundle_with_operator_inputs(
                record.cards,
                shared_scalar_inputs=payload.shared_scalar_inputs,
                per_calc_inputs=payload.per_calc_inputs,
                allow_overwrite_grounded=payload.allow_overwrite_grounded,
                patient_note=record.patient_note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        active_bundle_store.update_cards(record.bundle_run_id, updated_cards)
        ordered_details = [
            _output_to_live_case_detail(
                updated_cards[cid],
                patient_note=record.patient_note,
                run_id=record.bundle_run_id,
            )
            for cid in record.calculator_ids
            if cid in updated_cards
        ]
        conflicts = detect_cross_card_scalar_conflicts(updated_cards)
        shared_missing, checklist = build_bundle_follow_up(updated_cards)
        return BundleResumeResponse(
            bundle_run_id=record.bundle_run_id,
            bundle_id=record.bundle_id,
            cards=ordered_details,
            conflicts=conflicts,
            shared_missing_scalars=shared_missing,
            follow_up_checklist=checklist,
        )

    @app.post("/api/export/summary", response_model=ExportSummaryResponse)
    def post_export_summary(
        payload: ExportSummaryRequest, request: Request
    ) -> ExportSummaryResponse:
        _verify_post_origin(request, allowed_origin_hostnames)
        outputs: list[EngineOutput] = []
        note_for_hash = payload.patient_note
        stem = "paracelsus_summary"

        if payload.bundle_run_id:
            record = active_bundle_store.get(payload.bundle_run_id)
            if record is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Bundle run {payload.bundle_run_id!r} not found or expired.",
                )
            outputs = [
                record.cards[cid]
                for cid in record.calculator_ids
                if cid in record.cards
            ]
            note_for_hash = record.patient_note
            stem = f"paracelsus_{record.bundle_id}_{record.bundle_run_id}"
        elif payload.case_outputs:
            outputs = list(payload.case_outputs)
            stem = f"paracelsus_{outputs[0].calculator_id}"
        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'bundle_run_id' or non-empty 'case_outputs'.",
            )

        if not outputs:
            raise HTTPException(
                status_code=422,
                detail="Bundle run has no completed calculator outputs yet.",
            )

        content = render_clinical_summary(
            outputs,
            export_format=payload.format,
            language=payload.language,
            redact=payload.redact,
            include_unverified_notes=payload.include_unverified_notes,
            unverified_notes=payload.unverified_notes,
            patient_note=note_for_hash,
        )
        ext = "md" if payload.format == "markdown" else "txt"
        return ExportSummaryResponse(
            format=payload.format,
            language=payload.language,
            redacted=payload.redact,
            include_unverified_notes=bool(
                payload.include_unverified_notes
                and payload.unverified_notes
                and payload.unverified_notes.strip()
            ),
            filename=f"{stem}.{ext}",
            content=content,
        )

    @app.post("/api/live/chat/commentary", response_model=None)
    async def post_live_chat_commentary(
        payload: CommentaryRequest, request: Request
    ) -> Response:
        _verify_post_origin(request, allowed_origin_hostnames)
        record = active_bundle_store.get(payload.bundle_run_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Bundle run {payload.bundle_run_id!r} not found or expired.",
            )
        if not record.cards:
            raise HTTPException(
                status_code=422,
                detail="Bundle run has no completed Plane 1 results to discuss.",
            )

        effective_backend: Literal["openai_compat", "litert"] = (
            payload.backend
            if payload.backend is not None
            else ("litert" if record.backend == "litert" else "openai_compat")
        )

        if effective_backend == "litert":
            if (
                active_litert_cache._builder is None
                and importlib.util.find_spec("litert_lm") is None
            ):
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "LiteRT-LM backend is not installed. "
                        "Install with: pip install 'paracelsus-harness[litert]' "
                        "(or `uv sync --extra litert`)."
                    ),
                )
            model_file = _resolve_and_validate_litert_model_path(
                payload.litert_model_path or record.litert_model_path
            )
            resolved_device: Literal["cpu", "gpu", "npu"] = (
                payload.litert_device
                if payload.litert_device is not None
                else record.litert_device
            )
            resolved_kv_override = (
                payload.litert_max_num_tokens
                if payload.litert_max_num_tokens is not None
                else record.litert_max_num_tokens
            )
            try:
                litert_adapter, engine_lock = await asyncio.to_thread(
                    active_litert_cache.acquire_locked_for_stream,
                    str(model_file),
                    resolved_device,
                    max_num_tokens=resolved_kv_override,
                    timeout_sec=resolved_litert_busy_timeout_sec,
                )
            except LiteRTEngineBusyError as exc:
                return JSONResponse(
                    status_code=status.HTTP_409_CONFLICT,
                    content={
                        "code": "engine_busy",
                        "detail": str(exc),
                    },
                )
            try:
                sys_prompt, hist_msgs, user_msg, max_out = build_litert_commentary_inputs(
                    record,
                    payload,
                    max_num_tokens=resolved_kv_override,
                )
            except Exception:
                engine_lock.release()
                raise

            effective_deep_think = False
            eff_budget = 0
            source_stream: AsyncIterator[CommentaryStreamEvent] = stream_litert_commentary_events(
                adapter=litert_adapter,
                engine_lock=engine_lock,
                system_prompt=sys_prompt,
                history_messages=hist_msgs,
                user_message=user_msg,
                max_output_tokens=max_out,
            )
        else:
            default_ep = os.environ.get("PARACELSUS_ENDPOINT_URL", _DEFAULT_LIVE_ENDPOINT)
            raw_ep = payload.endpoint_url or record.endpoint_url or default_ep
            validated_ep = _validate_endpoint_url(raw_ep, allow_remote=resolved_allow_remote)
            resolved_model = (
                payload.model_id.strip()
                if payload.model_id and payload.model_id.strip()
                else (record.model_id or _DEFAULT_LIVE_MODEL)
            )
            req_body, eff_budget = build_commentary_payload(
                record, payload, model_id=resolved_model, endpoint_url=validated_ep
            )
            effective_deep_think = payload.deep_think
            source_stream = resolved_commentary_stream(validated_ep, req_body)

        async def _commentary_generator() -> AsyncIterator[str]:
            yield _format_sse(
                "commentary_started",
                {
                    "bundle_run_id": record.bundle_run_id,
                    "unverified_plane": True,
                    "deep_think": effective_deep_think,
                    "reasoning_budget_tokens": eff_budget,
                },
            )
            stream_ait = source_stream.__aiter__()
            last_keepalive = time.monotonic()
            poll_step = min(1.0, resolved_keepalive_sec)
            next_task: asyncio.Task[CommentaryStreamEvent] | None = None

            async def _next_commentary_event() -> CommentaryStreamEvent:
                return await stream_ait.__anext__()

            try:
                while True:
                    if next_task is None:
                        next_task = asyncio.create_task(_next_commentary_event())
                    done, _ = await asyncio.wait({next_task}, timeout=poll_step)
                    if not done:
                        if await request.is_disconnected():
                            next_task.cancel()
                            return
                        now = time.monotonic()
                        if (now - last_keepalive) >= resolved_keepalive_sec:
                            yield _SSE_KEEPALIVE
                            last_keepalive = now
                        continue
                    try:
                        ev_name, ev_data = next_task.result()
                    except StopAsyncIteration:
                        next_task = None
                        break
                    next_task = None
                    if await request.is_disconnected():
                        return
                    yield _format_sse(ev_name, ev_data)
                    last_keepalive = time.monotonic()
            except httpx.HTTPError as exc:
                yield _format_sse(
                    "commentary_error",
                    {
                        "unverified_plane": True,
                        "message": (
                            f"Commentary endpoint unreachable: {type(exc).__name__}"
                        ),
                    },
                )
            except Exception as exc:
                yield _format_sse(
                    "commentary_error",
                    {
                        "unverified_plane": True,
                        "message": f"Commentary stream failed: {type(exc).__name__}",
                    },
                )
            finally:
                if next_task is not None and not next_task.done():
                    next_task.cancel()
                    with suppress(BaseException):
                        await next_task
                aclose = getattr(stream_ait, "aclose", None)
                if callable(aclose):
                    with suppress(BaseException):
                        await aclose()

        return StreamingResponse(
            _commentary_generator(),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    resolved_static = _resolve_ui_static_dir(static_dir=static_dir)
    if resolved_static is not None:
        assets_dir = resolved_static / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="workbench-assets")

        index_html = resolved_static / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
            candidate = (resolved_static / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and resolved_static.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(index_html)
    else:
        @app.get("/", include_in_schema=False)
        def serve_missing_ui() -> JSONResponse:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "ui_bundle_missing",
                    "detail": (
                        "Evidence Workbench frontend bundle is not built. "
                        "Install the prebuilt wheel (`pip install 'paracelsus-harness[ui]'`) "
                        "or build locally via `cd workbench && npm run build`. "
                        "All /api/* endpoints remain available."
                    ),
                },
            )

    return app


__all__ = ["create_app"]
