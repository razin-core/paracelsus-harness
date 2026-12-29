"""Plane 2 (Unverified AI Commentary) prompt builder and SSE streaming client.

Architectural isolation invariants:
1. Plane 2 receives ONLY a read-only frozen JSON snapshot of Plane 1 verified outputs
   and has no write path into ``EngineOutput`` or ``BundleRunRecord``.
2. ``llama.cpp``-specific thinking budget fields (``reasoning_budget_tokens``,
   ``thinking_budget_tokens``, ``reasoning_budget_message``, ``chat_template_kwargs``)
   are strictly gated on ``backend_profile == "llama_server"`` so ``openai_strict``
   endpoints (vLLM / Ollama / OpenAI) never receive non-standard keys.
3. Every emitted SSE payload carries ``unverified_plane: True``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from paracelsus_harness.adapters.openai_compat import (
    BackendProfile,
    resolve_backend_profile,
    resolve_http_timeout_sec,
)
from paracelsus_harness.bundles import (
    BundleRunRecord,
    build_bundle_follow_up,
    detect_cross_card_scalar_conflicts,
)

CommentaryLanguage = Literal["en", "uk", "ru"]
CommentaryStreamEvent = tuple[str, dict[str, Any]]

MIN_REASONING_BUDGET_TOKENS = 64
MAX_REASONING_BUDGET_TOKENS = 512
MAX_COMMENTARY_HISTORY_TURNS = 8
MAX_COMMENTARY_HISTORY_CHARS = 6000
DEFAULT_COMMENTARY_MAX_TOKENS = 768
MAX_COMMENTARY_TOKENS = 1536
MIN_COMMENTARY_TOKENS = 64
_DEFAULT_REASONING_BUDGET_MESSAGE = "\nEnough analysis. Provide the concise answer now.\n"

_LANGUAGE_NAMES: dict[CommentaryLanguage, str] = {
    "en": "English",
    "uk": "Ukrainian",
    "ru": "Russian",
}


class ChatHistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class CommentaryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundle_run_id: str = Field(min_length=1, max_length=80)
    user_question: str | None = Field(default=None, max_length=2000)
    history: list[ChatHistoryTurn] = Field(default_factory=list, max_length=24)
    language: CommentaryLanguage = "en"
    deep_think: bool = False
    reasoning_budget_tokens: int = 256
    max_tokens: int = DEFAULT_COMMENTARY_MAX_TOKENS
    endpoint_url: str | None = None
    model_id: str | None = None
    backend_profile: BackendProfile | None = None


def clamp_reasoning_budget(deep_think: bool, requested_tokens: int) -> int:
    if not deep_think:
        return 0
    return max(MIN_REASONING_BUDGET_TOKENS, min(MAX_REASONING_BUDGET_TOKENS, int(requested_tokens)))


def clamp_max_tokens(requested: int) -> int:
    return max(MIN_COMMENTARY_TOKENS, min(MAX_COMMENTARY_TOKENS, int(requested)))


def build_plane1_frozen_snapshot(record: BundleRunRecord) -> dict[str, Any]:
    """Create a read-only, serializable snapshot of Plane 1 verified bundle outputs."""
    conflicts = detect_cross_card_scalar_conflicts(record.cards)
    shared_missing, checklist = build_bundle_follow_up(record.cards)
    cards_summary: list[dict[str, Any]] = []
    for calc_id in record.calculator_ids:
        out = record.cards.get(calc_id)
        if out is None:
            continue
        last_guard = out.turns[-1].guard_result if out.turns else None
        cards_summary.append(
            {
                "calculator_id": out.calculator_id,
                "outcome": out.outcome,
                "result_completeness": out.result_completeness,
                "calculated_answer": out.calculated_answer,
                "provisional_answer": out.provisional_answer,
                "answer_bounds": (
                    out.answer_bounds.model_dump() if out.answer_bounds is not None else None
                ),
                "unmentioned_fields": list(out.unmentioned_fields),
                "normalized_params": (
                    dict(last_guard.normalized_params) if last_guard is not None else {}
                ),
                "parameter_provenance": dict(out.parameter_provenance),
                "clinical_flags": [f.flag_code for f in out.clinical_flags],
            }
        )
    return {
        "bundle_id": record.bundle_id,
        "temporal_mode": record.temporal_mode,
        "cards": cards_summary,
        "cross_card_scalar_conflicts": [c.model_dump() for c in conflicts],
        "shared_missing_scalars": [s.concept_id for s in shared_missing],
        "follow_up_missing_fields": [
            {"field_name": item.field_name, "calculators": item.calculator_ids}
            for item in checklist
        ],
    }


def build_commentary_payload(
    record: BundleRunRecord,
    req: CommentaryRequest,
    *,
    model_id: str,
    endpoint_url: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Build `/v1/chat/completions` streaming payload for Plane 2 commentary."""
    lang_name = _LANGUAGE_NAMES[req.language]
    system_prompt = (
        "You are a clinical reasoning assistant operating strictly in Plane 2 "
        "(Unverified AI Commentary, Research-Only). You receive a frozen JSON snapshot of "
        "Plane 1 Gate-verified clinical calculator outputs.\n"
        "STRICT RULES:\n"
        "1. NEVER recalculate, alter, or contradict the verified Plane 1 numbers or bounds.\n"
        "2. NEVER issue direct treatment prescriptions or definitive diagnoses.\n"
        "3. Focus on: (a) targeted history/exam questions to clarify missing/unmentioned "
        "criteria, (b) clinically relevant complementary scales to consider, and (c) key "
        "limitations, caveats, or cross-card scalar conflicts.\n"
        f"4. Respond concisely in {lang_name}."
    )

    snapshot_json = json.dumps(build_plane1_frozen_snapshot(record), ensure_ascii=False)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Frozen Plane 1 Verified Snapshot (read-only):\n{snapshot_json}",
        },
    ]

    # Cap multi-turn history to last 8 turns and <= 6000 total chars (zero reasoning_content)
    # so 6-card Cyrillic bundles + 1536 max completion tokens stay safely inside -c 8192.
    recent_turns = req.history[-MAX_COMMENTARY_HISTORY_TURNS:]
    bounded_reversed: list[dict[str, str]] = []
    used_chars = 0
    for turn in reversed(recent_turns):
        text = turn.content.strip()
        if not text:
            continue
        if bounded_reversed and (used_chars + len(text)) > MAX_COMMENTARY_HISTORY_CHARS:
            break
        remaining = MAX_COMMENTARY_HISTORY_CHARS - used_chars
        if len(text) > remaining:
            text = text[-remaining:]
        bounded_reversed.append({"role": turn.role, "content": text})
        used_chars += len(text)
    trimmed_history = list(reversed(bounded_reversed))
    messages.extend(trimmed_history)

    user_q = (req.user_question or "").strip()
    if user_q:
        messages.append({"role": "user", "content": user_q})
    elif not trimmed_history:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Summarize key clarifying questions for missing criteria, relevant "
                    "complementary scales, and important clinical caveats based on the snapshot."
                ),
            }
        )

    effective_profile = resolve_backend_profile(
        endpoint_url or req.endpoint_url or record.endpoint_url,
        req.backend_profile,
    )
    eff_budget = (
        clamp_reasoning_budget(req.deep_think, req.reasoning_budget_tokens)
        if effective_profile == "llama_server"
        else 0
    )
    base_max_tokens = clamp_max_tokens(req.max_tokens)
    effective_max_tokens = (
        min(base_max_tokens + eff_budget, MAX_COMMENTARY_TOKENS)
        if (req.deep_think and eff_budget > 0)
        else base_max_tokens
    )
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": effective_max_tokens,
        "stream": True,
    }
    if effective_profile == "llama_server":
        payload["cache_prompt"] = True
        if req.deep_think:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["reasoning_budget_tokens"] = eff_budget
            payload["thinking_budget_tokens"] = eff_budget
            payload["reasoning_budget_message"] = _DEFAULT_REASONING_BUDGET_MESSAGE
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_budget_tokens"] = 0
            payload["thinking_budget_tokens"] = 0

    return payload, eff_budget


async def stream_openai_commentary_events(
    endpoint_url: str,
    payload: dict[str, Any],
    *,
    timeout_sec: float | None = None,
) -> AsyncIterator[CommentaryStreamEvent]:
    """Stream OpenAI-compatible SSE deltas separated into reasoning_delta and content_delta."""
    url = f"{endpoint_url.rstrip('/')}/v1/chat/completions"
    effective_timeout = resolve_http_timeout_sec(timeout_sec)
    finish_reason: str | None = None
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(effective_timeout),
        follow_redirects=False,
    ) as client:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice0 = choices[0]
                if not isinstance(choice0, dict):
                    continue
                if choice0.get("finish_reason"):
                    finish_reason = str(choice0["finish_reason"])
                delta = choice0.get("delta")
                if not isinstance(delta, dict):
                    continue
                rc = delta.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    yield ("reasoning_delta", {"delta": rc, "unverified_plane": True})
                ct = delta.get("content")
                if isinstance(ct, str) and ct:
                    yield ("content_delta", {"delta": ct, "unverified_plane": True})

    yield (
        "commentary_completed",
        {"unverified_plane": True, "finish_reason": finish_reason or "stop"},
    )
