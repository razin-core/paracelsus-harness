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

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from paracelsus_harness.adapters.litert_lm import (
    MAX_LITERT_MAX_NUM_TOKENS,
    MIN_LITERT_MAX_NUM_TOKENS,
    resolve_litert_max_num_tokens,
)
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

CommentaryBackend = Literal["openai_compat", "litert"]
CommentaryLanguage = Literal["en", "uk", "ru"]
CommentaryStreamEvent = tuple[str, dict[str, Any]]

MIN_REASONING_BUDGET_TOKENS = 64
MAX_REASONING_BUDGET_TOKENS = 512
MAX_COMMENTARY_HISTORY_TURNS = 8
MAX_COMMENTARY_HISTORY_CHARS = 6000
MAX_LITERT_COMMENTARY_HISTORY_CHARS = 3500
LITERT_LOW_RAM_HISTORY_CHARS = 1200
LITERT_MID_RAM_HISTORY_CHARS = 3500
LITERT_HIGH_RAM_HISTORY_CHARS = 6000
DEFAULT_COMMENTARY_MAX_TOKENS = 768
MAX_LITERT_COMMENTARY_TOKENS = 512
LITERT_LOW_RAM_MAX_TOKENS = 384
LITERT_MID_RAM_MAX_TOKENS = 512
LITERT_HIGH_RAM_MAX_TOKENS = 768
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
    backend: CommentaryBackend | None = None
    endpoint_url: str | None = None
    model_id: str | None = None
    backend_profile: BackendProfile | None = None
    litert_model_path: str | None = None
    litert_device: Literal["cpu", "gpu", "npu"] | None = None
    litert_max_num_tokens: int | None = Field(
        default=None,
        ge=MIN_LITERT_MAX_NUM_TOKENS,
        le=MAX_LITERT_MAX_NUM_TOKENS,
    )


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


def build_commentary_messages(
    record: BundleRunRecord,
    req: CommentaryRequest,
    *,
    max_history_chars: int = MAX_COMMENTARY_HISTORY_CHARS,
) -> list[dict[str, str]]:
    """Build bounded chat messages from a frozen read-only Plane 1 snapshot + history."""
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

    # Cap multi-turn history to last 8 turns and <= max_history_chars (zero reasoning_content).
    recent_turns = req.history[-MAX_COMMENTARY_HISTORY_TURNS:]
    bounded_reversed: list[dict[str, str]] = []
    used_chars = 0
    for turn in reversed(recent_turns):
        text = turn.content.strip()
        if not text:
            continue
        if bounded_reversed and (used_chars + len(text)) > max_history_chars:
            break
        remaining = max_history_chars - used_chars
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
    return messages


def build_commentary_payload(
    record: BundleRunRecord,
    req: CommentaryRequest,
    *,
    model_id: str,
    endpoint_url: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Build `/v1/chat/completions` streaming payload for Plane 2 commentary."""
    messages = build_commentary_messages(
        record, req, max_history_chars=MAX_COMMENTARY_HISTORY_CHARS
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


def resolve_litert_commentary_limits(max_num_tokens: int | None = None) -> tuple[int, int]:
    """Scale LiteRT-LM Plane 2 ``(history_chars, max_output_tokens)`` to KV cache budget."""
    effective_kv = resolve_litert_max_num_tokens(max_num_tokens)
    if effective_kv <= 2048:
        return LITERT_LOW_RAM_HISTORY_CHARS, LITERT_LOW_RAM_MAX_TOKENS
    if effective_kv <= 4096:
        return LITERT_MID_RAM_HISTORY_CHARS, LITERT_MID_RAM_MAX_TOKENS
    return LITERT_HIGH_RAM_HISTORY_CHARS, LITERT_HIGH_RAM_MAX_TOKENS


def build_litert_commentary_inputs(
    record: BundleRunRecord,
    req: CommentaryRequest,
    *,
    max_num_tokens: int | None = None,
) -> tuple[str, list[dict[str, Any]], str, int]:
    """Build LiteRT-LM Plane 2 inputs dynamically scaled to ``effective_max_num_tokens``.

    Returns ``(system_prompt, history_messages, final_user_message, max_output_tokens)``.
    Thinking is always disabled (``enable_thinking=False``) on LiteRT-LM regardless of
    ``req.deep_think``.
    """
    override_kv = (
        max_num_tokens
        if max_num_tokens is not None
        else (
            req.litert_max_num_tokens
            if req.litert_max_num_tokens is not None
            else record.litert_max_num_tokens
        )
    )
    history_chars, max_tokens_cap = resolve_litert_commentary_limits(override_kv)
    messages = build_commentary_messages(
        record, req, max_history_chars=history_chars
    )
    system_prompt = messages[0]["content"]
    history_messages: list[dict[str, Any]] = [
        {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
        for m in messages[1:-1]
    ]
    final_user_message = messages[-1]["content"]
    max_output_tokens = min(clamp_max_tokens(req.max_tokens), max_tokens_cap)
    return system_prompt, history_messages, final_user_message, max_output_tokens


def extract_litert_chunk_text(chunk: Any) -> str:
    """Defensively extract text from a streamed LiteRT-LM Message chunk.

    In ``litert-lm 0.21.0``, ``send_message_stream`` / ``send_message_async`` yields
    incremental delta Messages shaped like
    ``{'role': 'assistant', 'content': [{'type': 'text', 'text': '...'}]}``.
    Only ``type == 'text'`` items with non-empty string text are accepted.
    """
    if isinstance(chunk, str):
        return chunk
    content: Any = (
        chunk.get("content") if isinstance(chunk, dict) else getattr(chunk, "content", None)
    )
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text = item.get("text")
                    if isinstance(text, str) and text:
                        parts.append(text)
            elif hasattr(item, "text"):
                item_type = getattr(item, "type", None)
                text = getattr(item, "text", None)
                if (
                    (item_type is None or str(item_type).lower() in {"text", "contenttype.text"})
                    and isinstance(text, str)
                    and text
                ):
                    parts.append(text)
        return "".join(parts)
    return ""


async def stream_litert_commentary_events(
    *,
    adapter: Any,
    engine_lock: threading.Lock,
    system_prompt: str,
    history_messages: list[dict[str, Any]],
    user_message: str,
    max_output_tokens: int,
    timeout_sec: float | None = None,
) -> AsyncIterator[CommentaryStreamEvent]:
    """Stream Plane 2 commentary from a cached in-process LiteRT-LM Engine.

    Thread-safety contract (mandatory to prevent C++ abort/segfault in litert-lm 0.21.0):
    1. Caller acquires ``engine_lock`` BEFORE invoking this generator and transfers lock
       ownership to it.
    2. ``create_conversation``, streaming iteration, and ``conv.close()`` execute strictly
       on a single dedicated worker thread.
    3. The asyncio thread ONLY calls ``conv.cancel_process()`` (synchronized with
       ``conv_ref_lock`` so it never races ``conv.close()``), never ``conv.close()``.
    4. The worker thread's ``finally`` block closes ``conv`` FIRST and releases
       ``engine_lock`` STRICTLY AFTER ``conv.close()`` finishes.
    """
    loop = asyncio.get_running_loop()
    effective_timeout = resolve_http_timeout_sec(timeout_sec)
    deadline = time.monotonic() + effective_timeout
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    cancel_requested = threading.Event()
    conv_ref_lock = threading.Lock()
    active_conv: list[Any] = [None]

    def _request_cancel() -> None:
        cancel_requested.set()
        with conv_ref_lock:
            conv = active_conv[0]
            if conv is not None:
                cancel_fn = getattr(conv, "cancel_process", None)
                if callable(cancel_fn):
                    with suppress(Exception):
                        cancel_fn()

    def _worker() -> None:
        conv: Any | None = None
        try:
            if cancel_requested.is_set():
                return
            close_prev = getattr(adapter, "close_active_conversation", None)
            if callable(close_prev):
                close_prev()
            engine, mod = adapter.get_engine_and_module()
            thinking_cfg = mod.ThinkingConfig(
                enable_thinking=False,
                thinking_token_budget=0,
            )
            sampler_cfg = mod.SamplerConfig(temperature=0.2)
            create_kwargs: dict[str, Any] = {
                "system_message": system_prompt,
                "thinking_config": thinking_cfg,
                "sampler_config": sampler_cfg,
                "max_output_tokens": max_output_tokens,
            }
            if history_messages:
                create_kwargs["messages"] = history_messages
            conv = engine.create_conversation(**create_kwargs)
            with conv_ref_lock:
                active_conv[0] = conv
            if cancel_requested.is_set():
                cancel_fn = getattr(conv, "cancel_process", None)
                if callable(cancel_fn):
                    with suppress(Exception):
                        cancel_fn()
                return

            stream_fn = getattr(conv, "send_message_stream", None)
            if not callable(stream_fn):
                stream_fn = conv.send_message_async
            stream_iter = stream_fn(
                user_message,
                max_output_tokens=max_output_tokens,
                thinking_config=thinking_cfg,
            )
            for chunk in stream_iter:
                if cancel_requested.is_set():
                    break
                delta = extract_litert_chunk_text(chunk)
                if delta:
                    loop.call_soon_threadsafe(queue.put_nowait, ("delta", delta))
            if not cancel_requested.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, ("done", "stop"))
        except Exception as exc:
            if not cancel_requested.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            with conv_ref_lock:
                active_conv[0] = None
            if conv is not None:
                close_fn = getattr(conv, "close", None)
                if callable(close_fn):
                    with suppress(Exception):
                        close_fn()
            engine_lock.release()
            loop.call_soon_threadsafe(queue.put_nowait, ("sentinel", None))

    worker = threading.Thread(
        target=_worker,
        name="paracelsus-litert-plane2",
        daemon=True,
    )
    try:
        worker.start()
    except Exception:
        engine_lock.release()
        raise

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                _request_cancel()
                await asyncio.to_thread(worker.join)
                yield (
                    "commentary_error",
                    {
                        "unverified_plane": True,
                        "message": "LiteRT-LM commentary timed out.",
                    },
                )
                return
            try:
                kind, value = await asyncio.wait_for(queue.get(), timeout=remaining)
            except TimeoutError:
                _request_cancel()
                await asyncio.to_thread(worker.join)
                yield (
                    "commentary_error",
                    {
                        "unverified_plane": True,
                        "message": "LiteRT-LM commentary timed out.",
                    },
                )
                return
            if kind == "sentinel":
                return
            if kind == "delta":
                yield ("content_delta", {"delta": str(value), "unverified_plane": True})
            elif kind == "done":
                yield (
                    "commentary_completed",
                    {"unverified_plane": True, "finish_reason": str(value)},
                )
            elif kind == "error":
                exc_obj = value
                err_text = str(exc_obj).lower()
                if "resource_exhausted" in err_text or "context window" in err_text:
                    msg = (
                        "LiteRT-LM context window exceeded; shorten history or start a "
                        "fresh commentary turn."
                    )
                else:
                    msg = f"LiteRT-LM commentary failed: {type(exc_obj).__name__}"
                yield ("commentary_error", {"unverified_plane": True, "message": msg})
                return
    finally:
        if worker.is_alive():
            _request_cancel()
            await asyncio.to_thread(worker.join)
