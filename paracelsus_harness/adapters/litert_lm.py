"""Optional in-process LiteRT-LM adapter for Paracelsus (`.litertlm` models)."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import os
import time
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, Literal

from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.models import TurnMetrics

logger = logging.getLogger(__name__)

LiteRTBackendName = Literal["cpu", "gpu", "npu"]
_INSTALL_HINT = "LiteRT-LM support requires optional extra: uv sync --extra litert"
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}

DEFAULT_LITERT_MAX_NUM_TOKENS = 8192
MIN_LITERT_MAX_NUM_TOKENS = 2048
MAX_LITERT_MAX_NUM_TOKENS = 16384
LITERT_MAX_TOKENS_ENV_VAR = "PARACELSUS_LITERT_MAX_TOKENS"


def resolve_litert_max_num_tokens(override: int | None = None) -> int:
    """Resolve LiteRT-LM ``max_num_tokens`` from an explicit override or env var.

    When ``override`` is provided, it must be an integer within ``[2048, 16384]``
    (otherwise ``ValueError`` is raised). When ``override`` is ``None``, reads
    ``PARACELSUS_LITERT_MAX_TOKENS``, clamping valid numeric values into
    ``[2048, 16384]`` and safely falling back to ``8192`` on empty, non-numeric,
    fractional, or non-finite values.
    """
    if override is not None:
        if isinstance(override, bool) or not isinstance(override, int):
            raise ValueError(
                f"litert_max_num_tokens override must be an integer, got {override!r}."
            )
        if override < MIN_LITERT_MAX_NUM_TOKENS or override > MAX_LITERT_MAX_NUM_TOKENS:
            raise ValueError(
                f"litert_max_num_tokens must be between {MIN_LITERT_MAX_NUM_TOKENS} "
                f"and {MAX_LITERT_MAX_NUM_TOKENS}, got {override}."
            )
        return override

    raw = os.environ.get(LITERT_MAX_TOKENS_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_LITERT_MAX_NUM_TOKENS
    try:
        parsed_int = int(raw)
    except ValueError:
        # Check whether it is a non-finite float or malformed text and fall back safely.
        try:
            parsed_float = float(raw)
        except ValueError:
            parsed_float = float("nan")
        if math.isfinite(parsed_float) and parsed_float.is_integer():
            parsed_int = int(parsed_float)
        else:
            logger.warning(
                "Ignoring invalid %s=%r; falling back to %d.",
                LITERT_MAX_TOKENS_ENV_VAR,
                raw,
                DEFAULT_LITERT_MAX_NUM_TOKENS,
            )
            return DEFAULT_LITERT_MAX_NUM_TOKENS

    clamped = max(MIN_LITERT_MAX_NUM_TOKENS, min(MAX_LITERT_MAX_NUM_TOKENS, parsed_int))
    if clamped != parsed_int:
        logger.warning(
            "Clamping %s=%d into [%d, %d] -> %d.",
            LITERT_MAX_TOKENS_ENV_VAR,
            parsed_int,
            MIN_LITERT_MAX_NUM_TOKENS,
            MAX_LITERT_MAX_NUM_TOKENS,
            clamped,
        )
    return clamped


def _import_litert_lm() -> ModuleType:
    """Lazily import `litert_lm` with an actionable installation hint."""
    try:
        return importlib.import_module("litert_lm")
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc


def _resolve_litert_version(litert_mod: ModuleType | None = None) -> str:
    """Resolve LiteRT-LM version, preferring module `__version__` before dist metadata."""
    if litert_mod is not None:
        mod_ver = getattr(litert_mod, "__version__", None)
        if isinstance(mod_ver, str) and mod_ver.strip():
            return f"litert-lm/{mod_ver.strip()}"
    for dist_name in ("litert-lm", "litert-lm-api"):
        try:
            return f"litert-lm/{importlib.metadata.version(dist_name)}"
        except importlib.metadata.PackageNotFoundError:
            continue
    return "litert-lm/unknown"


def _compute_cached_sha256(path: Path) -> str | None:
    """Compute and cache SHA-256 by `(resolved_path, size, mtime_ns)` when file exists."""
    try:
        st = path.stat()
    except OSError:
        return None
    cache_key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _SHA256_CACHE.get(cache_key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError as exc:
        logger.debug("Skipping LiteRT model SHA-256 computation: %s", type(exc).__name__)
        return None
    digest = h.hexdigest()
    _SHA256_CACHE[cache_key] = digest
    return digest


def _classify_terminal_runtime_error(exc: RuntimeError) -> str | None:
    """Classify narrow fail-closed resource/deadline RuntimeErrors; return None to re-raise."""
    err_msg = str(exc)
    err_lower = err_msg.lower()
    if "RESOURCE_EXHAUSTED" in err_msg or "context window is full" in err_lower:
        return "RESOURCE_EXHAUSTED"
    if "DEADLINE_EXCEEDED" in err_msg:
        return "DEADLINE_EXCEEDED"
    if "FAILED_PRECONDITION" in err_msg and (
        "available state entries" in err_lower or "context window" in err_lower
    ):
        return "STATE_ENTRIES_EXHAUSTED"
    return None


def _extract_message_text_checked(message: Any) -> tuple[str, bool]:
    """Extract raw assistant text from a LiteRT-LM Message and report shape validity."""
    if isinstance(message, str):
        return message, True
    content: Any = None
    has_content = False
    if isinstance(message, dict):
        if "content" in message:
            has_content = True
            content = message.get("content")
    elif hasattr(message, "content"):
        has_content = True
        content = message.content

    if has_content and isinstance(content, str):
        return content, True
    if has_content and isinstance(content, list):
        parts: list[str] = []
        unexpected_count = 0
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif hasattr(item, "text") and isinstance(item.text, str):
                parts.append(item.text)
            else:
                unexpected_count += 1
        if unexpected_count:
            logger.warning(
                "LiteRT message contained %d non-text content block(s); ignoring them.",
                unexpected_count,
            )
            if not parts:
                return "", False
        return "".join(parts), True

    logger.warning(
        "LiteRT message had unexpected structure (%s); returning empty text.",
        type(message).__name__,
    )
    return "", False


def _extract_message_text(message: Any) -> str:
    """Extract raw assistant text from a LiteRT-LM Message or mapping without repr fallbacks."""
    return _extract_message_text_checked(message)[0]


def _zero_metrics(total_latency_ms: float) -> TurnMetrics:
    return TurnMetrics(
        prompt_tokens=0,
        completion_tokens=0,
        cached_tokens=0,
        prefill_ms=0.0,
        decode_ms=0.0,
        total_latency_ms=total_latency_ms,
        decode_tok_s=0.0,
    )


def _extract_turn_metrics(conversation: Any, total_latency_ms: float) -> TurnMetrics:
    """Read LiteRT-LM BenchmarkInfo from conversation with safe zero fallbacks."""
    prompt_tokens = 0
    completion_tokens = 0
    prefill_ms = 0.0
    decode_ms = 0.0
    decode_tok_s = 0.0

    get_info = getattr(conversation, "get_benchmark_info", None)
    if callable(get_info):
        try:
            info = get_info()
            prompt_tokens = int(getattr(info, "last_prefill_token_count", 0) or 0)
            completion_tokens = int(getattr(info, "last_decode_token_count", 0) or 0)
            prefill_tok_s = float(getattr(info, "last_prefill_tokens_per_second", 0.0) or 0.0)
            decode_tok_s = float(getattr(info, "last_decode_tokens_per_second", 0.0) or 0.0)
            ttft_s = float(getattr(info, "time_to_first_token_in_second", 0.0) or 0.0)

            if prompt_tokens > 0 and prefill_tok_s > 0.0:
                prefill_ms = (prompt_tokens / prefill_tok_s) * 1000.0
            elif ttft_s > 0.0:
                prefill_ms = ttft_s * 1000.0

            if completion_tokens > 0 and decode_tok_s > 0.0:
                decode_ms = (completion_tokens / decode_tok_s) * 1000.0
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            logger.debug("Failed to read LiteRT benchmark metrics: %s", type(exc).__name__)

    return TurnMetrics(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=0,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        total_latency_ms=total_latency_ms,
        decode_tok_s=decode_tok_s,
    )


def _prepare_json_schema(
    schema: dict[str, Any] | str,
    *,
    compact_json_whitespace: bool,
) -> dict[str, Any] | str:
    """Inject llguidance compact-whitespace directive on a copy when enabled."""
    if not compact_json_whitespace:
        return schema
    if isinstance(schema, str):
        parsed = json.loads(schema)
        if isinstance(parsed, dict) and "x-guidance" not in parsed:
            updated = dict(parsed)
            updated["x-guidance"] = {"whitespace_pattern": "[ ]?"}
            return json.dumps(updated, separators=(",", ":"))
        return schema
    if "x-guidance" in schema:
        return schema
    updated = dict(schema)
    updated["x-guidance"] = {"whitespace_pattern": "[ ]?"}
    return updated


class LiteRTAdapter:
    """In-process ModelAdapter backed by `litert-lm` (`litert-lm-api>=0.20.0`)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        backend: LiteRTBackendName = "cpu",
        max_num_tokens: int = 8192,
        enable_thinking: bool = False,
        cache_dir: str | Path | None = None,
        no_repeat_ngram_size: int | None = 6,
        no_repeat_ngram_window: int = 16,
        compact_json_whitespace: bool = True,
        compute_sha256: bool = True,
        engine: Any | None = None,
        litert_module: ModuleType | None = None,
    ) -> None:
        if backend not in {"cpu", "gpu", "npu"}:
            raise ValueError(f"Unsupported LiteRT backend: {backend!r}")
        if max_num_tokens <= 0:
            raise ValueError("max_num_tokens must be strictly positive.")
        if no_repeat_ngram_size is not None and no_repeat_ngram_size <= 0:
            raise ValueError("no_repeat_ngram_size must be positive or None.")
        if no_repeat_ngram_window <= 0:
            raise ValueError("no_repeat_ngram_window must be strictly positive.")

        resolved_path = Path(model_path)
        if resolved_path.suffix.lower() != ".litertlm":
            raise ValueError(
                f"LiteRT model_path must have '.litertlm' extension, got: {resolved_path.name!r}"
            )
        if engine is None and not resolved_path.is_file():
            raise FileNotFoundError(f"LiteRT model file not found: {resolved_path}")

        self.model_path = resolved_path
        self.backend: LiteRTBackendName = backend
        self.max_num_tokens = max_num_tokens
        self.enable_thinking = enable_thinking
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.no_repeat_ngram_window = no_repeat_ngram_window
        self.compact_json_whitespace = compact_json_whitespace
        self.model_sha256: str | None = (
            _compute_cached_sha256(resolved_path) if compute_sha256 else None
        )

        self._owns_engine = engine is None
        self._litert_mod = litert_module
        if engine is not None:
            self._engine = engine
        else:
            mod = self._get_litert_module()
            backend_cls = getattr(mod.Backend, backend.upper())
            try:
                self._engine = mod.Engine(
                    model_path=str(resolved_path),
                    backend=backend_cls(),
                    max_num_tokens=max_num_tokens,
                    cache_dir=str(self.cache_dir) if self.cache_dir is not None else None,
                    enable_benchmark=True,
                )
            except RuntimeError as exc:
                if backend in {"gpu", "npu"}:
                    raise RuntimeError(
                        f"Failed to initialize LiteRT-LM on backend={backend!r}. "
                        "Retry with --litert-device cpu."
                    ) from exc
                raise

        base_ver = _resolve_litert_version(self._litert_mod)
        ngram_tag = (
            f"ngram={self.no_repeat_ngram_size}x{self.no_repeat_ngram_window}"
            if self.no_repeat_ngram_size is not None
            else "ngram=off"
        )
        self._runtime_version = f"{base_ver} ({ngram_tag})"

        self._conversation: Any | None = None
        self._active_case_id: str | None = None
        self._active_system_prompt: str | None = None
        self._active_constrained: bool | None = None
        self._active_temperature: float | None = None
        self._active_max_tokens: int | None = None
        self._active_history: list[tuple[str, str]] = []
        self._pending_case_id: str | None = None
        self._pending_turn_index: int = 0

    def _get_litert_module(self) -> ModuleType:
        if self._litert_mod is None:
            self._litert_mod = _import_litert_lm()
        return self._litert_mod

    def __enter__(self) -> LiteRTAdapter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _reset_conversation_state(self) -> None:
        self._conversation = None
        self._active_case_id = None
        self._active_system_prompt = None
        self._active_constrained = None
        self._active_temperature = None
        self._active_max_tokens = None
        self._active_history = []

    def _close_conversation(self) -> None:
        conv = self._conversation
        try:
            if conv is not None:
                close_fn = getattr(conv, "close", None)
                if callable(close_fn):
                    close_fn()
        finally:
            self._reset_conversation_state()

    def close_active_conversation(self) -> None:
        """Close any cached Plane 1 conversation before switching to isolated Plane 2."""
        self._close_conversation()

    def get_engine_and_module(self) -> tuple[Any, ModuleType]:
        """Return the active underlying LiteRT-LM Engine and imported module."""
        if self._engine is None:
            raise RuntimeError("LiteRTAdapter engine is closed.")
        return self._engine, self._get_litert_module()

    def close(self) -> None:
        """Close active conversation and underlying LiteRT-LM Engine if owned."""
        try:
            self._close_conversation()
        finally:
            if self._owns_engine and self._engine is not None:
                eng = self._engine
                self._engine = None
                close_fn = getattr(eng, "close", None)
                if callable(close_fn):
                    close_fn()

    def set_context(self, case_id: str, turn_index: int = 0) -> None:
        """Track case/turn boundaries to isolate cases and reuse KV cache on repair turns."""
        if turn_index == 0 or case_id != self._active_case_id:
            self._close_conversation()
        self._pending_case_id = case_id
        self._pending_turn_index = turn_index

    def _validate_messages(
        self, messages: list[dict[str, str]]
    ) -> tuple[str | None, list[tuple[str, str]], str]:
        if not messages:
            raise ValueError("messages must be non-empty.")
        if messages[-1].get("role") != "user":
            raise ValueError("Last message in messages must have role='user'.")
        for idx, msg in enumerate(messages):
            if idx > 0 and msg.get("role") == "system":
                raise ValueError("role='system' is only allowed at index 0.")
        has_system = messages[0].get("role") == "system"
        system_prompt: str | None = messages[0]["content"] if has_system else None
        prefix_start = 1 if has_system else 0
        history_prefix = [
            (m.get("role", ""), m.get("content", "")) for m in messages[prefix_start:-1]
        ]
        user_payload = messages[-1]["content"]
        return system_prompt, history_prefix, user_payload

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AdapterResponse:
        """Execute a turn via LiteRT-LM Conversation with optional LLGuidance JSON schema."""
        del schema_name  # Not required by LiteRT-LM ResponseFormat.json()
        try:
            if max_tokens <= 0:
                raise ValueError(f"max_tokens must be strictly positive, got {max_tokens}.")
            if max_tokens > self.max_num_tokens:
                raise ValueError(
                    f"max_tokens ({max_tokens}) cannot exceed max_num_tokens "
                    f"({self.max_num_tokens})."
                )
            if self.enable_thinking and json_schema is not None:
                raise ValueError(
                    "enable_thinking=True cannot be combined with constrained JSON schema "
                    "decoding in LiteRTAdapter."
                )

            system_prompt, history_prefix, user_payload = self._validate_messages(messages)
            mod = self._get_litert_module()
            wants_constrained = json_schema is not None

            if (
                wants_constrained
                and self.no_repeat_ngram_size is not None
                and not hasattr(mod, "NoRepeatNgramConfig")
            ):
                raise RuntimeError(
                    "LiteRT-LM module does not expose NoRepeatNgramConfig while "
                    f"no_repeat_ngram_size={self.no_repeat_ngram_size} is enabled. "
                    "Upgrade litert-lm or explicitly pass no_repeat_ngram_size=None."
                )

            thinking_cfg = mod.ThinkingConfig(
                enable_thinking=self.enable_thinking,
                thinking_token_budget=0 if not self.enable_thinking else -1,
            )
            sampler_cfg = mod.SamplerConfig(temperature=temperature)
            constrained_cfg = (
                mod.ConstrainedDecodingConfig(
                    enable=True,
                    provider=mod.LiteRtLmConstraintProviderType.LL_GUIDANCE,
                )
                if wants_constrained
                else None
            )

            need_new_conv = (
                self._conversation is None
                or self._pending_turn_index == 0
                or self._pending_case_id is None
                or self._pending_case_id != self._active_case_id
                or system_prompt != self._active_system_prompt
                or wants_constrained != self._active_constrained
                or temperature != self._active_temperature
                or max_tokens != self._active_max_tokens
                or history_prefix != self._active_history
            )

            if need_new_conv and history_prefix:
                raise ValueError(
                    f"LiteRTAdapter cannot initialize a new conversation with "
                    f"{len(history_prefix)} prior history message(s): LiteRT-LM conversations do "
                    "not support replaying arbitrary multi-turn history. Keep case_id, "
                    "system_prompt, constrained mode, temperature, and max_tokens consistent "
                    "across repair turns via set_context()."
                )

            t0 = time.perf_counter()
            if need_new_conv:
                self._close_conversation()
                create_kwargs: dict[str, Any] = {
                    "system_message": system_prompt,
                    "thinking_config": thinking_cfg,
                    "sampler_config": sampler_cfg,
                    "max_output_tokens": max_tokens,
                }
                if constrained_cfg is not None:
                    create_kwargs["constrained_decoding_config"] = constrained_cfg
                try:
                    self._conversation = self._engine.create_conversation(**create_kwargs)
                except RuntimeError as exc:
                    code = _classify_terminal_runtime_error(exc)
                    if code is not None:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        logger.warning(
                            "LiteRT create_conversation failed fail-closed (%s).", code
                        )
                        self._reset_conversation_state()
                        return AdapterResponse(
                            raw_text="",
                            metrics=_zero_metrics(elapsed_ms),
                            llama_server_version=self._runtime_version,
                            terminal_error_code=code,
                            model_sha256=self.model_sha256,
                        )
                    raise
                self._active_case_id = self._pending_case_id
                self._active_system_prompt = system_prompt
                self._active_constrained = wants_constrained
                self._active_temperature = temperature
                self._active_max_tokens = max_tokens
                self._active_history = []

            assert self._conversation is not None
            send_kwargs: dict[str, Any] = {
                "max_output_tokens": max_tokens,
                "thinking_config": thinking_cfg,
            }
            if json_schema is not None:
                prepared_schema = _prepare_json_schema(
                    json_schema,
                    compact_json_whitespace=self.compact_json_whitespace,
                )
                send_kwargs["response_format"] = mod.ResponseFormat.json(prepared_schema)
                if self.no_repeat_ngram_size is not None:
                    send_kwargs["no_repeat_ngram_config"] = mod.NoRepeatNgramConfig(
                        no_repeat_ngram_size=self.no_repeat_ngram_size,
                        window_size=self.no_repeat_ngram_window,
                    )

            try:
                raw_message = self._conversation.send_message(user_payload, **send_kwargs)
            except RuntimeError as exc:
                code = _classify_terminal_runtime_error(exc)
                if code is not None:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    logger.warning("LiteRT send_message failed fail-closed (%s).", code)
                    self._close_conversation()
                    return AdapterResponse(
                        raw_text="",
                        metrics=_zero_metrics(elapsed_ms),
                        llama_server_version=self._runtime_version,
                        terminal_error_code=code,
                        model_sha256=self.model_sha256,
                    )
                raise
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            raw_text, shape_ok = _extract_message_text_checked(raw_message)
            if not shape_ok:
                self._close_conversation()
                return AdapterResponse(
                    raw_text="",
                    metrics=_zero_metrics(elapsed_ms),
                    llama_server_version=self._runtime_version,
                    terminal_error_code="UNEXPECTED_MESSAGE_SHAPE",
                    model_sha256=self.model_sha256,
                )
            metrics = _extract_turn_metrics(self._conversation, elapsed_ms)
            self._active_history.append(("user", user_payload))
            self._active_history.append(("assistant", raw_text))
            return AdapterResponse(
                raw_text=raw_text,
                metrics=metrics,
                llama_server_version=self._runtime_version,
                model_sha256=self.model_sha256,
            )
        finally:
            self._pending_case_id = None
            self._pending_turn_index = 0
