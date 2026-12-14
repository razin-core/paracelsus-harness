"""Optional in-process LiteRT-LM adapter for Paracelsus (`.litertlm` models)."""

from __future__ import annotations

import importlib
import importlib.metadata
import time
from types import ModuleType, TracebackType
from typing import Any, Literal

from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.models import TurnMetrics

LiteRTBackendName = Literal["cpu", "gpu", "npu"]
_INSTALL_HINT = "LiteRT-LM support requires optional extra: uv sync --extra litert"


def _import_litert_lm() -> ModuleType:
    """Lazily import `litert_lm` with an actionable installation hint."""
    try:
        return importlib.import_module("litert_lm")
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc


def _resolve_litert_version(litert_mod: ModuleType | None = None) -> str:
    for dist_name in ("litert-lm", "litert-lm-api"):
        try:
            return f"litert-lm/{importlib.metadata.version(dist_name)}"
        except importlib.metadata.PackageNotFoundError:
            continue
    if litert_mod is not None and isinstance(getattr(litert_mod, "__version__", None), str):
        return f"litert-lm/{litert_mod.__version__}"
    return "litert-lm/unknown"


def _extract_message_text(message: Any) -> str:
    """Extract raw assistant text from a LiteRT-LM Message or mapping."""
    if isinstance(message, str):
        return message
    content: Any = None
    if isinstance(message, dict):
        content = message.get("content")
    elif hasattr(message, "content"):
        content = message.content

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif hasattr(item, "text") and isinstance(item.text, str):
                parts.append(item.text)
            else:
                parts.append(str(item))
        return "".join(parts)
    if content is not None:
        return str(content)
    return str(message)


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
        except Exception:
            pass

    return TurnMetrics(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=0,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        total_latency_ms=total_latency_ms,
        decode_tok_s=decode_tok_s,
    )


class LiteRTAdapter:
    """In-process ModelAdapter backed by `litert-lm` (`litert-lm-api>=0.20.0`)."""

    def __init__(
        self,
        model_path: str | Any,
        *,
        backend: LiteRTBackendName = "gpu",
        max_num_tokens: int = 8192,
        enable_thinking: bool = False,
        cache_dir: str | Any | None = None,
        no_repeat_ngram_size: int | None = 6,
        no_repeat_ngram_window: int = 16,
        engine: Any | None = None,
        litert_module: ModuleType | None = None,
    ) -> None:
        from pathlib import Path

        if backend not in {"cpu", "gpu", "npu"}:
            raise ValueError(f"Unsupported LiteRT backend: {backend!r}")
        if max_num_tokens <= 0:
            raise ValueError("max_num_tokens must be strictly positive.")
        if no_repeat_ngram_size is not None and no_repeat_ngram_size <= 0:
            raise ValueError("no_repeat_ngram_size must be positive or None.")
        if no_repeat_ngram_window <= 0:
            raise ValueError("no_repeat_ngram_window must be strictly positive.")

        resolved_path = Path(model_path)
        if resolved_path.suffix != ".litertlm":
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

        self._owns_engine = engine is None
        self._litert_mod = litert_module
        if engine is not None:
            self._engine = engine
        else:
            mod = self._get_litert_module()
            backend_cls = getattr(mod.Backend, backend.upper())
            self._engine = mod.Engine(
                model_path=str(resolved_path),
                backend=backend_cls(),
                max_num_tokens=max_num_tokens,
                cache_dir=str(self.cache_dir) if self.cache_dir is not None else None,
                enable_benchmark=True,
            )

        self._runtime_version = _resolve_litert_version(self._litert_mod)
        self._conversation: Any | None = None
        self._active_case_id: str | None = None
        self._active_system_prompt: str | None = None
        self._active_constrained: bool | None = None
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

    def _close_conversation(self) -> None:
        if self._conversation is not None:
            close_fn = getattr(self._conversation, "close", None)
            if callable(close_fn):
                close_fn()
            self._conversation = None
        self._active_case_id = None
        self._active_system_prompt = None
        self._active_constrained = None

    def close(self) -> None:
        """Close active conversation and underlying LiteRT-LM Engine if owned."""
        self._close_conversation()
        if self._owns_engine and self._engine is not None:
            close_fn = getattr(self._engine, "close", None)
            if callable(close_fn):
                close_fn()
            self._engine = None

    def set_context(self, case_id: str, turn_index: int = 0) -> None:
        """Track case/turn boundaries to isolate cases and reuse KV cache on repair turns."""
        if turn_index == 0 or case_id != self._active_case_id:
            self._close_conversation()
        self._pending_case_id = case_id
        self._pending_turn_index = turn_index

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
        if not messages:
            raise ValueError("messages must be non-empty.")

        mod = self._get_litert_module()
        system_prompt: str | None = (
            messages[0]["content"] if messages[0].get("role") == "system" else None
        )
        user_payload = messages[-1]["content"]
        wants_constrained = json_schema is not None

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
            or self._pending_case_id != self._active_case_id
            or system_prompt != self._active_system_prompt
            or wants_constrained != self._active_constrained
        )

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
            self._conversation = self._engine.create_conversation(**create_kwargs)
            self._active_case_id = self._pending_case_id
            self._active_system_prompt = system_prompt
            self._active_constrained = wants_constrained

        assert self._conversation is not None
        send_kwargs: dict[str, Any] = {
            "max_output_tokens": max_tokens,
            "thinking_config": thinking_cfg,
        }
        if json_schema is not None:
            send_kwargs["response_format"] = mod.ResponseFormat.json(json_schema)
            if self.no_repeat_ngram_size is not None and hasattr(mod, "NoRepeatNgramConfig"):
                send_kwargs["no_repeat_ngram_config"] = mod.NoRepeatNgramConfig(
                    no_repeat_ngram_size=self.no_repeat_ngram_size,
                    window_size=self.no_repeat_ngram_window,
                )

        t0 = time.perf_counter()
        try:
            raw_message = self._conversation.send_message(user_payload, **send_kwargs)
        except RuntimeError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = str(exc)
            err_lower = err_msg.lower()
            if (
                "RESOURCE_EXHAUSTED" in err_msg
                or "DEADLINE_EXCEEDED" in err_msg
                or "FAILED_PRECONDITION" in err_msg
                or "context window is full" in err_lower
                or "available state entries" in err_lower
                or "timeout" in err_lower
            ):
                metrics = _extract_turn_metrics(self._conversation, elapsed_ms)
                self._close_conversation()
                return AdapterResponse(
                    raw_text="",
                    metrics=metrics,
                    llama_server_version=self._runtime_version,
                )
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = _extract_message_text(raw_message)
        metrics = _extract_turn_metrics(self._conversation, elapsed_ms)
        return AdapterResponse(
            raw_text=raw_text,
            metrics=metrics,
            llama_server_version=self._runtime_version,
        )
