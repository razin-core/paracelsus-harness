"""OpenAI-compatible HTTP adapter for llama-server / local inference endpoints."""

from __future__ import annotations

import time
from types import TracebackType
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.models import TurnMetrics

BackendProfile = Literal["llama_server", "openai_strict"]
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB hard upper bound on response body
_RETRYABLE_STATUS_CODES = frozenset({502, 503, 504})


def _validate_base_url(base_url: str) -> str:
    stripped = base_url.strip().rstrip("/")
    parsed = urlparse(stripped)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            f"Unsupported URL scheme {parsed.scheme!r}; only 'http' and 'https' are allowed."
        )
    if not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Invalid base_url (missing host): {base_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Embedded credentials in base_url are disallowed.")
    return stripped


class OpenAICompatibleAdapter:
    """HTTP adapter targeting OpenAI-compatible `/v1/chat/completions` (llama-server)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_sec: float = 120.0,
        cache_prompt: bool = True,
        backend_profile: BackendProfile = "llama_server",
        max_retries: int = 3,
        retry_backoff_sec: float = 0.25,
        client: httpx.Client | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a non-empty string.")
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be strictly positive.")
        if backend_profile not in {"llama_server", "openai_strict"}:
            raise ValueError(f"Unsupported backend_profile: {backend_profile!r}")
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1.")
        if retry_backoff_sec < 0:
            raise ValueError("retry_backoff_sec must be >= 0.")

        self.base_url = _validate_base_url(base_url)
        self.model = model
        self.cache_prompt = cache_prompt
        self.backend_profile: BackendProfile = backend_profile
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self._owns_client = client is None
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key is not None and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        self._client = (
            client
            if client is not None
            else httpx.Client(
                timeout=httpx.Timeout(timeout_sec),
                headers=headers,
                follow_redirects=False,
            )
        )

    def __enter__(self) -> OpenAICompatibleAdapter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx.Client if owned by this adapter."""
        if self._owns_client:
            self._client.close()

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AdapterResponse:
        """Send a deterministic chat completion request to `/v1/chat/completions`."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.backend_profile == "llama_server":
            payload["cache_prompt"] = self.cache_prompt
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name or "paracelsus_extraction",
                    "strict": True,
                    "schema": json_schema,
                },
            }

        endpoint = f"{self.base_url}/v1/chat/completions"
        response: httpx.Response | None = None
        elapsed_ms = 0.0
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                response = self._client.post(endpoint, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            except httpx.TransportError:
                if attempt + 1 >= self.max_retries:
                    raise
                if self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < self.max_retries:
                if self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                continue
            break

        assert response is not None
        response.raise_for_status()

        if len(response.content) > _MAX_RESPONSE_BYTES:
            raise ValueError(
                f"Response size ({len(response.content)} bytes) exceeds "
                f"limit ({_MAX_RESPONSE_BYTES} bytes)."
            )

        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("Malformed completion response: expected JSON object.")

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Malformed completion response: missing non-empty 'choices'.")
        message = choices[0].get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Malformed completion response: missing choices[0].message.content.")
        raw_text: str = message["content"]

        raw_timings = body.get("timings")
        timings: dict[str, Any] = raw_timings if isinstance(raw_timings, dict) else {}
        raw_usage = body.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}

        prompt_tokens = int(
            timings.get("prompt_n", usage.get("prompt_tokens", 0)) or 0
        )
        completion_tokens = int(
            timings.get("predicted_n", usage.get("completion_tokens", 0)) or 0
        )
        cached_tokens = int(timings.get("cache_n", 0) or 0)
        prefill_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
        decode_ms = float(timings.get("predicted_ms", 0.0) or 0.0)
        decode_tok_s = float(timings.get("predicted_per_second", 0.0) or 0.0)
        if decode_tok_s == 0.0 and decode_ms > 0.0 and completion_tokens > 0:
            decode_tok_s = completion_tokens / (decode_ms / 1000.0)

        server_version: str | None = None
        if isinstance(body.get("system_fingerprint"), str):
            server_version = body["system_fingerprint"]
        elif "server" in response.headers:
            server_version = response.headers["server"]

        metrics = TurnMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            total_latency_ms=elapsed_ms,
            decode_tok_s=decode_tok_s,
        )
        return AdapterResponse(
            raw_text=raw_text,
            metrics=metrics,
            llama_server_version=server_version,
        )
