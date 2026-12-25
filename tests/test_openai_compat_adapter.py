"""Unit tests for OpenAICompatibleAdapter KV-cache token accounting and 429/500 retry policy."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from paracelsus_harness.adapters.openai_compat import (
    _MAX_RETRY_AFTER_SEC,
    OpenAICompatibleAdapter,
)


def _ok_body(
    *,
    content: str = "{}",
    timings: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "choices": [{"message": {"content": content}}],
    }
    if timings is not None:
        body["timings"] = timings
    if usage is not None:
        body["usage"] = usage
    return body


@pytest.mark.parametrize(
    ("timings", "usage", "exp_prompt", "exp_cached"),
    [
        ({"prompt_n": 30, "cache_n": 180}, {"prompt_tokens": 210}, 210, 180),
        ({"prompt_n": 30, "cache_n": 180}, None, 210, 180),
        (None, {"prompt_tokens": 200, "prompt_tokens_details": {"cached_tokens": 120}}, 200, 120),
    ],
)
def test_openai_compat_kv_cache_prompt_tokens_accounting(
    timings: dict[str, Any] | None,
    usage: dict[str, Any] | None,
    exp_prompt: int,
    exp_cached: int,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_body(timings=timings, usage=usage), request=request)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = OpenAICompatibleAdapter(
        "http://127.0.0.1:8080",
        "test-model",
        client=client,
    )
    resp = adapter.complete([{"role": "user", "content": "hi"}])
    assert resp.metrics.prompt_tokens == exp_prompt
    assert resp.metrics.cached_tokens == exp_cached
    assert resp.metrics.prompt_tokens >= resp.metrics.cached_tokens


def test_openai_compat_retries_429_respecting_retry_after_and_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("paracelsus_harness.adapters.openai_compat.time.sleep", sleeps.append)

    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "2"}),
            httpx.Response(429, headers={"Retry-After": "9999"}),
            httpx.Response(200, json=_ok_body(content='{"ok": true}')),
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        resp = next(responses)
        resp.request = request
        return resp

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = OpenAICompatibleAdapter(
        "http://127.0.0.1:8080",
        "test-model",
        max_retries=3,
        retry_backoff_sec=0.25,
        client=client,
    )
    out = adapter.complete([{"role": "user", "content": "hi"}])
    assert out.raw_text == '{"ok": true}'
    assert sleeps == [2.0, _MAX_RETRY_AFTER_SEC]


def test_openai_compat_does_not_retry_http_500(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    sleeps: list[float] = []
    monkeypatch.setattr("paracelsus_harness.adapters.openai_compat.time.sleep", sleeps.append)

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, text="context overflow", request=request)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = OpenAICompatibleAdapter(
        "http://127.0.0.1:8080",
        "test-model",
        max_retries=3,
        retry_backoff_sec=0.25,
        client=client,
    )
    with pytest.raises(httpx.HTTPStatusError):
        adapter.complete([{"role": "user", "content": "hi"}])
    assert calls == 1
    assert sleeps == []
