"""Offline tests for PR #40: LiteRT-LM Plane 2 commentary streaming, locking, and cancellation."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from paracelsus_harness.adapters.litert_lm import (  # noqa: E402
    DEFAULT_LITERT_MAX_NUM_TOKENS,
    MAX_LITERT_MAX_NUM_TOKENS,
    MIN_LITERT_MAX_NUM_TOKENS,
    resolve_litert_max_num_tokens,
)
from paracelsus_harness.adapters.replay import ReplayAdapter  # noqa: E402
from paracelsus_harness.bundles import BundleRunRecord, InMemoryBundleStore  # noqa: E402
from paracelsus_harness.engine import ParacelsusEngine  # noqa: E402
from paracelsus_harness.ui.commentary import (  # noqa: E402
    MAX_LITERT_COMMENTARY_HISTORY_CHARS,
    MAX_LITERT_COMMENTARY_TOKENS,
    ChatHistoryTurn,
    CommentaryRequest,
    build_litert_commentary_inputs,
    extract_litert_chunk_text,
    resolve_litert_commentary_limits,
    stream_litert_commentary_events,
)
from paracelsus_harness.ui.server import (  # noqa: E402
    LiteRTEngineBusyError,
    _LiteRTAdapterCache,
    create_app,
)


def _make_sample_record(model_path: str) -> BundleRunRecord:
    valid_map_json = json.dumps(
        {
            "extraction_notes": "bp",
            "parameters": {
                "sbp": {
                    "status": "present",
                    "raw_quote": "BP 120/80 mmHg",
                    "value": 120.0,
                    "unit": "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "BP 120/80 mmHg",
                    "value": 80.0,
                    "unit": "mmHg",
                },
            },
        }
    )
    out = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[valid_map_json]),
        model_id="medgemma-2-e4b-it.litertlm",
        max_repair_turns=0,
    ).run_case(
        case_id="b_litert_map",
        calculator_id="map",
        patient_note="BP 120/80 mmHg.",
    )
    return BundleRunRecord(
        bundle_run_id="bundle_litert_01",
        bundle_id="custom",
        calculator_ids=["map"],
        patient_note="BP 120/80 mmHg.",
        temporal_mode="admission_baseline",
        endpoint_url="http://127.0.0.1:8080",
        backend="litert",
        model_id="medgemma-2-e4b-it.litertlm",
        litert_model_path=model_path,
        litert_device="cpu",
        cards={"map": out},
    )


class _FakeLiteRTModule:
    @staticmethod
    def ThinkingConfig(*, enable_thinking: bool = True, thinking_token_budget: int = -1) -> Any:
        return SimpleNamespace(
            enable_thinking=enable_thinking,
            thinking_token_budget=thinking_token_budget,
        )

    @staticmethod
    def SamplerConfig(*, temperature: float = 0.2) -> Any:
        return SimpleNamespace(temperature=temperature)


class _FakeConversation:
    def __init__(
        self,
        *,
        chunks: list[Any],
        events_log: list[tuple[str, int]],
        delay_per_chunk: float = 0.0,
        raise_on_stream: Exception | None = None,
        lock_ref: threading.Lock | None = None,
    ) -> None:
        self._chunks = chunks
        self._events_log = events_log
        self._delay_per_chunk = delay_per_chunk
        self._raise_on_stream = raise_on_stream
        self._lock_ref = lock_ref
        self.cancelled = threading.Event()
        self.closed = False
        self.close_saw_lock_held: bool | None = None

    def send_message_stream(
        self,
        user_msg: str,
        *,
        max_output_tokens: int | None = None,
        thinking_config: Any = None,
    ) -> Iterator[Any]:
        self._events_log.append(("stream_start", threading.get_ident()))
        if self._raise_on_stream is not None:
            raise self._raise_on_stream
        for chunk in self._chunks:
            if self._delay_per_chunk > 0:
                self.cancelled.wait(self._delay_per_chunk)
            if self.cancelled.is_set():
                break
            yield chunk

    def cancel_process(self) -> None:
        self._events_log.append(("cancel_process", threading.get_ident()))
        self.cancelled.set()

    def close(self) -> None:
        self.closed = True
        if self._lock_ref is not None:
            self.close_saw_lock_held = self._lock_ref.locked()
        self._events_log.append(("conv_close", threading.get_ident()))


class _FakeEngine:
    def __init__(
        self,
        *,
        conv_factory: Any,
        events_log: list[tuple[str, int]],
        prefill_delay: float = 0.0,
    ) -> None:
        self._conv_factory = conv_factory
        self._events_log = events_log
        self._prefill_delay = prefill_delay
        self.created_kwargs: list[dict[str, Any]] = []
        self.closed = False

    def create_conversation(self, **kwargs: Any) -> _FakeConversation:
        self._events_log.append(("create_conversation", threading.get_ident()))
        self.created_kwargs.append(kwargs)
        if self._prefill_delay > 0:
            time.sleep(self._prefill_delay)
        conv: _FakeConversation = self._conv_factory()
        return conv

    def close(self) -> None:
        self.closed = True
        self._events_log.append(("engine_close", threading.get_ident()))


class _FakeLiteRTAdapter:
    def __init__(self, engine: _FakeEngine, events_log: list[tuple[str, int]]) -> None:
        self._engine = engine
        self._mod = _FakeLiteRTModule()
        self._events_log = events_log
        self.prev_conv_closed = 0

    def close_active_conversation(self) -> None:
        self.prev_conv_closed += 1

    def get_engine_and_module(self) -> tuple[Any, Any]:
        return self._engine, self._mod

    def close(self) -> None:
        self._engine.close()


def test_litert_commentary_happy_path_streaming_and_no_thinking(tmp_path: Path) -> None:
    model_file = tmp_path / "medgemma-2-e4b-it.litertlm"
    model_file.write_bytes(b"fake-litertlm")

    events_log: list[tuple[str, int]] = []
    created_convs: list[_FakeConversation] = []
    chunks = [
        {"role": "assistant", "content": [{"type": "text", "text": "Clarify "}]},
        {"role": "assistant", "content": [{"type": "metadata", "text": "ignored"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "orthostatic BP."}]},
    ]

    def make_conv() -> _FakeConversation:
        c = _FakeConversation(chunks=chunks, events_log=events_log)
        created_convs.append(c)
        return c

    engine = _FakeEngine(conv_factory=make_conv, events_log=events_log)
    adapter = _FakeLiteRTAdapter(engine, events_log)
    cache = _LiteRTAdapterCache(builder=lambda _p, _d: adapter)  # type: ignore[arg-type,return-value]

    store = InMemoryBundleStore()
    rec = _make_sample_record(str(model_file))
    store.put(rec)
    before_snapshot = rec.cards["map"].model_dump_json()

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        bundle_store=store,
        litert_cache=cache,
    )
    with TestClient(app) as tc:
        resp = tc.post(
            "/api/live/chat/commentary",
            json={
                "bundle_run_id": rec.bundle_run_id,
                "user_question": "Any caveats?",
                "language": "en",
                "deep_think": True,
                "backend": "litert",
                "litert_model_path": str(model_file),
                "litert_device": "cpu",
            },
        )
        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"

        text = resp.text
        assert "event: commentary_started" in text
        assert '"deep_think": false' in text
        assert '"reasoning_budget_tokens": 0' in text
        assert "event: reasoning_delta" not in text
        assert '"delta": "Clarify "' in text
        assert '"delta": "orthostatic BP."' in text
        assert "ignored" not in text
        assert "event: commentary_completed" in text

        # ThinkingConfig strictly disabled even when client sent deep_think=True
        tcfg = engine.created_kwargs[0]["thinking_config"]
        assert tcfg.enable_thinking is False
        assert tcfg.thinking_token_budget == 0

        # Single-thread ownership of Conversation (create, stream, close on same worker thread)
        worker_threads = {
            tid
            for name, tid in events_log
            if name in {"create_conversation", "stream_start", "conv_close"}
        }
        assert len(worker_threads) == 1
        assert created_convs[0].closed is True

        # InMemoryBundleStore remains byte-for-byte immutable
        assert rec.cards["map"].model_dump_json() == before_snapshot

    # Lifespan shutdown cleanly closes Engine after Conversation
    assert engine.closed is True
    names = [name for name, _ in events_log]
    assert names.index("conv_close") < names.index("engine_close")


def test_litert_commentary_cancellation_and_engine_close_ordering() -> None:
    """Cancel calls cancel_process on asyncio thread, conv.close on worker before lock release."""
    events_log: list[tuple[str, int]] = []
    engine_lock = threading.Lock()
    assert engine_lock.acquire(blocking=False)

    created_convs: list[_FakeConversation] = []
    many_chunks = [
        {"role": "assistant", "content": [{"type": "text", "text": f"tok{i} "}]}
        for i in range(20)
    ]

    def make_conv() -> _FakeConversation:
        c = _FakeConversation(
            chunks=many_chunks,
            events_log=events_log,
            delay_per_chunk=0.05,
            lock_ref=engine_lock,
        )
        created_convs.append(c)
        return c

    engine = _FakeEngine(conv_factory=make_conv, events_log=events_log)
    adapter = _FakeLiteRTAdapter(engine, events_log)

    async def _run() -> None:
        asyncio_tid = threading.get_ident()
        gen = stream_litert_commentary_events(
            adapter=adapter,
            engine_lock=engine_lock,
            system_prompt="Be concise.",
            history_messages=[],
            user_message="Count.",
            max_output_tokens=64,
        )
        ev_name, ev_data = await gen.__anext__()
        assert ev_name == "content_delta"
        assert ev_data["unverified_plane"] is True
        assert engine_lock.locked() is True

        # Start a close_all() thread trying to acquire engine_lock — must wait for conv.close()
        engine_close_done = threading.Event()

        def _close_engine_when_free() -> None:
            with engine_lock:
                engine.close()
            engine_close_done.set()

        closer = threading.Thread(target=_close_engine_when_free)
        closer.start()
        await asyncio.sleep(0.02)
        assert engine.closed is False  # engine.close() blocked while Conversation active!

        # Closing generator cancels stream cleanly
        await gen.aclose()
        closer.join(timeout=2.0)
        assert engine_close_done.is_set()
        assert engine.closed is True
        assert engine_lock.locked() is False

        conv = created_convs[0]
        assert conv.closed is True
        assert conv.close_saw_lock_held is True

        # Verify thread ownership: conv.close() ran on worker thread != asyncio thread
        create_tid = next(tid for name, tid in events_log if name == "create_conversation")
        close_tid = next(tid for name, tid in events_log if name == "conv_close")
        cancel_tid = next(tid for name, tid in events_log if name == "cancel_process")
        assert create_tid == close_tid
        assert close_tid != asyncio_tid
        assert cancel_tid == asyncio_tid

        names = [name for name, _ in events_log]
        assert (
            names.index("cancel_process")
            < names.index("conv_close")
            < names.index("engine_close")
        )

    asyncio.run(_run())


def test_litert_commentary_busy_engine_returns_409(tmp_path: Path) -> None:
    model_file = tmp_path / "busy.litertlm"
    model_file.write_bytes(b"fake")

    events_log: list[tuple[str, int]] = []
    engine = _FakeEngine(
        conv_factory=lambda: _FakeConversation(
            chunks=[{"role": "assistant", "content": [{"type": "text", "text": "Ready."}]}],
            events_log=events_log,
        ),
        events_log=events_log,
    )
    adapter = _FakeLiteRTAdapter(engine, events_log)
    cache = _LiteRTAdapterCache(builder=lambda _p, _d: adapter)  # type: ignore[arg-type,return-value]

    store = InMemoryBundleStore()
    rec = _make_sample_record(str(model_file))
    store.put(rec)

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        bundle_store=store,
        litert_cache=cache,
        litert_busy_timeout_sec=0.05,
    )

    # Simulate Plane 1 holding the engine_lock
    hold_started = threading.Event()
    release_hold = threading.Event()

    def _plane1_holder() -> None:
        with cache.acquire(str(model_file.resolve()), "cpu"):
            hold_started.set()
            release_hold.wait(timeout=3.0)

    holder = threading.Thread(target=_plane1_holder)
    holder.start()
    assert hold_started.wait(timeout=2.0)

    try:
        with TestClient(app) as tc:
            busy_resp = tc.post(
                "/api/live/chat/commentary",
                json={
                    "bundle_run_id": rec.bundle_run_id,
                    "user_question": "Status?",
                    "backend": "litert",
                    "litert_model_path": str(model_file),
                },
            )
            assert busy_resp.status_code == 409
            body = busy_resp.json()
            assert body["code"] == "engine_busy"
            assert "busy" in body["detail"].lower()

            # Release Plane 1 lock -> immediate recovery to 200 OK
            release_hold.set()
            holder.join(timeout=2.0)

            ok_resp = tc.post(
                "/api/live/chat/commentary",
                json={
                    "bundle_run_id": rec.bundle_run_id,
                    "user_question": "Status?",
                    "backend": "litert",
                    "litert_model_path": str(model_file),
                },
            )
            assert ok_resp.status_code == 200
            assert '"delta": "Ready."' in ok_resp.text
    finally:
        release_hold.set()
        holder.join(timeout=2.0)


def test_litert_commentary_path_validation_rejects_bad_paths(tmp_path: Path) -> None:
    wrong_ext = tmp_path / "model.gguf"
    wrong_ext.write_bytes(b"gguf")

    events_log: list[tuple[str, int]] = []
    engine = _FakeEngine(
        conv_factory=lambda: _FakeConversation(chunks=[], events_log=events_log),
        events_log=events_log,
    )
    adapter = _FakeLiteRTAdapter(engine, events_log)
    cache = _LiteRTAdapterCache(builder=lambda _p, _d: adapter)  # type: ignore[arg-type,return-value]

    store = InMemoryBundleStore()
    rec = _make_sample_record("")
    rec.litert_model_path = None
    store.put(rec)

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        bundle_store=store,
        litert_cache=cache,
    )
    with TestClient(app) as tc:
        for bad_path in (
            None,
            "",
            str(tmp_path / ".." / "escape.litertlm"),
            str(wrong_ext),
            str(tmp_path / "missing.litertlm"),
        ):
            resp = tc.post(
                "/api/live/chat/commentary",
                json={
                    "bundle_run_id": rec.bundle_run_id,
                    "user_question": "Check?",
                    "backend": "litert",
                    "litert_model_path": bad_path,
                },
            )
            assert resp.status_code == 400, (bad_path, resp.status_code, resp.text)


def test_litert_commentary_sse_keepalive_during_slow_prefill(tmp_path: Path) -> None:
    model_file = tmp_path / "slow_prefill.litertlm"
    model_file.write_bytes(b"fake")

    events_log: list[tuple[str, int]] = []
    engine = _FakeEngine(
        conv_factory=lambda: _FakeConversation(
            chunks=[{"role": "assistant", "content": [{"type": "text", "text": "Done."}]}],
            events_log=events_log,
        ),
        events_log=events_log,
        prefill_delay=0.14,
    )
    adapter = _FakeLiteRTAdapter(engine, events_log)
    cache = _LiteRTAdapterCache(builder=lambda _p, _d: adapter)  # type: ignore[arg-type,return-value]

    store = InMemoryBundleStore()
    rec = _make_sample_record(str(model_file))
    store.put(rec)

    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        bundle_store=store,
        litert_cache=cache,
        sse_keepalive_sec=0.05,
    )
    with TestClient(app) as tc:
        resp = tc.post(
            "/api/live/chat/commentary",
            json={
                "bundle_run_id": rec.bundle_run_id,
                "user_question": "Caveats?",
                "backend": "litert",
                "litert_model_path": str(model_file),
            },
        )
        assert resp.status_code == 200
        assert ": keepalive\n\n" in resp.text
        assert resp.text.index(": keepalive\n\n") < resp.text.index("event: content_delta")
        assert "event: commentary_completed" in resp.text


def test_litert_commentary_history_cap_and_context_overflow_recovery(tmp_path: Path) -> None:
    model_file = tmp_path / "overflow.litertlm"
    model_file.write_bytes(b"fake")
    rec = _make_sample_record(str(model_file))

    # 1. History cap strictly bounded by 4096-token budget (3500 chars / 512 tokens)
    long_history = [
        ChatHistoryTurn(role="user" if i % 2 == 0 else "assistant", content=("a" * 1000))
        for i in range(8)
    ]
    _sys, hist_msgs, _q, max_out = build_litert_commentary_inputs(
        rec,
        CommentaryRequest(
            bundle_run_id=rec.bundle_run_id,
            history=long_history,
            user_question="Short Q",
            backend="litert",
            max_tokens=1024,
            litert_max_num_tokens=4096,
        ),
    )
    # hist_msgs[0] is the Plane 1 frozen snapshot; hist_msgs[1:] are trimmed history turns
    trimmed_turns = hist_msgs[1:]
    hist_chars = sum(len(m["content"][0]["text"]) for m in trimmed_turns)
    assert hist_chars <= MAX_LITERT_COMMENTARY_HISTORY_CHARS
    assert len(trimmed_turns) == 3  # 3 * 1000 <= 3500, 4th would exceed 3500
    assert max_out == MAX_LITERT_COMMENTARY_TOKENS == 512

    # 2. Defensive chunk extraction unit check
    assert extract_litert_chunk_text({"content": [{"type": "text", "text": "ok"}]}) == "ok"
    assert extract_litert_chunk_text({"content": [{"type": "audio", "text": "no"}]}) == ""
    assert extract_litert_chunk_text({"content": []}) == ""

    # 3. Context overflow error closes Conversation and keeps shared Engine healthy
    events_log: list[tuple[str, int]] = []
    call_count = 0

    def make_conv() -> _FakeConversation:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _FakeConversation(
                chunks=[],
                events_log=events_log,
                raise_on_stream=RuntimeError("RESOURCE_EXHAUSTED: context window is full"),
            )
        return _FakeConversation(
            chunks=[{"role": "assistant", "content": [{"type": "text", "text": "Recovered."}]}],
            events_log=events_log,
        )

    engine = _FakeEngine(conv_factory=make_conv, events_log=events_log)
    adapter = _FakeLiteRTAdapter(engine, events_log)
    cache = _LiteRTAdapterCache(builder=lambda _p, _d: adapter)  # type: ignore[arg-type,return-value]

    store = InMemoryBundleStore()
    store.put(rec)
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        bundle_store=store,
        litert_cache=cache,
    )
    with TestClient(app) as tc:
        r1 = tc.post(
            "/api/live/chat/commentary",
            json={
                "bundle_run_id": rec.bundle_run_id,
                "user_question": "Overflow turn",
                "backend": "litert",
                "litert_model_path": str(model_file),
            },
        )
        assert r1.status_code == 200
        assert "event: commentary_error" in r1.text
        assert "context window exceeded" in r1.text

        # Second request on the exact same Engine succeeds cleanly
        r2 = tc.post(
            "/api/live/chat/commentary",
            json={
                "bundle_run_id": rec.bundle_run_id,
                "user_question": "Fresh turn",
                "backend": "litert",
                "litert_model_path": str(model_file),
            },
        )
        assert r2.status_code == 200
        assert '"delta": "Recovered."' in r2.text
        assert "event: commentary_completed" in r2.text


def test_resolve_litert_max_num_tokens_env_clamp_and_api_422(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PARACELSUS_LITERT_MAX_TOKENS", raising=False)
    assert resolve_litert_max_num_tokens() == DEFAULT_LITERT_MAX_NUM_TOKENS == 8192

    monkeypatch.setenv("PARACELSUS_LITERT_MAX_TOKENS", "4096")
    assert resolve_litert_max_num_tokens() == 4096

    monkeypatch.setenv("PARACELSUS_LITERT_MAX_TOKENS", "512")
    assert resolve_litert_max_num_tokens() == MIN_LITERT_MAX_NUM_TOKENS == 2048

    monkeypatch.setenv("PARACELSUS_LITERT_MAX_TOKENS", "99999")
    assert resolve_litert_max_num_tokens() == MAX_LITERT_MAX_NUM_TOKENS == 16384

    for bad_val in ("abc", "nan", "inf", "-inf", "4096.5", "   "):
        monkeypatch.setenv("PARACELSUS_LITERT_MAX_TOKENS", bad_val)
        assert resolve_litert_max_num_tokens() == 8192

    # Explicit override beats env var and validates [2048, 16384]
    monkeypatch.setenv("PARACELSUS_LITERT_MAX_TOKENS", "4096")
    assert resolve_litert_max_num_tokens(2048) == 2048
    with pytest.raises(ValueError):
        resolve_litert_max_num_tokens(1024)
    with pytest.raises(ValueError):
        resolve_litert_max_num_tokens(32768)

    # /api/doctor & /api/live/status expose server default; invalid override returns 422
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
    )
    with TestClient(app) as tc:
        doc_resp = tc.get("/api/doctor")
        assert doc_resp.status_code == 200
        assert doc_resp.json()["litert_default_max_num_tokens"] == 4096

        st_resp = tc.get("/api/live/status")
        assert st_resp.status_code == 200
        assert st_resp.json()["litert_default_max_num_tokens"] == 4096

        bad_run = tc.post(
            "/api/live/run",
            json={
                "patient_note": "BP 120/80 mmHg.",
                "calculator_id": "map",
                "backend": "litert",
                "litert_max_num_tokens": 512,
            },
        )
        assert bad_run.status_code == 422

        bad_comm = tc.post(
            "/api/live/chat/commentary",
            json={
                "bundle_run_id": "bundle_x",
                "backend": "litert",
                "litert_max_num_tokens": 99999,
            },
        )
        assert bad_comm.status_code == 422


def test_litert_cache_eviction_max_entries_one_and_busy_409(tmp_path: Path) -> None:
    m1 = tmp_path / "m1.litertlm"
    m2 = tmp_path / "m2.litertlm"
    m1.write_bytes(b"fake1")
    m2.write_bytes(b"fake2")

    lifecycle: list[str] = []
    adapters: dict[tuple[str, str, int], Any] = {}

    class _TrackedAdapter:
        def __init__(self, label: str) -> None:
            self.label = label
            self.closed = False

        def close(self) -> None:
            self.closed = True
            lifecycle.append(f"close:{self.label}")

    def builder(path: str, device: str, max_num_tokens: int) -> Any:
        label = f"{Path(path).stem}:{device}:{max_num_tokens}"
        lifecycle.append(f"create:{label}")
        ad = _TrackedAdapter(label)
        adapters[(path, device, max_num_tokens)] = ad
        return ad

    cache = _LiteRTAdapterCache(builder=builder, max_entries=1)

    with cache.acquire(str(m1), "cpu", max_num_tokens=8192) as a1:
        assert a1 is adapters[(str(m1), "cpu", 8192)]

    # Switch model_path -> evicts & closes m1 STRICTLY BEFORE creating m2
    with cache.acquire(str(m2), "cpu", max_num_tokens=8192) as a2:
        assert a2 is adapters[(str(m2), "cpu", 8192)]

    # Switch max_num_tokens -> evicts & closes m2:8192 STRICTLY BEFORE creating m2:4096
    with cache.acquire(str(m2), "cpu", max_num_tokens=4096) as a3:
        assert a3 is adapters[(str(m2), "cpu", 4096)]

    assert lifecycle == [
        "create:m1:cpu:8192",
        "close:m1:cpu:8192",
        "create:m2:cpu:8192",
        "close:m2:cpu:8192",
        "create:m2:cpu:4096",
    ]

    # While m2:4096 is locked/busy, switching to m1 raises LiteRTEngineBusyError WITHOUT closing
    held_adapter, held_lock = cache.acquire_locked_for_stream(
        str(m2), "cpu", max_num_tokens=4096, timeout_sec=0.1
    )
    try:
        with pytest.raises(LiteRTEngineBusyError):
            with cache.acquire(str(m1), "cpu", max_num_tokens=8192, timeout_sec=0.05):
                pass
        assert held_adapter.closed is False  # type: ignore[attr-defined]
    finally:
        held_lock.release()

    # HTTP 409 Conflict via /api/live/chat/commentary when another model/KV holds the lock
    store = InMemoryBundleStore()
    rec = _make_sample_record(str(m1))
    store.put(rec)
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        bundle_store=store,
        litert_cache=cache,
        litert_busy_timeout_sec=0.05,
    )
    with TestClient(app) as tc:
        held_adapter2, held_lock2 = cache.acquire_locked_for_stream(
            str(m2), "cpu", max_num_tokens=4096, timeout_sec=0.1
        )
        try:
            resp = tc.post(
                "/api/live/chat/commentary",
                json={
                    "bundle_run_id": rec.bundle_run_id,
                    "user_question": "Switch model while busy",
                    "backend": "litert",
                    "litert_model_path": str(m1),
                    "litert_device": "cpu",
                    "litert_max_num_tokens": 8192,
                },
            )
            assert resp.status_code == 409
            assert resp.json()["code"] == "engine_busy"
            assert held_adapter2.closed is False  # type: ignore[attr-defined]
        finally:
            held_lock2.release()
    cache.close_all()


def test_litert_plane1_plane2_zero_ping_pong_and_cli_parity(tmp_path: Path) -> None:
    model_file = tmp_path / "medgemma.litertlm"
    model_file.write_bytes(b"fake-litertlm")

    valid_map_json = json.dumps(
        {
            "extraction_notes": "bp",
            "parameters": {
                "sbp": {
                    "status": "present",
                    "raw_quote": "BP 120/80 mmHg",
                    "value": 120.0,
                    "unit": "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "BP 120/80 mmHg",
                    "value": 80.0,
                    "unit": "mmHg",
                },
            },
        }
    )

    events_log: list[tuple[str, int]] = []
    engine = _FakeEngine(
        conv_factory=lambda: _FakeConversation(
            chunks=[{"role": "assistant", "content": [{"type": "text", "text": "No reload."}]}],
            events_log=events_log,
        ),
        events_log=events_log,
    )
    created_keys: list[tuple[str, str, int]] = []
    complete_calls: list[dict[str, Any]] = []

    class _DualPlaneFakeLiteRTAdapter(_FakeLiteRTAdapter):
        def __init__(self) -> None:
            super().__init__(engine, events_log)
            self._replay = ReplayAdapter(responses=[valid_map_json, valid_map_json])

        def complete(
            self,
            messages: list[dict[str, str]],
            *,
            json_schema: dict[str, Any] | None = None,
            schema_name: str | None = None,
            temperature: float = 0.0,
            max_tokens: int = 1024,
        ) -> Any:
            complete_calls.append({"json_schema": json_schema, "max_tokens": max_tokens})
            return self._replay.complete(
                messages,
                json_schema=json_schema,
                schema_name=schema_name,
                temperature=temperature,
                max_tokens=max_tokens,
            )

    def builder(path: str, device: str, max_num_tokens: int) -> Any:
        created_keys.append((path, device, max_num_tokens))
        return _DualPlaneFakeLiteRTAdapter()

    cache = _LiteRTAdapterCache(builder=builder, max_entries=1)
    app = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no_static",
        litert_cache=cache,
    )

    with TestClient(app) as tc:
        # 1. Plane 1 bundle stream with litert_max_num_tokens=4096
        b_resp = tc.post(
            "/api/live/bundle/stream",
            json={
                "patient_note": "BP 120/80 mmHg.",
                "calculator_ids": ["map"],
                "backend": "litert",
                "preset": "safety",
                "litert_model_path": str(model_file),
                "litert_device": "cpu",
                "litert_max_num_tokens": 4096,
            },
        )
        assert b_resp.status_code == 200
        bundle_run_id = ""
        for line in b_resp.text.splitlines():
            if line.startswith("data:") and '"bundle_run_id"' in line:
                bundle_run_id = json.loads(line[5:].strip())["bundle_run_id"]
                break
        assert bundle_run_id

        # CLI parity check: litert_lm profile sets include_max_length=False and max_tokens=1024
        assert len(complete_calls) == 1
        assert complete_calls[0]["max_tokens"] == 1024
        notes_props = complete_calls[0]["json_schema"]["properties"]["extraction_notes"]
        assert "maxLength" not in notes_props
        assert "minLength" not in notes_props

        # 2. Plane 2 commentary with same litert_max_num_tokens=4096 -> ZERO reload!
        c_resp = tc.post(
            "/api/live/chat/commentary",
            json={
                "bundle_run_id": bundle_run_id,
                "user_question": "Discuss MAP",
                "backend": "litert",
                "litert_model_path": str(model_file),
                "litert_device": "cpu",
                "litert_max_num_tokens": 4096,
            },
        )
        assert c_resp.status_code == 200
        assert '"delta": "No reload."' in c_resp.text

        # 3. Single-card /api/live/run also shares the exact cache entry & CLI parity
        r_resp = tc.post(
            "/api/live/run",
            json={
                "patient_note": "BP 120/80 mmHg.",
                "calculator_id": "map",
                "backend": "litert",
                "preset": "safety",
                "litert_model_path": str(model_file),
                "litert_device": "cpu",
                "litert_max_num_tokens": 4096,
            },
        )
        assert r_resp.status_code == 200
        assert len(complete_calls) == 2
        assert complete_calls[1]["max_tokens"] == 1024
        assert "maxLength" not in complete_calls[1]["json_schema"]["properties"]["extraction_notes"]

        # Engine created exactly ONCE across Plane 1 bundle + Plane 2 commentary + /api/live/run
        assert created_keys == [(str(model_file), "cpu", 4096)]


def test_litert_commentary_dynamic_scaling_by_kv_budget(tmp_path: Path) -> None:
    model_file = tmp_path / "scale.litertlm"
    model_file.write_bytes(b"fake")
    rec = _make_sample_record(str(model_file))

    assert resolve_litert_commentary_limits(2048) == (1200, 384)
    assert resolve_litert_commentary_limits(4096) == (3500, 512)
    assert resolve_litert_commentary_limits(8192) == (6000, 768)
    assert resolve_litert_commentary_limits(16384) == (6000, 768)

    long_history = [
        ChatHistoryTurn(role="user" if i % 2 == 0 else "assistant", content=("x" * 1000))
        for i in range(8)
    ]

    for kv_budget, expected_chars, expected_max_out in (
        (2048, 1200, 384),
        (4096, 3500, 512),
        (8192, 6000, 768),
    ):
        _sys, hist_msgs, _q, max_out = build_litert_commentary_inputs(
            rec,
            CommentaryRequest(
                bundle_run_id=rec.bundle_run_id,
                history=long_history,
                user_question="Q",
                backend="litert",
                max_tokens=1024,
                litert_max_num_tokens=kv_budget,
            ),
        )
        trimmed = hist_msgs[1:]
        total_chars = sum(len(m["content"][0]["text"]) for m in trimmed)
        assert total_chars <= expected_chars
        assert max_out == expected_max_out
