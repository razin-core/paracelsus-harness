"""Mock and optional live tests for LiteRTAdapter (Block C)."""

from __future__ import annotations

import dataclasses
import enum
import importlib.util
import json
import os
import types
from typing import Any

import pytest
from typer.testing import CliRunner

from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.litert_lm import LiteRTAdapter
from paracelsus_harness.calculators.registry import list_calculator_slugs
from paracelsus_harness.cli import app
from paracelsus_harness.engine import ParacelsusEngine


def _make_fake_litert_module() -> types.ModuleType:
    mod = types.ModuleType("litert_lm")
    mod.__version__ = "0.20.1"  # type: ignore[attr-defined]

    class _ConstraintProvider(enum.IntEnum):
        LL_GUIDANCE = 1

    @dataclasses.dataclass
    class _ThinkingConfig:
        enable_thinking: bool = True
        thinking_token_budget: int = -1

    @dataclasses.dataclass
    class _SamplerConfig:
        temperature: float | None = None

    @dataclasses.dataclass
    class _ConstrainedDecodingConfig:
        enable: bool = True
        provider: Any = None

    @dataclasses.dataclass
    class _ResponseFormat:
        schema: dict[str, Any] | str

        @classmethod
        def json(cls, schema: dict[str, Any] | str) -> _ResponseFormat:
            return cls(schema=schema)

    @dataclasses.dataclass
    class _NoRepeatNgramConfig:
        no_repeat_ngram_size: int = 6
        window_size: int = 16

    class _Backend:
        class CPU:
            pass

        class GPU:
            pass

        class NPU:
            pass

    mod.LiteRtLmConstraintProviderType = _ConstraintProvider  # type: ignore[attr-defined]
    mod.ThinkingConfig = _ThinkingConfig  # type: ignore[attr-defined]
    mod.SamplerConfig = _SamplerConfig  # type: ignore[attr-defined]
    mod.ConstrainedDecodingConfig = _ConstrainedDecodingConfig  # type: ignore[attr-defined]
    mod.ResponseFormat = _ResponseFormat  # type: ignore[attr-defined]
    mod.NoRepeatNgramConfig = _NoRepeatNgramConfig  # type: ignore[attr-defined]
    mod.Backend = _Backend  # type: ignore[attr-defined]
    return mod


class _FakeBenchmarkInfo:
    time_to_first_token_in_second = 0.05
    last_prefill_token_count = 200
    last_prefill_tokens_per_second = 4000.0
    last_decode_token_count = 40
    last_decode_tokens_per_second = 80.0


class _FakeConversation:
    def __init__(self, responses: list[str], create_kwargs: dict[str, Any]) -> None:
        self._responses = responses
        self.create_kwargs = create_kwargs
        self.sent_messages: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def send_message(self, message: str, **kwargs: Any) -> dict[str, Any]:
        self.sent_messages.append((message, kwargs))
        text = self._responses.pop(0)
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}

    def get_benchmark_info(self) -> _FakeBenchmarkInfo:
        return _FakeBenchmarkInfo()

    def close(self) -> None:
        self.closed = True


class _FakeEngine:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.conversations: list[_FakeConversation] = []
        self.closed = False

    def create_conversation(
        self,
        *,
        system_message: str | None = None,
        thinking_config: Any = None,
        sampler_config: Any = None,
        constrained_decoding_config: Any = None,
        max_output_tokens: int | None = None,
    ) -> _FakeConversation:
        kwargs: dict[str, Any] = {
            "system_message": system_message,
            "thinking_config": thinking_config,
            "sampler_config": sampler_config,
            "max_output_tokens": max_output_tokens,
        }
        if constrained_decoding_config is not None:
            kwargs["constrained_decoding_config"] = constrained_decoding_config
        conv = _FakeConversation(self._responses, kwargs)
        self.conversations.append(conv)
        return conv

    def close(self) -> None:
        self.closed = True


def _bmi_json(height_val: float, height_unit: str) -> str:
    return json.dumps(
        {
            "extraction_notes": "Admission vitals.",
            "parameters": {
                "weight": {
                    "status": "present",
                    "raw_quote": "80 kg",
                    "value": 80.0,
                    "unit": "kg",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "1.80 m",
                    "value": height_val,
                    "unit": height_unit,
                },
            },
        }
    )


def test_litert_adapter_reuses_conversation_on_repair_and_isolates_cases() -> None:
    fake_mod = _make_fake_litert_module()
    fake_engine = _FakeEngine(
        [
            _bmi_json(1.80, "cm"),  # Case 1 Turn 0 -> fails unit_not_in_quote
            _bmi_json(1.80, "m"),  # Case 1 Turn 1 -> recovers via same Conversation
            _bmi_json(1.80, "m"),  # Case 2 Turn 0 -> must open fresh Conversation
        ]
    )

    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        backend="gpu",
        enable_thinking=False,
        engine=fake_engine,
        litert_module=fake_mod,
    ) as adapter:
        assert isinstance(adapter, ModelAdapter)
        engine = ParacelsusEngine(adapter, model_id="medgemma-2-e4b-it.litertlm")

        out1 = engine.run_case(
            case_id="case_1",
            calculator_id="bmi",
            patient_note="Patient weighs 80 kg and height is 1.80 m.",
        )
        assert out1.outcome == "ANSWERED"
        assert len(out1.turns) == 2
        assert len(fake_engine.conversations) == 1

        conv1 = fake_engine.conversations[0]
        assert conv1.closed is False
        assert len(conv1.sent_messages) == 2
        assert "Patient Note:" in conv1.sent_messages[0][0]
        assert "Verification failed" in conv1.sent_messages[1][0]
        assert conv1.create_kwargs["thinking_config"].enable_thinking is False
        assert conv1.create_kwargs["thinking_config"].thinking_token_budget == 0
        assert conv1.create_kwargs["sampler_config"].temperature == 0.0
        assert conv1.create_kwargs["max_output_tokens"] == 2048
        assert conv1.create_kwargs["constrained_decoding_config"].enable is True
        assert (
            conv1.create_kwargs["constrained_decoding_config"].provider
            == fake_mod.LiteRtLmConstraintProviderType.LL_GUIDANCE
        )
        assert isinstance(conv1.sent_messages[0][1]["response_format"], fake_mod.ResponseFormat)
        ngram_cfg = conv1.sent_messages[0][1]["no_repeat_ngram_config"]
        assert ngram_cfg.no_repeat_ngram_size == 6
        assert ngram_cfg.window_size == 16
        assert "repetition_penalty_config" not in conv1.sent_messages[0][1]
        assert out1.turns[0].metrics.prompt_tokens == 200
        assert out1.turns[0].metrics.decode_tok_s == 80.0
        assert out1.provenance.llama_server_version == "litert-lm/0.20.1 (ngram=6x16)"

        out2 = engine.run_case(
            case_id="case_2",
            calculator_id="bmi",
            patient_note="Patient weighs 80 kg and height is 1.80 m.",
        )
        assert out2.outcome == "ANSWERED"
        assert conv1.closed is True
        assert len(fake_engine.conversations) == 2
        assert len(fake_engine.conversations[1].sent_messages) == 1

    # Context manager closes active conversation, does not close injected engine
    assert fake_engine.conversations[1].closed is True
    assert fake_engine.closed is False


def test_litert_adapter_validation_and_missing_extra_import_error(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match=r"\.litertlm"):
        LiteRTAdapter("model.gguf", engine=_FakeEngine([]))

    with pytest.raises(FileNotFoundError):
        LiteRTAdapter(tmp_path / "missing.litertlm")

    dummy_file = tmp_path / "dummy.litertlm"
    dummy_file.write_bytes(b"stub")

    def _raise_import_error(name: str) -> Any:
        raise ImportError(f"No module named {name!r}")

    monkeypatch.setattr("importlib.import_module", _raise_import_error)
    with pytest.raises(ImportError, match="uv sync --extra litert"):
        LiteRTAdapter(dummy_file)


def test_litert_adapter_no_repeat_ngram_can_be_disabled() -> None:
    fake_mod = _make_fake_litert_module()
    fake_engine = _FakeEngine([_bmi_json(1.80, "m")])
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        no_repeat_ngram_size=None,
        engine=fake_engine,
        litert_module=fake_mod,
    ) as adapter:
        adapter.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
            json_schema={"type": "object"},
        )
        sent_kwargs = fake_engine.conversations[0].sent_messages[0][1]
        assert "no_repeat_ngram_config" not in sent_kwargs
        assert "repetition_penalty_config" not in sent_kwargs


@pytest.mark.parametrize(
    "error_message",
    [
        (
            "litert_lm_conversation_send_message failed with status RESOURCE_EXHAUSTED (8): "
            "RESOURCE_EXHAUSTED: Max number of tokens reached, the context window is full."
        ),
        (
            "litert_lm_conversation_send_message failed with status DEADLINE_EXCEEDED (4): "
            "DEADLINE_EXCEEDED: Session 0 did not complete within the timeout of 10m."
        ),
        (
            "litert_lm_conversation_send_message failed with status FAILED_PRECONDITION (9): "
            "FAILED_PRECONDITION: Prefill input length exceeds available state entries "
            "(remaining capacity: 307)."
        ),
    ],
    ids=["resource_exhausted", "deadline_exceeded", "failed_precondition"],
)
def test_litert_adapter_handles_resource_exhausted_fail_closed(error_message: str) -> None:
    fake_mod = _make_fake_litert_module()

    class _ExhaustedConversation:
        def __init__(self, create_kwargs: dict[str, Any]) -> None:
            self.create_kwargs = create_kwargs
            self.closed = False

        def send_message(self, _message: str, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError(error_message)

        def get_benchmark_info(self) -> _FakeBenchmarkInfo:
            return _FakeBenchmarkInfo()

        def close(self) -> None:
            self.closed = True

    class _ExhaustedEngine:
        def __init__(self) -> None:
            self.conversations: list[_ExhaustedConversation] = []

        def create_conversation(self, **kwargs: Any) -> _ExhaustedConversation:
            conv = _ExhaustedConversation(kwargs)
            self.conversations.append(conv)
            return conv

    fake_engine = _ExhaustedEngine()
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        backend="cpu",
        enable_thinking=False,
        engine=fake_engine,
        litert_module=fake_mod,
    ) as adapter:
        resp = adapter.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
            json_schema={"type": "object"},
            max_tokens=512,
        )
        assert resp.raw_text == ""
        assert resp.metrics.total_latency_ms >= 0.0
        assert len(fake_engine.conversations) == 1
        assert fake_engine.conversations[0].closed is True
        assert fake_engine.conversations[0].create_kwargs["max_output_tokens"] == 512

        # End-to-end through ParacelsusEngine -> fail-closed ABSTAIN without uncaught exception
        engine = ParacelsusEngine(
            adapter, model_id="medgemma-2-e4b-it.litertlm", max_repair_turns=0
        )
        out = engine.run_case(
            case_id="row_8_overflow",
            calculator_id="bmi",
            patient_note="Weight 80 kg, height 180 cm.",
            max_tokens=512,
        )
        assert out.outcome == "ABSTAIN"
        assert out.calculated_answer is None
        assert out.turns[0].valid_json is False
        assert fake_engine.conversations[-1].closed is True


def test_cli_doctor_reports_litert_availability() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert "litert_lm_available" in payload
    assert payload["litert_lm_available"] is (importlib.util.find_spec("litert_lm") is not None)
    assert "litert_lm_probe" in payload
    assert "compatibility_profiles" in payload


def test_litert_l02_narrow_runtime_error_and_single_turn_abstain() -> None:
    fake_mod = _make_fake_litert_module()

    class _ErrorConv:
        def __init__(self, exc_msg: str) -> None:
            self._exc_msg = exc_msg
            self.closed = False
            self.bench_calls = 0

        def send_message(self, _message: str, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError(self._exc_msg)

        def get_benchmark_info(self) -> _FakeBenchmarkInfo:
            self.bench_calls += 1
            return _FakeBenchmarkInfo()

        def close(self) -> None:
            self.closed = True

    class _ErrorEngine:
        def __init__(self, exc_msg: str) -> None:
            self._exc_msg = exc_msg
            self.conversations: list[_ErrorConv] = []

        def create_conversation(self, **_kwargs: Any) -> _ErrorConv:
            conv = _ErrorConv(self._exc_msg)
            self.conversations.append(conv)
            return conv

    # Unrelated FAILED_PRECONDITION / generic timeout MUST propagate (fail-fast)
    for unrelated in (
        "FAILED_PRECONDITION: Invalid LL_GUIDANCE schema syntax",
        "Socket timeout while reading cache_dir",
    ):
        with LiteRTAdapter(
            "medgemma-2-e4b-it.litertlm",
            engine=_ErrorEngine(unrelated),
            litert_module=fake_mod,
        ) as adapter:
            with pytest.raises(RuntimeError):
                adapter.complete(
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
                    json_schema={"type": "object"},
                )

    # Terminal DEADLINE_EXCEEDED -> ParacelsusEngine(max_repair_turns=2) exits in 1 turn (no Turn 1)
    eng_timeout = _ErrorEngine("DEADLINE_EXCEEDED: Session 0 did not complete within 10m.")
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        engine=eng_timeout,
        litert_module=fake_mod,
    ) as adapter:
        engine = ParacelsusEngine(
            adapter, model_id="medgemma-2-e4b-it.litertlm", max_repair_turns=2
        )
        out = engine.run_case(
            case_id="deadline_case",
            calculator_id="bmi",
            patient_note="Weight 80 kg, height 180 cm.",
            max_tokens=512,
        )
        assert out.outcome == "ABSTAIN"
        assert out.terminal_error_code == "DEADLINE_EXCEEDED"
        assert len(out.turns) == 1
        assert out.turns[0].guard_result.violations[0].code == "adapter_terminal_error"
        assert out.turns[0].metrics.prompt_tokens == 0
        assert out.turns[0].metrics.completion_tokens == 0
        assert eng_timeout.conversations[0].bench_calls == 0
        assert eng_timeout.conversations[0].closed is True


def test_litert_l03_l04_state_isolation_and_close_exception_safety() -> None:
    fake_mod = _make_fake_litert_module()

    class _ThrowingCloseConv(_FakeConversation):
        def close(self) -> None:
            self.closed = True
            raise RuntimeError("native conversation close crash")

    class _OwnedEngine(_FakeEngine):
        def create_conversation(self, **kwargs: Any) -> _ThrowingCloseConv:
            conv = _ThrowingCloseConv(self._responses, kwargs)
            self.conversations.append(conv)
            return conv

    fake_engine = _OwnedEngine([_bmi_json(1.80, "m"), _bmi_json(1.80, "m"), _bmi_json(1.80, "m")])
    adapter = LiteRTAdapter(
        "MEDGEMMA-2-E4B-IT.LITERTLM",
        engine=fake_engine,
        litert_module=fake_mod,
    )
    adapter._owns_engine = True  # simulate owned engine for close() guarantee test

    # Direct complete() without set_context must NOT reuse conversation across calls
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}]
    adapter.complete(msgs, json_schema={"type": "object"}, temperature=0.0, max_tokens=512)
    with pytest.raises(RuntimeError, match="native conversation close crash"):
        adapter.complete(msgs, json_schema={"type": "object"}, temperature=0.2, max_tokens=512)
    # State was reset despite close() throwing
    assert adapter._conversation is None
    assert adapter._active_case_id is None

    # Re-open then close(): engine.close() MUST still run even if conversation.close() raises
    adapter.complete(msgs, json_schema={"type": "object"}, temperature=0.0, max_tokens=256)
    with pytest.raises(RuntimeError, match="native conversation close crash"):
        adapter.close()
    assert fake_engine.closed is True
    assert adapter._engine is None


def test_litert_l06_l07_l08_l09_hardening(tmp_path: Any) -> None:
    fake_mod = _make_fake_litert_module()

    # L-06: Missing NoRepeatNgramConfig raises explicit RuntimeError when enabled
    mod_no_ngram = _make_fake_litert_module()
    delattr(mod_no_ngram, "NoRepeatNgramConfig")
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        no_repeat_ngram_size=6,
        engine=_FakeEngine([_bmi_json(1.80, "m")]),
        litert_module=mod_no_ngram,
    ) as adapter:
        with pytest.raises(RuntimeError, match="NoRepeatNgramConfig"):
            adapter.complete(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
                json_schema={"type": "object"},
            )

    # L-07: Non-text content blocks do not leak Python dict reprs
    from paracelsus_harness.adapters.litert_lm import _extract_message_text

    assert _extract_message_text({"content": [{"type": "image", "data": b"xyz"}]}) == ""
    assert _extract_message_text({"unexpected": 123}) == ""

    # L-08: Cached SHA-256 populated into ProvenanceMeta.gguf_sha256
    bundle = tmp_path / "demo.litertlm"
    bundle.write_bytes(b"fake-litert-weights")
    with LiteRTAdapter(
        bundle,
        engine=_FakeEngine([_bmi_json(1.80, "m")]),
        litert_module=fake_mod,
    ) as adapter:
        assert adapter.model_sha256 is not None
        engine = ParacelsusEngine(adapter, model_id="demo.litertlm")
        out = engine.run_case(
            case_id="sha_case",
            calculator_id="bmi",
            patient_note="Weight 80 kg, height 1.80 m.",
        )
        assert out.provenance.gguf_sha256 == adapter.model_sha256

    # L-09: enable_thinking + json_schema and max_tokens > max_num_tokens raise ValueError
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        enable_thinking=True,
        max_num_tokens=512,
        engine=_FakeEngine([]),
        litert_module=fake_mod,
    ) as adapter:
        with pytest.raises(ValueError, match="enable_thinking"):
            adapter.complete(
                [{"role": "user", "content": "hi"}],
                json_schema={"type": "object"},
                max_tokens=256,
            )
        with pytest.raises(ValueError, match="max_num_tokens"):
            adapter.complete(
                [{"role": "user", "content": "hi"}],
                json_schema=None,
                max_tokens=1024,
            )


def test_litert_adapter_rejects_nonempty_history_on_new_conversation() -> None:
    fake_mod = _make_fake_litert_module()
    fake_engine = _FakeEngine([_bmi_json(1.80, "m"), _bmi_json(1.80, "m")])
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        engine=fake_engine,
        litert_module=fake_mod,
    ) as adapter:
        # Calling complete() with history_prefix without an active conversation -> ValueError
        with pytest.raises(ValueError, match="prior history message"):
            adapter.complete(
                [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "turn 0"},
                    {"role": "assistant", "content": "{}"},
                    {"role": "user", "content": "repair turn"},
                ],
                json_schema={"type": "object"},
            )

        # Active conversation with changed temperature forces need_new_conv=True -> ValueError
        adapter.set_context("c1", turn_index=0)
        resp0 = adapter.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "turn 0"}],
            json_schema={"type": "object"},
            temperature=0.0,
        )
        adapter.set_context("c1", turn_index=1)
        with pytest.raises(ValueError, match="prior history message"):
            adapter.complete(
                [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "turn 0"},
                    {"role": "assistant", "content": resp0.raw_text},
                    {"role": "user", "content": "repair turn"},
                ],
                json_schema={"type": "object"},
                temperature=0.5,
            )


def test_litert_adapter_total_latency_includes_create_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mod = _make_fake_litert_module()
    fake_engine = _FakeEngine([_bmi_json(1.80, "m")])
    # perf_counter() ticks: t0=10.0, end=10.35 -> 350.0 ms (includes create_conversation)
    ticks = iter([10.0, 10.35])
    monkeypatch.setattr(
        "paracelsus_harness.adapters.litert_lm.time.perf_counter",
        lambda: next(ticks),
    )

    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        engine=fake_engine,
        litert_module=fake_mod,
    ) as adapter:
        resp = adapter.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
            json_schema={"type": "object"},
        )
        assert resp.metrics.total_latency_ms == pytest.approx(350.0)


@pytest.mark.parametrize(
    "bad_message",
    [
        {"unexpected": 123},
        {"content": [{"type": "image", "data": b"xyz"}]},
    ],
)
def test_litert_adapter_unexpected_message_shape_fail_closed_in_engine(bad_message: Any) -> None:
    fake_mod = _make_fake_litert_module()

    class _WeirdConversation:
        def __init__(self, create_kwargs: dict[str, Any]) -> None:
            self.create_kwargs = create_kwargs
            self.closed = False

        def send_message(self, _message: str, **_kwargs: Any) -> Any:
            return bad_message

        def get_benchmark_info(self) -> _FakeBenchmarkInfo:
            return _FakeBenchmarkInfo()

        def close(self) -> None:
            self.closed = True

    class _WeirdEngine:
        def __init__(self) -> None:
            self.conversations: list[_WeirdConversation] = []

        def create_conversation(self, **kwargs: Any) -> _WeirdConversation:
            conv = _WeirdConversation(kwargs)
            self.conversations.append(conv)
            return conv

    fake_engine = _WeirdEngine()
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        engine=fake_engine,
        litert_module=fake_mod,
    ) as adapter:
        engine = ParacelsusEngine(adapter, model_id="litert", max_repair_turns=2)
        out = engine.run_case(
            case_id="shape_err",
            calculator_id="bmi",
            patient_note="Weight 80 kg, height 180 cm.",
        )
        assert out.outcome == "ABSTAIN"
        assert len(out.turns) == 1
        assert fake_engine.conversations[0].closed is True
        assert any(
            v.code == "adapter_terminal_error" and "UNEXPECTED_MESSAGE_SHAPE" in v.message
            for v in out.turns[0].guard_result.violations
        )


def test_litert_adapter_empty_string_is_not_unexpected_shape() -> None:
    fake_mod = _make_fake_litert_module()
    fake_engine = _FakeEngine([""])
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        engine=fake_engine,
        litert_module=fake_mod,
    ) as adapter:
        resp = adapter.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
            json_schema={"type": "object"},
        )
        assert resp.raw_text == ""
        assert resp.terminal_error_code is None


def test_litert_adapter_compact_json_whitespace_injection_and_immutability() -> None:
    fake_mod = _make_fake_litert_module()
    fake_engine = _FakeEngine(["{}", "{}", "{}"])
    original_schema: dict[str, Any] = {"type": "object", "properties": {"a": {"type": "string"}}}

    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        engine=fake_engine,
        litert_module=fake_mod,
    ) as adapter:
        adapter.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
            json_schema=original_schema,
        )
        sent_schema = fake_engine.conversations[0].sent_messages[0][1]["response_format"].schema
        assert sent_schema["x-guidance"] == {"whitespace_pattern": "[ ]?"}
        # Input dict must never be mutated
        assert "x-guidance" not in original_schema

        # Existing caller x-guidance must be preserved verbatim
        custom_schema: dict[str, Any] = {
            "type": "object",
            "x-guidance": {"whitespace_flexible": False},
        }
        adapter.set_context("case_custom", turn_index=0)
        adapter.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
            json_schema=custom_schema,
        )
        sent_custom = fake_engine.conversations[1].sent_messages[0][1]["response_format"].schema
        assert sent_custom["x-guidance"] == {"whitespace_flexible": False}

    # Disabled mode must not inject x-guidance
    fake_engine_off = _FakeEngine(["{}"])
    with LiteRTAdapter(
        "medgemma-2-e4b-it.litertlm",
        compact_json_whitespace=False,
        engine=fake_engine_off,
        litert_module=fake_mod,
    ) as adapter_off:
        adapter_off.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "note"}],
            json_schema=original_schema,
        )
        sent_off = fake_engine_off.conversations[0].sent_messages[0][1]["response_format"].schema
        assert "x-guidance" not in sent_off


@pytest.mark.litert_live
def test_litert_live_smoke_all_12_schemas() -> None:
    model_path = os.environ.get("PARACELSUS_LITERT_MODEL")
    if not model_path or importlib.util.find_spec("litert_lm") is None:
        pytest.skip("Set PARACELSUS_LITERT_MODEL and install --extra litert to run live smoke.")

    with LiteRTAdapter(model_path, backend="cpu", enable_thinking=False) as adapter:
        engine = ParacelsusEngine(
            adapter,
            model_id=model_path,
            max_repair_turns=0,
            include_max_length=False,
        )
        for slug in list_calculator_slugs():
            out = engine.run_case(
                case_id=f"live_{slug}",
                calculator_id=slug,
                patient_note="65yo male, weight 80 kg, height 175 cm, Cr 1.1 mg/dL, Na 140 mEq/L.",
                missing_criterion_policy="benchmark_zero_fill",
            )
            assert out.turns[0].valid_json is True
