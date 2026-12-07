"""Offline deterministic ReplayAdapter for regression tests and M2 recomputation."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.models import TurnMetrics


def _zero_metrics() -> TurnMetrics:
    return TurnMetrics(
        prompt_tokens=0,
        completion_tokens=0,
        cached_tokens=0,
        prefill_ms=0.0,
        decode_ms=0.0,
        total_latency_ms=0.0,
        decode_tok_s=0.0,
    )


def _to_adapter_response(item: str | AdapterResponse) -> AdapterResponse:
    if isinstance(item, AdapterResponse):
        return item
    return AdapterResponse(raw_text=item, metrics=_zero_metrics())


class ReplayAdapter:
    """Offline adapter returning scripted responses by (case_id, turn_index) or FIFO queue."""

    def __init__(
        self,
        *,
        responses: Sequence[str | AdapterResponse] | None = None,
        by_case_turn: Mapping[tuple[str, int], str | AdapterResponse] | None = None,
    ) -> None:
        self._queue: deque[str | AdapterResponse] = deque(responses or ())
        self._by_case_turn: dict[tuple[str, int], str | AdapterResponse] = dict(
            by_case_turn or {}
        )
        self._current_case_id: str | None = None
        self._current_turn_index: int = 0
        self.calls: list[dict[str, Any]] = []

    def set_context(self, case_id: str, turn_index: int = 0) -> None:
        """Select the active (case_id, turn_index) for keyed replay lookups."""
        self._current_case_id = case_id
        self._current_turn_index = turn_index

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AdapterResponse:
        """Return the next scripted response and record call arguments for inspection."""
        self.calls.append(
            {
                "messages": messages,
                "json_schema": json_schema,
                "schema_name": schema_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "case_id": self._current_case_id,
                "turn_index": self._current_turn_index,
            }
        )

        if self._current_case_id is not None:
            key = (self._current_case_id, self._current_turn_index)
            if key in self._by_case_turn:
                self._current_turn_index += 1
                return _to_adapter_response(self._by_case_turn[key])
            if not self._queue:
                raise KeyError(f"ReplayAdapter has no scripted response for {key!r}.")

        if self._queue:
            return _to_adapter_response(self._queue.popleft())

        raise IndexError("ReplayAdapter response queue is exhausted.")
