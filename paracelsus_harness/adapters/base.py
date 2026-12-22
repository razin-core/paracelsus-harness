"""ModelAdapter protocol and response contract for Paracelsus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from paracelsus_harness.models import TurnMetrics


@dataclass(frozen=True, slots=True)
class AdapterResponse:
    """Single completion response from a model adapter."""

    raw_text: str
    metrics: TurnMetrics
    llama_server_version: str | None = None
    terminal_error_code: str | None = None
    model_sha256: str | None = None


@runtime_checkable
class ModelAdapter(Protocol):
    """Protocol for LLM backends (OpenAI-compatible llama-server or offline ReplayAdapter)."""

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AdapterResponse:
        """Execute a chat completion and return raw text with performance metrics."""
        ...
