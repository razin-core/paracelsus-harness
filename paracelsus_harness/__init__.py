"""Paracelsus (paracelsus-harness) — deterministic clinical verification harness."""

from __future__ import annotations

__version__ = "0.5.4"
CALCULATOR_VERSION = "0.1.0"
GUARD_VERSION = "0.3.10"
PROMPT_VERSION = "0.2.0"
REGULATORY_DISCLAIMER = (
    "NON-DIAGNOSTIC / RESEARCH-ONLY (HAI-DEF): Not for clinical decision-making; "
    "outputs may be interpreted only by a qualified, trained clinician-operator."
)

__all__ = [
    "__version__",
    "CALCULATOR_VERSION",
    "GUARD_VERSION",
    "PROMPT_VERSION",
    "REGULATORY_DISCLAIMER",
]
