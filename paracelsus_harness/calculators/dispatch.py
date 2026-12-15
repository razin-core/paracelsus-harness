"""Auto-assembled typed callable dispatch registry (strict 1-to-1 slug parity)."""

from __future__ import annotations

from collections.abc import Mapping

from paracelsus_harness.calculators.base import (
    CalculationResult,
    CalculatorHandler,
    ParamValue,
)
from paracelsus_harness.calculators.registry import (
    CALCULATOR_REGISTRY,
    REGISTERED_CALCULATORS,
    get_calculator_spec,
)

CALCULATOR_DISPATCH: dict[str, CalculatorHandler] = {
    item.spec.slug: item.handler for item in REGISTERED_CALCULATORS
}

if set(CALCULATOR_DISPATCH.keys()) != set(CALCULATOR_REGISTRY.keys()):
    raise RuntimeError(
        "CALCULATOR_DISPATCH keys do not match CALCULATOR_REGISTRY keys 1-to-1."
    )


def compute_calculator(
    calculator_id: str | int,
    params: Mapping[str, ParamValue],
) -> CalculationResult:
    """Compute a registered calculator from canonicalized parameters via CALCULATOR_DISPATCH."""
    spec = get_calculator_spec(calculator_id)
    handler = CALCULATOR_DISPATCH.get(spec.slug)
    if handler is None:
        raise ValueError(f"Unsupported calculator slug: {spec.slug!r}")
    return handler(params)


__all__ = [
    "CALCULATOR_DISPATCH",
    "CalculationResult",
    "CalculatorHandler",
    "ParamValue",
    "compute_calculator",
]
