"""Auto-assembled registry of all clinical calculators from domain modules."""

from __future__ import annotations

from paracelsus_harness.calculators import (
    cardiology,
    critical_care,
    hematology,
    hepatology,
    nephrology,
)
from paracelsus_harness.calculators.base import (
    CalculatorSpec,
    DomainCalculator,
    FieldPolicy,
    ValueType,
)

DOMAIN_MODULES = (
    nephrology,
    cardiology,
    critical_care,
    hepatology,
    hematology,
)


def _assemble_domain_calculators() -> tuple[DomainCalculator, ...]:
    seen_slugs: set[str] = set()
    seen_medcalc_ids: set[int] = set()
    collected: list[DomainCalculator] = []
    for mod in DOMAIN_MODULES:
        for entry in mod.DOMAIN_CALCULATORS:
            slug = entry.spec.slug
            if slug in seen_slugs:
                raise RuntimeError(f"Duplicate calculator slug across domain modules: {slug!r}")
            seen_slugs.add(slug)
            if entry.spec.medcalc_id > 0:
                if entry.spec.medcalc_id in seen_medcalc_ids:
                    raise RuntimeError(
                        f"Duplicate medcalc_id across domain modules: {entry.spec.medcalc_id}"
                    )
                seen_medcalc_ids.add(entry.spec.medcalc_id)
            collected.append(entry)
    collected.sort(key=lambda item: (item.spec.medcalc_id or 10_000, item.spec.slug))
    return tuple(collected)


REGISTERED_CALCULATORS: tuple[DomainCalculator, ...] = _assemble_domain_calculators()
CALCULATOR_SPECS: tuple[CalculatorSpec, ...] = tuple(item.spec for item in REGISTERED_CALCULATORS)

SPECS_BY_SLUG: dict[str, CalculatorSpec] = {spec.slug: spec for spec in CALCULATOR_SPECS}
CALCULATOR_REGISTRY: dict[str, CalculatorSpec] = SPECS_BY_SLUG
SPECS_BY_MEDCALC_ID: dict[int, CalculatorSpec] = {
    spec.medcalc_id: spec for spec in CALCULATOR_SPECS if spec.medcalc_id > 0
}


def get_calculator_spec(calculator_id: str | int) -> CalculatorSpec:
    """Resolve a calculator spec by versioned slug or MedCalc-Bench integer ID."""
    if isinstance(calculator_id, int):
        try:
            return SPECS_BY_MEDCALC_ID[calculator_id]
        except KeyError as exc:
            raise ValueError(f"Unknown MedCalc Calculator ID: {calculator_id}") from exc
    if calculator_id.isdigit():
        return get_calculator_spec(int(calculator_id))
    try:
        return SPECS_BY_SLUG[calculator_id]
    except KeyError as exc:
        raise ValueError(f"Unknown calculator slug: {calculator_id}") from exc


def list_calculator_slugs() -> list[str]:
    """Return deterministic ordered list of all registered calculator slugs."""
    return [spec.slug for spec in CALCULATOR_SPECS]


__all__ = [
    "CALCULATOR_REGISTRY",
    "CALCULATOR_SPECS",
    "DOMAIN_MODULES",
    "REGISTERED_CALCULATORS",
    "SPECS_BY_MEDCALC_ID",
    "SPECS_BY_SLUG",
    "CalculatorSpec",
    "DomainCalculator",
    "FieldPolicy",
    "ValueType",
    "get_calculator_spec",
    "list_calculator_slugs",
]
