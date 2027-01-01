"""Auto-assembled registry of all clinical calculators from domain modules."""

from __future__ import annotations

from dataclasses import replace

from paracelsus_harness.calculators import (
    cardiology,
    critical_care,
    hematology,
    hepatology,
    nephrology,
)
from paracelsus_harness.calculators.base import (
    CalculatorSpec,
    DecisionThreshold,
    DomainCalculator,
    FieldPolicy,
    ValueType,
)
from paracelsus_harness.specs import load_spec_json

DOMAIN_MODULES = (
    nephrology,
    cardiology,
    critical_care,
    hepatology,
    hematology,
)


def _load_boolean_anchors() -> dict[str, tuple[str, ...]]:
    raw = load_spec_json("boolean_anchors.json")
    fields_map = raw.get("fields", {})
    out: dict[str, tuple[str, ...]] = {}
    if isinstance(fields_map, dict):
        for name, terms in fields_map.items():
            if isinstance(terms, list):
                out[str(name)] = tuple(str(t) for t in terms if str(t).strip())
    return out


def _attach_boolean_anchors(
    entry: DomainCalculator,
    anchors_by_field: dict[str, tuple[str, ...]],
) -> DomainCalculator:
    updated_fields: list[FieldPolicy] = []
    changed = False
    for policy in entry.spec.fields:
        if policy.value_type == "bool" and not policy.anchor_terms:
            scoped_key = f"{entry.spec.slug}.{policy.name}"
            terms = anchors_by_field.get(scoped_key) or anchors_by_field.get(policy.name)
            if terms:
                updated_fields.append(replace(policy, anchor_terms=terms))
                changed = True
                continue
        updated_fields.append(policy)
    if not changed:
        return entry
    return replace(entry, spec=replace(entry.spec, fields=tuple(updated_fields)))


def _assemble_domain_calculators() -> tuple[DomainCalculator, ...]:
    anchors_by_field = _load_boolean_anchors()
    seen_slugs: set[str] = set()
    seen_medcalc_ids: set[int] = set()
    collected: list[DomainCalculator] = []
    for mod in DOMAIN_MODULES:
        for raw_entry in mod.DOMAIN_CALCULATORS:
            entry = _attach_boolean_anchors(raw_entry, anchors_by_field)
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
    "DecisionThreshold",
    "DomainCalculator",
    "FieldPolicy",
    "ValueType",
    "get_calculator_spec",
    "list_calculator_slugs",
]
