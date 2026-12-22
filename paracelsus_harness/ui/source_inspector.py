"""Read-only allowlist inspector for calculator formulas, dispatch wrappers, and Gate 1-3 code."""

from __future__ import annotations

import functools
import hashlib
import inspect
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from paracelsus_harness import CALCULATOR_VERSION, GUARD_VERSION
from paracelsus_harness.calculators.dispatch import CALCULATOR_DISPATCH
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.guards.grounding import (
    _is_disallowed_weight_context,
    run_grounding_guard,
)
from paracelsus_harness.guards.physiology import (
    _infer_note_age_group,
    load_physiology_bounds,
    run_physiology_guard,
)
from paracelsus_harness.guards.units import run_unit_guard
from paracelsus_harness.ui.replay_store import (
    get_analyte_accepted_units,
    get_calculator_domains,
)

_SAFE_SLUG_RE = re.compile(r"^[a-z0-9_]{1,64}$")
_FORMULA_FN_NAME_OVERRIDES: dict[str, str] = {
    "map": "mean_arterial_pressure",
}


class GateSnippet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate_id: str
    title: str
    module_path: str
    source: str


class CalculatorSourceField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    field_kind: str
    value_type: str
    allow_not_mentioned: bool = False
    strict_abstain_if_missing: bool = False
    canonical_unit: str | None = None
    accepted_units: list[str] = Field(default_factory=list)
    bounds: dict[str, Any] | None = None
    enum_values: list[str] | None = None


class CalculatorSourceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str
    display_name: str
    domain: str
    category: str
    calculator_version: str
    guard_version: str
    source_module: str
    source_available: bool = True
    formula_source: str
    dispatch_source: str
    source_sha256: str
    fields: list[CalculatorSourceField] = Field(default_factory=list)
    gate_snippets: list[GateSnippet] = Field(default_factory=list)


def _safe_getsource(obj: Any) -> tuple[str, bool]:
    try:
        return inspect.getsource(inspect.unwrap(obj)).rstrip() + "\n", True
    except (OSError, TypeError):
        return "# Source unavailable in packaged/compiled runtime.\n", False


def _module_rel_path(module_name: str) -> str:
    return module_name.replace(".", "/") + ".py"


@functools.lru_cache(maxsize=1)
def _build_gate_snippets() -> tuple[GateSnippet, ...]:
    g1_main, _ = _safe_getsource(run_grounding_guard)
    g1_wt, _ = _safe_getsource(_is_disallowed_weight_context)
    g2_main, _ = _safe_getsource(run_unit_guard)
    g3_main, _ = _safe_getsource(run_physiology_guard)
    g3_age, _ = _safe_getsource(_infer_note_age_group)

    return (
        GateSnippet(
            gate_id="gate_1",
            title="Gate 1 — Grounding & Weight Context Exclusion",
            module_path="paracelsus_harness/guards/grounding.py",
            source=f"{g1_wt}\n\n{g1_main}",
        ),
        GateSnippet(
            gate_id="gate_2",
            title="Gate 2 — Analyte-Scoped Unit Conversion",
            module_path="paracelsus_harness/guards/units.py",
            source=g2_main,
        ),
        GateSnippet(
            gate_id="gate_3",
            title="Gate 3 — Two-Tier Physiology & Age-Profile Bounds",
            module_path="paracelsus_harness/guards/physiology.py",
            source=f"{g3_age}\n\n{g3_main}",
        ),
    )


def validate_calculator_slug(slug: str) -> str:
    """Validate slug against strict allowlist characters (blocks traversal / injection)."""
    if not slug or not _SAFE_SLUG_RE.match(slug):
        raise ValueError(f"Invalid calculator slug: {slug!r}")
    return slug


@functools.lru_cache(maxsize=64)
def get_calculator_source_payload(slug: str) -> CalculatorSourceResponse:
    """Assemble cached read-only formula, dispatch, field bounds, and gate snippets."""
    validate_calculator_slug(slug)
    handler = CALCULATOR_DISPATCH.get(slug)
    if handler is None:
        raise KeyError(f"Unknown calculator slug: {slug!r}")

    spec = get_calculator_spec(slug)
    domains = get_calculator_domains()
    accepted_units_map = get_analyte_accepted_units()
    bounds_root: dict[str, Any] = load_physiology_bounds().get("analytes", {})

    unwrapped_handler = inspect.unwrap(handler)
    mod = inspect.getmodule(unwrapped_handler)
    mod_name = unwrapped_handler.__module__
    source_module = _module_rel_path(mod_name)

    formula_fn_name = _FORMULA_FN_NAME_OVERRIDES.get(slug, slug)
    formula_fn = getattr(mod, formula_fn_name, None) if mod is not None else None
    dispatch_source, dispatch_ok = _safe_getsource(unwrapped_handler)
    if callable(formula_fn):
        formula_source, formula_ok = _safe_getsource(formula_fn)
    else:
        formula_source, formula_ok = dispatch_source, dispatch_ok

    source_available = formula_ok and dispatch_ok
    digest = hashlib.sha256(f"{formula_source}\n{dispatch_source}".encode()).hexdigest()

    fields: list[CalculatorSourceField] = []
    for f in spec.fields:
        units: list[str] = []
        if f.analyte_id and f.analyte_id in accepted_units_map:
            units = list(accepted_units_map[f.analyte_id])
        elif f.canonical_unit:
            units = [f.canonical_unit]
        bounds_entry: dict[str, Any] | None = None
        if f.analyte_id and isinstance(bounds_root.get(f.analyte_id), dict):
            bounds_entry = dict(bounds_root[f.analyte_id])
        fields.append(
            CalculatorSourceField(
                name=f.name,
                field_kind=f.field_kind,
                value_type=f.value_type,
                allow_not_mentioned=f.allow_not_mentioned,
                strict_abstain_if_missing=f.strict_abstain_if_missing,
                canonical_unit=f.canonical_unit,
                accepted_units=units,
                bounds=bounds_entry,
                enum_values=list(f.enum_values) if f.enum_values else None,
            )
        )

    return CalculatorSourceResponse(
        slug=spec.slug,
        display_name=spec.display_name,
        domain=domains.get(spec.slug, "general"),
        category=spec.category,
        calculator_version=CALCULATOR_VERSION,
        guard_version=GUARD_VERSION,
        source_module=source_module,
        source_available=source_available,
        formula_source=formula_source,
        dispatch_source=dispatch_source,
        source_sha256=digest,
        fields=fields,
        gate_snippets=list(_build_gate_snippets()),
    )
