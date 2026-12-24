"""Unified entry point running Gate 1 -> Gate 2 -> Gate 3 sequentially."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from paracelsus_harness.calculators.registry import CalculatorSpec
from paracelsus_harness.guards.grounding import run_grounding_guard
from paracelsus_harness.guards.physiology import run_physiology_guard
from paracelsus_harness.guards.units import run_unit_guard
from paracelsus_harness.models import (
    GuardResult,
    MissingCriterionPolicy,
    TemporalMode,
)


def run_all_guards(
    spec: CalculatorSpec,
    patient_note: str,
    raw_parameters: Mapping[str, Any],
    *,
    temporal_mode: TemporalMode = "admission_baseline",
    missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
) -> GuardResult:
    """Run Grounding Guard -> Unit Guard -> Physiology Guard sequentially."""
    g1 = run_grounding_guard(
        spec,
        patient_note,
        raw_parameters,
        temporal_mode=temporal_mode,
        missing_criterion_policy=missing_criterion_policy,
    )
    g2 = run_unit_guard(spec, raw_parameters, g1, patient_note=patient_note)
    g3 = run_physiology_guard(
        spec,
        g2,
        missing_criterion_policy=missing_criterion_policy,
        patient_note=patient_note,
    )
    return g3
