"""Hematology & hemostasis clinical calculators (Mentzer Index, ISTH DIC)."""

from __future__ import annotations

import re
from collections.abc import Mapping

from paracelsus_harness.calculators.base import (
    CalculationResult,
    CalculatorSpec,
    DomainCalculator,
    ParamValue,
    make_num,
    req_float,
)


def mentzer_index(*, mcv_fl: float, rbc_m_ul: float) -> float:
    """Compute Mentzer Index (MCV / RBC) to differentiate iron deficiency vs thalassemia trait."""
    if rbc_m_ul <= 0.0:
        raise ValueError(f"rbc_m_ul must be positive, got {rbc_m_ul}")
    return mcv_fl / rbc_m_ul


def _run_mentzer_index(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        mentzer_index(
            mcv_fl=req_float(params, "mcv"),
            rbc_m_ul=req_float(params, "rbc"),
        ),
        [],
    )


DOMAIN_ANALYTE_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "mcv": (
        re.compile(r"\bmcv\b"),
        re.compile(r"\bmean\s+corpuscular\s+volume\b"),
    ),
    "rbc": (
        re.compile(r"\brbc\b"),
        re.compile(r"\bred\s+blood\s+cell(?:s)?(?:\s+count)?\b"),
        re.compile(r"\berythrocyte(?:s)?\b"),
    ),
}

DOMAIN_CALCULATORS: tuple[DomainCalculator, ...] = (
    DomainCalculator(
        spec=CalculatorSpec(
            slug="mentzer_index",
            medcalc_id=0,
            display_name="Mentzer Index (MCV / RBC)",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("mcv", "mcv", "fL", "Mean corpuscular volume (MCV)."),
                make_num("rbc", "rbc", "10^6/uL", "Red blood cell count (RBC)."),
            ),
        ),
        handler=_run_mentzer_index,
    ),
)
