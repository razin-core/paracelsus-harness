"""Hematology & hemostasis clinical calculators (Mentzer Index, ISTH DIC)."""

from __future__ import annotations

import re
from collections.abc import Mapping

from paracelsus_harness.calculators.base import (
    CalculationResult,
    CalculatorSpec,
    DecisionThreshold,
    DomainCalculator,
    FieldPolicy,
    ParamValue,
    make_judg_enum,
    make_num,
    req_float,
    req_str,
    require_finite,
)
from paracelsus_harness.derivation import compute_anc_from_wbc_and_neutrophils


def mentzer_index(*, mcv_fl: float, rbc_m_ul: float) -> float:
    """Compute Mentzer Index (MCV / RBC) to differentiate iron deficiency vs thalassemia trait."""
    mcv_fl = require_finite(mcv_fl, "mcv_fl")
    rbc_m_ul = require_finite(rbc_m_ul, "rbc_m_ul")
    if rbc_m_ul <= 0.0:
        raise ValueError(f"rbc_m_ul must be positive, got {rbc_m_ul}")
    return mcv_fl / rbc_m_ul


_ISTH_FIBRIN_POINTS: dict[str, int] = {
    "no_increase": 0,
    "moderate_increase": 2,
    "strong_increase": 3,
}


def isth_dic(
    *,
    platelets_10e9_l: float,
    fibrin_marker_elevation: str,
    pt_prolongation_sec: float,
    fibrinogen_mgdl: float,
) -> int:
    """Compute ISTH Overt DIC Score (0..8)."""
    platelets_10e9_l = require_finite(platelets_10e9_l, "platelets_10e9_l")
    pt_prolongation_sec = require_finite(pt_prolongation_sec, "pt_prolongation_sec")
    fibrinogen_mgdl = require_finite(fibrinogen_mgdl, "fibrinogen_mgdl")
    if fibrin_marker_elevation not in _ISTH_FIBRIN_POINTS:
        raise ValueError(
            f"Invalid fibrin_marker_elevation for ISTH DIC: {fibrin_marker_elevation!r}"
        )
    score = 0
    if platelets_10e9_l < 50.0:
        score += 2
    elif platelets_10e9_l < 100.0:
        score += 1

    score += _ISTH_FIBRIN_POINTS[fibrin_marker_elevation]

    if pt_prolongation_sec > 6.0:
        score += 2
    elif pt_prolongation_sec >= 3.0:
        score += 1

    if fibrinogen_mgdl < 100.0:
        score += 1
    return score


def _run_mentzer_index(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        mentzer_index(
            mcv_fl=req_float(params, "mcv"),
            rbc_m_ul=req_float(params, "rbc"),
        ),
        [],
    )


def anc(
    *,
    wbc_10e9_l: float,
    neutrophils_percent: float | None = None,
    segmented_neutrophils_percent: float | None = None,
    bands_percent: float | None = None,
) -> float:
    """Compute Absolute Neutrophil Count (ANC) in 10^9/L via derivation.py single source."""
    res = compute_anc_from_wbc_and_neutrophils(
        wbc_10e9_l=wbc_10e9_l,
        segmented_pct=segmented_neutrophils_percent,
        bands_pct=bands_percent,
        total_neutrophils_pct=neutrophils_percent,
    )
    if res.status != "ANSWERED" or res.anc_10e9_l is None:
        raise ValueError(res.warning or "Incomplete neutrophil inputs for ANC.")
    return res.anc_10e9_l


def _run_anc(params: Mapping[str, ParamValue]) -> CalculationResult:
    wbc_val = req_float(params, "wbc")
    total_pct = (
        req_float(params, "neutrophils_percent")
        if "neutrophils_percent" in params
        else None
    )
    seg_pct = (
        req_float(params, "segmented_neutrophils_percent")
        if "segmented_neutrophils_percent" in params
        else None
    )
    bands_pct = req_float(params, "bands_percent") if "bands_percent" in params else None
    return (
        anc(
            wbc_10e9_l=wbc_val,
            neutrophils_percent=total_pct,
            segmented_neutrophils_percent=seg_pct,
            bands_percent=bands_pct,
        ),
        [],
    )


def _run_isth_dic(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        isth_dic(
            platelets_10e9_l=req_float(params, "platelets"),
            fibrin_marker_elevation=req_str(params, "fibrin_marker_elevation"),
            pt_prolongation_sec=req_float(params, "pt_prolongation"),
            fibrinogen_mgdl=req_float(params, "fibrinogen"),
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
    "pt_prolongation": (
        re.compile(r"\bpt\s+prolongation\b"),
        re.compile(r"\bprolonged\s+pt\b"),
        re.compile(r"\bprothrombin\s+time\b"),
        re.compile(r"\bpt\b"),
    ),
    "fibrinogen": (
        re.compile(r"\bfibrinogen\b"),
    ),
    "neutrophils_percent": (
        re.compile(r"\bneutrophils?\b"),
        re.compile(r"\bneut(?:s)?\b(?=\s*(?:[:=\-\d%]))"),
        re.compile(r"\bpmns?\b"),
    ),
    "segmented_neutrophils_percent": (
        re.compile(r"\bsegmented(?:\s+neutrophils?)?\b"),
        re.compile(r"\bsegs?\b"),
        re.compile(r"\bpolys?\b"),
    ),
    "bands_percent": (
        re.compile(r"\bband(?:\s+neutrophils?|s)?\b"),
        re.compile(r"\bstabs?\b"),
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
    DomainCalculator(
        spec=CalculatorSpec(
            slug="isth_dic",
            medcalc_id=0,
            display_name="ISTH Criteria for Overt DIC",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(5.0, "ge", label="overt_dic"),
            ),
            fields=(
                make_num("platelets", "platelets", "10^9/L", "Platelet count."),
                make_judg_enum(
                    "fibrin_marker_elevation",
                    "Fibrin-related marker (D-dimer / FDP) elevation: "
                    "'no_increase', 'moderate_increase', or 'strong_increase'.",
                    ("no_increase", "moderate_increase", "strong_increase"),
                    "no_increase",
                    strict_abstain_if_missing=False,
                ),
                make_num(
                    "pt_prolongation",
                    "pt_prolongation",
                    "sec",
                    "Prolongation of prothrombin time (PT) above upper limit of normal (sec).",
                ),
                make_num("fibrinogen", "fibrinogen", "mg/dL", "Fibrinogen level (mg/dL or g/L)."),
            ),
        ),
        handler=_run_isth_dic,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="anc",
            medcalc_id=0,
            display_name="Absolute Neutrophil Count (ANC)",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            decision_thresholds=(
                DecisionThreshold(1.5, "lt", label="mild_neutropenia"),
                DecisionThreshold(1.0, "lt", label="moderate_neutropenia"),
                DecisionThreshold(0.5, "lt", label="severe_neutropenia"),
            ),
            fields=(
                make_num("wbc", "wbc", "10^9/L", "White blood cell count (WBC)."),
                FieldPolicy(
                    name="neutrophils_percent",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description=(
                        "Total neutrophil percentage (%) if reported directly "
                        "(optional when segmented_neutrophils_percent is provided)."
                    ),
                    analyte_id="neutrophils_percent",
                    canonical_unit="%",
                    allow_not_mentioned=True,
                ),
                FieldPolicy(
                    name="segmented_neutrophils_percent",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description=(
                        "Segmented neutrophils percentage (%, segs/с/я) "
                        "(optional when neutrophils_percent is provided)."
                    ),
                    analyte_id="segmented_neutrophils_percent",
                    canonical_unit="%",
                    allow_not_mentioned=True,
                ),
                FieldPolicy(
                    name="bands_percent",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description="Band (immature) neutrophils percentage (%, bands/stabs/п/я).",
                    analyte_id="bands_percent",
                    canonical_unit="%",
                    allow_not_mentioned=True,
                ),
            ),
        ),
        handler=_run_anc,
    ),
)
