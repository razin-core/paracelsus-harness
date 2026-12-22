"""Hepatology & GI clinical calculators (MELD-Na 2016)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

from paracelsus_harness.calculators.base import (
    CalculationResult,
    CalculatorSpec,
    DomainCalculator,
    ParamValue,
    make_crit,
    make_num,
    opt_bool,
    req_float,
)


def meld_na_2016(
    *,
    creatinine_mgdl: float,
    bilirubin_mgdl: float,
    inr: float,
    sodium_meq: float,
    dialysis_twice_past_week: bool = False,
    cvvhd_24h_past_week: bool = False,
) -> int:
    """Compute MELD-Na score (UNOS/OPTN 2016), returning an integer in [6, 40].

    Note (R-11): Clinically superseded by MELD 3.0 (OPTN 2023); retained under
    ``superseded_by="meld_3_0"`` for MedCalc-Bench-Verified parity.
    """
    cr = max(1.0, creatinine_mgdl)
    bili = max(1.0, bilirubin_mgdl)
    inr_c = max(1.0, inr)

    if cr > 4.0 or dialysis_twice_past_week or cvvhd_24h_past_week:
        cr = 4.0

    na = min(137.0, max(125.0, sodium_meq))
    meld_raw = 0.957 * math.log(cr) + 0.378 * math.log(bili) + 1.120 * math.log(inr_c) + 0.643
    meld_i = round(meld_raw, 1) * 10.0

    if meld_i > 11.0:
        meld_na = meld_i + 1.32 * (137.0 - na) - 0.033 * meld_i * (137.0 - na)
    else:
        meld_na = meld_i

    return int(min(40, max(6, round(meld_na))))


def fib_4(
    *,
    age_years: float,
    ast_ul: float,
    alt_ul: float,
    platelets_10e9_l: float,
) -> float:
    """Compute Fibrosis-4 (FIB-4) Index: (Age * AST) / (Platelets[10^9/L] * sqrt(ALT))."""
    if platelets_10e9_l <= 0.0:
        raise ValueError(f"platelets_10e9_l must be positive, got {platelets_10e9_l}")
    if alt_ul <= 0.0:
        raise ValueError(f"alt_ul must be positive, got {alt_ul}")
    return (age_years * ast_ul) / (platelets_10e9_l * math.sqrt(alt_ul))


def _run_fib_4(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        fib_4(
            age_years=req_float(params, "age"),
            ast_ul=req_float(params, "ast"),
            alt_ul=req_float(params, "alt"),
            platelets_10e9_l=req_float(params, "platelets"),
        ),
        [],
    )


def _run_meld_na(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        meld_na_2016(
            creatinine_mgdl=req_float(params, "creatinine"),
            bilirubin_mgdl=req_float(params, "bilirubin"),
            inr=req_float(params, "inr"),
            sodium_meq=req_float(params, "sodium"),
            dialysis_twice_past_week=opt_bool(params, "dialysis_twice_past_week"),
            cvvhd_24h_past_week=opt_bool(params, "cvvhd_24h_past_week"),
        ),
        [],
    )


DOMAIN_ANALYTE_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "bilirubin": (
        re.compile(r"\bbilirubin\b"),
        re.compile(r"\btbili\b"),
        re.compile(r"\bt-?bili\b"),
        re.compile(r"\bbili\b"),
    ),
    "inr": (
        re.compile(r"\binr\b"),
        re.compile(r"\binternational\s+normalized\s+ratio\b"),
    ),
    "ast": (
        re.compile(r"\bast\b"),
        re.compile(r"\baspartate\s+(?:aminotransferase|transaminase)\b"),
        re.compile(r"\bsgot\b"),
    ),
    "alt": (
        re.compile(r"\balt\b"),
        re.compile(r"\balanine\s+(?:aminotransferase|transaminase)\b"),
        re.compile(r"\bsgpt\b"),
    ),
    "platelets": (
        re.compile(r"\bplatelets?\b"),
        re.compile(r"\bplt\b"),
        re.compile(r"\bthrombocytes?\b"),
    ),
}

DOMAIN_CALCULATORS: tuple[DomainCalculator, ...] = (
    DomainCalculator(
        spec=CalculatorSpec(
            slug="meld_na_2016",
            medcalc_id=23,
            display_name="MELD Na (UNOS/OPTN)",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            superseded_by="meld_3_0",
            fields=(
                make_num("creatinine", "creatinine", "mg/dL", "Serum creatinine."),
                make_num("bilirubin", "bilirubin", "mg/dL", "Total serum bilirubin."),
                make_num("inr", "inr", "dimensionless", "International Normalized Ratio (INR)."),
                make_num("sodium", "sodium", "mEq/L", "Serum sodium."),
                make_crit(
                    "dialysis_twice_past_week",
                    "Dialysis at least twice in the past week.",
                    require_explicit_negation_for_absent=False,
                ),
                make_crit(
                    "cvvhd_24h_past_week",
                    "Continuous veno-venous hemodialysis for >=24 hours in the past week.",
                    require_explicit_negation_for_absent=False,
                ),
            ),
        ),
        handler=_run_meld_na,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="fib_4",
            medcalc_id=19,
            display_name="Fibrosis-4 (FIB-4) Index for Liver Fibrosis",
            category="formula",
            adult_validated=True,
            age_group_default="adult",
            fields=(
                make_num("age", "age", "years", "Patient age in years."),
                make_num("ast", "ast", "U/L", "Aspartate aminotransferase (AST)."),
                make_num("alt", "alt", "U/L", "Alanine aminotransferase (ALT)."),
                make_num("platelets", "platelets", "10^9/L", "Platelet count."),
            ),
        ),
        handler=_run_fib_4,
    ),
)
