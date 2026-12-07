"""Pure deterministic clinical formula calculators (Tier-1 MedCalc-Bench-Verified)."""

from __future__ import annotations

import math
from typing import Literal

SexLiteral = Literal["Male", "Female"]


def cockcroft_gault_crcl(
    *,
    sex: SexLiteral,
    age_years: float,
    weight_kg: float,
    height_cm: float,
    creatinine_mgdl: float,
) -> float:
    """Compute Creatinine Clearance (mL/min) using the Cockcroft-Gault equation.

    Follows MedCalc-Bench-Verified parity:
    - height_in = (height_cm / 100.0) * 39.3701
    - Devine IBW with BMI-based ABW / min(IBW, ABW) / AdjBW selection
    """
    if sex not in ("Male", "Female"):
        raise ValueError(f"Invalid sex for Cockcroft-Gault: {sex!r}")
    if height_cm <= 0.0:
        raise ValueError(f"height_cm must be positive, got {height_cm}")
    if creatinine_mgdl <= 0.0:
        raise ValueError(f"creatinine_mgdl must be positive, got {creatinine_mgdl}")

    height_m = height_cm / 100.0
    height_in = height_m * 39.3701
    bmi_val = weight_kg / (height_m**2)
    ibw = (50.0 if sex == "Male" else 45.5) + 2.3 * (height_in - 60.0)

    if bmi_val < 18.5:
        calc_weight = weight_kg
    elif bmi_val < 25.0:
        calc_weight = min(ibw, weight_kg)
    else:
        calc_weight = ibw + 0.4 * (weight_kg - ibw)

    sex_coeff = 1.0 if sex == "Male" else 0.85
    return ((140.0 - age_years) * calc_weight * sex_coeff) / (creatinine_mgdl * 72.0)


def ckd_epi_2021_cr(
    *,
    sex: SexLiteral,
    age_years: float,
    creatinine_mgdl: float,
) -> float:
    """Compute eGFR (mL/min/1.73 m^2) using the 2021 race-free CKD-EPI creatinine equation."""
    if sex not in ("Male", "Female"):
        raise ValueError(f"Invalid sex for CKD-EPI 2021: {sex!r}")
    if creatinine_mgdl <= 0.0:
        raise ValueError(f"creatinine_mgdl must be positive, got {creatinine_mgdl}")

    if sex == "Female":
        kappa = 0.7
        alpha = -0.241
        sex_mult = 1.012
    else:
        kappa = 0.9
        alpha = -0.302
        sex_mult = 1.0

    exponent = alpha if creatinine_mgdl <= kappa else -1.200
    result: float = 142.0 * ((creatinine_mgdl / kappa) ** exponent) * (0.9938**age_years) * sex_mult
    return result


def bmi(*, weight_kg: float, height_cm: float) -> float:
    """Compute Body Mass Index (kg/m^2)."""
    if height_cm <= 0.0:
        raise ValueError(f"height_cm must be positive, got {height_cm}")
    height_m = height_cm / 100.0
    return weight_kg / (height_m**2)


def corrected_calcium(*, calcium_mgdl: float, albumin_gdl: float) -> float:
    """Compute albumin-corrected serum calcium (mg/dL) via the Payne equation (normal Alb=4.0)."""
    return calcium_mgdl + 0.8 * (4.0 - albumin_gdl)


def meld_na_2016(
    *,
    creatinine_mgdl: float,
    bilirubin_mgdl: float,
    inr: float,
    sodium_meq: float,
    dialysis_twice_past_week: bool = False,
    cvvhd_24h_past_week: bool = False,
) -> int:
    """Compute MELD-Na score (UNOS/OPTN 2016), returning an integer in [6, 40]."""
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


def anion_gap(*, sodium_meq: float, chloride_meq: float, bicarbonate_meq: float) -> float:
    """Compute US-standard serum Anion Gap (mEq/L) without potassium."""
    return sodium_meq - (chloride_meq + bicarbonate_meq)


def bsa_mosteller(*, weight_kg: float, height_cm: float) -> float:
    """Compute Body Surface Area (m^2) using the Mosteller formula."""
    if weight_kg < 0.0 or height_cm < 0.0:
        raise ValueError(
            f"weight_kg and height_cm must be non-negative, got {weight_kg}, {height_cm}"
        )
    return math.sqrt((height_cm * weight_kg) / 3600.0)
