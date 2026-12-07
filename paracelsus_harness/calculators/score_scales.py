"""Pure deterministic clinical point-score calculators (Tier-1 MedCalc-Bench-Verified)."""

from __future__ import annotations

from typing import Literal

SexLiteral = Literal["Male", "Female"]

_HEART_HISTORY_POINTS: dict[str, int] = {
    "Slightly suspicious": 0,
    "Moderately suspicious": 1,
    "Highly suspicious": 2,
}

_HEART_ECG_POINTS: dict[str, int] = {
    "Normal": 0,
    "Non-specific repolarization disturbance": 1,
    "Significant ST deviation": 2,
}

_HEART_TROPONIN_POINTS: dict[str, int] = {
    "less than or equal to normal limit": 0,
    "between the normal limit or up to three times the normal limit": 1,
    "greater than three times normal limit": 2,
}


def cha2ds2_vasc(
    *,
    age_years: float,
    sex: SexLiteral,
    chf: bool = False,
    hypertension: bool = False,
    stroke_tia_te: bool = False,
    vascular_disease: bool = False,
    diabetes: bool = False,
) -> int:
    """Compute CHA2DS2-VASc score (0..9) for atrial fibrillation stroke risk."""
    if sex not in ("Male", "Female"):
        raise ValueError(f"Invalid sex for CHA2DS2-VASc: {sex!r}")

    score = 0
    if age_years >= 75.0:
        score += 2
    elif age_years >= 65.0:
        score += 1

    if sex == "Female":
        score += 1
    if chf:
        score += 1
    if hypertension:
        score += 1
    if stroke_tia_te:
        score += 2
    if vascular_disease:
        score += 1
    if diabetes:
        score += 1
    return score


def wells_pe(
    *,
    heart_rate_bpm: float,
    clinical_dvt_signs: bool = False,
    pe_most_likely: bool = False,
    immobilization_3d: bool = False,
    surgery_4w: bool = False,
    prior_pe: bool = False,
    prior_dvt: bool = False,
    hemoptysis: bool = False,
    malignancy: bool = False,
) -> float:
    """Compute Wells' Criteria for Pulmonary Embolism (0.0..12.5, step 0.5)."""
    score = 0.0
    if clinical_dvt_signs:
        score += 3.0
    if pe_most_likely:
        score += 3.0
    if heart_rate_bpm > 100.0:
        score += 1.5
    if immobilization_3d or surgery_4w:
        score += 1.5
    if prior_pe or prior_dvt:
        score += 1.5
    if hemoptysis:
        score += 1.0
    if malignancy:
        score += 1.0
    return score


def wells_dvt(
    *,
    active_cancer: bool = False,
    paralysis_paresis_plaster: bool = False,
    localized_tenderness: bool = False,
    entire_leg_swollen: bool = False,
    calf_swelling_gt_3cm: bool = False,
    pitting_edema_symptomatic_leg: bool = False,
    collateral_superficial_veins: bool = False,
    prior_dvt: bool = False,
    bedridden_gt_3d: bool = False,
    major_surgery_12w: bool = False,
    alternative_dx_as_likely: bool = False,
) -> int:
    """Compute Wells' Criteria for Deep Vein Thrombosis (-2..9)."""
    score = 0
    for flag in (
        active_cancer,
        paralysis_paresis_plaster,
        localized_tenderness,
        entire_leg_swollen,
        calf_swelling_gt_3cm,
        pitting_edema_symptomatic_leg,
        collateral_superficial_veins,
        prior_dvt,
    ):
        if flag:
            score += 1
    if bedridden_gt_3d or major_surgery_12w:
        score += 1
    if alternative_dx_as_likely:
        score -= 2
    return score


def heart_score(
    *,
    suspicion_history: str,
    ecg: str,
    age_years: float,
    initial_troponin: str,
    atherosclerotic_disease: bool = False,
    hypertension: bool = False,
    hypercholesterolemia: bool = False,
    diabetes: bool = False,
    obesity: bool = False,
    smoking: bool = False,
    family_history_premature_cvd: bool = False,
) -> int:
    """Compute HEART Score (0..10) for major adverse cardiac events."""
    try:
        history_pts = _HEART_HISTORY_POINTS[suspicion_history]
    except KeyError as exc:
        raise ValueError(f"Invalid HEART suspicion_history: {suspicion_history!r}") from exc

    try:
        ecg_pts = _HEART_ECG_POINTS[ecg]
    except KeyError as exc:
        raise ValueError(f"Invalid HEART ecg: {ecg!r}") from exc

    try:
        troponin_pts = _HEART_TROPONIN_POINTS[initial_troponin]
    except KeyError as exc:
        raise ValueError(f"Invalid HEART initial_troponin: {initial_troponin!r}") from exc

    if age_years >= 65.0:
        age_pts = 2
    elif age_years >= 45.0:
        age_pts = 1
    else:
        age_pts = 0

    rf_count = sum(
        1
        for flag in (
            hypertension,
            hypercholesterolemia,
            diabetes,
            obesity,
            smoking,
            family_history_premature_cvd,
        )
        if flag
    )
    if atherosclerotic_disease or rf_count >= 3:
        rf_pts = 2
    elif rf_count >= 1:
        rf_pts = 1
    else:
        rf_pts = 0

    return history_pts + ecg_pts + age_pts + rf_pts + troponin_pts


def curb_65(
    *,
    bun_mgdl: float,
    respiratory_rate: float,
    sbp_mmhg: float,
    dbp_mmhg: float,
    age_years: float,
    confusion: bool = False,
) -> int:
    """Compute CURB-65 score (0..5) for community-acquired pneumonia severity."""
    score = 0
    if confusion:
        score += 1
    if bun_mgdl > 19.0:
        score += 1
    if respiratory_rate >= 30.0:
        score += 1
    if sbp_mmhg < 90.0 or dbp_mmhg <= 60.0:
        score += 1
    if age_years >= 65.0:
        score += 1
    return score
