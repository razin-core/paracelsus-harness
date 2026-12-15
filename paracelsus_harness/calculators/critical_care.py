"""Critical care & pulmonary clinical calculators (Wells PE, Wells DVT, CURB-65)."""

from __future__ import annotations

import re
from collections.abc import Mapping

from paracelsus_harness.calculators.base import (
    CalculationResult,
    CalculatorSpec,
    DomainCalculator,
    ParamValue,
    make_crit,
    make_judg_bool,
    make_num,
    opt_bool,
    req_float,
)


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


def _run_wells_pe(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        wells_pe(
            heart_rate_bpm=req_float(params, "heart_rate"),
            clinical_dvt_signs=opt_bool(params, "clinical_dvt_signs"),
            pe_most_likely=opt_bool(params, "pe_most_likely"),
            immobilization_3d=opt_bool(params, "immobilization_3d"),
            surgery_4w=opt_bool(params, "surgery_4w"),
            prior_pe=opt_bool(params, "prior_pe"),
            prior_dvt=opt_bool(params, "prior_dvt"),
            hemoptysis=opt_bool(params, "hemoptysis"),
            malignancy=opt_bool(params, "malignancy"),
        ),
        [],
    )


def _run_wells_dvt(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        wells_dvt(
            active_cancer=opt_bool(params, "active_cancer"),
            paralysis_paresis_plaster=opt_bool(params, "paralysis_paresis_plaster"),
            localized_tenderness=opt_bool(params, "localized_tenderness"),
            entire_leg_swollen=opt_bool(params, "entire_leg_swollen"),
            calf_swelling_gt_3cm=opt_bool(params, "calf_swelling_gt_3cm"),
            pitting_edema_symptomatic_leg=opt_bool(params, "pitting_edema_symptomatic_leg"),
            collateral_superficial_veins=opt_bool(params, "collateral_superficial_veins"),
            prior_dvt=opt_bool(params, "prior_dvt"),
            bedridden_gt_3d=opt_bool(params, "bedridden_gt_3d"),
            major_surgery_12w=opt_bool(params, "major_surgery_12w"),
            alternative_dx_as_likely=opt_bool(params, "alternative_dx_as_likely"),
        ),
        [],
    )


def _run_curb_65(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        curb_65(
            bun_mgdl=req_float(params, "bun"),
            respiratory_rate=req_float(params, "respiratory_rate"),
            sbp_mmhg=req_float(params, "sbp"),
            dbp_mmhg=req_float(params, "dbp"),
            age_years=req_float(params, "age"),
            confusion=opt_bool(params, "confusion"),
        ),
        [],
    )


DOMAIN_ANALYTE_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "respiratory_rate": (
        re.compile(r"\brespiratory\s+rate\b"),
        re.compile(r"\bresp(?:irations?)?\b"),
        re.compile(r"\brr\b(?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\bbreaths\s*(?:/|per)\s*min(?:ute)?\b"),
    ),
}

DOMAIN_CALCULATORS: tuple[DomainCalculator, ...] = (
    DomainCalculator(
        spec=CalculatorSpec(
            slug="wells_pe",
            medcalc_id=8,
            display_name="Wells' Criteria for Pulmonary Embolism",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            fields=(
                make_crit(
                    "clinical_dvt_signs",
                    "Clinical signs and symptoms of Deep Vein Thrombosis.",
                    normal_antonym_patterns=("symmetric", "symmetrical", "normal extremities"),
                ),
                make_judg_bool(
                    "pe_most_likely",
                    "Pulmonary Embolism is #1 diagnosis OR equally likely.",
                    strict_abstain_if_missing=True,
                ),
                make_num("heart_rate", "heart_rate", "bpm", "Heart rate or pulse."),
                make_crit(
                    "immobilization_3d",
                    "Immobilization for at least 3 days.",
                    require_explicit_negation_for_absent=False,
                ),
                make_crit("surgery_4w", "Surgery in the previous 4 weeks."),
                make_crit("prior_pe", "Previously documented Pulmonary Embolism."),
                make_crit("prior_dvt", "Previously documented Deep Vein Thrombosis."),
                make_crit("hemoptysis", "Hemoptysis.", normal_antonym_patterns=("clear sputum",)),
                make_crit("malignancy", "Malignancy with treatment within 6 months or palliative."),
            ),
        ),
        handler=_run_wells_pe,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="wells_dvt",
            medcalc_id=16,
            display_name="Wells' Criteria for DVT",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            fields=(
                make_crit(
                    "active_cancer",
                    "Active cancer (treatment within 6 months or palliative).",
                ),
                make_crit(
                    "paralysis_paresis_plaster",
                    "Paralysis, paresis, or recent plaster immobilization of the lower extremity.",
                    normal_antonym_patterns=("full strength", "5/5 strength", "intact motor"),
                ),
                make_crit(
                    "localized_tenderness",
                    "Localized tenderness along the deep venous system.",
                    normal_antonym_patterns=("nontender", "non-tender"),
                ),
                make_crit(
                    "entire_leg_swollen",
                    "Entire leg swollen.",
                    normal_antonym_patterns=("symmetric", "symmetrical"),
                ),
                make_crit(
                    "calf_swelling_gt_3cm",
                    "Calf swelling >3 cm compared to the asymptomatic leg.",
                    normal_antonym_patterns=("symmetric", "symmetrical"),
                    require_explicit_negation_for_absent=False,
                ),
                make_crit(
                    "pitting_edema_symptomatic_leg",
                    "Pitting edema confined to symptomatic leg.",
                    normal_antonym_patterns=("symmetric", "symmetrical"),
                ),
                make_crit(
                    "collateral_superficial_veins",
                    "Collateral (nonvaricose) superficial veins present.",
                ),
                make_crit("prior_dvt", "Previously documented Deep Vein Thrombosis."),
                make_crit(
                    "bedridden_gt_3d",
                    "Recently bedridden >3 days.",
                    require_explicit_negation_for_absent=False,
                ),
                make_crit(
                    "major_surgery_12w",
                    "Major surgery within 12 weeks.",
                    require_explicit_negation_for_absent=False,
                ),
                make_judg_bool(
                    "alternative_dx_as_likely",
                    "Alternative diagnosis to DVT as likely or more likely.",
                    strict_abstain_if_missing=True,
                ),
            ),
        ),
        handler=_run_wells_dvt,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="curb_65",
            medcalc_id=45,
            display_name="CURB-65 Score for Pneumonia Severity",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            fields=(
                make_crit(
                    "confusion",
                    "New onset confusion / disorientation.",
                    normal_antonym_patterns=(
                        "alert",
                        "a&o",
                        "oriented",
                        "gcs 15",
                        "gcs of 15",
                        "lucid",
                        "intact mental status",
                        "normal mental status",
                    ),
                ),
                make_num("bun", "bun", "mg/dL", "Blood Urea Nitrogen (BUN)."),
                make_num(
                    "respiratory_rate",
                    "respiratory_rate",
                    "breaths/min",
                    "Respiratory rate.",
                ),
                make_num("sbp", "sbp", "mmHg", "Systolic blood pressure."),
                make_num("dbp", "dbp", "mmHg", "Diastolic blood pressure."),
                make_num("age", "age", "years", "Patient age in years."),
            ),
        ),
        handler=_run_curb_65,
    ),
)
