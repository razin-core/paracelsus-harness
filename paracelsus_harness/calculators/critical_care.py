"""Critical care & pulmonary clinical calculators (Wells PE, Wells DVT, CURB-65)."""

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
    make_crit,
    make_judg_bool,
    make_num,
    opt_bool,
    req_float,
    req_str,
    require_finite,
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
    """Compute CURB-65 score (0..5) for community-acquired pneumonia severity.

    Note (RT-09c): The BUN threshold `bun_mgdl > 19.0` follows the MDCalc / MedCalc-Bench
    US specification (in contrast to the UK BTS guideline threshold of urea > 7.0 mmol/L,
    ~19.6 mg/dL BUN). Keep `19.0` intact for benchmark parity.
    """
    score = 0
    if confusion:
        score += 1
    if bun_mgdl > 19.0:  # MDCalc / MedCalc-Bench US threshold (vs BTS > 7.0 mmol/L urea)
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


def shock_index(*, heart_rate_bpm: float, sbp_mmhg: float) -> float:
    """Compute Shock Index (HR / SBP) in bpm/mmHg."""
    heart_rate_bpm = require_finite(heart_rate_bpm, "heart_rate_bpm")
    sbp_mmhg = require_finite(sbp_mmhg, "sbp_mmhg")
    if sbp_mmhg <= 0.0:
        raise ValueError(f"sbp_mmhg must be positive, got {sbp_mmhg}")
    return heart_rate_bpm / sbp_mmhg


def pao2_fio2(*, pao2_mmhg: float, fio2_fraction: float) -> float:
    """Compute PaO2/FiO2 (P/F) oxygenation ratio in mmHg."""
    pao2_mmhg = require_finite(pao2_mmhg, "pao2_mmhg")
    fio2_fraction = require_finite(fio2_fraction, "fio2_fraction")
    if not (0.21 <= fio2_fraction <= 1.0):
        raise ValueError(f"fio2_fraction must be within [0.21, 1.0], got {fio2_fraction}")
    return pao2_mmhg / fio2_fraction


def parkland_burns(*, weight_kg: float, tbsa_percent: float) -> float:
    """Compute 24-hour Parkland burn resuscitation volume (mL): 4 * weight_kg * TBSA%."""
    weight_kg = require_finite(weight_kg, "weight_kg")
    tbsa_percent = require_finite(tbsa_percent, "tbsa_percent")
    if weight_kg <= 0.0:
        raise ValueError(f"weight_kg must be positive, got {weight_kg}")
    if not (0.0 < tbsa_percent <= 100.0):
        raise ValueError(f"tbsa_percent must be in (0, 100], got {tbsa_percent}")
    return 4.0 * weight_kg * tbsa_percent


def _run_shock_index(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        shock_index(
            heart_rate_bpm=req_float(params, "heart_rate"),
            sbp_mmhg=req_float(params, "sbp"),
        ),
        [],
    )


def a_a_gradient(
    *,
    fio2_fraction: float,
    pao2_mmhg: float,
    paco2_mmhg: float,
    atmospheric_pressure_mmhg: float = 760.0,
) -> float:
    """Compute Alveolar-arterial (A-a) oxygen gradient in mmHg (sea-level default Patm=760)."""
    fio2_fraction = require_finite(fio2_fraction, "fio2_fraction")
    pao2_mmhg = require_finite(pao2_mmhg, "pao2_mmhg")
    paco2_mmhg = require_finite(paco2_mmhg, "paco2_mmhg")
    atmospheric_pressure_mmhg = require_finite(
        atmospheric_pressure_mmhg, "atmospheric_pressure_mmhg"
    )
    if fio2_fraction <= 0.0:
        raise ValueError(f"fio2_fraction must be positive, got {fio2_fraction}")
    p_a_o2 = fio2_fraction * (atmospheric_pressure_mmhg - 47.0) - (paco2_mmhg / 0.8)
    return p_a_o2 - pao2_mmhg


def _run_a_a_gradient(params: Mapping[str, ParamValue]) -> CalculationResult:
    patm = (
        req_float(params, "atmospheric_pressure")
        if "atmospheric_pressure" in params
        else 760.0
    )
    return (
        a_a_gradient(
            fio2_fraction=req_float(params, "fio2"),
            pao2_mmhg=req_float(params, "pao2"),
            paco2_mmhg=req_float(params, "paco2"),
            atmospheric_pressure_mmhg=patm,
        ),
        [],
    )


def _run_pao2_fio2(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        pao2_fio2(
            pao2_mmhg=req_float(params, "pao2"),
            fio2_fraction=req_float(params, "fio2"),
        ),
        [],
    )


def _run_parkland_burns(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        parkland_burns(
            weight_kg=req_float(params, "weight"),
            tbsa_percent=req_float(params, "tbsa"),
        ),
        [],
    )


def sirs(
    *,
    temperature_c: float,
    heart_rate_bpm: float,
    respiratory_rate: float,
    wbc_10e9_l: float,
    paco2_mmhg: float | None = None,
    bands_percent: float | None = None,
) -> int:
    """Compute Systemic Inflammatory Response Syndrome (SIRS) score (0..4)."""
    temperature_c = require_finite(temperature_c, "temperature_c")
    heart_rate_bpm = require_finite(heart_rate_bpm, "heart_rate_bpm")
    respiratory_rate = require_finite(respiratory_rate, "respiratory_rate")
    wbc_10e9_l = require_finite(wbc_10e9_l, "wbc_10e9_l")
    if paco2_mmhg is not None:
        paco2_mmhg = require_finite(paco2_mmhg, "paco2_mmhg")
    if bands_percent is not None:
        bands_percent = require_finite(bands_percent, "bands_percent")
    score = 0
    if temperature_c > 38.0 or temperature_c < 36.0:
        score += 1
    if heart_rate_bpm > 90.0:
        score += 1
    if respiratory_rate > 20.0 or (paco2_mmhg is not None and paco2_mmhg < 32.0):
        score += 1
    if (
        wbc_10e9_l > 12.0
        or wbc_10e9_l < 4.0
        or (bands_percent is not None and bands_percent > 10.0)
    ):
        score += 1
    return score


def qsofa(
    *,
    respiratory_rate: float,
    sbp_mmhg: float,
    altered_mentation: bool = False,
) -> int:
    """Compute Quick SOFA (qSOFA) sepsis screening score (0..3)."""
    respiratory_rate = require_finite(respiratory_rate, "respiratory_rate")
    sbp_mmhg = require_finite(sbp_mmhg, "sbp_mmhg")
    score = 0
    if respiratory_rate >= 22.0:
        score += 1
    if sbp_mmhg <= 100.0:
        score += 1
    if altered_mentation:
        score += 1
    return score


_GCS_EYE_POINTS: dict[str, int] = {"1": 1, "2": 2, "3": 3, "4": 4}
_GCS_VERBAL_POINTS: dict[str, int] = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
_GCS_MOTOR_POINTS: dict[str, int] = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}


def gcs(
    *,
    eye_opening: str,
    verbal_response: str,
    motor_response: str,
) -> int:
    """Compute Glasgow Coma Scale (GCS) total score (3..15)."""
    if eye_opening not in _GCS_EYE_POINTS:
        raise ValueError(f"Invalid eye_opening for GCS: {eye_opening!r}")
    if verbal_response not in _GCS_VERBAL_POINTS:
        raise ValueError(f"Invalid verbal_response for GCS: {verbal_response!r}")
    if motor_response not in _GCS_MOTOR_POINTS:
        raise ValueError(f"Invalid motor_response for GCS: {motor_response!r}")
    return (
        _GCS_EYE_POINTS[eye_opening]
        + _GCS_VERBAL_POINTS[verbal_response]
        + _GCS_MOTOR_POINTS[motor_response]
    )


def _run_sirs(params: Mapping[str, ParamValue]) -> CalculationResult:
    paco2_val = req_float(params, "paco2") if "paco2" in params else None
    bands_val = req_float(params, "bands_percent") if "bands_percent" in params else None
    return (
        sirs(
            temperature_c=req_float(params, "temperature"),
            heart_rate_bpm=req_float(params, "heart_rate"),
            respiratory_rate=req_float(params, "respiratory_rate"),
            wbc_10e9_l=req_float(params, "wbc"),
            paco2_mmhg=paco2_val,
            bands_percent=bands_val,
        ),
        [],
    )


def _run_qsofa(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        qsofa(
            respiratory_rate=req_float(params, "respiratory_rate"),
            sbp_mmhg=req_float(params, "sbp"),
            altered_mentation=opt_bool(params, "altered_mentation"),
        ),
        [],
    )


def centor_mcisaac(
    *,
    temperature_c: float,
    age_years: float,
    absence_of_cough: bool = False,
    tender_anterior_cervical_adenopathy: bool = False,
    tonsillar_swelling_or_exudate: bool = False,
) -> int:
    """Compute Modified Centor (McIsaac) Score (-1..5) for strep pharyngitis (MedCalc ID 20)."""
    temperature_c = require_finite(temperature_c, "temperature_c")
    age_years = require_finite(age_years, "age_years")
    if age_years < 3.0:
        raise ValueError(f"centor_mcisaac is not validated for age < 3 years, got {age_years}")
    score = 0
    if temperature_c > 38.0:
        score += 1
    if absence_of_cough:
        score += 1
    if tender_anterior_cervical_adenopathy:
        score += 1
    if tonsillar_swelling_or_exudate:
        score += 1
    if age_years < 15.0:
        score += 1
    elif age_years >= 45.0:
        score -= 1
    return score


def _run_centor_mcisaac(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        centor_mcisaac(
            temperature_c=req_float(params, "temperature"),
            age_years=req_float(params, "age"),
            absence_of_cough=opt_bool(params, "absence_of_cough"),
            tender_anterior_cervical_adenopathy=opt_bool(
                params, "tender_anterior_cervical_adenopathy"
            ),
            tonsillar_swelling_or_exudate=opt_bool(params, "tonsillar_swelling_or_exudate"),
        ),
        [],
    )


def _run_gcs(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        gcs(
            eye_opening=req_str(params, "eye_opening"),
            verbal_response=req_str(params, "verbal_response"),
            motor_response=req_str(params, "motor_response"),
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
    "pao2": (
        re.compile(r"\bpao2\b"),
        re.compile(r"\bpa\s*o2\b"),
        re.compile(r"\bpo2\b"),
        re.compile(r"\bpartial\s+pressure\s+of\s+oxygen\b"),
        re.compile(r"\barterial\s+(?:oxygen|o2)\b"),
    ),
    "fio2": (
        re.compile(r"\bfio2\b"),
        re.compile(r"\bfi\s*o2\b"),
        re.compile(r"\bfraction\s+of\s+inspired\s+oxygen\b"),
        re.compile(r"\binspired\s+oxygen\b"),
        re.compile(r"\b(?:on\s+)?room\s+air\b"),
        re.compile(r"\bon\s+ra\b"),
    ),
    "atmospheric_pressure": (
        re.compile(r"\b(?:atmospheric|barometric)\s+pressure\b"),
        re.compile(r"\bpatm\b"),
        re.compile(r"\bpb\b(?=\s*(?:[:=\d]|$))"),
    ),
    "tbsa": (
        re.compile(r"\btbsa\b"),
        re.compile(r"\btotal\s+body\s+surface\s+area\b"),
        re.compile(r"\bburn(?:ed|s)?\s+(?:area|surface)\b"),
    ),
    "temperature": (
        re.compile(r"\btemp(?:erature)?\b"),
        re.compile(r"\btmax\b"),
        re.compile(r"\bfever\b"),
    ),
    "paco2": (
        re.compile(r"\bpaco2\b"),
        re.compile(r"\bpa\s*co2\b"),
        re.compile(r"\bpco2\b"),
        re.compile(r"\bpco2\b"),
    ),
    "wbc": (
        re.compile(r"\bwbc\b"),
        re.compile(r"\bwhite\s+blood\s+cell(?:s)?(?:\s+count)?\b"),
        re.compile(r"\bleukocyte(?:s)?\b"),
    ),
    "bands_percent": (
        re.compile(r"\bbands?\b"),
        re.compile(r"\bbandemia\b"),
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
            decision_thresholds=(
                DecisionThreshold(4.0, "gt", label="pe_likely"),
            ),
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
            decision_thresholds=(
                DecisionThreshold(2.0, "ge", label="dvt_likely"),
            ),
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
            decision_thresholds=(
                DecisionThreshold(2.0, "ge", label="moderate_risk"),
                DecisionThreshold(3.0, "ge", label="severe_pneumonia"),
            ),
            fields=(
                make_crit(
                    "confusion",
                    "New onset confusion / disorientation.",
                    normal_antonym_patterns=(
                        "alert",
                        "a&o",
                        "a&ox3",
                        "a&ox4",
                        "ao x 3",
                        "alert and oriented",
                        "oriented",
                        "gcs 15",
                        "gcs of 15",
                        "шкг 15",
                        "свідомість ясна",
                        "сознание ясное",
                        "орієнтований",
                        "орієнтована",
                        "ориентирован",
                        "ориентирована",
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
    DomainCalculator(
        spec=CalculatorSpec(
            slug="shock_index",
            medcalc_id=0,
            display_name="Shock Index (HR / SBP)",
            category="formula",
            adult_validated=True,
            age_group_default="adult",
            fields=(
                make_num("heart_rate", "heart_rate", "bpm", "Heart rate or pulse."),
                make_num("sbp", "sbp", "mmHg", "Systolic blood pressure."),
            ),
        ),
        handler=_run_shock_index,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="pao2_fio2",
            medcalc_id=0,
            display_name="PaO2/FiO2 Ratio (P/F Ratio)",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("pao2", "pao2", "mmHg", "Arterial partial pressure of oxygen (PaO2)."),
                make_num(
                    "fio2",
                    "fio2",
                    "fraction",
                    "Fraction of inspired oxygen (FiO2, 0.21-1.0 or %).",
                ),
            ),
        ),
        handler=_run_pao2_fio2,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="a_a_gradient",
            medcalc_id=0,
            display_name="A-a (Alveolar-arterial) Oxygen Gradient",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num(
                    "fio2",
                    "fio2",
                    "fraction",
                    "Fraction of inspired oxygen (FiO2: 0.21-1.0, %, or explicit room air = 21%). "
                    "Never estimate FiO2 from O2 flow rate (L/min).",
                ),
                make_num("pao2", "pao2", "mmHg", "Arterial partial pressure of oxygen (PaO2)."),
                make_num(
                    "paco2",
                    "paco2",
                    "mmHg",
                    "Arterial partial pressure of carbon dioxide (PaCO2).",
                ),
                FieldPolicy(
                    name="atmospheric_pressure",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description=(
                        "Optional barometric/atmospheric pressure (mmHg or kPa; "
                        "defaults to sea-level 760 mmHg when omitted)."
                    ),
                    analyte_id="atmospheric_pressure",
                    canonical_unit="mmHg",
                    allow_not_mentioned=True,
                ),
            ),
        ),
        handler=_run_a_a_gradient,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="parkland_burns",
            medcalc_id=0,
            display_name="Parkland Formula for Burns (24h Fluid Resuscitation)",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("weight", "weight", "kg", "Patient body weight."),
                make_num("tbsa", "tbsa", "%", "Total body surface area burned (% TBSA)."),
            ),
        ),
        handler=_run_parkland_burns,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="sirs",
            medcalc_id=51,
            display_name="SIRS Criteria (Systemic Inflammatory Response Syndrome)",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(2.0, "ge", label="sirs_met"),
            ),
            fields=(
                make_num("temperature", "temperature", "degC", "Body temperature (°C or °F)."),
                make_num("heart_rate", "heart_rate", "bpm", "Heart rate or pulse."),
                make_num(
                    "respiratory_rate",
                    "respiratory_rate",
                    "breaths/min",
                    "Respiratory rate.",
                ),
                FieldPolicy(
                    name="paco2",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description="Optional arterial PaCO2 (mmHg or kPa).",
                    analyte_id="paco2",
                    canonical_unit="mmHg",
                    allow_not_mentioned=True,
                ),
                make_num("wbc", "wbc", "10^9/L", "White blood cell count (WBC)."),
                FieldPolicy(
                    name="bands_percent",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description="Optional immature neutrophils (bands %).",
                    analyte_id="bands_percent",
                    canonical_unit="%",
                    allow_not_mentioned=True,
                ),
            ),
        ),
        handler=_run_sirs,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="qsofa",
            medcalc_id=0,
            display_name="qSOFA (Quick Sequential Organ Failure Assessment)",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(2.0, "ge", label="high_risk_sepsis"),
            ),
            fields=(
                make_num(
                    "respiratory_rate",
                    "respiratory_rate",
                    "breaths/min",
                    "Respiratory rate.",
                ),
                make_num("sbp", "sbp", "mmHg", "Systolic blood pressure."),
                make_crit(
                    "altered_mentation",
                    "Altered mentation (GCS < 15, confusion, or acute mental status change).",
                    normal_antonym_patterns=(
                        "alert",
                        "a&o",
                        "a&ox3",
                        "a&ox4",
                        "ao x 3",
                        "alert and oriented",
                        "oriented",
                        "gcs 15",
                        "gcs of 15",
                        "шкг 15",
                        "свідомість ясна",
                        "сознание ясное",
                        "орієнтований",
                        "орієнтована",
                        "ориентирован",
                        "ориентирована",
                        "lucid",
                        "intact mental status",
                        "normal mental status",
                    ),
                ),
            ),
        ),
        handler=_run_qsofa,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="gcs",
            medcalc_id=21,
            display_name="Glasgow Coma Scale (GCS)",
            category="score",
            adult_validated=False,
            age_group_default="all_ages",
            decision_thresholds=(
                DecisionThreshold(8.0, "le", label="severe_coma"),
                DecisionThreshold(12.0, "le", label="moderate_impairment"),
            ),
            fields=(
                FieldPolicy(
                    name="eye_opening",
                    field_kind="clinical_criterion",
                    value_type="enum",
                    description=(
                        "Best eye opening response: '1' (none), '2' (to pain), "
                        "'3' (to verbal), '4' (spontaneous)."
                    ),
                    enum_values=("1", "2", "3", "4"),
                    allow_not_mentioned=True,
                    default_value=None,
                    strict_abstain_if_missing=False,
                ),
                FieldPolicy(
                    name="verbal_response",
                    field_kind="clinical_criterion",
                    value_type="enum",
                    description=(
                        "Best verbal response: '1' (none), '2' (incomprehensible sounds), "
                        "'3' (inappropriate words), '4' (confused), '5' (oriented). "
                        "If patient is intubated, has an endotracheal tube (ETT) or "
                        "tracheostomy, or verbal response is explicitly not assessed / "
                        "untestable (e.g., 'intubated', 'not assessed', 'untestable', "
                        "'1T', 'V1T', 'NT'), set status='absent' with value=null "
                        "(or status='not_mentioned' with value=null) — do NOT set '1'."
                    ),
                    enum_values=("1", "2", "3", "4", "5"),
                    allow_not_mentioned=True,
                    default_value=None,
                    strict_abstain_if_missing=False,
                ),
                FieldPolicy(
                    name="motor_response",
                    field_kind="clinical_criterion",
                    value_type="enum",
                    description=(
                        "Best motor response: '1' (none), '2' (extension), "
                        "'3' (abnormal flexion), '4' (withdrawal), '5' (localizes pain), "
                        "'6' (obeys commands)."
                    ),
                    enum_values=("1", "2", "3", "4", "5", "6"),
                    allow_not_mentioned=True,
                    default_value=None,
                    strict_abstain_if_missing=False,
                ),
            ),
        ),
        handler=_run_gcs,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="centor_mcisaac",
            medcalc_id=20,
            display_name="Centor Score (Modified / McIsaac) for Strep Pharyngitis",
            category="score",
            adult_validated=False,
            age_group_default="all_ages",
            decision_thresholds=(
                DecisionThreshold(2.0, "ge", label="rapid_strep_testing"),
                DecisionThreshold(4.0, "ge", label="high_probability_gas"),
            ),
            fields=(
                make_num("temperature", "temperature", "degC", "Body temperature (°C or °F)."),
                make_num("age", "age", "years", "Patient age in years."),
                make_crit(
                    "absence_of_cough",
                    "Absence of cough (True if patient has no cough).",
                    require_explicit_negation_for_absent=False,
                ),
                make_crit(
                    "tender_anterior_cervical_adenopathy",
                    "Swollen, tender anterior cervical lymph nodes.",
                ),
                make_crit(
                    "tonsillar_swelling_or_exudate",
                    "Tonsillar swelling or exudates.",
                ),
            ),
        ),
        handler=_run_centor_mcisaac,
    ),
)
