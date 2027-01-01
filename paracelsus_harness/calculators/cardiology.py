"""Cardiology & anthropometry clinical calculators (CHA2DS2-VASc, HEART, BMI, BSA)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

from paracelsus_harness.calculators.base import (
    CalculationResult,
    CalculatorSpec,
    DecisionThreshold,
    DomainCalculator,
    FieldPolicy,
    ParamValue,
    SexLiteral,
    make_crit,
    make_judg_bool,
    make_judg_enum,
    make_num,
    make_sex,
    opt_bool,
    req_float,
    req_sex,
    req_str,
)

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


def bmi(*, weight_kg: float, height_cm: float) -> float:
    """Compute Body Mass Index (kg/m^2)."""
    if height_cm <= 0.0:
        raise ValueError(f"height_cm must be positive, got {height_cm}")
    height_m = height_cm / 100.0
    return weight_kg / (height_m**2)


def bsa_mosteller(*, weight_kg: float, height_cm: float) -> float:
    """Compute Body Surface Area (m^2) using the Mosteller formula."""
    if weight_kg < 0.0 or height_cm < 0.0:
        raise ValueError(
            f"weight_kg and height_cm must be non-negative, got {weight_kg}, {height_cm}"
        )
    return math.sqrt((height_cm * weight_kg) / 3600.0)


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


def _resolve_rr_seconds(
    *,
    heart_rate_bpm: float | None = None,
    rr_interval_sec: float | None = None,
) -> float:
    if rr_interval_sec is not None:
        if rr_interval_sec <= 0.0:
            raise ValueError(f"rr_interval_sec must be positive, got {rr_interval_sec}")
        return rr_interval_sec
    if heart_rate_bpm is not None:
        if heart_rate_bpm <= 0.0:
            raise ValueError(f"heart_rate_bpm must be positive, got {heart_rate_bpm}")
        return 60.0 / heart_rate_bpm
    raise ValueError("Either heart_rate_bpm or rr_interval_sec must be provided.")


def qtc_bazett(
    *,
    qt_interval_ms: float,
    heart_rate_bpm: float | None = None,
    rr_interval_sec: float | None = None,
) -> float:
    """Compute Bazett-corrected QT interval (ms): QT / sqrt(RR_sec)."""
    if qt_interval_ms <= 0.0:
        raise ValueError(f"qt_interval_ms must be positive, got {qt_interval_ms}")
    rr_sec = _resolve_rr_seconds(heart_rate_bpm=heart_rate_bpm, rr_interval_sec=rr_interval_sec)
    return qt_interval_ms / math.sqrt(rr_sec)


def qtc_fridericia(
    *,
    qt_interval_ms: float,
    heart_rate_bpm: float | None = None,
    rr_interval_sec: float | None = None,
) -> float:
    """Compute Fridericia-corrected QT interval (ms): QT / (RR_sec ** (1/3))."""
    if qt_interval_ms <= 0.0:
        raise ValueError(f"qt_interval_ms must be positive, got {qt_interval_ms}")
    rr_sec = _resolve_rr_seconds(heart_rate_bpm=heart_rate_bpm, rr_interval_sec=rr_interval_sec)
    return float(qt_interval_ms / (rr_sec ** (1.0 / 3.0)))


def mean_arterial_pressure(*, sbp_mmhg: float, dbp_mmhg: float) -> float:
    """Compute Mean Arterial Pressure (mmHg): (SBP + 2 * DBP) / 3."""
    if sbp_mmhg <= dbp_mmhg:
        raise ValueError(f"sbp_mmhg ({sbp_mmhg}) must be greater than dbp_mmhg ({dbp_mmhg})")
    return (sbp_mmhg + 2.0 * dbp_mmhg) / 3.0


def has_bled(
    *,
    age_years: float,
    hypertension: bool = False,
    renal_disease: bool = False,
    liver_disease: bool = False,
    stroke_history: bool = False,
    prior_bleeding: bool = False,
    labile_inr: bool = False,
    medication_usage_bleeding: bool = False,
    alcohol_use: bool = False,
) -> int:
    """Compute HAS-BLED score (0..9) for major bleeding risk on anticoagulation."""
    score = 1 if age_years > 65.0 else 0
    for flag in (
        hypertension,
        renal_disease,
        liver_disease,
        stroke_history,
        prior_bleeding,
        labile_inr,
        medication_usage_bleeding,
        alcohol_use,
    ):
        if flag:
            score += 1
    return score


def ldl_friedewald(
    *,
    total_cholesterol_mgdl: float,
    hdl_cholesterol_mgdl: float,
    triglycerides_mgdl: float,
) -> float:
    """Compute Friedewald LDL cholesterol (mg/dL): TC - HDL - TG / 5 (invalid if TG >= 400)."""
    if triglycerides_mgdl >= 400.0:
        raise ValueError(
            f"Friedewald LDL formula is invalid for triglycerides >= 400 mg/dL "
            f"(got {triglycerides_mgdl})."
        )
    return total_cholesterol_mgdl - hdl_cholesterol_mgdl - (triglycerides_mgdl / 5.0)


def _run_bmi(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        bmi(weight_kg=req_float(params, "weight"), height_cm=req_float(params, "height")),
        [],
    )


def _run_bsa_mosteller(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        bsa_mosteller(
            weight_kg=req_float(params, "weight"),
            height_cm=req_float(params, "height"),
        ),
        [],
    )


def _run_cha2ds2_vasc(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        cha2ds2_vasc(
            age_years=req_float(params, "age"),
            sex=req_sex(params),
            chf=opt_bool(params, "chf"),
            hypertension=opt_bool(params, "hypertension"),
            stroke_tia_te=opt_bool(params, "stroke_tia_te"),
            vascular_disease=opt_bool(params, "vascular_disease"),
            diabetes=opt_bool(params, "diabetes"),
        ),
        [],
    )


def _run_heart_score(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        heart_score(
            suspicion_history=req_str(params, "suspicion_history"),
            ecg=req_str(params, "ecg"),
            age_years=req_float(params, "age"),
            initial_troponin=req_str(params, "initial_troponin"),
            atherosclerotic_disease=opt_bool(params, "atherosclerotic_disease"),
            hypertension=opt_bool(params, "hypertension"),
            hypercholesterolemia=opt_bool(params, "hypercholesterolemia"),
            diabetes=opt_bool(params, "diabetes"),
            obesity=opt_bool(params, "obesity"),
            smoking=opt_bool(params, "smoking"),
            family_history_premature_cvd=opt_bool(params, "family_history_premature_cvd"),
        ),
        [],
    )


def _run_qtc_bazett(params: Mapping[str, ParamValue]) -> CalculationResult:
    rr = req_float(params, "rr_interval") if "rr_interval" in params else None
    hr = req_float(params, "heart_rate") if rr is None else None
    return (
        qtc_bazett(
            qt_interval_ms=req_float(params, "qt_interval"),
            heart_rate_bpm=hr,
            rr_interval_sec=rr,
        ),
        [],
    )


def _run_qtc_fridericia(params: Mapping[str, ParamValue]) -> CalculationResult:
    rr = req_float(params, "rr_interval") if "rr_interval" in params else None
    hr = req_float(params, "heart_rate") if rr is None else None
    return (
        qtc_fridericia(
            qt_interval_ms=req_float(params, "qt_interval"),
            heart_rate_bpm=hr,
            rr_interval_sec=rr,
        ),
        [],
    )


def _run_map(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        mean_arterial_pressure(
            sbp_mmhg=req_float(params, "sbp"),
            dbp_mmhg=req_float(params, "dbp"),
        ),
        [],
    )


def _run_has_bled(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        has_bled(
            age_years=req_float(params, "age"),
            hypertension=opt_bool(params, "hypertension"),
            renal_disease=opt_bool(params, "renal_disease"),
            liver_disease=opt_bool(params, "liver_disease"),
            stroke_history=opt_bool(params, "stroke_history"),
            prior_bleeding=opt_bool(params, "prior_bleeding"),
            labile_inr=opt_bool(params, "labile_inr"),
            medication_usage_bleeding=opt_bool(params, "medication_usage_bleeding"),
            alcohol_use=opt_bool(params, "alcohol_use"),
        ),
        [],
    )


def _run_ldl_friedewald(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        ldl_friedewald(
            total_cholesterol_mgdl=req_float(params, "total_cholesterol"),
            hdl_cholesterol_mgdl=req_float(params, "hdl_cholesterol"),
            triglycerides_mgdl=req_float(params, "triglycerides"),
        ),
        [],
    )


DOMAIN_ANALYTE_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "height": (
        re.compile(r"\bheight\b"),
        re.compile(r"\bht\b(?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\blength\b"),
        re.compile(r"\btall\b"),
        re.compile(r"\bstature\b"),
    ),
    "weight": (
        re.compile(r"\bweight\b"),
        re.compile(r"\bweighs?\b"),
        re.compile(r"\bweighed\b"),
        re.compile(r"\bwt\b(?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\bmass\b"),
    ),
    "age": (
        re.compile(r"\bage\b"),
        re.compile(r"\baged\b"),
        re.compile(r"(?:\b|\d)year-?old\b"),
        re.compile(r"(?:\b|\d)years?\s+old\b"),
        re.compile(r"(?:\b|\d)yo\b"),
        re.compile(r"(?:\b|\d)y/o\b"),
        re.compile(r"(?:\b|\d)y\.o\."),
    ),
    "heart_rate": (
        re.compile(r"\bheart\s+rate\b"),
        re.compile(r"\bpulse\b"),
        re.compile(r"\bhr\b(?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\bbpm\b"),
        re.compile(r"\bbeats\s*(?:/|per)\s*min(?:ute)?\b"),
    ),
    "sbp": (
        re.compile(r"\bblood\s+pressure\b"),
        re.compile(r"\bsystolic\b"),
        re.compile(r"\bsbp\b"),
        re.compile(r"\bbp\b(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "dbp": (
        re.compile(r"\bblood\s+pressure\b"),
        re.compile(r"\bdiastolic\b"),
        re.compile(r"\bdbp\b"),
        re.compile(r"\bbp\b(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "qt_interval": (
        re.compile(r"\bqt\s+interval\b"),
        re.compile(r"\bqt\b(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "rr_interval": (
        re.compile(r"\brr\s+interval\b"),
        re.compile(r"\br-?r\b(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "total_cholesterol": (
        re.compile(r"\btotal\s+cholesterol\b"),
        re.compile(r"\bcholesterol\b"),
        re.compile(r"\btc\b(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "hdl_cholesterol": (
        re.compile(r"\bhigh-?density\s+lipoprotein(?:\s+cholesterol)?\b"),
        re.compile(r"\bhdl(?:-c)?(?:\s+cholesterol)?\b"),
    ),
    "triglycerides": (
        re.compile(r"\btriglycerides?\b"),
        re.compile(r"\btg\b(?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\btrigs?\b"),
    ),
}

DOMAIN_CALCULATORS: tuple[DomainCalculator, ...] = (
    DomainCalculator(
        spec=CalculatorSpec(
            slug="cha2ds2_vasc",
            medcalc_id=4,
            display_name="CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(1.0, "ge", sex="male", label="consider_anticoag_male"),
                DecisionThreshold(2.0, "ge", sex="male", label="recommend_anticoag_male"),
                DecisionThreshold(2.0, "ge", sex="female", label="consider_anticoag_female"),
                DecisionThreshold(3.0, "ge", sex="female", label="recommend_anticoag_female"),
            ),
            fields=(
                make_num("age", "age", "years", "Patient age in years."),
                make_sex(),
                make_crit("chf", "Congestive Heart Failure history or current signs/symptoms."),
                make_crit(
                    "hypertension",
                    "Hypertension history.",
                    normal_antonym_patterns=("normotensive",),
                ),
                make_crit("stroke_tia_te", "History of stroke, TIA, or thromboembolism."),
                make_crit(
                    "vascular_disease",
                    "Vascular disease history (prior MI, PAD, or aortic plaque).",
                ),
                make_crit(
                    "diabetes",
                    "Diabetes mellitus history.",
                    normal_antonym_patterns=("euglycemic", "normoglycemic"),
                ),
            ),
        ),
        handler=_run_cha2ds2_vasc,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="bmi",
            medcalc_id=6,
            display_name="Body Mass Index (BMI)",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("weight", "weight", "kg", "Patient body weight."),
                make_num("height", "height", "cm", "Patient height."),
            ),
        ),
        handler=_run_bmi,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="heart_score",
            medcalc_id=18,
            display_name="HEART Score for Major Cardiac Events",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(4.0, "ge", label="moderate_risk"),
                DecisionThreshold(7.0, "ge", label="high_risk"),
            ),
            fields=(
                make_judg_enum(
                    "suspicion_history",
                    "Clinical suspicion based on history.",
                    ("Slightly suspicious", "Moderately suspicious", "Highly suspicious"),
                    "Slightly suspicious",
                    strict_abstain_if_missing=True,
                ),
                make_judg_enum(
                    "ecg",
                    "Electrocardiogram findings.",
                    (
                        "Normal",
                        "Non-specific repolarization disturbance",
                        "Significant ST deviation",
                    ),
                    "Normal",
                    strict_abstain_if_missing=True,
                ),
                make_num("age", "age", "years", "Patient age in years."),
                make_judg_enum(
                    "initial_troponin",
                    "Initial troponin relative to normal limit.",
                    (
                        "less than or equal to normal limit",
                        "between the normal limit or up to three times the normal limit",
                        "greater than three times normal limit",
                    ),
                    "less than or equal to normal limit",
                    strict_abstain_if_missing=True,
                ),
                make_crit(
                    "atherosclerotic_disease",
                    "History of atherosclerotic disease (MI/PCI/CABG/CVA/PAD).",
                ),
                make_crit(
                    "hypertension",
                    "Hypertension history.",
                    normal_antonym_patterns=("normotensive",),
                ),
                make_crit("hypercholesterolemia", "Hypercholesterolemia / hyperlipidemia."),
                make_crit(
                    "diabetes",
                    "Diabetes mellitus.",
                    normal_antonym_patterns=("euglycemic", "normoglycemic"),
                ),
                make_crit(
                    "obesity",
                    "Obesity (BMI >= 30).",
                    require_explicit_negation_for_absent=False,
                ),
                make_crit(
                    "smoking",
                    "Current or recent smoking history.",
                    normal_antonym_patterns=(
                        "never smoker",
                        "nonsmoker",
                        "non-smoker",
                        "некурящий",
                        "некурящая",
                        "некурячий",
                        "некуряча",
                        "не палить",
                    ),
                ),
                make_crit(
                    "family_history_premature_cvd",
                    "Parent or sibling with cardiovascular disease before age 65.",
                    allow_family_history=True,
                ),
            ),
        ),
        handler=_run_heart_score,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="bsa_mosteller",
            medcalc_id=60,
            display_name="Body Surface Area Calculator",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("weight", "weight", "kg", "Patient body weight."),
                make_num("height", "height", "cm", "Patient height."),
            ),
        ),
        handler=_run_bsa_mosteller,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="map",
            medcalc_id=5,
            display_name="Mean Arterial Pressure (MAP)",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("sbp", "sbp", "mmHg", "Systolic blood pressure."),
                make_num("dbp", "dbp", "mmHg", "Diastolic blood pressure."),
            ),
        ),
        handler=_run_map,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="qtc_bazett",
            medcalc_id=11,
            display_name="QTc Bazett Calculator",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("qt_interval", "qt_interval", "ms", "Measured QT interval (ms or s)."),
                FieldPolicy(
                    name="heart_rate",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description="Heart rate or pulse (bpm); optional if rr_interval is provided.",
                    analyte_id="heart_rate",
                    canonical_unit="bpm",
                    allow_not_mentioned=True,
                ),
                FieldPolicy(
                    name="rr_interval",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description="Optional RR interval (s or ms) if explicitly reported.",
                    analyte_id="rr_interval",
                    canonical_unit="s",
                    allow_not_mentioned=True,
                ),
            ),
        ),
        handler=_run_qtc_bazett,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="qtc_fridericia",
            medcalc_id=56,
            display_name="QTc Fridericia Calculator",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("qt_interval", "qt_interval", "ms", "Measured QT interval (ms or s)."),
                FieldPolicy(
                    name="heart_rate",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description="Heart rate or pulse (bpm); optional if rr_interval is provided.",
                    analyte_id="heart_rate",
                    canonical_unit="bpm",
                    allow_not_mentioned=True,
                ),
                FieldPolicy(
                    name="rr_interval",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description="Optional RR interval (s or ms) if explicitly reported.",
                    analyte_id="rr_interval",
                    canonical_unit="s",
                    allow_not_mentioned=True,
                ),
            ),
        ),
        handler=_run_qtc_fridericia,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="has_bled",
            medcalc_id=25,
            display_name="HAS-BLED Score for Major Bleeding Risk",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(3.0, "ge", label="high_bleeding_risk"),
            ),
            fields=(
                make_num("age", "age", "years", "Patient age in years (>65 scores 1)."),
                make_crit(
                    "hypertension",
                    "Uncontrolled hypertension (SBP > 160 mmHg) or HTN history.",
                    normal_antonym_patterns=("normotensive",),
                ),
                make_crit(
                    "renal_disease",
                    "Abnormal renal function (dialysis, transplant, or Cr > 2.26 mg/dL).",
                ),
                make_crit(
                    "liver_disease",
                    "Abnormal liver function (cirrhosis or bilirubin >2x / AST/ALT >3x ULN).",
                ),
                make_crit("stroke_history", "History of stroke."),
                make_crit(
                    "prior_bleeding",
                    "Prior major bleeding or predisposition to bleeding.",
                ),
                make_judg_bool(
                    "labile_inr",
                    "Labile INR (unstable/high INRs, time in therapeutic range < 60%).",
                    strict_abstain_if_missing=True,
                ),
                make_crit(
                    "medication_usage_bleeding",
                    "Medication usage predisposing to bleeding (antiplatelets, NSAIDs).",
                ),
                make_crit(
                    "alcohol_use",
                    "Alcohol usage (>= 8 drinks/week).",
                    require_explicit_negation_for_absent=False,
                ),
            ),
        ),
        handler=_run_has_bled,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="ldl_friedewald",
            medcalc_id=44,
            display_name="LDL Calculated",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_num("total_cholesterol", "total_cholesterol", "mg/dL", "Total cholesterol."),
                make_num("hdl_cholesterol", "hdl_cholesterol", "mg/dL", "HDL cholesterol."),
                make_num("triglycerides", "triglycerides", "mg/dL", "Serum triglycerides."),
            ),
        ),
        handler=_run_ldl_friedewald,
    ),
)
