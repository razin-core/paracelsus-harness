"""Hepatology & GI clinical calculators (MELD-Na 2016)."""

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
    make_judg_enum,
    make_num,
    make_sex,
    opt_bool,
    req_float,
    req_sex,
    req_str,
    require_finite,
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


def meld_3_0(
    *,
    sex: SexLiteral,
    bilirubin_mgdl: float,
    sodium_meq: float,
    inr: float,
    creatinine_mgdl: float,
    albumin_gdl: float,
    dialysis_twice_past_week: bool = False,
    cvvhd_24h_past_week: bool = False,
) -> int:
    """Compute MELD 3.0 score (Kim et al., Gastroenterology 2021; OPTN), int in [6, 40]."""
    if sex not in ("Male", "Female"):
        raise ValueError(f"Invalid sex for MELD 3.0: {sex!r}")
    bili = max(1.0, require_finite(bilirubin_mgdl, "bilirubin_mgdl"))
    na = min(137.0, max(125.0, require_finite(sodium_meq, "sodium_meq")))
    inr_c = max(1.0, require_finite(inr, "inr"))
    cr_raw = require_finite(creatinine_mgdl, "creatinine_mgdl")
    if dialysis_twice_past_week or cvvhd_24h_past_week:
        cr = 3.0
    else:
        cr = min(3.0, max(1.0, cr_raw))
    alb = min(3.5, max(1.5, require_finite(albumin_gdl, "albumin_gdl")))
    female = 1.0 if sex == "Female" else 0.0

    raw = (
        1.33 * female
        + 4.56 * math.log(bili)
        + 0.82 * (137.0 - na)
        - 0.24 * (137.0 - na) * math.log(bili)
        + 9.09 * math.log(inr_c)
        + 11.14 * math.log(cr)
        + 1.85 * (3.5 - alb)
        - 1.83 * (3.5 - alb) * math.log(cr)
        + 6.0
    )
    return int(min(40, max(6, round(raw))))


def fib_4(
    *,
    age_years: float,
    ast_ul: float,
    alt_ul: float,
    platelets_10e9_l: float,
) -> float:
    """Compute Fibrosis-4 (FIB-4) Index: (Age * AST) / (Platelets[10^9/L] * sqrt(ALT))."""
    age_years = require_finite(age_years, "age_years")
    ast_ul = require_finite(ast_ul, "ast_ul")
    alt_ul = require_finite(alt_ul, "alt_ul")
    platelets_10e9_l = require_finite(platelets_10e9_l, "platelets_10e9_l")
    if platelets_10e9_l <= 0.0:
        raise ValueError(f"platelets_10e9_l must be positive, got {platelets_10e9_l}")
    if alt_ul <= 0.0:
        raise ValueError(f"alt_ul must be positive, got {alt_ul}")
    return (age_years * ast_ul) / (platelets_10e9_l * math.sqrt(alt_ul))


def apri(
    *,
    ast_ul: float,
    platelets_10e9_l: float,
    ast_uln_ul: float = 40.0,
) -> float:
    """Compute AST-to-Platelet Ratio Index (APRI): ((AST / AST_ULN) / Platelets[10^9/L]) * 100."""
    ast_ul = require_finite(ast_ul, "ast_ul")
    platelets_10e9_l = require_finite(platelets_10e9_l, "platelets_10e9_l")
    ast_uln_ul = require_finite(ast_uln_ul, "ast_uln_ul")
    if platelets_10e9_l <= 0.0:
        raise ValueError(f"platelets_10e9_l must be positive, got {platelets_10e9_l}")
    if ast_uln_ul <= 0.0:
        raise ValueError(f"ast_uln_ul must be positive, got {ast_uln_ul}")
    return ((ast_ul / ast_uln_ul) / platelets_10e9_l) * 100.0


def _run_apri(params: Mapping[str, ParamValue]) -> CalculationResult:
    uln = req_float(params, "ast_uln") if "ast_uln" in params else 40.0
    return (
        apri(
            ast_ul=req_float(params, "ast"),
            platelets_10e9_l=req_float(params, "platelets"),
            ast_uln_ul=uln,
        ),
        [],
    )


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


def bisap(
    *,
    bun_mgdl: float,
    age_years: float,
    impaired_mental_status: bool = False,
    sirs_criteria_met: bool = False,
    pleural_effusion: bool = False,
) -> int:
    """Compute BISAP Score (0..5) for acute pancreatitis mortality."""
    bun_mgdl = require_finite(bun_mgdl, "bun_mgdl")
    age_years = require_finite(age_years, "age_years")
    score = 0
    if bun_mgdl > 25.0:
        score += 1
    if impaired_mental_status:
        score += 1
    if sirs_criteria_met:
        score += 1
    if age_years > 60.0:
        score += 1
    if pleural_effusion:
        score += 1
    return score


_CHILD_PUGH_ASCITES: dict[str, int] = {"none": 1, "mild_moderate": 2, "severe": 3}
_CHILD_PUGH_ENCEPH: dict[str, int] = {"none": 1, "grade_1_2": 2, "grade_3_4": 3}


def child_pugh(
    *,
    bilirubin_mgdl: float,
    albumin_gdl: float,
    inr: float,
    ascites: str,
    encephalopathy: str,
) -> int:
    """Compute Child-Pugh Score (5..15) for cirrhosis mortality."""
    bilirubin_mgdl = require_finite(bilirubin_mgdl, "bilirubin_mgdl")
    albumin_gdl = require_finite(albumin_gdl, "albumin_gdl")
    inr = require_finite(inr, "inr")
    if ascites not in _CHILD_PUGH_ASCITES:
        raise ValueError(f"Invalid ascites value for Child-Pugh: {ascites!r}")
    if encephalopathy not in _CHILD_PUGH_ENCEPH:
        raise ValueError(f"Invalid encephalopathy value for Child-Pugh: {encephalopathy!r}")

    score = 0
    if bilirubin_mgdl < 2.0:
        score += 1
    elif bilirubin_mgdl <= 3.0:
        score += 2
    else:
        score += 3

    if albumin_gdl > 3.5:
        score += 1
    elif albumin_gdl >= 2.8:
        score += 2
    else:
        score += 3

    if inr < 1.7:
        score += 1
    elif inr <= 2.3:
        score += 2
    else:
        score += 3

    score += _CHILD_PUGH_ASCITES[ascites]
    score += _CHILD_PUGH_ENCEPH[encephalopathy]
    return score


def glasgow_blatchford(
    *,
    bun_mgdl: float,
    hemoglobin_gdl: float,
    sex: SexLiteral,
    sbp_mmhg: float,
    heart_rate_bpm: float,
    melena: bool = False,
    syncope: bool = False,
    hepatic_disease: bool = False,
    cardiac_failure: bool = False,
) -> int:
    """Compute Glasgow-Blatchford Bleeding Score (GBS, 0..23) for upper GI bleeding."""
    bun_mgdl = require_finite(bun_mgdl, "bun_mgdl")
    hemoglobin_gdl = require_finite(hemoglobin_gdl, "hemoglobin_gdl")
    sbp_mmhg = require_finite(sbp_mmhg, "sbp_mmhg")
    heart_rate_bpm = require_finite(heart_rate_bpm, "heart_rate_bpm")
    if sex not in ("Male", "Female"):
        raise ValueError(f"Invalid sex for Glasgow-Blatchford: {sex!r}")

    score = 0
    if bun_mgdl >= 70.0:
        score += 6
    elif bun_mgdl >= 28.0:
        score += 4
    elif bun_mgdl >= 22.4:
        score += 3
    elif bun_mgdl >= 18.2:
        score += 2

    if sex == "Male":
        if hemoglobin_gdl < 10.0:
            score += 6
        elif hemoglobin_gdl < 12.0:
            score += 3
        elif hemoglobin_gdl < 13.0:
            score += 1
    else:
        if hemoglobin_gdl < 10.0:
            score += 6
        elif hemoglobin_gdl < 12.0:
            score += 1

    if sbp_mmhg < 90.0:
        score += 3
    elif sbp_mmhg < 100.0:
        score += 2
    elif sbp_mmhg < 110.0:
        score += 1

    if heart_rate_bpm >= 100.0:
        score += 1
    if melena:
        score += 1
    if syncope:
        score += 2
    if hepatic_disease:
        score += 2
    if cardiac_failure:
        score += 2
    return score


def _run_bisap(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        bisap(
            bun_mgdl=req_float(params, "bun"),
            age_years=req_float(params, "age"),
            impaired_mental_status=opt_bool(params, "impaired_mental_status"),
            sirs_criteria_met=opt_bool(params, "sirs_criteria_met"),
            pleural_effusion=opt_bool(params, "pleural_effusion"),
        ),
        [],
    )


def _run_child_pugh(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        child_pugh(
            bilirubin_mgdl=req_float(params, "bilirubin"),
            albumin_gdl=req_float(params, "albumin"),
            inr=req_float(params, "inr"),
            ascites=req_str(params, "ascites"),
            encephalopathy=req_str(params, "encephalopathy"),
        ),
        [],
    )


def _run_glasgow_blatchford(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        glasgow_blatchford(
            bun_mgdl=req_float(params, "bun"),
            hemoglobin_gdl=req_float(params, "hemoglobin"),
            sex=req_sex(params, "sex"),
            sbp_mmhg=req_float(params, "sbp"),
            heart_rate_bpm=req_float(params, "heart_rate"),
            melena=opt_bool(params, "melena"),
            syncope=opt_bool(params, "syncope"),
            hepatic_disease=opt_bool(params, "hepatic_disease"),
            cardiac_failure=opt_bool(params, "cardiac_failure"),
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


def _run_meld_3_0(params: Mapping[str, ParamValue]) -> CalculationResult:
    return (
        meld_3_0(
            sex=req_sex(params, "sex"),
            bilirubin_mgdl=req_float(params, "bilirubin"),
            sodium_meq=req_float(params, "sodium"),
            inr=req_float(params, "inr"),
            creatinine_mgdl=req_float(params, "creatinine"),
            albumin_gdl=req_float(params, "albumin"),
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
    "hemoglobin": (
        re.compile(r"\bhemoglobin\b"),
        re.compile(r"\bhaemoglobin\b"),
        re.compile(r"\bhgb\b"),
        re.compile(r"\bhb\b(?=\s*(?:[:=\d/(-]|$))"),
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
            slug="meld_3_0",
            medcalc_id=0,
            display_name="MELD 3.0 (OPTN 2023)",
            category="formula",
            adult_validated=False,
            age_group_default="all_ages",
            fields=(
                make_sex(),
                make_num("bilirubin", "bilirubin", "mg/dL", "Total serum bilirubin."),
                make_num("sodium", "sodium", "mEq/L", "Serum sodium."),
                make_num("inr", "inr", "dimensionless", "International Normalized Ratio (INR)."),
                make_num("creatinine", "creatinine", "mg/dL", "Serum creatinine."),
                make_num("albumin", "albumin", "g/dL", "Serum albumin."),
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
        handler=_run_meld_3_0,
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
    DomainCalculator(
        spec=CalculatorSpec(
            slug="bisap",
            medcalc_id=0,
            display_name="BISAP Score for Pancreatitis Mortality",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(3.0, "ge", label="high_mortality_risk"),
            ),
            fields=(
                make_num("bun", "bun", "mg/dL", "Blood Urea Nitrogen (BUN)."),
                make_crit(
                    "impaired_mental_status",
                    "Impaired mental status (disorientation, lethargy, somnolence, coma, GCS <15).",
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
                    ),
                ),
                make_crit(
                    "sirs_criteria_met",
                    "SIRS criteria met (>=2 of 4 SIRS criteria).",
                ),
                make_num("age", "age", "years", "Patient age in years."),
                make_crit(
                    "pleural_effusion",
                    "Pleural effusion present on imaging.",
                    normal_antonym_patterns=("clear lungs", "no effusion"),
                ),
            ),
        ),
        handler=_run_bisap,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="child_pugh",
            medcalc_id=15,
            display_name="Child-Pugh Score for Cirrhosis Mortality",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(7.0, "ge", label="class_b"),
                DecisionThreshold(10.0, "ge", label="class_c"),
            ),
            fields=(
                make_num("bilirubin", "bilirubin", "mg/dL", "Total serum bilirubin."),
                make_num("albumin", "albumin", "g/dL", "Serum albumin."),
                make_num("inr", "inr", "dimensionless", "International Normalized Ratio (INR)."),
                make_judg_enum(
                    "ascites",
                    "Ascites severity: 'none', 'mild_moderate', or 'severe'.",
                    ("none", "mild_moderate", "severe"),
                    "none",
                    strict_abstain_if_missing=False,
                ),
                make_judg_enum(
                    "encephalopathy",
                    "Hepatic encephalopathy grade: 'none', 'grade_1_2', or 'grade_3_4'.",
                    ("none", "grade_1_2", "grade_3_4"),
                    "none",
                    strict_abstain_if_missing=False,
                ),
            ),
        ),
        handler=_run_child_pugh,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="glasgow_blatchford",
            medcalc_id=27,
            display_name="Glasgow-Blatchford Bleeding Score (GBS)",
            category="score",
            adult_validated=True,
            age_group_default="adult",
            decision_thresholds=(
                DecisionThreshold(1.0, "ge", label="non_very_low_risk"),
                DecisionThreshold(6.0, "ge", label="high_risk_intervention"),
            ),
            fields=(
                make_num("bun", "bun", "mg/dL", "Blood Urea Nitrogen (BUN)."),
                make_num("hemoglobin", "hemoglobin", "g/dL", "Serum hemoglobin (g/dL or g/L)."),
                make_sex(),
                make_num("sbp", "sbp", "mmHg", "Systolic blood pressure."),
                make_num("heart_rate", "heart_rate", "bpm", "Heart rate or pulse."),
                make_crit("melena", "Presentation with melena."),
                make_crit("syncope", "Presentation with syncope."),
                make_crit("hepatic_disease", "History or clinical evidence of hepatic disease."),
                make_crit("cardiac_failure", "History or clinical evidence of cardiac failure."),
            ),
        ),
        handler=_run_glasgow_blatchford,
    ),
    DomainCalculator(
        spec=CalculatorSpec(
            slug="apri",
            medcalc_id=0,
            display_name="APRI (AST-to-Platelet Ratio Index)",
            category="formula",
            adult_validated=True,
            age_group_default="adult",
            fields=(
                make_num("ast", "ast", "U/L", "Aspartate aminotransferase (AST)."),
                make_num("platelets", "platelets", "10^9/L", "Platelet count."),
                FieldPolicy(
                    name="ast_uln",
                    field_kind="numeric_measurement",
                    value_type="float",
                    description="Optional AST upper limit of normal (U/L, defaults to 40 U/L).",
                    analyte_id="ast",
                    canonical_unit="U/L",
                    allow_not_mentioned=True,
                    anchor_terms=(
                        "uln",
                        "upper limit",
                        "normal limit",
                        "reference",
                        "норма",
                        "норми",
                        "нормы",
                        "вмн",
                    ),
                ),
            ),
        ),
        handler=_run_apri,
    ),
)
