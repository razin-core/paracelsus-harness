"""Registry of all 12 Tier-1 clinical calculators and per-field policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from paracelsus_harness import CALCULATOR_VERSION
from paracelsus_harness.models import AgeGroup, FieldKind

ValueType = Literal["float", "bool", "enum"]


@dataclass(frozen=True, slots=True)
class FieldPolicy:
    """Python-side metadata for a single calculator input field (never emitted in LLM JSON)."""

    name: str
    field_kind: FieldKind
    value_type: ValueType
    description: str
    analyte_id: str | None = None
    canonical_unit: str | None = None
    enum_values: tuple[str, ...] | None = None
    allow_not_mentioned: bool = False
    default_value: float | bool | str | None = None
    allow_family_history: bool = False
    strict_abstain_if_missing: bool = False
    anchor_terms: tuple[str, ...] = ()
    normal_antonym_patterns: tuple[str, ...] = ()
    require_explicit_negation_for_absent: bool = True


@dataclass(frozen=True, slots=True)
class CalculatorSpec:
    """Metadata and ordered field policies for a versioned Tier-1 calculator."""

    slug: str
    medcalc_id: int
    display_name: str
    category: Literal["formula", "score"]
    adult_validated: bool
    age_group_default: AgeGroup
    fields: tuple[FieldPolicy, ...]
    version: str = CALCULATOR_VERSION

    @property
    def field_map(self) -> dict[str, FieldPolicy]:
        return {f.name: f for f in self.fields}


def _num(name: str, analyte_id: str, canonical_unit: str, desc: str) -> FieldPolicy:
    return FieldPolicy(
        name=name,
        field_kind="numeric_measurement",
        value_type="float",
        description=desc,
        analyte_id=analyte_id,
        canonical_unit=canonical_unit,
        allow_not_mentioned=False,
    )


def _sex() -> FieldPolicy:
    return FieldPolicy(
        name="sex",
        field_kind="clinical_criterion",
        value_type="enum",
        description="Patient biological sex ('Male' or 'Female').",
        enum_values=("Male", "Female"),
        allow_not_mentioned=False,
    )


def _crit(
    name: str,
    desc: str,
    *,
    allow_family_history: bool = False,
    normal_antonym_patterns: tuple[str, ...] = (),
    require_explicit_negation_for_absent: bool = True,
) -> FieldPolicy:
    return FieldPolicy(
        name=name,
        field_kind="clinical_criterion",
        value_type="bool",
        description=desc,
        allow_not_mentioned=True,
        default_value=False,
        allow_family_history=allow_family_history,
        normal_antonym_patterns=normal_antonym_patterns,
        require_explicit_negation_for_absent=require_explicit_negation_for_absent,
    )


def _judg_bool(name: str, desc: str, *, strict_abstain_if_missing: bool = False) -> FieldPolicy:
    return FieldPolicy(
        name=name,
        field_kind="clinical_judgment",
        value_type="bool",
        description=desc,
        allow_not_mentioned=True,
        default_value=False,
        strict_abstain_if_missing=strict_abstain_if_missing,
    )


def _judg_enum(
    name: str,
    desc: str,
    enum_values: tuple[str, ...],
    default_value: str,
    *,
    strict_abstain_if_missing: bool = True,
) -> FieldPolicy:
    return FieldPolicy(
        name=name,
        field_kind="clinical_judgment",
        value_type="enum",
        description=desc,
        enum_values=enum_values,
        allow_not_mentioned=True,
        default_value=default_value,
        strict_abstain_if_missing=strict_abstain_if_missing,
    )


CALCULATOR_SPECS: tuple[CalculatorSpec, ...] = (
    CalculatorSpec(
        slug="cockcroft_gault_crcl",
        medcalc_id=2,
        display_name="Creatinine Clearance (Cockcroft-Gault Equation)",
        category="formula",
        adult_validated=True,
        age_group_default="adult",
        fields=(
            _sex(),
            _num("age", "age", "years", "Patient age in years."),
            _num("weight", "weight", "kg", "Patient body weight."),
            _num("height", "height", "cm", "Patient height."),
            _num("creatinine", "creatinine", "mg/dL", "Serum creatinine."),
        ),
    ),
    CalculatorSpec(
        slug="ckd_epi_2021_cr",
        medcalc_id=3,
        display_name="CKD-EPI Equations for Glomerular Filtration Rate",
        category="formula",
        adult_validated=True,
        age_group_default="adult",
        fields=(
            _sex(),
            _num("age", "age", "years", "Patient age in years."),
            _num("creatinine", "creatinine", "mg/dL", "Serum creatinine."),
        ),
    ),
    CalculatorSpec(
        slug="cha2ds2_vasc",
        medcalc_id=4,
        display_name="CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk",
        category="score",
        adult_validated=True,
        age_group_default="adult",
        fields=(
            _num("age", "age", "years", "Patient age in years."),
            _sex(),
            _crit("chf", "Congestive Heart Failure history or current signs/symptoms."),
            _crit(
                "hypertension",
                "Hypertension history.",
                normal_antonym_patterns=("normotensive",),
            ),
            _crit("stroke_tia_te", "History of stroke, TIA, or thromboembolism."),
            _crit(
                "vascular_disease",
                "Vascular disease history (prior MI, PAD, or aortic plaque).",
            ),
            _crit(
                "diabetes",
                "Diabetes mellitus history.",
                normal_antonym_patterns=("euglycemic", "normoglycemic"),
            ),
        ),
    ),
    CalculatorSpec(
        slug="bmi",
        medcalc_id=6,
        display_name="Body Mass Index (BMI)",
        category="formula",
        adult_validated=False,
        age_group_default="all_ages",
        fields=(
            _num("weight", "weight", "kg", "Patient body weight."),
            _num("height", "height", "cm", "Patient height."),
        ),
    ),
    CalculatorSpec(
        slug="corrected_calcium",
        medcalc_id=7,
        display_name="Calcium Correction for Hypoalbuminemia",
        category="formula",
        adult_validated=False,
        age_group_default="all_ages",
        fields=(
            _num("calcium", "calcium", "mg/dL", "Measured total serum calcium."),
            _num("albumin", "albumin", "g/dL", "Measured serum albumin."),
        ),
    ),
    CalculatorSpec(
        slug="wells_pe",
        medcalc_id=8,
        display_name="Wells' Criteria for Pulmonary Embolism",
        category="score",
        adult_validated=True,
        age_group_default="adult",
        fields=(
            _crit(
                "clinical_dvt_signs",
                "Clinical signs and symptoms of Deep Vein Thrombosis.",
                normal_antonym_patterns=("symmetric", "symmetrical", "normal extremities"),
            ),
            _judg_bool(
                "pe_most_likely",
                "Pulmonary Embolism is #1 diagnosis OR equally likely.",
                strict_abstain_if_missing=True,
            ),
            _num("heart_rate", "heart_rate", "bpm", "Heart rate or pulse."),
            _crit(
                "immobilization_3d",
                "Immobilization for at least 3 days.",
                require_explicit_negation_for_absent=False,
            ),
            _crit("surgery_4w", "Surgery in the previous 4 weeks."),
            _crit("prior_pe", "Previously documented Pulmonary Embolism."),
            _crit("prior_dvt", "Previously documented Deep Vein Thrombosis."),
            _crit("hemoptysis", "Hemoptysis.", normal_antonym_patterns=("clear sputum",)),
            _crit("malignancy", "Malignancy with treatment within 6 months or palliative."),
        ),
    ),
    CalculatorSpec(
        slug="wells_dvt",
        medcalc_id=16,
        display_name="Wells' Criteria for DVT",
        category="score",
        adult_validated=True,
        age_group_default="adult",
        fields=(
            _crit("active_cancer", "Active cancer (treatment within 6 months or palliative)."),
            _crit(
                "paralysis_paresis_plaster",
                "Paralysis, paresis, or recent plaster immobilization of the lower extremity.",
                normal_antonym_patterns=("full strength", "5/5 strength", "intact motor"),
            ),
            _crit(
                "localized_tenderness",
                "Localized tenderness along the deep venous system.",
                normal_antonym_patterns=("nontender", "non-tender"),
            ),
            _crit(
                "entire_leg_swollen",
                "Entire leg swollen.",
                normal_antonym_patterns=("symmetric", "symmetrical"),
            ),
            _crit(
                "calf_swelling_gt_3cm",
                "Calf swelling >3 cm compared to the asymptomatic leg.",
                normal_antonym_patterns=("symmetric", "symmetrical"),
                require_explicit_negation_for_absent=False,
            ),
            _crit(
                "pitting_edema_symptomatic_leg",
                "Pitting edema confined to symptomatic leg.",
                normal_antonym_patterns=("symmetric", "symmetrical"),
            ),
            _crit(
                "collateral_superficial_veins",
                "Collateral (nonvaricose) superficial veins present.",
            ),
            _crit("prior_dvt", "Previously documented Deep Vein Thrombosis."),
            _crit(
                "bedridden_gt_3d",
                "Recently bedridden >3 days.",
                require_explicit_negation_for_absent=False,
            ),
            _crit(
                "major_surgery_12w",
                "Major surgery within 12 weeks.",
                require_explicit_negation_for_absent=False,
            ),
            _judg_bool(
                "alternative_dx_as_likely",
                "Alternative diagnosis to DVT as likely or more likely.",
                strict_abstain_if_missing=True,
            ),
        ),
    ),
    CalculatorSpec(
        slug="heart_score",
        medcalc_id=18,
        display_name="HEART Score for Major Cardiac Events",
        category="score",
        adult_validated=True,
        age_group_default="adult",
        fields=(
            _judg_enum(
                "suspicion_history",
                "Clinical suspicion based on history.",
                ("Slightly suspicious", "Moderately suspicious", "Highly suspicious"),
                "Slightly suspicious",
                strict_abstain_if_missing=True,
            ),
            _judg_enum(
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
            _num("age", "age", "years", "Patient age in years."),
            _judg_enum(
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
            _crit(
                "atherosclerotic_disease",
                "History of atherosclerotic disease (MI/PCI/CABG/CVA/PAD).",
            ),
            _crit(
                "hypertension",
                "Hypertension history.",
                normal_antonym_patterns=("normotensive",),
            ),
            _crit("hypercholesterolemia", "Hypercholesterolemia / hyperlipidemia."),
            _crit(
                "diabetes",
                "Diabetes mellitus.",
                normal_antonym_patterns=("euglycemic", "normoglycemic"),
            ),
            _crit(
                "obesity",
                "Obesity (BMI >= 30).",
                require_explicit_negation_for_absent=False,
            ),
            _crit(
                "smoking",
                "Current or recent smoking history.",
                normal_antonym_patterns=("never smoker", "nonsmoker", "non-smoker"),
            ),
            _crit(
                "family_history_premature_cvd",
                "Parent or sibling with cardiovascular disease before age 65.",
                allow_family_history=True,
            ),
        ),
    ),
    CalculatorSpec(
        slug="meld_na_2016",
        medcalc_id=23,
        display_name="MELD Na (UNOS/OPTN)",
        category="formula",
        adult_validated=False,
        age_group_default="all_ages",
        fields=(
            _num("creatinine", "creatinine", "mg/dL", "Serum creatinine."),
            _num("bilirubin", "bilirubin", "mg/dL", "Total serum bilirubin."),
            _num("inr", "inr", "dimensionless", "International Normalized Ratio (INR)."),
            _num("sodium", "sodium", "mEq/L", "Serum sodium."),
            _crit(
                "dialysis_twice_past_week",
                "Dialysis at least twice in the past week.",
                require_explicit_negation_for_absent=False,
            ),
            _crit(
                "cvvhd_24h_past_week",
                "Continuous veno-venous hemodialysis for >=24 hours in the past week.",
                require_explicit_negation_for_absent=False,
            ),
        ),
    ),
    CalculatorSpec(
        slug="anion_gap",
        medcalc_id=39,
        display_name="Anion Gap",
        category="formula",
        adult_validated=False,
        age_group_default="all_ages",
        fields=(
            _num("sodium", "sodium", "mEq/L", "Serum sodium."),
            _num("chloride", "chloride", "mEq/L", "Serum chloride."),
            _num("bicarbonate", "bicarbonate", "mEq/L", "Serum bicarbonate (HCO3-)."),
        ),
    ),
    CalculatorSpec(
        slug="curb_65",
        medcalc_id=45,
        display_name="CURB-65 Score for Pneumonia Severity",
        category="score",
        adult_validated=True,
        age_group_default="adult",
        fields=(
            _crit(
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
            _num("bun", "bun", "mg/dL", "Blood Urea Nitrogen (BUN)."),
            _num("respiratory_rate", "respiratory_rate", "breaths/min", "Respiratory rate."),
            _num("sbp", "sbp", "mmHg", "Systolic blood pressure."),
            _num("dbp", "dbp", "mmHg", "Diastolic blood pressure."),
            _num("age", "age", "years", "Patient age in years."),
        ),
    ),
    CalculatorSpec(
        slug="bsa_mosteller",
        medcalc_id=60,
        display_name="Body Surface Area Calculator",
        category="formula",
        adult_validated=False,
        age_group_default="all_ages",
        fields=(
            _num("weight", "weight", "kg", "Patient body weight."),
            _num("height", "height", "cm", "Patient height."),
        ),
    ),
)

SPECS_BY_SLUG: dict[str, CalculatorSpec] = {spec.slug: spec for spec in CALCULATOR_SPECS}
SPECS_BY_MEDCALC_ID: dict[int, CalculatorSpec] = {
    spec.medcalc_id: spec for spec in CALCULATOR_SPECS
}


def get_calculator_spec(calculator_id: str | int) -> CalculatorSpec:
    """Resolve a calculator spec by versioned slug or MedCalc-Bench integer ID."""
    if isinstance(calculator_id, int):
        try:
            return SPECS_BY_MEDCALC_ID[calculator_id]
        except KeyError as exc:
            raise ValueError(f"Unknown MedCalc Calculator ID: {calculator_id}") from exc
    if calculator_id.isdigit():
        return get_calculator_spec(int(calculator_id))
    try:
        return SPECS_BY_SLUG[calculator_id]
    except KeyError as exc:
        raise ValueError(f"Unknown calculator slug: {calculator_id}") from exc


def list_calculator_slugs() -> list[str]:
    """Return deterministic ordered list of all Tier-1 calculator slugs."""
    return [spec.slug for spec in CALCULATOR_SPECS]
