"""Unified dispatcher for all 12 Tier-1 clinical calculators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from paracelsus_harness.calculators.formula_scales import (
    anion_gap,
    bmi,
    bsa_mosteller,
    ckd_epi_2021_cr,
    cockcroft_gault_crcl,
    corrected_calcium,
    meld_na_2016,
)
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.calculators.score_scales import (
    cha2ds2_vasc,
    curb_65,
    heart_score,
    wells_dvt,
    wells_pe,
)
from paracelsus_harness.models import ClinicalFlag

ParamValue = float | int | bool | str


def _req_float(params: Mapping[str, ParamValue], key: str) -> float:
    if key not in params:
        raise ValueError(f"Missing required numeric parameter: {key!r}")
    raw = params[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Parameter {key!r} must be numeric, got {type(raw).__name__}")
    return float(raw)


def _req_sex(params: Mapping[str, ParamValue], key: str = "sex") -> Literal["Male", "Female"]:
    if key not in params:
        raise ValueError(f"Missing required sex parameter: {key!r}")
    raw = params[key]
    if raw == "Male":
        return "Male"
    if raw == "Female":
        return "Female"
    raise ValueError(f"Parameter {key!r} must be 'Male' or 'Female', got {raw!r}")


def _req_str(params: Mapping[str, ParamValue], key: str) -> str:
    if key not in params:
        raise ValueError(f"Missing required string parameter: {key!r}")
    raw = params[key]
    if not isinstance(raw, str):
        raise ValueError(f"Parameter {key!r} must be str, got {type(raw).__name__}")
    return raw


def _opt_bool(params: Mapping[str, ParamValue], key: str, default: bool = False) -> bool:
    if key not in params:
        return default
    raw = params[key]
    if not isinstance(raw, bool):
        raise ValueError(f"Parameter {key!r} must be bool, got {type(raw).__name__}")
    return raw


def compute_calculator(
    calculator_id: str | int,
    params: Mapping[str, ParamValue],
) -> tuple[float | int, list[ClinicalFlag]]:
    """Compute a Tier-1 calculator from canonicalized parameters and emit calculator-level flags."""
    spec = get_calculator_spec(calculator_id)
    slug = spec.slug
    flags: list[ClinicalFlag] = []

    if slug == "cockcroft_gault_crcl":
        return (
            cockcroft_gault_crcl(
                sex=_req_sex(params),
                age_years=_req_float(params, "age"),
                weight_kg=_req_float(params, "weight"),
                height_cm=_req_float(params, "height"),
                creatinine_mgdl=_req_float(params, "creatinine"),
            ),
            flags,
        )

    if slug == "ckd_epi_2021_cr":
        return (
            ckd_epi_2021_cr(
                sex=_req_sex(params),
                age_years=_req_float(params, "age"),
                creatinine_mgdl=_req_float(params, "creatinine"),
            ),
            flags,
        )

    if slug == "bmi":
        return (
            bmi(
                weight_kg=_req_float(params, "weight"),
                height_cm=_req_float(params, "height"),
            ),
            flags,
        )

    if slug == "corrected_calcium":
        albumin = _req_float(params, "albumin")
        if albumin >= 4.0:
            flags.append(
                ClinicalFlag(
                    field_name="albumin",
                    analyte_id="albumin",
                    flag_code="normoalbuminemia_payne_extrapolation",
                    canonical_value=albumin,
                    canonical_unit="g/dL",
                    severity="warning",
                )
            )
        return (
            corrected_calcium(
                calcium_mgdl=_req_float(params, "calcium"),
                albumin_gdl=albumin,
            ),
            flags,
        )

    if slug == "meld_na_2016":
        return (
            meld_na_2016(
                creatinine_mgdl=_req_float(params, "creatinine"),
                bilirubin_mgdl=_req_float(params, "bilirubin"),
                inr=_req_float(params, "inr"),
                sodium_meq=_req_float(params, "sodium"),
                dialysis_twice_past_week=_opt_bool(params, "dialysis_twice_past_week"),
                cvvhd_24h_past_week=_opt_bool(params, "cvvhd_24h_past_week"),
            ),
            flags,
        )

    if slug == "anion_gap":
        return (
            anion_gap(
                sodium_meq=_req_float(params, "sodium"),
                chloride_meq=_req_float(params, "chloride"),
                bicarbonate_meq=_req_float(params, "bicarbonate"),
            ),
            flags,
        )

    if slug == "bsa_mosteller":
        return (
            bsa_mosteller(
                weight_kg=_req_float(params, "weight"),
                height_cm=_req_float(params, "height"),
            ),
            flags,
        )

    if slug == "cha2ds2_vasc":
        return (
            cha2ds2_vasc(
                age_years=_req_float(params, "age"),
                sex=_req_sex(params),
                chf=_opt_bool(params, "chf"),
                hypertension=_opt_bool(params, "hypertension"),
                stroke_tia_te=_opt_bool(params, "stroke_tia_te"),
                vascular_disease=_opt_bool(params, "vascular_disease"),
                diabetes=_opt_bool(params, "diabetes"),
            ),
            flags,
        )

    if slug == "wells_pe":
        return (
            wells_pe(
                heart_rate_bpm=_req_float(params, "heart_rate"),
                clinical_dvt_signs=_opt_bool(params, "clinical_dvt_signs"),
                pe_most_likely=_opt_bool(params, "pe_most_likely"),
                immobilization_3d=_opt_bool(params, "immobilization_3d"),
                surgery_4w=_opt_bool(params, "surgery_4w"),
                prior_pe=_opt_bool(params, "prior_pe"),
                prior_dvt=_opt_bool(params, "prior_dvt"),
                hemoptysis=_opt_bool(params, "hemoptysis"),
                malignancy=_opt_bool(params, "malignancy"),
            ),
            flags,
        )

    if slug == "wells_dvt":
        return (
            wells_dvt(
                active_cancer=_opt_bool(params, "active_cancer"),
                paralysis_paresis_plaster=_opt_bool(params, "paralysis_paresis_plaster"),
                localized_tenderness=_opt_bool(params, "localized_tenderness"),
                entire_leg_swollen=_opt_bool(params, "entire_leg_swollen"),
                calf_swelling_gt_3cm=_opt_bool(params, "calf_swelling_gt_3cm"),
                pitting_edema_symptomatic_leg=_opt_bool(params, "pitting_edema_symptomatic_leg"),
                collateral_superficial_veins=_opt_bool(params, "collateral_superficial_veins"),
                prior_dvt=_opt_bool(params, "prior_dvt"),
                bedridden_gt_3d=_opt_bool(params, "bedridden_gt_3d"),
                major_surgery_12w=_opt_bool(params, "major_surgery_12w"),
                alternative_dx_as_likely=_opt_bool(params, "alternative_dx_as_likely"),
            ),
            flags,
        )

    if slug == "heart_score":
        return (
            heart_score(
                suspicion_history=_req_str(params, "suspicion_history"),
                ecg=_req_str(params, "ecg"),
                age_years=_req_float(params, "age"),
                initial_troponin=_req_str(params, "initial_troponin"),
                atherosclerotic_disease=_opt_bool(params, "atherosclerotic_disease"),
                hypertension=_opt_bool(params, "hypertension"),
                hypercholesterolemia=_opt_bool(params, "hypercholesterolemia"),
                diabetes=_opt_bool(params, "diabetes"),
                obesity=_opt_bool(params, "obesity"),
                smoking=_opt_bool(params, "smoking"),
                family_history_premature_cvd=_opt_bool(params, "family_history_premature_cvd"),
            ),
            flags,
        )

    if slug == "curb_65":
        return (
            curb_65(
                bun_mgdl=_req_float(params, "bun"),
                respiratory_rate=_req_float(params, "respiratory_rate"),
                sbp_mmhg=_req_float(params, "sbp"),
                dbp_mmhg=_req_float(params, "dbp"),
                age_years=_req_float(params, "age"),
                confusion=_opt_bool(params, "confusion"),
            ),
            flags,
        )

    raise ValueError(f"Unsupported calculator slug: {slug!r}")
