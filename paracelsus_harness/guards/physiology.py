"""Gate 3 — Two-Tier Physiology Guard."""

from __future__ import annotations

import functools
import math
import re
from typing import Any

from paracelsus_harness.calculators.registry import CalculatorSpec
from paracelsus_harness.derivation import _BANDS_MENTION_RE
from paracelsus_harness.guards.negation import (
    has_negation_without_override,
    has_post_negation,
    left_sentence_window,
    right_sentence_window,
)
from paracelsus_harness.guards.units import compute_guard_status
from paracelsus_harness.models import (
    AgeGroup,
    ClinicalFlag,
    GuardResult,
    GuardViolation,
    MissingCriterionPolicy,
)
from paracelsus_harness.specs import load_spec_json


@functools.lru_cache(maxsize=1)
def load_physiology_bounds() -> dict[str, Any]:
    """Load and cache physiological bounds from paracelsus_harness/specs/physiology_bounds.json."""
    data: dict[str, Any] = load_spec_json("physiology_bounds.json")
    return data


_RELATIVE_SUFFIX = (
    r"(?:mother|father|parent|maternal|paternal|daughter|son|child|"
    r"sibling|brother|sister|wife|husband|spouse|partner|"
    r"мать|мати|отец|батько|сын|син|дочь|донька|ребенок|дитина|муж|жена|дружина|"
    r"її\s+чоловік|чоловік\s+пацієнтки)"
)
_RELATIVE_PREFIX_RE = re.compile(
    r"\b(?:mother|father|parent|husband|wife|brother|sister|son|daughter|"
    r"мать|мати|матер\w*|отец|отц\w*|батьк\w*|сын|син|дочь|донька|"
    r"(?<![а-яёіїєґ])муж(?:а|у|ем|е)?(?![а-яёіїєґ.])|жен[аеыу]|дружин\w*|її\s+чоловік|чоловік\s+пацієнтки)"
    r"\s+(?:(?:is|was|aged)\s+|\([^)]*\s+)?$",
    re.IGNORECASE,
)
_PEDIATRIC_NOTE_RE = re.compile(
    r"\b(?:"
    r"newborn|neonate|neonatal|infant|toddler|pediatric|"
    r"новорожден\w*|новонародж\w*|младен\w*|немовля\w*|"
    r"груднич\w*|грудн(?:ой|ий|ого|ая|а|е)\s+(?:вік\w*|возраст\w*|дитин(?!ств)\w*|ребен\w*|ребён\w*|малюк\w*)|"
    r"дитин(?!ств)\w*|ребен\w*|ребён\w*|"
    r"педиатрическ\w*|педіатричн\w*|"
    r"\d+(?:\.\d+)?\s*(?:-|\s)?\s*(?:day|days|week|weeks|wk|wks|month|months|mo|mos)\s*(?:-|\s)?\s*old|"
    r"aged?\s+\d+(?:\.\d+)?\s*(?:day|days|week|weeks|wk|wks|month|months|mo|mos)"
    r")\b",
    re.IGNORECASE,
)
_CYRILLIC_SUBYEAR_AGE_RE = re.compile(
    r"(?:\b(?:віком|возраст\w*|дитин(?!ств)\w*|ребен\w*|ребён\w*|хлопчик\w*|дівчинк\w*|"
    r"мальчик\w*|девочк\w*|малюк\w*|малыш\w*|немовля\w*|новонародж\w*|новорожден\w*|младен\w*)"
    r"\s+\d+(?:[.,]\d+)?\s*(?:дн\w*|тиж\w*|нед\w*|міс\w*|мес\w*|год\.?|годин\w*)(?![^\W\d_])"
    r"|\b(?:пацієнт\w*|пациент\w*|хвор\w*|больн\w*)"
    r"\s+\d+(?:[.,]\d+)?\s*(?:дн\w*|тиж\w*|нед\w*|міс\w*|мес\w*)(?![^\W\d_])"
    r"|\b\d+(?:[.,]\d+)?\s*(?:дн\w*|тиж\w*|нед\w*|міс\w*|мес\w*|год\.?|годин\w*)\s+"
    r"(?:життя|жизни|від\s+народження|от\s+роду|віку|возраста)(?![^\W\d_]))",
    re.IGNORECASE,
)
_DURATION_LEFT_RE = re.compile(
    r"\b(?:протягом|впродовж|в\s+течение|через|останні|последние)\s+$",
    re.IGNORECASE,
)
_DURATION_RIGHT_RE = re.compile(r"^\s*(?:тому|назад)\b", re.IGNORECASE)
_PEDIATRIC_NON_PATIENT_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:history\s+of(?:\s+a)?|hx\s+of|prior|previous|past)\s+$"
    r"|\b(?:delivered|gave\s+birth\s+to|postpartum(?:\s+after)?)\s+(?:a\s+|an\s+|her\s+)?"
    r"(?:healthy\s+|term\s+|preterm\s+)?$"
    r"|\b(?:в\s+анамнез[еі]|ранее|раніше|перен[еі]с(?:ла)?|после|після)\s+$"
    r")",
    re.IGNORECASE,
)
_NOTE_AGE_YEARS_RE = re.compile(
    r"(?:"
    r"\b(?P<y1>\d{1,3})\s*(?:-|\s)?\s*"
    r"(?:yo|y/o|y\.o\.|yr-old|yrs-old|yr\s+old|yrs\s+old|year-old|years-old|year\s+old|years\s+old)\b"
    r"|\baged?\s+(?P<y2>\d{1,3})\s*(?:years?|yrs?|yo|y/o)\b"
    r"|\b(?P<y3>\d{1,3})\s*(?:лет|года?|років|роки|рік|р\.)(?![^\W\d_])"
    r")(?!\s+" + _RELATIVE_SUFFIX + r"\b)",
    re.IGNORECASE,
)


def _infer_note_age_group(patient_note: str | None) -> AgeGroup | None:
    """Infer adult vs pediatric age profile from clinical note text when age is not a field.

    Compares earliest valid patient-age match positions so adult notes mentioning
    neonatal history or delivery of an infant keep the adult profile.
    """
    if not patient_note:
        return None

    candidates: list[tuple[int, AgeGroup]] = []

    for match in _PEDIATRIC_NOTE_RE.finditer(patient_note):
        left = patient_note[max(0, match.start() - 45) : match.start()]
        if _PEDIATRIC_NON_PATIENT_PREFIX_RE.search(left):
            continue
        candidates.append((match.start(), "pediatric"))

    for match in _CYRILLIC_SUBYEAR_AGE_RE.finditer(patient_note):
        left = patient_note[max(0, match.start() - 45) : match.start()]
        right = patient_note[match.end() : match.end() + 15]
        if (
            _PEDIATRIC_NON_PATIENT_PREFIX_RE.search(left)
            or _DURATION_LEFT_RE.search(left)
            or _DURATION_RIGHT_RE.search(right)
        ):
            continue
        candidates.append((match.start(), "pediatric"))

    for match in _NOTE_AGE_YEARS_RE.finditer(patient_note):
        left = patient_note[max(0, match.start() - 35) : match.start()]
        if _RELATIVE_PREFIX_RE.search(left):
            continue
        raw = match.group("y1") or match.group("y2") or match.group("y3")
        if raw is None:
            continue
        age_years = int(raw)
        # Homograph guard: 'год' (singular, no 'а') is Ukrainian hours ('год.'/'24 год')
        # unless it is grammatical Russian singular (1, 21, 31...) without '.' or UK chars.
        if match.group("y3") is not None and re.search(r"(?<![^\W\d_])год$", match.group(0), re.I):
            after_char = patient_note[match.end() : match.end() + 1]
            if (
                after_char == "."
                or age_years % 10 != 1
                or age_years % 100 == 11
                or re.search(r"[іїєґІЇЄҐ]", patient_note) is not None
            ):
                continue
        if 0 <= age_years <= 125:
            candidates.append((match.start(), "adult" if age_years >= 18 else "pediatric"))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _select_age_profile(
    spec: CalculatorSpec,
    normalized_params: dict[str, float | int | bool | str],
    patient_note: str | None = None,
    fallback_age_profile: AgeGroup | None = None,
) -> tuple[AgeGroup, float | None]:
    age_raw = normalized_params.get("age")
    if isinstance(age_raw, (int, float)) and not isinstance(age_raw, bool):
        age_val = float(age_raw)
        if math.isfinite(age_val):
            return ("adult" if age_val >= 18.0 else "pediatric"), age_val
    if spec.age_group_default == "all_ages":
        inferred = _infer_note_age_group(patient_note)
        if inferred == "adult":
            return "adult", None
        if inferred is None and fallback_age_profile == "adult":
            return "adult", None
    return spec.age_group_default, None


_BANDS_LEFT_NEG_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"no|without|absent|negative(?:\s+for)?|"
    r"без|не|нет|немає|нема|отсутств\w*|відсутн\w*"
    r")\s+$",
    re.IGNORECASE,
)
_BANDS_RIGHT_NEG_RE = re.compile(
    r"^\s*[:=\-—–]?\s*(?:"
    r"none|absent|negative|nil|not\s+(?:seen|detected|present|found|observed)|"
    r"не\s+(?:виявлено|обнаружен\w*|выявлено|найден\w*)|"
    r"отсутств\w*|відсутн\w*|нет|немає|нема"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)
_BANDS_ZERO_LEFT_RE = re.compile(
    r"(?<![\d.,])0(?:[.,]0+)?\s*%?\s*(?:[:=\-—–]\s*)?$",
    re.IGNORECASE,
)
_BANDS_ZERO_RIGHT_RE = re.compile(
    r"^\s*(?:[:=\-—–]\s*)?0(?:[.,]0+)?(?![\d.,])\s*%?",
    re.IGNORECASE,
)


def _has_affirmative_bands_mention(patient_note: str) -> bool:
    """Return True if patient_note mentions band neutrophils affirmatively (not negated/0%)."""
    for m in _BANDS_MENTION_RE.finditer(patient_note):
        left_sent = left_sentence_window(patient_note, m.start(), max_chars=80)
        right_sent = right_sentence_window(patient_note, m.end(), max_chars=50)
        left_clause = re.split(r"[,;]", left_sent)[-1]
        right_clause = re.split(r"[,;]", right_sent)[0]

        if _BANDS_LEFT_NEG_RE.search(left_clause) is not None:
            continue
        if has_negation_without_override(
            left_clause.casefold(),
            norm_quote=m.group(0).casefold(),
            right_window=right_clause.casefold(),
        ):
            continue
        if _BANDS_RIGHT_NEG_RE.match(right_clause) is not None:
            continue
        if has_post_negation(right_clause.casefold()):
            continue
        if _BANDS_ZERO_LEFT_RE.search(left_clause) is not None:
            continue
        if _BANDS_ZERO_RIGHT_RE.match(right_clause) is not None:
            continue
        return True
    return False


def run_physiology_guard(
    spec: CalculatorSpec,
    unit_result: GuardResult,
    *,
    missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
    patient_note: str | None = None,
    fallback_age_profile: AgeGroup | None = None,
) -> GuardResult:
    """Run Gate 3 (Two-Tier Physiology Guard) on canonically converted parameters."""
    bounds_root = load_physiology_bounds().get("analytes", {})
    normalized_params = dict(unit_result.normalized_params)
    violations = list(unit_result.violations)
    clinical_flags = list(unit_result.clinical_flags)

    effective_fallback = (
        fallback_age_profile
        if fallback_age_profile is not None
        else unit_result.age_profile
    )
    profile_name, age_val = _select_age_profile(
        spec,
        normalized_params,
        patient_note=patient_note,
        fallback_age_profile=effective_fallback,
    )

    inferred_age_group = (
        _infer_note_age_group(patient_note) if (spec.adult_validated and age_val is None) else None
    )
    if inferred_age_group is None and spec.adult_validated and age_val is None:
        if effective_fallback == "pediatric":
            inferred_age_group = "pediatric"
    if spec.adult_validated and (
        (age_val is not None and age_val < 18.0) or inferred_age_group == "pediatric"
    ):
        if missing_criterion_policy == "strict_clinical":
            msg = (
                f"Calculator '{spec.slug}' is adult-validated (>=18 years), "
                f"but patient age is {age_val} years."
                if age_val is not None
                else f"Calculator '{spec.slug}' is adult-validated (>=18 years), "
                "but Patient Note indicates a pediatric patient."
            )
            violations.append(
                GuardViolation(
                    gate="physiology_guard",
                    field_name="age",
                    code="population_mismatch_strict",
                    message=msg,
                    extracted_value=age_val,
                    extracted_unit="years" if age_val is not None else None,
                )
            )
        else:
            clinical_flags.append(
                ClinicalFlag(
                    field_name="age",
                    analyte_id="age",
                    flag_code="population_warning",
                    canonical_value=age_val,
                    canonical_unit="years" if age_val is not None else None,
                    severity="warning",
                )
            )

    for policy in spec.fields:
        if policy.field_kind != "numeric_measurement":
            continue
        if policy.name not in normalized_params or policy.analyte_id is None:
            continue

        raw_val = normalized_params[policy.name]
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
            continue
        val = float(raw_val)

        analyte_cfg = bounds_root.get(policy.analyte_id)
        if not isinstance(analyte_cfg, dict):
            continue
        profiles = analyte_cfg.get("profiles", {})
        profile_cfg = profiles.get(profile_name) or profiles.get("all_ages")
        if not isinstance(profile_cfg, dict):
            continue

        low_bound, high_bound = profile_cfg["hard_impossible_bounds"]
        if not math.isfinite(val) or val < float(low_bound) or val > float(high_bound):
            violations.append(
                GuardViolation(
                    gate="physiology_guard",
                    field_name=policy.name,
                    code="hard_impossible_bound",
                    message=(
                        f"Value {val} {policy.canonical_unit} for '{policy.name}' "
                        f"is outside hard physiological bounds [{low_bound}, {high_bound}] "
                        f"(profile='{profile_name}')."
                    ),
                    extracted_value=val if math.isfinite(val) else None,
                    extracted_unit=policy.canonical_unit,
                )
            )
            continue

        critical_low = profile_cfg.get("critical_low")
        if isinstance(critical_low, dict) and val < float(critical_low["threshold"]):
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id,
                    flag_code=str(critical_low["flag_code"]),
                    canonical_value=val,
                    canonical_unit=policy.canonical_unit,
                    severity="critical_clinical",
                )
            )

        critical_high = profile_cfg.get("critical_high")
        if isinstance(critical_high, dict) and val > float(critical_high["threshold"]):
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id,
                    flag_code=str(critical_high["flag_code"]),
                    canonical_value=val,
                    canonical_unit=policy.canonical_unit,
                    severity="critical_clinical",
                )
            )

        pediatric_threshold = profile_cfg.get("pediatric_suspected_below")
        if (
            profile_name == "all_ages"
            and pediatric_threshold is not None
            and val < float(pediatric_threshold)
        ):
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id,
                    flag_code="pediatric_anthropometry_suspected",
                    canonical_value=val,
                    canonical_unit=policy.canonical_unit,
                    severity="warning",
                )
            )

    if "sbp" in normalized_params and "dbp" in normalized_params:
        sbp_raw = normalized_params["sbp"]
        dbp_raw = normalized_params["dbp"]
        if (
            isinstance(sbp_raw, (int, float))
            and not isinstance(sbp_raw, bool)
            and isinstance(dbp_raw, (int, float))
            and not isinstance(dbp_raw, bool)
            and float(sbp_raw) <= float(dbp_raw)
        ):
            violations.append(
                GuardViolation(
                    gate="physiology_guard",
                    field_name="sbp",
                    code="hard_impossible_bound",
                    message=(
                        f"Systolic BP ({float(sbp_raw)} mmHg) must be strictly greater than "
                        f"diastolic BP ({float(dbp_raw)} mmHg)."
                    ),
                    extracted_value=float(sbp_raw),
                    extracted_unit="mmHg",
                    related_fields=["dbp"],
                )
            )

    if spec.slug in {"qtc_bazett", "qtc_fridericia"} and (
        "heart_rate" in normalized_params and "rr_interval" in normalized_params
    ):
        hr_raw = normalized_params["heart_rate"]
        rr_raw = normalized_params["rr_interval"]
        if (
            isinstance(hr_raw, (int, float))
            and not isinstance(hr_raw, bool)
            and isinstance(rr_raw, (int, float))
            and not isinstance(rr_raw, bool)
            and float(hr_raw) > 0.0
        ):
            expected_rr = 60.0 / float(hr_raw)
            rel_diff = abs(float(rr_raw) - expected_rr) / expected_rr
            if rel_diff > 0.10:
                violations.append(
                    GuardViolation(
                        gate="physiology_guard",
                        field_name="rr_interval",
                        code="cross_field_inconsistency",
                        message=(
                            f"RR interval ({float(rr_raw):.3f} s) is inconsistent with heart rate "
                            f"({float(hr_raw):.1f} bpm; expected RR ~ {expected_rr:.3f} s, "
                            f"diff {rel_diff * 100.0:.1f}% > 10%)."
                        ),
                        extracted_value=float(rr_raw),
                        extracted_unit="s",
                        related_fields=["heart_rate"],
                    )
                )

    if spec.slug == "ldl_friedewald":
        tg_raw = normalized_params.get("triglycerides")
        tg_applicable = True
        if (
            isinstance(tg_raw, (int, float))
            and not isinstance(tg_raw, bool)
            and float(tg_raw) >= 400.0
        ):
            tg_applicable = False
            violations.append(
                GuardViolation(
                    gate="physiology_guard",
                    field_name="triglycerides",
                    code="applicability_violation",
                    message=(
                        f"Friedewald LDL formula is invalid when triglycerides >= 400 mg/dL "
                        f"(got {float(tg_raw):.1f} mg/dL)."
                    ),
                    extracted_value=float(tg_raw),
                    extracted_unit="mg/dL",
                )
            )
        tc_raw = normalized_params.get("total_cholesterol")
        hdl_raw = normalized_params.get("hdl_cholesterol")
        if (
            tg_applicable
            and isinstance(tc_raw, (int, float))
            and not isinstance(tc_raw, bool)
            and isinstance(hdl_raw, (int, float))
            and not isinstance(hdl_raw, bool)
            and isinstance(tg_raw, (int, float))
            and not isinstance(tg_raw, bool)
        ):
            calc_ldl = float(tc_raw) - float(hdl_raw) - (float(tg_raw) / 5.0)
            if calc_ldl < 0.0:
                violations.append(
                    GuardViolation(
                        gate="physiology_guard",
                        field_name="total_cholesterol",
                        code="result_out_of_range",
                        message=(
                            f"Friedewald LDL output is negative ({calc_ldl:.2f} mg/dL < 0.0) "
                            f"for TC={float(tc_raw):.1f}, HDL={float(hdl_raw):.1f}, "
                            f"TG={float(tg_raw):.1f} mg/dL."
                        ),
                        extracted_value=round(calc_ldl, 4),
                        extracted_unit="mg/dL",
                        related_fields=["hdl_cholesterol", "triglycerides"],
                    )
                )

    if spec.slug == "cockcroft_gault_crcl":
        h_raw = normalized_params.get("height")
        sex_raw = normalized_params.get("sex")
        if (
            isinstance(h_raw, (int, float))
            and not isinstance(h_raw, bool)
            and math.isfinite(float(h_raw))
            and sex_raw in ("Male", "Female")
        ):
            height_cm = float(h_raw)
            height_in = (height_cm / 100.0) * 39.3701
            ibw = (50.0 if sex_raw == "Male" else 45.5) + 2.3 * (height_in - 60.0)
            if ibw < 10.0:
                violations.append(
                    GuardViolation(
                        gate="physiology_guard",
                        field_name="height",
                        code="applicability_violation",
                        message=(
                            f"Cockcroft-Gault Devine IBW ({ibw:.2f} kg) is non-positive or "
                            f"physiologically invalid for adult height {height_cm:.1f} cm."
                        ),
                        extracted_value=height_cm,
                        extracted_unit="cm",
                        related_fields=["weight"],
                    )
                )
            elif height_cm < 152.4:
                clinical_flags.append(
                    ClinicalFlag(
                        field_name="height",
                        analyte_id="height",
                        flag_code="devine_ibw_short_stature",
                        canonical_value=height_cm,
                        canonical_unit="cm",
                        severity="warning",
                    )
                )

    if spec.slug == "centor_mcisaac" and age_val is not None and age_val < 3.0:
        violations.append(
            GuardViolation(
                gate="physiology_guard",
                field_name="age",
                code="applicability_violation",
                message=(
                    "Modified Centor (McIsaac) score is not validated for patients "
                    f"under 3 years of age (got {age_val:g} years)."
                ),
                extracted_value=age_val,
                extracted_unit="years",
            )
        )

    if spec.slug == "free_water_deficit":
        na_raw = normalized_params.get("sodium")
        if (
            isinstance(na_raw, (int, float))
            and not isinstance(na_raw, bool)
            and math.isfinite(float(na_raw))
            and float(na_raw) < 135.0
        ):
            na_val = float(na_raw)
            violations.append(
                GuardViolation(
                    gate="physiology_guard",
                    field_name="sodium",
                    code="applicability_violation",
                    message=(
                        "Free Water Deficit applies to hypernatremia and is clinically "
                        f"inapplicable in hyponatremia (sodium {na_val:g} mEq/L < 135.0 mEq/L)."
                    ),
                    extracted_value=na_val,
                    extracted_unit="mEq/L",
                )
            )

    if spec.slug == "anc":
        seg_raw = normalized_params.get("segmented_neutrophils_percent")
        bands_raw = normalized_params.get("bands_percent")
        tot_raw = normalized_params.get("neutrophils_percent")
        seg_val = (
            float(seg_raw)
            if isinstance(seg_raw, (int, float)) and not isinstance(seg_raw, bool)
            else None
        )
        bands_val = (
            float(bands_raw)
            if isinstance(bands_raw, (int, float)) and not isinstance(bands_raw, bool)
            else None
        )
        tot_val = (
            float(tot_raw)
            if isinstance(tot_raw, (int, float)) and not isinstance(tot_raw, bool)
            else None
        )
        if seg_val is not None and bands_val is not None and (seg_val + bands_val > 100.0):
            violations.append(
                GuardViolation(
                    gate="physiology_guard",
                    field_name="segmented_neutrophils_percent",
                    code="cross_field_inconsistency",
                    message=(
                        f"Segmented neutrophils ({seg_val:g}%) + bands "
                        f"({bands_val:g}%) exceeds 100%."
                    ),
                    extracted_value=seg_val,
                    extracted_unit="%",
                    related_fields=["bands_percent"],
                )
            )
        if (
            tot_val is None
            and seg_val is not None
            and bands_val is None
            and patient_note
            and _has_affirmative_bands_mention(patient_note)
        ):
            clinical_flags.append(
                ClinicalFlag(
                    field_name="bands_percent",
                    analyte_id="bands_percent",
                    flag_code="missing_bands",
                    severity="warning",
                    message=(
                        "Patient note mentions band neutrophils (bands/п/я), but bands_percent "
                        "was not extracted; abstaining fail-closed rather than undercounting ANC."
                    ),
                )
            )
            violations.append(
                GuardViolation(
                    gate="physiology_guard",
                    field_name="bands_percent",
                    code="missing_required",
                    message=(
                        "Patient note mentions band neutrophils (bands/п/я), but bands_percent "
                        "is missing; cannot silently omit bands from ANC."
                    ),
                    related_fields=["segmented_neutrophils_percent"],
                )
            )

    persisted_age_profile: AgeGroup = (
        "pediatric" if inferred_age_group == "pediatric" else profile_name
    )
    status, passed = compute_guard_status(violations, bool(clinical_flags))
    return GuardResult(
        status=status,
        passed=passed,
        normalized_params=normalized_params,
        verified_spans=list(unit_result.verified_spans),
        unmentioned_fields=list(unit_result.unmentioned_fields),
        violations=violations,
        clinical_flags=clinical_flags,
        temporal_resolution=unit_result.temporal_resolution,
        anchor_checks_total=unit_result.anchor_checks_total,
        anchor_checks_vacuous=unit_result.anchor_checks_vacuous,
        age_profile=persisted_age_profile,
    )
