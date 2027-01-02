"""Declarative clinical confounder guards (confounded_by) for Paracelsus (PR #54).

Default engine behavior (``strict_confounders=False``) emits structured
``ClinicalFlag(flag_code="confounded_by", severity="warning")`` while preserving
``outcome == "ANSWERED"`` (0 regressions on MedCalc-Bench; Derivation DAG still blocks
confounded downstream edges such as ``bmi -> heart_score.obesity``).

Opt-in ``strict_confounders=True`` forces fail-closed ``PARTIAL``/``ABSTAIN`` with
``"confounded_by"`` in ``partial_reasons``/``abstain_reasons``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from paracelsus_harness.calculators.registry import CalculatorSpec
from paracelsus_harness.guards.negation import (
    NEGATION_OVERRIDE_RE,
    has_negation_without_override,
    has_post_negation,
    left_sentence_window,
    right_sentence_window,
)
from paracelsus_harness.models import ClinicalFlag


@dataclass(frozen=True, slots=True)
class ConfounderRule:
    """Immutable declarative metadata for a clinical confounder check."""

    rule_id: str
    calculator_slug: str
    field_name: str
    analyte_id: str
    confounder_key: str
    message: str
    recommended_alternative: str | None = None


CONFOUNDER_RULES: tuple[ConfounderRule, ...] = (
    ConfounderRule(
        rule_id="fena_diuretics_dialysis_contrast",
        calculator_slug="fena",
        field_name="fena",
        analyte_id="fena",
        confounder_key="diuretics_dialysis_contrast",
        message=(
            "FENa is confounded by active diuretic exposure, dialysis, or radiocontrast; "
            "interpret with caution or consider FEUrea."
        ),
        recommended_alternative="feurea",
    ),
    ConfounderRule(
        rule_id="qtc_bazett_extreme_heart_rate",
        calculator_slug="qtc_bazett",
        field_name="heart_rate",
        analyte_id="heart_rate",
        confounder_key="heart_rate_out_of_range",
        message=(
            "QTc Bazett over-/under-corrects at heart rate < 60 or > 100 bpm; "
            "recommend qtc_fridericia."
        ),
        recommended_alternative="qtc_fridericia",
    ),
    ConfounderRule(
        rule_id="bmi_pregnancy_anasarca_amputation",
        calculator_slug="bmi",
        field_name="bmi",
        analyte_id="bmi",
        confounder_key="pregnancy_anasarca_amputation",
        message=(
            "BMI is confounded by pregnancy, anasarca/massive edema, or limb amputation "
            "(anthropometric weight does not reflect body fatness)."
        ),
    ),
    ConfounderRule(
        rule_id="winter_formula_no_metabolic_acidosis",
        calculator_slug="winter_formula",
        field_name="bicarbonate",
        analyte_id="bicarbonate",
        confounder_key="no_metabolic_acidosis",
        message=(
            "Winter's formula applies only to primary metabolic acidosis "
            "(bicarbonate >= 22 mEq/L or metabolic alkalosis without acidosis detected)."
        ),
    ),
)

_FENA_CONFOUNDER_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"furosemide\w*|lasix\w*|torsemide\w*|torasemide\w*|bumetanide\w*|"
    r"hydrochlorothiazide\w*|hctz|chlorthalidone\w*|indapamide\w*|spironolactone\w*|"
    r"thiazide\w*|loop\s+diuretic\w*|diuretic\w*|"
    r"dialysis|hemodialysis|haemodialysis|crrt|cvvh|"
    r"radiocontrast|iv\s+contrast|iodinated\s+contrast|contrast\s+nephropathy|contrast-induced|"
    r"фуросемид\w*|фуросемід\w*|лазикс\w*|лазікс\w*|торасемид\w*|торасемід\w*|"
    r"буметанид\w*|буметамід\w*|гидрохлоротиазид\w*|гідрохлортіазид\w*|"
    r"тиазид\w*|тіазид\w*|диуретик\w*|діуретик\w*|мочегонн\w*|сечогінн\w*|"
    r"диализ\w*|діаліз\w*|гемодиализ\w*|гемодіаліз\w*|контраст\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_BMI_CONFOUNDER_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"pregnant|pregnancy|gravid\w*|gestation\w*|"
    r"anasarca|massive\s+edema|severe\s+generalized\s+edema|"
    r"amputat\w*|"
    r"беременн\w*|вагітн\w*|"
    r"анасарк\w*|массивн\w*\s+от[её]к\w*|масивн\w*\s+набряк\w*|"
    r"ампутац\w*|ампутирован\w*|ампутован\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_METABOLIC_ALKALOSIS_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"metabolic\s+alkalosis|метаболическ\w*\s+алкалоз\w*|метаболічн\w*\s+алкалоз\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_METABOLIC_ACIDOSIS_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"metabolic\s+acidosis|метаболическ\w*\s+ацидоз\w*|метаболічн\w*\s+ацидоз\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_EXTRA_MED_NEG_LEFT_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"off|stopped|discontinued|held|withheld|without|no|not|denies|denied|negative\s+for|"
    r"без|не|відмін\w*|отмен\w*|не\s+отримув\w*|не\s+получал\w*|не\s+прийма\w*|"
    r"не\s+принима\w*|не\s+проводил\w*|нет|немає|нема"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_EXTRA_MED_NEG_RIGHT_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"stopped|discontinued|held|withheld|off|negative|none|absent|ruled\s+out|"
    r"not\s+(?:given|administered|used|performed|pregnant)|"
    r"не\s+отримув\w*|не\s+получал\w*|не\s+прийма\w*|не\s+принима\w*|не\s+проводил\w*|"
    r"відмін\w*|отмен\w*|відсутн\w*|отсутству\w*|нет|немає|нема"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)


_BMI_BIRTH_HISTORY_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"born\s+(?:at|prematurely)|birth\s+at|history\s+of\s+premature|"
    r"народив\w*[^.;!?\n]{0,30}тижн\w*|родил\w*[^.;!?\n]{0,30}недел\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)


def _has_affirmative_term(
    text: str,
    pattern: re.Pattern[str],
    *,
    exclude_left_pattern: re.Pattern[str] | None = None,
) -> str | None:
    """Return first matched non-negated confounder term in text, or None."""
    if not text:
        return None
    low = text.casefold()
    for match in pattern.finditer(low):
        term = match.group(0)
        left = left_sentence_window(low, match.start(), max_chars=80)
        right = right_sentence_window(low, match.end(), max_chars=50)
        left_clause = re.split(r"[,;]", left)[-1]
        right_clause = re.split(r"[,;]", right)[0]

        if exclude_left_pattern is not None and exclude_left_pattern.search(
            f"{left}{term}"
        ):
            continue

        if has_negation_without_override(
            f"{left}{term}", norm_quote=term, right_window=right
        ):
            continue
        if has_post_negation(right):
            continue

        neg_left = False
        for nm in _EXTRA_MED_NEG_LEFT_RE.finditer(left_clause):
            if not NEGATION_OVERRIDE_RE.search(left_clause[nm.end() :]):
                neg_left = True
                break
        if neg_left:
            continue
        if _EXTRA_MED_NEG_RIGHT_RE.search(right_clause) is not None:
            continue
        return term
    return None


def evaluate_confounders(
    spec: CalculatorSpec,
    patient_note: str,
    normalized_params: Mapping[str, float | int | bool | str],
) -> list[ClinicalFlag]:
    """Evaluate declarative confounder rules for ``spec`` and return ``confounded_by`` flags."""
    flags: list[ClinicalFlag] = []

    if spec.slug == "fena":
        hit = _has_affirmative_term(patient_note, _FENA_CONFOUNDER_RE)
        if hit is not None:
            flags.append(
                ClinicalFlag(
                    field_name="fena",
                    analyte_id="fena",
                    flag_code="confounded_by",
                    canonical_value=hit,
                    canonical_unit=None,
                    severity="warning",
                    message=(
                        f"FENa is confounded by {hit!r} (diuretic/dialysis/contrast); "
                        "interpret cautiously or consider FEUrea."
                    ),
                )
            )

    elif spec.slug == "qtc_bazett":
        hr_val: float | None = None
        field_name = "heart_rate"
        raw_hr = normalized_params.get("heart_rate")
        raw_rr = normalized_params.get("rr_interval")
        if isinstance(raw_hr, (int, float)) and not isinstance(raw_hr, bool):
            hr_val = float(raw_hr)
        elif (
            isinstance(raw_rr, (int, float))
            and not isinstance(raw_rr, bool)
            and float(raw_rr) > 0
        ):
            hr_val = 60.0 / float(raw_rr)
            field_name = "rr_interval"
        if hr_val is not None and (hr_val < 60.0 or hr_val > 100.0):
            flags.append(
                ClinicalFlag(
                    field_name=field_name,
                    analyte_id="heart_rate",
                    flag_code="confounded_by",
                    canonical_value=round(hr_val, 2),
                    canonical_unit="bpm",
                    severity="warning",
                    message=(
                        f"QTc Bazett is confounded at heart_rate={hr_val:.1f} bpm "
                        "(outside 60-100 bpm); recommend qtc_fridericia."
                    ),
                )
            )

    elif spec.slug == "bmi":
        hit = _has_affirmative_term(
            patient_note,
            _BMI_CONFOUNDER_RE,
            exclude_left_pattern=_BMI_BIRTH_HISTORY_RE,
        )
        if hit is not None:
            flags.append(
                ClinicalFlag(
                    field_name="bmi",
                    analyte_id="bmi",
                    flag_code="confounded_by",
                    canonical_value=hit,
                    canonical_unit=None,
                    severity="warning",
                    message=(
                        f"BMI is confounded by {hit!r} (pregnancy/anasarca/amputation); "
                        "downstream obesity derivation is blocked."
                    ),
                )
            )

    elif spec.slug == "winter_formula":
        raw_hco3 = normalized_params.get("bicarbonate")
        hco3_val = (
            float(raw_hco3)
            if isinstance(raw_hco3, (int, float)) and not isinstance(raw_hco3, bool)
            else None
        )
        has_alk = _has_affirmative_term(patient_note, _METABOLIC_ALKALOSIS_RE) is not None
        has_acid = _has_affirmative_term(patient_note, _METABOLIC_ACIDOSIS_RE) is not None
        if (hco3_val is not None and hco3_val >= 22.0) or (has_alk and not has_acid):
            flags.append(
                ClinicalFlag(
                    field_name="bicarbonate",
                    analyte_id="bicarbonate",
                    flag_code="confounded_by",
                    canonical_value=round(hco3_val, 2) if hco3_val is not None else "alkalosis",
                    canonical_unit="mEq/L" if hco3_val is not None else None,
                    severity="warning",
                    message=(
                        "Winter's formula requires metabolic acidosis (bicarbonate < 22 mEq/L); "
                        "confounded by non-acidotic bicarbonate or metabolic alkalosis."
                    ),
                )
            )

    return flags
