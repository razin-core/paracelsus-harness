"""Deterministic, zero-LLM calculator auto-suggest for Live Mode (~1 ms)."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

from paracelsus_harness.calculators.registry import CALCULATOR_SPECS, CalculatorSpec
from paracelsus_harness.guards.anchors import (
    ANALYTE_ANCHOR_PATTERNS,
    NUMBER_RE,
    SPECIFIC_ANCHOR_PAIRS,
    _compile_boolean_anchor_pattern,
)
from paracelsus_harness.guards.grounding import normalize_with_mapping

_DEMOGRAPHIC_FIELDS: frozenset[str] = frozenset({"age", "sex"})

_SEX_RE = re.compile(
    r"\b(?:male|female|man|woman|gentleman|lady|"
    r"чоловік|жінка|мужчина|женщина|пацієнт|пацієнтка|пациент|пациентка|хворий|хвора|больной|больная)\b"
)
_AGE_SELF_RE = re.compile(
    r"(?:\b|\d)(?:yo|y/o|y\.o\.|year-?old|years?\s+old|yrs?\s+old|"
    r"лет|года?|років|роки|рік|р\.)(?![^\W\d_])"
)
_WEIGHT_SELF_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:kg|kgs|kilograms?|lbs?|pounds?|кг)\b")
_HEIGHT_SELF_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:cm|centimeters?|centimetres?|meters?|metres?|см)\b"
    r"|\b\d+\s*(?:ft|')\s*\d+(?:\s*(?:in|\"))?)"
)
_HR_SELF_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:bpm|beats\s*(?:/|per)\s*min(?:ute)?|уд/мин|уд/хв)\b"
)
_RR_SELF_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:breaths\s*(?:/|per)\s*min(?:ute)?)\b"
    r"|\b(?:чд|чдд)\s*[:=]?\s*\d+)"
)
_BP_SLASH_RE = re.compile(
    r"\b(?:bp|blood\s+pressure|ад|ат)?\s*\d{2,3}\s*/\s*\d{2,3}\s*(?:mm\s*hg|mmhg|мм\.?\s*рт\.?\s*ст\.?)?\b"
)
_TEMP_SELF_RE = re.compile(r"\b\d{2}(?:[.,]\d)?\s*°\s*[cfс]\b")

_CYRILLIC_ANALYTE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "creatinine": (re.compile(r"\bкреатин[іи]н\w*\b"),),
    "sodium": (re.compile(r"\bнатр[іи][йюя]\b"),),
    "chloride": (re.compile(r"\bхлор(?:ид\w*)?\b"),),
    "bicarbonate": (re.compile(r"\b(?:бікарбонат\w*|бикарбонат\w*|hco3)\b"),),
    "albumin": (re.compile(r"\bальбум[іи]н\w*\b"),),
    "bilirubin": (re.compile(r"\bб[іи]л[іи]руб[іи]н\w*\b"),),
    "inr": (re.compile(r"\b(?:мнв|мно)\b"),),
    "bun": (re.compile(r"\b(?:сечовин\w*|мочевин\w*)\b"),),
    "glucose": (re.compile(r"\bглюкоз\w*\b"),),
    "calcium": (re.compile(r"\bкальц[іи][йюя]\b"),),
    "ast": (re.compile(r"\bаст\b"),),
    "alt": (re.compile(r"\bалт\b"),),
    "platelets": (re.compile(r"\bтромбоцит\w*\b"),),
    "hemoglobin": (re.compile(r"\bгемоглоб[іи]н\w*\b"),),
    "wbc": (re.compile(r"\bлейкоцит\w*\b"),),
    "mcv": (re.compile(r"\bmcv\b"),),
    "rbc": (re.compile(r"\bеритроцит\w*\b|\bэритроцит\w*\b"),),
    "fibrinogen": (re.compile(r"\bф[іи]бриноген\w*\b"),),
    "temperature": (re.compile(r"\bтемператур\w*\b|\bt\s*[:=]?\s*\d{2}[.,]\d"),),
    "heart_rate": (re.compile(r"\b(?:чсс|пульс)\b"),),
    "tbsa": (re.compile(r"\b(?:опік\w*|ожог\w*|tbsa)\b"),),
    "potassium": (re.compile(r"\bкал[іи][йюя]\b"),),
    "pao2": (re.compile(r"\bpao2\b"),),
    "fio2": (re.compile(r"\bfio2\b"),),
    "paco2": (re.compile(r"\bpaco2\b"),),
    "total_cholesterol": (
        re.compile(r"\b(?:загальн\w*\s+|общ\w*\s+)?холестерин\w*\b"),
        re.compile(r"\b(?:зхс?|охс?)(?=\s*(?:[:=\d]|$))"),
    ),
    "hdl_cholesterol": (
        re.compile(r"\bлпв[щп]\b"),
        re.compile(r"\bл[іи]попроте[їи]д\w*\s+висок\w*\b"),
        re.compile(r"\bлипопротеид\w*\s+высок\w*\b"),
    ),
    "triglycerides": (
        re.compile(r"\bтригл[іи]церид\w*\b"),
        re.compile(r"\bтг(?=\s*(?:[:=\d]|$))"),
    ),
    "urine_sodium": (
        re.compile(r"\bнатр[іи][йюя]\s+(?:у\s+|в\s+)?(?:сечі|моче)\b"),
    ),
    "urine_creatinine": (
        re.compile(r"\bкреатин[іи]н\w*\s+(?:у\s+|в\s+)?(?:сечі|моче)\b"),
    ),
    "pt_prolongation": (
        re.compile(r"\bпротромб[іи]нов\w*\s+(?:час\w*|врем\w*)\b"),
        re.compile(r"\bп[чв](?=\s*(?:[:=\d]|$))"),
    ),
    "qt_interval": (
        re.compile(r"(?:(?:інтервал\w*|интервал\w*)\s+)?\bqt\b"),
    ),
    "rr_interval": (
        re.compile(
            r"(?:(?:інтервал\w*|интервал\w*)\s+)?\brr\b\s*[:=]?\s*"
            r"\d+(?:[.,]\d+)?\s*(?:сек|с|sec|s|ms|мс)(?![^\W\d_])"
        ),
    ),
    "bands_percent": (
        re.compile(r"\bпал(?:ичко|очко)ядерн\w*\b"),
    ),
}

_RR_RESPIRATORY_UNIT_RE = re.compile(
    r"(?:/\s*(?:min|хв|мин)|\b(?:breaths|дих|дых|per\s+min))",
    re.IGNORECASE,
)
_RR_ECG_TIME_UNIT_RE = re.compile(
    r"(?:interval|інтервал|интервал|\d+(?:[.,]\d+)?\s*(?:ms|мс|sec|сек|s|с)(?![^\W\d_]))",
    re.IGNORECASE,
)

_GCS_GLOBAL_RE = re.compile(
    r"(?:\bgcs\b|\bglasgow\s+coma\b|\bшкал\w*\s+ком[иы]\s+глазго\b|\bшкг\b|"
    r"\be[1-4]\s*v[1-5]\s*m[1-6]\b)",
    re.IGNORECASE,
)
_CRITERION_ENUM_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "eye_opening": (
        re.compile(r"\b(?:eye\s+opening|відкривання\s+очей|открывание\s+глаз)\b"),
        _GCS_GLOBAL_RE,
    ),
    "verbal_response": (
        re.compile(r"\b(?:verbal\s+response|мовн\w*\s+реакці\w*|речев\w*\s+реакци\w*)\b"),
        _GCS_GLOBAL_RE,
    ),
    "motor_response": (
        re.compile(r"\b(?:motor\s+response|рухов\w*\s+реакці\w*|двигательн\w*\s+реакци\w*)\b"),
        _GCS_GLOBAL_RE,
    ),
}

_JUDGMENT_ENUM_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "ecg": (
        re.compile(
            r"\b(?:ecg|ekg|electrocardiogram|st[\s-]?segment|st\s+elevation|"
            r"st\s+depression|t[\s-]?wave|екг|экг)\b"
        ),
    ),
    "initial_troponin": (
        re.compile(r"\b(?:troponin|тропон[іи]н\w*)\b"),
    ),
    "suspicion_history": (
        re.compile(
            r"\b(?:chest\s+pain|angina|substernal|retrosternal|"
            r"біль\s+у\s+груд|боль\s+в\s+груд|стенокард\w*)\b"
        ),
    ),
    "ascites": (re.compile(r"\b(?:ascites|асцит\w*)\b"),),
    "encephalopathy": (re.compile(r"\b(?:encephalopath\w*|енцефалопат\w*|энцефалопат\w*)\b"),),
    "fibrin_marker_elevation": (
        re.compile(
            r"\b(?:d-?dimer|д-?д[іи]мер\w*|fdp|пдф|fibrin\s+(?:degradation|split)|"
            r"продукт\w*\s+деградаці\w*\s+фібрин\w*|продукт\w*\s+деградаци\w*\s+фибрин\w*)\b"
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class CalculatorSuggestion:
    calculator_id: str
    display_name: str
    matched_fields: tuple[str, ...]
    matched_count: int
    total_required: int
    all_required_matched: bool
    specific_matched_count: int


@functools.lru_cache(maxsize=1)
def _compiled_bool_anchor_patterns() -> dict[str, tuple[re.Pattern[str], ...]]:
    compiled: dict[str, tuple[re.Pattern[str], ...]] = {}
    for spec in CALCULATOR_SPECS:
        for policy in spec.fields:
            if policy.value_type != "bool" or not policy.anchor_terms:
                continue
            key = f"{spec.slug}.{policy.name}"
            compiled[key] = tuple(
                _compile_boolean_anchor_pattern(term)
                for term in policy.anchor_terms
                if term and term.strip()
            )
    return compiled


def _detect_numeric_analytes(norm_note: str) -> set[str]:
    """Detect analytes mentioned with a nearby number, respecting longest-match & specific pairs."""
    detected: set[str] = set()

    for sentence in re.split(r"[.;!?\n]+", norm_note):
        if not sentence.strip():
            continue
        # Collect (end_pos, match_len, analyte_id) for matches that have a number in window
        by_end: dict[int, list[tuple[int, str]]] = {}
        for analyte_id, patterns in ANALYTE_ANCHOR_PATTERNS.items():
            for pat in patterns:
                for match in pat.finditer(sentence):
                    win = sentence[
                        max(0, match.start() - 20) : min(len(sentence), match.end() + 35)
                    ]
                    if NUMBER_RE.search(win):
                        if analyte_id == "rr_interval":
                            right_end = min(len(sentence), match.end() + 30)
                            right_win = sentence[match.start() : right_end]
                            if _RR_RESPIRATORY_UNIT_RE.search(right_win) or not (
                                _RR_ECG_TIME_UNIT_RE.search(right_win)
                            ):
                                continue
                        by_end.setdefault(match.end(), []).append(
                            (match.end() - match.start(), analyte_id)
                        )

        for candidates in by_end.values():
            max_len = max(length for length, _ in candidates)
            winners = {aid for length, aid in candidates if length == max_len}
            for pair in SPECIFIC_ANCHOR_PAIRS:
                if pair["specific"] in winners and pair["general"] in winners:
                    winners.discard(pair["general"])
            detected.update(winners)

    # Self-identifying unit/format patterns for vitals & anthropometry
    if _AGE_SELF_RE.search(norm_note):
        detected.add("age")
    if _WEIGHT_SELF_RE.search(norm_note):
        detected.add("weight")
    if _HEIGHT_SELF_RE.search(norm_note):
        detected.add("height")
    if _HR_SELF_RE.search(norm_note):
        detected.add("heart_rate")
    if _RR_SELF_RE.search(norm_note):
        detected.add("respiratory_rate")
    if _BP_SLASH_RE.search(norm_note):
        detected.add("sbp")
        detected.add("dbp")
    if _TEMP_SELF_RE.search(norm_note):
        detected.add("temperature")

    # Cyrillic (UK/RU) analyte keyword detection with nearby number
    for sentence in re.split(r"[.;!?\n]+", norm_note):
        if not sentence.strip():
            continue
        for aid, pats in _CYRILLIC_ANALYTE_PATTERNS.items():
            if aid in detected:
                continue
            for pat in pats:
                for m in pat.finditer(sentence):
                    win = sentence[max(0, m.start() - 20) : min(len(sentence), m.end() + 35)]
                    if NUMBER_RE.search(win):
                        detected.add(aid)
                        break
                if aid in detected:
                    break

    return detected


def _score_calculator(
    spec: CalculatorSpec,
    norm_note: str,
    numeric_analytes: set[str],
    has_sex: bool,
    bool_patterns: dict[str, tuple[re.Pattern[str], ...]],
) -> CalculatorSuggestion | None:
    matched_fields: list[str] = []
    matched_set: set[str] = set()

    for policy in spec.fields:
        hit = False
        if policy.field_kind == "numeric_measurement":
            if policy.analyte_id and policy.analyte_id in numeric_analytes:
                hit = True
        elif policy.name == "sex":
            hit = has_sex
        elif policy.value_type == "bool":
            pats = bool_patterns.get(f"{spec.slug}.{policy.name}", ())
            if any(p.search(norm_note) is not None for p in pats):
                hit = True
        elif policy.field_kind == "clinical_criterion" and policy.value_type == "enum":
            pats = _CRITERION_ENUM_PATTERNS.get(policy.name, ())
            if any(p.search(norm_note) is not None for p in pats):
                hit = True
        elif policy.field_kind == "clinical_judgment":
            pats = _JUDGMENT_ENUM_PATTERNS.get(policy.name, ())
            if any(p.search(norm_note) is not None for p in pats):
                hit = True

        if hit:
            matched_fields.append(policy.name)
            matched_set.add(policy.name)

    # Rule 1: age/sex alone NEVER trigger a calculator suggestion
    specific_matched = [f for f in matched_fields if f not in _DEMOGRAPHIC_FIELDS]
    if not specific_matched:
        return None

    if spec.slug in {"qtc_bazett", "qtc_fridericia"}:
        total_required = 2
        matched_required = (1 if "qt_interval" in matched_set else 0) + (
            1 if ("heart_rate" in matched_set or "rr_interval" in matched_set) else 0
        )
    else:
        required_fields = [f.name for f in spec.fields if not f.allow_not_mentioned]
        total_required = len(required_fields)
        matched_required = sum(1 for req_name in required_fields if req_name in matched_set)

    all_required_matched = (
        (total_required > 0 and matched_required == total_required)
        or (
            total_required == 0
            and len(spec.fields) > 0
            and len(matched_fields) == len(spec.fields)
        )
    )
    return CalculatorSuggestion(
        calculator_id=spec.slug,
        display_name=spec.display_name,
        matched_fields=tuple(matched_fields),
        matched_count=matched_required if total_required > 0 else len(matched_fields),
        total_required=total_required if total_required > 0 else len(spec.fields),
        all_required_matched=all_required_matched,
        specific_matched_count=len(specific_matched),
    )


def suggest_calculators(
    patient_note: str,
    *,
    limit: int = 3,
) -> tuple[list[CalculatorSuggestion], str | None]:
    """Return top-N deterministic calculator suggestions and optional unambiguous auto_select_id."""
    if not patient_note or not patient_note.strip():
        return [], None

    norm_note, _ = normalize_with_mapping(patient_note)
    numeric_analytes = _detect_numeric_analytes(norm_note)
    has_sex = _SEX_RE.search(norm_note) is not None
    bool_patterns = _compiled_bool_anchor_patterns()

    candidates: list[CalculatorSuggestion] = []
    for spec in CALCULATOR_SPECS:
        scored = _score_calculator(spec, norm_note, numeric_analytes, has_sex, bool_patterns)
        if scored is not None:
            candidates.append(scored)

    candidates.sort(
        key=lambda item: (
            1 if item.all_required_matched else 0,
            (item.matched_count / item.total_required) if item.total_required > 0 else 0.0,
            item.specific_matched_count,
            len(item.matched_fields),
            item.calculator_id,
        ),
        reverse=True,
    )

    top = candidates[: max(1, limit)]
    auto_select_id: str | None = None
    if top and top[0].all_required_matched:
        if len(top) == 1 or not top[1].all_required_matched:
            auto_select_id = top[0].calculator_id
        elif top[0].specific_matched_count > top[1].specific_matched_count:
            auto_select_id = top[0].calculator_id

    return top, auto_select_id


__all__ = ["CalculatorSuggestion", "suggest_calculators"]
