"""Gate 1 — Evidence-Span & Grounding Guard."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from paracelsus_harness.calculators.registry import CalculatorSpec, FieldPolicy
from paracelsus_harness.guards.units import (
    compute_guard_status,
    extract_compound_height_parts,
    get_unit_aliases,
    normalize_si_negative_exponents,
    normalize_unit_token,
)
from paracelsus_harness.models import (
    ClinicalFlag,
    GuardResult,
    GuardViolation,
    MissingCriterionPolicy,
    TemporalMode,
    VerifiedEvidenceSpan,
)

_QUOTE_APOSTROPHE_MAP: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u2032": "'",
    "\u00b4": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2033": '"',
    "\u00b5": "u",
    "\u03bc": "u",
}

_NUMBER_RE = re.compile(r"(?<!\d)[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?!\d)")
_AGE_CONSTRUCT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:-|\s)?\s*"
    r"(?:yo|y/o|y\.o\.|year-old|years-old|year old|years old|yr|yrs)\b"
    r"|\baged?\s+\d+(?:\.\d+)?\b)",
    re.IGNORECASE,
)
_UREA_WORD_RE = re.compile(r"\burea\b", re.IGNORECASE)

_TARGET_MARKERS: tuple[str, ...] = (
    "target height",
    "ideal body weight",
    "goal weight",
    "goal bp",
    "normal limit is",
)

_POST_TREATMENT_MARKERS: tuple[str, ...] = (
    "at discharge",
    "on discharge",
    "post-dialysis",
    "after treatment",
    "after fluid resuscitation",
)

_ARCHIVAL_MARKERS: tuple[str, ...] = (
    "prior admission",
    "last year",
)

_INVISIBLE_CHARS: frozenset[str] = frozenset({"\u00ad", "\u200b", "\u200c", "\u200d", "\ufeff"})

_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bno\s+"),
    re.compile(r"\bdenies\b"),
    re.compile(r"\bdenied\b"),
    re.compile(r"\bwithout\b"),
    re.compile(r"\bnegative for\b"),
    re.compile(r"\bruled out\b"),
    re.compile(r"\bfree of\b"),
    re.compile(r"\babsence of\b"),
    re.compile(r"\bunremarkable for\b"),
    re.compile(r"\bnever\b"),
    re.compile(r"\bnon-"),
)

_NEGATION_OVERRIDE_RE = re.compile(
    r"(?:\bbut\s+positive\s+for\b"
    r"|\bhowever\s*,?\s*(?:positive\s+for|has|with|history\s+of)\b"
    r"|\bexcept\s+for\b"
    r"|,\s*(?:with|history\s+of|pmh|past\s+medical\s+history|diagnosed\s+with|known|"
    r"significant\s+for|notable\s+for|positive\s+for|has)\b)",
    re.IGNORECASE,
)

_BENIGN_NO_PHRASE_RE = re.compile(
    r"^no\s+(?:acute|apparent)\s+distress\b|^no\s+distress\b",
    re.IGNORECASE,
)

_DOUBLE_NEGATION_PREFIX_RE = re.compile(r"(?:\bnot|n't)\s+$", re.IGNORECASE)

_POST_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwas\s+ruled\s+out\b"),
    re.compile(r"\bruled\s+out\b"),
    re.compile(r"\bis\s+negative\b"),
    re.compile(r"\bwas\s+negative\b"),
    re.compile(r"\bexcluded\b"),
    re.compile(r"\babsent\b"),
)

_FAMILY_HISTORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfamily history\b"),
    re.compile(r"\bfh:"),
    re.compile(r"\bmother\b"),
    re.compile(r"\bfather\b"),
    re.compile(r"\bparent\b"),
    re.compile(r"\bsibling\b"),
    re.compile(r"\bbrother\b"),
    re.compile(r"\bsister\b"),
    re.compile(r"\bmaternal\b"),
    re.compile(r"\bpaternal\b"),
)

_ANALYTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "creatinine": ("creatinine", "scr", "cr:", "cr ", "cr="),
    "calcium": ("calcium", "ca:", "ca ", "ca="),
    "albumin": ("albumin", "alb:", "alb ", "alb="),
    "bun": ("bun", "urea"),
    "bilirubin": ("bilirubin", "tbili", "bili"),
    "inr": ("inr",),
    "sodium": ("sodium", "na:", "na ", "na="),
    "chloride": ("chloride", "cl:", "cl ", "cl="),
    "bicarbonate": ("bicarbonate", "hco3", "bicarb", "co2"),
    "height": ("height", "ht:", "ht "),
    "weight": ("weight", "wt:", "wt "),
    "age": ("age", "yo", "year-old", "years old"),
    "heart_rate": ("heart rate", "pulse", "hr:", "hr ", "bpm"),
    "respiratory_rate": ("respiratory rate", "rr:", "rr ", "breaths"),
    "sbp": ("blood pressure", "bp:", "bp ", "sbp", "systolic"),
    "dbp": ("blood pressure", "bp:", "bp ", "dbp", "diastolic"),
}

_SENTENCE_BOUNDARY_CHARS = frozenset({".", ";", "!", "?", "\n"})


def normalize_with_mapping(text: str) -> tuple[str, list[int]]:
    """Normalize text for grounding and return (normalized_str, norm_to_orig_indices).

    Every index `i` in `normalized_str` maps via `norm_to_orig[i]` to the exact
    character offset in the original unnormalized `text`.
    """
    stage1_chars: list[str] = []
    stage1_orig: list[int] = []

    for orig_idx, ch in enumerate(text):
        if ch in _INVISIBLE_CHARS:
            continue
        pre_mapped = _QUOTE_APOSTROPHE_MAP.get(ch, ch)
        nfkc = unicodedata.normalize("NFKC", pre_mapped)
        for sub_ch in nfkc:
            mapped = _QUOTE_APOSTROPHE_MAP.get(sub_ch, sub_ch)
            for folded in mapped.casefold():
                stage1_chars.append(folded)
                stage1_orig.append(orig_idx)

    # Token normalization: mcmol -> umol, mcg -> ug preserving start/end orig offsets.
    stage2_chars: list[str] = []
    stage2_orig: list[int] = []
    s1_len = len(stage1_chars)
    i = 0
    while i < s1_len:
        if i + 5 <= s1_len and "".join(stage1_chars[i : i + 5]) == "mcmol":
            stage2_chars.extend(("u", "m", "o", "l"))
            stage2_orig.extend(
                (stage1_orig[i], stage1_orig[i + 2], stage1_orig[i + 3], stage1_orig[i + 4])
            )
            i += 5
        elif i + 3 <= s1_len and "".join(stage1_chars[i : i + 3]) == "mcg":
            stage2_chars.extend(("u", "g"))
            stage2_orig.extend((stage1_orig[i], stage1_orig[i + 2]))
            i += 3
        else:
            stage2_chars.append(stage1_chars[i])
            stage2_orig.append(stage1_orig[i])
            i += 1

    # Collapse whitespace runs into single " " and strip leading/trailing whitespace.
    out_chars: list[str] = []
    out_orig: list[int] = []
    in_ws = False
    for ch, orig_idx in zip(stage2_chars, stage2_orig, strict=True):
        if ch.isspace():
            if out_chars and not in_ws:
                out_chars.append(" ")
                out_orig.append(orig_idx)
                in_ws = True
        else:
            out_chars.append(ch)
            out_orig.append(orig_idx)
            in_ws = False

    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        out_orig.pop()

    return "".join(out_chars), out_orig


def normalize_for_grounding(text: str) -> str:
    """Canonical grounding normalization for Patient Note and raw quotes."""
    normalized, _ = normalize_with_mapping(text)
    return normalized


def _find_span(
    norm_note: str,
    norm_to_orig: list[int],
    raw_quote: str,
) -> tuple[int, int, int, int] | None:
    """Find normalized quote in norm_note; return (norm_start, norm_end, orig_start, orig_end)."""
    norm_quote = normalize_for_grounding(raw_quote)
    if not norm_quote:
        return None
    idx = norm_note.find(norm_quote)
    if idx == -1:
        return None
    norm_end = idx + len(norm_quote)
    orig_start = norm_to_orig[idx]
    orig_end = norm_to_orig[norm_end - 1] + 1
    return idx, norm_end, orig_start, orig_end


def _alias_in_quote(norm_quote: str, alias: str) -> bool:
    """Check if normalized unit alias appears in norm_quote without false letter substrings."""
    if not alias:
        return False
    escaped = re.escape(alias)
    prefix = r"(?<![a-z])" if alias[0].isalpha() else ""
    suffix = r"(?![a-z])" if alias[-1].isalpha() else ""
    return re.search(f"{prefix}{escaped}{suffix}", norm_quote) is not None


def _value_present_in_quote(norm_quote: str, value: float) -> bool:
    for match in _NUMBER_RE.finditer(norm_quote):
        token = match.group(0).replace(",", "")
        try:
            num = float(token)
        except ValueError:
            continue
        if abs(num - value) <= 1e-6 * max(1.0, abs(value)):
            return True
    return False


def _has_analyte_numeric_mention(text_slice: str, analyte_id: str | None) -> bool:
    if not analyte_id or not text_slice:
        return False
    keywords = _ANALYTE_KEYWORDS.get(analyte_id, (analyte_id,))
    for sentence in re.split(r"[.;!?\n]+", text_slice):
        for kw in keywords:
            start = 0
            while True:
                pos = sentence.find(kw, start)
                if pos == -1:
                    break
                window = sentence[max(0, pos - 20) : min(len(sentence), pos + len(kw) + 35)]
                if _NUMBER_RE.search(window):
                    return True
                start = pos + len(kw)
    return False


def _left_sentence_window(text: str, span_start: int, max_chars: int = 160) -> str:
    left_limit = max(0, span_start - max_chars)
    segment = text[left_limit:span_start]
    for i in range(len(segment) - 1, -1, -1):
        if segment[i] in _SENTENCE_BOUNDARY_CHARS:
            return segment[i + 1 :]
    return segment


def _right_sentence_window(text: str, span_end: int, max_chars: int = 40) -> str:
    right_limit = min(len(text), span_end + max_chars)
    segment = text[span_end:right_limit]
    for i, ch in enumerate(segment):
        if ch in _SENTENCE_BOUNDARY_CHARS:
            return segment[:i]
    return segment


def _has_negation_without_override(segment: str, *, norm_quote: str = "") -> bool:
    for pat in _NEGATION_PATTERNS:
        for match in pat.finditer(segment):
            matched_text = match.group(0)
            before = segment[: match.start()]
            after = segment[match.end() :]

            # Prefix "non-" negates only the directly attached term (e.g. "non-diabetic").
            if matched_text == "non-":
                if norm_quote:
                    quote_start = len(segment) - len(norm_quote)
                    between = segment[match.end() : quote_start]
                    if match.end() < quote_start and re.search(r"[\s,;]", between):
                        continue
                elif re.search(r"[\s,;]", after):
                    continue
                return True

            # Preserve double negation ("does not deny" / "has not denied").
            if matched_text in {"denies", "denied"} and _DOUBLE_NEGATION_PREFIX_RE.search(before):
                continue

            # Ignore routine exam phrase "no acute/apparent distress" before unrelated history.
            if matched_text.startswith("no") and _BENIGN_NO_PHRASE_RE.match(
                segment[match.start() :]
            ):
                if norm_quote and "distress" not in norm_quote:
                    continue

            if not _NEGATION_OVERRIDE_RE.search(after):
                return True
    return False


def _has_post_negation(right_window: str) -> bool:
    for pat in _POST_NEGATION_PATTERNS:
        match = pat.search(right_window)
        if match is not None:
            before = right_window[: match.start()]
            if not re.search(r"\b(?:but|however)\b", before):
                return True
    return False


def _has_family_history_marker(segment: str) -> bool:
    return any(pat.search(segment) is not None for pat in _FAMILY_HISTORY_PATTERNS)


def _extract_field_dict(raw_field: Any) -> dict[str, Any] | None:
    if isinstance(raw_field, Mapping):
        return dict(raw_field)
    if hasattr(raw_field, "model_dump"):
        dumped: dict[str, Any] = raw_field.model_dump()
        return dumped
    return None


def _flag_canonical_value(val: float | bool | str | None) -> float | str | None:
    if isinstance(val, bool):
        return str(val)
    return val


def _check_numeric_unit_in_quote(
    policy: FieldPolicy,
    norm_quote: str,
    raw_unit: str | None,
) -> bool:
    """Return True if extracted unit is grounded in norm_quote (or exempt)."""
    norm_unit = normalize_unit_token(raw_unit)
    quote_for_unit = normalize_si_negative_exponents(norm_quote)

    if policy.analyte_id == "height" and norm_unit == "ft_in":
        return extract_compound_height_parts(norm_quote) is not None

    if policy.analyte_id == "bun" and norm_unit == "mg/dl_urea":
        return _UREA_WORD_RE.search(quote_for_unit) is not None and _alias_in_quote(
            quote_for_unit, "mg/dl"
        )

    if policy.analyte_id == "inr" and norm_unit in {"", "dimensionless", "ratio", "1", "none"}:
        return True

    if policy.analyte_id == "age" and _AGE_CONSTRUCT_RE.search(norm_quote) is not None:
        return True

    if policy.analyte_id is None:
        return True

    aliases = get_unit_aliases(policy.analyte_id, raw_unit)
    if not aliases:
        # Unrecognized unit is caught deterministically by Gate 2.
        return True
    return any(_alias_in_quote(quote_for_unit, alias) for alias in aliases)


def _validate_numeric_field(
    policy: FieldPolicy,
    field_data: dict[str, Any],
    norm_note: str,
    norm_to_orig: list[int],
    temporal_mode: TemporalMode,
    normalized_params: dict[str, float | int | bool | str],
    verified_spans: list[VerifiedEvidenceSpan],
    violations: list[GuardViolation],
) -> None:
    status = field_data.get("status")
    raw_quote = field_data.get("raw_quote")
    raw_value = field_data.get("value")
    raw_unit = field_data.get("unit")

    if status == "conflicting":
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="conflicting_evidence",
                message=f"Conflicting evidence reported for '{policy.name}'.",
                extracted_value=raw_value,
                extracted_unit=raw_unit,
                raw_quote=raw_quote,
            )
        )
        return

    if status == "not_mentioned":
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="missing_required",
                message=f"Required numeric field '{policy.name}' is not mentioned in Patient Note.",
                extracted_value=raw_value,
                extracted_unit=raw_unit,
                raw_quote=raw_quote,
            )
        )
        return

    if status != "present" or not isinstance(raw_quote, str) or not raw_quote.strip():
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="quote_not_found",
                message=f"Field '{policy.name}' marked present without a non-empty raw_quote.",
                extracted_value=raw_value,
                extracted_unit=raw_unit,
                raw_quote=raw_quote if isinstance(raw_quote, str) else None,
            )
        )
        return

    span = _find_span(norm_note, norm_to_orig, raw_quote)
    if span is None:
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="quote_not_found",
                message=f"raw_quote for '{policy.name}' was not found verbatim in Patient Note.",
                extracted_value=raw_value,
                extracted_unit=raw_unit,
                raw_quote=raw_quote,
            )
        )
        return

    norm_start, norm_end, orig_start, orig_end = span
    norm_quote = norm_note[norm_start:norm_end]
    verified_spans.append(
        VerifiedEvidenceSpan(
            field_name=policy.name,
            raw_quote=raw_quote,
            start_offset=orig_start,
            end_offset=orig_end,
        )
    )

    norm_unit = normalize_unit_token(raw_unit)
    is_compound_height = policy.analyte_id == "height" and norm_unit == "ft_in"

    if is_compound_height:
        if extract_compound_height_parts(raw_quote) is None:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=(
                        f"Compound height quote for '{policy.name}' must contain both "
                        "feet and inches."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return
    else:
        if (
            raw_value is None
            or isinstance(raw_value, bool)
            or not isinstance(raw_value, (int, float))
            or not _value_present_in_quote(norm_quote, float(raw_value))
        ):
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=f"Extracted numeric value {raw_value!r} not found in raw_quote.",
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return

        if not _check_numeric_unit_in_quote(policy, norm_quote, raw_unit):
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="unit_not_in_quote",
                    message=(
                        f"Extracted unit {raw_unit!r} for '{policy.name}' is not supported by "
                        "raw_quote."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return

    target_window = norm_note[max(0, norm_start - 40) : min(len(norm_note), norm_end + 40)]
    if any(marker in target_window for marker in _TARGET_MARKERS):
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="non_patient_target_value",
                message=(
                    f"Quote for '{policy.name}' refers to a target/ideal/normal-limit value "
                    "rather than a patient measurement."
                ),
                extracted_value=raw_value,
                extracted_unit=raw_unit,
                raw_quote=raw_quote,
            )
        )
        return

    temporal_window = norm_note[max(0, norm_start - 30) : min(len(norm_note), norm_end + 30)]
    if temporal_mode == "admission_baseline":
        if any(m in temporal_window for m in _POST_TREATMENT_MARKERS):
            if _has_analyte_numeric_mention(norm_note[:norm_start], policy.analyte_id):
                violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name=policy.name,
                        code="temporal_mismatch",
                        message=(
                            f"Post-treatment/discharge value extracted for '{policy.name}' "
                            "under admission_baseline mode while earlier baseline exists."
                        ),
                        extracted_value=raw_value,
                        extracted_unit=raw_unit,
                        raw_quote=raw_quote,
                    )
                )
                return
    elif temporal_mode == "latest_current":
        if any(m in temporal_window for m in _ARCHIVAL_MARKERS):
            if _has_analyte_numeric_mention(norm_note[norm_end:], policy.analyte_id):
                violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name=policy.name,
                        code="temporal_mismatch",
                        message=(
                            f"Archival value extracted for '{policy.name}' under latest_current "
                            "mode while a more recent value exists."
                        ),
                        extracted_value=raw_value,
                        extracted_unit=raw_unit,
                        raw_quote=raw_quote,
                    )
                )
                return

    if not is_compound_height and isinstance(raw_value, (int, float)):
        normalized_params[policy.name] = float(raw_value)


def _validate_criterion_or_judgment(
    policy: FieldPolicy,
    field_data: dict[str, Any],
    norm_note: str,
    norm_to_orig: list[int],
    missing_criterion_policy: MissingCriterionPolicy,
    normalized_params: dict[str, float | int | bool | str],
    verified_spans: list[VerifiedEvidenceSpan],
    unmentioned_fields: list[str],
    violations: list[GuardViolation],
    clinical_flags: list[ClinicalFlag],
) -> None:
    status = field_data.get("status")
    raw_value = field_data.get("value")
    is_judgment = policy.field_kind == "clinical_judgment"

    quotes: list[str] = []
    if is_judgment:
        raw_quotes = field_data.get("raw_quotes")
        if isinstance(raw_quotes, list):
            quotes = [q for q in raw_quotes if isinstance(q, str) and q.strip()]
    else:
        raw_quote = field_data.get("raw_quote")
        if isinstance(raw_quote, str) and raw_quote.strip():
            quotes = [raw_quote]

    first_quote = quotes[0] if quotes else None

    if status == "conflicting":
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="conflicting_evidence",
                message=f"Conflicting clinical evidence reported for '{policy.name}'.",
                extracted_value=raw_value,
                raw_quote=first_quote,
            )
        )
        return

    if status == "not_mentioned":
        if not policy.allow_not_mentioned:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="missing_required",
                    message=f"Required field '{policy.name}' is not mentioned in Patient Note.",
                    extracted_value=raw_value,
                    raw_quote=first_quote,
                )
            )
            return

        if quotes:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="quote_not_found",
                    message=(
                        f"Field '{policy.name}' has status='not_mentioned' and must have "
                        "null raw_quote / empty raw_quotes."
                    ),
                    extracted_value=raw_value,
                    raw_quote=first_quote,
                )
            )
            return

        unmentioned_fields.append(policy.name)
        if missing_criterion_policy == "benchmark_zero_fill":
            if policy.default_value is not None:
                normalized_params[policy.name] = policy.default_value
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id or policy.name,
                    flag_code="documented_assumption",
                    canonical_value=_flag_canonical_value(policy.default_value),
                    severity="warning",
                )
            )
            return

        if policy.strict_abstain_if_missing:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="incomplete_criteria_strict",
                    message=(
                        f"Critical criterion '{policy.name}' is not mentioned under "
                        "strict_clinical policy."
                    ),
                    extracted_value=raw_value,
                )
            )
            return

        if policy.default_value is not None:
            normalized_params[policy.name] = policy.default_value
        clinical_flags.append(
            ClinicalFlag(
                field_name=policy.name,
                analyte_id=policy.analyte_id or policy.name,
                flag_code="incomplete_score_unmentioned_criteria",
                canonical_value=_flag_canonical_value(policy.default_value),
                severity="warning",
            )
        )
        return

    if status not in {"present", "absent"} or not quotes:
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="quote_not_found",
                message=f"Field '{policy.name}' with status={status!r} requires verbatim quote(s).",
                extracted_value=raw_value,
                raw_quote=first_quote,
            )
        )
        return

    found_spans: list[tuple[int, int, int, int, str]] = []
    for q in quotes:
        span = _find_span(norm_note, norm_to_orig, q)
        if span is None:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="quote_not_found",
                    message=f"Quote for '{policy.name}' was not found verbatim in Patient Note.",
                    extracted_value=raw_value,
                    raw_quote=q,
                )
            )
            return
        found_spans.append((*span, q))

    for _, _, orig_start, orig_end, q in found_spans:
        verified_spans.append(
            VerifiedEvidenceSpan(
                field_name=policy.name,
                raw_quote=q,
                start_offset=orig_start,
                end_offset=orig_end,
            )
        )

    if status == "absent":
        if policy.value_type == "bool":
            normalized_params[policy.name] = False
            return
        if (
            policy.value_type == "enum"
            and policy.enum_values is not None
            and isinstance(raw_value, str)
            and raw_value in policy.enum_values
        ):
            normalized_params[policy.name] = raw_value
            return
        if policy.default_value is not None:
            normalized_params[policy.name] = policy.default_value
            return
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="missing_required",
                message=f"Field '{policy.name}' marked absent without a valid value.",
                extracted_value=raw_value,
                raw_quote=first_quote,
            )
        )
        return

    # status == "present"
    for norm_start, norm_end, _, _, q in found_spans:
        norm_quote = norm_note[norm_start:norm_end]
        left_window = _left_sentence_window(norm_note, norm_start, max_chars=160)
        right_window = _right_sentence_window(norm_note, norm_end, max_chars=40)
        combined = f"{left_window}{norm_quote}"
        family_left = _left_sentence_window(norm_note, norm_start, max_chars=35)
        family_combined = f"{family_left}{norm_quote}"

        if policy.value_type == "bool" and raw_value is True:
            negated = _has_negation_without_override(
                combined, norm_quote=norm_quote
            ) or _has_post_negation(right_window)
            if negated:
                violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name=policy.name,
                        code="negated_criterion_marked_true",
                        message=(
                            f"Criterion '{policy.name}' marked True despite negation marker "
                            "in quote or surrounding sentence context."
                        ),
                        extracted_value=raw_value,
                        raw_quote=q,
                    )
                )
                return

        if not policy.allow_family_history and raw_value is not False:
            if _has_family_history_marker(family_combined):
                violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name=policy.name,
                        code="family_history_disallowed",
                        message=(
                            f"Family history quote is not allowed for patient criterion "
                            f"'{policy.name}'."
                        ),
                        extracted_value=raw_value,
                        raw_quote=q,
                    )
                )
                return

    if policy.value_type == "bool":
        if not isinstance(raw_value, bool):
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=f"Boolean field '{policy.name}' requires True/False value.",
                    extracted_value=raw_value,
                    raw_quote=first_quote,
                )
            )
            return
        normalized_params[policy.name] = raw_value
        return

    if policy.value_type == "enum":
        if (
            not isinstance(raw_value, str)
            or policy.enum_values is None
            or raw_value not in policy.enum_values
        ):
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=(
                        f"Invalid enum value {raw_value!r} for '{policy.name}'; "
                        f"expected one of {policy.enum_values}."
                    ),
                    extracted_value=raw_value,
                    raw_quote=first_quote,
                )
            )
            return
        normalized_params[policy.name] = raw_value


def run_grounding_guard(
    spec: CalculatorSpec,
    patient_note: str,
    raw_parameters: Mapping[str, Any],
    *,
    temporal_mode: TemporalMode = "admission_baseline",
    missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
) -> GuardResult:
    """Run Gate 1 (Evidence-Span & Grounding Guard) over extracted calculator parameters."""
    norm_note, norm_to_orig = normalize_with_mapping(patient_note)
    normalized_params: dict[str, float | int | bool | str] = {}
    verified_spans: list[VerifiedEvidenceSpan] = []
    unmentioned_fields: list[str] = []
    violations: list[GuardViolation] = []
    clinical_flags: list[ClinicalFlag] = []

    for policy in spec.fields:
        field_data = _extract_field_dict(raw_parameters.get(policy.name))
        if field_data is None:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="missing_required",
                    message=f"Parameter '{policy.name}' is missing from extracted payload.",
                )
            )
            continue

        if policy.field_kind == "numeric_measurement":
            _validate_numeric_field(
                policy,
                field_data,
                norm_note,
                norm_to_orig,
                temporal_mode,
                normalized_params,
                verified_spans,
                violations,
            )
        else:
            _validate_criterion_or_judgment(
                policy,
                field_data,
                norm_note,
                norm_to_orig,
                missing_criterion_policy,
                normalized_params,
                verified_spans,
                unmentioned_fields,
                violations,
                clinical_flags,
            )

    status, passed = compute_guard_status(violations, bool(clinical_flags))
    return GuardResult(
        status=status,
        passed=passed,
        normalized_params=normalized_params,
        verified_spans=verified_spans,
        unmentioned_fields=unmentioned_fields,
        violations=violations,
        clinical_flags=clinical_flags,
    )
