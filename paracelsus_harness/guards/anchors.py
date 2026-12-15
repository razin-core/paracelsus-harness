"""Deterministic analyte-anchor verification and numeric mention lookup for Gate 1."""

from __future__ import annotations

import re

from paracelsus_harness.calculators.registry import DOMAIN_MODULES
from paracelsus_harness.guards.negation import left_sentence_window

NUMBER_RE = re.compile(r"(?<!\d)[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?!\d)")

# Non-target common lab neighbors used strictly to detect cross-analyte mismatch
# on dense lab panels like "BMP: Na 140 / K 4.2 / Cr 1.2 / Bilirubin 0.8".
_NON_TARGET_LAB_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "potassium": (
        re.compile(r"\bpotassium\b"),
        re.compile(r"\bk\+?(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "glucose": (
        re.compile(r"\bglucose\b"),
        re.compile(r"\bblood\s+sugar\b"),
    ),
    "hemoglobin": (
        re.compile(r"\bhemoglobin\b"),
        re.compile(r"\bhgb\b"),
    ),
    "platelets": (
        re.compile(r"\bplatelets?\b"),
        re.compile(r"\bplt\b(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "wbc": (
        re.compile(r"\bwbc\b"),
        re.compile(r"\bwhite\s+blood\s+cell"),
    ),
}


def _assemble_analyte_anchors() -> dict[str, tuple[re.Pattern[str], ...]]:
    merged: dict[str, tuple[re.Pattern[str], ...]] = {}
    for mod in DOMAIN_MODULES:
        for analyte_id, patterns in mod.DOMAIN_ANALYTE_ANCHORS.items():
            if analyte_id in merged:
                merged[analyte_id] = merged[analyte_id] + patterns
            else:
                merged[analyte_id] = patterns
        for entry in mod.DOMAIN_CALCULATORS:
            for analyte_id, patterns in entry.analyte_anchors.items():
                if analyte_id in merged:
                    merged[analyte_id] = merged[analyte_id] + patterns
                else:
                    merged[analyte_id] = patterns
    for analyte_id, patterns in _NON_TARGET_LAB_ANCHORS.items():
        if analyte_id not in merged:
            merged[analyte_id] = patterns
    return merged


ANALYTE_ANCHOR_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = _assemble_analyte_anchors()

# Shared BP anchors are valid for both sbp and dbp.
_COMPATIBLE_ANCHOR_GROUPS: dict[str, frozenset[str]] = {
    "sbp": frozenset({"sbp", "dbp"}),
    "dbp": frozenset({"dbp", "sbp"}),
}

# Self-identifying anthropometric/age unit markers inside raw_quote when no competing anchor exists.
_SELF_ANCHORING_UNIT_RE: dict[str, re.Pattern[str]] = {
    "weight": re.compile(r"\b(?:kg|kgs|kilograms?|lbs?|pounds?)\b"),
    "height": re.compile(
        r"(?:\b(?:cm|centimeters?|centimetres?|meters?|metres?|ft|feet|inches?)\b"
        r"|(?<=\d)\s*m\b"
        r"|\d+\s*'\s*\d+)"
    ),
    "age": re.compile(r"(?:\b|\d)(?:yo|y/o|y\.o\.|year-?old|years?\s+old|yrs?|years?|months?)\b"),
    "heart_rate": re.compile(r"\b(?:bpm|beats\s*(?:/|per)\s*min(?:ute)?)\b"),
    "respiratory_rate": re.compile(r"\b(?:breaths\s*(?:/|per)\s*min(?:ute)?)\b"),
    "sbp": re.compile(r"\b(?:mm\s*hg|mmhg)\b"),
    "dbp": re.compile(r"\b(?:mm\s*hg|mmhg)\b"),
}


def _find_value_span_in_quote(norm_quote: str, value: float | None) -> tuple[int, int]:
    if value is None:
        return (0, 0)
    for match in NUMBER_RE.finditer(norm_quote):
        token = match.group(0).replace(",", "")
        try:
            num = float(token)
        except ValueError:
            continue
        if abs(num - value) <= 1e-6 * max(1.0, abs(value)):
            return (match.start(), match.end())
    return (0, 0)


def check_analyte_anchor_detail(
    norm_note: str,
    norm_start: int,
    norm_end: int,
    analyte_id: str | None,
    value: float | None,
    *,
    extra_anchors: tuple[str, ...] = (),
    left_window_chars: int = 60,
) -> tuple[bool, bool]:
    """Return ``(passed, is_vacuous)`` for nearest-preceding analyte-anchor check (S-03).

    - Rejects cross-analyte substitution on dense lab lines such as
      ``'BMP: Na 140 / K 4.2 / Cr 1.2 / Bilirubin 0.8'``.
    - Does NOT accept an anchor appearing *after* the value across another number or
      competing analyte (e.g. ``'0.8 mg/dL bilirubin, creatinine 1.2 mg/dL'`` when
      citing ``0.8`` as creatinine).
    - ``is_vacuous=True`` when no known analyte anchor was found anywhere in the quote
      or left window (negative-conflict fallback).
    """
    if not analyte_id or analyte_id not in ANALYTE_ANCHOR_PATTERNS:
        return (True, True)

    norm_quote = norm_note[norm_start:norm_end]
    val_rel, val_end = _find_value_span_in_quote(norm_quote, value)
    val_abs = norm_start + val_rel
    compatible = _COMPATIBLE_ANCHOR_GROUPS.get(analyte_id, frozenset({analyte_id}))

    # 1. Check quote_prefix (text inside raw_quote before the number)
    quote_prefix = norm_quote[:val_rel]
    if quote_prefix:
        q_nearest_end = -1
        q_nearest_ids: set[str] = set()
        for cand_id, patterns in ANALYTE_ANCHOR_PATTERNS.items():
            for pat in patterns:
                for match in pat.finditer(quote_prefix):
                    if match.end() > q_nearest_end:
                        q_nearest_end = match.end()
                        q_nearest_ids = {cand_id}
                    elif match.end() == q_nearest_end:
                        q_nearest_ids.add(cand_id)
        for term in extra_anchors:
            pat = re.compile(rf"\b{re.escape(term.casefold())}\b")
            for match in pat.finditer(quote_prefix):
                if match.end() > q_nearest_end:
                    q_nearest_end = match.end()
                    q_nearest_ids = {analyte_id}
                elif match.end() == q_nearest_end:
                    q_nearest_ids.add(analyte_id)
        if q_nearest_end >= 0:
            return (bool(q_nearest_ids & compatible), False)

    # 2. Check quote_suffix (text after the number, strictly BEFORE any next number or clause break)
    quote_suffix = norm_quote[val_end:]
    if quote_suffix:
        next_num = NUMBER_RE.search(quote_suffix)
        bounded_suffix = quote_suffix[: next_num.start()] if next_num is not None else quote_suffix
        # Also stop at comma/semicolon clause boundaries to avoid stealing next lab's label
        bounded_suffix = re.split(r"[,;]", bounded_suffix, maxsplit=1)[0]
        s_first_start: int | None = None
        s_first_ids: set[str] = set()
        for cand_id, patterns in ANALYTE_ANCHOR_PATTERNS.items():
            for pat in patterns:
                s_match = pat.search(bounded_suffix)
                if s_match is not None:
                    if s_first_start is None or s_match.start() < s_first_start:
                        s_first_start = s_match.start()
                        s_first_ids = {cand_id}
                    elif s_match.start() == s_first_start:
                        s_first_ids.add(cand_id)
        for term in extra_anchors:
            t_match = re.search(rf"\b{re.escape(term.casefold())}\b", bounded_suffix)
            if t_match is not None:
                if s_first_start is None or t_match.start() < s_first_start:
                    s_first_start = t_match.start()
                    s_first_ids = {analyte_id}
                elif t_match.start() == s_first_start:
                    s_first_ids.add(analyte_id)
        if s_first_start is not None:
            return (bool(s_first_ids & compatible), False)

    # 3. Self-identifying unit inside raw_quote (e.g. "65yo", "5'10\"", "170 lb", "100 bpm")
    self_unit_re = _SELF_ANCHORING_UNIT_RE.get(analyte_id)
    if self_unit_re is not None and self_unit_re.search(norm_quote) is not None:
        return (True, False)

    # 4. Left sentence window before the value in norm_note
    left_ctx = left_sentence_window(norm_note, val_abs, max_chars=left_window_chars)

    nearest_end = -1
    nearest_analytes: set[str] = set()

    for cand_id, patterns in ANALYTE_ANCHOR_PATTERNS.items():
        for pat in patterns:
            for match in pat.finditer(left_ctx):
                if match.end() > nearest_end:
                    nearest_end = match.end()
                    nearest_analytes = {cand_id}
                elif match.end() == nearest_end:
                    nearest_analytes.add(cand_id)

    for term in extra_anchors:
        pat = re.compile(rf"\b{re.escape(term.casefold())}\b")
        for match in pat.finditer(left_ctx):
            if match.end() > nearest_end:
                nearest_end = match.end()
                nearest_analytes = {analyte_id}
            elif match.end() == nearest_end:
                nearest_analytes.add(analyte_id)

    if nearest_end >= 0:
        return (bool(nearest_analytes & compatible), False)

    # Negative-conflict fallback: no known analyte anchor found -> pass vacuously
    return (True, True)


def check_analyte_anchor(
    norm_note: str,
    norm_start: int,
    norm_end: int,
    analyte_id: str | None,
    value: float | None,
    *,
    extra_anchors: tuple[str, ...] = (),
    left_window_chars: int = 60,
) -> bool:
    """Verify the nearest preceding analyte anchor matches target analyte_id."""
    passed, _vacuous = check_analyte_anchor_detail(
        norm_note,
        norm_start,
        norm_end,
        analyte_id,
        value,
        extra_anchors=extra_anchors,
        left_window_chars=left_window_chars,
    )
    return passed


def has_analyte_numeric_mention(text_slice: str, analyte_id: str | None) -> bool:
    """Return True if text_slice contains a numeric mention associated with analyte_id."""
    if not analyte_id or not text_slice:
        return False
    patterns = ANALYTE_ANCHOR_PATTERNS.get(analyte_id)
    if not patterns:
        return False
    for sentence in re.split(r"[.;!?\n]+", text_slice):
        for pat in patterns:
            for match in pat.finditer(sentence):
                window = sentence[
                    max(0, match.start() - 20) : min(len(sentence), match.end() + 35)
                ]
                if NUMBER_RE.search(window):
                    return True
    return False
