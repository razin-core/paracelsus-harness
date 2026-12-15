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


def _find_value_offset_in_quote(norm_quote: str, value: float | None) -> int:
    if value is None:
        return 0
    for match in NUMBER_RE.finditer(norm_quote):
        token = match.group(0).replace(",", "")
        try:
            num = float(token)
        except ValueError:
            continue
        if abs(num - value) <= 1e-6 * max(1.0, abs(value)):
            return match.start()
    return 0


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
    """Verify the nearest preceding analyte anchor matches target analyte_id.

    Prevents cross-analyte substitution on dense lab lines such as
    'BMP: Na 140 / K 4.2 / Cr 1.2 / Bilirubin 0.8' (citing 0.8 as creatinine fails
    because the nearest anchor before 0.8 is bilirubin, not creatinine).
    """
    if not analyte_id or analyte_id not in ANALYTE_ANCHOR_PATTERNS:
        return True

    norm_quote = norm_note[norm_start:norm_end]
    val_rel = _find_value_offset_in_quote(norm_quote, value)
    val_abs = norm_start + val_rel
    compatible = _COMPATIBLE_ANCHOR_GROUPS.get(analyte_id, frozenset({analyte_id}))

    # If raw_quote itself explicitly names a competing analyte before the value, reject immediately.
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
        if q_nearest_end >= 0:
            return bool(q_nearest_ids & compatible)

    # Self-identifying quote (e.g. "65yo", "5'10\"", "170 lb", "100 bpm", "1.2 mg/dL creatinine")
    # passes unless a competing anchor appeared inside quote_prefix above.
    for pat in ANALYTE_ANCHOR_PATTERNS[analyte_id]:
        if pat.search(norm_quote) is not None:
            return True
    for term in extra_anchors:
        if re.search(rf"\b{re.escape(term.casefold())}\b", norm_quote) is not None:
            return True
    self_unit_re = _SELF_ANCHORING_UNIT_RE.get(analyte_id)
    if self_unit_re is not None and self_unit_re.search(norm_quote) is not None:
        return True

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
        return bool(nearest_analytes & compatible)

    # Negative-conflict mode: when no competing known analyte anchor appears in quote_prefix
    # or left_ctx (e.g. tabular lab rows or long prose), do not false-reject.
    return True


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
