"""Deterministic analyte-anchor verification and numeric mention lookup for Gate 1."""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence

from paracelsus_harness.calculators.registry import DOMAIN_MODULES
from paracelsus_harness.guards.negation import left_sentence_window

NUMBER_RE = re.compile(
    r"(?<!\d)[+-]?\d+(?:(?:,\d{3})+(?:\.\d+)?|,\d{1,2}(?!\d)|(?:\.\d+)?)(?!\d)"
)


def parse_grounded_number(token: str) -> float:
    """Parse a matched number, supporting decimal comma (36,6) and thousands (1,200)."""
    if "," in token and "." not in token:
        if re.fullmatch(r"[+-]?\d+,\d{1,2}", token):
            return float(token.replace(",", "."))
        return float(token.replace(",", ""))
    return float(token.replace(",", ""))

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

# Declarative specific-beats-general pairs (R-12 / S-09):
# e.g. "urine creatinine" beats "creatinine" and "urine sodium" beats "sodium" at the same end.
SPECIFIC_ANCHOR_PAIRS: tuple[dict[str, str], ...] = (
    {"general": "creatinine", "specific": "urine_creatinine"},
    {"general": "sodium", "specific": "urine_sodium"},
    {"general": "total_cholesterol", "specific": "hdl_cholesterol"},
)

# Slash-paired and conjunctive lab shorthand (e.g. "BUN/Cr 28/1.8", "Na/K 138/4.2",
# "serum creatinine and BUN levels were elevated at 7.51 mg/dL and 55.2 mg/dL, respectively"):
# when the nearest preceding anchor is a paired construct, both members match.
_SLASH_PAIR_ANCHORS: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (
        re.compile(
            r"\b(?:(?:blood\s+)?urea\s+nitrogen|bun)\s*(?:/|and)\s*(?:serum\s+)?(?:s?cr|cre|creatinine)\b"
            r"|\b(?:serum\s+)?(?:s?cr|cre|creatinine)\s*(?:/|and)\s*(?:(?:blood\s+)?urea\s+nitrogen|bun)\b"
        ),
        frozenset({"bun", "creatinine"}),
    ),
    (
        re.compile(r"\b(?:na\+?|sodium)\s*/\s*(?:k\+?|potassium)\b"),
        frozenset({"sodium", "potassium"}),
    ),
)


def _resolve_nearest_preceding_anchors(
    text: str,
    analyte_id: str,
    extra_anchors: tuple[str, ...],
) -> tuple[int, set[str]]:
    """Find analyte anchor(s) ending closest to the end of text, preferring longest match (S-09)."""
    best_end = -1
    best_len = -1
    best_ids: set[str] = set()

    for cand_id, patterns in ANALYTE_ANCHOR_PATTERNS.items():
        for pat in patterns:
            for match in pat.finditer(text):
                m_end = match.end()
                m_len = m_end - match.start()
                if m_end > best_end or (m_end == best_end and m_len > best_len):
                    best_end = m_end
                    best_len = m_len
                    best_ids = {cand_id}
                elif m_end == best_end and m_len == best_len:
                    best_ids.add(cand_id)

    for term in extra_anchors:
        pat = re.compile(rf"\b{re.escape(term.casefold())}\b")
        for match in pat.finditer(text):
            m_end = match.end()
            m_len = m_end - match.start()
            if m_end > best_end or (m_end == best_end and m_len > best_len):
                best_end = m_end
                best_len = m_len
                best_ids = {analyte_id}
            elif m_end == best_end and m_len == best_len:
                best_ids.add(analyte_id)

    # Slash-pair lab shorthand (e.g. "BUN/Cr 28/1.8", "Na/K 138/4.2"):
    # if a slash pair ends at best_end (or further right), include all members of the pair.
    for pair_re, pair_analytes in _SLASH_PAIR_ANCHORS:
        for match in pair_re.finditer(text):
            if match.end() >= best_end:
                if match.end() > best_end:
                    best_end = match.end()
                    best_ids = set(pair_analytes)
                else:
                    best_ids.update(pair_analytes)

    # Apply declarative specific-beats-general pruning if both survived at identical end
    for pair in SPECIFIC_ANCHOR_PAIRS:
        if pair["specific"] in best_ids and pair["general"] in best_ids:
            best_ids.discard(pair["general"])

    return best_end, best_ids

# Self-identifying anthropometric/age unit markers inside raw_quote when no competing anchor exists.
_SELF_ANCHORING_UNIT_RE: dict[str, re.Pattern[str]] = {
    "weight": re.compile(r"\b(?:kg|kgs|kilograms?|lbs?|pounds?|кг)\b"),
    "height": re.compile(
        r"(?:\b(?:cm|centimeters?|centimetres?|meters?|metres?|ft|feet|inches?|см)\b"
        r"|(?<=\d)\s*[mм]\b"
        r"|\d+\s*'\s*\d+)"
    ),
    "age": re.compile(
        r"(?:\b|\d)(?:yo|y/o|y\.o\.|year-?old|years?\s+old|yrs?|years?|months?|"
        r"лет|года?|років|роки|рік|р\.|мес|міс)(?![^\W\d_])"
    ),
    "heart_rate": re.compile(
        r"\b(?:bpm|beats\s*(?:/|per)\s*min(?:ute)?|уд/мин|уд/хв)\b"
    ),
    "respiratory_rate": re.compile(
        r"(?:\b(?:breaths\s*(?:/|per)\s*min(?:ute)?)\b|(?:\s|/)(?:мин|хв)\b)"
    ),
    "sbp": re.compile(r"\b(?:mm\s*hg|mmhg|мм\.?\s*рт\.?\s*ст\.?)\b"),
    "dbp": re.compile(r"\b(?:mm\s*hg|mmhg|мм\.?\s*рт\.?\s*ст\.?)\b"),
    "temperature": re.compile(
        r"(?:°\s*[cfс]|(?<=\d)\s*°\s*[cfс]|\bdeg[cf]\b)"
    ),
}


def _find_value_span_in_quote(norm_quote: str, value: float | None) -> tuple[int, int]:
    if value is None:
        return (0, 0)
    for match in NUMBER_RE.finditer(norm_quote):
        try:
            num = parse_grounded_number(match.group(0))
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

    # 1. Check quote_prefix (text inside raw_quote before the number; longest-match wins, S-09)
    quote_prefix = norm_quote[:val_rel]
    if quote_prefix:
        q_nearest_end, q_nearest_ids = _resolve_nearest_preceding_anchors(
            quote_prefix, analyte_id, extra_anchors
        )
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
        s_best_len = -1
        s_first_ids: set[str] = set()
        for cand_id, patterns in ANALYTE_ANCHOR_PATTERNS.items():
            for pat in patterns:
                s_match = pat.search(bounded_suffix)
                if s_match is not None:
                    s_len = s_match.end() - s_match.start()
                    if (
                        s_first_start is None
                        or s_match.start() < s_first_start
                        or (s_match.start() == s_first_start and s_len > s_best_len)
                    ):
                        s_first_start = s_match.start()
                        s_best_len = s_len
                        s_first_ids = {cand_id}
                    elif s_match.start() == s_first_start and s_len == s_best_len:
                        s_first_ids.add(cand_id)
        for term in extra_anchors:
            t_match = re.search(rf"\b{re.escape(term.casefold())}\b", bounded_suffix)
            if t_match is not None:
                t_len = t_match.end() - t_match.start()
                if (
                    s_first_start is None
                    or t_match.start() < s_first_start
                    or (t_match.start() == s_first_start and t_len > s_best_len)
                ):
                    s_first_start = t_match.start()
                    s_best_len = t_len
                    s_first_ids = {analyte_id}
                elif t_match.start() == s_first_start and t_len == s_best_len:
                    s_first_ids.add(analyte_id)
        for pair in SPECIFIC_ANCHOR_PAIRS:
            if pair["specific"] in s_first_ids and pair["general"] in s_first_ids:
                s_first_ids.discard(pair["general"])
        if s_first_start is not None:
            return (bool(s_first_ids & compatible), False)

    # 3. Self-identifying unit inside raw_quote (e.g. "65yo", "5'10\"", "170 lb", "100 bpm")
    self_unit_re = _SELF_ANCHORING_UNIT_RE.get(analyte_id)
    if self_unit_re is not None and self_unit_re.search(norm_quote) is not None:
        return (True, False)

    # 4. Left sentence window before the value in norm_note (longest-match wins, S-09)
    left_ctx = left_sentence_window(norm_note, val_abs, max_chars=left_window_chars)
    nearest_end, nearest_analytes = _resolve_nearest_preceding_anchors(
        left_ctx, analyte_id, extra_anchors
    )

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


@functools.lru_cache(maxsize=1024)
def _compile_boolean_anchor_pattern(term: str) -> re.Pattern[str]:
    """Compile a Unicode-boundary-safe regex for a boolean anchor ('*' stem suffix)."""
    norm = term.strip().casefold()
    if norm.endswith("*"):
        stem = norm[:-1]
        return re.compile(rf"(?<![^\W_]){re.escape(stem)}\w*(?![^\W_])")
    return re.compile(rf"(?<![^\W_]){re.escape(norm)}(?![^\W_])")


def match_boolean_anchor(ctx: str, anchor_terms: Sequence[str]) -> bool:
    """Return True if any anchor term matches ctx with strict word boundaries."""
    if not ctx or not anchor_terms:
        return False
    lowered = ctx.casefold()
    return any(
        _compile_boolean_anchor_pattern(term).search(lowered) is not None
        for term in anchor_terms
        if term and term.strip()
    )
