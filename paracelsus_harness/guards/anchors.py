"""Deterministic analyte-anchor verification and numeric mention lookup for Gate 1."""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence

from paracelsus_harness.calculators.registry import DOMAIN_MODULES
from paracelsus_harness.guards.negation import left_sentence_window

NUMBER_RE = re.compile(
    r"(?<!\d)[+-]?(?:0,\d+|\d+(?:(?:,\d{3})+(?:\.\d+)?|,\d{1,2}(?!\d)|(?:\.\d+)?))(?!\d)"
)
SPACE_THOUSANDS_RE = re.compile(r"(?<!\d)[+-]?\d{1,3}(?:[ \u00a0]\d{3})+(?!\d)")
_SINGLE_DIGIT_3DEC_COMMA_RE = re.compile(r"^[+-]?\d,\d{3}$")
_CELL_COUNT_MICRO_UNIT_RE = re.compile(
    r"(?:/\s*(?:u?l|mm\^?3|мкл)(?![a-zа-яёіїєґ])|cells/u?l)",
    re.IGNORECASE,
)
_CELL_COUNT_ANALYTES: frozenset[str] = frozenset({"platelets", "wbc", "rbc"})


def parse_grounded_number(token: str, *, cyrillic_context: bool = False) -> float:
    """Parse a matched number, supporting decimal comma (36,6 / 0,450) and thousands (1,200)."""
    if "," in token and "." not in token:
        if re.fullmatch(r"[+-]?0,\d+", token):
            return float(token.replace(",", "."))
        if re.fullmatch(r"[+-]?\d+,\d{1,2}", token):
            return float(token.replace(",", "."))
        if cyrillic_context and re.fullmatch(r"[+-]?[1-9]\d{0,2},\d{3}", token):
            return float(token.replace(",", "."))
        return float(token.replace(",", ""))
    return float(token.replace(",", ""))


def candidate_grounded_numbers(
    token: str,
    *,
    norm_quote: str = "",
    analyte_id: str | None = None,
    raw_unit: str | None = None,
) -> list[float]:
    """Return valid numeric interpretations of token (guards against 1000x comma traps, P1-14)."""
    has_cyrillic = re.search(r"[а-яіїєґё]", norm_quote) is not None
    is_micro_cell = (
        _CELL_COUNT_MICRO_UNIT_RE.search(norm_quote) is not None
        or _CELL_COUNT_MICRO_UNIT_RE.search(raw_unit or "") is not None
    )
    vals: list[float] = []
    try:
        vals.append(parse_grounded_number(token, cyrillic_context=False))
    except ValueError:
        pass
    if "," in token and "." not in token:
        if _SINGLE_DIGIT_3DEC_COMMA_RE.fullmatch(token):
            is_round_thousand = token.endswith(",000")
            disallow_decimal = is_micro_cell or (
                is_round_thousand and analyte_id in _CELL_COUNT_ANALYTES
            )
            if not disallow_decimal:
                dec_val = float(token.replace(",", "."))
                if dec_val not in vals:
                    vals.append(dec_val)
        elif has_cyrillic and not is_micro_cell and re.fullmatch(r"[+-]?[1-9]\d{0,2},\d{3}", token):
            is_round_thousand = token.endswith(",000")
            if not (is_round_thousand and analyte_id in _CELL_COUNT_ANALYTES):
                # Only 1-digit decimals are allowed for 3-decimal commas per P1-14
                pass
    return vals

# Non-target common lab neighbors used strictly to detect cross-analyte mismatch
# on dense lab panels like "BMP: Na 140 / K 4.2 / Cr 1.2 / Bilirubin 0.8".
_NON_TARGET_LAB_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "potassium": (
        re.compile(r"\bpotassium\b"),
        re.compile(r"\bk\+?(?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\bкал[іи][йюя]\b"),
        re.compile(r"\bк\+?(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "glucose": (
        re.compile(r"\bglucose\b"),
        re.compile(r"\bblood\s+sugar\b"),
        re.compile(r"\bглюкоз\w*\b"),
        re.compile(r"\b(?:цукор|сахар)\s+(?:крові|крови)\b"),
    ),
    "hemoglobin": (
        re.compile(r"\bhemoglobin\b"),
        re.compile(r"\bhgb\b"),
        re.compile(r"\bгемоглоб[іи]н\w*\b"),
        re.compile(r"\bгб(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "platelets": (
        re.compile(r"\bplatelets?\b"),
        re.compile(r"\bplt\b(?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\bтромбоцит\w*\b"),
    ),
    "wbc": (
        re.compile(r"\bwbc\b"),
        re.compile(r"\bwhite\s+blood\s+cell"),
        re.compile(r"\bлейкоцит\w*\b"),
    ),
}

# Cyrillic (UK + RU) analyte anchor patterns merged into ANALYTE_ANCHOR_PATTERNS (RT-05).
_CYRILLIC_ANALYTE_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "hemoglobin": (
        re.compile(r"\bгемоглоб[іи]н\w*\b"),
        re.compile(r"\bгб(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "potassium": (
        re.compile(r"\bкал[іи][йюя]\b"),
        re.compile(r"\bк\+?(?=\s*(?:[:=\d/(-]|$))"),
    ),
    "sodium": (
        re.compile(r"\bнатр[іи][йюя]\b"),
    ),
    "chloride": (
        re.compile(r"\bхлор(?:ид\w*|[уа])?\b"),
    ),
    "alt": (
        re.compile(r"\bалт\b"),
        re.compile(r"\bалат\b"),
        re.compile(r"\bалан[іи]нам[іи]нотрансфераз\w*\b"),
    ),
    "ast": (
        re.compile(r"\bаст\b"),
        re.compile(r"\bасат\b"),
        re.compile(r"\bаспартатам[іи]нотрансфераз\w*\b"),
    ),
    "creatinine": (
        re.compile(r"\bкреатин[іи]н\w*\b"),
    ),
    "bilirubin": (
        re.compile(r"\bб[іи]л[іи]руб[іи]н\w*\b"),
    ),
    "platelets": (
        re.compile(r"\bтромбоцит\w*\b"),
    ),
    "wbc": (
        re.compile(r"\bлейкоцит\w*\b"),
    ),
    "albumin": (
        re.compile(r"\bальбум[іи]н\w*\b"),
    ),
    "bun": (
        re.compile(r"\bсечовин\w*\b"),
        re.compile(r"\bмочевин\w*\b"),
        re.compile(r"\bуреа\b"),
        re.compile(r"\bазот\s+(?:сечовини|мочевины)\b"),
    ),
    "glucose": (
        re.compile(r"\bглюкоз\w*\b"),
        re.compile(r"\b(?:цукор|сахар)\s+(?:крові|крови)\b"),
    ),
    "calcium": (
        re.compile(r"\bкальц[іи][йюя]\b"),
    ),
    "bicarbonate": (
        re.compile(r"\bб[іи]карбонат\w*\b"),
        re.compile(r"\bг[іи]дрокарбонат\w*\b"),
    ),
    "total_cholesterol": (
        re.compile(r"\b(?:загальн\w*\s+|общ\w*\s+)?холестерин\w*\b"),
    ),
    "hdl_cholesterol": (
        re.compile(r"\bлпв[щп]\b"),
        re.compile(r"\bл[іи]попроте[їи]д\w*\s+висок\w*\b"),
        re.compile(r"\bлипопротеид\w*\s+высок\w*\b"),
    ),
    "triglycerides": (
        re.compile(r"\bтригл[іи]церид\w*\b"),
    ),
    "inr": (
        re.compile(r"\bмн[ов]\b"),
    ),
    "fibrinogen": (
        re.compile(r"\bф[іи]бриноген\w*\b"),
    ),
    "heart_rate": (
        re.compile(r"\bчсс\b"),
        re.compile(r"\bпульс\w*\b"),
    ),
    "respiratory_rate": (
        re.compile(r"\bчд(?:р|д)?(?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\bчастота\s+(?:дихання|дыхания)\b"),
    ),
    "sbp": (
        re.compile(r"\bа[тд](?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\bсистол[іи]чн\w*\s+(?:ат|ад|тиск\w*|давлен\w*)\b"),
        re.compile(r"\bартер[іи]альн\w*\s+(?:тиск\w*|давлен\w*)\b"),
    ),
    "dbp": (
        re.compile(r"\bа[тд](?=\s*(?:[:=\d/(-]|$))"),
        re.compile(r"\bд[іи]астол[іи]чн\w*\s+(?:ат|ад|тиск\w*|давлен\w*)\b"),
        re.compile(r"\bартер[іи]альн\w*\s+(?:тиск\w*|давлен\w*)\b"),
    ),
    "temperature": (
        re.compile(r"\bтемператур\w*\b"),
        re.compile(r"(?<![а-яёіїєґa-z])[tт]°?(?=\s*(?:[:=\-\d]|$))"),
    ),
    "weight": (
        re.compile(r"\bваг[аиуо]\w*\b"),
        re.compile(r"\bвес[ауо]?\b"),
        re.compile(r"\bмас[аиуо]\s+тіла\b"),
        re.compile(r"\bмасс[аыуо]\s+тела\b"),
        re.compile(r"\bмасс?а\b"),
    ),
    "height": (
        re.compile(r"\bзріст\w*\b"),
        re.compile(r"\bзросту\b"),
        re.compile(r"\bрост[ау]?\b"),
    ),
    "age": (
        re.compile(r"\bвік\w*\b"),
        re.compile(r"\bвозраст\w*\b"),
    ),
    "urine_sodium": (
        re.compile(r"\bнатр[іи][йюя]\s+(?:у\s+|в\s+)?(?:сечі|моч[еи])\b"),
    ),
    "urine_creatinine": (
        re.compile(r"\bкреатин[іи]н\w*\s+(?:у\s+|в\s+)?(?:сечі|моч[еи])\b"),
    ),
    "rbc": (
        re.compile(r"\b[еэ]ритроцит\w*\b"),
    ),
    "pt_prolongation": (
        re.compile(r"\bпротромб[іи]нов\w*\s+(?:час\w*|врем\w*)\b"),
    ),
    "bands_percent": (
        re.compile(r"\bпал(?:ичко|очко)ядерн\w*\b"),
        re.compile(r"(?<![а-яёіїєґa-z])п\s*/\s*я(?![а-яёіїєґa-z])"),
    ),
    "neutrophils_percent": (
        re.compile(r"\bнейтроф[іи]л\w*\b"),
    ),
    "segmented_neutrophils_percent": (
        re.compile(r"\bсегментоядерн\w*\b"),
        re.compile(r"(?<![а-яёіїєґa-z])с\s*/\s*я(?![а-яёіїєґa-z])"),
    ),
    "pao2": (
        re.compile(r"\bпарц[іи]альн\w*\s+(?:тиск\w*|давлен\w*)\s+(?:кисн\w*|кислород\w*)\b"),
    ),
    "paco2": (
        re.compile(r"\bпарц[іи]альн\w*\s+(?:тиск\w*|давлен\w*)\s+(?:вуглекисл\w*|углекисл\w*)\b"),
    ),
    "fio2": (
        re.compile(r"\bфракц[іи]\w*\s+(?:кисн\w*|кислород\w*)\b"),
        re.compile(r"\b(?:кімнатн\w*|атмосферн\w*)\s+повітр\w*\b"),
        re.compile(r"\b(?:комнатн\w*|атмосферн\w*)\s+воздух\w*\b"),
    ),
    "atmospheric_pressure": (
        re.compile(r"\bатмосферн\w*\s+(?:тиск\w*|давлен\w*)\b"),
        re.compile(r"\bбарометрич\w*\s+(?:тиск\w*|давлен\w*)\b"),
    ),
    "tbsa": (
        re.compile(r"\bплощ(?:а|і|ад[ьи])\s+(?:опік\w*|ожог\w*)\b"),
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
    for analyte_id, patterns in _CYRILLIC_ANALYTE_ANCHORS.items():
        if analyte_id in merged:
            merged[analyte_id] = merged[analyte_id] + patterns
        else:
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
    {"general": "neutrophils_percent", "specific": "segmented_neutrophils_percent"},
    {"general": "neutrophils_percent", "specific": "bands_percent"},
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
    "weight": re.compile(
        r"(?<!/)(?<!/ )(?<!per )(?:\b|(?<=\d))(?:kg|kgs|kilograms?|lbs?|pounds?|кг)(?![^\W\d_])"
    ),
    "height": re.compile(
        r"(?:(?:\b|(?<=\d))(?:cm|centimeters?|centimetres?|meters?|metres?|ft|feet|inches?|см)(?![^\W\d_])"
        r"|(?<=\d)\s*[mм]\b"
        r"|\d+\s*'\s*\d+)"
    ),
    "age": re.compile(
        r"(?:\b|\d)(?:yo|y/o|y\.o\.|year-?old|years?\s+old|yrs?|years?|months?|"
        r"лет|года?|років|роки|рік|р\.|мес|міс)(?![^\W\d_])"
    ),
    "heart_rate": re.compile(
        r"(?:\b|(?<=\d))(?:bpm|beats\s*(?:/|per)\s*min(?:ute)?|уд\.?/мин\.?|уд\.?/хв\.?)(?![^\W\d_])"
    ),
    "respiratory_rate": re.compile(
        r"(?:\b(?:breaths\s*(?:/|per)\s*min(?:ute)?)\b|(?:\s|/)(?:мин|хв)\.?)"
    ),
    "sbp": re.compile(r"(?:\b|(?<=\d))(?:mm\s*hg|mmhg|мм\.?\s*рт\.?\s*ст\.?)(?![^\W\d_])"),
    "dbp": re.compile(r"(?:\b|(?<=\d))(?:mm\s*hg|mmhg|мм\.?\s*рт\.?\s*ст\.?)(?![^\W\d_])"),
    "temperature": re.compile(
        r"(?:°\s*[cfс]|(?<=\d)\s*°\s*[cfс]|\bdeg[cf]\b)"
    ),
}


def _find_value_span_in_quote(
    norm_quote: str,
    value: float | None,
    *,
    analyte_id: str | None = None,
    raw_unit: str | None = None,
) -> tuple[int, int]:
    if value is None:
        return (0, 0)
    for match in NUMBER_RE.finditer(norm_quote):
        token = match.group(0)
        for num in candidate_grounded_numbers(
            token, norm_quote=norm_quote, analyte_id=analyte_id, raw_unit=raw_unit
        ):
            if abs(num - value) <= 1e-6 * max(1.0, abs(value)):
                return (match.start(), match.end())
    for match in SPACE_THOUSANDS_RE.finditer(norm_quote):
        token = match.group(0).replace(" ", "").replace("\u00a0", "")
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
    min_left_pos: int = 0,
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

    # 4. Left sentence window before the value in norm_note (longest-match wins, S-09).
    # Bound strictly by min_left_pos when inside a structured tabular lab row (GUARD 0.4.1).
    effective_max_chars = (
        min(left_window_chars, max(0, val_abs - min_left_pos))
        if min_left_pos > 0
        else left_window_chars
    )
    left_ctx = left_sentence_window(norm_note, val_abs, max_chars=effective_max_chars)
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
    min_left_pos: int = 0,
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
        min_left_pos=min_left_pos,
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
    """Compile a Unicode-boundary-safe regex for a boolean anchor ('*' per-token stem + ё->е)."""
    norm = term.strip().casefold().replace("ё", "е")
    tokens = norm.split()
    if len(tokens) > 1:
        parts = [
            f"{re.escape(tok[:-1])}\\w*" if tok.endswith("*") else re.escape(tok)
            for tok in tokens
        ]
        body = r"\s+".join(parts)
        return re.compile(rf"(?<![^\W_]){body}(?![^\W_])")
    if norm.endswith("*"):
        stem = norm[:-1]
        return re.compile(rf"(?<![^\W_]){re.escape(stem)}\w*(?![^\W_])")
    return re.compile(rf"(?<![^\W_]){re.escape(norm)}(?![^\W_])")


def match_boolean_anchor(ctx: str, anchor_terms: Sequence[str]) -> bool:
    """Return True if any anchor term matches ctx with strict word boundaries (ё->е normalized)."""
    if not ctx or not anchor_terms:
        return False
    lowered = ctx.casefold().replace("ё", "е")
    return any(
        _compile_boolean_anchor_pattern(term).search(lowered) is not None
        for term in anchor_terms
        if term and term.strip()
    )
