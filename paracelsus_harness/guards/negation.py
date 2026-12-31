"""Deterministic clinical negation, normal-antonym, and family-history matching for Gate 1."""

from __future__ import annotations

import re

SENTENCE_BOUNDARY_CHARS: frozenset[str] = frozenset({".", ";", "!", "?", "\n"})

_NEG_ADJ_RE = re.compile(
    r"\b(?:отрицательн\w*|негативн\w*)\b"
    r"(?!\s+(?:динамик\w*|динамік\w*|зуб\w*|баланс\w*|резус\w*|волн\w*|хвил\w*|t(?![a-z])|т(?![а-яёіїєґ])))",
    re.IGNORECASE,
)

NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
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
    re.compile(r"\bnot\s+"),
    re.compile(r"\(\s*-\s*\)"),
    # RU negation triggers
    re.compile(r"\bотрицает\b"),
    re.compile(r"\bнет\b"),
    re.compile(r"\bбез\s+"),
    re.compile(r"\bне\s+выявлено\b"),
    re.compile(r"\bне\s+обнаружено\b"),
    re.compile(r"\bне\s+отмеча\w*\b"),
    re.compile(r"\bне\s+(?:было|отягощен\w*)\b"),
    re.compile(r"\bисключ[её]н[оаы]?\b"),
    re.compile(r"\bотсутству(?:ет|ют)\b"),
    re.compile(r"\bв\s+норме\b"),
    re.compile(r"\bне\s+страдает\b"),
    re.compile(r"\bне\s+принимает\b"),
    re.compile(r"\bне\s+курит\b"),
    re.compile(r"\bне\s+(?:кашляє|кашляет|хвор\w+|боле\w+)\b"),
    # UK negation triggers
    re.compile(r"\bзаперечує\b"),
    re.compile(r"\bнемає\b"),
    re.compile(r"\bнема\b"),
    re.compile(r"\bне\s+виявлено\b"),
    re.compile(r"\bне\s+(?:відзнача\w*|спостеріга\w*|відміча\w*)\b"),
    re.compile(r"\bне\s+(?:було|обтяжен\w*)\b"),
    re.compile(r"\bвиключен(?:о|а|ий|і)\b"),
    re.compile(r"\bвідсутн(?:ій|я|є|і)\b"),
    re.compile(r"\bв\s+нормі\b"),
    re.compile(r"\bне\s+страждає\b"),
    re.compile(r"\bне\s+приймає\b"),
    re.compile(r"\bне\s+палить\b"),
    _NEG_ADJ_RE,
)

_PSEUDO_NEGATION_RE = re.compile(
    r"(?:"
    r"\bнельзя\s+исключить\b"
    r"|\bне\s+можна\s+виключити\b"
    r"|\bне\s+без\b"
    r"|\bбез\s+(?:динамики|динаміки|улучшения|покращення)\b"
    r")",
    re.IGNORECASE,
)

NEGATION_OVERRIDE_RE = re.compile(
    r"(?:\bbut\s+(?:positive\s+for|has|had|with|presents|diagnosed|reports|endorses)\b"
    r"|(?:,|;)\s*(?:but|however|although|though|но|однако|але|проте|однак|зате)\b"
    r"|\b(?:но|але|однако|проте)\s+(?:есть|є|має|имеет\w*|отмечает\w*|відмічає\w*|выявлен\w*|виявлен\w*)\b"
    r"|\bhowever\s*,?\s*(?:positive\s+for|has|with|history\s+of)\b"
    r"|\b(?:except\s+for|кроме|окрім)\b"
    r"|,\s*(?:в\s+анамнез[іе]|хворіє\s+на|страждає\s+на|болеет|страдает)\b)",
    re.IGNORECASE,
)

# Comma-introduced history/positive transitions that override negation UNLESS
# part of a homogeneous negated disjunction (e.g. "denies stroke, history of CHF, or diabetes").
_SOFT_COMMA_NEGATION_OVERRIDE_RE = re.compile(
    r",\s*(?:with|history\s+of|pmh|past\s+medical\s+history|diagnosed\s+with|known|"
    r"significant\s+for|notable\s+for|positive\s+for|has|"
    r"есть|є|має|имеет\w*|выявлен\w*|виявлен\w*|діагностован\w*|диагностирован\w*)\b",
    re.IGNORECASE,
)
_NEGATED_LIST_DISJUNCTION_RE = re.compile(
    r"\b(?:or|nor|або|чи|или)\b",
    re.IGNORECASE,
)

BENIGN_NO_PHRASE_RE = re.compile(
    r"^no\s+(?:acute|apparent)\s+distress\b|^no\s+distress\b"
    r"|^без\s+(?:особенностей|особливостей|патологии|патології|змін|изменений)\b",
    re.IGNORECASE,
)

# Histologic / clinical subtype modifiers with hyphenated "non-" that do NOT negate
# the underlying diagnosis (intentionally excludes symptom negations like non-tender).
_NON_NEGATING_HYPHEN_PREFIX_RE = re.compile(
    r"^non-(?:seminomatous|small|hodgkin|st|q|varicose|valvular|"
    r"insulin|specific|hemorrhagic|radiating)\b",
    re.IGNORECASE,
)

DOUBLE_NEGATION_PREFIX_RE = re.compile(r"(?:\bnot|n't)\s+$", re.IGNORECASE)

POST_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwas\s+ruled\s+out\b"),
    re.compile(r"\bruled\s+out\b"),
    re.compile(r"\bis\s+negative\b"),
    re.compile(r"\bwas\s+negative\b"),
    re.compile(r"\bexcluded\b"),
    re.compile(r"\babsent\b"),
    re.compile(r"\bnegative\b"),
    re.compile(r"\b(?:denied|denies|none)\b"),
    re.compile(r"\(\s*-\s*\)"),
    # RU/UK post-negation
    re.compile(
        r"\bне\s+(?:выявлено|обнаружено|отмеча\w*|виявлено|відзнача\w*|спостеріга\w*|"
        r"відміча\w*|було|было|обтяжен\w*|отягощен\w*)\b"
    ),
    re.compile(r"\bне\s+(?:кашляє|кашляет|хвор\w+|боле\w+)\b"),
    re.compile(r"\b(?:исключ[её]н[оаы]?|виключен(?:о|а|ий|і))\b"),
    re.compile(r"\b(?:отсутству(?:ет|ют)|відсутн(?:ій|я|є|і))\b"),
    re.compile(r"\b(?:заперечує|отрицает)\b"),
    re.compile(r"\b(?:нет|немає|нема)\b"),
    re.compile(r"\bв\s+(?:норме|нормі)\b"),
    _NEG_ADJ_RE,
)

FAMILY_HISTORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfamily\s+(?:history|hx)\b"),
    re.compile(r"\bfhx\b"),
    re.compile(r"\bfh:"),
    re.compile(r"\bmother\b"),
    re.compile(r"\bfather\b"),
    re.compile(r"\bparent\b"),
    re.compile(r"\bsibling\b"),
    re.compile(r"\bbrother\b"),
    re.compile(r"\bsister\b"),
    re.compile(r"\bmaternal\b"),
    re.compile(r"\bpaternal\b"),
    re.compile(r"\b(?:семейный|сімейний)\s+анамнез\b"),
    re.compile(r"\b(?:спадков\w*|наследствен\w*)\b"),
    re.compile(
        r"\b(?:мать|матер(?!іал|иал)\w*|отец|отц\w*|батьк\w*|брат(?!и\b)\w*|сестр\w*|"
        r"дружин\w*|жен[аеыу]|у\s+чоловіка|її\s+чоловік|у\s+мужа)\b"
    ),
)
_UK_MATY_RE = re.compile(r"\bмати\b", re.IGNORECASE)
_UK_MATY_MODAL_LEFT_RE = re.compile(
    r"\b(?:мож\w*|має\w*|буд\w*|повин\w*|міг|могл\w*|слід|варто|поча\w*|здатн\w*)\s+$",
    re.IGNORECASE,
)
_UK_MATY_IDIOM_RIGHT_RE = re.compile(
    r"^\s+(?:місце|ознак\w*|на\s+увазі|вигляд|висок\w*|низьк\w*)\b",
    re.IGNORECASE,
)

_FINAL_ABBREV_BEFORE_DOT_RE = re.compile(
    r"(?<![а-яёіїєґa-z])(?:г|р|ст|міс|мес|см|кг|мин|хв|y\.o|т\.д|т\.п)$",
    re.IGNORECASE,
)
_AFTER_ABBREV_CONTINUE_RE = re.compile(
    r"^\s*(?:[),;]|(?:и|та|і|or|and)\b)",
    re.IGNORECASE,
)
_AFTER_ABBREV_WORD_RE = re.compile(r"^\s*([а-яёіїєґa-z])", re.IGNORECASE)


def _is_sentence_boundary_dot(
    text: str,
    dot_idx: int,
    *,
    orig_text: str | None = None,
    norm_to_orig: list[int] | None = None,
) -> bool:
    """Return True if '.' at text[dot_idx] terminates a sentence (P0-3)."""
    n = len(text)
    # 1. Decimal dot (e.g. 0.9)
    if 0 < dot_idx < n - 1 and text[dot_idx - 1].isdigit() and text[dot_idx + 1].isdigit():
        return False

    before = text[max(0, dot_idx - 12) : dot_idx]
    after = text[dot_idx + 1 : min(n, dot_idx + 16)]

    # 2. Unconditionally non-breaking internal dots in compound clinical abbreviations
    if re.search(r"(?<![a-z])y$", before, re.IGNORECASE) and re.match(
        r"^o\.", after, re.IGNORECASE
    ):
        return False
    if re.search(r"(?<![а-яёіїєґ])рт$", before, re.IGNORECASE) and re.match(
        r"^\s*ст\.", after, re.IGNORECASE
    ):
        return False
    if re.search(r"(?<![а-яёіїєґ])мм$", before, re.IGNORECASE) and re.match(
        r"^\s*рт\.", after, re.IGNORECASE
    ):
        return False
    if re.search(r"(?<![а-яёіїєґ])т$", before, re.IGNORECASE) and re.match(
        r"^[дп]\.", after, re.IGNORECASE
    ):
        return False
    if re.search(r"(?<![а-яёіїєґ])уд$", before, re.IGNORECASE) and after.startswith("/"):
        return False

    # 3. Context-dependent final abbreviations (г., р., ст., міс., рт.ст., y.o., см., кг.)
    if _FINAL_ABBREV_BEFORE_DOT_RE.search(before):
        if _AFTER_ABBREV_CONTINUE_RE.match(after):
            return False
        word_m = _AFTER_ABBREV_WORD_RE.match(after)
        if word_m is not None:
            next_idx = dot_idx + 1 + word_m.start(1)
            if (
                orig_text is not None
                and norm_to_orig is not None
                and next_idx < len(norm_to_orig)
                and norm_to_orig[next_idx] < len(orig_text)
            ):
                orig_ch = orig_text[norm_to_orig[next_idx]]
                return not orig_ch.islower()
            if text != text.casefold():
                return not text[next_idx].islower()
            return True
    return True


def left_sentence_window(
    text: str,
    span_start: int,
    max_chars: int = 160,
    *,
    orig_text: str | None = None,
    norm_to_orig: list[int] | None = None,
) -> str:
    """Return up to max_chars immediately preceding span_start within the same sentence."""
    left_limit = max(0, span_start - max_chars)
    segment = text[left_limit:span_start]
    for i in range(len(segment) - 1, -1, -1):
        ch = segment[i]
        if ch in SENTENCE_BOUNDARY_CHARS:
            if ch == "." and not _is_sentence_boundary_dot(
                text,
                left_limit + i,
                orig_text=orig_text,
                norm_to_orig=norm_to_orig,
            ):
                continue
            return segment[i + 1 :]
    return segment


def right_sentence_window(
    text: str,
    span_end: int,
    max_chars: int = 40,
    *,
    orig_text: str | None = None,
    norm_to_orig: list[int] | None = None,
) -> str:
    """Return up to max_chars immediately following span_end within the same sentence."""
    right_limit = min(len(text), span_end + max_chars)
    segment = text[span_end:right_limit]
    for i, ch in enumerate(segment):
        if ch in SENTENCE_BOUNDARY_CHARS:
            if ch == "." and not _is_sentence_boundary_dot(
                text,
                span_end + i,
                orig_text=orig_text,
                norm_to_orig=norm_to_orig,
            ):
                continue
            return segment[:i]
    return segment


_PAREN_MINUS_RE = re.compile(r"^\(\s*-\s*\)$")
_PAREN_PLUS_RE = re.compile(r"\(\s*\+\s*\)")
_POST_POS_NO_BLEED_RE = re.compile(
    r"^(?:нет|немає|нема|отсутству(?:ет|ют)|відсутн(?:ій|я|є|і)|"
    r"не\s+(?:отмеча\w*|спостеріга\w*|відміча\w*|відзнача\w*|було|было|обтяжен\w*|отягощен\w*))$",
    re.IGNORECASE,
)


def has_negation_without_override(
    segment: str,
    *,
    norm_quote: str = "",
    right_window: str = "",
) -> bool:
    """Return True if segment contains an active negation scope covering norm_quote."""
    pseudo_spans = [(m.start(), m.end()) for m in _PSEUDO_NEGATION_RE.finditer(segment)]
    for pat in NEGATION_PATTERNS:
        for match in pat.finditer(segment):
            if any(ps < match.end() and match.start() < pe for ps, pe in pseudo_spans):
                continue
            matched_text = match.group(0)
            before = segment[: match.start()]
            after = segment[match.end() :]

            # Clinical '(-)' shorthand never bleeds across comma/semicolon or into '(+)'.
            if _PAREN_MINUS_RE.match(matched_text):
                if "," in after or ";" in after:
                    continue
                if norm_quote and _PAREN_PLUS_RE.search(norm_quote):
                    continue
                return True

            # Prefix "non-" negates only the directly attached term (e.g. "non-diabetic"),
            # excluding non-negating clinical subtype modifiers (e.g. "non-seminomatous").
            if matched_text == "non-":
                if _NON_NEGATING_HYPHEN_PREFIX_RE.match(segment[match.start() :]):
                    continue
                if norm_quote:
                    quote_start = len(segment) - len(norm_quote)
                    between = segment[match.end() : quote_start]
                    if match.end() < quote_start and re.search(r"[\s,;]", between):
                        continue
                elif re.search(r"[\s,;]", after):
                    continue
                return True

            # Preserve double negation ("does not deny" / "has not denied").
            if matched_text.strip() == "not":
                if re.match(r"^(?:deny|denies|denied)\b", after):
                    continue
                # "not " is scoped tightly: only negate if within 25 chars without comma break.
                if "," in after or len(after) > 45:
                    continue

            if matched_text in {"denies", "denied"} and DOUBLE_NEGATION_PREFIX_RE.search(before):
                continue

            # Ignore routine exam phrase "no acute/apparent distress" or "без особенностей"
            # before unrelated history.
            if (matched_text.startswith("no") or matched_text.startswith("без")) and (
                BENIGN_NO_PHRASE_RE.match(segment[match.start() :])
            ):
                if norm_quote and "distress" not in norm_quote:
                    continue

            # Post-positional RU/UK negation ("ХСН нет, АГ 2 ст.") does not bleed across
            # a comma into the next independent clause unless part of a negated disjunction.
            if _POST_POS_NO_BLEED_RE.match(matched_text.strip()):
                if re.search(r"[^\W\d_]", before) and "," in after:
                    clause_tail = f"{after}{right_window}"
                    if not _NEGATED_LIST_DISJUNCTION_RE.search(clause_tail):
                        continue

            if NEGATION_OVERRIDE_RE.search(after):
                continue
            if _SOFT_COMMA_NEGATION_OVERRIDE_RE.search(after):
                clause_tail = f"{after}{right_window}"
                if not _NEGATED_LIST_DISJUNCTION_RE.search(clause_tail):
                    continue
            return True
    return False


_POST_NEG_BEFORE_BLOCK_RE = re.compile(
    r"(?:\b(?:but|however|although|though|and|he|she|they|patient|pt|"
    r"но|однако|але|проте|однак|зате|та|і|и|він|вона|он|она|"
    r"пацієнт\w*|пациент\w*)\b|&)",
    re.IGNORECASE,
)
_ACTIVE_TRANSITIVE_POST_NEG_RE = re.compile(
    r"^(?:denies|отрицает|заперечує)$",
    re.IGNORECASE,
)


def has_post_negation(right_window: str) -> bool:
    """Return True if a post-quote negation marker follows within the same clause (S-03)."""
    # Strip ONLY an immediate leading colon (e.g. "CHF: absent") while still splitting
    # on any subsequent ':' so "CHF: present HTN: absent" never leaks across fields.
    cleaned = re.sub(r"^[ \t]*:[ \t]*", "", right_window)
    clause = re.split(r"[,;:]", cleaned, maxsplit=1)[0]
    pseudo_spans = [(m.start(), m.end()) for m in _PSEUDO_NEGATION_RE.finditer(clause)]
    for pat in POST_NEGATION_PATTERNS:
        for match in pat.finditer(clause):
            if any(ps <= match.start() and match.end() <= pe for ps, pe in pseudo_spans):
                continue
            before = clause[: match.start()]
            if _POST_NEG_BEFORE_BLOCK_RE.search(before):
                continue
            if _ACTIVE_TRANSITIVE_POST_NEG_RE.match(match.group(0)):
                after = clause[match.end() :]
                if re.search(r"[^\W\d_]", after) is not None:
                    continue
            return True
    return False


def has_explicit_negation_evidence(
    left_window: str,
    norm_quote: str,
    right_window: str,
) -> bool:
    """Return True if an 'absent' criterion is backed by explicit negation evidence (S-01)."""
    combined = f"{left_window}{norm_quote}"
    if has_negation_without_override(combined, norm_quote=norm_quote, right_window=right_window):
        return True
    if has_post_negation(right_window):
        return True
    last_clause = re.split(r"[,;]", norm_quote)[-1]
    if has_post_negation(last_clause.split(":")[-1]):
        return True
    # S-01: exclude generic standalone 'normal'/'not' without left/post negation or normal_antonym.
    if re.search(
        r"\b(?:non[a-z]+|neg(?:ative)?|none|nil|unremarkable|non-?contributory)\b",
        norm_quote,
    ):
        return True
    return False


_ANTONYM_NEG_LEFT_RE = re.compile(
    r"(?:\b(?:not|no|never|isn't|aren't|wasn't|weren't|не|без)\s+"
    r"(?:(?:[^\W\d_]+\s+){0,2}(?:and|or|и|і|та)\s+)?"
    r"(?:(?:fully|completely|clearly|ясно|чітко)\s+)?)$",
    re.IGNORECASE,
)
_ANTONYM_PARTIAL_ORIENT_RIGHT_RE = re.compile(r"^\s*(?:x|×|\*)\s*[0-2]\b", re.IGNORECASE)
_ANTONYM_GCS_DROP_RIGHT_RE = re.compile(
    r"^\s*(?:->|→|–|—|-|до|to)\s*(?:1[0-4]|[3-9])\b",
    re.IGNORECASE,
)


def has_negated_normal_antonym(
    context_text: str,
    normal_antonym_patterns: tuple[str, ...],
) -> bool:
    """Return True if a normal clinical antonym is explicitly negated in context_text."""
    if not normal_antonym_patterns:
        return False
    lowered = context_text.casefold()
    for pattern in normal_antonym_patterns:
        pat_low = pattern.casefold()
        escaped = re.escape(pat_low)
        prefix = r"\b" if pattern[0].isalnum() else ""
        suffix = r"\b" if pattern[-1].isalnum() else ""
        for match in re.finditer(f"{prefix}{escaped}{suffix}", lowered):
            before = lowered[max(0, match.start() - 35) : match.start()]
            if _ANTONYM_NEG_LEFT_RE.search(before):
                return True
    return False


def matches_normal_antonym(
    context_text: str,
    normal_antonym_patterns: tuple[str, ...],
) -> bool:
    """Return True if context_text matches any unnegated field-specific normal antonym."""
    if not normal_antonym_patterns:
        return False
    lowered = context_text.casefold()
    for pattern in normal_antonym_patterns:
        pat_low = pattern.casefold()
        escaped = re.escape(pat_low)
        prefix = r"\b" if pattern[0].isalnum() else ""
        suffix = r"\b" if pattern[-1].isalnum() else ""
        for match in re.finditer(f"{prefix}{escaped}{suffix}", lowered):
            before = lowered[max(0, match.start() - 35) : match.start()]
            if _ANTONYM_NEG_LEFT_RE.search(before):
                continue
            after = lowered[match.end() : match.end() + 20]
            if pat_low in {
                "a&o",
                "oriented",
                "alert and oriented",
                "орієнтований",
                "орієнтована",
                "ориентирован",
                "ориентирована",
            }:
                if _ANTONYM_PARTIAL_ORIENT_RIGHT_RE.match(after):
                    continue
            if "15" in pat_low and _ANTONYM_GCS_DROP_RIGHT_RE.match(after):
                continue
            return True
    return False


def has_family_history_marker(segment: str) -> bool:
    """Return True if segment contains a family-history relative marker."""
    if any(pat.search(segment) is not None for pat in FAMILY_HISTORY_PATTERNS):
        return True
    for match in _UK_MATY_RE.finditer(segment):
        before = segment[max(0, match.start() - 30) : match.start()]
        after = segment[match.end() : match.end() + 25]
        if _UK_MATY_MODAL_LEFT_RE.search(before) or _UK_MATY_IDIOM_RIGHT_RE.match(after):
            continue
        return True
    return False
