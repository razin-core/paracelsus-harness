"""Deterministic clinical negation, normal-antonym, and family-history matching for Gate 1."""

from __future__ import annotations

import re

SENTENCE_BOUNDARY_CHARS: frozenset[str] = frozenset({".", ";", "!", "?", "\n"})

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
    # RU negation triggers
    re.compile(r"\bотрицает\b"),
    re.compile(r"\bнет\b"),
    re.compile(r"\bбез\s+"),
    re.compile(r"\bне\s+выявлено\b"),
    re.compile(r"\bне\s+обнаружено\b"),
    re.compile(r"\bне\s+отмечается\b"),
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
    re.compile(r"\bне\s+відзначається\b"),
    re.compile(r"\bвиключен(?:о|а|ий|і)\b"),
    re.compile(r"\bвідсутн(?:ій|я|є|і)\b"),
    re.compile(r"\bв\s+нормі\b"),
    re.compile(r"\bне\s+страждає\b"),
    re.compile(r"\bне\s+приймає\b"),
    re.compile(r"\bне\s+палить\b"),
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
    r"|\bhowever\s*,?\s*(?:positive\s+for|has|with|history\s+of)\b"
    r"|\b(?:except\s+for|кроме|окрім)\b"
    r"|,\s*(?:в\s+анамнез[іе]|хворіє\s+на|страждає\s+на|болеет|страдает)\b)",
    re.IGNORECASE,
)

# Comma-introduced history/positive transitions that override negation UNLESS
# part of a homogeneous negated disjunction (e.g. "denies stroke, history of CHF, or diabetes").
_SOFT_COMMA_NEGATION_OVERRIDE_RE = re.compile(
    r",\s*(?:with|history\s+of|pmh|past\s+medical\s+history|diagnosed\s+with|known|"
    r"significant\s+for|notable\s+for|positive\s+for|has)\b",
    re.IGNORECASE,
)
_NEGATED_LIST_DISJUNCTION_RE = re.compile(
    r"\b(?:or|nor|або|чи|или)\b",
    re.IGNORECASE,
)

BENIGN_NO_PHRASE_RE = re.compile(
    r"^no\s+(?:acute|apparent)\s+distress\b|^no\s+distress\b",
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
    # RU/UK post-negation
    re.compile(r"\bне\s+(?:выявлено|обнаружено|отмечается|виявлено|відзначається)\b"),
    re.compile(r"\bне\s+(?:кашляє|кашляет|хвор\w+|боле\w+)\b"),
    re.compile(r"\b(?:исключ[её]н[оаы]?|виключен(?:о|а|ий|і))\b"),
    re.compile(r"\b(?:отсутству(?:ет|ют)|відсутн(?:ій|я|є|і))\b"),
    re.compile(r"\b(?:заперечує|отрицает)\b"),
    re.compile(r"\b(?:нет|немає|нема)\b"),
    re.compile(r"\bв\s+(?:норме|нормі)\b"),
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
        r"\b(?:мать|мати|матер\w*|отец|отц\w*|батьк\w*|брат\w*|сестр\w*|"
        r"дружин\w*|жен[аеыу]|у\s+чоловіка|її\s+чоловік|у\s+мужа)\b"
    ),
)


def left_sentence_window(text: str, span_start: int, max_chars: int = 160) -> str:
    """Return up to max_chars immediately preceding span_start within the same sentence."""
    left_limit = max(0, span_start - max_chars)
    segment = text[left_limit:span_start]
    for i in range(len(segment) - 1, -1, -1):
        if segment[i] in SENTENCE_BOUNDARY_CHARS:
            return segment[i + 1 :]
    return segment


def right_sentence_window(text: str, span_end: int, max_chars: int = 40) -> str:
    """Return up to max_chars immediately following span_end within the same sentence."""
    right_limit = min(len(text), span_end + max_chars)
    segment = text[span_end:right_limit]
    for i, ch in enumerate(segment):
        if ch in SENTENCE_BOUNDARY_CHARS:
            return segment[:i]
    return segment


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

            # Ignore routine exam phrase "no acute/apparent distress" before unrelated history.
            if matched_text.startswith("no") and BENIGN_NO_PHRASE_RE.match(
                segment[match.start() :]
            ):
                if norm_quote and "distress" not in norm_quote:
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


def matches_normal_antonym(
    context_text: str,
    normal_antonym_patterns: tuple[str, ...],
) -> bool:
    """Return True if context_text matches any field-specific normal clinical antonym."""
    if not normal_antonym_patterns:
        return False
    for pattern in normal_antonym_patterns:
        escaped = re.escape(pattern.casefold())
        prefix = r"\b" if pattern[0].isalnum() else ""
        suffix = r"\b" if pattern[-1].isalnum() else ""
        if re.search(f"{prefix}{escaped}{suffix}", context_text) is not None:
            return True
    return False


def has_family_history_marker(segment: str) -> bool:
    """Return True if segment contains a family-history relative marker."""
    return any(pat.search(segment) is not None for pat in FAMILY_HISTORY_PATTERNS)
