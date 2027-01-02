"""Gate 1 — Evidence-Span & Grounding Guard (modular facade over negation.py & anchors.py)."""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections.abc import Mapping
from typing import Any, Literal

from paracelsus_harness.calculators.base import DISCRETE_NUMERIC_BOUND_PROBES
from paracelsus_harness.calculators.registry import CalculatorSpec, FieldPolicy
from paracelsus_harness.guards.anchors import (
    ANALYTE_ANCHOR_PATTERNS,
    NUMBER_RE,
    SPACE_THOUSANDS_RE,
    _find_value_span_in_quote,
    candidate_grounded_numbers,
    check_analyte_anchor_detail,
    has_analyte_numeric_mention,
    match_boolean_anchor,
    parse_grounded_number,
)
from paracelsus_harness.guards.negation import (
    has_explicit_negation_evidence,
    has_family_history_marker,
    has_negated_normal_antonym,
    has_negation_without_override,
    has_post_negation,
    left_sentence_window,
    matches_normal_antonym,
    right_sentence_window,
)
from paracelsus_harness.guards.tabular import (
    TabularLabInfo,
    TabularRow,
    parse_tabular_lab_sheet,
)
from paracelsus_harness.guards.units import (
    compute_guard_status,
    extract_compound_height_parts,
    get_unit_aliases,
    normalize_si_negative_exponents,
    normalize_unit_token,
    resolve_unit_conversion,
)
from paracelsus_harness.models import (
    ClinicalFlag,
    GuardResult,
    GuardViolation,
    MissingCriterionPolicy,
    MultiValueCandidate,
    MultiValueConflict,
    TemporalMode,
    TemporalResolution,
    VerifiedEvidenceSpan,
)

_QUOTE_APOSTROPHE_MAP: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u2032": "'",
    "\u00b4": "'",
    "`": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2033": '"',
    "\u00b5": "u",
    "\u03bc": "u",
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
}

_INVISIBLE_CHARS: frozenset[str] = frozenset({"\u00ad", "\u200b", "\u200c", "\u200d", "\ufeff"})

_NON_YEAR_AGE_UNIT_PREFIX_RE = re.compile(
    r"^[ \t]*(?:-[ \t]*)?"
    r"(?:hours?|hrs?|hr|days?|weeks?|wks?|months?|mos?|"
    r"годин\w*|год\.|часов|час\w*|дн\w*|нед\w*|тиж\w*|мес\w*|міс\w*)(?![^\W\d_])",
    re.IGNORECASE,
)

_AGE_CONSTRUCT_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:-|\s)?\s*"
    r"(?:yo|y/o|y\.o\.|year-old|years-old|year old|years old|yr|yrs|"
    r"лет|года?|г\.|років|роки|рік|р\.)(?![^\W\d_])"
    r"|\baged?\s+\d+(?:[.,]\d+)?\b"
    r"(?![ \t]*(?:-[ \t]*)?"
    r"(?:hours?|hrs?|hr|days?|weeks?|wks?|months?|mos?|"
    r"годин\w*|год\.|часов|час\w*|дн\w*|нед\w*|тиж\w*|мес\w*|міс\w*)(?![^\W\d_])))",
    re.IGNORECASE,
)
_GOD_WORD_RE = re.compile(r"(?<![^\W\d_])год(?![^\W\d_])", re.IGNORECASE)
_GOD_DOT_RE = re.compile(r"(?<![^\W\d_])год\.", re.IGNORECASE)
_OTHER_YEAR_UNIT_RE = re.compile(
    r"(?<![^\W\d_])(?:years?|yrs?|yo|y/o|y\.o\.|лет|года|г\.|років|роки|рік|р\.)(?![^\W\d_])",
    re.IGNORECASE,
)
_SHORT_YEAR_DOT_RE = re.compile(r"(?<![^\W\d_])[рг]\.", re.IGNORECASE)
_EXPLICIT_NON_DOT_YEAR_RE = re.compile(
    r"(?<![^\W\d_])(?:years?|yrs?|yo|y/o|y\.o\.|лет|года|років|роки|рік)(?![^\W\d_])",
    re.IGNORECASE,
)
_CALENDAR_YEAR_PREFIX_RE = re.compile(
    r"\b(?:у|в|з|до|від|після)\s+$",
    re.IGNORECASE,
)
_UK_OR_NEONATAL_CONTEXT_RE = re.compile(
    r"[іїєґ]|\b(?:віком|новонародж\w*|немовля\w*|годин\w*|новорожден\w*|младен\w*)\b",
    re.IGNORECASE,
)
_AGE_RELATIVE_WORDS = (
    r"(?:mother|father|parent|husband|wife|brother|sister|son|daughter|"
    r"мать|мати|матер\w*|отец|отц\w*|батьк\w*|дружин\w*|жен[аеуы]|"
    r"у\s+чоловіка|її\s+чоловік|у\s+мужа)"
)
_AGE_RELATIVE_IN_CLAUSE_RE = re.compile(rf"\b{_AGE_RELATIVE_WORDS}\b", re.IGNORECASE)
_AGE_RELATIVE_RIGHT_RE = re.compile(
    rf"^\s*(?:is\s+|was\s+|of\s+)?{_AGE_RELATIVE_WORDS}\b",
    re.IGNORECASE,
)
_UREA_WORD_RE = re.compile(r"\b(?:urea|уреа|сечовин\w*|мочевин\w*)\b", re.IGNORECASE)
_UREA_NITROGEN_OR_BUN_RE = re.compile(r"\b(?:nitrogen|азот\w*|bun)\b", re.IGNORECASE)
_FIO2_PCT_RE = re.compile(r"(?:%|\b(?:pct|percent|відсот\w*|процент\w*)\b)", re.IGNORECASE)
_ROOM_AIR_FIO2_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"(?:on\s+)?room\s+air|on\s+ra\b|"
    r"комнатн\w*\s+воздух\w*|атмосферн\w*\s+воздух\w*|"
    r"кімнатн\w*\s+повітр\w*|атмосферн\w*\s+повітр\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)
_O2_FLOW_RATE_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:l\s*/\s*min|lpm|liters?\s*(?:/|per)\s*min(?:ute)?|"
    r"л\s*/\s*(?:мин|хв)\.?)(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)
_EXPLICIT_FIO2_TOKEN_RE = re.compile(r"\bfi\s*o2\b", re.IGNORECASE)


def _is_valid_room_air_fio2(
    policy: FieldPolicy,
    norm_quote: str,
    numeric_val: float | None,
    raw_unit: str | None,
) -> bool:
    """Allow explicit room-air phrases for FiO2 strictly when value converts to 0.21 (21%)."""
    if policy.analyte_id != "fio2" or numeric_val is None:
        return False
    if _ROOM_AIR_FIO2_RE.search(norm_quote) is None:
        return False
    if _O2_FLOW_RATE_RE.search(norm_quote) is not None:
        return False
    if has_negation_without_override(norm_quote, norm_quote=norm_quote):
        return False
    rule = resolve_unit_conversion("fio2", raw_unit)
    if rule is None or rule.scale is None:
        return False
    canon = numeric_val * rule.scale + rule.offset
    return abs(canon - 0.21) <= 1e-4
_ULN_MARKER_RE = re.compile(
    r"(?:\b(?:uln|upper\s+limit(?:\s+of\s+normal)?|normal\s+limit|ref(?:erence)?|"
    r"норма|норми|нормы|вмн|верхн(?:я|яя)\s+(?:межа|граница)|cut-?off)\b|<=|<)",
    re.IGNORECASE,
)
_LOWERCASE_G_PER_L_RE = re.compile(r"^[гg]\s*/\s*[лlЛL]$")
_LOWERCASE_G_PER_L_IN_QUOTE_RE = re.compile(r"(?<![^\W\d_])[гg]\s*/\s*[лlЛL](?![^\W\d_])")
_VALID_CELL_COUNT_UNIT_RE = re.compile(
    r"(?:(?<![^\W\d_])[ГG]\s*/\s*[лlЛL](?![^\W\d_])|10\s*\^|k\s*/\s*u?l|/u?l|/mm|тис|тыс|(?<=\d)[kK](?![a-zA-Z]))",
)
_WEIGHT_DOSE_RATIO_RE = re.compile(
    r"(?:/|\bper\s+|\bна\s+(?:1\s+)?)(?:kg|kgs|kilograms?|кг|g|grams?|г|lbs?|pounds?)(?![^\W\d_])",
    re.IGNORECASE,
)
_WEIGHT_DOSE_LEFT_RE = re.compile(r"(?:/|\bper|\bна)\s*$", re.IGNORECASE)
_WEIGHT_KG_IN_QUOTE_RE = re.compile(r"(?:kg|kgs|kilograms?|кг)(?![^\W\d_])", re.IGNORECASE)

# v0.4.6 / v0.5.4 (GUARD_VERSION 0.3.8): Deterministic intubation / unassessable verbal-response
# guard specifically for gcs.verbal_response (EN + UK/RU), excluding NIV / extubation / negation.
_GCS_AIRWAY_TERM_RE = re.compile(
    r"(?:\bre-?intubat\w*|\bintubat\w*|\bendotracheal\b|\bETT\b|\btracheostom\w*"
    r"|(?<![а-яёіїєґ])(?:швл|ивл|етт|этт)(?![а-яёіїєґ])"
    r"|(?<![^\W\d_])(?:інтубован\w*|інтубац\w*|интубирован\w*|интубац\w*"
    r"|ендотрахеальн\w*|эндотрахеальн\w*|трахеостом\w*)(?![^\W\d_]))",
    re.IGNORECASE,
)
_GCS_AIRWAY_NEG_LEFT_RE = re.compile(
    r"(?:\b(?:not|no|never|without|denies|denied|non-?|prior|previous|past|post-?|"
    r"history\s+of|h/o)\s+"
    r"(?:(?:an?|any|the|currently|actively|endotracheal|on|with)\s+){0,2}"
    r"|(?:^|[\s,(;])(?:не|без|неинвазивн\w*|неінвазивн\w*|"
    r"отключен\w*\s+от|відлучен\w*\s+від|снят\w*\s+с|"
    r"раніше|ранее|попередн\w*|предыдущ\w*|"
    r"в\s+анамнез[іе])\s+(?:наразі\s+|сейчас\s+)?)$",
    re.IGNORECASE,
)
_GCS_AIRWAY_NEG_RIGHT_RE = re.compile(
    r"^\s*(?::\s*)?(?:\b(?:none|absent|no|negative|not\s+performed|removed|discontinued)\b"
    r"|(?<![^\W\d_])(?:не\s+проводил\w*|відсутн\w*|отсутству\w*|видален\w*|удален\w*)(?![^\W\d_]))",
    re.IGNORECASE,
)
_GCS_EXTUBATION_RE = re.compile(
    r"(?:\b(?:extubat\w*|decannulat\w*)\b"
    r"|(?<![^\W\d_])(?:екстуб\w*|экстуб\w*"
    r"|отключен\w*\s+от\s+ивл|відлучен\w*\s+від\s+швл|снят\w*\s+с\s+ивл"
    r"|деканюл\w*)(?![^\W\d_]))",
    re.IGNORECASE,
)
_GCS_VERBAL_UNASSESSABLE_QUOTE_RE = re.compile(
    r"(?:\bnot\s+assess(?:ed|able)\b|\bunable\s+to\s+assess\b"
    r"|\bcannot\s+(?:be\s+)?assess(?:ed)?\b|\bunassessable\b|\buntestable\b"
    r"|\b(?:1[0-5]|[3-9])T\b|\bV1?T\b|\b1T\b|\bV\s*[:=]?\s*NT\b"
    r"|(?<![^\W\d_])(?:не\s+оціню\w*|не\s+оценива\w*"
    r"|неможливо\s+оцінити|невозможно\s+оценить)(?![^\W\d_]))",
    re.IGNORECASE,
)
_GCS_VERBAL_CUE_RE = re.compile(
    r"(?:\b(?:verbal|speech|voice|gcs)\b"
    r"|(?<![^\W\d_])(?:вербальн\w*|мовлен\w*|речев\w*|речь|голос\w*|шк[гg])(?![^\W\d_]))",
    re.IGNORECASE,
)
_GCS_SCORE_T_NOTE_RE = re.compile(
    r"(?:\bGCS\s*(?:of\s*|score\s*(?:of\s*)?|[:=]\s*)?(?:1[0-5]|[3-9])T\b|\bV1?T\b)",
    re.IGNORECASE,
)


def _has_active_airway_intervention(text: str) -> bool:
    """Return True if text affirmatively states active intubation/ETT/tracheostomy."""
    airway_matches = list(_GCS_AIRWAY_TERM_RE.finditer(text))
    if not airway_matches:
        return False
    extub_matches = list(_GCS_EXTUBATION_RE.finditer(text))
    last_extub_end = max((m.end() for m in extub_matches), default=-1)
    for m in airway_matches:
        if last_extub_end >= 0 and m.start() < last_extub_end:
            continue
        clause_start = max((text.rfind(sep, 0, m.start()) for sep in ".!?;,\n"), default=-1) + 1
        left = text[max(clause_start, m.start() - 60) : m.start()]
        if _GCS_AIRWAY_NEG_LEFT_RE.search(left):
            continue
        clause_end_candidates = [
            idx for sep in ".!?;,\n" if (idx := text.find(sep, m.end())) != -1
        ]
        clause_end = min(clause_end_candidates, default=len(text))
        right = text[m.end() : min(clause_end, m.end() + 40)]
        if _GCS_AIRWAY_NEG_RIGHT_RE.search(right):
            continue
        return True
    return False


def _has_verbal_unassessable_in_note(text: str) -> bool:
    """Return True if note explicitly documents GCS-T or unassessable verbal response."""
    if _GCS_SCORE_T_NOTE_RE.search(text):
        return True
    for sent in re.split(r"[.!?\n;]+", text):
        if _GCS_VERBAL_CUE_RE.search(sent) and _GCS_VERBAL_UNASSESSABLE_QUOTE_RE.search(sent):
            return True
    return False


def _is_gcs_verbal_unassessable(quotes: list[str], orig_note: str) -> bool:
    """Detect active intubation/tracheostomy or unassessable verbal response for GCS."""
    for q in quotes:
        if q.strip().upper() == "NT" or _GCS_VERBAL_UNASSESSABLE_QUOTE_RE.search(q):
            return True
    if orig_note:
        if _has_active_airway_intervention(orig_note):
            return True
        if _has_verbal_unassessable_in_note(orig_note):
            return True
    else:
        for q in quotes:
            if _has_active_airway_intervention(q):
                return True
    return False


# v0.4.6 polish: Diagnostic/lab test pending or unperformed guard for clinical_judgment enums
# (prevents silent 0-point 'Normal' / '<= normal limit' / 'no_increase' substitution).
_DIAGNOSTIC_TEST_ABSENT_NO_DEFAULT_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("heart_score", "ecg"),
        ("heart_score", "initial_troponin"),
    }
)
_PENDING_CHECK_ENUM_ZERO_DEFAULTS: dict[tuple[str, str], str] = {
    ("heart_score", "ecg"): "Normal",
    ("heart_score", "initial_troponin"): "less than or equal to normal limit",
    ("isth_dic", "fibrin_marker_elevation"): "no_increase",
}
_PENDING_OR_UNPERFORMED_RE = re.compile(
    r"(?:\bpending\b|\bawaiting\b|\bin\s+progress\b"
    r"|\bsent\s+(?:to\s+(?:the\s+)?lab|off)\b"
    r"|\bnot\s+(?:yet\s+)?(?:been\s+)?(?:result(?:ed)?|perform(?:ed)?|done|obtain(?:ed)?)\b"
    r"|\bnot\s+(?:yet\s+)?avail(?:able)?\b"
    r"|(?<![^\W\d_])(?:очікує\w*|ожидает\w*|ще\s+не\s+готов\w*|ещ[её]\s+не\s+готов\w*"
    r"|в\s+робот[іи]|в\s+работе"
    r"|не\s+(?:було\s+|было\s+|была\s+)?(?:викон(?:ан|ув)\w*|выполн(?:ен|я)\w*)"
    r"|не\s+(?:проводил\w*|робил\w*|делал\w*|получен\w*|отриман\w*"
    r"|сдава\w*|здава\w*|знімал\w*|снимал\w*|брал\w*))(?![^\W\d_]))",
    re.IGNORECASE,
)
_ORDERED_TEST_RE = re.compile(r"\bordered\b", re.IGNORECASE)
_TEST_RESULT_PRESENT_RE = re.compile(
    r"(?:\b(?:negative|normal|unremarkable|within\s+normal|sinus\s+rhythm|"
    r"show(?:s|ed|ing)?|return(?:s|ed)|demonstrat(?:es?|ed))\b|[<>]=?\s*\d"
    r"|(?<![^\W\d_])(?:в\s+норм[іе]|нормальн\w*|негативн\w*|отрицательн\w*|"
    r"без\s+патолог\w*)(?![^\W\d_]))",
    re.IGNORECASE,
)


def _clause_has_pending_or_unperformed(text: str) -> bool:
    """Return True if a quote or local clause states a test is pending/unperformed."""
    if _PENDING_OR_UNPERFORMED_RE.search(text):
        return True
    if _ORDERED_TEST_RE.search(text) and not _TEST_RESULT_PRESENT_RE.search(text):
        return True
    return False


def _is_test_pending_or_unperformed(
    quotes: list[str],
    found_spans: list[tuple[int, int, int, int, str]],
    orig_note: str,
) -> bool:
    """Detect pending/unperformed diagnostic test in quotes or local span clauses."""
    for q in quotes:
        if _clause_has_pending_or_unperformed(q):
            return True
    if not orig_note:
        return False
    for _, _, orig_start, orig_end, _ in found_spans:
        clause_start = (
            max((orig_note.rfind(sep, 0, orig_start) for sep in ".!?;,\n"), default=-1) + 1
        )
        clause_end_candidates = [
            idx for sep in ".!?;,\n" if (idx := orig_note.find(sep, orig_end)) != -1
        ]
        clause_end = min(clause_end_candidates, default=len(orig_note))
        clause = orig_note[clause_start:clause_end]
        # Avoid bleeding across "and <other test> is pending" when this test has a normal result.
        if _TEST_RESULT_PRESENT_RE.search(clause):
            continue
        if _clause_has_pending_or_unperformed(clause):
            return True
    return False
_WEIGHT_DOSE_RATIO_RIGHT_RE = re.compile(
    r"^\s*(?:mg|mcg|ug|g|ml|l|u|iu|units?|meq|mmol|мг|мкг|г|мл|од|мо|ед|ме)?\s*"
    r"(?:/|\bper\s+|\bна\s+)(?:kg|kgs|kilograms?|кг|g|grams?|г|lbs?|pounds?)(?![^\W\d_])",
    re.IGNORECASE,
)
_WEIGHT_UNIT_PREFIX_DOSE_RE = re.compile(r"(?:/|\bper|\bна)\s*$", re.IGNORECASE)
_FAMILY_PATIENT_BREAK_RE = re.compile(
    r"\b(?:patient\s+(?:has|had|with|presents|reports|endorses)|"
    r"пацієнт\s+має|у\s+пацієнта|пациент\s+имеет|у\s+пациента)\b",
    re.IGNORECASE,
)

_TARGET_MARKERS: tuple[str, ...] = (
    "target height",
    "ideal body weight",
    "goal weight",
    "goal bp",
    "normal limit is",
)

_WEIGHT_DELTA_RIGHT_RE = re.compile(
    r"(?:^\s*(?:of\s+)?"
    r"(?:(?:unintentional|intentional|recent|progressive|significant|marked|gradual|"
    r"further|additional|documented|reported)\s+)*"
    r"(?:weight[\s-]+)?(?:loss|gain|reduction|decrease|change)\b"
    r"|^\s*(?:ваги|веса|схуд\w*|похуд\w*|втрат\w*|потер\w*|меньше|менше|больше|більше|"
    r"сброс\w*|набра\w*)(?![^\W\d_]))",
    re.IGNORECASE,
)
_WEIGHT_DELTA_LEFT_RE = re.compile(
    r"(?:"
    r"\b(?:lost|gained|losing|gaining|down|dropped|"
    r"decreased(?:\s+by)?|reduced(?:\s+by)?|increased(?:\s+by)?)\s+"
    r"(?:about|approx\.?|approximately|nearly|almost|over|around|~)?\s*[-+]?\s*$"
    r"|\b(?:weight[\s-]+(?:loss|gain|reduction|decrease|change)|delta[\s-]+weight|"
    r"loss|gain|decrease|reduction|increase)\s+of\s*"
    r"(?:about|approx\.?|approximately|nearly|almost|over|around|~)?\s*[-+]?\s*$"
    r"|\b(?:delta[\s-]+weight|weight[\s-]+(?:loss|gain|reduction|decrease|change))\s*[:=]?\s*[-+]?\s*$"
    r"|\b(?:потеря\s+веса|снижение\s+веса|прибавка\s+веса|втрата\s+ваги|зниження\s+ваги|набір\s+ваги|"
    r"схудненн\w*|похудени\w*)"
    r"(?:\s+на)?\s*[:=]?\s*(?:около|близько|~)?\s*[-+]?\s*$"
    r"|\b(?:похудел[а]?|набрал[а]?|прибавил[а]?|сбросил[а]?|скинув|скинула|"
    r"схуд(?:ла|нув|нула)?|набрав)\s+(?:на\s*)?(?:около|близько|~)?\s*[-+]?\s*$"
    r"|\b(?:втрат\w*|потер\w*)(?:\s+на)?\s*(?:около|близько|~)?\s*[-+]?\s*$"
    r")",
    re.IGNORECASE,
)
_WEIGHT_DELTA_IN_QUOTE_RE = re.compile(
    r"(?:\b(?:weight[\s-]+(?:loss|gain|reduction|decrease|change)|delta[\s-]+weight|"
    r"lost\s+\d|gained\s+\d|down\s+\d|dropped\s+\d)\b"
    r"|\b(?:потеря\s+веса|снижение\s+веса|прибавка\s+веса|втрата\s+ваги|зниження\s+ваги|набір\s+ваги|"
    r"схудненн\w*|похудени\w*|"
    r"(?:похудел[а]?|набрал[а]?|прибавил[а]?|сбросил[а]?|скинув|скинула|схуд(?:ла|нув|нула)?|набрав)"
    r"\s+(?:на\s+)?\d|"
    r"(?:втрат\w*|потер\w*)(?:\s+на)?\s+\d|"
    r"на\s+\d+(?:[.,]\d+)?\s*кг\s*(?:похуд\w*|схуд\w*|меньше|менше|больше|більше|сброс\w*|набра\w*)))",
    re.IGNORECASE,
)
_BIRTH_WEIGHT_DIRECT_LEFT_RE = re.compile(
    r"(?:\bborn\s+at(?:\s+(?:a\s+)?weight\s+of)?\s*"
    r"(?:about|approx\.?|approximately|~)?\s*$"
    r"|\b(?:родился|родилась|народився|народилася)\s+(?:с\s+весом|з\s+вагою)\s*"
    r"(?:около|близько|~)?\s*$)",
    re.IGNORECASE,
)
_BIRTH_WEIGHT_LABEL_LEFT_RE = re.compile(
    r"\b(?:birth\s*weight|birthweight|weight\s+at\s+birth|"
    r"(?:вес|масса)(?:\s+тела)?\s+при\s+рождении|"
    r"(?:вага|маса)(?:\s+тіла)?\s+при\s+народженні)\b[^.;,]*$",
    re.IGNORECASE,
)
_BIRTH_WEIGHT_CLAUSE_BREAK_RE = re.compile(
    r"\b(?:and|but|now|current(?:ly)?|а|но|але|сейчас|зараз|тепер)\b",
    re.IGNORECASE,
)
_BIRTH_WEIGHT_RIGHT_RE = re.compile(
    r"^\s*\(?\s*(?:at\s+birth|при\s+рождении|при\s+народженні)\b",
    re.IGNORECASE,
)
_BIRTH_WEIGHT_IN_QUOTE_RE = re.compile(
    r"\b(?:birth\s*weight|birthweight|weight\s+at\s+birth|at\s+birth|born\s+at|"
    r"(?:вес|масса)(?:\s+тела)?\s+при\s+рождении|родился\s+с\s+весом|родилась\s+с\s+весом|"
    r"(?:вага|маса)(?:\s+тіла)?\s+при\s+народженні|народився\s+з\s+вагою|народилася\s+з\s+вагою)\b",
    re.IGNORECASE,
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


def normalize_with_mapping(text: str) -> tuple[str, list[int]]:
    """Normalize text for grounding and return (normalized_str, norm_to_orig_indices).

    Every index `i` in `normalized_str` maps via `norm_to_orig[i]` to the exact
    character offset in the original unnormalized `text`.
    """
    stage1_chars: list[str] = []
    stage1_orig: list[int] = []

    idx = 0
    text_len = len(text)
    while idx < text_len:
        ch = text[idx]
        if ch in _INVISIBLE_CHARS:
            idx += 1
            continue
        # P1-2: Normalize base-10 superscript and star exponents strictly BEFORE NFKC
        # so "10⁹" becomes "10^9" (not "109") while preserving exact orig_idx mapping
        # and leaving non-base-10 superscripts like "m²" untouched.
        if text[idx : idx + 2] == "10":
            rem = text[idx + 2 :]
            if rem.startswith("\u00b9\u00b2"):
                stage1_chars.extend(("1", "0", "^", "1", "2"))
                stage1_orig.extend((idx, idx + 1, idx + 2, idx + 2, idx + 3))
                idx += 4
                continue
            if rem.startswith("\u2079"):
                stage1_chars.extend(("1", "0", "^", "9"))
                stage1_orig.extend((idx, idx + 1, idx + 2, idx + 2))
                idx += 3
                continue
            if rem.startswith("\u00b3"):
                stage1_chars.extend(("1", "0", "^", "3"))
                stage1_orig.extend((idx, idx + 1, idx + 2, idx + 2))
                idx += 3
                continue
            if rem.startswith("*12") and (len(rem) == 3 or not rem[3].isdigit()):
                stage1_chars.extend(("1", "0", "^", "1", "2"))
                stage1_orig.extend((idx, idx + 1, idx + 2, idx + 3, idx + 4))
                idx += 5
                continue
            if rem.startswith("*9") and (len(rem) == 2 or not rem[2].isdigit()):
                stage1_chars.extend(("1", "0", "^", "9"))
                stage1_orig.extend((idx, idx + 1, idx + 2, idx + 3))
                idx += 4
                continue
            if rem.startswith("*3") and (len(rem) == 2 or not rem[2].isdigit()):
                stage1_chars.extend(("1", "0", "^", "3"))
                stage1_orig.extend((idx, idx + 1, idx + 2, idx + 3))
                idx += 4
                continue
        # Group combining marks with their base character so NFD->NFC composition
        # (e.g. Cyrillic и + U+0306 -> й) matches NFC quotes while keeping exact orig_idx.
        cluster_end = idx + 1
        while cluster_end < text_len and unicodedata.combining(text[cluster_end]) != 0:
            cluster_end += 1
        cluster = text[idx:cluster_end]
        if len(cluster) > 1:
            cluster = unicodedata.normalize("NFC", cluster)
        for c in cluster:
            pre_mapped = _QUOTE_APOSTROPHE_MAP.get(c, c)
            nfkc = unicodedata.normalize("NFKC", pre_mapped)
            for sub_ch in nfkc:
                mapped = _QUOTE_APOSTROPHE_MAP.get(sub_ch, sub_ch)
                for folded in mapped.casefold():
                    stage1_chars.append(folded)
                    stage1_orig.append(idx)
        idx = cluster_end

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


def _find_all_spans(
    norm_note: str,
    norm_to_orig: list[int],
    raw_quote: str,
) -> list[tuple[int, int, int, int]]:
    """Find all occurrences of normalized quote in norm_note."""
    norm_quote = normalize_for_grounding(raw_quote)
    if not norm_quote:
        return []
    spans: list[tuple[int, int, int, int]] = []
    start = 0
    while True:
        idx = norm_note.find(norm_quote, start)
        if idx == -1:
            break
        norm_end = idx + len(norm_quote)
        orig_start = norm_to_orig[idx]
        orig_end = norm_to_orig[norm_end - 1] + 1
        spans.append((idx, norm_end, orig_start, orig_end))
        start = idx + 1
    return spans


def _is_disallowed_weight_context(
    norm_note: str,
    norm_start: int,
    norm_end: int,
) -> tuple[bool, str]:
    """Return (True, reason) if weight span is a weight delta, birth-weight, or /kg dosage."""
    norm_quote = norm_note[norm_start:norm_end]
    left_ctx = left_sentence_window(norm_note, norm_start, max_chars=55)
    right_ctx = right_sentence_window(norm_note, norm_end, max_chars=55)

    if (
        _WEIGHT_DOSE_RATIO_RE.search(norm_quote)
        or _WEIGHT_DOSE_RATIO_RIGHT_RE.match(right_ctx)
        or (
            _WEIGHT_DOSE_LEFT_RE.search(left_ctx) is not None
            and _WEIGHT_KG_IN_QUOTE_RE.search(norm_quote) is not None
        )
    ):
        return True, "weight-based drug/fluid dosage (/kg) rather than current patient weight"

    bw_label_match = _BIRTH_WEIGHT_LABEL_LEFT_RE.search(left_ctx)
    has_bw_label_left = bool(
        bw_label_match
        and not _BIRTH_WEIGHT_CLAUSE_BREAK_RE.search(left_ctx[bw_label_match.end() :])
    )
    if (
        _BIRTH_WEIGHT_IN_QUOTE_RE.search(norm_quote)
        or _BIRTH_WEIGHT_DIRECT_LEFT_RE.search(left_ctx)
        or has_bw_label_left
        or _BIRTH_WEIGHT_RIGHT_RE.search(right_ctx)
    ):
        return True, "historical birth weight rather than current patient weight"

    if (
        _WEIGHT_DELTA_IN_QUOTE_RE.search(norm_quote)
        or _WEIGHT_DELTA_RIGHT_RE.search(right_ctx)
        or _WEIGHT_DELTA_LEFT_RE.search(left_ctx)
    ):
        return True, "weight change/loss/gain delta rather than current patient weight"

    return False, ""


def _is_relative_age_context(norm_note: str, norm_start: int, norm_end: int) -> bool:
    """Return True if an age span belongs to a relative (e.g. '48-year-old mother')."""
    norm_quote = norm_note[norm_start:norm_end]
    if _AGE_RELATIVE_IN_CLAUSE_RE.search(norm_quote):
        return True
    left_ctx = left_sentence_window(norm_note, norm_start, max_chars=50)
    left_clause = re.split(r"[,;]", left_ctx)[-1]
    if _AGE_RELATIVE_IN_CLAUSE_RE.search(left_clause):
        return True
    right_ctx = right_sentence_window(norm_note, norm_end, max_chars=35)
    if _AGE_RELATIVE_RIGHT_RE.match(right_ctx):
        return True
    return False


def _is_valid_russian_singular_god(
    numeric_val: float | None,
    norm_note: str | None,
    norm_start: int | None,
    norm_end: int | None,
) -> bool:
    """Validate Russian singular 'год' (only 1, 21, 31, ..., no dot, local non-UK clause)."""
    if numeric_val is None or not numeric_val.is_integer():
        return False
    iv = int(numeric_val)
    if iv % 10 != 1 or iv % 100 == 11:
        return False
    if norm_note is not None:
        if norm_start is not None and norm_end is not None:
            near = norm_note[norm_start : min(len(norm_note), norm_end + 4)]
            if _GOD_DOT_RE.search(near):
                return False
            # P2-5: Scope UK/neonatal homograph check to the local clause rather than whole note.
            lwin = left_sentence_window(norm_note, norm_start, max_chars=80)
            rwin = right_sentence_window(norm_note, norm_end, max_chars=40)
            clause_left = re.split(r"[,;]", lwin)[-1]
            clause_right = re.split(r"[,;]", rwin)[0]
            local_clause = f"{clause_left}{norm_note[norm_start:norm_end]}{clause_right}"
            if _UK_OR_NEONATAL_CONTEXT_RE.search(local_clause):
                return False
        elif _UK_OR_NEONATAL_CONTEXT_RE.search(norm_note):
            return False
    return True


def _find_span(
    norm_note: str,
    norm_to_orig: list[int],
    raw_quote: str,
) -> tuple[int, int, int, int] | None:
    """Find normalized quote in norm_note; return (norm_start, norm_end, orig_start, orig_end)."""
    spans = _find_all_spans(norm_note, norm_to_orig, raw_quote)
    return spans[0] if spans else None


_BASE10_EXPONENT_PREFIX_RE = re.compile(r"10\s*(?:\^|\*)\s*\d+\s*$")


def _alias_in_quote(
    norm_quote: str,
    alias: str,
    *,
    disallow_dose_prefix: bool = False,
    require_post_numeric: bool = False,
) -> bool:
    """Check if normalized unit alias appears in norm_quote without false letter substrings."""
    if not alias:
        return False
    escaped = re.escape(alias)
    if require_post_numeric:
        pat = re.compile(rf"(?<=\d){escaped}(?![^\W\d_])")
        return pat.search(norm_quote) is not None
    prefix = r"(?<![^\W\d_])" if (alias[0].isalpha() or alias[0] == "/") else ""
    suffix = r"(?![^\W\d_])" if alias[-1].isalpha() else ""
    pat = re.compile(f"{prefix}{escaped}{suffix}")
    for match in pat.finditer(norm_quote):
        if disallow_dose_prefix and _WEIGHT_UNIT_PREFIX_DOSE_RE.search(norm_quote[: match.start()]):
            continue
        if alias.startswith("/") and _BASE10_EXPONENT_PREFIX_RE.search(norm_quote[: match.start()]):
            continue
        return True
    return False


def _value_present_in_quote(
    norm_quote: str,
    value: float,
    *,
    analyte_id: str | None = None,
    raw_unit: str | None = None,
) -> bool:
    for match in NUMBER_RE.finditer(norm_quote):
        token = match.group(0)
        for num in candidate_grounded_numbers(
            token, norm_quote=norm_quote, analyte_id=analyte_id, raw_unit=raw_unit
        ):
            if abs(num - value) <= 1e-6 * max(1.0, abs(value)):
                return True
    for match in SPACE_THOUSANDS_RE.finditer(norm_quote):
        token = match.group(0).replace(" ", "").replace("\u00a0", "")
        try:
            num = float(token)
        except ValueError:
            continue
        if abs(num - value) <= 1e-6 * max(1.0, abs(value)):
            return True
    return False


_TEMP_ANCHOR_FOR_DEGREE_RE = re.compile(
    r"(?:\b(?:temp\w*|темп\w*|fever|febr\w*)\b|(?<![а-яёіїєґa-z])[tт]°?(?=\s*(?:[:=\-\d]|$)))",
    re.IGNORECASE,
)
_SINGLE_UNIT_VITAL_ANCHOR_RE: dict[str, re.Pattern[str]] = {
    "sbp": re.compile(
        r"(?<![а-яёіїєґa-z])(?:bp|sbp|blood\s+pressure|а[тд]|"
        r"систол[іи]чн\w*\s+(?:ат|ад|тиск\w*|давлен\w*)|"
        r"артер[іи]альн\w*\s+(?:тиск\w*|давлен\w*))(?![а-яёіїєґa-z])",
        re.IGNORECASE,
    ),
    "dbp": re.compile(
        r"(?<![а-яёіїєґa-z])(?:bp|dbp|blood\s+pressure|а[тд]|"
        r"д[іи]астол[іи]чн\w*\s+(?:ат|ад|тиск\w*|давлен\w*)|"
        r"артер[іи]альн\w*\s+(?:тиск\w*|давлен\w*))(?![а-яёіїєґa-z])",
        re.IGNORECASE,
    ),
    "heart_rate": re.compile(
        r"(?<![а-яёіїєґa-z])(?:hr|heart\s+rate|pulse|чсс|пульс\w*)(?![а-яёіїєґa-z])",
        re.IGNORECASE,
    ),
    "respiratory_rate": re.compile(
        r"(?<![а-яёіїєґa-z])(?:rr|resp(?:iratory)?\s+rate|чд(?:р|д)?|"
        r"частота\s+(?:дихання|дыхания))(?![а-яёіїєґa-z])",
        re.IGNORECASE,
    ),
}
_CONFLICTING_UNIT_AFTER_VITAL_RE = re.compile(
    r"^\s*(?:hrs?|hours?|h|ч\.?|час\w*|год\.?|годин\w*|ms|мс|secs?|сек\.?|s|с\.?|"
    r"kg|кг|mg|мг|mmol|ммоль|umol|мкмоль|%|°|cm|см|"
    r"kpa|кпа|meq|мэкв|мекв|ml|мл|"
    r"mm(?!\s*hg)|мм(?!\.?\s*рт))(?![а-яёіїєґa-z])",
    re.IGNORECASE,
)
_SLASH_UNIT_AFTER_VITAL_RE = re.compile(
    r"^\s*((?:[a-zA-Zµμа-яёіїєґА-ЯЁІЇЄҐ]+\.?\s*)?/\s*"
    r"[a-zA-Zµμа-яёіїєґА-ЯЁІЇЄҐ][a-zA-Zµμа-яёіїєґА-ЯЁІЇЄҐ0-9.^²³]*(?:\s*/\s*[a-zA-Z0-9.^²³]+)?)",
)
_CROSS_ANALYTE_UNIT_AFTER_VITAL_RE = re.compile(
    r"^\s*(mm\s*hg|torr|мм\.?\s*рт\.?\s*ст\.?|kpa|кпа|bpm|beats\s+per\s+minute|"
    r"breaths\s+per\s+minute|rpm)(?![а-яёіїєґa-z])",
    re.IGNORECASE,
)
_SBP_DIASTOLIC_PART_RE = re.compile(r"^\s*/\s*\d+(?:[.,]\d+)?")


def _has_conflicting_unit_after_vital(analyte_id: str, after_check: str) -> bool:
    """Return True if a conflicting or cross-analyte unit immediately follows a vital value."""
    check = after_check
    if analyte_id == "sbp":
        check = _SBP_DIASTOLIC_PART_RE.sub("", check, count=1)
    if not check.strip():
        return False
    if _CONFLICTING_UNIT_AFTER_VITAL_RE.match(check) is not None:
        return True
    slash_match = _SLASH_UNIT_AFTER_VITAL_RE.match(check)
    if slash_match is not None:
        slash_token = re.sub(r"\s+", "", slash_match.group(1))
        if resolve_unit_conversion(analyte_id, slash_token) is None:
            return True
    cross_match = _CROSS_ANALYTE_UNIT_AFTER_VITAL_RE.match(check)
    if cross_match is not None:
        cross_token = re.sub(r"\s+", " ", cross_match.group(1).strip())
        if resolve_unit_conversion(analyte_id, cross_token) is None:
            return True
    return False


def _has_calendar_year_preposition(
    norm_quote: str,
    numeric_val: float | None,
    norm_note: str | None,
    norm_start: int | None,
) -> bool:
    """Return True if a short 'р.'/'г.' age token is preceded by a calendar preposition."""
    val_rel, _ = _find_value_span_in_quote(norm_quote, numeric_val)
    if val_rel > 0 and _CALENDAR_YEAR_PREFIX_RE.search(norm_quote[:val_rel]) is not None:
        return True
    if norm_note is not None and norm_start is not None:
        abs_val_start = norm_start + val_rel
        left = norm_note[max(0, abs_val_start - 14) : abs_val_start]
        if _CALENDAR_YEAR_PREFIX_RE.search(left) is not None:
            return True
    return False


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
    *,
    norm_note: str | None = None,
    norm_start: int | None = None,
    norm_end: int | None = None,
    orig_trailing: str | None = None,
    numeric_val: float | None = None,
) -> bool:
    """Return True if extracted unit is grounded in norm_quote (or exempt)."""
    norm_unit = normalize_unit_token(raw_unit)
    quote_for_unit = normalize_si_negative_exponents(norm_quote)

    if policy.analyte_id == "height" and norm_unit == "ft_in":
        return extract_compound_height_parts(norm_quote) is not None

    if policy.analyte_id == "bun" and norm_unit == "mg/dl_urea":
        has_mg_dl = any(
            _alias_in_quote(quote_for_unit, alias) for alias in ("mg/dl", "мг/дл", "mg%")
        )
        if not has_mg_dl:
            return False
        if _UREA_WORD_RE.search(quote_for_unit) is not None:
            return True
        if norm_note is not None and norm_start is not None:
            left_ctx = left_sentence_window(norm_note, norm_start, max_chars=50)
            left_clause = re.split(r"[,;]", left_ctx)[-1]
            if _UREA_WORD_RE.search(left_clause) is not None:
                return True
        return False

    if policy.analyte_id == "inr" and norm_unit in {"", "dimensionless", "ratio", "1", "none"}:
        return True

    if policy.analyte_id == "fio2" and norm_unit in {
        "",
        "fraction",
        "dimensionless",
        "ratio",
        "1",
        "none",
    }:
        trailing_fio2 = (
            norm_note[norm_end : norm_end + 12]
            if norm_note is not None and norm_end is not None
            else ""
        )
        if not _FIO2_PCT_RE.search(quote_for_unit) and not _FIO2_PCT_RE.match(
            trailing_fio2.lstrip()
        ):
            return True

    if policy.analyte_id == "age":
        age_rule = resolve_unit_conversion("age", raw_unit)
        if age_rule is not None and age_rule.unit_from == "years":
            # Homograph guard for 'год' (Ukrainian hours vs Russian singular year).
            uses_god = norm_unit == "год" or (
                _GOD_WORD_RE.search(quote_for_unit) is not None
                and _OTHER_YEAR_UNIT_RE.search(quote_for_unit) is None
            )
            if uses_god and not _is_valid_russian_singular_god(
                numeric_val, norm_note, norm_start, norm_end
            ):
                return False
            # Calendar-year guard for short 'р.' / 'г.' (e.g. "Операція у 19 р.", "в 22 г.").
            uses_short_dot = norm_unit in {"р.", "г."} or (
                _SHORT_YEAR_DOT_RE.search(quote_for_unit) is not None
                and _EXPLICIT_NON_DOT_YEAR_RE.search(quote_for_unit) is None
            )
            if uses_short_dot and _has_calendar_year_preposition(
                norm_quote, numeric_val, norm_note, norm_start
            ):
                return False
            if _AGE_CONSTRUCT_RE.search(norm_quote) is not None:
                if norm_note is not None and norm_end is not None:
                    trailing_aged = norm_note[norm_end : norm_end + 16]
                    if _NON_YEAR_AGE_UNIT_PREFIX_RE.match(trailing_aged) is not None:
                        return False
                return True

    if policy.analyte_id is None:
        return True

    aliases = get_unit_aliases(policy.analyte_id, raw_unit)
    if not aliases:
        # Unrecognized unit is caught deterministically by Gate 2.
        return True
    disallow_dose_prefix = policy.analyte_id == "weight"
    for alias in aliases:
        req_post_num = policy.analyte_id in {"platelets", "wbc"} and alias == "k"
        if _alias_in_quote(
            quote_for_unit,
            alias,
            disallow_dose_prefix=disallow_dose_prefix,
            require_post_numeric=req_post_num,
        ):
            if policy.analyte_id == "age" and alias in {"р.", "г."}:
                if _has_calendar_year_preposition(norm_quote, numeric_val, norm_note, norm_start):
                    continue
            return True

    # P1-9: Bare degree symbol '°' allowed for temperature ONLY with an explicit temperature anchor.
    if (
        policy.analyte_id == "temperature"
        and "°" in quote_for_unit
        and resolve_unit_conversion("temperature", raw_unit) is not None
    ):
        has_temp_anchor = _TEMP_ANCHOR_FOR_DEGREE_RE.search(quote_for_unit) is not None
        if not has_temp_anchor and norm_note is not None and norm_start is not None:
            left_clause = re.split(
                r"[,;]", left_sentence_window(norm_note, norm_start, max_chars=30)
            )[-1]
            has_temp_anchor = _TEMP_ANCHOR_FOR_DEGREE_RE.search(left_clause) is not None
        if has_temp_anchor:
            return True

    # P1-10: Narrow 3-condition exemption for single-unit vitals
    # (sbp, dbp, heart_rate, respiratory_rate).
    if (
        policy.analyte_id in _SINGLE_UNIT_VITAL_ANCHOR_RE
        and numeric_val is not None
        and resolve_unit_conversion(policy.analyte_id, raw_unit) is not None
    ):
        val_rel, val_end = _find_value_span_in_quote(
            norm_quote, numeric_val, analyte_id=policy.analyte_id, raw_unit=raw_unit
        )
        if val_end > val_rel:
            prefix_re = _SINGLE_UNIT_VITAL_ANCHOR_RE[policy.analyte_id]
            if prefix_re.search(norm_quote[:val_rel]) is not None:
                after_in_quote = norm_quote[val_end:]
                trailing_note = ""
                if (
                    norm_note is not None
                    and norm_end is not None
                    and (orig_trailing is None or re.match(r"^[ \t]*[\r\n]", orig_trailing) is None)
                ):
                    trailing_note = norm_note[norm_end : norm_end + 24]
                after_stripped = (
                    _SBP_DIASTOLIC_PART_RE.sub("", after_in_quote, count=1)
                    if policy.analyte_id == "sbp"
                    else after_in_quote
                )
                after_check = after_in_quote if after_stripped.strip() else trailing_note
                if not _has_conflicting_unit_after_vital(policy.analyte_id, after_check):
                    return True

    # Allow bare-number age quotes (e.g. raw_quote="45" in "Пацієнт 45 років")
    # ONLY when norm_quote ends with a digit and an alias of the exact same
    # conversion bucket immediately follows norm_end on the same line.
    if (
        policy.analyte_id == "age"
        and norm_note is not None
        and norm_end is not None
        and re.search(r"\d\s*$", norm_quote) is not None
    ):
        if orig_trailing is not None and re.match(r"^[ \t]*[\r\n]", orig_trailing) is not None:
            return False
        trailing = normalize_si_negative_exponents(norm_note[norm_end : norm_end + 16])
        for alias in aliases:
            if (
                re.match(
                    rf"^[ \t]*(?:-[ \t]*)?{re.escape(alias)}"
                    + (r"(?![^\W\d_])" if alias[-1].isalpha() else ""),
                    trailing,
                )
                is not None
            ):
                if alias == "год" and not _is_valid_russian_singular_god(
                    numeric_val, norm_note, norm_start, norm_end + 4
                ):
                    continue
                return True

    return False


_STANDALONE_NUMERIC_DIGIT_RE = re.compile(r"(?<![a-zа-яёіїєґ])\d")
_NEGATED_QUALITATIVE_NORMAL_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"not\s+(?:within\s+)?normal|not\s+wnl|abnorm\w*|outside\s+normal|"
    r"out\s+of\s+(?:normal\s+)?range|non-?normal|elevated|high|low|decreased|increased|"
    r"не\s+(?:в\s+)?норм\w*|поза\s+меж\w*\s+норм\w*|вне\s+(?:предел\w*\s+)?норм\w*|"
    r"відхилен\w*\s+від\s+норм\w*|отклонен\w*\s+от\s+норм\w*|"
    r"патолог\w*|повышен\w*|підвищен\w*|снижен\w*|знижен\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)
_QUALITATIVE_NORMAL_PHRASE_RE = re.compile(
    r"(?:(?<![a-zа-яёіїєґ])(?:"
    r"within\s+normal\s+limits?|wnl|normal(?:\s+limits?|\s+range)?|unremarkable|"
    r"в\s+норм[еі]|в\s+межах\s+норми|в\s+пределах\s+нормы|"
    r"норм(?:а|альн\w*)|без\s+(?:отклонений|відхилень|патолог\w*)"
    r")(?![a-zа-яёіїєґ])"
    r"|(?:[:=\-—–]\s*|\s+)n(?![a-zа-яёіїєґ0-9/+]))",
    re.IGNORECASE,
)
_PANEL_QUALITATIVE_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "creatinine": (re.compile(r"\bs?cr\b"),),
    "bun": (re.compile(r"\bbun\b"),),
    "sodium": (re.compile(r"\b(?:na\+?|electrolytes?|електроліт\w*|электролит\w*)\b"),),
    "potassium": (re.compile(r"\b(?:k\+?|electrolytes?|електроліт\w*|электролит\w*)\b"),),
    "chloride": (re.compile(r"\b(?:cl-?|electrolytes?|електроліт\w*|электролит\w*)\b"),),
    "bicarbonate": (re.compile(r"\b(?:hco3-?|electrolytes?|електроліт\w*|электролит\w*)\b"),),
    "wbc": (re.compile(r"\b(?:wbc|cbc|оак|зак)\b"),),
    "hemoglobin": (re.compile(r"\b(?:hg?b|cbc|оак|зак)\b"),),
    "platelets": (re.compile(r"\b(?:plt|cbc|оак|зак)\b"),),
    "rbc": (re.compile(r"\b(?:rbc|cbc|оак|зак)\b"),),
}


def _is_qualitative_normal_numeric_quote(norm_quote: str) -> bool:
    """Return True if norm_quote expresses qualitative normality with NO numeric value."""
    if not norm_quote or not norm_quote.strip():
        return False
    if _STANDALONE_NUMERIC_DIGIT_RE.search(norm_quote) is not None:
        return False
    if _NEGATED_QUALITATIVE_NORMAL_RE.search(norm_quote) is not None:
        return False
    return _QUALITATIVE_NORMAL_PHRASE_RE.search(norm_quote) is not None


def _truncate_before_competing_analyte(right_clause: str, target_analyte_id: str) -> str:
    """Stop qualitative-normal scan before any competing analyte anchor (prevents 'and' leaks)."""
    earliest = len(right_clause)
    compatible = (
        {"sbp", "dbp"} if target_analyte_id in {"sbp", "dbp"} else {target_analyte_id}
    )
    target_panel_patterns = {
        p.pattern for p in _PANEL_QUALITATIVE_ANCHORS.get(target_analyte_id, ())
    }
    for mapping, is_panel in (
        (ANALYTE_ANCHOR_PATTERNS, False),
        (_PANEL_QUALITATIVE_ANCHORS, True),
    ):
        for other_id, other_patterns in mapping.items():
            if other_id in compatible:
                continue
            for pat in other_patterns:
                if is_panel and pat.pattern in target_panel_patterns:
                    continue
                m = pat.search(right_clause)
                if m is not None and m.start() < earliest:
                    earliest = m.start()
    return right_clause[:earliest]


def _note_has_qualitative_normal_for_analyte(norm_note: str, policy: FieldPolicy) -> bool:
    """Return True if norm_note describes policy's analyte only via a qualitative normal phrase."""
    analyte_id = policy.analyte_id
    if not analyte_id or not norm_note:
        return False
    patterns: list[re.Pattern[str]] = list(ANALYTE_ANCHOR_PATTERNS.get(analyte_id, ()))
    patterns.extend(_PANEL_QUALITATIVE_ANCHORS.get(analyte_id, ()))
    for term in policy.anchor_terms:
        if term.strip():
            patterns.append(re.compile(rf"\b{re.escape(term.strip().casefold())}\b"))
    if not patterns:
        return False

    for sentence in re.split(r"[.;!?\n]+", norm_note):
        if not sentence.strip():
            continue
        if has_analyte_numeric_mention(sentence, analyte_id):
            continue
        for pat in patterns:
            for match in pat.finditer(sentence):
                right = sentence[match.end() : match.end() + 45]
                right_clause = re.split(r"[,;]", right, maxsplit=1)[0]
                right_clause = _truncate_before_competing_analyte(right_clause, analyte_id)
                candidate = sentence[match.start() : match.end()] + right_clause
                if _is_qualitative_normal_numeric_quote(candidate):
                    return True
    return False


def _record_qualitative_normal_numeric(
    policy: FieldPolicy,
    *,
    spec_slug: str,
    raw_value: Any,
    raw_unit: Any,
    raw_quote: str | None,
    unmentioned_fields: list[str],
    violations: list[GuardViolation],
    clinical_flags: list[ClinicalFlag],
) -> None:
    """Fail-closed handler for numeric fields described only as qualitatively normal."""
    clinical_flags.append(
        ClinicalFlag(
            field_name=policy.name,
            analyte_id=policy.analyte_id or policy.name,
            flag_code="qualitative_normal_abstains_numeric",
            severity="warning",
            message=(
                f"Numeric field '{policy.name}' is described only qualitatively as normal "
                "without an explicit measurement; no midpoint or default number was substituted."
            ),
        )
    )
    if (
        raw_value is None
        and (spec_slug, policy.name) in DISCRETE_NUMERIC_BOUND_PROBES
    ):
        if policy.name not in unmentioned_fields:
            unmentioned_fields.append(policy.name)
        return
    if raw_value is not None:
        msg = (
            f"Numeric field '{policy.name}' only has a qualitative normal phrase ({raw_quote!r}) "
            "with no numeric value; do not substitute a midpoint or default number — "
            "return status='not_mentioned' with value=null and unit=null."
        )
    else:
        msg = (
            f"Required numeric field '{policy.name}' is described only qualitatively as normal "
            "with no numeric measurement; abstaining fail-closed without substituting a value."
        )
    violations.append(
        GuardViolation(
            gate="grounding_guard",
            field_name=policy.name,
            code="qualitative_normal_numeric_not_allowed",
            message=msg,
            extracted_value=raw_value,
            extracted_unit=raw_unit if isinstance(raw_unit, str) else None,
            raw_quote=raw_quote,
        )
    )


def _tabular_row_min_norm_pos(
    tabular_info: TabularLabInfo | None,
    norm_to_orig: list[int],
    norm_idx: int,
) -> int:
    """Return the minimum normalized index of the tabular row containing norm_idx, or 0."""
    if tabular_info is None or not tabular_info.rows or not norm_to_orig:
        return 0
    clamped = min(max(0, norm_idx), len(norm_to_orig) - 1)
    bounds = tabular_info.row_bounds_for_offset(norm_to_orig[clamped])
    if bounds is None:
        return 0
    return bisect.bisect_left(norm_to_orig, bounds[0])


def _validate_numeric_field(
    policy: FieldPolicy,
    field_data: dict[str, Any],
    norm_note: str,
    norm_to_orig: list[int],
    temporal_mode: TemporalMode,
    normalized_params: dict[str, float | int | bool | str],
    verified_spans: list[VerifiedEvidenceSpan],
    violations: list[GuardViolation],
    clinical_flags: list[ClinicalFlag],
    temporal_resolution_box: list[TemporalResolution],
    anchor_counts: list[int],
    orig_note: str | None = None,
    used_spans: set[tuple[int, int]] | None = None,
    *,
    spec_slug: str = "",
    unmentioned_fields: list[str] | None = None,
    tabular_info: TabularLabInfo | None = None,
) -> None:
    status = field_data.get("status")
    raw_quote = field_data.get("raw_quote")
    raw_value = field_data.get("value")
    raw_unit = field_data.get("unit")
    unmentioned_sink = unmentioned_fields if unmentioned_fields is not None else []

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
        if isinstance(raw_quote, str) and raw_quote.strip():
            if raw_value is None and raw_unit is None:
                qn_spans = _find_all_spans(norm_note, norm_to_orig, raw_quote)
                if qn_spans:
                    q_start, q_end, o_start, o_end = qn_spans[0]
                    if _is_qualitative_normal_numeric_quote(norm_note[q_start:q_end]):
                        verified_spans.append(
                            VerifiedEvidenceSpan(
                                field_name=policy.name,
                                raw_quote=raw_quote,
                                start_offset=o_start,
                                end_offset=o_end,
                            )
                        )
                        if policy.allow_not_mentioned:
                            clinical_flags.append(
                                ClinicalFlag(
                                    field_name=policy.name,
                                    analyte_id=policy.analyte_id or policy.name,
                                    flag_code="qualitative_normal_abstains_numeric",
                                    severity="warning",
                                    message=(
                                        f"Optional numeric field '{policy.name}' is qualitatively "
                                        "normal with no number; left unfilled."
                                    ),
                                )
                            )
                            return
                        _record_qualitative_normal_numeric(
                            policy,
                            spec_slug=spec_slug,
                            raw_value=None,
                            raw_unit=None,
                            raw_quote=raw_quote,
                            unmentioned_fields=unmentioned_sink,
                            violations=violations,
                            clinical_flags=clinical_flags,
                        )
                        return
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="quote_not_found",
                    message=(
                        f"Numeric field '{policy.name}' has status='not_mentioned' "
                        "and must have null raw_quote."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return
        if raw_value is not None or raw_unit is not None:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=(
                        f"Numeric field '{policy.name}' has status='not_mentioned' "
                        "and must have value=null and unit=null."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote if isinstance(raw_quote, str) else None,
                )
            )
            return
        if policy.allow_not_mentioned:
            return
        if _note_has_qualitative_normal_for_analyte(norm_note, policy):
            _record_qualitative_normal_numeric(
                policy,
                spec_slug=spec_slug,
                raw_value=None,
                raw_unit=None,
                raw_quote=None,
                unmentioned_fields=unmentioned_sink,
                violations=violations,
                clinical_flags=clinical_flags,
            )
            return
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

    if (
        status == "absent"
        and raw_value is None
        and isinstance(raw_quote, str)
        and raw_quote.strip()
    ):
        qn_spans = _find_all_spans(norm_note, norm_to_orig, raw_quote)
        if qn_spans:
            q_start, q_end, o_start, o_end = qn_spans[0]
            if _is_qualitative_normal_numeric_quote(norm_note[q_start:q_end]):
                verified_spans.append(
                    VerifiedEvidenceSpan(
                        field_name=policy.name,
                        raw_quote=raw_quote,
                        start_offset=o_start,
                        end_offset=o_end,
                    )
                )
                if policy.allow_not_mentioned:
                    clinical_flags.append(
                        ClinicalFlag(
                            field_name=policy.name,
                            analyte_id=policy.analyte_id or policy.name,
                            flag_code="qualitative_normal_abstains_numeric",
                            severity="warning",
                            message=(
                                f"Optional numeric field '{policy.name}' is qualitatively "
                                "normal with no number; left unfilled."
                            ),
                        )
                    )
                    return
                _record_qualitative_normal_numeric(
                    policy,
                    spec_slug=spec_slug,
                    raw_value=None,
                    raw_unit=None,
                    raw_quote=raw_quote,
                    unmentioned_fields=unmentioned_sink,
                    violations=violations,
                    clinical_flags=clinical_flags,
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

    all_spans = _find_all_spans(norm_note, norm_to_orig, raw_quote)
    if not all_spans:
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="quote_not_found",
                message=(
                    f"raw_quote for '{policy.name}' was not found verbatim in Patient Note."
                ),
                extracted_value=raw_value,
                extracted_unit=raw_unit,
                raw_quote=raw_quote,
            )
        )
        return

    norm_unit = normalize_unit_token(raw_unit)
    is_compound_height = policy.analyte_id == "height" and norm_unit == "ft_in"
    numeric_val_hint: float | None = (
        float(raw_value)
        if not is_compound_height
        and isinstance(raw_value, (int, float))
        and not isinstance(raw_value, bool)
        else None
    )

    if policy.analyte_id == "weight":
        span = None
        disallowed_reason = ""
        for candidate in all_spans:
            bad, reason = _is_disallowed_weight_context(norm_note, candidate[0], candidate[1])
            if not bad:
                span = candidate
                break
            if not disallowed_reason:
                disallowed_reason = reason
        if span is None:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="non_patient_target_value",
                    message=(
                        f"Quote for '{policy.name}' refers to {disallowed_reason}."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return
    elif len(all_spans) > 1:
        # RT-14: Resolve duplicate quote spans by selecting the first candidate that
        # passes analyte-anchor / relative-age checks, preferring unused spans.
        def _span_valid(cand: tuple[int, int, int, int]) -> bool:
            c_start, c_end, _, _ = cand
            if policy.analyte_id == "age" and _is_relative_age_context(norm_note, c_start, c_end):
                return False
            passed, _vac = check_analyte_anchor_detail(
                norm_note,
                c_start,
                c_end,
                policy.analyte_id,
                numeric_val_hint,
                extra_anchors=policy.anchor_terms,
                min_left_pos=_tabular_row_min_norm_pos(tabular_info, norm_to_orig, c_start),
            )
            return passed

        used = used_spans or set()
        unused_valid = [c for c in all_spans if (c[0], c[1]) not in used and _span_valid(c)]
        any_valid = [c for c in all_spans if _span_valid(c)]
        if unused_valid:
            span = unused_valid[0]
        elif any_valid:
            span = any_valid[0]
        else:
            span = all_spans[0]
    else:
        span = all_spans[0]

    norm_start, norm_end, orig_start, orig_end = span
    norm_quote = norm_note[norm_start:norm_end]
    if used_spans is not None:
        used_spans.add((norm_start, norm_end))
    verified_spans.append(
        VerifiedEvidenceSpan(
            field_name=policy.name,
            raw_quote=raw_quote,
            start_offset=orig_start,
            end_offset=orig_end,
        )
    )

    numeric_val: float | None = None
    is_room_air_fio2 = False

    if is_compound_height:
        if extract_compound_height_parts(norm_quote) is None:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=(
                        f"Compound height field '{policy.name}' with unit='ft_in' requires "
                        "valid feet and inches components in raw_quote."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return
    else:
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            if _is_qualitative_normal_numeric_quote(norm_quote):
                _record_qualitative_normal_numeric(
                    policy,
                    spec_slug=spec_slug,
                    raw_value=raw_value,
                    raw_unit=raw_unit,
                    raw_quote=raw_quote,
                    unmentioned_fields=unmentioned_sink,
                    violations=violations,
                    clinical_flags=clinical_flags,
                )
                return
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=f"Numeric field '{policy.name}' requires a numeric value.",
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return
        numeric_val = float(raw_value)
        is_room_air_fio2 = _is_valid_room_air_fio2(
            policy,
            norm_quote,
            numeric_val,
            raw_unit if isinstance(raw_unit, str) else None,
        )
        if (
            policy.analyte_id == "fio2"
            and _O2_FLOW_RATE_RE.search(norm_quote) is not None
            and _EXPLICIT_FIO2_TOKEN_RE.search(norm_quote) is None
        ):
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="unknown_or_incompatible_unit",
                    message=(
                        "Cannot infer FiO2 from oxygen flow rate (L/min / л/мин / л/хв); "
                        "an explicit FiO2 value or room air is required."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return
        if not is_room_air_fio2 and not _value_present_in_quote(
            norm_quote,
            numeric_val,
            analyte_id=policy.analyte_id,
            raw_unit=raw_unit if isinstance(raw_unit, str) else None,
        ):
            if _is_qualitative_normal_numeric_quote(norm_quote):
                _record_qualitative_normal_numeric(
                    policy,
                    spec_slug=spec_slug,
                    raw_value=raw_value,
                    raw_unit=raw_unit,
                    raw_quote=raw_quote,
                    unmentioned_fields=unmentioned_sink,
                    violations=violations,
                    clinical_flags=clinical_flags,
                )
                return
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=(
                        f"Extracted value {raw_value!r} for '{policy.name}' does not appear "
                        "in raw_quote."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return

    if policy.analyte_id == "age" and _is_relative_age_context(norm_note, norm_start, norm_end):
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="family_history_disallowed",
                message=(
                    f"Age quote for '{policy.name}' refers to a relative rather than the patient."
                ),
                extracted_value=raw_value,
                extracted_unit=raw_unit,
                raw_quote=raw_quote,
            )
        )
        return

    if policy.analyte_id in {"platelets", "wbc"}:
        orig_quote = orig_note[orig_start:orig_end] if orig_note is not None else raw_quote
        bad_unit = isinstance(raw_unit, str) and _LOWERCASE_G_PER_L_RE.match(raw_unit.strip())
        bad_quote_unit = (
            _LOWERCASE_G_PER_L_IN_QUOTE_RE.search(orig_quote) is not None
            and _VALID_CELL_COUNT_UNIT_RE.search(orig_quote) is None
        )
        if bad_unit or bad_quote_unit:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="unit_not_in_quote",
                    message=(
                        f"Lowercase 'г/л'/'g/l' denotes grams per liter, not Giga/L ('Г/л'/'G/L') "
                        f"required for '{policy.name}'."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return

    if policy.analyte_id == "height":
        height_rule = resolve_unit_conversion("height", raw_unit)
        if height_rule is not None and height_rule.unit_from in {"ft", "in"}:
            height_window = norm_note[max(0, norm_start - 8) : min(len(norm_note), norm_end + 12)]
            if (
                extract_compound_height_parts(norm_quote) is not None
                or extract_compound_height_parts(height_window) is not None
            ):
                violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name=policy.name,
                        code="unknown_or_incompatible_unit",
                        message=(
                            "Compound imperial height (e.g. 5'10\" or 5 ft 10 in) cannot be "
                            "truncated to unit='ft'/'in'; re-extract full quote with unit='ft_in'."
                        ),
                        extracted_value=raw_value,
                        extracted_unit=raw_unit,
                        raw_quote=raw_quote,
                    )
                )
                return

    orig_trailing = orig_note[orig_end : orig_end + 16] if orig_note is not None else None
    if not is_room_air_fio2 and not _check_numeric_unit_in_quote(
        policy,
        norm_quote,
        raw_unit,
        norm_note=norm_note,
        norm_start=norm_start,
        norm_end=norm_end,
        orig_trailing=orig_trailing,
        numeric_val=numeric_val,
    ):
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="unit_not_in_quote",
                message=(
                    f"Extracted unit {raw_unit!r} for '{policy.name}' is not grounded in raw_quote."
                ),
                extracted_value=raw_value,
                extracted_unit=raw_unit,
                raw_quote=raw_quote,
            )
        )
        return

    if policy.name == "ast_uln":
        uln_left = left_sentence_window(norm_note, norm_start, max_chars=45)
        uln_right = right_sentence_window(norm_note, norm_end, max_chars=45)
        if _ULN_MARKER_RE.search(f"{uln_left}{norm_quote}{uln_right}") is None:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="analyte_anchor_mismatch",
                    message=(
                        "Field 'ast_uln' requires an explicit upper-limit-of-normal / reference "
                        "marker (e.g. ULN, upper limit, normal limit, reference, норма, ВМН)."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            return

    if policy.name != "ast_uln":
        target_left = norm_note[max(0, norm_start - 40) : norm_start]
        target_right = norm_note[norm_end : min(len(norm_note), norm_end + 40)]
        target_window = f"{target_left}{norm_quote}{target_right}"
        same_clause_left = re.split(r"[(),;]", target_left)[-1]
        same_clause_right = re.split(r"[(),;]", target_right)[0]
        same_clause_window = f"{same_clause_left}{norm_quote}{same_clause_right}"
        hit_target = False
        for marker in _TARGET_MARKERS:
            if marker == "normal limit is":
                if marker in same_clause_window:
                    hit_target = True
                    break
            elif marker in target_window:
                hit_target = True
                break
        if hit_target:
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

        if (
            tabular_info is not None
            and tabular_info.reference_spans
            and numeric_val is not None
            and norm_to_orig
        ):
            val_rel, val_end_rel = _find_value_span_in_quote(norm_quote, numeric_val)
            val_norm_start = norm_start + val_rel
            val_norm_end = norm_start + max(val_rel, val_end_rel - 1)
            if val_norm_start < len(norm_to_orig):
                orig_val_start = norm_to_orig[val_norm_start]
                orig_val_end = norm_to_orig[min(val_norm_end, len(norm_to_orig) - 1)] + 1
                if tabular_info.is_in_reference_span(orig_val_start, orig_val_end):
                    violations.append(
                        GuardViolation(
                            gate="grounding_guard",
                            field_name=policy.name,
                            code="non_patient_target_value",
                            message=(
                                f"Quote for '{policy.name}' extracts a value from a tabular "
                                "reference-range column rather than a patient measurement."
                            ),
                            extracted_value=raw_value,
                            extracted_unit=raw_unit,
                            raw_quote=raw_quote,
                        )
                    )
                    return

    anchor_passed, anchor_vacuous = check_analyte_anchor_detail(
        norm_note,
        norm_start,
        norm_end,
        policy.analyte_id,
        numeric_val,
        extra_anchors=policy.anchor_terms,
        min_left_pos=_tabular_row_min_norm_pos(tabular_info, norm_to_orig, norm_start),
    )
    anchor_counts[0] += 1
    if anchor_vacuous:
        anchor_counts[1] += 1
    if not anchor_passed:
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="analyte_anchor_mismatch",
                message=(
                    f"Quote for '{policy.name}' is not anchored to target analyte "
                    f"'{policy.analyte_id}' (nearest preceding anchor belongs to another analyte "
                    "or is missing)."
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
            if has_analyte_numeric_mention(norm_note[:norm_start], policy.analyte_id):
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
            temporal_resolution_box[0] = "temporally_unresolved"
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id or policy.name,
                    flag_code="temporally_unresolved",
                    canonical_value=numeric_val,
                    canonical_unit=raw_unit if isinstance(raw_unit, str) else None,
                    severity="warning",
                )
            )
    elif temporal_mode == "latest_current":
        if any(m in temporal_window for m in _ARCHIVAL_MARKERS):
            if has_analyte_numeric_mention(norm_note[norm_end:], policy.analyte_id):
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

    if not is_compound_height and numeric_val is not None:
        normalized_params[policy.name] = numeric_val


_GENERIC_ABSENT_QUOTE_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:significant\s+|pertinent\s+|relevant\s+|known\s+|specific\s+)?(?:past\s+)?medical\s+history"
    r"|no\s+specific\s+history"
    r"|(?:the\s+)?(?:rest\s+of\s+)?(?:the\s+)?physical\s+exam(?:ination)?s?\s+(?:was|were)\s+unremarkable"
    r"|otherwise\s+unremarkable"
    r"|pmh\s*:?\s*none"
    r")\b",
    re.IGNORECASE,
)


def _criterion_right_window(
    norm_note: str,
    norm_end: int,
    norm_quote: str,
    *,
    orig_note: str | None = None,
    orig_end: int | None = None,
    norm_to_orig: list[int] | None = None,
    max_chars: int = 40,
) -> str:
    """Return right sentence window unless norm_quote ends a sentence or orig_note breaks line."""
    if norm_quote.rstrip(" \"')]}»").endswith((".", "!", "?")):
        return ""
    if orig_note is not None and orig_end is not None:
        if re.match(r"^[ \t]*[\r\n]", orig_note[orig_end : orig_end + 16]) is not None:
            return ""
    return right_sentence_window(
        norm_note,
        norm_end,
        max_chars=max_chars,
        orig_text=orig_note,
        norm_to_orig=norm_to_orig,
    )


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
    orig_note: str | None = None,
    spec_slug: str = "",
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

        if raw_value is not None:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name=policy.name,
                    code="value_not_in_quote",
                    message=(
                        f"Field '{policy.name}' has status='not_mentioned' and must have "
                        "value=null."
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
                    canonical_unit=None,
                    severity="warning",
                )
            )
            return

        # strict_clinical: delegate clinical_judgment fields to operator PARTIAL
        # without injecting a fake default_value into normalized_params.
        if is_judgment:
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id or policy.name,
                    flag_code="incomplete_score_unmentioned_criteria",
                    canonical_value=None,
                    canonical_unit=None,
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
                canonical_unit=None,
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

    def _extract_family_ctx(n_start: int, n_end: int) -> str:
        f_left = left_sentence_window(
            norm_note,
            n_start,
            max_chars=160,
            orig_text=orig_note,
            norm_to_orig=norm_to_orig,
        )
        f_left = _FAMILY_PATIENT_BREAK_RE.split(f_left)[-1]
        return f"{f_left}{norm_note[n_start:n_end]}"

    found_spans: list[tuple[int, int, int, int, str]] = []
    for q in quotes:
        all_q_spans = _find_all_spans(norm_note, norm_to_orig, q)
        if not all_q_spans:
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
        chosen = all_q_spans[0]
        if len(all_q_spans) > 1:
            for cand in all_q_spans:
                c_start, c_end, _, c_orig_end = cand
                c_quote = norm_note[c_start:c_end]
                c_left = left_sentence_window(
                    norm_note,
                    c_start,
                    max_chars=160,
                    orig_text=orig_note,
                    norm_to_orig=norm_to_orig,
                )
                c_right = _criterion_right_window(
                    norm_note,
                    c_end,
                    c_quote,
                    orig_note=orig_note,
                    orig_end=c_orig_end,
                    norm_to_orig=norm_to_orig,
                    max_chars=40,
                )
                c_comb = f"{c_left}{c_quote}"
                if status == "present" and raw_value is True and not policy.name.startswith(
                    "absence_of_"
                ):
                    c_neg = has_negation_without_override(
                        c_comb, norm_quote=c_quote, right_window=c_right
                    ) or has_post_negation(c_right)
                    c_fh = (
                        not policy.allow_family_history
                        and has_family_history_marker(_extract_family_ctx(c_start, c_end))
                    )
                    if not c_neg and not c_fh:
                        chosen = cand
                        break
                elif status == "absent":
                    if has_explicit_negation_evidence(c_left, c_quote, c_right):
                        chosen = cand
                        break
        found_spans.append((*chosen, q))

    for _, _, orig_start, orig_end, q in found_spans:
        verified_spans.append(
            VerifiedEvidenceSpan(
                field_name=policy.name,
                raw_quote=q,
                start_offset=orig_start,
                end_offset=orig_end,
            )
        )

    if (
        spec_slug == "gcs"
        and policy.name == "verbal_response"
        and _is_gcs_verbal_unassessable(quotes, orig_note or norm_note)
    ):
        unmentioned_fields.append(policy.name)
        clinical_flags.append(
            ClinicalFlag(
                field_name=policy.name,
                analyte_id=policy.analyte_id or policy.name,
                flag_code="unassessable_airway_or_not_assessed",
                canonical_value=None,
                canonical_unit=None,
                severity="warning",
                message=(
                    "GCS verbal_response is unassessable due to active airway intervention "
                    "(intubation/tracheostomy) or explicit non-assessment; degraded to PARTIAL."
                ),
            )
        )
        return

    zero_default = _PENDING_CHECK_ENUM_ZERO_DEFAULTS.get((spec_slug, policy.name))
    if (
        zero_default is not None
        and missing_criterion_policy == "strict_clinical"
        and (raw_value is None or raw_value == zero_default)
        and _is_test_pending_or_unperformed(quotes, found_spans, orig_note or norm_note)
    ):
        unmentioned_fields.append(policy.name)
        clinical_flags.append(
            ClinicalFlag(
                field_name=policy.name,
                analyte_id=policy.analyte_id or policy.name,
                flag_code="pending_or_unperformed",
                canonical_value=None,
                canonical_unit=None,
                severity="warning",
                message=(
                    f"Diagnostic test '{policy.name}' is pending or unperformed; "
                    "not substituting 0-point normal default (degraded to PARTIAL)."
                ),
            )
        )
        return

    if status == "absent":
        if policy.value_type == "bool":
            if raw_value is not False:
                violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name=policy.name,
                        code="value_not_in_quote",
                        message=(
                            f"Boolean field '{policy.name}' with status='absent' "
                            "requires value=false."
                        ),
                        extracted_value=raw_value,
                        raw_quote=first_quote,
                    )
                )
                return
            if policy.field_kind == "clinical_criterion" and (
                policy.require_explicit_negation_for_absent or bool(policy.anchor_terms)
            ):
                has_evidence = False
                for norm_start, norm_end, _, orig_end, _q in found_spans:
                    norm_quote = norm_note[norm_start:norm_end]
                    left_win = left_sentence_window(
                        norm_note,
                        norm_start,
                        max_chars=160,
                        orig_text=orig_note,
                        norm_to_orig=norm_to_orig,
                    )
                    right_win = _criterion_right_window(
                        norm_note,
                        norm_end,
                        norm_quote,
                        orig_note=orig_note,
                        orig_end=orig_end,
                        norm_to_orig=norm_to_orig,
                        max_chars=40,
                    )
                    antonym_right = _criterion_right_window(
                        norm_note,
                        norm_end,
                        norm_quote,
                        orig_note=orig_note,
                        orig_end=orig_end,
                        norm_to_orig=norm_to_orig,
                        max_chars=25,
                    )
                    antonym_left = left_sentence_window(
                        norm_note,
                        norm_start,
                        max_chars=25,
                        orig_text=orig_note,
                        norm_to_orig=norm_to_orig,
                    )
                    antonym_ctx = f"{antonym_left}{norm_quote}{antonym_right}"
                    if matches_normal_antonym(antonym_ctx, policy.normal_antonym_patterns):
                        has_evidence = True
                        break
                    if has_negated_normal_antonym(antonym_ctx, policy.normal_antonym_patterns):
                        continue
                    if _GENERIC_ABSENT_QUOTE_RE.search(norm_quote) and (
                        not policy.anchor_terms
                        or not match_boolean_anchor(norm_quote, policy.anchor_terms)
                    ):
                        continue
                    raw_left = left_sentence_window(
                        norm_note,
                        norm_start,
                        max_chars=40,
                        orig_text=orig_note,
                        norm_to_orig=norm_to_orig,
                    )
                    raw_right = _criterion_right_window(
                        norm_note,
                        norm_end,
                        norm_quote,
                        orig_note=orig_note,
                        orig_end=orig_end,
                        norm_to_orig=norm_to_orig,
                        max_chars=40,
                    )
                    clause_left = re.split(r"[,;]", raw_left)[-1]
                    clause_right = re.split(r"[,;]", raw_right)[0]
                    clause_ctx = f"{clause_left}{norm_quote}{clause_right}"
                    anchor_ok = not policy.anchor_terms or match_boolean_anchor(
                        clause_ctx, policy.anchor_terms
                    )
                    if policy.require_explicit_negation_for_absent:
                        if has_explicit_negation_evidence(
                            left_win, norm_quote, right_win
                        ) and anchor_ok:
                            has_evidence = True
                            break
                    elif anchor_ok:
                        has_evidence = True
                        break
                if not has_evidence:
                    violations.append(
                        GuardViolation(
                            gate="grounding_guard",
                            field_name=policy.name,
                            code="absent_without_negation_evidence",
                            message=(
                                f"Field '{policy.name}' marked absent without explicit negation "
                                "anchored to this criterion or documented normal-finding antonym; "
                                "use status='not_mentioned' if not explicitly negated."
                            ),
                            extracted_value=raw_value,
                            raw_quote=first_quote,
                        )
                    )
                    return
                if policy.name.startswith("absence_of_"):
                    for norm_start, norm_end, _, orig_end, q in found_spans:
                        norm_quote = norm_note[norm_start:norm_end]
                        left_win = left_sentence_window(norm_note, norm_start, max_chars=160)
                        right_win = _criterion_right_window(
                            norm_note,
                            norm_end,
                            norm_quote,
                            orig_note=orig_note,
                            orig_end=orig_end,
                            max_chars=40,
                        )
                        if has_negation_without_override(
                            f"{left_win}{norm_quote}",
                            norm_quote=norm_quote,
                            right_window=right_win,
                        ) or has_post_negation(right_win):
                            violations.append(
                                GuardViolation(
                                    gate="grounding_guard",
                                    field_name=policy.name,
                                    code="conflicting_evidence",
                                    message=(
                                        f"Inverted criterion '{policy.name}' marked absent/False "
                                        "despite negation marker in quote or sentence context."
                                    ),
                                    extracted_value=raw_value,
                                    raw_quote=q,
                                )
                            )
                            return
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
        if (
            (spec_slug, policy.name) in _DIAGNOSTIC_TEST_ABSENT_NO_DEFAULT_FIELDS
            and missing_criterion_policy == "strict_clinical"
        ):
            unmentioned_fields.append(policy.name)
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id or policy.name,
                    flag_code="unperformed_or_absent_not_normal",
                    canonical_value=None,
                    canonical_unit=None,
                    severity="warning",
                    message=(
                        f"Diagnostic test '{policy.name}' marked absent under strict_clinical; "
                        "not substituting normal default (degraded to PARTIAL)."
                    ),
                )
            )
            return
        if policy.default_value is not None:
            normalized_params[policy.name] = policy.default_value
            return
        if (
            policy.value_type == "enum"
            and policy.allow_not_mentioned
            and not policy.strict_abstain_if_missing
        ):
            unmentioned_fields.append(policy.name)
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id or policy.name,
                    flag_code="incomplete_score_unmentioned_criteria",
                    canonical_value=None,
                    canonical_unit=None,
                    severity="warning",
                )
            )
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
    if policy.value_type == "bool" and raw_value is not True:
        if raw_value is False:
            bool_present_msg = (
                f"Boolean field '{policy.name}' cannot have status='present' with value=false. "
                "For an explicit negation in the note (e.g. 'no diabetes'), set status='absent', "
                "value=false, and keep the same verbatim raw_quote."
            )
        else:
            bool_present_msg = (
                f"Boolean field '{policy.name}' with status='present' requires value=true."
            )
        violations.append(
            GuardViolation(
                gate="grounding_guard",
                field_name=policy.name,
                code="value_not_in_quote",
                message=bool_present_msg,
                extracted_value=raw_value,
                raw_quote=first_quote,
            )
        )
        return

    for norm_start, norm_end, _, orig_end, q in found_spans:
        norm_quote = norm_note[norm_start:norm_end]
        left_window = left_sentence_window(
            norm_note,
            norm_start,
            max_chars=160,
            orig_text=orig_note,
            norm_to_orig=norm_to_orig,
        )
        right_window = _criterion_right_window(
            norm_note,
            norm_end,
            norm_quote,
            orig_note=orig_note,
            orig_end=orig_end,
            norm_to_orig=norm_to_orig,
            max_chars=40,
        )
        combined = f"{left_window}{norm_quote}"
        family_combined = _extract_family_ctx(norm_start, norm_end)

        if policy.value_type == "bool" and policy.name.startswith("absence_of_"):
            has_neg = (
                has_explicit_negation_evidence(left_window, norm_quote, right_window)
                or has_negation_without_override(
                    combined, norm_quote=norm_quote, right_window=right_window
                )
                or has_post_negation(right_window)
            )
            if raw_value is True and not has_neg:
                violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name=policy.name,
                        code="absent_without_negation_evidence",
                        message=(
                            f"Inverted criterion '{policy.name}' marked True (symptom absent) "
                            "without explicit negation evidence in quote or sentence context."
                        ),
                        extracted_value=raw_value,
                        raw_quote=q,
                    )
                )
                return
            if raw_value is False and has_neg:
                violations.append(
                    GuardViolation(
                        gate="grounding_guard",
                        field_name=policy.name,
                        code="conflicting_evidence",
                        message=(
                            f"Inverted criterion '{policy.name}' marked False (symptom present) "
                            "despite negation marker in quote or sentence context."
                        ),
                        extracted_value=raw_value,
                        raw_quote=q,
                    )
                )
                return
        elif policy.value_type == "bool" and raw_value is True:
            negated = has_negation_without_override(
                combined, norm_quote=norm_quote, right_window=right_window
            ) or has_post_negation(right_window)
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
            if has_family_history_marker(family_combined):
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

    # S-02 (warning-only): if boolean clinical_criterion defines anchor_terms, emit a
    # non-blocking warning flag when none appear in the quote+sentence context.
    if (
        policy.field_kind == "clinical_criterion"
        and policy.value_type == "bool"
        and policy.anchor_terms
        and policy.require_explicit_negation_for_absent
    ):
        any_anchored = False
        for norm_start, norm_end, _, orig_end, _q in found_spans:
            norm_quote = norm_note[norm_start:norm_end]
            lw = left_sentence_window(norm_note, norm_start, max_chars=160)
            rw = _criterion_right_window(
                norm_note,
                norm_end,
                norm_quote,
                orig_note=orig_note,
                orig_end=orig_end,
                max_chars=40,
            )
            ctx = f"{lw}{norm_quote} {rw}"
            if match_boolean_anchor(ctx, policy.anchor_terms):
                any_anchored = True
                break
        if not any_anchored:
            clinical_flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id or policy.name,
                    flag_code="boolean_anchor_unverified",
                    canonical_value=_flag_canonical_value(raw_value),
                    canonical_unit=None,
                    severity="warning",
                )
            )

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
    tabular_info = parse_tabular_lab_sheet(patient_note)
    normalized_params: dict[str, float | int | bool | str] = {}
    verified_spans: list[VerifiedEvidenceSpan] = []
    unmentioned_fields: list[str] = []
    violations: list[GuardViolation] = []
    clinical_flags: list[ClinicalFlag] = []
    temporal_resolution_box: list[TemporalResolution] = ["resolved"]
    anchor_counts: list[int] = [0, 0]  # [total, vacuous]
    used_spans: set[tuple[int, int]] = set()

    for policy in spec.fields:
        field_data = _extract_field_dict(raw_parameters.get(policy.name))
        if field_data is None:
            if policy.field_kind == "numeric_measurement" and policy.allow_not_mentioned:
                continue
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
                clinical_flags,
                temporal_resolution_box,
                anchor_counts,
                orig_note=patient_note,
                used_spans=used_spans,
                spec_slug=spec.slug,
                unmentioned_fields=unmentioned_fields,
                tabular_info=tabular_info,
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
                orig_note=patient_note,
                spec_slug=spec.slug,
            )

    # RT-11: forbid ast_uln from reusing/overlapping the patient's own ast span.
    if "ast" in normalized_params and "ast_uln" in normalized_params:
        ast_spans = [s for s in verified_spans if s.field_name == "ast"]
        uln_spans = [s for s in verified_spans if s.field_name == "ast_uln"]
        if any(
            a.start_offset < u.end_offset and u.start_offset < a.end_offset
            for a in ast_spans
            for u in uln_spans
        ):
            normalized_params.pop("ast_uln", None)
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name="ast_uln",
                    code="non_patient_target_value",
                    message=(
                        "Field 'ast_uln' cannot reuse or overlap the patient's own 'ast' "
                        "measurement span."
                    ),
                    extracted_value=raw_parameters.get("ast_uln", {}).get("value")
                    if isinstance(raw_parameters.get("ast_uln"), Mapping)
                    else None,
                    raw_quote=uln_spans[0].raw_quote if uln_spans else None,
                )
            )

    # RT-17: QTc Bazett / Fridericia require at least one of heart_rate or rr_interval.
    if spec.slug in {"qtc_bazett", "qtc_fridericia"}:
        has_hr = "heart_rate" in normalized_params
        has_rr = "rr_interval" in normalized_params
        has_rate_violation = any(
            v.field_name in {"heart_rate", "rr_interval"} for v in violations
        )
        if not has_hr and not has_rr and not has_rate_violation:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name="heart_rate",
                    code="missing_required",
                    message=(
                        f"Calculator '{spec.slug}' requires either 'heart_rate' or "
                        "'rr_interval' (both are not mentioned)."
                    ),
                    related_fields=["rr_interval"],
                )
            )

    if spec.slug == "anc":
        has_total_neut = "neutrophils_percent" in normalized_params
        has_seg_neut = "segmented_neutrophils_percent" in normalized_params
        has_neut_violation = any(
            v.field_name in {"neutrophils_percent", "segmented_neutrophils_percent"}
            for v in violations
        )
        if not has_total_neut and not has_seg_neut and not has_neut_violation:
            violations.append(
                GuardViolation(
                    gate="grounding_guard",
                    field_name="neutrophils_percent",
                    code="missing_required",
                    message=(
                        "Calculator 'anc' requires either 'neutrophils_percent' or "
                        "'segmented_neutrophils_percent' (both are not mentioned)."
                    ),
                    related_fields=["segmented_neutrophils_percent"],
                )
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
        temporal_resolution=temporal_resolution_box[0],
        anchor_checks_total=anchor_counts[0],
        anchor_checks_vacuous=anchor_counts[1],
    )


# ---------------------------------------------------------------------------
# PR #54 (GUARD_VERSION 0.4.0): Narrow panel_alignment_ambiguous &
# intra-note multi_value_conflict detectors.
# ---------------------------------------------------------------------------

_SLASH_PANEL_ANALYTE_TOKENS: dict[str, str] = {
    "na": "sodium",
    "na+": "sodium",
    "sodium": "sodium",
    "натрий": "sodium",
    "натрій": "sodium",
    "k": "potassium",
    "k+": "potassium",
    "potassium": "potassium",
    "калий": "potassium",
    "калій": "potassium",
    "cl": "chloride",
    "cl-": "chloride",
    "chloride": "chloride",
    "хлор": "chloride",
    "хлориды": "chloride",
    "хлориди": "chloride",
    "hco3": "bicarbonate",
    "hco3-": "bicarbonate",
    "co2": "bicarbonate",
    "bicarb": "bicarbonate",
    "бикарбонат": "bicarbonate",
    "бікарбонат": "bicarbonate",
    "bun": "bun",
    "urea": "bun",
    "мочевина": "bun",
    "сечовина": "bun",
    "cr": "creatinine",
    "scr": "creatinine",
    "cre": "creatinine",
    "creatinine": "creatinine",
    "креатинин": "creatinine",
    "креатинін": "creatinine",
    "glu": "glucose",
    "glucose": "glucose",
    "глюкоза": "glucose",
    "ast": "ast",
    "аст": "ast",
    "асат": "ast",
    "alt": "alt",
    "алт": "alt",
    "алат": "alt",
    "wbc": "wbc",
    "лейк": "wbc",
    "лейкоциты": "wbc",
    "лейкоцити": "wbc",
    "hgb": "hemoglobin",
    "hb": "hemoglobin",
    "гб": "hemoglobin",
    "гемоглобин": "hemoglobin",
    "гемоглобін": "hemoglobin",
    "hct": "hematocrit",
    "ht": "hematocrit",
    "plt": "platelets",
    "тромб": "platelets",
    "тромбоциты": "platelets",
    "тромбоцити": "platelets",
    "rbc": "rbc",
    "эритроциты": "rbc",
    "еритроцити": "rbc",
    "tbil": "bilirubin",
    "tbili": "bilirubin",
    "bili": "bilirubin",
    "билирубин": "bilirubin",
    "білірубін": "bilirubin",
    "alb": "albumin",
    "альбумин": "albumin",
    "альбумін": "albumin",
    "ca": "calcium",
    "ca2+": "calcium",
    "кальций": "calcium",
    "кальцій": "calcium",
}

_SLASH_PANEL_RE = re.compile(
    r"(?<![a-zа-яёіїєґ0-9/])"
    r"(?P<labels>[a-zа-яёіїєґ][a-zа-яёіїєґ0-9+\-]*(?:\s*/\s*[a-zа-яёіїєґ][a-zа-яёіїєґ0-9+\-]*)+)"
    r"(?:\s*[:=\-—–]\s*|\s+)"
    r"(?P<values>\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)+)"
    r"(?![0-9/])",
    re.IGNORECASE,
)


def _find_ambiguous_slash_panels(
    patient_note: str,
) -> list[tuple[frozenset[str], int, int, str, int, int]]:
    """Return list of ``(analyte_ids, orig_start, orig_end, raw_quote, k_labels, m_values)``."""
    if not patient_note or "/" not in patient_note:
        return []
    norm_note, norm_to_orig = normalize_with_mapping(patient_note)
    results: list[tuple[frozenset[str], int, int, str, int, int]] = []
    for match in _SLASH_PANEL_RE.finditer(norm_note):
        raw_labels = [tok.strip().casefold() for tok in match.group("labels").split("/")]
        if len(raw_labels) < 2:
            continue
        resolved: list[str] = []
        valid_panel = True
        for tok in raw_labels:
            aid = _SLASH_PANEL_ANALYTE_TOKENS.get(tok)
            if aid is None:
                valid_panel = False
                break
            resolved.append(aid)
        if not valid_panel or len(set(resolved)) != len(resolved):
            continue
        raw_values = [v.strip() for v in match.group("values").split("/")]
        if len(raw_values) < 2:
            continue
        # Reject date-like 3-part tokens containing a 4-digit year (e.g. 12/04/2025)
        if len(raw_values) == 3 and any(
            v.isdigit() and len(v) == 4 and 1900 <= int(v) <= 2100 for v in raw_values
        ):
            continue
        k = len(resolved)
        m = len(raw_values)
        if k == m:
            continue
        orig_start = norm_to_orig[match.start()]
        orig_end = norm_to_orig[match.end() - 1] + 1
        results.append(
            (frozenset(resolved), orig_start, orig_end, patient_note[orig_start:orig_end], k, m)
        )
    return results


def detect_panel_alignment_ambiguous(
    spec: CalculatorSpec,
    patient_note: str,
    normalized_params: Mapping[str, float | int | bool | str],
    verified_spans: list[VerifiedEvidenceSpan],
) -> list[ClinicalFlag]:
    """Detect fields impacted by an explicit mismatched slash-panel (k labels != m values)."""
    panels = _find_ambiguous_slash_panels(patient_note)
    if not panels:
        return []
    flags: list[ClinicalFlag] = []
    seen_fields: set[str] = set()
    for policy in spec.fields:
        if policy.field_kind != "numeric_measurement" or not policy.analyte_id:
            continue
        matching_panels = [p for p in panels if policy.analyte_id in p[0]]
        if not matching_panels:
            continue
        field_spans = [sp for sp in verified_spans if sp.field_name == policy.name]
        overlapping_panel = None
        for p in matching_panels:
            _, p_start, p_end, _, _, _ = p
            if any(sp.start_offset < p_end and p_start < sp.end_offset for sp in field_spans):
                overlapping_panel = p
                break
        if overlapping_panel is None:
            # Also flag if field was not extracted at all and the analyte appears ONLY in the
            # ambiguous panel (no clean standalone mention elsewhere in the note).
            if policy.name not in normalized_params:
                cleaned_note = patient_note
                for _, p_start, p_end, _, _, _ in sorted(
                    matching_panels, key=lambda x: x[1], reverse=True
                ):
                    cleaned_note = cleaned_note[:p_start] + " " + cleaned_note[p_end:]
                norm_cleaned = normalize_for_grounding(cleaned_note)
                if not has_analyte_numeric_mention(norm_cleaned, policy.analyte_id):
                    overlapping_panel = matching_panels[0]
        if overlapping_panel is not None and policy.name not in seen_fields:
            _, _, _, raw_q, k, m = overlapping_panel
            seen_fields.add(policy.name)
            flags.append(
                ClinicalFlag(
                    field_name=policy.name,
                    analyte_id=policy.analyte_id,
                    flag_code="panel_alignment_ambiguous",
                    severity="warning",
                    message=(
                        f"Ambiguous slash-panel alignment for '{policy.name}' in {raw_q!r} "
                        f"({k} analyte labels vs {m} values); auto-assignment rejected."
                    ),
                )
            )
    return flags


# --- Intra-note multi_value_conflict detector ---

_CONFLICT_SHORT_LAB_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {
    "creatinine": (re.compile(r"\bs?cr\b"),),
    "bun": (re.compile(r"\bbun\b"),),
    "sodium": (re.compile(r"\bna\+?(?=\s*(?:[:=\-\d]|$))"),),
    "potassium": (re.compile(r"\bk\+?(?=\s*(?:[:=\-\d]|$))"),),
    "chloride": (re.compile(r"\bcl-?(?=\s*(?:[:=\-\d]|$))"),),
    "bicarbonate": (re.compile(r"\bhco3-?(?=\s*(?:[:=\-\d]|$))"),),
    "wbc": (re.compile(r"\bwbc\b"),),
    "hemoglobin": (re.compile(r"\bhg?b\b"),),
    "platelets": (re.compile(r"\bplt\b"),),
    "rbc": (re.compile(r"\brbc\b"),),
}

_CONFLICT_REF_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"ref(?:erence)?(?:\s+range)?|normal(?:\s+(?:range|limit|values?))?|nl\b|uln\b|"
    r"upper\s+limit|lower\s+limit|норма|норми|нормы|норм\.|референс\w*|вмн|"
    r"n\s*:"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_CONFLICT_TARGET_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"target|goal|aim(?:ing)?|ideal|desired|keep|maintain|threshold|cut-?off|"
    r"целев\w*|цільов\w*|идеальн\w*|ідеальн\w*|цель|мета"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_CONFLICT_NON_SERUM_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"urine|urinary|u-?na|u-?cr|spot\s+urine|24\s*-?\s*h(?:our|r)?\s+urine|"
    r"csf|cerebrospinal|pleural|ascitic|peritoneal|dialysate|stool|fecal|"
    r"моч\w*|сеч\w*|ликвор\w*|ліквор\w*|плевральн\w*|асцит\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_CONFLICT_SERUM_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"serum|plasma|blood|сыворот\w*|сироват\w*|плазм\w*|кров\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_CONFLICT_DELTA_LEFT_RE = re.compile(
    r"(?:"
    r"\b(?:rose|risen|increased|elevated|decreased|dropped|fell|reduced|declined|"
    r"down|up|changed|diff(?:erence)?|delta)\s+(?:by|of)\s*(?:about|approx\.?|~)?\s*$"
    r"|\b(?:lost|gained|loss\s+of|gain\s+of)\s*(?:about|approx\.?|~)?\s*$"
    r"|(?<![a-zа-яёіїєґ])(?:вырос\w*|зріс|виріс|підвищ\w*|повыс\w*|сниз\w*|зниж\w*|"
    r"упал\w*|впал\w*|уменьш\w*|зменш\w*|увелич\w*|збільш\w*|измен\w*|змін\w*|"
    r"похудел\w*|схуд\w*|набрал\w*|набрав\w*|скинув|сбросил\w*)\s+на\s*(?:около|близько|~)?\s*$"
    r"|[↑↓▲▼]\s*(?:by\s+|на\s+)?$"
    r")",
    re.IGNORECASE,
)

_CONFLICT_DELTA_RIGHT_RE = re.compile(
    r"^\s*(?:from\s+baseline|above\s+baseline|below\s+baseline|"
    r"від\s+вихідн\w*|от\s+исходн\w*|"
    r"(?:weight\s+)?(?:loss|gain|reduction|decrease|increase)\b|"
    r"(?:схуд\w*|похуд\w*|втрат\w*|потер\w*))",
    re.IGNORECASE,
)

_CONFLICT_DOSE_SUFFIX_RE = re.compile(
    r"^\s*(?:mg|mcg|ug|g|ml|u|iu|units?|meq|mmol|мг|мкг|г|мл|ед|од|ме)?\s*"
    r"(?:/|\bper\s+|\bна\s+)(?:kg|кг|hr?|hour|ч|год|day|d|сут|доба|min|мин|хв)(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_CONFLICT_NON_VALUE_CONTINUATION_RE = re.compile(
    r"^\s*(?:clearance|ratio|index|excretion|production|transporter|kinase|"
    r"клиренс\w*|кліренс\w*|соотношен\w*|співвідношен\w*|індекс\w*|индекс\w*|кіназ\w*|киназ\w*)\b",
    re.IGNORECASE,
)

_CONFLICT_VALUE_CONNECTOR_RE = re.compile(
    r"^(?:\s*(?:[:=\-—–]|level|levels|value|count|concentration|was|is|were|of|at|"
    r"measured(?:\s+at)?|noted(?:\s+to\s+be)?|found(?:\s+to\s+be)?|elevated(?:\s+(?:at|to))?|"
    r"rose\s+to|increased\s+to|decreased\s+to|dropped\s+to|fell\s+to|improved\s+to|"
    r"declined\s+to|peaked\s+at|remained(?:\s+at)?|dropped\s+from|rose\s+from|"
    r"рівень|уровень|равен|составил\w*|становив|склав|дорівнює|"
    r"вырос\w*\s+до|зріс\s+до|снизил\w*\s+до|знизив\w*\s+до|повысил\w*\s+до|підвищив\w*\s+до|"
    r"сыворотки|сироватки|крови|крові|плазмы|плазми|serum|plasma|blood)\b\s*){0,4}",
    re.IGNORECASE,
)

_CONFLICT_RANGE_RIGHT_RE = re.compile(
    r"^\s*(?:-|–|—|\bto\b|\bдо\b)\s*\d+(?:[.,]\d+)?",
    re.IGNORECASE,
)

_CONFLICT_ORGAN_WEIGHT_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"excised|resected|removed|specimen|liver|tumor|tumour|mass|cyst|organ|"
    r"placenta|uterus|spleen|kidney|prostate|fibroid|lipoma|fetus|foetus|"
    r"опухол\w*|пухлин\w*|печен\w*|печінк\w*|кист\w*|кіст\w*|препарат\w*|матк\w*|плацент\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_CONFLICT_BLOOD_GAS_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"abg|vbg|arterial\s+blood\s+gas|venous\s+blood\s+gas|blood\s+gas|"
    r"pco2|paco2|po2|pao2|кщс|кос|гази\s+крові|газы\s+крови"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_CONFLICT_RESPECTIVELY_RE = re.compile(r"\brespectively\b", re.IGNORECASE)

_TEMPORAL_ADMISSION_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"(?:on|at|upon)\s+(?:admission|presentation|arrival|triage)|"
    r"initial(?:ly)?|baseline|earlier|hospital\s+day\s+1\b|hd\s*1\b|day\s+1\b|"
    r"in\s+the\s+(?:ed|er)\b|emergency\s+department|presented\s+with|admitted\s+(?:with|due\s+to)|"
    r"at\s+(?:the\s+)?(?:local|outside)\s+hospital|"
    r"при\s+поступлен\w*|при\s+госпіталізац\w*|при\s+надходжен\w*|"
    r"вихідн\w*|исходн\w*|первинн\w*|первичн\w*|на\s+поступлен\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_TEMPORAL_LATEST_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"today|current(?:ly)?|now|repeat(?:ed)?|recheck(?:ed)?|follow[\s-]up|"
    r"later|subsequently|next\s+day|hospital\s+day\s+(?:[2-9]|\d{2,})\b|"
    r"hd\s*(?:[2-9]|\d{2,})\b|(?:on\s+(?:the\s+)?)?day\s+(?:[2-9]|\d{2,})\b|"
    r"(?:at|on|upon|after|before\s+being)\s+discharg\w*|post[\s-]?op(?:erative)?|post[\s-]?dialysis|"
    r"after\s+(?:a\s+)?(?:second|third|treatment|therapy|fluid|saline|resuscitation|"
    r"infusion|diuresis|dialysis|chemotherapy|initiation|surgery|steroids|antibiotics|\d+)|"
    r"following\s+(?:treatment|therapy|fluid|saline|resuscitation|infusion|dialysis|surgery|\d+)|"
    r"at\s+\d+\s+(?:hours?|days?|weeks?|months?|years?)|"
    r"during\s+(?:\d+\s+(?:hours?|days?|weeks?|months?)|(?:his|her|their|the)\s+hospital\s+course)|"
    r"recent\s+lab(?:oratory|\s+test)?s?|"
    r"(?:\d+|two|three|four|five|six|several)\s+(?:hours?|days?|weeks?|months?)\s+later|"
    r"by\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}|"
    r"rose\s+to|increased\s+to|decreased\s+to|dropped\s+to|fell\s+to|"
    r"improved\s+(?:further\s+)?(?:to|\()|declined\s+to|elevated\s+to|peaked\s+at|"
    r"normalized\s+to|returned\s+to|stabilized\s+(?:at|with)|\(from\s+\d|\bagain\b|"
    r"transferred\s+to|over\s+the\s+course\s+of|latest|most\s+recent|"
    r"сегодня|сьогодні|повторн\w*|в\s+динамике|в\s+динаміці|"
    r"на\s+момент\s+(?:огляду|осмотра)|наразі|сейчас|"
    r"при\s+(?:выписке|виписці)|через\s+\d+|"
    r"(?:після|после)\s+(?:\d+|лікування|лечени\w*|діаліз\w*|диализ\w*|"
    r"терап\w*|інфуз\w*|инфуз\w*|операц\w*|виписк\w*|выписк\w*|"
    r"введен\w*|назнач\w*|признач\w*|переливан\w*|трансфуз\w*|"
    r"хіміотерап\w*|химиотерап\w*|антибіотик\w*|антибиотик\w*|"
    r"стероїд\w*|стероид\w*|корекц\w*|коррекц\w*)"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_PARAGRAPH_LATEST_CONTEXT_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"transferred\s+to|over\s+the\s+course\s+of|outpatient\s+follow[\s-]up|"
    r"after\s+(?:a\s+second\s+)?dialysis|after\s+discharge|two\s+(?:days|weeks)\s+later|"
    r"hospital\s+day\s+(?:[2-9]|\d{2,})\b|on\s+(?:the\s+)?day\s+(?:[2-9]|\d{2,})\b|"
    r"repeated\s+later|with\s+this\s+intensive\s+chemotherapy"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)


def _classify_temporal_hint(
    norm_note: str,
    span_start: int,
    span_end: int,
) -> Literal["admission", "latest", "unspecified"]:
    left = left_sentence_window(norm_note, span_start, max_chars=120)
    right = right_sentence_window(norm_note, span_end, max_chars=80)
    window = f"{left}{norm_note[span_start:span_end]}{right}"
    center = len(left)
    adm_matches = list(_TEMPORAL_ADMISSION_RE.finditer(window))
    lat_matches = list(_TEMPORAL_LATEST_RE.finditer(window))
    if adm_matches and not lat_matches:
        return "admission"
    if lat_matches and not adm_matches:
        return "latest"
    if adm_matches and lat_matches:
        adm_dist = min(abs(m.start() - center) for m in adm_matches)
        lat_dist = min(abs(m.start() - center) for m in lat_matches)
        if adm_dist < lat_dist:
            return "admission"
        if lat_dist < adm_dist:
            return "latest"
    # Check paragraph-level longitudinal transfer/follow-up context if sentence is neutral
    para_start = norm_note.rfind("\n", 0, span_start) + 1
    para_prefix = norm_note[max(para_start, span_start - 360) : span_start]
    if _PARAGRAPH_LATEST_CONTEXT_RE.search(para_prefix) is not None:
        return "latest"
    # Also check previous paragraph tail for explicit transfer ("transferred to our ... Hospital")
    if para_start > 1:
        prev_para_start = norm_note.rfind("\n", 0, para_start - 1) + 1
        prev_para = norm_note[max(prev_para_start, para_start - 260) : para_start]
        if re.search(r"\btransferred\s+to\b", prev_para, re.IGNORECASE) is not None:
            return "latest"
    return "unspecified"


def _conflict_values_agree(a: float, b: float) -> bool:
    tol = max(0.05, 0.02 * max(abs(a), abs(b)))
    return abs(a - b) <= tol


def _extract_leading_valid_unit(
    analyte_id: str,
    trailing: str,
    expected_canonical: str,
) -> tuple[str | None, float | None, float, int]:
    """Match the longest valid Gate-2 unit prefix in ``trailing`` for ``analyte_id``.

    Returns ``(unit_str, scale, offset, end_pos)`` or ``(None, None, 0.0, 0)``.
    """
    stripped_len = len(trailing) - len(trailing.lstrip(" \t"))
    body = trailing[stripped_len:]
    if not body:
        return None, None, 0.0, 0
    # Candidate unit prefixes up to 24 chars split on boundary delimiters
    snippet = body[:28]
    # Try progressively shorter prefixes ending at word/symbol boundaries
    boundaries: list[int] = []
    unit_token_pat = (
        r"[a-zа-яёіїєґ0-9°%^²³*/._\-]+(?:\s+[a-zа-яёіїєґ0-9°%^²³*/._\-]+){0,2}"
    )
    for m in re.finditer(unit_token_pat, snippet, re.IGNORECASE):
        if m.start() != 0:
            break
        tok = m.group(0)
        # Generate sub-prefixes splitting on whitespace and punctuation boundaries
        for sub_m in re.finditer(r"[^\s,;()]+", tok):
            boundaries.append(sub_m.end())
        boundaries.append(len(tok))
        break
    # Also allow standalone % or °C / °F
    if snippet.startswith("%"):
        boundaries.append(1)
    if snippet.startswith(("°c", "°f")):
        boundaries.append(2)

    best: tuple[str, float, float, int] | None = None
    for end_pos in sorted(set(boundaries), reverse=True):
        cand = snippet[:end_pos].rstrip(".,;:")
        if not cand:
            continue
        # Reject lowercase g/L for cell counts
        if analyte_id in {"platelets", "wbc"} and _LOWERCASE_G_PER_L_RE.match(cand.strip()):
            continue
        rule = resolve_unit_conversion(analyte_id, cand)
        if rule is not None and rule.unit_to == expected_canonical and rule.scale is not None:
            best = (cand, rule.scale, rule.offset, stripped_len + end_pos)
            break
    if best is None:
        return None, None, 0.0, 0
    return best


def _is_inside_parenthetical_ref_or_range(norm_note: str, pos: int) -> bool:
    open_idx = norm_note.rfind("(", max(0, pos - 40), pos)
    if open_idx == -1:
        return False
    close_idx = norm_note.find(")", pos, min(len(norm_note), pos + 40))
    if close_idx == -1:
        return False
    # Make sure no ')' closed before pos
    if ")" in norm_note[open_idx:pos]:
        return False
    inside = norm_note[open_idx + 1 : close_idx]
    if _CONFLICT_REF_RE.search(inside) is not None:
        return True
    if _CONFLICT_TARGET_RE.search(inside) is not None:
        return True
    if re.search(r"\d+(?:[.,]\d+)?\s*(?:-|–|—|\bto\b)\s*\d+(?:[.,]\d+)?", inside):
        return True
    return False


_TABULAR_DATE_CELL_RE = re.compile(
    r"^\s*(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2})\s*$"
)


def _scan_tabular_row_candidates(
    row: TabularRow,
    orig_a_start: int,
    analyte_id: str,
    canonical_unit: str,
    patient_note: str,
    seen_orig_spans: set[tuple[int, int]],
) -> list[MultiValueCandidate]:
    """Scan non-reference numeric cells right of an analyte anchor within a single tabular row."""
    a_col = -1
    for cell in row.cells:
        if cell.start_offset <= orig_a_start < cell.end_offset:
            a_col = cell.col_index
            break
    if a_col < 0:
        return []

    # Discover a row-level unit column (e.g. "Креатинин | 90 | 240 | мкмоль/л")
    row_unit: tuple[str, float, float] | None = None
    for cell in row.cells:
        if cell.col_index <= a_col or cell.is_reference:
            continue
        cand_u = cell.text.strip().rstrip(".,;:")
        if not cand_u or cand_u[0].isdigit():
            continue
        if analyte_id in {"platelets", "wbc"} and _LOWERCASE_G_PER_L_RE.match(cand_u):
            continue
        rule = resolve_unit_conversion(analyte_id, cand_u)
        if rule is not None and rule.unit_to == canonical_unit and rule.scale is not None:
            row_unit = (cand_u, rule.scale, rule.offset)
            break

    row_text_norm = patient_note[row.start_offset : row.end_offset].casefold()
    row_hint: Literal["admission", "latest", "unspecified"] = "unspecified"
    has_adm = _TEMPORAL_ADMISSION_RE.search(row_text_norm) is not None
    has_lat = _TEMPORAL_LATEST_RE.search(row_text_norm) is not None
    if has_adm and not has_lat:
        row_hint = "admission"
    elif has_lat and not has_adm:
        row_hint = "latest"

    cands: list[MultiValueCandidate] = []
    for cell in row.cells:
        if cell.col_index <= a_col or cell.is_reference:
            continue
        text = cell.text.strip()
        if not text or _TABULAR_DATE_CELL_RE.match(text) is not None:
            continue
        if (cell.start_offset, cell.end_offset) in seen_orig_spans:
            continue

        if analyte_id in {"sbp", "dbp"}:
            bp_m = re.match(
                r"^\s*(?P<sbp>\d+(?:[.,]\d+)?)\s*/\s*(?P<dbp>\d+(?:[.,]\d+)?)(?P<tail>.*)$",
                text,
            )
            if bp_m is not None:
                num_token = bp_m.group("sbp" if analyte_id == "sbp" else "dbp")
                tail = bp_m.group("tail")
                unit_str, scale, offset, _ = _extract_leading_valid_unit(
                    analyte_id, tail, canonical_unit
                )
                if unit_str is None and row_unit is not None:
                    unit_str, scale, offset = row_unit
                if unit_str is None:
                    if _has_conflicting_unit_after_vital(analyte_id, tail):
                        continue
                    unit_str, scale, offset = canonical_unit, 1.0, 0.0
                val = parse_grounded_number(num_token)
                canon_val = val * (scale if scale is not None else 1.0) + offset
                seen_orig_spans.add((cell.start_offset, cell.end_offset))
                cands.append(
                    MultiValueCandidate(
                        candidate_id="",
                        value=val,
                        unit=unit_str,
                        canonical_value=round(canon_val, 4),
                        canonical_unit=canonical_unit,
                        raw_quote=patient_note[cell.start_offset : cell.end_offset],
                        start_offset=cell.start_offset,
                        end_offset=cell.end_offset,
                        temporal_hint=row_hint,
                    )
                )
                continue

        num_m = re.match(
            r"^\s*(?P<num>\d+(?:(?:,\d{3})+(?:\.\d+)?|[.,]\d+)?)(?P<tail>.*)$",
            text,
        )
        if num_m is None:
            continue
        tail = num_m.group("tail")
        if _CONFLICT_RANGE_RIGHT_RE.match(tail) is not None:
            continue

        unit_str, scale, offset, _ = _extract_leading_valid_unit(
            analyte_id, tail, canonical_unit
        )
        if unit_str is None and not tail.strip() and row_unit is not None:
            unit_str, scale, offset = row_unit
        if unit_str is None:
            if analyte_id in _SINGLE_UNIT_VITAL_ANCHOR_RE and not tail.strip():
                unit_str, scale, offset = canonical_unit, 1.0, 0.0
            elif analyte_id == "inr" and not tail.strip():
                unit_str, scale, offset = "dimensionless", 1.0, 0.0
            else:
                continue

        if analyte_id == "bun" and normalize_unit_token(unit_str) == "mg/dl":
            if _UREA_WORD_RE.search(row_text_norm) and not _UREA_NITROGEN_OR_BUN_RE.search(
                row_text_norm
            ):
                rule_urea = resolve_unit_conversion("bun", "mg/dL_urea")
                if rule_urea is not None and rule_urea.scale is not None:
                    scale = rule_urea.scale
                    offset = rule_urea.offset

        parsed = candidate_grounded_numbers(
            num_m.group("num"),
            norm_quote=text.casefold(),
            analyte_id=analyte_id,
            raw_unit=unit_str,
        )
        if not parsed:
            continue
        val = parsed[0]
        canon_val = val * (scale if scale is not None else 1.0) + offset
        seen_orig_spans.add((cell.start_offset, cell.end_offset))
        cands.append(
            MultiValueCandidate(
                candidate_id="",
                value=val,
                unit=unit_str,
                canonical_value=round(canon_val, 4),
                canonical_unit=canonical_unit,
                raw_quote=patient_note[cell.start_offset : cell.end_offset],
                start_offset=cell.start_offset,
                end_offset=cell.end_offset,
                temporal_hint=row_hint,
            )
        )
    return cands


def _scan_analyte_candidates(
    policy: FieldPolicy,
    patient_note: str,
    norm_note: str,
    norm_to_orig: list[int],
    ambiguous_panels: list[tuple[frozenset[str], int, int, str, int, int]],
    tabular_info: TabularLabInfo | None = None,
) -> list[MultiValueCandidate]:
    """Scan all non-noise absolute mentions of ``policy.analyte_id`` in canonical units."""
    analyte_id = policy.analyte_id
    canonical_unit = policy.canonical_unit
    if not analyte_id or not canonical_unit or policy.name == "ast_uln":
        return []
    # Skip age scanning for conflict detector to avoid historical-age false positives in narratives
    if analyte_id == "age":
        return []

    patterns: list[re.Pattern[str]] = list(ANALYTE_ANCHOR_PATTERNS.get(analyte_id, ()))
    patterns.extend(_CONFLICT_SHORT_LAB_ANCHORS.get(analyte_id, ()))
    if not patterns:
        return []

    # Collect deduplicated anchor spans
    anchor_spans: list[tuple[int, int]] = []
    for pat in patterns:
        for m in pat.finditer(norm_note):
            anchor_spans.append((m.start(), m.end()))
    if not anchor_spans:
        return []
    anchor_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    dedup_anchors: list[tuple[int, int]] = []
    for st, en in anchor_spans:
        if dedup_anchors and st < dedup_anchors[-1][1]:
            continue
        dedup_anchors.append((st, en))

    raw_cands: list[MultiValueCandidate] = []
    seen_num_spans: set[tuple[int, int]] = set()
    seen_tabular_orig_spans: set[tuple[int, int]] = set()

    for a_start, a_end in dedup_anchors:
        orig_a_start = norm_to_orig[a_start]
        # Skip anchors inside ambiguous slash panels
        if any(p_st <= orig_a_start < p_en for _, p_st, p_en, _, _, _ in ambiguous_panels):
            continue

        # Tabular EHR/MIS row fast-path (GUARD 0.4.1): apply compartment/context filters
        # before scanning non-reference cells strictly within the same row.
        if tabular_info is not None and tabular_info.rows:
            trow = tabular_info.row_for_offset(orig_a_start)
            if trow is not None:
                if not trow.is_header:
                    row_ctx = patient_note[trow.start_offset : trow.end_offset].casefold()
                    skip_row = False
                    if not analyte_id.startswith("urine_"):
                        if _CONFLICT_NON_SERUM_RE.search(row_ctx) is not None:
                            skip_row = True
                    else:
                        if (
                            _CONFLICT_SERUM_RE.search(row_ctx) is not None
                            and _CONFLICT_NON_SERUM_RE.search(row_ctx) is None
                        ):
                            skip_row = True
                    if (
                        not skip_row
                        and analyte_id == "bicarbonate"
                        and _CONFLICT_BLOOD_GAS_RE.search(row_ctx) is not None
                    ):
                        skip_row = True
                    if not skip_row and analyte_id == "weight":
                        if (
                            _CONFLICT_ORGAN_WEIGHT_RE.search(row_ctx) is not None
                            or re.search(
                                r"(?:\bbirth\b|при\s+рождени\w*|при\s+народженн\w*|"
                                r"новорожден\w*|новонароджен\w*)",
                                row_ctx,
                                re.IGNORECASE,
                            )
                            is not None
                        ):
                            skip_row = True
                    if not skip_row and (
                        _CONFLICT_TARGET_RE.search(row_ctx) is not None
                        or has_family_history_marker(row_ctx)
                    ):
                        skip_row = True
                    if not skip_row:
                        raw_cands.extend(
                            _scan_tabular_row_candidates(
                                trow,
                                orig_a_start,
                                analyte_id,
                                canonical_unit,
                                patient_note,
                                seen_tabular_orig_spans,
                            )
                        )
                continue

        # Compartment filter around anchor
        left_anchor_clause = re.split(
            r"[,;]", left_sentence_window(norm_note, a_start, max_chars=45)
        )[-1]
        right_anchor_preview = right_sentence_window(norm_note, a_end, max_chars=40)
        right_anchor_clause = re.split(r"[,;]", right_anchor_preview)[0]

        if not analyte_id.startswith("urine_"):
            if (
                _CONFLICT_NON_SERUM_RE.search(left_anchor_clause) is not None
                or _CONFLICT_NON_SERUM_RE.search(right_anchor_clause[:24]) is not None
            ):
                continue
        else:
            if (
                _CONFLICT_SERUM_RE.search(left_anchor_clause) is not None
                and _CONFLICT_NON_SERUM_RE.search(left_anchor_clause) is None
            ):
                continue

        # Reference / target / family-history filter on anchor clause
        if _CONFLICT_REF_RE.search(left_anchor_clause) is not None:
            continue
        if _CONFLICT_TARGET_RE.search(left_anchor_clause) is not None:
            continue
        if has_family_history_marker(left_sentence_window(norm_note, a_start, max_chars=90)):
            continue
        if analyte_id == "weight":
            left_w_sent = left_sentence_window(norm_note, a_start, max_chars=65)
            if _CONFLICT_ORGAN_WEIGHT_RE.search(left_w_sent) is not None:
                continue
            if re.search(r"\bbirth\s+$", left_w_sent, re.IGNORECASE) is not None:
                continue
        if analyte_id == "bicarbonate":
            left_bg = left_sentence_window(norm_note, a_start, max_chars=90)
            if _CONFLICT_BLOOD_GAS_RE.search(left_bg) is not None:
                continue

        # Scan right of anchor within same sentence and before any competing analyte
        right_sent = right_sentence_window(norm_note, a_end, max_chars=64)
        if (
            re.search(r"\band\s+$", left_anchor_clause, re.IGNORECASE) is not None
            and _CONFLICT_RESPECTIVELY_RE.search(right_sent) is not None
        ):
            continue
        right_trunc = _truncate_before_competing_analyte(right_sent, analyte_id)
        if _CONFLICT_NON_VALUE_CONTINUATION_RE.match(right_trunc) is not None:
            continue

        conn_m = _CONFLICT_VALUE_CONNECTOR_RE.match(right_trunc)
        search_offset = conn_m.end() if conn_m is not None else 0
        after_conn = right_trunc[search_offset:]

        # Special BP slash-pair handling for sbp / dbp
        if analyte_id in {"sbp", "dbp"}:
            bp_m = re.match(
                r"^\s*(?P<sbp>\d+(?:[.,]\d+)?)\s*/\s*(?P<dbp>\d+(?:[.,]\d+)?)",
                after_conn,
            )
            if bp_m is not None:
                grp = "sbp" if analyte_id == "sbp" else "dbp"
                num_rel_start = search_offset + bp_m.start(grp)
                num_rel_end = search_offset + bp_m.end(grp)
                num_token = bp_m.group(grp)
                trailing_after_pair = after_conn[bp_m.end() :]
                unit_str, scale, offset, u_len = _extract_leading_valid_unit(
                    analyte_id, trailing_after_pair, canonical_unit
                )
                if unit_str is None:
                    if _has_conflicting_unit_after_vital(analyte_id, trailing_after_pair):
                        continue
                    unit_str = canonical_unit
                    scale = 1.0
                    offset = 0.0
                    u_len = 0
                num_abs_start = a_end + num_rel_start
                num_abs_end = a_end + num_rel_end
                quote_norm_end = a_end + search_offset + bp_m.end() + u_len
                if (num_abs_start, num_abs_end) in seen_num_spans:
                    continue
                if tabular_info is not None and tabular_info.is_in_reference_span(
                    norm_to_orig[num_abs_start]
                ):
                    continue
                if _is_inside_parenthetical_ref_or_range(norm_note, num_abs_start):
                    continue
                pre_num_ctx = norm_note[max(0, num_abs_start - 40) : num_abs_start]
                if (
                    _CONFLICT_DELTA_LEFT_RE.search(pre_num_ctx) is not None
                    or _CONFLICT_TARGET_RE.search(re.split(r"[,;]", pre_num_ctx)[-1]) is not None
                    or _CONFLICT_REF_RE.search(re.split(r"[,;]", pre_num_ctx)[-1]) is not None
                ):
                    continue
                val = parse_grounded_number(num_token)
                canon_val = val * (scale if scale is not None else 1.0) + offset
                seen_num_spans.add((num_abs_start, num_abs_end))
                o_start = norm_to_orig[a_start]
                o_end = norm_to_orig[min(quote_norm_end - 1, len(norm_to_orig) - 1)] + 1
                raw_cands.append(
                    MultiValueCandidate(
                        candidate_id="",
                        value=val,
                        unit=unit_str,
                        canonical_value=round(canon_val, 4),
                        canonical_unit=canonical_unit,
                        raw_quote=patient_note[o_start:o_end],
                        start_offset=o_start,
                        end_offset=o_end,
                        temporal_hint=_classify_temporal_hint(norm_note, a_start, quote_norm_end),
                    )
                )
                continue

        # Standard numeric match immediately after connector
        num_m = re.match(r"^\s*(?P<num>\d+(?:(?:,\d{3})+(?:\.\d+)?|[.,]\d+)?)", after_conn)
        if num_m is None:
            continue
        num_token = num_m.group("num")
        num_abs_start = a_end + search_offset + num_m.start("num")
        num_abs_end = a_end + search_offset + num_m.end("num")
        if (num_abs_start, num_abs_end) in seen_num_spans:
            continue

        # Filter parenthetical reference/range or explicit a-b ranges
        if tabular_info is not None and tabular_info.is_in_reference_span(
            norm_to_orig[num_abs_start]
        ):
            continue
        if _is_inside_parenthetical_ref_or_range(norm_note, num_abs_start):
            continue
        trailing_after_num = after_conn[num_m.end() :]
        if _CONFLICT_RANGE_RIGHT_RE.match(trailing_after_num) is not None:
            continue

        # Filter relative deltas, targets, references immediately before/after number
        pre_num_ctx = norm_note[max(0, num_abs_start - 45) : num_abs_start]
        if _CONFLICT_DELTA_LEFT_RE.search(pre_num_ctx) is not None:
            continue
        pre_num_clause = re.split(r"[,;]", pre_num_ctx)[-1]
        if (
            _CONFLICT_TARGET_RE.search(pre_num_clause) is not None
            or _CONFLICT_REF_RE.search(pre_num_clause) is not None
        ):
            continue

        unit_str, scale, offset, u_len = _extract_leading_valid_unit(
            analyte_id, trailing_after_num, canonical_unit
        )
        if unit_str is None:
            if analyte_id in _SINGLE_UNIT_VITAL_ANCHOR_RE:
                if _has_conflicting_unit_after_vital(analyte_id, trailing_after_num):
                    continue
                unit_str = canonical_unit
                scale = 1.0
                offset = 0.0
                u_len = 0
            elif analyte_id == "inr":
                unit_str = "dimensionless"
                scale = 1.0
                offset = 0.0
                u_len = 0
            else:
                continue

        quote_norm_end = num_abs_end + u_len
        post_unit_ctx = norm_note[quote_norm_end : min(len(norm_note), quote_norm_end + 35)]
        if _CONFLICT_DELTA_RIGHT_RE.match(post_unit_ctx) is not None:
            continue
        if (
            analyte_id not in {"heart_rate", "respiratory_rate"}
            and _CONFLICT_DOSE_SUFFIX_RE.match(trailing_after_num) is not None
        ):
            continue
        if analyte_id == "weight":
            bad_w, _ = _is_disallowed_weight_context(
                norm_note, max(0, a_start - 10), quote_norm_end
            )
            if bad_w:
                continue

        # Check right-side compartment marker (e.g. "Na мочи 15 ммоль/л")
        if not analyte_id.startswith("urine_"):
            if _CONFLICT_NON_SERUM_RE.search(post_unit_ctx[:24]) is not None:
                continue

        # Special BUN vs Urea mg/dL check: skip ambiguous bare mg/dL if quote says urea without BUN
        if analyte_id == "bun" and unit_str and normalize_unit_token(unit_str) == "mg/dl":
            local_u = norm_note[a_start:quote_norm_end]
            if _UREA_WORD_RE.search(local_u) and not _UREA_NITROGEN_OR_BUN_RE.search(local_u):
                rule_urea = resolve_unit_conversion("bun", "mg/dL_urea")
                if rule_urea is not None and rule_urea.scale is not None:
                    scale = rule_urea.scale
                    offset = rule_urea.offset

        cands_num = candidate_grounded_numbers(
            num_token,
            norm_quote=norm_note[a_start:quote_norm_end],
            analyte_id=analyte_id,
            raw_unit=unit_str,
        )
        if not cands_num:
            continue
        val = cands_num[0]
        canon_val = val * (scale if scale is not None else 1.0) + offset
        seen_num_spans.add((num_abs_start, num_abs_end))
        o_start = norm_to_orig[a_start]
        o_end = norm_to_orig[min(quote_norm_end - 1, len(norm_to_orig) - 1)] + 1
        raw_cands.append(
            MultiValueCandidate(
                candidate_id="",
                value=val,
                unit=unit_str,
                canonical_value=round(canon_val, 4),
                canonical_unit=canonical_unit,
                raw_quote=patient_note[o_start:o_end],
                start_offset=o_start,
                end_offset=o_end,
                temporal_hint=_classify_temporal_hint(norm_note, a_start, quote_norm_end),
            )
        )

    return raw_cands


def detect_multi_value_conflicts(
    spec: CalculatorSpec,
    patient_note: str,
    normalized_params: Mapping[str, float | int | bool | str],
    verified_spans: list[VerifiedEvidenceSpan],
    *,
    temporal_mode: TemporalMode = "admission_baseline",
    raw_parameters: Mapping[str, Any] | None = None,
) -> list[MultiValueConflict]:
    """Detect unresolved intra-note conflicting values in canonical units post-Gate-2."""
    if not patient_note:
        return []
    norm_note, norm_to_orig = normalize_with_mapping(patient_note)
    tabular_info = parse_tabular_lab_sheet(patient_note)
    ambiguous_panels = _find_ambiguous_slash_panels(patient_note)
    conflicts: list[MultiValueConflict] = []

    for policy in spec.fields:
        if policy.field_kind != "numeric_measurement":
            continue
        if not policy.analyte_id or not policy.canonical_unit or policy.name == "ast_uln":
            continue
        # Only inspect fields that were actually extracted into normalized_params
        if policy.name not in normalized_params:
            continue
        extracted_val = normalized_params[policy.name]
        if isinstance(extracted_val, bool) or not isinstance(extracted_val, (int, float)):
            continue
        extracted_canon = float(extracted_val)

        scanned = _scan_analyte_candidates(
            policy,
            patient_note,
            norm_note,
            norm_to_orig,
            ambiguous_panels,
            tabular_info=tabular_info,
        )
        # Ensure the extracted verified span is included in the candidate pool
        vspans = [sp for sp in verified_spans if sp.field_name == policy.name]
        if vspans:
            vsp = vspans[0]
            v_norm_start = 0
            v_norm_end = len(norm_note)
            for ni, oi in enumerate(norm_to_orig):
                if oi >= vsp.start_offset:
                    v_norm_start = ni
                    break
            for ni in range(len(norm_to_orig) - 1, -1, -1):
                if norm_to_orig[ni] < vsp.end_offset:
                    v_norm_end = ni + 1
                    break
            v_hint = _classify_temporal_hint(norm_note, v_norm_start, v_norm_end)
            raw_field = (
                _extract_field_dict(raw_parameters.get(policy.name))
                if raw_parameters
                else None
            )
            raw_u = (
                raw_field.get("unit")
                if raw_field and isinstance(raw_field.get("unit"), str)
                else policy.canonical_unit
            )
            raw_v = (
                float(raw_field["value"])
                if raw_field
                and isinstance(raw_field.get("value"), (int, float))
                and not isinstance(raw_field.get("value"), bool)
                else extracted_canon
            )
            overlaps_existing = any(
                c.start_offset < vsp.end_offset and vsp.start_offset < c.end_offset
                for c in scanned
            )
            if not overlaps_existing:
                scanned.append(
                    MultiValueCandidate(
                        candidate_id="",
                        value=raw_v,
                        unit=raw_u,
                        canonical_value=round(extracted_canon, 4),
                        canonical_unit=policy.canonical_unit,
                        raw_quote=vsp.raw_quote,
                        start_offset=vsp.start_offset,
                        end_offset=vsp.end_offset,
                        temporal_hint=v_hint,
                    )
                )

        if len(scanned) < 2:
            continue

        # Sort deterministically by offset and cluster agreeing canonical values within tolerance
        scanned.sort(key=lambda c: (c.start_offset, c.end_offset))
        clusters: list[list[MultiValueCandidate]] = []
        for cand in scanned:
            placed = False
            for cl in clusters:
                if _conflict_values_agree(cl[0].canonical_value, cand.canonical_value):
                    cl.append(cand)
                    placed = True
                    break
            if not placed:
                clusters.append([cand])

        if len(clusters) < 2:
            continue

        # Pick representative candidate per cluster (preserving explicit temporal hint if uniform)
        reps: list[MultiValueCandidate] = []
        extracted_idx: int | None = None
        for idx, cl in enumerate(clusters):
            rep = cl[0]
            if any(_conflict_values_agree(c.canonical_value, extracted_canon) for c in cl):
                if extracted_idx is None:
                    extracted_idx = idx
            hints = {c.temporal_hint for c in cl if c.temporal_hint != "unspecified"}
            chosen_hint: Literal["admission", "latest", "unspecified"] = (
                next(iter(hints)) if len(hints) == 1 else rep.temporal_hint
            )
            reps.append(
                rep.model_copy(
                    update={
                        "candidate_id": f"{policy.name}:cand_{idx}",
                        "temporal_hint": chosen_hint,
                    }
                )
            )

        # If an explicit hospital transfer separates earlier candidate 0 from a later
        # candidate in the note, tag the post-transfer candidate as "latest".
        if len(reps) >= 2:
            c0_end = reps[0].end_offset
            updated_reps: list[MultiValueCandidate] = [reps[0]]
            for cand in reps[1:]:
                if cand.temporal_hint == "unspecified" and cand.start_offset > c0_end:
                    between = patient_note[c0_end : cand.start_offset]
                    if re.search(
                        r"\b(?:transferred\s+to|over\s+the\s+course\s+of\s+\d+)\b",
                        between,
                        re.IGNORECASE,
                    ):
                        updated_reps.append(cand.model_copy(update={"temporal_hint": "latest"}))
                        continue
                updated_reps.append(cand)
            reps = updated_reps

        # TemporalMode resolution contract (0 regressions on serial MedCalc-Bench notes)
        if extracted_idx is not None:
            ext_hint = reps[extracted_idx].temporal_hint
            other_hints = [r.temporal_hint for i, r in enumerate(reps) if i != extracted_idx]
            if temporal_mode == "admission_baseline":
                if (
                    ext_hint == "admission"
                    and all(h == "latest" for h in other_hints)
                ):
                    continue
                if (
                    extracted_idx == 0
                    and ext_hint in {"admission", "unspecified"}
                    and all(h == "latest" for h in other_hints)
                ):
                    continue
            elif temporal_mode == "latest_current":
                if (
                    ext_hint == "latest"
                    and all(h == "admission" for h in other_hints)
                ):
                    continue
                if (
                    extracted_idx == len(reps) - 1
                    and ext_hint == "latest"
                    and all(h in {"admission", "unspecified"} for h in other_hints)
                ):
                    continue

        conflicts.append(
            MultiValueConflict(
                field_name=policy.name,
                analyte_id=policy.analyte_id,
                candidates=reps,
                risk_class_invariant=False,
            )
        )

    return conflicts
