"""Static CI linter for paracelsus_harness/specs/boolean_anchors.json (PR #51)."""

from __future__ import annotations

import re
from collections import defaultdict

from paracelsus_harness.guards.anchors import _compile_boolean_anchor_pattern
from paracelsus_harness.specs import load_spec_json

_LATIN_RE = re.compile(r"[a-z]", re.IGNORECASE)
_CYRILLIC_RE = re.compile(r"[а-яёіїєґ]", re.IGNORECASE)

# Explicit exact-match Cyrillic anchors allowed without trailing '*' stem
_EXACT_CYRILLIC_ANCHOR_ALLOWLIST: frozenset[str] = frozenset(
    {
        # Clinical acronyms (2-4 letters)
        "аг",
        "ад",
        "акш",
        "ат",
        "гім",
        "гпмк",
        "жкк",
        "ибс",
        "имт",
        "іхс",
        "імт",
        "мнв",
        "мно",
        "нпвс",
        "нпзз",
        "оим",
        "онмк",
        "сд",
        "сзвр",
        "сирс",
        "сірс",
        "сн",
        "ссвр",
        "тгв",
        "тела",
        "тиа",
        "тіа",
        "тэла",
        "фв",
        "хбп",
        "хсн",
        "ххн",
        "цд",
        "шкг",
        "шкк",
        # Short roots (<4 letters) or exact inflected forms
        "рак",
        "рака",
        "раку",
        "раком",
        "раке",
        "рожа",
        "кома",
        "коми",
        "комы",
        "коме",
    }
)

# Bare homographs known to collide with family_history / physiology / prose
_FORBIDDEN_HOMOGRAPHS: frozenset[str] = frozenset(
    {
        "мати",
        "брати",
        "матеріал",
        "материал",
        "муж",
        "мужчин*",
        "дитинств*",
    }
)

# Clinically justified cross-scale field groups that may share anchors.
# Any anchor shared across a set of fields NOT contained in one of these clusters
# is flagged as an accidental copy-paste / overly generic cross-field collision.
_SHARED_ANCHOR_ALLOWED_CLUSTERS: tuple[frozenset[str], ...] = (
    # Oncology across Wells PE & Wells DVT
    frozenset({"active_cancer", "malignancy"}),
    # Mental status across CURB-65, qSOFA, BISAP
    frozenset({"altered_mentation", "confusion", "impaired_mental_status"}),
    # Heart failure across CHA2DS2-VASc & Glasgow-Blatchford
    frozenset({"cardiac_failure", "chf"}),
    # Hepatic disease across HAS-BLED & Glasgow-Blatchford
    frozenset({"hepatic_disease", "liver_disease"}),
    # Vascular / stroke / premature CVD history across CHA2DS2-VASc, HEART, HAS-BLED
    frozenset(
        {
            "atherosclerotic_disease",
            "family_history_premature_cvd",
            "stroke_history",
            "stroke_tia_te",
            "vascular_disease",
        }
    ),
    # Thromboembolism / DVT / PE signs & differential across Wells PE & Wells DVT
    frozenset(
        {
            "alternative_dx_as_likely",
            "calf_swelling_gt_3cm",
            "clinical_dvt_signs",
            "entire_leg_swollen",
            "localized_tenderness",
            "pe_most_likely",
            "pitting_edema_symptomatic_leg",
            "prior_dvt",
            "prior_pe",
            "stroke_tia_te",
        }
    ),
    # Immobilization / paralysis / surgery across Wells PE & Wells DVT
    frozenset({"bedridden_gt_3d", "immobilization_3d", "paralysis_paresis_plaster"}),
    frozenset({"major_surgery_12w", "surgery_4w"}),
    # Renal disease & dialysis across MELD-Na & HAS-BLED
    frozenset({"cvvhd_24h_past_week", "dialysis_twice_past_week", "renal_disease"}),
    # GI bleeding across HAS-BLED & Glasgow-Blatchford
    frozenset({"melena", "prior_bleeding"}),
)


def _load_fields() -> dict[str, list[str]]:
    data = load_spec_json("boolean_anchors.json")
    assert isinstance(data, dict)
    fields = data.get("fields")
    assert isinstance(fields, dict) and len(fields) > 0
    return fields


def test_boolean_anchors_structure_language_coverage_and_no_duplicates() -> None:
    fields = _load_fields()
    empties: list[tuple[str, object]] = []
    duplicates: list[tuple[str, str]] = []
    missing_en: list[str] = []
    missing_cyr: list[str] = []
    too_short: list[tuple[str, str]] = []

    for field, terms in fields.items():
        assert isinstance(terms, list) and len(terms) > 0, f"Empty anchor list for {field}"
        seen: set[str] = set()
        has_en = False
        has_cyr = False
        for term in terms:
            if not isinstance(term, str) or not term.strip() or term != term.strip():
                empties.append((field, term))
                continue
            if len(term) < 2:
                too_short.append((field, term))
            norm = term.casefold().replace("ё", "е")
            if norm in seen:
                duplicates.append((field, term))
            seen.add(norm)
            if _LATIN_RE.search(term):
                has_en = True
            if _CYRILLIC_RE.search(term):
                has_cyr = True
        if not has_en:
            missing_en.append(field)
        if not has_cyr:
            missing_cyr.append(field)

    assert empties == [], f"Empty or untrimmed anchors: {empties}"
    assert too_short == [], f"Anchors shorter than 2 chars: {too_short}"
    assert duplicates == [], f"Duplicate anchors within same field: {duplicates}"
    assert missing_en == [], f"Fields missing English anchors: {missing_en}"
    assert missing_cyr == [], f"Fields missing Cyrillic (UK/RU) anchors: {missing_cyr}"


def test_boolean_anchors_all_patterns_compile() -> None:
    fields = _load_fields()
    failures: list[tuple[str, str, str]] = []
    for field, terms in fields.items():
        for term in terms:
            try:
                pat = _compile_boolean_anchor_pattern(term)
                assert pat.pattern
            except Exception as exc:  # pragma: no cover - defensive lint failure path
                failures.append((field, term, str(exc)))
    assert failures == [], f"Regex compilation failures in boolean_anchors.json: {failures}"


def test_boolean_anchors_cyrillic_stem_length_and_allowlist() -> None:
    fields = _load_fields()
    short_stems: list[tuple[str, str, str]] = []
    unstemmed: list[tuple[str, str]] = []

    for field, terms in fields.items():
        for term in terms:
            if not _CYRILLIC_RE.search(term):
                continue
            for tok in term.split():
                if tok.endswith("*") and len(tok[:-1]) < 4:
                    short_stems.append((field, term, tok))
            if "*" not in term and term not in _EXACT_CYRILLIC_ANCHOR_ALLOWLIST:
                unstemmed.append((field, term))

    assert short_stems == [], f"Cyrillic stems shorter than 4 chars: {short_stems}"
    assert unstemmed == [], f"Unstemmed Cyrillic anchors not in allowlist: {unstemmed}"


def test_boolean_anchors_no_forbidden_homographs() -> None:
    fields = _load_fields()
    hits: list[tuple[str, str]] = []
    for field, terms in fields.items():
        for term in terms:
            norm = term.strip().casefold().replace("ё", "е")
            if norm in _FORBIDDEN_HOMOGRAPHS:
                hits.append((field, term))
    assert hits == [], f"Forbidden homographs found in boolean_anchors.json: {hits}"


def test_boolean_anchors_cross_field_collisions_within_allowed_clusters() -> None:
    fields = _load_fields()
    by_term: dict[str, set[str]] = defaultdict(set)
    for field, terms in fields.items():
        for term in terms:
            norm = term.strip().casefold().replace("ё", "е")
            by_term[norm].add(field)

    unexpected: list[tuple[str, list[str]]] = []
    for norm_term, field_set in sorted(by_term.items()):
        if len(field_set) <= 1:
            continue
        if not any(field_set <= cluster for cluster in _SHARED_ANCHOR_ALLOWED_CLUSTERS):
            unexpected.append((norm_term, sorted(field_set)))

    assert unexpected == [], (
        "Unexpected cross-field boolean anchor collisions outside clinical allowlist: "
        f"{unexpected}"
    )
