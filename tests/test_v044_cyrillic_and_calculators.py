"""Comprehensive tests for v0.4.4 Cyrillic Gate 1-3 (UK/RU) & 4 new calculators (35 -> 39)."""

from __future__ import annotations

import json
import unicodedata

import pytest

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import SPECS_BY_SLUG
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.guards.anchors import match_boolean_anchor, parse_grounded_number
from paracelsus_harness.guards.grounding import normalize_with_mapping
from paracelsus_harness.guards.negation import (
    has_explicit_negation_evidence,
    has_family_history_marker,
    has_negation_without_override,
    has_post_negation,
)
from paracelsus_harness.guards.physiology import _infer_note_age_group
from paracelsus_harness.ui.suggest import suggest_calculators


def _run_replay(calculator_id: str, note: str, parameters: dict[str, object]):
    adapter = ReplayAdapter(responses=[json.dumps({"parameters": parameters})])
    engine = ParacelsusEngine(adapter, model_id="replay/v044-test", max_repair_turns=0)
    return engine.run_case(
        case_id=f"test_{calculator_id}",
        calculator_id=calculator_id,
        patient_note=note,
    )


# ---------------------------------------------------------------------------
# 1. Normalization, Unicode NFC, NBSP, Ukrainian apostrophe & decimal commas
# ---------------------------------------------------------------------------


def test_cyrillic_nfc_nbsp_and_apostrophe_normalization() -> None:
    note_nfd = unicodedata.normalize("NFD", "Пам\u2019ять\u00a0в\u00a0нормі, м`язи без слабкості.")
    norm_note, mapping = normalize_with_mapping(note_nfd)
    assert "пам'ять в нормі, м'язи без слабкості." == norm_note
    assert len(mapping) == len(norm_note)


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("36,6", 36.6),
        ("5,4", 5.4),
        ("112,5", 112.5),
        ("0,95", 0.95),
        ("1,200", 1200.0),
        ("12,500", 12500.0),
        ("12,500.5", 12500.5),
    ],
)
def test_parse_grounded_number_decimal_comma_vs_thousands(token: str, expected: float) -> None:
    assert parse_grounded_number(token) == pytest.approx(expected)


def test_cyrillic_decimal_comma_and_homoglyph_celsius_in_engine() -> None:
    # Cyrillic С (U+0421) in °С and decimal comma 38,6 °С + 5,4 ммоль/л
    out = _run_replay(
        "sirs",
        "Температура 38,6 °С, ЧСС 104 уд/хв, ЧД 24 /хв, лейкоцити 14,2 ×10^9/л.",
        {
            "temperature": {
                "status": "present",
                "raw_quote": "Температура 38,6 °С",
                "value": 38.6,
                "unit": "°С",
            },
            "heart_rate": {
                "status": "present",
                "raw_quote": "ЧСС 104 уд/хв",
                "value": 104.0,
                "unit": "уд/хв",
            },
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "ЧД 24 /хв",
                "value": 24.0,
                "unit": "/хв",
            },
            "paco2": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
            "wbc": {
                "status": "present",
                "raw_quote": "лейкоцити 14,2 ×10^9/л",
                "value": 14.2,
                "unit": "×10^9/л",
            },
            "bands_percent": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == 4


def test_mixed_uk_en_and_ru_en_clinical_notes() -> None:
    out_uk = _run_replay(
        "bmi",
        "Пацієнт 54 років, зріст 176 см, вага 82,5 кг (BMI check).",
        {
            "height": {
                "status": "present",
                "raw_quote": "зріст 176 см",
                "value": 176.0,
                "unit": "см",
            },
            "weight": {
                "status": "present",
                "raw_quote": "вага 82,5 кг",
                "value": 82.5,
                "unit": "кг",
            },
        },
    )
    assert out_uk.outcome == "ANSWERED"
    assert out_uk.calculated_answer == pytest.approx(82.5 / (1.76**2), rel=1e-4)

    out_ru = _run_replay(
        "map",
        "Пациент 62 лет, АД 130/80 мм рт. ст. (BP stable).",
        {
            "sbp": {
                "status": "present",
                "raw_quote": "АД 130/80 мм рт. ст.",
                "value": 130.0,
                "unit": "мм рт. ст.",
            },
            "dbp": {
                "status": "present",
                "raw_quote": "АД 130/80 мм рт. ст.",
                "value": 80.0,
                "unit": "мм рт. ст.",
            },
        },
    )
    assert out_ru.outcome == "ANSWERED"
    assert out_ru.calculated_answer == pytest.approx((130.0 + 2 * 80.0) / 3.0, rel=1e-4)


# ---------------------------------------------------------------------------
# 2. Cyrillic negations & pseudo-negations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "отрицает диабет",
        "нет отеков",
        "без кашля",
        "не выявлено признаков ТГВ",
        "не обнаружено асцита",
        "исключена ТЭЛА",
        "отсутствует мелена",
        "заперечує куріння",
        "немає набряків",
        "нема задишки",
        "не виявлено випоту",
        "виключено ТЕЛА",
        "відсутня мелена",
        "не палить",
        "не страждає на ЦД",
    ],
)
def test_cyrillic_negations_detected(text: str) -> None:
    assert has_negation_without_override(text.casefold())


@pytest.mark.parametrize(
    "text",
    [
        "нельзя исключить тэла",
        "не можна виключити тела",
        "не без одышки",
        "без динамики состояния",
        "без динаміки стану",
        "без улучшения симптомов",
        "без покращення симптомів",
    ],
)
def test_cyrillic_pseudo_negations_not_treated_as_negation(text: str) -> None:
    assert not has_negation_without_override(text.casefold())


def test_cyrillic_post_negation_and_family_history() -> None:
    assert has_post_negation(" не виявлено")
    assert has_post_negation(" отсутствует")
    assert has_explicit_negation_evidence("пацієнт заперечує ", "мелену", "")
    assert has_family_history_marker("сімейний анамнез: мати хворіла на іхс")
    assert has_family_history_marker("отец перенес инфаркт")


# ---------------------------------------------------------------------------
# 3. Cyrillic weight deltas & birth-weight exclusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("note", "quote", "val", "unit"),
    [
        ("Пацієнт 55 років, зріст 175 см, схуд на 5 кг за місяць.", "схуд на 5 кг", 5.0, "кг"),
        ("Пациент 60 лет, рост 178 см, потеря веса 4 кг.", "потеря веса 4 кг", 4.0, "кг"),
        (
            "Пацієнт 32 років, зріст 170 см, вага при народженні 3200 г.",
            "вага при народженні 3200 г",
            3200.0,
            "г",
        ),
        (
            "Пациент 28 лет, рост 180 см, родился с весом 3500 г.",
            "родился с весом 3500 г",
            3500.0,
            "г",
        ),
    ],
)
def test_cyrillic_disallowed_weight_context_blocked(
    note: str, quote: str, val: float, unit: str
) -> None:
    out = _run_replay(
        "bmi",
        note,
        {
            "height": {
                "status": "present",
                "raw_quote": note.split(",")[1].strip(),
                "value": 175.0,
                "unit": "см",
            },
            "weight": {"status": "present", "raw_quote": quote, "value": val, "unit": unit},
        },
    )
    assert out.outcome == "ABSTAIN"
    codes = {v.code for v in out.turns[0].guard_result.violations}
    assert "non_patient_target_value" in codes


def test_cyrillic_valid_weight_passes_alongside_delta() -> None:
    out = _run_replay(
        "bmi",
        "Пацієнт 50 років, схуд на 5 кг, поточна вага 72 кг, зріст 180 см.",
        {
            "height": {
                "status": "present",
                "raw_quote": "зріст 180 см",
                "value": 180.0,
                "unit": "см",
            },
            "weight": {"status": "present", "raw_quote": "вага 72 кг", "value": 72.0, "unit": "кг"},
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == pytest.approx(72.0 / (1.80**2), rel=1e-4)


# ---------------------------------------------------------------------------
# 4. Cyrillic age profile inference & boolean anchors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("note", "expected"),
    [
        ("Пацієнт 64 роки, поступив зі скаргами на задишку.", "adult"),
        ("Больной 58 лет, АД 150/90 мм рт. ст.", "adult"),
        ("Новонароджений, маса 3,2 кг.", "pediatric"),
        ("Мати 70 років хворіла на ЦД; дитина 6 років.", "pediatric"),
        ("Пацієнт 42 років, в анамнезі новонароджений період без ускладнень.", "adult"),
    ],
)
def test_cyrillic_age_group_inference(note: str, expected: str) -> None:
    assert _infer_note_age_group(note) == expected


@pytest.mark.parametrize(
    ("slug", "field_name", "quote"),
    [
        ("cha2ds2_vasc", "hypertension", "в анамнезі АГ II ст."),
        ("cha2ds2_vasc", "chf", "діагноз: ХСН ІІА"),
        ("cha2ds2_vasc", "diabetes", "супутній ЦД 2 типу"),
        ("cha2ds2_vasc", "stroke_tia_te", "перенесений ОНМК у 2022 р."),
        ("cha2ds2_vasc", "vascular_disease", "ІХС, постінфарктний кардіосклероз"),
        ("wells_pe", "pe_most_likely", "підозра на ТЕЛА"),
        ("wells_dvt", "prior_dvt", "в анамнезі ТГВ правої ноги"),
        ("glasgow_blatchford", "melena", "скарги на мелену"),
        ("glasgow_blatchford", "syncope", "епізод синкопе вдома"),
        ("bisap", "pleural_effusion", "на рентгені плевральний випіт"),
        ("curb_65", "confusion", "відмічається сплутаність свідомості"),
    ],
)
def test_cyrillic_boolean_anchors_match(slug: str, field_name: str, quote: str) -> None:
    policy = SPECS_BY_SLUG[slug].field_map[field_name]
    assert match_boolean_anchor(quote, policy.anchor_terms)


def test_cyrillic_auto_suggest() -> None:
    sugs, _ = suggest_calculators(
        "Чоловік 62 років, креатинін 140 мкмоль/л, вага 80 кг, зріст 176 см.", limit=5
    )
    slugs = [s.calculator_id for s in sugs]
    assert any(s in slugs for s in ("cockcroft_gault_crcl", "ckd_epi_2021_cr", "bmi"))

    sugs2, _ = suggest_calculators(
        "Пацієнт 45 років, натрій 152 ммоль/л, вага 70 кг, чоловік.", limit=5
    )
    assert "free_water_deficit" in [s.calculator_id for s in sugs2]


# ---------------------------------------------------------------------------
# 5. Four new v0.4.4 calculators (apri, winter_formula, free_water_deficit, centor_mcisaac)
# ---------------------------------------------------------------------------


def test_apri_formula_and_units() -> None:
    # AST 80 U/L, ULN 40 U/L, PLT 100 x10^9/L => (80/40)/100 * 100 = 2.0
    assert compute_calculator("apri", {"ast": 80.0, "platelets": 100.0})[0] == pytest.approx(2.0)
    assert compute_calculator("apri", {"ast": 80.0, "platelets": 100.0, "ast_uln": 32.0})[
        0
    ] == pytest.approx(2.5)
    out = _run_replay(
        "apri",
        "АСТ 80 Од/л, тромбоцити 100 ×10^9/л.",
        {
            "ast": {"status": "present", "raw_quote": "АСТ 80 Од/л", "value": 80.0, "unit": "Од/л"},
            "platelets": {
                "status": "present",
                "raw_quote": "тромбоцити 100 ×10^9/л",
                "value": 100.0,
                "unit": "×10^9/л",
            },
            "ast_uln": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == pytest.approx(2.0)


def test_winter_formula_and_flag() -> None:
    val, flags = compute_calculator("winter_formula", {"bicarbonate": 12.0})
    assert val == pytest.approx(26.0)
    assert any(f.flag_code == "expected_paco2_range_plus_minus_2" for f in flags)


def test_free_water_deficit_tbw_factors_and_normonatremia_flag() -> None:
    # Child (age 10, Female, 30 kg, Na 154) -> TBW 0.6 -> 0.6 * 30 * (154/140 - 1) = 1.8 L
    assert compute_calculator(
        "free_water_deficit", {"sex": "Female", "age": 10.0, "weight": 30.0, "sodium": 154.0}
    )[0] == pytest.approx(1.8)
    # Adult male (age 40, 70 kg, Na 154) -> TBW 0.6 -> 4.2 L
    assert compute_calculator(
        "free_water_deficit", {"sex": "Male", "age": 40.0, "weight": 70.0, "sodium": 154.0}
    )[0] == pytest.approx(4.2)
    # Adult female (age 40, 60 kg, Na 154) -> TBW 0.5 -> 3.0 L
    assert compute_calculator(
        "free_water_deficit", {"sex": "Female", "age": 40.0, "weight": 60.0, "sodium": 154.0}
    )[0] == pytest.approx(3.0)
    # Elderly male (age 70, 70 kg, Na 154) -> TBW 0.5 -> 3.5 L
    assert compute_calculator(
        "free_water_deficit", {"sex": "Male", "age": 70.0, "weight": 70.0, "sodium": 154.0}
    )[0] == pytest.approx(3.5)
    # Elderly female (age 70, 60 kg, Na 154) -> TBW 0.45 -> 2.7 L
    assert compute_calculator(
        "free_water_deficit", {"sex": "Female", "age": 70.0, "weight": 60.0, "sodium": 154.0}
    )[0] == pytest.approx(2.7)
    # Normonatremia (Na 138 <= 140) emits warning flag
    val_norm, flags_norm = compute_calculator(
        "free_water_deficit", {"sex": "Male", "age": 40.0, "weight": 70.0, "sodium": 138.0}
    )
    assert val_norm < 0.0
    assert any(f.flag_code == "no_hypernatremia_deficit" for f in flags_norm)


def test_centor_mcisaac_math_and_partial_bounds() -> None:
    # Child (age 8 -> +1), T 38.8 (+1), no cough (+1), nodes (+1), exudate (+1) => 5
    assert (
        compute_calculator(
            "centor_mcisaac",
            {
                "temperature": 38.8,
                "age": 8.0,
                "absence_of_cough": True,
                "tender_anterior_cervical_adenopathy": True,
                "tonsillar_swelling_or_exudate": True,
            },
        )[0]
        == 5
    )
    # Adult >=45 (-1), T 37.0 (0), all False => -1
    assert (
        compute_calculator(
            "centor_mcisaac",
            {
                "temperature": 37.0,
                "age": 50.0,
                "absence_of_cough": False,
                "tender_anterior_cervical_adenopathy": False,
                "tonsillar_swelling_or_exudate": False,
            },
        )[0]
        == -1
    )

    # PARTIAL bounds: child (age 10 -> +1), T 38.5 (+1), absence_of_cough True (+1),
    # other 2 bool criteria not_mentioned -> [3, 5]
    out = _run_replay(
        "centor_mcisaac",
        "Дитина 10 років, температура 38,5 °С, без кашлю.",
        {
            "temperature": {
                "status": "present",
                "raw_quote": "температура 38,5 °С",
                "value": 38.5,
                "unit": "°С",
            },
            "age": {"status": "present", "raw_quote": "10 років", "value": 10.0, "unit": "років"},
            "absence_of_cough": {
                "status": "present",
                "raw_quote": "без кашлю",
                "value": True,
            },
            "tender_anterior_cervical_adenopathy": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
            },
            "tonsillar_swelling_or_exudate": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
            },
        },
    )
    assert out.outcome == "PARTIAL"
    assert out.answer_bounds is not None
    assert out.answer_bounds.min == 3.0
    assert out.answer_bounds.max == 5.0


# ---------------------------------------------------------------------------
# 6. v0.4.4-fix P1/P2 audit regression tests
# ---------------------------------------------------------------------------


def test_ukrainian_cholovik_adult_male_not_excluded_and_blocks_impossible_weight() -> None:
    note = "Чоловік 62 років, зріст 176 см, вага 4 кг."
    assert _infer_note_age_group(note) == "adult"
    out = _run_replay(
        "bmi",
        note,
        {
            "height": {
                "status": "present",
                "raw_quote": "зріст 176 см",
                "value": 176.0,
                "unit": "см",
            },
            "weight": {
                "status": "present",
                "raw_quote": "вага 4 кг",
                "value": 4.0,
                "unit": "кг",
            },
        },
    )
    assert out.outcome == "ABSTAIN"
    codes = {v.code for v in out.turns[0].guard_result.violations}
    assert "hard_impossible_bound" in codes


@pytest.mark.parametrize(
    ("cough_note", "cough_quote", "cough_status", "cough_val", "expected_outcome", "expected_ans"),
    [
        ("без кашлю", "без кашлю", "present", True, "ANSWERED", 3),
        ("сухий кашель", "сухий кашель", "present", True, "ABSTAIN", None),
        ("сухий кашель", "сухий кашель", "absent", False, "ANSWERED", 2),
        ("без кашлю", "без кашлю", "absent", False, "ABSTAIN", None),
    ],
)
def test_centor_absence_of_cough_four_way_polarity_matrix(
    cough_note: str,
    cough_quote: str,
    cough_status: str,
    cough_val: bool,
    expected_outcome: str,
    expected_ans: int | None,
) -> None:
    note = (
        f"Дитина 10 років, температура 38,5 °С, {cough_note}. "
        "Лімфаденопатія відсутня, мигдалики без нальоту."
    )
    out = _run_replay(
        "centor_mcisaac",
        note,
        {
            "temperature": {
                "status": "present",
                "raw_quote": "температура 38,5 °С",
                "value": 38.5,
                "unit": "°С",
            },
            "age": {
                "status": "present",
                "raw_quote": "10 років",
                "value": 10.0,
                "unit": "років",
            },
            "absence_of_cough": {
                "status": cough_status,
                "raw_quote": cough_quote,
                "value": cough_val,
            },
            "tender_anterior_cervical_adenopathy": {
                "status": "absent",
                "raw_quote": "Лімфаденопатія відсутня",
                "value": False,
            },
            "tonsillar_swelling_or_exudate": {
                "status": "absent",
                "raw_quote": "мигдалики без нальоту",
                "value": False,
            },
        },
    )
    assert out.outcome == expected_outcome
    assert out.calculated_answer == expected_ans


def test_ukrainian_age_abbreviation_r_dot_boundary() -> None:
    from paracelsus_harness.guards.anchors import _SELF_ANCHORING_UNIT_RE
    from paracelsus_harness.ui.suggest import _AGE_SELF_RE

    assert _SELF_ANCHORING_UNIT_RE["age"].search("64 р.") is not None
    assert _SELF_ANCHORING_UNIT_RE["age"].search("64 р., ат 140/90 мм рт. ст.") is not None
    assert _AGE_SELF_RE.search("64 р.") is not None
    assert _AGE_SELF_RE.search("64 р., ат 140/90 мм рт. ст.") is not None
    sugs, _ = suggest_calculators("Пацієнт 64 р., АТ 140/90 мм рт. ст., ЧСС 88 уд/хв.", limit=5)
    assert any(s.calculator_id in {"map", "shock_index"} for s in sugs)


@pytest.mark.parametrize(
    ("note", "bare_quote", "val"),
    [
        ("Чоловік 55 років, зріст 175 см, схуд на 5 кг за місяць.", "5 кг", 5.0),
        ("Пациент 60 лет, рост 178 см, потерял 4 кг.", "4 кг", 4.0),
        ("Пацієнт 50 років, зріст 175 см, втратив 5 кг.", "5 кг", 5.0),
        ("Пацієнт 48 років, зріст 175 см, схуднув на 6 кг.", "6 кг", 6.0),
    ],
)
def test_cyrillic_bare_weight_delta_quote_and_verbs_blocked(
    note: str, bare_quote: str, val: float
) -> None:
    h_quote = "зріст 175 см" if "зріст 175 см" in note else "рост 178 см"
    h_val = 175.0 if "175" in h_quote else 178.0
    out = _run_replay(
        "bmi",
        note,
        {
            "height": {"status": "present", "raw_quote": h_quote, "value": h_val, "unit": "см"},
            "weight": {"status": "present", "raw_quote": bare_quote, "value": val, "unit": "кг"},
        },
    )
    assert out.outcome == "ABSTAIN"
    codes = {v.code for v in out.turns[0].guard_result.violations}
    assert "non_patient_target_value" in codes


def test_cyrillic_icu_auto_suggest_pao2_fio2() -> None:
    sugs, _ = suggest_calculators(
        "Реанімація: PaO2 85 мм рт. ст., FiO2 50%, калій 4,5 ммоль/л.", limit=5
    )
    assert "pao2_fio2" in [s.calculator_id for s in sugs]
