"""Regression & contract tests for PR #46 (GUARD_VERSION = '0.3.8', 24 Red-Team fixes)."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from paracelsus_harness import GUARD_VERSION
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.bundles import (
    CANONICAL_SCALAR_CONCEPTS,
    CONCEPTS_BY_ID,
    _validate_shared_scalar_value,
    build_bundle_follow_up,
    detect_cross_card_scalar_conflicts,
    resume_bundle_with_operator_inputs,
)
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.guards.pipeline import run_all_guards
from paracelsus_harness.specs import load_spec_json
from paracelsus_harness.ui.suggest import suggest_calculators


def _blank_payload(calc_id: str) -> dict[str, Any]:
    spec = get_calculator_spec(calc_id)
    out: dict[str, Any] = {}
    for f in spec.fields:
        if f.field_kind == "numeric_measurement":
            out[f.name] = {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            }
        elif f.field_kind == "clinical_judgment":
            out[f.name] = {
                "status": "not_mentioned",
                "raw_quotes": [],
                "rationale": "",
                "value": None,
            }
        else:
            out[f.name] = {"status": "not_mentioned", "raw_quote": None, "value": None}
    return out


def _run_engine(
    calc_id: str,
    note: str,
    params: dict[str, Any],
    *,
    policy: str = "strict_clinical",
):
    payload = _blank_payload(calc_id)
    payload.update(params)
    raw_json = json.dumps({"parameters": payload}, ensure_ascii=False)
    engine = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[raw_json]),
        model_id="test-replay",
        max_repair_turns=0,
    )
    return engine.run_case(
        case_id=f"rt_{calc_id}",
        calculator_id=calc_id,
        patient_note=note,
        missing_criterion_policy=policy,  # type: ignore[arg-type]
    )


def _field_v_codes(calc_id: str, note: str, overrides: dict[str, Any], field: str) -> list[str]:
    spec = get_calculator_spec(calc_id)
    raw = _blank_payload(calc_id)
    raw.update(overrides)
    res = run_all_guards(spec, note, raw)
    return [v.code for v in res.violations if v.field_name == field]


def test_guard_version_is_038() -> None:
    assert tuple(int(p) for p in GUARD_VERSION.split(".")) >= (0, 3, 8)


# ---------------------------------------------------------------------------
# P0-1: Russian "Мужчина" / "Мужской" / "муж." / UK "Чоловік" pediatric guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "note",
    [
        "Мужчина 15 лет. ЧД 24/мин, АД 85/50 мм рт.ст., спутанность сознания.",
        "Мужской пол, 15 лет. ЧД 24/мин, АД 85/50 мм рт.ст., спутанность сознания.",
        "Пол: муж., 16 лет. ЧД 24/мин, АД 85/50 мм рт.ст., спутанность сознания.",
        "Чоловік 15 років. ЧДР 24/хв, АТ 85/50 мм рт.ст., сплутаність свідомості.",
    ],
)
def test_p0_1_male_pediatric_note_triggers_population_mismatch(note: str) -> None:
    is_uk = "Чоловік" in note
    params = {
        "respiratory_rate": {
            "status": "present",
            "value": 24,
            "unit": "/хв" if is_uk else "/мин",
            "raw_quote": "ЧДР 24/хв" if is_uk else "ЧД 24/мин",
        },
        "sbp": {
            "status": "present",
            "value": 85,
            "unit": "мм рт.ст.",
            "raw_quote": "АТ 85/50 мм рт.ст." if is_uk else "АД 85/50 мм рт.ст.",
        },
        "altered_mentation": {
            "status": "present",
            "value": True,
            "raw_quote": "сплутаність свідомості" if is_uk else "спутанность сознания",
        },
    }
    out = _run_engine("qsofa", note, params)
    assert out.outcome == "ABSTAIN"
    codes = {v.code for v in out.turns[-1].guard_result.violations}
    assert "population_mismatch_strict" in codes


def test_p0_1_adult_male_and_husband_relative_preserved() -> None:
    out_adult = _run_engine(
        "qsofa",
        "Мужчина 65 лет. ЧД 24/мин, АД 85/50 мм рт.ст., спутанность сознания.",
        {
            "respiratory_rate": {
                "status": "present",
                "value": 24,
                "unit": "/мин",
                "raw_quote": "ЧД 24/мин",
            },
            "sbp": {
                "status": "present",
                "value": 85,
                "unit": "мм рт.ст.",
                "raw_quote": "АД 85/50 мм рт.ст.",
            },
            "altered_mentation": {
                "status": "present",
                "value": True,
                "raw_quote": "спутанность сознания",
            },
        },
    )
    assert out_adult.outcome == "ANSWERED"
    assert out_adult.calculated_answer == 3

    from paracelsus_harness.guards.physiology import _infer_note_age_group

    assert _infer_note_age_group("У мужа 15 лет назад был инфаркт.") is None
    assert _infer_note_age_group("Муж 50 лет перенёс инсульт.") is None


# ---------------------------------------------------------------------------
# P0-2: resume_with_operator_inputs under benchmark_zero_fill on GCS
# ---------------------------------------------------------------------------


def test_p0_2_resume_gcs_benchmark_zero_fill_no_crash() -> None:
    out0 = _run_engine(
        "gcs",
        "Patient opens eyes spontaneously (E4).",
        {"eye_opening": {"status": "present", "value": "4", "raw_quote": "E4"}},
        policy="benchmark_zero_fill",
    )
    assert out0.outcome == "PARTIAL"
    engine = ParacelsusEngine(adapter=ReplayAdapter(responses=[]), model_id="test-replay")
    out1 = engine.resume_with_operator_inputs(out0, {"motor_response": "6"})
    assert out1.outcome == "PARTIAL"
    assert out1.answer_bounds is not None
    assert out1.answer_bounds.min == 11.0
    assert out1.answer_bounds.max == 15.0
    out2 = engine.resume_with_operator_inputs(out1, {"verbal_response": "5"})
    assert out2.outcome == "ANSWERED"
    assert out2.calculated_answer == 15


# ---------------------------------------------------------------------------
# P0-3: Decimal & abbreviation dots in left/right sentence windows + anti-merge
# ---------------------------------------------------------------------------


def test_p0_3_sentence_boundary_dots_catch_bypasses_and_prevent_merge() -> None:
    assert "negated_criterion_marked_true" in _field_v_codes(
        "cha2ds2_vasc",
        "No CKD (Cr 0.9 mg/dL) or diabetes.",
        {"diabetes": {"status": "present", "value": True, "raw_quote": "diabetes"}},
        "diabetes",
    )
    for bp_str in ("мм рт. ст.", "мм рт.ст."):
        assert "negated_criterion_marked_true" in _field_v_codes(
            "cha2ds2_vasc",
            f"Отрицает АГ (АД 120/80 {bp_str}) и СД.",
            {"diabetes": {"status": "present", "value": True, "raw_quote": "СД"}},
            "diabetes",
        )
    assert "family_history_disallowed" in _field_v_codes(
        "cha2ds2_vasc",
        "Family hx: mother (age 60 y.o.) had stroke.",
        {"stroke_tia_te": {"status": "present", "value": True, "raw_quote": "had stroke"}},
        "stroke_tia_te",
    )

    # Anti-merge: new capitalized sentence after abbreviation MUST break sentence!
    assert (
        _field_v_codes(
            "cha2ds2_vasc",
            "Отрицает ИБС, АГ 2 ст. СД 2 типа.",
            {"diabetes": {"status": "present", "value": True, "raw_quote": "СД 2 типа"}},
            "diabetes",
        )
        == []
    )
    assert (
        _field_v_codes(
            "cha2ds2_vasc",
            "Инфаркт в 2018 г. Сахарного диабета нет.",
            {"vascular_disease": {"status": "present", "value": True, "raw_quote": "Инфаркт"}},
            "vascular_disease",
        )
        == []
    )
    assert "negated_criterion_marked_true" in _field_v_codes(
        "cha2ds2_vasc",
        "Инфаркт в 2018 г. Сахарного диабета нет.",
        {"diabetes": {"status": "present", "value": True, "raw_quote": "Сахарного диабета"}},
        "diabetes",
    )


# ---------------------------------------------------------------------------
# P0-4: Cyrillic ШВЛ / ИВЛ / ЭТТ / ЕТТ in GCS verbal guard + anti-FP NIV/extub
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("note", "v_quote"),
    [
        ("Пацієнт на ШВЛ, E2, M4.", "на ШВЛ"),
        ("Пациент на ИВЛ, E2, M4.", "на ИВЛ"),
        ("Установлена ЭТТ, E2, M4.", "ЭТТ"),
        ("Встановлена ЕТТ, E2, M4.", "ЕТТ"),
    ],
)
def test_p0_4_cyrillic_airway_terms_degrade_gcs_to_partial(note: str, v_quote: str) -> None:
    out = _run_engine(
        "gcs",
        note,
        {
            "eye_opening": {"status": "present", "value": "2", "raw_quote": "E2"},
            "verbal_response": {"status": "present", "value": "1", "raw_quote": v_quote},
            "motor_response": {"status": "present", "value": "4", "raw_quote": "M4"},
        },
    )
    assert out.outcome == "PARTIAL"
    assert any(fl.flag_code == "unassessable_airway_or_not_assessed" for fl in out.clinical_flags)


@pytest.mark.parametrize(
    "note",
    [
        "Пациент на НИВЛ, E4, V1, M6.",
        "Пацієнт на НІВЛ, E4, V1, M6.",
        "Екстубований вчора, без ШВЛ, E4, V1, M6.",
    ],
)
def test_p0_4_niv_and_extubated_do_not_false_trigger_gcs_intubation(note: str) -> None:
    out = _run_engine(
        "gcs",
        note,
        {
            "eye_opening": {"status": "present", "value": "4", "raw_quote": "E4"},
            "verbal_response": {"status": "present", "value": "1", "raw_quote": "V1"},
            "motor_response": {"status": "present", "value": "6", "raw_quote": "M6"},
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == 11
    assert not any(
        fl.flag_code == "unassessable_airway_or_not_assessed" for fl in out.clinical_flags
    )


# ---------------------------------------------------------------------------
# P0-5: RU/UK unperformed lab guard (strict 'не ') + Cyrillic 'Уреа' BUN trap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "note", "val"),
    [
        ("initial_troponin", "Тропонин не сдавался.", "less than or equal to normal limit"),
        ("ecg", "ЕКГ не знімалась.", "Normal"),
        ("initial_troponin", "Кров на тропонін не бралась.", "less than or equal to normal limit"),
    ],
)
def test_p0_5a_cyrillic_unperformed_tests_degrade_heart_score_to_partial(
    field: str, note: str, val: str
) -> None:
    spec = get_calculator_spec("heart_score")
    raw = _blank_payload("heart_score")
    raw[field] = {"status": "present", "value": val, "raw_quotes": [note[:-1]], "rationale": "r"}
    res = run_all_guards(spec, note, raw)
    assert field in res.unmentioned_fields
    assert any(fl.flag_code == "pending_or_unperformed" for fl in res.clinical_flags)


@pytest.mark.parametrize(
    ("field", "note", "val"),
    [
        (
            "initial_troponin",
            "Тропонин сдавался утром — норма.",
            "less than or equal to normal limit",
        ),
        ("ecg", "ЕКГ знімалась о 10:00 — без змін.", "Normal"),
    ],
)
def test_p0_5a_performed_cyrillic_tests_not_flagged_pending(
    field: str, note: str, val: str
) -> None:
    spec = get_calculator_spec("heart_score")
    raw = _blank_payload("heart_score")
    raw[field] = {"status": "present", "value": val, "raw_quotes": [note[:-1]], "rationale": "r"}
    res = run_all_guards(spec, note, raw)
    assert field not in res.unmentioned_fields
    assert not any(fl.flag_code == "pending_or_unperformed" for fl in res.clinical_flags)


def test_p0_5b_cyrillic_urea_bun_trap_mass_only() -> None:
    assert "unknown_or_incompatible_unit" in _field_v_codes(
        "curb_65",
        "Уреа 60 mg/dL.",
        {"bun": {"status": "present", "value": 60, "unit": "mg/dL", "raw_quote": "Уреа 60 mg/dL"}},
        "bun",
    )
    spec = get_calculator_spec("curb_65")
    raw = _blank_payload("curb_65")
    raw["bun"] = {
        "status": "present",
        "value": 60,
        "unit": "mg/dL_urea",
        "raw_quote": "Уреа 60 mg/dL",
    }
    res_urea = run_all_guards(spec, "Уреа 60 mg/dL.", raw)
    assert not [v for v in res_urea.violations if v.field_name == "bun"]
    assert abs(float(res_urea.normalized_params["bun"]) - 28.0) < 0.05

    raw_mmol = _blank_payload("curb_65")
    raw_mmol["bun"] = {
        "status": "present",
        "value": 8.5,
        "unit": "mmol/L",
        "raw_quote": "Уреа 8.5 ммоль/л",
    }
    res_mmol = run_all_guards(spec, "Уреа 8.5 ммоль/л.", raw_mmol)
    assert not [v for v in res_mmol.violations if v.field_name == "bun"]
    assert abs(float(res_mmol.normalized_params["bun"]) - 23.817) < 0.05


# ---------------------------------------------------------------------------
# P1-1: boolean_anchors.json Cyrillic stem contract & inflected forms
# ---------------------------------------------------------------------------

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


def test_p1_1_boolean_anchors_cyrillic_stem_contract() -> None:
    data = load_spec_json("boolean_anchors.json")
    cyr_re = re.compile(r"[а-яёіїєґ]", re.IGNORECASE)
    unstemmed: list[tuple[str, str]] = []
    short_stems: list[tuple[str, str, str]] = []
    for field, terms in data["fields"].items():
        for term in terms:
            if not cyr_re.search(term):
                continue
            for tok in term.split():
                if tok.endswith("*"):
                    if len(tok[:-1]) < 4:
                        short_stems.append((field, term, tok))
            if "*" not in term and term not in _EXACT_CYRILLIC_ANCHOR_ALLOWLIST:
                unstemmed.append((field, term))
    assert short_stems == [], f"Cyrillic stems shorter than 4 chars: {short_stems}"
    assert unstemmed == [], f"Unstemmed Cyrillic anchors not in allowlist: {unstemmed}"


@pytest.mark.parametrize(
    ("calc_id", "field", "note"),
    [
        ("has_bled", "prior_bleeding", "Инсульт и кровотечения в анамнезе отрицает."),
        ("has_bled", "prior_bleeding", "Кровотеч в анамнезі не було."),
        ("cha2ds2_vasc", "chf", "Ознак серцевої недостатності немає."),
        ("cha2ds2_vasc", "diabetes", "Цукрового діабету немає."),
        ("wells_pe", "malignancy", "Онкології, раку та пухлин не виявлено."),
        ("wells_pe", "malignancy", "Онкоанамнез не обтяжений."),
        ("wells_dvt", "pitting_edema_symptomatic_leg", "Набряків немає."),
        ("wells_dvt", "pitting_edema_symptomatic_leg", "Отёков нет."),
    ],
)
def test_p1_1_inflected_cyrillic_absent_criteria_pass(calc_id: str, field: str, note: str) -> None:
    assert (
        _field_v_codes(
            calc_id,
            note,
            {field: {"status": "absent", "value": False, "raw_quote": note[:-1]}},
            field,
        )
        == []
    )


# ---------------------------------------------------------------------------
# P1-2: Superscript exponents, CIS cell units, 'k' post-numeric, space thousands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote", "val", "unit"),
    [
        ("sirs", "wbc", "WBC 14,2×10⁹/л.", "WBC 14,2×10⁹/л", 14.2, "10^9/L"),
        ("sirs", "wbc", "WBC 14,2×10⁹/л.", "WBC 14,2×10⁹/л", 14.2, "×10⁹/л"),
        ("sirs", "wbc", "Лейкоцити 14,2*10*9/л.", "Лейкоцити 14,2*10*9/л", 14.2, "10^9/L"),
        ("sirs", "wbc", "Лейкоциты — 14,8 тыс/мкл.", "Лейкоциты — 14,8 тыс/мкл", 14.8, "тыс/мкл"),
        (
            "fib_4",
            "platelets",
            "Тромбоцити 110 тис/мкл.",
            "Тромбоцити 110 тис/мкл",
            110.0,
            "тис/мкл",
        ),
        ("fib_4", "platelets", "Plt 110k.", "Plt 110k", 110.0, "10^9/L"),
        (
            "fib_4",
            "platelets",
            "Тромбоцити 180 000 /мкл.",
            "Тромбоцити 180 000 /мкл",
            180000.0,
            "/мкл",
        ),
        ("mentzer_index", "rbc", "Еритроцити 4,5×10¹²/л.", "Еритроцити 4,5×10¹²/л", 4.5, "10^12/L"),
    ],
)
def test_p1_2_cell_count_units_superscripts_and_space_thousands(
    calc_id: str, field: str, note: str, quote: str, val: float, unit: str
) -> None:
    assert (
        _field_v_codes(
            calc_id,
            note,
            {field: {"status": "present", "value": val, "unit": unit, "raw_quote": quote}},
            field,
        )
        == []
    )


def test_p1_2_anti_regression_potassium_k_and_space_thousands() -> None:
    # 'K 4.2' (potassium) must NOT match post-numeric 'k' unit for platelets
    assert "unit_not_in_quote" in _field_v_codes(
        "fib_4",
        "K 4.2, Plt 110.",
        {
            "platelets": {
                "status": "present",
                "value": 110.0,
                "unit": "k",
                "raw_quote": "K 4.2, Plt 110",
            }
        },
        "platelets",
    )
    # 'АГ 2 160/90' must NOT merge '2' and '160' into '2160'
    assert (
        _field_v_codes(
            "map",
            "АГ 2 160/90 мм рт. ст.",
            {
                "sbp": {
                    "status": "present",
                    "value": 160.0,
                    "unit": "mmHg",
                    "raw_quote": "АГ 2 160/90 мм рт. ст.",
                }
            },
            "sbp",
        )
        == []
    )


# ---------------------------------------------------------------------------
# P1-3: Post-negation RU/UK & '(-)' shorthand + anti-FP clinical terms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote"),
    [
        ("cha2ds2_vasc", "hypertension", "HTN (-).", "HTN (-)"),
        ("cha2ds2_vasc", "diabetes", "ЦД (-).", "ЦД (-)"),
        ("wells_pe", "hemoptysis", "Hemoptysis (-).", "Hemoptysis (-)"),
        ("wells_pe", "hemoptysis", "Кровохаркання (-).", "Кровохаркання (-)"),
        (
            "wells_pe",
            "hemoptysis",
            "Кровохаркання не спостерігається.",
            "Кровохаркання не спостерігається",
        ),
        ("cha2ds2_vasc", "stroke_tia_te", "ТІА/інсульт не відмічає.", "ТІА/інсульт не відмічає"),
        ("glasgow_blatchford", "melena", "Мелена не отмечалась.", "Мелена не отмечалась"),
        ("glasgow_blatchford", "syncope", "Синкопе не було.", "Синкопе не було"),
        ("wells_pe", "malignancy", "Онкоанамнез не обтяжений.", "Онкоанамнез не обтяжений"),
        ("glasgow_blatchford", "melena", "Мелена отрицательная.", "Мелена отрицательная"),
    ],
)
def test_p1_3_post_negation_and_paren_minus_both_directions(
    calc_id: str, field: str, note: str, quote: str
) -> None:
    assert (
        _field_v_codes(
            calc_id,
            note,
            {field: {"status": "absent", "value": False, "raw_quote": quote}},
            field,
        )
        == []
    )
    assert "negated_criterion_marked_true" in _field_v_codes(
        calc_id,
        note,
        {field: {"status": "present", "value": True, "raw_quote": quote}},
        field,
    )


def test_p1_3_paren_minus_does_not_bleed_into_plus_and_negative_dynamics_not_negation() -> None:
    assert (
        _field_v_codes(
            "cha2ds2_vasc",
            "CHF (-), HTN (+).",
            {"hypertension": {"status": "present", "value": True, "raw_quote": "HTN (+)"}},
            "hypertension",
        )
        == []
    )
    from paracelsus_harness.guards.negation import has_negation_without_override, has_post_negation

    for phrase in (
        "отрицательная динамика",
        "негативна динаміка",
        "отрицательный зубец T",
        "негативний зубець T",
    ):
        assert not has_negation_without_override(phrase.casefold())
        assert not has_post_negation(phrase.casefold())


# ---------------------------------------------------------------------------
# P1-4: RU/UK/EN normal antonyms + protection against negated antonyms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote"),
    [
        ("curb_65", "confusion", "Свідомість ясна, орієнтований, ШКГ 15.", "Свідомість ясна"),
        ("curb_65", "confusion", "Сознание ясное, контактен, ориентирован.", "Сознание ясное"),
        ("curb_65", "confusion", "Patient is A&Ox3, NAD.", "A&Ox3"),
        ("qsofa", "altered_mentation", "Свідомість ясна, ШКГ 15.", "ШКГ 15"),
        ("heart_score", "smoking", "Пациент некурящий.", "Пациент некурящий"),
        ("heart_score", "smoking", "Пацієнт некурячий.", "Пацієнт некурячий"),
    ],
)
def test_p1_4_normal_antonyms_accepted(calc_id: str, field: str, note: str, quote: str) -> None:
    assert (
        _field_v_codes(
            calc_id,
            note,
            {field: {"status": "absent", "value": False, "raw_quote": quote}},
            field,
        )
        == []
    )


@pytest.mark.parametrize(
    ("note", "quote"),
    [
        ("Пациент не ориентирован.", "не ориентирован"),
        ("Пацієнт не орієнтований.", "не орієнтований"),
        ("Сознание не ясное.", "Сознание не ясное"),
        ("Patient is not A&Ox3.", "not A&Ox3"),
        ("Patient is not alert and oriented.", "not alert and oriented"),
        ("Patient is A&Ox1.", "A&Ox1"),
        ("Patient is A&O x 2.", "A&O x 2"),
        ("ШКГ 15 -> 12.", "ШКГ 15 -> 12"),
    ],
)
def test_p1_4_negated_or_degraded_antonyms_rejected_for_absent(note: str, quote: str) -> None:
    assert "absent_without_negation_evidence" in _field_v_codes(
        "curb_65",
        note,
        {"confusion": {"status": "absent", "value": False, "raw_quote": quote}},
        "confusion",
    )


# ---------------------------------------------------------------------------
# P1-5, P1-6, P1-7, P1-8
# ---------------------------------------------------------------------------


def test_p1_5_uk_homographs_not_family_history_while_relatives_blocked() -> None:
    assert (
        _field_v_codes(
            "cha2ds2_vasc",
            "Пацієнт може мати ЦД 2 типу.",
            {"diabetes": {"status": "present", "value": True, "raw_quote": "ЦД 2 типу"}},
            "diabetes",
        )
        == []
    )
    assert (
        _field_v_codes(
            "has_bled",
            "Почав брати аспірин щодня.",
            {
                "medication_usage_bleeding": {
                    "status": "present",
                    "value": True,
                    "raw_quote": "аспірин",
                }
            },
            "medication_usage_bleeding",
        )
        == []
    )
    assert (
        _field_v_codes(
            "wells_pe",
            "Біопсійний матеріал підтвердив рак легень.",
            {"malignancy": {"status": "present", "value": True, "raw_quote": "рак легень"}},
            "malignancy",
        )
        == []
    )
    for rel_note, fld, q in (
        ("У матері був інсульт.", "stroke_tia_te", "інсульт"),
        ("Мати померла від ІХС.", "vascular_disease", "ІХС"),
        ("У брата інфаркт.", "vascular_disease", "інфаркт"),
    ):
        assert "family_history_disallowed" in _field_v_codes(
            "cha2ds2_vasc",
            rel_note,
            {fld: {"status": "present", "value": True, "raw_quote": q}},
            fld,
        )


def test_p1_6_childhood_history_not_pediatric() -> None:
    out = _run_engine(
        "qsofa",
        "Астма з дитинства. ЧДР 24/хв, АТ 85/50 мм рт.ст., сплутаність свідомості.",
        {
            "respiratory_rate": {
                "status": "present",
                "value": 24,
                "unit": "/хв",
                "raw_quote": "ЧДР 24/хв",
            },
            "sbp": {
                "status": "present",
                "value": 85,
                "unit": "мм рт.ст.",
                "raw_quote": "АТ 85/50 мм рт.ст.",
            },
            "altered_mentation": {
                "status": "present",
                "value": True,
                "raw_quote": "сплутаність свідомості",
            },
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == 3


def test_p1_7_contrastive_and_comma_negation_overrides() -> None:
    for note, fld, q in (
        ("ХСН нет, АГ 2 ст.", "hypertension", "АГ 2 ст."),
        ("ХСН немає, АГ 2 ст.", "hypertension", "АГ 2 ст."),
        ("Живот без особенностей, АГ 2 ст.", "hypertension", "АГ 2 ст."),
        ("Отрицает ХСН, есть СД 2 типа.", "diabetes", "СД 2 типа"),
        ("Заперечує ХСН але є ЦД 2 типу.", "diabetes", "ЦД 2 типа" if False else "ЦД 2 типу"),
    ):
        assert (
            _field_v_codes(
                "cha2ds2_vasc",
                note,
                {fld: {"status": "present", "value": True, "raw_quote": q}},
                fld,
            )
            == []
        )
    # Homogeneous negated lists still block hypertension=True
    assert "negated_criterion_marked_true" in _field_v_codes(
        "cha2ds2_vasc",
        "Отрицает ХСН, АГ и СД.",
        {"hypertension": {"status": "present", "value": True, "raw_quote": "АГ"}},
        "hypertension",
    )
    assert "negated_criterion_marked_true" in _field_v_codes(
        "cha2ds2_vasc",
        "ХСН, АГ и СД нет.",
        {"hypertension": {"status": "present", "value": True, "raw_quote": "ХСН, АГ и СД нет"}},
        "hypertension",
    )


def test_p1_8_russian_fena_urine_anchors() -> None:
    note = "Натрий крови 138 ммоль/л, натрий мочи 15 ммоль/л, креатинин мочи 8 ммоль/л."
    assert (
        _field_v_codes(
            "fena",
            note,
            {
                "urine_sodium": {
                    "status": "present",
                    "value": 15.0,
                    "unit": "ммоль/л",
                    "raw_quote": "натрий мочи 15 ммоль/л",
                }
            },
            "urine_sodium",
        )
        == []
    )
    assert (
        _field_v_codes(
            "fena",
            note,
            {
                "urine_creatinine": {
                    "status": "present",
                    "value": 8.0,
                    "unit": "ммоль/л",
                    "raw_quote": "креатинин мочи 8 ммоль/л",
                }
            },
            "urine_creatinine",
        )
        == []
    )


# ---------------------------------------------------------------------------
# P1-9: Missing unit aliases + strict anti-FP guards ('72 г.' & bare '°')
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote", "val", "unit"),
    [
        ("sirs", "heart_rate", "ЧСС — 112 уд./хв.", "ЧСС — 112 уд./хв.", 112.0, "уд./хв."),
        ("qtc_bazett", "qt_interval", "QT 0,44 сек.", "QT 0,44 сек", 0.44, "сек"),
        ("qtc_bazett", "rr_interval", "Інтервал RR 0,85 сек.", "Інтервал RR 0,85 сек", 0.85, "сек"),
        ("centor_mcisaac", "age", "Дитина 48 міс.", "Дитина 48 міс.", 48.0, "міс."),
        ("centor_mcisaac", "age", "Дитина 48 місяців.", "48 місяців", 48.0, "months"),
        ("centor_mcisaac", "age", "Ребенок 48 месяцев.", "48 месяцев", 48.0, "months"),
        ("cha2ds2_vasc", "age", "Мужчина 72 г.", "Мужчина 72 г.", 72.0, "years"),
        ("map", "sbp", "АТ 140/85 мм рт ст.", "АТ 140/85 мм рт ст", 140.0, "мм рт ст"),
        ("bmi", "weight", "Weight 185#.", "Weight 185#", 185.0, "lb"),
        ("bmi", "height", "Height 5 ft 10.", "Height 5 ft 10", None, "ft_in"),
        ("pao2_fio2", "fio2", "FiO2 40 відсотків.", "FiO2 40 відсотків", 40.0, "%"),
        ("sirs", "temperature", "Temp 38.5°.", "Temp 38.5°", 38.5, "°C"),
        ("sirs", "temperature", "t° 38,5.", "t° 38,5", 38.5, "°C"),
    ],
)
def test_p1_9_new_unit_aliases_pass(
    calc_id: str, field: str, note: str, quote: str, val: float | None, unit: str
) -> None:
    assert (
        _field_v_codes(
            calc_id,
            note,
            {field: {"status": "present", "value": val, "unit": unit, "raw_quote": quote}},
            field,
        )
        == []
    )


def test_p1_9_anti_fp_short_g_and_bare_degree_angles() -> None:
    # 'глюкоза 50 г.' and 'в 22 г.' must be rejected for age
    assert _field_v_codes(
        "cha2ds2_vasc",
        "Глюкоза 50 г.",
        {
            "age": {
                "status": "present",
                "value": 50.0,
                "unit": "years",
                "raw_quote": "Глюкоза 50 г.",
            }
        },
        "age",
    )
    assert _field_v_codes(
        "cha2ds2_vasc",
        "Операция в 22 г.",
        {"age": {"status": "present", "value": 22.0, "unit": "years", "raw_quote": "22 г."}},
        "age",
    )
    # Angles with bare '°' must NEVER pass as body temperature
    for angle_note, q, v in (
        ("Угол 35°.", "Угол 35°", 35.0),
        ("Головной конец 30°.", "Головной конец 30°", 30.0),
        ("Ось QRS 40°.", "Ось QRS 40°", 40.0),
    ):
        assert "unit_not_in_quote" in _field_v_codes(
            "sirs",
            angle_note,
            {"temperature": {"status": "present", "value": v, "unit": "°C", "raw_quote": q}},
            "temperature",
        )


# ---------------------------------------------------------------------------
# P1-10: Unitless single-unit vitals (3 strict conditions + anti-FAR)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote", "val", "unit"),
    [
        ("map", "sbp", "АТ 140/85.", "АТ 140/85", 140.0, "mmHg"),
        ("map", "dbp", "АТ 140/85.", "АТ 140/85", 85.0, "mmHg"),
        ("map", "sbp", "BP 140/85.", "BP 140/85", 140.0, "mmHg"),
        ("sirs", "heart_rate", "ЧСС 105.", "ЧСС 105", 105.0, "bpm"),
        ("sirs", "heart_rate", "HR 98.", "HR 98", 98.0, "bpm"),
        ("sirs", "respiratory_rate", "ЧДД 24.", "ЧДД 24", 24.0, "breaths/min"),
        ("sirs", "respiratory_rate", "RR 24.", "RR 24", 24.0, "breaths/min"),
    ],
)
def test_p1_10_unitless_single_unit_vitals_pass(
    calc_id: str, field: str, note: str, quote: str, val: float, unit: str
) -> None:
    assert (
        _field_v_codes(
            calc_id,
            note,
            {field: {"status": "present", "value": val, "unit": unit, "raw_quote": quote}},
            field,
        )
        == []
    )


@pytest.mark.parametrize(
    ("calc_id", "field", "note", "quote", "val", "unit"),
    [
        ("sirs", "heart_rate", "Symptom onset 72 hr ago.", "72 hr", 72.0, "bpm"),
        ("sirs", "heart_rate", "Observed over 48 hr.", "over 48 hr", 48.0, "bpm"),
        ("sirs", "respiratory_rate", "RR 800 ms.", "RR 800 ms", 800.0, "breaths/min"),
        ("sirs", "respiratory_rate", "ЧД 24 ч.", "ЧД 24 ч", 24.0, "breaths/min"),
        ("ckd_epi_2021_cr", "creatinine", "Cr 1.4.", "Cr 1.4", 1.4, "mg/dL"),
    ],
)
def test_p1_10_anti_far_postfix_hr_conflicting_units_and_multi_unit_labs_rejected(
    calc_id: str, field: str, note: str, quote: str, val: float, unit: str
) -> None:
    assert "unit_not_in_quote" in _field_v_codes(
        calc_id,
        note,
        {field: {"status": "present", "value": val, "unit": unit, "raw_quote": quote}},
        field,
    )


# ---------------------------------------------------------------------------
# P1-11, P1-12, P1-13, P1-14
# ---------------------------------------------------------------------------


def test_p1_11_em_dash_and_cyrillic_chdd_temp_anchors() -> None:
    assert (
        _field_v_codes(
            "anion_gap",
            "Креатинин 120 мкмоль/л, Na — 132 ммоль/л.",
            {
                "sodium": {
                    "status": "present",
                    "value": 132.0,
                    "unit": "ммоль/л",
                    "raw_quote": "Na — 132 ммоль/л",
                }
            },
            "sodium",
        )
        == []
    )
    assert (
        _field_v_codes(
            "qsofa",
            "ЧСС 95, ЧДД 24 в минуту.",
            {
                "respiratory_rate": {
                    "status": "present",
                    "value": 24.0,
                    "unit": "в минуту",
                    "raw_quote": "ЧДД 24 в минуту",
                }
            },
            "respiratory_rate",
        )
        == []
    )
    assert (
        _field_v_codes(
            "sirs",
            "ЧСС 95 уд/хв, t 38,5 C.",
            {
                "temperature": {
                    "status": "present",
                    "value": 38.5,
                    "unit": "C",
                    "raw_quote": "t 38,5 C",
                }
            },
            "temperature",
        )
        == []
    )


@pytest.mark.parametrize(
    ("note", "quote", "val"),
    [
        ("Схуднення на 5 кг за місяць.", "5 кг", 5.0),
        ("Похудение на 7 кг за месяц.", "7 кг", 7.0),
        ("За месяц на 7 кг похудел.", "7 кг", 7.0),
        ("Втрата 5 кг ваги за 3 місяці.", "5 кг", 5.0),
        ("Пациент сбросил 7 кг.", "7 кг", 7.0),
        ("Маса тіла при народженні 3.2 кг.", "3.2 кг", 3.2),
        ("3.2 кг (при народженні).", "3.2 кг", 3.2),
        ("Доза 5 мг на 1 кг маси тіла.", "1 кг", 1.0),
    ],
)
def test_p1_12_ru_uk_weight_traps_rejected(note: str, quote: str, val: float) -> None:
    assert "non_patient_target_value" in _field_v_codes(
        "bmi",
        note,
        {"weight": {"status": "present", "value": val, "unit": "kg", "raw_quote": quote}},
        "weight",
    )


def test_p1_12_normal_ru_uk_weight_passes() -> None:
    for note, q, v in (
        ("Вес 78 кг.", "Вес 78 кг", 78.0),
        ("Маса тіла 72 кг.", "Маса тіла 72 кг", 72.0),
    ):
        assert (
            _field_v_codes(
                "bmi",
                note,
                {"weight": {"status": "present", "value": v, "unit": "kg", "raw_quote": q}},
                "weight",
            )
            == []
        )


def test_p1_13_bundle_resume_preserves_answered_qtc_and_skips_optional_fields() -> None:
    note = "QT 440 ms, RR interval 0.8 s. Hemoptysis."
    qtc_out = _run_engine(
        "qtc_bazett",
        note,
        {
            "qt_interval": {
                "status": "present",
                "value": 440.0,
                "unit": "ms",
                "raw_quote": "QT 440 ms",
            },
            "rr_interval": {
                "status": "present",
                "value": 0.8,
                "unit": "s",
                "raw_quote": "RR interval 0.8 s",
            },
        },
    )
    assert qtc_out.outcome == "ANSWERED"

    wells_out = _run_engine(
        "wells_pe",
        note,
        {"hemoptysis": {"status": "present", "value": True, "raw_quote": "Hemoptysis"}},
    )
    assert wells_out.outcome == "ABSTAIN"

    shared, _ = build_bundle_follow_up({"qtc_bazett": qtc_out, "wells_pe": wells_out})
    hr_items = [s for s in shared if s.concept_id == "heart_rate"]
    assert len(hr_items) == 1
    assert hr_items[0].calculator_ids == ["wells_pe"]

    resumed = resume_bundle_with_operator_inputs(
        {"qtc_bazett": qtc_out, "wells_pe": wells_out},
        shared_scalar_inputs={"heart_rate": {"value": 110.0, "unit": "bpm"}},
    )
    assert resumed["qtc_bazett"].outcome == "ANSWERED"
    assert resumed["qtc_bazett"].calculated_answer == qtc_out.calculated_answer

    # Optional fields on already-ANSWERED SIRS card are not flagged as missing
    sirs_note = "T 38.6 C, HR 110 bpm, RR 24 breaths/min, WBC 14.0 10^9/L."
    sirs_out = _run_engine(
        "sirs",
        sirs_note,
        {
            "temperature": {
                "status": "present",
                "value": 38.6,
                "unit": "°C",
                "raw_quote": "T 38.6 C",
            },
            "heart_rate": {
                "status": "present",
                "value": 110.0,
                "unit": "bpm",
                "raw_quote": "HR 110 bpm",
            },
            "respiratory_rate": {
                "status": "present",
                "value": 24.0,
                "unit": "breaths/min",
                "raw_quote": "RR 24 breaths/min",
            },
            "wbc": {
                "status": "present",
                "value": 14.0,
                "unit": "10^9/L",
                "raw_quote": "WBC 14.0 10^9/L",
            },
        },
    )
    assert sirs_out.outcome == "ANSWERED"
    s_shared, s_check = build_bundle_follow_up({"sirs": sirs_out})
    assert s_shared == []
    assert s_check == []


def test_p1_14_subyear_patient_and_3dec_comma_with_anti_1000x_guard() -> None:
    from paracelsus_harness.guards.physiology import _infer_note_age_group

    assert _infer_note_age_group("Пацієнт 8 міс., ЧДР 40/хв.") == "pediatric"
    assert _infer_note_age_group("Пациент 21 год, ЧД 20/мин.") == "adult"

    for q, v in (("Cr 1,125 mg/dL", 1.125), ("Cr 0,875 mg/dL", 0.875)):
        assert (
            _field_v_codes(
                "ckd_epi_2021_cr",
                f"{q}.",
                {"creatinine": {"status": "present", "value": v, "unit": "mg/dL", "raw_quote": q}},
                "creatinine",
            )
            == []
        )

    # Anti-FAR: 3-digit leading thousands comma on /uL MUST reject hallucinated 150.0
    assert "value_not_in_quote" in _field_v_codes(
        "fib_4",
        "Platelets 150,000 /uL.",
        {
            "platelets": {
                "status": "present",
                "value": 150.0,
                "unit": "/uL",
                "raw_quote": "Platelets 150,000 /uL",
            }
        },
        "platelets",
    )


# ---------------------------------------------------------------------------
# P2-1..P2-5: Suggest, bundles contracts & mixed RU/UK age guards
# ---------------------------------------------------------------------------


def test_p2_1_and_p2_2_suggest_rejects_dates_gcs_hours_and_detects_cyrillic_shorthand() -> None:
    _, auto_date = suggest_calculators(
        "Admission date 12/04/2025. Creatinine 1.8 mg/dL, 65yo male."
    )
    assert auto_date != "map"
    _, auto_gcs = suggest_calculators("ШКГ 15/15, глюкоза 5,5 ммоль/л.")
    assert auto_gcs != "map"

    sugs_hr, _ = suggest_calculators("Спостереження 24 год. Натрій 135, хлор 100, бікарбонат 22.")
    for s in sugs_hr:
        assert "age" not in s.matched_fields

    sugs_yr, _ = suggest_calculators("У 2025 р. креатинін 1,2 мг/дл, чоловік.")
    ckd = [s for s in sugs_yr if s.calculator_id == "ckd_epi_2021_cr"]
    if ckd:
        assert "age" not in ckd[0].matched_fields

    sugs_sirs, _ = suggest_calculators("t° 38,6, ЧСС 112/хв, ЧДР 24/хв, Лейкоцити 14,5×10⁹/л.")
    sirs_hit = [s for s in sugs_sirs if s.calculator_id == "sirs"]
    assert sirs_hit and "temperature" in sirs_hit[0].matched_fields

    sugs_dic, _ = suggest_calculators(
        "Тр 45 тыс/мкл, Д-димер різко підвищений, ПЧ подовжений на 5 сек, фібриноген 0,8 г/л."
    )
    dic_hit = [s for s in sugs_dic if s.calculator_id == "isth_dic"]
    assert dic_hit
    assert "pt_prolongation" in dic_hit[0].matched_fields
    assert "platelets" in dic_hit[0].matched_fields


def test_p2_3_bundle_accepted_units_contract_and_qtc_concepts() -> None:
    assert "qt_interval" in CONCEPTS_BY_ID
    assert "rr_interval" in CONCEPTS_BY_ID
    for concept in CANONICAL_SCALAR_CONCEPTS:
        assert concept.value_type in {"float", "enum"}

    # Contract test: every accepted_unit advertised by build_bundle_follow_up MUST pass validator
    bmi_out = _run_engine("bmi", "Patient has no measurements.", {})
    shared, _ = build_bundle_follow_up({"bmi": bmi_out})
    height_item = next(s for s in shared if s.concept_id == "height")
    assert "ft_in" not in height_item.accepted_units
    for item in shared:
        concept = CONCEPTS_BY_ID[item.concept_id]
        if concept.value_type == "float":
            for unit in item.accepted_units:
                res = _validate_shared_scalar_value(concept, {"value": 100.0, "unit": unit})
                assert res["unit"] == unit


def test_p2_4_cross_card_conflict_ignores_related_fields_of_violated_card() -> None:
    map_bad = _run_engine(
        "map",
        "BP 80/90 mmHg.",
        {
            "sbp": {
                "status": "present",
                "value": 80.0,
                "unit": "mmHg",
                "raw_quote": "BP 80/90 mmHg",
            },
            "dbp": {
                "status": "present",
                "value": 90.0,
                "unit": "mmHg",
                "raw_quote": "BP 80/90 mmHg",
            },
        },
    )
    assert map_bad.outcome == "ABSTAIN"

    curb_ok = _run_engine(
        "curb_65",
        "BP 120/70 mmHg, RR 18 breaths/min, BUN 14 mg/dL, age 55 years, alert.",
        {
            "sbp": {
                "status": "present",
                "value": 120.0,
                "unit": "mmHg",
                "raw_quote": "BP 120/70 mmHg",
            },
            "dbp": {
                "status": "present",
                "value": 70.0,
                "unit": "mmHg",
                "raw_quote": "BP 120/70 mmHg",
            },
            "respiratory_rate": {
                "status": "present",
                "value": 18.0,
                "unit": "breaths/min",
                "raw_quote": "RR 18 breaths/min",
            },
            "bun": {
                "status": "present",
                "value": 14.0,
                "unit": "mg/dL",
                "raw_quote": "BUN 14 mg/dL",
            },
            "age": {
                "status": "present",
                "value": 55.0,
                "unit": "years",
                "raw_quote": "age 55 years",
            },
            "confusion": {"status": "absent", "value": False, "raw_quote": "alert"},
        },
    )
    assert curb_ok.outcome == "ANSWERED"
    conflicts = detect_cross_card_scalar_conflicts({"map": map_bad, "curb_65": curb_ok})
    assert all(c.concept_id != "dbp" for c in conflicts)


def test_p2_5_mixed_ru_uk_21_god_and_calendar_year_r_dot() -> None:
    assert (
        _field_v_codes(
            "ckd_epi_2021_cr",
            "Пациент 21 год, клініка м. Київ, креатинин 1.2 мг/дл.",
            {"age": {"status": "present", "value": 21.0, "unit": "год", "raw_quote": "21 год"}},
            "age",
        )
        == []
    )
    assert "unit_not_in_quote" in _field_v_codes(
        "ckd_epi_2021_cr",
        "Операція у 19 р., креатинін 1.2 мг/дл.",
        {"age": {"status": "present", "value": 19.0, "unit": "р.", "raw_quote": "19 р."}},
        "age",
    )
