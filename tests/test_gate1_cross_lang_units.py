"""Gate 1 cross-language same-bucket unit matching & fail-closed matrix (GUARD_VERSION 0.3.4)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.guards.grounding import (
    _check_numeric_unit_in_quote,
    normalize_with_mapping,
)


@pytest.mark.parametrize(
    ("analyte_id", "raw_unit", "raw_quote"),
    [
        ("age", "years", "45 років"),
        ("age", "years", "62 лет"),
        ("age", "years", "64 р."),
        ("weight", "kg", "70,5 кг"),
        ("height", "cm", "176 см"),
        ("creatinine", "umol/L", "140 мкмоль/л"),
        ("sodium", "mmol/L", "152 ммоль/л"),
        ("sbp", "mmHg", "85 мм рт. ст."),
        ("pao2", "mmHg", "85 мм рт. ст."),
        ("temperature", "degC", "38,5 °С"),
        ("heart_rate", "bpm", "88 уд/хв"),
        ("ast", "U/L", "64 Од/л"),
        ("alt", "U/L", "64 Од/л"),
    ],
)
def test_gate1_cross_language_same_bucket_positive(
    analyte_id: str, raw_unit: str, raw_quote: str
) -> None:
    norm_quote, _ = normalize_with_mapping(raw_quote)
    policy = SimpleNamespace(name=analyte_id, analyte_id=analyte_id)
    assert _check_numeric_unit_in_quote(policy, norm_quote, raw_unit) is True  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("analyte_id", "raw_unit", "raw_quote"),
    [
        ("weight", "lb", "70 кг"),
        ("creatinine", "mg/dL", "140 мкмоль/л"),
        ("age", "months", "45 років"),
        ("temperature", "degF", "38,5 °С"),
        ("albumin", "g/dL", "40 г/л"),
        ("pao2", "kPa", "85 мм рт. ст."),
        # Strict single-bucket audit purity: mEq/L and mmol/L remain distinct buckets
        ("sodium", "mEq/L", "152 ммоль/л"),
    ],
)
def test_gate1_cross_language_mismatch_fail_closed(
    analyte_id: str, raw_unit: str, raw_quote: str
) -> None:
    norm_quote, _ = normalize_with_mapping(raw_quote)
    policy = SimpleNamespace(name=analyte_id, analyte_id=analyte_id)
    assert _check_numeric_unit_in_quote(policy, norm_quote, raw_unit) is False  # type: ignore[arg-type]


def test_gate1_bare_age_quote_adjacent_cyrillic_unit_positive_and_fail_closed() -> None:
    note = "Пацієнт 45 років, натрій 152 ммоль/л, вага 70,5 кг, чоловік."
    norm_note, _ = normalize_with_mapping(note)
    norm_quote, _ = normalize_with_mapping("45")
    start = norm_note.index("45")
    end = start + len(norm_quote)
    policy = SimpleNamespace(name="age", analyte_id="age")

    assert (
        _check_numeric_unit_in_quote(
            policy, norm_quote, "years", norm_note=norm_note, norm_end=end  # type: ignore[arg-type]
        )
        is True
    )
    assert (
        _check_numeric_unit_in_quote(
            policy, norm_quote, "months", norm_note=norm_note, norm_end=end  # type: ignore[arg-type]
        )
        is False
    )


def test_free_water_deficit_uk_repro_en_units_with_uk_quotes_answered() -> None:
    note = "Пацієнт 45 років, натрій 152 ммоль/л, вага 70,5 кг, чоловік."
    payload = {
        "extraction_notes": "UK note with canonical EN units",
        "parameters": {
            "sex": {"status": "present", "raw_quote": "чоловік", "value": "Male"},
            "age": {"status": "present", "raw_quote": "45 років", "value": 45.0, "unit": "years"},
            "weight": {"status": "present", "raw_quote": "70,5 кг", "value": 70.5, "unit": "kg"},
            "sodium": {
                "status": "present",
                "raw_quote": "152 ммоль/л",
                "value": 152.0,
                "unit": "mmol/L",
            },
        },
    }
    adapter = ReplayAdapter(responses=[json.dumps(payload, ensure_ascii=False)])
    engine = ParacelsusEngine(adapter=adapter, model_id="replay", max_repair_turns=0)
    out = engine.run_case(
        case_id="uk_fwd_cross_lang",
        calculator_id="free_water_deficit",
        patient_note=note,
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer is not None
    assert pytest.approx(out.calculated_answer, rel=1e-2) == 3.63


def test_free_water_deficit_uk_bare_age_45_answered_but_months_abstains() -> None:
    note = "Пацієнт 45 років, натрій 152 ммоль/л, вага 70,5 кг, чоловік."
    payload_ok = {
        "extraction_notes": "Bare age quote 45 immediately followed by років",
        "parameters": {
            "sex": {"status": "present", "raw_quote": "чоловік", "value": "Male"},
            "age": {"status": "present", "raw_quote": "45", "value": 45.0, "unit": "years"},
            "weight": {"status": "present", "raw_quote": "70,5 кг", "value": 70.5, "unit": "kg"},
            "sodium": {
                "status": "present",
                "raw_quote": "152 ммоль/л",
                "value": 152.0,
                "unit": "mmol/L",
            },
        },
    }
    engine_ok = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[json.dumps(payload_ok, ensure_ascii=False)]),
        model_id="replay",
        max_repair_turns=0,
    )
    out_ok = engine_ok.run_case(
        case_id="uk_fwd_bare_age_ok",
        calculator_id="free_water_deficit",
        patient_note=note,
    )
    assert out_ok.outcome == "ANSWERED"
    assert out_ok.calculated_answer is not None

    payload_bad = json.loads(json.dumps(payload_ok))
    payload_bad["parameters"]["age"]["unit"] = "months"
    engine_bad = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[json.dumps(payload_bad, ensure_ascii=False)]),
        model_id="replay",
        max_repair_turns=0,
    )
    out_bad = engine_bad.run_case(
        case_id="uk_fwd_bare_age_months_fail",
        calculator_id="free_water_deficit",
        patient_note=note,
    )
    assert out_bad.outcome == "ABSTAIN"
    assert out_bad.turns[0].guard_result is not None
    assert any(
        v.field_name == "age" and v.code == "unit_not_in_quote"
        for v in out_bad.turns[0].guard_result.violations
    )


def test_gate1_age_trailing_lookahead_blocks_non_bare_quote_and_newline() -> None:
    policy = SimpleNamespace(name="age", analyte_id="age")

    # 1. Non-bare quote ("45 months.") followed by "Years later..." must fail-closed
    note1 = "Patient 45 months. Years later she presented with fever."
    norm_note1, _ = normalize_with_mapping(note1)
    norm_quote1, _ = normalize_with_mapping("45 months.")
    end1 = norm_note1.index(norm_quote1) + len(norm_quote1)
    assert (
        _check_numeric_unit_in_quote(
            policy, norm_quote1, "years", norm_note=norm_note1, norm_end=end1  # type: ignore[arg-type]
        )
        is False
    )

    # 2. Bare quote "45" separated by newline from "Years later..." must fail-closed
    raw_note2 = "Patient 45\nYears later she presented."
    norm_note2, _ = normalize_with_mapping(raw_note2)
    norm_quote2 = "45"
    end2 = norm_note2.index(norm_quote2) + len(norm_quote2)
    orig_end2 = raw_note2.index("45") + len("45")
    assert (
        _check_numeric_unit_in_quote(
            policy,
            norm_quote2,
            "years",
            norm_note=norm_note2,
            norm_end=end2,
            orig_trailing=raw_note2[orig_end2 : orig_end2 + 16],  # type: ignore[arg-type]
        )
        is False
    )
    # Direct unit check with uncollapsed newline in norm_note also fails via [ \t]*
    assert (
        _check_numeric_unit_in_quote(
            policy,
            "45",
            "years",
            norm_note="patient 45\nyears later",
            norm_end=10,  # type: ignore[arg-type]
        )
        is False
    )


def test_gate1_aged_construct_blocks_pediatric_non_year_units() -> None:
    policy = SimpleNamespace(name="age", analyte_id="age")

    # 3. Full quote "aged 6 months": years -> False, months -> True
    norm_q_full, _ = normalize_with_mapping("aged 6 months")
    assert _check_numeric_unit_in_quote(policy, norm_q_full, "years") is False  # type: ignore[arg-type]
    assert _check_numeric_unit_in_quote(policy, norm_q_full, "months") is True  # type: ignore[arg-type]

    # 4. Truncated quote "aged 6" inside "Infant aged 6 months": years -> False
    note_ped = "Infant aged 6 months with bronchiolitis."
    norm_note_ped, _ = normalize_with_mapping(note_ped)
    norm_q_trunc, _ = normalize_with_mapping("aged 6")
    end_trunc = norm_note_ped.index(norm_q_trunc) + len(norm_q_trunc)
    assert (
        _check_numeric_unit_in_quote(
            policy,
            norm_q_trunc,
            "years",
            norm_note=norm_note_ped,
            norm_end=end_trunc,  # type: ignore[arg-type]
        )
        is False
    )

    # 5. Positive control: "aged 65" in "Patient aged 65 with HTN." -> True
    note_adult = "Patient aged 65 with HTN."
    norm_note_adult, _ = normalize_with_mapping(note_adult)
    norm_q_adult, _ = normalize_with_mapping("aged 65")
    end_adult = norm_note_adult.index(norm_q_adult) + len(norm_q_adult)
    assert (
        _check_numeric_unit_in_quote(
            policy,
            norm_q_adult,
            "years",
            norm_note=norm_note_adult,
            norm_end=end_adult,  # type: ignore[arg-type]
        )
        is True
    )


@pytest.mark.parametrize(
    ("note", "age_quote"),
    [
        (
            "Patient 45 months. Years later she presented, male, weight 70 kg, Na 150 mmol/L.",
            "45 months.",
        ),
        ("Patient 45\nYears later she presented, male, weight 70 kg, Na 150 mmol/L.", "45"),
        ("Infant aged 6 months, male, weight 70 kg, Na 150 mmol/L.", "aged 6"),
        ("Infant aged 6 months, male, weight 70 kg, Na 150 mmol/L.", "aged 6 months"),
    ],
)
def test_gate1_age_p2_hardening_e2e_fail_closed(note: str, age_quote: str) -> None:
    payload = {
        "extraction_notes": "Adversarial age unit test",
        "parameters": {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {
                "status": "present",
                "raw_quote": age_quote,
                "value": 6.0 if "6" in age_quote else 45.0,
                "unit": "years",
            },
            "weight": {
                "status": "present",
                "raw_quote": "weight 70 kg",
                "value": 70.0,
                "unit": "kg",
            },
            "sodium": {
                "status": "present",
                "raw_quote": "Na 150 mmol/L",
                "value": 150.0,
                "unit": "mmol/L",
            },
        },
    }
    engine = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[json.dumps(payload)]),
        model_id="replay",
        max_repair_turns=0,
    )
    out = engine.run_case(
        case_id="p2_age_fail_closed",
        calculator_id="free_water_deficit",
        patient_note=note,
    )
    assert out.outcome == "ABSTAIN"
    assert out.turns[0].guard_result is not None
    assert any(
        v.field_name == "age" and v.code == "unit_not_in_quote"
        for v in out.turns[0].guard_result.violations
    )
