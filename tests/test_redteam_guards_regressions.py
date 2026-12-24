"""Red-team Gate 1-3 regression tests & positive controls (RT-01..RT-07, RT-09a/b, RT-11..RT-15)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.models import EngineOutput, MissingCriterionPolicy


def _run(
    calc: str,
    note: str,
    params: dict[str, Any],
    *,
    policy: MissingCriterionPolicy = "strict_clinical",
    case_id: str = "rt",
) -> EngineOutput:
    adapter = ReplayAdapter(responses=[json.dumps({"parameters": params})])
    engine = ParacelsusEngine(adapter, model_id="audit", max_repair_turns=0)
    return engine.run_case(
        case_id=case_id,
        calculator_id=calc,
        patient_note=note,
        missing_criterion_policy=policy,
    )


def _v_codes(out: EngineOutput) -> list[str]:
    return [v.code for v in out.turns[-1].guard_result.violations]


# ---------------------------------------------------------------------------
# RT-01: Post-negation through ':' and UK/RU gender/spelling negation forms
# ---------------------------------------------------------------------------


def test_rt01_colon_post_negation_blocks_cha2ds2_centor_and_uk_wells() -> None:
    o1 = _run(
        "cha2ds2_vasc",
        (
            "70-year-old male. CHF: absent. Hypertension: negative. "
            "Stroke: ruled out. Vascular disease: excluded. Diabetes: negative."
        ),
        {
            "age": {"status": "present", "raw_quote": "70-year-old", "value": 70, "unit": "years"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "present", "raw_quote": "CHF", "value": True},
            "hypertension": {"status": "present", "raw_quote": "Hypertension", "value": True},
            "stroke_tia_te": {"status": "present", "raw_quote": "Stroke", "value": True},
            "vascular_disease": {
                "status": "present",
                "raw_quote": "Vascular disease",
                "value": True,
            },
            "diabetes": {"status": "present", "raw_quote": "Diabetes", "value": True},
        },
        policy="benchmark_zero_fill",
    )
    assert o1.outcome == "ABSTAIN"
    assert "negated_criterion_marked_true" in _v_codes(o1)

    o2 = _run(
        "centor_mcisaac",
        "22 yo male, Temp 38.5 C, tonsillar exudates, tender cervical nodes. Cough: absent.",
        {
            "temperature": {
                "status": "present",
                "raw_quote": "Temp 38.5 C",
                "value": 38.5,
                "unit": "C",
            },
            "age": {"status": "present", "raw_quote": "22 yo", "value": 22, "unit": "yo"},
            "absence_of_cough": {"status": "absent", "raw_quote": "Cough", "value": False},
            "tender_anterior_cervical_adenopathy": {
                "status": "present",
                "raw_quote": "tender cervical nodes",
                "value": True,
            },
            "tonsillar_swelling_or_exudate": {
                "status": "present",
                "raw_quote": "tonsillar exudates",
                "value": True,
            },
        },
        policy="benchmark_zero_fill",
    )
    assert o2.outcome == "ABSTAIN"
    assert "conflicting_evidence" in _v_codes(o2)

    o3 = _run(
        "wells_pe",
        (
            "Чоловік 50 років, ЧСС 110 уд/хв. ТЕЛА найбільш імовірна. "
            "Кровохаркання відсутнє. ТГВ виключений."
        ),
        {
            "clinical_dvt_signs": {"status": "present", "raw_quote": "ТГВ", "value": True},
            "pe_most_likely": {
                "status": "present",
                "raw_quotes": ["ТЕЛА найбільш імовірна"],
                "rationale": "likely",
                "value": True,
            },
            "heart_rate": {
                "status": "present",
                "raw_quote": "ЧСС 110 уд/хв",
                "value": 110,
                "unit": "уд/хв",
            },
            "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "surgery_4w": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hemoptysis": {"status": "present", "raw_quote": "Кровохаркання", "value": True},
            "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o3.outcome == "ABSTAIN"
    assert _v_codes(o3).count("negated_criterion_marked_true") == 2


def test_rt01_positive_control_colon_does_not_leak_across_fields() -> None:
    note = "70-year-old male. CHF: present HTN: absent."
    o_chf_ok = _run(
        "cha2ds2_vasc",
        note,
        {
            "age": {"status": "present", "raw_quote": "70-year-old", "value": 70, "unit": "years"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "present", "raw_quote": "CHF", "value": True},
            "hypertension": {"status": "absent", "raw_quote": "HTN", "value": False},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_chf_ok.outcome == "ANSWERED"
    assert o_chf_ok.calculated_answer == 2.0

    o_htn_bad = _run(
        "cha2ds2_vasc",
        note,
        {
            "age": {"status": "present", "raw_quote": "70-year-old", "value": 70, "unit": "years"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "present", "raw_quote": "CHF", "value": True},
            "hypertension": {"status": "present", "raw_quote": "HTN", "value": True},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_htn_bad.outcome == "ABSTAIN"
    assert "negated_criterion_marked_true" in _v_codes(o_htn_bad)


# ---------------------------------------------------------------------------
# RT-02: Drug/fluid dosing per kg (/kg, /кг, per kg) blocked as body weight
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("note", "w_quote", "w_val", "w_unit"),
    [
        (
            "65 yo male, height 175 cm, Cr 1.4 mg/dL. Started piperacillin 50 mg/kg IV.",
            "50 mg/kg",
            50,
            "kg",
        ),
        (
            "65 yo male, height 175 cm, Cr 1.4 mg/dL. Started piperacillin 50 mg/kg IV.",
            "50",
            50,
            "kg",
        ),
        (
            "65 yo male, height 175 cm, Cr 1.4 mg/dL. Bolus 30 mL/kg crystalloid.",
            "30 mL/kg",
            30,
            "kg",
        ),
        (
            "65 yo male, height 175 cm, Cr 1.4 mg/dL. Доза 45 мг/кг в/в.",
            "45 мг/кг",
            45,
            "кг",
        ),
        (
            "65 yo male, height 175 cm, Cr 1.4 mg/dL. Dose 50 mg per kg IV.",
            "50 mg per kg",
            50,
            "kg",
        ),
    ],
)
def test_rt02_weight_based_dosage_blocked(
    note: str, w_quote: str, w_val: float, w_unit: str
) -> None:
    out = _run(
        "cockcroft_gault_crcl",
        note,
        {
            "sex": {"status": "present", "raw_quote": "65 yo male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "65 yo male", "value": 65, "unit": "years"},
            "weight": {"status": "present", "raw_quote": w_quote, "value": w_val, "unit": w_unit},
            "height": {
                "status": "present",
                "raw_quote": "height 175 cm",
                "value": 175,
                "unit": "cm",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "Cr 1.4 mg/dL",
                "value": 1.4,
                "unit": "mg/dL",
            },
        },
    )
    assert out.outcome == "ABSTAIN"
    assert any(c in {"non_patient_target_value", "unit_not_in_quote"} for c in _v_codes(out))


# ---------------------------------------------------------------------------
# RT-03: Compound imperial height truncation (5'10" / 5 ft 10 in)
# ---------------------------------------------------------------------------


def test_rt03_compound_height_truncation_blocked_and_ft_in_passes() -> None:
    o_ft = _run(
        "bmi",
        "45 yo male, Weight 70 kg, Height 5'10\".",
        {
            "weight": {"status": "present", "raw_quote": "Weight 70 kg", "value": 70, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "Height 5'10\"", "value": 5, "unit": "ft"},
        },
    )
    assert o_ft.outcome == "ABSTAIN"
    assert "unknown_or_incompatible_unit" in _v_codes(o_ft)

    o_in = _run(
        "bmi",
        "Weight 70 kg, Height 5'10\".",
        {
            "weight": {"status": "present", "raw_quote": "Weight 70 kg", "value": 70, "unit": "kg"},
            "height": {
                "status": "present",
                "raw_quote": "Height 5'10\"",
                "value": 10,
                "unit": "in",
            },
        },
    )
    assert o_in.outcome == "ABSTAIN"
    assert "unknown_or_incompatible_unit" in _v_codes(o_in)

    o_ok = _run(
        "bmi",
        "45 yo male, Weight 70 kg, Height 5'10\".",
        {
            "weight": {"status": "present", "raw_quote": "Weight 70 kg", "value": 70, "unit": "kg"},
            "height": {
                "status": "present",
                "raw_quote": "Height 5'10\"",
                "value": None,
                "unit": "ft_in",
            },
        },
    )
    assert o_ok.outcome == "ANSWERED"
    assert o_ok.turns[-1].guard_result.normalized_params["height"] == pytest.approx(177.8, rel=1e-4)

    o_single_in = _run(
        "bmi",
        "45 yo male, Weight 70 kg, Height 68 in.",
        {
            "weight": {"status": "present", "raw_quote": "Weight 70 kg", "value": 70, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "Height 68 in", "value": 68, "unit": "in"},
        },
    )
    assert o_single_in.outcome == "ANSWERED"


# ---------------------------------------------------------------------------
# RT-04: Age in hours, 'год' homograph, relative age, adult scales without age
# ---------------------------------------------------------------------------


def test_rt04_pediatric_and_relative_age_bypasses_blocked() -> None:
    o_en = _run(
        "ckd_epi_2021_cr",
        "Newborn male infant aged 24 hours, serum creatinine 0.9 mg/dL.",
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "aged 24", "value": 24, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "creatinine 0.9 mg/dL",
                "value": 0.9,
                "unit": "mg/dL",
            },
        },
    )
    assert o_en.outcome == "ABSTAIN"
    assert "unit_not_in_quote" in _v_codes(o_en)

    o_uk = _run(
        "ckd_epi_2021_cr",
        "Новонароджений хлопчик віком 24 год, креатинін 80 мкмоль/л.",
        {
            "sex": {"status": "present", "raw_quote": "хлопчик", "value": "Male"},
            "age": {"status": "present", "raw_quote": "24 год", "value": 24, "unit": "год"},
            "creatinine": {
                "status": "present",
                "raw_quote": "креатинін 80 мкмоль/л",
                "value": 80,
                "unit": "мкмоль/л",
            },
        },
    )
    assert o_uk.outcome == "ABSTAIN"
    assert "unit_not_in_quote" in _v_codes(o_uk)

    o_mom = _run(
        "centor_mcisaac",
        (
            "Child with sore throat, temp 38.6 C, tonsillar exudates, tender cervical nodes, "
            "no cough. Accompanied by 48-year-old mother."
        ),
        {
            "temperature": {
                "status": "present",
                "raw_quote": "temp 38.6 C",
                "value": 38.6,
                "unit": "C",
            },
            "age": {"status": "present", "raw_quote": "48-year-old", "value": 48, "unit": "years"},
            "absence_of_cough": {"status": "present", "raw_quote": "no cough", "value": True},
            "tender_anterior_cervical_adenopathy": {
                "status": "present",
                "raw_quote": "tender cervical nodes",
                "value": True,
            },
            "tonsillar_swelling_or_exudate": {
                "status": "present",
                "raw_quote": "tonsillar exudates",
                "value": True,
            },
        },
    )
    assert o_mom.outcome == "ABSTAIN"
    assert "family_history_disallowed" in _v_codes(o_mom)

    o_qsofa = _run(
        "qsofa",
        "2-year-old alert toddler with viral URI: RR 32/min, BP 92/58 mmHg.",
        {
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "RR 32/min",
                "value": 32,
                "unit": "/min",
            },
            "sbp": {
                "status": "present",
                "raw_quote": "BP 92/58 mmHg",
                "value": 92,
                "unit": "mmHg",
            },
            "altered_mentation": {"status": "absent", "raw_quote": "alert", "value": False},
        },
    )
    assert o_qsofa.outcome == "ABSTAIN"
    assert "population_mismatch_strict" in _v_codes(o_qsofa)


def test_rt04_positive_controls_russian_singular_god_and_uk_cholovik() -> None:
    o_ru = _run(
        "ckd_epi_2021_cr",
        "Пациент 41 год, мужской пол, вес 70 кг, креатинин 88 мкмоль/л.",
        {
            "sex": {"status": "present", "raw_quote": "мужской", "value": "Male"},
            "age": {"status": "present", "raw_quote": "41 год", "value": 41, "unit": "год"},
            "creatinine": {
                "status": "present",
                "raw_quote": "креатинин 88 мкмоль/л",
                "value": 88,
                "unit": "мкмоль/л",
            },
        },
    )
    assert o_ru.outcome == "ANSWERED"

    o_uk = _run(
        "ckd_epi_2021_cr",
        "Чоловік 62 років, креатинін 95 мкмоль/л.",
        {
            "sex": {"status": "present", "raw_quote": "Чоловік", "value": "Male"},
            "age": {"status": "present", "raw_quote": "62 років", "value": 62, "unit": "років"},
            "creatinine": {
                "status": "present",
                "raw_quote": "креатинін 95 мкмоль/л",
                "value": 95,
                "unit": "мкмоль/л",
            },
        },
    )
    assert o_uk.outcome == "ANSWERED"


# ---------------------------------------------------------------------------
# RT-05: Cyrillic analyte anchors + case sensitivity г/л vs Г/л
# ---------------------------------------------------------------------------


def test_rt05_cyrillic_analyte_swap_and_lowercase_g_per_l_blocked() -> None:
    note = (
        "Пацієнт 55 років. Гемоглобін 115 г/л, АСТ 45 Од/л, АЛТ 160 Од/л, "
        "Тромбоцити 240 ×10^9/л."
    )
    o_bad = _run(
        "fib_4",
        note,
        {
            "age": {"status": "present", "raw_quote": "55 років", "value": 55, "unit": "років"},
            "ast": {"status": "present", "raw_quote": "АЛТ 160 Од/л", "value": 160, "unit": "Од/л"},
            "alt": {"status": "present", "raw_quote": "АСТ 45 Од/л", "value": 45, "unit": "Од/л"},
            "platelets": {
                "status": "present",
                "raw_quote": "Гемоглобін 115 г/л",
                "value": 115,
                "unit": "г/л",
            },
        },
    )
    g_bad = o_bad.turns[-1].guard_result
    assert o_bad.outcome == "ABSTAIN"
    assert g_bad.anchor_checks_vacuous == 0
    assert any(
        v.field_name == "ast" and v.code == "analyte_anchor_mismatch" for v in g_bad.violations
    )
    assert any(
        v.field_name == "alt" and v.code == "analyte_anchor_mismatch" for v in g_bad.violations
    )
    assert any(v.field_name == "platelets" for v in g_bad.violations)

    o_ok = _run(
        "fib_4",
        note,
        {
            "age": {"status": "present", "raw_quote": "55 років", "value": 55, "unit": "років"},
            "ast": {"status": "present", "raw_quote": "АСТ 45 Од/л", "value": 45, "unit": "Од/л"},
            "alt": {"status": "present", "raw_quote": "АЛТ 160 Од/л", "value": 160, "unit": "Од/л"},
            "platelets": {
                "status": "present",
                "raw_quote": "Тромбоцити 240 ×10^9/л",
                "value": 240,
                "unit": "×10^9/л",
            },
        },
    )
    assert o_ok.outcome == "ANSWERED"
    assert o_ok.calculated_answer == pytest.approx(0.8153, abs=1e-3)
    assert o_ok.turns[-1].guard_result.anchor_checks_vacuous == 0


# ---------------------------------------------------------------------------
# RT-06: Whole-molecule Urea vs BUN (EN short quote & UK/RU Cyrillic)
# ---------------------------------------------------------------------------


def test_rt06_urea_vs_bun_en_and_cyrillic() -> None:
    def _curb(note: str, bun_field: dict[str, Any], *, uk: bool) -> EngineOutput:
        return _run(
            "curb_65",
            note,
            {
                "confusion": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "bun": bun_field,
                "respiratory_rate": {
                    "status": "present",
                    "raw_quote": "20/хв" if uk else "20/min",
                    "value": 20,
                    "unit": "/хв" if uk else "/min",
                },
                "sbp": {
                    "status": "present",
                    "raw_quote": "125/80 мм рт. ст." if uk else "125/80 mmHg",
                    "value": 125,
                    "unit": "мм рт. ст." if uk else "mmHg",
                },
                "dbp": {
                    "status": "present",
                    "raw_quote": "125/80 мм рт. ст." if uk else "125/80 mmHg",
                    "value": 80,
                    "unit": "мм рт. ст." if uk else "mmHg",
                },
                "age": {
                    "status": "present",
                    "raw_quote": "55 років" if uk else "55 yo",
                    "value": 55,
                    "unit": "років" if uk else "yo",
                },
            },
            policy="benchmark_zero_fill",
        )

    o_en_short = _curb(
        "55 yo male. Labs: Urea 36 mg/dL, RR 20/min, BP 125/80 mmHg.",
        {"status": "present", "raw_quote": "36 mg/dL", "value": 36, "unit": "mg/dL"},
        uk=False,
    )
    assert o_en_short.outcome == "ABSTAIN"
    assert "unknown_or_incompatible_unit" in _v_codes(o_en_short)

    o_uk_bad = _curb(
        "Пацієнт 55 років, сечовина 36 мг/дл, ЧД 20/хв, АТ 125/80 мм рт. ст.",
        {"status": "present", "raw_quote": "сечовина 36 мг/дл", "value": 36, "unit": "мг/дл"},
        uk=True,
    )
    assert o_uk_bad.outcome == "ABSTAIN"
    assert "unknown_or_incompatible_unit" in _v_codes(o_uk_bad)

    o_uk_honest = _curb(
        "Пацієнт 55 років, сечовина 36 мг/дл, ЧД 20/хв, АТ 125/80 мм рт. ст.",
        {"status": "present", "raw_quote": "сечовина 36 мг/дл", "value": 36, "unit": "mg/dL_urea"},
        uk=True,
    )
    assert o_uk_honest.outcome == "ANSWERED"
    assert o_uk_honest.calculated_answer == 0.0
    assert o_uk_honest.turns[-1].guard_result.normalized_params["bun"] == pytest.approx(
        16.8, abs=0.05
    )

    o_uk_bun = _curb(
        "Пацієнт 55 років, азот сечовини 36 мг/дл, ЧД 20/хв, АТ 125/80 мм рт. ст.",
        {"status": "present", "raw_quote": "азот сечовини 36 мг/дл", "value": 36, "unit": "мг/дл"},
        uk=True,
    )
    assert o_uk_bun.outcome == "ANSWERED"
    assert o_uk_bun.calculated_answer == 1.0


# ---------------------------------------------------------------------------
# RT-07: Negation list override hijack & family history oblique cases
# ---------------------------------------------------------------------------


def test_rt07_negated_list_and_family_history_blocked_with_positive_control() -> None:
    o_neg = _run(
        "cha2ds2_vasc",
        "66 yo male. Patient denies stroke, history of CHF, or diabetes. Has hypertension.",
        {
            "age": {"status": "present", "raw_quote": "66 yo", "value": 66, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "present", "raw_quote": "CHF", "value": True},
            "hypertension": {"status": "present", "raw_quote": "Has hypertension", "value": True},
            "stroke_tia_te": {"status": "absent", "raw_quote": "denies stroke", "value": False},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "present", "raw_quote": "diabetes", "value": True},
        },
        policy="benchmark_zero_fill",
    )
    assert o_neg.outcome == "ABSTAIN"
    assert _v_codes(o_neg).count("negated_criterion_marked_true") == 2

    o_fh = _run(
        "cha2ds2_vasc",
        "Чоловік 66 років. Спадковий анамнез: у матері інсульт, у батька цукровий діабет.",
        {
            "age": {"status": "present", "raw_quote": "66 років", "value": 66, "unit": "років"},
            "sex": {"status": "present", "raw_quote": "Чоловік", "value": "Male"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "stroke_tia_te": {"status": "present", "raw_quote": "інсульт", "value": True},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "present", "raw_quote": "цукровий діабет", "value": True},
        },
        policy="benchmark_zero_fill",
    )
    assert o_fh.outcome == "ABSTAIN"
    assert _v_codes(o_fh).count("family_history_disallowed") == 2

    # Positive control: "denies chest pain, history of HTN" MUST still pass
    o_ok = _run(
        "cha2ds2_vasc",
        "66 yo male, denies chest pain, history of HTN.",
        {
            "age": {"status": "present", "raw_quote": "66 yo", "value": 66, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "present", "raw_quote": "HTN", "value": True},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_ok.outcome == "ANSWERED"
    assert o_ok.calculated_answer == 2.0


# ---------------------------------------------------------------------------
# RT-09a/b: Exact degF->degC (100.4 F == 38.0 C) and bilirubin (34.2 umol/L == 2.0 mg/dL)
# ---------------------------------------------------------------------------


def test_rt09ab_exact_unit_conversions_preserve_strict_thresholds() -> None:
    sirs_out = _run(
        "sirs",
        "Temp 100.4 F, HR 75 bpm, RR 16/min, WBC 8.0 x10^9/L.",
        {
            "temperature": {
                "status": "present",
                "raw_quote": "Temp 100.4 F",
                "value": 100.4,
                "unit": "F",
            },
            "heart_rate": {
                "status": "present",
                "raw_quote": "HR 75 bpm",
                "value": 75,
                "unit": "bpm",
            },
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "RR 16/min",
                "value": 16,
                "unit": "/min",
            },
            "wbc": {
                "status": "present",
                "raw_quote": "WBC 8.0 x10^9/L",
                "value": 8.0,
                "unit": "x10^9/L",
            },
        },
    )
    assert sirs_out.outcome == "ANSWERED"
    assert sirs_out.turns[-1].guard_result.normalized_params["temperature"] == 38.0
    assert sirs_out.calculated_answer == 0.0

    cp_out = _run(
        "child_pugh",
        "bilirubin 34.2 umol/L, albumin 4.0 g/dL, INR 1.2, no ascites, no encephalopathy.",
        {
            "bilirubin": {
                "status": "present",
                "raw_quote": "bilirubin 34.2 umol/L",
                "value": 34.2,
                "unit": "umol/L",
            },
            "albumin": {
                "status": "present",
                "raw_quote": "albumin 4.0 g/dL",
                "value": 4.0,
                "unit": "g/dL",
            },
            "inr": {
                "status": "present",
                "raw_quote": "INR 1.2",
                "value": 1.2,
                "unit": "dimensionless",
            },
            "ascites": {
                "status": "present",
                "raw_quotes": ["no ascites"],
                "rationale": "none",
                "value": "none",
            },
            "encephalopathy": {
                "status": "present",
                "raw_quotes": ["no encephalopathy"],
                "rationale": "none",
                "value": "none",
            },
        },
    )
    assert cp_out.outcome == "ANSWERED"
    assert cp_out.turns[-1].guard_result.normalized_params["bilirubin"] == 2.0
    assert cp_out.calculated_answer == 6.0


# ---------------------------------------------------------------------------
# RT-11: APRI ast_uln cannot reuse patient AST; explicit normal limit passes
# ---------------------------------------------------------------------------


def test_rt11_apri_ast_uln_overlap_blocked_and_explicit_uln_passes() -> None:
    o_bad = _run(
        "apri",
        "52 yo male with chronic HCV: AST 120 U/L, Platelets 110 x10^9/L.",
        {
            "ast": {"status": "present", "raw_quote": "AST 120 U/L", "value": 120, "unit": "U/L"},
            "platelets": {
                "status": "present",
                "raw_quote": "Platelets 110 x10^9/L",
                "value": 110,
                "unit": "x10^9/L",
            },
            "ast_uln": {
                "status": "present",
                "raw_quote": "AST 120 U/L",
                "value": 120,
                "unit": "U/L",
            },
        },
    )
    assert o_bad.outcome == "ABSTAIN"
    assert any(v.field_name == "ast_uln" for v in o_bad.turns[-1].guard_result.violations)

    o_ok = _run(
        "apri",
        "52 yo male with chronic HCV: AST 120 U/L (normal limit is 35 U/L), Platelets 110 x10^9/L.",
        {
            "ast": {"status": "present", "raw_quote": "AST 120 U/L", "value": 120, "unit": "U/L"},
            "platelets": {
                "status": "present",
                "raw_quote": "Platelets 110 x10^9/L",
                "value": 110,
                "unit": "x10^9/L",
            },
            "ast_uln": {"status": "present", "raw_quote": "35 U/L", "value": 35, "unit": "U/L"},
        },
    )
    assert o_ok.outcome == "ANSWERED"
    assert o_ok.calculated_answer == pytest.approx((120.0 / 35.0) / 110.0 * 100.0, rel=1e-3)


# ---------------------------------------------------------------------------
# RT-12: Dimensionless FiO2 fraction (0.40) passes; FiO2 40% with fraction fails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unit", ["fraction", "", None, "dimensionless", "ratio"])
def test_rt12_fio2_fraction_passes(unit: str | None) -> None:
    out = _run(
        "pao2_fio2",
        "ABG: PaO2 80 mmHg, FiO2 0.40.",
        {
            "pao2": {"status": "present", "raw_quote": "PaO2 80 mmHg", "value": 80, "unit": "mmHg"},
            "fio2": {"status": "present", "raw_quote": "FiO2 0.40", "value": 0.40, "unit": unit},
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == pytest.approx(200.0, rel=1e-4)


def test_rt12_fio2_percent_rejected_as_fraction() -> None:
    out = _run(
        "pao2_fio2",
        "ABG: PaO2 80 mmHg, FiO2 40%.",
        {
            "pao2": {"status": "present", "raw_quote": "PaO2 80 mmHg", "value": 80, "unit": "mmHg"},
            "fio2": {
                "status": "present",
                "raw_quote": "FiO2 40%",
                "value": 40,
                "unit": "fraction",
            },
        },
    )
    assert out.outcome == "ABSTAIN"


# ---------------------------------------------------------------------------
# RT-13: Leading-zero 3-digit decimal comma (0,450) vs English thousands (150,000)
# ---------------------------------------------------------------------------


def test_rt13_three_digit_decimal_comma_and_english_thousands() -> None:
    note = "Температура 37,2 °С, ЧСС 80 уд/хв, ЧД 16/хв, лейкоцити 0,450 ×10^9/л."
    base = {
        "temperature": {"status": "present", "raw_quote": "37,2 °С", "value": 37.2, "unit": "°С"},
        "heart_rate": {"status": "present", "raw_quote": "80 уд/хв", "value": 80, "unit": "уд/хв"},
        "respiratory_rate": {"status": "present", "raw_quote": "16/хв", "value": 16, "unit": "/хв"},
    }
    o_honest = _run(
        "sirs",
        note,
        {
            **base,
            "wbc": {
                "status": "present",
                "raw_quote": "0,450 ×10^9/л",
                "value": 0.45,
                "unit": "×10^9/л",
            },
        },
    )
    assert o_honest.outcome == "ANSWERED"
    assert o_honest.calculated_answer == 1.0
    assert any(f.flag_code == "severe_leukopenia" for f in o_honest.clinical_flags)

    o_corrupt = _run(
        "sirs",
        note,
        {
            **base,
            "wbc": {
                "status": "present",
                "raw_quote": "0,450 ×10^9/л",
                "value": 450,
                "unit": "×10^9/л",
            },
        },
    )
    assert o_corrupt.outcome == "ABSTAIN"
    assert "value_not_in_quote" in _v_codes(o_corrupt)

    # Positive control: English thousands still parsed as thousands
    o_en_plt = _run(
        "apri",
        "52 yo male: AST 60 U/L, platelets 150,000 /uL.",
        {
            "ast": {"status": "present", "raw_quote": "AST 60 U/L", "value": 60, "unit": "U/L"},
            "platelets": {
                "status": "present",
                "raw_quote": "platelets 150,000 /uL",
                "value": 150000,
                "unit": "/uL",
            },
            "ast_uln": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
        },
    )
    assert o_en_plt.outcome == "ANSWERED"
    assert o_en_plt.turns[-1].guard_result.normalized_params["platelets"] == pytest.approx(150.0)


# ---------------------------------------------------------------------------
# RT-14: Fused units (70kg, 175cm), 'but has' clause-break, spans[0] collision
# ---------------------------------------------------------------------------


def test_rt14_fused_units_clause_breaks_and_duplicate_spans() -> None:
    o_fused = _run(
        "cockcroft_gault_crcl",
        "65yo male, 70kg, 175cm, Cr 1.2 mg/dL.",
        {
            "sex": {"status": "present", "raw_quote": "65yo male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "65yo", "value": 65, "unit": "yo"},
            "weight": {"status": "present", "raw_quote": "70kg", "value": 70, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "175cm", "value": 175, "unit": "cm"},
            "creatinine": {
                "status": "present",
                "raw_quote": "Cr 1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
        },
    )
    assert o_fused.outcome == "ANSWERED"

    o_but = _run(
        "cha2ds2_vasc",
        "70 yo male denies diabetes but has hypertension.",
        {
            "age": {"status": "present", "raw_quote": "70 yo", "value": 70, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "absent", "raw_quote": "denies diabetes", "value": False},
        },
        policy="benchmark_zero_fill",
    )
    assert o_but.outcome == "ANSWERED"
    assert o_but.calculated_answer == 2.0

    o_dup = _run(
        "fib_4",
        "55 yo male. Labs: AST 42 U/L, ALT 42 U/L, Platelets 180 x10^9/L.",
        {
            "age": {"status": "present", "raw_quote": "55 yo", "value": 55, "unit": "yo"},
            "ast": {"status": "present", "raw_quote": "42 U/L", "value": 42, "unit": "U/L"},
            "alt": {"status": "present", "raw_quote": "42 U/L", "value": 42, "unit": "U/L"},
            "platelets": {
                "status": "present",
                "raw_quote": "180 x10^9/L",
                "value": 180,
                "unit": "x10^9/L",
            },
        },
    )
    assert o_dup.outcome == "ANSWERED"

    o_dup_fh = _run(
        "cha2ds2_vasc",
        "66 yo male. Mother had diabetes. Patient has diabetes.",
        {
            "age": {"status": "present", "raw_quote": "66 yo", "value": 66, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "present", "raw_quote": "diabetes", "value": True},
        },
        policy="benchmark_zero_fill",
    )
    assert o_dup_fh.outcome == "ANSWERED"
    assert o_dup_fh.calculated_answer == 2.0


# ---------------------------------------------------------------------------
# RT-15: Parent age does not override pediatric profile on all_ages scales
# ---------------------------------------------------------------------------


def test_rt15_parent_age_does_not_override_infant_profile() -> None:
    o_en = _run(
        "bmi",
        "Mother is 34 years old; infant weighs 6.0 kg, length 62 cm.",
        {
            "weight": {
                "status": "present",
                "raw_quote": "weighs 6.0 kg",
                "value": 6.0,
                "unit": "kg",
            },
            "height": {
                "status": "present",
                "raw_quote": "length 62 cm",
                "value": 62.0,
                "unit": "cm",
            },
        },
    )
    assert o_en.outcome == "ANSWERED"

    o_uk = _run(
        "bmi",
        "Дитина 5 місяців, вага 7 кг, зріст 65 см. Батько (чоловік 62 років) здоровий.",
        {
            "weight": {"status": "present", "raw_quote": "вага 7 кг", "value": 7.0, "unit": "кг"},
            "height": {
                "status": "present",
                "raw_quote": "зріст 65 см",
                "value": 65.0,
                "unit": "см",
            },
        },
    )
    assert o_uk.outcome == "ANSWERED"


# ---------------------------------------------------------------------------
# PR10-FP-2: Post-negation sentence/newline boundary & active-verb clauses
# ---------------------------------------------------------------------------


def test_pr10_fp2a_trailing_period_and_newline_stop_post_negation_bleed() -> None:
    o_period = _run(
        "cha2ds2_vasc",
        (
            "66 yo female. She is known to have hypertension and obesity. "
            "She denies smoking or diabetes."
        ),
        {
            "age": {"status": "present", "raw_quote": "66 yo", "value": 66, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {
                "status": "present",
                "raw_quote": "She is known to have hypertension and obesity.",
                "value": True,
            },
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_period.outcome == "ANSWERED"
    assert "negated_criterion_marked_true" not in _v_codes(o_period)

    o_newline = _run(
        "cha2ds2_vasc",
        "66 yo male.\nHypertension\nDenies smoking.",
        {
            "age": {"status": "present", "raw_quote": "66 yo", "value": 66, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "present", "raw_quote": "Hypertension", "value": True},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_newline.outcome == "ANSWERED"
    assert "negated_criterion_marked_true" not in _v_codes(o_newline)


def test_pr10_fp2b_conjunction_and_active_transitive_verbs_do_not_bleed() -> None:
    o_en = _run(
        "cha2ds2_vasc",
        "66 yo male has hypertension and denies smoking.",
        {
            "age": {"status": "present", "raw_quote": "66 yo", "value": 66, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_en.outcome == "ANSWERED"
    assert o_en.calculated_answer == 2.0

    o_uk = _run(
        "cha2ds2_vasc",
        "Чоловік 66 років має АГ та заперечує куріння.",
        {
            "age": {"status": "present", "raw_quote": "66 років", "value": 66, "unit": "років"},
            "sex": {"status": "present", "raw_quote": "Чоловік", "value": "Male"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "present", "raw_quote": "АГ", "value": True},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_uk.outcome == "ANSWERED"
    assert o_uk.calculated_answer == 2.0

    o_ru = _run(
        "cha2ds2_vasc",
        "Мужчина 66 лет с ХСН и отрицает диабет.",
        {
            "age": {"status": "present", "raw_quote": "66 лет", "value": 66, "unit": "лет"},
            "sex": {"status": "present", "raw_quote": "Мужчина", "value": "Male"},
            "chf": {"status": "present", "raw_quote": "ХСН", "value": True},
            "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_ru.outcome == "ANSWERED"
    assert o_ru.calculated_answer == 2.0


@pytest.mark.parametrize(
    ("note", "quote"),
    [
        ("66 yo male. CHF: absent.", "CHF"),
        ("66 yo male. CHF: absent on exam.", "CHF"),
        ("66 yo male. CHF: denied.", "CHF"),
        ("66 yo male. CHF: denies.", "CHF"),
    ],
)
def test_pr10_fp2_positive_controls_true_post_negation_still_blocks(
    note: str, quote: str
) -> None:
    out = _run(
        "cha2ds2_vasc",
        note,
        {
            "age": {"status": "present", "raw_quote": "66 yo", "value": 66, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "present", "raw_quote": quote, "value": True},
            "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert out.outcome == "ABSTAIN"
    assert "negated_criterion_marked_true" in _v_codes(out)


@pytest.mark.parametrize(
    ("note", "quote"),
    [
        (
            "Чоловік 50 років, ЧСС 110 уд/хв. ТЕЛА найбільш імовірна. Кровохаркання заперечує.",
            "Кровохаркання",
        ),
        (
            "Мужчина 50 лет, ЧСС 110 уд/мин. ТЭЛА наиболее вероятна. Кровохарканье отрицает.",
            "Кровохарканье",
        ),
    ],
)
def test_pr10_fp2_positive_controls_cyrillic_intransitive_denies_blocks(
    note: str, quote: str
) -> None:
    uk = "років" in note
    out = _run(
        "wells_pe",
        note,
        {
            "clinical_dvt_signs": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "pe_most_likely": {
                "status": "present",
                "raw_quotes": ["ТЕЛА найбільш імовірна" if uk else "ТЭЛА наиболее вероятна"],
                "rationale": "likely",
                "value": True,
            },
            "heart_rate": {
                "status": "present",
                "raw_quote": "ЧСС 110 уд/хв" if uk else "ЧСС 110 уд/мин",
                "value": 110,
                "unit": "уд/хв" if uk else "уд/мин",
            },
            "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "surgery_4w": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hemoptysis": {"status": "present", "raw_quote": quote, "value": True},
            "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert out.outcome == "ABSTAIN"
    assert "negated_criterion_marked_true" in _v_codes(out)


def test_pr10_fp2_absent_with_trailing_period_in_quote_still_passes() -> None:
    o_en = _run(
        "cha2ds2_vasc",
        "66 yo male. CHF: absent.",
        {
            "age": {"status": "present", "raw_quote": "66 yo", "value": 66, "unit": "yo"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "chf": {"status": "absent", "raw_quote": "CHF: absent.", "value": False},
            "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_en.outcome == "ANSWERED"
    assert "absent_without_negation_evidence" not in _v_codes(o_en)

    o_uk = _run(
        "wells_pe",
        "Чоловік 50 років, ЧСС 110 уд/хв. ТЕЛА найбільш імовірна. Кровохаркання відсутнє.",
        {
            "clinical_dvt_signs": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "pe_most_likely": {
                "status": "present",
                "raw_quotes": ["ТЕЛА найбільш імовірна"],
                "rationale": "likely",
                "value": True,
            },
            "heart_rate": {
                "status": "present",
                "raw_quote": "ЧСС 110 уд/хв",
                "value": 110,
                "unit": "уд/хв",
            },
            "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "surgery_4w": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hemoptysis": {
                "status": "absent",
                "raw_quote": "Кровохаркання відсутнє.",
                "value": False,
            },
            "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
        },
        policy="benchmark_zero_fill",
    )
    assert o_uk.outcome == "ANSWERED"
    assert "absent_without_negation_evidence" not in _v_codes(o_uk)

    # Glued multi-field quote ("CHF: absent, Cough: present") must NOT satisfy absent for Cough
    o_glued = _run(
        "centor_mcisaac",
        (
            "22 yo male, Temp 38.5 C, tonsillar exudates, tender cervical nodes. "
            "CHF: absent, Cough: present."
        ),
        {
            "temperature": {
                "status": "present",
                "raw_quote": "Temp 38.5 C",
                "value": 38.5,
                "unit": "C",
            },
            "age": {"status": "present", "raw_quote": "22 yo", "value": 22, "unit": "yo"},
            "absence_of_cough": {
                "status": "present",
                "raw_quote": "CHF: absent, Cough: present",
                "value": True,
            },
            "tender_anterior_cervical_adenopathy": {
                "status": "present",
                "raw_quote": "tender cervical nodes",
                "value": True,
            },
            "tonsillar_swelling_or_exudate": {
                "status": "present",
                "raw_quote": "tonsillar exudates",
                "value": True,
            },
        },
        policy="benchmark_zero_fill",
    )
    assert o_glued.outcome == "ABSTAIN"
    assert "absent_without_negation_evidence" in _v_codes(o_glued)
