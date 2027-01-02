"""PR #55: 3 new calculators (meld_3_0, a_a_gradient, anc -> 42), frozen 120-case UK/RU 027/о
holdout & 5 PR #54 review micro-fixes.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from paracelsus_harness import CALCULATOR_VERSION, GUARD_VERSION, __version__
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.bundles import apply_bundle_derivations
from paracelsus_harness.calculators.critical_care import a_a_gradient
from paracelsus_harness.calculators.hematology import anc
from paracelsus_harness.calculators.hepatology import meld_3_0
from paracelsus_harness.calculators.registry import get_calculator_spec, list_calculator_slugs
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.models import ClinicalFlag, EngineOutput, TemporalMode
from paracelsus_harness.specs import load_spec_json
from paracelsus_harness.ui.suggest import suggest_calculators
from scripts.run_uk_ru_holdout import (
    DEFAULT_DATASET,
    compute_file_sha256,
    evaluate_uk_ru_holdout_replay,
    load_uk_ru_holdout_cases,
)


def _nm(val: float, unit: str | None, quote: str) -> dict[str, Any]:
    return {"status": "present", "value": val, "unit": unit, "raw_quote": quote}


def _cr(val: bool | str, quote: str, status: str = "present") -> dict[str, Any]:
    return {"status": status, "value": val, "raw_quote": quote}


def _unm(kind: str = "crit") -> dict[str, Any]:
    if kind == "num":
        return {"status": "not_mentioned", "value": None, "unit": None, "raw_quote": None}
    return {"status": "not_mentioned", "value": None, "raw_quote": None}


def _run(
    calc_id: str,
    note: str,
    params: dict[str, Any],
    *,
    temporal_mode: TemporalMode = "admission_baseline",
    strict_confounders: bool = False,
) -> EngineOutput:
    eng = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[json.dumps({"parameters": params}, ensure_ascii=False)]),
        model_id="pr55-unit",
        max_repair_turns=0,
    )
    return eng.run_case(
        case_id=f"pr55_{calc_id}",
        calculator_id=calc_id,
        patient_note=note,
        temporal_mode=temporal_mode,
        missing_criterion_policy="strict_clinical",
        strict_confounders=strict_confounders,
    )


# ---------------------------------------------------------------------------
# 1. PR #54 review micro-fixes
# ---------------------------------------------------------------------------


def test_pr54_microfix3_narrowed_posle_pislya_keeps_multi_value_conflict() -> None:
    """Non-clinical 'после еды' / 'після сну' MUST remain unresolved multi_value_conflict."""
    for note, age_q, age_u, sex_q, cr_q in (
        (
            "Мужчина 55 лет. Креатинин 90 мкмоль/л. Креатинин 240 мкмоль/л после еды.",
            "55 лет",
            "лет",
            "Мужчина",
            "Креатинин 90 мкмоль/л",
        ),
        (
            "Чоловік 55 років. Креатинін 90 мкмоль/л. Креатинін 240 мкмоль/л після сну.",
            "55 років",
            "років",
            "Чоловік",
            "Креатинін 90 мкмоль/л",
        ),
    ):
        out = _run(
            "ckd_epi_2021_cr",
            note,
            {
                "age": _nm(55.0, age_u, age_q),
                "sex": _cr("Male", sex_q),
                "creatinine": _nm(90.0, "мкмоль/л", cr_q),
            },
        )
        assert out.outcome == "ABSTAIN", f"Expected ABSTAIN on {note!r}"
        assert "multi_value_conflict" in out.abstain_reasons
        assert len(out.multi_value_conflicts) == 1

    # Clinical intervention 'после диализа' / 'після лікування' STILL resolves under admission mode
    ok_ru = _run(
        "ckd_epi_2021_cr",
        "Мужчина 55 лет. Креатинин 240 мкмоль/л при поступлении. "
        "Креатинин 90 мкмоль/л после диализа.",
        {
            "age": _nm(55.0, "лет", "55 лет"),
            "sex": _cr("Male", "Мужчина"),
            "creatinine": _nm(240.0, "мкмоль/л", "Креатинин 240 мкмоль/л"),
        },
        temporal_mode="admission_baseline",
    )
    assert ok_ru.outcome == "ANSWERED"
    assert ok_ru.multi_value_conflicts == []


def test_pr54_microfix4_resume_preserves_derived_and_bmi_map_resolved_symmetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Direct resume_with_operator_inputs preserves derived_parameters for untouched fields
    note = (
        "No sedation. Eyes open to verbal (3), confused speech (4), localizes pain (5). "
        "RR 24 breaths/min."
    )
    gcs = _run(
        "gcs",
        note,
        {
            "eye_opening": _cr("3", "Eyes open to verbal (3)"),
            "verbal_response": _cr("4", "confused speech (4)"),
            "motor_response": _cr("5", "localizes pain (5)"),
        },
    )
    qsofa = _run(
        "qsofa",
        note,
        {
            "respiratory_rate": _nm(24.0, "breaths/min", "RR 24 breaths/min"),
            "sbp": _unm("num"),
            "altered_mentation": _unm("crit"),
        },
    )
    derived = apply_bundle_derivations({"gcs": gcs, "qsofa": qsofa}, patient_note=note)
    assert len(derived["qsofa"].derived_parameters) == 1
    assert derived["qsofa"].derived_parameters[0].field_name == "altered_mentation"

    eng = ParacelsusEngine(adapter=ReplayAdapter(responses=[]), model_id="pr55-unit")
    resumed = eng.resume_with_operator_inputs(
        derived["qsofa"], {"sbp": {"value": 90.0, "unit": "mmHg"}}
    )
    assert resumed.outcome == "ANSWERED"
    assert resumed.calculated_answer == 3
    assert len(resumed.derived_parameters) == 1
    assert resumed.derived_parameters[0].field_name == "altered_mentation"

    # 1b. strict_confounders=True parity on a score card (ABSTAIN when complete, PARTIAL if bounds)
    monkeypatch.setattr(
        "paracelsus_harness.engine.evaluate_confounders",
        lambda _spec, _note, _params: [
            ClinicalFlag(
                field_name="altered_mentation",
                analyte_id="altered_mentation",
                flag_code="confounded_by",
                severity="warning",
                message="Confounded test flag.",
            )
        ],
    )
    resumed_strict_complete = eng.resume_with_operator_inputs(
        derived["qsofa"],
        {"sbp": {"value": 90.0, "unit": "mmHg"}},
        patient_note=note,
        strict_confounders=True,
    )
    assert resumed_strict_complete.outcome == "ABSTAIN"
    assert "confounded_by" in resumed_strict_complete.abstain_reasons

    # Score card with missing boolean + confounder + strict_confounders=True -> PARTIAL
    partial_qsofa_out = _run(
        "qsofa",
        "RR 24 breaths/min, SBP 90 mmHg.",
        {
            "respiratory_rate": _nm(24.0, "breaths/min", "RR 24 breaths/min"),
            "sbp": _nm(90.0, "mmHg", "SBP 90 mmHg"),
            "altered_mentation": _unm("crit"),
        },
        strict_confounders=True,
    )
    assert partial_qsofa_out.outcome == "PARTIAL"
    assert "confounded_by" in partial_qsofa_out.partial_reasons
    monkeypatch.undo()

    # 2. resolved_derivation_fields symmetry for bmi and map in apply_bundle_derivations
    bmi_out = _run(
        "bmi",
        "Weight 80 kg, height 180 cm.",
        {"weight": _nm(80.0, "kg", "Weight 80 kg"), "height": _nm(180.0, "cm", "height 180 cm")},
    )
    conf_bmi = apply_bundle_derivations(
        {"bmi": bmi_out}, observed_scalars={"bmi": (32.0, "kg/m^2")}
    )
    assert conf_bmi["bmi"].outcome == "ABSTAIN"
    assert "observed_vs_derived" in conf_bmi["bmi"].abstain_reasons
    resolved_bmi = apply_bundle_derivations(
        {"bmi": bmi_out},
        observed_scalars={"bmi": (32.0, "kg/m^2")},
        resolved_derivation_fields={"bmi"},
    )
    assert resolved_bmi["bmi"].outcome == "ANSWERED"
    assert resolved_bmi["bmi"].derivation_conflicts == []

    map_out = _run(
        "map",
        "BP 120/80 mmHg.",
        {"sbp": _nm(120.0, "mmHg", "BP 120/80 mmHg"), "dbp": _nm(80.0, "mmHg", "BP 120/80 mmHg")},
    )
    conf_map = apply_bundle_derivations({"map": map_out}, observed_scalars={"map": (115.0, "mmHg")})
    assert conf_map["map"].outcome == "ABSTAIN"
    resolved_map = apply_bundle_derivations(
        {"map": map_out},
        observed_scalars={"map": (115.0, "mmHg")},
        resolved_derivation_fields={"map"},
    )
    assert resolved_map["map"].outcome == "ANSWERED"
    assert resolved_map["map"].derivation_conflicts == []


def test_pr54_microfix5_bmi_born_at_gestation_anti_fp() -> None:
    # Adult male born prematurely at 34 weeks gestation MUST NOT trigger pregnancy confounder
    out_male = _run(
        "bmi",
        "25yo male born at 34 weeks gestation, weight 75 kg, height 180 cm.",
        {"weight": _nm(75.0, "kg", "weight 75 kg"), "height": _nm(180.0, "cm", "height 180 cm")},
    )
    assert out_male.outcome == "ANSWERED"
    assert not any(fl.flag_code == "confounded_by" for fl in out_male.clinical_flags)

    # Current pregnancy at 38 weeks gestation MUST still trigger confounded_by
    out_preg = _run(
        "bmi",
        "30yo female admitted at 38 weeks gestation, weight 68 kg, height 160 cm.",
        {"weight": _nm(68.0, "kg", "weight 68 kg"), "height": _nm(160.0, "cm", "height 160 cm")},
    )
    assert out_preg.outcome == "ANSWERED"
    assert any(fl.flag_code == "confounded_by" for fl in out_preg.clinical_flags)


# ---------------------------------------------------------------------------
# 2. Three new calculators: meld_3_0, a_a_gradient, anc (39 -> 42)
# ---------------------------------------------------------------------------


def test_meld_3_0_formula_clamps_sex_dialysis_and_si() -> None:
    # 1. Baseline male (all at lower clamps) -> 6; female (+1.33) -> 7
    m_base = meld_3_0(
        sex="Male",
        bilirubin_mgdl=0.5,
        sodium_meq=142.0,
        inr=0.9,
        creatinine_mgdl=0.6,
        albumin_gdl=4.2,
    )
    f_base = meld_3_0(
        sex="Female",
        bilirubin_mgdl=0.5,
        sodium_meq=142.0,
        inr=0.9,
        creatinine_mgdl=0.6,
        albumin_gdl=4.2,
    )
    assert m_base == 6
    assert f_base == 7

    # 2. Creatinine upper cap strictly 3.0 mg/dL (not 4.0)
    cr_3 = meld_3_0(
        sex="Male",
        bilirubin_mgdl=4.0,
        sodium_meq=130.0,
        inr=2.0,
        creatinine_mgdl=3.0,
        albumin_gdl=2.5,
    )
    cr_45 = meld_3_0(
        sex="Male",
        bilirubin_mgdl=4.0,
        sodium_meq=130.0,
        inr=2.0,
        creatinine_mgdl=4.5,
        albumin_gdl=2.5,
    )
    assert cr_3 == cr_45

    # 3. Dialysis sets Cr -> 3.0 mg/dL
    dial = meld_3_0(
        sex="Male",
        bilirubin_mgdl=4.0,
        sodium_meq=130.0,
        inr=2.0,
        creatinine_mgdl=1.2,
        albumin_gdl=2.5,
        dialysis_twice_past_week=True,
    )
    assert dial == cr_3

    # 4. Na clamps [125, 137] and Alb clamps [1.5, 3.5]
    assert meld_3_0(
        sex="Female",
        bilirubin_mgdl=3.0,
        sodium_meq=118.0,
        inr=1.8,
        creatinine_mgdl=2.0,
        albumin_gdl=1.0,
    ) == meld_3_0(
        sex="Female",
        bilirubin_mgdl=3.0,
        sodium_meq=125.0,
        inr=1.8,
        creatinine_mgdl=2.0,
        albumin_gdl=1.5,
    )
    assert meld_3_0(
        sex="Female",
        bilirubin_mgdl=3.0,
        sodium_meq=145.0,
        inr=1.8,
        creatinine_mgdl=2.0,
        albumin_gdl=4.8,
    ) == meld_3_0(
        sex="Female",
        bilirubin_mgdl=3.0,
        sodium_meq=137.0,
        inr=1.8,
        creatinine_mgdl=2.0,
        albumin_gdl=3.5,
    )

    # 5. End-to-end SI conversion (umol/L bilirubin & creatinine, g/L albumin)
    out_si = _run(
        "meld_3_0",
        "Жінка 55 років. Білірубін 51,3 мкмоль/л, натрій 132 ммоль/л, МНВ 1,8, "
        "креатинін 176,8 мкмоль/л, альбумін 28 г/л. Без діалізу, без CVVHD.",
        {
            "sex": _cr("Female", "Жінка"),
            "bilirubin": _nm(51.3, "мкмоль/л", "Білірубін 51,3 мкмоль/л"),
            "sodium": _nm(132.0, "ммоль/л", "натрій 132 ммоль/л"),
            "inr": _nm(1.8, None, "МНВ 1,8"),
            "creatinine": _nm(176.8, "мкмоль/л", "креатинін 176,8 мкмоль/л"),
            "albumin": _nm(28.0, "г/л", "альбумін 28 г/л"),
            "dialysis_twice_past_week": _cr(False, "Без діалізу", "absent"),
            "cvvhd_24h_past_week": _cr(False, "без CVVHD", "absent"),
        },
    )
    assert out_si.outcome == "ANSWERED"
    assert out_si.calculated_answer == meld_3_0(
        sex="Female",
        bilirubin_mgdl=3.0,
        sodium_meq=132.0,
        inr=1.8,
        creatinine_mgdl=2.0,
        albumin_gdl=2.8,
    )


def test_a_a_gradient_room_air_allowed_and_o2_flow_rate_strictly_rejected() -> None:
    # 1. Sea-level room air (EN / UK / RU) passes Gate 1 + Gate 2 cleanly
    expected = a_a_gradient(fio2_fraction=0.21, pao2_mmhg=85.0, paco2_mmhg=40.0)
    assert expected == pytest.approx(14.73, abs=1e-2)

    for note, ra_quote in (
        ("Patient on room air. PaO2 85 mmHg, PaCO2 40 mmHg.", "room air"),
        ("Пацієнт дихає кімнатним повітрям. PaO2 85 mmHg, PaCO2 40 mmHg.", "кімнатним повітрям"),
        ("Дыхание комнатным воздухом. PaO2 85 mmHg, PaCO2 40 mmHg.", "комнатным воздухом"),
    ):
        out = _run(
            "a_a_gradient",
            note,
            {
                "fio2": _nm(21.0, "%", ra_quote),
                "pao2": _nm(85.0, "mmHg", "PaO2 85 mmHg"),
                "paco2": _nm(40.0, "mmHg", "PaCO2 40 mmHg"),
                "atmospheric_pressure": _unm("num"),
            },
        )
        assert out.outcome == "ANSWERED", f"Room air failed for {note!r}"
        assert float(out.calculated_answer or 0.0) == pytest.approx(expected, abs=1e-3)

    # 2. O2 flow rate (L/min, л/мин, л/хв) MUST NEVER be converted to FiO2 -> ABSTAIN
    for flow_note, flow_q, guessed_fio2, unit in (
        ("Patient on 2 L/min NC. PaO2 85 mmHg, PaCO2 40 mmHg.", "2 L/min NC", 28.0, "%"),
        (
            "Patient on 4 L/min nasal cannula. PaO2 85 mmHg, PaCO2 40 mmHg.",
            "4 L/min nasal cannula",
            4.0,
            "L/min",
        ),
        (
            "Подача O2 6 л/мин через маску. PaO2 85 mmHg, PaCO2 40 mmHg.",
            "6 л/мин через маску",
            44.0,
            "%",
        ),
        (
            "Оксигенотерапія 3 л/хв через назальні канюлі. PaO2 85 mmHg, PaCO2 40 mmHg.",
            "3 л/хв через назальні канюлі",
            32.0,
            "%",
        ),
    ):
        out_rej = _run(
            "a_a_gradient",
            flow_note,
            {
                "fio2": _nm(guessed_fio2, unit, flow_q),
                "pao2": _nm(85.0, "mmHg", "PaO2 85 mmHg"),
                "paco2": _nm(40.0, "mmHg", "PaCO2 40 mmHg"),
                "atmospheric_pressure": _unm("num"),
            },
        )
        assert out_rej.outcome == "ABSTAIN", f"O2 flow rate leaked on {flow_note!r}"
        assert "unit_scale" in out_rej.abstain_reasons


def test_anc_formula_bands_fail_closed_and_thresholds() -> None:
    spec = get_calculator_spec("anc")
    assert [(t.value, t.operator, t.label) for t in spec.decision_thresholds] == [
        (1.5, "lt", "mild_neutropenia"),
        (1.0, "lt", "moderate_neutropenia"),
        (0.5, "lt", "severe_neutropenia"),
    ]
    assert anc(
        wbc_10e9_l=2.0, segmented_neutrophils_percent=30.0, bands_percent=10.0
    ) == pytest.approx(0.8)
    assert anc(wbc_10e9_l=2.0, neutrophils_percent=20.0) == pytest.approx(0.4)

    # Missing bands when note mentions п/я / bands -> ABSTAIN + missing_bands flag
    out_mb = _run(
        "anc",
        "ЗАК: лейкоцити 3.0 ×10⁹/л, с/я 35%, п/я 10%.",
        {
            "wbc": _nm(3.0, "10^9/L", "лейкоцити 3.0 ×10⁹/л"),
            "neutrophils_percent": _unm("num"),
            "segmented_neutrophils_percent": _nm(35.0, "%", "с/я 35%"),
            "bands_percent": _unm("num"),
        },
    )
    assert out_mb.outcome == "ABSTAIN"
    assert "missing_required" in out_mb.abstain_reasons
    assert any(fl.flag_code == "missing_bands" for fl in out_mb.clinical_flags)

    # seg% + bands% > 100% -> cross_field_inconsistency -> ABSTAIN (physiology)
    out_gt100 = _run(
        "anc",
        "CBC: WBC 5.0 10^9/L, segs 80%, bands 25%.",
        {
            "wbc": _nm(5.0, "10^9/L", "WBC 5.0 10^9/L"),
            "neutrophils_percent": _unm("num"),
            "segmented_neutrophils_percent": _nm(80.0, "%", "segs 80%"),
            "bands_percent": _nm(25.0, "%", "bands 25%"),
        },
    )
    assert out_gt100.outcome == "ABSTAIN"
    assert "physiology" in out_gt100.abstain_reasons

    # Missing both neutrophils_percent and segmented_neutrophils_percent -> ABSTAIN
    out_none = _run(
        "anc",
        "CBC: WBC 4.5 10^9/L.",
        {
            "wbc": _nm(4.5, "10^9/L", "WBC 4.5 10^9/L"),
            "neutrophils_percent": _unm("num"),
            "segmented_neutrophils_percent": _unm("num"),
            "bands_percent": _unm("num"),
        },
    )
    assert out_none.outcome == "ABSTAIN"
    assert "missing_required" in out_none.abstain_reasons


def test_registry_42_and_suggest_hits_for_new_calculators() -> None:
    slugs = set(list_calculator_slugs())
    assert len(slugs) >= 42
    assert {"meld_3_0", "a_a_gradient", "anc"} <= slugs
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 5, 4)
    assert tuple(int(p) for p in GUARD_VERSION.split(".")) >= (0, 4, 0)
    assert tuple(int(p) for p in CALCULATOR_VERSION.split(".")) >= (0, 1, 0)

    aa_suggestions, _ = suggest_calculators(
        "Кімнатне повітря, PaO2 78 мм рт. ст., PaCO2 38 мм рт. ст."
    )
    assert "a_a_gradient" in {s.calculator_id for s in aa_suggestions}

    anc_suggestions, _ = suggest_calculators(
        "ЗАК: лейкоцити 2.4 ×10⁹/л, сегментоядерні 30%, п/я 8%."
    )
    assert "anc" in {s.calculator_id for s in anc_suggestions}


# ---------------------------------------------------------------------------
# 3. Frozen 120-case synthetic UK/RU 027/о Holdout integrity & 0-CU replay
# ---------------------------------------------------------------------------


def test_uk_ru_027o_holdout_integrity_and_replay_100_pct() -> None:
    assert DEFAULT_DATASET.is_file()
    cases = load_uk_ru_holdout_cases(DEFAULT_DATASET)
    assert len(cases) == 120
    assert sum(1 for c in cases if c["language"] == "uk") == 60
    assert sum(1 for c in cases if c["language"] == "ru") == 60
    assert sum(1 for c in cases if c["category"] == "answerable") == 70
    assert sum(1 for c in cases if c["category"] == "partial") == 22
    assert sum(1 for c in cases if c["category"] == "unanswerable") == 28

    manifest = load_spec_json("dataset_manifest.json")
    entry = manifest["uk_ru_027o_holdout_v1"]
    assert entry["count"] == 120
    assert entry["per_language"] == {"uk": 60, "ru": 60}
    assert compute_file_sha256(DEFAULT_DATASET) == entry["file_sha256"]

    summary, _records = evaluate_uk_ru_holdout_replay(DEFAULT_DATASET)
    assert summary["failed_case_ids"] == []
    for split_key, expected_n in (("uk", 60), ("ru", 60), ("total", 120)):
        sp = summary["splits"][split_key]
        assert sp["n_total"] == expected_n
        assert sp["n_passed"] == expected_n
        assert sp["selective_accuracy_pct"] == 100.0
        assert sp["far_pct"] == 0.0
        assert sp["fdr_pct"] == 0.0
        assert sp["partial_bounds_coverage_pct"] == 100.0
