"""Offline tests for v0.4.6 (GUARD_VERSION 0.3.6): GCS intubation guard & default_value audit."""

from __future__ import annotations

import json
from typing import Any

import pytest

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.registry import CALCULATOR_SPECS
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.models import EngineOutput, MissingCriterionPolicy
from scripts.run_post033_smoke import evaluate_post033_case, load_post033_smoke_cases


def _run_gcs(
    note: str,
    params: dict[str, Any],
    *,
    policy: MissingCriterionPolicy = "strict_clinical",
) -> EngineOutput:
    payload = json.dumps({"extraction_notes": "test", "parameters": params})
    engine = ParacelsusEngine(
        ReplayAdapter(responses=[payload]),
        model_id="replay-test",
        max_repair_turns=0,
    )
    return engine.run_case(
        case_id="gcs-test",
        calculator_id="gcs",
        patient_note=note,
        missing_criterion_policy=policy,
    )


def test_gcs_branch1_absent_returns_partial_without_silent_default() -> None:
    note = (
        "Neuro exam: eye opening 4 (spontaneous), motor response 6 (obeys commands). "
        "Patient is intubated so verbal response is not assessed."
    )
    out = _run_gcs(
        note,
        {
            "eye_opening": {
                "status": "present",
                "raw_quote": "eye opening 4 (spontaneous)",
                "value": "4",
            },
            "verbal_response": {
                "status": "absent",
                "raw_quote": "verbal response is not assessed",
                "value": None,
            },
            "motor_response": {
                "status": "present",
                "raw_quote": "motor response 6 (obeys commands)",
                "value": "6",
            },
        },
    )
    assert out.outcome == "PARTIAL"
    assert out.calculated_answer is None
    assert out.provisional_answer is None
    assert out.answer_bounds is not None
    assert (out.answer_bounds.min, out.answer_bounds.max) == (11.0, 15.0)
    assert "verbal_response" in out.unmentioned_fields
    assert any(
        f.field_name == "verbal_response" and f.flag_code == "unassessable_airway_or_not_assessed"
        for f in out.clinical_flags
    )

    # Also verify non-verbal GCS components with status="absent", value=None degrade to PARTIAL.
    out_eye = _run_gcs(
        "Eyes swollen shut; oriented verbal response (5), obeys commands (6).",
        {
            "eye_opening": {"status": "absent", "raw_quote": "Eyes swollen shut", "value": None},
            "verbal_response": {
                "status": "present",
                "raw_quote": "oriented verbal response (5)",
                "value": "5",
            },
            "motor_response": {
                "status": "present",
                "raw_quote": "obeys commands (6)",
                "value": "6",
            },
        },
    )
    assert out_eye.outcome == "PARTIAL"
    assert out_eye.answer_bounds is not None
    assert (out_eye.answer_bounds.min, out_eye.answer_bounds.max) == (12.0, 15.0)

    # Under benchmark_zero_fill, missing GCS component still degrades cleanly to PARTIAL (no crash).
    out_bzf = _run_gcs(
        note,
        {
            "eye_opening": {
                "status": "present",
                "raw_quote": "eye opening 4 (spontaneous)",
                "value": "4",
            },
            "verbal_response": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "motor_response": {
                "status": "present",
                "raw_quote": "motor response 6 (obeys commands)",
                "value": "6",
            },
        },
        policy="benchmark_zero_fill",
    )
    assert out_bzf.outcome == "PARTIAL"
    assert out_bzf.answer_bounds is not None
    assert (out_bzf.answer_bounds.min, out_bzf.answer_bounds.max) == (11.0, 15.0)


@pytest.mark.parametrize(
    ("note", "verbal_quote"),
    [
        (
            "Eye opening 4 (spontaneous), motor 6 (obeys commands). Patient is intubated.",
            "Patient is intubated",
        ),
        (
            "Eye opening 4, motor 6; endotracheal tube in place.",
            "endotracheal tube in place",
        ),
        (
            "Eye opening 4, motor 6; ETT in place on mechanical ventilation.",
            "ETT in place",
        ),
        (
            "Eye opening 4, motor 6; patient has tracheostomy.",
            "tracheostomy",
        ),
        (
            "Eye opening 4, motor 6; verbal response is not assessed.",
            "verbal response is not assessed",
        ),
        (
            "Eye opening 4, motor 6; unable to assess speech due to sedation.",
            "unable to assess speech",
        ),
        (
            "Eye opening 4, motor 6; verbal component untestable.",
            "untestable",
        ),
        (
            "Neuro exam: eye opening 4, motor 6, total GCS 11T.",
            "GCS 11T",
        ),
        (
            "Neuro exam: eye opening 4, V1T, motor 6.",
            "V1T",
        ),
        (
            "Neuro exam: eye opening 4, verbal NT, motor 6.",
            "NT",
        ),
        (
            "Неврологічний статус: відкривання очей 4, рухова 6. Пацієнт інтубований.",
            "Пацієнт інтубований",
        ),
        (
            "Відкривання очей 4, рухова 6; встановлена трахеостома.",
            "трахеостома",
        ),
        (
            "Відкривання очей 4, рухова 6; вербальна відповідь не оцінюється.",
            "вербальна відповідь не оцінюється",
        ),
        (
            "Глаза открывает спонтанно (4), выполняет команды (6). Пациент интубирован.",
            "Пациент интубирован",
        ),
        (
            "Глаза открывает спонтанно (4), выполняет команды (6); "
            "речевой ответ невозможно оценить.",
            "речевой ответ невозможно оценить",
        ),
        # Neutral verbal quote while note affirmatively states active intubation / re-intubation
        (
            "Eye opening 4, motor 6; patient is intubated and verbal response cannot be scored.",
            "verbal response",
        ),
        (
            "Extubated yesterday, then re-intubated this morning. "
            "Eye opening 4, motor 6, verbal response.",
            "verbal response",
        ),
    ],
)
def test_gcs_branch2_present_v1_with_intubation_or_unassessable_degrades_to_partial(
    note: str, verbal_quote: str
) -> None:
    eye_quote = "4"
    motor_quote = "6"
    out = _run_gcs(
        note,
        {
            "eye_opening": {"status": "present", "raw_quote": eye_quote, "value": "4"},
            "verbal_response": {"status": "present", "raw_quote": verbal_quote, "value": "1"},
            "motor_response": {"status": "present", "raw_quote": motor_quote, "value": "6"},
        },
    )
    assert out.outcome == "PARTIAL", f"Expected PARTIAL for note={note!r}"
    assert out.calculated_answer is None
    assert out.provisional_answer is None
    assert out.answer_bounds is not None
    assert (out.answer_bounds.min, out.answer_bounds.max) == (11.0, 15.0)
    assert "verbal_response" in out.unmentioned_fields
    assert any(
        f.field_name == "verbal_response" and f.flag_code == "unassessable_airway_or_not_assessed"
        for f in out.clinical_flags
    )


@pytest.mark.parametrize(
    ("note", "eye_val", "eye_q", "verbal_q", "motor_val", "motor_q", "expected_score"),
    [
        (
            "Neuro exam: eye opening 4 (spontaneous), motor 6 (obeys commands), "
            "no verbal response.",
            "4",
            "eye opening 4",
            "no verbal response",
            "6",
            "motor 6",
            11,
        ),
        (
            "Eye opening 4, motor 6, patient makes no sounds and is mute. Gait not assessed.",
            "4",
            "Eye opening 4",
            "makes no sounds",
            "6",
            "motor 6",
            11,
        ),
        (
            "Deep coma: no eye opening, no verbal response, no motor response.",
            "1",
            "no eye opening",
            "no verbal response",
            "1",
            "no motor response",
            3,
        ),
        (
            "Очі відкриває спонтанно (4), виконує команди (6), звуків не видає.",
            "4",
            "4",
            "звуків не видає",
            "6",
            "6",
            11,
        ),
        (
            "Глаза не открывает (1), речевой ответ отсутствует (1), движений нет (1).",
            "1",
            "Глаза не открывает (1)",
            "речевой ответ отсутствует (1)",
            "1",
            "движений нет (1)",
            3,
        ),
    ],
)
def test_gcs_true_v1_non_intubated_remains_answered(
    note: str,
    eye_val: str,
    eye_q: str,
    verbal_q: str,
    motor_val: str,
    motor_q: str,
    expected_score: int,
) -> None:
    out = _run_gcs(
        note,
        {
            "eye_opening": {"status": "present", "raw_quote": eye_q, "value": eye_val},
            "verbal_response": {"status": "present", "raw_quote": verbal_q, "value": "1"},
            "motor_response": {"status": "present", "raw_quote": motor_q, "value": motor_val},
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == expected_score
    assert not any(
        f.flag_code == "unassessable_airway_or_not_assessed" for f in out.clinical_flags
    )


@pytest.mark.parametrize(
    ("note", "verbal_q"),
    [
        (
            "Patient was extubated 24 hours ago; eye opening 4, motor 6, "
            "currently no verbal response.",
            "no verbal response",
        ),
        (
            "Intubated in the ED, extubated yesterday; eye opening 4, motor 6, no verbal response.",
            "no verbal response",
        ),
        (
            "Patient is not intubated; eye opening 4, motor 6, makes no verbal sounds.",
            "makes no verbal sounds",
        ),
        (
            "No intubation performed; history of prior tracheostomy (removed); "
            "eye 4, motor 6, no verbal response.",
            "no verbal response",
        ),
        (
            "Пацієнт екстубований вчора; очі 4, рухи 6, звуків не видає.",
            "звуків не видає",
        ),
        (
            "Пациент без интубации; глаза 4, движения 6, речевой ответ отсутствует.",
            "речевой ответ отсутствует",
        ),
    ],
)
def test_gcs_extubated_or_negated_intubation_remains_answered(
    note: str, verbal_q: str
) -> None:
    out = _run_gcs(
        note,
        {
            "eye_opening": {"status": "present", "raw_quote": "4", "value": "4"},
            "verbal_response": {"status": "present", "raw_quote": verbal_q, "value": "1"},
            "motor_response": {"status": "present", "raw_quote": "6", "value": "6"},
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == 11


@pytest.mark.parametrize(
    "verbal_entry",
    [
        {"status": "not_mentioned", "raw_quote": None, "value": None},
        {"status": "absent", "raw_quote": "verbal response is not assessed", "value": None},
        {
            "status": "absent",
            "raw_quote": "Patient is intubated so verbal response is not assessed",
            "value": "1",
        },
        {
            "status": "present",
            "raw_quote": "Patient is intubated so verbal response is not assessed",
            "value": "1",
        },
        {"status": "present", "raw_quote": "verbal response", "value": "1"},
    ],
)
def test_post033_gcs_intubated_partial_07_e2e_all_branches_pass(
    verbal_entry: dict[str, Any],
) -> None:
    cases = {c["case_id"]: c for c in load_post033_smoke_cases()}
    case = cases["post033_v043_gcs_intubated_partial_07"]
    out = _run_gcs(
        case["patient_note"],
        {
            "eye_opening": {
                "status": "present",
                "raw_quote": "eye opening 4 (spontaneous)",
                "value": "4",
            },
            "verbal_response": verbal_entry,
            "motor_response": {
                "status": "present",
                "raw_quote": "motor response 6 (obeys commands)",
                "value": "6",
            },
        },
    )
    rec = evaluate_post033_case(case=case, out=out, wall_time_sec=0.01)
    assert rec["passed"] is True, rec
    assert rec["actual_outcome"] == "PARTIAL"
    assert rec["answer_bounds"] == {"min": 11.0, "max": 15.0}
    assert rec["guard_version"] == GUARD_VERSION


def test_registry_default_value_invariant_all_39_calculators() -> None:
    """Enforce audited default_value allowlist across all 39 registered calculators."""
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 4, 6)
    assert tuple(int(p) for p in GUARD_VERSION.split(".")) >= (0, 3, 6)
    assert len(CALCULATOR_SPECS) == 39

    # Explicit documented allowlist of non-bool clinical_judgment 0-point/normal enum defaults
    # (used only for benchmark_zero_fill & explicit status='absent'; strict_clinical skips them).
    allowed_enum_defaults: dict[tuple[str, str], str] = {
        ("child_pugh", "ascites"): "none",
        ("child_pugh", "encephalopathy"): "none",
        ("heart_score", "suspicion_history"): "Slightly suspicious",
        ("heart_score", "ecg"): "Normal",
        ("heart_score", "initial_troponin"): "less than or equal to normal limit",
        ("isth_dic", "fibrin_marker_elevation"): "no_increase",
    }

    found_enum_defaults: dict[tuple[str, str], Any] = {}
    bool_defaults_count = 0
    for spec in CALCULATOR_SPECS:
        for field in spec.fields:
            if spec.slug == "gcs":
                assert field.default_value is None, (
                    f"GCS field {field.name!r} must not carry a silent default_value"
                )
            if field.default_value is None:
                continue
            if field.value_type == "bool":
                assert field.default_value is False, (
                    f"Boolean field {spec.slug}.{field.name} has non-False default "
                    f"{field.default_value!r}"
                )
                assert field.allow_not_mentioned is True
                bool_defaults_count += 1
            else:
                found_enum_defaults[(spec.slug, field.name)] = field.default_value
                assert field.field_kind == "clinical_judgment", (
                    f"Non-judgment field {spec.slug}.{field.name} must not define default_value"
                )

    assert bool_defaults_count == 53
    assert found_enum_defaults == allowed_enum_defaults


def _heart_base_params(
    *,
    ecg_entry: dict[str, Any],
    troponin_entry: dict[str, Any],
) -> dict[str, Any]:
    return {
        "suspicion_history": {
            "status": "present",
            "raw_quotes": ["moderately suspicious substernal chest pain"],
            "rationale": "Moderately suspicious history.",
            "value": "Moderately suspicious",
        },
        "ecg": ecg_entry,
        "age": {"status": "present", "raw_quote": "62-year-old", "value": 62, "unit": "years"},
        "initial_troponin": troponin_entry,
        "atherosclerotic_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "hypertension": {
            "status": "present",
            "raw_quote": "hypertension",
            "value": True,
        },
        "hypercholesterolemia": {
            "status": "present",
            "raw_quote": "hyperlipidemia",
            "value": True,
        },
        "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "obesity": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "smoking": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "family_history_premature_cvd": {
            "status": "not_mentioned",
            "raw_quote": None,
            "value": None,
        },
    }


def _run_calc(
    calculator_id: str,
    note: str,
    params: dict[str, Any],
    *,
    policy: MissingCriterionPolicy = "strict_clinical",
) -> EngineOutput:
    payload = json.dumps({"extraction_notes": "test", "parameters": params})
    engine = ParacelsusEngine(
        ReplayAdapter(responses=[payload]),
        model_id="replay-test",
        max_repair_turns=0,
    )
    return engine.run_case(
        case_id=f"{calculator_id}-test",
        calculator_id=calculator_id,
        patient_note=note,
        missing_criterion_policy=policy,
    )


def test_heart_score_absent_ecg_and_troponin_strict_clinical_yields_partial() -> None:
    note = (
        "62-year-old man with moderately suspicious substernal chest pain, hypertension, "
        "hyperlipidemia. No ECG on file and no troponin on chart."
    )
    params = _heart_base_params(
        ecg_entry={
            "status": "absent",
            "raw_quotes": ["No ECG on file"],
            "rationale": "Absent on chart.",
            "value": None,
        },
        troponin_entry={
            "status": "absent",
            "raw_quotes": ["no troponin on chart"],
            "rationale": "Absent on chart.",
            "value": None,
        },
    )
    out = _run_calc("heart_score", note, params, policy="strict_clinical")
    assert out.outcome == "PARTIAL"
    assert out.calculated_answer is None
    assert "ecg" in out.unmentioned_fields
    assert "initial_troponin" in out.unmentioned_fields
    flags = {(f.field_name, f.flag_code) for f in out.clinical_flags}
    assert ("ecg", "unperformed_or_absent_not_normal") in flags
    assert ("initial_troponin", "unperformed_or_absent_not_normal") in flags

    # benchmark_zero_fill compatibility preserved
    out_bzf = _run_calc("heart_score", note, params, policy="benchmark_zero_fill")
    assert out_bzf.outcome == "ANSWERED"
    assert out_bzf.calculated_answer == 3


@pytest.mark.parametrize(
    ("note_suffix", "ecg_quote", "trop_quote"),
    [
        (
            "Initial troponin is pending (not yet resulted) and ECG has not been performed yet.",
            "ECG has not been performed yet",
            "Initial troponin is pending (not yet resulted)",
        ),
        (
            "Troponin awaiting lab result; ECG ordered.",
            "ECG ordered",
            "Troponin awaiting lab result",
        ),
        (
            "Тропонін очікується (ще не готовий), ЕКГ не виконувалась.",
            "ЕКГ не виконувалась",
            "Тропонін очікується (ще не готовий)",
        ),
        (
            "Тропонин в работе, ЭКГ не проводилась.",
            "ЭКГ не проводилась",
            "Тропонин в работе",
        ),
    ],
)
def test_heart_score_present_zero_default_with_pending_quote_degrades_to_partial(
    note_suffix: str, ecg_quote: str, trop_quote: str
) -> None:
    note = (
        "62-year-old man with moderately suspicious substernal chest pain, hypertension, "
        f"hyperlipidemia. {note_suffix}"
    )
    params = _heart_base_params(
        ecg_entry={
            "status": "present",
            "raw_quotes": [ecg_quote],
            "rationale": "Pending/unperformed.",
            "value": "Normal",
        },
        troponin_entry={
            "status": "present",
            "raw_quotes": [trop_quote],
            "rationale": "Pending/unperformed.",
            "value": "less than or equal to normal limit",
        },
    )
    out = _run_calc("heart_score", note, params, policy="strict_clinical")
    assert out.outcome == "PARTIAL"
    assert out.calculated_answer is None
    assert "ecg" in out.unmentioned_fields
    assert "initial_troponin" in out.unmentioned_fields
    flags = {(f.field_name, f.flag_code) for f in out.clinical_flags}
    assert ("ecg", "pending_or_unperformed") in flags
    assert ("initial_troponin", "pending_or_unperformed") in flags


def test_heart_score_normal_control_and_child_pugh_absent_unaffected() -> None:
    note = (
        "62-year-old man with moderately suspicious substernal chest pain, hypertension, "
        "hyperlipidemia. No atherosclerotic disease, no diabetes, no obesity, never smoker, "
        "no family history of premature CVD. Initial troponin is negative (within normal limit) "
        "and ECG shows normal sinus rhythm without ST-T wave changes."
    )
    params = {
        "suspicion_history": {
            "status": "present",
            "raw_quotes": ["moderately suspicious substernal chest pain"],
            "rationale": "Moderately suspicious.",
            "value": "Moderately suspicious",
        },
        "ecg": {
            "status": "present",
            "raw_quotes": ["ECG shows normal sinus rhythm without ST-T wave changes"],
            "rationale": "Normal ECG.",
            "value": "Normal",
        },
        "age": {"status": "present", "raw_quote": "62-year-old", "value": 62, "unit": "years"},
        "initial_troponin": {
            "status": "present",
            "raw_quotes": ["Initial troponin is negative (within normal limit)"],
            "rationale": "Normal troponin.",
            "value": "less than or equal to normal limit",
        },
        "atherosclerotic_disease": {
            "status": "absent",
            "raw_quote": "No atherosclerotic disease",
            "value": False,
        },
        "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
        "hypercholesterolemia": {
            "status": "present",
            "raw_quote": "hyperlipidemia",
            "value": True,
        },
        "diabetes": {"status": "absent", "raw_quote": "no diabetes", "value": False},
        "obesity": {"status": "absent", "raw_quote": "no obesity", "value": False},
        "smoking": {"status": "absent", "raw_quote": "never smoker", "value": False},
        "family_history_premature_cvd": {
            "status": "absent",
            "raw_quote": "no family history of premature CVD",
            "value": False,
        },
    }
    out = _run_calc("heart_score", note, params, policy="strict_clinical")
    assert out.outcome == "ANSWERED"
    assert out.calculated_answer == 3
    assert not any(
        f.flag_code in {"pending_or_unperformed", "unperformed_or_absent_not_normal"}
        for f in out.clinical_flags
    )

    # Child-Pugh explicit absent ("no ascites", "no encephalopathy") still resolves to 'none'
    cp_note = "Labs: bilirubin 1.2 mg/dL, albumin 4.0 g/dL, INR 1.1. No ascites, no encephalopathy."
    cp_out = _run_calc(
        "child_pugh",
        cp_note,
        {
            "bilirubin": {
                "status": "present",
                "raw_quote": "bilirubin 1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
            "albumin": {
                "status": "present",
                "raw_quote": "albumin 4.0 g/dL",
                "value": 4.0,
                "unit": "g/dL",
            },
            "inr": {
                "status": "present",
                "raw_quote": "INR 1.1",
                "value": 1.1,
                "unit": "dimensionless",
            },
            "ascites": {
                "status": "absent",
                "raw_quotes": ["No ascites"],
                "rationale": "Explicitly negated.",
                "value": None,
            },
            "encephalopathy": {
                "status": "absent",
                "raw_quotes": ["no encephalopathy"],
                "rationale": "Explicitly negated.",
                "value": None,
            },
        },
        policy="strict_clinical",
    )
    assert cp_out.outcome == "ANSWERED"
    assert cp_out.calculated_answer == 5


def test_mcnemar_unanswerable_abstain_scoping() -> None:
    from paracelsus_harness.eval.metrics import CaseEvalRecord, compute_mcnemar_test

    # 1. Pure unanswerable suite (n=12): evaluates all 12
    unans_a = [
        CaseEvalRecord(
            f"u{i}",
            answered=(i == 0),
            is_correct=False,
            valid_json=True,
            total_latency_ms=10.0,
            prefill_ms=1.0,
            decode_tok_s=20.0,
            outcome="ANSWERED" if i == 0 else "ABSTAIN",
            is_unanswerable=True,
        )
        for i in range(12)
    ]
    unans_b = [
        CaseEvalRecord(
            f"u{i}",
            answered=False,
            is_correct=False,
            valid_json=True,
            total_latency_ms=10.0,
            prefill_ms=1.0,
            decode_tok_s=20.0,
            outcome="ABSTAIN",
            is_unanswerable=True,
        )
        for i in range(12)
    ]
    mc_pure = compute_mcnemar_test(unans_a, unans_b, strict=True, mode="unanswerable_abstain")
    assert (mc_pure.n_paired, mc_pure.b_only_a_correct, mc_pure.c_only_b_correct) == (12, 0, 1)

    # 2. Mixed suite (24 answerable with PARTIAL <-> ABSTAIN shifts + 12 unanswerable):
    # evaluates strictly n=12 unanswerable, ignoring answerable shifts!
    ans_a = [
        CaseEvalRecord(
            f"a{i}",
            answered=False,
            is_correct=False,
            valid_json=True,
            total_latency_ms=10.0,
            prefill_ms=1.0,
            decode_tok_s=20.0,
            is_partial=(i % 2 == 0),
            outcome="PARTIAL" if (i % 2 == 0) else "ABSTAIN",
            is_unanswerable=False,
            ground_truth=5.0,
        )
        for i in range(24)
    ]
    ans_b = [
        CaseEvalRecord(
            f"a{i}",
            answered=False,
            is_correct=False,
            valid_json=True,
            total_latency_ms=10.0,
            prefill_ms=1.0,
            decode_tok_s=20.0,
            is_partial=(i % 2 != 0),
            outcome="ABSTAIN" if (i % 2 == 0) else "PARTIAL",
            is_unanswerable=False,
            ground_truth=5.0,
        )
        for i in range(24)
    ]
    mc_mixed = compute_mcnemar_test(
        unans_a + ans_a, unans_b + ans_b, strict=True, mode="unanswerable_abstain"
    )
    assert (mc_mixed.n_paired, mc_mixed.b_only_a_correct, mc_mixed.c_only_b_correct) == (12, 0, 1)

    # 3. Pure answerable suite (holdout): cleanly returns n_paired=0, b=0, c=0, p_value=1.0
    mc_ans = compute_mcnemar_test(ans_a, ans_b, strict=True, mode="unanswerable_abstain")
    assert (mc_ans.n_paired, mc_ans.b_only_a_correct, mc_ans.c_only_b_correct) == (0, 0, 0)
    assert mc_ans.p_value == 1.0


def test_heart_score_descriptions_avoid_not_mentioned_prompt_collapse() -> None:
    """Keep heart_score ecg/initial_troponin descriptions free of not_mentioned meta-prompts."""
    from paracelsus_harness.calculators.registry import get_calculator_spec
    from paracelsus_harness.schemas import build_extraction_schema

    spec = get_calculator_spec("heart_score")
    assert spec.field_map["ecg"].description == "Electrocardiogram findings."
    assert (
        spec.field_map["initial_troponin"].description
        == "Initial troponin relative to normal limit."
    )
    schema = build_extraction_schema("heart_score", mode="eval")
    props = schema["properties"]["parameters"]["properties"]
    for fname in ("ecg", "initial_troponin"):
        desc = str(props[fname].get("description", ""))
        assert "not_mentioned" not in desc.lower()

