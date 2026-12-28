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
    assert rec["guard_version"] == GUARD_VERSION == "0.3.6"


def test_registry_default_value_invariant_all_39_calculators() -> None:
    """Enforce audited default_value allowlist across all 39 registered calculators."""
    assert __version__ == "0.4.6"
    assert GUARD_VERSION == "0.3.6"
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
