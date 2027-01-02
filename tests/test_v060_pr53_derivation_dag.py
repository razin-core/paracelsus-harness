"""PR #53 tests: PR #52 micro-fixes, Derivation DAG, Conflict Guard & property-based checks."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.bundles import apply_bundle_derivations
from paracelsus_harness.calculators.base import DISCRETE_NUMERIC_BOUND_PROBES
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import get_calculator_spec, list_calculator_slugs
from paracelsus_harness.cli import app
from paracelsus_harness.derivation import (
    DERIVATION_RULES,
    DERIVATION_RULES_SHA256,
    PROHIBITED_DERIVATIONS,
    DerivationRule,
    compute_anc_from_wbc_and_neutrophils,
    compute_derivation_rules_sha256,
    derive_bmi,
    derive_hr_from_rr_interval,
    derive_map,
    is_observed_vs_derived_conflict,
    validate_and_order_rules,
)
from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
from paracelsus_harness.guards.pipeline import run_all_guards
from paracelsus_harness.models import ClinicalFlag, EngineOutput, TurnMetrics

runner = CliRunner()


class _ScriptedAdapter:
    def __init__(self, payload: str, *, cached_tokens: int = 0) -> None:
        self._payload = payload
        self._metrics = TurnMetrics(
            prompt_tokens=100,
            completion_tokens=40,
            cached_tokens=cached_tokens,
            prefill_ms=10.0,
            decode_ms=20.0,
            total_latency_ms=30.0,
            decode_tok_s=20.0,
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any],
        schema_name: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> AdapterResponse:
        del messages, json_schema, schema_name, temperature, max_tokens
        return AdapterResponse(raw_text=self._payload, metrics=self._metrics)


def _payload(params: dict[str, Any]) -> str:
    return json.dumps({"extraction_notes": "test", "parameters": params}, ensure_ascii=False)


def _blank_params(calc_id: str) -> dict[str, Any]:
    spec = get_calculator_spec(calc_id)
    out: dict[str, Any] = {}
    for f in spec.fields:
        if f.field_kind == "clinical_judgment":
            out[f.name] = {
                "status": "not_mentioned",
                "raw_quotes": [],
                "rationale": "not mentioned",
                "value": None,
            }
        elif f.field_kind == "numeric_measurement":
            out[f.name] = {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            }
        else:
            out[f.name] = {"status": "not_mentioned", "raw_quote": None, "value": None}
    return out


def _run_card(calc_id: str, note: str, params: dict[str, Any], *, cid: str = "c1") -> EngineOutput:
    return ParacelsusEngine(
        _ScriptedAdapter(_payload(params)),
        model_id="test-model",
        max_repair_turns=0,
    ).run_case(case_id=cid, calculator_id=calc_id, patient_note=note)


# ---------------------------------------------------------------------------
# Step 1: PR #52 review micro-fixes
# ---------------------------------------------------------------------------


def test_pr53_cached_tokens_cold_vs_warm_identical_verdict_sha256() -> None:
    note = "Blood pressure 120/80 mmHg."
    raw = _payload(
        {
            "sbp": {
                "status": "present",
                "raw_quote": "120/80 mmHg",
                "value": 120.0,
                "unit": "mmHg",
            },
            "dbp": {
                "status": "present",
                "raw_quote": "120/80 mmHg",
                "value": 80.0,
                "unit": "mmHg",
            },
        }
    )
    out_cold = ParacelsusEngine(_ScriptedAdapter(raw, cached_tokens=0), model_id="m").run_case(
        case_id="cw", calculator_id="map", patient_note=note
    )
    out_warm = ParacelsusEngine(_ScriptedAdapter(raw, cached_tokens=512), model_id="m").run_case(
        case_id="cw", calculator_id="map", patient_note=note
    )
    assert out_cold.to_canonical_json(exclude_telemetry=False) != out_warm.to_canonical_json(
        exclude_telemetry=False
    )
    assert out_cold.to_canonical_json(exclude_telemetry=True) == out_warm.to_canonical_json(
        exclude_telemetry=True
    )
    assert out_cold.verdict_sha256() == out_warm.verdict_sha256()


@pytest.mark.parametrize(
    ("note", "age_q", "age_u", "sex_q"),
    [
        ("55yo male. Creatinine pending and bilirubin normal.", "55yo", "yo", "male"),
        ("Мужчина 55 лет. Креатинин в работе и билирубин в норме.", "55 лет", "лет", "Мужчина"),
        (
            "Чоловік 55 років. Креатинін у роботі та білірубін у нормі.",
            "55 років",
            "років",
            "Чоловік",
        ),
    ],
)
def test_qualitative_normal_does_not_leak_across_conjunction_to_other_analyte(
    note: str, age_q: str, age_u: str, sex_q: str
) -> None:
    params = _blank_params("ckd_epi_2021_cr")
    params["age"] = {"status": "present", "raw_quote": age_q, "value": 55.0, "unit": age_u}
    params["sex"] = {"status": "present", "raw_quote": sex_q, "value": "Male"}
    out = _run_card("ckd_epi_2021_cr", note, params)
    assert out.outcome == "ABSTAIN"
    assert "qualitative_normal" not in out.abstain_reasons
    assert "missing_required" in out.abstain_reasons


def test_qualitative_normal_absent_optional_numeric_emits_symmetric_flag() -> None:
    note = "Temp 37.0 C, HR 80 bpm, RR 16/min, WBC 7.0 x 10^9/L, PaCO2 normal."
    params = _blank_params("sirs")
    params["temperature"] = {
        "status": "present",
        "raw_quote": "Temp 37.0 C",
        "value": 37.0,
        "unit": "C",
    }
    params["heart_rate"] = {
        "status": "present",
        "raw_quote": "HR 80 bpm",
        "value": 80.0,
        "unit": "bpm",
    }
    params["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 16/min",
        "value": 16.0,
        "unit": "/min",
    }
    params["wbc"] = {
        "status": "present",
        "raw_quote": "WBC 7.0 x 10^9/L",
        "value": 7.0,
        "unit": "10^9/L",
    }
    params["paco2"] = {"status": "absent", "raw_quote": "PaCO2 normal", "value": None, "unit": None}
    res = run_all_guards(get_calculator_spec("sirs"), note, params)
    assert res.passed is True
    assert any(
        fl.field_name == "paco2" and fl.flag_code == "qualitative_normal_abstains_numeric"
        for fl in res.clinical_flags
    )


def test_discrete_numeric_bound_probes_order_centor_age_min_to_max() -> None:
    assert DISCRETE_NUMERIC_BOUND_PROBES[("centor_mcisaac", "age")] == (50.0, 30.0, 10.0)
    base = {
        "temperature": 37.0,
        "absence_of_cough": False,
        "tender_anterior_cervical_adenopathy": False,
        "tonsillar_swelling_or_exudate": False,
    }
    s_first = compute_calculator("centor_mcisaac", {**base, "age": 50.0})[0]
    s_last = compute_calculator("centor_mcisaac", {**base, "age": 10.0})[0]
    assert s_first == -1
    assert s_last == 1
    assert s_first < s_last


# ---------------------------------------------------------------------------
# Step 2: Derivation DAG fail-closed validator, SHA-256 pinning & doctor
# ---------------------------------------------------------------------------


def test_derivation_dag_rejects_cycles_bad_units_and_duplicate_ids() -> None:
    # Direct self-loop
    with pytest.raises(ValueError, match="Cycle detected"):
        validate_and_order_rules(
            [
                DerivationRule(
                    rule_id="self_loop",
                    rule_version="1.0.0",
                    inputs=("bmi",),
                    output="bmi",
                    input_units={"bmi": "kg/m^2"},
                    output_unit="kg/m^2",
                    population_scope="all_ages",
                    source_ref="invalid",
                )
            ]
        )

    # Indirect cycle A -> B -> A (e.g. heart_rate <-> rr_interval)
    with pytest.raises(ValueError, match="Cycle detected"):
        validate_and_order_rules(
            [
                DerivationRule(
                    rule_id="r_ab",
                    rule_version="1.0.0",
                    inputs=("rr_interval",),
                    output="heart_rate",
                    input_units={"rr_interval": "s"},
                    output_unit="bpm",
                    population_scope="all_ages",
                    source_ref="a->b",
                ),
                DerivationRule(
                    rule_id="r_ba",
                    rule_version="1.0.0",
                    inputs=("heart_rate",),
                    output="rr_interval",
                    input_units={"heart_rate": "bpm"},
                    output_unit="s",
                    population_scope="all_ages",
                    source_ref="b->a",
                ),
            ]
        )

    # Unknown canonical unit
    with pytest.raises(ValueError, match="unknown canonical"):
        validate_and_order_rules(
            [
                DerivationRule(
                    rule_id="bad_unit",
                    rule_version="1.0.0",
                    inputs=("weight",),
                    output="bmi",
                    input_units={"weight": "furlongs"},
                    output_unit="kg/m^2",
                    population_scope="all_ages",
                    source_ref="bad",
                )
            ]
        )

    # Duplicate rule_id
    r1 = DERIVATION_RULES[0]
    with pytest.raises(ValueError, match="Duplicate derivation rule_id"):
        validate_and_order_rules([r1, r1])


def test_derivation_rules_sha256_pinned_in_doctor_and_provenance() -> None:
    assert len(DERIVATION_RULES_SHA256) == 64
    assert DERIVATION_RULES_SHA256 == compute_derivation_rules_sha256(DERIVATION_RULES)
    assert tuple(int(p) for p in GUARD_VERSION.split(".")) >= (0, 3, 10)
    assert len(list_calculator_slugs()) >= 39

    # Verify prohibited edges never appear in DERIVATION_RULES
    registered_edges = {(inp, r.output) for r in DERIVATION_RULES for inp in r.inputs}
    assert registered_edges.isdisjoint(PROHIBITED_DERIVATIONS)

    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["paracelsus_version"] == __version__
    assert payload["guard_version"] == GUARD_VERSION
    assert payload["calculators_registered"] == len(list_calculator_slugs())
    assert payload["derivation_rules_sha256"] == DERIVATION_RULES_SHA256


# ---------------------------------------------------------------------------
# Step 3 & 4: Clinical derivation rules, guards, Conflict Guard & redaction
# ---------------------------------------------------------------------------


def test_bmi_to_heart_obesity_adult_pass_vs_pediatric_and_confounded_blocked() -> None:
    note = (
        "55yo male, weight 100 kg, height 170 cm. "
        "Slightly suspicious pain. ECG normal. Troponin normal."
    )
    bmi_p = {
        "weight": {"status": "present", "raw_quote": "weight 100 kg", "value": 100.0, "unit": "kg"},
        "height": {"status": "present", "raw_quote": "height 170 cm", "value": 170.0, "unit": "cm"},
    }
    heart_p = _blank_params("heart_score")
    heart_p["age"] = {"status": "present", "raw_quote": "55yo", "value": 55.0, "unit": "yo"}
    heart_p["suspicion_history"] = {
        "status": "present",
        "raw_quotes": ["Slightly suspicious pain"],
        "rationale": "slightly",
        "value": "Slightly suspicious",
    }
    heart_p["ecg"] = {
        "status": "present",
        "raw_quotes": ["ECG normal"],
        "rationale": "normal",
        "value": "Normal",
    }
    heart_p["initial_troponin"] = {
        "status": "present",
        "raw_quotes": ["Troponin normal"],
        "rationale": "normal",
        "value": "less than or equal to normal limit",
    }

    bmi_card = _run_card("bmi", note, bmi_p)
    heart_card = _run_card("heart_score", note, heart_p)
    assert "obesity" in heart_card.unmentioned_fields

    derived = apply_bundle_derivations(
        {"bmi": bmi_card, "heart_score": heart_card}, patient_note=note
    )
    h_out = derived["heart_score"]
    assert "obesity" not in h_out.unmentioned_fields
    assert h_out.parameter_provenance["obesity"] == "derived"
    assert any(
        d.field_name == "obesity"
        and d.derived_value is True
        and d.rule_id == "derive_heart_obesity_from_bmi"
        for d in h_out.derived_parameters
    )

    # Pediatric case -> MUST NOT derive heart_score.obesity
    ped_bmi = bmi_card.model_copy(deep=True)
    ped_bmi.turns[-1].guard_result.age_profile = "pediatric"
    ped_derived = apply_bundle_derivations({"bmi": ped_bmi, "heart_score": heart_card})
    assert "obesity" in ped_derived["heart_score"].unmentioned_fields
    assert ped_derived["heart_score"].parameter_provenance.get("obesity") != "derived"

    # Confounded BMI (e.g. anasarca/pregnancy) -> MUST NOT derive heart_score.obesity
    conf_bmi = bmi_card.model_copy(deep=True)
    conf_bmi.clinical_flags.append(
        ClinicalFlag(
            field_name="bmi",
            analyte_id="bmi",
            flag_code="confounded_by",
            severity="warning",
            message="Severe anasarca confounds weight/BMI.",
        )
    )
    conf_derived = apply_bundle_derivations({"bmi": conf_bmi, "heart_score": heart_card})
    assert "obesity" in conf_derived["heart_score"].unmentioned_fields


def test_sbp_dbp_to_map_and_rr_interval_to_hr_unidirectional() -> None:
    assert derive_bmi(80.0, 180.0) == pytest.approx(24.691358, rel=1e-4)
    assert derive_map(120.0, 80.0) == pytest.approx(93.3333, rel=1e-4)
    assert derive_map(80.0, 120.0) is None
    assert derive_hr_from_rr_interval(0.75) == pytest.approx(80.0)
    assert derive_hr_from_rr_interval(0.05) is None  # 1200 bpm exceeds physiology bounds

    # ECG rr_interval -> heart_rate on another card (shock_index), NOT from RR=24 breaths/min
    note = "ECG QT 400 ms, RR interval 750 ms. BP 100/60 mmHg. RR 24 breaths/min."
    qtc_p = {
        "qt_interval": {
            "status": "present",
            "raw_quote": "QT 400 ms",
            "value": 400.0,
            "unit": "ms",
        },
        "heart_rate": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
        "rr_interval": {
            "status": "present",
            "raw_quote": "RR interval 750 ms",
            "value": 750.0,
            "unit": "ms",
        },
    }
    si_p = {
        "heart_rate": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
        "sbp": {"status": "present", "raw_quote": "BP 100/60 mmHg", "value": 100.0, "unit": "mmHg"},
    }
    qtc_card = _run_card("qtc_bazett", note, qtc_p)
    si_card = _run_card("shock_index", note, si_p)
    assert qtc_card.outcome == "ANSWERED"
    assert si_card.outcome == "ABSTAIN"

    out = apply_bundle_derivations(
        {"qtc_bazett": qtc_card, "shock_index": si_card}, patient_note=note
    )
    assert out["shock_index"].outcome == "ANSWERED"
    assert out["shock_index"].calculated_answer == pytest.approx(0.8, rel=1e-3)
    assert out["shock_index"].parameter_provenance["heart_rate"] == "derived"
    # QTc card itself keeps rr_interval untouched without reverse edge
    assert "heart_rate" not in out["qtc_bazett"].derived_parameters

    # respiratory_rate ("RR 24 breaths/min") MUST NEVER trigger derive_hr_from_rr_interval
    qsofa_p = _blank_params("qsofa")
    qsofa_p["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 24 breaths/min",
        "value": 24.0,
        "unit": "breaths/min",
    }
    qsofa_p["sbp"] = {
        "status": "present",
        "raw_quote": "BP 100/60 mmHg",
        "value": 100.0,
        "unit": "mmHg",
    }
    qsofa_card = _run_card("qsofa", note, qsofa_p)
    out_rr = apply_bundle_derivations(
        {"qsofa": qsofa_card, "shock_index": si_card}, patient_note=note
    )
    assert out_rr["shock_index"].outcome == "ABSTAIN"


def test_gcs_to_qsofa_safety_guards_and_curb65_prohibition() -> None:
    note_base = "65yo male. RR 24 breaths/min, BP 110/70 mmHg, BUN 15 mg/dL. GCS E3 V4 M5."
    qsofa_p = _blank_params("qsofa")
    qsofa_p["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 24 breaths/min",
        "value": 24.0,
        "unit": "breaths/min",
    }
    qsofa_p["sbp"] = {
        "status": "present",
        "raw_quote": "BP 110/70 mmHg",
        "value": 110.0,
        "unit": "mmHg",
    }
    qsofa_card = _run_card("qsofa", note_base, qsofa_p)

    # 1. GCS 12 (ANSWERED < 15) -> qsofa.altered_mentation = True
    gcs_12 = _run_card(
        "gcs",
        note_base,
        {
            "eye_opening": {"status": "present", "raw_quote": "E3", "value": "3"},
            "verbal_response": {"status": "present", "raw_quote": "V4", "value": "4"},
            "motor_response": {"status": "present", "raw_quote": "M5", "value": "5"},
        },
    )
    assert gcs_12.calculated_answer == 12
    res_12 = apply_bundle_derivations({"gcs": gcs_12, "qsofa": qsofa_card}, patient_note=note_base)
    assert res_12["qsofa"].outcome == "ANSWERED"
    assert res_12["qsofa"].calculated_answer == 2
    assert res_12["qsofa"].parameter_provenance["altered_mentation"] == "derived"

    # 2. GCS PARTIAL [10, 14] (hi < 15, non-intubated) -> qsofa.altered_mentation = True
    note_p14 = "RR 24 breaths/min, BP 110/70 mmHg. Eyes 3, Motor 6, verbal not documented."
    gcs_p14 = _run_card(
        "gcs",
        note_p14,
        {
            "eye_opening": {"status": "present", "raw_quote": "Eyes 3", "value": "3"},
            "verbal_response": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "motor_response": {"status": "present", "raw_quote": "Motor 6", "value": "6"},
        },
    )
    assert gcs_p14.outcome == "PARTIAL"
    assert gcs_p14.answer_bounds is not None and gcs_p14.answer_bounds.max == 14.0
    res_p14 = apply_bundle_derivations({"gcs": gcs_p14, "qsofa": qsofa_card}, patient_note=note_p14)
    assert res_p14["qsofa"].outcome == "ANSWERED"
    assert res_p14["qsofa"].parameter_provenance["altered_mentation"] == "derived"

    # 3. Intubated awake patient E4 M6 V_T -> PARTIAL [11, 15] -> MUST NOT derive True!
    note_intub = "RR 24 breaths/min, BP 110/70 mmHg. Eyes 4, Motor 6, intubated on ETT."
    gcs_intub = _run_card(
        "gcs",
        note_intub,
        {
            "eye_opening": {"status": "present", "raw_quote": "Eyes 4", "value": "4"},
            "verbal_response": {"status": "absent", "raw_quote": "intubated on ETT", "value": None},
            "motor_response": {"status": "present", "raw_quote": "Motor 6", "value": "6"},
        },
    )
    res_intub = apply_bundle_derivations(
        {"gcs": gcs_intub, "qsofa": qsofa_card}, patient_note=note_intub
    )
    assert res_intub["qsofa"].outcome == "PARTIAL"
    assert "altered_mentation" in res_intub["qsofa"].unmentioned_fields

    # 4. Sedation present -> MUST NOT derive qsofa.altered_mentation
    note_sed = note_base + " Patient sedated on propofol infusion (RASS -3)."
    res_sed = apply_bundle_derivations({"gcs": gcs_12, "qsofa": qsofa_card}, patient_note=note_sed)
    assert res_sed["qsofa"].outcome == "PARTIAL"
    assert "altered_mentation" in res_sed["qsofa"].unmentioned_fields

    # 5. CURB-65 confusion MUST NEVER be auto-derived from GCS 12 -> stays PARTIAL with hint
    curb_p = _blank_params("curb_65")
    curb_p["bun"] = {
        "status": "present",
        "raw_quote": "BUN 15 mg/dL",
        "value": 15.0,
        "unit": "mg/dL",
    }
    curb_p["respiratory_rate"] = qsofa_p["respiratory_rate"]
    curb_p["sbp"] = qsofa_p["sbp"]
    curb_p["dbp"] = {
        "status": "present",
        "raw_quote": "BP 110/70 mmHg",
        "value": 70.0,
        "unit": "mmHg",
    }
    curb_p["age"] = {"status": "present", "raw_quote": "65yo", "value": 65.0, "unit": "yo"}
    curb_card = _run_card("curb_65", note_base, curb_p)
    res_curb = apply_bundle_derivations(
        {"gcs": gcs_12, "curb_65": curb_card}, patient_note=note_base
    )
    assert res_curb["curb_65"].outcome == "PARTIAL"
    assert "confusion" in res_curb["curb_65"].unmentioned_fields
    assert any(
        fl.flag_code == "curb65_confusion_requires_new_onset_review"
        for fl in res_curb["curb_65"].clinical_flags
    )


def test_sirs_interval_to_bisap_sirs_criteria_met() -> None:
    note_bisap = "65yo male, BUN 30 mg/dL, alert and oriented, clear lungs."
    bisap_p = _blank_params("bisap")
    bisap_p["bun"] = {
        "status": "present",
        "raw_quote": "BUN 30 mg/dL",
        "value": 30.0,
        "unit": "mg/dL",
    }
    bisap_p["age"] = {"status": "present", "raw_quote": "65yo", "value": 65.0, "unit": "yo"}
    bisap_p["impaired_mental_status"] = {
        "status": "absent",
        "raw_quote": "alert and oriented",
        "value": False,
    }
    bisap_p["pleural_effusion"] = {"status": "absent", "raw_quote": "clear lungs", "value": False}
    bisap_card = _run_card("bisap", note_bisap, bisap_p)

    # 1. SIRS PARTIAL [2, 3] -> bisap.sirs_criteria_met = True
    note_s23 = "Temp 38.8 C, HR 105 bpm, RR 18/min, WBC normal."
    s_p = _blank_params("sirs")
    s_p["temperature"] = {
        "status": "present",
        "raw_quote": "Temp 38.8 C",
        "value": 38.8,
        "unit": "C",
    }
    s_p["heart_rate"] = {
        "status": "present",
        "raw_quote": "HR 105 bpm",
        "value": 105.0,
        "unit": "bpm",
    }
    s_p["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 18/min",
        "value": 18.0,
        "unit": "/min",
    }
    s_p["wbc"] = {"status": "not_mentioned", "raw_quote": "WBC normal", "value": None, "unit": None}
    sirs_23 = _run_card("sirs", note_s23, s_p)
    assert sirs_23.outcome == "PARTIAL"
    assert sirs_23.answer_bounds is not None and (
        sirs_23.answer_bounds.min,
        sirs_23.answer_bounds.max,
    ) == (2.0, 3.0)
    res_23 = apply_bundle_derivations({"sirs": sirs_23, "bisap": bisap_card})
    assert res_23["bisap"].outcome == "ANSWERED"
    assert res_23["bisap"].parameter_provenance["sirs_criteria_met"] == "derived"
    assert any(
        d.field_name == "sirs_criteria_met" and d.derived_value is True
        for d in res_23["bisap"].derived_parameters
    )

    # 2. SIRS PARTIAL [0, 1] -> bisap.sirs_criteria_met = False
    note_s01 = "Temp 37.0 C, HR 75 bpm, RR 16/min, WBC normal."
    s_p01 = _blank_params("sirs")
    s_p01["temperature"] = {
        "status": "present",
        "raw_quote": "Temp 37.0 C",
        "value": 37.0,
        "unit": "C",
    }
    s_p01["heart_rate"] = {
        "status": "present",
        "raw_quote": "HR 75 bpm",
        "value": 75.0,
        "unit": "bpm",
    }
    s_p01["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 16/min",
        "value": 16.0,
        "unit": "/min",
    }
    s_p01["wbc"] = {
        "status": "not_mentioned",
        "raw_quote": "WBC normal",
        "value": None,
        "unit": None,
    }
    sirs_01 = _run_card("sirs", note_s01, s_p01)
    assert sirs_01.answer_bounds is not None and (
        sirs_01.answer_bounds.min,
        sirs_01.answer_bounds.max,
    ) == (0.0, 1.0)
    res_01 = apply_bundle_derivations({"sirs": sirs_01, "bisap": bisap_card})
    assert res_01["bisap"].outcome == "ANSWERED"
    assert any(
        d.field_name == "sirs_criteria_met" and d.derived_value is False
        for d in res_01["bisap"].derived_parameters
    )

    # 3. SIRS PARTIAL [1, 2] -> straddles 2 -> NOT derived!
    note_s12 = "Temp 37.0 C, HR 105 bpm, RR 16/min, WBC normal."
    s_p12 = _blank_params("sirs")
    s_p12["temperature"] = {
        "status": "present",
        "raw_quote": "Temp 37.0 C",
        "value": 37.0,
        "unit": "C",
    }
    s_p12["heart_rate"] = {
        "status": "present",
        "raw_quote": "HR 105 bpm",
        "value": 105.0,
        "unit": "bpm",
    }
    s_p12["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 16/min",
        "value": 16.0,
        "unit": "/min",
    }
    s_p12["wbc"] = {
        "status": "not_mentioned",
        "raw_quote": "WBC normal",
        "value": None,
        "unit": None,
    }
    sirs_12 = _run_card("sirs", note_s12, s_p12)
    assert sirs_12.answer_bounds is not None and (
        sirs_12.answer_bounds.min,
        sirs_12.answer_bounds.max,
    ) == (1.0, 2.0)
    res_12 = apply_bundle_derivations({"sirs": sirs_12, "bisap": bisap_card})
    assert res_12["bisap"].outcome == "PARTIAL"
    assert "sirs_criteria_met" in res_12["bisap"].unmentioned_fields


def test_sbp_gt_160_never_auto_derives_has_bled_hypertension() -> None:
    note = "70yo male. BP 180/100 mmHg on admission."
    map_card = _run_card(
        "map",
        note,
        {
            "sbp": {
                "status": "present",
                "raw_quote": "BP 180/100 mmHg",
                "value": 180.0,
                "unit": "mmHg",
            },
            "dbp": {
                "status": "present",
                "raw_quote": "BP 180/100 mmHg",
                "value": 100.0,
                "unit": "mmHg",
            },
        },
    )
    hb_p = _blank_params("has_bled")
    hb_p["age"] = {"status": "present", "raw_quote": "70yo", "value": 70.0, "unit": "yo"}
    hb_card = _run_card("has_bled", note, hb_p)

    res = apply_bundle_derivations({"map": map_card, "has_bled": hb_card}, patient_note=note)
    assert res["has_bled"].outcome == "PARTIAL"
    assert "hypertension" in res["has_bled"].unmentioned_fields
    assert res["has_bled"].parameter_provenance.get("hypertension") != "derived"
    assert any(
        fl.flag_code == "has_bled_sbp_hypertension_requires_review"
        for fl in res["has_bled"].clinical_flags
    )


def test_anc_helper_segmented_plus_bands_and_missing_bands_partial() -> None:
    r_full = compute_anc_from_wbc_and_neutrophils(
        wbc_10e9_l=10.0, segmented_pct=60.0, bands_pct=5.0
    )
    assert r_full.status == "ANSWERED"
    assert r_full.anc_10e9_l == pytest.approx(6.5)

    r_total = compute_anc_from_wbc_and_neutrophils(wbc_10e9_l=4.0, total_neutrophils_pct=50.0)
    assert r_total.status == "ANSWERED"
    assert r_total.anc_10e9_l == pytest.approx(2.0)

    # Note mentions bands/п/я without extracted bands_pct -> PARTIAL fail-closed
    for note in (
        "WBC 8.0, segs 55%, bands 12%.",
        "Лейкоцити 8.0, с/я 55%, паличкоядерні 12%.",
        "Лейкоциты 8.0, с/я 55%, п/я 12%.",
    ):
        r_part = compute_anc_from_wbc_and_neutrophils(
            wbc_10e9_l=8.0, segmented_pct=55.0, bands_pct=None, patient_note=note
        )
        assert r_part.status == "PARTIAL"
        assert r_part.anc_10e9_l is None
        assert r_part.missing_bands is True


def test_observed_vs_derived_rounding_tolerance_vs_conflict_blocking_and_redaction(
    tmp_path: Path,
) -> None:
    # 80 kg, 180 cm -> derived BMI = 24.6913... vs observed 24.7 -> NO conflict
    conflict_ok, tol_ok = is_observed_vs_derived_conflict(24.7, derive_bmi(80.0, 180.0) or 0.0)
    assert conflict_ok is False
    assert tol_ok == pytest.approx(0.4938, rel=1e-2)

    note = (
        "55yo male, weight 100 kg, height 170 cm. "
        "Slightly suspicious pain. ECG normal. Troponin normal."
    )
    bmi_card = _run_card(
        "bmi",
        note,
        {
            "weight": {
                "status": "present",
                "raw_quote": "weight 100 kg",
                "value": 100.0,
                "unit": "kg",
            },
            "height": {
                "status": "present",
                "raw_quote": "height 170 cm",
                "value": 170.0,
                "unit": "cm",
            },
        },
    )
    heart_p = _blank_params("heart_score")
    heart_p["age"] = {"status": "present", "raw_quote": "55yo", "value": 55.0, "unit": "yo"}
    heart_p["suspicion_history"] = {
        "status": "present",
        "raw_quotes": ["Slightly suspicious pain"],
        "rationale": "slightly",
        "value": "Slightly suspicious",
    }
    heart_p["ecg"] = {
        "status": "present",
        "raw_quotes": ["ECG normal"],
        "rationale": "normal",
        "value": "Normal",
    }
    heart_p["initial_troponin"] = {
        "status": "present",
        "raw_quotes": ["Troponin normal"],
        "rationale": "normal",
        "value": "less than or equal to normal limit",
    }
    heart_card = _run_card("heart_score", note, heart_p)

    # Disagreement: observed BMI 24.7 vs derived 34.6021 -> conflict blocks heart_score.obesity
    conflicted = apply_bundle_derivations(
        {"bmi": bmi_card, "heart_score": heart_card},
        patient_note=note,
        observed_scalars={"bmi": (24.7, "kg/m^2")},
    )
    h_conf = conflicted["heart_score"]
    assert "obesity" in h_conf.unmentioned_fields
    assert len(h_conf.derivation_conflicts) == 1
    assert h_conf.derivation_conflicts[0].observed_value == 24.7
    assert h_conf.derivation_conflicts[0].derived_value == pytest.approx(34.6021, rel=1e-3)
    assert "heart_score.obesity" in h_conf.derivation_conflicts[0].blocked_downstream_fields
    assert "observed_vs_derived" in h_conf.partial_reasons

    # Non-conflicted derivation + --redact-traces redacts source_quotes without leaking PHI
    derived_ok = apply_bundle_derivations(
        {"bmi": bmi_card, "heart_score": heart_card}, patient_note=note
    )
    trace_path = tmp_path / "redacted.jsonl"
    append_trace_jsonl(derived_ok["heart_score"], trace_path, redact_quotes=True)
    raw_line = trace_path.read_text(encoding="utf-8")
    assert "weight 100 kg" not in raw_line
    assert "height 170 cm" not in raw_line
    rec = json.loads(raw_line)
    dp0 = rec["derived_parameters"][0]
    assert dp0["rule_id"] == "derive_heart_obesity_from_bmi"
    assert dp0["derived_from"] == ["bmi"]
    assert all(isinstance(q, dict) and "sha256" in q for q in dp0["source_quotes"])


# ---------------------------------------------------------------------------
# Step 5: Deterministic property-based tests (random.Random(42), 200+ runs)
# ---------------------------------------------------------------------------


def test_derivation_dag_property_based_idempotency_order_invariance_and_speed() -> None:
    rng = random.Random(42)
    note_base = (
        "60yo male, weight 95 kg, height 175 cm. BP 130/80 mmHg. "
        "RR 24 breaths/min. Eyes 3, Verbal 4, Motor 5. "
        "Temp 38.8 C, HR 102 bpm, WBC normal. BUN 30 mg/dL, alert, clear lungs."
    )
    bmi_card = _run_card(
        "bmi",
        note_base,
        {
            "weight": {
                "status": "present",
                "raw_quote": "weight 95 kg",
                "value": 95.0,
                "unit": "kg",
            },
            "height": {
                "status": "present",
                "raw_quote": "height 175 cm",
                "value": 175.0,
                "unit": "cm",
            },
        },
    )
    gcs_card = _run_card(
        "gcs",
        note_base,
        {
            "eye_opening": {"status": "present", "raw_quote": "Eyes 3", "value": "3"},
            "verbal_response": {"status": "present", "raw_quote": "Verbal 4", "value": "4"},
            "motor_response": {"status": "present", "raw_quote": "Motor 5", "value": "5"},
        },
    )
    qsofa_p = _blank_params("qsofa")
    qsofa_p["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 24 breaths/min",
        "value": 24.0,
        "unit": "breaths/min",
    }
    qsofa_p["sbp"] = {
        "status": "present",
        "raw_quote": "BP 130/80 mmHg",
        "value": 130.0,
        "unit": "mmHg",
    }
    qsofa_card = _run_card("qsofa", note_base, qsofa_p)

    sirs_p = _blank_params("sirs")
    sirs_p["temperature"] = {
        "status": "present",
        "raw_quote": "Temp 38.8 C",
        "value": 38.8,
        "unit": "C",
    }
    sirs_p["heart_rate"] = {
        "status": "present",
        "raw_quote": "HR 102 bpm",
        "value": 102.0,
        "unit": "bpm",
    }
    sirs_p["respiratory_rate"] = qsofa_p["respiratory_rate"]
    sirs_p["wbc"] = {
        "status": "not_mentioned",
        "raw_quote": "WBC normal",
        "value": None,
        "unit": None,
    }
    sirs_card = _run_card("sirs", note_base, sirs_p)

    bisap_p = _blank_params("bisap")
    bisap_p["bun"] = {
        "status": "present",
        "raw_quote": "BUN 30 mg/dL",
        "value": 30.0,
        "unit": "mg/dL",
    }
    bisap_p["age"] = {"status": "present", "raw_quote": "60yo", "value": 60.0, "unit": "yo"}
    bisap_card = _run_card("bisap", note_base, bisap_p)

    pool = {
        "bmi": bmi_card,
        "gcs": gcs_card,
        "qsofa": qsofa_card,
        "sirs": sirs_card,
        "bisap": bisap_card,
    }
    orig_spans_snapshot = {
        k: [sp.model_dump() for sp in v.turns[-1].guard_result.verified_spans]
        for k, v in pool.items()
    }

    t0 = time.perf_counter()
    for _ in range(210):
        subset_size = rng.randint(2, len(pool))
        keys = rng.sample(list(pool.keys()), k=subset_size)
        shuffled = list(keys)
        rng.shuffle(shuffled)

        cards_a = {k: pool[k] for k in keys}
        cards_b = {k: pool[k] for k in shuffled}

        out_a = apply_bundle_derivations(cards_a, patient_note=note_base)
        out_b = apply_bundle_derivations(cards_b, patient_note=note_base)
        out_a2 = apply_bundle_derivations(out_a, patient_note=note_base)

        for k in keys:
            # Order invariance + strict idempotency
            assert out_a[k].verdict_sha256() == out_b[k].verdict_sha256()
            assert out_a[k].verdict_sha256() == out_a2[k].verdict_sha256()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_per_call_ms = elapsed_ms / (210 * 3)
    assert avg_per_call_ms < 2.0, f"Derivation DAG too slow: {avg_per_call_ms:.3f} ms/call"

    # Original VerifiedEvidenceSpans must be completely unmutated
    for k, orig in orig_spans_snapshot.items():
        after = [sp.model_dump() for sp in pool[k].turns[-1].guard_result.verified_spans]
        assert after == orig
