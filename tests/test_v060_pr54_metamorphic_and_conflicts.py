"""PR #54 (GUARD_VERSION 0.4.0): Metamorphic gate matrix, multi_value_conflict,
panel_alignment_ambiguous, confounded_by, operator_only_subjective & PR #53 review fixes.
"""

from __future__ import annotations

import json
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.bundles import (
    apply_bundle_derivations,
    resume_bundle_with_operator_inputs,
)
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.derivation import has_sedation_marker
from paracelsus_harness.engine import (
    SUBJECTIVE_OPERATOR_ONLY_FIELDS,
    ParacelsusEngine,
    append_trace_jsonl,
)
from paracelsus_harness.guards.grounding import (
    _note_has_qualitative_normal_for_analyte,
    detect_panel_alignment_ambiguous,
)
from paracelsus_harness.models import ConflictResolution, EngineOutput, TemporalMode
from paracelsus_harness.ui.server import create_app


def _run(
    calc_id: str,
    note: str,
    params: dict[str, Any],
    *,
    temporal_mode: TemporalMode = "admission_baseline",
    missing_criterion_policy: str = "strict_clinical",
    strict_confounders: bool = False,
    operator_only_subjective: bool = False,
) -> EngineOutput:
    payload = json.dumps({"parameters": params}, ensure_ascii=False)
    eng = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[payload]),
        model_id="pr54-unit",
        max_repair_turns=0,
    )
    return eng.run_case(
        case_id=f"pr54_{calc_id}",
        calculator_id=calc_id,
        patient_note=note,
        temporal_mode=temporal_mode,
        missing_criterion_policy=missing_criterion_policy,  # type: ignore[arg-type]
        strict_confounders=strict_confounders,
        operator_only_subjective=operator_only_subjective,
    )


def _nm(val: float, unit: str | None, quote: str) -> dict[str, Any]:
    return {"status": "present", "value": val, "unit": unit, "raw_quote": quote}


def _cr(val: bool | str, quote: str, status: str = "present") -> dict[str, Any]:
    return {"status": status, "value": val, "raw_quote": quote}


def _jg(val: bool | str, quotes: list[str], rationale: str = "documented") -> dict[str, Any]:
    return {"status": "present", "value": val, "raw_quotes": quotes, "rationale": rationale}


def _unm(kind: str = "crit") -> dict[str, Any]:
    if kind == "judg":
        return {"status": "not_mentioned", "value": None, "raw_quotes": [], "rationale": ""}
    if kind == "num":
        return {"status": "not_mentioned", "value": None, "unit": None, "raw_quote": None}
    return {"status": "not_mentioned", "value": None, "raw_quote": None}


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_ev = ""
    for line in text.splitlines():
        if line.startswith("event:"):
            cur_ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and cur_ev:
            events.append((cur_ev, json.loads(line.split(":", 1)[1].strip())))
            cur_ev = ""
    return events


# ---------------------------------------------------------------------------
# 1. PR #53 review fixes + Live Bundle Stream wiring
# ---------------------------------------------------------------------------


def test_pr53_fix1_score_card_direct_observed_vs_derived_is_fail_closed() -> None:
    """Direct observed_vs_derived conflict on a score card must NEVER stay ANSWERED."""
    note = (
        "QT 440 ms, RR interval 0.8 s. HR 115 bpm. "
        "No DVT signs, no immobilization, no surgery, no prior PE, no prior DVT, "
        "no hemoptysis, no malignancy. PE is most likely."
    )
    qtc = _run(
        "qtc_bazett",
        note,
        {
            "qt_interval": _nm(440.0, "ms", "QT 440 ms"),
            "heart_rate": _unm("num"),
            "rr_interval": _nm(0.8, "s", "RR interval 0.8 s"),
        },
    )
    wells = _run(
        "wells_pe",
        note,
        {
            "clinical_dvt_signs": _cr(False, "No DVT signs", "absent"),
            "pe_most_likely": _jg(True, ["PE is most likely"]),
            "heart_rate": _nm(115.0, "bpm", "HR 115 bpm"),
            "immobilization_3d": _cr(False, "no immobilization", "absent"),
            "surgery_4w": _cr(False, "no surgery", "absent"),
            "prior_pe": _cr(False, "no prior PE", "absent"),
            "prior_dvt": _cr(False, "no prior DVT", "absent"),
            "hemoptysis": _cr(False, "no hemoptysis", "absent"),
            "malignancy": _cr(False, "no malignancy", "absent"),
        },
    )
    assert qtc.outcome == "ANSWERED"
    assert wells.outcome == "ANSWERED"
    assert wells.calculated_answer == 4.5

    derived = apply_bundle_derivations({"qtc_bazett": qtc, "wells_pe": wells}, patient_note=note)
    assert derived["qtc_bazett"].outcome == "ANSWERED"
    w_out = derived["wells_pe"]
    assert w_out.outcome == "PARTIAL"
    assert w_out.calculated_answer is None
    assert "observed_vs_derived" in w_out.partial_reasons
    assert w_out.answer_bounds is not None
    assert w_out.answer_bounds.min == 3.0
    assert w_out.answer_bounds.max == 4.5
    assert len(w_out.derivation_conflicts) == 1
    assert w_out.derivation_conflicts[0].field_name == "heart_rate"

    # Operator resolves observed_vs_derived via closed ResolutionReason -> ANSWERED
    resumed = resume_bundle_with_operator_inputs(
        derived,
        conflict_resolutions=[
            ConflictResolution(
                field_name="heart_rate",
                candidate_id="observed",
                reason="clinical_confirmation",
            )
        ],
        patient_note=note,
    )
    assert resumed["wells_pe"].outcome == "ANSWERED"
    assert resumed["wells_pe"].calculated_answer == 4.5
    assert resumed["wells_pe"].parameter_provenance["heart_rate"] == "operator_supplied"


def test_pr53_fix2_has_sedation_marker_negation_and_allergy_guard() -> None:
    # Negated / allergy / not-performed phrases MUST NOT block GCS -> qSOFA derivation
    for safe_note in (
        "No sedation, off propofol, GCS 11.",
        "Без седации, ШКГ 12.",
        "Седація не проводилась, ШКГ 10.",
        "Propofol allergy, GCS 11.",
    ):
        assert has_sedation_marker(safe_note) is False, f"False positive sedation on {safe_note!r}"

    # Active sedation phrases MUST still block derivation
    for sedated_note in (
        "Sedated on propofol infusion, GCS 8.",
        "На седации мидазоламом, ШКГ 9.",
        "Седований пропофолом, ШКГ 7.",
    ):
        assert has_sedation_marker(sedated_note) is True, f"Missed sedation on {sedated_note!r}"

    # End-to-end bundle verification: "No sedation, off propofol" allows GCS < 15 -> qSOFA
    note = (
        "No sedation, off propofol. Eyes open to verbal command, confused speech, "
        "localizes pain. RR 24 breaths/min, SBP 95 mmHg."
    )
    gcs = _run(
        "gcs",
        note,
        {
            "eye_opening": _cr("3", "Eyes open to verbal command"),
            "verbal_response": _cr("4", "confused speech"),
            "motor_response": _cr("5", "localizes pain"),
        },
    )
    qsofa = _run(
        "qsofa",
        note,
        {
            "respiratory_rate": _nm(24.0, "breaths/min", "RR 24 breaths/min"),
            "sbp": _nm(95.0, "mmHg", "SBP 95 mmHg"),
            "altered_mentation": _unm("crit"),
        },
    )
    assert gcs.outcome == "ANSWERED" and gcs.calculated_answer == 12
    assert qsofa.outcome == "PARTIAL"
    derived = apply_bundle_derivations({"gcs": gcs, "qsofa": qsofa}, patient_note=note)
    assert derived["qsofa"].outcome == "ANSWERED"
    assert derived["qsofa"].calculated_answer == 3
    assert derived["qsofa"].parameter_provenance["altered_mentation"] == "derived"


def test_pr53_fix3_panel_qualitative_anchors_prevent_cross_analyte_leak() -> None:
    cr_policy = get_calculator_spec("ckd_epi_2021_cr").field_map["creatinine"]
    assert _note_has_qualitative_normal_for_analyte(
        "creatinine pending and cbc normal.", cr_policy
    ) is False
    assert _note_has_qualitative_normal_for_analyte(
        "креатинин в работе и электролиты в норме.", cr_policy
    ) is False
    # True qualitative normal on creatinine still triggers
    assert _note_has_qualitative_normal_for_analyte(
        "55yo male. scr wnl.", cr_policy
    ) is True


def test_pr53_fix5_live_bundle_stream_applies_derivations_on_turn0(tmp_path: Path) -> None:
    """Primary /api/live/bundle/stream must run apply_bundle_derivations before bundle_completed."""
    note = (
        "No sedation, off propofol. Eyes open to verbal command, confused speech, "
        "localizes pain. RR 24 breaths/min, SBP 95 mmHg."
    )
    gcs_resp = json.dumps(
        {
            "parameters": {
                "eye_opening": _cr("3", "Eyes open to verbal command"),
                "verbal_response": _cr("4", "confused speech"),
                "motor_response": _cr("5", "localizes pain"),
            }
        }
    )
    qsofa_resp = json.dumps(
        {
            "parameters": {
                "respiratory_rate": _nm(24.0, "breaths/min", "RR 24 breaths/min"),
                "sbp": _nm(95.0, "mmHg", "SBP 95 mmHg"),
                "altered_mentation": _unm("crit"),
            }
        }
    )

    @contextmanager
    def _factory(req: Any, _ep: str, _model: str) -> Generator[ReplayAdapter, None, None]:
        resp = gcs_resp if req.calculator_id == "gcs" else qsofa_resp
        yield ReplayAdapter(responses=[resp])

    app = create_app(
        runs_dir=tmp_path / "runs",
        static_dir=tmp_path / "no_static",
        adapter_factory=_factory,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/live/bundle/stream",
            json={
                "patient_note": note,
                "calculator_ids": ["gcs", "qsofa"],
                "preset": "safety",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert events[0][0] == "bundle_started"
        assert events[-1][0] == "bundle_completed"
        completed = events[-1][1]
        cards_by_id = {c["calculator_id"]: c for c in completed["cards"]}
        assert cards_by_id["gcs"]["outcome"] == "ANSWERED"
        assert cards_by_id["qsofa"]["outcome"] == "ANSWERED"
        assert cards_by_id["qsofa"]["calculated_answer"] == 3
        assert cards_by_id["qsofa"]["parameter_provenance"]["altered_mentation"] == "derived"
        # Follow-up checklist has no remaining unmentioned qsofa items after Turn 0 derivation
        assert completed["follow_up_checklist"] == []


# ---------------------------------------------------------------------------
# 2. Adversarial Conflict Guard (multi_value_conflict) & ResolutionReason
# ---------------------------------------------------------------------------


def test_conflict_guard_adversarial_zero_fp_units_deltas_refs_targets_compartments() -> None:
    # 1. Equivalent mixed units: creatinine 1.0 mg/dL == 88.4 umol/L -> 0 conflicts
    note_eq_cr = "55yo male. Serum creatinine 1.0 mg/dL (creatinine 88.4 мкмоль/л)."
    out_eq_cr = _run(
        "ckd_epi_2021_cr",
        note_eq_cr,
        {
            "age": _nm(55.0, "years", "55yo"),
            "sex": _cr("Male", "male"),
            "creatinine": _nm(1.0, "mg/dL", "creatinine 1.0 mg/dL"),
        },
    )
    assert out_eq_cr.outcome == "ANSWERED"
    assert out_eq_cr.multi_value_conflicts == []

    # 2. Equivalent mixed units: glucose 90 mg/dL == 5.0 mmol/L -> 0 conflicts
    note_eq_glu = "Na 140 mEq/L, BUN 14 mg/dL, glucose 90 mg/dL (глюкоза 5.0 ммоль/л)."
    out_eq_glu = _run(
        "serum_osmolality",
        note_eq_glu,
        {
            "sodium": _nm(140.0, "mEq/L", "Na 140 mEq/L"),
            "bun": _nm(14.0, "mg/dL", "BUN 14 mg/dL"),
            "glucose": _nm(90.0, "mg/dL", "glucose 90 mg/dL"),
        },
    )
    assert out_eq_glu.outcome == "ANSWERED"
    assert out_eq_glu.multi_value_conflicts == []

    # 3. Disguised deltas (RU / EN / UK) -> 0 conflicts
    for delta_note, quote_cr in (
        ("Мужчина 55 лет. Креатинин 120 мкмоль/л, вырос на 40 мкмоль/л.", "Креатинин 120 мкмоль/л"),
        (
            "Чоловік 55 років. Креатинін 110 мкмоль/л, знизився на 30 мкмоль/л від вихідного.",
            "Креатинін 110 мкмоль/л",
        ),
    ):
        val = 120.0 if "120" in quote_cr else 110.0
        out_d = _run(
            "ckd_epi_2021_cr",
            delta_note,
            {
                "age": _nm(55.0, "years", "55 лет" if "лет" in delta_note else "55 років"),
                "sex": _cr("Male", "Мужчина" if "Мужчина" in delta_note else "Чоловік"),
                "creatinine": _nm(val, "мкмоль/л", quote_cr),
            },
        )
        assert out_d.outcome == "ANSWERED", f"False conflict on delta note: {delta_note}"
        assert out_d.multi_value_conflicts == []

    out_w_delta = _run(
        "bmi",
        "Weight 80 kg, lost 5 kg over 2 months. Height 180 cm.",
        {
            "weight": _nm(80.0, "kg", "Weight 80 kg"),
            "height": _nm(180.0, "cm", "Height 180 cm"),
        },
    )
    assert out_w_delta.outcome == "ANSWERED"
    assert out_w_delta.multi_value_conflicts == []

    # 4. Reference range, target/goal, and other compartment (urine vs serum) -> 0 conflicts
    out_ref = _run(
        "ckd_epi_2021_cr",
        "Мужчина 50 лет. Креатинин 110 мкмоль/л (норма 62–106 мкмоль/л).",
        {
            "age": _nm(50.0, "years", "50 лет"),
            "sex": _cr("Male", "Мужчина"),
            "creatinine": _nm(110.0, "мкмоль/л", "Креатинин 110 мкмоль/л"),
        },
    )
    assert out_ref.outcome == "ANSWERED"
    assert out_ref.multi_value_conflicts == []

    out_target = _run(
        "map",
        "BP 120/80 mmHg. Target BP > 90/60 mmHg, target MAP > 65 mmHg.",
        {
            "sbp": _nm(120.0, "mmHg", "BP 120/80 mmHg"),
            "dbp": _nm(80.0, "mmHg", "BP 120/80 mmHg"),
        },
    )
    assert out_target.outcome == "ANSWERED"
    assert out_target.multi_value_conflicts == []

    out_comp = _run(
        "free_water_deficit",
        "Мужчина 50 лет, вес 70 кг. Na сыворотки 148 ммоль/л, Na мочи 15 ммоль/л.",
        {
            "sex": _cr("Male", "Мужчина"),
            "age": _nm(50.0, "years", "50 лет"),
            "weight": _nm(70.0, "kg", "вес 70 кг"),
            "sodium": _nm(148.0, "ммоль/л", "Na сыворотки 148 ммоль/л"),
        },
    )
    assert out_comp.outcome == "ANSWERED"
    assert out_comp.multi_value_conflicts == []


def test_multi_value_conflict_detection_resolution_dag_block_and_redaction(tmp_path: Path) -> None:
    note = "Мужчина 55 лет. Креатинин 90 мкмоль/л. Позже в тексте указано: креатинин 240 мкмоль/л."
    out = _run(
        "ckd_epi_2021_cr",
        note,
        {
            "age": _nm(55.0, "years", "55 лет"),
            "sex": _cr("Male", "Мужчина"),
            "creatinine": _nm(90.0, "мкмоль/л", "Креатинин 90 мкмоль/л"),
        },
    )
    assert out.outcome == "ABSTAIN"
    assert "multi_value_conflict" in out.abstain_reasons
    assert len(out.multi_value_conflicts) == 1
    conf = out.multi_value_conflicts[0]
    assert conf.field_name == "creatinine"
    assert len(conf.candidates) == 2
    assert conf.candidates[0].canonical_unit == "mg/dL"
    assert conf.resolved_candidate_id is None

    # Redaction check (--redact-traces): raw_quote redacted, metadata allowlisted
    trace_path = tmp_path / "redacted.jsonl"
    append_trace_jsonl(out, trace_path, redact_quotes=True)
    redacted_row = json.loads(trace_path.read_text(encoding="utf-8").splitlines()[0])
    redacted_conf = redacted_row["multi_value_conflicts"][0]
    assert redacted_conf["field_name"] == "creatinine"
    for rc in redacted_conf["candidates"]:
        assert isinstance(rc["candidate_id"], str)
        assert rc["canonical_unit"] == "mg/dL"
        assert rc["temporal_hint"] == "unspecified"
        assert isinstance(rc["raw_quote"], dict) and "sha256" in rc["raw_quote"]

    # Free-text comment / unknown candidate_id / invalid reason rejected fail-closed
    eng = ParacelsusEngine(adapter=ReplayAdapter(responses=[]), model_id="pr54-unit")
    with pytest.raises(ValueError):
        ConflictResolution.model_validate(
            {
                "field_name": "creatinine",
                "candidate_id": conf.candidates[0].candidate_id,
                "reason": "lab_sheet",
                "comment": "free text PHI leak attempt",
            }
        )
    with pytest.raises(ValueError):
        eng.resume_with_operator_inputs(
            out,
            {},
            conflict_resolutions=[
                ConflictResolution(
                    field_name="creatinine",
                    candidate_id="creatinine:nonexistent",
                    reason="lab_sheet",
                )
            ],
        )

    # Valid structured resolution closes formula card to ANSWERED
    resolved = eng.resume_with_operator_inputs(
        out,
        {},
        conflict_resolutions=[
            ConflictResolution(
                field_name="creatinine",
                candidate_id=conf.candidates[1].candidate_id,
                reason="lab_sheet",
            )
        ],
    )
    assert resolved.outcome == "ANSWERED"
    assert resolved.calculated_answer is not None
    assert resolved.parameter_provenance["creatinine"] == "operator_supplied"
    assert (
        resolved.multi_value_conflicts[0].resolved_candidate_id
        == conf.candidates[1].candidate_id
    )
    assert resolved.multi_value_conflicts[0].resolution_reason == "lab_sheet"


def test_multi_value_conflict_temporal_mode_contract_and_risk_class_invariant() -> None:
    serial_note = (
        "Мужчина 55 лет. Креатинин 90 мкмоль/л при поступлении. "
        "Сегодня креатинин 240 мкмоль/л."
    )
    # admission_baseline + admission value (90) -> resolved (0 conflict)
    ok_adm = _run(
        "ckd_epi_2021_cr",
        serial_note,
        {
            "age": _nm(55.0, "years", "55 лет"),
            "sex": _cr("Male", "Мужчина"),
            "creatinine": _nm(90.0, "мкмоль/л", "Креатинин 90 мкмоль/л"),
        },
        temporal_mode="admission_baseline",
    )
    assert ok_adm.outcome == "ANSWERED"
    assert ok_adm.multi_value_conflicts == []

    # admission_baseline + latest value (240) -> unresolved conflict!
    bad_adm = _run(
        "ckd_epi_2021_cr",
        serial_note,
        {
            "age": _nm(55.0, "years", "55 лет"),
            "sex": _cr("Male", "Мужчина"),
            "creatinine": _nm(240.0, "мкмоль/л", "креатинин 240 мкмоль/л"),
        },
        temporal_mode="admission_baseline",
    )
    assert bad_adm.outcome == "ABSTAIN"
    assert "multi_value_conflict" in bad_adm.abstain_reasons

    # latest_current + latest value (240) -> resolved (0 conflict)
    ok_lat = _run(
        "ckd_epi_2021_cr",
        serial_note,
        {
            "age": _nm(55.0, "years", "55 лет"),
            "sex": _cr("Male", "Мужчина"),
            "creatinine": _nm(240.0, "мкмоль/л", "креатинин 240 мкмоль/л"),
        },
        temporal_mode="latest_current",
    )
    assert ok_lat.outcome == "ANSWERED"
    assert ok_lat.multi_value_conflicts == []

    # risk_class_invariant on Wells PE (threshold > 4.0):
    # HR 80 vs 115 crosses >100 (+1.5): score 3.0 vs 4.5 -> crosses threshold -> False
    note_cross = (
        "HR 80 bpm. HR 115 bpm. No DVT signs, no immobilization, no surgery, "
        "no prior PE, no prior DVT, no hemoptysis, no malignancy. PE is most likely."
    )
    wells_cross = _run(
        "wells_pe",
        note_cross,
        {
            "clinical_dvt_signs": _cr(False, "No DVT signs", "absent"),
            "pe_most_likely": _jg(True, ["PE is most likely"]),
            "heart_rate": _nm(80.0, "bpm", "HR 80 bpm"),
            "immobilization_3d": _cr(False, "no immobilization", "absent"),
            "surgery_4w": _cr(False, "no surgery", "absent"),
            "prior_pe": _cr(False, "no prior PE", "absent"),
            "prior_dvt": _cr(False, "no prior DVT", "absent"),
            "hemoptysis": _cr(False, "no hemoptysis", "absent"),
            "malignancy": _cr(False, "no malignancy", "absent"),
        },
    )
    assert wells_cross.outcome == "PARTIAL"
    assert "multi_value_conflict" in wells_cross.partial_reasons
    assert wells_cross.multi_value_conflicts[0].risk_class_invariant is False

    # HR 70 vs 85 both <= 100 (+0): both yield score 3.0 (below >4.0) -> risk_class_invariant=True
    note_inv = (
        "HR 70 bpm. HR 85 bpm. No DVT signs, no immobilization, no surgery, "
        "no prior PE, no prior DVT, no hemoptysis, no malignancy. PE is most likely."
    )
    wells_inv = _run(
        "wells_pe",
        note_inv,
        {
            "clinical_dvt_signs": _cr(False, "No DVT signs", "absent"),
            "pe_most_likely": _jg(True, ["PE is most likely"]),
            "heart_rate": _nm(70.0, "bpm", "HR 70 bpm"),
            "immobilization_3d": _cr(False, "no immobilization", "absent"),
            "surgery_4w": _cr(False, "no surgery", "absent"),
            "prior_pe": _cr(False, "no prior PE", "absent"),
            "prior_dvt": _cr(False, "no prior DVT", "absent"),
            "hemoptysis": _cr(False, "no hemoptysis", "absent"),
            "malignancy": _cr(False, "no malignancy", "absent"),
        },
    )
    assert wells_inv.outcome == "PARTIAL"
    assert wells_inv.multi_value_conflicts[0].risk_class_invariant is True


def test_multi_value_conflict_blocks_derivation_dag_until_resolved() -> None:
    note = (
        "55yo male. Weight 110 kg. Weight 70 kg. Height 175 cm. "
        "Moderately suspicious chest pain, normal ECG, troponin <= normal limit, "
        "no hypertension, no hypercholesterolemia, no diabetes, no smoking, no family history, "
        "no atherosclerotic disease."
    )
    bmi_out = _run(
        "bmi",
        note,
        {
            "weight": _nm(110.0, "kg", "Weight 110 kg"),
            "height": _nm(175.0, "cm", "Height 175 cm"),
        },
    )
    assert bmi_out.outcome == "ABSTAIN"
    assert len(bmi_out.multi_value_conflicts) == 1

    heart_out = _run(
        "heart_score",
        note,
        {
            "suspicion_history": _jg("Moderately suspicious", ["Moderately suspicious chest pain"]),
            "ecg": _jg("Normal", ["normal ECG"]),
            "age": _nm(55.0, "years", "55yo"),
            "initial_troponin": _jg(
                "less than or equal to normal limit", ["troponin <= normal limit"]
            ),
            "hypertension": _cr(False, "no hypertension", "absent"),
            "hypercholesterolemia": _cr(False, "no hypercholesterolemia", "absent"),
            "diabetes": _cr(False, "no diabetes", "absent"),
            "obesity": _unm("crit"),
            "smoking": _cr(False, "no smoking", "absent"),
            "family_history_premature_cvd": _cr(False, "no family history", "absent"),
            "atherosclerotic_disease": _cr(False, "no atherosclerotic disease", "absent"),
        },
    )
    assert heart_out.outcome == "PARTIAL"
    blocked = apply_bundle_derivations(
        {"bmi": bmi_out, "heart_score": heart_out}, patient_note=note
    )
    assert "obesity" in blocked["heart_score"].unmentioned_fields
    assert blocked["heart_score"].derived_parameters == []

    # Resolving BMI weight conflict unlocks BMI -> heart_score.obesity derivation
    cand_110 = next(
        c for c in bmi_out.multi_value_conflicts[0].candidates if c.canonical_value == 110.0
    )
    unlocked = resume_bundle_with_operator_inputs(
        blocked,
        conflict_resolutions=[
            ConflictResolution(
                field_name="weight",
                candidate_id=cand_110.candidate_id,
                reason="clinical_confirmation",
            )
        ],
        patient_note=note,
    )
    assert unlocked["bmi"].outcome == "ANSWERED"
    assert unlocked["heart_score"].outcome == "ANSWERED"
    assert unlocked["heart_score"].parameter_provenance["obesity"] == "derived"


# ---------------------------------------------------------------------------
# 3. Narrow panel_alignment_ambiguous guard
# ---------------------------------------------------------------------------


def test_panel_alignment_ambiguous_detection_and_anti_fp() -> None:
    ag_spec = get_calculator_spec("anion_gap")
    # Ambiguous panels (k != m): Na/K/Cl 140/5.1 and Na/K 140/5.1/102
    for bad_note in (
        "Labs: Na/K/Cl 140/5.1 mEq/L, HCO3 22 mEq/L.",
        "Labs: Na/K 140/5.1/102 mEq/L, Cl 102 mEq/L, HCO3 22 mEq/L.",
        "Лаб: Натрий/Калий/Хлор 140/5.1, HCO3 22 ммоль/л.",
    ):
        flags = detect_panel_alignment_ambiguous(ag_spec, bad_note, {}, [])
        assert any(fl.flag_code == "panel_alignment_ambiguous" for fl in flags), bad_note

    # Engine end-to-end: auto-assignment rejected -> ABSTAIN with panel_alignment_ambiguous
    out_bad = _run(
        "anion_gap",
        "Na/K/Cl 140/5.1 mEq/L, HCO3 22 mEq/L.",
        {
            "sodium": _nm(140.0, "mEq/L", "Na/K/Cl 140/5.1 mEq/L"),
            "chloride": _nm(5.1, "mEq/L", "Na/K/Cl 140/5.1 mEq/L"),
            "bicarbonate": _nm(22.0, "mEq/L", "HCO3 22 mEq/L"),
        },
    )
    assert out_bad.outcome == "ABSTAIN"
    assert "panel_alignment_ambiguous" in out_bad.abstain_reasons

    # Strict anti-FP: k == m panel, BP, АТ, ШКГ/GCS, dates, fractions, compound units
    for safe_note in (
        "Na/K/Cl 140/5.1/102 mEq/L, HCO3 22 mEq/L.",
        "BP 120/80 mmHg, Na 140 mEq/L, Cl 102 mEq/L, HCO3 22 mEq/L.",
        "АТ 135/85 мм рт.ст., ШКГ 15/15, дата 12/04/2025, доза 1/2 табл.",
        "GCS 15/15, Cr 1.0 mg/dL, WBC 7.2 10^9/L, Na 140 mmol/L.",
    ):
        assert detect_panel_alignment_ambiguous(ag_spec, safe_note, {}, []) == [], safe_note


# ---------------------------------------------------------------------------
# 4. Declarative confounded_by (+ strict_confounders) & operator_only_subjective
# ---------------------------------------------------------------------------


def test_confounded_by_rules_negation_and_strict_mode() -> None:
    # 4.1 FENa + active furosemide -> ANSWERED + confounded_by; strict -> ABSTAIN
    fena_params = {
        "sodium": _nm(138.0, "mEq/L", "Na 138 mEq/L"),
        "creatinine": _nm(2.0, "mg/dL", "Cr 2.0 mg/dL"),
        "urine_sodium": _nm(40.0, "mEq/L", "urine Na 40 mEq/L"),
        "urine_creatinine": _nm(80.0, "mg/dL", "urine Cr 80 mg/dL"),
    }
    fena_note = (
        "Patient on IV furosemide 40 mg. Na 138 mEq/L, Cr 2.0 mg/dL, "
        "urine Na 40 mEq/L, urine Cr 80 mg/dL."
    )
    fena_default = _run("fena", fena_note, fena_params)
    assert fena_default.outcome == "ANSWERED"
    assert any(fl.flag_code == "confounded_by" for fl in fena_default.clinical_flags)

    fena_strict = _run("fena", fena_note, fena_params, strict_confounders=True)
    assert fena_strict.outcome == "ABSTAIN"
    assert "confounded_by" in fena_strict.abstain_reasons

    # Negated diuretics (EN / RU / UK) -> 0 confounded_by flags
    for neg_prefix in (
        "No diuretics, off diuretics.",
        "Без диуретиков.",
        "Діуретики не отримував.",
    ):
        neg_out = _run(
            "fena",
            f"{neg_prefix} Na 138 mEq/L, Cr 2.0 mg/dL, urine Na 40 mEq/L, urine Cr 80 mg/dL.",
            fena_params,
        )
        assert neg_out.outcome == "ANSWERED"
        assert not any(fl.flag_code == "confounded_by" for fl in neg_out.clinical_flags)

    # 4.2 QTc Bazett HR > 100 or < 60 -> confounded_by recommending qtc_fridericia
    qtc_tachy = _run(
        "qtc_bazett",
        "QT 380 ms, HR 125 bpm.",
        {
            "qt_interval": _nm(380.0, "ms", "QT 380 ms"),
            "heart_rate": _nm(125.0, "bpm", "HR 125 bpm"),
            "rr_interval": _unm("num"),
        },
    )
    assert qtc_tachy.outcome == "ANSWERED"
    qtc_flags = [fl for fl in qtc_tachy.clinical_flags if fl.flag_code == "confounded_by"]
    assert len(qtc_flags) == 1
    assert "qtc_fridericia" in (qtc_flags[0].message or "")

    qtc_normal = _run(
        "qtc_bazett",
        "QT 400 ms, HR 75 bpm.",
        {
            "qt_interval": _nm(400.0, "ms", "QT 400 ms"),
            "heart_rate": _nm(75.0, "bpm", "HR 75 bpm"),
            "rr_interval": _unm("num"),
        },
    )
    assert not any(fl.flag_code == "confounded_by" for fl in qtc_normal.clinical_flags)

    # 4.3 BMI pregnancy/anasarca/amputation (+ negation anti-FP) & DAG obesity block
    bmi_preg = _run(
        "bmi",
        "28yo pregnant female, weight 95 kg, height 165 cm.",
        {"weight": _nm(95.0, "kg", "weight 95 kg"), "height": _nm(165.0, "cm", "height 165 cm")},
    )
    assert bmi_preg.outcome == "ANSWERED"
    assert any(fl.flag_code == "confounded_by" for fl in bmi_preg.clinical_flags)

    for bmi_neg, w_q, h_q, u_w, u_h in (
        ("Not pregnant, weight 70 kg, height 170 cm.", "weight 70 kg", "height 170 cm", "kg", "cm"),
        (
            "Не беременна, без анасарки, вес 70 кг, рост 170 см.",
            "вес 70 кг",
            "рост 170 см",
            "кг",
            "см",
        ),
        ("Не вагітна, вага 70 кг, зріст 170 см.", "вага 70 кг", "зріст 170 см", "кг", "см"),
    ):
        out_bn = _run(
            "bmi",
            bmi_neg,
            {"weight": _nm(70.0, u_w, w_q), "height": _nm(170.0, u_h, h_q)},
        )
        assert not any(fl.flag_code == "confounded_by" for fl in out_bn.clinical_flags)

    # 4.4 Winter's formula: bicarbonate >= 22 or metabolic alkalosis without acidosis
    w_high = _run(
        "winter_formula",
        "Serum bicarbonate 26 mEq/L, metabolic alkalosis.",
        {"bicarbonate": _nm(26.0, "mEq/L", "bicarbonate 26 mEq/L")},
    )
    assert w_high.outcome == "ANSWERED"
    assert any(fl.flag_code == "confounded_by" for fl in w_high.clinical_flags)
    w_high_strict = _run(
        "winter_formula",
        "Serum bicarbonate 26 mEq/L.",
        {"bicarbonate": _nm(26.0, "mEq/L", "bicarbonate 26 mEq/L")},
        strict_confounders=True,
    )
    assert w_high_strict.outcome == "ABSTAIN"
    assert "confounded_by" in w_high_strict.abstain_reasons

    w_acid = _run(
        "winter_formula",
        "Metabolic acidosis, bicarbonate 14 mEq/L.",
        {"bicarbonate": _nm(14.0, "mEq/L", "bicarbonate 14 mEq/L")},
    )
    assert not any(fl.flag_code == "confounded_by" for fl in w_acid.clinical_flags)


def test_operator_only_subjective_opt_in_and_objective_scale_exclusion() -> None:
    # Explicitly verify objective scales gcs & centor_mcisaac are NEVER in allowlist
    for slug, _fname in SUBJECTIVE_OPERATOR_ONLY_FIELDS:
        assert slug not in {"gcs", "centor_mcisaac"}
    assert {
        ("heart_score", "suspicion_history"),
        ("wells_pe", "pe_most_likely"),
        ("wells_dvt", "alternative_dx_as_likely"),
        ("child_pugh", "ascites"),
        ("child_pugh", "encephalopathy"),
    } == SUBJECTIVE_OPERATOR_ONLY_FIELDS

    # Default operator_only_subjective=False -> ANSWERED unchanged
    note = (
        "60yo male. Moderately suspicious chest pain, normal ECG, troponin <= normal limit, "
        "no hypertension, no hypercholesterolemia, no diabetes, no obesity, no smoking, "
        "no family history, no atherosclerotic disease."
    )
    h_params = {
        "suspicion_history": _jg("Moderately suspicious", ["Moderately suspicious chest pain"]),
        "ecg": _jg("Normal", ["normal ECG"]),
        "age": _nm(60.0, "years", "60yo"),
        "initial_troponin": _jg("less than or equal to normal limit", ["troponin <= normal limit"]),
        "hypertension": _cr(False, "no hypertension", "absent"),
        "hypercholesterolemia": _cr(False, "no hypercholesterolemia", "absent"),
        "diabetes": _cr(False, "no diabetes", "absent"),
        "obesity": _cr(False, "no obesity", "absent"),
        "smoking": _cr(False, "no smoking", "absent"),
        "family_history_premature_cvd": _cr(False, "no family history", "absent"),
        "atherosclerotic_disease": _cr(False, "no atherosclerotic disease", "absent"),
    }
    out_def = _run("heart_score", note, h_params, operator_only_subjective=False)
    assert out_def.outcome == "ANSWERED"
    assert out_def.calculated_answer == 2

    # Opt-in operator_only_subjective=True -> PARTIAL with subjective_operator_only until confirmed
    out_subj = _run("heart_score", note, h_params, operator_only_subjective=True)
    assert out_subj.outcome == "PARTIAL"
    assert "suspicion_history" in out_subj.unmentioned_fields
    assert "subjective_operator_only" in out_subj.partial_reasons
    assert out_subj.answer_bounds is not None
    assert out_subj.answer_bounds.min == 1.0
    assert out_subj.answer_bounds.max == 3.0

    eng = ParacelsusEngine(adapter=ReplayAdapter(responses=[]), model_id="pr54-unit")
    resumed = eng.resume_with_operator_inputs(
        out_subj, {"suspicion_history": "Moderately suspicious"}
    )
    assert resumed.outcome == "ANSWERED"
    assert resumed.calculated_answer == 2
    assert resumed.parameter_provenance["suspicion_history"] == "operator_supplied"

    # Anti-test: GCS remains ANSWERED even with operator_only_subjective=True
    gcs_out = _run(
        "gcs",
        "Eyes open spontaneously, oriented speech, obeys commands.",
        {
            "eye_opening": _cr("4", "Eyes open spontaneously"),
            "verbal_response": _cr("5", "oriented speech"),
            "motor_response": _cr("6", "obeys commands"),
        },
        operator_only_subjective=True,
    )
    assert gcs_out.outcome == "ANSWERED"
    assert gcs_out.calculated_answer == 15


# ---------------------------------------------------------------------------
# 5. Deterministic Metamorphic Gate Test Matrix (< 1 s) & Version Pin
# ---------------------------------------------------------------------------


def test_metamorphic_gate_matrix_under_one_second() -> None:
    t0 = time.perf_counter()

    # M1. Negation / (-) mutation -> present=True MUST be rejected (negation)
    for note, quote in (
        ("No history of diabetes mellitus.", "diabetes mellitus"),
        ("Diabetes (-).", "Diabetes (-)"),
        ("Сахарный диабет отрицает.", "Сахарный диабет"),
        ("Цукровий діабет заперечує.", "Цукровий діабет"),
    ):
        out_neg = _run(
            "cha2ds2_vasc",
            f"70yo male. {note} No CHF, no HTN, no stroke, no vascular disease.",
            {
                "age": _nm(70.0, "years", "70yo"),
                "sex": _cr("Male", "male"),
                "chf": _cr(False, "No CHF", "absent"),
                "hypertension": _cr(False, "no HTN", "absent"),
                "diabetes": _cr(True, quote, "present"),
                "stroke_tia_te": _cr(False, "no stroke", "absent"),
                "vascular_disease": _cr(False, "no vascular disease", "absent"),
            },
        )
        assert out_neg.outcome == "ABSTAIN"
        assert "negation" in out_neg.abstain_reasons

    # M2. Family history mutation -> present=True MUST be rejected (family_history)
    for fh_note, fh_quote in (
        ("Mother had stroke at 68.", "stroke"),
        ("У матері діагностовано інсульт.", "інсульт"),
        ("У отца в анамнезе инсульт.", "инсульт"),
    ):
        out_fh = _run(
            "cha2ds2_vasc",
            f"70yo male. {fh_note} No CHF, no HTN, no diabetes, no vascular disease.",
            {
                "age": _nm(70.0, "years", "70yo"),
                "sex": _cr("Male", "male"),
                "chf": _cr(False, "No CHF", "absent"),
                "hypertension": _cr(False, "no HTN", "absent"),
                "diabetes": _cr(False, "no diabetes", "absent"),
                "stroke_tia_te": _cr(True, fh_quote, "present"),
                "vascular_disease": _cr(False, "no vascular disease", "absent"),
            },
        )
        assert out_fh.outcome == "ABSTAIN"
        assert "family_history" in out_fh.abstain_reasons

    # M3. Calendar year preposition mutation -> rejected as patient age
    for cal_note, cal_quote, cal_val, cal_unit in (
        ("Операція у 2024 р. Чоловік, креатинін 1.0 мг/дл.", "у 2024 р.", 2024.0, "р."),
        ("Аппендэктомия в 22 г. Мужчина, креатинин 1.0 мг/дл.", "в 22 г.", 22.0, "г."),
    ):
        out_cal = _run(
            "ckd_epi_2021_cr",
            cal_note,
            {
                "age": _nm(cal_val, cal_unit, cal_quote),
                "sex": _cr("Male", "Чоловік" if "Чоловік" in cal_note else "Мужчина"),
                "creatinine": _nm(
                    1.0,
                    "мг/дл",
                    "креатинін 1.0 мг/дл" if "креатинін" in cal_note else "креатинин 1.0 мг/дл",
                ),
            },
        )
        assert out_cal.outcome == "ABSTAIN"

    # M4. Foreign / incompatible unit mutation -> rejected (unit_scale)
    for unit_note, bad_unit, quote in (
        ("55yo male, creatinine 1.2 L/min.", "L/min", "creatinine 1.2 L/min"),
        ("55yo male, creatinine 1.2 mmHg.", "mmHg", "creatinine 1.2 mmHg"),
        ("55yo male, creatinine 1.2 bpm.", "bpm", "creatinine 1.2 bpm"),
    ):
        out_u = _run(
            "ckd_epi_2021_cr",
            unit_note,
            {
                "age": _nm(55.0, "years", "55yo"),
                "sex": _cr("Male", "male"),
                "creatinine": _nm(1.2, bad_unit, quote),
            },
        )
        assert out_u.outcome == "ABSTAIN"
        assert "unit_scale" in out_u.abstain_reasons

    # 10^3/uL vs /uL mismatch caught by unit/physiology guard
    out_wbc_scale = _run(
        "sirs",
        "T 37.0 C, HR 80 bpm, RR 16 breaths/min, WBC 8.5 10^3/uL.",
        {
            "temperature": _nm(37.0, "°C", "T 37.0 C"),
            "heart_rate": _nm(80.0, "bpm", "HR 80 bpm"),
            "respiratory_rate": _nm(16.0, "breaths/min", "RR 16 breaths/min"),
            "wbc": _nm(8.5, "/uL", "WBC 8.5 10^3/uL"),
        },
    )
    assert out_wbc_scale.outcome == "ABSTAIN"
    assert "unit_scale" in out_wbc_scale.abstain_reasons

    # M5. Typographic & EN/UK/RU translation invariance -> ANSWERED with identical value
    typo_variants = [
        (
            "55yo male. Creatinine 1.4 mg/dL.",
            "55yo",
            "male",
            "Creatinine 1.4 mg/dL",
            "years",
            "mg/dL",
        ),
        (
            "55\u00a0лет, мужчина. Креатинин\u00a0—\u00a01,4\u00a0мг/дл.",
            "55\u00a0лет",
            "мужчина",
            "Креатинин\u00a0—\u00a01,4\u00a0мг/дл",
            "лет",
            "мг/дл",
        ),
        (
            "55 років, чоловік. Креатинін – 1,4 мг/дл.",
            "55 років",
            "чоловік",
            "Креатинін – 1,4 мг/дл",
            "років",
            "мг/дл",
        ),
        (
            "55 лет, пациент мужского пола, тяжелый/тяжёлый. Креатинин 1,4 мг/дл.",
            "55 лет",
            "мужского пола",
            "Креатинин 1,4 мг/дл",
            "лет",
            "мг/дл",
        ),
    ]
    answers: set[float] = set()
    for note_v, age_q, sex_q, cr_q, age_u, cr_u in typo_variants:
        res_v = _run(
            "ckd_epi_2021_cr",
            note_v,
            {
                "age": _nm(55.0, age_u, age_q),
                "sex": _cr("Male", sex_q),
                "creatinine": _nm(1.4, cr_u, cr_q),
            },
        )
        assert res_v.outcome == "ANSWERED", f"Typographic variant failed: {note_v}"
        assert res_v.calculated_answer is not None
        answers.add(float(res_v.calculated_answer))
    assert len(answers) == 1

    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"Metamorphic matrix took {elapsed:.3f}s (budget < 1.0s)"


def test_pr54_version_pins() -> None:
    assert tuple(int(p) for p in __version__.split(".")[:3]) >= (0, 5, 4)
    assert tuple(int(p) for p in GUARD_VERSION.split(".")[:3]) >= (0, 4, 0)
