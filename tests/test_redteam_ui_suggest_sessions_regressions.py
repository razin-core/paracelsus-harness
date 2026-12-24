"""Red-team PR C regression tests (PR11-FO-1, RT-18, RT-19)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.models import EngineOutput
from paracelsus_harness.ui.server import create_app
from paracelsus_harness.ui.suggest import suggest_calculators


def _run(calc: str, note: str, params: dict[str, Any], *, case_id: str = "rt-c") -> EngineOutput:
    adapter = ReplayAdapter(responses=[json.dumps({"parameters": params})])
    engine = ParacelsusEngine(adapter, model_id="audit", max_repair_turns=0)
    return engine.run_case(
        case_id=case_id,
        calculator_id=calc,
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )


def _v_codes(out: EngineOutput) -> list[str]:
    return [v.code for v in out.turns[-1].guard_result.violations]


# ---------------------------------------------------------------------------
# PR11-FO-1: age_profile="pediatric" persists on adult_validated scales
# without an age field across resume_with_operator_inputs & POST /api/resume
# ---------------------------------------------------------------------------


def test_pr11_fo1_pediatric_profile_persists_across_resume_and_http() -> None:
    prev = _run(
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
            "altered_mentation": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
            },
        },
    )
    assert prev.outcome == "ABSTAIN"
    assert "population_mismatch_strict" in _v_codes(prev)
    assert prev.turns[-1].guard_result.age_profile == "pediatric"

    eng = ParacelsusEngine(ReplayAdapter(responses=[]), model_id="audit", max_repair_turns=0)
    res = eng.resume_with_operator_inputs(prev, {"altered_mentation": False})
    assert res.outcome == "ABSTAIN"
    assert "population_mismatch_strict" in _v_codes(res)
    assert res.turns[-1].guard_result.age_profile == "pediatric"

    with tempfile.TemporaryDirectory() as td:
        client = TestClient(create_app(runs_dir=Path(td) / "r", data_dir=Path(td) / "d"))
        resp = client.post(
            "/api/resume",
            json={
                "previous_output": prev.model_dump(mode="json"),
                "operator_inputs": {"altered_mentation": False},
            },
            headers={"Host": "localhost"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome"] == "ABSTAIN"
    assert any(v["code"] == "population_mismatch_strict" for v in body["violations"])


# ---------------------------------------------------------------------------
# RT-18: suggest.py coverage for GCS (EN/UK/RU), 9 Cyrillic analytes & D-dimer
# ---------------------------------------------------------------------------


def test_rt18_gcs_en_and_uk_reachable_in_suggest() -> None:
    en_sugg, en_auto = suggest_calculators(
        "Head trauma: Glasgow Coma Scale Eye opening 2, Verbal response 3, "
        "Motor response 5 (GCS E2V3M5)."
    )
    assert en_sugg
    assert en_sugg[0].calculator_id == "gcs"
    assert en_sugg[0].all_required_matched is True
    assert en_auto == "gcs"

    uk_sugg, uk_auto = suggest_calculators(
        "ЧМТ: шкала коми Глазго E2V3M5 (відкривання очей 2, мовна реакція 3, рухова реакція 5)."
    )
    assert uk_sugg
    assert uk_sugg[0].calculator_id == "gcs"
    assert uk_sugg[0].all_required_matched is True
    assert uk_auto == "gcs"

    ru_comp, _ = suggest_calculators(
        "ЧМТ: открывание глаз 2, речевая реакция 3, двигательная реакция 5."
    )
    assert ru_comp
    assert ru_comp[0].calculator_id == "gcs"
    assert ru_comp[0].all_required_matched is True

    # Bare total "GCS 15" in a qSOFA note must NOT falsely mark gcs all_required_matched=True
    qsofa_sugg, qsofa_auto = suggest_calculators("GCS 15, RR 24/min, BP 95/60 mmHg.", limit=10)
    assert all(s.calculator_id != "gcs" for s in qsofa_sugg)
    assert qsofa_auto == "qsofa"


def test_rt18_cyrillic_ldl_fena_isth_dic_and_rr_negative_control() -> None:
    ldl_sugg, ldl_auto = suggest_calculators(
        "Ліпідограма: загальний холестерин 6,2 ммоль/л, ЛПВЩ 1,1 ммоль/л, "
        "тригліцериди 1,8 ммоль/л."
    )
    assert ldl_sugg
    assert ldl_sugg[0].calculator_id == "ldl_friedewald"
    assert ldl_sugg[0].all_required_matched is True
    assert ldl_auto == "ldl_friedewald"

    fena_sugg, _ = suggest_calculators(
        "Натрій сироватки 138 ммоль/л, креатинін 2,1 мг/дл, "
        "натрій у сечі 15 ммоль/л, креатинін у сечі 90 мг/дл."
    )
    fena_matches = [s for s in fena_sugg if s.calculator_id == "fena"]
    assert fena_matches and fena_matches[0].all_required_matched is True

    dic_sugg, _ = suggest_calculators(
        "Тромбоцити 65 ×10^9/л, Д-димер різко підвищений 4,8 мг/л, "
        "протромбіновий час подовжений на 5 с, фібриноген 0,8 г/л."
    )
    dic_matches = [s for s in dic_sugg if s.calculator_id == "isth_dic"]
    assert dic_matches and dic_matches[0].all_required_matched is True

    # Negative control: respiratory rate "RR 24/min" must NOT trigger ECG rr_interval
    rr_sugg, _ = suggest_calculators("RR 24/min, BP 92/58 mmHg.", limit=10)
    assert all(s.calculator_id not in {"qtc_bazett", "qtc_fridericia"} for s in rr_sugg)


# ---------------------------------------------------------------------------
# RT-19: live_sessions case_id sync & legacy mismatched file handling
# ---------------------------------------------------------------------------


def test_rt19_live_sessions_syncs_case_id_and_deletes_cleanly() -> None:
    sample_out = _run(
        "bmi",
        "45 yo male, weight 70 kg, height 175 cm.",
        {
            "weight": {"status": "present", "raw_quote": "weight 70 kg", "value": 70, "unit": "kg"},
            "height": {
                "status": "present",
                "raw_quote": "height 175 cm",
                "value": 175,
                "unit": "cm",
            },
        },
        case_id="../evil_id",
    )

    with tempfile.TemporaryDirectory() as td:
        runs_dir = Path(td) / "r"
        data_dir = Path(td) / "d"
        client = TestClient(create_app(runs_dir=runs_dir, data_dir=data_dir))
        headers = {"Host": "localhost"}

        # 1. Save with mismatched payload.case_id vs output.case_id ("../evil_id")
        save_resp = client.post(
            "/api/runs/live_sessions",
            json={
                "case_id": "custom_saved_name",
                "patient_note": "45 yo male, weight 70 kg, height 175 cm.",
                "output": sample_out.model_dump(mode="json"),
            },
            headers=headers,
        )
        assert save_resp.status_code == 201

        list_resp = client.get("/api/runs/live_sessions/cases", headers=headers)
        assert list_resp.status_code == 200
        assert [c["case_id"] for c in list_resp.json()["items"]] == ["custom_saved_name"]

        detail_resp = client.get(
            "/api/runs/live_sessions/cases/custom_saved_name", headers=headers
        )
        assert detail_resp.status_code == 200
        assert detail_resp.json()["output"]["case_id"] == "custom_saved_name"

        del_resp = client.delete(
            "/api/runs/live_sessions/custom_saved_name", headers=headers
        )
        assert del_resp.status_code == 200

        after_del = client.get("/api/runs/live_sessions/cases", headers=headers)
        assert after_del.status_code == 404 or after_del.json()["items"] == []

        # 2. Legacy file on disk with mismatched output.case_id == "../bad"
        live_dir = runs_dir / "live_sessions"
        live_dir.mkdir(parents=True, exist_ok=True)
        legacy_out = sample_out.model_copy(update={"case_id": "../bad"})
        (live_dir / "legacy_id.json").write_text(
            json.dumps(
                {
                    "case_id": "legacy_id",
                    "patient_note": "45 yo male, weight 70 kg, height 175 cm.",
                    "output": legacy_out.model_dump(mode="json"),
                }
            ),
            encoding="utf-8",
        )
        legacy_list = client.get("/api/runs/live_sessions/cases", headers=headers)
        assert legacy_list.status_code == 200
        assert [c["case_id"] for c in legacy_list.json()["items"]] == ["legacy_id"]

        legacy_del = client.delete("/api/runs/live_sessions/legacy_id", headers=headers)
        assert legacy_del.status_code == 200
