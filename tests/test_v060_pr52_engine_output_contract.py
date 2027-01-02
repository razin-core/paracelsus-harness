"""PR #52 tests: PartialReason/AbstainReason, qualitative_normal, sensitivity, canonical JSON."""

from __future__ import annotations

import json
from typing import Any, get_args

import pytest

from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.engine import (
    _VIOLATION_TO_ABSTAIN_REASON,
    ParacelsusEngine,
)
from paracelsus_harness.guards.grounding import _is_qualitative_normal_numeric_quote
from paracelsus_harness.models import (
    AbstainReason,
    EngineOutput,
    TurnMetrics,
    ViolationCode,
)


class _ScriptedAdapter:
    def __init__(
        self,
        responses: list[str],
        *,
        prefill_ms: float = 12.5,
        decode_ms: float = 44.0,
        total_latency_ms: float = 56.5,
        decode_tok_s: float = 18.2,
        peak_ram_mb: float | None = 4200.0,
    ) -> None:
        self._responses = list(responses)
        self._idx = 0
        self._metrics = TurnMetrics(
            prompt_tokens=120,
            completion_tokens=48,
            cached_tokens=64,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            total_latency_ms=total_latency_ms,
            decode_tok_s=decode_tok_s,
            peak_ram_mb=peak_ram_mb,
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
        txt = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return AdapterResponse(raw_text=txt, metrics=self._metrics)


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


# ---------------------------------------------------------------------------
# Step 1: PartialReason & AbstainReason invariants and exhaustive mapping
# ---------------------------------------------------------------------------


def test_all_violation_codes_map_to_valid_abstain_reasons() -> None:
    valid_abstain = set(get_args(AbstainReason))
    all_codes = set(get_args(ViolationCode))
    assert set(_VIOLATION_TO_ABSTAIN_REASON.keys()) == all_codes
    for code, reason in _VIOLATION_TO_ABSTAIN_REASON.items():
        assert reason in valid_abstain, f"Invalid AbstainReason {reason!r} for {code!r}"


def test_reason_mutual_exclusion_across_answered_partial_abstain() -> None:
    # 1. ANSWERED -> both empty
    note_ok = "Blood pressure 120/80 mmHg."
    p_ok = _payload(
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
    out_ans = ParacelsusEngine(_ScriptedAdapter([p_ok]), model_id="m").run_case(
        case_id="r_ans", calculator_id="map", patient_note=note_ok
    )
    assert out_ans.outcome == "ANSWERED"
    assert out_ans.partial_reasons == []
    assert out_ans.abstain_reasons == []
    assert out_ans.decision_sensitive_fields == []

    # 2. PARTIAL -> partial_reasons non-empty, abstain_reasons empty
    note_part = "RR 24 breaths/min, BP 120/80 mmHg."
    p_part = _blank_params("qsofa")
    p_part["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 24 breaths/min",
        "value": 24.0,
        "unit": "breaths/min",
    }
    p_part["sbp"] = {
        "status": "present",
        "raw_quote": "BP 120/80 mmHg",
        "value": 120.0,
        "unit": "mmHg",
    }
    out_part = ParacelsusEngine(_ScriptedAdapter([_payload(p_part)]), model_id="m").run_case(
        case_id="r_part", calculator_id="qsofa", patient_note=note_part
    )
    assert out_part.outcome == "PARTIAL"
    assert out_part.partial_reasons == ["incomplete_criteria"]
    assert out_part.abstain_reasons == []

    # 3. ABSTAIN (invalid_json) -> abstain_reasons non-empty, partial_reasons empty
    out_abs = ParacelsusEngine(
        _ScriptedAdapter(["not json at all"]), model_id="m", max_repair_turns=0
    ).run_case(case_id="r_abs", calculator_id="map", patient_note=note_ok)
    assert out_abs.outcome == "ABSTAIN"
    assert out_abs.partial_reasons == []
    assert out_abs.abstain_reasons == ["invalid_json"]


# ---------------------------------------------------------------------------
# Step 2: qualitative_normal on numeric fields + strict anti-FP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase",
    [
        "креатинин в норме",
        "креатинін в межах норми",
        "cr wnl",
        "cr: n",
        "cr n",
        "лейкоциты: n",
        "электролиты: n",
        "натрій без відхилень",
        "sodium within normal limits",
    ],
)
def test_qualitative_normal_detector_matches_qualitative_phrases(phrase: str) -> None:
    assert _is_qualitative_normal_numeric_quote(phrase) is True


@pytest.mark.parametrize(
    "phrase",
    [
        "креатинин 88 мкмоль/л (норма)",
        "na 140 mmol/l (normal)",
        "cr 0.9 mg/dl wnl",
        "креатинин не в норме",
        "поза межами норми",
        "cr not normal",
        "wbc abnormal",
        "wbc elevated",
        "cr: n/a",
    ],
)
def test_qualitative_normal_detector_rejects_numbers_and_negations(phrase: str) -> None:
    assert _is_qualitative_normal_numeric_quote(phrase) is False


@pytest.mark.parametrize(
    ("note", "cr_quote"),
    [
        ("Мужчина 55 лет. Креатинин в норме.", "Креатинин в норме"),
        ("55yo male. Cr WNL.", "Cr WNL"),
        ("Чоловік 55 років. Креатинін в межах норми.", "Креатинін в межах норми"),
    ],
)
def test_ckd_epi_qualitative_normal_hallucination_and_honest_null_both_abstain(
    note: str, cr_quote: str
) -> None:
    age_quote = (
        "55 лет" if "лет" in note else ("55 років" if "років" in note else "55yo")
    )
    age_unit = "лет" if "лет" in note else ("років" if "років" in note else "yo")
    sex_quote = (
        "Мужчина" if "Мужчина" in note else ("Чоловік" if "Чоловік" in note else "male")
    )

    # Case A: model hallucinates midpoint value=1.0 -> rejected & ABSTAIN(qualitative_normal)
    halluc = _payload(
        {
            "age": {"status": "present", "raw_quote": age_quote, "value": 55.0, "unit": age_unit},
            "sex": {"status": "present", "raw_quote": sex_quote, "value": "Male"},
            "creatinine": {
                "status": "present",
                "raw_quote": cr_quote,
                "value": 1.0,
                "unit": "mg/dL",
            },
        }
    )
    out_h = ParacelsusEngine(
        _ScriptedAdapter([halluc]), model_id="m", max_repair_turns=0
    ).run_case(case_id="qn_h", calculator_id="ckd_epi_2021_cr", patient_note=note)
    assert out_h.outcome == "ABSTAIN"
    assert out_h.calculated_answer is None
    assert "qualitative_normal" in out_h.abstain_reasons
    assert out_h.partial_reasons == []

    # Case B: model honestly returns status='not_mentioned', value=None -> ABSTAIN
    honest = _payload(
        {
            "age": {"status": "present", "raw_quote": age_quote, "value": 55.0, "unit": age_unit},
            "sex": {"status": "present", "raw_quote": sex_quote, "value": "Male"},
            "creatinine": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
        }
    )
    out_n = ParacelsusEngine(_ScriptedAdapter([honest]), model_id="m").run_case(
        case_id="qn_n", calculator_id="ckd_epi_2021_cr", patient_note=note
    )
    assert out_n.outcome == "ABSTAIN"
    assert out_n.calculated_answer is None
    assert out_n.abstain_reasons == ["qualitative_normal"]
    assert any(fl.flag_code == "qualitative_normal_abstains_numeric" for fl in out_n.clinical_flags)


@pytest.mark.parametrize(
    ("note", "wbc_quote"),
    [
        ("Температура 37.0 °C, ЧСС 95 уд/мин, ЧД 18/мин, WBC в норме.", "WBC в норме"),
        ("Температура 37.0 °C, ЧСС 95 уд/мин, ЧД 18/мин, Лейкоциты: N.", "Лейкоциты: N"),
    ],
)
def test_sirs_qualitative_normal_wbc_yields_partial_with_bounds_and_sensitivity(
    note: str, wbc_quote: str
) -> None:
    params = _blank_params("sirs")
    params["temperature"] = {
        "status": "present",
        "raw_quote": "Температура 37.0 °C",
        "value": 37.0,
        "unit": "°C",
    }
    params["heart_rate"] = {
        "status": "present",
        "raw_quote": "ЧСС 95 уд/мин",
        "value": 95.0,
        "unit": "уд/мин",
    }
    params["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "ЧД 18/мин",
        "value": 18.0,
        "unit": "/мин",
    }
    params["wbc"] = {
        "status": "not_mentioned",
        "raw_quote": wbc_quote,
        "value": None,
        "unit": None,
    }
    out = ParacelsusEngine(_ScriptedAdapter([_payload(params)]), model_id="m").run_case(
        case_id="qn_sirs", calculator_id="sirs", patient_note=note
    )
    assert out.outcome == "PARTIAL"
    assert out.provisional_answer is None
    assert out.partial_reasons == ["qualitative_normal"]
    assert out.abstain_reasons == []
    assert out.answer_bounds is not None
    assert out.answer_bounds.min == 1.0
    assert out.answer_bounds.max == 2.0
    assert out.decision_sensitive_fields == ["wbc"]


def test_qualitative_normal_anti_fp_numeric_with_normal_tag_and_heart_enums() -> None:
    # 1. Numeric creatinine with "(норма)" -> ANSWERED
    note_cr = "Мужчина 50 лет. Креатинин 88 мкмоль/л (норма)."
    p_cr = _payload(
        {
            "age": {"status": "present", "raw_quote": "50 лет", "value": 50.0, "unit": "лет"},
            "sex": {"status": "present", "raw_quote": "Мужчина", "value": "Male"},
            "creatinine": {
                "status": "present",
                "raw_quote": "Креатинин 88 мкмоль/л (норма)",
                "value": 88.0,
                "unit": "мкмоль/л",
            },
        }
    )
    out_cr = ParacelsusEngine(_ScriptedAdapter([p_cr]), model_id="m").run_case(
        case_id="anti_fp_cr", calculator_id="ckd_epi_2021_cr", patient_note=note_cr
    )
    assert out_cr.outcome == "ANSWERED"
    assert out_cr.calculated_answer is not None

    # 2. Numeric Na with "(normal)" -> ANSWERED
    note_na = "Na 140 mmol/L (normal), glucose 200 mg/dL."
    p_na = _payload(
        {
            "sodium": {
                "status": "present",
                "raw_quote": "Na 140 mmol/L (normal)",
                "value": 140.0,
                "unit": "mmol/L",
            },
            "glucose": {
                "status": "present",
                "raw_quote": "glucose 200 mg/dL",
                "value": 200.0,
                "unit": "mg/dL",
            },
        }
    )
    out_na = ParacelsusEngine(_ScriptedAdapter([p_na]), model_id="m").run_case(
        case_id="anti_fp_na", calculator_id="corrected_sodium", patient_note=note_na
    )
    assert out_na.outcome == "ANSWERED"
    assert out_na.calculated_answer is not None

    # 3. HEART enum fields ("ECG normal", "initial troponin normal") remain unaffected
    note_heart = (
        "50yo male with slightly suspicious chest pain. ECG normal. "
        "Initial troponin normal. No history of HTN, DM, hyperlipidemia, CAD, smoking, obesity, "
        "or family history of premature CVD."
    )
    p_heart = _blank_params("heart_score")
    p_heart["age"] = {"status": "present", "raw_quote": "50yo", "value": 50.0, "unit": "yo"}
    p_heart["suspicion_history"] = {
        "status": "present",
        "raw_quotes": ["slightly suspicious chest pain"],
        "rationale": "slightly suspicious",
        "value": "Slightly suspicious",
    }
    p_heart["ecg"] = {
        "status": "present",
        "raw_quotes": ["ECG normal"],
        "rationale": "normal ECG",
        "value": "Normal",
    }
    p_heart["initial_troponin"] = {
        "status": "present",
        "raw_quotes": ["Initial troponin normal"],
        "rationale": "normal troponin",
        "value": "less than or equal to normal limit",
    }
    out_heart = ParacelsusEngine(_ScriptedAdapter([_payload(p_heart)]), model_id="m").run_case(
        case_id="anti_fp_heart", calculator_id="heart_score", patient_note=note_heart
    )
    assert out_heart.outcome == "PARTIAL"
    assert "qualitative_normal" not in out_heart.partial_reasons
    assert out_heart.answer_bounds is not None
    assert out_heart.answer_bounds.min == 1.0
    assert out_heart.answer_bounds.max == 3.0
    # [1.0, 3.0] is strictly below both HEART thresholds (>= 4, >= 7) -> empty!
    assert out_heart.decision_sensitive_fields == []


# ---------------------------------------------------------------------------
# Step 3: decision_sensitive_fields (multi-tier, sex-aware, strict > 4.0)
# ---------------------------------------------------------------------------


def test_qsofa_decision_sensitivity_above_vs_straddling_threshold() -> None:
    # RR=24 (+1), SBP=90 (+1), altered_mentation missing -> PARTIAL [2, 3], already >= 2
    note_hi = "RR 24 breaths/min, BP 90/60 mmHg."
    p_hi = _blank_params("qsofa")
    p_hi["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 24 breaths/min",
        "value": 24.0,
        "unit": "breaths/min",
    }
    p_hi["sbp"] = {
        "status": "present",
        "raw_quote": "BP 90/60 mmHg",
        "value": 90.0,
        "unit": "mmHg",
    }
    out_hi = ParacelsusEngine(_ScriptedAdapter([_payload(p_hi)]), model_id="m").run_case(
        case_id="qsofa_hi", calculator_id="qsofa", patient_note=note_hi
    )
    assert out_hi.outcome == "PARTIAL"
    assert out_hi.answer_bounds is not None
    assert (out_hi.answer_bounds.min, out_hi.answer_bounds.max) == (2.0, 3.0)
    assert out_hi.decision_sensitive_fields == []

    # RR=24 (+1), SBP=120 (0), altered_mentation missing -> PARTIAL [1, 2], straddles >= 2
    note_mid = "RR 24 breaths/min, BP 120/80 mmHg."
    p_mid = _blank_params("qsofa")
    p_mid["respiratory_rate"] = {
        "status": "present",
        "raw_quote": "RR 24 breaths/min",
        "value": 24.0,
        "unit": "breaths/min",
    }
    p_mid["sbp"] = {
        "status": "present",
        "raw_quote": "BP 120/80 mmHg",
        "value": 120.0,
        "unit": "mmHg",
    }
    out_mid = ParacelsusEngine(_ScriptedAdapter([_payload(p_mid)]), model_id="m").run_case(
        case_id="qsofa_mid", calculator_id="qsofa", patient_note=note_mid
    )
    assert out_mid.outcome == "PARTIAL"
    assert out_mid.answer_bounds is not None
    assert (out_mid.answer_bounds.min, out_mid.answer_bounds.max) == (1.0, 2.0)
    assert out_mid.decision_sensitive_fields == ["altered_mentation"]


@pytest.mark.parametrize(
    ("age", "sex", "missing_field", "exp_lo", "exp_hi"),
    [
        (65, "Male", "diabetes", 1.0, 2.0),  # crosses >= 2 male threshold
        (65, "Female", "diabetes", 2.0, 3.0),  # crosses >= 3 female threshold
        (40, "Female", "hypertension", 1.0, 2.0),  # crosses >= 2 female threshold
    ],
)
def test_cha2ds2_vasc_sex_aware_decision_sensitivity(
    age: int, sex: str, missing_field: str, exp_lo: float, exp_hi: float
) -> None:
    sex_word = "male" if sex == "Male" else "female"
    note = (
        f"{age}yo {sex_word} with AF. Denies CHF, denies hypertension, denies stroke, "
        "denies vascular disease, denies diabetes."
    )
    p = _blank_params("cha2ds2_vasc")
    p["age"] = {"status": "present", "raw_quote": f"{age}yo", "value": float(age), "unit": "yo"}
    p["sex"] = {"status": "present", "raw_quote": sex_word, "value": sex}
    neg_quotes = {
        "chf": "Denies CHF",
        "hypertension": "denies hypertension",
        "stroke_tia_te": "denies stroke",
        "vascular_disease": "denies vascular disease",
        "diabetes": "denies diabetes",
    }
    for fname, quote in neg_quotes.items():
        if fname != missing_field:
            p[fname] = {"status": "absent", "raw_quote": quote, "value": False}

    out = ParacelsusEngine(_ScriptedAdapter([_payload(p)]), model_id="m").run_case(
        case_id=f"chads_{sex}_{age}", calculator_id="cha2ds2_vasc", patient_note=note
    )
    assert out.outcome == "PARTIAL"
    assert out.answer_bounds is not None
    assert (out.answer_bounds.min, out.answer_bounds.max) == (exp_lo, exp_hi)
    assert out.decision_sensitive_fields == [missing_field]


def test_wells_pe_strict_gt_4_decision_sensitivity() -> None:
    # Base = 3.0 (pe_most_likely=True, HR=80).
    # Missing hemoptysis (+1.0 -> [3.0, 4.0]): does NOT cross > 4.0 -> []
    # Missing clinical_dvt_signs (+3.0 -> [3.0, 6.0]): crosses > 4.0 -> ["clinical_dvt_signs"]
    note = (
        "HR 80 bpm. PE is the most likely diagnosis. No DVT signs, no immobilization, "
        "no recent surgery, no prior PE, no prior DVT, no hemoptysis, no malignancy."
    )

    def _run_with_missing(missing_field: str) -> EngineOutput:
        p = _blank_params("wells_pe")
        p["heart_rate"] = {
            "status": "present",
            "raw_quote": "HR 80 bpm",
            "value": 80.0,
            "unit": "bpm",
        }
        p["pe_most_likely"] = {
            "status": "present",
            "raw_quotes": ["PE is the most likely diagnosis"],
            "rationale": "PE most likely",
            "value": True,
        }
        negs = {
            "clinical_dvt_signs": "No DVT signs",
            "immobilization_3d": "no immobilization",
            "surgery_4w": "no recent surgery",
            "prior_pe": "no prior PE",
            "prior_dvt": "no prior DVT",
            "hemoptysis": "no hemoptysis",
            "malignancy": "no malignancy",
        }
        for fname, q in negs.items():
            if fname != missing_field:
                p[fname] = {"status": "absent", "raw_quote": q, "value": False}
        return ParacelsusEngine(_ScriptedAdapter([_payload(p)]), model_id="m").run_case(
            case_id=f"wpe_{missing_field}", calculator_id="wells_pe", patient_note=note
        )

    out_hemo = _run_with_missing("hemoptysis")
    assert out_hemo.outcome == "PARTIAL"
    assert out_hemo.answer_bounds is not None
    assert (out_hemo.answer_bounds.min, out_hemo.answer_bounds.max) == (3.0, 4.0)
    assert out_hemo.decision_sensitive_fields == []

    out_dvt = _run_with_missing("clinical_dvt_signs")
    assert out_dvt.outcome == "PARTIAL"
    assert out_dvt.answer_bounds is not None
    assert (out_dvt.answer_bounds.min, out_dvt.answer_bounds.max) == (3.0, 6.0)
    assert out_dvt.decision_sensitive_fields == ["clinical_dvt_signs"]


def test_continuous_formulas_have_empty_decision_thresholds() -> None:
    for slug in ("bmi", "bsa_mosteller", "map", "anion_gap", "ckd_epi_2021_cr"):
        assert get_calculator_spec(slug).decision_thresholds == ()


# ---------------------------------------------------------------------------
# Step 4: Canonical JSON & hardware-independent verdict_sha256
# ---------------------------------------------------------------------------


def test_canonical_json_and_verdict_sha256_hardware_invariance() -> None:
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
    out_android = ParacelsusEngine(
        _ScriptedAdapter(
            [raw],
            prefill_ms=14500.0,
            decode_ms=18500.0,
            total_latency_ms=33000.0,
            decode_tok_s=4.1,
            peak_ram_mb=5120.0,
        ),
        model_id="medgemma-2-e4b",
    ).run_case(case_id="canon_1", calculator_id="map", patient_note=note)

    out_colab = ParacelsusEngine(
        _ScriptedAdapter(
            [raw],
            prefill_ms=22.0,
            decode_ms=180.0,
            total_latency_ms=202.0,
            decode_tok_s=88.5,
            peak_ram_mb=12800.0,
        ),
        model_id="medgemma-2-e4b",
    ).run_case(case_id="canon_1", calculator_id="map", patient_note=note)

    # Raw canonical JSON differs due to hardware timings
    assert out_android.to_canonical_json(exclude_telemetry=False) != out_colab.to_canonical_json(
        exclude_telemetry=False
    )

    # Telemetry-excluded canonical JSON and verdict_sha256 are byte-for-byte identical
    c_android = out_android.to_canonical_json(exclude_telemetry=True)
    c_colab = out_colab.to_canonical_json(exclude_telemetry=True)
    assert c_android == c_colab
    assert out_android.verdict_sha256() == out_colab.verdict_sha256()
    assert len(out_android.verdict_sha256()) == 64

    # Token counts (prompt/completion) remain preserved; cached_tokens & timings are stripped
    parsed = json.loads(c_android)
    m0 = parsed["turns"][0]["metrics"]
    assert m0["prompt_tokens"] == 120
    assert m0["completion_tokens"] == 48
    for stripped in (
        "cached_tokens",
        "prefill_ms",
        "decode_ms",
        "total_latency_ms",
        "decode_tok_s",
        "peak_ram_mb",
    ):
        assert stripped not in m0

    # When exclude_telemetry=False, cached_tokens and latency telemetry remain intact
    parsed_full = json.loads(out_android.to_canonical_json(exclude_telemetry=False))
    assert parsed_full["turns"][0]["metrics"]["cached_tokens"] == 64
