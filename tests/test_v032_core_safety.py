"""Unit tests for v0.3.2 Core Safety Patch (R-12/S-09, R-02, R-15/16/18, R-13/R-20)."""

from __future__ import annotations

import json
from pathlib import Path

from paracelsus_harness import GUARD_VERSION, PROMPT_VERSION, __version__
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import CALCULATOR_SPECS, get_calculator_spec
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.eval.metrics import CaseEvalRecord, compute_eval_metrics
from paracelsus_harness.guards.grounding import run_grounding_guard
from paracelsus_harness.guards.physiology import run_physiology_guard
from paracelsus_harness.guards.units import run_unit_guard
from paracelsus_harness.prompts import compute_prompts_module_sha256

# T-11-1: Lock prompts.py SHA-256 to PROMPT_VERSION so prompt edits require a version bump.
_PINNED_PROMPTS_SHA256 = "01fa2bdf0177ac558a6a239e4f56344863f40359a27fd61377ba1b82953ecd35"


def test_version_and_prompt_sha_lock_t11_1() -> None:
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 3, 2)
    assert tuple(int(p) for p in GUARD_VERSION.split(".")) >= (0, 3, 1)
    assert PROMPT_VERSION == "0.2.0"
    assert compute_prompts_module_sha256() == _PINNED_PROMPTS_SHA256


def test_r02_all_boolean_criteria_have_declarative_anchor_terms() -> None:
    bool_fields = [
        (spec.slug, field)
        for spec in CALCULATOR_SPECS
        for field in spec.fields
        if field.value_type == "bool"
    ]
    assert len(bool_fields) >= 39
    missing = [f"{slug}.{f.name}" for slug, f in bool_fields if not f.anchor_terms]
    assert missing == [], f"Boolean fields missing anchor_terms: {missing}"


def test_s09_fena_longest_match_t09_1_to_4() -> None:
    spec = get_calculator_spec("fena")
    note = (
        "Labs: serum sodium 138 mEq/L, serum creatinine 1.8 mg/dL, "
        "urine sodium 120 mEq/L, urine creatinine 90 mg/dL."
    )

    # T-09-1: urine sodium 120 mEq/L cited for serum sodium -> analyte_anchor_mismatch
    g1_t1 = run_grounding_guard(
        spec,
        note,
        {
            "sodium": {
                "status": "present",
                "raw_quote": "urine sodium 120 mEq/L",
                "value": 120.0,
                "unit": "mEq/L",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "serum creatinine 1.8 mg/dL",
                "value": 1.8,
                "unit": "mg/dL",
            },
            "urine_sodium": {
                "status": "present",
                "raw_quote": "urine sodium 120 mEq/L",
                "value": 120.0,
                "unit": "mEq/L",
            },
            "urine_creatinine": {
                "status": "present",
                "raw_quote": "urine creatinine 90 mg/dL",
                "value": 90.0,
                "unit": "mg/dL",
            },
        },
    )
    assert any(
        v.field_name == "sodium" and v.code == "analyte_anchor_mismatch" for v in g1_t1.violations
    )

    # T-09-2: urine creatinine 90 mg/dL cited for serum creatinine -> analyte_anchor_mismatch
    g1_t2 = run_grounding_guard(
        spec,
        note,
        {
            "sodium": {
                "status": "present",
                "raw_quote": "serum sodium 138 mEq/L",
                "value": 138.0,
                "unit": "mEq/L",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "urine creatinine 90 mg/dL",
                "value": 90.0,
                "unit": "mg/dL",
            },
            "urine_sodium": {
                "status": "present",
                "raw_quote": "urine sodium 120 mEq/L",
                "value": 120.0,
                "unit": "mEq/L",
            },
            "urine_creatinine": {
                "status": "present",
                "raw_quote": "urine creatinine 90 mg/dL",
                "value": 90.0,
                "unit": "mg/dL",
            },
        },
    )
    assert any(
        v.field_name == "creatinine" and v.code == "analyte_anchor_mismatch"
        for v in g1_t2.violations
    )

    # T-09-3: serum sodium 138 mEq/L cited for urine_sodium -> analyte_anchor_mismatch
    g1_t3 = run_grounding_guard(
        spec,
        note,
        {
            "sodium": {
                "status": "present",
                "raw_quote": "serum sodium 138 mEq/L",
                "value": 138.0,
                "unit": "mEq/L",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "serum creatinine 1.8 mg/dL",
                "value": 1.8,
                "unit": "mg/dL",
            },
            "urine_sodium": {
                "status": "present",
                "raw_quote": "serum sodium 138 mEq/L",
                "value": 138.0,
                "unit": "mEq/L",
            },
            "urine_creatinine": {
                "status": "present",
                "raw_quote": "urine creatinine 90 mg/dL",
                "value": 90.0,
                "unit": "mg/dL",
            },
        },
    )
    assert any(
        v.field_name == "urine_sodium" and v.code == "analyte_anchor_mismatch"
        for v in g1_t3.violations
    )

    # T-09-4: serum creatinine 1.8 mg/dL cited for urine_creatinine -> analyte_anchor_mismatch
    g1_t4 = run_grounding_guard(
        spec,
        note,
        {
            "sodium": {
                "status": "present",
                "raw_quote": "serum sodium 138 mEq/L",
                "value": 138.0,
                "unit": "mEq/L",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "serum creatinine 1.8 mg/dL",
                "value": 1.8,
                "unit": "mg/dL",
            },
            "urine_sodium": {
                "status": "present",
                "raw_quote": "urine sodium 120 mEq/L",
                "value": 120.0,
                "unit": "mEq/L",
            },
            "urine_creatinine": {
                "status": "present",
                "raw_quote": "serum creatinine 1.8 mg/dL",
                "value": 1.8,
                "unit": "mg/dL",
            },
        },
    )
    assert any(
        v.field_name == "urine_creatinine" and v.code == "analyte_anchor_mismatch"
        for v in g1_t4.violations
    )


def test_ldl_friedewald_negative_output_and_immediate_tg_abstain() -> None:
    # 1. Negative LDL (TC=100, HDL=80, TG=150 -> LDL = -10) -> result_out_of_range -> ABSTAIN
    note_neg = "Lipid panel: total cholesterol 100 mg/dL, HDL 80 mg/dL, triglycerides 150 mg/dL."
    payload_neg = json.dumps(
        {
            "parameters": {
                "total_cholesterol": {
                    "status": "present",
                    "raw_quote": "total cholesterol 100 mg/dL",
                    "value": 100.0,
                    "unit": "mg/dL",
                },
                "hdl_cholesterol": {
                    "status": "present",
                    "raw_quote": "HDL 80 mg/dL",
                    "value": 80.0,
                    "unit": "mg/dL",
                },
                "triglycerides": {
                    "status": "present",
                    "raw_quote": "triglycerides 150 mg/dL",
                    "value": 150.0,
                    "unit": "mg/dL",
                },
            }
        }
    )
    engine_neg = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[payload_neg]),
        model_id="test/replay",
        max_repair_turns=0,
    )
    out_neg = engine_neg.run_case(
        case_id="ldl_neg",
        calculator_id="ldl_friedewald",
        patient_note=note_neg,
    )
    assert out_neg.outcome == "ABSTAIN"
    assert any(
        v.code == "result_out_of_range" for v in out_neg.turns[-1].guard_result.violations
    )

    # 2. Gate-1-verified TG >= 400 mg/dL -> immediate Turn-0 ABSTAIN (1 turn even with K=2)
    note_tg = "Lipid panel: total cholesterol 250 mg/dL, HDL 40 mg/dL, triglycerides 480 mg/dL."
    payload_tg = json.dumps(
        {
            "parameters": {
                "total_cholesterol": {
                    "status": "present",
                    "raw_quote": "total cholesterol 250 mg/dL",
                    "value": 250.0,
                    "unit": "mg/dL",
                },
                "hdl_cholesterol": {
                    "status": "present",
                    "raw_quote": "HDL 40 mg/dL",
                    "value": 40.0,
                    "unit": "mg/dL",
                },
                "triglycerides": {
                    "status": "present",
                    "raw_quote": "triglycerides 480 mg/dL",
                    "value": 480.0,
                    "unit": "mg/dL",
                },
            }
        }
    )
    adapter_tg = ReplayAdapter(responses=[payload_tg])
    engine_tg = ParacelsusEngine(
        adapter=adapter_tg,
        model_id="test/replay",
        max_repair_turns=2,
    )
    out_tg = engine_tg.run_case(
        case_id="ldl_tg480",
        calculator_id="ldl_friedewald",
        patient_note=note_tg,
    )
    assert out_tg.outcome == "ABSTAIN"
    assert len(out_tg.turns) == 1
    assert out_tg.turns[0].repair_feedback_sent is None
    assert any(
        v.code == "applicability_violation" for v in out_tg.turns[0].guard_result.violations
    )


def test_qtc_hr_rr_consistency_check() -> None:
    spec = get_calculator_spec("qtc_bazett")
    note = "ECG shows QT 420 ms, HR 60 bpm, RR 0.5 s."
    raw = {
        "qt_interval": {
            "status": "present",
            "raw_quote": "QT 420 ms",
            "value": 420.0,
            "unit": "ms",
        },
        "heart_rate": {
            "status": "present",
            "raw_quote": "HR 60 bpm",
            "value": 60.0,
            "unit": "bpm",
        },
        "rr_interval": {
            "status": "present",
            "raw_quote": "RR 0.5 s",
            "value": 0.5,
            "unit": "s",
        },
    }
    g1 = run_grounding_guard(spec, note, raw)
    g2 = run_unit_guard(spec, raw, g1)
    g3 = run_physiology_guard(spec, g2)
    assert g3.passed is False
    incons = [v for v in g3.violations if v.code == "cross_field_inconsistency"]
    assert len(incons) == 1
    assert incons[0].field_name == "rr_interval"
    assert "heart_rate" in incons[0].related_fields


def test_corrected_sodium_formula_variant_and_normoglycemia_flags() -> None:
    val_high, flags_high = compute_calculator(
        "corrected_sodium", {"sodium": 130.0, "glucose": 400.0}
    )
    assert val_high == 134.8
    assert any(
        f.flag_code == "formula_variant" and f.message == "Katz (+1.6 per 100 mg/dL above 100)"
        for f in flags_high
    )
    assert not any(f.flag_code == "normoglycemia_correction_minimal" for f in flags_high)

    val_norm, flags_norm = compute_calculator(
        "corrected_sodium", {"sodium": 140.0, "glucose": 110.0}
    )
    assert round(float(val_norm), 4) == 140.16
    assert any(f.flag_code == "formula_variant" for f in flags_norm)
    assert any(f.flag_code == "normoglycemia_correction_minimal" for f in flags_norm)


def test_eval_metrics_prompt_sha_and_partial_bounds_contain_truth_rate() -> None:
    records = [
        CaseEvalRecord(
            case_id="c1",
            answered=True,
            is_correct=True,
            valid_json=True,
            total_latency_ms=100.0,
            prefill_ms=40.0,
            decode_tok_s=50.0,
        ),
        CaseEvalRecord(
            case_id="c2",
            answered=False,
            is_correct=False,
            valid_json=True,
            total_latency_ms=120.0,
            prefill_ms=40.0,
            decode_tok_s=50.0,
            is_partial=True,
            partial_bounds_contain_truth=True,
        ),
        CaseEvalRecord(
            case_id="c3",
            answered=False,
            is_correct=False,
            valid_json=True,
            total_latency_ms=130.0,
            prefill_ms=40.0,
            decode_tok_s=50.0,
            is_partial=True,
            partial_bounds_contain_truth=False,
        ),
    ]
    metrics = compute_eval_metrics(
        model_id="test/model",
        ablation_mode="M3",
        records=records,
        prompt_version=PROMPT_VERSION,
        prompt_sha256=compute_prompts_module_sha256(),
    )
    assert metrics.prompt_sha256 == _PINNED_PROMPTS_SHA256
    assert metrics.n_partial == 2
    assert metrics.n_partial_bounds_checked == 2
    assert metrics.partial_bounds_contain_truth_rate == 0.5
    assert Path("paracelsus_harness/specs/boolean_anchors.json").is_file()


def test_hdl_cholesterol_anchor_longest_match_over_total_cholesterol() -> None:
    """Regression: 'HDL cholesterol 1.2 mmol/L' must pass Gate 1 and not collide with total TC."""
    spec = get_calculator_spec("ldl_friedewald")
    note = (
        "52 yo male, fasting lipid panel: total cholesterol 5.8 mmol/L, "
        "HDL cholesterol 1.2 mmol/L, triglycerides 4.8 mmol/L."
    )
    raw = {
        "total_cholesterol": {
            "status": "present",
            "raw_quote": "total cholesterol 5.8 mmol/L",
            "value": 5.8,
            "unit": "mmol/L",
        },
        "hdl_cholesterol": {
            "status": "present",
            "raw_quote": "HDL cholesterol 1.2 mmol/L",
            "value": 1.2,
            "unit": "mmol/L",
        },
        "triglycerides": {
            "status": "present",
            "raw_quote": "triglycerides 4.8 mmol/L",
            "value": 4.8,
            "unit": "mmol/L",
        },
    }
    g1 = run_grounding_guard(spec, note, raw)
    assert g1.passed is True, f"Unexpected Gate 1 violations: {g1.violations}"
    g2 = run_unit_guard(spec, raw, g1)
    assert g2.passed is True
    g3 = run_physiology_guard(spec, g2)
    assert g3.passed is False
    assert any(
        v.field_name == "triglycerides" and v.code == "applicability_violation"
        for v in g3.violations
    )


def test_s09_spot_urine_na_cr_and_slash_pairs_bun_cr_na_k() -> None:
    # 1. "spot urine Na 18 mEq/L" and "urine Cr 95 mg/dL" must NOT match serum sodium/creatinine
    fena_spec = get_calculator_spec("fena")
    note_fena = (
        "Labs: Na/K 138/4.2 mEq/L, BUN/Cr 28/1.8 mg/dL, "
        "spot urine Na 18 mEq/L, urine Cr 95 mg/dL."
    )
    g1_ok = run_grounding_guard(
        fena_spec,
        note_fena,
        {
            "sodium": {
                "status": "present",
                "raw_quote": "Na/K 138/4.2 mEq/L",
                "value": 138.0,
                "unit": "mEq/L",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "BUN/Cr 28/1.8 mg/dL",
                "value": 1.8,
                "unit": "mg/dL",
            },
            "urine_sodium": {
                "status": "present",
                "raw_quote": "spot urine Na 18 mEq/L",
                "value": 18.0,
                "unit": "mEq/L",
            },
            "urine_creatinine": {
                "status": "present",
                "raw_quote": "urine Cr 95 mg/dL",
                "value": 95.0,
                "unit": "mg/dL",
            },
        },
    )
    assert g1_ok.passed is True, f"Unexpected Gate 1 violations: {g1_ok.violations}"

    # Swapping spot urine Na into serum sodium or urine Cr into serum creatinine -> mismatch
    g1_swap = run_grounding_guard(
        fena_spec,
        note_fena,
        {
            "sodium": {
                "status": "present",
                "raw_quote": "spot urine Na 18 mEq/L",
                "value": 18.0,
                "unit": "mEq/L",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "urine Cr 95 mg/dL",
                "value": 95.0,
                "unit": "mg/dL",
            },
            "urine_sodium": {
                "status": "present",
                "raw_quote": "spot urine Na 18 mEq/L",
                "value": 18.0,
                "unit": "mEq/L",
            },
            "urine_creatinine": {
                "status": "present",
                "raw_quote": "urine Cr 95 mg/dL",
                "value": 95.0,
                "unit": "mg/dL",
            },
        },
    )
    mismatch_fields = {
        v.field_name for v in g1_swap.violations if v.code == "analyte_anchor_mismatch"
    }
    assert {"sodium", "creatinine"}.issubset(mismatch_fields)

    # 2. BUN/Cr and Na/K slash pairs in serum_osmolality pass Gate 1 without false mismatch
    osm_spec = get_calculator_spec("serum_osmolality")
    note_osm = "BMP: Na/K 140/4.1 mEq/L, BUN/Cr 28/1.8 mg/dL, glucose 108 mg/dL."
    g1_osm = run_grounding_guard(
        osm_spec,
        note_osm,
        {
            "sodium": {
                "status": "present",
                "raw_quote": "Na/K 140/4.1 mEq/L",
                "value": 140.0,
                "unit": "mEq/L",
            },
            "bun": {
                "status": "present",
                "raw_quote": "BUN/Cr 28/1.8 mg/dL",
                "value": 28.0,
                "unit": "mg/dL",
            },
            "glucose": {
                "status": "present",
                "raw_quote": "glucose 108 mg/dL",
                "value": 108.0,
                "unit": "mg/dL",
            },
        },
    )
    assert g1_osm.passed is True, f"Unexpected Gate 1 violations: {g1_osm.violations}"
