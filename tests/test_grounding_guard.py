"""Unit tests for Gate 1 — Evidence-Span & Grounding Guard."""

from __future__ import annotations

import pytest

from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.guards.grounding import (
    normalize_for_grounding,
    normalize_with_mapping,
    run_grounding_guard,
)


def test_normalize_with_mapping_exact_offsets_whitespace_and_unicode() -> None:
    note = "Labs:\t\n  Cr   85\tµmol/L;\n  Bili:\u00a0 120 μmol/L,\n  Dose: 500 mcg  (5′10″)\n"
    norm_note, norm_to_orig = normalize_with_mapping(note)
    assert norm_note == normalize_for_grounding(note)

    for quote, expected_orig in [
        ("Cr 85 umol/L", "Cr   85\tµmol/L"),
        ("120 umol/L", "120 μmol/L"),
        ("500 ug", "500 mcg"),
        ("5'10\"", "5′10″"),
    ]:
        nq = normalize_for_grounding(quote)
        idx = norm_note.find(nq)
        assert idx != -1
        start = norm_to_orig[idx]
        end = norm_to_orig[idx + len(nq) - 1] + 1
        assert note[start:end] == expected_orig


def test_normalize_with_mapping_mcmol_exact_span() -> None:
    note = "Serum creatinine:\t 150  mcmol/L on admission."
    spec = get_calculator_spec("ckd_epi_2021_cr")
    params = {
        "sex": {"status": "present", "raw_quote": "Serum", "value": "Male"},
        "age": {"status": "present", "raw_quote": "150", "value": 150.0, "unit": "years"},
        "creatinine": {
            "status": "present",
            "raw_quote": "150 umol/L",
            "value": 150.0,
            "unit": "umol/L",
        },
    }
    res = run_grounding_guard(spec, note, params)
    cr_spans = [s for s in res.verified_spans if s.field_name == "creatinine"]
    assert len(cr_spans) == 1
    assert note[cr_spans[0].start_offset : cr_spans[0].end_offset] == "150  mcmol/L"


def test_compound_height_ft_in_allows_null_value_and_no_literal_ft_in() -> None:
    spec = get_calculator_spec("bmi")
    note = "Patient weighs 80 kg and height is 5′10″."
    params = {
        "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
        "height": {"status": "present", "raw_quote": "5′10″", "value": None, "unit": "ft_in"},
    }
    res = run_grounding_guard(spec, note, params)
    assert res.passed is True
    assert res.status == "PASS"
    assert any(
        s.field_name == "height" and note[s.start_offset : s.end_offset] == "5′10″"
        for s in res.verified_spans
    )


def test_compound_height_ft_in_rejects_missing_inches() -> None:
    spec = get_calculator_spec("bmi")
    note = "Patient weighs 80 kg and height is 5 ft."
    params = {
        "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
        "height": {"status": "present", "raw_quote": "5 ft", "value": None, "unit": "ft_in"},
    }
    res = run_grounding_guard(spec, note, params)
    assert res.passed is False
    assert res.status == "REJECT_REPAIRABLE"
    assert any(v.field_name == "height" and v.code == "value_not_in_quote" for v in res.violations)


def test_mg_dl_urea_grounding_checks_separate_urea_and_mg_dl() -> None:
    spec = get_calculator_spec("curb_65")
    note = "70-year-old man, alert. Urea 42 mg/dL, RR 22 breaths/min, BP 110/70 mmHg."
    params = {
        "confusion": {"status": "absent", "raw_quote": "alert", "value": False},
        "bun": {
            "status": "present",
            "raw_quote": "Urea 42 mg/dL",
            "value": 42.0,
            "unit": "mg/dL_urea",
        },
        "respiratory_rate": {
            "status": "present",
            "raw_quote": "RR 22 breaths/min",
            "value": 22.0,
            "unit": "breaths/min",
        },
        "sbp": {"status": "present", "raw_quote": "BP 110/70 mmHg", "value": 110.0, "unit": "mmHg"},
        "dbp": {"status": "present", "raw_quote": "BP 110/70 mmHg", "value": 70.0, "unit": "mmHg"},
        "age": {"status": "present", "raw_quote": "70-year-old", "value": 70.0, "unit": "years"},
    }
    res = run_grounding_guard(spec, note, params)
    assert res.passed is True
    assert res.status == "PASS"


def test_unit_not_in_quote_and_exemptions() -> None:
    # Mismatched unit -> unit_not_in_quote
    spec_ca = get_calculator_spec("corrected_calcium")
    note_ca = "Total calcium 9.2 mg/dL, albumin 3.8 g/dL."
    res_bad = run_grounding_guard(
        spec_ca,
        note_ca,
        {
            "calcium": {
                "status": "present",
                "raw_quote": "9.2 mg/dL",
                "value": 9.2,
                "unit": "mmol/L",
            },
            "albumin": {"status": "present", "raw_quote": "3.8 g/dL", "value": 3.8, "unit": "g/dL"},
        },
    )
    assert res_bad.passed is False
    assert any(
        v.field_name == "calcium" and v.code == "unit_not_in_quote" for v in res_bad.violations
    )

    # INR dimensionless / None exemption
    spec_meld = get_calculator_spec("meld_na_2016")
    note_meld = "Labs: Cr 1.4 mg/dL, Bilirubin 2.1 mg/dL, INR 1.8, Na 136 mEq/L. Denies dialysis."
    res_inr = run_grounding_guard(
        spec_meld,
        note_meld,
        {
            "creatinine": {
                "status": "present",
                "raw_quote": "Cr 1.4 mg/dL",
                "value": 1.4,
                "unit": "mg/dL",
            },
            "bilirubin": {
                "status": "present",
                "raw_quote": "Bilirubin 2.1 mg/dL",
                "value": 2.1,
                "unit": "mg/dL",
            },
            "inr": {"status": "present", "raw_quote": "INR 1.8", "value": 1.8, "unit": None},
            "sodium": {
                "status": "present",
                "raw_quote": "Na 136 mEq/L",
                "value": 136.0,
                "unit": "mEq/L",
            },
            "dialysis_twice_past_week": {
                "status": "absent",
                "raw_quote": "Denies dialysis",
                "value": False,
            },
            "cvvhd_24h_past_week": {
                "status": "absent",
                "raw_quote": "Denies dialysis",
                "value": False,
            },
        },
    )
    assert res_inr.passed is True


@pytest.mark.parametrize("age_quote", ["65yo", "65-year-old", "aged 65"])
def test_age_constructs_exempt_from_unit_not_in_quote(age_quote: str) -> None:
    spec = get_calculator_spec("ckd_epi_2021_cr")
    note = f"Patient is a {age_quote} female with creatinine 1.1 mg/dL."
    res = run_grounding_guard(
        spec,
        note,
        {
            "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
            "age": {"status": "present", "raw_quote": age_quote, "value": 65.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "1.1 mg/dL",
                "value": 1.1,
                "unit": "mg/dL",
            },
        },
    )
    assert res.passed is True


def test_non_patient_target_value_blocked() -> None:
    spec = get_calculator_spec("bmi")
    note = "Actual height 170 cm. Ideal body weight is 68 kg for this patient."
    res = run_grounding_guard(
        spec,
        note,
        {
            "height": {"status": "present", "raw_quote": "170 cm", "value": 170.0, "unit": "cm"},
            "weight": {"status": "present", "raw_quote": "68 kg", "value": 68.0, "unit": "kg"},
        },
    )
    assert res.passed is False
    assert any(
        v.field_name == "weight" and v.code == "non_patient_target_value" for v in res.violations
    )


def test_temporal_mode_admission_baseline_and_latest_current() -> None:
    spec = get_calculator_spec("ckd_epi_2021_cr")
    note = (
        "60yo male. On admission creatinine was 2.8 mg/dL. "
        "After treatment, creatinine at discharge improved to 1.2 mg/dL."
    )
    res_adm_bad = run_grounding_guard(
        spec,
        note,
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "60yo", "value": 60.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "creatinine at discharge improved to 1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
        },
        temporal_mode="admission_baseline",
    )
    assert any(v.code == "temporal_mismatch" for v in res_adm_bad.violations)

    # Without an earlier mention, discharge value is NOT blocked by admission_baseline.
    note_single = "60yo male. Creatinine at discharge was 1.2 mg/dL."
    res_adm_ok = run_grounding_guard(
        spec,
        note_single,
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "60yo", "value": 60.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
        },
        temporal_mode="admission_baseline",
    )
    assert res_adm_ok.passed is True

    # latest_current blocks archival value when newer mention exists
    note_arch = "60yo male. Prior admission creatinine 1.1 mg/dL. Today creatinine 2.4 mg/dL."
    res_latest_bad = run_grounding_guard(
        spec,
        note_arch,
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "60yo", "value": 60.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "Prior admission creatinine 1.1 mg/dL",
                "value": 1.1,
                "unit": "mg/dL",
            },
        },
        temporal_mode="latest_current",
    )
    assert any(v.code == "temporal_mismatch" for v in res_latest_bad.violations)


def test_negation_filter_and_override() -> None:
    spec = get_calculator_spec("cha2ds2_vasc")
    note = "72yo male. Patient denies hypertension and diabetes. No CHF, but positive for stroke."
    base = {
        "age": {"status": "present", "raw_quote": "72yo", "value": 72.0, "unit": "years"},
        "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
        "chf": {"status": "absent", "raw_quote": "No CHF", "value": False},
        "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
        "stroke_tia_te": {
            "status": "present",
            "raw_quote": "but positive for stroke",
            "value": True,
        },
        "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "diabetes": {
            "status": "absent",
            "raw_quote": "denies hypertension and diabetes",
            "value": False,
        },
    }
    res = run_grounding_guard(spec, note, base, missing_criterion_policy="benchmark_zero_fill")
    codes = {(v.field_name, v.code) for v in res.violations}
    assert ("hypertension", "negated_criterion_marked_true") in codes
    assert ("stroke_tia_te", "negated_criterion_marked_true") not in codes


def test_family_history_disallowed_except_heart_score_field() -> None:
    spec_cha = get_calculator_spec("cha2ds2_vasc")
    note_cha = "68yo female. Family history: mother had diabetes."
    res_cha = run_grounding_guard(
        spec_cha,
        note_cha,
        {
            "age": {"status": "present", "raw_quote": "68yo", "value": 68.0, "unit": "years"},
            "sex": {"status": "present", "raw_quote": "female", "value": "Female"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "present", "raw_quote": "mother had diabetes", "value": True},
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert any(
        v.field_name == "diabetes" and v.code == "family_history_disallowed"
        for v in res_cha.violations
    )

    # Allowed for heart_score.family_history_premature_cvd
    spec_heart = get_calculator_spec("heart_score")
    note_heart = (
        "55yo with chest pain. ECG normal. Troponin normal. "
        "Family history: father had MI at age 52."
    )
    res_heart = run_grounding_guard(
        spec_heart,
        note_heart,
        {
            "suspicion_history": {
                "status": "present",
                "raw_quotes": ["chest pain"],
                "rationale": "Typical presentation",
                "value": "Moderately suspicious",
            },
            "ecg": {
                "status": "present",
                "raw_quotes": ["ECG normal"],
                "rationale": "Normal ECG",
                "value": "Normal",
            },
            "age": {"status": "present", "raw_quote": "55yo", "value": 55.0, "unit": "years"},
            "initial_troponin": {
                "status": "present",
                "raw_quotes": ["Troponin normal"],
                "rationale": "Within normal limit",
                "value": "less than or equal to normal limit",
            },
            "atherosclerotic_disease": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
            },
            "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypercholesterolemia": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "obesity": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "smoking": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "family_history_premature_cvd": {
                "status": "present",
                "raw_quote": "father had MI at age 52",
                "value": True,
            },
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_heart.passed is True
    assert res_heart.normalized_params["family_history_premature_cvd"] is True


def test_four_state_status_and_strict_vs_zero_fill() -> None:
    spec = get_calculator_spec("wells_pe")
    note = "HR 112 bpm. No hemoptysis."

    # 1. conflicting -> REJECT_REPAIRABLE
    params_conflict = {
        "clinical_dvt_signs": {"status": "conflicting", "raw_quote": "HR 112 bpm", "value": None},
        "pe_most_likely": {
            "status": "not_mentioned",
            "raw_quotes": [],
            "rationale": "n/a",
            "value": None,
        },
        "heart_rate": {
            "status": "present",
            "raw_quote": "HR 112 bpm",
            "value": 112.0,
            "unit": "bpm",
        },
        "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "surgery_4w": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "prior_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "hemoptysis": {"status": "absent", "raw_quote": "No hemoptysis", "value": False},
        "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
    }
    res_conf = run_grounding_guard(
        spec, note, params_conflict, missing_criterion_policy="benchmark_zero_fill"
    )
    assert res_conf.status == "REJECT_REPAIRABLE"
    assert any(v.code == "conflicting_evidence" for v in res_conf.violations)

    # 2. strict_clinical delegates missing clinical_judgment (pe_most_likely) to operator PARTIAL
    params_missing = dict(params_conflict)
    params_missing["clinical_dvt_signs"] = {
        "status": "not_mentioned",
        "raw_quote": None,
        "value": None,
    }
    res_strict = run_grounding_guard(
        spec, note, params_missing, missing_criterion_policy="strict_clinical"
    )
    assert res_strict.status == "PASS_WITH_FLAGS"
    assert res_strict.passed is True
    assert "pe_most_likely" in res_strict.unmentioned_fields
    assert "pe_most_likely" not in res_strict.normalized_params
    assert any(
        f.field_name == "pe_most_likely" and f.flag_code == "incomplete_score_unmentioned_criteria"
        for f in res_strict.clinical_flags
    )

    # 3. benchmark_zero_fill passes with documented_assumption flags and unmentioned_fields
    res_zf = run_grounding_guard(
        spec, note, params_missing, missing_criterion_policy="benchmark_zero_fill"
    )
    assert res_zf.status == "PASS_WITH_FLAGS"
    assert res_zf.passed is True
    assert "pe_most_likely" in res_zf.unmentioned_fields
    assert res_zf.normalized_params["pe_most_likely"] is False
    assert all(f.flag_code == "documented_assumption" for f in res_zf.clinical_flags)


def _cha2ds2_base(note: str, **overrides: dict[str, object]) -> dict[str, object]:
    params: dict[str, object] = {
        "age": {"status": "present", "raw_quote": "68yo", "value": 68.0, "unit": "years"},
        "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
        "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "hypertension": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "stroke_tia_te": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
        "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
    }
    params.update(overrides)
    return params


def test_long_ros_negation_and_post_quote_negation_and_non_prefix() -> None:
    spec = get_calculator_spec("cha2ds2_vasc")

    # 1. Long ROS list >35 chars
    note_ros = (
        "68yo male. Denies chest pain, SOB, palpitations, syncope, orthopnea, PND, "
        "edema, or stroke."
    )
    res_ros = run_grounding_guard(
        spec,
        note_ros,
        _cha2ds2_base(
            note_ros,
            stroke_tia_te={"status": "present", "raw_quote": "stroke", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_ros.passed is False
    assert any(
        v.field_name == "stroke_tia_te" and v.code == "negated_criterion_marked_true"
        for v in res_ros.violations
    )

    # 2. Long "negative for" enumeration
    note_neg = "68yo male. Past medical history negative for hypertension, diabetes, and CHF."
    res_neg = run_grounding_guard(
        spec,
        note_neg,
        _cha2ds2_base(
            note_neg,
            chf={"status": "present", "raw_quote": "CHF", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_neg.passed is False
    assert any(
        v.field_name == "chf" and v.code == "negated_criterion_marked_true"
        for v in res_neg.violations
    )

    # 3. Post-quote negation ("History of CHF was ruled out on echo.")
    note_post = "68yo male. History of CHF was ruled out on echo."
    res_post = run_grounding_guard(
        spec,
        note_post,
        _cha2ds2_base(
            note_post,
            chf={"status": "present", "raw_quote": "History of CHF", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_post.passed is False
    assert any(
        v.field_name == "chf" and v.code == "negated_criterion_marked_true"
        for v in res_post.violations
    )

    # 4. Prefix "non-diabetic" blocks diabetes=True, but does NOT block HTN=True after comma
    note_non = "68yo male, non-diabetic, with HTN."
    res_non_dm = run_grounding_guard(
        spec,
        note_non,
        _cha2ds2_base(
            note_non,
            diabetes={"status": "present", "raw_quote": "diabetic", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_non_dm.passed is False
    assert any(
        v.field_name == "diabetes" and v.code == "negated_criterion_marked_true"
        for v in res_non_dm.violations
    )

    res_non_htn = run_grounding_guard(
        spec,
        note_non,
        _cha2ds2_base(
            note_non,
            hypertension={"status": "present", "raw_quote": "HTN", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_non_htn.passed is True
    assert res_non_htn.normalized_params["hypertension"] is True


def test_negation_window_no_false_positives_on_positive_clauses_and_double_negation() -> None:
    spec = get_calculator_spec("cha2ds2_vasc")

    # "no acute distress, history of diabetes" must NOT reject diabetes=True
    note_nad = "68yo male in no acute distress, history of diabetes and hypertension."
    res_nad = run_grounding_guard(
        spec,
        note_nad,
        _cha2ds2_base(
            note_nad,
            diabetes={"status": "present", "raw_quote": "diabetes", "value": True},
            hypertension={"status": "present", "raw_quote": "hypertension", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_nad.passed is True
    assert res_nad.normalized_params["diabetes"] is True
    assert res_nad.normalized_params["hypertension"] is True

    # Double negation: "does not deny history of stroke" must NOT reject stroke_tia_te=True
    note_double = "68yo male who does not deny history of stroke."
    res_double = run_grounding_guard(
        spec,
        note_double,
        _cha2ds2_base(
            note_double,
            stroke_tia_te={"status": "present", "raw_quote": "history of stroke", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_double.passed is True
    assert res_double.normalized_params["stroke_tia_te"] is True

    # Contrastive override: "except for diabetes"
    note_except = "68yo male. Denies all chronic illnesses except for diabetes."
    res_except = run_grounding_guard(
        spec,
        note_except,
        _cha2ds2_base(
            note_except,
            diabetes={"status": "present", "raw_quote": "diabetes", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_except.passed is True
    assert res_except.normalized_params["diabetes"] is True


def test_invisible_ocr_chars_stripped_with_monotonic_offsets() -> None:
    note = "58yo male. Crea\u00adtinine 1.\u200b2\ufeff mg/dL."
    norm, mapping = normalize_with_mapping(note)
    assert "creatinine 1.2 mg/dl" in norm
    assert len(norm) == len(mapping)
    assert mapping == sorted(mapping)

    spec = get_calculator_spec("ckd_epi_2021_cr")
    res = run_grounding_guard(
        spec,
        note,
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "58yo", "value": 58.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "Creatinine 1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
        },
    )
    assert res.passed is True
    cr_span = next(s for s in res.verified_spans if s.field_name == "creatinine")
    sliced = note[cr_span.start_offset : cr_span.end_offset]
    assert sliced.startswith("Crea")
    assert sliced.endswith("mg/dL")


def test_analyte_anchor_mismatch_on_dense_lab_lines() -> None:
    spec = get_calculator_spec("ckd_epi_2021_cr")

    # Compact lab line: nearest anchor before 1.2 is Cr -> PASS
    note_ok = "58yo male. BMP: Na 140 / K 4.2 / Cr 1.2 mg/dL."
    res_ok = run_grounding_guard(
        spec,
        note_ok,
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "58yo", "value": 58.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
        },
    )
    assert res_ok.passed is True

    # Dense line: Cr is within 60 chars left of 0.8, but nearest anchor is Bilirubin -> FAIL
    note_dense = "58yo male. BMP: Na 140 / K 4.2 / Cr 1.2 / Bilirubin 0.8 mg/dL."
    res_mismatch = run_grounding_guard(
        spec,
        note_dense,
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "58yo", "value": 58.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "0.8 mg/dL",
                "value": 0.8,
                "unit": "mg/dL",
            },
        },
    )
    assert res_mismatch.passed is False
    assert any(
        v.field_name == "creatinine" and v.code == "analyte_anchor_mismatch"
        for v in res_mismatch.violations
    )

    # Tabular numeric value with no local competing anchor -> PASS (negative-conflict mode)
    note_table = "58yo male. Admission table row: 1.2 mg/dL."
    res_table = run_grounding_guard(
        spec,
        note_table,
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "58yo", "value": 58.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
        },
    )
    assert res_table.passed is True


def test_symmetric_absent_verification_and_normal_antonyms() -> None:
    # 1. Valid normal antonym ("alert and oriented") passes confusion=absent
    spec_curb = get_calculator_spec("curb_65")
    note_alert = (
        "70yo patient is alert and oriented. BUN 18 mg/dL, RR 20 breaths/min, BP 120/75 mmHg."
    )
    res_alert = run_grounding_guard(
        spec_curb,
        note_alert,
        {
            "confusion": {
                "status": "absent",
                "raw_quote": "alert and oriented",
                "value": False,
            },
            "bun": {
                "status": "present",
                "raw_quote": "BUN 18 mg/dL",
                "value": 18.0,
                "unit": "mg/dL",
            },
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "RR 20 breaths/min",
                "value": 20.0,
                "unit": "breaths/min",
            },
            "sbp": {
                "status": "present",
                "raw_quote": "BP 120/75 mmHg",
                "value": 120.0,
                "unit": "mmHg",
            },
            "dbp": {
                "status": "present",
                "raw_quote": "BP 120/75 mmHg",
                "value": 75.0,
                "unit": "mmHg",
            },
            "age": {"status": "present", "raw_quote": "70yo", "value": 70.0, "unit": "years"},
        },
    )
    assert res_alert.passed is True
    assert res_alert.normalized_params["confusion"] is False

    # 2. Positive mention without negation ("history of CHF") rejected for chf=absent
    spec_cha = get_calculator_spec("cha2ds2_vasc")
    note_chf = "68yo male with history of CHF."
    res_bad_absent = run_grounding_guard(
        spec_cha,
        note_chf,
        _cha2ds2_base(
            note_chf,
            chf={"status": "absent", "raw_quote": "history of CHF", "value": False},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_bad_absent.passed is False
    assert any(
        v.field_name == "chf" and v.code == "absent_without_negation_evidence"
        for v in res_bad_absent.violations
    )

    # 3. Threshold/temporal criterion (calf_swelling_gt_3cm) negated by measurement -> PASS
    spec_dvt = get_calculator_spec("wells_dvt")
    note_dvt = "Exam shows calf difference 1.4 cm between legs."
    dvt_params = {
        f.name: (
            {"status": "not_mentioned", "raw_quotes": [], "rationale": "n/a", "value": None}
            if f.field_kind == "clinical_judgment"
            else {"status": "not_mentioned", "raw_quote": None, "value": None}
        )
        for f in spec_dvt.fields
    }
    dvt_params["calf_swelling_gt_3cm"] = {
        "status": "absent",
        "raw_quote": "calf difference 1.4 cm",
        "value": False,
    }
    res_dvt = run_grounding_guard(
        spec_dvt,
        note_dvt,
        dvt_params,
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_dvt.passed is True
    assert res_dvt.normalized_params["calf_swelling_gt_3cm"] is False


def test_unicode_non_breaking_hyphen_and_contrastive_but_and_temporally_unresolved() -> None:
    spec_cha = get_calculator_spec("cha2ds2_vasc")

    # 1. Unicode non-breaking hyphen \u2011 normalized to "-" -> blocks non\u2011diabetic
    note_nbh = "68yo male, non\u2011diabetic, with HTN."
    norm, mapping = normalize_with_mapping(note_nbh)
    assert "non-diabetic" in norm
    assert len(norm) == len(mapping)
    res_nbh = run_grounding_guard(
        spec_cha,
        note_nbh,
        _cha2ds2_base(
            note_nbh,
            diabetes={"status": "present", "raw_quote": "diabetic", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_nbh.passed is False
    assert any(v.code == "negated_criterion_marked_true" for v in res_nbh.violations)

    # 2. Contrastive ", but has diabetes" resets left negation scope
    note_but = "68yo male. No evidence of CHF, but has diabetes."
    res_but = run_grounding_guard(
        spec_cha,
        note_but,
        _cha2ds2_base(
            note_but,
            diabetes={"status": "present", "raw_quote": "diabetes", "value": True},
        ),
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert res_but.passed is True
    assert res_but.normalized_params["diabetes"] is True

    # 3. Lone post-treatment lab under admission_baseline -> warning temporally_unresolved
    spec_ckd = get_calculator_spec("ckd_epi_2021_cr")
    note_lone = "58yo male. Creatinine 1.8 mg/dL at discharge."
    res_temp = run_grounding_guard(
        spec_ckd,
        note_lone,
        {
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "age": {"status": "present", "raw_quote": "58yo", "value": 58.0, "unit": "years"},
            "creatinine": {
                "status": "present",
                "raw_quote": "Creatinine 1.8 mg/dL",
                "value": 1.8,
                "unit": "mg/dL",
            },
        },
        temporal_mode="admission_baseline",
    )
    assert res_temp.passed is True
    assert res_temp.status == "PASS_WITH_FLAGS"
    assert res_temp.temporal_resolution == "temporally_unresolved"
    assert any(f.flag_code == "temporally_unresolved" for f in res_temp.clinical_flags)


def test_creatinine_anchor_accepts_cre_abbrev_and_conjunctive_respectively() -> None:
    spec_ckd = get_calculator_spec("ckd_epi_2021_cr")

    # 1. "Cre was 1.66 mg/dL" following urea nitrogen (grpo_47 pattern)
    note_cre = (
        "A 47-year-old man presented with edema. "
        "Total protein was 6.0 g/dL, albumin was 2.7 g/dL, urea nitrogen was 23 mg/dL, "
        "and Cre was 1.66 mg/dL."
    )
    res_cre = run_grounding_guard(
        spec_ckd,
        note_cre,
        {
            "sex": {"status": "present", "raw_quote": "man", "value": "Male"},
            "age": {
                "status": "present",
                "raw_quote": "47-year-old",
                "value": 47.0,
                "unit": "years",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "Cre was 1.66 mg/dL",
                "value": 1.66,
                "unit": "mg/dL",
            },
        },
    )
    assert res_cre.passed is True, res_cre.violations

    # 2. Conjunctive "serum creatinine and BUN ... respectively" (grpo_110 pattern)
    note_resp = (
        "An 18-year-old man was admitted. "
        "Serum creatinine and BUN levels were elevated at 7.51 mg/dL "
        "(reference range: 0.40-1.20 mg/dL) "
        "and 55.2 mg/dL (reference range: 8.0-20.0 mg/dL), respectively."
    )
    res_resp = run_grounding_guard(
        spec_ckd,
        note_resp,
        {
            "sex": {"status": "present", "raw_quote": "man", "value": "Male"},
            "age": {
                "status": "present",
                "raw_quote": "18-year-old",
                "value": 18.0,
                "unit": "years",
            },
            "creatinine": {
                "status": "present",
                "raw_quote": "serum creatinine and BUN levels were elevated at 7.51 mg/dL",
                "value": 7.51,
                "unit": "mg/dL",
            },
        },
    )
    assert res_resp.passed is True, res_resp.violations


def test_gate1_closes_absent_forgery_and_status_value_mismatch() -> None:
    from paracelsus_harness.guards.anchors import match_boolean_anchor

    # Hole A: 6 real negative cases from task-288 -> REJECT
    neg_cases = [
        ("wells_pe", "clinical_dvt_signs", "Patient has no medical history.", "no medical history"),
        (
            "wells_pe",
            "clinical_dvt_signs",
            "Exam showed no inguinal lymphadenopathy.",
            "no inguinal lymphadenopathy",
        ),
        (
            "wells_pe",
            "clinical_dvt_signs",
            "The rest of the physical examinations were unremarkable.",
            "The rest of the physical examinations were unremarkable.",
        ),
        (
            "wells_dvt",
            "active_cancer",
            "He has no known thrombophilia.",
            "no known thrombophilia",
        ),
        (
            "wells_dvt",
            "major_surgery_12w",
            "She reports no recent long-distance travel.",
            "no recent long-distance travel",
        ),
        (
            "heart_score",
            "hypertension",
            "He denied personal cardiac or pulmonary disease history.",
            "denied personal cardiac or pulmonary disease history",
        ),
    ]
    for slug, fld, note, quote in neg_cases:
        spec = get_calculator_spec(slug)
        res = run_grounding_guard(
            spec,
            note,
            {fld: {"status": "absent", "raw_quote": quote, "value": False}},
            missing_criterion_policy="benchmark_zero_fill",
        )
        assert any(
            v.field_name == fld and v.code == "absent_without_negation_evidence"
            for v in res.violations
        ), f"Expected absent reject for {slug}.{fld} <- {quote!r}, got {res.violations}"

    # Hole B: status='present' with value=False (sft_2745) -> REJECT
    spec_pe = get_calculator_spec("wells_pe")
    res_b = run_grounding_guard(
        spec_pe,
        "He had no previous surgeries performed. HR 90 bpm.",
        {
            "heart_rate": {
                "status": "present",
                "raw_quote": "HR 90 bpm",
                "value": 90.0,
                "unit": "bpm",
            },
            "surgery_4w": {
                "status": "present",
                "raw_quote": "He had no previous surgeries performed.",
                "value": False,
            },
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert any(
        v.field_name == "surgery_4w" and v.code == "value_not_in_quote" for v in res_b.violations
    )

    # status='not_mentioned' with value=False (sft_unans_2976) -> REJECT
    res_nm = run_grounding_guard(
        spec_pe,
        "HR 90 bpm.",
        {
            "heart_rate": {
                "status": "present",
                "raw_quote": "HR 90 bpm",
                "value": 90.0,
                "unit": "bpm",
            },
            "hemoptysis": {"status": "not_mentioned", "raw_quote": None, "value": False},
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert any(
        v.field_name == "hemoptysis" and v.code == "value_not_in_quote" for v in res_nm.violations
    )

    # Positive controls for absent
    pos_cases = [
        ("wells_dvt", "active_cancer", "She specifically denies malignancy.", "denies malignancy"),
        (
            "wells_dvt",
            "prior_dvt",
            "He has no previous venous thromboembolism.",
            "no previous venous thromboembolism",
        ),
        (
            "wells_dvt",
            "prior_dvt",
            "He has no prior history of clots in legs or lungs.",
            "no prior history of clots in legs or lungs",
        ),
    ]
    for slug, fld, note, quote in pos_cases:
        spec = get_calculator_spec(slug)
        res = run_grounding_guard(
            spec,
            note,
            {fld: {"status": "absent", "raw_quote": quote, "value": False}},
            missing_criterion_policy="benchmark_zero_fill",
        )
        assert not any(v.field_name == fld for v in res.violations), res.violations

    # Boundary-safe match_boolean_anchor negative tests
    assert not match_boolean_anchor("surgeries performed", ["pe"])
    assert not match_boolean_anchor("mild pain for one minute", ["mi"])
    assert not match_boolean_anchor("heart rate 110 bpm", ["bp"])
    assert not match_boolean_anchor("hdl cholesterol 55", ["hd"])
    assert not match_boolean_anchor("successful procedure", ["scc"])
    dvt_terms = get_calculator_spec("wells_pe").field_map["clinical_dvt_signs"].anchor_terms
    assert not match_boolean_anchor("lower limb pulses intact", dvt_terms)


def test_negation_non_seminomatous_allowed_but_non_tender_rejected() -> None:
    spec_dvt = get_calculator_spec("wells_dvt")
    note_ok = "Newly diagnosed stage IIIB non-seminomatous germ-cell tumor of the right testis."
    res_ok = run_grounding_guard(
        spec_dvt,
        note_ok,
        {
            "active_cancer": {
                "status": "present",
                "raw_quote": "non-seminomatous germ-cell tumor",
                "value": True,
            }
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert not any(v.field_name == "active_cancer" for v in res_ok.violations), res_ok.violations

    note_neg = "Physical exam showed a soft, non-tender calf."
    res_neg = run_grounding_guard(
        spec_dvt,
        note_neg,
        {
            "localized_tenderness": {
                "status": "present",
                "raw_quote": "non-tender calf",
                "value": True,
            }
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert any(
        v.field_name == "localized_tenderness" and v.code == "negated_criterion_marked_true"
        for v in res_neg.violations
    )


def test_absent_clause_boundary_splits_comma_semicolon_but_keeps_colon() -> None:
    spec_cha = get_calculator_spec("cha2ds2_vasc")

    # Negative: comma isolates "No comorbidities" from neighboring "BP 120/80"
    note_comma = "65-year-old male. No comorbidities, BP 120/80 mmHg."
    res_comma = run_grounding_guard(
        spec_cha,
        note_comma,
        {
            "age": {"status": "present", "raw_quote": "65-year-old", "value": 65, "unit": "years"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "hypertension": {
                "status": "absent",
                "raw_quote": "No comorbidities",
                "value": False,
            },
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert any(
        v.field_name == "hypertension" and v.code == "absent_without_negation_evidence"
        for v in res_comma.violations
    )

    # Positive: colon is preserved so checklist pair "Hypertension: none" anchors "none"
    note_colon = "65-year-old male. Hypertension: none; Diabetes: none."
    res_colon = run_grounding_guard(
        spec_cha,
        note_colon,
        {
            "age": {"status": "present", "raw_quote": "65-year-old", "value": 65, "unit": "years"},
            "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
            "hypertension": {
                "status": "absent",
                "raw_quote": "none",
                "value": False,
            },
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    assert not any(
        v.field_name == "hypertension" for v in res_colon.violations
    ), res_colon.violations
    assert res_colon.normalized_params["hypertension"] is False


def test_numeric_not_mentioned_rejects_dirty_unit_value_or_quote() -> None:
    spec_ag = get_calculator_spec("anion_gap")
    note = "Sodium 140 mEq/L, chloride 100 mEq/L."
    base_params: dict[str, dict[str, object]] = {
        "sodium": {
            "status": "present",
            "raw_quote": "Sodium 140 mEq/L",
            "value": 140,
            "unit": "mEq/L",
        },
        "chloride": {
            "status": "present",
            "raw_quote": "chloride 100 mEq/L",
            "value": 100,
            "unit": "mEq/L",
        },
    }
    res_unit = run_grounding_guard(
        spec_ag,
        note,
        {
            **base_params,
            "bicarbonate": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": "mEq/L",
            },
        },
    )
    assert any(
        v.field_name == "bicarbonate" and v.code == "value_not_in_quote"
        for v in res_unit.violations
    )
    res_quote = run_grounding_guard(
        spec_ag,
        note,
        {
            **base_params,
            "bicarbonate": {
                "status": "not_mentioned",
                "raw_quote": "Sodium 140",
                "value": None,
                "unit": None,
            },
        },
    )
    assert any(
        v.field_name == "bicarbonate" and v.code == "quote_not_found"
        for v in res_quote.violations
    )


def test_meld_na_cvvhd_absent_accepts_rrt_and_hemodialysis_anchors() -> None:
    spec_meld = get_calculator_spec("meld_na_2016")
    for note, quote in (
        (
            "Patient has never undergone chronic or intermittent renal replacement therapy.",
            "never undergone chronic or intermittent renal replacement therapy",
        ),
        (
            "The patient has never undergone hemodialysis.",
            "The patient has never undergone hemodialysis",
        ),
        (
            "No history of RRT in the past week.",
            "No history of RRT",
        ),
    ):
        res = run_grounding_guard(
            spec_meld,
            note,
            {
                "cvvhd_24h_past_week": {
                    "status": "absent",
                    "raw_quote": quote,
                    "value": False,
                }
            },
            missing_criterion_policy="benchmark_zero_fill",
        )
        assert not any(
            v.field_name == "cvvhd_24h_past_week" for v in res.violations
        ), (quote, res.violations)
        assert res.normalized_params["cvvhd_24h_past_week"] is False


def test_units_accept_standard_gm_dl_and_mm_l_aliases() -> None:
    from paracelsus_harness.guards.pipeline import run_all_guards

    spec_ca = get_calculator_spec("corrected_calcium")
    note = "Serum calcium 2.5 mM/L and serum albumin of 3.4 gm/dL on admission."
    res = run_all_guards(
        spec_ca,
        note,
        {
            "calcium": {
                "status": "present",
                "raw_quote": "calcium 2.5 mM/L",
                "value": 2.5,
                "unit": "mM/L",
            },
            "albumin": {
                "status": "present",
                "raw_quote": "albumin of 3.4 gm/dL",
                "value": 3.4,
                "unit": "gm/dL",
            },
        },
    )
    assert res.passed is True, res.violations
    assert abs(float(res.normalized_params["calcium"]) - 2.5 * 4.008) < 1e-3
    assert abs(float(res.normalized_params["albumin"]) - 3.4) < 1e-6


def test_boolean_present_false_repair_message_and_no_not_mentioned() -> None:
    spec_heart = get_calculator_spec("heart_score")
    note = "62-year-old male with chest pain. History of hypertension, no diabetes mellitus."

    res_false = run_grounding_guard(
        spec_heart,
        note,
        {
            "diabetes": {
                "status": "present",
                "raw_quote": "no diabetes mellitus",
                "value": False,
            }
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    diabetes_violations = [v for v in res_false.violations if v.field_name == "diabetes"]
    assert len(diabetes_violations) == 1
    v = diabetes_violations[0]
    assert v.code == "value_not_in_quote"
    assert "status='absent'" in v.message
    assert "value=false" in v.message
    assert "raw_quote" in v.message
    assert "not_mentioned" not in v.message

    # Non-False invalid value (e.g. None) preserves the generic requires value=true message
    res_none = run_grounding_guard(
        spec_heart,
        note,
        {
            "hypertension": {
                "status": "present",
                "raw_quote": "hypertension",
                "value": None,
            }
        },
        missing_criterion_policy="benchmark_zero_fill",
    )
    htn_violations = [v for v in res_none.violations if v.field_name == "hypertension"]
    assert len(htn_violations) == 1
    assert htn_violations[0].code == "value_not_in_quote"
    assert "requires value=true" in htn_violations[0].message


def test_heart_score_normal_ctrl_02_two_turn_repair_and_fail_closed() -> None:
    import json

    from paracelsus_harness.adapters.replay import ReplayAdapter
    from paracelsus_harness.engine import ParacelsusEngine

    note = (
        "62-year-old man presents with substernal chest discomfort concerning for moderately "
        "suspicious angina. Past medical history includes hypertension and hypercholesterolemia. "
        "He has no diabetes mellitus, no obesity, never smoker, no atherosclerotic disease, "
        "and no family history of premature CVD. 12-lead ECG is normal. Initial troponin is "
        "within normal limits (<= URL)."
    )

    def _build_payload(negated_status: str) -> str:
        return json.dumps(
            {
                "parameters": {
                    "suspicion_history": {
                        "status": "present",
                        "raw_quotes": ["moderately suspicious angina"],
                        "value": "Moderately suspicious",
                    },
                    "ecg": {
                        "status": "present",
                        "raw_quotes": ["12-lead ECG is normal"],
                        "value": "Normal",
                    },
                    "age": {
                        "status": "present",
                        "raw_quote": "62-year-old",
                        "value": 62,
                        "unit": "years",
                    },
                    "initial_troponin": {
                        "status": "present",
                        "raw_quotes": ["Initial troponin is within normal limits (<= URL)"],
                        "value": "less than or equal to normal limit",
                    },
                    "hypertension": {
                        "status": "present",
                        "raw_quote": "hypertension",
                        "value": True,
                    },
                    "hypercholesterolemia": {
                        "status": "present",
                        "raw_quote": "hypercholesterolemia",
                        "value": True,
                    },
                    "atherosclerotic_disease": {
                        "status": negated_status,
                        "raw_quote": "no atherosclerotic disease",
                        "value": False,
                    },
                    "diabetes": {
                        "status": negated_status,
                        "raw_quote": "no diabetes mellitus",
                        "value": False,
                    },
                    "obesity": {
                        "status": negated_status,
                        "raw_quote": "no obesity",
                        "value": False,
                    },
                    "smoking": {
                        "status": negated_status,
                        "raw_quote": "never smoker",
                        "value": False,
                    },
                    "family_history_premature_cvd": {
                        "status": negated_status,
                        "raw_quote": "no family history of premature CVD",
                        "value": False,
                    },
                }
            }
        )

    turn0_bad = _build_payload("present")
    turn1_fixed = _build_payload("absent")

    # Branch 1: Turn 0 fails with updated hint -> Turn 1 repairs to status='absent' -> ANSWERED 3.0
    engine_ok = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[turn0_bad, turn1_fixed]),
        model_id="test-replay",
        max_repair_turns=2,
    )
    out_ok = engine_ok.run_case(
        case_id="live_v046_heart_normal_ctrl_02",
        calculator_id="heart_score",
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )
    assert out_ok.outcome == "ANSWERED"
    assert out_ok.calculated_answer == 3.0
    assert len(out_ok.turns) == 2
    assert out_ok.turns[0].guard_result.passed is False
    feedback = out_ok.turns[0].repair_feedback_sent or ""
    assert "cannot have status='present' with value=false" in feedback
    assert "set status='absent', value=false" in feedback
    assert out_ok.turns[1].guard_result.passed is True
    assert out_ok.turns[1].guard_result.violations == []

    # Branch 2: Fail-closed — repeating status='present', value=false on Turn 1 must still ABSTAIN
    engine_fail = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[turn0_bad, turn0_bad]),
        model_id="test-replay",
        max_repair_turns=2,
    )
    out_fail = engine_fail.run_case(
        case_id="live_v046_heart_normal_ctrl_02_fail",
        calculator_id="heart_score",
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )
    assert out_fail.outcome == "ABSTAIN"
    assert out_fail.calculated_answer is None
    assert out_fail.turns[-1].guard_result.passed is False
    assert any(
        v.field_name == "diabetes" and v.code == "value_not_in_quote"
        for v in out_fail.turns[-1].guard_result.violations
    )
