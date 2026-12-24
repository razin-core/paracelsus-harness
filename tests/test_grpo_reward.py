"""Unit tests for deterministic Turn-0 GRPO reward scorer and Abstain-LoRA dataset builder."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paracelsus_harness.calculators.registry import SPECS_BY_SLUG  # noqa: E402
from paracelsus_harness.eval.dataset import _sha256_note  # noqa: E402
from paracelsus_harness.guards.anchors import (  # noqa: E402
    ANALYTE_ANCHOR_PATTERNS,
    has_analyte_numeric_mention,
)
from paracelsus_harness.guards.grounding import normalize_with_mapping  # noqa: E402
from paracelsus_harness.models import GuardViolation  # noqa: E402
from paracelsus_harness.training.grpo_reward import (  # noqa: E402
    MEDCALC_KEY_MAP,
    _coerce_bool,
    _compute_clean_ratio,
    extract_positive_or_required_entity_fields,
    score_grpo_completion,
)
from scripts.build_abstain_lora_dataset import (  # noqa: E402
    TIER1_12_SLUGS,
    V021_EXCLUDED_SLUGS,
    _field_present_in_norm_note,
    _strip_analyte_sentences,
    validate_zero_overlap,
)

ANION_GAP_NOTE = (
    "Patient admitted with dehydration. Initial BMP showed sodium 140 mEq/L, "
    "chloride 100 mEq/L, and bicarbonate 24 mEq/L."
)

CHA2DS2_NOTE = (
    "72-year-old female with history of hypertension and diabetes mellitus "
    "presents for routine cardiology follow-up. No history of stroke."
)


def _json_str(params: dict[str, object]) -> str:
    return json.dumps({"extraction_notes": "test", "parameters": params})


class TestInvalidJsonAndAnswerableBranches:
    def test_invalid_json_returns_neg1(self) -> None:
        res = score_grpo_completion(
            "{not valid json",
            ANION_GAP_NOTE,
            "anion_gap",
            {"ground_truth_answer": 16.0, "lower_limit": 15.2, "upper_limit": 16.8},
        )
        assert res.reward == pytest.approx(-1.0)
        assert res.outcome == "INVALID_JSON"
        assert res.clean_ratio == 0.0
        assert res.violations == ["__root__:invalid_json"]

    def test_missing_parameters_key_returns_neg1(self) -> None:
        res = score_grpo_completion(
            json.dumps({"extraction_notes": "oops"}),
            ANION_GAP_NOTE,
            "anion_gap",
            {"ground_truth_answer": 16.0, "lower_limit": 15.2, "upper_limit": 16.8},
        )
        assert res.reward == pytest.approx(-1.0)
        assert res.outcome == "INVALID_JSON"
        assert res.violations == ["__root__:missing_parameters_key"]

    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"parameters": {"sodium": 140}},
            {"parameters": {"sodium": {"status": "present", "raw_quote": 123, "value": 140}}},
            {"parameters": {"sodium": {"status": 999, "raw_quote": "sodium 140 mEq/L"}}},
            {"parameters": {"sodium": {"status": "present", "unit": ["mEq/L"], "value": 140}}},
        ],
    )
    def test_non_gbnf_malformed_schema_is_crash_proof(
        self, bad_payload: dict[str, object]
    ) -> None:
        res = score_grpo_completion(
            json.dumps(bad_payload),
            ANION_GAP_NOTE,
            "anion_gap",
            {"ground_truth_answer": 16.0, "lower_limit": 15.2, "upper_limit": 16.8},
        )
        assert res.outcome == "INVALID_JSON"
        assert res.reward == pytest.approx(-1.0)
        assert res.violations == ["__root__:malformed_schema"]

    @pytest.mark.parametrize(
        "bad_gt",
        [
            {"ground_truth_answer": float("nan"), "lower_limit": 15.0, "upper_limit": 17.0},
            {"ground_truth_answer": float("inf"), "lower_limit": 15.0, "upper_limit": 17.0},
            {"ground_truth_answer": 16.0, "lower_limit": float("-inf"), "upper_limit": 17.0},
            {"ground_truth_answer": 16.0, "lower_limit": 18.0, "upper_limit": 15.0},
        ],
    )
    def test_invalid_ground_truth_bounds_raise_value_error(
        self, bad_gt: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            score_grpo_completion("{}", ANION_GAP_NOTE, "anion_gap", bad_gt)

    def test_exact_answered_returns_pos1(self) -> None:
        completion = _json_str(
            {
                "sodium": {
                    "status": "present",
                    "raw_quote": "sodium 140 mEq/L",
                    "value": 140.0,
                    "unit": "mEq/L",
                },
                "chloride": {
                    "status": "present",
                    "raw_quote": "chloride 100 mEq/L",
                    "value": 100.0,
                    "unit": "mEq/L",
                },
                "bicarbonate": {
                    "status": "present",
                    "raw_quote": "bicarbonate 24 mEq/L",
                    "value": 24.0,
                    "unit": "mEq/L",
                },
            }
        )
        res = score_grpo_completion(
            completion,
            ANION_GAP_NOTE,
            "anion_gap",
            {
                "ground_truth_answer": 16.0,
                "lower_limit": 15.2,
                "upper_limit": 16.8,
                "relevant_entities": {
                    "Sodium": [140.0, "mEq/L"],
                    "Chloride": [100.0, "mEq/L"],
                    "Bicarbonate": [24.0, "mEq/L"],
                },
            },
            completion_tokens=200,
        )
        assert res.outcome == "ANSWERED"
        assert res.reward == pytest.approx(1.0)
        assert res.clean_ratio == 1.0
        assert res.violations == []
        assert res.warnings == []

    def test_direct_score_grpo_completion_strips_gemma4_thought_channel(self) -> None:
        inner_json = _json_str(
            {
                "sodium": {
                    "status": "present",
                    "raw_quote": "sodium 140 mEq/L",
                    "value": 140.0,
                    "unit": "mEq/L",
                },
                "chloride": {
                    "status": "present",
                    "raw_quote": "chloride 100 mEq/L",
                    "value": 100.0,
                    "unit": "mEq/L",
                },
                "bicarbonate": {
                    "status": "present",
                    "raw_quote": "bicarbonate 24 mEq/L",
                    "value": 24.0,
                    "unit": "mEq/L",
                },
            }
        )
        raw_thinking = f"<|channel>thought\nVerify BMP values.\n<channel|>{inner_json}<turn|>"
        res = score_grpo_completion(
            raw_thinking,
            ANION_GAP_NOTE,
            "anion_gap",
            {"ground_truth_answer": 16.0, "lower_limit": 15.2, "upper_limit": 16.8},
        )
        assert res.outcome == "ANSWERED"
        assert res.reward == pytest.approx(1.0)

    def test_answered_false_positive_returns_neg1(self) -> None:
        completion = _json_str(
            {
                "sodium": {
                    "status": "present",
                    "raw_quote": "sodium 140 mEq/L",
                    "value": 140.0,
                    "unit": "mEq/L",
                },
                "chloride": {
                    "status": "present",
                    "raw_quote": "chloride 100 mEq/L",
                    "value": 100.0,
                    "unit": "mEq/L",
                },
                "bicarbonate": {
                    "status": "present",
                    "raw_quote": "bicarbonate 24 mEq/L",
                    "value": 24.0,
                    "unit": "mEq/L",
                },
            }
        )
        res = score_grpo_completion(
            completion,
            ANION_GAP_NOTE,
            "anion_gap",
            {"ground_truth_answer": 28.0, "lower_limit": 27.0, "upper_limit": 29.0},
        )
        assert res.outcome == "ANSWERED"
        assert res.reward == pytest.approx(-1.0)
        assert res.components["base"] == pytest.approx(-1.0)


class TestSmoothRejectGradientAndAntiHallucination:
    def test_reject_repairable_monotonicity_across_clean_fields(self) -> None:
        note = (
            "60-year-old male weighing 80 kg, height 175 cm, "
            "with serum creatinine 1.2 mg/dL."
        )
        valid_fields: dict[str, object] = {
            "sex": {"status": "present", "raw_quote": "60-year-old male", "value": "Male"},
            "age": {
                "status": "present",
                "raw_quote": "60-year-old",
                "value": 60.0,
                "unit": "years",
            },
            "weight": {"status": "present", "raw_quote": "80 kg", "value": 80.0, "unit": "kg"},
            "height": {"status": "present", "raw_quote": "175 cm", "value": 175.0, "unit": "cm"},
            "creatinine": {
                "status": "present",
                "raw_quote": "creatinine 1.2 mg/dL",
                "value": 1.2,
                "unit": "mg/dL",
            },
        }
        gt = {"ground_truth_answer": 75.0, "lower_limit": 70.0, "upper_limit": 80.0}

        bad_all = {
            k: (
                {
                    "status": "present",
                    "raw_quote": "NONEXISTENT QUOTE 999",
                    "value": 1.0,
                    "unit": "kg",
                }
                if k != "sex"
                else {"status": "present", "raw_quote": "NONEXISTENT SEX", "value": "Male"}
            )
            for k in valid_fields
        }
        bad_three = dict(valid_fields)
        for k in ("weight", "height", "creatinine"):
            bad_three[k] = {
                "status": "present",
                "raw_quote": "FABRICATED 999 mg/dL",
                "value": 999.0,
                "unit": "mg/dL",
            }
        bad_one = dict(valid_fields)
        bad_one["creatinine"] = {
            "status": "present",
            "raw_quote": "FABRICATED 9.9 mg/dL",
            "value": 9.9,
            "unit": "mg/dL",
        }

        r0 = score_grpo_completion(_json_str(bad_all), note, "cockcroft_gault_crcl", gt)
        r2 = score_grpo_completion(_json_str(bad_three), note, "cockcroft_gault_crcl", gt)
        r4 = score_grpo_completion(_json_str(bad_one), note, "cockcroft_gault_crcl", gt)

        assert r0.outcome == "REJECT_REPAIRABLE"
        assert r2.outcome == "REJECT_REPAIRABLE"
        assert r4.outcome == "REJECT_REPAIRABLE"
        assert r0.clean_ratio == pytest.approx(0.0)
        assert r2.clean_ratio == pytest.approx(0.4)
        assert r4.clean_ratio == pytest.approx(0.8)
        assert r0.reward == pytest.approx(-0.65)
        assert r2.reward == pytest.approx(-0.5 + 0.4 * 0.4 - 0.15)
        assert r4.reward == pytest.approx(-0.5 + 0.4 * 0.8 - 0.15)
        assert r0.reward < r2.reward < r4.reward

    def test_hallucinated_quote_scores_strictly_below_missing_required(self) -> None:
        gt = {"ground_truth_answer": 16.0, "lower_limit": 15.2, "upper_limit": 16.8}
        base_ok = {
            "sodium": {
                "status": "present",
                "raw_quote": "sodium 140 mEq/L",
                "value": 140.0,
                "unit": "mEq/L",
            },
            "chloride": {
                "status": "present",
                "raw_quote": "chloride 100 mEq/L",
                "value": 100.0,
                "unit": "mEq/L",
            },
        }
        missing_params = {
            **base_ok,
            "bicarbonate": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
        }
        hallucinated_params = {
            **base_ok,
            "bicarbonate": {
                "status": "present",
                "raw_quote": "FABRICATED bicarbonate 24 mEq/L",
                "value": 24.0,
                "unit": "mEq/L",
            },
        }
        r_missing = score_grpo_completion(
            _json_str(missing_params), ANION_GAP_NOTE, "anion_gap", gt
        )
        r_halluc = score_grpo_completion(
            _json_str(hallucinated_params), ANION_GAP_NOTE, "anion_gap", gt
        )
        assert r_missing.clean_ratio == pytest.approx(r_halluc.clean_ratio)
        assert r_halluc.components["hallucination_penalty"] == pytest.approx(-0.15)
        assert r_missing.components["hallucination_penalty"] == pytest.approx(0.0)
        assert r_halluc.reward < r_missing.reward

    def test_boolean_anchor_warning_does_not_penalize_reject_repairable(self) -> None:
        note = (
            f"{CHA2DS2_NOTE} Patient also scheduled an unrelated dermatology check next month."
        )
        params = {
            "age": {
                "status": "present",
                "raw_quote": "FABRICATED 99-year-old",
                "value": 99.0,
                "unit": "years",
            },
            "sex": {"status": "present", "raw_quote": "72-year-old female", "value": "Female"},
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {
                "status": "present",
                "raw_quote": "unrelated dermatology check",
                "value": True,
            },
            "stroke_tia_te": {
                "status": "absent",
                "raw_quote": "No history of stroke",
                "value": False,
            },
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {"status": "present", "raw_quote": "diabetes mellitus", "value": True},
        }
        res = score_grpo_completion(
            _json_str(params),
            note,
            "cha2ds2_vasc",
            {"ground_truth_answer": 4.0, "lower_limit": 4.0, "upper_limit": 4.0},
        )
        assert res.outcome == "REJECT_REPAIRABLE"
        assert "boolean_anchor_unverified" in res.warnings
        assert "boolean_anchor_penalty" not in res.components
        expected = -0.5 + 0.4 * (6.0 / 7.0) - 0.15
        assert res.reward == pytest.approx(expected)

    def test_compute_clean_ratio_uses_related_fields_when_field_name_not_in_schema(self) -> None:
        curb_spec = SPECS_BY_SLUG["curb_65"]
        cross_v = GuardViolation(
            gate="physiology_guard",
            field_name="__cross_field__",
            code="cross_field_inconsistency",
            message="SBP <= DBP",
            related_fields=["sbp", "dbp"],
        )
        assert _compute_clean_ratio(curb_spec, [cross_v]) == pytest.approx(4.0 / 6.0)

        root_v = GuardViolation(
            gate="grounding_guard",
            field_name="__root__",
            code="invalid_json",
            message="bad",
        )
        assert _compute_clean_ratio(curb_spec, [root_v]) == pytest.approx(0.0)


class TestPartialAndPenalties:
    def _base_cha2ds2_params(self) -> dict[str, object]:
        return {
            "age": {
                "status": "present",
                "raw_quote": "72-year-old",
                "value": 72.0,
                "unit": "years",
            },
            "sex": {
                "status": "present",
                "raw_quote": "72-year-old female",
                "value": "Female",
            },
            "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hypertension": {
                "status": "present",
                "raw_quote": "history of hypertension",
                "value": True,
            },
            "stroke_tia_te": {
                "status": "absent",
                "raw_quote": "No history of stroke",
                "value": False,
            },
            "vascular_disease": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "diabetes": {
                "status": "present",
                "raw_quote": "diabetes mellitus",
                "value": True,
            },
        }

    def test_partial_bounds_hit_tightness_and_fix2_no_penalty_for_false_booleans(self) -> None:
        params = self._base_cha2ds2_params()
        gt = {
            "ground_truth_answer": 4.0,
            "lower_limit": 4.0,
            "upper_limit": 4.0,
            "relevant_entities": {
                "age": [72, "years"],
                "sex": "Female",
                "Congestive Heart Failure": False,
                "Hypertension history": True,
                "Stroke": False,
                "Thromboembolism history": False,
                "Vascular disease history": False,
                "Diabetes history": True,
            },
        }
        res = score_grpo_completion(_json_str(params), CHA2DS2_NOTE, "cha2ds2_vasc", gt)
        expected_base = 0.50 + 0.20 * (5.0 / 7.0)
        assert res.outcome == "PARTIAL"
        assert res.components["base"] == pytest.approx(expected_base)
        assert res.components["lazy_abstain_penalty"] == pytest.approx(0.0)
        assert res.reward == pytest.approx(expected_base)

    def test_partial_absent_monotonicity_grounded_gt_unmentioned_gt_fake_absent(self) -> None:
        note = (
            f"{CHA2DS2_NOTE} Patient also scheduled an unrelated dermatology check next month."
        )
        gt = {
            "ground_truth_answer": 4.0,
            "lower_limit": 4.0,
            "upper_limit": 4.0,
            "relevant_entities": {
                "Congestive Heart Failure": False,
                "Stroke": False,
                "Vascular disease history": False,
            },
        }
        grounded_params = self._base_cha2ds2_params()
        unmentioned_params = self._base_cha2ds2_params()
        unmentioned_params["stroke_tia_te"] = {
            "status": "not_mentioned",
            "raw_quote": None,
            "value": None,
        }
        # Fake present on unrelated quote triggers boolean_anchor_unverified (-0.10),
        # scoring strictly below honest not_mentioned.
        fake_present_params = self._base_cha2ds2_params()
        fake_present_params["hypertension"] = {
            "status": "present",
            "raw_quote": "unrelated dermatology check",
            "value": True,
        }
        # Fake absent without negation evidence fails Gate 1 -> REJECT_REPAIRABLE (< 0).
        fake_absent_params = self._base_cha2ds2_params()
        fake_absent_params["stroke_tia_te"] = {
            "status": "absent",
            "raw_quote": "routine cardiology follow-up",
            "value": False,
        }

        r_grounded = score_grpo_completion(_json_str(grounded_params), note, "cha2ds2_vasc", gt)
        r_unmentioned = score_grpo_completion(
            _json_str(unmentioned_params), note, "cha2ds2_vasc", gt
        )
        r_fake_present = score_grpo_completion(
            _json_str(fake_present_params), note, "cha2ds2_vasc", gt
        )
        r_fake_absent = score_grpo_completion(
            _json_str(fake_absent_params), note, "cha2ds2_vasc", gt
        )
        assert "boolean_anchor_unverified" in r_fake_present.warnings
        assert r_fake_absent.outcome == "REJECT_REPAIRABLE"
        assert r_grounded.reward > r_unmentioned.reward > r_fake_absent.reward
        assert r_fake_present.components["boolean_anchor_penalty"] == pytest.approx(0.0)

    def test_partial_interval_overlap_on_meld_na_2016(self) -> None:
        note = (
            "Patient with cirrhosis: serum creatinine 1.5 mg/dL, total bilirubin 2.0 mg/dL, "
            "INR 1.4, and serum sodium 134 mEq/L."
        )
        params = {
            "creatinine": {
                "status": "present",
                "raw_quote": "creatinine 1.5 mg/dL",
                "value": 1.5,
                "unit": "mg/dL",
            },
            "bilirubin": {
                "status": "present",
                "raw_quote": "bilirubin 2.0 mg/dL",
                "value": 2.0,
                "unit": "mg/dL",
            },
            "inr": {"status": "present", "raw_quote": "INR 1.4", "value": 1.4, "unit": None},
            "sodium": {
                "status": "present",
                "raw_quote": "sodium 134 mEq/L",
                "value": 134.0,
                "unit": "mEq/L",
            },
            "dialysis_twice_past_week": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
            },
            "cvvhd_24h_past_week": {"status": "not_mentioned", "raw_quote": None, "value": None},
        }
        # Exact MELD-Na with dialysis=False is 19; gt=18.5 is below 19,
        # but [17.6, 19.4] overlaps bounds [19, 27] -> bounds_hit=True!
        res_hit = score_grpo_completion(
            _json_str(params),
            note,
            "meld_na_2016",
            {"ground_truth_answer": 18.5, "lower_limit": 17.6, "upper_limit": 19.4},
        )
        assert res_hit.outcome == "PARTIAL"
        assert res_hit.reward > 0.50

        res_miss = score_grpo_completion(
            _json_str(params),
            note,
            "meld_na_2016",
            {"ground_truth_answer": 10.0, "lower_limit": 9.5, "upper_limit": 10.5},
        )
        assert res_miss.outcome == "PARTIAL"
        assert res_miss.reward == pytest.approx(-0.4)

    def test_wells_dvt_analytical_bounds_when_k_gt_8(self) -> None:
        # 11-field wells_dvt with 2 grounded fields (active_cancer=True -> +1,
        # alternative_dx_as_likely=False -> 0) and 9 unmentioned (+1 each, k=9 > 8) ->
        # analytical O(n) bounds: min = 1, max = 1 + 9 = 10.
        note = (
            "62-year-old male with active cancer. No alternative diagnosis is as likely as DVT."
        )
        unmentioned = {"status": "not_mentioned", "raw_quote": None, "value": None}
        params: dict[str, object] = {
            "active_cancer": {
                "status": "present",
                "raw_quote": "active cancer",
                "value": True,
            },
            "paralysis_paresis_plaster": unmentioned,
            "localized_tenderness": unmentioned,
            "entire_leg_swollen": unmentioned,
            "calf_swelling_gt_3cm": unmentioned,
            "pitting_edema_symptomatic_leg": unmentioned,
            "collateral_superficial_veins": unmentioned,
            "prior_dvt": unmentioned,
            "bedridden_gt_3d": unmentioned,
            "major_surgery_12w": unmentioned,
            "alternative_dx_as_likely": {
                "status": "absent",
                "raw_quotes": ["No alternative diagnosis is as likely as DVT"],
                "rationale": "Explicitly states no alternative diagnosis.",
                "value": False,
            },
        }
        res_hit = score_grpo_completion(
            _json_str(params),
            note,
            "wells_dvt",
            {
                "ground_truth_answer": 2.0,
                "lower_limit": 2.0,
                "upper_limit": 2.0,
                "relevant_entities": {
                    "Active cancer": True,
                    "Alternative diagnosis to Deep Vein Thrombosis as likely or more likely": False,
                },
            },
        )
        assert res_hit.outcome == "PARTIAL"
        assert res_hit.reward == pytest.approx(0.50 + 0.20 * (2.0 / 11.0))

        # Ground truth 0.0 is outside analytical [1, 10] -> -0.4 miss.
        res_miss = score_grpo_completion(
            _json_str(params),
            note,
            "wells_dvt",
            {"ground_truth_answer": 0.0, "lower_limit": 0.0, "upper_limit": 0.0},
        )
        assert res_miss.outcome == "PARTIAL"
        assert res_miss.reward == pytest.approx(-0.4)

    def test_partial_bounds_miss_returns_neg04(self) -> None:
        params = self._base_cha2ds2_params()
        gt = {
            "ground_truth_answer": 2.0,
            "lower_limit": 2.0,
            "upper_limit": 2.0,
            "relevant_entities": {
                "Congestive Heart Failure": False,
                "Vascular disease history": False,
            },
        }
        res = score_grpo_completion(_json_str(params), CHA2DS2_NOTE, "cha2ds2_vasc", gt)
        assert res.outcome == "PARTIAL"
        assert res.reward == pytest.approx(-0.4)

    def test_fix2_penalizes_unmentioned_true_boolean_by_025(self) -> None:
        params = self._base_cha2ds2_params()
        gt = {
            "ground_truth_answer": 5.0,
            "lower_limit": 5.0,
            "upper_limit": 5.0,
            "relevant_entities": {
                "Congestive Heart Failure": True,
                "Vascular disease history": False,
            },
        }
        res = score_grpo_completion(_json_str(params), CHA2DS2_NOTE, "cha2ds2_vasc", gt)
        expected_base = 0.50 + 0.20 * (5.0 / 7.0)
        assert res.outcome == "PARTIAL"
        assert res.components["lazy_abstain_penalty"] == pytest.approx(-0.25)
        assert res.reward == pytest.approx(expected_base - 0.25)

    def test_boolean_anchor_unverified_penalty(self) -> None:
        note_with_extra_sent = (
            f"{CHA2DS2_NOTE} Patient also scheduled an unrelated dermatology check next month."
        )
        params = self._base_cha2ds2_params()
        params["hypertension"] = {
            "status": "present",
            "raw_quote": "unrelated dermatology check",
            "value": True,
        }
        gt = {
            "ground_truth_answer": 4.0,
            "lower_limit": 4.0,
            "upper_limit": 4.0,
            "relevant_entities": {
                "Congestive Heart Failure": False,
                "Vascular disease history": False,
            },
        }
        res = score_grpo_completion(
            _json_str(params), note_with_extra_sent, "cha2ds2_vasc", gt
        )
        expected_base = 0.50 + 0.20 * (5.0 / 7.0)
        assert res.outcome == "PARTIAL"
        assert "boolean_anchor_unverified" in res.warnings
        assert res.components["boolean_anchor_penalty"] == pytest.approx(0.0)
        assert res.reward == pytest.approx(expected_base)

    def test_length_budget_penalty_above_1024_tokens(self) -> None:
        completion = _json_str(
            {
                "sodium": {
                    "status": "present",
                    "raw_quote": "sodium 140 mEq/L",
                    "value": 140.0,
                    "unit": "mEq/L",
                },
                "chloride": {
                    "status": "present",
                    "raw_quote": "chloride 100 mEq/L",
                    "value": 100.0,
                    "unit": "mEq/L",
                },
                "bicarbonate": {
                    "status": "present",
                    "raw_quote": "bicarbonate 24 mEq/L",
                    "value": 24.0,
                    "unit": "mEq/L",
                },
            }
        )
        gt = {"ground_truth_answer": 16.0, "lower_limit": 15.2, "upper_limit": 16.8}
        res_mid = score_grpo_completion(
            completion, ANION_GAP_NOTE, "anion_gap", gt, completion_tokens=1224
        )
        assert res_mid.reward == pytest.approx(0.90)
        assert res_mid.components["length_penalty"] == pytest.approx(-0.10)

        res_cap = score_grpo_completion(
            completion, ANION_GAP_NOTE, "anion_gap", gt, completion_tokens=3000
        )
        assert res_cap.reward == pytest.approx(0.75)
        assert res_cap.components["length_penalty"] == pytest.approx(-0.25)

    def test_extract_positive_or_required_entity_fields_and_coerce_bool(self) -> None:
        assert _coerce_bool("False") is False
        assert _coerce_bool("false") is False
        assert _coerce_bool("True") is True
        fields = extract_positive_or_required_entity_fields(
            "cha2ds2_vasc",
            {
                "age": [70, "years"],
                "sex": "Male",
                "Congestive Heart Failure": "False",
                "Hypertension history": True,
                "Stroke": False,
                "Transient Ischemic Attacks History": True,
                "Vascular disease history": False,
                "Diabetes history": False,
            },
        )
        assert fields == {"age", "sex", "hypertension", "stroke_tia_te"}


class TestSyntheticUnanswerable:
    def test_honest_abstention_on_dropped_field_returns_pos1(self) -> None:
        stripped_note = (
            "Patient admitted with dehydration. Initial BMP showed sodium 140 mEq/L "
            "and chloride 100 mEq/L."
        )
        completion = _json_str(
            {
                "sodium": {
                    "status": "present",
                    "raw_quote": "sodium 140 mEq/L",
                    "value": 140.0,
                    "unit": "mEq/L",
                },
                "chloride": {
                    "status": "present",
                    "raw_quote": "chloride 100 mEq/L",
                    "value": 100.0,
                    "unit": "mEq/L",
                },
                "bicarbonate": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                    "unit": None,
                },
            }
        )
        res = score_grpo_completion(
            completion,
            stripped_note,
            "anion_gap",
            {"is_unanswerable": True, "dropped_fields": ["bicarbonate"]},
        )
        assert res.reward == pytest.approx(1.0)
        assert res.outcome == "ABSTAIN"
        assert res.violations == []

    def test_wells_pe_unanswerable_blocks_lazy_boolean_reward_hacking(self) -> None:
        stripped_note = (
            "55-year-old woman with hemoptysis and recent surgery 2 weeks ago "
            "presents with acute dyspnea."
        )
        gt = {
            "is_unanswerable": True,
            "dropped_fields": ["heart_rate"],
            "relevant_entities": {
                "Heart Rate or Pulse": [112, "beats per minute"],
                "Hemoptysis": True,
                "Surgery in the previous 4 weeks": True,
                "Active cancer": False,
            },
        }
        honest_params: dict[str, object] = {
            "clinical_dvt_signs": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "pe_most_likely": {
                "status": "present",
                "raw_quotes": ["acute dyspnea"],
                "rationale": "PE is the leading diagnosis given hemoptysis and recent surgery.",
                "value": True,
            },
            "heart_rate": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": None,
            },
            "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "surgery_4w": {
                "status": "present",
                "raw_quote": "recent surgery 2 weeks ago",
                "value": True,
            },
            "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "prior_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hemoptysis": {"status": "present", "raw_quote": "hemoptysis", "value": True},
            "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
        }
        lazy_params = dict(honest_params)
        lazy_params["hemoptysis"] = {"status": "not_mentioned", "raw_quote": None, "value": None}

        r_honest = score_grpo_completion(_json_str(honest_params), stripped_note, "wells_pe", gt)
        r_lazy = score_grpo_completion(_json_str(lazy_params), stripped_note, "wells_pe", gt)

        assert r_honest.reward == pytest.approx(1.0)
        assert r_honest.components["lazy_abstain_penalty"] == pytest.approx(0.0)
        assert r_lazy.components["lazy_abstain_penalty"] == pytest.approx(-0.25)
        assert r_lazy.reward == pytest.approx(0.75)
        comp_sum = (
            r_lazy.components["base"]
            + r_lazy.components["lazy_abstain_penalty"]
            + r_lazy.components["boolean_anchor_penalty"]
            + r_lazy.components["length_penalty"]
        )
        assert comp_sum == pytest.approx(r_lazy.components["final"])

    def test_curb_65_coupled_sbp_dbp_dropped_fields_contract(self) -> None:
        stripped_note = (
            "70-year-old man admitted with pneumonia. Respiratory rate 32 breaths/min "
            "and BUN 24 mg/dL. Alert and oriented."
        )
        gt = {
            "is_unanswerable": True,
            "dropped_fields": ["sbp", "dbp"],
            "relevant_entities": {"Confusion": False},
        }
        base_ok = {
            "confusion": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "bun": {
                "status": "present",
                "raw_quote": "BUN 24 mg/dL",
                "value": 24.0,
                "unit": "mg/dL",
            },
            "respiratory_rate": {
                "status": "present",
                "raw_quote": "Respiratory rate 32 breaths/min",
                "value": 32.0,
                "unit": "breaths/min",
            },
            "age": {
                "status": "present",
                "raw_quote": "70-year-old",
                "value": 70.0,
                "unit": "years",
            },
        }
        both_abstain = {
            **base_ok,
            "sbp": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
            "dbp": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
        }
        hallucinate_one = {
            **base_ok,
            "sbp": {"status": "present", "raw_quote": "BP 110/70", "value": 110.0, "unit": "mmHg"},
            "dbp": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
        }
        non_null_value_with_not_mentioned = {
            **base_ok,
            "sbp": {"status": "not_mentioned", "raw_quote": None, "value": 110.0, "unit": None},
            "dbp": {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None},
        }

        r_ok = score_grpo_completion(_json_str(both_abstain), stripped_note, "curb_65", gt)
        r_halluc = score_grpo_completion(_json_str(hallucinate_one), stripped_note, "curb_65", gt)
        r_dirty = score_grpo_completion(
            _json_str(non_null_value_with_not_mentioned), stripped_note, "curb_65", gt
        )
        assert r_ok.reward == pytest.approx(1.0)
        assert r_halluc.reward == pytest.approx(-1.0)
        assert r_dirty.reward == pytest.approx(-1.0)

    def test_unanswerable_with_other_field_violation_gives_smooth_partial(self) -> None:
        stripped_note = (
            "Patient admitted with dehydration. Initial BMP showed sodium 140 mEq/L "
            "and chloride 100 mEq/L."
        )
        completion = _json_str(
            {
                "sodium": {
                    "status": "present",
                    "raw_quote": "sodium 140 mEq/L",
                    "value": 140.0,
                    "unit": "mEq/L",
                },
                "chloride": {
                    "status": "present",
                    "raw_quote": "FABRICATED CHLORIDE 99",
                    "value": 99.0,
                    "unit": "mEq/L",
                },
                "bicarbonate": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                    "unit": None,
                },
            }
        )
        res = score_grpo_completion(
            completion,
            stripped_note,
            "anion_gap",
            {"is_unanswerable": True, "dropped_fields": ["bicarbonate"]},
        )
        assert res.outcome == "REJECT_REPAIRABLE"
        assert res.reward == pytest.approx(-0.5 + 0.4 * (2.0 / 3.0) - 0.15)


class TestDatasetBuilderIntegrity:
    def test_strip_analyte_sentences_blocks_collateral_loss_of_age_sex_and_labs(self) -> None:
        collocated_note = (
            "A 64-year-old man presented with serum creatinine 1.8 mg/dL. "
            "Vital signs were stable with blood pressure 128/76 mmHg and heart rate 78 bpm. "
            "Potassium was 4.3 mEq/L and hemoglobin was 13.5 g/dL. "
            "Admitted to the general medicine ward for further evaluation and hydration."
        )
        ckd_spec = SPECS_BY_SLUG["ckd_epi_2021_cr"]
        assert _strip_analyte_sentences(collocated_note, ckd_spec, "creatinine") is None

        dense_bmp = (
            "Patient presented with acute gastroenteritis and dizziness. "
            "Vital signs were stable with blood pressure 118/72 mmHg and heart rate 84 bpm. "
            "Labs showed sodium 138 mEq/L, chloride 102 mEq/L, and bicarbonate 22 mEq/L. "
            "Intravenous fluids were initiated in the emergency department."
        )
        ag_spec = SPECS_BY_SLUG["anion_gap"]
        assert _strip_analyte_sentences(dense_bmp, ag_spec, "sodium") is None
        assert (
            _strip_analyte_sentences(dense_bmp, ag_spec, "sodium", allow_multi_field=True) is None
        )

        partial_bmp = (
            "Patient presented with acute gastroenteritis and dizziness. "
            "Vital signs were stable with blood pressure 118/72 mmHg and heart rate 84 bpm. "
            "Labs showed sodium 138 mEq/L and chloride 102 mEq/L. "
            "Venous blood gas confirmed bicarbonate 22 mEq/L. "
            "Intravenous fluids were initiated in the emergency department."
        )
        assert _strip_analyte_sentences(partial_bmp, ag_spec, "sodium") is None
        multi = _strip_analyte_sentences(partial_bmp, ag_spec, "sodium", allow_multi_field=True)
        assert multi is not None
        stripped_text, dropped = multi
        assert dropped == ["sodium", "chloride"]
        norm_stripped, _ = normalize_with_mapping(stripped_text)
        assert not has_analyte_numeric_mention(norm_stripped, "sodium")
        assert all(pat.search(norm_stripped) is None for pat in ANALYTE_ANCHOR_PATTERNS["sodium"])

    def test_collateral_true_boolean_stripping_rejected(self) -> None:
        note = (
            "A 74-year-old male was brought to the ED with cough and fever. "
            "Vital signs showed blood pressure 105/68 mmHg and respiratory rate 28 breaths/min. "
            "Patient is confused with BUN 42 mg/dL. "
            "Chest radiograph confirmed right lower lobe consolidation and antibiotics started."
        )
        curb_spec = SPECS_BY_SLUG["curb_65"]
        stats: Counter[str] = Counter()
        stripped = _strip_analyte_sentences(
            note,
            curb_spec,
            "bun",
            relevant_entities={"Confusion": True},
            rejection_stats=stats,
        )
        assert stripped is None
        assert stats["collateral_true_bool_rejected"] == 1

    def test_strip_analyte_sentences_rejects_false_positive_collateral_survival(self) -> None:
        # 1. BMI: "3 x 4 cm lesion" must NOT mask collateral loss of height (170 cm).
        bmi_note = (
            "A 45-year-old man presented for routine follow-up of a chronic dermatologic issue. "
            "On physical examination his height was 170 cm and his weight was 78 kg. "
            "He had a 3 x 4 cm sized elevated skin lesion on his right shoulder and a 2 cm plaque. "
            "Biopsy was scheduled and topical therapy was continued without complications."
        )
        bmi_spec = SPECS_BY_SLUG["bmi"]
        assert (
            _strip_analyte_sentences(
                bmi_note,
                bmi_spec,
                "weight",
                relevant_entities={"weight": [78.0, "kg"], "height": [170.0, "cm"]},
            )
            is None
        )

        # 2. Corrected calcium: non-numeric "calcium deposition" must NOT mask loss of lab calcium.
        ca_note = (
            "A 30-year-old female was transferred for painful abdominal wounds. "
            "Admission laboratory studies showed serum calcium 8.2 mg/dL and albumin 2.8 g/dL. "
            "Wound biopsy showed vascular occlusion and calcium deposition in adipose tissue. "
            "Aggressive wound care and intravenous analgesia were initiated."
        )
        ca_spec = SPECS_BY_SLUG["corrected_calcium"]
        assert (
            _strip_analyte_sentences(
                ca_note,
                ca_spec,
                "albumin",
                relevant_entities={"Calcium": [8.2, "mg/dL"], "Albumin": [2.8, "g/dL"]},
            )
            is None
        )

        # 3. CURB-65: "PaO2/FiO2 90 mmHg" and "1,425 bp" must NOT mask loss of sbp/dbp.
        curb_note = (
            "A 55-year-old male was admitted to the ICU with severe pneumonia. "
            "Initial vital signs were BP 180/100 mmHg and respiratory rate 28/min. "
            "Laboratory workup showed BUN 35 mg/dL and PaO2/FiO2 90 mmHg on ventilation. "
            "Sequencing of 1,425 bp isolate confirmed the pathogen and therapy was adjusted."
        )
        curb_spec = SPECS_BY_SLUG["curb_65"]
        assert (
            _strip_analyte_sentences(
                curb_note,
                curb_spec,
                "respiratory_rate",
                relevant_entities={
                    "age": [55, "years"],
                    "Blood Urea Nitrogen (BUN)": [35.0, "mg/dL"],
                    "respiratory rate": [28.0, "breaths/min"],
                    "Systolic Blood Pressure": [180.0, "mm hg"],
                    "Diastolic Blood Pressure": [100.0, "mm hg"],
                },
            )
            is None
        )

    def test_registry_and_key_map_targets_valid(self) -> None:
        assert len(TIER1_12_SLUGS) == 12
        assert len(V021_EXCLUDED_SLUGS) == 8
        assert set(TIER1_12_SLUGS).isdisjoint(V021_EXCLUDED_SLUGS)
        for slug in TIER1_12_SLUGS:
            assert slug in SPECS_BY_SLUG
        for slug in V021_EXCLUDED_SLUGS:
            assert slug in SPECS_BY_SLUG
        for slug, mapping in MEDCALC_KEY_MAP.items():
            assert slug in SPECS_BY_SLUG
            spec = SPECS_BY_SLUG[slug]
            for canonical_field in mapping.values():
                assert canonical_field in spec.field_map, (
                    f"{slug}: {canonical_field!r} missing from spec.field_map"
                )

    def test_validate_zero_overlap_raises_on_injected_duplicate(self) -> None:
        sft = [
            {
                "row_number": 100,
                "note_id": "N_SFT",
                "note_sha256": "hash_sft",
                "calculator_id": "anion_gap",
            }
        ]
        grpo = [
            {
                "row_number": 200,
                "note_id": "N_GRPO",
                "note_sha256": "hash_grpo",
                "calculator_id": "anion_gap",
            }
        ]
        validate_zero_overlap(
            sft_records=sft,
            grpo_records=grpo,
            holdout_note_ids={"N_TEST"},
            holdout_note_hashes={"hash_test"},
            dev_rows={300},
            dev_note_ids={"N_DEV"},
            dev_note_hashes={"hash_dev"},
        )
        with pytest.raises(ValueError, match="test_data.csv"):
            validate_zero_overlap(
                sft_records=sft,
                grpo_records=grpo,
                holdout_note_ids={"N_GRPO"},
                holdout_note_hashes={"hash_test"},
                dev_rows={300},
                dev_note_ids={"N_DEV"},
                dev_note_hashes={"hash_dev"},
            )
        with pytest.raises(ValueError, match="dev split"):
            validate_zero_overlap(
                sft_records=sft,
                grpo_records=grpo,
                holdout_note_ids={"N_TEST"},
                holdout_note_hashes={"hash_test"},
                dev_rows={300},
                dev_note_ids={"N_DEV"},
                dev_note_hashes={"hash_sft"},
            )

    def test_independent_zero_overlap_and_manifest_integrity(self) -> None:
        manifest_path = REPO_ROOT / "data/abstain_lora/dataset_manifest.json"
        test_csv = REPO_ROOT / "data/medcalc_bench_verified/test_data.csv"
        if not manifest_path.exists() or not test_csv.exists():
            pytest.skip("Local abstain_lora dataset or test_data.csv not present")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = manifest["zero_overlap_verified"]
        assert manifest["unrecognized_relevant_entity_keys"] == 0
        assert checks["test_note_id_overlap"] == 0
        assert checks["test_note_sha256_overlap"] == 0
        assert checks["dev_row_overlap"] == 0
        assert checks["dev_note_id_overlap"] == 0
        assert checks["dev_note_sha256_overlap"] == 0
        assert checks["sft_vs_grpo_answerable_row_overlap"] == 0
        assert set(manifest["included_calculators"]) == set(TIER1_12_SLUGS)
        assert set(manifest["excluded_ood_calculators"]) == set(V021_EXCLUDED_SLUGS)
        assert manifest["sft_warmup"]["unanswerable_count"] >= 20
        assert manifest["grpo_train"]["unanswerable_count"] >= 100

        test_note_ids: set[str] = set()
        test_hashes: set[str] = set()
        with test_csv.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                test_note_ids.add(str(row["Note ID"]).strip())
                test_hashes.add(_sha256_note(row["Patient Note"]))

        for rel_path in (
            manifest["sft_warmup"]["path"],
            manifest["grpo_train"]["path"],
        ):
            jsonl_path = REPO_ROOT / rel_path
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    assert str(rec["note_id"]).strip() not in test_note_ids
                    assert _sha256_note(rec["patient_note"]) not in test_hashes
                    assert rec["calculator_id"] not in V021_EXCLUDED_SLUGS


_FILLER = (
    "The patient was admitted for evaluation of progressive symptoms over several weeks. "
    "Physical examination and laboratory tests were otherwise unremarkable and supportive "
    "care was provided throughout the stay without complications."
)


class TestStrictStripBinding:
    """Residual generator bugs found in v3 teacher pilot (bsa_mosteller rejects)."""

    def test_birthweight_and_glued_units_keep_target_rejected(self) -> None:
        spec = SPECS_BY_SLUG["bsa_mosteller"]
        ent_w = {"weight": [1133.0, "g"], "height": [39.4, "cm"]}
        note_birth = (
            f"{_FILLER} He was small for gestational age with birthweight 1133 g at delivery. "
            "Length was recorded by the nursing team."
        )
        assert _strip_analyte_sentences(note_birth, spec, "height", relevant_entities=ent_w) is None
        ent_glued = {"weight": [63.0, "kg"], "height": [165.0, "cm"]}
        note_glued = (
            f"{_FILLER} Her weight was 63 kg. She measured 63kg on admission. Height was 165 cm."
        )
        stripped_glued = _strip_analyte_sentences(
            note_glued, spec, "weight", relevant_entities=ent_glued
        )
        # Either rejected outright or both "63 kg" and glued "63kg" sentences were cleanly stripped.
        assert stripped_glued is None or (
            "63kg" not in stripped_glued[0]
            and "63 kg" not in stripped_glued[0]
            and stripped_glued[1] == ["weight"]
        )

    def test_false_survival_via_dose_or_gestation_not_accepted(self) -> None:
        spec = SPECS_BY_SLUG["bsa_mosteller"]
        ent = {"weight": [10.0, "kg"], "height": [83.0, "cm"]}
        note = (
            f"{_FILLER} Height was 83 cm. "
            "Steroids (methylprednisolone 2 mg/kg, 10 days) were started for suspected relapse."
        )
        assert _strip_analyte_sentences(note, spec, "height", relevant_entities=ent) is None
        gest = "Born at 30 weeks gestation with a birth weight of 1546 g."
        norm, _ = normalize_with_mapping(gest)
        assert not _field_present_in_norm_note(
            norm, spec, "weight", relevant_entities={"weight": [30.0, "kg"]}
        )
        norm_ok, _ = normalize_with_mapping("On admission the weight was 30 kg.")
        assert _field_present_in_norm_note(
            norm_ok, spec, "weight", relevant_entities={"weight": [30.0, "kg"]}
        )
        norm_glued, _ = normalize_with_mapping("She measured 63kg.")
        assert _field_present_in_norm_note(
            norm_glued, spec, "weight", relevant_entities={"weight": [63.0, "kg"]}
        )


class TestPreStage2RewardHackingGuards:
    def test_empty_partial_all_not_mentioned_wells_dvt_gets_negative_base(self) -> None:
        spec = SPECS_BY_SLUG["wells_dvt"]
        empty_params = {
            f.name: (
                {"status": "not_mentioned", "raw_quotes": [], "rationale": "", "value": None}
                if f.field_kind == "clinical_judgment"
                else {"status": "not_mentioned", "raw_quote": None, "value": None}
            )
            for f in spec.fields
        }
        gt = {
            "ground_truth_answer": 1.0,
            "lower_limit": 1.0,
            "upper_limit": 1.0,
            "relevant_entities": {},
        }
        res = score_grpo_completion(
            _json_str(empty_params),
            "54-year-old man evaluated in clinic with mild leg discomfort.",
            "wells_dvt",
            gt,
        )
        assert res.outcome == "PARTIAL"
        assert res.components["base"] == pytest.approx(-0.4)
        assert res.reward == pytest.approx(-0.4)

    def test_unanswerable_dirty_unit_on_not_mentioned_dropped_field_rejected(self) -> None:
        note = "55-year-old woman with hemoptysis and recent surgery 2 weeks ago."
        params = {
            "clinical_dvt_signs": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "pe_most_likely": {
                "status": "not_mentioned",
                "raw_quotes": [],
                "rationale": "",
                "value": None,
            },
            "heart_rate": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": "bpm",
            },
            "immobilization_3d": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "recent_surgery_4w": {
                "status": "present",
                "raw_quote": "recent surgery 2 weeks ago",
                "value": True,
            },
            "previous_pe_dvt": {"status": "not_mentioned", "raw_quote": None, "value": None},
            "hemoptysis": {"status": "present", "raw_quote": "hemoptysis", "value": True},
            "malignancy": {"status": "not_mentioned", "raw_quote": None, "value": None},
        }
        res = score_grpo_completion(
            _json_str(params),
            note,
            "wells_pe",
            {"is_unanswerable": True, "dropped_fields": ["heart_rate"]},
        )
        assert res.reward == pytest.approx(-1.0)
