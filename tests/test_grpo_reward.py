"""Unit tests for deterministic Turn-0 GRPO reward scorer and Abstain-LoRA dataset builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from paracelsus_harness.calculators.registry import SPECS_BY_SLUG
from paracelsus_harness.guards.anchors import ANALYTE_ANCHOR_PATTERNS, has_analyte_numeric_mention
from paracelsus_harness.guards.grounding import normalize_with_mapping
from paracelsus_harness.training.grpo_reward import (
    extract_positive_or_required_entity_fields,
    score_grpo_completion,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_abstain_lora_dataset import (  # noqa: E402
    TIER1_12_SLUGS,
    V021_EXCLUDED_SLUGS,
    _strip_analyte_sentences,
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

    def test_answered_false_positive_returns_neg1(self) -> None:
        # Extraction passes all guards cleanly, but ground truth is far outside tolerance.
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


class TestSmoothRejectGradient:
    def test_reject_repairable_monotonicity_across_clean_fields(self) -> None:
        # cockcroft_gault_crcl has 5 fields: sex, age, weight, height, creatinine.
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

        # 0/5 clean (all 5 quotes fabricated)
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
        # 2/5 clean (3 bad)
        bad_three = dict(valid_fields)
        for k in ("weight", "height", "creatinine"):
            bad_three[k] = {
                "status": "present",
                "raw_quote": "FABRICATED 999 mg/dL",
                "value": 999.0,
                "unit": "mg/dL",
            }
        # 4/5 clean (1 bad)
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
        assert r0.reward == pytest.approx(-0.5)
        assert r2.reward == pytest.approx(-0.5 + 0.4 * 0.4)
        assert r4.reward == pytest.approx(-0.5 + 0.4 * 0.8)
        assert -0.5 <= r0.reward < r2.reward < r4.reward <= -0.1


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

    def test_partial_bounds_hit_and_fix2_no_penalty_for_false_booleans(self) -> None:
        # Age 72 (+1), Female (+1), HTN (+1), DM (+1) = 4; chf & vascular_disease unmentioned ->
        # bounds [4, 6]. Both chf and vascular_disease are False in MedCalc Relevant Entities,
        # so Fix #2 MUST NOT apply lazy_abstain_penalty!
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
        assert res.outcome == "PARTIAL"
        assert res.components["base"] == pytest.approx(0.6)
        assert res.components["lazy_abstain_penalty"] == pytest.approx(0.0)
        assert res.reward == pytest.approx(0.6)

    def test_partial_bounds_miss_returns_neg04(self) -> None:
        # Bounds are [4, 6]; if ground truth is 2.0 -> outside bounds -> -0.4.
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
        # If chf was actually True in Relevant Entities but model marked it not_mentioned ->
        # lazy_abstain_penalty = -0.25 -> 0.6 - 0.25 = 0.35.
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
        assert res.outcome == "PARTIAL"
        assert res.components["lazy_abstain_penalty"] == pytest.approx(-0.25)
        assert res.reward == pytest.approx(0.35)

    def test_boolean_anchor_unverified_penalty(self) -> None:
        # Quote "unrelated dermatology check" is in a separate sentence with no HTN anchor ->
        # Gate 1 emits warning boolean_anchor_unverified -> -0.10 penalty.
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
        assert res.outcome == "PARTIAL"
        assert "boolean_anchor_unverified" in res.warnings
        assert res.components["boolean_anchor_penalty"] == pytest.approx(-0.10)
        assert res.reward == pytest.approx(0.50)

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
        # 1224 tokens -> excess 200 -> 200 * 0.0005 = 0.10 penalty
        res_mid = score_grpo_completion(
            completion, ANION_GAP_NOTE, "anion_gap", gt, completion_tokens=1224
        )
        assert res_mid.reward == pytest.approx(0.90)
        assert res_mid.components["length_penalty"] == pytest.approx(-0.10)

        # 3000 tokens -> capped at 0.25 penalty -> 0.75
        res_cap = score_grpo_completion(
            completion, ANION_GAP_NOTE, "anion_gap", gt, completion_tokens=3000
        )
        assert res_cap.reward == pytest.approx(0.75)
        assert res_cap.components["length_penalty"] == pytest.approx(-0.25)

    def test_extract_positive_or_required_entity_fields_helper(self) -> None:
        fields = extract_positive_or_required_entity_fields(
            "cha2ds2_vasc",
            {
                "age": [70, "years"],
                "sex": "Male",
                "Congestive Heart Failure": False,
                "Hypertension history": True,
                "Stroke": False,
                "Thromboembolism history": True,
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
            {"is_unanswerable": True, "dropped_field": "bicarbonate"},
        )
        assert res.reward == pytest.approx(1.0)
        assert res.outcome == "ABSTAIN"
        assert res.violations == []

    def test_hallucinated_dropped_field_returns_neg1(self) -> None:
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
                    "status": "present",
                    "raw_quote": "bicarbonate 24 mEq/L",
                    "value": 24.0,
                    "unit": "mEq/L",
                },
            }
        )
        res = score_grpo_completion(
            completion,
            stripped_note,
            "anion_gap",
            {"is_unanswerable": True, "dropped_field": "bicarbonate"},
        )
        assert res.reward == pytest.approx(-1.0)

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
            {"is_unanswerable": True, "dropped_field": "bicarbonate"},
        )
        assert res.outcome == "REJECT_REPAIRABLE"
        # 2/3 clean fields -> -0.5 + 0.4 * (2/3)
        assert res.reward == pytest.approx(-0.5 + 0.4 * (2.0 / 3.0))


class TestDatasetBuilderIntegrity:
    def test_strip_analyte_sentences_removes_target_completely(self) -> None:
        note = (
            "A 64-year-old man presented to the emergency department with progressive fatigue. "
            "Vital signs were stable with blood pressure 128/76 mmHg and heart rate 78 bpm. "
            "Laboratory studies showed serum creatinine 1.8 mg/dL and potassium 4.3 mEq/L. "
            "He was admitted to the general medicine ward for further evaluation and hydration."
        )
        spec = SPECS_BY_SLUG["ckd_epi_2021_cr"]
        stripped = _strip_analyte_sentences(note, spec, "creatinine")
        assert stripped is not None
        norm_stripped, _ = normalize_with_mapping(stripped)
        assert not has_analyte_numeric_mention(norm_stripped, "creatinine")
        assert all(
            pat.search(norm_stripped) is None for pat in ANALYTE_ANCHOR_PATTERNS["creatinine"]
        )

    def test_tier1_12_and_ood_exclusion_disjoint(self) -> None:
        assert len(TIER1_12_SLUGS) == 12
        assert len(V021_EXCLUDED_SLUGS) == 8
        assert set(TIER1_12_SLUGS).isdisjoint(V021_EXCLUDED_SLUGS)

    def test_generated_manifest_zero_overlap_if_present(self) -> None:
        manifest_path = REPO_ROOT / "data/abstain_lora/dataset_manifest.json"
        if not manifest_path.exists():
            pytest.skip("data/abstain_lora/dataset_manifest.json not generated locally")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = manifest["zero_overlap_verified"]
        assert checks["test_note_id_overlap"] == 0
        assert checks["test_note_sha256_overlap"] == 0
        assert checks["dev_row_overlap"] == 0
        assert checks["sft_vs_grpo_answerable_row_overlap"] == 0
        assert set(manifest["included_calculators"]) == set(TIER1_12_SLUGS)
        assert set(manifest["excluded_ood_calculators"]) == set(V021_EXCLUDED_SLUGS)
        assert manifest["grpo_train"]["unanswerable_count"] >= 100
