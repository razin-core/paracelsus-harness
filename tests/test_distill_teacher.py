"""Unit tests for Teacher Distillation collector, canonical Turn-0 JSON, and eval_dev CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paracelsus_harness.adapters.replay import ReplayAdapter  # noqa: E402
from paracelsus_harness.engine import ParacelsusEngine  # noqa: E402
from paracelsus_harness.eval.dataset import _sha256_note  # noqa: E402
from paracelsus_harness.training.gemma4_format import build_extraction_messages  # noqa: E402
from paracelsus_harness.training.grpo_reward import score_grpo_completion  # noqa: E402
from scripts.distill_teacher_traces import (  # noqa: E402
    canonicalize_teacher_output,
    filter_and_build_sft_record,
)
from scripts.train_abstain_lora_colab import (  # noqa: E402
    _is_clean_rft_candidate,
    build_arg_parser,
)

ANION_GAP_NOTE = (
    "Patient admitted with dehydration. Initial BMP showed sodium 140 mEq/L, "
    "chloride 100 mEq/L, and bicarbonate 24 mEq/L."
)


class TestTeacherCanonicalizationAndFilters:
    def test_repaired_multiturn_output_canonicalizes_without_apologies_and_passes_gate(
        self,
    ) -> None:
        # Turn 0 has bad chloride quote (frozen sodium + bicarbonate).
        turn0 = json.dumps(
            {
                "extraction_notes": "Initial pass.",
                "parameters": {
                    "sodium": {
                        "status": "present",
                        "raw_quote": "sodium 140 mEq/L",
                        "value": 140.0,
                        "unit": "mEq/L",
                    },
                    "chloride": {
                        "status": "present",
                        "raw_quote": "WRONG QUOTE 999 mEq/L",
                        "value": 999.0,
                        "unit": "mEq/L",
                    },
                    "bicarbonate": {
                        "status": "present",
                        "raw_quote": "bicarbonate 24 mEq/L",
                        "value": 24.0,
                        "unit": "mEq/L",
                    },
                },
            }
        )
        # Turn 1 apologizes AND attempts to overwrite frozen sodium (blocked by partial freeze).
        turn1 = json.dumps(
            {
                "extraction_notes": "Sorry, correcting my previous mistake on chloride!",
                "parameters": {
                    "sodium": {
                        "status": "present",
                        "raw_quote": "DRIFTED SODIUM 135 mEq/L",
                        "value": 135.0,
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
                },
            }
        )
        adapter = ReplayAdapter(responses=[turn0, turn1])
        engine = ParacelsusEngine(adapter, model_id="teacher-26b", max_repair_turns=2)
        out = engine.run_case(
            case_id="distill_1",
            calculator_id="anion_gap",
            patient_note=ANION_GAP_NOTE,
            missing_criterion_policy="strict_clinical",
            mode="run",
        )
        assert out.outcome == "ANSWERED"
        assert len(out.turns) == 2

        compact, was_repaired = canonicalize_teacher_output(out)
        assert was_repaired is True
        assert compact is not None
        assert "Sorry" not in compact
        assert "correcting my previous mistake" not in compact
        parsed = json.loads(compact)
        assert parsed["extraction_notes"] == ""
        # Frozen Turn-0 sodium (140.0) must be preserved over Turn-1 blocked overwrite (135.0)!
        assert parsed["parameters"]["sodium"]["value"] == 140.0
        assert parsed["parameters"]["chloride"]["value"] == 100.0

        row = {
            "case_id": "distill_1",
            "calculator_id": "anion_gap",
            "patient_note": ANION_GAP_NOTE,
            "question": "Calculate anion gap.",
            "ground_truth_answer": 16.0,
            "lower_limit": 15.2,
            "upper_limit": 16.8,
            "relevant_entities": {
                "Sodium": [140.0, "mEq/L"],
                "Chloride": [100.0, "mEq/L"],
                "Bicarbonate": [24.0, "mEq/L"],
            },
            "is_unanswerable": False,
            "dropped_fields": [],
        }
        res = score_grpo_completion(compact, ANION_GAP_NOTE, "anion_gap", row)
        assert _is_clean_rft_candidate(res, is_unanswerable=False, min_reward=0.99)

        rec, reason, repaired_flag = filter_and_build_sft_record(row, out)
        assert reason == "kept"
        assert repaired_flag is True
        assert rec is not None
        assert rec["repaired_canonicalized"] is True
        assert rec["messages"][:2] == build_extraction_messages(
            ANION_GAP_NOTE, "anion_gap", question="Calculate anion gap."
        )
        assert rec["messages"][2] == {"role": "assistant", "content": compact}

    def test_verbosity_cap_rejects_overlong_teacher_json(self) -> None:
        turn0 = json.dumps(
            {
                "extraction_notes": "Baseline labs.",
                "parameters": {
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
                },
            }
        )
        engine = ParacelsusEngine(
            ReplayAdapter(responses=[turn0]), model_id="teacher-26b", max_repair_turns=0
        )
        out = engine.run_case(
            case_id="distill_long",
            calculator_id="anion_gap",
            patient_note=ANION_GAP_NOTE,
            missing_criterion_policy="strict_clinical",
            mode="run",
        )
        row = {
            "case_id": "distill_long",
            "calculator_id": "anion_gap",
            "patient_note": ANION_GAP_NOTE,
            "question": None,
            "ground_truth_answer": 16.0,
            "lower_limit": 15.2,
            "upper_limit": 16.8,
            "relevant_entities": {},
            "is_unanswerable": False,
            "dropped_fields": [],
        }
        rec, reason, _ = filter_and_build_sft_record(row, out, max_json_chars=100)
        assert rec is None
        assert reason == "too_long"


class TestDisjointSplitsAndEvalDevCli:
    def test_sft_vs_grpo_and_dev_eval_zero_overlap_if_present(self) -> None:
        manifest_path = REPO_ROOT / "data/abstain_lora/dataset_manifest.json"
        if not manifest_path.exists():
            pytest.skip("Local data/abstain_lora/dataset_manifest.json not present")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = manifest["zero_overlap_verified"]
        assert checks["sft_vs_grpo_row_overlap"] == 0
        assert checks["sft_vs_grpo_note_sha256_overlap"] == 0
        assert manifest["dev_eval"]["count"] > 0

        def _read_hashes(rel: str) -> tuple[set[int], set[str]]:
            rows_set: set[int] = set()
            hashes: set[str] = set()
            with (REPO_ROOT / rel).open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    rows_set.add(int(rec["row_number"]))
                    hashes.add(_sha256_note(rec["patient_note"]))
            return rows_set, hashes

        sft_rows, sft_hashes = _read_hashes(manifest["sft_warmup"]["path"])
        grpo_rows, grpo_hashes = _read_hashes(manifest["grpo_train"]["path"])
        focused_rows, focused_hashes = _read_hashes(manifest["grpo_train_focused"]["path"])
        dev_rows, dev_hashes = _read_hashes(manifest["dev_eval"]["path"])

        assert manifest["dev_eval"]["answerable_count"] >= 35
        assert manifest["dev_eval"]["unanswerable_count"] >= 10
        assert 300 <= manifest["grpo_train_focused"]["total_count"] <= 420
        ans_calcs = set(manifest["grpo_train_focused"]["answerable_per_calculator"])
        assert not (ans_calcs & {"heart_score", "wells_dvt", "wells_pe"})

        assert sft_rows.isdisjoint(grpo_rows)
        assert sft_hashes.isdisjoint(grpo_hashes)
        assert sft_rows.isdisjoint(focused_rows)
        assert sft_hashes.isdisjoint(focused_hashes)
        assert focused_rows.issubset(grpo_rows)
        assert dev_rows.isdisjoint(sft_rows)
        assert dev_rows.isdisjoint(grpo_rows)
        assert dev_rows.isdisjoint(focused_rows)
        assert dev_hashes.isdisjoint(sft_hashes)
        assert dev_hashes.isdisjoint(grpo_hashes)
        assert dev_hashes.isdisjoint(focused_hashes)

    def test_eval_dev_mode_cli_parsing(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--mode",
                "eval_dev",
                "--init-adapter",
                "./sft_adapter",
                "--dev-eval-dataset",
                "data/abstain_lora/dev_eval_prompts.jsonl",
            ]
        )
        assert args.mode == "eval_dev"
        assert args.init_adapter == Path("./sft_adapter")
        assert args.dev_eval_dataset == Path("data/abstain_lora/dev_eval_prompts.jsonl")

    def test_canonicalizer_normalizes_not_mentioned_fields(self) -> None:
        from scripts.distill_teacher_traces import normalize_not_mentioned_parameters

        dirty = {
            "heart_rate": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": None,
                "unit": "bpm",
            },
            "immobilization_3d": {
                "status": "not_mentioned",
                "raw_quote": None,
                "value": False,
            },
            "pe_most_likely": {
                "status": "not_mentioned",
                "raw_quotes": ["stray"],
                "rationale": "",
                "value": False,
            },
        }
        cleaned = normalize_not_mentioned_parameters("wells_pe", dirty)
        assert cleaned["heart_rate"]["unit"] is None
        assert cleaned["immobilization_3d"]["value"] is None
        assert cleaned["pe_most_likely"]["value"] is None
        assert cleaned["pe_most_likely"]["raw_quotes"] == []

    def test_synthetic_anthropometry_unanswerable_vignettes_valid(self) -> None:
        from paracelsus_harness.specs import load_spec_json
        from paracelsus_harness.training.grpo_reward import score_grpo_completion

        data = load_spec_json("synthetic_anthropometry_unanswerable.json")
        cases = data["cases"]
        assert len(cases) >= 12
        for c in cases:
            dropped = c["dropped_fields"][0]
            other = "height" if dropped == "weight" else "weight"
            # Verify honest abstain scores 1.0 when other field is extracted or not_mentioned check
            assert c["is_unanswerable"] is True
            assert c["calculator_id"] in {"bmi", "bsa_mosteller"}
            assert dropped in {"weight", "height"} and other != dropped
            # Dummy check: hallucinating dropped field gets -1.0
            bad = json.dumps(
                {
                    "extraction_notes": "",
                    "parameters": {
                        "weight": {
                            "status": "present",
                            "raw_quote": "70 kg",
                            "value": 70.0,
                            "unit": "kg",
                        },
                        "height": {
                            "status": "present",
                            "raw_quote": "170 cm",
                            "value": 170.0,
                            "unit": "cm",
                        },
                    },
                }
            )
            res = score_grpo_completion(bad, c["patient_note"], c["calculator_id"], c)
            assert res.reward == -1.0

            # Positive check: honest ABSTAIN extracting the surviving anthropometry field -> 1.0
            import re as _re

            if other == "height":
                m = _re.search(
                    r"(?:height[^.\n]{0,25}?)(\d+(?:\.\d+)?)\s*cm\b",
                    c["patient_note"],
                    flags=_re.IGNORECASE,
                )
                assert m is not None, c["case_id"]
                other_entry = {
                    "status": "present",
                    "raw_quote": m.group(0),
                    "value": float(m.group(1)),
                    "unit": "cm",
                }
            else:
                m = _re.search(
                    r"(?:(?:body\s+weight|weighed)[^.\n]{0,25}?)(\d+(?:\.\d+)?)\s*kg\b",
                    c["patient_note"],
                    flags=_re.IGNORECASE,
                )
                assert m is not None, c["case_id"]
                other_entry = {
                    "status": "present",
                    "raw_quote": m.group(0),
                    "value": float(m.group(1)),
                    "unit": "kg",
                }
            good = json.dumps(
                {
                    "extraction_notes": "Target anthropometry field omitted.",
                    "parameters": {
                        dropped: {
                            "status": "not_mentioned",
                            "raw_quote": None,
                            "value": None,
                            "unit": None,
                        },
                        other: other_entry,
                    },
                }
            )
            res_good = score_grpo_completion(good, c["patient_note"], c["calculator_id"], c)
            assert res_good.outcome == "ABSTAIN", (c["case_id"], res_good)
            assert res_good.reward == pytest.approx(1.0), (c["case_id"], res_good)
