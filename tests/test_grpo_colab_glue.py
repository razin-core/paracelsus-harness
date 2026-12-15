"""Unit tests for Gemma 4 training glue and Colab L4 Abstain-LoRA pipeline script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from paracelsus_harness.prompts import build_system_prompt, build_user_prompt
from paracelsus_harness.training.gemma4_format import (
    build_extraction_messages,
    make_trl_grpo_reward_func,
    split_gemma4_thought_and_content,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

ANION_GAP_NOTE = (
    "Patient admitted with dehydration. Initial BMP showed sodium 140 mEq/L, "
    "chloride 100 mEq/L, and bicarbonate 24 mEq/L."
)

VALID_ANION_GAP_JSON = json.dumps(
    {
        "extraction_notes": "Baseline BMP.",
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


class _MockTokenizer:
    """Deterministic mock tokenizer returning a fixed token count per call."""

    def __init__(self, fixed_len: int | None = None) -> None:
        self.fixed_len = fixed_len
        self.seen_texts: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        self.seen_texts.append(text)
        if self.fixed_len is not None:
            return [1] * self.fixed_len
        return list(range(len(text.split())))


class TestSplitGemma4ThoughtAndContent:
    def test_channel_thought_and_turn_eos_tokens(self) -> None:
        raw = (
            f"<|channel>thought\nLet's verify sodium, chloride, bicarb.<channel|>"
            f"{VALID_ANION_GAP_JSON}<turn|><eos>"
        )
        thought, content = split_gemma4_thought_and_content(raw)
        assert thought == "Let's verify sodium, chloride, bicarb."
        assert content == VALID_ANION_GAP_JSON

    def test_unused95_delimiter(self) -> None:
        raw = f"Internal reasoning step.<unused95>{VALID_ANION_GAP_JSON}<turn|>"
        thought, content = split_gemma4_thought_and_content(raw)
        assert thought == "Internal reasoning step."
        assert content == VALID_ANION_GAP_JSON

    def test_fenced_json_stripped_after_thought_and_standalone(self) -> None:
        raw_with_thought = (
            "<|channel>thought\nChecking units.<channel|>\n"
            f"```json\n{VALID_ANION_GAP_JSON}\n```<turn|>"
        )
        thought, content = split_gemma4_thought_and_content(raw_with_thought)
        assert thought == "Checking units."
        assert content == VALID_ANION_GAP_JSON

        raw_standalone = f"```json\n{VALID_ANION_GAP_JSON}\n```"
        thought2, content2 = split_gemma4_thought_and_content(raw_standalone)
        assert thought2 == ""
        assert content2 == VALID_ANION_GAP_JSON

    def test_truncated_thought_returns_empty_content(self) -> None:
        raw = "<|channel>thought\nStill reasoning about creatinine and never closed..."
        thought, content = split_gemma4_thought_and_content(raw)
        assert thought == "Still reasoning about creatinine and never closed..."
        assert content == ""

    def test_plain_json_passthrough(self) -> None:
        thought, content = split_gemma4_thought_and_content(VALID_ANION_GAP_JSON)
        assert thought == ""
        assert content == VALID_ANION_GAP_JSON

    def test_fallback_extracts_last_parameters_json_when_special_tokens_stripped(self) -> None:
        # Simulate TRL skip_special_tokens=True stripping <|channel>thought and <channel|>
        raw_stripped = (
            "thought\nLet's check Na=140, Cl=100, HCO3=24. "
            'Ignoring stray {"not_params": 1}.\n'
            f"{VALID_ANION_GAP_JSON}"
        )
        thought, content = split_gemma4_thought_and_content(raw_stripped)
        assert thought == ""
        assert content == VALID_ANION_GAP_JSON

        # Non-parameters JSON block is NOT falsely promoted as valid parameters payload.
        raw_no_params = 'thought\nReasoning only {"other": 123}'
        _, content_no_params = split_gemma4_thought_and_content(raw_no_params)
        assert content_no_params == raw_no_params


class TestBuildExtractionMessages:
    @pytest.mark.parametrize("calc_id", ["anion_gap", "cha2ds2_vasc", "wells_pe", "curb_65"])
    def test_zero_drift_with_production_prompts(self, calc_id: str) -> None:
        question = f"Calculate {calc_id}."
        msgs = build_extraction_messages(ANION_GAP_NOTE, calc_id, question=question)
        assert len(msgs) == 2
        assert msgs[0] == {
            "role": "system",
            "content": build_system_prompt(
                calc_id, temporal_mode="admission_baseline", mode="run"
            ),
        }
        assert msgs[1] == {
            "role": "user",
            "content": build_user_prompt(ANION_GAP_NOTE, question=question),
        }


class TestMakeTrlGrpoRewardFunc:
    def test_string_and_chat_list_completions_with_mock_tokenizer_and_trace(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "reward_trace.jsonl"
        # 1224 tokens -> 200 tokens over 1024 budget -> -0.10 length penalty.
        tok = _MockTokenizer(fixed_len=1224)
        reward_fn = make_trl_grpo_reward_func(tokenizer=tok, trace_jsonl_path=trace_path)

        raw_good = (
            f"<|channel>thought\nChecking labs carefully.<channel|>"
            f"```json\n{VALID_ANION_GAP_JSON}\n```<turn|>"
        )
        raw_truncated = "<|channel>thought\nNever finished thinking..."
        completions = [
            raw_good,
            [{"role": "assistant", "content": raw_good}],
            [{"role": "assistant", "content": raw_truncated}],
        ]
        kwargs = {
            "case_id": ["c1", "c2", "c3"],
            "patient_note": [ANION_GAP_NOTE] * 3,
            "calculator_id": ["anion_gap"] * 3,
            "is_unanswerable": [False, False, False],
            "ground_truth_answer": [16.0, 16.0, 16.0],
            "lower_limit": [15.2, 15.2, 15.2],
            "upper_limit": [16.8, 16.8, 16.8],
            # Simulate HF Dataset JSON-serialized dict column.
            "relevant_entities": [
                json.dumps(
                    {
                        "Sodium": [140.0, "mEq/L"],
                        "Chloride": [100.0, "mEq/L"],
                        "Bicarbonate": [24.0, "mEq/L"],
                    }
                )
            ]
            * 3,
        }

        scores = reward_fn(completions, **kwargs)
        assert scores == pytest.approx([0.90, 0.90, -1.0])
        # Mock tokenizer must have received the FULL raw completion (including thought tokens).
        assert len(tok.seen_texts) == 3
        assert "<|channel>thought" in tok.seen_texts[0]

        trace_lines = [
            json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()
        ]
        assert len(trace_lines) == 3
        assert trace_lines[0]["outcome"] == "ANSWERED"
        assert trace_lines[0]["completion_tokens"] == 1224
        assert trace_lines[0]["calculator_id"] == "anion_gap"
        assert trace_lines[0]["is_unanswerable"] is False
        assert trace_lines[0]["has_thought"] is True
        assert trace_lines[0]["truncated_in_thought"] is False
        assert trace_lines[2]["outcome"] == "INVALID_JSON"
        assert trace_lines[2]["truncated_in_thought"] is True


class TestColabPipelineScriptCli:
    def test_print_install_cmd_exits_zero(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/train_abstain_lora_colab.py"),
                "--print-install-cmd",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "transformers>=5.15.0,<5.24.0" in proc.stdout
        assert "litert-lm>=0.20.1" in proc.stdout

    def test_cli_defaults_and_gemma4_eos_ids_helper(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.train_abstain_lora_colab import _resolve_gemma4_eos_ids, build_arg_parser

        parser = build_arg_parser()
        default_args = parser.parse_args([])
        assert default_args.enable_thinking is False
        assert default_args.report_to == "none"

        thinking_args = parser.parse_args(["--enable-thinking", "--report-to", "tensorboard"])
        assert thinking_args.enable_thinking is True
        assert thinking_args.report_to == "tensorboard"

        class _FakeTok:
            eos_token_id = 1
            unk_token_id = 0

            def convert_tokens_to_ids(self, token: str) -> int:
                return 106 if token == "<turn|>" else 0

        assert _resolve_gemma4_eos_ids(_FakeTok()) == [1, 106]

    def test_dry_run_mode_exits_zero_offline(self) -> None:
        dataset_path = REPO_ROOT / "data/abstain_lora/grpo_train.jsonl"
        if not dataset_path.exists():
            pytest.skip("data/abstain_lora/grpo_train.jsonl not generated locally")
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/train_abstain_lora_colab.py"),
                "--mode",
                "dry_run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["mode"] == "dry_run"
        assert payload["samples_checked"] == 8
        assert payload["prompt_zero_drift_verified"] is True
