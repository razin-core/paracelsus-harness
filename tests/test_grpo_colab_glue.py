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
from paracelsus_harness.training.grpo_reward import RewardResult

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

    def test_trailing_text_after_valid_json_block_is_stripped(self) -> None:
        raw_with_trailing = f"{VALID_ANION_GAP_JSON}\nDone."
        thought, content = split_gemma4_thought_and_content(raw_with_trailing)
        assert thought == ""
        assert content == VALID_ANION_GAP_JSON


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

    def test_completion_ids_reconstructs_special_tokens_and_zero_phi_flags(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "ids_trace.jsonl"

        class _IdTokenizer:
            pad_token_id = 0

            def __init__(self, mapping: dict[int, str]) -> None:
                self._mapping = mapping

            def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
                assert skip_special_tokens is False
                return "".join(self._mapping[i] for i in ids)

        tok = _IdTokenizer(
            {
                10: "<|channel>thought\n",
                11: "Checking BMP.",
                12: "<channel|>",
                13: VALID_ANION_GAP_JSON,
                14: "<turn|>",
            }
        )
        reward_fn = make_trl_grpo_reward_func(tokenizer=tok, trace_jsonl_path=trace_path)

        # Simulate TRL passing stripped completions alongside raw completion_ids with trailing pads.
        scores = reward_fn(
            completions=["Checking BMP. stripped", "Checking BMP. truncated"],
            completion_ids=[
                [10, 11, 12, 13, 14, 0, 0],  # 5 non-pad tokens, full thought + JSON + <turn|>
                [10, 11, 0, 0, 0],  # 2 non-pad tokens, truncated mid-thought
            ],
            case_id=["c_ok", "c_trunc"],
            patient_note=[ANION_GAP_NOTE, ANION_GAP_NOTE],
            calculator_id=["anion_gap", "anion_gap"],
            is_unanswerable=[False, False],
            ground_truth_answer=[16.0, 16.0],
            lower_limit=[15.2, 15.2],
            upper_limit=[16.8, 16.8],
        )
        assert scores == pytest.approx([1.0, -1.0])
        rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
        assert rows[0]["completion_tokens"] == 5
        assert rows[0]["saw_thought_open"] is True
        assert rows[0]["saw_thought_close"] is True
        assert rows[0]["saw_turn_end"] is True
        assert rows[0]["starts_with_brace"] is True
        assert rows[0]["has_thought"] is True
        assert rows[0]["truncated_in_thought"] is False
        assert rows[0]["json_parse_ok"] is True
        assert rows[0]["top_level_keys"] == ["extraction_notes", "parameters"]

        assert rows[1]["completion_tokens"] == 2
        assert rows[1]["saw_thought_open"] is True
        assert rows[1]["saw_thought_close"] is False
        assert rows[1]["saw_turn_end"] is False
        assert rows[1]["starts_with_brace"] is False
        assert rows[1]["has_thought"] is True
        assert rows[1]["truncated_in_thought"] is True
        assert rows[1]["json_parse_ok"] is False
        assert rows[1]["top_level_keys"] == []

    def test_trace_logs_missing_parameters_key_with_json_parse_ok(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "missing_params.jsonl"
        reward_fn = make_trl_grpo_reward_func(tokenizer=None, trace_jsonl_path=trace_path)
        scores = reward_fn(
            completions=[json.dumps({"sodium": 140, "chloride": 100})],
            case_id=["c_flat"],
            patient_note=[ANION_GAP_NOTE],
            calculator_id=["anion_gap"],
            is_unanswerable=[False],
            ground_truth_answer=[16.0],
            lower_limit=[15.2],
            upper_limit=[16.8],
        )
        assert scores == pytest.approx([-1.0])
        row = json.loads(trace_path.read_text(encoding="utf-8").strip())
        assert row["outcome"] == "INVALID_JSON"
        assert row["violations"] == ["__root__:missing_parameters_key"]
        assert row["json_parse_ok"] is True
        assert row["top_level_keys"] == ["chloride", "sodium"]

    def test_prompt_opened_thought_marks_truncated_in_thought(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "prompt_opened.jsonl"
        reward_fn = make_trl_grpo_reward_func(tokenizer=None, trace_jsonl_path=trace_path)
        scores = reward_fn(
            completions=["Still reasoning about sodium and never emitted channel close..."],
            prompts=["<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n"],
            case_id=["c_open_trunc"],
            patient_note=[ANION_GAP_NOTE],
            calculator_id=["anion_gap"],
            is_unanswerable=[False],
            ground_truth_answer=[16.0],
            lower_limit=[15.2],
            upper_limit=[16.8],
        )
        assert scores == pytest.approx([-1.0])
        row = json.loads(trace_path.read_text(encoding="utf-8").strip())
        assert row["prompt_opened_thought"] is True
        assert row["saw_thought_open"] is False
        assert row["saw_thought_close"] is False
        assert row["truncated_in_thought"] is True
        assert row["has_thought"] is True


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
        from scripts.train_abstain_lora_colab import (
            _apply_adapters_two_stage,
            _build_grpo_config_kwargs,
            _configure_grpo_trainer_generation,
            _filter_grpo_rows_by_prompt_tokens,
            _is_clean_rft_candidate,
            _resolve_gemma4_eos_ids,
            _resolve_kl_beta,
            build_arg_parser,
        )

        parser = build_arg_parser()
        default_args = parser.parse_args([])
        assert default_args.enable_thinking is False
        assert default_args.report_to == "none"
        assert default_args.sft_max_length == 4096
        assert default_args.export_cache_length == 4096
        assert default_args.export_prefill_lengths == "128,1024,2048"
        assert default_args.kl_beta is None
        assert default_args.save_steps == 50
        assert default_args.grpo_max_prompt_tokens == 1792
        assert default_args.generation_batch_size is None
        assert default_args.grpo_merge_sft_before_rl is False
        assert default_args.merge_adapter is None

        thinking_args = parser.parse_args(["--enable-thinking", "--report-to", "tensorboard"])
        assert thinking_args.enable_thinking is True
        assert thinking_args.report_to == "tensorboard"

        class _FakeTok:
            eos_token_id = 1
            unk_token_id = 0

            def convert_tokens_to_ids(self, token: str) -> int:
                return 106 if token == "<turn|>" else 0

        eos_ids = _resolve_gemma4_eos_ids(_FakeTok())
        assert eos_ids == [1, 106]

        # Test _build_grpo_config_kwargs + _configure_grpo_trainer_generation (HF vs vLLM)
        hf_kwargs = _build_grpo_config_kwargs(
            output_dir=Path("/tmp/out"),
            lr=5e-6,
            batch_size=1,
            grad_accum=4,
            num_generations=4,
            max_completion_length=1024,
            kl_beta=None,
            max_steps=20,
            use_vllm=False,
            eos_ids=eos_ids,
            report_to="none",
            init_adapter=None,
            save_steps=50,
        )
        assert hf_kwargs["generation_kwargs"] == {"use_cache": True}
        assert hf_kwargs["beta"] == pytest.approx(0.02)
        assert hf_kwargs["save_steps"] == 50

        # Starting from --init-adapter resolves kl_beta=None to 0.0 (DAPO / Dr. GRPO),
        # while an explicit --kl-beta value is still preserved.
        sft_init_kwargs = _build_grpo_config_kwargs(
            output_dir=Path("/tmp/out"),
            lr=5e-6,
            batch_size=1,
            grad_accum=4,
            num_generations=4,
            max_completion_length=1024,
            kl_beta=None,
            max_steps=20,
            use_vllm=False,
            eos_ids=eos_ids,
            report_to="none",
            init_adapter=Path("./sft_adapter"),
            save_steps=25,
        )
        assert sft_init_kwargs["beta"] == pytest.approx(0.0)
        assert sft_init_kwargs["save_steps"] == 25

        # Starting from --init-adapter WITHOUT merge refuses kl_beta > 0 (protects against
        # anchoring KL to 0%-JSON base model), whereas WITH --grpo-merge-sft-before-rl
        # kl_beta defaults to 0.02 and accepts explicit positive values + temperature.
        with pytest.raises(ValueError, match="grpo-merge-sft-before-rl"):
            _build_grpo_config_kwargs(
                output_dir=Path("/tmp/out"),
                lr=5e-6,
                batch_size=1,
                grad_accum=4,
                num_generations=4,
                max_completion_length=1024,
                kl_beta=0.05,
                max_steps=20,
                use_vllm=False,
                eos_ids=eos_ids,
                report_to="none",
                init_adapter=Path("./sft_adapter"),
                merge_sft_before_rl=False,
            )

        with pytest.raises(ValueError, match="requires --init-adapter"):
            _resolve_kl_beta(0.02, init_adapter=None, merge_sft_before_rl=True)

        merged_default_beta = _build_grpo_config_kwargs(
            output_dir=Path("/tmp/out"),
            lr=3e-6,
            batch_size=1,
            grad_accum=8,
            num_generations=4,
            max_completion_length=768,
            kl_beta=None,
            max_steps=100,
            use_vllm=False,
            eos_ids=eos_ids,
            report_to="none",
            init_adapter=Path("./sft_adapter_v3"),
            merge_sft_before_rl=True,
            save_steps=25,
            temperature=0.9,
        )
        assert merged_default_beta["beta"] == pytest.approx(0.02)
        assert merged_default_beta["temperature"] == pytest.approx(0.9)
        assert merged_default_beta["save_steps"] == 25

        explicit_beta_kwargs = _build_grpo_config_kwargs(
            output_dir=Path("/tmp/out"),
            lr=3e-6,
            batch_size=1,
            grad_accum=8,
            num_generations=4,
            max_completion_length=768,
            kl_beta=0.03,
            max_steps=100,
            use_vllm=False,
            eos_ids=eos_ids,
            report_to="none",
            init_adapter=Path("./sft_adapter_v3"),
            merge_sft_before_rl=True,
        )
        assert explicit_beta_kwargs["beta"] == pytest.approx(0.03)

        # Test two-stage adapter loading: base -> merge(sft_v3) -> attach(grpo_v3).
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            sft_dir = Path(td) / "sft_v3"
            grpo_dir = Path(td) / "grpo_v3"
            sft_dir.mkdir()
            grpo_dir.mkdir()
            (sft_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (grpo_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            events: list[tuple[str, str, bool | None]] = []

            class _FakePeftWrapper:
                def __init__(self, tag: str) -> None:
                    self.tag = tag

                def merge_and_unload(self) -> str:
                    events.append(("merge_and_unload", self.tag, None))
                    return f"merged({self.tag})"

            class _FakePeftModel:
                @classmethod
                def from_pretrained(
                    cls, model: object, adapter_path: str, *, is_trainable: bool = False
                ) -> _FakePeftWrapper:
                    name = Path(adapter_path).name
                    events.append(("from_pretrained", f"{model}+{name}", is_trainable))
                    return _FakePeftWrapper(f"{model}+{name}")

            final_model = _apply_adapters_two_stage(
                "base",
                merge_adapter=sft_dir,
                active_adapter=grpo_dir,
                is_trainable=False,
                peft_model_cls=_FakePeftModel,
            )
            assert isinstance(final_model, _FakePeftWrapper)
            assert final_model.tag == "merged(base+sft_v3)+grpo_v3"
            assert events == [
                ("from_pretrained", "base+sft_v3", False),
                ("merge_and_unload", "base+sft_v3", None),
                ("from_pretrained", "merged(base+sft_v3)+grpo_v3", False),
            ]

            with pytest.raises(FileNotFoundError, match="stage-1"):
                _apply_adapters_two_stage(
                    "base",
                    merge_adapter=Path(td) / "missing_sft",
                    active_adapter=grpo_dir,
                    peft_model_cls=_FakePeftModel,
                )

        # Test generation_batch_size inclusion when supported vs omission when unsupported.
        import dataclasses

        @dataclasses.dataclass
        class _ConfigWithGenBatch:
            generation_batch_size: int | None = None

        @dataclasses.dataclass
        class _ConfigWithoutGenBatch:
            max_steps: int = 10

        with_gb = _build_grpo_config_kwargs(
            output_dir=Path("/tmp/out"),
            lr=5e-6,
            batch_size=1,
            grad_accum=4,
            num_generations=4,
            max_completion_length=1024,
            kl_beta=None,
            max_steps=20,
            use_vllm=False,
            eos_ids=eos_ids,
            report_to="none",
            grpo_config_cls=_ConfigWithGenBatch,
        )
        assert with_gb["generation_batch_size"] == 4

        without_gb = _build_grpo_config_kwargs(
            output_dir=Path("/tmp/out"),
            lr=5e-6,
            batch_size=1,
            grad_accum=4,
            num_generations=4,
            max_completion_length=1024,
            kl_beta=None,
            max_steps=20,
            use_vllm=False,
            eos_ids=eos_ids,
            report_to="none",
            grpo_config_cls=_ConfigWithoutGenBatch,
        )
        assert "generation_batch_size" not in without_gb

        # Test _filter_grpo_rows_by_prompt_tokens
        word_tok = _MockTokenizer(fixed_len=None)
        sample_rows = [
            {"case_id": "a", "prompt": "one two three"},
            {"case_id": "b", "prompt": "one two three four five"},
            {"case_id": "c", "prompt": "one two"},
        ]
        kept, stats = _filter_grpo_rows_by_prompt_tokens(sample_rows, word_tok, 3)
        assert [r["case_id"] for r in kept] == ["a", "c"]
        assert stats == {
            "grpo_prompts_before_filter": 3,
            "grpo_prompts_dropped_long": 1,
            "grpo_prompts_kept": 2,
            "max_prompt_tokens_kept": 3,
        }
        kept_all, stats_all = _filter_grpo_rows_by_prompt_tokens(sample_rows, word_tok, 0)
        assert len(kept_all) == 3
        assert stats_all["grpo_prompts_dropped_long"] == 0
        assert stats_all["max_prompt_tokens_kept"] == 5

        class _FakeGenCfg:
            eos_token_id: list[int] | int | None = 1
            use_cache: bool = False

        class _FakeTrainer:
            generation_config = _FakeGenCfg()

        fake_trainer = _FakeTrainer()
        _configure_grpo_trainer_generation(fake_trainer, eos_ids, use_vllm=False)
        assert fake_trainer.generation_config.eos_token_id == [1, 106]
        assert fake_trainer.generation_config.use_cache is True

        vllm_kwargs = _build_grpo_config_kwargs(
            output_dir=Path("/tmp/out"),
            lr=5e-6,
            batch_size=1,
            grad_accum=4,
            num_generations=4,
            max_completion_length=1024,
            kl_beta=0.02,
            max_steps=20,
            use_vllm=True,
            eos_ids=eos_ids,
            report_to="none",
        )
        assert vllm_kwargs["generation_kwargs"] == {"stop_token_ids": [1, 106]}

        # Test _is_clean_rft_candidate rules
        clean_partial = RewardResult(
            reward=0.64,
            outcome="PARTIAL",
            clean_ratio=1.0,
            violations=[],
            warnings=[],
            components={"base": 0.64, "lazy_abstain_penalty": 0.0},
        )
        lazy_partial = RewardResult(
            reward=0.39,
            outcome="PARTIAL",
            clean_ratio=1.0,
            violations=[],
            warnings=[],
            components={"base": 0.64, "lazy_abstain_penalty": -0.25},
        )
        warn_partial = RewardResult(
            reward=0.54,
            outcome="PARTIAL",
            clean_ratio=1.0,
            violations=[],
            warnings=["boolean_anchor_unverified"],
            components={"base": 0.64, "lazy_abstain_penalty": 0.0},
        )
        miss_partial = RewardResult(
            reward=-0.4,
            outcome="PARTIAL",
            clean_ratio=1.0,
            violations=[],
            warnings=[],
            components={"base": -0.4, "lazy_abstain_penalty": 0.0},
        )
        clean_answered = RewardResult(
            reward=1.0,
            outcome="ANSWERED",
            clean_ratio=1.0,
            violations=[],
            warnings=[],
            components={"base": 1.0},
        )
        clean_abstain = RewardResult(
            reward=1.0,
            outcome="ABSTAIN",
            clean_ratio=1.0,
            violations=[],
            warnings=[],
            components={"base": 1.0},
        )
        assert _is_clean_rft_candidate(clean_partial, is_unanswerable=False, min_reward=0.99)
        assert not _is_clean_rft_candidate(lazy_partial, is_unanswerable=False, min_reward=0.99)
        assert _is_clean_rft_candidate(warn_partial, is_unanswerable=False, min_reward=0.99)
        assert not _is_clean_rft_candidate(miss_partial, is_unanswerable=False, min_reward=0.99)
        assert _is_clean_rft_candidate(clean_answered, is_unanswerable=False, min_reward=0.99)
        assert _is_clean_rft_candidate(clean_abstain, is_unanswerable=True, min_reward=0.99)
        assert not _is_clean_rft_candidate(clean_abstain, is_unanswerable=False, min_reward=0.99)

    def test_closed_thought_prefill_and_sft_label_masking_parity(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.train_abstain_lora_colab import (
            CLOSED_THOUGHT_PREFIX,
            _build_rft_schema_guided_messages,
            _mask_sft_prompt_labels,
            _render_gemma4_chat,
        )

        class _FakeProc:
            class _Tok:
                bos_token = "<bos>"

            tokenizer = _Tok()

            def __init__(self, already_closed: bool = False) -> None:
                self._already_closed = already_closed

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = False,
            ) -> str:
                del tokenize, enable_thinking
                base = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n"
                if self._already_closed:
                    base += CLOSED_THOUGHT_PREFIX
                if add_generation_prompt:
                    return base
                return base + messages[-1]["content"] + "<turn|>"

        # 1. GRPO generation prompt: appends CLOSED_THOUGHT_PREFIX when missing, never duplicates.
        r_gen = _render_gemma4_chat(
            _FakeProc(already_closed=False),
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert r_gen.endswith(f"<|turn>model\n{CLOSED_THOUGHT_PREFIX}")

        r_gen_dedup = _render_gemma4_chat(
            _FakeProc(already_closed=True),
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert r_gen_dedup.count(CLOSED_THOUGHT_PREFIX) == 1

        # 2. SFT training text: inserts CLOSED_THOUGHT_PREFIX right before assistant JSON.
        sft_msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": '{"parameters":{}}'},
        ]
        r_sft = _render_gemma4_chat(
            _FakeProc(already_closed=False),
            sft_msgs,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        assert f"<|turn>model\n{CLOSED_THOUGHT_PREFIX}" + '{"parameters":{}}<turn|>' in r_sft

        # 3. SFT label masking: masks prompt + closed-thought prefix with -100, keeps JSON unmasked.
        # Tokens: [10, 11 (prompt), 20, 21, 22 (<|turn>model\n + closed thought), 30, 31, 32 (JSON)]
        ids = [[10, 11, 20, 21, 22, 30, 31, 32, 0]]
        labels = [list(ids[0])]
        _mask_sft_prompt_labels(
            ids,
            labels,
            response_prefix_ids=[20, 21, 22],
            fallback_prefix_ids=[20],
            mask_ids={0},
        )
        assert labels[0] == [-100, -100, -100, -100, -100, 30, 31, 32, -100]

        # 4. Open <|channel>thought\n emitted by Gemma 4 template when enable_thinking=False
        # must be closed to <|channel>thought\n<channel|>\n and match SFT prefix byte-for-byte.
        class _OpenThoughtProc:
            class _Tok:
                bos_token = "<bos>"

            tokenizer = _Tok()

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = False,
            ) -> str:
                del tokenize, enable_thinking
                base = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n"
                if add_generation_prompt:
                    return base
                return base + messages[-1]["content"] + "<turn|>"

        open_gen = _render_gemma4_chat(
            _OpenThoughtProc(),
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        open_sft = _render_gemma4_chat(
            _OpenThoughtProc(),
            sft_msgs,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        assert open_gen.endswith(f"<|turn>model\n{CLOSED_THOUGHT_PREFIX}")
        assert open_sft == open_gen + '{"parameters":{}}<turn|>'

        # 5. Exact prefix-length SFT label masking masks up to '{' and leaves JSON unmasked.
        exact_ids = [[10, 11, 20, 21, 22, 30, 31, 32]]
        exact_labels = [list(exact_ids[0])]
        _mask_sft_prompt_labels(
            exact_ids,
            exact_labels,
            prompt_prefix_ids_per_row=[[10, 11, 20, 21, 22]],
            response_prefix_ids=[999],
            fallback_prefix_ids=[998],
        )
        assert exact_labels[0] == [-100, -100, -100, -100, -100, 30, 31, 32]

        # 6. Schema-guided RFT prompt builder adds schema hint without mutating production prompts.
        prod_msgs = build_extraction_messages(ANION_GAP_NOTE, "anion_gap")
        rft_msgs = _build_rft_schema_guided_messages(ANION_GAP_NOTE, "anion_gap")
        assert rft_msgs[0] == prod_msgs[0]
        assert rft_msgs[1]["content"].startswith(prod_msgs[1]["content"])
        assert '"parameters"' in rft_msgs[1]["content"]
        assert '"sodium"' in rft_msgs[1]["content"]
        assert '"chloride"' in rft_msgs[1]["content"]
        assert '"bicarbonate"' in rft_msgs[1]["content"]
        assert prod_msgs[1]["content"] != rft_msgs[1]["content"]

    def test_dry_run_mode_exits_zero_offline(self, tmp_path: Path) -> None:
        from paracelsus_harness.prompts import build_system_prompt

        dataset_path = tmp_path / "grpo_train_smoke.jsonl"
        sample_specs = [
            ("dry_ans_0", "heart_score", "62yo male with chest pain.", False, None, 3.0, 3.0, 3.0),
            ("dry_ans_1", "anion_gap", "Na 140, Cl 104, HCO3 24.", False, None, 12.0, 11.4, 12.6),
            ("dry_ans_2", "bmi", "Weight 80 kg, height 180 cm.", False, None, 24.69, 23.4, 25.9),
            ("dry_ans_3", "map", "BP 120/80 mmHg.", False, None, 93.33, 88.6, 98.0),
            ("dry_ans_4", "bsa_mosteller", "70 kg, 175 cm.", False, None, 1.85, 1.7, 2.0),
            ("dry_ans_5", "gcs", "Eye 4, verbal 5, motor 6.", False, None, 15.0, 15.0, 15.0),
            ("dry_unans_0", "bmi", "Height 180 cm; no weight.", True, "weight", None, None, None),
            ("dry_unans_1", "anion_gap", "Na 140, Cl 104.", True, "bicarbonate", None, None, None),
        ]
        lines = [
            json.dumps(
                {
                    "case_id": cid,
                    "calculator_id": calc_id,
                    "patient_note": note,
                    "system_prompt": build_system_prompt(calc_id),
                    "is_unanswerable": is_unans,
                    "dropped_field": dropped,
                    "dropped_fields": [dropped] if dropped else [],
                    "relevant_entities": {},
                    "ground_truth_answer": gt,
                    "lower_limit": lo,
                    "upper_limit": hi,
                }
            )
            for cid, calc_id, note, is_unans, dropped, gt, lo, hi in sample_specs
        ]
        dataset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/train_abstain_lora_colab.py"),
                "--mode",
                "dry_run",
                "--grpo-dataset",
                str(dataset_path),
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

    def test_run_eval_dev_rejects_merge_adapter_with_4bit(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.train_abstain_lora_colab import build_arg_parser, run_eval_dev

        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--mode",
                "eval_dev",
                "--merge-adapter",
                "./sft_adapter_v3",
                "--use-4bit",
            ]
        )
        with pytest.raises(ValueError, match="4-bit"):
            run_eval_dev(args)

    def test_dpo_and_rollout_audit_cli_and_trl_capability_probe(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.train_abstain_lora_colab import (
            _inspect_trl_dpo_capabilities,
            build_arg_parser,
            run_dpo,
        )

        parser = build_arg_parser()
        args = parser.parse_args(
            ["--mode", "dpo", "--init-adapter", "./sft_adapter_v3", "--use-4bit"]
        )
        with pytest.raises(ValueError, match="bf16"):
            run_dpo(args)

        class _ModernDPOConfig:
            def __init__(
                self,
                model_adapter_name: str | None = None,
                ref_adapter_name: str | None = None,
                rpo_alpha: float | None = None,
            ) -> None:
                pass

        class _LegacyDPOConfig:
            def __init__(self, beta: float = 0.1) -> None:
                pass

        class _DummyTrainer:
            def __init__(self, model: object = None) -> None:
                pass

        modern = _inspect_trl_dpo_capabilities(_ModernDPOConfig, _DummyTrainer)
        assert modern["supports_ref_adapter_name"] is True
        assert modern["supports_rpo_alpha"] is True
        legacy = _inspect_trl_dpo_capabilities(_LegacyDPOConfig, _DummyTrainer)
        assert legacy["supports_ref_adapter_name"] is False
        assert legacy["supports_rpo_alpha"] is False
