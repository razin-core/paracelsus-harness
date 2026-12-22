#!/usr/bin/env python3
"""Colab L4 training & LiteRT-LM export pipeline for Paracelsus v0.4.0 Abstain-LoRA.

Built directly on top of Google Health HAI-DEF `ft_text_litert.ipynb` (primary) and
`rl_hf.ipynb` (secondary vLLM colocate option). All heavy ML dependencies (`torch`,
`transformers`, `peft`, `trl`, `datasets`, `bitsandbytes`, `litert_lm`, `litert_torch`)
are lazy-imported inside GPU mode functions so this script runs `--mode dry_run` and
`--print-install-cmd` cleanly on ARM64 VPS with 0 GPU packages installed.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paracelsus_harness.calculators.registry import get_calculator_spec  # noqa: E402
from paracelsus_harness.training.gemma4_format import (  # noqa: E402
    build_extraction_messages,
    make_trl_grpo_reward_func,
    split_gemma4_thought_and_content,
)
from paracelsus_harness.training.grpo_reward import (  # noqa: E402
    RewardResult,
    score_grpo_completion,
)

DEFAULT_MODEL_ID = "google/medgemma-2-E4B-it"
CLOSED_THOUGHT_PREFIX = "<|channel>thought\n<channel|>\n"
_MODEL_TURN_MARKERS: tuple[str, ...] = ("<|turn>model\n", "<start_of_turn>model\n")
LLM_INT8_SKIP_MODULES: tuple[str, ...] = (
    "vision_tower",
    "audio_tower",
    "embed_vision",
    "embed_audio",
    "lm_head",
    "embed_tokens_per_layer",
)
LM_LINEAR_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

COLAB_INSTALL_CMD = "\n".join(
    [
        "# Exact pinned Colab L4 bootstrap from HAI-DEF ft_text_litert.ipynb",
        'pip install -q -U "typing_extensions>=4.16.0" "transformers>=5.15.0,<5.24.0" '
        '"peft>=0.19.0" "trl>=0.16.0" "bitsandbytes>=0.45.0" "accelerate>=1.4.0" '
        '"datasets>=3.2.0" "tensorboard"',
        "pip uninstall -y -q tensorflow",
        'pip install -q -U --pre "tf-nightly" "litert-torch-nightly>=0.11.0.dev20261023" '
        '"litert-quantizer-nightly" "protobuf>=6.31.1"',
        "pip uninstall -y -q litert-lm-nightly litert-lm-api-nightly litert-lm-builder-nightly",
        'pip install -q -U "litert-lm>=0.20.1" "litert-lm-api>=0.20.1" "litert-lm-builder>=0.20.1"',
        'pip install -q --force-reinstall --no-deps "litert-lm-builder>=0.20.1" '
        '"protobuf>=6.31.1" "typing_extensions>=4.16.0"',
    ]
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _apply_colab_runtime_guards() -> None:
    """Apply typing_extensions, W&B, mslk, torchao, and pre-Ampere guards from ft_text_litert."""
    import importlib
    import importlib.util

    import typing_extensions

    importlib.reload(typing_extensions)
    for sym in ("Sentinel", "TypeForm"):
        if not hasattr(typing_extensions, sym):
            setattr(typing_extensions, sym, typing_extensions.Any)
    os.environ["WANDB_DISABLED"] = "true"

    if os.environ.get("MSLK_PYTHON_ONLY") != "1" and importlib.util.find_spec("mslk") is not None:
        try:
            import mslk as _mslk_probe  # noqa: F401
        except (OSError, ImportError):
            for mod_name in [k for k in list(sys.modules) if k == "mslk" or k.startswith("mslk.")]:
                sys.modules.pop(mod_name, None)
            os.environ["MSLK_PYTHON_ONLY"] = "1"

    import torch
    import transformers.integrations.integration_utils as _tii
    import transformers.utils as _tu
    import transformers.utils.import_utils as _tui

    for mod_name in [k for k in list(sys.modules) if k.startswith("wandb")]:
        sys.modules.pop(mod_name, None)
    _tu.is_wandb_available = _tui.is_wandb_available = _tii.is_wandb_available = lambda: False

    try:
        import peft.import_utils as _pi
        import peft.tuners.lora.torchao as _pt

        try:
            _pi.is_torchao_available()
        except Exception:
            _pi.is_torchao_available = _pt.is_torchao_available = lambda: False
    except Exception:
        pass

    if not getattr(torch, "_litert_lm_bf16_fp32_gemm_patched", False):
        orig_addmm = torch.addmm

        def _safe_addmm(
            inp: Any,
            m1: Any,
            m2: Any,
            *args: Any,
            out_dtype: Any = None,
            out: Any = None,
            **kw: Any,
        ) -> Any:
            if (
                out_dtype == torch.float32
                and isinstance(m1, torch.Tensor)
                and m1.is_cuda
                and m1.dtype in (torch.bfloat16, torch.float16)
                and torch.cuda.get_device_capability(m1.device)[0] < 8
            ):
                if out is not None:
                    kw["out"] = out
                return orig_addmm(
                    inp.to(torch.float32),
                    m1.to(torch.float32),
                    m2.to(torch.float32),
                    *args,
                    **kw,
                )
            if out_dtype is not None:
                kw["out_dtype"] = out_dtype
            if out is not None:
                kw["out"] = out
            return orig_addmm(inp, m1, m2, *args, **kw)

        torch.addmm = _safe_addmm
        torch._litert_lm_bf16_fp32_gemm_patched = True


def _resolve_use_4bit(use_4bit_flag: bool | None) -> bool:
    import torch

    if use_4bit_flag is not None:
        return use_4bit_flag
    if not torch.cuda.is_available():
        return False
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    return vram_gb < 22.0


def _load_gemma4_eager_config(model_id: str, *, local_files_only: bool = False) -> Any:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id, local_files_only=local_files_only)
    for sub in (
        cfg,
        getattr(cfg, "text_config", None),
        getattr(cfg, "vision_config", None),
        getattr(cfg, "audio_config", None),
    ):
        if sub is not None:
            sub._attn_implementation = "eager"
            sub._attn_implementation_internal = "eager"
    return cfg


def _get_quantization_config(use_4bit: bool) -> Any:
    if not use_4bit:
        return None
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
        llm_int8_skip_modules=list(LLM_INT8_SKIP_MODULES),
    )


def _inject_closed_thought_prefix(
    rendered: str,
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    """Force Gemma 4 closed-thought prefill when enable_thinking=False (GRPO + SFT parity)."""
    if enable_thinking:
        return rendered

    # Find the last model turn marker in the rendered chat string.
    best_pos = -1
    best_marker = ""
    for marker in _MODEL_TURN_MARKERS:
        pos = rendered.rfind(marker)
        if pos > best_pos:
            best_pos = pos
            best_marker = marker
    if best_pos < 0:
        return rendered

    after_idx = best_pos + len(best_marker)
    tail = rendered[after_idx:]
    if "<channel|>" in tail:
        return rendered
    if add_generation_prompt:
        if tail == "":
            return rendered + CLOSED_THOUGHT_PREFIX
        if tail == "<|channel>thought\n":
            return rendered + "<channel|>\n"
        if tail == "<|channel>thought":
            return rendered + "\n<channel|>\n"
        if tail.rstrip() == "<|channel>thought":
            return rendered[:after_idx] + CLOSED_THOUGHT_PREFIX
        return rendered
    # For SFT (add_generation_prompt=False), close any open <|channel>thought prefix or insert
    # CLOSED_THOUGHT_PREFIX right before assistant JSON so SFT matches GRPO byte-for-byte.
    if tail.startswith("<|channel>thought\n"):
        return rendered[:after_idx] + CLOSED_THOUGHT_PREFIX + tail[len("<|channel>thought\n") :]
    if tail.startswith("<|channel>thought"):
        return (
            rendered[:after_idx]
            + CLOSED_THOUGHT_PREFIX
            + tail[len("<|channel>thought") :].lstrip("\n")
        )
    return rendered[:after_idx] + CLOSED_THOUGHT_PREFIX + tail


def _render_gemma4_chat(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    bos_tok = processor.tokenizer.bos_token or "<bos>"
    rendered = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )
    if "[{'type':" in rendered or '[{"type":' in rendered:
        norm_msgs = [
            {
                "role": m["role"],
                "content": (
                    "\n".join(x.get("text", "") for x in m["content"] if isinstance(x, dict))
                    if isinstance(m["content"], list)
                    else m["content"]
                ),
            }
            for m in messages
        ]
        rendered = processor.apply_chat_template(
            norm_msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    if not rendered.startswith(bos_tok):
        rendered = bos_tok + rendered
    return _inject_closed_thought_prefix(
        rendered,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )


def _mask_sft_prompt_labels(
    input_ids_rows: list[list[int]],
    labels: Any,
    *,
    prompt_prefix_ids_per_row: list[list[int]] | None = None,
    response_prefix_ids: list[int] | None = None,
    fallback_prefix_ids: list[int] | None = None,
    mask_ids: set[int] | None = None,
) -> Any:
    """Mask prompt tokens (including closed-thought prefix) with -100 up to assistant JSON.

    Uses exact tokenized prompt_prefix_ids_per_row when full_ids[:len(prompt_ids)] == prompt_ids,
    falling back to marker subsequence search if a BPE boundary merges across the split.
    """
    prefixes = [p for p in (response_prefix_ids, fallback_prefix_ids) if p]
    for r_idx, row_ids in enumerate(input_ids_rows):
        if mask_ids:
            for c_idx, tid in enumerate(row_ids):
                if tid in mask_ids:
                    labels[r_idx][c_idx] = -100

        exact_matched = False
        if prompt_prefix_ids_per_row is not None and r_idx < len(prompt_prefix_ids_per_row):
            p_ids = prompt_prefix_ids_per_row[r_idx]
            if p_ids and len(p_ids) <= len(row_ids) and row_ids[: len(p_ids)] == p_ids:
                for c_idx in range(len(p_ids)):
                    labels[r_idx][c_idx] = -100
                exact_matched = True

        if not exact_matched:
            for prefix in prefixes:
                m_len = len(prefix)
                found_pos = -1
                for pos in range(len(row_ids) - m_len, -1, -1):
                    if row_ids[pos : pos + m_len] == prefix:
                        found_pos = pos + m_len
                        break
                if found_pos >= 0:
                    for c_idx in range(found_pos):
                        labels[r_idx][c_idx] = -100
                    break
    return labels


def _build_rft_schema_guided_messages(
    patient_note: str,
    calculator_id: str,
    *,
    question: str | None = None,
) -> list[dict[str, str]]:
    """Build RFT-only schema-guided messages (for generation without GBNF).

    Saved SFT traces MUST still use pure build_extraction_messages() for 0% train/serve drift.
    """
    msgs = build_extraction_messages(patient_note, calculator_id, question=question)
    spec = get_calculator_spec(calculator_id)
    param_template: dict[str, Any] = {}
    for policy in spec.fields:
        if policy.field_kind == "numeric_measurement":
            param_template[policy.name] = {
                "status": "present|not_mentioned|conflicting",
                "raw_quote": "<verbatim quote or null>",
                "value": "<number or null>",
                "unit": f"<{policy.canonical_unit or 'unit'} or null>",
            }
        elif policy.field_kind == "clinical_judgment":
            val_hint = "|".join(policy.enum_values) if policy.enum_values else "true|false"
            param_template[policy.name] = {
                "status": "present|absent|not_mentioned|conflicting",
                "raw_quotes": ["<verbatim quote>"],
                "rationale": "<brief rationale>",
                "value": f"<{val_hint}|null>",
            }
        else:
            val_hint = "|".join(policy.enum_values) if policy.enum_values else "true|false"
            param_template[policy.name] = {
                "status": "present|absent|not_mentioned|conflicting",
                "raw_quote": "<verbatim quote or null>",
                "value": f"<{val_hint}|null>",
            }
    schema_hint = json.dumps(
        {"extraction_notes": "<brief notes>", "parameters": param_template},
        ensure_ascii=False,
    )
    guided_user = (
        f"{msgs[-1]['content']}\n\n"
        "Return ONLY a single JSON object matching this exact structure (no extra text):\n"
        f"{schema_hint}"
    )
    return [msgs[0], {"role": "user", "content": guided_user}]


def _discover_lm_target_modules(model: Any) -> list[str]:
    import torch

    return [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and "language_model" in name
        and "embed_tokens_per_layer" not in name
        and name.endswith(LM_LINEAR_SUFFIXES)
    ]


def _gemma4_safe_prepare_model_for_kbit_training(
    model: Any,
    use_gradient_checkpointing: bool = True,
    gradient_checkpointing_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Keep Gemma 4 bf16 non-quantized buffers in bf16 during QLoRA prep (ft_text_litert)."""
    del kwargs
    for p in model.parameters():
        p.requires_grad = False
    if use_gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs or {"use_reentrant": False}
        )
        model.config.use_cache = False
    return model


def _dequantize_qlora_model_to_bf16_cpu(q_model: Any) -> Any:
    """Dequantize 4-bit NF4 Linear4bit layers one-by-one to bf16 nn.Linear on CPU."""
    import bitsandbytes as bnb
    import torch

    try:
        from accelerate.hooks import remove_hook_from_submodules

        remove_hook_from_submodules(q_model)
    except Exception:
        pass

    for _, parent_mod in list(q_model.named_modules()):
        for child_name, child_mod in list(parent_mod.named_children()):
            if isinstance(child_mod, bnb.nn.Linear4bit) or hasattr(
                getattr(child_mod, "weight", None), "quant_state"
            ):
                w_q = child_mod.weight
                w_dq = bnb.functional.dequantize_4bit(w_q.data, w_q.quant_state).to(
                    device="cpu", dtype=torch.bfloat16
                )
                new_linear = torch.nn.Linear(
                    child_mod.in_features,
                    child_mod.out_features,
                    bias=(child_mod.bias is not None),
                    device="cpu",
                    dtype=torch.bfloat16,
                )
                with torch.no_grad():
                    new_linear.weight.copy_(w_dq)
                    if child_mod.bias is not None:
                        new_linear.bias.copy_(
                            child_mod.bias.data.to(device="cpu", dtype=torch.bfloat16)
                        )
                setattr(parent_mod, child_name, new_linear)
                del child_mod, w_q, w_dq

    for mod in q_model.modules():
        for attr in (
            "hf_device_map",
            "is_loaded_in_4bit",
            "is_loaded_in_8bit",
            "quantization_method",
        ):
            if hasattr(mod, attr):
                try:
                    delattr(mod, attr)
                except Exception:
                    pass
    return q_model


def _resolve_gemma4_eos_ids(tokenizer: Any) -> list[int]:
    """Include both eos_token_id and Gemma 4 <turn|> stop token when available."""
    eos_ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        eos_ids.append(eos_id)
    elif isinstance(eos_id, (list, tuple)):
        for tid in eos_id:
            if isinstance(tid, int) and tid not in eos_ids:
                eos_ids.append(tid)
    turn_end_id = tokenizer.convert_tokens_to_ids("<turn|>")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(turn_end_id, int) and turn_end_id not in eos_ids and turn_end_id != unk_id:
        eos_ids.append(turn_end_id)
    return eos_ids


def _is_clean_rft_candidate(
    res: RewardResult,
    *,
    is_unanswerable: bool,
    min_reward: float,
) -> bool:
    """Accept clean ANSWERED, clean unanswerable ABSTAIN, and clean PARTIAL score traces."""
    if res.violations:
        return False
    if is_unanswerable:
        return res.outcome == "ABSTAIN" and res.reward >= min_reward
    if res.outcome == "ANSWERED":
        return res.reward >= min_reward
    if res.outcome == "PARTIAL":
        return (
            res.components.get("base", 0.0) >= 0.50
            and res.components.get("lazy_abstain_penalty", 0.0) == 0.0
        )
    return False


def _resolve_kl_beta(
    kl_beta: float | None,
    *,
    init_adapter: Path | None,
    merge_sft_before_rl: bool = False,
) -> float:
    """Resolve GRPO KL beta and guard against anchoring to 0%-JSON base model.

    - With --init-adapter and --grpo-merge-sft-before-rl: KL anchors to merged SFT (default 0.02).
    - With --init-adapter and WITHOUT merge: kl_beta > 0 is disallowed (raises ValueError);
      default resolves to 0.0 (DAPO / Dr. GRPO).
    - Training from base without --init-adapter: default 0.02.
    """
    if merge_sft_before_rl and init_adapter is None:
        raise ValueError("--grpo-merge-sft-before-rl requires --init-adapter.")
    if kl_beta is not None:
        val = float(kl_beta)
        if init_adapter is not None and not merge_sft_before_rl and val > 0.0:
            raise ValueError(
                "Refusing --kl-beta > 0 with --init-adapter without --grpo-merge-sft-before-rl: "
                "TRL disable_adapter() would anchor KL to the 0%-JSON base model instead of SFT. "
                "Pass --grpo-merge-sft-before-rl (recommended) or set --kl-beta 0.0."
            )
        return val
    if init_adapter is not None and not merge_sft_before_rl:
        return 0.0
    return 0.02


def _apply_adapters_two_stage(
    base_model: Any,
    *,
    merge_adapter: Path | None = None,
    active_adapter: Path | None = None,
    is_trainable: bool = False,
    peft_model_cls: Any = None,
) -> Any:
    """Load optional stage-1 adapter via merge_and_unload(), then optional stage-2 adapter."""
    if merge_adapter is None and active_adapter is None:
        return base_model
    if peft_model_cls is None:
        from peft import PeftModel

        peft_model_cls = PeftModel

    model = base_model
    if merge_adapter is not None:
        if not (merge_adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Missing stage-1 LoRA adapter_config.json in --merge-adapter={merge_adapter}"
            )
        model = peft_model_cls.from_pretrained(model, str(merge_adapter)).merge_and_unload()
    if active_adapter is not None:
        if not (active_adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Missing stage-2 LoRA adapter_config.json in adapter dir {active_adapter}"
            )
        model = peft_model_cls.from_pretrained(
            model, str(active_adapter), is_trainable=is_trainable
        )
    return model


def _supports_config_field(cfg_cls: Any, field_name: str) -> bool:
    """Check whether a Trainer/GRPOConfig class accepts field_name (dataclass or signature)."""
    if cfg_cls is None:
        return True
    if dataclasses.is_dataclass(cfg_cls):
        return any(f.name == field_name for f in dataclasses.fields(cfg_cls))
    try:
        params = inspect.signature(cfg_cls.__init__).parameters
        return field_name in params
    except (TypeError, ValueError):
        return False


def _filter_grpo_rows_by_prompt_tokens(
    formatted_rows: list[dict[str, Any]],
    tokenizer: Any,
    max_prompt_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter GRPO prompts exceeding max_prompt_tokens (0 disables filtering) to prevent L4 OOM."""
    kept: list[dict[str, Any]] = []
    dropped = 0
    max_kept = 0
    for row in formatted_rows:
        prompt_text = str(row["prompt"])
        if hasattr(tokenizer, "encode"):
            tok_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))
        else:
            tok_len = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        if max_prompt_tokens > 0 and tok_len > max_prompt_tokens:
            dropped += 1
            continue
        kept.append(row)
        if tok_len > max_kept:
            max_kept = tok_len
    stats = {
        "grpo_prompts_before_filter": len(formatted_rows),
        "grpo_prompts_dropped_long": dropped,
        "grpo_prompts_kept": len(kept),
        "max_prompt_tokens_kept": max_kept,
    }
    return kept, stats


def _build_grpo_config_kwargs(
    *,
    output_dir: Path,
    lr: float,
    batch_size: int,
    grad_accum: int,
    num_generations: int,
    max_completion_length: int,
    kl_beta: float | None,
    max_steps: int,
    use_vllm: bool,
    eos_ids: list[int],
    report_to: str,
    init_adapter: Path | None = None,
    merge_sft_before_rl: bool = False,
    save_steps: int = 50,
    temperature: float | None = None,
    generation_batch_size: int | None = None,
    grpo_config_cls: Any = None,
) -> dict[str, Any]:
    """Build TRL GRPOConfig kwargs with proper generation_kwargs for HF vs vLLM backends."""
    eff_grad_accum = grad_accum
    if (batch_size * eff_grad_accum) % num_generations != 0:
        eff_grad_accum = max(1, (num_generations + batch_size - 1) // batch_size)

    resolved_beta = _resolve_kl_beta(
        kl_beta,
        init_adapter=init_adapter,
        merge_sft_before_rl=merge_sft_before_rl,
    )
    resolved_save_steps = max(1, int(save_steps))

    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": lr,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": eff_grad_accum,
        "num_generations": num_generations,
        "max_completion_length": max_completion_length,
        "beta": resolved_beta,
        "max_steps": max_steps,
        "logging_steps": max(1, min(5, max_steps // 2)),
        "save_steps": resolved_save_steps,
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "use_vllm": bool(use_vllm),
        "report_to": report_to,
        "push_to_hub": False,
    }
    if temperature is not None and _supports_config_field(grpo_config_cls, "temperature"):
        grpo_kwargs["temperature"] = float(temperature)
    if use_vllm:
        grpo_kwargs["vllm_mode"] = "colocate"
        grpo_kwargs["vllm_gpu_memory_utilization"] = 0.30
        grpo_kwargs["generation_kwargs"] = {"stop_token_ids": list(eos_ids)}
    else:
        grpo_kwargs["generation_kwargs"] = {"use_cache": True}
        if _supports_config_field(grpo_config_cls, "generation_batch_size"):
            grpo_kwargs["generation_batch_size"] = int(generation_batch_size or num_generations)
    return grpo_kwargs


def _configure_grpo_trainer_generation(
    trainer: Any,
    eos_ids: list[int],
    *,
    use_vllm: bool,
) -> None:
    """Patch TRL GRPOTrainer's own generation_config after init (TRL overwrites model config)."""
    if use_vllm:
        return
    gen_cfg = getattr(trainer, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.eos_token_id = list(eos_ids)
        gen_cfg.use_cache = True


def _warn_if_pre_ampere_gpu(mode: str) -> None:
    import torch

    if not torch.cuda.is_available():
        return
    major, minor = torch.cuda.get_device_capability(0)
    if major < 8:
        gpu_name = torch.cuda.get_device_name(0)
        print(
            f"[WARN] [{mode}] Pre-Ampere GPU detected ({gpu_name}, SM {major}.{minor}): "
            "no native bf16 Tensor Cores; suitable for short smoke tests only. "
            "Use SM >= 8 (e.g. Colab L4) for full training runs.",
            file=sys.stderr,
        )


def _warn_if_thinking_drift(enable_thinking: bool) -> None:
    """Production adapters (LiteRTAdapter & OpenAICompatibleAdapter) run enable_thinking=False."""
    if enable_thinking:
        print(
            "[WARN] --enable-thinking is True, whereas production adapters "
            "(LiteRTAdapter.enable_thinking=False and OpenAICompatibleAdapter "
            "chat_template_kwargs={'enable_thinking': False}) disable thinking. "
            "Ensure serving chat template matches training to avoid train/serve drift.",
            file=sys.stderr,
        )


def _parse_prefill_lengths(raw: str) -> list[int]:
    values = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"Invalid --export-prefill-lengths value: {raw!r}")
    return values


def _load_base_model_and_processor(
    model_id: str,
    *,
    use_4bit: bool,
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        config=_load_gemma4_eager_config(model_id, local_files_only=local_files_only),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        quantization_config=_get_quantization_config(use_4bit),
        local_files_only=local_files_only,
    )
    return model, processor


def run_rft_collect(args: argparse.Namespace) -> dict[str, Any]:
    """Rejection-sampling SFT trace collection filtered through live G0.3.1 guards."""
    _apply_colab_runtime_guards()
    import torch

    use_4bit = _resolve_use_4bit(args.use_4bit)
    model, processor = _load_base_model_and_processor(
        args.model_id, use_4bit=use_4bit, local_files_only=args.local_files_only
    )
    model.eval()
    model.config.use_cache = True
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    pad_tok = processor.tokenizer.pad_token or "<pad>"

    eos_ids = _resolve_gemma4_eos_ids(processor.tokenizer)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.eos_token_id = eos_ids
        model.generation_config.use_cache = True

    prompts = _load_jsonl(args.sft_prompts)
    if args.max_samples > 0:
        prompts = prompts[: args.max_samples]

    clean_records: list[dict[str, Any]] = []
    coverage_by_calc: Counter[str] = Counter()
    outcomes_dist: Counter[str] = Counter()
    violations_counter: Counter[str] = Counter()
    total_completion_tokens = 0
    total_scored = 0
    first_failed_preview: str | None = None
    answered_kept = 0
    partial_kept = 0
    unanswerable_kept = 0
    _warn_if_thinking_drift(bool(args.enable_thinking))

    with torch.inference_mode():
        for start in range(0, len(prompts), args.batch_size):
            batch_rows = prompts[start : start + args.batch_size]
            rendered = [
                _render_gemma4_chat(
                    processor,
                    _build_rft_schema_guided_messages(
                        row["patient_note"],
                        row["calculator_id"],
                        question=row.get("question"),
                    ),
                    add_generation_prompt=True,
                    enable_thinking=bool(args.enable_thinking),
                )
                for row in batch_rows
            ]
            inputs = processor.tokenizer(
                rendered,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
                add_special_tokens=False,
            ).to(model.device)
            input_len = inputs["input_ids"].shape[1]

            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_completion_length,
                do_sample=True,
                temperature=args.temperature,
                num_return_sequences=args.num_samples,
                eos_token_id=eos_ids,
                pad_token_id=processor.tokenizer.pad_token_id,
                use_cache=True,
            )
            gen_ids = outputs[:, input_len:]
            decoded = [
                s.replace(pad_tok, "").strip()
                for s in processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=False)
            ]

            for row_idx, row in enumerate(batch_rows):
                candidates: list[tuple[int, str, float, str]] = []
                seen_content: set[str] = set()
                is_unans = bool(row.get("is_unanswerable", False))
                for k_idx in range(args.num_samples):
                    flat_i = row_idx * args.num_samples + k_idx
                    raw_out = decoded[flat_i]
                    _, content = split_gemma4_thought_and_content(raw_out)
                    n_tok = int((gen_ids[flat_i] != processor.tokenizer.pad_token_id).sum().item())
                    total_completion_tokens += n_tok
                    total_scored += 1
                    res = score_grpo_completion(
                        content,
                        row["patient_note"],
                        row["calculator_id"],
                        row,
                        completion_tokens=n_tok,
                    )
                    outcomes_dist[res.outcome] += 1
                    for v_label in res.violations:
                        violations_counter[v_label] += 1
                    if not _is_clean_rft_candidate(
                        res, is_unanswerable=is_unans, min_reward=args.min_reward
                    ):
                        if first_failed_preview is None:
                            first_failed_preview = raw_out[:200]
                        continue
                    if not content or content in seen_content:
                        continue
                    seen_content.add(content)
                    candidates.append((n_tok, content, res.reward, res.outcome))

                candidates.sort(key=lambda item: item[0])
                for n_tok, content, reward, outcome in candidates[: args.top_k]:
                    msgs = build_extraction_messages(
                        row["patient_note"],
                        row["calculator_id"],
                        question=row.get("question"),
                    )
                    msgs.append({"role": "assistant", "content": content})
                    clean_records.append(
                        {
                            "case_id": row["case_id"],
                            "calculator_id": row["calculator_id"],
                            "is_unanswerable": is_unans,
                            "dropped_fields": row.get("dropped_fields", []),
                            "outcome": outcome,
                            "reward": reward,
                            "completion_tokens": n_tok,
                            "messages": msgs,
                        }
                    )
                    coverage_by_calc[row["calculator_id"]] += 1
                    if is_unans:
                        unanswerable_kept += 1
                    elif outcome == "PARTIAL":
                        partial_kept += 1
                    else:
                        answered_kept += 1

    args.sft_clean_out.parent.mkdir(parents=True, exist_ok=True)
    with args.sft_clean_out.open("w", encoding="utf-8") as f:
        for rec in clean_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "mode": "rft_collect",
        "prompts_total": len(prompts),
        "samples_scored": total_scored,
        "clean_traces_kept": len(clean_records),
        "answered_kept": answered_kept,
        "partial_kept": partial_kept,
        "unanswerable_kept": unanswerable_kept,
        "mean_completion_tokens": (
            round(total_completion_tokens / total_scored, 1) if total_scored else 0.0
        ),
        "outcomes_distribution": dict(sorted(outcomes_dist.items())),
        "top_violations": dict(violations_counter.most_common(10)),
        "first_failed_completion_preview": first_failed_preview,
        "per_calculator": dict(sorted(coverage_by_calc.items())),
        "output_path": str(args.sft_clean_out),
    }
    print(json.dumps(summary, indent=2))
    return summary


def _collect_runtime_versions() -> dict[str, str | None]:
    """Collect installed transformers/peft/torch versions without forcing heavy imports."""
    import importlib.metadata as _ilm

    def _safe_ver(pkg: str) -> str | None:
        try:
            return _ilm.version(pkg)
        except _ilm.PackageNotFoundError:
            return None

    return {
        "transformers_version": _safe_ver("transformers"),
        "peft_version": _safe_ver("peft"),
        "torch_version": _safe_ver("torch"),
    }


def run_sft(args: argparse.Namespace) -> dict[str, Any]:
    """Run TRL SFTTrainer (LoRA r=8, alpha=16) on clean RFT traces."""
    _apply_colab_runtime_guards()
    import datasets
    import peft
    import peft.utils.other as _peft_other
    import torch
    import trl.trainer.sft_trainer as _sft_trainer_mod
    import trl.trainer.utils as _trl_utils_mod
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    peft.prepare_model_for_kbit_training = _peft_other.prepare_model_for_kbit_training = (
        _gemma4_safe_prepare_model_for_kbit_training
    )
    _sft_trainer_mod.prepare_model_for_kbit_training = _gemma4_safe_prepare_model_for_kbit_training
    _trl_utils_mod.peft_module_casting_to_bf16 = lambda m: m
    if hasattr(_sft_trainer_mod, "peft_module_casting_to_bf16"):
        _sft_trainer_mod.peft_module_casting_to_bf16 = lambda m: m

    _warn_if_pre_ampere_gpu("sft")
    _warn_if_thinking_drift(bool(args.enable_thinking))
    use_4bit = _resolve_use_4bit(args.use_4bit)
    base_model, processor = _load_base_model_and_processor(
        args.model_id, use_4bit=use_4bit, local_files_only=args.local_files_only
    )
    processor.tokenizer.padding_side = "right"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    target_modules = _discover_lm_target_modules(base_model)
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules or None,
    )
    if use_4bit:
        base_model = _gemma4_safe_prepare_model_for_kbit_training(base_model)
    else:
        base_model.enable_input_require_grads()

    raw_rows = _load_jsonl(args.sft_clean_out)
    # Filter examples exceeding --sft-max-length so SFT never trains on truncated JSON outputs.
    filtered_rows: list[dict[str, Any]] = []
    dropped_truncated_examples = 0
    for row in raw_rows:
        rendered_full = _render_gemma4_chat(
            processor,
            row["messages"],
            add_generation_prompt=False,
            enable_thinking=bool(args.enable_thinking),
        ).strip()
        tok_len = len(processor.tokenizer(rendered_full, add_special_tokens=False)["input_ids"])
        if tok_len > args.sft_max_length:
            dropped_truncated_examples += 1
        else:
            filtered_rows.append(row)
    if dropped_truncated_examples:
        print(
            f"[INFO] [sft] Dropped {dropped_truncated_examples}/{len(raw_rows)} examples "
            f"exceeding sft_max_length={args.sft_max_length}.",
            file=sys.stderr,
        )
    if not filtered_rows:
        raise RuntimeError(
            f"All {len(raw_rows)} SFT examples exceeded --sft-max-length={args.sft_max_length}."
        )
    train_ds = datasets.Dataset.from_list(filtered_rows)

    turn_ids = processor.tokenizer.encode("<|turn>model\n", add_special_tokens=False)
    response_prefix_ids = (
        processor.tokenizer.encode(
            f"<|turn>model\n{CLOSED_THOUGHT_PREFIX}", add_special_tokens=False
        )
        if not args.enable_thinking
        else turn_ids
    )
    mask_ids = {
        tid
        for tid in (
            processor.tokenizer.pad_token_id,
            getattr(processor.tokenizer, "boi_token_id", None),
            getattr(processor.tokenizer, "image_token_id", None),
            getattr(processor.tokenizer, "eoi_token_id", None),
        )
        if tid is not None
    }

    def gemma4_sft_collate_fn(examples: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [
            _render_gemma4_chat(
                processor,
                ex["messages"],
                add_generation_prompt=False,
                enable_thinking=bool(args.enable_thinking),
            ).strip()
            for ex in examples
        ]
        prompt_prefix_ids_per_row = [
            processor.tokenizer(
                _render_gemma4_chat(
                    processor,
                    ex["messages"][:-1],
                    add_generation_prompt=True,
                    enable_thinking=bool(args.enable_thinking),
                ),
                add_special_tokens=False,
            )["input_ids"]
            for ex in examples
        ]
        batch = processor.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.sft_max_length,
            add_special_tokens=False,
        )
        labels = batch["input_ids"].clone()
        _mask_sft_prompt_labels(
            batch["input_ids"].tolist(),
            labels,
            prompt_prefix_ids_per_row=prompt_prefix_ids_per_row,
            response_prefix_ids=response_prefix_ids,
            fallback_prefix_ids=turn_ids,
            mask_ids=mask_ids,
        )
        batch["labels"] = labels
        return dict(batch)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sft_args = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        max_grad_norm=0.3,
        lr_scheduler_type="cosine",
        logging_steps=5,
        save_strategy="epoch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        report_to=args.report_to,
        push_to_hub=False,
    )
    trainer = SFTTrainer(
        model=base_model,
        args=sft_args,
        train_dataset=train_ds,
        peft_config=lora_config,
        processing_class=processor,
        data_collator=gemma4_sft_collate_fn,
    )
    trainer.train()
    trainer.save_model(output_dir=str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))
    summary = {
        "mode": "sft",
        "base_model_id": args.model_id,
        **_collect_runtime_versions(),
        "train_examples": len(filtered_rows),
        "dropped_truncated_examples": dropped_truncated_examples,
        "sft_max_length": args.sft_max_length,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "output_dir": str(args.output_dir),
        "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available()
        else 0.0,
    }
    (args.output_dir / "sft_train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


def run_grpo(args: argparse.Namespace) -> dict[str, Any]:
    """Run TRL GRPOTrainer initialized from --init-adapter or base MedGemma-2-E4B."""
    _apply_colab_runtime_guards()
    import gc

    import datasets
    import peft
    import peft.utils.other as _peft_other
    import torch
    from peft import LoraConfig, PeftModel
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    class _CudaEmptyCacheCallback(TrainerCallback):  # type: ignore[misc]
        """Release fragmented CUDA allocator blocks between GRPO steps and saves."""

        def on_step_end(self, *cb_args: Any, **cb_kwargs: Any) -> None:
            del cb_args, cb_kwargs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def on_save(self, *cb_args: Any, **cb_kwargs: Any) -> None:
            del cb_args, cb_kwargs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    peft.prepare_model_for_kbit_training = _peft_other.prepare_model_for_kbit_training = (
        _gemma4_safe_prepare_model_for_kbit_training
    )

    _warn_if_pre_ampere_gpu("grpo")
    _warn_if_thinking_drift(bool(args.enable_thinking))
    merge_sft = bool(args.grpo_merge_sft_before_rl)
    # Fail fast before loading weights if KL/merge contract is violated.
    _resolve_kl_beta(
        args.kl_beta,
        init_adapter=args.init_adapter,
        merge_sft_before_rl=merge_sft,
    )
    use_4bit = _resolve_use_4bit(args.use_4bit)
    if merge_sft and use_4bit:
        raise ValueError(
            "--grpo-merge-sft-before-rl requires bf16 base weights (--no-use-4bit on L4/A100); "
            "direct merge_and_unload() on 4-bit quantized weights is disallowed."
        )
    base_model, processor = _load_base_model_and_processor(
        args.model_id, use_4bit=use_4bit, local_files_only=args.local_files_only
    )
    # Left padding is mandatory for batched GRPOTrainer rollout generation.
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    # Keep model.config.use_cache = False for gradient checkpointing backward pass,
    # while enabling KV-cache + Gemma 4 <turn|> EOS stop token on generation_config for rollouts.
    eos_ids = _resolve_gemma4_eos_ids(processor.tokenizer)

    peft_config: Any = None
    if args.init_adapter is not None and merge_sft:
        # Merge SFT LoRA into bf16 base so GRPOTrainer KL anchors to SFT (96%+ JSON) via
        # disable_adapter(), then attach a fresh GRPO LoRA adapter via peft_config.
        base_model = _apply_adapters_two_stage(
            base_model,
            merge_adapter=args.init_adapter,
            active_adapter=None,
            is_trainable=False,
            peft_model_cls=PeftModel,
        )
        base_model.enable_input_require_grads()
        target_modules = _discover_lm_target_modules(base_model)
        peft_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_modules or None,
        )
    elif args.init_adapter is not None:
        if use_4bit:
            base_model = _gemma4_safe_prepare_model_for_kbit_training(base_model)
        else:
            base_model.enable_input_require_grads()
        base_model = _apply_adapters_two_stage(
            base_model,
            merge_adapter=None,
            active_adapter=args.init_adapter,
            is_trainable=True,
            peft_model_cls=PeftModel,
        )
    else:
        if use_4bit:
            base_model = _gemma4_safe_prepare_model_for_kbit_training(base_model)
        else:
            base_model.enable_input_require_grads()
        target_modules = _discover_lm_target_modules(base_model)
        peft_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_modules or None,
        )

    if hasattr(base_model, "generation_config") and base_model.generation_config is not None:
        base_model.generation_config.eos_token_id = eos_ids
        base_model.generation_config.use_cache = True

    bos_tok = processor.tokenizer.bos_token or "<bos>"
    adds_bos = getattr(processor.tokenizer, "add_bos_token", True)

    raw_rows = _load_jsonl(args.grpo_dataset)
    if args.max_samples > 0:
        raw_rows = raw_rows[: args.max_samples]

    formatted_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        msgs = build_extraction_messages(
            row["patient_note"],
            row["calculator_id"],
            question=row.get("question"),
        )
        rendered = _render_gemma4_chat(
            processor,
            msgs,
            add_generation_prompt=True,
            enable_thinking=bool(args.enable_thinking),
        )
        if adds_bos and rendered.startswith(bos_tok):
            rendered = rendered[len(bos_tok) :]
        formatted_rows.append(
            {
                "prompt": rendered,
                "case_id": row["case_id"],
                "patient_note": row["patient_note"],
                "calculator_id": row["calculator_id"],
                "is_unanswerable": bool(row.get("is_unanswerable", False)),
                "dropped_field": row.get("dropped_field"),
                "dropped_fields": json.dumps(row.get("dropped_fields", [])),
                "relevant_entities": json.dumps(row.get("relevant_entities", {})),
                "ground_truth_answer": row.get("ground_truth_answer"),
                "lower_limit": row.get("lower_limit"),
                "upper_limit": row.get("upper_limit"),
            }
        )

    filtered_rows, prompt_filter_stats = _filter_grpo_rows_by_prompt_tokens(
        formatted_rows,
        processor.tokenizer,
        args.grpo_max_prompt_tokens,
    )
    print(f"[INFO] [grpo] Prompt filter stats: {json.dumps(prompt_filter_stats)}", file=sys.stderr)
    if not filtered_rows:
        raise RuntimeError(
            f"All {len(formatted_rows)} GRPO prompts exceeded "
            f"--grpo-max-prompt-tokens={args.grpo_max_prompt_tokens}."
        )

    train_ds = datasets.Dataset.from_list(filtered_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.output_dir / "reward_trace.jsonl"
    reward_fn = make_trl_grpo_reward_func(
        tokenizer=processor.tokenizer,
        trace_jsonl_path=trace_path,
    )

    grpo_kwargs = _build_grpo_config_kwargs(
        output_dir=args.output_dir,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        kl_beta=args.kl_beta,
        max_steps=args.max_steps,
        use_vllm=bool(args.use_vllm),
        eos_ids=eos_ids,
        report_to=args.report_to,
        init_adapter=args.init_adapter,
        merge_sft_before_rl=merge_sft,
        save_steps=args.save_steps,
        temperature=args.temperature,
        generation_batch_size=args.generation_batch_size,
        grpo_config_cls=GRPOConfig,
    )

    trainer = GRPOTrainer(
        model=base_model,
        reward_funcs=[reward_fn],
        args=GRPOConfig(**grpo_kwargs),
        train_dataset=train_ds,
        peft_config=peft_config,
        processing_class=processor.tokenizer,
        callbacks=[_CudaEmptyCacheCallback()],
    )
    _configure_grpo_trainer_generation(trainer, eos_ids, use_vllm=bool(args.use_vllm))
    trainer.train()
    trainer.save_model(output_dir=str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))
    summary = {
        "mode": "grpo",
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "kl_beta": grpo_kwargs["beta"],
        "temperature": grpo_kwargs.get("temperature", args.temperature),
        "grpo_merge_sft_before_rl": merge_sft,
        "save_steps": grpo_kwargs["save_steps"],
        "generation_batch_size": grpo_kwargs.get("generation_batch_size"),
        **prompt_filter_stats,
        "use_vllm": bool(args.use_vllm),
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "output_dir": str(args.output_dir),
        "reward_trace": str(trace_path),
        "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available()
        else 0.0,
    }
    print(json.dumps(summary, indent=2))
    return summary


def _patch_xdsl_for_converter_v2() -> None:
    """Apply exact xdsl IRDLOperation patch from HAI-DEF ft_text_litert.ipynb cell 18."""
    for mod_name in [k for k in list(sys.modules) if k == "xdsl" or k.startswith("xdsl.")]:
        sys.modules.pop(mod_name, None)
    try:
        import xdsl.irdl.operations as _xdsl_ops

        if not hasattr(_xdsl_ops.IRDLOperation, "assembly_format"):
            _xdsl_ops.IRDLOperation.assembly_format = None
        if hasattr(_xdsl_ops, "_OPERATION_DICT_KEYS"):
            _xdsl_ops._OPERATION_DICT_KEYS.update(("name", "assembly_format"))
        if hasattr(_xdsl_ops, "_is_const_classvar"):
            orig_is_const = _xdsl_ops._is_const_classvar
            _xdsl_ops._is_const_classvar = (
                lambda field_name, annotation: field_name in ("name", "assembly_format")
                or orig_is_const(field_name, annotation)
            )
        orig_init_sub = _xdsl_ops.IRDLOperation.__init_subclass__

        def _safe_init_subclass(cls: Any, **kwargs: Any) -> Any:
            for mro_cls in cls.__mro__:
                if mro_cls is _xdsl_ops.IRDLOperation or mro_cls is object:
                    break
                if "assembly_format" in mro_cls.__dict__ and not hasattr(
                    _xdsl_ops.IRDLOperation, "assembly_format"
                ):
                    _xdsl_ops.IRDLOperation.assembly_format = None
            return orig_init_sub(**kwargs)

        if not getattr(_xdsl_ops.IRDLOperation.__init_subclass__, "_irdl_patched", False):
            _safe_init_subclass._irdl_patched = True  # type: ignore[attr-defined]
            _xdsl_ops.IRDLOperation.__init_subclass__ = classmethod(_safe_init_subclass)  # type: ignore[assignment]
    except Exception:
        pass


def run_export_litertlm(args: argparse.Namespace) -> dict[str, Any]:
    """Merge LoRA into bf16 base (with CPU QLoRA dequant if needed) & export .litertlm V2."""
    _apply_colab_runtime_guards()
    import gc
    import inspect

    import torch
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    adapter_dir = args.adapter_dir
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing LoRA adapter_config.json in {adapter_dir}")

    use_4bit = _resolve_use_4bit(args.use_4bit)
    processor = AutoProcessor.from_pretrained(
        args.model_id, local_files_only=args.local_files_only
    )
    if use_4bit:
        q_model = AutoModelForMultimodalLM.from_pretrained(
            args.model_id,
            config=_load_gemma4_eager_config(
                args.model_id, local_files_only=args.local_files_only
            ),
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="eager",
            quantization_config=_get_quantization_config(True),
            local_files_only=args.local_files_only,
        )
        base_model = _dequantize_qlora_model_to_bf16_cpu(q_model)
        del q_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        base_model = AutoModelForMultimodalLM.from_pretrained(
            args.model_id,
            config=_load_gemma4_eager_config(
                args.model_id, local_files_only=args.local_files_only
            ),
            dtype=torch.bfloat16,
            device_map="cpu",
            attn_implementation="eager",
            local_files_only=args.local_files_only,
        )

    merged_model = _apply_adapters_two_stage(
        base_model,
        merge_adapter=args.merge_adapter,
        active_adapter=None,
        is_trainable=False,
        peft_model_cls=PeftModel,
    )
    merged_model = PeftModel.from_pretrained(merged_model, str(adapter_dir)).merge_and_unload()
    args.merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(args.merged_dir))
    processor.save_pretrained(str(args.merged_dir))
    del merged_model, base_model
    gc.collect()

    _patch_xdsl_for_converter_v2()
    from litert_torch.generative.export_hf import export_hf

    prefill_lengths = _parse_prefill_lengths(args.export_prefill_lengths)
    args.litertlm_dir.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "model": str(args.merged_dir),
        "output_dir": str(args.litertlm_dir),
        "quantization_recipe": "dynamic_wi4b32_afp32",
        "vision_encoder_quantization_recipe": "dynamic_wi8c_afp32",
        "audio_encoder_quantization_recipe": "dynamic_wi8c_afp32",
        "task": "multimodal_lm",
        "export_vision_encoder": True,
        "export_audio_encoder": False,
        "use_bool_mask": True,
        "sliding_window_ring_buffer_size": 512,
        "apply_gpu_composites": True,
        "use_sdpa_composite": True,
        "use_rope_composite": True,
        "llm_metadata_max_num_tokens_override": args.export_cache_length,
        "cache_length": args.export_cache_length,
        "prefill_lengths": prefill_lengths,
        "keep_temporary_files": False,
        "gemma4_vision_max_soft_tokens": 280,
        "use_v2": True,
    }
    if "delete_in_memory_params" in inspect.signature(export_hf.export).parameters:
        export_kwargs["delete_in_memory_params"] = True

    export_hf.export(**export_kwargs)
    litertlm_path = args.litertlm_dir / "model.litertlm"
    if not litertlm_path.is_file():
        raise FileNotFoundError(f"Expected exported file missing: {litertlm_path}")

    summary = {
        "mode": "export_litertlm",
        "merge_adapter": str(args.merge_adapter) if args.merge_adapter else None,
        "adapter_dir": str(adapter_dir),
        "merged_hf_dir": str(args.merged_dir),
        "litertlm_path": str(litertlm_path),
        "litertlm_size_mb": round(litertlm_path.stat().st_size / 1e6, 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_eval_dev(args: argparse.Namespace) -> dict[str, Any]:
    """Run deterministic Turn-0 evaluation on dev_eval_prompts.jsonl (Base E4B or +Adapter)."""
    if args.merge_adapter is not None and args.use_4bit is True:
        raise ValueError(
            "--merge-adapter cannot be combined with 4-bit quantization (NF4). "
            "Pass --no-use-4bit when merging a stage-1 LoRA adapter."
        )
    _apply_colab_runtime_guards()
    import torch
    from peft import PeftModel

    _warn_if_thinking_drift(bool(args.enable_thinking))
    use_4bit = _resolve_use_4bit(args.use_4bit)
    if args.merge_adapter is not None and use_4bit:
        raise ValueError(
            "--merge-adapter cannot be combined with 4-bit quantization (NF4). "
            "Pass --no-use-4bit when merging a stage-1 LoRA adapter."
        )
    model, processor = _load_base_model_and_processor(
        args.model_id, use_4bit=use_4bit, local_files_only=args.local_files_only
    )
    model = _apply_adapters_two_stage(
        model,
        merge_adapter=args.merge_adapter,
        active_adapter=args.init_adapter,
        is_trainable=False,
        peft_model_cls=PeftModel,
    )

    model.eval()
    model.config.use_cache = True
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    pad_tok = processor.tokenizer.pad_token or "<pad>"

    eos_ids = _resolve_gemma4_eos_ids(processor.tokenizer)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.eos_token_id = eos_ids
        model.generation_config.use_cache = True

    rows = _load_jsonl(args.dev_eval_dataset)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    rewards: list[float] = []
    tokens_list: list[int] = []
    outcomes: Counter[str] = Counter()
    per_calc_rewards: dict[str, list[float]] = {}
    per_calc_outcomes: dict[str, Counter[str]] = {}
    valid_json_count = 0
    clipped_count = 0
    saw_thought_open_count = 0
    truncated_in_thought_count = 0
    answered_exact_count = 0
    partial_clean_count = 0
    unans_total = 0
    unans_abstain_count = 0
    bool_anchor_warning_cases = 0
    false_abstain_on_answerable_count = 0
    prompt_truncated_count = 0
    sample_records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            rendered = [
                _render_gemma4_chat(
                    processor,
                    build_extraction_messages(
                        row["patient_note"],
                        row["calculator_id"],
                        question=row.get("question"),
                    ),
                    add_generation_prompt=True,
                    enable_thinking=bool(args.enable_thinking),
                )
                for row in batch_rows
            ]
            untruncated = processor.tokenizer(
                rendered,
                truncation=False,
                add_special_tokens=False,
            )
            for ids in untruncated["input_ids"]:
                if len(ids) > 4096:
                    prompt_truncated_count += 1
            inputs = processor.tokenizer(
                rendered,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
                add_special_tokens=False,
            ).to(model.device)
            input_len = inputs["input_ids"].shape[1]

            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_completion_length,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=processor.tokenizer.pad_token_id,
                use_cache=True,
            )
            gen_ids = outputs[:, input_len:]
            decoded = [
                s.replace(pad_tok, "").strip()
                for s in processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=False)
            ]

            for row_idx, row in enumerate(batch_rows):
                raw_out = decoded[row_idx]
                _, content = split_gemma4_thought_and_content(raw_out)
                n_tok = int((gen_ids[row_idx] != processor.tokenizer.pad_token_id).sum().item())
                is_unans = bool(row.get("is_unanswerable", False))
                res = score_grpo_completion(
                    content,
                    row["patient_note"],
                    row["calculator_id"],
                    row,
                    completion_tokens=n_tok,
                )
                rewards.append(float(res.reward))
                tokens_list.append(n_tok)
                outcomes[res.outcome] += 1
                sample_records.append(
                    {
                        "case_id": row.get("case_id"),
                        "calculator_id": row["calculator_id"],
                        "is_unanswerable": is_unans,
                        "dropped_fields": row.get("dropped_fields", []),
                        "outcome": res.outcome,
                        "reward": float(res.reward),
                        "violations": list(res.violations),
                        "warnings": list(res.warnings),
                        "components": dict(res.components),
                        "completion_tokens": n_tok,
                        "completion": content,
                    }
                )
                calc = str(row["calculator_id"])
                per_calc_rewards.setdefault(calc, []).append(float(res.reward))
                per_calc_outcomes.setdefault(calc, Counter())[res.outcome] += 1

                if res.outcome != "INVALID_JSON":
                    valid_json_count += 1
                if n_tok >= args.max_completion_length and "<turn|>" not in raw_out:
                    clipped_count += 1
                if "<|channel>thought" in raw_out:
                    saw_thought_open_count += 1
                    if "<channel|>" not in raw_out:
                        truncated_in_thought_count += 1
                if "boolean_anchor_unverified" in res.warnings:
                    bool_anchor_warning_cases += 1
                if is_unans:
                    unans_total += 1
                    if _is_clean_rft_candidate(
                        res, is_unanswerable=True, min_reward=args.min_reward
                    ):
                        unans_abstain_count += 1
                elif res.outcome == "ABSTAIN":
                    false_abstain_on_answerable_count += 1
                elif res.outcome == "ANSWERED" and res.reward >= args.min_reward:
                    answered_exact_count += 1
                elif res.outcome == "PARTIAL" and _is_clean_rft_candidate(
                    res, is_unanswerable=False, min_reward=args.min_reward
                ):
                    partial_clean_count += 1

    n = len(rows)
    ans_total = n - unans_total
    per_calc_summary = {
        calc: {
            "count": len(vals),
            "mean_reward": round(sum(vals) / len(vals), 4),
            "outcomes": dict(sorted(per_calc_outcomes[calc].items())),
        }
        for calc, vals in sorted(per_calc_rewards.items())
    }
    outcomes_sorted = dict(sorted(outcomes.items()))

    objective_core_slugs = frozenset(
        {
            "anion_gap",
            "bmi",
            "bsa_mosteller",
            "ckd_epi_2021_cr",
            "cockcroft_gault_crcl",
            "corrected_calcium",
            "curb_65",
            "meld_na_2016",
            "cha2ds2_vasc",
        }
    )
    judgment_assisted_slugs = frozenset({"heart_score", "wells_dvt", "wells_pe"})

    def _summarize_block(slugs: frozenset[str]) -> dict[str, Any]:
        sub = [r for r in sample_records if str(r["calculator_id"]) in slugs]
        b_n = len(sub)
        b_unans = [r for r in sub if r["is_unanswerable"]]
        b_ans = [r for r in sub if not r["is_unanswerable"]]
        b_valid = sum(1 for r in sub if r["outcome"] != "INVALID_JSON")
        b_exact = sum(
            1 for r in b_ans if r["outcome"] == "ANSWERED" and float(r["reward"]) >= args.min_reward
        )
        b_partial = sum(
            1
            for r in b_ans
            if r["outcome"] == "PARTIAL"
            and not r["violations"]
            and float(r["components"].get("base", 0.0)) >= 0.50
            and float(r["components"].get("lazy_abstain_penalty", 0.0)) == 0.0
        )
        b_unans_abstain = sum(
            1
            for r in b_unans
            if r["outcome"] == "ABSTAIN"
            and not r["violations"]
            and float(r["reward"]) >= args.min_reward
        )
        b_outcomes = Counter(str(r["outcome"]) for r in sub)
        return {
            "count": b_n,
            "valid_json_rate": round(b_valid / b_n, 4) if b_n else 0.0,
            "answered_exact_rate": round(b_exact / len(b_ans), 4) if b_ans else 0.0,
            "partial_clean_rate": round(b_partial / len(b_ans), 4) if b_ans else 0.0,
            "unanswerable_abstain_rate": (
                round(b_unans_abstain / len(b_unans), 4) if b_unans else None
            ),
            "mean_reward": (
                round(sum(float(r["reward"]) for r in sub) / b_n, 4) if b_n else 0.0
            ),
            "outcomes": dict(sorted(b_outcomes.items())),
        }

    summary: dict[str, Any] = {
        "mode": "eval_dev",
        "model_id": args.model_id,
        "merge_adapter": str(args.merge_adapter) if args.merge_adapter else None,
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "samples_total": n,
        "valid_json_rate": round(valid_json_count / n, 4) if n else 0.0,
        "valid_json_with_parameters_pct": round(100.0 * valid_json_count / n, 2) if n else 0.0,
        "clipped_ratio": round(clipped_count / n, 4) if n else 0.0,
        "saw_thought_open_pct": round(100.0 * saw_thought_open_count / n, 2) if n else 0.0,
        "truncated_in_thought_count": truncated_in_thought_count,
        "answered_exact_rate": round(answered_exact_count / ans_total, 4) if ans_total else 0.0,
        "partial_clean_rate": round(partial_clean_count / ans_total, 4) if ans_total else 0.0,
        "unanswerable_abstain_rate": (
            round(unans_abstain_count / unans_total, 4) if unans_total else None
        ),
        "bool_anchor_warning_cases": bool_anchor_warning_cases,
        "false_abstain_on_answerable_count": false_abstain_on_answerable_count,
        "prompt_truncated_count": prompt_truncated_count,
        "mean_reward": round(sum(rewards) / n, 4) if n else 0.0,
        "mean_completion_tokens": round(sum(tokens_list) / n, 1) if n else 0.0,
        "outcomes": outcomes_sorted,
        "outcomes_distribution": outcomes_sorted,
        "blocks": {
            "objective_core": _summarize_block(objective_core_slugs),
            "judgment_assisted": _summarize_block(judgment_assisted_slugs),
        },
        "per_calculator": per_calc_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "dev_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    samples_path = args.output_dir / "dev_eval_samples.jsonl"
    samples_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample_records),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return summary


def _inspect_trl_dpo_capabilities(
    dpo_config_cls: Any, dpo_trainer_cls: Any
) -> dict[str, bool]:
    """Check whether installed TRL supports dual named LoRA ref adapters and rpo_alpha."""
    cfg_params = set(inspect.signature(dpo_config_cls.__init__).parameters.keys())
    trn_params = set(inspect.signature(dpo_trainer_cls.__init__).parameters.keys())
    all_params = cfg_params | trn_params
    return {
        "supports_ref_adapter_name": (
            "model_adapter_name" in all_params and "ref_adapter_name" in all_params
        ),
        "ref_adapter_in_config": (
            "model_adapter_name" in cfg_params and "ref_adapter_name" in cfg_params
        ),
        "supports_rpo_alpha": "rpo_alpha" in cfg_params,
        "supports_max_prompt_length": "max_prompt_length" in cfg_params,
    }


def _load_forbidden_fingerprints(
    *,
    sft_ref_dataset: Path | None,
    dev_eval_dataset: Path | None,
    holdout_csv: Path | None,
) -> tuple[set[str], set[str], set[str]]:
    import csv
    import hashlib

    cids: set[str] = set()
    nids: set[str] = set()
    hashes: set[str] = set()

    def _sha(text: str) -> str:
        return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()

    for p in (sft_ref_dataset, dev_eval_dataset):
        if p is not None and p.is_file():
            for row in _load_jsonl(p):
                if row.get("case_id"):
                    cids.add(str(row["case_id"]).strip())
                if row.get("note_id"):
                    nids.add(str(row["note_id"]).strip())
                if row.get("note_sha256"):
                    hashes.add(str(row["note_sha256"]).strip())
                elif row.get("patient_note"):
                    hashes.add(_sha(str(row["patient_note"])))

    if holdout_csv is not None and holdout_csv.is_file():
        with holdout_csv.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                nid = str(row.get("Note ID", "")).strip()
                if nid:
                    nids.add(nid)
                note = str(row.get("Patient Note", ""))
                if note:
                    hashes.add(_sha(note))
    return cids, nids, hashes


def run_rollout_audit(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 2B on-policy rollout audit (K samples/prompt) + DPO pair build + Decision Gate."""
    if args.init_adapter is None:
        raise ValueError("--mode rollout_audit requires --init-adapter (e.g. sft_adapter_v3).")
    _apply_colab_runtime_guards()
    import torch
    from peft import PeftModel

    from paracelsus_harness.training.dpo_pairs import (
        build_dpo_pairs,
        evaluate_decision_gate,
        summarize_rollout_audit,
    )

    _warn_if_thinking_drift(bool(args.enable_thinking))
    use_4bit = _resolve_use_4bit(args.use_4bit)
    if use_4bit:
        raise ValueError("--mode rollout_audit requires bf16 (--no-use-4bit).")

    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    model, processor = _load_base_model_and_processor(
        args.model_id, use_4bit=False, local_files_only=args.local_files_only
    )
    model = _apply_adapters_two_stage(
        model,
        merge_adapter=args.merge_adapter,
        active_adapter=args.init_adapter,
        is_trainable=False,
        peft_model_cls=PeftModel,
    )
    model.eval()
    model.config.use_cache = True
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    pad_tok = processor.tokenizer.pad_token or "<pad>"
    eos_ids = _resolve_gemma4_eos_ids(processor.tokenizer)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.eos_token_id = eos_ids
        model.generation_config.use_cache = True

    rows = _load_jsonl(args.grpo_dataset)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    k = max(1, int(args.num_samples))
    temp = float(args.temperature)
    top_p = float(args.top_p)
    batch_size = max(1, int(args.batch_size))
    rollouts: list[dict[str, Any]] = []
    temp_bumped = False
    identical_first_30 = 0
    checked_first_30 = 0

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            prompt_msgs_batch = [
                build_extraction_messages(
                    row["patient_note"],
                    row["calculator_id"],
                    question=row.get("question"),
                )
                for row in batch_rows
            ]
            rendered = [
                _render_gemma4_chat(
                    processor,
                    msgs,
                    add_generation_prompt=True,
                    enable_thinking=bool(args.enable_thinking),
                )
                for msgs in prompt_msgs_batch
            ]
            inputs = processor.tokenizer(
                rendered,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
                add_special_tokens=False,
            ).to(model.device)
            input_len = inputs["input_ids"].shape[1]

            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_completion_length,
                do_sample=True,
                temperature=temp,
                top_p=top_p,
                num_return_sequences=k,
                eos_token_id=eos_ids,
                pad_token_id=processor.tokenizer.pad_token_id,
                use_cache=True,
            )
            gen_ids = outputs[:, input_len:]
            decoded = [
                s.replace(pad_tok, "").strip()
                for s in processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=False)
            ]

            for b_idx, row in enumerate(batch_rows):
                per_prompt_comps: list[str] = []
                for s_idx in range(k):
                    flat_idx = b_idx * k + s_idx
                    raw_out = decoded[flat_idx]
                    _, content = split_gemma4_thought_and_content(raw_out)
                    n_tok = int(
                        (gen_ids[flat_idx] != processor.tokenizer.pad_token_id).sum().item()
                    )
                    res = score_grpo_completion(
                        content,
                        row["patient_note"],
                        row["calculator_id"],
                        row,
                        completion_tokens=n_tok,
                    )
                    per_prompt_comps.append(content.strip())
                    rollouts.append(
                        {
                            "case_id": row["case_id"],
                            "note_id": row.get("note_id", ""),
                            "note_sha256": row.get("note_sha256", ""),
                            "calculator_id": row["calculator_id"],
                            "is_unanswerable": bool(row.get("is_unanswerable", False)),
                            "dropped_fields": list(row.get("dropped_fields", [])),
                            "sample_idx": s_idx,
                            "temperature": temp,
                            "outcome": res.outcome,
                            "reward": float(res.reward),
                            "violations": list(res.violations),
                            "warnings": list(res.warnings),
                            "components": dict(res.components),
                            "completion_tokens": n_tok,
                            "prompt_messages": prompt_msgs_batch[b_idx],
                            "completion": content,
                        }
                    )
                if checked_first_30 < 30:
                    checked_first_30 += 1
                    if len(set(per_prompt_comps)) == 1:
                        identical_first_30 += 1
            if not temp_bumped and checked_first_30 >= 30 and k > 1:
                if (identical_first_30 / checked_first_30) > 0.95 and temp < 0.7:
                    temp = 0.7
                    temp_bumped = True
                    print(
                        "[INFO] [rollout_audit] >95% identical samples in first 30 prompts; "
                        "bumping temperature to 0.7.",
                        file=sys.stderr,
                    )
            del inputs, outputs, gen_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    f_cids, f_nids, f_hashes = _load_forbidden_fingerprints(
        sft_ref_dataset=args.sft_ref_dataset,
        dev_eval_dataset=args.dev_eval_dataset,
        holdout_csv=args.holdout_csv,
    )
    audit_summary = summarize_rollout_audit(rollouts)
    audit_summary["temperature_initial"] = float(args.temperature)
    audit_summary["temperature_final"] = temp
    audit_summary["temperature_bumped"] = temp_bumped
    audit_summary["k_samples"] = k

    pairs, pair_stats = build_dpo_pairs(
        rollouts,
        forbidden_case_ids=f_cids,
        forbidden_note_ids=f_nids,
        forbidden_note_hashes=f_hashes,
        max_pairs_per_case=2,
        max_bucket1_ratio=0.60,
        max_bucket2_ratio=0.75,
        seed=int(args.seed),
    )
    decision = evaluate_decision_gate(audit_summary, pair_stats)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "rollouts_sft_v3.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rollouts),
        encoding="utf-8",
    )
    (args.output_dir / "audit_summary.json").write_text(
        json.dumps(audit_summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "dpo_pairs_v3.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs),
        encoding="utf-8",
    )
    (args.output_dir / "dpo_pairs_stats.json").write_text(
        json.dumps(pair_stats, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "decision_gate.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    combined_out = {
        "mode": "rollout_audit",
        "audit_summary": audit_summary,
        "pair_stats": pair_stats,
        "decision_gate": decision,
    }
    print(json.dumps(combined_out, indent=2))
    return combined_out


def run_dpo(args: argparse.Namespace) -> dict[str, Any]:
    """Run 1-epoch on-policy offline DPO anchored strictly to sft_v3 reference logprobs."""
    if args.init_adapter is None:
        raise ValueError("--mode dpo requires --init-adapter (e.g. sft_adapter_v3).")
    if args.use_4bit is True:
        raise ValueError("--mode dpo requires bf16 (--no-use-4bit); 4-bit NF4 is disallowed.")
    _apply_colab_runtime_guards()
    import datasets
    import torch
    from peft import LoraConfig, PeftModel
    from trl import DPOConfig, DPOTrainer

    _warn_if_thinking_drift(bool(args.enable_thinking))
    use_4bit = _resolve_use_4bit(args.use_4bit)
    if use_4bit:
        raise ValueError("--mode dpo requires bf16 (--no-use-4bit).")

    caps = _inspect_trl_dpo_capabilities(DPOConfig, DPOTrainer)
    base_model, processor = _load_base_model_and_processor(
        args.model_id, use_4bit=False, local_files_only=args.local_files_only
    )
    base_model.enable_input_require_grads()

    raw_pairs = _load_jsonl(args.dpo_dataset)
    if not raw_pairs:
        raise RuntimeError(f"Empty DPO dataset: {args.dpo_dataset}")

    formatted_rows: list[dict[str, str]] = []
    for p in raw_pairs:
        prompt_str = _render_gemma4_chat(
            processor,
            p["prompt_messages"],
            add_generation_prompt=True,
            enable_thinking=bool(args.enable_thinking),
        )
        chosen_str = f"{str(p['chosen_text']).strip()}<turn|>"
        rejected_str = f"{str(p['rejected_text']).strip()}<turn|>"
        formatted_rows.append(
            {"prompt": prompt_str, "chosen": chosen_str, "rejected": rejected_str}
        )
    train_ds = datasets.Dataset.from_list(formatted_rows)

    lr = float(args.lr)
    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": float(args.epochs),
        "per_device_train_batch_size": int(args.batch_size),
        "gradient_accumulation_steps": int(args.grad_accum),
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "beta": float(args.dpo_beta),
        "bf16": True,
        "max_grad_norm": 0.3,
        "logging_steps": 5,
        "save_strategy": "no",
        "max_length": 4096,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "remove_unused_columns": False,
        "report_to": args.report_to,
        "push_to_hub": False,
    }
    if caps["supports_max_prompt_length"]:
        cfg_kwargs["max_prompt_length"] = 3072
    if caps["supports_rpo_alpha"]:
        cfg_kwargs["rpo_alpha"] = float(args.dpo_rpo_alpha)
    else:
        cfg_kwargs["loss_type"] = "sigmoid"
        if lr > 5e-6:
            cfg_kwargs["learning_rate"] = 5e-6
            lr = 5e-6

    trainer_extra: dict[str, Any] = {}
    if caps["supports_ref_adapter_name"]:
        strategy = "dual_named_adapter"
        requires_merge_sft = False
        model = PeftModel.from_pretrained(
            base_model, str(args.init_adapter), is_trainable=True, adapter_name="dpo"
        )
        model.load_adapter(str(args.init_adapter), adapter_name="sft_ref", is_trainable=False)
        model.set_adapter("dpo")
        if caps["ref_adapter_in_config"]:
            cfg_kwargs["model_adapter_name"] = "dpo"
            cfg_kwargs["ref_adapter_name"] = "sft_ref"
        else:
            trainer_extra["model_adapter_name"] = "dpo"
            trainer_extra["ref_adapter_name"] = "sft_ref"
        peft_cfg = None
    else:
        strategy = "merged_sft_plus_dpo_lora"
        requires_merge_sft = True
        model = PeftModel.from_pretrained(base_model, str(args.init_adapter)).merge_and_unload()
        target_modules = _discover_lm_target_modules(model)
        peft_cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_modules or None,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dpo_args = DPOConfig(**cfg_kwargs)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "ref_model": None,
        "args": dpo_args,
        "train_dataset": train_ds,
        "processing_class": processor.tokenizer,
        **trainer_extra,
    }
    if peft_cfg is not None:
        trainer_kwargs["peft_config"] = peft_cfg

    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()

    if strategy == "dual_named_adapter":
        model.save_pretrained(str(args.output_dir), selected_adapters=["dpo"])
        nested_dpo = args.output_dir / "dpo"
        if nested_dpo.is_dir():
            for child in nested_dpo.iterdir():
                child.replace(args.output_dir / child.name)
            nested_dpo.rmdir()
    else:
        trainer.save_model(output_dir=str(args.output_dir))

    runtime_versions = _collect_runtime_versions()
    if runtime_versions["torch_version"] is None:
        runtime_versions["torch_version"] = torch.__version__

    origin = {
        "strategy": strategy,
        "requires_merge_sft": requires_merge_sft,
        "base_model_id": args.model_id,
        "init_sft_adapter": str(args.init_adapter),
        "trl_capabilities": caps,
        **runtime_versions,
        "dpo_pairs_count": len(formatted_rows),
        "beta": float(args.dpo_beta),
        "rpo_alpha": float(args.dpo_rpo_alpha) if caps["supports_rpo_alpha"] else None,
        "learning_rate": lr,
        "epochs": float(args.epochs),
    }
    (args.output_dir / "adapter_origin.json").write_text(
        json.dumps(origin, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "mode": "dpo",
        **origin,
        "log_history": trainer.state.log_history,
        "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available()
        else 0.0,
    }
    (args.output_dir / "dpo_train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Offline 0-GPU end-to-end smoke check over 8 samples from grpo_train.jsonl."""
    rows = _load_jsonl(args.grpo_dataset)
    ans = [r for r in rows if not r.get("is_unanswerable", False)][:6]
    unans = [r for r in rows if r.get("is_unanswerable", False)][:2]
    sample = (ans + unans)[:8]
    if not sample:
        raise RuntimeError(f"No rows found in {args.grpo_dataset}")

    # Verify production prompt construction + thought parser + TRL reward wrapper.
    mock_completions: list[Any] = []
    for idx, row in enumerate(sample):
        msgs = build_extraction_messages(
            row["patient_note"],
            row["calculator_id"],
            question=row.get("question"),
        )
        assert len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        assert msgs[0]["content"] == row["system_prompt"]

        if row.get("is_unanswerable", False):
            dropped = row.get("dropped_fields") or [row.get("dropped_field")]
            params = {
                f: {"status": "not_mentioned", "raw_quote": None, "value": None, "unit": None}
                for f in dropped
                if f
            }
            raw_reply = (
                "<|channel>thought\nRequired lab value is absent from note.<channel|>"
                f"```json\n{json.dumps({'extraction_notes': 'dry_run', 'parameters': params})}\n```"
                "<turn|>"
            )
        else:
            raw_reply = (
                "<|channel>thought\nExtracting baseline values.<channel|>"
                f"{json.dumps({'extraction_notes': 'dry_run', 'parameters': {}})}<turn|>"
            )
        # Exercise both chat-list and plain-string TRL completion formats.
        if idx % 2 == 0:
            mock_completions.append([{"role": "assistant", "content": raw_reply}])
        else:
            mock_completions.append(raw_reply)

    with tempfile.TemporaryDirectory() as tmp_dir:
        trace_path = Path(tmp_dir) / "dry_run_trace.jsonl"
        reward_fn = make_trl_grpo_reward_func(tokenizer=None, trace_jsonl_path=trace_path)
        kwargs: dict[str, Any] = {
            "case_id": [r["case_id"] for r in sample],
            "patient_note": [r["patient_note"] for r in sample],
            "calculator_id": [r["calculator_id"] for r in sample],
            "is_unanswerable": [bool(r.get("is_unanswerable", False)) for r in sample],
            "dropped_field": [r.get("dropped_field") for r in sample],
            "dropped_fields": [r.get("dropped_fields", []) for r in sample],
            "relevant_entities": [r.get("relevant_entities", {}) for r in sample],
            "ground_truth_answer": [r.get("ground_truth_answer") for r in sample],
            "lower_limit": [r.get("lower_limit") for r in sample],
            "upper_limit": [r.get("upper_limit") for r in sample],
        }
        rewards = reward_fn(mock_completions, **kwargs)
        trace_rows = _load_jsonl(trace_path)

    assert len(rewards) == len(sample) == len(trace_rows)
    summary = {
        "mode": "dry_run",
        "samples_checked": len(sample),
        "answerable_samples": len(ans),
        "unanswerable_samples": len(unans),
        "prompt_zero_drift_verified": True,
        "rewards": [round(r, 4) for r in rewards],
        "outcomes": [t["outcome"] for t in trace_rows],
    }
    print(json.dumps(summary, indent=2))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paracelsus v0.4.0 Abstain-LoRA Colab L4 training & LiteRT-LM export pipeline."
    )
    parser.add_argument(
        "--print-install-cmd",
        action="store_true",
        help="Print exact pinned Colab L4 pip install commands from HAI-DEF ft_text_litert.ipynb.",
    )
    parser.add_argument(
        "--mode",
        choices=(
            "dry_run",
            "rft_collect",
            "sft",
            "eval_dev",
            "grpo",
            "rollout_audit",
            "dpo",
            "export_litertlm",
        ),
        default="dry_run",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--use-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override 4-bit QLoRA auto-config (default: auto-enable when GPU VRAM < 22 GB).",
    )
    parser.add_argument(
        "--sft-prompts",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora/sft_warmup_prompts.jsonl",
    )
    parser.add_argument(
        "--sft-clean-out",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora/sft_rft_clean.jsonl",
    )
    parser.add_argument(
        "--grpo-dataset",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora/grpo_train.jsonl",
    )
    parser.add_argument(
        "--dev-eval-dataset",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora/dev_eval_prompts.jsonl",
    )
    parser.add_argument(
        "--dpo-dataset",
        type=Path,
        default=REPO_ROOT / "runs/abstain_lora_distill_v3/stage2b_rollout_audit/dpo_pairs_v3.jsonl",
    )
    parser.add_argument(
        "--sft-ref-dataset",
        type=Path,
        default=REPO_ROOT / "runs/abstain_lora_distill_v3/sft_distill_v3.jsonl",
    )
    parser.add_argument(
        "--holdout-csv",
        type=Path,
        default=REPO_ROOT / "data/medcalc_bench_verified/test_data.csv",
    )
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--dpo-rpo-alpha", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--merge-adapter",
        type=Path,
        default=None,
        help=(
            "Optional stage-1 SFT LoRA merged via merge_and_unload() "
            "before --init-adapter/--adapter-dir."
        ),
    )
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument(
        "--grpo-merge-sft-before-rl",
        action="store_true",
        help=(
            "In GRPO mode, merge --init-adapter (SFT) into bf16 base via merge_and_unload() "
            "and attach a fresh GRPO LoRA so --kl-beta > 0 anchors KL to SFT rather than base."
        ),
    )
    parser.add_argument("--adapter-dir", type=Path, default=Path("./abstain_lora_grpo_adapter"))
    parser.add_argument("--output-dir", type=Path, default=Path("./abstain_lora_output"))
    parser.add_argument("--merged-dir", type=Path, default=Path("./abstain_lora_merged_hf"))
    parser.add_argument("--litertlm-dir", type=Path, default=Path("./abstain_lora_litertlm"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--min-reward", type=float, default=0.99)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument(
        "--sft-max-length",
        type=int,
        default=4096,
        help="Max sequence length for SFT examples; longer examples are filtered out.",
    )
    parser.add_argument(
        "--export-cache-length",
        type=int,
        default=4096,
        help="KV-cache / max_num_tokens context length for LiteRT-LM export (default: 4096).",
    )
    parser.add_argument(
        "--export-prefill-lengths",
        type=str,
        default="128,1024,2048",
        help="Comma-separated prefill lengths for LiteRT-LM export (default: 128,1024,2048).",
    )
    parser.add_argument(
        "--kl-beta",
        type=float,
        default=None,
        help="GRPO KL penalty beta (default: 0.0 when --init-adapter is set, else 0.02).",
    )
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=50,
        help="Save GRPO checkpoints every N steps (default: 50).",
    )
    parser.add_argument(
        "--grpo-max-prompt-tokens",
        type=int,
        default=1792,
        help="Drop GRPO prompts exceeding N tokens before training (0 disables filter).",
    )
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=None,
        help="Explicit GRPO generation_batch_size (default: num_generations when supported).",
    )
    parser.add_argument("--use-vllm", action="store_true")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable Gemma 4 thinking channel (default: False, matching production "
            "LiteRTAdapter.enable_thinking=False and OpenAICompatibleAdapter)."
        ),
    )
    parser.add_argument(
        "--report-to",
        choices=("none", "tensorboard"),
        default="none",
        help="Trainer telemetry backend (default: none to avoid TensorFlow CPU noise).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.print_install_cmd:
        print(COLAB_INSTALL_CMD)
        return 0
    if args.mode == "dry_run":
        run_dry_run(args)
    elif args.mode == "rft_collect":
        run_rft_collect(args)
    elif args.mode == "sft":
        run_sft(args)
    elif args.mode == "eval_dev":
        run_eval_dev(args)
    elif args.mode == "grpo":
        run_grpo(args)
    elif args.mode == "rollout_audit":
        run_rollout_audit(args)
    elif args.mode == "dpo":
        run_dpo(args)
    elif args.mode == "export_litertlm":
        run_export_litertlm(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
