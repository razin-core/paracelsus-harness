"""Pure-Python Gemma 4 thought-channel parser and TRL GRPO reward adapter."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.models import TemporalMode
from paracelsus_harness.prompts import build_system_prompt, build_user_prompt
from paracelsus_harness.schemas import SchemaMode

_THOUGHT_PREFIX_RE = re.compile(r"^.*?<\|channel>thought\s*", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def _extract_last_parameters_json_block(text: str) -> str | None:
    """Extract the last balanced top-level {...} block if it parses as JSON with 'parameters'."""
    candidates: list[str] = []
    depth = 0
    start_idx = -1
    in_string = False
    escaped = False

    for idx, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx >= 0:
                candidates.append(text[start_idx : idx + 1])
                start_idx = -1

    for block in reversed(candidates):
        try:
            parsed = json.loads(block)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("parameters"), dict):
            return block
    return None


def _clean_content(text: str) -> str:
    cleaned = text.replace("<turn|>", "").replace("<eos>", "").strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    if not cleaned:
        return cleaned
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        extracted = _extract_last_parameters_json_block(cleaned)
        return extracted if extracted is not None else cleaned
    if isinstance(parsed, dict):
        return cleaned
    extracted = _extract_last_parameters_json_block(cleaned)
    return extracted if extracted is not None else cleaned


def split_gemma4_thought_and_content(raw_text: str) -> tuple[str, str]:
    """Split a Gemma 4 completion into (thinking_trace, final_content).

    Handles `<|channel>thought ... <channel|>`, `<unused95>`, `<turn|>`, `<eos>`,
    truncated thoughts (no closing `<channel|>`), and optional markdown ```json fences.
    """
    if not isinstance(raw_text, str) or not raw_text:
        return "", ""
    if "<channel|>" in raw_text:
        thought, content = raw_text.split("<channel|>", 1)
        clean_thought = _THOUGHT_PREFIX_RE.sub("", thought).strip()
        return clean_thought, _clean_content(content)
    if "<|channel>thought" in raw_text:
        # Truncated mid-thought with no closing <channel|> delimiter.
        return raw_text.split("<|channel>thought", 1)[1].strip(), ""
    if "<unused95>" in raw_text:
        thought, content = raw_text.split("<unused95>", 1)
        return thought.strip(), _clean_content(content)
    return "", _clean_content(raw_text)


def build_extraction_messages(
    patient_note: str,
    calculator_id: str | int,
    *,
    question: str | None = None,
    temporal_mode: TemporalMode = "admission_baseline",
    mode: SchemaMode = "run",
) -> list[dict[str, str]]:
    """Build chat messages using the real production prompt builder (0% train/serve drift)."""
    spec = get_calculator_spec(calculator_id)
    system_prompt = build_system_prompt(
        spec.slug,
        temporal_mode=temporal_mode,
        mode=mode,
    )
    user_prompt = build_user_prompt(patient_note, question=question)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            content = first.get("content", "")
            if isinstance(content, list):
                return "".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
            return str(content)
        return str(first)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def _extract_non_pad_ids(completion_ids: Any, pad_token_id: int | None) -> list[int] | None:
    if completion_ids is None:
        return None
    if hasattr(completion_ids, "tolist"):
        raw_ids = completion_ids.tolist()
    elif isinstance(completion_ids, (list, tuple)):
        raw_ids = list(completion_ids)
    else:
        return None
    if not isinstance(raw_ids, list):
        return None
    return [int(tid) for tid in raw_ids if pad_token_id is None or int(tid) != pad_token_id]


def _count_completion_tokens(
    raw_text: str,
    *,
    tokenizer: Any = None,
    completion_ids: Any = None,
) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
    non_pad_ids = _extract_non_pad_ids(completion_ids, pad_id if isinstance(pad_id, int) else None)
    if non_pad_ids is not None:
        return len(non_pad_ids)
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        encoded = tokenizer.encode(raw_text, add_special_tokens=False)
        return len(encoded)
    if not raw_text.strip():
        return 0
    return max(1, int(len(raw_text.split()) * 1.33))


def _maybe_parse_json_field(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def _get_col_value(kwargs: dict[str, Any], key: str, idx: int, default: Any = None) -> Any:
    col = kwargs.get(key)
    if col is None:
        return default
    if isinstance(col, (list, tuple)) and idx < len(col):
        return col[idx]
    return default


def _prompt_opens_thought(prompt_val: Any) -> bool | None:
    """Return True if rendered prompt opens <|channel>thought without closing <channel|>."""
    if not isinstance(prompt_val, str):
        return None
    best_pos = -1
    for marker in ("<|turn>model", "<start_of_turn>model"):
        pos = prompt_val.rfind(marker)
        if pos > best_pos:
            best_pos = pos
    tail = prompt_val[best_pos:] if best_pos >= 0 else prompt_val
    return ("<|channel>thought" in tail) and ("<channel|>" not in tail)


def make_trl_grpo_reward_func(
    tokenizer: Any = None,
    trace_jsonl_path: Path | str | None = None,
    *,
    prompt_opens_thought: bool | None = None,
) -> Callable[..., list[float]]:
    """Create a TRL GRPOTrainer-compatible reward function backed by score_grpo_completion().

    Accepts both string completions and chat-message list completions, counts tokens on the
    full raw completion (including thought tokens), parses final JSON via
    split_gemma4_thought_and_content(), and optionally logs structured per-step telemetry.
    """
    trace_path = Path(trace_jsonl_path) if trace_jsonl_path is not None else None
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)

    from paracelsus_harness.training.grpo_reward import score_grpo_completion

    def reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
        rewards: list[float] = []
        trace_rows: list[dict[str, Any]] = []
        comp_ids_col = kwargs.get("completion_ids")

        for idx, completion in enumerate(completions):
            c_ids = (
                comp_ids_col[idx]
                if isinstance(comp_ids_col, (list, tuple)) and idx < len(comp_ids_col)
                else None
            )
            pad_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
            non_pad_ids = _extract_non_pad_ids(
                c_ids, pad_id if isinstance(pad_id, int) else None
            )
            if (
                non_pad_ids is not None
                and tokenizer is not None
                and hasattr(tokenizer, "decode")
            ):
                n_tokens = len(non_pad_ids)
                raw_text = str(tokenizer.decode(non_pad_ids, skip_special_tokens=False))
            else:
                raw_text = _completion_to_text(completion)
                n_tokens = _count_completion_tokens(
                    raw_text,
                    tokenizer=tokenizer,
                    completion_ids=c_ids,
                )
            thought, content = split_gemma4_thought_and_content(raw_text)
            saw_thought_open = "<|channel>thought" in raw_text
            saw_thought_close = "<channel|>" in raw_text
            saw_turn_end = "<turn|>" in raw_text
            prompt_val = _get_col_value(kwargs, "prompts", idx, None)
            if prompt_val is None:
                prompt_val = _get_col_value(kwargs, "prompt", idx, None)
            inferred_open = _prompt_opens_thought(prompt_val)
            prompt_opened_thought = (
                inferred_open if inferred_open is not None else bool(prompt_opens_thought)
            )
            truncated_in_thought = (
                saw_thought_open or prompt_opened_thought
            ) and not saw_thought_close
            has_thought = bool(thought) or truncated_in_thought

            patient_note = str(_get_col_value(kwargs, "patient_note", idx, ""))
            calculator_id = _get_col_value(kwargs, "calculator_id", idx, "")
            is_unanswerable = bool(_get_col_value(kwargs, "is_unanswerable", idx, False))
            dropped_fields = _maybe_parse_json_field(
                _get_col_value(kwargs, "dropped_fields", idx, None)
            )
            dropped_field = _get_col_value(kwargs, "dropped_field", idx, None)
            relevant_entities = _maybe_parse_json_field(
                _get_col_value(kwargs, "relevant_entities", idx, None)
            )
            gt_answer = _get_col_value(kwargs, "ground_truth_answer", idx, None)
            lower_limit = _get_col_value(kwargs, "lower_limit", idx, None)
            upper_limit = _get_col_value(kwargs, "upper_limit", idx, None)

            gt_payload: dict[str, Any] = {
                "is_unanswerable": is_unanswerable,
                "relevant_entities": (
                    relevant_entities if isinstance(relevant_entities, dict) else {}
                ),
            }
            if is_unanswerable:
                if dropped_fields:
                    gt_payload["dropped_fields"] = dropped_fields
                if dropped_field is not None:
                    gt_payload["dropped_field"] = dropped_field
            else:
                gt_payload["ground_truth_answer"] = gt_answer
                if lower_limit is not None:
                    gt_payload["lower_limit"] = lower_limit
                if upper_limit is not None:
                    gt_payload["upper_limit"] = upper_limit

            res = score_grpo_completion(
                content,
                patient_note,
                calculator_id,
                gt_payload,
                completion_tokens=n_tokens,
            )
            rewards.append(float(res.reward))

            if trace_path is not None:
                json_parse_ok = False
                top_level_keys: list[str] = []
                if content:
                    try:
                        parsed_meta = json.loads(content)
                    except (json.JSONDecodeError, ValueError):
                        parsed_meta = None
                    else:
                        json_parse_ok = True
                        if isinstance(parsed_meta, dict):
                            top_level_keys = sorted(str(k) for k in parsed_meta.keys())[:12]

                trace_rows.append(
                    {
                        "case_id": _get_col_value(kwargs, "case_id", idx, None),
                        "calculator_id": str(calculator_id),
                        "is_unanswerable": is_unanswerable,
                        "reward": float(res.reward),
                        "outcome": res.outcome,
                        "components": dict(res.components),
                        "completion_tokens": n_tokens,
                        "saw_thought_open": saw_thought_open,
                        "saw_thought_close": saw_thought_close,
                        "prompt_opened_thought": prompt_opened_thought,
                        "saw_turn_end": saw_turn_end,
                        "starts_with_brace": content.startswith("{"),
                        "json_parse_ok": json_parse_ok,
                        "top_level_keys": top_level_keys,
                        "has_thought": has_thought,
                        "truncated_in_thought": truncated_in_thought,
                        "violations": list(res.violations),
                        "warnings": list(res.warnings),
                    }
                )

        if trace_path is not None and trace_rows:
            with trace_path.open("a", encoding="utf-8") as f:
                for row in trace_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        return rewards

    return reward_func
