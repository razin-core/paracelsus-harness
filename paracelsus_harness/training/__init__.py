"""Offline RLVR / GRPO training utilities (zero external ML dependencies)."""

from paracelsus_harness.training.gemma4_format import (
    build_extraction_messages,
    make_trl_grpo_reward_func,
    split_gemma4_thought_and_content,
)
from paracelsus_harness.training.grpo_reward import (
    MEDCALC_IGNORED_KEYS,
    MEDCALC_KEY_MAP,
    RewardResult,
    extract_positive_or_required_entity_fields,
    score_grpo_completion,
)

__all__ = [
    "MEDCALC_IGNORED_KEYS",
    "MEDCALC_KEY_MAP",
    "RewardResult",
    "build_extraction_messages",
    "extract_positive_or_required_entity_fields",
    "make_trl_grpo_reward_func",
    "score_grpo_completion",
    "split_gemma4_thought_and_content",
]
