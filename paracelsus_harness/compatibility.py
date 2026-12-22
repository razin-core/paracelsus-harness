"""Declarative runtime/backend compatibility matrix and fail-fast validators."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from paracelsus_harness.specs import load_spec_json

CompatibilityProfileName = Literal["llama_server", "openai_strict", "litert_lm"]


@dataclass(frozen=True, slots=True)
class CompatibilityProfile:
    name: CompatibilityProfileName
    supports_json_schema: bool
    supports_ll_guidance: bool
    supports_thinking_budget: bool
    supports_multimodal: bool
    max_context_tokens: int
    default_include_max_length: bool
    default_max_tokens: int
    min_runtime_version: str | None


@functools.lru_cache(maxsize=1)
def load_compatibility_matrix() -> dict[CompatibilityProfileName, CompatibilityProfile]:
    """Load and cache `paracelsus_harness/specs/model_compatibility.json`."""
    raw = load_spec_json("model_compatibility.json")
    profiles_raw = raw.get("profiles", {})
    out: dict[CompatibilityProfileName, CompatibilityProfile] = {}
    for key in ("llama_server", "openai_strict", "litert_lm"):
        cfg = profiles_raw[key]
        out[key] = CompatibilityProfile(
            name=key,
            supports_json_schema=bool(cfg["supports_json_schema"]),
            supports_ll_guidance=bool(cfg["supports_ll_guidance"]),
            supports_thinking_budget=bool(cfg["supports_thinking_budget"]),
            supports_multimodal=bool(cfg["supports_multimodal"]),
            max_context_tokens=int(cfg["max_context_tokens"]),
            default_include_max_length=bool(cfg["default_include_max_length"]),
            default_max_tokens=int(cfg["default_max_tokens"]),
            min_runtime_version=(
                str(cfg["min_runtime_version"]) if cfg.get("min_runtime_version") else None
            ),
        )
    return out


def get_compatibility_profile(name: CompatibilityProfileName) -> CompatibilityProfile:
    return load_compatibility_matrix()[name]


def _parse_semver_tuple(version: str) -> tuple[int, ...]:
    parts = [int(x) for x in re.findall(r"\d+", version)[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def is_version_compatible(installed: str | None, minimum: str | None) -> bool:
    if minimum is None:
        return True
    if not installed:
        return False
    return _parse_semver_tuple(installed) >= _parse_semver_tuple(minimum)


def validate_runtime_compatibility(
    *,
    profile_name: CompatibilityProfileName,
    model: str | None = None,
    max_tokens: int | None = None,
    enable_thinking: bool = False,
    uses_json_schema: bool = True,
) -> list[str]:
    """Return a list of human-readable fail-fast compatibility errors (empty if valid)."""
    profile = get_compatibility_profile(profile_name)
    errors: list[str] = []

    if uses_json_schema and not profile.supports_json_schema:
        errors.append(f"Profile '{profile_name}' does not support JSON schema constrained output.")
    if enable_thinking and uses_json_schema and profile_name == "litert_lm":
        errors.append(
            "Incompatible options for 'litert_lm': enable_thinking=True cannot be combined "
            "with constrained JSON schema decoding."
        )
    if max_tokens is not None:
        if max_tokens <= 0:
            errors.append(f"max_tokens must be strictly positive (got {max_tokens}).")
        elif max_tokens > profile.max_context_tokens:
            errors.append(
                f"max_tokens ({max_tokens}) exceeds max_context_tokens "
                f"({profile.max_context_tokens}) for profile '{profile_name}'."
            )
    if model is not None:
        suffix = Path(model).suffix.lower()
        if profile_name == "litert_lm" and suffix != ".litertlm":
            errors.append(
                f"Backend 'litert' requires a '.litertlm' model file path, got {model!r}."
            )
        elif profile_name in {"llama_server", "openai_strict"} and suffix == ".litertlm":
            errors.append(
                f"Model {model!r} is a '.litertlm' bundle and requires '--backend litert', "
                f"not '{profile_name}'."
            )
    return errors
