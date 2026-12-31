"""Gate 2 — Analyte-Scoped Unit Guard and deterministic unit conversion."""

from __future__ import annotations

import functools
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from paracelsus_harness.calculators.registry import CalculatorSpec
from paracelsus_harness.models import GateStatus, GuardResult, GuardViolation
from paracelsus_harness.specs import load_spec_json

_QUOTE_APOSTROPHE_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u2032": "'",
        "\u00b4": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2033": '"',
    }
)

COMPOUND_HEIGHT_RE = re.compile(
    r"(?<![\d\-\u2212])(?P<feet>\d+(?:\.\d+)?)\s*"
    r"(?:"
    r"'\s*(?P<inches_prime>\d+(?:\.\d+)?)\s*(?:\"|in\.?|inches|inch)?"
    r"|"
    r"(?:ft\.?|feet|foot)\s*,?\s*(?P<inches_word>\d+(?:\.\d+)?)\s*(?:in\.?|inches|inch|\")?"
    r")(?![\dA-Za-z])",
    re.IGNORECASE,
)

_UREA_TOKEN_RE = re.compile(r"\b(?:urea|уреа|сечовин\w*|мочевин\w*)\b", re.IGNORECASE)
_NITROGEN_OR_BUN_RE = re.compile(r"\b(?:nitrogen|азот\w*|bun)\b", re.IGNORECASE)
_LOWERCASE_GRAM_PER_LITER_RE = re.compile(r"^[гg]\s*/\s*[лlЛL]$")
_SI_NEG_EXP_RE = re.compile(
    r"(?:(?<=[a-z%])[\s·*]+|(?<=\s)|(?<=^))(dl|l|min|minute)\^?-1(?![a-z0-9])",
    re.IGNORECASE,
)

ABSTAIN_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        "missing_required",
        "population_mismatch_strict",
        "incomplete_criteria_strict",
    }
)


@dataclass(frozen=True, slots=True)
class UnitConversion:
    """Resolved analyte-scoped unit conversion rule."""

    analyte_id: str
    unit_from: str
    unit_to: str
    scale: float | None
    offset: float
    parser: str | None = None


@functools.lru_cache(maxsize=1)
def load_units_spec() -> dict[str, Any]:
    """Load and cache declarative unit conversions from paracelsus_harness/specs/units.json."""
    data: dict[str, Any] = load_spec_json("units.json")
    return data


def normalize_si_negative_exponents(text: str) -> str:
    """Normalize SI negative-exponent denominators (e.g. 'mg dL⁻¹', 'µmol L^-1') to '/dl', '/l'."""
    normalized = (
        text.replace("\u207b", "-")
        .replace("\u2212", "-")
        .replace("\u00b9", "1")
    )
    return _SI_NEG_EXP_RE.sub(lambda m: f"/{m.group(1).casefold()}", normalized)


_TEN_SUPERSCRIPT_RE = re.compile(
    r"10(?:(?P<sup12>¹²)|(?P<sup9>⁹)|(?P<sup3>³)|\*(?P<star>12|9|3)(?!\d))"
)


def normalize_ten_exponents(text: str) -> str:
    """Normalize base-10 superscript/star exponents (10⁹, 10¹², 10³, 10*9) BEFORE NFKC."""

    def _repl(match: re.Match[str]) -> str:
        if match.group("sup12"):
            return "10^12"
        if match.group("sup9"):
            return "10^9"
        if match.group("sup3"):
            return "10^3"
        return f"10^{match.group('star')}"

    return _TEN_SUPERSCRIPT_RE.sub(_repl, text)


def normalize_unit_token(unit: str | None) -> str:
    """Normalize a unit token for deterministic alias lookup."""
    if unit is None:
        return ""
    text = normalize_ten_exponents(unit)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_QUOTE_APOSTROPHE_TRANS)
    text = text.replace("\u00b5", "u").replace("\u03bc", "u")
    text = text.casefold()
    text = text.replace("mcmol", "umol").replace("mcg", "ug")
    text = normalize_si_negative_exponents(text)
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_compound_height_parts(raw_quote: str) -> tuple[float, float] | None:
    """Extract (feet, inches) from a compound imperial height quote, or None."""
    normalized = unicodedata.normalize(
        "NFKC", raw_quote.translate(_QUOTE_APOSTROPHE_TRANS)
    ).translate(_QUOTE_APOSTROPHE_TRANS)
    match = COMPOUND_HEIGHT_RE.search(normalized)
    if match is None:
        return None
    feet_str = match.group("feet")
    inches_str = match.group("inches_prime") or match.group("inches_word")
    if feet_str is None or inches_str is None:
        return None
    feet = float(feet_str)
    inches = float(inches_str)
    if feet < 0.0 or not (0.0 <= inches < 12.0):
        return None
    return feet, inches


def parse_compound_height_to_cm(raw_quote: str) -> float:
    """Deterministically convert compound imperial height (e.g. 5'10\", 5 ft 10 in) to cm."""
    parts = extract_compound_height_parts(raw_quote)
    if parts is None:
        raise ValueError(f"Could not parse compound height from quote: {raw_quote!r}")
    feet, inches = parts
    return (feet * 12.0 + inches) * 2.54


def resolve_unit_conversion(analyte_id: str, unit_from: str | None) -> UnitConversion | None:
    """Resolve conversion strictly by (analyte_id, canonical_unit_from, canonical_unit_to)."""
    analytes = load_units_spec().get("analytes", {})
    analyte_cfg = analytes.get(analyte_id)
    if not isinstance(analyte_cfg, dict):
        return None

    canonical_to = str(analyte_cfg["canonical_unit"])
    norm_from = normalize_unit_token(unit_from)
    conversions = analyte_cfg.get("conversions", {})

    for canonical_from, entry in conversions.items():
        if norm_from == normalize_unit_token(canonical_from):
            return UnitConversion(
                analyte_id=analyte_id,
                unit_from=canonical_from,
                unit_to=canonical_to,
                scale=None if entry.get("scale") is None else float(entry["scale"]),
                offset=float(entry.get("offset", 0.0)),
                parser=entry.get("parser"),
            )
        aliases = entry.get("aliases", [])
        if any(norm_from == normalize_unit_token(alias) for alias in aliases):
            return UnitConversion(
                analyte_id=analyte_id,
                unit_from=canonical_from,
                unit_to=canonical_to,
                scale=None if entry.get("scale") is None else float(entry["scale"]),
                offset=float(entry.get("offset", 0.0)),
                parser=entry.get("parser"),
            )
    return None


def get_unit_aliases(analyte_id: str, unit_from: str | None) -> tuple[str, ...]:
    """Return all normalized text aliases for a resolved (analyte_id, unit_from)."""
    rule = resolve_unit_conversion(analyte_id, unit_from)
    if rule is None:
        return ()
    analytes = load_units_spec().get("analytes", {})
    entry = analytes[analyte_id]["conversions"][rule.unit_from]
    raw_aliases = [rule.unit_from, *entry.get("aliases", [])]
    seen: list[str] = []
    for alias in raw_aliases:
        norm = normalize_unit_token(alias)
        if norm and norm not in seen:
            seen.append(norm)
    return tuple(seen)


def compute_guard_status(
    violations: list[GuardViolation],
    has_flags: bool,
) -> tuple[GateStatus, bool]:
    """Compute aggregate GateStatus and passed boolean from violations and clinical flags."""
    if not violations:
        if has_flags:
            return "PASS_WITH_FLAGS", True
        return "PASS", True
    if any(v.code not in ABSTAIN_VIOLATION_CODES for v in violations):
        return "REJECT_REPAIRABLE", False
    return "ABSTAIN_MISSING", False


def _extract_field_dict(raw_field: Any) -> dict[str, Any] | None:
    if isinstance(raw_field, Mapping):
        return dict(raw_field)
    if hasattr(raw_field, "model_dump"):
        dumped: dict[str, Any] = raw_field.model_dump()
        return dumped
    return None


def run_unit_guard(
    spec: CalculatorSpec,
    raw_params: Mapping[str, Any],
    grounding_result: GuardResult,
    *,
    patient_note: str | None = None,
) -> GuardResult:
    """Run Gate 2 (Analyte-Scoped Unit Guard) over grounded numeric measurements."""
    normalized_params = dict(grounding_result.normalized_params)
    violations = list(grounding_result.violations)
    clinical_flags = list(grounding_result.clinical_flags)
    failed_fields = {v.field_name for v in grounding_result.violations}

    for policy in spec.fields:
        if policy.field_kind != "numeric_measurement":
            continue
        if policy.name in failed_fields:
            continue

        field_data = _extract_field_dict(raw_params.get(policy.name))
        if field_data is None or field_data.get("status") != "present":
            continue

        analyte_id = policy.analyte_id
        expected_to = policy.canonical_unit
        raw_quote = field_data.get("raw_quote")
        raw_value = field_data.get("value")
        raw_unit = field_data.get("unit")

        if analyte_id is None or expected_to is None:
            violations.append(
                GuardViolation(
                    gate="unit_guard",
                    field_name=policy.name,
                    code="unknown_or_incompatible_unit",
                    message=f"Field '{policy.name}' lacks analyte/canonical_unit metadata.",
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            continue

        rule = resolve_unit_conversion(analyte_id, raw_unit)
        if rule is None or rule.unit_to != expected_to:
            violations.append(
                GuardViolation(
                    gate="unit_guard",
                    field_name=policy.name,
                    code="unknown_or_incompatible_unit",
                    message=(
                        f"Unit {raw_unit!r} is unknown or incompatible with analyte "
                        f"'{analyte_id}' (expected conversion to '{expected_to}')."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            continue

        if (
            analyte_id in {"platelets", "wbc"}
            and isinstance(raw_unit, str)
            and _LOWERCASE_GRAM_PER_LITER_RE.match(raw_unit.strip()) is not None
        ):
            violations.append(
                GuardViolation(
                    gate="unit_guard",
                    field_name=policy.name,
                    code="unknown_or_incompatible_unit",
                    message=(
                        f"Unit {raw_unit!r} (lowercase grams/liter) is incompatible with "
                        f"'{analyte_id}'; use uppercase 'Г/л' / 'G/L' or '10^9/L'."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            continue

        if (
            analyte_id == "height"
            and rule.unit_from in {"ft", "in"}
            and isinstance(raw_quote, str)
            and extract_compound_height_parts(raw_quote) is not None
        ):
            violations.append(
                GuardViolation(
                    gate="unit_guard",
                    field_name=policy.name,
                    code="unknown_or_incompatible_unit",
                    message=(
                        "Compound imperial height detected in quote; "
                        "re-extract full quote with unit='ft_in'."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            continue

        if analyte_id == "bun" and rule.unit_from == "mg/dL" and isinstance(raw_quote, str):
            norm_q = normalize_unit_token(raw_quote)
            urea_ctx = norm_q
            if patient_note is not None:
                for vspan in grounding_result.verified_spans:
                    if vspan.field_name == policy.name:
                        left_start = max(0, vspan.start_offset - 50)
                        left_slice = patient_note[left_start : vspan.start_offset]
                        left_clause = re.split(r"[.;!?\n,]", left_slice)[-1]
                        urea_ctx = f"{normalize_unit_token(left_clause)} {norm_q}"
                        break
            if _UREA_TOKEN_RE.search(urea_ctx) and not _NITROGEN_OR_BUN_RE.search(urea_ctx):
                violations.append(
                    GuardViolation(
                        gate="unit_guard",
                        field_name=policy.name,
                        code="unknown_or_incompatible_unit",
                        message=(
                            "Quote/context reports whole-molecule Urea in mg/dL rather than BUN; "
                            "re-extract with unit='mg/dL_urea'."
                        ),
                        extracted_value=raw_value,
                        extracted_unit=raw_unit,
                        raw_quote=raw_quote,
                    )
                )
                continue

        if rule.parser == "parse_compound_height_to_cm":
            if not isinstance(raw_quote, str):
                violations.append(
                    GuardViolation(
                        gate="unit_guard",
                        field_name=policy.name,
                        code="unknown_or_incompatible_unit",
                        message="Compound height requires a verbatim raw_quote.",
                        extracted_value=raw_value,
                        extracted_unit=raw_unit,
                        raw_quote=raw_quote,
                    )
                )
                continue
            try:
                converted = parse_compound_height_to_cm(raw_quote)
            except ValueError as exc:
                violations.append(
                    GuardViolation(
                        gate="unit_guard",
                        field_name=policy.name,
                        code="unknown_or_incompatible_unit",
                        message=str(exc),
                        extracted_value=raw_value,
                        extracted_unit=raw_unit,
                        raw_quote=raw_quote,
                    )
                )
                continue
            if not math.isfinite(converted):
                violations.append(
                    GuardViolation(
                        gate="unit_guard",
                        field_name=policy.name,
                        code="hard_impossible_bound",
                        message=f"Converted height for '{policy.name}' is non-finite.",
                        extracted_value=None,
                        extracted_unit=raw_unit,
                        raw_quote=raw_quote,
                    )
                )
                continue
            normalized_params[policy.name] = converted
            continue

        if rule.scale is None or raw_value is None or isinstance(raw_value, bool):
            violations.append(
                GuardViolation(
                    gate="unit_guard",
                    field_name=policy.name,
                    code="unknown_or_incompatible_unit",
                    message=(
                        f"Numeric value is missing or non-convertible for '{policy.name}' "
                        f"with unit {raw_unit!r}."
                    ),
                    extracted_value=raw_value,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            continue

        raw_float = float(raw_value)
        if not math.isfinite(raw_float):
            violations.append(
                GuardViolation(
                    gate="unit_guard",
                    field_name=policy.name,
                    code="hard_impossible_bound",
                    message=(
                        f"Numeric value for '{policy.name}' must be finite (got {raw_value!r})."
                    ),
                    extracted_value=None,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            continue

        if analyte_id == "temperature" and rule.unit_from == "degF":
            converted_val = round((raw_float - 32.0) * 5.0 / 9.0, 9)
        else:
            converted_val = round(raw_float * rule.scale + rule.offset, 9)

        if not math.isfinite(converted_val):
            violations.append(
                GuardViolation(
                    gate="unit_guard",
                    field_name=policy.name,
                    code="hard_impossible_bound",
                    message=f"Converted value for '{policy.name}' is non-finite.",
                    extracted_value=None,
                    extracted_unit=raw_unit,
                    raw_quote=raw_quote,
                )
            )
            continue
        normalized_params[policy.name] = converted_val

    status, passed = compute_guard_status(violations, bool(clinical_flags))
    return GuardResult(
        status=status,
        passed=passed,
        normalized_params=normalized_params,
        verified_spans=list(grounding_result.verified_spans),
        unmentioned_fields=list(grounding_result.unmentioned_fields),
        violations=violations,
        clinical_flags=clinical_flags,
        temporal_resolution=grounding_result.temporal_resolution,
        anchor_checks_total=grounding_result.anchor_checks_total,
        anchor_checks_vacuous=grounding_result.anchor_checks_vacuous,
    )
