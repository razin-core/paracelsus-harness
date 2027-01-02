"""Deterministic, acyclic functional Derivation DAG and observed-vs-derived Conflict Guard.

Design invariants (PR #53):
1. Pure functional full recomputation (< 1 ms per bundle, 0 LLM calls, no graph DB, no wall clock).
2. Fail-closed topological ordering via Kahn's algorithm with deterministic tie-breaking;
   any cycle, duplicate rule_id, or unknown canonical unit raises ``ValueError``.
3. Cryptographic pinning via ``DERIVATION_RULES_SHA256`` embedded in ``ProvenanceMeta`` and
   ``paracelsus doctor``.
4. Strictly clinically bounded derivations:
   - Unidirectional ``rr_interval -> heart_rate`` (never reverse, never ``respiratory_rate``).
   - ``bmi -> heart_score.obesity`` strictly adult-only and blocked under ``confounded_by`` or
     active ``observed_vs_derived`` conflict.
   - ``gcs -> qsofa.altered_mentation`` requires upper bound < 15 with zero airway/sedation
     confounders; ``curb_65.confusion`` is never auto-derived from GCS.
   - ``sirs -> bisap.sirs_criteria_met`` uses strict interval semantics (min >= 2 -> True,
     max < 2 -> False, straddling -> not derived).
   - ``sbp > 160 -> has_bled.hypertension`` is explicitly prohibited.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from paracelsus_harness.guards.negation import (
    NEGATION_OVERRIDE_RE,
    left_sentence_window,
    right_sentence_window,
)
from paracelsus_harness.specs import load_spec_json

PopulationScope = Literal["adult", "all_ages"]

_SEDATION_MARKER_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"sedat\w*|propofol\w*|midazolam\w*|fentanyl\w*|dexmedetomidin\w*|ketamin\w*|"
    r"rass\b|седац\w*|седован\w*|пропофол\w*|мидазолам\w*|мідазолам\w*|"
    r"фентанил\w*|фентаніл\w*|дексмедетомід\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_BANDS_MENTION_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"bands?|band\s+neutrophil\w*|stabs?|immature\s+neutrophil\w*|"
    r"паличкоядерн\w*|палочкоядерн\w*|п\s*/\s*я"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

# Explicitly prohibited cross-concept derivations audited by CI tests.
PROHIBITED_DERIVATIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("heart_rate", "rr_interval"),
        ("respiratory_rate", "heart_rate"),
        ("gcs", "curb_65.confusion"),
        ("sbp", "has_bled.hypertension"),
    }
)


@dataclass(frozen=True, slots=True)
class DerivationRule:
    """Immutable declarative metadata for a single clinical derivation edge."""

    rule_id: str
    rule_version: str
    inputs: tuple[str, ...]
    output: str
    input_units: Mapping[str, str]
    output_unit: str | None
    population_scope: PopulationScope
    source_ref: str


def _load_known_canonical_units() -> frozenset[str]:
    units_spec = load_spec_json("units.json")
    known: set[str] = {"kg/m^2"}  # Derived BMI canonical output unit
    analytes = units_spec.get("analytes", {})
    if isinstance(analytes, dict):
        for cfg in analytes.values():
            if isinstance(cfg, dict):
                cu = cfg.get("canonical_unit")
                if isinstance(cu, str) and cu.strip():
                    known.add(cu.strip())
    return frozenset(known)


KNOWN_CANONICAL_UNITS: frozenset[str] = _load_known_canonical_units()


def _load_heart_rate_bounds(population_scope: str) -> tuple[float, float]:
    phys = load_spec_json("physiology_bounds.json")
    hr = phys.get("analytes", {}).get("heart_rate", {}).get("profiles", {})
    prof = hr.get(population_scope) or hr.get("all_ages") or {}
    bounds = prof.get("hard_impossible_bounds")
    if isinstance(bounds, list) and len(bounds) == 2:
        return float(bounds[0]), float(bounds[1])
    return 15.0, 320.0


def validate_and_order_rules(
    rules: Sequence[DerivationRule],
    *,
    known_units: frozenset[str] | None = None,
) -> tuple[DerivationRule, ...]:
    """Fail-closed DAG validator & deterministic Kahn topological sort."""
    allowed_units = KNOWN_CANONICAL_UNITS if known_units is None else known_units
    by_id: dict[str, DerivationRule] = {}
    producers_by_output: dict[str, list[str]] = {}

    for rule in rules:
        if not rule.rule_id or not rule.rule_id.strip():
            raise ValueError("DerivationRule.rule_id must be non-empty.")
        if rule.rule_id in by_id:
            raise ValueError(f"Duplicate derivation rule_id: {rule.rule_id!r}")
        if not rule.inputs:
            raise ValueError(f"DerivationRule {rule.rule_id!r} must declare at least one input.")
        if rule.output in rule.inputs:
            raise ValueError(
                f"Cycle detected in derivation DAG: self-loop on {rule.rule_id!r} "
                f"({rule.output!r})."
            )
        for inp_key, inp_unit in rule.input_units.items():
            if inp_key not in rule.inputs:
                raise ValueError(
                    f"Rule {rule.rule_id!r} specifies input_units for undeclared input {inp_key!r}."
                )
            if inp_unit not in allowed_units:
                raise ValueError(
                    f"Rule {rule.rule_id!r} has unknown canonical input unit {inp_unit!r} "
                    f"for input {inp_key!r}."
                )
        if rule.output_unit is not None and rule.output_unit not in allowed_units:
            raise ValueError(
                f"Rule {rule.rule_id!r} has unknown canonical output unit {rule.output_unit!r}."
            )
        by_id[rule.rule_id] = rule
        producers_by_output.setdefault(rule.output, []).append(rule.rule_id)

    adj: dict[str, list[str]] = {rid: [] for rid in by_id}
    in_degree: dict[str, int] = {rid: 0 for rid in by_id}

    for consumer_id, consumer in by_id.items():
        deps: set[str] = set()
        for inp in consumer.inputs:
            for producer_id in producers_by_output.get(inp, ()):
                if producer_id == consumer_id:
                    raise ValueError(f"Cycle detected in derivation DAG involving {consumer_id!r}.")
                deps.add(producer_id)
        for producer_id in sorted(deps):
            adj[producer_id].append(consumer_id)
            in_degree[consumer_id] += 1

    ready: list[str] = [rid for rid, deg in in_degree.items() if deg == 0]
    heapq.heapify(ready)
    ordered: list[DerivationRule] = []

    while ready:
        rid = heapq.heappop(ready)
        ordered.append(by_id[rid])
        for nxt in sorted(adj[rid]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(ready, nxt)

    if len(ordered) != len(by_id):
        remaining = sorted(rid for rid, deg in in_degree.items() if deg > 0)
        raise ValueError(f"Cycle detected in derivation DAG: {remaining}")

    return tuple(ordered)


def compute_derivation_rules_sha256(rules: Sequence[DerivationRule]) -> str:
    """Compute deterministic SHA-256 fingerprint over ordered DerivationRule metadata."""
    ordered = validate_and_order_rules(rules)
    serialized = [
        {
            "rule_id": r.rule_id,
            "rule_version": r.rule_version,
            "inputs": list(r.inputs),
            "output": r.output,
            "input_units": dict(sorted(r.input_units.items())),
            "output_unit": r.output_unit,
            "population_scope": r.population_scope,
            "source_ref": r.source_ref,
        }
        for r in ordered
    ]
    blob = json.dumps(serialized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


_RAW_DERIVATION_RULES: tuple[DerivationRule, ...] = (
    DerivationRule(
        rule_id="derive_bmi_from_weight_height",
        rule_version="1.0.0",
        inputs=("weight", "height"),
        output="bmi",
        input_units={"weight": "kg", "height": "cm"},
        output_unit="kg/m^2",
        population_scope="all_ages",
        source_ref="WHO BMI = weight_kg / ((height_cm / 100) ** 2)",
    ),
    DerivationRule(
        rule_id="derive_heart_obesity_from_bmi",
        rule_version="1.0.0",
        inputs=("bmi",),
        output="heart_score.obesity",
        input_units={"bmi": "kg/m^2"},
        output_unit=None,
        population_scope="adult",
        source_ref=(
            "Backus et al. 2010 HEART Score (BMI >= 30 kg/m^2; adult-only, "
            "blocked under confounded_by or observed_vs_derived conflict)"
        ),
    ),
    DerivationRule(
        rule_id="derive_map_from_sbp_dbp",
        rule_version="1.0.0",
        inputs=("sbp", "dbp"),
        output="map",
        input_units={"sbp": "mmHg", "dbp": "mmHg"},
        output_unit="mmHg",
        population_scope="all_ages",
        source_ref="Standard Mean Arterial Pressure = (SBP + 2 * DBP) / 3 (requires SBP > DBP)",
    ),
    DerivationRule(
        rule_id="derive_hr_from_rr_interval",
        rule_version="1.0.0",
        inputs=("rr_interval",),
        output="heart_rate",
        input_units={"rr_interval": "s"},
        output_unit="bpm",
        population_scope="all_ages",
        source_ref=(
            "ECG cycle length HR = 60 / RR_interval_s (unidirectional; never respiratory_rate)"
        ),
    ),
    DerivationRule(
        rule_id="derive_qsofa_mentation_from_gcs",
        rule_version="1.0.0",
        inputs=("gcs",),
        output="qsofa.altered_mentation",
        input_units={},
        output_unit=None,
        population_scope="adult",
        source_ref=(
            "Singer et al. 2016 Sepsis-3 qSOFA "
            "(GCS upper bound < 15 without airway/sedation confounders)"
        ),
    ),
    DerivationRule(
        rule_id="derive_bisap_sirs_from_sirs",
        rule_version="1.0.0",
        inputs=("sirs",),
        output="bisap.sirs_criteria_met",
        input_units={},
        output_unit=None,
        population_scope="adult",
        source_ref=(
            "Wu et al. 2008 BISAP "
            "(interval SIRS: min >= 2 -> True, max < 2 -> False, straddling -> not derived)"
        ),
    ),
)

DERIVATION_RULES: tuple[DerivationRule, ...] = validate_and_order_rules(_RAW_DERIVATION_RULES)
DERIVATION_RULES_BY_ID: dict[str, DerivationRule] = {r.rule_id: r for r in DERIVATION_RULES}
DERIVATION_RULES_SHA256: str = compute_derivation_rules_sha256(DERIVATION_RULES)


def observed_vs_derived_tolerance(derived_value: float) -> float:
    """Rounding-aware tolerance for continuous observed_vs_derived conflict checks."""
    return max(0.2, 0.02 * abs(derived_value))


def is_observed_vs_derived_conflict(
    observed_value: float, derived_value: float
) -> tuple[bool, float]:
    """Return ``(is_conflict, tolerance)`` comparing observed and derived continuous scalars."""
    tol = observed_vs_derived_tolerance(derived_value)
    return abs(float(observed_value) - float(derived_value)) > tol, tol


_SEDATION_NEG_LEFT_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"no|not|without|off|denies|denied|stopped|discontinued|held|withheld|"
    r"allergy|allergic|без|не|відмін\w*|отмен\w*|аллерги\w*|алергі\w*|"
    r"не\s+проводил\w*|відсутн\w*|отсутству\w*|нет|немає|нема"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_SEDATION_NEG_RIGHT_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"allergy|allergic|stopped|discontinued|held|withheld|off|none|absent|"
    r"not\s+(?:given|performed|administered|used)|"
    r"не\s+проводил\w*|не\s+применял\w*|не\s+вводил\w*|не\s+застосовувал\w*|"
    r"відмін\w*|отмен\w*|аллерги\w*|алергі\w*|відсутн\w*|отсутству\w*|нет|немає|нема"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)


def has_sedation_marker(text: str | None) -> bool:
    """Return True if clinical text contains active (non-negated, non-allergy) sedation markers."""
    if not text:
        return False
    for match in _SEDATION_MARKER_RE.finditer(text):
        left = left_sentence_window(text, match.start(), max_chars=80)
        left_clause = re.split(r"[,;]", left)[-1]
        neg_left = False
        for neg_m in _SEDATION_NEG_LEFT_RE.finditer(left_clause):
            if not NEGATION_OVERRIDE_RE.search(left_clause[neg_m.end() :]):
                neg_left = True
                break
        if neg_left:
            continue
        right = right_sentence_window(text, match.end(), max_chars=50)
        right_clause = re.split(r"[,;]", right)[0]
        if _SEDATION_NEG_RIGHT_RE.search(right_clause) is not None:
            continue
        return True
    return False


def derive_bmi(weight_kg: float, height_cm: float) -> float | None:
    if not (math.isfinite(weight_kg) and math.isfinite(height_cm)):
        return None
    if weight_kg <= 0.0 or height_cm <= 0.0:
        return None
    height_m = height_cm / 100.0
    return weight_kg / (height_m * height_m)


def derive_heart_obesity(
    bmi_kg_m2: float,
    *,
    age_profile: str | None = None,
    age_years: float | None = None,
    confounded: bool = False,
    has_conflict: bool = False,
) -> bool | None:
    """Derive heart_score.obesity strictly for unconfounded adults without BMI conflict."""
    if not math.isfinite(bmi_kg_m2) or bmi_kg_m2 <= 0.0:
        return None
    if confounded or has_conflict:
        return None
    if age_profile == "pediatric":
        return None
    if age_years is not None and age_years < 18.0:
        return None
    return bmi_kg_m2 >= 30.0


def derive_map(sbp_mmhg: float, dbp_mmhg: float) -> float | None:
    if not (math.isfinite(sbp_mmhg) and math.isfinite(dbp_mmhg)):
        return None
    if sbp_mmhg <= dbp_mmhg or dbp_mmhg <= 0.0:
        return None
    return (sbp_mmhg + 2.0 * dbp_mmhg) / 3.0


def derive_hr_from_rr_interval(
    rr_interval_s: float,
    *,
    population_scope: str = "all_ages",
) -> float | None:
    """Unidirectional ECG RR-interval (s) -> heart_rate (bpm) with physiology bounds check."""
    if not math.isfinite(rr_interval_s) or rr_interval_s <= 0.0:
        return None
    hr = 60.0 / rr_interval_s
    lo, hi = _load_heart_rate_bounds(population_scope)
    if hr < lo or hr > hi:
        return None
    return hr


def derive_qsofa_altered_mentation_from_gcs(
    *,
    gcs_outcome: str,
    gcs_answer: float | int | None,
    gcs_bounds_max: float | None,
    gcs_flag_codes: Sequence[str],
    patient_note: str | None = None,
    age_profile: str | None = None,
    age_years: float | None = None,
) -> bool | None:
    """Derive qsofa.altered_mentation from GCS under strict airway/sedation safety guards."""
    if age_profile == "pediatric" or (age_years is not None and age_years < 18.0):
        return None
    flags_set = set(gcs_flag_codes)
    if "unassessable_airway_or_not_assessed" in flags_set:
        return None
    if any("sedat" in fc.lower() or "confounded_by" in fc.lower() for fc in flags_set):
        return None
    if has_sedation_marker(patient_note):
        return None

    if gcs_outcome == "ANSWERED" and gcs_answer is not None:
        val = float(gcs_answer)
        if val < 15.0:
            return True
        if val == 15.0:
            return False
        return None

    if gcs_outcome == "PARTIAL" and gcs_bounds_max is not None:
        if float(gcs_bounds_max) < 15.0:
            return True
        return None

    return None


def derive_bisap_sirs_from_sirs(
    *,
    sirs_outcome: str,
    sirs_answer: float | int | None,
    sirs_bounds_min: float | None,
    sirs_bounds_max: float | None,
    age_profile: str | None = None,
    age_years: float | None = None,
) -> bool | None:
    """Strict interval derivation for bisap.sirs_criteria_met from SIRS card."""
    if age_profile == "pediatric" or (age_years is not None and age_years < 18.0):
        return None
    if sirs_outcome == "ANSWERED" and sirs_answer is not None:
        return float(sirs_answer) >= 2.0
    if sirs_outcome == "PARTIAL" and sirs_bounds_min is not None and sirs_bounds_max is not None:
        if float(sirs_bounds_min) >= 2.0:
            return True
        if float(sirs_bounds_max) < 2.0:
            return False
    return None


@dataclass(frozen=True, slots=True)
class AncDerivationResult:
    """Result of pure hematologic ANC derivation (prepared for PR #55 anc calculator)."""

    status: Literal["ANSWERED", "PARTIAL"]
    anc_10e9_l: float | None
    formula_used: str
    missing_bands: bool = False
    warning: str | None = None


def compute_anc_from_wbc_and_neutrophils(
    *,
    wbc_10e9_l: float,
    segmented_pct: float | None = None,
    bands_pct: float | None = None,
    total_neutrophils_pct: float | None = None,
    patient_note: str | None = None,
) -> AncDerivationResult:
    """Compute Absolute Neutrophil Count (10^9/L) fail-closed with bands% detection.

    Formula: ``WBC * (segmented_% + bands_%) / 100`` (or ``WBC * total_neutrophils_% / 100``).
    If ``segmented_pct`` is supplied without ``bands_pct`` while ``patient_note`` mentions
    bands (``bands`` / ``stabs`` / ``паличкоядерні`` / ``палочкоядерные`` / ``п/я``),
    returns ``PARTIAL`` fail-closed instead of silently dropping immature neutrophils.
    """
    if not math.isfinite(wbc_10e9_l) or wbc_10e9_l < 0.0:
        raise ValueError(f"wbc_10e9_l must be finite and >= 0, got {wbc_10e9_l!r}")

    for label, pct in (
        ("segmented_pct", segmented_pct),
        ("bands_pct", bands_pct),
        ("total_neutrophils_pct", total_neutrophils_pct),
    ):
        if pct is not None and (not math.isfinite(pct) or pct < 0.0 or pct > 100.0):
            raise ValueError(f"{label} must be in [0, 100], got {pct!r}")

    if total_neutrophils_pct is not None:
        return AncDerivationResult(
            status="ANSWERED",
            anc_10e9_l=round(wbc_10e9_l * (total_neutrophils_pct / 100.0), 4),
            formula_used="wbc * total_neutrophils_pct / 100",
        )

    if segmented_pct is None:
        return AncDerivationResult(
            status="PARTIAL",
            anc_10e9_l=None,
            formula_used="incomplete",
            warning="Neither total_neutrophils_pct nor segmented_pct was provided.",
        )

    if bands_pct is not None:
        if segmented_pct + bands_pct > 100.0:
            raise ValueError(
                f"segmented_pct ({segmented_pct}) + bands_pct ({bands_pct}) exceeds 100%."
            )
        return AncDerivationResult(
            status="ANSWERED",
            anc_10e9_l=round(wbc_10e9_l * ((segmented_pct + bands_pct) / 100.0), 4),
            formula_used="wbc * (segmented_pct + bands_pct) / 100",
        )

    if patient_note and _BANDS_MENTION_RE.search(patient_note) is not None:
        return AncDerivationResult(
            status="PARTIAL",
            anc_10e9_l=None,
            formula_used="wbc * (segmented_pct + bands_pct) / 100",
            missing_bands=True,
            warning=(
                "Patient note mentions band neutrophils (bands/п/я), but bands_pct was not "
                "extracted; returning PARTIAL fail-closed rather than omitting bands."
            ),
        )

    return AncDerivationResult(
        status="ANSWERED",
        anc_10e9_l=round(wbc_10e9_l * (segmented_pct / 100.0), 4),
        formula_used="wbc * segmented_pct / 100",
    )


def downstream_dependents(
    output_key: str,
    rules: Sequence[DerivationRule] = DERIVATION_RULES,
) -> list[str]:
    """Return sorted transitive downstream output keys that depend on ``output_key``."""
    visited: set[str] = set()
    frontier = [output_key]
    while frontier:
        cur = frontier.pop()
        for rule in rules:
            if cur in rule.inputs and rule.output not in visited:
                visited.add(rule.output)
                frontier.append(rule.output)
    return sorted(visited)


def resolve_derivation_rules_metadata() -> list[dict[str, Any]]:
    """Return JSON-serializable metadata summary of all registered derivation rules."""
    return [
        {
            "rule_id": r.rule_id,
            "rule_version": r.rule_version,
            "inputs": list(r.inputs),
            "output": r.output,
            "population_scope": r.population_scope,
        }
        for r in DERIVATION_RULES
    ]
