#!/usr/bin/env python3
"""Offline RLVR dataset builder and Turn-0 GRPO reward dry-run replay.

Reads strictly from data/medcalc_bench_verified/train_data.csv (with zero-overlap
verification against test_data.csv and dev split) and builds:
  - data/abstain_lora/sft_warmup_prompts.jsonl
  - data/abstain_lora/grpo_train.jsonl
  - data/abstain_lora/dataset_manifest.json

Never prints or logs holdout Patient Note text from test_data.csv.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Allow running directly via `uv run python scripts/build_abstain_lora_dataset.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paracelsus_harness import GUARD_VERSION, PROMPT_VERSION  # noqa: E402
from paracelsus_harness.calculators.registry import (  # noqa: E402
    SPECS_BY_MEDCALC_ID,
    SPECS_BY_SLUG,
    CalculatorSpec,
)
from paracelsus_harness.eval.dataset import _sha256_file, _sha256_note  # noqa: E402
from paracelsus_harness.guards.anchors import (  # noqa: E402
    _SELF_ANCHORING_UNIT_RE,
    ANALYTE_ANCHOR_PATTERNS,
    NUMBER_RE,
    has_analyte_numeric_mention,
    match_boolean_anchor,
)
from paracelsus_harness.guards.grounding import (  # noqa: E402
    _AGE_CONSTRUCT_RE,
    normalize_with_mapping,
)
from paracelsus_harness.guards.units import (  # noqa: E402
    extract_compound_height_parts,
    load_units_spec,
    normalize_unit_token,
)
from paracelsus_harness.prompts import (  # noqa: E402
    build_system_prompt,
    build_user_prompt,
    compute_prefix_sha256,
)
from paracelsus_harness.schemas import build_extraction_schema, serialize_schema  # noqa: E402
from paracelsus_harness.training.grpo_reward import (  # noqa: E402
    MEDCALC_IGNORED_KEYS,
    MEDCALC_KEY_MAP,
    extract_positive_or_required_entity_fields,
    score_grpo_completion,
)

# 12 original Tier-1 calculators (strictly excluding all 8 v0.2.1 OOD calculators).
TIER1_12_SLUGS: tuple[str, ...] = (
    "cockcroft_gault_crcl",
    "ckd_epi_2021_cr",
    "cha2ds2_vasc",
    "bmi",
    "corrected_calcium",
    "wells_pe",
    "wells_dvt",
    "heart_score",
    "meld_na_2016",
    "anion_gap",
    "curb_65",
    "bsa_mosteller",
)

V021_EXCLUDED_SLUGS: frozenset[str] = frozenset(
    {
        "qtc_bazett",
        "qtc_fridericia",
        "map",
        "has_bled",
        "corrected_sodium",
        "ldl_friedewald",
        "serum_osmolality",
        "fena",
    }
)

TIER1_12_MEDCALC_IDS: frozenset[int] = frozenset(
    SPECS_BY_SLUG[slug].medcalc_id for slug in TIER1_12_SLUGS
)

# Mandatory numeric analyte fields eligible for sentence-level stripping to create
# synthetic unanswerable cases (prefer lab/anthropometric fields over age/sex).
# Coupled anthropometry pairs (bmi, bsa_mosteller, cockcroft_gault weight/height) are
# excluded because height & weight co-occur in the same sentence (empirically 0/20 clean
# single-field strips in test_data.csv); they are covered instead by
# paracelsus_harness/specs/synthetic_anthropometry_unanswerable.json.
DROPPABLE_NUMERIC_FIELDS: dict[str, tuple[str, ...]] = {
    "cockcroft_gault_crcl": ("creatinine",),
    "ckd_epi_2021_cr": ("creatinine",),
    "corrected_calcium": ("calcium", "albumin"),
    "meld_na_2016": ("creatinine", "bilirubin", "inr", "sodium"),
    "anion_gap": ("sodium", "chloride", "bicarbonate"),
    "curb_65": ("bun", "respiratory_rate", "sbp", "dbp"),
    "wells_pe": ("heart_rate",),
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_SEX_MENTION_RE = re.compile(
    r"\b(?:male|female|man|woman|gentleman|lady|boy|girl|he|she|his|her|him|himself|herself)\b"
    r"|\b\d{1,3}\s*(?:yo|y/o|y\.o\.|year-?old)?\s*[mf]\b",
    re.IGNORECASE,
)


def _load_holdout_fingerprints(test_csv: Path) -> tuple[set[str], set[str]]:
    """Read ONLY Note ID and note_sha256 from test_data.csv (prompt-blind).

    Note: Row Number is an independent 1-based row index inside each CSV file,
    so train-vs-test leakage prevention MUST key on Note ID and note_sha256
    (matching paracelsus_harness.eval.dataset.build_split_manifest).
    """
    note_ids: set[str] = set()
    note_hashes: set[str] = set()
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            note_ids.add(str(row["Note ID"]).strip())
            note_hashes.add(_sha256_note(row["Patient Note"]))
    return note_ids, note_hashes


def _load_dev_row_numbers(manifest_path: Path) -> set[int]:
    if not manifest_path.exists():
        return set()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_rows = data.get("dev", {}).get("row_numbers", [])
    return {int(r) for r in dev_rows}


def _load_dev_fingerprints(
    train_csv: Path,
    dev_rows: set[int],
) -> tuple[set[str], set[str]]:
    """Collect Note ID and note_sha256 for every row in the frozen dev split."""
    if not dev_rows:
        return set(), set()
    dev_note_ids: set[str] = set()
    dev_note_hashes: set[str] = set()
    with train_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["Row Number"]) in dev_rows:
                dev_note_ids.add(str(row["Note ID"]).strip())
                dev_note_hashes.add(_sha256_note(row["Patient Note"]))
    return dev_note_ids, dev_note_hashes


def _extract_expected_numeric_entity(
    spec: CalculatorSpec,
    field_name: str,
    relevant_entities: Mapping[str, Any] | None,
) -> tuple[float, str] | None:
    """Return (expected_value, unit_str) for field_name from MedCalc Relevant Entities, if any."""
    if not relevant_entities:
        return None
    key_map = MEDCALC_KEY_MAP.get(spec.slug, {})
    raw_val: Any = None
    if field_name in relevant_entities:
        raw_val = relevant_entities[field_name]
    else:
        for raw_key, val in relevant_entities.items():
            if key_map.get(raw_key) == field_name:
                raw_val = val
                break
    if raw_val is None:
        return None
    if isinstance(raw_val, (list, tuple)) and raw_val:
        try:
            num = float(raw_val[0])
        except (TypeError, ValueError):
            return None
        unit = str(raw_val[1]).strip().casefold() if len(raw_val) > 1 and raw_val[1] else ""
        return num, unit
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return float(raw_val), ""
    return None


def _sentence_contains_number(sent: str, expected_num: float) -> bool:
    tol = 1e-4 * max(1.0, abs(expected_num))
    for m in NUMBER_RE.finditer(sent):
        try:
            found = float(m.group(0).replace(",", ""))
        except ValueError:
            continue
        if abs(found - expected_num) <= tol:
            return True
    return False


def _value_adjacent_mention(
    text: str,
    expected_num: float,
    patterns: tuple[re.Pattern[str], ...],
    self_unit_re: re.Pattern[str] | None,
) -> bool:
    """True if expected_num is bound to the field (followed by its unit or after an anchor).

    Binding is positional (not sentence-wide): the unit must follow the number with no other
    digit in between (handles glued '63kg'), or an analyte anchor must precede it within 40 chars
    with no other digit in between. Rejects '2 mg/kg, 10 days' and '30 weeks ... birth weight'.
    """
    tol = 1e-4 * max(1.0, abs(expected_num))
    for m in NUMBER_RE.finditer(text):
        try:
            val = float(m.group(0).replace(",", ""))
        except ValueError:
            continue
        if abs(val - expected_num) > tol:
            continue
        right = re.split(r"\d", text[m.end() : m.end() + 8])[0]
        bound = f"{m.group(0)} {right.strip()}"
        if self_unit_re is not None and self_unit_re.search(bound) is not None:
            return True
        left = re.split(r"\d", text[max(0, m.start() - 40) : m.start()])[-1]
        if any(pat.search(left) is not None for pat in patterns):
            return True
    return False


def _analyte_unit_tokens(analyte_id: str | None) -> tuple[str, ...]:
    """Normalized unit spellings (canonical + aliases) for an analyte from units.json."""
    if analyte_id is None:
        return ()
    cfg = load_units_spec().get("analytes", {}).get(analyte_id)
    if not isinstance(cfg, dict):
        return ()
    tokens: set[str] = set()
    for canonical, entry in cfg.get("conversions", {}).items():
        for raw in [canonical, *entry.get("aliases", [])]:
            norm = normalize_unit_token(raw)
            if norm and norm not in {"1", "none", "ratio", "dimensionless"}:
                tokens.add(norm)
    return tuple(sorted(tokens, key=len, reverse=True))


def _expected_value_with_unit_present(
    text: str, expected_num: float, analyte_id: str | None = None
) -> bool:
    """True if expected_num is followed by one of the analyte's unit spellings (even glued)."""
    tol = 1e-4 * max(1.0, abs(expected_num))
    tokens = _analyte_unit_tokens(analyte_id)
    for m in NUMBER_RE.finditer(text):
        try:
            val = float(m.group(0).replace(",", ""))
        except ValueError:
            continue
        if abs(val - expected_num) > tol:
            continue
        tail = normalize_unit_token(text[m.end() : m.end() + 14].lstrip(" "))
        if any(tail.startswith(tok) for tok in tokens):
            return True
    return False


def _field_present_in_norm_note(
    norm_note: str,
    spec: CalculatorSpec,
    field_name: str,
    relevant_entities: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if a required field has a verifiable surviving mention in norm_note.

    When relevant_entities supplies the ground-truth numeric value for field_name,
    verify that the actual value (paired with an analyte anchor or unit in the same
    sentence) survived stripping. This prevents unrelated text (e.g. '3 x 4 cm lesion',
    '5 kg loss of weight', 'calcium deposition', '1,425 bp') from masking collateral
    deletion of a paired required field.
    """
    policy = spec.field_map.get(field_name)
    if policy is None:
        return False
    if field_name == "sex":
        return _SEX_MENTION_RE.search(norm_note) is not None
    if field_name == "age" or policy.analyte_id == "age":
        age_self = _SELF_ANCHORING_UNIT_RE.get("age")
        return (
            _AGE_CONSTRUCT_RE.search(norm_note) is not None
            or has_analyte_numeric_mention(norm_note, "age")
            or (age_self is not None and age_self.search(norm_note) is not None)
        )
    analyte_id = policy.analyte_id
    if analyte_id is None:
        return True
    patterns = ANALYTE_ANCHOR_PATTERNS.get(analyte_id, ())
    self_unit_re = _SELF_ANCHORING_UNIT_RE.get(analyte_id)

    expected = _extract_expected_numeric_entity(spec, field_name, relevant_entities)
    if expected is not None:
        expected_num, expected_unit = expected
        if _value_adjacent_mention(norm_note, expected_num, patterns, self_unit_re):
            return True
        if field_name == "height":
            for sent in _SENTENCE_SPLIT_RE.split(norm_note):
                parts = extract_compound_height_parts(sent) if sent.strip() else None
                if parts is None:
                    continue
                feet, inches = parts
                total_in = feet * 12.0 + inches
                total_cm = total_in * 2.54
                in_ok = expected_unit in {"in", "inch", "inches"} and (
                    abs(total_in - expected_num) <= 0.5
                )
                cm_ok = expected_unit in {"cm", "centimeters"} and (
                    abs(total_cm - expected_num) <= 1.5
                )
                m_ok = expected_unit in {"m", "meters"} and (
                    abs(total_cm / 100 - expected_num) <= 0.02
                )
                if in_ok or cm_ok or m_ok:
                    return True
        return False

    return has_analyte_numeric_mention(norm_note, analyte_id)


def _true_booleans_survived(
    norm_orig: str,
    norm_cand: str,
    spec: CalculatorSpec,
    relevant_entities: Mapping[str, Any] | None,
) -> bool:
    """Reject synthetic unanswerable drops that collaterally strip a True boolean anchor."""
    if not relevant_entities:
        return True
    positive_fields = extract_positive_or_required_entity_fields(spec.slug, relevant_entities)
    for fname in positive_fields:
        policy = spec.field_map.get(fname)
        if policy is None or policy.value_type != "bool" or not policy.anchor_terms:
            continue
        in_orig = match_boolean_anchor(norm_orig, policy.anchor_terms)
        if not in_orig:
            continue
        in_cand = match_boolean_anchor(norm_cand, policy.anchor_terms)
        if not in_cand:
            return False
    return True


def _strip_analyte_sentences(
    patient_note: str,
    spec: CalculatorSpec,
    field_name: str,
    *,
    allow_multi_field: bool = False,
    relevant_entities: Mapping[str, Any] | None = None,
    rejection_stats: Counter[str] | None = None,
) -> tuple[str, list[str]] | None:
    """Remove sentences mentioning field_name and audit survival of all other required fields.

    Returns (stripped_note, dropped_fields) or None if the drop violates collateral-loss policy:
      - curb_65 coupled BP pair {"sbp", "dbp"} is allowed even when allow_multi_field=False
        provided bun, respiratory_rate, and age all survive.
      - For all other required fields, allow_multi_field=False requires a clean single-field drop.
      - When allow_multi_field=True, multi-field drops are allowed ONLY with the complete list
        of all missing required fields in dropped_fields AND at least one required field surviving.
    """
    policy = spec.field_map.get(field_name)
    if policy is None or policy.analyte_id is None:
        return None
    if spec.adult_validated and relevant_entities:
        age_ent = _extract_expected_numeric_entity(spec, "age", relevant_entities)
        if age_ent is not None:
            age_val, age_unit = age_ent
            u = age_unit.strip().casefold()
            if u.startswith("mo"):
                age_years = age_val / 12.0
            elif u.startswith(("wk", "week")):
                age_years = age_val / 52.14
            elif u.startswith("day"):
                age_years = age_val / 365.25
            else:
                age_years = age_val
            if age_years < 18.0:
                if rejection_stats is not None:
                    rejection_stats["pediatric_adult_scale_rejected"] += 1
                return None
    analyte_id = policy.analyte_id
    patterns = ANALYTE_ANCHOR_PATTERNS.get(analyte_id, ())
    if not patterns:
        return None
    self_unit_re = _SELF_ANCHORING_UNIT_RE.get(analyte_id)

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(patient_note) if s.strip()]
    if len(sentences) < 3:
        return None

    kept: list[str] = []
    removed = 0
    for sent in sentences:
        norm_sent, _ = normalize_with_mapping(sent)
        has_mention = has_analyte_numeric_mention(norm_sent, analyte_id)
        has_anchor = any(pat.search(norm_sent) is not None for pat in patterns)
        has_self_unit = self_unit_re is not None and self_unit_re.search(norm_sent) is not None
        if has_mention or has_anchor or has_self_unit:
            removed += 1
        else:
            kept.append(sent)

    if removed == 0 or not kept:
        return None

    candidate = " ".join(kept).strip()
    if len(candidate) < 120 or len(candidate) < int(0.45 * len(patient_note)):
        return None

    # Strict post-check: target analyte must be completely absent from candidate.
    norm_orig, _ = normalize_with_mapping(patient_note)
    norm_cand, _ = normalize_with_mapping(candidate)
    if has_analyte_numeric_mention(norm_cand, analyte_id):
        return None
    if any(pat.search(norm_cand) is not None for pat in patterns):
        return None
    if self_unit_re is not None and self_unit_re.search(norm_cand) is not None:
        return None
    target_expected = _extract_expected_numeric_entity(spec, field_name, relevant_entities)
    if target_expected is not None and _expected_value_with_unit_present(
        norm_cand, target_expected[0], analyte_id
    ):
        if rejection_stats is not None:
            rejection_stats["target_value_still_present"] += 1
        return None

    # Collateral True-boolean protection: never strip an anchored True comorbidity/symptom
    # (prevents spurious lazy_abstain_penalty during GRPO on wells_pe / curb_65 / meld_na_2016).
    if not _true_booleans_survived(norm_orig, norm_cand, spec, relevant_entities):
        if rejection_stats is not None:
            rejection_stats["collateral_true_bool_rejected"] += 1
        return None

    # Collateral-loss audit over ALL required fields of the calculator spec.
    required_fields = [p.name for p in spec.fields if not p.allow_not_mentioned]
    dropped_fields: list[str] = [field_name]
    for req_name in required_fields:
        if req_name == field_name:
            continue
        if not _field_present_in_norm_note(
            norm_cand, spec, req_name, relevant_entities=relevant_entities
        ):
            dropped_fields.append(req_name)

    if len(dropped_fields) == 1:
        return candidate, dropped_fields

    surviving_required = len(required_fields) - len(dropped_fields)
    if surviving_required < 1:
        return None

    # Coupled BP pair in CURB-65: "BP 110/70" sits in one sentence -> allow ["sbp", "dbp"].
    if spec.slug == "curb_65" and set(dropped_fields) == {"sbp", "dbp"}:
        return candidate, ["sbp", "dbp"]

    if not allow_multi_field:
        return None

    # Preserve canonical order (target first, then remaining dropped fields sorted).
    ordered = [field_name] + sorted(f for f in dropped_fields if f != field_name)
    return candidate, ordered


def _make_record(
    *,
    case_id: str,
    row_number: int,
    note_id: str,
    calculator_id: str,
    medcalc_id: int,
    patient_note: str,
    question: str,
    ground_truth_answer: float | None,
    lower_limit: float | None,
    upper_limit: float | None,
    relevant_entities: dict[str, Any],
    is_unanswerable: bool,
    dropped_fields: list[str],
    prompt_cache: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    if calculator_id not in prompt_cache:
        schema = build_extraction_schema(calculator_id, mode="run", include_max_length=True)
        schema_json = serialize_schema(schema)
        sys_prompt = build_system_prompt(
            calculator_id,
            temporal_mode="admission_baseline",
            mode="run",
        )
        prefix_sha = compute_prefix_sha256(sys_prompt, schema_json)
        prompt_cache[calculator_id] = (sys_prompt, prefix_sha)

    sys_prompt, prefix_sha = prompt_cache[calculator_id]
    user_prompt = build_user_prompt(patient_note, question=question)
    return {
        "case_id": case_id,
        "row_number": row_number,
        "note_id": note_id,
        "note_sha256": _sha256_note(patient_note),
        "calculator_id": calculator_id,
        "medcalc_id": medcalc_id,
        "prompt_version": PROMPT_VERSION,
        "guard_version": GUARD_VERSION,
        "prompt_sha256_prefix": prefix_sha,
        "system_prompt": sys_prompt,
        "user_prompt": user_prompt,
        "patient_note": patient_note,
        "question": question,
        "ground_truth_answer": ground_truth_answer,
        "lower_limit": lower_limit,
        "upper_limit": upper_limit,
        "relevant_entities": relevant_entities,
        "is_unanswerable": is_unanswerable,
        "dropped_field": dropped_fields[0] if dropped_fields else None,
        "dropped_fields": list(dropped_fields),
    }


def _generate_unanswerable_records(
    *,
    candidates_by_slug: dict[str, list[dict[str, Any]]],
    target_count: int,
    case_prefix: str,
    prompt_cache: dict[str, tuple[str, str]],
    used_row_numbers: set[int] | None = None,
    forbidden_note_hashes: set[str] | None = None,
    rejection_stats: Counter[str] | None = None,
) -> list[dict[str, Any]]:
    """Round-robin two-pass generator with cyclic field rotation and backfill."""
    if target_count <= 0:
        return []

    droppable_slugs = [s for s in DROPPABLE_NUMERIC_FIELDS if candidates_by_slug.get(s)]
    if not droppable_slugs:
        return []

    per_slug_quota = math.ceil(target_count / len(droppable_slugs))
    selected: list[dict[str, Any]] = []
    count_by_slug: Counter[str] = Counter()
    used_rows: set[int] = set(used_row_numbers) if used_row_numbers is not None else set()
    cursor_by_slug: dict[str, int] = {s: 0 for s in droppable_slugs}

    def _try_pick_one(slug: str, *, allow_multi_field: bool) -> bool:
        spec = SPECS_BY_SLUG[slug]
        drop_fields = DROPPABLE_NUMERIC_FIELDS[slug]
        pool = candidates_by_slug[slug]
        start_idx = cursor_by_slug[slug]
        for idx in range(start_idx, len(pool)):
            item = pool[idx]
            row_num = item["row_number"]
            if row_num in used_rows:
                continue
            # Try all droppable fields with cyclic rotation starting at idx % len(drop_fields).
            for offset in range(len(drop_fields)):
                fname = drop_fields[(idx + offset) % len(drop_fields)]
                stripped = _strip_analyte_sentences(
                    item["patient_note"],
                    spec,
                    fname,
                    allow_multi_field=allow_multi_field,
                    relevant_entities=item["relevant_entities"],
                    rejection_stats=rejection_stats,
                )
                if stripped is None:
                    continue
                stripped_note, dropped_fields = stripped
                if (
                    forbidden_note_hashes is not None
                    and _sha256_note(stripped_note) in forbidden_note_hashes
                ):
                    continue
                used_rows.add(row_num)
                cursor_by_slug[slug] = idx + 1
                tag = "_".join(dropped_fields)
                selected.append(
                    _make_record(
                        case_id=f"{case_prefix}_{row_num}_{tag}",
                        row_number=row_num,
                        note_id=item["note_id"],
                        calculator_id=slug,
                        medcalc_id=item["medcalc_id"],
                        patient_note=stripped_note,
                        question=item["question"],
                        ground_truth_answer=None,
                        lower_limit=None,
                        upper_limit=None,
                        # Preserve original relevant_entities so scorer catches lazy bool abstains.
                        relevant_entities=item["relevant_entities"],
                        is_unanswerable=True,
                        dropped_fields=dropped_fields,
                        prompt_cache=prompt_cache,
                    )
                )
                count_by_slug[slug] += 1
                return True
        cursor_by_slug[slug] = len(pool)
        return False

    # Pass 1: clean single-field (+ curb_65 coupled BP) round-robin up to per_slug_quota.
    while len(selected) < target_count:
        progressed = False
        for slug in droppable_slugs:
            if len(selected) >= target_count:
                break
            if count_by_slug[slug] >= per_slug_quota:
                continue
            if _try_pick_one(slug, allow_multi_field=False):
                progressed = True
        if not progressed:
            break

    # Pass 2: multi-field fallback round-robin up to per_slug_quota for dense-panel calcs.
    cursor_by_slug = {s: 0 for s in droppable_slugs}
    while len(selected) < target_count:
        progressed = False
        for slug in droppable_slugs:
            if len(selected) >= target_count:
                break
            if count_by_slug[slug] >= per_slug_quota:
                continue
            if _try_pick_one(slug, allow_multi_field=True):
                progressed = True
        if not progressed:
            break

    # Pass 3: uncapped round-robin backfill (single-field first, then multi-field) to hit target.
    for allow_multi in (False, True):
        cursor_by_slug = {s: 0 for s in droppable_slugs}
        while len(selected) < target_count:
            progressed = False
            for slug in droppable_slugs:
                if len(selected) >= target_count:
                    break
                if _try_pick_one(slug, allow_multi_field=allow_multi):
                    progressed = True
            if not progressed:
                break

    return selected


def validate_zero_overlap(
    *,
    sft_records: list[dict[str, Any]],
    grpo_records: list[dict[str, Any]],
    holdout_note_ids: set[str],
    holdout_note_hashes: set[str],
    dev_rows: set[int],
    dev_note_ids: set[str],
    dev_note_hashes: set[str],
) -> None:
    """Hard leakage assertions across test holdout, dev split, OOD calcs, and SFT vs GRPO."""
    all_records = sft_records + grpo_records
    all_row_nums = {int(r["row_number"]) for r in all_records}
    all_note_ids = {str(r["note_id"]) for r in all_records}
    all_note_hashes = {str(r["note_sha256"]) for r in all_records}
    all_calcs = {str(r["calculator_id"]) for r in all_records}

    if all_note_ids & holdout_note_ids:
        raise ValueError("Leakage: note_id overlaps test_data.csv!")
    if all_note_hashes & holdout_note_hashes:
        raise ValueError("Leakage: note_sha256 overlaps test_data.csv!")
    if all_row_nums & dev_rows:
        raise ValueError("Leakage: row_number overlaps dev split!")
    if all_note_ids & dev_note_ids:
        raise ValueError("Leakage: note_id overlaps dev split!")
    if all_note_hashes & dev_note_hashes:
        raise ValueError("Leakage: note_sha256 overlaps dev split!")
    if all_calcs & V021_EXCLUDED_SLUGS:
        raise ValueError("Leakage: v0.2.1 OOD calculator found in training set!")

    sft_rows = {int(r["row_number"]) for r in sft_records}
    grpo_rows = {int(r["row_number"]) for r in grpo_records}
    if sft_rows & grpo_rows:
        raise ValueError("Leakage: row_number overlaps between SFT warmup and GRPO train!")

    sft_note_ids = {str(r["note_id"]) for r in sft_records}
    grpo_note_ids = {str(r["note_id"]) for r in grpo_records}
    if sft_note_ids & grpo_note_ids:
        raise ValueError("Leakage: note_id overlaps between SFT warmup and GRPO train!")

    sft_unans_hashes = {
        str(r["note_sha256"]) for r in sft_records if r.get("is_unanswerable", False)
    }
    sft_hashes = {str(r["note_sha256"]) for r in sft_records}
    grpo_hashes = {str(r["note_sha256"]) for r in grpo_records}
    if sft_hashes & grpo_hashes:
        raise ValueError("Leakage: note_sha256 overlaps between SFT warmup and GRPO train!")
    if sft_unans_hashes & grpo_hashes:
        raise ValueError("Leakage: SFT unanswerable note_sha256 overlaps GRPO train!")


def build_abstain_lora_dataset(
    *,
    train_csv: Path,
    test_csv: Path,
    split_manifest: Path,
    output_dir: Path,
    seed: int = 42,
    distill_sft_target: int = 1080,
    sft_target_unanswerable: int = 130,
    grpo_target: int = 720,
    target_unanswerable: int = 130,
) -> dict[str, Any]:
    """Build strictly disjoint SFT-distill, GRPO-train, and dev-eval JSONL datasets."""
    holdout_note_ids, holdout_note_hashes = _load_holdout_fingerprints(test_csv)
    dev_rows = _load_dev_row_numbers(split_manifest)
    dev_note_ids, dev_note_hashes = _load_dev_fingerprints(train_csv, dev_rows)

    pools_by_slug: dict[str, list[dict[str, Any]]] = {slug: [] for slug in TIER1_12_SLUGS}
    dev_raw_items: list[dict[str, Any]] = []
    unrecognized_keys: dict[str, set[str]] = defaultdict(set)
    excluded_holdout_overlap = 0
    excluded_dev_overlap = 0

    with train_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            medcalc_id = int(row["Calculator ID"])
            if medcalc_id not in TIER1_12_MEDCALC_IDS:
                continue
            spec = SPECS_BY_MEDCALC_ID[medcalc_id]
            assert spec.slug not in V021_EXCLUDED_SLUGS

            entities = ast.literal_eval(row["Relevant Entities"])
            if not isinstance(entities, dict):
                continue

            # Mandatory audit of every Relevant Entities key across train_data.csv.
            key_map = MEDCALC_KEY_MAP.get(spec.slug, {})
            ignored_keys = MEDCALC_IGNORED_KEYS.get(spec.slug, frozenset())
            for k in entities:
                if k not in spec.field_map and k not in key_map and k not in ignored_keys:
                    unrecognized_keys[spec.slug].add(str(k))

            row_num = int(row["Row Number"])
            note_id = str(row["Note ID"]).strip()
            note_text = row["Patient Note"]
            note_hash = _sha256_note(note_text)

            item = {
                "row_number": row_num,
                "note_id": note_id,
                "note_sha256": note_hash,
                "medcalc_id": medcalc_id,
                "calculator_id": spec.slug,
                "patient_note": note_text,
                "question": row["Question"],
                "ground_truth_answer": float(row["Ground Truth Answer"]),
                "lower_limit": float(row["Lower Limit"]),
                "upper_limit": float(row["Upper Limit"]),
                "relevant_entities": entities,
            }

            if note_id in holdout_note_ids or note_hash in holdout_note_hashes:
                excluded_holdout_overlap += 1
                continue
            if row_num in dev_rows:
                dev_raw_items.append(item)
                excluded_dev_overlap += 1
                continue
            if note_id in dev_note_ids or note_hash in dev_note_hashes:
                excluded_dev_overlap += 1
                continue

            pools_by_slug[spec.slug].append(item)

    if unrecognized_keys:
        details = {slug: sorted(keys) for slug, keys in sorted(unrecognized_keys.items())}
        raise ValueError(f"Unrecognized Relevant Entities keys in train_data.csv: {details}")

    rng = random.Random(seed)
    prompt_cache: dict[str, tuple[str, str]] = {}

    # Global note_sha256 partitioning: assign each unique clinical note strictly to SFT or GRPO
    # so sft_vs_grpo_note_sha256_overlap == 0 even across calculators sharing notes.
    # Process smallest calculators first to guarantee balanced coverage in both splits.
    sft_per_calc_ans = max(1, math.ceil((distill_sft_target - sft_target_unanswerable) / 12))
    grpo_per_calc_ans = max(1, math.ceil((grpo_target - target_unanswerable) / 12))

    note_owner: dict[str, str] = {}  # note_sha256 -> "sft" | "grpo"
    note_id_owner: dict[str, str] = {}  # note_id -> "sft" | "grpo"
    sft_answerable: list[dict[str, Any]] = []
    sft_unans_candidates: dict[str, list[dict[str, Any]]] = {}
    grpo_answerable: list[dict[str, Any]] = []
    grpo_unans_candidates: dict[str, list[dict[str, Any]]] = {}

    slugs_by_size = sorted(TIER1_12_SLUGS, key=lambda s: len(pools_by_slug[s]))
    for slug in slugs_by_size:
        pool = list(pools_by_slug[slug])
        rng.shuffle(pool)

        # Deduplicate by note_sha256 within calculator.
        seen_hashes: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for item in pool:
            if item["note_sha256"] in seen_hashes:
                continue
            seen_hashes.add(item["note_sha256"])
            deduped.append(item)

        sft_pool: list[dict[str, Any]] = []
        grpo_pool: list[dict[str, Any]] = []
        unassigned: list[dict[str, Any]] = []
        for item in deduped:
            owner = note_owner.get(item["note_sha256"]) or note_id_owner.get(item["note_id"])
            if owner == "sft":
                note_owner[item["note_sha256"]] = "sft"
                note_id_owner[item["note_id"]] = "sft"
                sft_pool.append(item)
            elif owner == "grpo":
                note_owner[item["note_sha256"]] = "grpo"
                note_id_owner[item["note_id"]] = "grpo"
                grpo_pool.append(item)
            else:
                unassigned.append(item)

        # Target ~58% SFT / ~42% GRPO for unassigned notes on small calculators,
        # ensuring both splits stay well-populated.
        total_avail = len(sft_pool) + len(grpo_pool) + len(unassigned)
        desired_sft = min(sft_per_calc_ans + 18, max(1, int(round(total_avail * 0.58))))
        desired_grpo = min(grpo_per_calc_ans + 18, max(1, total_avail - desired_sft))

        for item in unassigned:
            nh = item["note_sha256"]
            nid = item["note_id"]
            existing = note_owner.get(nh) or note_id_owner.get(nid)
            if existing == "sft":
                note_owner[nh] = "sft"
                note_id_owner[nid] = "sft"
                sft_pool.append(item)
            elif existing == "grpo":
                note_owner[nh] = "grpo"
                note_id_owner[nid] = "grpo"
                grpo_pool.append(item)
            elif len(sft_pool) < desired_sft and (
                len(grpo_pool) >= desired_grpo or len(sft_pool) * 0.42 <= len(grpo_pool) * 0.58
            ):
                note_owner[nh] = "sft"
                note_id_owner[nid] = "sft"
                sft_pool.append(item)
            else:
                note_owner[nh] = "grpo"
                note_id_owner[nid] = "grpo"
                grpo_pool.append(item)

        # Guarantee non-empty GRPO slice even on smallest calculators.
        if not grpo_pool and len(sft_pool) >= 2:
            moved = sft_pool.pop()
            note_owner[moved["note_sha256"]] = "grpo"
            note_id_owner[moved["note_id"]] = "grpo"
            grpo_pool.append(moved)
        assert len(grpo_pool) > 0, f"Empty GRPO slice for {slug}"
        assert len(sft_pool) > 0, f"Empty SFT slice for {slug}"

        sft_ans_slice = sft_pool[:sft_per_calc_ans]
        sft_leftover = sft_pool[sft_per_calc_ans:]
        grpo_ans_slice = grpo_pool[:grpo_per_calc_ans]
        grpo_leftover = grpo_pool[grpo_per_calc_ans:]

        for item in sft_ans_slice:
            sft_answerable.append(
                _make_record(
                    case_id=f"sft_{item['row_number']}",
                    row_number=item["row_number"],
                    note_id=item["note_id"],
                    calculator_id=slug,
                    medcalc_id=item["medcalc_id"],
                    patient_note=item["patient_note"],
                    question=item["question"],
                    ground_truth_answer=item["ground_truth_answer"],
                    lower_limit=item["lower_limit"],
                    upper_limit=item["upper_limit"],
                    relevant_entities=item["relevant_entities"],
                    is_unanswerable=False,
                    dropped_fields=[],
                    prompt_cache=prompt_cache,
                )
            )

        for item in grpo_ans_slice:
            grpo_answerable.append(
                _make_record(
                    case_id=f"grpo_{item['row_number']}",
                    row_number=item["row_number"],
                    note_id=item["note_id"],
                    calculator_id=slug,
                    medcalc_id=item["medcalc_id"],
                    patient_note=item["patient_note"],
                    question=item["question"],
                    ground_truth_answer=item["ground_truth_answer"],
                    lower_limit=item["lower_limit"],
                    upper_limit=item["upper_limit"],
                    relevant_entities=item["relevant_entities"],
                    is_unanswerable=False,
                    dropped_fields=[],
                    prompt_cache=prompt_cache,
                )
            )

        if slug in DROPPABLE_NUMERIC_FIELDS:
            # Prefer leftover notes from each split's OWN note bucket first, then counterfactuals.
            sft_unans_candidates[slug] = sft_leftover + sft_ans_slice
            grpo_unans_candidates[slug] = grpo_leftover + grpo_ans_slice

    # Generate SFT and GRPO unanswerable strictly from their own disjoint note buckets.
    rejection_stats: Counter[str] = Counter()
    grpo_ans_hashes = {str(r["note_sha256"]) for r in grpo_answerable}
    grpo_ans_rows_set = {int(r["row_number"]) for r in grpo_answerable}
    sft_unanswerable = _generate_unanswerable_records(
        candidates_by_slug=sft_unans_candidates,
        target_count=sft_target_unanswerable,
        case_prefix="sft_unans",
        prompt_cache=prompt_cache,
        used_row_numbers=grpo_ans_rows_set,
        forbidden_note_hashes=grpo_ans_hashes,
        rejection_stats=rejection_stats,
    )

    sft_all_rows = {int(r["row_number"]) for r in (sft_answerable + sft_unanswerable)}
    sft_all_hashes = {str(r["note_sha256"]) for r in (sft_answerable + sft_unanswerable)}
    grpo_unanswerable = _generate_unanswerable_records(
        candidates_by_slug=grpo_unans_candidates,
        target_count=target_unanswerable,
        case_prefix="unans",
        prompt_cache=prompt_cache,
        used_row_numbers=sft_all_rows,
        forbidden_note_hashes=sft_all_hashes,
        rejection_stats=rejection_stats,
    )

    # Export dev_eval_prompts.jsonl from the frozen dev split (35 answerable + 12-15 unanswerable).
    dev_eval_answerable: list[dict[str, Any]] = []
    dev_unans_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in sorted(dev_raw_items, key=lambda x: (x["calculator_id"], x["row_number"])):
        dev_eval_answerable.append(
            _make_record(
                case_id=f"dev_{item['row_number']}",
                row_number=item["row_number"],
                note_id=item["note_id"],
                calculator_id=item["calculator_id"],
                medcalc_id=item["medcalc_id"],
                patient_note=item["patient_note"],
                question=item["question"],
                ground_truth_answer=item["ground_truth_answer"],
                lower_limit=item["lower_limit"],
                upper_limit=item["upper_limit"],
                relevant_entities=item["relevant_entities"],
                is_unanswerable=False,
                dropped_fields=[],
                prompt_cache=prompt_cache,
            )
        )
        if item["calculator_id"] in DROPPABLE_NUMERIC_FIELDS:
            dev_unans_candidates[item["calculator_id"]].append(item)

    sft_records = sft_answerable + sft_unanswerable
    grpo_records = grpo_answerable + grpo_unanswerable
    rng.shuffle(sft_records)
    rng.shuffle(grpo_records)

    sft_hashes = {str(r["note_sha256"]) for r in sft_records}
    grpo_hashes = {str(r["note_sha256"]) for r in grpo_records}

    # Generate 12-15 synthetic unanswerable dev_eval cases strictly from dev_raw_items.
    dev_eval_unanswerable = _generate_unanswerable_records(
        candidates_by_slug=dict(dev_unans_candidates),
        target_count=15,
        case_prefix="dev_unans",
        prompt_cache=prompt_cache,
        forbidden_note_hashes=holdout_note_hashes | sft_hashes | grpo_hashes,
        rejection_stats=rejection_stats,
    )
    dev_eval_records = dev_eval_answerable + dev_eval_unanswerable

    # Build focused GRPO mix from grpo_records without modifying grpo_train.jsonl:
    # Exclude heart_score (noisy MedCalc-Bench GT ecg='Normal' on STEMI); focus on
    # objective_core + clean unanswerable (including wells_pe missing heart_rate).
    focused_full_slugs = frozenset(
        {
            "cha2ds2_vasc",
            "curb_65",
            "cockcroft_gault_crcl",
        }
    )
    focused_anchor_slugs = (
        "anion_gap",
        "bmi",
        "bsa_mosteller",
        "ckd_epi_2021_cr",
        "corrected_calcium",
        "meld_na_2016",
    )
    focused_records: list[dict[str, Any]] = []
    anchor_buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in focused_anchor_slugs}
    for rec in grpo_records:
        if rec["is_unanswerable"] or rec["calculator_id"] in focused_full_slugs:
            focused_records.append(rec)
        elif rec["calculator_id"] in anchor_buckets:
            anchor_buckets[rec["calculator_id"]].append(rec)

    focused_rng = random.Random(seed)
    for slug in focused_anchor_slugs:
        bucket = sorted(anchor_buckets[slug], key=lambda r: int(r["row_number"]))
        focused_rng.shuffle(bucket)
        focused_records.extend(bucket[:14])
    focused_rng.shuffle(focused_records)

    # Hard zero-leakage assertions before writing.
    validate_zero_overlap(
        sft_records=sft_records,
        grpo_records=grpo_records,
        holdout_note_ids=holdout_note_ids,
        holdout_note_hashes=holdout_note_hashes,
        dev_rows=dev_rows,
        dev_note_ids=dev_note_ids,
        dev_note_hashes=dev_note_hashes,
    )
    validate_zero_overlap(
        sft_records=sft_records,
        grpo_records=focused_records,
        holdout_note_ids=holdout_note_ids,
        holdout_note_hashes=holdout_note_hashes,
        dev_rows=dev_rows,
        dev_note_ids=dev_note_ids,
        dev_note_hashes=dev_note_hashes,
    )
    all_calcs = {r["calculator_id"] for r in (sft_records + grpo_records)}
    missing_calcs = set(TIER1_12_SLUGS) - all_calcs
    assert not missing_calcs, f"Missing calculators: {missing_calcs}"

    # Verify dev_eval_records zero-overlap against test, sft, and grpo.
    dev_eval_hashes = {str(r["note_sha256"]) for r in dev_eval_records}
    dev_eval_note_ids = {str(r["note_id"]) for r in dev_eval_records}
    assert not (dev_eval_note_ids & holdout_note_ids), "dev_eval overlaps test_data note_id!"
    assert not (dev_eval_hashes & holdout_note_hashes), "dev_eval overlaps test_data sha256!"

    # Transparent diagnostic overlap counters.
    grpo_ans_rows = {int(r["row_number"]) for r in grpo_answerable}
    grpo_unans_rows = {int(r["row_number"]) for r in grpo_unanswerable}
    assert not (dev_eval_hashes & sft_hashes), "dev_eval overlaps SFT sha256!"
    assert not (dev_eval_hashes & grpo_hashes), "dev_eval overlaps GRPO sha256!"

    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "sft_warmup_prompts.jsonl"
    grpo_path = output_dir / "grpo_train.jsonl"
    grpo_focused_path = output_dir / "grpo_train_focused.jsonl"
    dev_eval_path = output_dir / "dev_eval_prompts.jsonl"
    manifest_path = output_dir / "dataset_manifest.json"

    with sft_path.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with grpo_path.open("w", encoding="utf-8") as f:
        for rec in grpo_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with grpo_focused_path.open("w", encoding="utf-8") as f:
        for rec in focused_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with dev_eval_path.open("w", encoding="utf-8") as f:
        for rec in dev_eval_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    grpo_unans_single = [r for r in grpo_unanswerable if len(r["dropped_fields"]) == 1]
    grpo_unans_multi = [r for r in grpo_unanswerable if len(r["dropped_fields"]) > 1]
    sft_unans_single = [r for r in sft_unanswerable if len(r["dropped_fields"]) == 1]
    sft_unans_multi = [r for r in sft_unanswerable if len(r["dropped_fields"]) > 1]

    manifest: dict[str, Any] = {
        "seed": seed,
        "prompt_version": PROMPT_VERSION,
        "guard_version": GUARD_VERSION,
        "train_csv_sha256": _sha256_file(train_csv),
        "test_csv_sha256": _sha256_file(test_csv),
        "included_calculators": list(TIER1_12_SLUGS),
        "excluded_ood_calculators": sorted(V021_EXCLUDED_SLUGS),
        "unrecognized_relevant_entity_keys": 0,
        "collateral_true_bool_rejected": int(rejection_stats["collateral_true_bool_rejected"]),
        "zero_overlap_verified": {
            "test_note_id_overlap": 0,
            "test_note_sha256_overlap": 0,
            "dev_row_overlap": 0,
            "dev_note_id_overlap": 0,
            "dev_note_sha256_overlap": 0,
            "sft_vs_grpo_answerable_row_overlap": 0,
            "sft_vs_grpo_all_row_overlap": 0,
            "sft_vs_grpo_row_overlap": 0,
            "sft_vs_grpo_note_sha256_overlap": len(sft_hashes & grpo_hashes),
            "sft_unans_vs_grpo_note_sha256_overlap": 0,
            "grpo_answerable_vs_unanswerable_row_overlap": len(grpo_ans_rows & grpo_unans_rows),
            "excluded_from_train_due_to_test_overlap": excluded_holdout_overlap,
            "excluded_from_train_due_to_dev_overlap": excluded_dev_overlap,
        },
        "dev_eval": {
            "path": str(dev_eval_path.relative_to(REPO_ROOT)),
            "count": len(dev_eval_records),
            "answerable_count": len(dev_eval_answerable),
            "unanswerable_count": len(dev_eval_unanswerable),
            "sha256": _sha256_file(dev_eval_path),
            "per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in dev_eval_records).items())
            ),
            "unanswerable_per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in dev_eval_unanswerable).items())
            ),
        },
        "grpo_train_focused": {
            "path": str(grpo_focused_path.relative_to(REPO_ROOT)),
            "total_count": len(focused_records),
            "answerable_count": sum(1 for r in focused_records if not r["is_unanswerable"]),
            "unanswerable_count": sum(1 for r in focused_records if r["is_unanswerable"]),
            "sha256": _sha256_file(grpo_focused_path),
            "answerable_per_calculator": dict(
                sorted(
                    Counter(
                        r["calculator_id"] for r in focused_records if not r["is_unanswerable"]
                    ).items()
                )
            ),
            "unanswerable_per_calculator": dict(
                sorted(
                    Counter(
                        r["calculator_id"] for r in focused_records if r["is_unanswerable"]
                    ).items()
                )
            ),
        },
        "sft_warmup": {
            "path": str(sft_path.relative_to(REPO_ROOT)),
            "count": len(sft_records),
            "answerable_count": len(sft_answerable),
            "unanswerable_count": len(sft_unanswerable),
            "unanswerable_single_field_count": len(sft_unans_single),
            "unanswerable_multi_field_count": len(sft_unans_multi),
            "sha256": _sha256_file(sft_path),
            "per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in sft_records).items())
            ),
            "unanswerable_per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in sft_unanswerable).items())
            ),
        },
        "grpo_train": {
            "path": str(grpo_path.relative_to(REPO_ROOT)),
            "total_count": len(grpo_records),
            "answerable_count": len(grpo_answerable),
            "unanswerable_count": len(grpo_unanswerable),
            "unanswerable_single_field_count": len(grpo_unans_single),
            "unanswerable_multi_field_count": len(grpo_unans_multi),
            "sha256": _sha256_file(grpo_path),
            "answerable_per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in grpo_answerable).items())
            ),
            "unanswerable_per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in grpo_unanswerable).items())
            ),
            "unanswerable_single_field_per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in grpo_unans_single).items())
            ),
            "unanswerable_multi_field_per_calculator": dict(
                sorted(Counter(r["calculator_id"] for r in grpo_unans_multi).items())
            ),
            "unanswerable_per_dropped_field": dict(
                sorted(
                    Counter(
                        f for r in grpo_unanswerable for f in r["dropped_fields"]
                    ).items()
                )
            ),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def run_dry_run_replay(replay_jsonl: Path, test_csv: Path) -> dict[str, Any]:
    """Score Turn-0 completions from an existing ablation JSONL with live G0.3.1 GRPO reward.

    Never prints or logs holdout Patient Note text.
    """
    cases_by_row: dict[str, dict[str, Any]] = {}
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["Calculator ID"]) not in TIER1_12_MEDCALC_IDS:
                continue
            row_id = str(row["Row Number"]).strip()
            cases_by_row[row_id] = {
                "patient_note": row["Patient Note"],
                "ground_truth_answer": float(row["Ground Truth Answer"]),
                "lower_limit": float(row["Lower Limit"]),
                "upper_limit": float(row["Upper Limit"]),
                "relevant_entities": ast.literal_eval(row["Relevant Entities"]),
            }

    rewards: list[float] = []
    outcomes: Counter[str] = Counter()
    warning_cases = 0
    lazy_penalty_cases = 0
    smooth_band_count = 0

    with replay_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            case_id = str(row["case_id"])
            calc_id = str(row["calculator_id"])
            case_info = cases_by_row.get(case_id)
            if case_info is None:
                continue
            turns = row.get("turns", [])
            if not turns:
                continue
            t0 = turns[0]
            raw_text = str(t0.get("raw_response_text", ""))
            metrics = t0.get("metrics", {})
            comp_tokens = metrics.get("completion_tokens")
            reason_tokens = metrics.get("reasoning_tokens")
            total_tokens: int | None = None
            if comp_tokens is not None:
                total_tokens = int(comp_tokens) + (
                    int(reason_tokens) if reason_tokens is not None else 0
                )

            res = score_grpo_completion(
                raw_text,
                case_info["patient_note"],
                calc_id,
                {
                    "ground_truth_answer": case_info["ground_truth_answer"],
                    "lower_limit": case_info["lower_limit"],
                    "upper_limit": case_info["upper_limit"],
                    "relevant_entities": case_info["relevant_entities"],
                    "is_unanswerable": False,
                },
                completion_tokens=total_tokens,
            )
            rewards.append(res.reward)
            outcomes[res.outcome] += 1
            if res.warnings:
                warning_cases += 1
            if res.components.get("lazy_abstain_penalty", 0.0) < 0.0:
                lazy_penalty_cases += 1
            if res.outcome == "REJECT_REPAIRABLE":
                smooth_band_count += 1

    sorted_r = sorted(rewards)
    n = len(rewards)
    summary: dict[str, Any] = {
        "replay_file": str(replay_jsonl),
        "count": n,
        "mean": round(statistics.mean(rewards), 4) if n else 0.0,
        "std": round(statistics.pstdev(rewards), 4) if n else 0.0,
        "min": round(sorted_r[0], 4) if n else 0.0,
        "p25": round(_percentile(sorted_r, 0.25), 4),
        "p50": round(_percentile(sorted_r, 0.50), 4),
        "p75": round(_percentile(sorted_r, 0.75), 4),
        "max": round(sorted_r[-1], 4) if n else 0.0,
        "pct_at_neg1": round(100.0 * sum(1 for r in rewards if r <= -0.9999) / n, 2) if n else 0.0,
        "pct_in_smooth_reject_band": round(100.0 * smooth_band_count / n, 2) if n else 0.0,
        "pct_positive": round(100.0 * sum(1 for r in rewards if r > 0.0) / n, 2) if n else 0.0,
        "pct_exact_pos1": (
            round(100.0 * sum(1 for r in rewards if r >= 0.9999) / n, 2) if n else 0.0
        ),
        "outcomes": dict(sorted(outcomes.items())),
        "bool_anchor_warning_cases": warning_cases,
        "lazy_abstain_penalty_cases": lazy_penalty_cases,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Abstain-LoRA RLVR dataset & dry-run replay."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=REPO_ROOT / "data/medcalc_bench_verified/train_data.csv",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=REPO_ROOT / "data/medcalc_bench_verified/test_data.csv",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=REPO_ROOT / "data/medcalc_bench_verified/split_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data/abstain_lora",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distill-sft-target", type=int, default=1080)
    parser.add_argument("--sft-target-unanswerable", type=int, default=130)
    parser.add_argument("--grpo-target", type=int, default=720)
    parser.add_argument("--target-unanswerable", type=int, default=130)
    parser.add_argument(
        "--dry-run-replay",
        action="store_true",
        help="Also run Turn-0 GRPO reward dry-run over E4B ablation JSONL.",
    )
    parser.add_argument(
        "--replay-jsonl",
        type=Path,
        default=REPO_ROOT
        / "runs/ablation_v0.2_strict_clinical/ablation_medgemma_2_e4b_m123.jsonl",
    )
    args = parser.parse_args(argv)

    manifest = build_abstain_lora_dataset(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        split_manifest=args.split_manifest,
        output_dir=args.output_dir,
        seed=args.seed,
        distill_sft_target=args.distill_sft_target,
        sft_target_unanswerable=args.sft_target_unanswerable,
        grpo_target=args.grpo_target,
        target_unanswerable=args.target_unanswerable,
    )
    print("=== Abstain-LoRA Dataset Manifest ===")
    print(json.dumps(manifest, indent=2))

    if args.dry_run_replay:
        summary = run_dry_run_replay(args.replay_jsonl, args.test_csv)
        print("\n=== Turn-0 GRPO Reward Dry-Run Replay (MedGemma-2-E4B) ===")
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
