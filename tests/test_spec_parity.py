"""240/240 MedCalc-Bench-Verified Tier-1 spec parity tests (prompt-blind: no Patient Note read)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from paracelsus_harness.calculators.dispatch import ParamValue, compute_calculator
from paracelsus_harness.calculators.registry import SPECS_BY_SLUG
from paracelsus_harness.eval.dataset import BenchmarkCase, load_holdout_cases
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.training.grpo_reward import MEDCALC_IGNORED_KEYS, MEDCALC_KEY_MAP

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = REPO_ROOT / "data" / "medcalc_bench_verified" / "test_data.csv"
MANIFEST_PATH = REPO_ROOT / "paracelsus_harness" / "specs" / "dataset_manifest.json"
UNITS_SPEC_PATH = REPO_ROOT / "paracelsus_harness" / "specs" / "units.json"


def _normalize_unit_key(raw_unit: str) -> str:
    return raw_unit.strip().replace("\u00b5", "u").replace("\u03bc", "u").casefold()


def _load_unit_table() -> dict[str, dict[str, tuple[float, float]]]:
    raw_spec = json.loads(UNITS_SPEC_PATH.read_text(encoding="utf-8"))
    table: dict[str, dict[str, tuple[float, float]]] = {}
    for analyte_id, analyte_cfg in raw_spec["analytes"].items():
        alias_map: dict[str, tuple[float, float]] = {}
        for canonical_from, conv in analyte_cfg["conversions"].items():
            scale = conv.get("scale")
            if scale is None:
                continue
            offset = float(conv.get("offset", 0.0))
            pair = (float(scale), offset)
            alias_map[_normalize_unit_key(canonical_from)] = pair
            for alias in conv.get("aliases", []):
                alias_map[_normalize_unit_key(alias)] = pair
        table[analyte_id] = alias_map
    return table


UNIT_TABLE = _load_unit_table()


def _convert_entity(analyte_id: str, raw_entity: Any) -> float:
    if isinstance(raw_entity, (int, float)) and not isinstance(raw_entity, bool):
        return float(raw_entity)
    if isinstance(raw_entity, list):
        if len(raw_entity) == 2:
            val, unit = float(raw_entity[0]), str(raw_entity[1])
            scale, offset = UNIT_TABLE[analyte_id][_normalize_unit_key(unit)]
            return val * scale + offset
        if len(raw_entity) == 4 and analyte_id == "height":
            ft_val = float(raw_entity[0])
            in_val = float(raw_entity[2])
            return (ft_val * 12.0 + in_val) * 2.54
    raise ValueError(f"Unsupported entity format for {analyte_id!r}: {raw_entity!r}")


_HEART_SCORE_DEFAULTS: dict[str, str] = {
    "suspicion_history": "Slightly suspicious",
    "ecg": "Normal",
    "initial_troponin": "less than or equal to normal limit",
}


def _map_entities_to_params(case: BenchmarkCase) -> dict[str, ParamValue]:
    ent = case.relevant_entities
    slug = case.calculator_id
    spec = SPECS_BY_SLUG[slug]
    key_map = MEDCALC_KEY_MAP[slug]
    ignored = MEDCALC_IGNORED_KEYS.get(slug, frozenset())

    params: dict[str, ParamValue] = {}
    for policy in spec.fields:
        if policy.value_type == "bool":
            params[policy.name] = False
        elif slug == "heart_score" and policy.name in _HEART_SCORE_DEFAULTS:
            params[policy.name] = _HEART_SCORE_DEFAULTS[policy.name]

    for raw_key, raw_val in ent.items():
        if raw_key in ignored:
            continue
        canonical = raw_key if raw_key in spec.field_map else key_map.get(raw_key)
        if canonical is None:
            raise ValueError(f"Unmapped Relevant Entities key {raw_key!r} for {slug!r}")
        policy = spec.field_map[canonical]
        if policy.value_type == "bool":
            params[canonical] = bool(params.get(canonical, False)) or bool(raw_val)
        elif policy.value_type == "enum":
            params[canonical] = str(raw_val)
        elif policy.analyte_id == "inr":
            params[canonical] = float(raw_val)
        elif policy.analyte_id is not None:
            params[canonical] = _convert_entity(policy.analyte_id, raw_val)
        else:
            params[canonical] = float(raw_val)

    return params


HAS_TEST_CSV = TEST_CSV.exists()
HOLDOUT_CASES: list[BenchmarkCase] = (
    load_holdout_cases(
        test_csv=TEST_CSV,
        manifest_path=MANIFEST_PATH,
        include_note=False,
    )
    if HAS_TEST_CSV
    else []
)


@pytest.mark.skipif(
    not HAS_TEST_CSV,
    reason="Local MedCalc-Bench-Verified test_data.csv not present",
)
def test_holdout_slice_loaded_prompt_blind() -> None:
    """Verify exactly 240 Tier-1 holdout cases loaded without Patient Note text."""
    assert len(HOLDOUT_CASES) == 240
    assert all(case.patient_note is None for case in HOLDOUT_CASES)


@pytest.mark.skipif(
    not HAS_TEST_CSV,
    reason="Local MedCalc-Bench-Verified test_data.csv not present",
)
@pytest.mark.parametrize(
    "case",
    HOLDOUT_CASES,
    ids=[f"{c.calculator_id}_row{c.row_number}" for c in HOLDOUT_CASES],
)
def test_spec_parity_240(case: BenchmarkCase) -> None:
    """All 240 MedCalc-Bench-Verified Tier-1 holdout cases must achieve 100.0% spec parity."""
    params = _map_entities_to_params(case)
    answer, _flags = compute_calculator(case.calculator_id, params)
    assert grade_prediction(
        answer,
        ground_truth=case.ground_truth,
        lower_limit=case.lower_limit,
        upper_limit=case.upper_limit,
    ), (
        f"Parity mismatch on {case.calculator_id} row {case.row_number}: "
        f"got {answer!r}, expected {case.ground_truth!r} "
        f"[{case.lower_limit}, {case.upper_limit}]"
    )


def test_corrected_calcium_normoalbuminemia_flag() -> None:
    """Albumin >= 4.0 g/dL emits normoalbuminemia_payne_extrapolation warning flag."""
    answer, flags = compute_calculator("corrected_calcium", {"calcium": 9.2, "albumin": 4.4})
    assert answer == pytest.approx(8.88)
    assert len(flags) == 1
    assert flags[0].flag_code == "normoalbuminemia_payne_extrapolation"
    assert flags[0].severity == "warning"
    assert flags[0].canonical_value == 4.4
    assert flags[0].canonical_unit == "g/dL"


def test_boundary_inequalities() -> None:
    """Verify strict vs non-strict threshold edges across score scales."""
    # Wells PE: HR > 100 strictly
    assert compute_calculator("wells_pe", {"heart_rate": 100.0})[0] == 0.0
    assert compute_calculator("wells_pe", {"heart_rate": 100.1})[0] == 1.5

    # CURB-65: BUN > 19, RR >= 30, SBP < 90 or DBP <= 60, Age >= 65
    base_curb = {"bun": 19.0, "respiratory_rate": 29.0, "sbp": 90.0, "dbp": 61.0, "age": 64.0}
    assert compute_calculator("curb_65", base_curb)[0] == 0
    assert compute_calculator("curb_65", {**base_curb, "bun": 19.1})[0] == 1
    assert compute_calculator("curb_65", {**base_curb, "respiratory_rate": 30.0})[0] == 1
    assert compute_calculator("curb_65", {**base_curb, "sbp": 89.0})[0] == 1
    assert compute_calculator("curb_65", {**base_curb, "dbp": 60.0})[0] == 1
    assert compute_calculator("curb_65", {**base_curb, "age": 65.0})[0] == 1
