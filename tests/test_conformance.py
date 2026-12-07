"""Conformance test runner over language-agnostic specs/conformance_tests.json (T013)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from paracelsus_harness.calculators.dispatch import compute_calculator
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.guards.pipeline import run_all_guards

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFORMANCE_PATH = REPO_ROOT / "specs" / "conformance_tests.json"
VECTORS: list[dict[str, Any]] = json.loads(CONFORMANCE_PATH.read_text(encoding="utf-8"))


def test_conformance_suite_has_minimum_60_vectors() -> None:
    assert len(VECTORS) >= 60
    by_calc: dict[str, int] = {}
    for vec in VECTORS:
        cid = vec["calculator_id"]
        by_calc[cid] = by_calc.get(cid, 0) + 1
    assert len(by_calc) == 12
    assert all(count >= 5 for count in by_calc.values())


@pytest.mark.parametrize("vector", VECTORS, ids=[v["id"] for v in VECTORS])
def test_conformance_vector(vector: dict[str, Any]) -> None:
    spec = get_calculator_spec(vector["calculator_id"])
    guard_result = run_all_guards(
        spec,
        vector["note_excerpt"],
        vector["mock_extraction"],
        temporal_mode=vector["temporal_mode"],
        missing_criterion_policy=vector["missing_criterion_policy"],
    )

    actual_violations = {v.code for v in guard_result.violations}
    expected_violations = set(vector["expected_violation_codes"])
    assert expected_violations.issubset(actual_violations), (
        f"[{vector['id']}] expected violations {expected_violations}, got {actual_violations}"
    )

    actual_flags = {f.flag_code for f in guard_result.clinical_flags}
    effective_status = guard_result.status
    if guard_result.passed:
        answer, calc_flags = compute_calculator(spec.slug, guard_result.normalized_params)
        actual_flags |= {f.flag_code for f in calc_flags}
        if actual_flags and effective_status == "PASS":
            effective_status = "PASS_WITH_FLAGS"
        expected_answer = vector["expected_answer"]
        assert expected_answer is not None
        assert float(answer) == pytest.approx(float(expected_answer), abs=1e-4)
    else:
        assert vector["expected_answer"] is None

    assert effective_status == vector["expected_gate_status"], (
        f"[{vector['id']}] expected status {vector['expected_gate_status']}, "
        f"got {effective_status} (violations={guard_result.violations}, flags={actual_flags})"
    )

    expected_flags = set(vector["expected_flag_codes"])
    assert expected_flags.issubset(actual_flags), (
        f"[{vector['id']}] expected flags {expected_flags}, got {actual_flags}"
    )
