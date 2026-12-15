"""Offline tests for runners/colab_l4.py Block F.2 policy, output-dir, and M0 reuse support."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from paracelsus_harness import GUARD_VERSION
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
from paracelsus_harness.eval.dataset import BenchmarkCase

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_colab_runner() -> Any:
    spec = importlib.util.spec_from_file_location(
        "colab_l4_runner", REPO_ROOT / "runners" / "colab_l4.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_l4_runner"] = mod
    spec.loader.exec_module(mod)
    return mod


def _bmi_eval_payload() -> str:
    return json.dumps(
        {
            "extraction_notes": "Admission vitals.",
            "parameters": {
                "weight": {
                    "status": "present",
                    "raw_quote": "80 kg",
                    "value": 80.0,
                    "unit": "kg",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "1.80 m",
                    "value": 1.80,
                    "unit": "m",
                },
            },
            "z_model_calculated_answer": 24.7,
        }
    )


@pytest.mark.parametrize("policy", ["benchmark_zero_fill", "strict_clinical"])
def test_generate_ablation_report_stamps_metadata_and_copies_m0(
    tmp_path: Path,
    policy: str,
) -> None:
    runner_mod = _load_colab_runner()

    # Frozen v0.1 source dir holding M0 trace
    m0_src_dir = tmp_path / "ablation_v01"
    m0_src_dir.mkdir()
    m0_src_file = m0_src_dir / "ablation_medgemma_2_e4b_m0.jsonl"
    m0_src_file.write_text(
        json.dumps({"case_id": "1", "parsed_answer": 24.7, "total_latency_ms": 100.0}) + "\n",
        encoding="utf-8",
    )

    # Isolated v0.2 output dir
    out_dir = tmp_path / f"ablation_v02_{policy}"
    out_dir.mkdir()

    case = BenchmarkCase(
        row_number=1,
        medcalc_id=6,
        calculator_id="bmi",
        calculator_name="Body Mass Index (BMI)",
        note_id="n1",
        question="Compute BMI.",
        patient_note="Patient weighs 80 kg and height is 1.80 m.",
        ground_truth=24.69136,
        lower_limit=23.45679,
        upper_limit=25.92593,
        relevant_entities={},
        note_sha256="abc",
    )
    adapter = ReplayAdapter(responses=[_bmi_eval_payload()])
    engine = ParacelsusEngine(adapter, model_id="unsloth/medgemma-2-E4B-it-GGUF")
    out = engine.run_case(
        case_id="1",
        calculator_id="bmi",
        patient_note=case.patient_note or "",
        missing_criterion_policy=policy,  # type: ignore[arg-type]
        mode="eval",
    )
    append_trace_jsonl(out, out_dir / "ablation_medgemma_2_e4b_m123.jsonl")

    metrics_list, manifest = runner_mod.generate_ablation_report(
        local_out=out_dir,
        model_keys=["medgemma-2-E4B"],
        cases_by_id={"1": case},
        missing_criterion_policy=policy,
        m0_source_dir=m0_src_dir,
        source_commit="abc1234",
    )

    # M0 copied into isolated output dir without mutating m0_src_dir
    assert (out_dir / "ablation_medgemma_2_e4b_m0.jsonl").exists()
    assert len(metrics_list) == 4  # M0, M1, M2, M3

    # Manifest stamps
    assert manifest["guard_version"] == GUARD_VERSION == "0.3.0"
    assert manifest["missing_criterion_policy"] == policy
    assert manifest["source_commit"] == "abc1234"

    # Persisted ablation_metrics.json stamps across all 4 modes
    saved_metrics = json.loads((out_dir / "ablation_metrics.json").read_text(encoding="utf-8"))
    assert len(saved_metrics) == 4
    for row in saved_metrics:
        assert row["guard_version"] == GUARD_VERSION
        assert row["missing_criterion_policy"] == policy
        assert row["source_commit"] == "abc1234"
    assert (out_dir / "ablation_table.md").exists()
