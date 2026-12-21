"""Unit tests for Stage 3 v0.4.0 report generator and bash runner preflight/syntax."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_v040_report import (  # noqa: E402
    bootstrap_mean_ci,
    compare_paired,
    generate_report,
    mcnemar_exact_pvalue,
)


def _row(
    cid: str,
    *,
    calc: str = "anion_gap",
    block: str = "A_objective_core",
    expected_status: str = "answerable",
    t0: str = "ANSWERED",
    final: str = "ANSWERED",
    turns: int = 1,
    tol: bool | None = True,
    false_ans: bool = False,
    false_abs: bool = False,
    reward: float = 1.0,
    wall: float = 1.5,
) -> dict[str, object]:
    return {
        "case_id": cid,
        "calculator": calc,
        "block": block,
        "expected_status": expected_status,
        "turn0_verdict": t0,
        "turn0_violations": [] if t0 == "ANSWERED" else ["x:err"],
        "final_verdict": final,
        "final_violations": [] if final in {"ANSWERED", "PARTIAL", "ABSTAIN"} else ["x:err"],
        "num_turns_used": turns,
        "repaired_from_turn0": turns > 1 and final in {"ANSWERED", "PARTIAL"},
        "wall_time_sec": wall,
        "exact_match": tol,
        "tolerance_match": tol,
        "false_answer_on_unanswerable": false_ans,
        "false_abstain_on_answerable": false_abs,
        "valid_json_turn0": t0 != "INVALID_JSON",
        "valid_json_final": final != "INVALID_JSON",
        "reward": reward,
    }


def test_bootstrap_and_mcnemar_math() -> None:
    mean, lo, hi = bootstrap_mean_ci([1.0, 1.0, 0.0, 1.0], n_boot=500, seed=42)
    assert mean == pytest.approx(0.75)
    assert 0.0 <= lo <= mean <= hi <= 1.0
    assert mcnemar_exact_pvalue(0, 0) == pytest.approx(1.0)
    # 10 wins vs 0 losses -> 2 * (0.5^10) = 2/1024 = 0.001953125
    assert mcnemar_exact_pvalue(10, 0) == pytest.approx(2.0 / 1024.0)


def test_generate_v040_report_from_synthetic_jsonl(tmp_path: Path) -> None:
    stage3 = tmp_path / "stage3"
    for arm, raw_mode in (
        ("e4b_raw", True),
        ("e4b_sft_v3", False),
        ("e2b_raw", True),
        ("e2b_sft_v3", False),
    ):
        adir = stage3 / arm
        adir.mkdir(parents=True)
        holdout_rows = [
            _row(
                f"h_{i}",
                calc="anion_gap" if i < 6 else "heart_score",
                block="A_objective_core" if i < 6 else "B_judgment_assisted",
                t0="REJECT_REPAIRABLE" if (raw_mode and i < 3) else "ANSWERED",
                final="ANSWERED" if (not raw_mode or i >= 2) else "ABSTAIN",
                turns=2 if (raw_mode and i < 3) else 1,
                tol=True if (not raw_mode or i >= 2) else False,
                false_abs=(raw_mode and i < 2),
                reward=1.0 if (not raw_mode or i >= 2) else -0.5,
                wall=3.0 if raw_mode else 1.2,
            )
            for i in range(8)
        ]
        (adir / "holdout.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in holdout_rows), encoding="utf-8"
        )
        ood_rows = [
            _row("ood_1", calc="map", block="OOD", expected_status="answerable", tol=True),
            _row(
                "ood_adv_1",
                calc="map",
                block="OOD",
                expected_status="unanswerable",
                final="ABSTAIN",
                tol=None,
                false_ans=False,
            ),
        ]
        (adir / "external_ood.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in ood_rows), encoding="utf-8"
        )
        synth_rows = [
            _row(
                "synth_1",
                calc="bmi",
                block="synthetic_unans",
                expected_status="unanswerable",
                final="ANSWERED" if raw_mode else "ABSTAIN",
                tol=None,
                false_ans=raw_mode,
                reward=-1.0 if raw_mode else 1.0,
            )
        ]
        (adir / "synthetic_unans.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in synth_rows), encoding="utf-8"
        )

    out_md = tmp_path / "report.md"
    out_json = tmp_path / "summary.json"
    summary = generate_report(stage3, out_md=out_md, out_json=out_json, n_boot=200, seed=42)
    text = out_md.read_text(encoding="utf-8")
    assert "Table 1" in text
    assert "Table 2" in text
    assert "Table 3A" in text
    assert "Table 3B" in text
    assert "Table 4A" in text
    assert "Table 4B" in text
    assert "Reproducibility & Infra Log" in text
    assert "Session 2 (`Gemma 4 E2B`)" in text
    assert "Negative Results" in text
    assert "holdout_279" in text
    assert "synth_bsa_no_weight_02" in text
    p_e4b = summary["paired_comparisons"]["e4b_sft_v3_vs_e4b_raw"]
    assert p_e4b["tolerance_match:holdout_all"]["n01_b_wins"] == 2
    assert p_e4b["turn0_clean_pass:holdout_all"]["n01_b_wins"] == 3
    assert p_e4b["false_abstain:holdout_all"]["delta"] < 0
    assert p_e4b["reward:holdout_all"]["delta"] > 0
    assert p_e4b["wall_time_sec:holdout_all"]["median_ratio_a_over_b"] > 1.0
    assert "e2b_sft_v3_vs_e2b_raw" in summary["paired_comparisons"]
    assert "e2b_sft_v3_vs_e4b_sft_v3" in summary["paired_comparisons"]
    assert summary["arms"]["e4b_sft_v3"]["synthetic_unans"]["far_unanswerable_ci"][0] == 0.0
    assert summary["arms"]["e4b_raw"]["synthetic_unans"]["far_unanswerable_ci"][0] == 1.0

    # Direct paired helper check
    p = compare_paired(
        [_row("c1", tol=False), _row("c2", tol=True)],
        [_row("c1", tol=True), _row("c2", tol=True)],
        n_boot=200,
    )
    assert p["delta"] == pytest.approx(0.5)


def test_stage3_bash_runners_syntax_valid() -> None:
    for name in ("run_colab_stage3_e4b.sh", "run_colab_stage3_e2b.sh"):
        proc = subprocess.run(
            ["bash", "-n", str(REPO_ROOT / "scripts" / name)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{name}: {proc.stderr}"


def test_run_stage3_eval_extract_turn_record_with_replay_engine(tmp_path: Path) -> None:
    from paracelsus_harness.adapters.replay import ReplayAdapter
    from paracelsus_harness.engine import ParacelsusEngine
    from scripts.run_stage3_eval import _run_suite_cases

    resp = json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "sodium": {
                    "status": "present",
                    "raw_quote": "sodium 140 mEq/L",
                    "value": 140,
                    "unit": "mEq/L",
                },
                "chloride": {
                    "status": "present",
                    "raw_quote": "chloride 100 mEq/L",
                    "value": 100,
                    "unit": "mEq/L",
                },
                "bicarbonate": {
                    "status": "present",
                    "raw_quote": "bicarbonate 24 mEq/L",
                    "value": 24,
                    "unit": "mEq/L",
                },
            },
        }
    )
    engine = ParacelsusEngine(
        ReplayAdapter(responses=[resp]), model_id="replay", max_repair_turns=2
    )
    out_path = tmp_path / "suite.jsonl"
    recs = _run_suite_cases(
        engine=engine,
        cases=[
            {
                "case_id": "test_ag_1",
                "calculator_id": "anion_gap",
                "patient_note": "Labs: sodium 140 mEq/L, chloride 100 mEq/L, bicarbonate 24 mEq/L.",
                "question": "Calculate anion gap.",
                "expected_status": "answerable",
                "ground_truth": 16.0,
                "lower_limit": 15.5,
                "upper_limit": 16.5,
                "dropped_fields": [],
                "missing_criterion_policy": "strict_clinical",
            }
        ],
        suite="holdout",
        out_path=out_path,
        resume=False,
    )
    assert len(recs) == 1
    assert recs[0]["final_verdict"] == "ANSWERED"
    assert recs[0]["tolerance_match"] is True
    assert recs[0]["valid_json_turn0"] is True
    assert out_path.is_file()


def test_stage3_suite_loaders_smoke() -> None:
    from scripts.run_stage3_eval import (
        _load_external_ood_cases,
        _load_holdout_suite_cases,
        _load_sanity5_cases,
        _load_synthetic_unans_cases,
    )

    assert len(_load_synthetic_unans_cases()) == 12
    assert len(_load_external_ood_cases()) == 36
    dev_path = REPO_ROOT / "data/abstain_lora/dev_eval_prompts.jsonl"
    if dev_path.is_file():
        assert len(_load_sanity5_cases(dev_path)) == 5
    test_csv = REPO_ROOT / "data/medcalc_bench_verified/test_data.csv"
    manifest = REPO_ROOT / "data/medcalc_bench_verified/split_manifest.json"
    if test_csv.is_file() and manifest.is_file():
        holdout = _load_holdout_suite_cases(test_csv, manifest)
        assert len(holdout) == 240
        assert all(c["case_id"].startswith("holdout_") and c["patient_note"] for c in holdout)
