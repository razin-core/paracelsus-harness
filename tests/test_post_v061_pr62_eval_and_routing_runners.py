"""PR #62 (Post-v0.6.1 Stage 1, 0 CU): Live UK/RU holdout, Track 2 routing, and Colab dry-run."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.registry import list_calculator_slugs
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.models import TemporalMode

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_routing_experiment as rre  # noqa: E402
import run_uk_ru_holdout as ruk  # noqa: E402
from run_suggest_benchmark import (  # noqa: E402
    DEFAULT_DATASET as SUGGEST_DATASET,
)
from run_suggest_benchmark import (  # noqa: E402
    compute_file_sha256,
    load_suggest_benchmark_cases,
)

# ---------------------------------------------------------------------------
# 1. scripts/run_uk_ru_holdout.py (4 pre-flight live fixes)
# ---------------------------------------------------------------------------


def test_normalize_openai_base_url_avoids_double_v1() -> None:
    for raw in (
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8080/",
        "http://127.0.0.1:8080/v1",
        "http://127.0.0.1:8080/v1/",
        "http://127.0.0.1:8080/v1/chat/completions",
    ):
        norm = ruk.normalize_openai_base_url(raw)
        assert norm == "http://127.0.0.1:8080"
        assert f"{norm}/v1/chat/completions" == "http://127.0.0.1:8080/v1/chat/completions"


def test_uk_ru_live_persists_raw_turns_and_replays_exact_verdict(tmp_path: Path) -> None:
    all_cases = ruk.load_uk_ru_holdout_cases()
    sample = all_cases[:4]
    responses = [
        json.dumps({"parameters": c["reference_extraction"]}, ensure_ascii=False) for c in sample
    ]
    adapter = ReplayAdapter(responses=responses)
    out_dir = tmp_path / "uk_ru_live"

    summary, records = ruk.evaluate_uk_ru_holdout_live(
        adapter,
        model_id="pr62-replay-live",
        max_repair_turns=0,
        output_dir=out_dir,
        max_cases=4,
    )
    assert summary["mode"] == "live"
    assert len(records) == 4
    traces_file = out_dir / "uk_ru_traces.jsonl"
    assert traces_file.is_file()

    saved_rows = [json.loads(line) for line in traces_file.read_text(encoding="utf-8").splitlines()]
    assert len(saved_rows) == 4
    for case, row in zip(sample, saved_rows, strict=True):
        assert isinstance(row["raw_turns"], list) and len(row["raw_turns"]) >= 1
        tmode: TemporalMode = case.get("temporal_mode", "admission_baseline")
        replayed = ParacelsusEngine(
            adapter=ReplayAdapter(responses=row["raw_turns"]),
            model_id="pr62-replay-live",
            max_repair_turns=max(0, len(row["raw_turns"]) - 1),
        ).run_case(
            case_id=str(case["case_id"]),
            calculator_id=str(case["calculator_id"]),
            patient_note=str(case["patient_note"]),
            temporal_mode=tmode,
            missing_criterion_policy="strict_clinical",
        )
        assert str(replayed.outcome) == row["outcome"]
        assert replayed.calculated_answer == row["calculated_answer"]
        assert replayed.verdict_sha256() == row["verdict_sha256"]


def test_uk_ru_live_resume_skips_completed_cases(tmp_path: Path) -> None:
    all_cases = ruk.load_uk_ru_holdout_cases()
    out_dir = tmp_path / "uk_ru_resume"

    # First run: cases 0..2
    resp1 = [
        json.dumps({"parameters": c["reference_extraction"]}, ensure_ascii=False)
        for c in all_cases[:3]
    ]
    ad1 = ReplayAdapter(responses=resp1)
    s1, r1 = ruk.evaluate_uk_ru_holdout_live(
        ad1,
        model_id="pr62-resume",
        max_repair_turns=0,
        output_dir=out_dir,
        max_cases=3,
    )
    assert len(ad1.calls) == 3
    assert len(r1) == 3
    assert s1["splits"]["total"]["n_total"] == 3

    # Second run with --resume on 6 cases: must call adapter ONLY 3 times (cases 3..5)
    resp2 = [
        json.dumps({"parameters": c["reference_extraction"]}, ensure_ascii=False)
        for c in all_cases[3:6]
    ]
    ad2 = ReplayAdapter(responses=resp2)
    s2, r2 = ruk.evaluate_uk_ru_holdout_live(
        ad2,
        model_id="pr62-resume",
        max_repair_turns=0,
        output_dir=out_dir,
        resume=True,
        max_cases=6,
    )
    assert len(ad2.calls) == 3
    assert len(r2) == 6
    assert s2["splits"]["total"]["n_total"] == 6
    assert len((out_dir / "uk_ru_traces.jsonl").read_text(encoding="utf-8").splitlines()) == 6


def test_uk_ru_live_cli_exits_zero_on_model_error(tmp_path: Path, monkeypatch: Any) -> None:
    # Simulate an imperfect live 4B model producing empty parameters (ABSTAIN on answerable case)
    bad_adapter = ReplayAdapter(responses=[json.dumps({"parameters": {}})])
    out_dir = tmp_path / "uk_ru_cli_err"

    class _DummyCM:
        def __enter__(self) -> ReplayAdapter:
            return bad_adapter

        def __exit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr(ruk, "OpenAICompatibleAdapter", lambda **_kw: _DummyCM())
    rc = ruk.main(
        [
            "--mode",
            "live",
            "--endpoint",
            "http://127.0.0.1:8080/v1",
            "--model",
            "dummy-4b",
            "--max-repair-turns",
            "0",
            "--max-cases",
            "1",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "uk_ru_traces.jsonl").is_file()
    assert (out_dir / "uk_ru_summary.json").is_file()
    assert (out_dir / "uk_ru_summary.md").is_file()


# ---------------------------------------------------------------------------
# 2. scripts/run_routing_experiment.py (Arm B-full, offline Arm B-gated, Arm C)
# ---------------------------------------------------------------------------


def test_routing_schema_and_response_parser() -> None:
    schema = rre.build_routing_json_schema(["bmi", "bsa_mosteller"])
    assert set(schema["properties"].keys()) == {"primary", "secondary", "tertiary"}
    assert schema["required"] == ["primary", "secondary", "tertiary"]
    assert schema["additionalProperties"] is False
    assert "rationale" not in schema["properties"]
    assert "uniqueItems" not in json.dumps(schema)
    for slot in ("primary", "secondary", "tertiary"):
        assert "none" in schema["properties"][slot]["enum"]

    # Deduplication & dropping "none"
    ranked, vj, vs = rre.parse_routing_response(
        json.dumps({"primary": "bmi", "secondary": "bmi", "tertiary": "none"}),
        {"bmi", "bsa_mosteller"},
    )
    assert ranked == ["bmi"] and vj is True and vs is True

    # All none -> empty ranked list
    ranked0, vj0, vs0 = rre.parse_routing_response(
        json.dumps({"primary": "none", "secondary": "none", "tertiary": "none"}),
        {"bmi"},
    )
    assert ranked0 == [] and vj0 is True and vs0 is True

    # Invalid JSON & out-of-enum slug
    _, vj_bad, vs_bad = rre.parse_routing_response("{broken", {"bmi"})
    assert vj_bad is False and vs_bad is False
    _, vj_oob, vs_oob = rre.parse_routing_response(
        json.dumps({"primary": "qsofa", "secondary": "none", "tertiary": "none"}),
        {"bmi"},
    )
    assert vj_oob is True and vs_oob is False


def test_routing_arm_b_full_gated_and_resume_with_replay_adapter(tmp_path: Path) -> None:
    all_cases = load_suggest_benchmark_cases(SUGGEST_DATASET)
    by_id = {c["case_id"]: c for c in all_cases}
    # Subset: 1 regular positive (auto-select), 2 paired variants (qtc_bazett/qtc_fridericia),
    # 1 negative with 0 Auto-Suggest candidates -> must bypass LLM completely!
    subset = [
        by_id["srb_001_en_cockcroft_gault_crcl"],
        by_id["srb_085_uk_pair_qtc_bazett"],
        by_id["srb_086_uk_pair_qtc_fridericia"],
        by_id["srb_101_en_neg_administrative"],
    ]
    sha = compute_file_sha256(SUGGEST_DATASET)
    out_dir = tmp_path / "arm_b"

    # Scripted responses for the 3 cases that have non-empty suggestions (4th neg has 0 -> no call!)
    # On srb_086 (paired qtc_fridericia), return peer qtc_bazett as primary and
    # qtc_fridericia as secondary to test peer_confusion_rate and top3_recall!
    responses = [
        json.dumps(
            {
                "primary": "cockcroft_gault_crcl",
                "secondary": "ckd_epi_2021_cr",
                "tertiary": "none",
            }
        ),
        json.dumps(
            {"primary": "qtc_bazett", "secondary": "qtc_fridericia", "tertiary": "none"}
        ),
        json.dumps(
            {"primary": "qtc_bazett", "secondary": "qtc_fridericia", "tertiary": "none"}
        ),
    ]
    adapter = ReplayAdapter(responses=responses)
    sum_full, sum_gated, rows = rre.run_arm_b(
        adapter,
        cases=subset,
        dataset_path=SUGGEST_DATASET,
        dataset_sha256=sha,
        model_id="mock-26b",
        limit=8,
        output_dir=out_dir,
    )
    # 4th case (srb_101_en_neg_administrative) had 0 suggestions -> strictly 3 LLM calls!
    assert len(adapter.calls) == 3
    assert len(rows) == 4
    assert rows[3]["llm_called"] is False
    assert sum_full["overall"]["llm_calls_count"] == 3
    assert sum_full["overall"]["llm_bypass_rate"] == 25.0
    assert sum_full["overall"]["top1_hits"] == 2
    assert sum_full["overall"]["top3_hits"] == 3
    assert sum_full["overall"]["paired_variant_top1_accuracy"] == 50.0
    assert sum_full["overall"]["paired_variant_peer_confusion_rate"] == 50.0
    assert sum_full["overall"]["negative_false_trigger_rate"] == 0.0
    # Arm B-gated bypasses LLM on auto_select cases too (>= Arm B-full bypass rate)
    assert sum_gated["overall"]["llm_bypass_rate"] >= sum_full["overall"]["llm_bypass_rate"]

    # Resume test: truncate last 2 lines of arm_b_predictions.jsonl and re-run with resume=True
    pred_path = out_dir / "arm_b_predictions.jsonl"
    lines = pred_path.read_text(encoding="utf-8").splitlines()
    pred_path.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    adapter_res = ReplayAdapter(responses=[responses[2]])
    sum_full2, sum_gated2, rows2 = rre.run_arm_b(
        adapter_res,
        cases=subset,
        dataset_path=SUGGEST_DATASET,
        dataset_sha256=sha,
        model_id="mock-26b",
        limit=8,
        output_dir=out_dir,
        resume=True,
    )
    # Only 1 LLM call for case index 2 (index 3 has 0 suggestions -> 0 LLM calls)
    assert len(adapter_res.calls) == 1
    assert len(rows2) == 4
    assert sum_full2["overall"]["top1_hits"] == sum_full["overall"]["top1_hits"]
    assert sum_gated2["overall"]["llm_bypass_rate"] == sum_gated["overall"]["llm_bypass_rate"]


def test_routing_arm_c_stable_system_prompt_and_dry_run(tmp_path: Path) -> None:
    all_cases = load_suggest_benchmark_cases(SUGGEST_DATASET)
    subset = [all_cases[0], all_cases[-1]]  # 1 pos + 1 neg
    sha = compute_file_sha256(SUGGEST_DATASET)

    responses = [
        json.dumps(
            {
                "primary": subset[0]["expected_calculator"],
                "secondary": "none",
                "tertiary": "none",
            }
        ),
        json.dumps({"primary": "none", "secondary": "none", "tertiary": "none"}),
    ]
    adapter = ReplayAdapter(responses=responses)
    sum_c, rows = rre.run_arm_c(
        adapter,
        cases=subset,
        dataset_path=SUGGEST_DATASET,
        dataset_sha256=sha,
        model_id="mock-26b",
        output_dir=tmp_path / "arm_c",
    )
    assert len(adapter.calls) == 2
    assert len(rows) == 2
    # Invariant system prompt across cases for llama-server KV-cache prefix reuse
    assert adapter.calls[0]["messages"][0]["content"] == adapter.calls[1]["messages"][0]["content"]
    enum_c = adapter.calls[0]["json_schema"]["properties"]["primary"]["enum"]
    assert len(enum_c) == len(list_calculator_slugs()) + 1
    assert "none" in enum_c
    assert sum_c["overall"]["top1_recall"] == 100.0
    assert sum_c["overall"]["negative_false_trigger_rate"] == 0.0

    # CLI --dry-run must exit 0 with 0 network calls
    assert rre.main(["--dry-run", "--endpoint", "http://127.0.0.1:8080/v1"]) == 0


# ---------------------------------------------------------------------------
# 3. scripts/run_colab_post_v061_eval.sh syntax & --dry-run
# ---------------------------------------------------------------------------


def test_colab_post_v061_eval_script_syntax_and_dry_run() -> None:
    script = REPO_ROOT / "scripts" / "run_colab_post_v061_eval.sh"
    assert script.is_file()
    res_n = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res_n.returncode == 0, res_n.stderr

    res_dry = subprocess.run(
        ["bash", str(script), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_dry.returncode == 0, res_dry.stderr
    out = res_dry.stdout
    for token in (
        "medgemma-2-e4b",
        "gemma-4-e2b",
        "gemma-4-26b-a4b",
        "run_uk_ru_holdout.py",
        "run_routing_experiment.py",
        "--reasoning off",
    ):
        assert token in out, f"Missing {token!r} in dry-run output"
    assert " -md" not in out
