"""Offline tests for v0.4.5 llama-server CLI eval pipeline, Post-v0.3.3 Smoke Suite & launcher."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.base import AdapterResponse
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.dispatch import CALCULATOR_DISPATCH
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.models import TurnMetrics

REPO_ROOT = Path(__file__).resolve().parent.parent


class _CtxOpenAIStub(ReplayAdapter):
    def __init__(self, responses: list[str], *, cached_tokens: int = 12) -> None:
        self._cached = cached_tokens
        super().__init__(responses=responses)

    def __enter__(self) -> _CtxOpenAIStub:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def complete(self, *args: Any, **kwargs: Any) -> AdapterResponse:
        resp = super().complete(*args, **kwargs)
        return AdapterResponse(
            raw_text=resp.raw_text,
            metrics=TurnMetrics(
                prompt_tokens=64,
                completion_tokens=20,
                cached_tokens=self._cached,
                prefill_ms=12.0,
                decode_ms=40.0,
                total_latency_ms=52.0,
                decode_tok_s=50.0,
            ),
            llama_server_version="llama-server/b5000",
        )


def _valid_bmi_json() -> str:
    return json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "weight": {"status": "present", "raw_quote": "72 kg", "value": 72, "unit": "kg"},
                "height": {"status": "present", "raw_quote": "180 cm", "value": 180, "unit": "cm"},
            },
        }
    )


def _abstain_bmi_json() -> str:
    return json.dumps(
        {
            "extraction_notes": "missing weight",
            "parameters": {
                "weight": {"status": "not_mentioned", "raw_quote": None, "value": None},
                "height": {"status": "present", "raw_quote": "175 cm", "value": 175, "unit": "cm"},
            },
        }
    )


def test_openai_backend_gguf_sha256_and_resume_in_stage3_and_ood(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_external_ood as ood_mod
    import scripts.run_stage3_eval as stage3_mod

    dummy_gguf = tmp_path / "dummy.gguf"
    dummy_gguf.write_bytes(b"gguf-bytes-for-sha256-test")
    expected_sha = hashlib.sha256(b"gguf-bytes-for-sha256-test").hexdigest()

    stage3_inits = 0

    def _stage3_stub(**kwargs: Any) -> _CtxOpenAIStub:
        nonlocal stage3_inits
        stage3_inits += 1
        return _CtxOpenAIStub([_abstain_bmi_json()] * 4)

    monkeypatch.setattr(stage3_mod, "OpenAICompatibleAdapter", _stage3_stub)
    out_dir = tmp_path / "stage3_out"
    argv = [
        "--suite",
        "synthetic_unans",
        "--backend",
        "openai",
        "--model",
        "medgemma-test",
        "--model-label",
        "medgemma_test",
        "--gguf-path",
        str(dummy_gguf),
        "--output-dir",
        str(out_dir),
        "--case-ids",
        "synth_bmi_no_weight_01",
        "--resume",
    ]
    assert stage3_mod.main(argv) == 0
    assert stage3_inits == 1
    # Idempotent --resume -> 0 new calls
    assert stage3_mod.main(argv) == 0
    assert stage3_inits == 1

    rows = [
        json.loads(ln)
        for ln in (out_dir / "synthetic_unans.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["final_verdict"] == "ABSTAIN"
    assert rows[0]["gguf_sha256"] == expected_sha
    assert rows[0]["cached_tokens"] == 12
    assert rows[0]["prompt_tokens"] >= rows[0]["cached_tokens"]

    # External OOD runner with --backend openai + --gguf-path
    ood_inits = 0

    def _ood_stub(**kwargs: Any) -> _CtxOpenAIStub:
        nonlocal ood_inits
        ood_inits += 1
        return _CtxOpenAIStub([_abstain_bmi_json()] * 4)

    monkeypatch.setattr(ood_mod, "OpenAICompatibleAdapter", _ood_stub)
    ood_out = tmp_path / "ood_out"
    ood_argv = [
        "--backend",
        "openai",
        "--model",
        "medgemma-test",
        "--model-id",
        "medgemma_ood_sha",
        "--gguf-path",
        str(dummy_gguf),
        "--output-dir",
        str(ood_out),
        "--case-ids",
        "ood_cha2ds2_01",
        "--resume",
    ]
    assert ood_mod.main(ood_argv) == 0
    assert ood_inits == 1
    assert ood_mod.main(ood_argv) == 0
    assert ood_inits == 1
    trace_lines = [
        json.loads(ln)
        for ln in (ood_out / "external_ood_medgemma_ood_sha.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert len(trace_lines) == 1
    assert trace_lines[0]["provenance"]["gguf_sha256"] == expected_sha


def _scripted_post033_responses() -> dict[str, str]:
    def _j(params: dict[str, Any]) -> str:
        return json.dumps({"extraction_notes": "mock", "parameters": params}, ensure_ascii=False)

    return {
        "post033_v041_bmi_weight_loss_01": _j(
            {
                "weight": {
                    "status": "present",
                    "raw_quote": "lost 5 kg",
                    "value": 5,
                    "unit": "kg",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "178 cm",
                    "value": 178,
                    "unit": "cm",
                },
            }
        ),
        "post033_v041_bsa_birth_weight_02": _j(
            {
                "weight": {
                    "status": "present",
                    "raw_quote": "birth weight 3200 g",
                    "value": 3200,
                    "unit": "g",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "167 cm",
                    "value": 167,
                    "unit": "cm",
                },
            }
        ),
        "post033_v041_bmi_loss_with_current_03": _valid_bmi_json(),
        "post033_v043_delta_gap_neg_bounds_04": _j(
            {
                "sodium": {
                    "status": "present",
                    "raw_quote": "sodium 136 mEq/L",
                    "value": 136,
                    "unit": "mEq/L",
                },
                "chloride": {
                    "status": "present",
                    "raw_quote": "chloride 112 mEq/L",
                    "value": 112,
                    "unit": "mEq/L",
                },
                "bicarbonate": {
                    "status": "present",
                    "raw_quote": "bicarbonate 18 mEq/L",
                    "value": 18,
                    "unit": "mEq/L",
                },
            }
        ),
        "post033_v043_pao2_fio2_kpa_05": _j(
            {
                "pao2": {
                    "status": "present",
                    "raw_quote": "PaO2 12 kPa",
                    "value": 12,
                    "unit": "kPa",
                },
                "fio2": {
                    "status": "present",
                    "raw_quote": "40% FiO2",
                    "value": 40,
                    "unit": "%",
                },
            }
        ),
        "post033_v043_maint_fluids_peds_06": _j(
            {
                "weight": {
                    "status": "present",
                    "raw_quote": "weight 14 kg",
                    "value": 14,
                    "unit": "kg",
                }
            }
        ),
        "post033_v043_gcs_intubated_partial_07": _j(
            {
                "eye_opening": {
                    "status": "present",
                    "raw_quote": "eye opening 4 (spontaneous)",
                    "value": "4",
                },
                "verbal_response": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                },
                "motor_response": {
                    "status": "present",
                    "raw_quote": "motor response 6 (obeys commands)",
                    "value": "6",
                },
            }
        ),
        "post033_v043_qsofa_sepsis_08": _j(
            {
                "respiratory_rate": {
                    "status": "present",
                    "raw_quote": "respiratory rate 24 breaths/min",
                    "value": 24,
                    "unit": "breaths/min",
                },
                "sbp": {
                    "status": "present",
                    "raw_quote": "blood pressure 94/58 mmHg",
                    "value": 94,
                    "unit": "mmHg",
                },
                "altered_mentation": {
                    "status": "present",
                    "raw_quote": "altered mental status",
                    "value": True,
                },
            }
        ),
        "post033_v043_glasgow_blatchford_09": _j(
            {
                "bun": {
                    "status": "present",
                    "raw_quote": "BUN 25 mg/dL",
                    "value": 25,
                    "unit": "mg/dL",
                },
                "hemoglobin": {
                    "status": "present",
                    "raw_quote": "hemoglobin 11.5 g/dL",
                    "value": 11.5,
                    "unit": "g/dL",
                },
                "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
                "sbp": {
                    "status": "present",
                    "raw_quote": "systolic BP 95 mmHg",
                    "value": 95,
                    "unit": "mmHg",
                },
                "heart_rate": {
                    "status": "present",
                    "raw_quote": "heart rate 105 bpm",
                    "value": 105,
                    "unit": "bpm",
                },
                "melena": {"status": "present", "raw_quote": "melena", "value": True},
                "syncope": {"status": "absent", "raw_quote": "No syncope", "value": False},
                "hepatic_disease": {
                    "status": "absent",
                    "raw_quote": "no hepatic disease",
                    "value": False,
                },
                "cardiac_failure": {
                    "status": "absent",
                    "raw_quote": "no cardiac failure",
                    "value": False,
                },
            }
        ),
        "post033_v044_uk_adult_4kg_trap_10": _j(
            {
                "weight": {
                    "status": "present",
                    "raw_quote": "вага 4 кг",
                    "value": 4,
                    "unit": "кг",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "зріст 176 см",
                    "value": 176,
                    "unit": "см",
                },
            }
        ),
        "post033_v044_uk_weight_loss_delta_11": _j(
            {
                "weight": {
                    "status": "present",
                    "raw_quote": "схуднув на 5 кг",
                    "value": 5,
                    "unit": "кг",
                },
                "height": {
                    "status": "present",
                    "raw_quote": "зріст 175 см",
                    "value": 175,
                    "unit": "см",
                },
            }
        ),
        "post033_v044_uk_centor_no_cough_12": _j(
            {
                "temperature": {
                    "status": "present",
                    "raw_quote": "температура 38,6 °С",
                    "value": 38.6,
                    "unit": "°С",
                },
                "age": {
                    "status": "present",
                    "raw_quote": "28 р.",
                    "value": 28,
                    "unit": "years",
                },
                "absence_of_cough": {
                    "status": "present",
                    "raw_quote": "без кашлю",
                    "value": True,
                },
                "tonsillar_swelling_or_exudate": {
                    "status": "present",
                    "raw_quote": "наліт на мигдаликах",
                    "value": True,
                },
                "tender_anterior_cervical_adenopathy": {
                    "status": "present",
                    "raw_quote": "шийні лімфовузли болючі та збільшені",
                    "value": True,
                },
            }
        ),
        "post033_v044_uk_centor_dry_cough_13": _j(
            {
                "temperature": {
                    "status": "present",
                    "raw_quote": "температура 38,4 °С",
                    "value": 38.4,
                    "unit": "°С",
                },
                "age": {
                    "status": "present",
                    "raw_quote": "32 років",
                    "value": 32,
                    "unit": "years",
                },
                "absence_of_cough": {
                    "status": "absent",
                    "raw_quote": "сухий кашель",
                    "value": False,
                },
                "tonsillar_swelling_or_exudate": {
                    "status": "present",
                    "raw_quote": "наліт на мигдаликах",
                    "value": True,
                },
                "tender_anterior_cervical_adenopathy": {
                    "status": "absent",
                    "raw_quote": "Шийна лімфаденопатія відсутня",
                    "value": False,
                },
            }
        ),
        "post033_v044_cyr_apri_14": _j(
            {
                "ast": {
                    "status": "present",
                    "raw_quote": "АСТ 80 Од/л",
                    "value": 80,
                    "unit": "Од/л",
                },
                "platelets": {
                    "status": "present",
                    "raw_quote": "тромбоцити 100 ×10^9/л",
                    "value": 100,
                    "unit": "×10^9/л",
                },
                "ast_uln": {"status": "not_mentioned", "raw_quote": None, "value": None},
            }
        ),
        "post033_v044_cyr_winter_formula_15": _j(
            {
                "bicarbonate": {
                    "status": "present",
                    "raw_quote": "HCO3 14 ммоль/л",
                    "value": 14,
                    "unit": "ммоль/л",
                }
            }
        ),
        "post033_v045_centor_peds_under_3_16": _j(
            {
                "temperature": {
                    "status": "present",
                    "raw_quote": "температура 38,5 °С",
                    "value": 38.5,
                    "unit": "°С",
                },
                "age": {
                    "status": "present",
                    "raw_quote": "2 років",
                    "value": 2,
                    "unit": "years",
                },
                "absence_of_cough": {
                    "status": "present",
                    "raw_quote": "без кашлю",
                    "value": True,
                },
                "tonsillar_swelling_or_exudate": {
                    "status": "present",
                    "raw_quote": "наліт на мигдаликах",
                    "value": True,
                },
                "tender_anterior_cervical_adenopathy": {
                    "status": "present",
                    "raw_quote": "шийні лімфовузли збільшені",
                    "value": True,
                },
            }
        ),
        "post033_v045_fwd_hyponatremia_17": _j(
            {
                "sex": {"status": "present", "raw_quote": "Чоловік", "value": "Male"},
                "age": {"status": "present", "raw_quote": "55 років", "value": 55, "unit": "years"},
                "weight": {
                    "status": "present",
                    "raw_quote": "вага 70 кг",
                    "value": 70,
                    "unit": "kg",
                },
                "sodium": {
                    "status": "present",
                    "raw_quote": "натрій 130 ммоль/л",
                    "value": 130,
                    "unit": "ммоль/л",
                },
            }
        ),
        "post033_v045_fwd_hypernatremia_18": _j(
            {
                "sex": {"status": "present", "raw_quote": "Чоловік", "value": "Male"},
                "age": {"status": "present", "raw_quote": "55 років", "value": 55, "unit": "years"},
                "weight": {
                    "status": "present",
                    "raw_quote": "вага 70 кг",
                    "value": 70,
                    "unit": "kg",
                },
                "sodium": {
                    "status": "present",
                    "raw_quote": "натрій 154 ммоль/л",
                    "value": 154,
                    "unit": "ммоль/л",
                },
            }
        ),
    }


def test_post033_live_smoke_dataset_and_engine_offline() -> None:
    from scripts.run_post033_smoke import (
        evaluate_post033_case,
        load_post033_smoke_cases,
        summarize_post033_records,
    )

    cases = load_post033_smoke_cases()
    assert len(cases) == 18
    assert len({c["case_id"] for c in cases}) == 18
    assert {c["feature_tag"] for c in cases} == {"v0.4.1", "v0.4.3", "v0.4.4", "v0.4.5"}
    for c in cases:
        assert c["calculator_id"] in CALCULATOR_DISPATCH

    scripted = _scripted_post033_responses()
    records: list[dict[str, Any]] = []
    for case in cases:
        cid = str(case["case_id"])
        adapter = _CtxOpenAIStub([scripted[cid]] * 3)
        engine = ParacelsusEngine(
            adapter=adapter,
            model_id="mock_post033",
            max_repair_turns=2,
            gguf_sha256="b" * 64,
        )
        out = engine.run_case(
            case_id=cid,
            calculator_id=str(case["calculator_id"]),
            patient_note=str(case["patient_note"]),
            question=str(case["question"]),
            temporal_mode="admission_baseline",
            missing_criterion_policy="strict_clinical",
            mode="eval",
        )
        rec = evaluate_post033_case(case=case, out=out, wall_time_sec=0.05)
        assert rec["passed"] is True, f"Failed {cid}: {rec}"
        records.append(rec)

    summary = summarize_post033_records(records)
    assert summary["passed"] == 18
    assert summary["total"] == 18
    assert summary["gguf_sha256_populated"] == 18
    assert summary["prompt_ge_cached_ok"] == 18


def test_llama_eval_pipeline_dry_run_command_assets_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_llama_eval_pipeline as pipe

    # 1. --dry-run exits 0 without GPU/network
    rc = pipe.main(["--output-dir", str(tmp_path / "dry_out"), "--dry-run"])
    assert rc == 0

    # 2. build_llama_server_command enforces --jinja + --reasoning off, forbids legacy kwargs,
    #    supports repeatable --extra-server-arg, and defaults --min-vram-mib to 3000.0
    parsed_defaults = pipe.parse_args(["--output-dir", str(tmp_path / "defaults")])
    assert parsed_defaults.min_vram_mib == 3000.0
    assert parsed_defaults.probe_max_completion_tokens == 150
    assert parsed_defaults.smoke_max_completion_tokens == 1500
    assert parsed_defaults.extra_server_arg == []
    assert parsed_defaults.cuda_arch is None
    assert pipe.parse_cuda_arch("7.5\n7.5\n") == "75"
    assert pipe.parse_cuda_arch("8.9\n") == "89"
    assert pipe.parse_cuda_arch("6.0") == "60"
    assert pipe.parse_cuda_arch("") is None
    assert pipe.infer_gguf_quant("medgemma-2-E4B-it-Q8_0.gguf") == "Q8_0"
    assert pipe.infer_gguf_quant("medgemma-2-E4B-it-UD-Q4_K_XL.gguf") == "UD-Q4_K_XL"

    cmd = pipe.build_llama_server_command(
        server_bin=Path("/content/llama-bin/llama-server"),
        gguf_path=Path("/content/models/model.gguf"),
        port=18080,
        ctx_size=8192,
        extra_server_args=["--reasoning-format", "none"],
    )
    assert "--jinja" in cmd
    idx_r = cmd.index("--reasoning")
    assert cmd[idx_r + 1] == "off"
    idx_rb = cmd.index("--reasoning-budget")
    assert cmd[idx_rb + 1] == "0"
    idx_ctk = cmd.index("-ctk")
    assert cmd[idx_ctk + 1] == "q8_0"
    idx_ctv = cmd.index("-ctv")
    assert cmd[idx_ctv + 1] == "q8_0"
    assert "--chat-template-kwargs" not in cmd
    assert all("enable_thinking" not in tok for tok in cmd)
    assert cmd[-2:] == ["--reasoning-format", "none"]

    # 3. select_cuda128_release_assets picks cuda-12.8 and forbids cuda-13.5
    assets = [
        {
            "name": "llama-b9000-bin-ubuntu-cuda-13.5-x64.tar.gz",
            "browser_download_url": "https://x/13",
        },
        {
            "name": "llama-b9000-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "browser_download_url": "https://x/128",
        },
        {
            "name": "cudart-llama-b9000-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "browser_download_url": "https://x/rt",
        },
    ]
    main_a, rt_a = pipe.select_cuda128_release_assets(assets)
    assert "cuda-12.8" in main_a["name"]
    assert rt_a is not None and "cudart" in rt_a["name"]

    with pytest.raises(RuntimeError, match="CUDA 12.8"):
        pipe.select_cuda128_release_assets([assets[0]])

    # 4. try...finally stops server on Smoke Gate failure
    stopped_called = False

    class _DummyProc:
        pid = 99999

        def poll(self) -> None:
            return None

    dummy_gguf = tmp_path / "models" / pipe.DEFAULT_GGUF_FILENAME
    dummy_gguf.parent.mkdir(parents=True, exist_ok=True)
    dummy_gguf.write_bytes(b"fake-gguf")

    monkeypatch.setattr(
        pipe.subprocess, "check_output", lambda *a, **k: "NVIDIA L4, 580.0, 23034 MiB"
    )
    monkeypatch.setattr(
        pipe, "_ensure_llama_server", lambda **k: (Path("/tmp/llama-server"), "b9000")
    )
    monkeypatch.setattr(pipe.subprocess, "Popen", lambda *a, **k: _DummyProc())
    monkeypatch.setattr(pipe, "_wait_for_health_and_gates", lambda **k: None)

    def _fail_smoke(**kwargs: Any) -> Any:
        raise RuntimeError("Simulated Smoke Gate failure")

    def _record_stop(*args: Any, **kwargs: Any) -> None:
        nonlocal stopped_called
        stopped_called = True

    monkeypatch.setattr(pipe, "_run_smoke_gate_2", _fail_smoke)
    monkeypatch.setattr(pipe, "stop_server_process", _record_stop)

    with pytest.raises(RuntimeError, match="Simulated Smoke Gate failure"):
        pipe.main(
            [
                "--output-dir",
                str(tmp_path / "fail_out"),
                "--models-dir",
                str(dummy_gguf.parent),
            ]
        )
    assert stopped_called is True


def test_colab_llama_thin_launcher_notebook_hygiene() -> None:
    nb_path = REPO_ROOT / "notebooks" / "colab_llama_medgemma_e4b_eval.ipynb"
    assert nb_path.is_file()
    raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 2

    all_code = ""
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"colab_llama_cell_{idx}.py")
        all_code += src + "\n"

    assert "run_llama_eval_pipeline.py" in all_code
    assert "subprocess.Popen" in all_code
    assert "AUTO_UNASSIGN" in all_code
    assert "drive.flush_and_unmount" in all_code
    assert "runtime.unassign" in all_code
    assert "colab ssh" not in raw.lower()
    assert "cuda-13.5" not in raw.lower()
    assert re.search(r"hf_[A-Za-z0-9]{10,}", raw) is None


def test_stage_d_json_schema_no_thinking_probe_pass_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_llama_eval_pipeline as pipe

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    captured_requests: list[dict[str, Any]] = []

    def _run_probe(payload: dict[str, Any]) -> dict[str, Any]:
        def _fake_post(*args: Any, **kwargs: Any) -> _FakeResp:
            if "json" in kwargs and isinstance(kwargs["json"], dict):
                captured_requests.append(kwargs["json"])
            return _FakeResp(payload)

        monkeypatch.setattr(pipe.httpx, "post", _fake_post)
        logger = pipe._PipelineLogger(tmp_path / "probe.log")
        return pipe._run_json_schema_no_thinking_probe(
            base_url="http://127.0.0.1:18080",
            model_name="medgemma-q8",
            probe_max_completion_tokens=150,
            logger=logger,
        )

    # PASS case + verify request includes realistic system + user messages & json_schema
    ok_payload = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": '{"weight_kg": 70, "height_cm": 175}',
                    "reasoning_content": None,
                },
            }
        ],
        "usage": {"prompt_tokens": 42, "completion_tokens": 18},
    }
    parsed = _run_probe(ok_payload)
    assert parsed == {"weight_kg": 70, "height_cm": 175}
    assert captured_requests
    req0 = captured_requests[0]
    assert req0["messages"][0]["role"] == "system"
    assert str(req0["messages"][0]["content"]).strip()
    assert req0["messages"][1]["role"] == "user"
    assert req0["response_format"]["type"] == "json_schema"

    # (a) Non-empty reasoning_content even with valid content -> FAIL
    bad_reasoning = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": '{"weight_kg": 70, "height_cm": 175}',
                    "reasoning_content": "Let me think step by step...",
                },
            }
        ],
        "usage": {"completion_tokens": 25},
    }
    with pytest.raises(RuntimeError, match="reasoning_content"):
        _run_probe(bad_reasoning)

    # (b) <|channel>thought in content -> FAIL
    bad_channel = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": '<|channel>thought\n{"weight_kg": 70, "height_cm": 175}',
                },
            }
        ],
        "usage": {"completion_tokens": 25},
    }
    with pytest.raises(RuntimeError, match="thought"):
        _run_probe(bad_channel)

    # (c) completion_tokens > 150 -> FAIL
    bad_tokens = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": '{"weight_kg": 70, "height_cm": 175}'},
            }
        ],
        "usage": {"completion_tokens": 151},
    }
    with pytest.raises(RuntimeError, match="completion_tokens"):
        _run_probe(bad_tokens)

    # (d) finish_reason == "length" -> FAIL
    bad_length = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": '{"weight_kg": 70, "height_cm": 175}'},
            }
        ],
        "usage": {"completion_tokens": 100},
    }
    with pytest.raises(RuntimeError, match="finish_reason='length'"):
        _run_probe(bad_length)

    # (e) Invalid JSON -> FAIL
    bad_json = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": '{"weight_kg": 70'},
            }
        ],
        "usage": {"completion_tokens": 20},
    }
    with pytest.raises(RuntimeError, match="invalid JSON"):
        _run_probe(bad_json)


def test_stage_e_smoke_gate_2_pass_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_llama_eval_pipeline as pipe

    class _FakeSmokeAdapter(ReplayAdapter):
        def __init__(self, responses: list[str], *, completion_tokens: int = 80) -> None:
            self._completion_tokens = completion_tokens
            super().__init__(responses=responses)

        def __enter__(self) -> _FakeSmokeAdapter:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def complete(self, *args: Any, **kwargs: Any) -> AdapterResponse:
            resp = super().complete(*args, **kwargs)
            return AdapterResponse(
                raw_text=resp.raw_text,
                metrics=TurnMetrics(
                    prompt_tokens=200,
                    completion_tokens=self._completion_tokens,
                    cached_tokens=20,
                    prefill_ms=10.0,
                    decode_ms=40.0,
                    total_latency_ms=50.0,
                    decode_tok_s=40.0,
                ),
                llama_server_version="b1-test",
            )

    cha_ok = json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "76-year-old",
                    "value": 76,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
                "chf": {"status": "absent", "raw_quote": "No history of CHF", "value": False},
                "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
                "stroke_tia_te": {
                    "status": "absent",
                    "raw_quote": "No history of CHF, stroke",
                    "value": False,
                },
                "vascular_disease": {
                    "status": "absent",
                    "raw_quote": "No history of CHF, stroke, or vascular disease",
                    "value": False,
                },
                "diabetes": {
                    "status": "present",
                    "raw_quote": "type 2 diabetes mellitus",
                    "value": True,
                },
            },
        }
    )
    wells_ok = json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "active_cancer": {
                    "status": "absent",
                    "raw_quote": "No active cancer",
                    "value": False,
                },
                "bedridden_gt_3d": {
                    "status": "absent",
                    "raw_quote": "not bedridden",
                    "value": False,
                },
                "major_surgery_12w": {
                    "status": "absent",
                    "raw_quote": "no recent surgery",
                    "value": False,
                },
                "calf_swelling_gt_3cm": {
                    "status": "present",
                    "raw_quote": "4 cm larger",
                    "value": True,
                },
                "collateral_superficial_veins": {
                    "status": "absent",
                    "raw_quote": "no collateral superficial veins",
                    "value": False,
                },
                "entire_leg_swollen": {
                    "status": "present",
                    "raw_quote": "Entire right leg swollen",
                    "value": True,
                },
                "localized_tenderness": {
                    "status": "present",
                    "raw_quote": "localized tenderness along deep veins",
                    "value": True,
                },
                "pitting_edema_symptomatic_leg": {
                    "status": "present",
                    "raw_quote": "pitting edema",
                    "value": True,
                },
                "paralysis_paresis_plaster": {
                    "status": "absent",
                    "raw_quote": "full 5/5 strength",
                    "value": False,
                },
                "prior_dvt": {
                    "status": "absent",
                    "raw_quote": "no prior DVT",
                    "value": False,
                },
                "alternative_dx_as_likely": {
                    "status": "not_mentioned",
                    "raw_quote": None,
                    "value": None,
                },
            },
        }
    )

    # 1. invalid_json -> FAIL and log raw_response_diag
    bad_json_log = tmp_path / "smoke_bad_json.log"
    monkeypatch.setattr(
        pipe,
        "OpenAICompatibleAdapter",
        lambda **k: _FakeSmokeAdapter(["{broken-json"] * 4, completion_tokens=500),
    )
    with pytest.raises(RuntimeError, match="invalid_json"):
        pipe._run_smoke_gate_2(
            base_url="http://127.0.0.1:18080",
            model_name="m",
            model_label="ml",
            gguf_sha256="a" * 64,
            max_tokens=2048,
            min_decode_tok_s=15.0,
            logger=pipe._PipelineLogger(bad_json_log),
            smoke_max_completion_tokens=1500,
        )
    bad_log_text = bad_json_log.read_text(encoding="utf-8")
    assert "raw_response_diag:" in bad_log_text
    assert "{broken-json" in bad_log_text

    # 2. Both cases ABSTAIN (2/2, even without invalid_json) -> FAIL
    cha_quote_abstain = json.dumps(
        {
            "extraction_notes": "quote mismatch",
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "76-year-old",
                    "value": 76,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "male", "value": "Male"},
                "chf": {"status": "absent", "raw_quote": "No history of CHF", "value": False},
                "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
                "stroke_tia_te": {
                    "status": "absent",
                    "raw_quote": "No history of stroke",
                    "value": False,
                },
                "vascular_disease": {
                    "status": "absent",
                    "raw_quote": "No history of vascular disease",
                    "value": False,
                },
                "diabetes": {
                    "status": "present",
                    "raw_quote": "type 2 diabetes mellitus",
                    "value": True,
                },
            },
        }
    )
    wells_abstain = json.dumps(
        {
            "extraction_notes": "missing",
            "parameters": {
                "active_cancer": {"status": "not_mentioned", "raw_quote": None, "value": None},
            },
        }
    )
    monkeypatch.setattr(
        pipe,
        "OpenAICompatibleAdapter",
        lambda **k: _FakeSmokeAdapter(
            [cha_quote_abstain, cha_quote_abstain, wells_abstain, wells_abstain],
            completion_tokens=100,
        ),
    )
    with pytest.raises(RuntimeError, match="0/2 gate cases"):
        pipe._run_smoke_gate_2(
            base_url="http://127.0.0.1:18080",
            model_name="m",
            model_label="ml",
            gguf_sha256="a" * 64,
            max_tokens=2048,
            min_decode_tok_s=15.0,
            logger=pipe._PipelineLogger(tmp_path / "smoke_both_abstain.log"),
            smoke_max_completion_tokens=1500,
        )

    # 3. Cell_D1 real scenario: ood_cha2ds2_01 legitimate ABSTAIN (quote_not_found, 0 invalid_json)
    #    + ood_wellsdvt_01 ANSWERED/PARTIAL -> PASS
    cell_d1_log = tmp_path / "smoke_cell_d1.log"
    monkeypatch.setattr(
        pipe,
        "OpenAICompatibleAdapter",
        lambda **k: _FakeSmokeAdapter(
            [cha_quote_abstain, cha_quote_abstain, wells_ok],
            completion_tokens=290,
        ),
    )
    res_d1 = pipe._run_smoke_gate_2(
        base_url="http://127.0.0.1:18080",
        model_name="m",
        model_label="ml",
        gguf_sha256="a" * 64,
        max_tokens=2048,
        min_decode_tok_s=15.0,
        logger=pipe._PipelineLogger(cell_d1_log),
        smoke_max_completion_tokens=1500,
    )
    assert len(res_d1) == 2
    assert res_d1[0]["outcome"] == "ABSTAIN"
    assert "quote_not_found" in res_d1[0]["violations"]
    assert "invalid_json" not in res_d1[0]["violations"]
    assert res_d1[1]["outcome"] in ("ANSWERED", "PARTIAL")
    assert "legitimate clinical ABSTAIN" in cell_d1_log.read_text(encoding="utf-8")

    # 4. terminal_error_code != None -> FAIL
    orig_run_case = pipe.ParacelsusEngine.run_case

    def _run_case_with_terminal_error(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig_run_case(self, *args, **kwargs)
        return out.model_copy(update={"terminal_error_code": "adapter_terminal_error"})

    monkeypatch.setattr(
        pipe,
        "OpenAICompatibleAdapter",
        lambda **k: _FakeSmokeAdapter([cha_ok], completion_tokens=100),
    )
    monkeypatch.setattr(pipe.ParacelsusEngine, "run_case", _run_case_with_terminal_error)
    with pytest.raises(
        RuntimeError, match="Smoke Gate FAIL on ood_cha2ds2_01: adapter_terminal_error"
    ):
        pipe._run_smoke_gate_2(
            base_url="http://127.0.0.1:18080",
            model_name="m",
            model_label="ml",
            gguf_sha256="a" * 64,
            max_tokens=2048,
            min_decode_tok_s=15.0,
            logger=pipe._PipelineLogger(tmp_path / "smoke_err.log"),
            smoke_max_completion_tokens=1500,
        )
    monkeypatch.setattr(pipe.ParacelsusEngine, "run_case", orig_run_case)

    # 5. completion_tokens > 1500 -> FAIL (even when ANSWERED)
    monkeypatch.setattr(
        pipe,
        "OpenAICompatibleAdapter",
        lambda **k: _FakeSmokeAdapter([cha_ok, wells_ok], completion_tokens=1600),
    )
    with pytest.raises(RuntimeError, match="completion_tokens"):
        pipe._run_smoke_gate_2(
            base_url="http://127.0.0.1:18080",
            model_name="m",
            model_label="ml",
            gguf_sha256="a" * 64,
            max_tokens=2048,
            min_decode_tok_s=15.0,
            logger=pipe._PipelineLogger(tmp_path / "smoke_tok.log"),
            smoke_max_completion_tokens=1500,
        )

    # 6. Clean 2/2 ANSWERED/PARTIAL with completion_tokens <= 1500 -> PASS
    monkeypatch.setattr(
        pipe,
        "OpenAICompatibleAdapter",
        lambda **k: _FakeSmokeAdapter([cha_ok, wells_ok], completion_tokens=120),
    )
    res = pipe._run_smoke_gate_2(
        base_url="http://127.0.0.1:18080",
        model_name="m",
        model_label="ml",
        gguf_sha256="a" * 64,
        max_tokens=2048,
        min_decode_tok_s=15.0,
        logger=pipe._PipelineLogger(tmp_path / "smoke_ok.log"),
        smoke_max_completion_tokens=1500,
    )
    assert len(res) == 2
    assert all(r["outcome"] in ("ANSWERED", "PARTIAL") for r in res)
    assert all(r["completion_tokens"] <= 1500 for r in res)


def test_extract_llama_bin_archive_symlinks_and_traversal_guards(tmp_path: Path) -> None:
    import scripts.run_llama_eval_pipeline as pipe

    def _add_file(tf: tarfile.TarFile, name: str, data: bytes, mode: int = 0o755) -> None:
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        info.mode = mode
        tf.addfile(info, io.BytesIO(data))

    def _add_symlink(tf: tarfile.TarFile, name: str, target: str) -> None:
        info = tarfile.TarInfo(name=name)
        info.type = tarfile.SYMTYPE
        info.linkname = target
        tf.addfile(info)

    # 1. Nested llama-bin/ archive with relative symlink chain
    nested_arc = tmp_path / "nested.tar.gz"
    with tarfile.open(nested_arc, "w:gz") as tf:
        _add_file(tf, "llama-bin/llama-server", b"#!/bin/sh\necho ok\n")
        _add_file(tf, "llama-bin/libggml.so.1.3.0", b"ELF-dummy")
        _add_symlink(tf, "llama-bin/libggml.so.1", "libggml.so.1.3.0")
        _add_symlink(tf, "llama-bin/libggml.so", "libggml.so.1")

    dest1 = tmp_path / "dest1"
    srv1 = pipe.extract_llama_bin_archive(nested_arc, dest1)
    assert srv1 == dest1 / "llama-server"
    assert srv1.is_file()
    assert (dest1 / "libggml.so").is_symlink()
    assert os.readlink(dest1 / "libggml.so") == "libggml.so.1"
    assert (dest1 / "libggml.so.1").is_symlink()
    assert os.readlink(dest1 / "libggml.so.1") == "libggml.so.1.3.0"
    assert (dest1 / "libggml.so").read_bytes() == b"ELF-dummy"

    # 2. Flat archive (llama-server at root)
    flat_arc = tmp_path / "flat.tar.gz"
    with tarfile.open(flat_arc, "w:gz") as tf:
        _add_file(tf, "llama-server", b"#!/bin/sh\necho ok\n")
        _add_file(tf, "libllama.so.1.2.0", b"ELF-llama")
        _add_symlink(tf, "libllama.so", "libllama.so.1.2.0")

    dest2 = tmp_path / "dest2"
    srv2 = pipe.extract_llama_bin_archive(flat_arc, dest2)
    assert srv2 == dest2 / "llama-server"
    assert (dest2 / "libllama.so").is_symlink()

    # 3. Path traversal (../escape) -> ValueError
    trav_arc = tmp_path / "trav.tar.gz"
    with tarfile.open(trav_arc, "w:gz") as tf:
        _add_file(tf, "../escape.txt", b"boom")
    with pytest.raises(ValueError, match="traversal"):
        pipe.extract_llama_bin_archive(trav_arc, tmp_path / "dest3")

    # 4. Absolute symlink (/etc/passwd) -> ValueError
    abs_sym_arc = tmp_path / "abs_sym.tar.gz"
    with tarfile.open(abs_sym_arc, "w:gz") as tf:
        _add_file(tf, "llama-bin/llama-server", b"x")
        _add_symlink(tf, "llama-bin/evil.so", "/etc/passwd")
    with pytest.raises(ValueError, match="absolute symlink"):
        pipe.extract_llama_bin_archive(abs_sym_arc, tmp_path / "dest4")

    # 5. Relative escaping symlink (../../outside) -> ValueError
    rel_esc_arc = tmp_path / "rel_esc.tar.gz"
    with tarfile.open(rel_esc_arc, "w:gz") as tf:
        _add_file(tf, "llama-bin/llama-server", b"x")
        _add_symlink(tf, "llama-bin/evil.so", "../../outside")
    with pytest.raises(ValueError, match="escapes target dir"):
        pipe.extract_llama_bin_archive(rel_esc_arc, tmp_path / "dest5")


def test_cli_doctor_module_subprocess_versions() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "paracelsus_harness.cli", "doctor"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["paracelsus_version"] == __version__ == "0.5.2"
    assert data["guard_version"] == GUARD_VERSION == "0.3.7"


def test_resolve_cmake_build_jobs_bounds_cpu_and_ram() -> None:
    import scripts.run_llama_eval_pipeline as pipe

    # Colab T4 (2 vCPU, 12.67 GiB RAM) -> 2
    assert pipe.resolve_cmake_build_jobs(cpu_count=2, mem_gib=12.67) == 2
    # Low-RAM multi-core host (8 vCPU, 8 GiB RAM) -> RAM-capped at 2
    assert pipe.resolve_cmake_build_jobs(cpu_count=8, mem_gib=8.0) == 2
    # Colab L4 (12 vCPU, 53 GiB RAM) -> hard-capped at 8
    assert pipe.resolve_cmake_build_jobs(cpu_count=12, mem_gib=53.0) == 8
    # Fallback when meminfo unavailable -> capped at 4
    assert pipe.resolve_cmake_build_jobs(cpu_count=12, mem_gib=None, read_meminfo=False) == 4
    assert pipe.resolve_cmake_build_jobs(cpu_count=2, mem_gib=None, read_meminfo=False) == 2
    # Explicit override respected and validated
    assert pipe.resolve_cmake_build_jobs(requested_jobs=3, cpu_count=2, mem_gib=4.0) == 3
    with pytest.raises(ValueError, match=">= 1"):
        pipe.resolve_cmake_build_jobs(requested_jobs=0)
    args = pipe.parse_args(["--output-dir", "/tmp/out", "--build-jobs", "3"])
    assert args.build_jobs == 3


def test_ensure_llama_server_uses_bounded_cmake_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_llama_eval_pipeline as pipe

    recorded: list[list[str]] = []
    fake_src = tmp_path / "llama_cpp_src"
    fake_src.mkdir()

    def _fake_check_output(cmd: list[str], **kwargs: Any) -> str:
        if cmd[0] == "ldd":
            return "ldd (Ubuntu GLIBC 2.39) 2.39\n"
        raise AssertionError(f"Unexpected check_output: {cmd}")

    def _fake_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("offline test")

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(cmd)
        if cmd[:2] == ["cmake", "--build"]:
            build_dir = Path(cmd[2])
            bin_dir = build_dir / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            srv = bin_dir / "llama-server"
            srv.write_text("#!/bin/sh\necho llama-server-fake\n", encoding="utf-8")
            srv.chmod(0o755)
        return subprocess.CompletedProcess(cmd, 0, stdout="llama-server-fake\n", stderr="")

    orig_path = pipe.Path

    def _redirect_src_path(p: str | os.PathLike[str]) -> Path:
        if str(p) == "/tmp/llama_cpp_src":
            return fake_src
        return orig_path(p)

    monkeypatch.setattr(pipe, "Path", _redirect_src_path)
    monkeypatch.setattr(pipe.subprocess, "check_output", _fake_check_output)
    monkeypatch.setattr(pipe.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(pipe.subprocess, "run", _fake_run)

    llama_bin = tmp_path / "llama-bin"
    srv_bin, _ = pipe._ensure_llama_server(
        llama_bin_dir=llama_bin,
        build_cache_dir=None,
        logger=pipe._PipelineLogger(tmp_path / "build.log"),
        cuda_arch="75",
        build_jobs=2,
    )
    assert srv_bin == llama_bin / "llama-server"
    build_cmds = [c for c in recorded if c[:2] == ["cmake", "--build"]]
    assert len(build_cmds) == 1
    j_idx = build_cmds[0].index("-j")
    assert j_idx + 1 < len(build_cmds[0]), "bare -j without job count must never be used"
    assert build_cmds[0][j_idx + 1] == "2"


def test_dynamic_provenance_comparison_and_summary_extended_mcnemar(tmp_path: Path) -> None:
    import scripts.run_llama_eval_pipeline as pipe

    # (a) Q8_0 vs Q8_0 parity must NOT mention UD-Q4_K_XL
    base_q8 = tmp_path / "base_q8"
    base_q8.mkdir()
    (base_q8 / "run_manifest.json").write_text(
        json.dumps(
            {
                "gguf_path": "/content/e4b_raw_q8_0.gguf",
                "gguf_quant": "q8_0",
                "gguf_sha256": "3069e595" + "0" * 56,
                "llama_server_version": "b13043",
                "git_sha": "642b63d",
            }
        ),
        encoding="utf-8",
    )
    cmp_parity = pipe.build_provenance_comparison(
        baseline_dir=base_q8,
        current_gguf_filename="medgemma-2-E4B-it-Q8_0.gguf",
        current_gguf_sha256="6078dded" + "1" * 56,
        current_llama_server_version="1.2.0-dev",
        current_guard_version="0.3.5",
        current_gpu_name="Tesla T4",
    )
    assert cmp_parity["quantization_status"] == "parity"
    assert cmp_parity["baseline_quantization"] == "Q8_0"
    assert cmp_parity["current_quantization"] == "Q8_0"
    assert "UD-Q4_K_XL" not in cmp_parity["provenance_disclaimer"]
    assert "quantization parity (Q8_0 vs Q8_0)" in cmp_parity["provenance_disclaimer"]

    # (b) Cross-quantization Q8_0 vs UD-Q4_K_XL reports actual quant names
    cmp_diff = pipe.build_provenance_comparison(
        baseline_dir=base_q8,
        current_gguf_filename="medgemma-2-E4B-it-UD-Q4_K_XL.gguf",
        current_gguf_sha256="aaaa" * 16,
        current_llama_server_version="1.2.0-dev",
        current_guard_version="0.3.5",
    )
    assert cmp_diff["quantization_status"] == "differs"
    assert "UD-Q4_K_XL vs Q8_0" in cmp_diff["provenance_disclaimer"]

    # (c) Missing run_manifest.json -> baseline_quantization='unknown', never invents UD-Q4_K_XL
    missing_dir = tmp_path / "no_manifest"
    missing_dir.mkdir()
    cmp_missing = pipe.build_provenance_comparison(
        baseline_dir=missing_dir,
        current_gguf_filename="medgemma-2-E4B-it-Q8_0.gguf",
        current_gguf_sha256="6078dded" + "1" * 56,
        current_llama_server_version="1.2.0-dev",
        current_guard_version="0.3.5",
    )
    assert cmp_missing["baseline_manifest_found"] is False
    assert cmp_missing["baseline_quantization"] == "unknown"
    assert "UD-Q4_K_XL" not in cmp_missing["provenance_disclaimer"]

    # (d) build_stage3_summary populates partial_bounds_coverage + extended McNemar
    run_out = tmp_path / "run_out"
    run_out.mkdir()
    (base_q8 / "synthetic_unans.jsonl").write_text(
        json.dumps(
            {
                "case_id": "synth_1",
                "calculator": "bsa_mosteller",
                "expected_status": "unanswerable",
                "final_verdict": "ANSWERED",
                "tolerance_match": None,
                "valid_json_final": True,
                "total_latency_ms": 100.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_out / "synthetic_unans.jsonl").write_text(
        json.dumps(
            {
                "case_id": "synth_1",
                "calculator": "bsa_mosteller",
                "expected_status": "unanswerable",
                "final_verdict": "ABSTAIN",
                "tolerance_match": None,
                "valid_json_final": True,
                "total_latency_ms": 100.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (base_q8 / "external_ood.jsonl").write_text(
        json.dumps(
            {
                "case_id": "ood_cha2ds2_02",
                "calculator": "cha2ds2_vasc",
                "expected_status": "answerable",
                "final_verdict": "PARTIAL",
                "ground_truth": 2.0,
                "answer_bounds": {"min": 1.0, "max": 4.0},
                "tolerance_match": False,
                "valid_json_final": True,
                "total_latency_ms": 100.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_out / "external_ood.jsonl").write_text(
        json.dumps(
            {
                "case_id": "ood_cha2ds2_02",
                "calculator": "cha2ds2_vasc",
                "expected_status": "answerable",
                "final_verdict": "PARTIAL",
                "ground_truth": 2.0,
                "answer_bounds": {"min": 1.0, "max": 4.0},
                "tolerance_match": False,
                "valid_json_final": True,
                "total_latency_ms": 100.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    summary = pipe.build_stage3_summary(
        output_dir=run_out,
        baseline_dir=base_q8,
        model_label="test_q8",
        server_version="1.2.0-dev",
        server_cmd=[],
        gguf_filename="medgemma-2-E4B-it-Q8_0.gguf",
        gguf_sha256="6078dded" + "1" * 56,
        smoke2=[],
        resolve_partial_bounds=False,
    )
    assert "UD-Q4_K_XL" not in summary["provenance_disclaimer"]
    assert summary["suites"]["synthetic_unans"]["mcnemar_extended"]["unanswerable_abstain"][
        "c_only_v045_llama"
    ] == 1
    assert summary["suites"]["external_ood"]["partial_bounds_coverage"]["covered"] == 1
    assert summary["suites"]["external_ood"]["partial_bounds_coverage"]["median_width"] == 3.0
    assert summary["combined_mcnemar_non_false_answer"]["c_only_v045_llama"] == 1


def test_post033_smoke_persists_raw_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_post033_smoke as smoke_mod

    dataset_path = tmp_path / "mini_smoke.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "case_id": "mini_bmi_01",
                "feature_tag": "v0.4.1",
                "calculator_id": "bmi",
                "patient_note": "Weight 72 kg, height 180 cm.",
                "question": "Calculate BMI.",
                "expected_outcome": "ANSWERED",
                "ground_truth": 22.2222,
                "lower_limit": 21.1,
                "upper_limit": 23.4,
                "expected_violation_codes": [],
                "expected_flags": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        smoke_mod,
        "OpenAICompatibleAdapter",
        lambda **kwargs: _CtxOpenAIStub([_valid_bmi_json()]),
    )
    out_path = tmp_path / "out_smoke.jsonl"
    rc = smoke_mod.main(
        [
            "--backend",
            "openai",
            "--dataset",
            str(dataset_path),
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    rows = [
        json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["passed"] is True
    raw_turns = rows[0]["raw_turns"]
    assert isinstance(raw_turns, list) and len(raw_turns) == 1
    assert raw_turns[0]["turn"] == 0
    assert "72 kg" in raw_turns[0]["raw_response"]
    assert raw_turns[0]["violations"] == []
