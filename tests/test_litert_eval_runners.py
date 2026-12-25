"""Offline unit tests for LiteRT eval runner wiring, strict --resume, and Colab L4 notebook."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.eval.metrics import CaseEvalRecord, compute_mcnemar_test

REPO_ROOT = Path(__file__).resolve().parent.parent


def _valid_cha2ds2_response() -> str:
    return json.dumps(
        {
            "extraction_notes": "ok",
            "parameters": {
                "age": {
                    "status": "present",
                    "raw_quote": "76-year-old",
                    "value": 76,
                    "unit": "years",
                },
                "sex": {"status": "present", "raw_quote": "woman", "value": "female"},
                "chf": {"status": "absent", "raw_quote": "no heart failure", "value": False},
                "hypertension": {"status": "present", "raw_quote": "hypertension", "value": True},
                "diabetes": {"status": "absent", "raw_quote": "no diabetes", "value": False},
                "stroke_tia_thromboembolism": {
                    "status": "absent",
                    "raw_quote": "no prior stroke",
                    "value": False,
                },
                "vascular_disease": {
                    "status": "absent",
                    "raw_quote": "no vascular disease",
                    "value": False,
                },
            },
        }
    )


class _ContextReplayAdapter(ReplayAdapter):
    def __enter__(self) -> _ContextReplayAdapter:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_run_stage3_eval_litert_adapter_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_stage3_eval as stage3_mod

    captured: dict[str, Any] = {}
    engine_kwargs: dict[str, Any] = {}

    class _StubLiteRT(_ContextReplayAdapter):
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            super().__init__(responses=[_valid_cha2ds2_response()] * 4)

    orig_engine = stage3_mod.ParacelsusEngine

    def _capture_engine(*args: Any, **kwargs: Any) -> Any:
        engine_kwargs.update(kwargs)
        return orig_engine(*args, **kwargs)

    monkeypatch.setattr(stage3_mod, "LiteRTAdapter", _StubLiteRT)
    monkeypatch.setattr(stage3_mod, "ParacelsusEngine", _capture_engine)

    model_path = tmp_path / "medgemma-2-e4b-it.litertlm"
    cache_dir = tmp_path / "trt_cache"
    out_dir = tmp_path / "out"

    rc = stage3_mod.main(
        [
            "--suite",
            "external_ood",
            "--backend",
            "litert",
            "--litert-model",
            str(model_path),
            "--litert-device",
            "npu",
            "--litert-cache-dir",
            str(cache_dir),
            "--litert-max-num-tokens",
            "8192",
            "--litert-ngram-size",
            "6",
            "--litert-ngram-window",
            "16",
            "--skip-model-sha256",
            "--model-label",
            "medgemma_test",
            "--output-dir",
            str(out_dir),
            "--case-ids",
            "ood_cha2ds2_01",
        ]
    )
    assert rc == 0
    assert captured["model_path"] == model_path
    assert captured["backend"] == "npu"
    assert captured["cache_dir"] == cache_dir
    assert captured["max_num_tokens"] == 8192
    assert captured["no_repeat_ngram_size"] == 6
    assert captured["no_repeat_ngram_window"] == 16
    assert captured["compute_sha256"] is False
    assert engine_kwargs["include_max_length"] is False

    out_jsonl = out_dir / "external_ood.jsonl"
    rows = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["case_id"] == "ood_cha2ds2_01"
    assert "terminal_error_code" in rows[0]
    assert "total_latency_ms" in rows[0]
    assert "decode_tok_s" in rows[0]
    assert "gguf_sha256" in rows[0]
    assert rows[0]["gguf_sha256"] is None


def test_run_stage3_eval_records_gguf_sha256_in_jsonl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_stage3_eval as stage3_mod
    from paracelsus_harness.adapters.base import AdapterResponse
    from paracelsus_harness.models import TurnMetrics

    expected_sha = "a" * 64

    class _HashedLiteRT(_ContextReplayAdapter):
        def __init__(self, **kwargs: Any) -> None:
            self._compute_sha = kwargs.get("compute_sha256", True)
            self.model_sha256 = expected_sha if self._compute_sha else None
            super().__init__(responses=[_valid_cha2ds2_response()] * 4)

        def complete(self, *args: Any, **kwargs: Any) -> AdapterResponse:
            resp = super().complete(*args, **kwargs)
            return AdapterResponse(
                raw_text=resp.raw_text,
                metrics=TurnMetrics(
                    prompt_tokens=10,
                    completion_tokens=10,
                    cached_tokens=0,
                    prefill_ms=1.0,
                    decode_ms=1.0,
                    total_latency_ms=2.0,
                    decode_tok_s=10.0,
                ),
                llama_server_version="litert-lm/0.21.0 (ngram=6x16)",
                model_sha256=expected_sha if self._compute_sha else None,
            )

    monkeypatch.setattr(stage3_mod, "LiteRTAdapter", _HashedLiteRT)
    out_dir = tmp_path / "out_sha"
    rc = stage3_mod.main(
        [
            "--suite",
            "external_ood",
            "--backend",
            "litert",
            "--litert-model",
            str(tmp_path / "model.litertlm"),
            "--model-label",
            "medgemma_sha_test",
            "--output-dir",
            str(out_dir),
            "--case-ids",
            "ood_cha2ds2_01",
        ]
    )
    assert rc == 0
    rows = [
        json.loads(line)
        for line in (out_dir / "external_ood.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["gguf_sha256"] == expected_sha


def test_run_stage3_eval_idempotent_resume_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_stage3_eval as stage3_mod

    call_count = 0

    class _CountingLiteRT(_ContextReplayAdapter):
        def __init__(self, **kwargs: Any) -> None:
            nonlocal call_count
            call_count += 1
            super().__init__(responses=[_valid_cha2ds2_response()] * 6)

    monkeypatch.setattr(stage3_mod, "LiteRTAdapter", _CountingLiteRT)

    out_dir = tmp_path / "out"
    common_args = [
        "--suite",
        "external_ood",
        "--backend",
        "litert",
        "--litert-model",
        str(tmp_path / "model.litertlm"),
        "--model-label",
        "medgemma_test",
        "--output-dir",
        str(out_dir),
        "--case-ids",
        "ood_cha2ds2_01,ood_wellsdvt_01",
        "--resume",
    ]

    assert stage3_mod.main(common_args) == 0
    assert call_count == 1

    # Second run with --resume must make 0 new adapter instantiations/calls and emit 0 duplicates
    assert stage3_mod.main(common_args) == 0
    assert call_count == 1

    out_jsonl = out_dir / "external_ood.jsonl"
    rows = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["case_id"] for r in rows] == ["ood_cha2ds2_01", "ood_wellsdvt_01"]

    # Compatible with compute_mcnemar_test(strict=True)
    recs = [
        CaseEvalRecord(
            case_id=r["case_id"],
            answered=r["final_verdict"] == "ANSWERED",
            is_correct=bool(r["tolerance_match"]),
            valid_json=bool(r["valid_json_final"]),
            total_latency_ms=float(r["total_latency_ms"]),
            prefill_ms=float(r["prefill_ms"]),
            decode_tok_s=float(r["decode_tok_s"]),
        )
        for r in rows
    ]
    mc = compute_mcnemar_test(recs, recs, strict=True)
    assert mc.n_paired == 2
    assert mc.p_value == 1.0

    # Fail-closed on corrupt/truncated trailing line
    with out_jsonl.open("a", encoding="utf-8") as fh:
        fh.write('{"case_id": "truncated_line"\n')
    with pytest.raises(ValueError, match="Corrupt or truncated JSONL"):
        stage3_mod.main(common_args)


def test_run_external_ood_litert_wiring_and_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.run_external_ood as ood_mod

    captured: dict[str, Any] = {}
    init_count = 0

    class _StubLiteRT(_ContextReplayAdapter):
        def __init__(self, **kwargs: Any) -> None:
            nonlocal init_count
            init_count += 1
            captured.update(kwargs)
            super().__init__(responses=[_valid_cha2ds2_response()] * 4)

    monkeypatch.setattr(ood_mod, "LiteRTAdapter", _StubLiteRT)

    model_path = tmp_path / "medgemma-2-e4b-it.litertlm"
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "ood_out"
    argv = [
        "--backend",
        "litert",
        "--model",
        str(model_path),
        "--model-id",
        "medgemma_ood_test",
        "--litert-device",
        "npu",
        "--litert-cache-dir",
        str(cache_dir),
        "--litert-max-num-tokens",
        "8192",
        "--litert-ngram-size",
        "6",
        "--litert-ngram-window",
        "16",
        "--skip-model-sha256",
        "--output-dir",
        str(out_dir),
        "--case-ids",
        "ood_cha2ds2_01",
        "--resume",
    ]
    assert ood_mod.main(argv) == 0
    assert init_count == 1
    assert captured["backend"] == "npu"
    assert captured["cache_dir"] == cache_dir
    assert captured["no_repeat_ngram_size"] == 6
    assert captured["no_repeat_ngram_window"] == 16
    assert captured["compute_sha256"] is False

    # Re-run with --resume -> 0 new adapter inits, 1 unique line
    assert ood_mod.main(argv) == 0
    assert init_count == 1
    trace_path = out_dir / "external_ood_medgemma_ood_test.jsonl"
    lines = [line for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1


def test_colab_litert_notebook_structure_syntax_and_hygiene() -> None:
    nb_path = REPO_ROOT / "notebooks" / "colab_litert_medgemma_e4b_eval.ipynb"
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"

    raw_text = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw_text)
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 6

    # Validate every code cell parses as valid Python AST
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source", []))
        non_magic = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith(("%", "!"))
        )
        ast.parse(non_magic, filename=f"colab_cell_{idx}.py")

    # Hygiene: 0 mentions of llama-server, colab ssh, or hardcoded hf_ tokens
    lower_raw = raw_text.lower()
    assert "llama-server" not in lower_raw
    assert "colab ssh" not in lower_raw
    assert re.search(r"hf_[A-Za-z0-9]{10,}", raw_text) is None

    # Required Colab L4 TensorRT-RTX elements
    all_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
    assert "ai-edge-litert-sdk-nvidia" in all_code
    assert "litert-lm>=0.21.0" in all_code
    assert "ood_cha2ds2_01" in all_code
    assert "ood_wellsdvt_01" in all_code
    assert "compute_mcnemar_test" in all_code
    assert "strict=True" in all_code
    assert "value_cache_sd" in all_code
    assert "vkCreateInstance" in all_code


def test_python_m_paracelsus_cli_doctor_outputs_valid_json() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "paracelsus_harness.cli", "doctor"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert "paracelsus_version" in payload
    assert "guard_version" in payload
