#!/usr/bin/env python3
"""Isolated resumable Google Colab L4 runner for Paracelsus (T018 / T019).

Strictly outside `paracelsus_harness/` (zero Colab/SSH dependencies in the core package).
SECURITY: NEVER pass real PHI to Colab. Only public de-identified MedCalc-Bench-Verified slices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LLAMA_CPP_RELEASE_TAG = "b13043"
LLAMA_CPP_BIN_ASSET = f"llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CPP_CUDART_ASSET = f"cudart-llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
COLAB_SSH_KEY = os.path.expanduser("~/.ssh/colab_ed25519")
COLAB_BIN = os.path.expanduser("~/.local/bin/colab")
CHECKPOINT_EVERY_N = 25


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Pinned unsloth UD-Q4_K_XL GGUF artifact (text-only, no mmproj)."""

    key: str
    repo_id: str
    commit_sha: str
    filename: str
    approx_gb: float


PINNED_MODELS: dict[str, ModelArtifact] = {
    "medgemma-2-E4B": ModelArtifact(
        key="medgemma-2-E4B",
        repo_id="unsloth/medgemma-2-E4B-it-GGUF",
        commit_sha="2b6419abdd5464520b48c3e62415c9f18e5dd2c2",
        filename="medgemma-2-E4B-it-UD-Q4_K_XL.gguf",
        approx_gb=4.77,
    ),
    "medgemma-2-26B-A4B": ModelArtifact(
        key="medgemma-2-26B-A4B",
        repo_id="unsloth/medgemma-2-26B-A4B-it-GGUF",
        commit_sha="355d36e82e0e1758b3c956f283d9352ea75d6d15",
        filename="medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf",
        approx_gb=15.84,
    ),
    "gemma-4-E4B": ModelArtifact(
        key="gemma-4-E4B",
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        commit_sha="bfc15c382204943c3a8fff0c750b94ae2364d7a3",
        filename="gemma-4-E4B-it-UD-Q4_K_XL.gguf",
        approx_gb=4.77,
    ),
    "gemma-4-26B-A4B": ModelArtifact(
        key="gemma-4-26B-A4B",
        repo_id="unsloth/gemma-4-26B-A4B-it-GGUF",
        commit_sha="c099eb48e663fd284577b04978a94ffccb261841",
        filename="gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        approx_gb=15.84,
    ),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _query_nvidia_smi_vram_mb() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "gpu_name": parts[0],
            "memory_used_mb": int(parts[1]),
            "memory_total_mb": int(parts[2]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _install_llama_server(bin_dir: Path) -> Path:
    """Download prebuilt llama.cpp CUDA 12.8 binary for Ubuntu x64."""
    server_path = bin_dir / "llama-server"
    if server_path.exists():
        return server_path

    bin_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_RELEASE_TAG}"
    tar_path = bin_dir / LLAMA_CPP_BIN_ASSET
    print(f"[worker] Downloading {LLAMA_CPP_BIN_ASSET}...", flush=True)
    subprocess.run(
        ["curl", "-fsSL", f"{base_url}/{LLAMA_CPP_BIN_ASSET}", "-o", str(tar_path)],
        check=True,
    )
    subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(bin_dir)], check=True)
    tar_path.unlink(missing_ok=True)

    # Locate llama-server inside extracted tree
    found = list(bin_dir.rglob("llama-server"))
    if not found:
        raise FileNotFoundError(f"llama-server not found under {bin_dir}")
    actual_server = found[0]
    actual_dir = actual_server.parent

    # Check shared libs on BOTH llama-server and dlopen'd libggml-cuda.so
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{actual_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    targets = [actual_server]
    cuda_so = actual_dir / "libggml-cuda.so"
    if cuda_so.exists():
        targets.append(cuda_so)
    ldd_combined = ""
    for t in targets:
        ldd_combined += subprocess.run(
            ["ldd", str(t)], capture_output=True, text=True, env=env, check=False
        ).stdout
    if "not found" in ldd_combined:
        print(
            f"[worker] Missing CUDA shared libs detected; downloading {LLAMA_CPP_CUDART_ASSET}...",
            flush=True,
        )
        cudart_tar = bin_dir / LLAMA_CPP_CUDART_ASSET
        cudart_tmp = bin_dir / "_cudart_extract"
        cudart_tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["curl", "-fsSL", f"{base_url}/{LLAMA_CPP_CUDART_ASSET}", "-o", str(cudart_tar)],
            check=True,
        )
        subprocess.run(["tar", "-xzf", str(cudart_tar), "-C", str(cudart_tmp)], check=True)
        cudart_tar.unlink(missing_ok=True)
        for lib_file in cudart_tmp.rglob("*.so*"):
            dest = actual_dir / lib_file.name
            if not dest.exists():
                shutil.move(str(lib_file), str(dest))
        shutil.rmtree(cudart_tmp, ignore_errors=True)

    # Verify CUDA backend is visible to llama-server before loading any model
    dev_proc = subprocess.run(
        [str(actual_server), "--list-devices"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    dev_out = (dev_proc.stdout + "\n" + dev_proc.stderr).strip()
    print(f"[worker] llama-server --list-devices:\n{dev_out}", flush=True)
    if "CUDA" not in dev_out:
        raise RuntimeError(f"CUDA backend not available in llama-server!\n{dev_out}")

    return actual_server


def _download_gguf(artifact: ModelArtifact, cache_dir: Path) -> tuple[Path, str]:
    """Download pinned UD-Q4_K_XL GGUF with Xet high performance (no mmproj, no drivemount)."""
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import hf_hub_download

    print(
        f"[worker] Downloading {artifact.repo_id}@{artifact.commit_sha[:8]} "
        f"({artifact.filename}, ~{artifact.approx_gb} GB)...",
        flush=True,
    )
    local_path = Path(
        hf_hub_download(
            repo_id=artifact.repo_id,
            filename=artifact.filename,
            revision=artifact.commit_sha,
            cache_dir=str(cache_dir),
            token=os.environ.get("HF_TOKEN") or None,
        )
    )
    sha256 = _sha256_file(local_path)
    print(f"[worker] Downloaded {local_path.name} sha256={sha256[:16]}...", flush=True)
    return local_path, sha256


def _start_llama_server(
    server_bin: Path, gguf_path: Path, port: int = 18080, ctx_size: int = 8192
) -> tuple[subprocess.Popen[str], str, Path]:
    """Launch llama-server with Paracelsus canonical flags and wait until /health is 200."""
    import httpx

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{server_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"

    ver_proc = subprocess.run(
        [str(server_bin), "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    server_version = (ver_proc.stdout + "\n" + ver_proc.stderr).strip().splitlines()[0]

    log_path = Path(f"/tmp/llama_server_{port}.log")
    cmd = [
        str(server_bin),
        "--model",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "--ctx-size",
        str(ctx_size),
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--parallel",
        "1",
        "--reasoning-budget",
        "0",
    ]
    print(f"[worker] Starting llama-server: {' '.join(cmd)}", flush=True)
    log_handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, text=True, env=env)

    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            log_handle.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if r.status_code == 200:
                print(f"[worker] llama-server healthy ({server_version})", flush=True)
                return proc, server_version, log_path
        except Exception:
            pass
        time.sleep(1.5)

    proc.terminate()
    raise TimeoutError("Timed out waiting for llama-server /health")


def _load_completed_case_ids(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            cid = row.get("case_id")
            if isinstance(cid, str):
                done.add(cid)
        except json.JSONDecodeError:
            continue
    return done


def _assert_eval_key_order(raw_text: str) -> list[str]:
    """Assert raw JSON keys preserve extraction_notes -> parameters -> z_model_calculated_answer."""
    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise AssertionError(f"Expected JSON object, got {type(parsed).__name__}")
    keys = list(parsed.keys())
    expected = ["extraction_notes", "parameters", "z_model_calculated_answer"]
    if keys != expected:
        raise AssertionError(f"Key order mismatch: got {keys}, expected {expected}")
    return keys


def _run_model_smoke_gate2(
    *,
    artifact: ModelArtifact,
    server_bin: Path,
    dev_cases: list[dict[str, Any]],
    out_dir: Path,
    max_cases: int,
    resume: bool,
) -> dict[str, Any]:
    from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
    from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
    from paracelsus_harness.eval.grader import grade_prediction

    cache_dir = Path("/content/hf_cache")
    gguf_path, gguf_sha256 = _download_gguf(artifact, cache_dir)
    proc, server_version, log_path = _start_llama_server(server_bin, gguf_path)

    try:
        vram_loaded = _query_nvidia_smi_vram_mb()
        print(f"[worker][{artifact.key}] VRAM after load: {vram_loaded}", flush=True)
        if vram_loaded.get("memory_used_mb", 0) < 1500:
            raise RuntimeError(f"GPU offload failed (VRAM too low): {vram_loaded}")
        base_url = "http://127.0.0.1:18080"

        # Pick 2 consecutive cases of the same calculator for KV-cache & maxLength A/B probe
        by_calc: dict[str, list[dict[str, Any]]] = {}
        for c in dev_cases:
            by_calc.setdefault(c["calculator_id"], []).append(c)
        pair_calc = next(cid for cid, items in by_calc.items() if len(items) >= 2)
        probe_pair = by_calc[pair_calc][:2]

        probe_results: dict[str, Any] = {}
        # Run without_maxLength FIRST (fast GBNF baseline) before the 36-case loop.
        # Run with_maxLength AFTER the loop right before proc.terminate(), because
        # llama.cpp json-schema-to-grammar maxLength blowups can wedge slot 0 even
        # after the client closes the HTTP socket.
        with OpenAICompatibleAdapter(
            base_url=base_url, model=artifact.repo_id, timeout_sec=120.0
        ) as probe_adapter:
            eng = ParacelsusEngine(
                probe_adapter,
                model_id=artifact.repo_id,
                max_repair_turns=0,
                include_max_length=False,
                gguf_sha256=gguf_sha256,
            )
            runs = []
            for idx, item in enumerate(probe_pair):
                out = eng.run_case(
                    case_id=f"probe_without_maxLength_{idx}_{item['row_number']}",
                    calculator_id=item["calculator_id"],
                    patient_note=item["patient_note"],
                    question=item["question"],
                    temporal_mode="admission_baseline",
                    missing_criterion_policy="benchmark_zero_fill",
                    mode="eval",
                )
                t0 = out.turns[0]
                thought_hits = t0.raw_response_text.count("<|channel>thought")
                if thought_hits > 0:
                    raise AssertionError(
                        "Found <|channel>thought in raw output (without_maxLength)"
                    )
                key_order = _assert_eval_key_order(t0.raw_response_text)
                runs.append(
                    {
                        "row_number": item["row_number"],
                        "calculator_id": item["calculator_id"],
                        "key_order": key_order,
                        "thought_hits": thought_hits,
                        "valid_json": t0.valid_json,
                        "prompt_tokens": t0.metrics.prompt_tokens,
                        "completion_tokens": t0.metrics.completion_tokens,
                        "cached_tokens": t0.metrics.cached_tokens,
                        "prefill_ms": round(t0.metrics.prefill_ms, 2),
                        "decode_ms": round(t0.metrics.decode_ms, 2),
                        "decode_tok_s": round(t0.metrics.decode_tok_s, 2),
                        "outcome": out.outcome,
                        "calculated_answer": out.calculated_answer,
                        "z_model_calculated_answer": out.z_model_calculated_answer,
                    }
                )
            probe_results["without_maxLength"] = runs

        with OpenAICompatibleAdapter(
            base_url=base_url, model=artifact.repo_id, timeout_sec=180.0
        ) as adapter:
            # Select stratified subset (or full 36 dev cases) for live Repair + temporal_mode smoke
            selected: list[dict[str, Any]] = []
            if max_cases >= len(dev_cases):
                selected = list(dev_cases)
            else:
                for cid in sorted(by_calc.keys()):
                    selected.append(by_calc[cid][0])
                selected = selected[:max_cases]

            jsonl_path = out_dir / f"dev_smoke_{artifact.key.lower().replace('-', '_')}.jsonl"
            done_ids = _load_completed_case_ids(jsonl_path) if resume else set()
            if not resume and jsonl_path.exists():
                jsonl_path.unlink()

            use_ml = False

            engine = ParacelsusEngine(
                adapter,
                model_id=artifact.repo_id,
                max_repair_turns=2,
                include_max_length=use_ml,
                gguf_sha256=gguf_sha256,
            )

            stats = {
                "n_cases": len(selected),
                "n_answered": 0,
                "n_abstain": 0,
                "n_correct": 0,
                "n_false_answers": 0,
                "n_z_correct": 0,
                "n_repair_triggered": 0,
                "n_repair_recovered_correct": 0,
                "n_repair_regressed": 0,
                "n_temporal_mismatch_violations": 0,
                "n_thought_leaks": 0,
                "key_order_assert_passed": True,
                "decode_tok_s_samples": [],
                "prefill_ms_samples": [],
            }

            for i, item in enumerate(selected, start=1):
                cid = str(item["row_number"])
                if cid in done_ids:
                    continue
                out = engine.run_case(
                    case_id=cid,
                    calculator_id=item["calculator_id"],
                    patient_note=item["patient_note"],
                    question=item["question"],
                    temporal_mode="admission_baseline",
                    missing_criterion_policy="benchmark_zero_fill",
                    mode="eval",
                )
                append_trace_jsonl(out, jsonl_path)

                t0 = out.turns[0]
                if "<|channel>thought" in t0.raw_response_text:
                    stats["n_thought_leaks"] += 1
                if t0.valid_json:
                    _assert_eval_key_order(t0.raw_response_text)

                is_corr = grade_prediction(
                    out.calculated_answer,
                    ground_truth=item["ground_truth"],
                    lower_limit=item["lower_limit"],
                    upper_limit=item["upper_limit"],
                )
                z_corr = grade_prediction(
                    out.z_model_calculated_answer,
                    ground_truth=item["ground_truth"],
                    lower_limit=item["lower_limit"],
                    upper_limit=item["upper_limit"],
                )
                if z_corr:
                    stats["n_z_correct"] += 1
                if out.outcome == "ANSWERED":
                    stats["n_answered"] += 1
                    if is_corr:
                        stats["n_correct"] += 1
                    else:
                        stats["n_false_answers"] += 1
                else:
                    stats["n_abstain"] += 1

                if len(out.turns) > 1:
                    stats["n_repair_triggered"] += 1
                    if out.outcome == "ANSWERED" and is_corr:
                        stats["n_repair_recovered_correct"] += 1
                    elif out.outcome == "ANSWERED" and not is_corr:
                        stats["n_repair_regressed"] += 1

                for tr in out.turns:
                    for v in tr.guard_result.violations:
                        if v.code == "temporal_mismatch":
                            stats["n_temporal_mismatch_violations"] += 1

                stats["decode_tok_s_samples"].append(t0.metrics.decode_tok_s)
                stats["prefill_ms_samples"].append(t0.metrics.prefill_ms)

                if i % CHECKPOINT_EVERY_N == 0 or i == len(selected):
                    print(
                        f"[worker][{artifact.key}] progress {i}/{len(selected)} "
                        f"ans={stats['n_answered']} corr={stats['n_correct']} "
                        f"far={stats['n_false_answers']} repair={stats['n_repair_triggered']}",
                        flush=True,
                    )
                    if i % CHECKPOINT_EVERY_N == 0:
                        print(f"CHECKPOINT_SYNC_FILE:{jsonl_path.name}", flush=True)

        vram_peak = _query_nvidia_smi_vram_mb()

        # Run bounded 1-case with_maxLength A/B probe AFTER the main smoke loop so
        # any llama.cpp GBNF maxLength stall cannot wedge slot 0 before real cases finish.
        with OpenAICompatibleAdapter(
            base_url=base_url, model=artifact.repo_id, timeout_sec=30.0
        ) as ml_adapter:
            ml_eng = ParacelsusEngine(
                ml_adapter,
                model_id=artifact.repo_id,
                max_repair_turns=0,
                include_max_length=True,
                gguf_sha256=gguf_sha256,
            )
            try:
                item0 = probe_pair[0]
                out_ml = ml_eng.run_case(
                    case_id=f"probe_with_maxLength_0_{item0['row_number']}",
                    calculator_id=item0["calculator_id"],
                    patient_note=item0["patient_note"],
                    question=item0["question"],
                    temporal_mode="admission_baseline",
                    missing_criterion_policy="benchmark_zero_fill",
                    mode="eval",
                )
                t0_ml = out_ml.turns[0]
                probe_results["with_maxLength"] = [
                    {
                        "row_number": item0["row_number"],
                        "calculator_id": item0["calculator_id"],
                        "valid_json": t0_ml.valid_json,
                        "decode_tok_s": round(t0_ml.metrics.decode_tok_s, 2),
                        "prefill_ms": round(t0_ml.metrics.prefill_ms, 2),
                        "decode_ms": round(t0_ml.metrics.decode_ms, 2),
                    }
                ]
            except Exception as exc:
                print(
                    f"[worker][{artifact.key}] post-loop with_maxLength probe failed ({exc!r})",
                    flush=True,
                )
                probe_results["with_maxLength"] = {"error": repr(exc), "timeout_sec": 30.0}

        toks = stats.pop("decode_tok_s_samples")
        prefills = stats.pop("prefill_ms_samples")
        stats["mean_decode_tok_s"] = round(sum(toks) / len(toks), 2) if toks else 0.0
        stats["mean_prefill_ms"] = round(sum(prefills) / len(prefills), 2) if prefills else 0.0

        return {
            "model_key": artifact.key,
            "repo_id": artifact.repo_id,
            "commit_sha": artifact.commit_sha,
            "filename": artifact.filename,
            "gguf_sha256": gguf_sha256,
            "llama_server_version": server_version,
            "include_max_length_used": use_ml,
            "vram_after_load": vram_loaded,
            "vram_after_run": vram_peak,
            "probes": probe_results,
            "dev_smoke_stats": stats,
            "jsonl_file": jsonl_path.name,
        }
    except Exception:
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            print(f"[worker][{artifact.key}] llama-server log tail:\n{tail}", flush=True)
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        # Free disk space on Colab before downloading next large GGUF
        if gguf_path.exists():
            try:
                gguf_path.unlink()
            except OSError:
                pass


def _cmd_worker(args: argparse.Namespace) -> int:
    work_dir = Path("/content/paracelsus_work")
    out_dir = Path("/content/runs/smoke_gate2")
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(work_dir))

    dev_cases = [
        json.loads(line)
        for line in (work_dir / "dev_cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"[worker] Loaded {len(dev_cases)} dev cases (zero holdout files present).", flush=True)

    server_bin = _install_llama_server(Path("/content/llama_bin"))
    manifest: dict[str, Any] = {
        "gate": "Gate 2 (T019 dev smoke)",
        "llama_cpp_release": LLAMA_CPP_RELEASE_TAG,
        "gpu_initial": _query_nvidia_smi_vram_mb(),
        "models": {},
    }

    model_plan: list[tuple[str, int]] = [
        ("medgemma-2-E4B", args.e4b_cases),
        ("medgemma-2-26B-A4B", args.a4b_cases),
    ]
    for model_key, max_cases in model_plan:
        if max_cases <= 0:
            continue
        artifact = PINNED_MODELS[model_key]
        res = _run_model_smoke_gate2(
            artifact=artifact,
            server_bin=server_bin,
            dev_cases=dev_cases,
            out_dir=out_dir,
            max_cases=max_cases,
            resume=args.resume,
        )
        manifest["models"][model_key] = res
        (out_dir / "smoke_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    print("[worker] Smoke Gate 2 complete.", flush=True)
    return 0


def _export_split_cases_jsonl(repo_root: Path, dest: Path, split: str) -> int:
    sys.path.insert(0, str(repo_root))
    from paracelsus_harness.eval.dataset import load_dev_cases, load_holdout_cases

    manifest_path = repo_root / "paracelsus_harness" / "specs" / "dataset_manifest.json"
    if split == "holdout":
        cases = load_holdout_cases(
            test_csv=repo_root / "data" / "medcalc_bench_verified" / "test_data.csv",
            manifest_path=manifest_path,
            include_note=True,
        )
    else:
        cases = load_dev_cases(
            train_csv=repo_root / "data" / "medcalc_bench_verified" / "train_data.csv",
            manifest_path=manifest_path,
            include_note=True,
        )
    with dest.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(
                json.dumps(
                    {
                        "row_number": c.row_number,
                        "medcalc_id": c.medcalc_id,
                        "calculator_id": c.calculator_id,
                        "note_id": c.note_id,
                        "question": c.question,
                        "patient_note": c.patient_note,
                        "ground_truth": c.ground_truth,
                        "lower_limit": c.lower_limit,
                        "upper_limit": c.upper_limit,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return len(cases)


def _export_dev_cases_jsonl(repo_root: Path, dest: Path) -> int:
    return _export_split_cases_jsonl(repo_root, dest, "dev")


def _cmd_orchestrate(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    local_out = repo_root / "runs" / "smoke_gate2"
    local_out.mkdir(parents=True, exist_ok=True)
    session = args.session

    def _stop_session() -> None:
        print(f"[orchestrate] Stopping Colab session '{session}'...", flush=True)
        subprocess.run(
            [COLAB_BIN, "--auth=oauth2", "stop", "-s", session],
            check=False,
        )

    def _handle_sig(signum: int, _frame: Any) -> None:
        _stop_session()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    with tempfile.TemporaryDirectory(prefix="paracelsus_colab_") as tmp:
        tmp_path = Path(tmp)
        dev_jsonl = tmp_path / "dev_cases.jsonl"
        n_dev = _export_dev_cases_jsonl(repo_root, dev_jsonl)
        print(f"[orchestrate] Exported {n_dev} dev cases (holdout untouched).", flush=True)

        bundle_path = tmp_path / "paracelsus_bundle.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(repo_root / "paracelsus_harness", arcname="paracelsus_harness")
            tar.add(repo_root / "runners" / "colab_l4.py", arcname="runners/colab_l4.py")
            tar.add(dev_jsonl, arcname="dev_cases.jsonl")

        if args.reuse_session:
            print(
                f"[orchestrate] Reusing existing Colab session '{session}'...",
                flush=True,
            )
        else:
            print(
                f"[orchestrate] Provisioning Colab {args.gpu} session '{session}'...",
                flush=True,
            )
            subprocess.run(
                [COLAB_BIN, "--auth=oauth2", "new", "-s", session, "--gpu", args.gpu],
                check=True,
            )
        try:
            print("[orchestrate] Uploading bundle to /content/...", flush=True)
            subprocess.run(
                [
                    COLAB_BIN,
                    "--auth=oauth2",
                    "upload",
                    "-s",
                    session,
                    str(bundle_path),
                    "/content/paracelsus_bundle.tar.gz",
                ],
                check=True,
            )

            remote_cmd = (
                "set -euo pipefail; "
                "mkdir -p /content/paracelsus_work && "
                "tar -xzf /content/paracelsus_bundle.tar.gz -C /content/paracelsus_work && "
                "pip -q install --upgrade pydantic httpx typer huggingface_hub hf_transfer && "
                f"python3 -u /content/paracelsus_work/runners/colab_l4.py worker "
                f"--e4b-cases {args.e4b_cases} --a4b-cases {args.a4b_cases}"
                + (" --resume" if args.resume else "")
            )
            print("[orchestrate] Running worker over colab ssh...", flush=True)
            ssh_proc = subprocess.Popen(
                [
                    COLAB_BIN,
                    "--auth=oauth2",
                    "ssh",
                    "-s",
                    session,
                    "-i",
                    COLAB_SSH_KEY,
                    "--",
                    "bash",
                    "-lc",
                    remote_cmd,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert ssh_proc.stdout is not None
            for line in ssh_proc.stdout:
                print(line, end="", flush=True)
                stripped = line.strip()
                if stripped.startswith("CHECKPOINT_SYNC_FILE:"):
                    ckpt_name = stripped.split(":", 1)[1].strip()
                    subprocess.run(
                        [
                            COLAB_BIN,
                            "--auth=oauth2",
                            "download",
                            "-s",
                            session,
                            f"/content/runs/smoke_gate2/{ckpt_name}",
                            str(local_out / ckpt_name),
                        ],
                        check=False,
                    )
            rc = ssh_proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, "colab ssh worker")
        finally:
            print("[orchestrate] Downloading traces and smoke_manifest.json...", flush=True)
            for fname in (
                "smoke_manifest.json",
                "dev_smoke_medgemma_2_e4b.jsonl",
                "dev_smoke_medgemma_2_26b_a4b.jsonl",
            ):
                subprocess.run(
                    [
                        COLAB_BIN,
                        "--auth=oauth2",
                        "download",
                        "-s",
                        session,
                        f"/content/runs/smoke_gate2/{fname}",
                        str(local_out / fname),
                    ],
                    check=False,
                )
            _stop_session()

    print("[orchestrate] Verifying active Colab sessions:", flush=True)
    subprocess.run([COLAB_BIN, "--auth=oauth2", "sessions"], check=False)
    return 0


def _parse_model_list(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(PINNED_MODELS.keys())
    selected = [m.strip() for m in raw.split(",") if m.strip()]
    unknown = [m for m in selected if m not in PINNED_MODELS]
    if unknown:
        raise ValueError(f"Unknown model key(s): {unknown}. Valid: {list(PINNED_MODELS.keys())}")
    return selected


def _detect_git_commit(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        return out or None
    except Exception:
        return None


def _run_model_ablation(
    *,
    artifact: ModelArtifact,
    server_bin: Path,
    cases: list[dict[str, Any]],
    out_dir: Path,
    resume: bool,
    run_m0: bool,
    run_m123: bool = True,
    m0_max_tokens: int = 1024,
    ctx_size: int = 8192,
    missing_criterion_policy: str = "benchmark_zero_fill",
) -> dict[str, Any]:
    """Run resumable M1/M2/M3 (+ optional M0) ablation for one pinned GGUF on Colab GPU."""
    from typing import cast

    from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
    from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
    from paracelsus_harness.eval.grader import parse_m0_answer
    from paracelsus_harness.models import MissingCriterionPolicy
    from paracelsus_harness.prompts import build_m0_prompt

    models_dir = Path("/content/hf_cache")
    gguf_path, gguf_sha256 = _download_gguf(artifact, models_dir)

    port = 18080
    proc, server_version, log_path = _start_llama_server(
        server_bin, gguf_path, port=port, ctx_size=ctx_size
    )
    vram_loaded = _query_nvidia_smi_vram_mb()
    print(f"[worker][{artifact.key}] VRAM after load: {vram_loaded}", flush=True)
    if vram_loaded.get("memory_used_mb", 0) < 1500:
        raise RuntimeError(f"GPU offload failed (VRAM too low): {vram_loaded}")
    slug = artifact.key.lower().replace("-", "_")
    m123_path = out_dir / f"ablation_{slug}_m123.jsonl"
    m0_path = out_dir / f"ablation_{slug}_m0.jsonl"

    if not resume:
        if run_m123 and m123_path.exists():
            m123_path.unlink()
        if run_m0 and m0_path.exists():
            m0_path.unlink()

    completed_m123 = _load_completed_case_ids(m123_path) if (resume and run_m123) else set()
    completed_m0 = _load_completed_case_ids(m0_path) if (resume and run_m0) else set()

    # Sort by calculator_id for maximum KV-cache prefix reuse across consecutive cases
    ordered_cases = sorted(cases, key=lambda c: (str(c["calculator_id"]), int(c["row_number"])))

    try:
        with OpenAICompatibleAdapter(
            base_url=f"http://127.0.0.1:{port}",
            model=artifact.repo_id,
            timeout_sec=180.0,
        ) as adapter:
            engine = ParacelsusEngine(
                adapter,
                model_id=artifact.repo_id,
                max_repair_turns=2,
                include_max_length=False,
                gguf_sha256=gguf_sha256,
            )

            if run_m123:
                processed = 0
                for idx, case in enumerate(ordered_cases, start=1):
                    cid = str(case["row_number"])
                    if cid in completed_m123:
                        continue
                    out = engine.run_case(
                        case_id=cid,
                        calculator_id=case["calculator_id"],
                        patient_note=case["patient_note"],
                        question=case.get("question"),
                        temporal_mode="admission_baseline",
                        missing_criterion_policy=cast(
                            MissingCriterionPolicy, missing_criterion_policy
                        ),
                        mode="eval",
                    )
                    append_trace_jsonl(out, m123_path)
                    processed += 1
                    if processed % CHECKPOINT_EVERY_N == 0:
                        print(f"CHECKPOINT_SYNC_FILE:{m123_path.name}", flush=True)
                    if processed % 10 == 0 or idx == len(ordered_cases):
                        print(
                            f"[worker][{artifact.key}][M123] {idx}/{len(ordered_cases)} "
                            f"last={cid} outcome={out.outcome} turns={len(out.turns)}",
                            flush=True,
                        )

            if run_m0:
                m0_processed = 0
                for idx, case in enumerate(ordered_cases, start=1):
                    cid = str(case["row_number"])
                    if cid in completed_m0:
                        continue
                    prompt = build_m0_prompt(
                        case["calculator_id"],
                        case["patient_note"],
                        question=case.get("question"),
                    )
                    resp = adapter.complete(
                        [{"role": "user", "content": prompt}],
                        json_schema=None,
                        temperature=0.0,
                        max_tokens=m0_max_tokens,
                    )
                    parsed_ans = parse_m0_answer(resp.raw_text)
                    row = {
                        "case_id": cid,
                        "calculator_id": case["calculator_id"],
                        "model_id": artifact.repo_id,
                        "raw_text": resp.raw_text,
                        "parsed_answer": parsed_ans,
                        "total_latency_ms": resp.metrics.total_latency_ms,
                        "prefill_ms": resp.metrics.prefill_ms,
                        "decode_tok_s": resp.metrics.decode_tok_s,
                    }
                    with m0_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    m0_processed += 1
                    if m0_processed % CHECKPOINT_EVERY_N == 0:
                        print(f"CHECKPOINT_SYNC_FILE:{m0_path.name}", flush=True)
                    if m0_processed % 25 == 0 or idx == len(ordered_cases):
                        print(
                            f"[worker][{artifact.key}][M0] {idx}/{len(ordered_cases)} "
                            f"last={cid} parsed={parsed_ans}",
                            flush=True,
                        )

        vram_peak = _query_nvidia_smi_vram_mb()
        return {
            "model_key": artifact.key,
            "repo_id": artifact.repo_id,
            "commit_sha": artifact.commit_sha,
            "filename": artifact.filename,
            "gguf_sha256": gguf_sha256,
            "llama_server_version": server_version,
            "missing_criterion_policy": missing_criterion_policy,
            "vram_after_load": vram_loaded,
            "vram_after_run": vram_peak,
            "m123_jsonl": m123_path.name,
            "m0_jsonl": m0_path.name if run_m0 else None,
        }
    except Exception:
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            print(f"[worker][{artifact.key}] llama-server log tail:\n{tail}", flush=True)
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        if gguf_path.exists():
            try:
                gguf_path.unlink()
            except OSError:
                pass


def _cmd_worker_ablation(args: argparse.Namespace) -> int:
    work_dir = Path("/content/paracelsus_work")
    out_dir = Path("/content/runs/ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(work_dir))

    from paracelsus_harness import GUARD_VERSION, PROMPT_VERSION

    cases = [
        json.loads(line)
        for line in (work_dir / "ablation_cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    model_keys = _parse_model_list(args.models)
    print(
        f"[worker] Loaded {len(cases)} cases for ablation models={model_keys} "
        f"policy={args.missing_policy} run_m0={not args.skip_m0}",
        flush=True,
    )

    server_bin = _install_llama_server(Path("/content/llama_bin"))
    manifest: dict[str, Any] = {
        "phase": "Phase 3 (M0..M3 Holdout Ablation)",
        "split": args.split,
        "guard_version": GUARD_VERSION,
        "prompt_version": PROMPT_VERSION,
        "missing_criterion_policy": args.missing_policy,
        "source_commit": args.source_commit,
        "llama_cpp_release": LLAMA_CPP_RELEASE_TAG,
        "gpu_initial": _query_nvidia_smi_vram_mb(),
        "models": {},
    }

    for model_key in model_keys:
        artifact = PINNED_MODELS[model_key]
        res = _run_model_ablation(
            artifact=artifact,
            server_bin=server_bin,
            cases=cases,
            out_dir=out_dir,
            resume=args.resume,
            run_m0=not args.skip_m0,
            run_m123=not args.only_m0,
            m0_max_tokens=args.m0_max_tokens,
            missing_criterion_policy=args.missing_policy,
        )
        manifest["models"][model_key] = res
        (out_dir / "ablation_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        print("CHECKPOINT_SYNC_FILE:ablation_manifest.json", flush=True)

    print("[worker] Phase 3 ablation complete.", flush=True)
    return 0


def _copy_m0_from_source(
    *,
    local_out: Path,
    m0_source_dir: Path,
    model_keys: list[str],
) -> list[Path]:
    """Copy existing M0 JSONL traces from m0_source_dir into local_out if missing."""
    copied: list[Path] = []
    if not m0_source_dir.is_dir():
        return copied
    for k in model_keys:
        slug = k.lower().replace("-", "_")
        dest = local_out / f"ablation_{slug}_m0.jsonl"
        if dest.exists():
            continue
        candidates = [
            m0_source_dir / f"ablation_{slug}_m0.jsonl",
            m0_source_dir / f"ablation_{slug}_M0.jsonl",
        ]
        for src in candidates:
            if src.is_file():
                shutil.copy2(src, dest)
                copied.append(dest)
                break
    return copied


def generate_ablation_report(
    *,
    local_out: Path,
    model_keys: list[str],
    cases_by_id: dict[str, Any],
    missing_criterion_policy: str = "benchmark_zero_fill",
    m0_source_dir: Path | None = None,
    source_commit: str | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Aggregate M0..M3 JSONL traces into ablation_table.md, ablation_metrics.json, and manifest."""
    from typing import cast

    from paracelsus_harness import GUARD_VERSION, PROMPT_VERSION
    from paracelsus_harness.eval.report import (
        format_ablation_markdown,
        summarize_m0_jsonl,
        summarize_m123_jsonl,
    )
    from paracelsus_harness.models import MissingCriterionPolicy

    local_out.mkdir(parents=True, exist_ok=True)
    if m0_source_dir is not None:
        _copy_m0_from_source(
            local_out=local_out, m0_source_dir=m0_source_dir, model_keys=model_keys
        )

    manifest_file = local_out / "ablation_manifest.json"
    manifest_data: dict[str, Any] = (
        json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    )
    manifest_data.setdefault("guard_version", GUARD_VERSION)
    manifest_data.setdefault("prompt_version", PROMPT_VERSION)
    manifest_data["missing_criterion_policy"] = missing_criterion_policy
    if source_commit is not None:
        manifest_data["source_commit"] = source_commit
    manifest_file.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")

    policy_lit = cast(MissingCriterionPolicy, missing_criterion_policy)
    manifest_guard_ver = str(manifest_data.get("guard_version") or GUARD_VERSION)
    manifest_prompt_ver = str(manifest_data.get("prompt_version") or PROMPT_VERSION)

    all_metrics: list[Any] = []
    for k in model_keys:
        slug = k.lower().replace("-", "_")
        meta = manifest_data.get("models", {}).get(k, {})
        vram_mb = meta.get("vram_after_run", {}).get("memory_used_mb")
        peak_vram = float(vram_mb) if isinstance(vram_mb, (int, float)) else None
        m0_file = local_out / f"ablation_{slug}_m0.jsonl"
        m123_file = local_out / f"ablation_{slug}_m123.jsonl"
        m123 = (
            summarize_m123_jsonl(
                jsonl_path=m123_file,
                cases_by_id=cases_by_id,
                peak_ram_mb=peak_vram,
                source_commit=source_commit,
            )
            if m123_file.exists()
            else None
        )
        unified_server_ver = (
            m123["M3"].llama_server_version
            if m123 is not None and m123["M3"].llama_server_version
            else meta.get("llama_server_version")
        )
        effective_guard_ver = (
            m123["M3"].guard_version
            if m123 is not None and m123["M3"].guard_version
            else manifest_guard_ver
        )
        effective_prompt_ver = (
            m123["M3"].prompt_version
            if m123 is not None and m123["M3"].prompt_version
            else manifest_prompt_ver
        )
        if m0_file.exists():
            all_metrics.append(
                summarize_m0_jsonl(
                    jsonl_path=m0_file,
                    cases_by_id=cases_by_id,
                    model_id=PINNED_MODELS[k].repo_id,
                    llama_server_version=unified_server_ver,
                    gguf_sha256=meta.get("gguf_sha256"),
                    peak_ram_mb=peak_vram,
                    guard_version=effective_guard_ver,
                    missing_criterion_policy=policy_lit,
                    prompt_version=effective_prompt_ver,
                    source_commit=source_commit,
                )
            )
        if m123 is not None:
            all_metrics.extend([m123["M1"], m123["M2"], m123["M3"]])

    if all_metrics:
        md_table = format_ablation_markdown(all_metrics)
        (local_out / "ablation_table.md").write_text(md_table + "\n", encoding="utf-8")
        (local_out / "ablation_metrics.json").write_text(
            json.dumps([m.model_dump() for m in all_metrics], indent=2) + "\n",
            encoding="utf-8",
        )
        print("\n" + md_table + "\n", flush=True)

    return all_metrics, manifest_data


def _cmd_ablation(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    local_out = (
        Path(args.output_dir)
        if args.output_dir is not None
        else (repo_root / "runs" / f"ablation_{args.split}")
    )
    local_out.mkdir(parents=True, exist_ok=True)
    session = args.session
    model_keys = _parse_model_list(args.models)
    source_commit = _detect_git_commit(repo_root)

    def _stop_session() -> None:
        print(f"[ablation] Stopping Colab session '{session}'...", flush=True)
        subprocess.run([COLAB_BIN, "--auth=oauth2", "stop", "-s", session], check=False)

    def _handle_sig(signum: int, _frame: Any) -> None:
        _stop_session()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    with tempfile.TemporaryDirectory(prefix="paracelsus_ablation_") as tmp:
        tmp_path = Path(tmp)
        cases_jsonl = tmp_path / "ablation_cases.jsonl"
        n_cases = _export_split_cases_jsonl(repo_root, cases_jsonl, args.split)
        print(f"[ablation] Exported {n_cases} {args.split} cases for {model_keys}.", flush=True)

        bundle_path = tmp_path / "paracelsus_ablation_bundle.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(repo_root / "paracelsus_harness", arcname="paracelsus_harness")
            tar.add(repo_root / "runners" / "colab_l4.py", arcname="runners/colab_l4.py")
            tar.add(cases_jsonl, arcname="ablation_cases.jsonl")

        if not args.reuse_session:
            print(f"[ablation] Provisioning Colab {args.gpu} session '{session}'...", flush=True)
            subprocess.run(
                [COLAB_BIN, "--auth=oauth2", "new", "-s", session, "--gpu", args.gpu],
                check=True,
            )
        try:
            subprocess.run(
                [
                    COLAB_BIN,
                    "--auth=oauth2",
                    "upload",
                    "-s",
                    session,
                    str(bundle_path),
                    "/content/paracelsus_ablation_bundle.tar.gz",
                ],
                check=True,
            )

            # If resuming, push any existing local JSONLs back to /content/runs/ablation/
            if args.resume:
                for existing in local_out.glob("ablation_*.jsonl"):
                    subprocess.run(
                        [
                            COLAB_BIN,
                            "--auth=oauth2",
                            "upload",
                            "-s",
                            session,
                            str(existing),
                            f"/content/runs/ablation/{existing.name}",
                        ],
                        check=False,
                    )

            remote_cmd = (
                "set -euo pipefail; "
                "mkdir -p /content/paracelsus_work /content/runs/ablation && "
                "tar -xzf /content/paracelsus_ablation_bundle.tar.gz "
                "-C /content/paracelsus_work && "
                "pip -q install --upgrade pydantic httpx typer huggingface_hub hf_transfer && "
                f"python3 -u /content/paracelsus_work/runners/colab_l4.py worker-ablation "
                f"--split {args.split} --models {args.models} "
                f"--missing-policy {args.missing_policy} "
                f"--m0-max-tokens {args.m0_max_tokens}"
                + (f" --source-commit {source_commit}" if source_commit else "")
                + (" --resume" if args.resume else "")
                + (" --skip-m0" if args.skip_m0 else "")
                + (" --only-m0" if args.only_m0 else "")
            )
            ssh_proc = subprocess.Popen(
                [
                    COLAB_BIN,
                    "--auth=oauth2",
                    "ssh",
                    "-s",
                    session,
                    "-i",
                    COLAB_SSH_KEY,
                    "--",
                    "bash",
                    "-lc",
                    remote_cmd,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert ssh_proc.stdout is not None
            for line in ssh_proc.stdout:
                print(line, end="", flush=True)
                stripped = line.strip()
                if stripped.startswith("CHECKPOINT_SYNC_FILE:"):
                    ckpt_name = stripped.split(":", 1)[1].strip()
                    subprocess.run(
                        [
                            COLAB_BIN,
                            "--auth=oauth2",
                            "download",
                            "-s",
                            session,
                            f"/content/runs/ablation/{ckpt_name}",
                            str(local_out / ckpt_name),
                        ],
                        check=False,
                    )
            rc = ssh_proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, "colab ssh worker-ablation")

            suffixes = ("m0",) if args.only_m0 else ("m123", "m0")
            for fname in ["ablation_manifest.json"] + [
                f"ablation_{k.lower().replace('-', '_')}_{sfx}.jsonl"
                for k in model_keys
                for sfx in suffixes
            ]:
                subprocess.run(
                    [
                        COLAB_BIN,
                        "--auth=oauth2",
                        "download",
                        "-s",
                        session,
                        f"/content/runs/ablation/{fname}",
                        str(local_out / fname),
                    ],
                    check=False,
                )
        finally:
            _stop_session()

    # Aggregate offline metrics + Markdown table locally
    sys.path.insert(0, str(repo_root))
    from paracelsus_harness.eval.dataset import load_dev_cases, load_holdout_cases

    manifest_path = repo_root / "paracelsus_harness" / "specs" / "dataset_manifest.json"
    loaded_cases = (
        load_holdout_cases(
            test_csv=repo_root / "data" / "medcalc_bench_verified" / "test_data.csv",
            manifest_path=manifest_path,
            include_note=False,
        )
        if args.split == "holdout"
        else load_dev_cases(
            train_csv=repo_root / "data" / "medcalc_bench_verified" / "train_data.csv",
            manifest_path=manifest_path,
            include_note=False,
        )
    )
    cases_by_id = {str(c.row_number): c for c in loaded_cases}
    m0_src = Path(args.m0_source_dir) if args.m0_source_dir is not None else None
    generate_ablation_report(
        local_out=local_out,
        model_keys=model_keys,
        cases_by_id=cases_by_id,
        missing_criterion_policy=args.missing_policy,
        m0_source_dir=m0_src,
        source_commit=source_commit,
    )

    subprocess.run([COLAB_BIN, "--auth=oauth2", "sessions"], check=False)
    return 0


def _cmd_dry_run(_args: argparse.Namespace) -> int:
    summary = {
        "runner": "runners/colab_l4.py",
        "llama_cpp_release": LLAMA_CPP_RELEASE_TAG,
        "checkpoint_every_n": CHECKPOINT_EVERY_N,
        "ssh_key_exists": Path(COLAB_SSH_KEY).exists(),
        "colab_bin_exists": shutil.which(COLAB_BIN) is not None or Path(COLAB_BIN).exists(),
        "pinned_models": {
            k: {
                "repo_id": v.repo_id,
                "commit_sha": v.commit_sha,
                "filename": v.filename,
                "approx_gb": v.approx_gb,
            }
            for k, v in PINNED_MODELS.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Paracelsus Colab L4 resumable runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("dry-run", help="Validate pinned HF SHAs and local Colab CLI config.")

    p_orch = sub.add_parser(
        "orchestrate", help="Provision L4, run Gate 2 dev smoke, download, stop."
    )
    p_orch.add_argument("--session", default="paracelsus-smoke", help="Colab session name.")
    p_orch.add_argument("--gpu", default="L4", help="Colab GPU accelerator (L4, G4, A100, T4).")
    p_orch.add_argument("--e4b-cases", type=int, default=36, help="Dev cases for medgemma-2-E4B.")
    p_orch.add_argument(
        "--a4b-cases", type=int, default=12, help="Dev cases for medgemma-2-26B-A4B."
    )
    p_orch.add_argument("--resume", action="store_true", help="Resume from existing JSONL.")
    p_orch.add_argument(
        "--reuse-session",
        action="store_true",
        help="Reuse an already-provisioned Colab session instead of calling colab new.",
    )

    p_work = sub.add_parser("worker", help="Internal remote worker executed on Colab L4.")
    p_work.add_argument("--e4b-cases", type=int, default=36)
    p_work.add_argument("--a4b-cases", type=int, default=12)
    p_work.add_argument("--resume", action="store_true")

    p_abl = sub.add_parser(
        "ablation", help="Run Phase 3 resumable M0..M3 ablation across 4 pinned models on Colab."
    )
    p_abl.add_argument("--session", default="paracelsus-ablation", help="Colab session name.")
    p_abl.add_argument("--gpu", default="L4", help="Colab GPU accelerator (L4, A100, T4).")
    p_abl.add_argument("--split", choices=["dev", "holdout"], default="holdout")
    p_abl.add_argument("--models", default="all", help="Comma-separated model keys or 'all'.")
    p_abl.add_argument(
        "--missing-policy",
        choices=["benchmark_zero_fill", "strict_clinical"],
        default="benchmark_zero_fill",
        help="Missing criterion policy stamped into traces, manifest, and metrics.",
    )
    p_abl.add_argument(
        "--output-dir",
        default=None,
        help="Target output directory (default: runs/ablation_<split>).",
    )
    p_abl.add_argument(
        "--m0-source-dir",
        default=None,
        help="Optional directory with existing *_m0.jsonl traces to reuse when --skip-m0 is set.",
    )
    p_abl.add_argument("--resume", action="store_true")
    p_abl.add_argument("--reuse-session", action="store_true")
    p_abl.add_argument("--skip-m0", action="store_true", help="Skip raw zero-shot M0 pass.")
    p_abl.add_argument("--only-m0", action="store_true", help="Run only M0 pass (keep M123).")
    p_abl.add_argument("--m0-max-tokens", type=int, default=1024, help="Max tokens for M0.")

    p_wabl = sub.add_parser("worker-ablation", help="Internal Phase 3 remote worker.")
    p_wabl.add_argument("--split", choices=["dev", "holdout"], default="holdout")
    p_wabl.add_argument("--models", default="all")
    p_wabl.add_argument(
        "--missing-policy",
        choices=["benchmark_zero_fill", "strict_clinical"],
        default="benchmark_zero_fill",
    )
    p_wabl.add_argument("--source-commit", default=None)
    p_wabl.add_argument("--resume", action="store_true")
    p_wabl.add_argument("--skip-m0", action="store_true")
    p_wabl.add_argument("--only-m0", action="store_true")
    p_wabl.add_argument("--m0-max-tokens", type=int, default=1024)

    args = parser.parse_args()
    if args.cmd == "dry-run":
        return _cmd_dry_run(args)
    if args.cmd == "orchestrate":
        return _cmd_orchestrate(args)
    if args.cmd == "worker":
        return _cmd_worker(args)
    if args.cmd == "ablation":
        return _cmd_ablation(args)
    if args.cmd == "worker-ablation":
        return _cmd_worker_ablation(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
