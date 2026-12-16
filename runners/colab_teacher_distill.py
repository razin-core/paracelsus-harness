#!/usr/bin/env python3
"""Colab VM worker: llama-server (pinned GGUF) + scripts/distill_teacher_traces.py batches.

Reuses runners/colab_l4.py helpers (llama.cpp install, pinned GGUF download, server start).
Runs one or more `name=prompts.jsonl` batches sequentially against one server instance and
always terminates llama-server on exit. Public de-identified MedCalc-Bench data only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runners.colab_l4 import (  # noqa: E402
    PINNED_MODELS,
    _download_gguf,
    _install_llama_server,
    _start_llama_server,
)

PORT = 18080


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", default="medgemma-2-26B-A4B")
    ap.add_argument("--batch", action="append", required=True, help="name=prompts.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/teacher_out"))
    args = ap.parse_args()

    artifact = PINNED_MODELS[args.model_key]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    server_bin = _install_llama_server(Path("/content/llama_bin"))
    gguf, sha = _download_gguf(artifact, Path("/content/hf_cache"))
    print(f"[teacher] model={artifact.repo_id} sha256={sha}", flush=True)
    proc, version, _log = _start_llama_server(server_bin, gguf, port=PORT)
    rc = 0
    try:
        for spec in args.batch:
            name, prompts = spec.split("=", 1)
            cmd = [
                sys.executable,
                "-u",
                "scripts/distill_teacher_traces.py",
                "--prompts",
                prompts,
                "--output",
                str(args.out_dir / f"{name}_clean.jsonl"),
                "--rejects-out",
                str(args.out_dir / f"{name}_rejects.jsonl"),
                "--base-url",
                f"http://127.0.0.1:{PORT}",
                "--model",
                artifact.repo_id,
            ]
            print(f"[teacher] batch {name}: {' '.join(cmd)}", flush=True)
            res = subprocess.run(cmd, check=False)
            rc = rc or res.returncode
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
