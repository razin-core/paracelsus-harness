#!/usr/bin/env python3
"""Unified CLI evaluation orchestrator for llama-server (UD-Q4_K_XL, v0.4.5).

Works identically on Colab L4 (via the thin 2-cell launcher) and on any Linux CUDA
host (Vast.ai, RunPod, local workstation). Runs Stages A-G fail-closed with live
stdout + persistent Drive logging, VRAM/no-thinking/speed gates, Post-v0.3.3 Live
Smoke Suite (18 cases), Stage 3 288-case contour (--resume), strict McNemar, and
baseline v0.4.5 grader re-scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.calculators.registry import get_calculator_spec, list_calculator_slugs
from paracelsus_harness.engine import ParacelsusEngine, _compute_partial_bounds
from paracelsus_harness.eval.dataset import load_holdout_cases
from paracelsus_harness.eval.external_ood import load_external_ood_cohort
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.eval.metrics import (
    CaseEvalRecord,
    McNemarMode,
    compute_eval_metrics,
    compute_mcnemar_test,
    compute_partial_bounds_summary,
    partial_bounds_cover_truth,
)
from paracelsus_harness.guards.grounding import run_grounding_guard
from paracelsus_harness.specs import load_spec_json

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_REPO = "unsloth/medgemma-2-E4B-it-GGUF"
DEFAULT_GGUF_FILENAME = "medgemma-2-E4B-it-UD-Q4_K_XL.gguf"
DEFAULT_MODEL_LABEL = "medgemma_e4b_llama_ud_q4_k_xl_v045"
DEFAULT_BASELINE_DIR = REPO_ROOT / "runs" / "v0.4.0_stage3" / "e4b_raw"
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"


class _PipelineLogger:
    def __init__(self, log_path: Path | None) -> None:
        self._log_path = log_path
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_glibc_version(ldd_output: str) -> tuple[int, int] | None:
    first_line = ldd_output.splitlines()[0] if ldd_output else ""
    m = re.search(r"(\d+)\.(\d+)\s*$", first_line.strip())
    if not m:
        m = re.search(r"glibc[^0-9]*(\d+)\.(\d+)", first_line, re.IGNORECASE)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def parse_cuda_arch(compute_cap_output: str) -> str | None:
    """Convert nvidia-smi compute_cap output (e.g. '7.5' or '8.9') to CMake arch ('75'/'89')."""
    for line in compute_cap_output.splitlines():
        m = re.search(r"(\d+)\.(\d+)", line.strip())
        if m:
            return f"{m.group(1)}{m.group(2)}"
    return None


def detect_cuda_arch() -> str:
    """Auto-detect local NVIDIA GPU compute capability (fallback '89')."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        )
        arch = parse_cuda_arch(out)
        if arch:
            return arch
    except Exception:
        pass
    return "89"


def infer_gguf_quant(gguf_filename: str) -> str:
    upper = gguf_filename.upper()
    for tag in ("UD-Q4_K_XL", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "BF16", "F16"):
        if tag in upper:
            return tag
    return "unknown"


def build_provenance_comparison(
    *,
    baseline_dir: Path | None,
    current_gguf_filename: str,
    current_gguf_sha256: str | None,
    current_llama_server_version: str,
    current_guard_version: str,
    current_gpu_name: str | None = None,
) -> dict[str, Any]:
    """Compare current provenance against baseline run_manifest.json (no hardcoded quants)."""
    current_quant = infer_gguf_quant(current_gguf_filename)
    manifest_path = (baseline_dir / "run_manifest.json") if baseline_dir is not None else None
    manifest: dict[str, Any] = {}
    baseline_manifest_found = False
    if manifest_path is not None and manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
                baseline_manifest_found = True
        except Exception:
            manifest = {}

    raw_base_gguf = str(manifest.get("gguf_filename") or manifest.get("gguf_path") or "")
    base_gguf_name = Path(raw_base_gguf).name if raw_base_gguf else None
    raw_base_quant = str(manifest.get("gguf_quant") or "")
    base_quant = (
        infer_gguf_quant(raw_base_quant)
        if raw_base_quant
        else (infer_gguf_quant(base_gguf_name) if base_gguf_name else "unknown")
    )
    base_sha = manifest.get("gguf_sha256")
    base_server = manifest.get("llama_server_version")
    base_gpu = manifest.get("gpu_name")
    base_guard = manifest.get("guard_version")
    if base_guard is None and manifest.get("git_sha") == "642b63d":
        base_guard = "0.3.1"

    diffs: list[str] = []
    if base_sha and current_gguf_sha256 and base_sha != current_gguf_sha256:
        diffs.append(f"gguf_sha256 ({str(base_sha)[:8]} vs {current_gguf_sha256[:8]})")
    if base_server and current_llama_server_version and base_server != current_llama_server_version:
        diffs.append(f"llama_server ({base_server} vs {current_llama_server_version})")
    if base_guard and base_guard != current_guard_version:
        diffs.append(f"GUARD_VERSION ({base_guard} vs {current_guard_version})")
    if base_gpu and current_gpu_name and base_gpu != current_gpu_name:
        diffs.append(f"GPU ({base_gpu} vs {current_gpu_name})")

    base_label = str(baseline_dir) if baseline_dir is not None else "baseline"
    if not baseline_manifest_found or base_quant == "unknown":
        quant_status = "unknown"
        disclaimer = (
            f"Paired vs {base_label}: baseline run_manifest.json unavailable or quantization "
            f"unknown (current={current_quant}, GUARD_VERSION={current_guard_version})."
        )
    elif current_quant == base_quant:
        quant_status = "parity"
        diff_suffix = f"; actual differences: {', '.join(diffs)}" if diffs else ""
        disclaimer = (
            f"Paired vs {base_label}: quantization parity ({current_quant} vs {base_quant})"
            f"{diff_suffix}."
        )
    else:
        quant_status = "differs"
        diff_suffix = f"; other differences: {', '.join(diffs)}" if diffs else ""
        disclaimer = (
            f"Paired vs {base_label}: quantization differs ({current_quant} vs {base_quant})"
            f"{diff_suffix}."
        )

    return {
        "baseline_manifest_found": baseline_manifest_found,
        "baseline_gguf_filename": base_gguf_name,
        "baseline_quantization": base_quant,
        "baseline_gguf_sha256": base_sha,
        "baseline_llama_server_version": base_server,
        "baseline_gpu_name": base_gpu,
        "baseline_guard_version": base_guard,
        "current_gguf_filename": current_gguf_filename,
        "current_quantization": current_quant,
        "current_gguf_sha256": current_gguf_sha256,
        "current_llama_server_version": current_llama_server_version,
        "current_gpu_name": current_gpu_name,
        "current_guard_version": current_guard_version,
        "quantization_status": quant_status,
        "provenance_disclaimer": disclaimer,
    }


def _read_total_ram_gib() -> float | None:
    """Read total system RAM in GiB from /proc/meminfo when available."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def resolve_cmake_build_jobs(
    requested_jobs: int | None = None,
    *,
    cpu_count: int | None = None,
    mem_gib: float | None = None,
    read_meminfo: bool = True,
) -> int:
    """Return a bounded cmake -j worker count to prevent nvcc OOM on low-RAM VMs."""
    if requested_jobs is not None:
        if requested_jobs < 1:
            raise ValueError(f"--build-jobs must be >= 1, got {requested_jobs}")
        return requested_jobs
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 2))
    total_gib = (
        mem_gib
        if mem_gib is not None
        else (_read_total_ram_gib() if read_meminfo else None)
    )
    if total_gib is None:
        return max(1, min(cpus, 4))
    mem_cap = max(1, int(total_gib // 3.0))
    return max(1, min(cpus, mem_cap, 8))


def select_cuda128_release_assets(
    assets: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Select Linux x64 CUDA 12.8 llama.cpp archive + optional cudart, forbidding CUDA 13.x."""
    main_asset: dict[str, Any] | None = None
    cudart_asset: dict[str, Any] | None = None
    for asset in assets:
        name = str(asset.get("name", ""))
        lower = name.lower()
        if "cuda-13" in lower or "cuda13" in lower:
            continue
        if "cuda-12.8" not in lower and "cu12.8" not in lower:
            continue
        if not ("ubuntu" in lower or "linux" in lower):
            continue
        if "x64" not in lower and "x86_64" not in lower:
            continue
        if not (lower.endswith(".tar.gz") or lower.endswith(".tgz")):
            continue
        if "cudart" in lower:
            cudart_asset = asset
        elif "bin" in lower:
            main_asset = asset
    if main_asset is None:
        raise RuntimeError(
            "No compatible Linux x64 CUDA 12.8 prebuilt archive found in llama.cpp release "
            "(CUDA 13.x archives are strictly disallowed for Colab 580.xx drivers)."
        )
    return main_asset, cudart_asset


def build_llama_server_command(
    *,
    server_bin: Path,
    gguf_path: Path,
    port: int = 8080,
    ctx_size: int = 8192,
    extra_server_args: list[str] | None = None,
) -> list[str]:
    """Build deterministic llama-server argv (v0.4.0 parity + --reasoning off & budget 0)."""
    cmd = [
        str(server_bin),
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        str(ctx_size),
        "-np",
        "1",
        "-fa",
        "on",
        "--jinja",
        "--reasoning",
        "off",
        "--reasoning-budget",
        "0",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
    ]
    if extra_server_args:
        cmd.extend(extra_server_args)
    return cmd


def stop_server_process(
    proc: subprocess.Popen[Any] | None,
    server_log_path: Path,
    output_dir: Path,
    logger: _PipelineLogger,
) -> None:
    if proc is not None and proc.poll() is None:
        logger.log(f"Stopping llama-server (pid={proc.pid})...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            logger.log(f"llama-server (pid={proc.pid}) did not exit in 10s; sending SIGKILL.")
            proc.kill()
            proc.wait(timeout=5)
    if server_log_path.is_file():
        lines = server_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail_text = "\n".join(lines[-200:]) + "\n"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "llama_server_tail.log").write_text(tail_text, encoding="utf-8")


def _server_env(llama_bin_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    ld_parts = [str(llama_bin_dir), "/usr/lib64-nvidia"]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    return env


def _probe_server_version(server_bin: Path, llama_bin_dir: Path) -> str | None:
    if not server_bin.is_file():
        return None
    proc = subprocess.run(
        [str(server_bin), "--version"],
        env=_server_env(llama_bin_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return out.splitlines()[0] if out else "unknown"


def _find_server_bin(root: Path) -> Path | None:
    direct = root / "llama-server"
    if direct.is_file():
        return direct
    for candidate in root.rglob("llama-server"):
        if candidate.is_file():
            return candidate
    return None


def _download_and_extract(url: str, dest_dir: Path, logger: _PipelineLogger) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_archive = dest_dir / f"download_{int(time.time() * 1000)}.tar.gz"
    logger.log(f"Downloading {url}")
    urllib.request.urlretrieve(url, tmp_archive)
    with tarfile.open(tmp_archive, "r:*") as tf:
        tf.extractall(dest_dir, filter="data")
    tmp_archive.unlink(missing_ok=True)


def _copy_entry_preserve_symlinks(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if src.is_symlink():
        os.symlink(os.readlink(src), dst)
    else:
        shutil.copy2(src, dst)


def extract_llama_bin_archive(archive_path: Path, dest_dir: Path) -> Path:
    """Safely extract a llama-bin .tar.gz preserving relative symlinks and blocking traversal."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"llama-bin archive not found: {archive_path}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()

    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        if not members:
            raise ValueError(f"Empty llama-bin archive: {archive_path}")

        # Determine if archive wraps files inside a top-level llama-bin/ directory.
        non_dot_parts = []
        for m in members:
            raw_name = m.name.lstrip("./") if m.name.startswith("./") else m.name
            if not raw_name or raw_name == ".":
                continue
            if raw_name.startswith("/") or Path(raw_name).is_absolute():
                raise ValueError(f"Unsafe absolute path in archive: {m.name!r}")
            parts = Path(raw_name).parts
            if ".." in parts:
                raise ValueError(f"Unsafe path traversal in archive: {m.name!r}")
            non_dot_parts.append(parts)

        strip_prefix = bool(non_dot_parts) and all(p[0] == "llama-bin" for p in non_dot_parts)

        # Validate all members before writing anything.
        validated: list[tuple[tarfile.TarInfo, Path]] = []
        for m in members:
            raw_name = m.name
            while raw_name.startswith("./"):
                raw_name = raw_name[2:]
            if not raw_name or raw_name == ".":
                continue
            if raw_name.startswith("/") or Path(raw_name).is_absolute():
                raise ValueError(f"Unsafe absolute path in archive: {m.name!r}")
            parts = Path(raw_name).parts
            if ".." in parts:
                raise ValueError(f"Unsafe path traversal in archive: {m.name!r}")
            if strip_prefix:
                parts = parts[1:]
                if not parts:
                    continue

            rel_path = Path(*parts)
            target_path = dest_dir / rel_path
            resolved_target = (dest_resolved / rel_path).resolve()
            if not resolved_target.is_relative_to(dest_resolved):
                raise ValueError(f"Archive entry escapes target dir: {m.name!r}")

            if m.issym():
                linkname = m.linkname
                if not linkname or os.path.isabs(linkname):
                    raise ValueError(
                        f"Unsafe absolute symlink in archive: {m.name!r} -> {linkname!r}"
                    )
                link_resolved = (resolved_target.parent / linkname).resolve()
                if not link_resolved.is_relative_to(dest_resolved):
                    raise ValueError(
                        f"Symlink escapes target dir: {m.name!r} -> {linkname!r}"
                    )
            elif m.islnk():
                raise ValueError(f"Hardlinks are not permitted in llama-bin archive: {m.name!r}")
            elif not (m.isdir() or m.isreg()):
                raise ValueError(f"Unsupported special archive entry: {m.name!r}")

            validated.append((m, target_path))

        # Extract validated entries: directories and regular files first, then symlinks.
        for m, target_path in validated:
            if m.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
            elif m.isreg():
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if target_path.exists() or target_path.is_symlink():
                    target_path.unlink()
                src_fh = tf.extractfile(m)
                if src_fh is None:
                    raise ValueError(f"Failed to read regular file from archive: {m.name!r}")
                with src_fh, target_path.open("wb") as out_fh:
                    shutil.copyfileobj(src_fh, out_fh)
                os.chmod(target_path, m.mode & 0o777)

        for m, target_path in validated:
            if m.issym():
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if target_path.exists() or target_path.is_symlink():
                    target_path.unlink()
                os.symlink(m.linkname, target_path)

    server_bin = _find_server_bin(dest_dir)
    if server_bin is None:
        raise ValueError(f"llama-server binary not found after extracting {archive_path}")
    server_bin.chmod(server_bin.stat().st_mode | 0o111)
    return server_bin


def _ensure_llama_server(
    *,
    llama_bin_dir: Path,
    build_cache_dir: Path | None,
    logger: _PipelineLogger,
    llama_bin_archive: Path | None = None,
    llama_cpp_ref: str | None = None,
    cuda_arch: str | None = None,
    build_jobs: int | None = None,
) -> tuple[Path, str]:
    if llama_bin_archive is not None:
        logger.log(
            f"Stage B: extracting prebuilt llama-bin archive "
            f"{llama_bin_archive} -> {llama_bin_dir}"
        )
        server_bin = extract_llama_bin_archive(llama_bin_archive, llama_bin_dir)
        ver = _probe_server_version(server_bin, server_bin.parent)
        if ver is None:
            raise RuntimeError(
                f"Extracted llama-server from {llama_bin_archive} failed '--version' probe."
            )
        logger.log(f"Archive llama-server ready: {server_bin} ({ver})")
        return server_bin, ver

    existing = _find_server_bin(llama_bin_dir)
    if existing is not None:
        ver = _probe_server_version(existing, existing.parent)
        if ver is not None:
            logger.log(f"Reusing existing llama-server: {existing} ({ver})")
            return existing, ver

    ldd_out = subprocess.check_output(["ldd", "--version"], text=True)
    glibc = parse_glibc_version(ldd_out)
    logger.log(f"Detected glibc: {glibc}")

    if glibc is not None and glibc >= (2, 38) and llama_cpp_ref is None:
        try:
            req = urllib.request.Request(
                LLAMA_RELEASES_API,
                headers={"Accept": "application/vnd.github+json", "User-Agent": "paracelsus-eval"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                release = json.loads(resp.read().decode("utf-8"))
            main_asset, cudart_asset = select_cuda128_release_assets(release.get("assets", []))
            _download_and_extract(main_asset["browser_download_url"], llama_bin_dir, logger)
            if cudart_asset is not None:
                _download_and_extract(cudart_asset["browser_download_url"], llama_bin_dir, logger)
            server_bin = _find_server_bin(llama_bin_dir)
            if server_bin is not None:
                ver = _probe_server_version(server_bin, server_bin.parent)
                if ver is not None:
                    logger.log(f"Prebuilt CUDA 12.8 llama-server ready: {server_bin} ({ver})")
                    return server_bin, ver
        except Exception as exc:
            logger.log(f"Prebuilt CUDA 12.8 setup failed ({exc}); trying build cache / fallback.")

    if build_cache_dir is not None and build_cache_dir.is_dir():
        cached_bin = _find_server_bin(build_cache_dir)
        if cached_bin is not None:
            llama_bin_dir.mkdir(parents=True, exist_ok=True)
            for item in cached_bin.parent.iterdir():
                if item.is_file() or item.is_symlink():
                    _copy_entry_preserve_symlinks(item, llama_bin_dir / item.name)
            copied = llama_bin_dir / "llama-server"
            ver = _probe_server_version(copied, llama_bin_dir)
            if ver is not None:
                logger.log(f"Restored cached llama-server from {build_cache_dir} ({ver})")
                return copied, ver

    src_dir = Path("/tmp/llama_cpp_src")
    if not src_dir.exists():
        clone_cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/ggml-org/llama.cpp.git",
            str(src_dir),
        ]
        if llama_cpp_ref:
            clone_cmd = [
                "git",
                "clone",
                "https://github.com/ggml-org/llama.cpp.git",
                str(src_dir),
            ]
        subprocess.run(clone_cmd, check=True)
    if llama_cpp_ref:
        logger.log(f"Checking out llama.cpp ref: {llama_cpp_ref}")
        subprocess.run(["git", "-C", str(src_dir), "checkout", llama_cpp_ref], check=True)
    build_dir = src_dir / "build"
    target_arch = (cuda_arch or "").strip() or detect_cuda_arch()
    jobs = resolve_cmake_build_jobs(build_jobs)
    logger.log(f"Building llama-server from source for sm_{target_arch} (-j {jobs})...")
    build_env = dict(os.environ)
    cuda_bin = "/usr/local/cuda/bin"
    if Path(cuda_bin).is_dir() and cuda_bin not in build_env.get("PATH", ""):
        build_env["PATH"] = f"{cuda_bin}:{build_env.get('PATH', '')}"
    subprocess.run(
        [
            "cmake",
            "-B",
            str(build_dir),
            "-S",
            str(src_dir),
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={target_arch}",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
        ],
        env=build_env,
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", str(jobs)],
        env=build_env,
        check=True,
    )
    built_bin = _find_server_bin(build_dir)
    if built_bin is None:
        raise RuntimeError("Fallback cmake build succeeded but llama-server binary not found.")
    llama_bin_dir.mkdir(parents=True, exist_ok=True)
    for item in built_bin.parent.iterdir():
        if (item.is_file() or item.is_symlink()) and (
            item.name == "llama-server" or ".so" in item.name
        ):
            _copy_entry_preserve_symlinks(item, llama_bin_dir / item.name)
            if build_cache_dir is not None:
                build_cache_dir.mkdir(parents=True, exist_ok=True)
                _copy_entry_preserve_symlinks(item, build_cache_dir / item.name)
    final_bin = llama_bin_dir / "llama-server"
    ver = _probe_server_version(final_bin, llama_bin_dir) or f"built-sm{target_arch}"
    logger.log(f"Built sm_{target_arch} llama-server ready: {final_bin} ({ver})")
    return final_bin, ver


def _run_json_schema_no_thinking_probe(
    *,
    base_url: str,
    model_name: str,
    probe_max_completion_tokens: int,
    logger: _PipelineLogger,
) -> dict[str, Any]:
    """Fail-closed Stage D probe verifying strict JSON schema output with reasoning disabled."""
    probe_resp = httpx.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a deterministic clinical data extractor. Extract only the "
                        "requested numeric parameters strictly matching the JSON schema. "
                        "Return valid JSON only, with no reasoning or commentary."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Extract weight_kg and height_cm from the note: "
                        "Patient is a 40-year-old adult, weight 70 kg, height 175 cm."
                    ),
                },
            ],
            "temperature": 0.0,
            "max_tokens": 256,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "stage_d_anthropometry_probe",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "weight_kg": {"type": "number"},
                            "height_cm": {"type": "number"},
                        },
                        "required": ["weight_kg", "height_cm"],
                        "additionalProperties": False,
                    },
                },
            },
        },
        timeout=60.0,
    )
    probe_resp.raise_for_status()
    body = probe_resp.json()
    choice = body["choices"][0]
    msg = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")
    content = str(msg.get("content") or "")
    reasoning_content = str(msg.get("reasoning_content") or "")
    usage = body.get("usage") or {}
    timings = body.get("timings") or {}
    completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)

    diag = (
        f"Stage D Probe: finish_reason={finish_reason!r} completion_tokens={completion_tokens} "
        f"content_len={len(content)} reasoning_content_len={len(reasoning_content)} "
        f"raw_content={content[:300]!r}"
    )
    if reasoning_content:
        diag += f" raw_reasoning={reasoning_content[:200]!r}"
    logger.log(diag)

    if not usage and not timings:
        raise RuntimeError("Probe Gate FAIL: response missing both 'usage' and 'timings'.")
    if reasoning_content.strip():
        raise RuntimeError(
            f"No-Thinking Gate FAIL: non-empty reasoning_content (len={len(reasoning_content)})."
        )
    if "<|channel>thought" in content or "<|channel>thought" in reasoning_content:
        raise RuntimeError("No-Thinking Gate FAIL: '<|channel>thought' detected in probe output.")
    if finish_reason == "length":
        raise RuntimeError("No-Thinking Gate FAIL: probe truncated with finish_reason='length'.")
    if completion_tokens == 0 or completion_tokens > probe_max_completion_tokens:
        raise RuntimeError(
            f"No-Thinking Gate FAIL: completion_tokens={completion_tokens} "
            f"(expected 1..{probe_max_completion_tokens})."
        )
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Probe Gate FAIL: invalid JSON in probe content: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Probe Gate FAIL: probe JSON is not an object: {type(parsed).__name__}")
    for key in ("weight_kg", "height_cm"):
        val = parsed.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise RuntimeError(f"Probe Gate FAIL: missing or non-numeric '{key}' in {parsed!r}")

    logger.log(f"Health/VRAM/No-Thinking probe PASSED: {parsed!r}")
    return parsed


def _wait_for_health_and_gates(
    *,
    base_url: str,
    model_name: str,
    min_vram_mib: float,
    logger: _PipelineLogger,
    check_vram: bool = True,
    probe_max_completion_tokens: int = 150,
) -> None:
    deadline = time.time() + 120.0
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=3.0)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                break
        except Exception:
            pass
        time.sleep(2.0)
    else:
        raise RuntimeError(f"llama-server did not report /health == ok within 120s at {base_url}")

    if check_vram:
        vram_csv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        max_vram = 0.0
        for line in vram_csv.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    max_vram = max(max_vram, float(parts[1]))
                except ValueError:
                    continue
        logger.log(f"Active GPU VRAM: {max_vram:.1f} MiB (threshold >= {min_vram_mib:.1f} MiB)")
        if max_vram < min_vram_mib:
            raise RuntimeError(
                f"VRAM Gate FAIL: {max_vram:.1f} MiB < {min_vram_mib:.1f} MiB (CPU fallback?)"
            )

    _run_json_schema_no_thinking_probe(
        base_url=base_url,
        model_name=model_name,
        probe_max_completion_tokens=probe_max_completion_tokens,
        logger=logger,
    )


def _load_suite_case_meta(suite: str | None) -> dict[str, dict[str, Any]]:
    """Load note/ground-truth metadata for PARTIAL bounds resolution when datasets exist locally."""
    if suite == "holdout":
        csv_path = REPO_ROOT / "data/medcalc_bench_verified/test_data.csv"
        manifest_path = REPO_ROOT / "data/medcalc_bench_verified/split_manifest.json"
        if not (csv_path.is_file() and manifest_path.is_file()):
            return {}
        cases = load_holdout_cases(
            test_csv=csv_path, manifest_path=manifest_path, include_note=True
        )
        return {
            f"holdout_{c.row_number}": {
                "patient_note": c.patient_note or "",
                "ground_truth": c.ground_truth,
                "lower_limit": c.lower_limit,
                "upper_limit": c.upper_limit,
            }
            for c in cases
        }
    if suite == "external_ood":
        return {
            c.case_id: {
                "patient_note": c.patient_note,
                "ground_truth": c.ground_truth,
                "lower_limit": c.lower_limit,
                "upper_limit": c.upper_limit,
            }
            for c in load_external_ood_cohort()
        }
    return {}


def _resolve_row_partial_bounds(
    row: dict[str, Any],
    meta: dict[str, Any] | None,
) -> tuple[float | None, float | None]:
    stored = row.get("answer_bounds")
    if isinstance(stored, dict) and stored.get("min") is not None and stored.get("max") is not None:
        return float(stored["min"]), float(stored["max"])
    if row.get("final_verdict") != "PARTIAL" or meta is None:
        return None, None
    raw_turns = row.get("raw_turns") or []
    if not raw_turns:
        return None, None
    last_raw = str(raw_turns[-1].get("raw_response", ""))
    if not last_raw:
        return None, None
    try:
        parsed = json.loads(last_raw)
        params = parsed.get("parameters") if isinstance(parsed, dict) else None
        if not isinstance(params, dict):
            return None, None
        spec = get_calculator_spec(str(row["calculator"]))
        gr = run_grounding_guard(spec, str(meta["patient_note"]), params)
        unmentioned = [
            k
            for k, v in params.items()
            if isinstance(v, dict) and v.get("status") == "not_mentioned"
        ]
        if not gr.normalized_params or not unmentioned:
            return None, None
        bounds = _compute_partial_bounds(spec, gr.normalized_params, unmentioned)
        if bounds is not None:
            return float(bounds.min), float(bounds.max)
    except Exception:
        return None, None
    return None, None


def _load_stage3_records(
    jsonl_path: Path,
    *,
    suite: str | None = None,
    resolve_partial_bounds: bool = False,
) -> list[CaseEvalRecord]:
    meta_by_id = _load_suite_case_meta(suite) if resolve_partial_bounds else {}
    recs: list[CaseEvalRecord] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cid = str(r["case_id"])
        verdict = str(r.get("final_verdict") or "")
        answered = verdict == "ANSWERED"
        is_unans = r.get("expected_status") == "unanswerable"
        is_correct = bool(r.get("tolerance_match")) if not is_unans else (not answered)
        lat_ms = float(r.get("total_latency_ms") or (float(r.get("wall_time_sec", 0.0)) * 1000.0))
        meta = meta_by_id.get(cid)
        gt = r.get("ground_truth")
        if gt is None and meta is not None:
            gt = meta.get("ground_truth")
        lo_lim = meta.get("lower_limit") if meta is not None else r.get("lower_limit")
        hi_lim = meta.get("upper_limit") if meta is not None else r.get("upper_limit")
        p_min, p_max = (
            _resolve_row_partial_bounds(r, meta)
            if resolve_partial_bounds
            else _resolve_row_partial_bounds(r, None)
        )
        p_cov = partial_bounds_cover_truth(
            p_min,
            p_max,
            float(gt) if gt is not None else None,
            lower_limit=float(lo_lim) if lo_lim is not None else None,
            upper_limit=float(hi_lim) if hi_lim is not None else None,
        )
        recs.append(
            CaseEvalRecord(
                case_id=cid,
                answered=answered,
                is_correct=is_correct,
                valid_json=bool(r.get("valid_json_final", False)),
                total_latency_ms=lat_ms,
                prefill_ms=float(r.get("prefill_ms", 0.0)),
                decode_tok_s=float(r.get("decode_tok_s", 0.0)),
                calculator_id=str(r.get("calculator", "")),
                is_partial=verdict == "PARTIAL",
                partial_bounds_contain_truth=p_cov,
                outcome=verdict or None,
                is_unanswerable=is_unans,
                ground_truth=float(gt) if gt is not None else None,
                partial_min=p_min,
                partial_max=p_max,
                lower_limit=float(lo_lim) if lo_lim is not None else None,
                upper_limit=float(hi_lim) if hi_lim is not None else None,
            )
        )
    return recs


def _format_mcnemar(
    base_recs: list[CaseEvalRecord],
    new_recs: list[CaseEvalRecord],
    *,
    mode: McNemarMode,
) -> dict[str, Any]:
    mc = compute_mcnemar_test(base_recs, new_recs, strict=True, mode=mode)
    return {
        "mode": mode,
        "n_paired": mc.n_paired,
        "b_only_v040_e4b_raw": mc.b_only_a_correct,
        "c_only_v045_llama": mc.c_only_b_correct,
        "p_value": mc.p_value,
    }


def build_stage3_summary(
    *,
    output_dir: Path,
    baseline_dir: Path | None,
    model_label: str,
    server_version: str,
    server_cmd: list[str],
    gguf_filename: str,
    gguf_sha256: str | None,
    smoke2: list[dict[str, Any]],
    gpu_name: str | None = None,
    smoke_only: bool = False,
    resolve_partial_bounds: bool = True,
) -> dict[str, Any]:
    """Assemble Stage G summary.json with dynamic provenance, PARTIAL bounds, and safety McNemar."""
    prov_cmp = build_provenance_comparison(
        baseline_dir=baseline_dir,
        current_gguf_filename=gguf_filename,
        current_gguf_sha256=gguf_sha256,
        current_llama_server_version=server_version,
        current_guard_version=GUARD_VERSION,
        current_gpu_name=gpu_name,
    )
    summary: dict[str, Any] = {
        "model_label": model_label,
        "paracelsus_version": __version__,
        "guard_version": GUARD_VERSION,
        "llama_server_version": server_version,
        "llama_server_cmd": server_cmd,
        "gguf_filename": gguf_filename,
        "gguf_sha256": gguf_sha256,
        "smoke_gate_2": smoke2,
        "provenance_comparison": prov_cmp,
        "provenance_disclaimer": prov_cmp["provenance_disclaimer"],
        "baseline_v045_regrade": {},
        "suites": {},
    }
    if smoke_only:
        return summary

    all_base_recs: list[CaseEvalRecord] = []
    all_new_recs: list[CaseEvalRecord] = []
    for suite_name in ("synthetic_unans", "external_ood", "holdout"):
        new_path = output_dir / f"{suite_name}.jsonl"
        if not new_path.is_file():
            continue
        new_recs = _load_stage3_records(
            new_path, suite=suite_name, resolve_partial_bounds=resolve_partial_bounds
        )
        metrics = compute_eval_metrics(
            model_id=model_label,
            ablation_mode="M3",
            records=new_recs,
            guard_version=GUARD_VERSION,
            llama_server_version=server_version,
            gguf_sha256=gguf_sha256,
        )
        entry: dict[str, Any] = {"metrics": metrics.model_dump(mode="json")}
        if suite_name in ("external_ood", "holdout"):
            pb = compute_partial_bounds_summary(new_recs)
            entry["partial_bounds_coverage"] = {
                "n_partial": pb.n_partial,
                "covered": pb.n_covered,
                "total": pb.n_checked,
                "rate": pb.coverage_rate,
                "median_width": pb.median_width,
                "mean_width": pb.mean_width,
                "n_under_min": pb.n_under_min,
                "n_over_max": pb.n_over_max,
            }
        base_path = (baseline_dir / f"{suite_name}.jsonl") if baseline_dir is not None else None
        if base_path is not None and base_path.is_file() and baseline_dir is not None:
            summary["baseline_v045_regrade"][suite_name] = regrade_baseline_suite(
                baseline_dir, suite_name
            )
            base_recs = _load_stage3_records(
                base_path, suite=suite_name, resolve_partial_bounds=resolve_partial_bounds
            )
            mc_strict = compute_mcnemar_test(base_recs, new_recs, strict=True)
            entry["mcnemar_vs_v040_e4b_raw"] = {
                "n_paired": mc_strict.n_paired,
                "b_only_v040_e4b_raw": mc_strict.b_only_a_correct,
                "c_only_v045_llama": mc_strict.c_only_b_correct,
                "p_value": mc_strict.p_value,
            }
            mc_ext: dict[str, Any] = {
                "strict_accuracy": _format_mcnemar(base_recs, new_recs, mode="strict_accuracy"),
                "non_false_answer": _format_mcnemar(base_recs, new_recs, mode="non_false_answer"),
            }
            if suite_name in ("synthetic_unans", "external_ood"):
                mc_ext["unanswerable_abstain"] = _format_mcnemar(
                    base_recs, new_recs, mode="unanswerable_abstain"
                )
            if suite_name in ("external_ood", "holdout"):
                mc_ext["clinical_utility"] = _format_mcnemar(
                    base_recs, new_recs, mode="clinical_utility"
                )
            entry["mcnemar_extended"] = mc_ext
            all_base_recs.extend(base_recs)
            all_new_recs.extend(new_recs)
        summary["suites"][suite_name] = entry

    if all_base_recs and len(all_base_recs) == len(all_new_recs):
        summary["combined_mcnemar_non_false_answer"] = _format_mcnemar(
            all_base_recs, all_new_recs, mode="non_false_answer"
        )
        summary["combined_mcnemar_unanswerable_abstain"] = _format_mcnemar(
            all_base_recs, all_new_recs, mode="unanswerable_abstain"
        )
    return summary


def regrade_baseline_suite(baseline_dir: Path, suite: str) -> dict[str, Any]:
    """Re-grade archived v0.4.0 baseline JSONL with v0.4.5 grade_prediction()."""
    path = baseline_dir / f"{suite}.jsonl"
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ans_rows = [r for r in rows if r.get("expected_status") == "answerable"]
    if suite == "holdout":
        cases = load_holdout_cases(
            test_csv=REPO_ROOT / "data/medcalc_bench_verified/test_data.csv",
            manifest_path=REPO_ROOT / "data/medcalc_bench_verified/split_manifest.json",
            include_note=False,
        )
        gt_map = {
            f"holdout_{c.row_number}": (c.ground_truth, c.lower_limit, c.upper_limit)
            for c in cases
        }
    elif suite == "external_ood":
        ood = load_external_ood_cohort()
        gt_map = {c.case_id: (c.ground_truth, c.lower_limit, c.upper_limit) for c in ood}
    else:
        gt_map = {}

    old_tol = sum(1 for r in ans_rows if r.get("tolerance_match"))
    new_tol = 0
    for r in ans_rows:
        if r.get("final_verdict") == "ANSWERED" and r.get("calculated_answer") is not None:
            gt, lo, hi = gt_map[str(r["case_id"])]
            if gt is not None and grade_prediction(
                float(r["calculated_answer"]),
                ground_truth=float(gt),
                lower_limit=lo,
                upper_limit=hi,
            ):
                new_tol += 1
    return {
        "n_total": len(rows),
        "n_answerable": len(ans_rows),
        "old_tolerance_match": old_tol,
        "v045_regraded_tolerance_match": new_tol,
        "grader_fix_delta": new_tol - old_tol,
    }


def _log_smoke_raw_response(cid: str, out: Any, logger: _PipelineLogger) -> None:
    raw = ""
    for turn in reversed(getattr(out, "turns", None) or []):
        candidate = getattr(turn, "raw_response_text", None)
        if isinstance(candidate, str) and candidate:
            raw = candidate
            break
    if raw:
        logger.log(
            f"[SMOKE-2] {cid} raw_response_diag: raw_len={len(raw)} "
            f"head={raw[:300]!r} tail={raw[-200:]!r}"
        )


def _run_smoke_gate_2(
    *,
    base_url: str,
    model_name: str,
    model_label: str,
    gguf_sha256: str | None,
    max_tokens: int,
    min_decode_tok_s: float,
    logger: _PipelineLogger,
    smoke_max_completion_tokens: int = 1500,
) -> list[dict[str, Any]]:
    ood_by_id = {c.case_id: c for c in load_external_ood_cohort()}
    results: list[dict[str, Any]] = []
    with OpenAICompatibleAdapter(
        base_url=base_url,
        model=model_name,
        timeout_sec=180.0,
        backend_profile="llama_server",
    ) as adapter:
        engine = ParacelsusEngine(
            adapter=adapter,
            model_id=model_label,
            max_repair_turns=2,
            include_max_length=True,
            gguf_sha256=gguf_sha256,
        )
        for cid in ("ood_cha2ds2_01", "ood_wellsdvt_01"):
            case = ood_by_id[cid]
            out = engine.run_case(
                case_id=case.case_id,
                calculator_id=case.calculator_id,
                patient_note=case.patient_note,
                question=case.question,
                temporal_mode="admission_baseline",
                missing_criterion_policy=case.missing_criterion_policy,
                mode="eval",
                max_tokens=max_tokens,
            )
            t0 = out.turns[0] if out.turns else None
            tok_s = t0.metrics.decode_tok_s if t0 else 0.0
            prompt_tok = t0.metrics.prompt_tokens if t0 else 0
            cached_tok = t0.metrics.cached_tokens if t0 else 0
            completion_tok = sum(t.metrics.completion_tokens for t in out.turns)
            violations = sorted({v.code for t in out.turns for v in t.guard_result.violations})
            abstention_reason = str(getattr(out, "abstention_reason", "") or "")
            flag_codes = {
                str(getattr(f, "flag_code", ""))
                for f in (getattr(out, "clinical_flags", None) or [])
            }
            logger.log(
                f"[SMOKE-2] {cid}: outcome={out.outcome} predicted={out.calculated_answer} "
                f"completion_tokens={completion_tok} decode_tok_s={tok_s:.2f} "
                f"prompt={prompt_tok} cached={cached_tok} violations={violations} "
                f"err={out.terminal_error_code}"
            )
            if out.terminal_error_code is not None:
                _log_smoke_raw_response(cid, out, logger)
                raise RuntimeError(f"Smoke Gate FAIL on {cid}: {out.terminal_error_code}")
            if tok_s < min_decode_tok_s:
                _log_smoke_raw_response(cid, out, logger)
                raise RuntimeError(
                    f"Smoke Gate FAIL on {cid}: decode_tok_s={tok_s:.2f} < {min_decode_tok_s:.1f}"
                )
            if gguf_sha256 is not None and out.provenance.gguf_sha256 != gguf_sha256:
                _log_smoke_raw_response(cid, out, logger)
                raise RuntimeError(f"Smoke Gate FAIL on {cid}: gguf_sha256 mismatch")
            if prompt_tok < cached_tok:
                _log_smoke_raw_response(cid, out, logger)
                raise RuntimeError(f"Smoke Gate FAIL on {cid}: prompt_tokens < cached_tokens")
            if (
                "invalid_json" in violations
                or "invalid_json" in abstention_reason.lower()
                or "invalid_json" in flag_codes
            ):
                _log_smoke_raw_response(cid, out, logger)
                raise RuntimeError(
                    f"Smoke Gate FAIL on {cid}: invalid_json detected "
                    f"(violations={violations}, reason={abstention_reason!r})"
                )
            if completion_tok > smoke_max_completion_tokens:
                _log_smoke_raw_response(cid, out, logger)
                raise RuntimeError(
                    f"Smoke Gate FAIL on {cid}: completion_tokens={completion_tok} "
                    f"> {smoke_max_completion_tokens} (possible thinking/generation loop)"
                )
            if out.outcome == "ABSTAIN":
                logger.log(
                    f"[SMOKE-2] {cid}: legitimate clinical ABSTAIN without invalid_json "
                    f"(violations={violations}, completion_tokens={completion_tok})"
                )
            results.append(
                {
                    "case_id": cid,
                    "outcome": out.outcome,
                    "calculated_answer": out.calculated_answer,
                    "completion_tokens": completion_tok,
                    "decode_tok_s": round(tok_s, 3),
                    "violations": violations,
                }
            )
    answered_count = sum(1 for r in results if r["outcome"] in ("ANSWERED", "PARTIAL"))
    if answered_count < 1:
        raise RuntimeError(
            "Smoke Gate FAIL: 0/2 gate cases returned ANSWERED or PARTIAL "
            f"(outcomes={[r['outcome'] for r in results]})."
        )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified CLI Eval Pipeline for llama-server (UD-Q4_K_XL / Q8_0, v0.4.5)."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("/content/models"))
    parser.add_argument("--llama-bin-dir", type=Path, default=Path("/content/llama-bin"))
    parser.add_argument("--llama-bin-archive", type=Path, default=None)
    parser.add_argument("--llama-cpp-ref", default=None)
    parser.add_argument("--cuda-arch", default=None)
    parser.add_argument("--build-jobs", type=int, default=None)
    parser.add_argument("--build-cache-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    parser.add_argument("--gguf-filename", default=DEFAULT_GGUF_FILENAME)
    parser.add_argument("--model-label", default=DEFAULT_MODEL_LABEL)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--min-vram-mib", type=float, default=3000.0)
    parser.add_argument("--min-decode-tok-s", type=float, default=20.0)
    parser.add_argument("--probe-max-completion-tokens", type=int, default=150)
    parser.add_argument("--smoke-max-completion-tokens", type=int, default=1500)
    parser.add_argument("--extra-server-arg", action="append", default=[])
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-post033-smoke", action="store_true")
    parser.add_argument("--reuse-server", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = _PipelineLogger(None if args.dry_run else args.output_dir / "pipeline.log")

    calc_count = len(list_calculator_slugs())
    logger.log(
        f"Stage A Preflight: paracelsus={__version__}, guard={GUARD_VERSION}, calcs={calc_count}"
    )

    if args.dry_run:
        post033_path = REPO_ROOT / "data" / "eval" / "post_v033_live_smoke.jsonl"
        post033_n = len(
            [ln for ln in post033_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        )
        unans_n = len(load_spec_json("synthetic_anthropometry_unanswerable.json")["cases"])
        ood_n = len(load_external_ood_cohort())
        test_csv = REPO_ROOT / "data/medcalc_bench_verified/test_data.csv"
        manifest_path = REPO_ROOT / "data/medcalc_bench_verified/split_manifest.json"
        holdout_n: int | str = (
            len(
                load_holdout_cases(
                    test_csv=test_csv,
                    manifest_path=manifest_path,
                    include_note=False,
                )
            )
            if test_csv.is_file() and manifest_path.is_file()
            else "not_present_in_checkout"
        )
        plan_cmd = build_llama_server_command(
            server_bin=args.llama_bin_dir / "llama-server",
            gguf_path=args.models_dir / args.gguf_filename,
            port=args.port,
            ctx_size=args.ctx_size,
            extra_server_args=args.extra_server_arg,
        )
        logger.log(
            f"[DRY-RUN] Datasets OK: post033={post033_n}, unans={unans_n}, "
            f"ood={ood_n}, holdout={holdout_n}, baseline_dir_exists={args.baseline_dir.is_dir()}"
        )
        logger.log(f"[DRY-RUN] Planned llama-server cmd: {' '.join(plan_cmd)}")
        logger.log(f"[DRY-RUN] Output dir: {args.output_dir} | smoke_only={args.smoke_only}")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    logger.log(f"GPU: {gpu_info}")

    base_url = f"http://127.0.0.1:{args.port}"
    gguf_path = args.models_dir / args.gguf_filename
    if not gguf_path.is_file():
        from huggingface_hub import hf_hub_download

        args.models_dir.mkdir(parents=True, exist_ok=True)
        logger.log(f"Stage C: downloading {args.hf_repo}/{args.gguf_filename} -> {args.models_dir}")
        downloaded = hf_hub_download(
            repo_id=args.hf_repo,
            filename=args.gguf_filename,
            local_dir=str(args.models_dir),
        )
        gguf_path = Path(downloaded)
    gguf_sha256 = sha256_file(gguf_path)
    logger.log(
        f"Stage C: GGUF ready ({gguf_path.stat().st_size / 1e9:.2f} GB, sha256={gguf_sha256})"
    )

    server_proc: subprocess.Popen[Any] | None = None
    server_log = Path("/tmp/llama_server.log")
    server_version = "reused"
    server_cmd: list[str] = []

    try:
        if not args.reuse_server:
            server_bin, server_version = _ensure_llama_server(
                llama_bin_dir=args.llama_bin_dir,
                build_cache_dir=args.build_cache_dir,
                logger=logger,
                llama_bin_archive=args.llama_bin_archive,
                llama_cpp_ref=args.llama_cpp_ref,
                cuda_arch=args.cuda_arch,
                build_jobs=args.build_jobs,
            )
            server_cmd = build_llama_server_command(
                server_bin=server_bin,
                gguf_path=gguf_path,
                port=args.port,
                ctx_size=args.ctx_size,
                extra_server_args=args.extra_server_arg,
            )
            logger.log(f"Stage D: launching llama-server: {' '.join(server_cmd)}")
            with server_log.open("w", encoding="utf-8") as log_fh:
                server_proc = subprocess.Popen(
                    server_cmd,
                    env=_server_env(server_bin.parent),
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
        _wait_for_health_and_gates(
            base_url=base_url,
            model_name=args.gguf_filename,
            min_vram_mib=args.min_vram_mib,
            logger=logger,
            check_vram=not args.reuse_server,
            probe_max_completion_tokens=args.probe_max_completion_tokens,
        )

        logger.log("Stage E: running 2-case Smoke Gate...")
        smoke2 = _run_smoke_gate_2(
            base_url=base_url,
            model_name=args.gguf_filename,
            model_label=args.model_label,
            gguf_sha256=gguf_sha256,
            max_tokens=args.max_tokens,
            min_decode_tok_s=args.min_decode_tok_s,
            logger=logger,
            smoke_max_completion_tokens=args.smoke_max_completion_tokens,
        )

        if not args.skip_post033_smoke:
            logger.log("Stage E: running 18-case Post-v0.3.3 Live Smoke Suite...")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_post033_smoke.py"),
                    "--backend",
                    "openai",
                    "--base-url",
                    base_url,
                    "--model",
                    args.gguf_filename,
                    "--model-label",
                    args.model_label,
                    "--gguf-path",
                    str(gguf_path),
                    "--max-tokens",
                    str(args.max_tokens),
                    "--include-max-length",
                    "--output",
                    str(args.output_dir / "post033_smoke.jsonl"),
                    "--resume",
                ],
                cwd=str(REPO_ROOT),
                check=True,
            )

        if not args.smoke_only:
            logger.log("Stage F: running full 288-case Stage 3 contour (--resume)...")
            for suite_name in ("synthetic_unans", "external_ood", "holdout"):
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "run_stage3_eval.py"),
                        "--suite",
                        suite_name,
                        "--backend",
                        "openai",
                        "--base-url",
                        base_url,
                        "--model",
                        args.gguf_filename,
                        "--model-label",
                        args.model_label,
                        "--gguf-path",
                        str(gguf_path),
                        "--gguf-quant",
                        infer_gguf_quant(args.gguf_filename),
                        "--llama-server-version",
                        server_version,
                        "--max-tokens",
                        str(args.max_tokens),
                        "--include-max-length",
                        "--output-dir",
                        str(args.output_dir),
                        "--resume",
                    ],
                    cwd=str(REPO_ROOT),
                    check=True,
                )
    finally:
        if not args.reuse_server:
            stop_server_process(server_proc, server_log, args.output_dir, logger)

    logger.log("Stage G: aggregating metrics, strict McNemar, and baseline re-grade...")
    gpu_name = gpu_info.split(",")[0].strip() if gpu_info else None
    summary = build_stage3_summary(
        output_dir=args.output_dir,
        baseline_dir=args.baseline_dir,
        model_label=args.model_label,
        server_version=server_version,
        server_cmd=server_cmd,
        gguf_filename=args.gguf_filename,
        gguf_sha256=gguf_sha256,
        smoke2=smoke2,
        gpu_name=gpu_name,
        smoke_only=args.smoke_only,
        resolve_partial_bounds=True,
    )

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "model_label": args.model_label,
                "paracelsus_version": __version__,
                "guard_version": GUARD_VERSION,
                "llama_server_version": server_version,
                "llama_server_cmd": server_cmd,
                "gguf_sha256": gguf_sha256,
                "timestamp_utc": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.sync()
    logger.log("Pipeline complete and synced to disk.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
