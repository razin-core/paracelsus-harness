"""Unit tests for scripts/run_colab_grpo_phase_b_v3.sh (offline, zero Colab/GPU)."""

from __future__ import annotations

import os
import subprocess
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_SCRIPT = REPO_ROOT / "scripts/run_colab_grpo_phase_b_v3.sh"


def _run_bash(
    snippet: str, *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return subprocess.run(
        ["bash", "-c", snippet],
        capture_output=True,
        text=True,
        env=merged_env,
        check=False,
    )


def _make_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


class TestColabPhaseBv3Runner:
    def test_bash_syntax_valid(self) -> None:
        proc = subprocess.run(
            ["bash", "-n", str(RUNNER_SCRIPT)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_build_grpo_train_args_a100_and_l4_profiles(self) -> None:
        proc_a100 = _run_bash(f'source "{RUNNER_SCRIPT}"; build_grpo_train_args "A100"')
        assert proc_a100.returncode == 0, proc_a100.stderr
        a100_args = proc_a100.stdout.splitlines()
        assert "--grpo-merge-sft-before-rl" in a100_args
        assert "--no-enable-thinking" in a100_args
        assert a100_args[a100_args.index("--kl-beta") + 1] == "0.02"
        assert a100_args[a100_args.index("--lr") + 1] == "3e-6"
        assert a100_args[a100_args.index("--temperature") + 1] == "0.9"
        assert a100_args[a100_args.index("--max-steps") + 1] == "100"
        assert a100_args[a100_args.index("--save-steps") + 1] == "25"
        assert a100_args[a100_args.index("--max-completion-length") + 1] == "768"
        assert a100_args[a100_args.index("--batch-size") + 1] == "1"
        assert a100_args[a100_args.index("--grad-accum") + 1] == "8"
        assert a100_args[a100_args.index("--num-generations") + 1] == "8"
        assert a100_args[a100_args.index("--generation-batch-size") + 1] == "8"
        assert a100_args[a100_args.index("--grpo-max-prompt-tokens") + 1] == "3200"

        proc_l4 = _run_bash(f'source "{RUNNER_SCRIPT}"; build_grpo_train_args "L4"')
        assert proc_l4.returncode == 0, proc_l4.stderr
        l4_args = proc_l4.stdout.splitlines()
        assert l4_args[l4_args.index("--num-generations") + 1] == "4"
        assert l4_args[l4_args.index("--generation-batch-size") + 1] == "4"
        assert l4_args[l4_args.index("--grpo-max-prompt-tokens") + 1] == "2560"

    def test_is_gpu_unavailable_error_strictly_matches_503_or_capacity(self) -> None:
        assert (
            _run_bash(
                f'source "{RUNNER_SCRIPT}"; is_gpu_unavailable_error "HTTP 503 Service Unavailable"'
            ).returncode
            == 0
        )
        assert (
            _run_bash(
                f'source "{RUNNER_SCRIPT}"; is_gpu_unavailable_error "CUDA out of memory"'
            ).returncode
            == 1
        )
        assert (
            _run_bash(
                f'source "{RUNNER_SCRIPT}"; is_gpu_unavailable_error "HTTP 403 Forbidden"'
            ).returncode
            == 1
        )

    def test_provision_session_retries_only_on_503(self, tmp_path: Path) -> None:
        log_file = tmp_path / "colab_calls.log"
        mock_colab = _make_executable(
            tmp_path / "mock_colab",
            f"""#!/usr/bin/env bash
echo "$@" >> "{log_file}"
if [[ "$*" == *"--gpu A100"* ]]; then
  echo "HTTP 503 Service Unavailable" >&2
  exit 1
fi
exit 0
""",
        )
        proc = _run_bash(
            f'source "{RUNNER_SCRIPT}"; provision_session && echo "GPU=$ACTIVE_GPU"',
            env={"COLAB_BIN": str(mock_colab), "SESSION_NAME": "test-s1"},
        )
        assert proc.returncode == 0, proc.stderr
        assert "GPU=L4" in proc.stdout
        calls = log_file.read_text(encoding="utf-8").splitlines()
        assert len(calls) == 2
        assert "--gpu A100" in calls[0]
        assert "--gpu L4" in calls[1]

        # Non-503 error (403) must abort immediately without trying L4.
        log_file_403 = tmp_path / "colab_403.log"
        mock_colab_403 = _make_executable(
            tmp_path / "mock_colab_403",
            f"""#!/usr/bin/env bash
echo "$@" >> "{log_file_403}"
echo "HTTP 403 Unauthorized" >&2
exit 1
""",
        )
        proc_403 = _run_bash(
            f'source "{RUNNER_SCRIPT}"; provision_session',
            env={"COLAB_BIN": str(mock_colab_403), "SESSION_NAME": "test-s2"},
        )
        assert proc_403.returncode == 1
        assert len(log_file_403.read_text(encoding="utf-8").splitlines()) == 1

    def test_sync_once_downloads_slim_archive_and_rejects_forbidden_files(
        self, tmp_path: Path
    ) -> None:
        # Build two tar.gz fixtures: one clean slim archive, one poisoned with optimizer.pt.
        clean_src = tmp_path / "clean_src"
        clean_src.mkdir()
        (clean_src / "adapter_model.safetensors").write_bytes(b"A" * 2048)
        (clean_src / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
        (clean_src / "trainer_state.json").write_text('{"global_step": 25}', encoding="utf-8")
        clean_tar = tmp_path / "clean.tar.gz"
        with tarfile.open(clean_tar, "w:gz") as tf:
            for name in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
                tf.add(clean_src / name, arcname=name)

        bad_src = tmp_path / "bad_src"
        bad_src.mkdir()
        (bad_src / "adapter_model.safetensors").write_bytes(b"B" * 2048)
        (bad_src / "optimizer.pt").write_bytes(b"O" * 1024)
        bad_tar = tmp_path / "bad.tar.gz"
        with tarfile.open(bad_tar, "w:gz") as tf:
            for name in ("adapter_model.safetensors", "optimizer.pt"):
                tf.add(bad_src / name, arcname=name)

        tar_calls = tmp_path / "tar_calls.log"
        mock_colab = _make_executable(
            tmp_path / "mock_colab",
            f"""#!/usr/bin/env bash
cmd="${{@: -1}}"
if [[ "$cmd" == *"reward_trace.jsonl"* ]]; then
  echo '{{"reward": 0.9, "outcome": "ANSWERED"}}'
  exit 0
fi
if [[ "$cmd" == *"find "* ]]; then
  printf 'checkpoint-25\\ncheckpoint-50\\n'
  exit 0
fi
if [[ "$cmd" == *"checkpoint-25"* ]]; then
  echo "checkpoint-25" >> "{tar_calls}"
  cat "{clean_tar}"
  exit 0
fi
if [[ "$cmd" == *"checkpoint-50"* ]]; then
  echo "checkpoint-50" >> "{tar_calls}"
  cat "{bad_tar}"
  exit 0
fi
exit 1
""",
        )
        run_dir = tmp_path / "run_out"
        env = {
            "COLAB_BIN": str(mock_colab),
            "LOCAL_RUN_DIR": str(run_dir),
            "SESSION_NAME": "sync-sess",
            "MIN_CKPT_TAR_BYTES": "100",
        }
        proc = _run_bash(f'source "{RUNNER_SCRIPT}"; sync_once; sync_once', env=env)
        assert proc.returncode == 0, proc.stderr

        assert (run_dir / "reward_trace.jsonl").is_file()
        assert (run_dir / "checkpoints/checkpoint-25.tar.gz").is_file()
        assert (run_dir / "checkpoints/checkpoint-25.synced").is_file()
        # checkpoint-50 contained optimizer.pt -> must be rejected and NOT marked .synced.
        assert not (run_dir / "checkpoints/checkpoint-50.tar.gz").exists()
        assert not (run_dir / "checkpoints/checkpoint-50.synced").exists()
        # Second sync_once must NOT re-download already-synced checkpoint-25.
        called = tar_calls.read_text(encoding="utf-8").splitlines()
        assert called.count("checkpoint-25") == 1

    def test_cleanup_on_exit_single_liveness_check_dead_vs_alive(self, tmp_path: Path) -> None:
        # 1. Dead/preempted session: exactly 1 status check, 0 ssh/stop calls, notify sent.
        dead_log = tmp_path / "dead_colab.log"
        dead_notify_log = tmp_path / "dead_notify.log"
        mock_dead_colab = _make_executable(
            tmp_path / "mock_dead_colab",
            f"""#!/usr/bin/env bash
echo "$@" >> "{dead_log}"
if [[ "$1" == "status" ]]; then exit 1; fi
if [[ "$1" == "sessions" ]]; then echo "Balance: 512.40 CU"; exit 0; fi
exit 0
""",
        )
        mock_notify = _make_executable(
            tmp_path / "mock_notify",
            f"""#!/usr/bin/env bash
echo "$@" >> "{dead_notify_log}"
""",
        )
        run_dir = tmp_path / "dead_run"
        (run_dir / "checkpoints").mkdir(parents=True)
        (run_dir / "checkpoints/checkpoint-25.synced").touch()
        (run_dir / "reward_trace.jsonl").write_text("{}\n{}\n", encoding="utf-8")

        proc_dead = _run_bash(
            f'source "{RUNNER_SCRIPT}"; SESSION_PROVISIONED=1; ACTIVE_GPU="L4"; '
            "FINAL_EXIT_CODE=255; cleanup_on_exit",
            env={
                "COLAB_BIN": str(mock_dead_colab),
                "NOTIFY_SCRIPT": str(mock_notify),
                "LOCAL_RUN_DIR": str(run_dir),
                "SESSION_NAME": "dead-sess",
            },
        )
        assert proc_dead.returncode == 0, proc_dead.stderr
        dead_calls = dead_log.read_text(encoding="utf-8").splitlines()
        assert sum(1 for c in dead_calls if c.startswith("status ")) == 1
        assert not any(c.startswith(("ssh ", "stop ")) for c in dead_calls)
        notify_msg = dead_notify_log.read_text(encoding="utf-8")
        assert "checkpoint-25" in notify_msg
        assert "512.40 CU" in notify_msg
        assert "FAILED (exit=255)" in notify_msg

        # 2. Alive session: runs final sync, deletes /content/.hf_token, calls colab stop, notifies.
        alive_log = tmp_path / "alive_colab.log"
        alive_notify_log = tmp_path / "alive_notify.log"
        mock_alive_colab = _make_executable(
            tmp_path / "mock_alive_colab",
            f"""#!/usr/bin/env bash
echo "$@" >> "{alive_log}"
if [[ "$1" == "status" ]]; then exit 0; fi
if [[ "$1" == "sessions" ]]; then echo "Balance: 510.00 CU"; exit 0; fi
exit 0
""",
        )
        mock_alive_notify = _make_executable(
            tmp_path / "mock_alive_notify",
            f"""#!/usr/bin/env bash
echo "$@" >> "{alive_notify_log}"
""",
        )
        proc_alive = _run_bash(
            f'source "{RUNNER_SCRIPT}"; SESSION_PROVISIONED=1; ACTIVE_GPU="A100"; '
            "FINAL_EXIT_CODE=0; cleanup_on_exit",
            env={
                "COLAB_BIN": str(mock_alive_colab),
                "NOTIFY_SCRIPT": str(mock_alive_notify),
                "LOCAL_RUN_DIR": str(tmp_path / "alive_run"),
                "SESSION_NAME": "alive-sess",
            },
        )
        assert proc_alive.returncode == 0, proc_alive.stderr
        alive_calls = alive_log.read_text(encoding="utf-8").splitlines()
        assert sum(1 for c in alive_calls if c.startswith("status ")) == 1
        assert any("rm -f '/content/.hf_token'" in c for c in alive_calls)
        assert any(c.startswith("stop -s alive-sess") for c in alive_calls)
        assert "SUCCESS" in alive_notify_log.read_text(encoding="utf-8")

    def test_preflight_blocks_before_colab_new_and_default_adapter_path(
        self, tmp_path: Path
    ) -> None:
        proc_path = _run_bash(
            f'source "{RUNNER_SCRIPT}"; echo "$LOCAL_SFT_ADAPTER_DIR"'
        )
        assert proc_path.returncode == 0
        assert proc_path.stdout.strip().endswith(
            "runs/abstain_lora_distill_v3/sft_adapter_v3"
        )

        colab_log = tmp_path / "colab_preflight.log"
        mock_colab = _make_executable(
            tmp_path / "mock_colab",
            f"""#!/usr/bin/env bash
echo "$@" >> "{colab_log}"
exit 0
""",
        )
        missing_adapter = tmp_path / "missing_sft_v3"
        missing_adapter.mkdir()
        ds_file = tmp_path / "grpo.jsonl"
        ds_file.write_text("{}\n", encoding="utf-8")
        tok_file = tmp_path / "hf_tok"
        tok_file.write_text("dummy", encoding="utf-8")

        proc = _run_bash(
            f'bash "{RUNNER_SCRIPT}"',
            env={
                "COLAB_BIN": str(mock_colab),
                "NOTIFY_SCRIPT": "/nonexistent/notify",
                "LOCAL_RUN_DIR": str(tmp_path / "preflight_run"),
                "LOCAL_SFT_ADAPTER_DIR": str(missing_adapter),
                "LOCAL_GRPO_DATASET": str(ds_file),
                "HF_TOKEN_FILE": str(tok_file),
            },
        )
        assert proc.returncode != 0
        assert "Missing local SFT v3 adapter" in proc.stderr
        logged = colab_log.read_text(encoding="utf-8") if colab_log.exists() else ""
        assert "new " not in logged

    def test_stage2b_dpo_runner_syntax_and_preflight_blocks_before_colab_new(
        self, tmp_path: Path
    ) -> None:
        stage2b_script = REPO_ROOT / "scripts/run_colab_stage2b_dpo.sh"
        proc_syntax = subprocess.run(
            ["bash", "-n", str(stage2b_script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_syntax.returncode == 0, proc_syntax.stderr

        colab_log = tmp_path / "stage2b_colab.log"
        mock_colab = _make_executable(
            tmp_path / "mock_colab_s2b",
            f"""#!/usr/bin/env bash
echo "$@" >> "{colab_log}"
exit 0
""",
        )
        missing_adapter = tmp_path / "missing_sft_v3"
        missing_adapter.mkdir()
        proc = _run_bash(
            f'bash "{stage2b_script}"',
            env={
                "COLAB_BIN": str(mock_colab),
                "NOTIFY_SCRIPT": "/nonexistent/notify",
                "LOCAL_AUDIT_DIR": str(tmp_path / "audit_out"),
                "LOCAL_SFT_ADAPTER_DIR": str(missing_adapter),
            },
        )
        assert proc.returncode != 0
        assert "Missing local SFT v3 adapter" in proc.stderr
        logged = colab_log.read_text(encoding="utf-8") if colab_log.exists() else ""
        assert "new " not in logged
