#!/usr/bin/env bash
# Paracelsus v0.4.0 — Phase B v3 GRPO Colab Runner (A100 -> L4 fallback + Live VPS Backup).
#
# Features:
#   - GRPO v3 hyperparams: --grpo-merge-sft-before-rl --kl-beta 0.02 --lr 3e-6 --temperature 0.9
#     --max-steps 100 --save-steps 25 --max-completion-length 768 --batch-size 1 --grad-accum 8
#     --no-enable-thinking
#   - GPU provisioning fallback strictly restricted to HTTP 503 / GPU unavailability (A100 -> L4);
#     post-start failures (OOM, non-zero exit, preemption 255) exit immediately without restart.
#   - Background VPS sync daemon (15-min interval, killed on EXIT): pulls reward_trace.jsonl and
#     slim checkpoint-* archives (adapter_model.safetensors, adapter_config.json, trainer_state.json;
#     strictly excluding optimizer.pt and tokenizer.json) over binary `colab ssh` stream with
#     size + `tar -tzf` verification and `.synced` markers.
#   - Clean EXIT trap: single session-liveness check, final sync + /content/.hf_token removal +
#     `colab stop` if alive, and Telegram notification with saved checkpoints and CU balance.

set -euo pipefail

# Configurable paths & runtime parameters (override via env for testing or custom runs)
COLAB_BIN="${COLAB_BIN:-/home/ubuntu/.local/bin/colab}"
NOTIFY_SCRIPT="${NOTIFY_SCRIPT:-/home/ubuntu/notify_user.py}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/colab_ed25519}"
REPO_URL="${REPO_URL:-https://github.com/razin-core/paracelsus-harness.git}"
REPO_BRANCH="${REPO_BRANCH:-feat/abstain-lora}"
SESSION_NAME="${SESSION_NAME:-paracelsus-grpo-v3-$(date +%Y%m%d-%H%M%S)}"
LOCAL_REPO_DIR="${LOCAL_REPO_DIR:-/home/ubuntu/paracelsus-harness}"
LOCAL_RUN_DIR="${LOCAL_RUN_DIR:-$LOCAL_REPO_DIR/runs/abstain_lora_grpo_v3_$(date +%Y%m%d_%H%M%S)}"
LOCAL_SFT_ADAPTER_DIR="${LOCAL_SFT_ADAPTER_DIR:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/sft_adapter_v3}"
LOCAL_GRPO_DATASET="${LOCAL_GRPO_DATASET:-$LOCAL_REPO_DIR/data/abstain_lora/grpo_train_focused.jsonl}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"

REMOTE_WORKDIR="${REMOTE_WORKDIR:-/content/paracelsus-harness}"
REMOTE_SFT_DIR="${REMOTE_SFT_DIR:-/content/sft_adapter_v3}"
REMOTE_DATASET_PATH="${REMOTE_DATASET_PATH:-/content/grpo_train_focused.jsonl}"
REMOTE_OUT_DIR="${REMOTE_OUT_DIR:-/content/abstain_lora_grpo_v3}"
REMOTE_HF_TOKEN="${REMOTE_HF_TOKEN:-/content/.hf_token}"

SYNC_INTERVAL_SEC="${SYNC_INTERVAL_SEC:-900}"
MIN_CKPT_TAR_BYTES="${MIN_CKPT_TAR_BYTES:-1024}"
GPU_PROFILES=("A100" "L4")

# Runtime state tracked across trap EXIT
ACTIVE_GPU=""
SESSION_PROVISIONED=0
TRAINING_STARTED=0
SYNC_PID=""
FINAL_EXIT_CODE=0

log() {
  printf '[%s] [grpo-v3] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" >&2
}

is_gpu_unavailable_error() {
  local err_text="$1"
  if printf '%s' "$err_text" | grep -Eqi '(HTTP[^0-9]*503|\b503\b|Service Unavailable|GPU.*unavailable|not available|no capacity|cannot allocate|currently unavailable)'; then
    return 0
  fi
  return 1
}

build_grpo_train_args() {
  local gpu="$1"
  local num_gens="4"
  local gen_batch="4"
  local max_prompt_tokens="2560"

  if [[ "$gpu" == "A100" ]]; then
    num_gens="8"
    gen_batch="8"
    max_prompt_tokens="3200"
  elif [[ "$gpu" == "L4" ]]; then
    num_gens="4"
    gen_batch="4"
    max_prompt_tokens="2560"
  else
    log "Unsupported GPU profile for Phase B v3: $gpu"
    return 1
  fi

  printf '%s\n' \
    "--mode" "grpo" \
    "--grpo-dataset" "$REMOTE_DATASET_PATH" \
    "--init-adapter" "$REMOTE_SFT_DIR" \
    "--grpo-merge-sft-before-rl" \
    "--no-use-4bit" \
    "--output-dir" "$REMOTE_OUT_DIR" \
    "--kl-beta" "0.02" \
    "--lr" "3e-6" \
    "--temperature" "0.9" \
    "--max-steps" "100" \
    "--save-steps" "25" \
    "--max-completion-length" "768" \
    "--batch-size" "1" \
    "--grad-accum" "8" \
    "--num-generations" "$num_gens" \
    "--generation-batch-size" "$gen_batch" \
    "--grpo-max-prompt-tokens" "$max_prompt_tokens" \
    "--no-enable-thinking" \
    "--report-to" "none"
}

colab_session_alive() {
  if [[ "$SESSION_PROVISIONED" -ne 1 ]]; then
    return 1
  fi
  "$COLAB_BIN" status -s "$SESSION_NAME" >/dev/null 2>&1
}

get_cu_balance() {
  local out=""
  out="$("$COLAB_BIN" sessions 2>/dev/null || true)"
  local bal=""
  bal="$(printf '%s\n' "$out" | grep -Eo '[0-9]+(\.[0-9]+)?\s*CU' | head -n 1 || true)"
  if [[ -n "$bal" ]]; then
    printf '%s' "$bal"
  else
    printf 'unknown'
  fi
}

list_saved_checkpoints() {
  local ckpt_dir="$LOCAL_RUN_DIR/checkpoints"
  if [[ ! -d "$ckpt_dir" ]]; then
    printf 'none'
    return 0
  fi
  local saved=()
  local marker
  shopt -s nullglob
  for marker in "$ckpt_dir"/*.synced; do
    saved+=("$(basename "$marker" .synced)")
  done
  shopt -u nullglob
  if [[ "${#saved[@]}" -eq 0 ]]; then
    printf 'none'
  else
    local IFS=','
    printf '%s' "${saved[*]}"
  fi
}

sync_once() {
  mkdir -p "$LOCAL_RUN_DIR/checkpoints"

  # 1. Pull latest reward_trace.jsonl via binary SSH stream.
  local trace_tmp="$LOCAL_RUN_DIR/reward_trace.jsonl.tmp"
  if "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
      "test -f '$REMOTE_OUT_DIR/reward_trace.jsonl' && cat '$REMOTE_OUT_DIR/reward_trace.jsonl'" \
      </dev/null >"$trace_tmp" 2>/dev/null; then
    if [[ -s "$trace_tmp" ]]; then
      mv -f "$trace_tmp" "$LOCAL_RUN_DIR/reward_trace.jsonl"
    else
      rm -f "$trace_tmp"
    fi
  else
    rm -f "$trace_tmp"
  fi

  # 2. Discover remote checkpoint-* directories and pull unsynced slim archives.
  local ckpt_list=""
  ckpt_list="$("$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
      "find '$REMOTE_OUT_DIR' -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' 2>/dev/null | sort -V" \
      </dev/null 2>/dev/null || true)"

  local ckpt
  while IFS= read -r ckpt; do
    [[ -z "$ckpt" ]] && continue
    local marker="$LOCAL_RUN_DIR/checkpoints/${ckpt}.synced"
    if [[ -f "$marker" ]]; then
      continue
    fi

    local tgz_tmp="$LOCAL_RUN_DIR/checkpoints/${ckpt}.tar.gz.tmp"
    local tgz_final="$LOCAL_RUN_DIR/checkpoints/${ckpt}.tar.gz"
    log "Syncing slim archive for ${ckpt}..."

    # Pack strictly adapter_model.safetensors, adapter_config.json, trainer_state.json
    # (NEVER optimizer.pt or tokenizer.json).
    local remote_tar_cmd
    remote_tar_cmd="cd '$REMOTE_OUT_DIR/$ckpt' && test -f adapter_model.safetensors && test -f adapter_config.json && test -f trainer_state.json && tar -czf - adapter_model.safetensors adapter_config.json trainer_state.json"

    if ! "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "$remote_tar_cmd" \
        </dev/null >"$tgz_tmp" 2>/dev/null; then
      rm -f "$tgz_tmp"
      log "WARN: Failed to stream slim archive for ${ckpt}; will retry next cycle."
      continue
    fi

    local size_bytes=0
    size_bytes="$(wc -c <"$tgz_tmp" | tr -d ' ')"
    if [[ "$size_bytes" -lt "$MIN_CKPT_TAR_BYTES" ]]; then
      rm -f "$tgz_tmp"
      log "WARN: Slim archive for ${ckpt} too small (${size_bytes}B < ${MIN_CKPT_TAR_BYTES}B); discarding."
      continue
    fi

    local tar_entries=""
    if ! tar_entries="$(tar -tzf "$tgz_tmp" 2>/dev/null)"; then
      rm -f "$tgz_tmp"
      log "WARN: tar -tzf integrity check failed for ${ckpt}; discarding."
      continue
    fi

    if printf '%s\n' "$tar_entries" | grep -Eq '(^|/)(optimizer\.pt|tokenizer\.json)$'; then
      rm -f "$tgz_tmp"
      log "ERROR: Forbidden file (optimizer.pt/tokenizer.json) found in ${ckpt} archive; discarding."
      continue
    fi

    mv -f "$tgz_tmp" "$tgz_final"
    touch "$marker"
    log "Saved slim checkpoint ${ckpt} (${size_bytes} bytes)."
  done <<< "$ckpt_list"
}

start_sync_daemon() {
  (
    while true; do
      sleep "$SYNC_INTERVAL_SEC"
      sync_once || true
    done
  ) &
  SYNC_PID="$!"
  log "Started background VPS sync daemon (pid=$SYNC_PID, interval=${SYNC_INTERVAL_SEC}s)."
}

stop_sync_daemon() {
  if [[ -n "$SYNC_PID" ]]; then
    kill "$SYNC_PID" 2>/dev/null || true
    wait "$SYNC_PID" 2>/dev/null || true
    SYNC_PID=""
  fi
}

cleanup_on_exit() {
  local rc=$?
  if [[ "$FINAL_EXIT_CODE" -ne 0 ]]; then
    rc="$FINAL_EXIT_CODE"
  fi
  trap - EXIT

  stop_sync_daemon

  local session_state="not_provisioned"
  if [[ "$SESSION_PROVISIONED" -eq 1 ]]; then
    # Single liveness check (never spam repeated "Session not found" calls after preemption).
    if colab_session_alive; then
      session_state="alive_cleaned"
      log "Session $SESSION_NAME is alive; running final sync, wiping token, and stopping VM..."
      sync_once || true
      "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
        "rm -f '$REMOTE_HF_TOKEN'" </dev/null >/dev/null 2>&1 || true
      "$COLAB_BIN" stop -s "$SESSION_NAME" >/dev/null 2>&1 || true
    else
      session_state="dead_or_preempted"
      log "Session $SESSION_NAME is no longer alive (preempted/stopped); skipping remote cleanup."
    fi
  fi

  local saved_ckpts
  saved_ckpts="$(list_saved_checkpoints)"
  local trace_lines=0
  if [[ -f "$LOCAL_RUN_DIR/reward_trace.jsonl" ]]; then
    trace_lines="$(wc -l <"$LOCAL_RUN_DIR/reward_trace.jsonl" | tr -d ' ')"
  fi
  local cu_balance
  cu_balance="$(get_cu_balance)"

  local status_label="SUCCESS"
  local notify_type="task"
  if [[ "$rc" -ne 0 ]]; then
    status_label="FAILED (exit=$rc)"
    notify_type="error"
  fi

  local msg="Paracelsus GRPO Phase B v3 [$status_label] | GPU=${ACTIVE_GPU:-none} | session=$session_state | saved_checkpoints=$saved_ckpts | trace_rows=$trace_lines | CU=$cu_balance | dir=$LOCAL_RUN_DIR"
  log "$msg"

  if [[ -x "$NOTIFY_SCRIPT" ]]; then
    "$NOTIFY_SCRIPT" "$msg" --type "$notify_type" --title "GRPO Phase B v3" >/dev/null 2>&1 || true
  fi
}

provision_session() {
  local gpu
  for gpu in "${GPU_PROFILES[@]}"; do
    log "Provisioning Colab session $SESSION_NAME with GPU=$gpu..."
    local err_file
    err_file="$(mktemp)"
    if "$COLAB_BIN" new -s "$SESSION_NAME" --gpu "$gpu" >"$err_file" 2>&1; then
      rm -f "$err_file"
      ACTIVE_GPU="$gpu"
      SESSION_PROVISIONED=1
      log "Provisioned $SESSION_NAME on GPU=$ACTIVE_GPU."
      return 0
    fi
    local err_text
    err_text="$(cat "$err_file")"
    rm -f "$err_file"
    if is_gpu_unavailable_error "$err_text"; then
      log "GPU=$gpu unavailable (HTTP 503 / capacity); trying next profile..."
      continue
    fi
    log "FATAL: Provisioning failed with non-503 error on GPU=$gpu: $err_text"
    return 1
  done
  log "FATAL: All GPU profiles (${GPU_PROFILES[*]}) unavailable (HTTP 503)."
  return 1
}

preflight_local_checks() {
  if [[ ! -f "$LOCAL_SFT_ADAPTER_DIR/adapter_config.json" ]]; then
    log "FATAL: Missing local SFT v3 adapter at $LOCAL_SFT_ADAPTER_DIR/adapter_config.json"
    return 1
  fi
  if [[ ! -f "$LOCAL_GRPO_DATASET" ]]; then
    log "FATAL: Missing local GRPO dataset at $LOCAL_GRPO_DATASET"
    return 1
  fi
  if [[ ! -f "$HF_TOKEN_FILE" ]]; then
    log "FATAL: Missing Hugging Face token file at $HF_TOKEN_FILE"
    return 1
  fi
  return 0
}

upload_artifacts_and_bootstrap() {
  log "Cloning $REPO_URL ($REPO_BRANCH) and bootstrapping Colab dependencies..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "rm -rf '$REMOTE_WORKDIR' && git clone --depth 1 -b '$REPO_BRANCH' '$REPO_URL' '$REMOTE_WORKDIR'" \
    </dev/null

  # Stream HF token without printing it, chmod 600 on remote VM.
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "umask 077 && cat > '$REMOTE_HF_TOKEN'" <"$HF_TOKEN_FILE"

  # Stream SFT v3 adapter slim archive and focused GRPO dataset via binary SSH stream.
  tar -czf - -C "$LOCAL_SFT_ADAPTER_DIR" . | \
    "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
      "mkdir -p '$REMOTE_SFT_DIR' && tar -xzf - -C '$REMOTE_SFT_DIR'"

  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cat > '$REMOTE_DATASET_PATH'" <"$LOCAL_GRPO_DATASET"

  # Install exact pinned dependencies from train_abstain_lora_colab.py --print-install-cmd.
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && python3 scripts/train_abstain_lora_colab.py --print-install-cmd | bash" \
    </dev/null
}

main() {
  mkdir -p "$LOCAL_RUN_DIR/checkpoints"
  trap cleanup_on_exit EXIT

  if ! preflight_local_checks; then
    FINAL_EXIT_CODE=1
    return 1
  fi

  # Provisioning fallback (A100 -> L4) ONLY on HTTP 503 / GPU unavailability.
  if ! provision_session; then
    FINAL_EXIT_CODE=1
    return 1
  fi

  upload_artifacts_and_bootstrap

  # Assemble exact GRPO v3 CLI args for ACTIVE_GPU.
  local grpo_args=()
  mapfile -t grpo_args < <(build_grpo_train_args "$ACTIVE_GPU")
  local quoted_args=""
  local arg
  for arg in "${grpo_args[@]}"; do
    quoted_args+=" $(printf '%q' "$arg")"
  done

  # Start background VPS sync daemon right before launching GRPO.
  TRAINING_STARTED=1
  start_sync_daemon

  log "Launching GRPO Phase B v3 on $ACTIVE_GPU (no auto-restart after start)..."
  set +e
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && export HF_TOKEN=\$(cat '$REMOTE_HF_TOKEN') && python3 -u scripts/train_abstain_lora_colab.py$quoted_args" \
    </dev/null 2>&1 | tee "$LOCAL_RUN_DIR/train.log"
  local train_rc="${PIPESTATUS[0]}"
  set -e

  if [[ "$train_rc" -ne 0 ]]; then
    log "GRPO training exited with code $train_rc (no restart after training start)."
    FINAL_EXIT_CODE="$train_rc"
    return "$train_rc"
  fi

  log "GRPO Phase B v3 training completed cleanly."
  return 0
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
