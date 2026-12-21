#!/usr/bin/env bash
# Paracelsus v0.4.0 — Stage 2B Colab Runner: On-Policy Rollout-Audit + Conditional Offline DPO + eval_dev(50).
#
# Safety invariants:
#   - preflight_local_checks() runs strictly BEFORE provision_session (0 CU wasted on bad paths).
#   - Provisioning fallback (L4 -> A100, up to 2 rounds) strictly on HTTP 503 / capacity.
#   - Decision Gate after rollout_audit: Branch A (SKIP_DPO) stops VM immediately;
#     Branch B (RUN_DPO) trains 1-epoch offline DPO + eval_dev(50) in the same session.
#   - Clean trap EXIT: wipes /content/.hf_token, stops VM, sends Telegram summary.

set -euo pipefail

COLAB_BIN="${COLAB_BIN:-/home/ubuntu/.local/bin/colab}"
NOTIFY_SCRIPT="${NOTIFY_SCRIPT:-/home/ubuntu/notify_user.py}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/colab_ed25519}"
REPO_URL="${REPO_URL:-https://github.com/razin-core/paracelsus-harness.git}"
REPO_BRANCH="${REPO_BRANCH:-feat/abstain-lora}"
SESSION_NAME="${SESSION_NAME:-paracelsus-stage2b-$(date +%Y%m%d-%H%M%S)}"

LOCAL_REPO_DIR="${LOCAL_REPO_DIR:-/home/ubuntu/paracelsus-harness}"
LOCAL_SFT_ADAPTER_DIR="${LOCAL_SFT_ADAPTER_DIR:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/sft_adapter_v3}"
LOCAL_GRPO_DATASET="${LOCAL_GRPO_DATASET:-$LOCAL_REPO_DIR/data/abstain_lora/grpo_train_focused.jsonl}"
LOCAL_SFT_REF_DATASET="${LOCAL_SFT_REF_DATASET:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/sft_distill_v3.jsonl}"
LOCAL_DEV_DATASET="${LOCAL_DEV_DATASET:-$LOCAL_REPO_DIR/data/abstain_lora/dev_eval_prompts.jsonl}"
LOCAL_HOLDOUT_CSV="${LOCAL_HOLDOUT_CSV:-$LOCAL_REPO_DIR/data/medcalc_bench_verified/test_data.csv}"
LOCAL_AUDIT_DIR="${LOCAL_AUDIT_DIR:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/stage2b_rollout_audit}"
LOCAL_DPO_ADAPTER_DIR="${LOCAL_DPO_ADAPTER_DIR:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/dpo_adapter_v3}"
LOCAL_DPO_EVAL_DIR="${LOCAL_DPO_EVAL_DIR:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/eval_dev_dpo_v3}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"

REMOTE_WORKDIR="${REMOTE_WORKDIR:-/content/paracelsus-harness}"
REMOTE_SFT_DIR="${REMOTE_SFT_DIR:-/content/sft_adapter_v3}"
REMOTE_AUDIT_DIR="${REMOTE_AUDIT_DIR:-/content/stage2b_rollout_audit}"
REMOTE_DPO_DIR="${REMOTE_DPO_DIR:-/content/dpo_adapter_v3}"
REMOTE_EVAL_DIR="${REMOTE_EVAL_DIR:-/content/eval_dev_dpo_v3}"
REMOTE_HF_TOKEN="${REMOTE_HF_TOKEN:-/content/.hf_token}"

GPU_PROFILES=("L4" "A100")
ACTIVE_GPU=""
SESSION_PROVISIONED=0
FINAL_EXIT_CODE=0
GATE_BRANCH="unknown"

log() {
  printf '[%s] [stage2b] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" >&2
}

is_gpu_unavailable_error() {
  local err_text="$1"
  if printf '%s' "$err_text" | grep -Eqi '(HTTP[^0-9]*503|\b503\b|Service Unavailable|GPU.*unavailable|not available|no capacity|cannot allocate|currently unavailable)'; then
    return 0
  fi
  return 1
}

preflight_local_checks() {
  if [[ ! -f "$LOCAL_SFT_ADAPTER_DIR/adapter_config.json" ]]; then
    log "FATAL: Missing local SFT v3 adapter at $LOCAL_SFT_ADAPTER_DIR/adapter_config.json"
    return 1
  fi
  for f in "$LOCAL_GRPO_DATASET" "$LOCAL_SFT_REF_DATASET" "$LOCAL_DEV_DATASET" "$LOCAL_HOLDOUT_CSV" "$HF_TOKEN_FILE"; do
    if [[ ! -f "$f" ]]; then
      log "FATAL: Missing required local file: $f"
      return 1
    fi
  done
  return 0
}

cleanup_on_exit() {
  local rc=$?
  if [[ "$FINAL_EXIT_CODE" -ne 0 ]]; then rc="$FINAL_EXIT_CODE"; fi
  trap - EXIT
  local state="not_provisioned"
  if [[ "$SESSION_PROVISIONED" -eq 1 ]]; then
    if "$COLAB_BIN" status -s "$SESSION_NAME" >/dev/null 2>&1; then
      state="alive_stopped"
      log "Wiping $REMOTE_HF_TOKEN and stopping Colab VM $SESSION_NAME..."
      "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "rm -f '$REMOTE_HF_TOKEN'" </dev/null >/dev/null 2>&1 || true
      "$COLAB_BIN" stop -s "$SESSION_NAME" >/dev/null 2>&1 || true
    else
      state="dead_or_preempted"
    fi
  fi
  local msg="Paracelsus Stage 2B [exit=$rc] | GPU=${ACTIVE_GPU:-none} | gate=$GATE_BRANCH | session=$state"
  log "$msg"
  if [[ -x "$NOTIFY_SCRIPT" ]]; then
    "$NOTIFY_SCRIPT" "$msg" --type "$( [[ $rc -eq 0 ]] && echo task || echo error )" --title "Stage 2B Audit/DPO" >/dev/null 2>&1 || true
  fi
}

provision_session() {
  local round gpu err_file err_text
  for round in 1 2; do
    for gpu in "${GPU_PROFILES[@]}"; do
      log "Round $round: Provisioning $SESSION_NAME on GPU=$gpu..."
      err_file="$(mktemp)"
      if "$COLAB_BIN" new -s "$SESSION_NAME" --gpu "$gpu" >"$err_file" 2>&1; then
        rm -f "$err_file"
        ACTIVE_GPU="$gpu"
        SESSION_PROVISIONED=1
        log "Provisioned $SESSION_NAME on $ACTIVE_GPU."
        return 0
      fi
      err_text="$(cat "$err_file")"
      rm -f "$err_file"
      if is_gpu_unavailable_error "$err_text"; then
        log "GPU=$gpu unavailable (503/capacity), trying next..."
        continue
      fi
      log "FATAL provisioning error on $gpu: $err_text"
      return 1
    done
    if [[ "$round" -lt 2 ]]; then
      sleep 45
    fi
  done
  log "FATAL: All GPU profiles (${GPU_PROFILES[*]}) unavailable (503)."
  return 1
}

main() {
  mkdir -p "$LOCAL_AUDIT_DIR"
  trap cleanup_on_exit EXIT

  if ! preflight_local_checks; then
    FINAL_EXIT_CODE=1
    return 1
  fi

  if ! provision_session; then
    FINAL_EXIT_CODE=1
    return 1
  fi

  log "Cloning $REPO_BRANCH and streaming Stage 2B artifacts..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "rm -rf '$REMOTE_WORKDIR' && git clone --depth 1 -b '$REPO_BRANCH' '$REPO_URL' '$REMOTE_WORKDIR'" \
    </dev/null
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "umask 077 && cat > '$REMOTE_HF_TOKEN'" <"$HF_TOKEN_FILE"
  tar -czf - -C "$LOCAL_SFT_ADAPTER_DIR" . | \
    "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
      "mkdir -p '$REMOTE_SFT_DIR' && tar -xzf - -C '$REMOTE_SFT_DIR'"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cat > /content/grpo_train_focused.jsonl" <"$LOCAL_GRPO_DATASET"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cat > /content/sft_distill_v3.jsonl" <"$LOCAL_SFT_REF_DATASET"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cat > /content/dev_eval_prompts.jsonl" <"$LOCAL_DEV_DATASET"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cat > /content/test_data.csv" <"$LOCAL_HOLDOUT_CSV"

  log "Installing pinned dependencies..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && python3 scripts/train_abstain_lora_colab.py --print-install-cmd | bash" \
    </dev/null

  log "Phase 2: Running on-policy rollout_audit (K=4, temp=0.6, batch=1x4, bf16)..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && export HF_TOKEN=\$(cat '$REMOTE_HF_TOKEN') PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && python3 -u scripts/train_abstain_lora_colab.py \
      --mode rollout_audit \
      --init-adapter '$REMOTE_SFT_DIR' \
      --grpo-dataset /content/grpo_train_focused.jsonl \
      --sft-ref-dataset /content/sft_distill_v3.jsonl \
      --dev-eval-dataset /content/dev_eval_prompts.jsonl \
      --holdout-csv /content/test_data.csv \
      --output-dir '$REMOTE_AUDIT_DIR' \
      --batch-size 1 \
      --num-samples 4 \
      --temperature 0.6 \
      --top-p 0.95 \
      --seed 42 \
      --max-completion-length 1024 \
      --no-use-4bit \
      --no-enable-thinking" \
    </dev/null 2>&1 | tee "$LOCAL_AUDIT_DIR/rollout_audit.log"

  log "Pulling rollout_audit artifacts..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "tar -czf - -C '$REMOTE_AUDIT_DIR' rollouts_sft_v3.jsonl audit_summary.json dpo_pairs_v3.jsonl dpo_pairs_stats.json decision_gate.json" \
    </dev/null | tar -xzf - -C "$LOCAL_AUDIT_DIR"

  GATE_BRANCH="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["branch"])' "$LOCAL_AUDIT_DIR/decision_gate.json")"
  log "Decision Gate result: $GATE_BRANCH"
  if [[ "$GATE_BRANCH" != "RUN_DPO" ]]; then
    log "Branch A (SKIP_DPO): skipping DPO and stopping VM cleanly."
    return 0
  fi

  log "Phase 3 (Branch B): Running 1-epoch on-policy offline DPO (beta=0.1, rpo_alpha=0.1, lr=1e-5, bf16)..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && export HF_TOKEN=\$(cat '$REMOTE_HF_TOKEN') && python3 -u scripts/train_abstain_lora_colab.py \
      --mode dpo \
      --init-adapter '$REMOTE_SFT_DIR' \
      --dpo-dataset '$REMOTE_AUDIT_DIR/dpo_pairs_v3.jsonl' \
      --output-dir '$REMOTE_DPO_DIR' \
      --epochs 1 \
      --batch-size 1 \
      --grad-accum 8 \
      --lr 1e-5 \
      --dpo-beta 0.1 \
      --dpo-rpo-alpha 0.1 \
      --lora-r 8 \
      --lora-alpha 16 \
      --no-use-4bit \
      --no-enable-thinking \
      --report-to none" \
    </dev/null 2>&1 | tee "$LOCAL_AUDIT_DIR/dpo_train.log"

  log "Pulling slim dpo_adapter_v3..."
  mkdir -p "$LOCAL_DPO_ADAPTER_DIR"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_DPO_DIR' && tar -czf - adapter_model.safetensors adapter_config.json adapter_origin.json dpo_train_summary.json README.md" \
    </dev/null | tar -xzf - -C "$LOCAL_DPO_ADAPTER_DIR"

  local merge_flag=""
  local req_merge
  req_merge="$(python3 -c 'import json,sys; print("1" if json.load(open(sys.argv[1])).get("requires_merge_sft") else "0")' "$LOCAL_DPO_ADAPTER_DIR/adapter_origin.json")"
  if [[ "$req_merge" == "1" ]]; then
    merge_flag="--merge-adapter '$REMOTE_SFT_DIR'"
  fi

  log "Running eval_dev(50) for dpo_adapter_v3 (requires_merge_sft=$req_merge)..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && export HF_TOKEN=\$(cat '$REMOTE_HF_TOKEN') && python3 -u scripts/train_abstain_lora_colab.py \
      --mode eval_dev \
      $merge_flag \
      --init-adapter '$REMOTE_DPO_DIR' \
      --dev-eval-dataset /content/dev_eval_prompts.jsonl \
      --output-dir '$REMOTE_EVAL_DIR' \
      --batch-size 2 \
      --max-completion-length 1024 \
      --no-use-4bit \
      --no-enable-thinking" \
    </dev/null 2>&1 | tee "$LOCAL_AUDIT_DIR/eval_dev_dpo_v3.log"

  mkdir -p "$LOCAL_DPO_EVAL_DIR"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "tar -czf - -C '$REMOTE_EVAL_DIR' dev_eval_summary.json dev_eval_samples.jsonl" \
    </dev/null | tar -xzf - -C "$LOCAL_DPO_EVAL_DIR"

  log "Stage 2B (Branch B) completed cleanly!"
  return 0
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
