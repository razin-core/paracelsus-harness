#!/usr/bin/env bash
# Paracelsus v0.4.0 — Stage 3 Session 1 (Colab L4): One-Shot Holdout & OOD (E4B raw vs E4B + sft_v3).
# Serving parity: both arms converted via llama.cpp convert_hf_to_gguf.py --outtype q8_0 and served
# on llama-server b13043 (GBNF + K=2 repair loop, --no-enable-thinking, temp=0.0).

set -euo pipefail

COLAB_BIN="${COLAB_BIN:-/home/ubuntu/.local/bin/colab}"
NOTIFY_SCRIPT="${NOTIFY_SCRIPT:-/home/ubuntu/notify_user.py}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/colab_ed25519}"
REPO_URL="${REPO_URL:-https://github.com/razin-core/paracelsus-harness.git}"
REPO_BRANCH="${REPO_BRANCH:-feat/abstain-lora}"
SESSION_NAME="${SESSION_NAME:-paracelsus-stage3-e4b-$(date +%Y%m%d-%H%M%S)}"

LOCAL_REPO_DIR="${LOCAL_REPO_DIR:-/home/ubuntu/paracelsus-harness}"
LOCAL_SFT_ADAPTER_DIR="${LOCAL_SFT_ADAPTER_DIR:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/sft_adapter_v3}"
LOCAL_STAGE3_DIR="${LOCAL_STAGE3_DIR:-$LOCAL_REPO_DIR/runs/v0.4.0_stage3}"
LOCAL_DEV_DATASET="${LOCAL_DEV_DATASET:-$LOCAL_REPO_DIR/data/abstain_lora/dev_eval_prompts.jsonl}"
LOCAL_SFT_V3_DEV_SAMPLES="${LOCAL_SFT_V3_DEV_SAMPLES:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/eval_dev_sft_v3/dev_eval_samples.jsonl}"
LOCAL_TEST_CSV="${LOCAL_TEST_CSV:-$LOCAL_REPO_DIR/data/medcalc_bench_verified/test_data.csv}"
LOCAL_SPLIT_MANIFEST="${LOCAL_SPLIT_MANIFEST:-$LOCAL_REPO_DIR/data/medcalc_bench_verified/split_manifest.json}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"

BASE_MODEL_ID="${BASE_MODEL_ID:-google/medgemma-2-E4B-it}"
LLAMA_TAG="${LLAMA_TAG:-b13043}"
GGUF_QUANT="${GGUF_QUANT:-q8_0}"
REMOTE_WORKDIR="/content/paracelsus-harness"
REMOTE_HF_TOKEN="/content/.hf_token"
GPU_PROFILES=("${GPU_PROFILE:-L4}")
ACTIVE_GPU=""
SESSION_PROVISIONED=0
FINAL_EXIT_CODE=0

log() { printf '[%s] [stage3-e4b] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" >&2; }

colab_ssh() {
  local attempt err_file rc force_flag=()
  for attempt in 1 2 3 4 5 6; do
    force_flag=()
    if [[ "$attempt" -ge 2 ]]; then force_flag=("--force"); fi
    err_file="$(mktemp)"
    set +e
    "$COLAB_BIN" ssh "${force_flag[@]}" -s "$SESSION_NAME" -i "$SSH_KEY" -- "$@" 2>"$err_file"
    rc=$?
    set -e
    if [[ "$rc" -eq 0 ]]; then
      cat "$err_file" >&2
      rm -f "$err_file"
      return 0
    fi
    if grep -Eqi '(HTTP[^0-9]*429|Already-active SSH session|Connection was lost|Connection closed)' "$err_file"; then
      log "WARN: Colab SSH transient error (attempt $attempt/6); sleeping 15s before retry..."
      rm -f "$err_file"
      sleep 15
      continue
    fi
    cat "$err_file" >&2
    rm -f "$err_file"
    return "$rc"
  done
  log "FATAL: Colab SSH failed after 6 retries."
  return 255
}

colab_ssh_upload_file() {
  local local_file="$1"
  local remote_cmd="$2"
  local attempt err_file rc force_flag=()
  for attempt in 1 2 3 4 5 6; do
    force_flag=()
    if [[ "$attempt" -ge 2 ]]; then force_flag=("--force"); fi
    err_file="$(mktemp)"
    set +e
    "$COLAB_BIN" ssh "${force_flag[@]}" -s "$SESSION_NAME" -i "$SSH_KEY" -- "$remote_cmd" <"$local_file" 2>"$err_file"
    rc=$?
    set -e
    if [[ "$rc" -eq 0 ]]; then
      rm -f "$err_file"
      return 0
    fi
    if grep -Eqi '(HTTP[^0-9]*429|Already-active SSH session|Connection was lost|Connection closed)' "$err_file"; then
      log "WARN: Colab SSH upload transient error (attempt $attempt/6); sleeping 15s..."
      rm -f "$err_file"
      sleep 15
      continue
    fi
    cat "$err_file" >&2
    rm -f "$err_file"
    return "$rc"
  done
  return 255
}

preflight_local_checks() {
  if [[ ! -f "$LOCAL_SFT_ADAPTER_DIR/adapter_config.json" ]]; then
    log "FATAL: Missing local SFT v3 adapter at $LOCAL_SFT_ADAPTER_DIR/adapter_config.json"
    return 1
  fi
  for f in "$LOCAL_DEV_DATASET" "$LOCAL_SFT_V3_DEV_SAMPLES" "$LOCAL_TEST_CSV" "$LOCAL_SPLIT_MANIFEST" "$HF_TOKEN_FILE"; do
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
      "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "pkill -x llama-server || true; rm -f '$REMOTE_HF_TOKEN'" </dev/null >/dev/null 2>&1 || true
      "$COLAB_BIN" stop -s "$SESSION_NAME" >/dev/null 2>&1 || true
    else
      state="dead_or_preempted"
    fi
  fi
  local msg="Paracelsus Stage 3 Session 1 (E4B raw vs sft_v3) [exit=$rc] | GPU=${ACTIVE_GPU:-none} | session=$state"
  log "$msg"
  if [[ -x "$NOTIFY_SCRIPT" ]]; then
    "$NOTIFY_SCRIPT" "$msg" --type "$( [[ $rc -eq 0 ]] && echo task || echo error )" --title "Stage 3 E4B Holdout" >/dev/null 2>&1 || true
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
      if printf '%s' "$err_text" | grep -Eqi '(HTTP[^0-9]*503|\b503\b|Service Unavailable|unavailable|no capacity|cannot allocate)'; then
        log "GPU=$gpu unavailable (503/capacity), retrying..."
        continue
      fi
      log "FATAL provisioning error on $gpu: $err_text"
      return 1
    done
    if [[ "$round" -lt 2 ]]; then sleep 45; fi
  done
  return 1
}

run_arm() {
  local arm_name="$1"
  local gguf_path="$2"
  local adapter_arg="$3"
  local sanity_ref_arg="${4:-}"
  local local_arm_dir="$LOCAL_STAGE3_DIR/$arm_name"
  local remote_arm_dir="/content/stage3_out/$arm_name"
  mkdir -p "$local_arm_dir"

  log "[$arm_name] Running llama-server (port 18080) -> sanity5 -> synthetic_unans -> external_ood -> holdout in one SSH session..."
  colab_ssh "bash -lc '
    set -euo pipefail
    pkill -x llama-server || true
    sleep 2
    export LD_LIBRARY_PATH=\"/content/llama_bin:\${LD_LIBRARY_PATH:-}\"
    nohup /content/llama_bin/llama-server -m \"$gguf_path\" --host 127.0.0.1 --port 18080 --ctx-size 8192 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --reasoning-budget 0 --alias \"$arm_name\" </dev/null >/content/llama_${arm_name}.log 2>&1 &
    SERVER_PID=\$!
    trap \"kill \$SERVER_PID 2>/dev/null || true\" EXIT
    HEALTHY=0
    for i in \$(seq 1 90); do
      if ! kill -0 \$SERVER_PID 2>/dev/null; then
        echo \"[FATAL] llama-server exited early:\" >&2
        tail -n 40 /content/llama_${arm_name}.log >&2 || true
        exit 1
      fi
      if curl -fsS http://127.0.0.1:18080/health >/dev/null 2>&1; then
        HEALTHY=1
        break
      fi
      sleep 2
    done
    if [[ \"\$HEALTHY\" -ne 1 ]]; then
      echo \"[FATAL] llama-server health timeout:\" >&2
      tail -n 40 /content/llama_${arm_name}.log >&2 || true
      exit 1
    fi
    cd \"$REMOTE_WORKDIR\"
    export PYTHONPATH=\"$REMOTE_WORKDIR\"
    python3 -u scripts/run_stage3_eval.py --base-url http://127.0.0.1:18080 --suite sanity5 --model \"$arm_name\" --model-label \"$arm_name\" --output-dir \"$remote_arm_dir\" --gguf-path \"$gguf_path\" --gguf-quant \"$GGUF_QUANT\" $adapter_arg $sanity_ref_arg --dev-eval-dataset /content/dev_eval_prompts.jsonl
    for suite in synthetic_unans external_ood holdout; do
      python3 -u scripts/run_stage3_eval.py --base-url http://127.0.0.1:18080 --suite \"\$suite\" --resume --model \"$arm_name\" --model-label \"$arm_name\" --output-dir \"$remote_arm_dir\" --gguf-path \"$gguf_path\" --gguf-quant \"$GGUF_QUANT\" $adapter_arg --test-csv /content/test_data.csv --split-manifest /content/split_manifest.json
    done
  '" </dev/null 2>&1 | tee "$local_arm_dir/arm_run.log"

  log "[$arm_name] Pulling all JSONL artifacts for $arm_name..."
  colab_ssh \
    "tar -czf - -C '$remote_arm_dir' synthetic_unans.jsonl external_ood.jsonl holdout.jsonl run_manifest.json sanity5.jsonl" \
    </dev/null | tar -xzf - -C "$local_arm_dir"
  log "[$arm_name] Pulled artifacts cleanly to $local_arm_dir."
}

main() {
  mkdir -p "$LOCAL_STAGE3_DIR"
  trap cleanup_on_exit EXIT
  if ! preflight_local_checks; then FINAL_EXIT_CODE=1; return 1; fi
  if ! provision_session; then FINAL_EXIT_CODE=1; return 1; fi

  log "Bootstrapping repo, llama-server $LLAMA_TAG, and streaming artifacts..."
  colab_ssh "rm -rf '$REMOTE_WORKDIR' && git clone --depth 1 -b '$REPO_BRANCH' '$REPO_URL' '$REMOTE_WORKDIR'" </dev/null
  colab_ssh_upload_file "$HF_TOKEN_FILE" "umask 077 && cat > '$REMOTE_HF_TOKEN'"
  local tmp_sft_tar
  tmp_sft_tar="$(mktemp --suffix=.tar.gz)"
  tar -czf "$tmp_sft_tar" -C "$LOCAL_SFT_ADAPTER_DIR" .
  colab_ssh_upload_file "$tmp_sft_tar" "mkdir -p /content/sft_adapter_v3 && tar -xzf - -C /content/sft_adapter_v3"
  rm -f "$tmp_sft_tar"
  colab_ssh_upload_file "$LOCAL_DEV_DATASET" "cat > /content/dev_eval_prompts.jsonl"
  colab_ssh_upload_file "$LOCAL_SFT_V3_DEV_SAMPLES" "cat > /content/sft_v3_dev_samples.jsonl"
  colab_ssh_upload_file "$LOCAL_TEST_CSV" "cat > /content/test_data.csv"
  colab_ssh_upload_file "$LOCAL_SPLIT_MANIFEST" "cat > /content/split_manifest.json"

  colab_ssh "bash -lc '
    set -euo pipefail
    pip install -q -U \"transformers>=5.15.0,<5.24.0\" \"peft>=0.19.0\" \"accelerate>=1.4.0\" \"gguf\" \"sentencepiece\" \"httpx\" \"pydantic\" \"typer\"
    mkdir -p /content/llama_bin
    BASE_URL=\"https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG\"
    curl -fsSL \"\$BASE_URL/llama-$LLAMA_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz\" | tar -xz -C /content/llama_bin --strip-components=1 || true
    if [[ ! -f /content/llama_bin/llama-server ]]; then
      SRV=\$(find /content/llama_bin -name llama-server -type f | head -n 1)
      cp -a \"\$(dirname \"\$SRV\")\"/* /content/llama_bin/
    fi
    export LD_LIBRARY_PATH=\"/content/llama_bin:\${LD_LIBRARY_PATH:-}\"
    if ldd /content/llama_bin/llama-server /content/llama_bin/libggml-cuda.so 2>/dev/null | grep -q \"not found\"; then
      curl -fsSL \"\$BASE_URL/cudart-llama-$LLAMA_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz\" | tar -xz -C /content/llama_bin || true
      find /content/llama_bin -mindepth 2 -name \"*.so*\" -exec cp -an {} /content/llama_bin/ \\;
    fi
    /content/llama_bin/llama-server --list-devices | grep -q CUDA || { echo \"[FATAL] No CUDA in llama-server\" >&2; exit 1; }
    git clone --depth 1 --branch $LLAMA_TAG https://github.com/ggml-org/llama.cpp.git /content/llama_src 2>/dev/null || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama_src
    export HF_TOKEN=\$(cat \"$REMOTE_HF_TOKEN\")
    python3 - <<\"PY\"
import os, torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor

base_dir = snapshot_download(\"$BASE_MODEL_ID\", local_dir=\"/content/hf_e4b_raw\", token=os.environ[\"HF_TOKEN\"])
model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, device_map=\"cpu\")
proc = AutoProcessor.from_pretrained(base_dir)
merged = PeftModel.from_pretrained(model, \"/content/sft_adapter_v3\").merge_and_unload()
merged.save_pretrained(\"/content/hf_e4b_sft_v3\", safe_serialization=True)
proc.save_pretrained(\"/content/hf_e4b_sft_v3\")
PY
    python3 /content/llama_src/convert_hf_to_gguf.py /content/hf_e4b_raw --outtype $GGUF_QUANT --outfile /content/e4b_raw_${GGUF_QUANT}.gguf
    python3 /content/llama_src/convert_hf_to_gguf.py /content/hf_e4b_sft_v3 --outtype $GGUF_QUANT --outfile /content/e4b_sft_v3_${GGUF_QUANT}.gguf
    rm -rf /content/hf_e4b_raw /content/hf_e4b_sft_v3
  '" </dev/null

  run_arm "e4b_sft_v3" "/content/e4b_sft_v3_${GGUF_QUANT}.gguf" "--adapter-path /content/sft_adapter_v3" "--sanity5-ref-samples /content/sft_v3_dev_samples.jsonl"
  run_arm "e4b_raw" "/content/e4b_raw_${GGUF_QUANT}.gguf" "" ""
  log "Stage 3 Session 1 (E4B) completed cleanly!"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
