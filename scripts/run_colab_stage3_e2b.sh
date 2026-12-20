#!/usr/bin/env bash
# Paracelsus v0.4.0 — Stage 3 Session 2 (Colab L4, Optional): Gemma 4 E2B SFT v3 + Holdout/OOD.
# Apples-to-apples with MedGemma 2 E4B sft_v3 (r=8, alpha=16, lr=2e-4, 2 epochs, bf16, Q8_0 GGUF).

set -euo pipefail

COLAB_BIN="${COLAB_BIN:-/home/ubuntu/.local/bin/colab}"
NOTIFY_SCRIPT="${NOTIFY_SCRIPT:-/home/ubuntu/notify_user.py}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/colab_ed25519}"
REPO_URL="${REPO_URL:-https://github.com/razin-core/paracelsus-harness.git}"
REPO_BRANCH="${REPO_BRANCH:-feat/abstain-lora}"
SESSION_NAME="${SESSION_NAME:-paracelsus-stage3-e2b-$(date +%Y%m%d-%H%M%S)}"

LOCAL_REPO_DIR="${LOCAL_REPO_DIR:-/home/ubuntu/paracelsus-harness}"
LOCAL_SFT_V3_DATA="${LOCAL_SFT_V3_DATA:-$LOCAL_REPO_DIR/runs/abstain_lora_distill_v3/sft_distill_v3.jsonl}"
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-$LOCAL_REPO_DIR/runs/v0.4.0_stage3/e2b_sft_v3}"
LOCAL_DEV_DATASET="${LOCAL_DEV_DATASET:-$LOCAL_REPO_DIR/data/abstain_lora/dev_eval_prompts.jsonl}"
LOCAL_TEST_CSV="${LOCAL_TEST_CSV:-$LOCAL_REPO_DIR/data/medcalc_bench_verified/test_data.csv}"
LOCAL_SPLIT_MANIFEST="${LOCAL_SPLIT_MANIFEST:-$LOCAL_REPO_DIR/data/medcalc_bench_verified/split_manifest.json}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"

E2B_MODEL_ID="${E2B_MODEL_ID:-google/gemma-4-E2B-it}"
LLAMA_TAG="${LLAMA_TAG:-b13043}"
GGUF_QUANT="${GGUF_QUANT:-q8_0}"
REMOTE_WORKDIR="/content/paracelsus-harness"
REMOTE_HF_TOKEN="/content/.hf_token"
GPU_PROFILES=("${GPU_PROFILE:-L4}")
ACTIVE_GPU=""
SESSION_PROVISIONED=0
FINAL_EXIT_CODE=0

log() { printf '[%s] [stage3-e2b] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" >&2; }

colab_ssh() {
  local attempt err_file rc
  for attempt in 1 2 3 4 5 6; do
    err_file="$(mktemp)"
    set +e
    "$COLAB_BIN" ssh --force -s "$SESSION_NAME" -i "$SSH_KEY" -- "$@" 2>"$err_file"
    rc=$?
    set -e
    if [[ "$rc" -eq 0 ]]; then
      cat "$err_file" >&2
      rm -f "$err_file"
      return 0
    fi
    if grep -Eqi '(HTTP[^0-9]*429|Already-active SSH session)' "$err_file"; then
      log "WARN: Colab SSH HTTP 429 (attempt $attempt/6); sleeping 15s before retry..."
      rm -f "$err_file"
      sleep 15
      continue
    fi
    cat "$err_file" >&2
    rm -f "$err_file"
    return "$rc"
  done
  log "FATAL: Colab SSH failed after 6 HTTP 429 retries."
  return 255
}

preflight_local_checks() {
  for f in "$LOCAL_SFT_V3_DATA" "$LOCAL_DEV_DATASET" "$LOCAL_TEST_CSV" "$LOCAL_SPLIT_MANIFEST" "$HF_TOKEN_FILE"; do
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
  local msg="Paracelsus Stage 3 Session 2 (Gemma 4 E2B) [exit=$rc] | GPU=${ACTIVE_GPU:-none} | session=$state"
  log "$msg"
  if [[ -x "$NOTIFY_SCRIPT" ]]; then
    "$NOTIFY_SCRIPT" "$msg" --type "$( [[ $rc -eq 0 ]] && echo task || echo error )" --title "Stage 3 E2B" >/dev/null 2>&1 || true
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
        return 0
      fi
      err_text="$(cat "$err_file")"
      rm -f "$err_file"
      if printf '%s' "$err_text" | grep -Eqi '(HTTP[^0-9]*503|\b503\b|Service Unavailable|unavailable|no capacity|cannot allocate)'; then
        continue
      fi
      log "FATAL provisioning error on $gpu: $err_text"
      return 1
    done
    if [[ "$round" -lt 2 ]]; then sleep 45; fi
  done
  return 1
}

main() {
  mkdir -p "$LOCAL_OUT_DIR/adapter" "$LOCAL_OUT_DIR/eval_dev"
  trap cleanup_on_exit EXIT
  if ! preflight_local_checks; then FINAL_EXIT_CODE=1; return 1; fi
  if ! provision_session; then FINAL_EXIT_CODE=1; return 1; fi

  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "rm -rf '$REMOTE_WORKDIR' && git clone --depth 1 -b '$REPO_BRANCH' '$REPO_URL' '$REMOTE_WORKDIR'" </dev/null
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "umask 077 && cat > '$REMOTE_HF_TOKEN'" <"$HF_TOKEN_FILE"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "cat > /content/sft_distill_v3.jsonl" <"$LOCAL_SFT_V3_DATA"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "cat > /content/dev_eval_prompts.jsonl" <"$LOCAL_DEV_DATASET"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "cat > /content/test_data.csv" <"$LOCAL_TEST_CSV"
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "cat > /content/split_manifest.json" <"$LOCAL_SPLIT_MANIFEST"

  log "Installing pinned deps and training Gemma 4 E2B sft_v3 (lr=2e-4, 2 epochs, bf16)..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && python3 scripts/train_abstain_lora_colab.py --print-install-cmd | bash && pip install -q gguf sentencepiece" </dev/null

  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && export HF_TOKEN=\$(cat '$REMOTE_HF_TOKEN') && python3 -u scripts/train_abstain_lora_colab.py \
      --mode sft --model-id '$E2B_MODEL_ID' --sft-clean-out /content/sft_distill_v3.jsonl \
      --output-dir /content/e2b_sft_v3_adapter --epochs 2 --batch-size 1 --grad-accum 8 \
      --lr 2e-4 --lora-r 8 --lora-alpha 16 --sft-max-length 4096 --no-use-4bit --no-enable-thinking --report-to none" \
    </dev/null 2>&1 | tee "$LOCAL_OUT_DIR/e2b_sft_train.log"

  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd /content/e2b_sft_v3_adapter && tar -czf - adapter_model.safetensors adapter_config.json README.md" \
    </dev/null | tar -xzf - -C "$LOCAL_OUT_DIR/adapter"

  log "Running eval_dev(50) Quality Gate on Gemma 4 E2B sft_v3..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "cd '$REMOTE_WORKDIR' && export HF_TOKEN=\$(cat '$REMOTE_HF_TOKEN') && python3 -u scripts/train_abstain_lora_colab.py \
      --mode eval_dev --model-id '$E2B_MODEL_ID' --init-adapter /content/e2b_sft_v3_adapter \
      --dev-eval-dataset /content/dev_eval_prompts.jsonl --output-dir /content/e2b_eval_dev \
      --batch-size 2 --max-completion-length 1024 --no-use-4bit --no-enable-thinking" \
    </dev/null 2>&1 | tee "$LOCAL_OUT_DIR/eval_dev.log"

  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
    "tar -czf - -C /content/e2b_eval_dev dev_eval_summary.json dev_eval_samples.jsonl" \
    </dev/null | tar -xzf - -C "$LOCAL_OUT_DIR/eval_dev"

  local pass_gate
  pass_gate="$(python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))["blocks"]["objective_core"]
ok = s["valid_json_rate"] >= 0.80 and s["answered_exact_rate"] >= 0.20
print("1" if ok else "0")
' "$LOCAL_OUT_DIR/eval_dev/dev_eval_summary.json")"
  if [[ "$pass_gate" != "1" ]]; then
    log "Quality Gate FAILED for E2B (Block A valid_json < 80% or answered_exact < 20%); stopping before holdout."
    return 0
  fi

  log "E2B passed Quality Gate; converting to $GGUF_QUANT GGUF and running Stage 3 suites..."
  "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- "bash -lc '
    set -euo pipefail
    mkdir -p /content/llama_bin
    BASE_URL=\"https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG\"
    curl -fsSL \"\$BASE_URL/llama-$LLAMA_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz\" | tar -xz -C /content/llama_bin --strip-components=1 || true
    if [[ ! -f /content/llama_bin/llama-server ]]; then
      SRV=\$(find /content/llama_bin -name llama-server -type f | head -n 1)
      cp -a \"\$(dirname \"\$SRV\")\"/* /content/llama_bin/
    fi
    git clone --depth 1 --branch $LLAMA_TAG https://github.com/ggml-org/llama.cpp.git /content/llama_src 2>/dev/null || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama_src
    export HF_TOKEN=\$(cat \"$REMOTE_HF_TOKEN\")
    python3 - <<\"PY\"
import os, torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor
base_dir = snapshot_download(\"$E2B_MODEL_ID\", local_dir=\"/content/hf_e2b_raw\", token=os.environ[\"HF_TOKEN\"])
model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, device_map=\"cpu\")
proc = AutoProcessor.from_pretrained(base_dir)
merged = PeftModel.from_pretrained(model, \"/content/e2b_sft_v3_adapter\").merge_and_unload()
merged.save_pretrained(\"/content/hf_e2b_sft_v3\", safe_serialization=True)
proc.save_pretrained(\"/content/hf_e2b_sft_v3\")
PY
    python3 /content/llama_src/convert_hf_to_gguf.py /content/hf_e2b_sft_v3 --outtype $GGUF_QUANT --outfile /content/e2b_sft_v3_${GGUF_QUANT}.gguf
    rm -rf /content/hf_e2b_raw /content/hf_e2b_sft_v3
    export LD_LIBRARY_PATH=\"/content/llama_bin:\${LD_LIBRARY_PATH:-}\"
    nohup /content/llama_bin/llama-server -m /content/e2b_sft_v3_${GGUF_QUANT}.gguf --host 127.0.0.1 --port 18080 --ctx-size 8192 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --reasoning-budget 0 --alias e2b_sft_v3 </dev/null >/content/llama_e2b.log 2>&1 &
    for i in \$(seq 1 90); do
      if curl -fsS http://127.0.0.1:18080/health >/dev/null 2>&1; then break; fi
      sleep 2
    done
    cd \"$REMOTE_WORKDIR\"
    export PYTHONPATH=\"$REMOTE_WORKDIR\"
    python3 -u scripts/run_stage3_eval.py --base-url http://127.0.0.1:18080 --suite sanity5 --model e2b_sft_v3 --model-label e2b_sft_v3 --output-dir /content/stage3_e2b --gguf-path /content/e2b_sft_v3_${GGUF_QUANT}.gguf --gguf-quant $GGUF_QUANT --adapter-path /content/e2b_sft_v3_adapter --dev-eval-dataset /content/dev_eval_prompts.jsonl
  '" </dev/null

  for suite in synthetic_unans external_ood holdout; do
    colab_ssh \
      "cd '$REMOTE_WORKDIR' && PYTHONPATH='$REMOTE_WORKDIR' python3 -u scripts/run_stage3_eval.py --base-url http://127.0.0.1:18080 --suite '$suite' --resume --model e2b_sft_v3 --model-label e2b_sft_v3 --output-dir /content/stage3_e2b --gguf-path /content/e2b_sft_v3_${GGUF_QUANT}.gguf --gguf-quant $GGUF_QUANT --adapter-path /content/e2b_sft_v3_adapter --test-csv /content/test_data.csv --split-manifest /content/split_manifest.json" \
      </dev/null 2>&1 | tee -a "$LOCAL_OUT_DIR/${suite}.log"
    "$COLAB_BIN" ssh -s "$SESSION_NAME" -i "$SSH_KEY" -- \
      "tar -czf - -C /content/stage3_e2b '${suite}.jsonl' run_manifest.json sanity5.jsonl" \
      </dev/null | tar -xzf - -C "$LOCAL_OUT_DIR"
  done
  log "Stage 3 Session 2 (E2B) completed cleanly!"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
