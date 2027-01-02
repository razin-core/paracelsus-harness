#!/usr/bin/env bash
# Paracelsus Harness — Post-v0.6.1 Single-Session Colab L4 Orchestrator (PR #62).
# Stage 1: MedGemma-2-E4B-it (Q8_0) -> Track 1 (UK/RU 120) + Track 2 (Arm B/C) without reload
# Stage 2: Gemma-4-E2B-it (Q8_0) -> Track 2 (Arm B/C)
# Stage 3: Gemma-4-26B-A4B-it (UD-Q4_K_XL) -> Track 2 (Arm B/C) (-c 4096 -ctk q8_0 -ctv q8_0)
# Strictly zero `-md` flag (avoids GGML_ASSERT on recent llama.cpp builds).

set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-/content/llama-bin/llama-server}"
HOST="${LLAMA_HOST:-127.0.0.1}"
PORT="${LLAMA_PORT:-8080}"
ENDPOINT="http://${HOST}:${PORT}/v1"
OUT_DIR="${OUT_DIR:-/content/paracelsus_post_v061_eval}"
BACKUP_DIR="${BACKUP_DIR:-${OUT_DIR}/backups}"

MODEL_E4B="${MODEL_E4B:-/content/models/medgemma-2-E4B-it-Q8_0.gguf}"
MODEL_E2B="${MODEL_E2B:-/content/models/gemma-4-E2B-it-Q8_0.gguf}"
MODEL_26B="${MODEL_26B:-/content/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf}"

SERVER_PID=""

log() {
  printf '[%s] [post-v061-l4] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

detect_reasoning_flags() {
  if [[ "$DRY_RUN" -eq 1 ]] || [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
    echo "--reasoning off"
    return 0
  fi
  local help_out
  help_out="$("$LLAMA_SERVER_BIN" --help 2>&1 || true)"
  if grep -q -- "--reasoning " <<<"$help_out"; then
    echo "--reasoning off"
  elif grep -q -- "--reasoning-budget" <<<"$help_out"; then
    echo "--reasoning-budget 0"
  else
    echo ""
  fi
}

detect_cache_prompt_flag() {
  if [[ "$DRY_RUN" -eq 1 ]] || [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
    echo "--cache-prompt"
    return 0
  fi
  local help_out
  help_out="$("$LLAMA_SERVER_BIN" --help 2>&1 || true)"
  if grep -q -- "--cache-prompt" <<<"$help_out"; then
    echo "--cache-prompt"
  else
    echo ""
  fi
}

stop_server() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

start_server() {
  local model_path="$1"
  local ctx_size="$2"
  local extra_flags="$3"
  local reasoning_flags cache_flag cmd
  reasoning_flags="$(detect_reasoning_flags)"
  cache_flag="$(detect_cache_prompt_flag)"
  cmd="${LLAMA_SERVER_BIN} -m ${model_path} --host ${HOST} --port ${PORT} -ngl 99 -c ${ctx_size} -np 1 --flash-attn on --jinja ${cache_flag} ${reasoning_flags} ${extra_flags}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] START: ${cmd}"
    return 0
  fi
  mkdir -p "$OUT_DIR"
  log "Starting llama-server: ${cmd}"
  # shellcheck disable=SC2086
  $cmd >"${OUT_DIR}/llama_server.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 120); do
    if curl -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
      log "llama-server ready on ${HOST}:${PORT} (pid=${SERVER_PID})"
      return 0
    fi
    sleep 1
  done
  log "FATAL: llama-server failed to become healthy within 120s"
  return 1
}

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] RUN: $*"
    return 0
  fi
  log "Running: $*"
  "$@"
}

backup_stage() {
  local stage_name="$1"
  local stage_dir="$2"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] BACKUP: tar -czf ${BACKUP_DIR}/${stage_name}.tar.gz -C ${OUT_DIR} ${stage_dir}"
    return 0
  fi
  mkdir -p "$BACKUP_DIR"
  tar -czf "${BACKUP_DIR}/${stage_name}.tar.gz" -C "$OUT_DIR" "$stage_dir"
  log "Backed up ${stage_name} -> ${BACKUP_DIR}/${stage_name}.tar.gz"
}

log "Post-v0.6.1 Colab L4 Eval Plan | dry_run=${DRY_RUN} | out_dir=${OUT_DIR}"

# Stage 1: MedGemma-2-E4B-it (Q8_0) — Track 1 + Track 2 without unloading VRAM
start_server "$MODEL_E4B" 8192 ""
run_cmd "$PYTHON_BIN" scripts/run_uk_ru_holdout.py \
  --mode live \
  --endpoint "$ENDPOINT" \
  --model medgemma-2-e4b-q8_0 \
  --output-dir "${OUT_DIR}/track1_uk_ru_e4b_q8_0" \
  --resume
run_cmd "$PYTHON_BIN" scripts/run_routing_experiment.py \
  --arm both \
  --endpoint "$ENDPOINT" \
  --model medgemma-2-e4b-q8_0 \
  --output-dir "${OUT_DIR}/track2_routing_e4b_q8_0" \
  --resume
stop_server
backup_stage "stage1_e4b_q8_0" "track1_uk_ru_e4b_q8_0"
backup_stage "stage1_e4b_routing" "track2_routing_e4b_q8_0"

# Stage 2: Gemma-4-E2B-it (Q8_0) — Track 2 (Arm B-full + offline Arm B-gated + Arm C)
start_server "$MODEL_E2B" 4096 ""
run_cmd "$PYTHON_BIN" scripts/run_routing_experiment.py \
  --arm both \
  --endpoint "$ENDPOINT" \
  --model gemma-4-e2b-q8_0 \
  --output-dir "${OUT_DIR}/track2_routing_e2b_q8_0" \
  --resume
stop_server
backup_stage "stage2_e2b_routing" "track2_routing_e2b_q8_0"

# Stage 3: Gemma-4-26B-A4B-it (UD-Q4_K_XL) — Track 2 (-c 4096 -ctk q8_0 -ctv q8_0, no -md)
start_server "$MODEL_26B" 4096 "-ctk q8_0 -ctv q8_0"
run_cmd "$PYTHON_BIN" scripts/run_routing_experiment.py \
  --arm both \
  --endpoint "$ENDPOINT" \
  --model gemma-4-26b-a4b-ud-q4_k_xl \
  --output-dir "${OUT_DIR}/track2_routing_26b_a4b_q4kxl" \
  --resume
stop_server
backup_stage "stage3_26b_a4b_routing" "track2_routing_26b_a4b_q4kxl"

log "All 3 stages completed cleanly."
