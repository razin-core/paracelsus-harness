#!/usr/bin/env bash
# Teacher distillation for SFT v3 on a Colab GPU (A100 -> L4; 26B GGUF needs >=24 GB VRAM).
# Usage: run_colab_sft_v3_teacher.sh <stage> <name=prompts.jsonl> [<name=prompts.jsonl> ...]
# Retry strictly on HTTP 503 / unavailable; trap EXIT always removes secrets and stops the VM.
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
STAGE="${1:?stage name}"; shift
SESSION="sft-v3-teacher-${STAGE}"
SSH_KEY="$HOME/.ssh/colab_ed25519"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/runs/abstain_lora_distill_v3/teacher_${STAGE}"
BUNDLE="$(mktemp /tmp/sftv3_bundle_XXXX.tar.gz)"
PROVISIONED=0
mkdir -p "$OUT"

cleanup() {
  local rc=$?
  set +e
  if [ "$PROVISIONED" -eq 1 ]; then
    colab ssh -s "$SESSION" -i "$SSH_KEY" -- 'rm -rf /content/teacher_out/.tmp' </dev/null >/dev/null 2>&1
    colab stop -s "$SESSION" >/dev/null 2>&1
    echo "[cleanup] colab stop issued for $SESSION; remaining sessions:"
    colab sessions 2>&1 | tail -3
  fi
  rm -f "$BUNDLE"
  exit "$rc"
}
trap cleanup EXIT

BATCH_ARGS=()
FILES=()
for spec in "$@"; do
  name="${spec%%=*}"; file="${spec#*=}"
  FILES+=("$file")
  BATCH_ARGS+=(--batch "${name}=/content/work/data/abstain_lora/$(basename "$file")")
done

tar -czf "$BUNDLE" --exclude='__pycache__' --exclude='*.pyc' -C "$REPO" \
  paracelsus_harness runners scripts pyproject.toml

CHOSEN=""
ROUNDS="${PROVISION_ROUNDS:-8}"; WAIT="${PROVISION_WAIT_SEC:-180}"
for round in $(seq 1 "$ROUNDS"); do
  for gpu in A100 L4; do
    set +e; OUTP=$(colab new -s "$SESSION" --gpu "$gpu" 2>&1); RC=$?; set -e
    echo "[round $round] $gpu rc=$RC"; echo "$OUTP" | tail -2
    if [ "$RC" -eq 0 ]; then CHOSEN="$gpu"; PROVISIONED=1; break 2; fi
    if echo "$OUTP" | grep -qE "503|Service Unavailable|temporarily unavailable"; then continue; fi
    exit "$RC"
  done
  sleep "$WAIT"
done
[ -n "$CHOSEN" ] || { echo "ERROR: no A100/L4 available (503)"; exit 1; }
echo "Provisioned $SESSION on $CHOSEN"

colab ssh -s "$SESSION" -i "$SSH_KEY" -- 'mkdir -p /content/work/data/abstain_lora /content/teacher_out' </dev/null
colab ssh -s "$SESSION" -i "$SSH_KEY" -- 'tar -xzf - -C /content/work' < "$BUNDLE"
for f in "${FILES[@]}"; do
  colab ssh -s "$SESSION" -i "$SSH_KEY" -- "cat > /content/work/data/abstain_lora/$(basename "$f")" < "$f"
done

colab ssh -s "$SESSION" -i "$SSH_KEY" -- "bash -lc 'cd /content/work && pip -q install --upgrade pydantic httpx typer huggingface_hub hf_transfer && python3 -u runners/colab_teacher_distill.py ${TEACHER_EXTRA_ARGS:-} ${BATCH_ARGS[*]}'" </dev/null

for spec in "$@"; do
  name="${spec%%=*}"
  for suffix in clean rejects; do
    colab ssh -s "$SESSION" -i "$SSH_KEY" -- "cat /content/teacher_out/${name}_${suffix}.jsonl 2>/dev/null || true" </dev/null > "$OUT/${name}_${suffix}.jsonl"
  done
done
echo "Saved teacher outputs to $OUT"
