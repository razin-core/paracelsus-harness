# ML, SFT/DPO, and Colab execution playbook

Read before modifying training/eval scripts or starting GPU sessions. Repeating a GPU run after a preventable pipeline bug is the largest avoidable cost.

1. **Freeze the claim and metric first.** State what baseline you are beating (`dev_eval_summary.json` / `docs/ablation_v0.4/metrics_summary.json`), what failure bucket you target, and what counts as a regression (e.g., FAR increase).
2. **Run `0 CU` local preflight.** Execute `uv run pytest -q`, `uv run ruff check .`, `uv run mypy paracelsus_harness`, `validate_zero_overlap`, per-calculator dataset slice counts, and `bash -n` on runner scripts before touching Colab.
3. **One variable per run.** Do not mix dataset filtering changes, prompt changes, and reward/hyperparameter changes in the same paid run.
4. **Verify transfer, serving parity, and adapter integrity.** Stream archives via SSH (`cat > dst`) with byte-size checks; use `llama-server` on port `18080` with `--reasoning-budget 0`, `pkill -x llama-server`, and `6x15s` SSH retry on HTTP 429. Block `merge_adapter + use_4bit` and log `transformers`/`peft`/`torch` versions in manifests.
5. **Gate holdout behind `sanity5` parity.** Always verify `5/5` valid JSON and bf16-to-GGUF verdict parity on `sanity5` before touching `holdout`.
6. **Build reports from raw JSONL only.** Generate comparison tables deterministically via `scripts/generate_v040_report.py` from saved JSONL outputs — never transcribe metrics from memory.
7. **Run error analysis before RL/DPO.** Inspect on-policy rollouts after SFT first (Stage 2B proved `sft_v3` hit `0.00%` invalid JSON and `0.77%` unanswerable hallucination -> `SKIP_DPO`). Launch DPO/GRPO only if remaining errors are policy failures rather than deterministic-gate bugs.
8. **Hold out OOD until the end.** Never tune regexes, prompts, or thresholds on `holdout` or `external_ood` test sets; run offline `0 CU` rescoring on archived traces to verify zero regressions.
9. **Respect license boundaries on HF.** Never upload base weights, merged weights, GGUF, tokenizers, or MedCalc-Bench data for HAI-DEF models; stage and verify standalone LoRA adapters via `scripts/publish_hf_adapters.py --dry-run` and never persist write tokens on disk.
