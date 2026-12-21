# Paracelsus Harness `v0.4.0` — Abstain-LoRA & Stage 3 2×2 Scaling Evaluation

> **Research use only. Not a medical device.** Outputs are non-diagnostic and must be interpreted only by a qualified clinician-operator.

`v0.4.0` introduces deterministic-verifier-filtered **Abstain-LoRA** SFT adapters for `MedGemma 2 E4B` and `Gemma 4 E2B`, evaluated under a strict one-shot 2×2 protocol (`Q8_0` GGUF, `llama-server b13043`, `--reasoning-budget 0`, GBNF JSON Schema, `temp=0.0`, `K=2` repair loop) on top of the frozen `paracelsus_harness/` core logic (`edb5843`; sole package diff is the 1-line `__version__ = "0.4.0"` bump in `paracelsus_harness/__init__.py`).

## Headline 2×2 Results (Holdout `n=240`, External OOD `n=36`, Synthetic Unans `n=12`)

| Arm | Holdout Tol Match (All / Block A) | False Abstain (All / Block A) | Mean Reward | Turn-0 Clean Pass | Median / P95 Latency | OOD Ans Tol / FAR | Synth Unans FAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `e4b_raw` | 51.2% / 68.3% | 13.3% / 7.8% | +0.602 | 59.2% | 10.4s / 40.8s | 66.7% / 0.0% | 8.3% (1/12) |
| `e4b_sft_v3` | 50.4% / 67.2% | 10.0% / 5.0% | **+0.670** | 76.2% | 4.9s / 25.2s | 70.8% / 0.0% | 8.3% (1/12) |
| `e2b_raw` | 43.3% / 57.8% | 25.0% / 21.1% | +0.460 | 45.0% | 6.3s / 19.4s | 58.3% / 0.0% | 16.7% (2/12) |
| `e2b_sft_v3` | **49.6% / 66.1%** | **10.8% / 4.4%** | +0.649 | **77.9%** | **2.6s / 12.4s** | **75.0%** / 0.0% | 16.7% (2/12) |

### Key Paired Significance Tests (`B=10000`, `seed=42`)

- **`e4b_sft_v3` vs `e4b_raw` (Holdout n=240):**
  - `Turn-0 Clean Pass`: `+17.08%` (McNemar exact `p = 1e-11`, `42` wins vs `1` loss).
  - `Median Latency`: `2.11×` faster (`10.4s -> 4.9s`, sign-test `p = 2.73e-70`).
  - `Mean Reward`: `+0.0682` (95% CI `[+0.0211, +0.1154]`).
  - `False Abstain (Block A)`: `-2.78%` (`0` regressions, `B_only=0, A_only=5`, `p = 0.0625`).
- **`e2b_sft_v3` vs `e2b_raw` (Holdout n=240):**
  - `Tolerance Match`: `+6.25%` (`p = 0.00149`, `18` vs `3`); Block A `+8.33%` (`p = 0.00149`).
  - `False Abstain`: `-14.17%` (`p = 1.16e-06`, `B_only=8, A_only=42`); Block A `-16.67%` (`p = 6.94e-08`).
  - `Turn-0 Clean Pass`: `+32.92%` (`p = 3.31e-24`, **`79` wins vs `0` losses**).
  - `Median Latency`: `2.36×` faster (`6.3s -> 2.6s`, `p = 3.27e-68`).
  - `Mean Reward`: `+0.1896` (`p = 0.00346`).
- **`e2b_sft_v3` (2B) vs `e4b_sft_v3` (4B) (Holdout n=240):**
  - Statistical parity on `Tolerance Match` (`49.6%` vs `50.4%`, `p = 0.6875`), `False Abstain (Block A)` (`4.4%` vs `5.0%`, `p = 1.0`), and `Turn-0 Clean Pass` (`77.9%` vs `76.2%`, `p = 0.4545`) at **`1.87×` faster latency** (`2.6s` vs `4.9s`, `p = 7.36e-63`; `4.0×` vs `e4b_raw`).
  - `MedGemma 2 E4B` retains higher `Mean Reward` (`+0.670` vs `+0.649`, `p = 0.0151`) on multi-criteria scales (`meld_na_2016`, `wells_pe`).

## Standalone Pretrained LoRA Adapters (Hugging Face)

- **[`razin-core/paracelsus-gemma-4-e2b-abstain-lora`](https://huggingface.co/razin-core/paracelsus-gemma-4-e2b-abstain-lora)** (`Apache-2.0`, base `google/gemma-4-E2B-it`) — standalone PEFT LoRA (`adapter_model.safetensors`, sha256 `ada24249a6431c41da3f7c81a2dee2a0e8a24c5cc1965b125d16be4fbc1dee6a`).
- **[`razin-core/paracelsus-medgemma-2-e4b-abstain-lora`](https://huggingface.co/razin-core/paracelsus-medgemma-2-e4b-abstain-lora)** (`HAI-DEF Terms of Use`, base `google/medgemma-2-E4B-it`, includes `NOTICE`) — standalone PEFT LoRA only (`adapter_model.safetensors`, sha256 `69d3834b13a68528917ef18b367797a76bb068d50e6d60f6db0242d801442398`).

## Reproducibility Artifacts

- Versioned report & metrics JSON: [`docs/ablation_v0.4/report.md`](report.md), [`docs/ablation_v0.4/metrics_summary.json`](metrics_summary.json).
- Release trace archive (`paracelsus-v0.4.0-stage3-traces.tar.gz`, attached to GitHub Release, `sha256: 76234a2a85eadb9dc642557a418734076a7775805631fd796a1ad09954368b37`): all `1,172` JSONL traces across all 4 arms (`sanity5`, `synthetic_unans`, `external_ood`, `holdout`), `run_manifest.json` files, `e2b_sft_v3/eval_dev/`, and final report.

## Known Boundaries (`v0.4.1` Targets)

- **Unconditioned Gate 1/3 Weight Blind Spot (`8.3%` E4B / `16.7%` E2B FAR on `Synthetic Unans`):** Weight-loss deltas (`"4 kg"`/`"5 kg"` from `"weight loss"`) and neonatal birth weights (`"3200 g"` from `"birth weight 3200 g"`) on adult notes pass Gate 1/3 without context exclusion or age-conditioned lower bounds. Scheduled for `v0.4.1` (not patched during `v0.4.0` code freeze).
- **`1/240` `INVALID_JSON` on `e2b_sft_v3` (`holdout_279`, `heart_score`):** `raw_quotes` repetition loop hit `max_tokens` (`11,130` chars) under GBNF at `temp=0.0` without `NoRepeatNgram`.
- **Stage 2B `SKIP_DPO`:** `0.00%` invalid JSON and `0.77%` (`4/520`) unanswerable hallucination across `1,380` unseen rollouts confirmed RL/DPO unnecessary.
