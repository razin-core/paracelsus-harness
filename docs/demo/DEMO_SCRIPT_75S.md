# Paracelsus Harness — 75-Second Technical Demo Script (`v0.4.2` UI over `v0.4.1`)

> **NON-DIAGNOSTIC / RESEARCH-ONLY (HAI-DEF):** This software is intended solely for research evaluation of clinical language models and deterministic verification of structured parameter extraction. It is **not** a medical device and must **not** be used for diagnosis, therapy selection, or clinical decision-making.

---

## Storyboard (75 Seconds, Contrast First)

### `0:00–0:18` — Hook & Contrast FIRST
- **Screen:** Split view on a single clinical trap note (e.g., `adv_cg_03` impossible creatinine `85 mg/dL` or `synth_bmi_no_weight_03` `"5 kg weight loss"` with missing current weight).
- **Visual:** Left/top shows the **Direct unverified model answer** (`z_model_calculated_answer`, red strikethrough) from the same trace; right shows `paracelsus-harness` stopping fail-closed (`ABSTAIN` with `Gate 1: non_patient_target_value` or `Gate 3: hard_impossible_bound`, or `PARTIAL [min..max]`).
- **Voiceover:** *"Small medical LLMs happily compute a number even when a weight is actually a 5 kg weight-loss delta or a lab value is physiologically impossible. Paracelsus separates extraction from calculation: the model extracts verbatim quotes, deterministic Python decides what unlocks."*

### `0:18–0:36` — Inline Resolution (`0 LLM calls`)
- **Screen:** Switch to `ood_cha2ds2_02` (`PARTIAL`, bounds `[3..8]`) or a `missing_required` case in Replay / Live Mode.
  - **Runtime & hardware disclosure badge:** Show the exact runtime (`llama-server b13043 · NVIDIA L4 · Q8_0`, median `2.6s` E2B-SFT / `4.9s` E4B-SFT). If recording on local CPU/NPU, explicitly label `timelapse N×` — note that on `2-core ARM64 CPU` via `LiteRT-LM` (`v0.2`), median latency was `140.3 s` (`M2`) / `152.9 s` (`M3`), so real-time 14-second CPU execution must **not** be implied.
  - Mention `v0.4.1` CLI defaults: `--litert-device cpu` (fail-fast hint on `gpu`/`npu`) and `--skip-model-sha256` for fast single-case runs.
- **Action:** Click **Complete missing fields** → enter explicit `{value, unit}` (S-08.1) or confirm boolean criteria (no implicit zero-fill) → instant `0 LLM calls` promotion `PARTIAL -> ANSWERED`.

### `0:36–0:50` — Auditability (`[1]`, `[2]` Badges & `</> View formula & gates`)
- **Action 1:** Hover numbered evidence badge `[1]` / `[2]` (and overlapping multi-span `[3][4]`) in the clinical note → table row highlights synchronously.
- **Action 2:** Click **`</> View formula & gates`** → 2-column modal opens:
  - Left column: clinical field policy, accepted units, `GUARD v0.3.2`, typed `weight` age profiles (**`adult: [20..450] kg (crit <35 / >200)`** vs **`all_ages: [0.4..450] kg`**), and active case gate status (or distinct `Runtime fail-closed` badge when `terminal_error_code` fires).
  - Right column: live read-only Python source served via `inspect.getsource` allowlist (`Formula` / `Dispatch` / `Gates 1–3`) + `source_sha256`.

### `0:50–1:15` — Measured Before → After & Honest Boundaries

| Suite & Conditions | Arm | Tol Match (95% CI) | False Abstain | Turn-0 Clean Pass | Mean Reward | FAR on Unans (95% CI) | Median Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| Holdout (`test_data.csv`, `n=240`, 100% ans, `Q8_0`, `K=2`, **live `v0.4.0`**) | `e2b_raw -> e2b_sft_v3` | `43.3% [37.1, 49.6] -> 49.6% [43.3, 55.8]` (`p=0.00149`) | `25.0% -> 10.8%` (`p=1.16e-06`) | `45.0% -> 77.9%` (`p=3.31e-24`) | `+0.460 -> +0.649` (`p=0.00346`) | n/a | `6.3s -> 2.6s` (`2.36×`) |
| Holdout (`test_data.csv`, `n=240`, 100% ans, `Q8_0`, `K=2`, **live `v0.4.0`**) | `e4b_raw -> e4b_sft_v3` | `51.2% [45.0, 57.5] -> 50.4% [44.2, 56.7]` (`p=0.6875`) | `13.3% -> 10.0%` (`p=0.09625`) | `59.2% -> 76.2%` (`p=1e-11`) | `+0.602 -> +0.670` (`e4b vs e2b p=0.0151` on multi-criteria scales) | n/a | `10.4s -> 4.9s` (`2.11×`) |
| External OOD (`n=36`, 24 normal + 12 adv, **live `v0.4.0`**) | `e4b_sft_v3` / `e2b_sft_v3` | `70.8% [54.2, 87.5]` / `75.0% [58.3, 91.7]` | `12.5%` / `12.5%` | — | — | **`0.0% [0.0, 0.0]`** (all 4 arms) | — |
| Synthetic Unans (`n=12`, **live `v0.4.0`**, `GUARD 0.3.1`) | `e4b_*` / `e2b_*` | n/a | n/a | — | — | `8.3% [0.0, 25.0]` (`1/12`) / `16.7% [0.0, 41.7]` (`2/12`) | — |
| Synthetic Unans (`n=12`, **`v0.4.1` `0 CU` offline rescore** of saved `v0.4.0` traces, `GUARD 0.3.2`) | **All 4 arms** | n/a | n/a | — | — | **`0.0%` (`0/12`)** (`non_patient_target_value`; `0` Holdout/OOD regressions) | n/a (`offline`) |

- **Live Runtime Checks Status (`2026-12-22`):**
  - **Verified:** Live ARM64 CPU `.litertlm` decoding (`medgemma-2-e4b-it.litertlm`, `litert-lm/0.20.1 (ngram=6x16)`) with `LL_GUIDANCE + raw_quotes maxItems: 8 + NoRepeatNgramConfig(6, 16)` passed on `ood_cha2ds2_01` (`ABSTAIN`, `turn0_valid_json=true`, `0` runtime errors) and `ood_wellsdvt_01` (`ANSWERED 4 == GT 4.0` on Turn-0, `0` runtime errors).
  - **Deferred:** Live GPU `AutoModelForMultimodalLM + PeftModel` loading (`transformers>=5.16.1`) was blocked by transient Colab GPU HTTP 503 capacity errors on both `L4` and `T4` (`0 CU` spent) and remains pending for the next available GPU window.
- **Closing card:** `NON-DIAGNOSTIC / RESEARCH-ONLY (HAI-DEF)` · Apache-2.0 core · GitHub + Hugging Face standalone LoRA links.

---

## Recording Checklist
1. **Recommended synthetic replay cases (`demo_synthetic_v02`):**
   - `adv_cg_03` (`ABSTAIN` — Gate 3 `hard_impossible_bound` on `SCr 85 mg/dL`)
   - `ood_cha2ds2_02` (`PARTIAL` `[3..8]` — interactive `0 LLM` promotion to `ANSWERED`)
   - `ood_cg_01` (`ANSWERED` — mixed `lbs` + `ft_in` + `umol/L` with numbered `[1]..[5]` badges and `</> View formula & gates`)
   - `ood_ckdepi_01` (`ANSWERED` — Turn-0 Gate 1 repair + Partial Freeze in `Harness Trace`)
2. **Capture settings:** `1920×1080`, `EN` locale selected, confirm no tokens, private IPs, or real patient data appear on screen.
