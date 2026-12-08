<p align="center">
  <img src="assets/banner.svg" alt="Paracelsus Harness — Deterministic clinical verification for local medical LLMs" width="100%" />
</p>

# Paracelsus (`paracelsus-harness`)

> **NON-DIAGNOSTIC / RESEARCH-ONLY (`HAI-DEF`):** This software is intended solely for research evaluation of clinical language models and deterministic verification of structured parameter extraction. It is **not** a medical device and must **not** be used for diagnosis, therapy selection, or clinical decision-making. All outputs may be interpreted **only by a qualified, trained clinician-operator** of the harness (human-in-the-loop).

Deterministic clinical parameter extraction and verification harness for evaluating open-weight medical LLMs (`Gemma 4` vs `MedGemma 2`) on the Tier-1 slice of `nsk7153/MedCalc-Bench-Verified` (12 calculators, 240 prompt-blind holdout cases).

## Architecture

1. **LLM Extraction Only:** The model extracts verbatim quotes (`raw_quote` / `raw_quotes`) and raw values/units via GBNF-constrained JSON Schema (`extraction_notes -> parameters -> [z_model_calculated_answer in eval mode]`). The model never performs final arithmetic or unit conversion.
2. **Three Deterministic Gates:**
   - **Gate 1 (`grounding_guard`):** NFKC + whitespace-collapsed normalization with exact `norm_to_orig` character offsets back to the unnormalized `Patient Note`, numeric & unit-in-quote verification (`ft_in` compound height, `mg/dL_urea` token checks), temporal mode filtering, negation filter, per-field `allow_family_history`, and 4-state `CriterionStatus`.
   - **Gate 2 (`unit_guard`):** Strict `(analyte_id, unit_from, unit_to)` conversion from `specs/units.json`, `parse_compound_height_to_cm`, and `BUN` vs `Urea` protection.
   - **Gate 3 (`physiology_guard`):** Two-tier bounds (`hard_impossible_bounds` vs `critical_clinical_flags`), age-group profiles (`adult` / `pediatric` / `all_ages`), `sbp > dbp` invariant, and `population_warning` / `population_mismatch_strict` for `age < 18`.
3. **Targeted Repair (`K=2`) & Fail-Closed `ABSTAIN`:** Default `missing_criterion_policy="strict_clinical"` in `engine.py` and `paracelsus run`; explicit `--missing-policy benchmark_zero_fill` required in `paracelsus eval`.

## Hardware Profiles (`v0.1`)

| Profile | Minimum Hardware | Canonical GGUF (`unsloth UD-Q4_K_XL`) | Runtime Flags |
| :--- | :--- | :--- | :--- |
| **`workstation` / Colab `L4`** | 24 GB VRAM GPU or 32+ GB Mac | `gemma-4-{E4B,26B-A4B}-it` & `medgemma-2-{E4B,26B-A4B}-it` | `llama-server -c 8192 -ctk q8_0 -ctv q8_0 --parallel 1 --reasoning-budget 0` |
| **`laptop`** | 16 GB RAM (12 GB on headless Linux/VPS) | `unsloth/medgemma-2-E4B-it-GGUF` (`4.77 GiB / 5.13 GB`) | `llama-server` / Ollama, `-c 6144 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --reasoning-budget 0` |

## Quickstart

```bash
uv sync
uv run pytest -q
uv run paracelsus doctor
```

## Ablation Results (`M0..M3`, Prompt-Blind Holdout `N = 240`)

Evaluated on the frozen prompt-blind Tier-1 holdout slice (`12` calculators × `20` cases = `240`) of `nsk7153/MedCalc-Bench-Verified` (`58fc3de5`) on a single **NVIDIA L4 (24 GB)** running `llama-server b13043` (`-c 8192 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --reasoning-budget 0`) across 4 pinned `unsloth/*-UD-Q4_K_XL` GGUF artifacts (see [docs/ablation_v0.1/ablation_manifest.json](docs/ablation_v0.1/ablation_manifest.json) for full `SHA-256` digests and VRAM telemetry).

- **`M0`:** Raw zero-shot prompt (`Answer: <number>`), no JSON Schema, no harness.
- **`M1`:** Constrained JSON extraction (`z_model_calculated_answer` self-calculated by the model, `--reasoning-budget 0`).
- **`M2`:** Deterministic 3-gate verification + Python calculators, Turn 0 only (`K = 0`, no repair).
- **`M3`:** Full Paracelsus pipeline (`3` gates + Targeted Repair `K = 2` + fail-closed `ABSTAIN`).

| Model (`unsloth UD-Q4_K_XL`) | Mode | N | Overall Acc (95% CI) | Coverage | Acc-on-Answered | FAR (95% CI) | Repair Net | p50 (ms) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `medgemma-2-E4B-it` | **M0** | 240 | 50.8% (44.5–57.1%) | 85.4% | 59.5% | 34.6% (28.9–40.8%) | unparsed 14.6% | 8728 | 3.96 GB |
| `medgemma-2-E4B-it` | **M1** | 240 | 33.3% (27.7–39.5%) | 97.5% | 34.2% | 64.2% (57.9–70.0%) | — | 7564 | 3.96 GB |
| `medgemma-2-E4B-it` | **M2** | 240 | 66.2% (60.1–71.9%) | 71.7% | **92.4%** | **5.4%** (3.2–9.0%) | — | 7564 | 3.96 GB |
| `medgemma-2-E4B-it` | **M3** | 240 | **77.9%** (72.3–82.7%) | 90.8% | 85.8% | **12.9%** (9.3–17.8%) | **+10** (28/-18) | 7724 | 3.96 GB |
| `medgemma-2-26B-A4B-it` | **M0** | 240 | 63.7% (57.5–69.6%) | 92.1% | 69.2% | 28.3% (23.0–34.3%) | unparsed 7.9% | 6941 | 16.89 GB |
| `medgemma-2-26B-A4B-it` | **M1** | 240 | 45.0% (38.8–51.3%) | 99.2% | 45.4% | 54.2% (47.8–60.4%) | — | 5425 | 16.89 GB |
| `medgemma-2-26B-A4B-it` | **M2** | 240 | 70.8% (64.8–76.2%) | 76.7% | **92.4%** | **5.8%** (3.5–9.6%) | — | 5425 | 16.89 GB |
| `medgemma-2-26B-A4B-it` | **M3** | 240 | **83.3%** (78.1–87.5%) | 95.4% | 87.3% | **12.1%** (8.5–16.8%) | **+15** (30/-15) | 5796 | 16.89 GB |
| `gemma-4-E4B-it` | **M0** | 240 | 46.2% (40.1–52.6%) | 86.2% | 53.6% | 40.0% (34.0–46.3%) | unparsed 13.8% | 7574 | 3.53 GB |
| `gemma-4-E4B-it` | **M1** | 240 | 24.6% (19.6–30.4%) | 91.2% | 26.9% | 66.7% (60.5–72.3%) | — | 6667 | 3.53 GB |
| `gemma-4-E4B-it` | **M2** | 240 | 67.1% (60.9–72.7%) | 74.6% | **89.9%** | **7.5%** (4.8–11.5%) | — | 6667 | 3.53 GB |
| `gemma-4-E4B-it` | **M3** | 240 | **77.9%** (72.3–82.7%) | 93.8% | 83.1% | **15.8%** (11.8–21.0%) | **+6** (26/-20) | 6817 | 3.53 GB |
| `gemma-4-26B-A4B-it` | **M0** | 240 | 65.0% (58.8–70.8%) | 89.6% | 72.6% | 24.6% (19.6–30.4%) | unparsed 10.4% | 7504 | 16.89 GB |
| `gemma-4-26B-A4B-it` | **M1** | 240 | 42.5% (36.4–48.8%) | 97.1% | 43.8% | 54.6% (48.3–60.8%) | — | 5148 | 16.89 GB |
| `gemma-4-26B-A4B-it` | **M2** | 240 | 73.3% (67.4–78.5%) | 78.8% | **93.1%** | **5.4%** (3.2–9.0%) | — | 5148 | 16.89 GB |
| `gemma-4-26B-A4B-it` | **M3** | 240 | **82.9%** (77.6–87.2%) | 94.6% | 87.7% | **11.7%** (8.2–16.3%) | **+8** (23/-15) | 5379 | 16.89 GB |

### Key Findings

1. **A 4B model with Paracelsus (`77.9%`) outperforms an unverified 26B MoE (`63.7–65.0%`) by `+13–14 pp`** while cutting False-Answer Rate in half (`12.9%` vs `28.3%`) at `4 GB` vs `17 GB` VRAM.
2. **Consistent `M0 → M3` gains across all 4 models:** `+17.9` to `+31.7 pp` in Overall Accuracy and `2–3×` reduction in False-Answer Rate (`medgemma-2-26B-A4B`: `63.7% → 83.3%`, `FAR 28.3% → 12.1%`).
3. **Explicit safety–coverage dial (`M2` vs `M3`):** `M2` (`K=0`) holds `FAR` at **`5.4–7.5%`** with **`89.9–93.1%`** Accuracy-on-Answered; enabling Targeted Repair (`M3`, `K=2`) yields a positive `repair_net_effect` on all 4 models (`+10`, `+15`, `+6`, `+8`), raising Coverage to `90.8–95.4%` with a transparent `FAR` trade-off (`~5.5% → ~12%`).
4. **Domain tuning (`MedGemma 2` vs `Gemma 4`):** `MedGemma 2` achieves stronger Repair recovery (`+10/+15` vs `+6/+8`) and lower `E4B` FAR (`12.9%` vs `15.8%`), while deterministic verification equalizes `Overall Accuracy` across both families (`77.9%` on `E4B`, `83.3%` vs `82.9%` on `26B-A4B`).

## License

Core harness: `Apache-2.0` (see [LICENSE](LICENSE)). Model weights remain subject to their respective upstream licenses (`HAI-DEF` for `MedGemma 2`).
