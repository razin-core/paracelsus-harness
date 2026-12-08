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

_Pending Phase 2 (dev smoke) and Phase 3 (holdout ablation on Colab L4). All numbers will be generated deterministically via `paracelsus eval --report`._

## License

Core harness: `Apache-2.0` (see [LICENSE](LICENSE)). Model weights remain subject to their respective upstream licenses (`HAI-DEF` for `MedGemma 2`).
