# Paracelsus Evaluation Protocol (`v0.2.0`)

> **NON-DIAGNOSTIC / RESEARCH-ONLY (`HAI-DEF`):** All metrics reported in this repository evaluate research models on de-identified benchmark notes (`nsk7153/MedCalc-Bench-Verified`) and a curated synthetic OOD/adversarial regression suite. They do not establish clinical safety or regulatory clearance.

## 1. Boundary: `spec_parity`, `dev-2` Calibration Notice, and External OOD Suite

All MedCalc ablation numbers are measured on the frozen **Tier-1 slice** (`12 calculators × 20 cases = 240 cases`) of `nsk7153/MedCalc-Bench-Verified` (HF revision `58fc3de568bfc53a68f32327e58f60dc6eaa17f8`), frozen by SHA-256 in [`paracelsus_harness/specs/dataset_manifest.json`](../paracelsus_harness/specs/dataset_manifest.json).

- **What was inspected offline during development (`spec_parity`):** structured metadata only (`Calculator ID`, `Relevant Entities`, unit strings, and numeric ranges) via `load_holdout_cases(..., include_note=False)` to verify `240/240 (100.0%)` formula parity and ensure `physiology_bounds.json` does not reject legitimate physiological extremes (`Cr = 11.3 mg/dL`, `Ca = 23.3 mg/dL`, `Na = 172 mEq/L`, `age = 17 yr`).
- **Prompt-blind holdout & `v0.2.0` (`dev-2`) disclosure:** All `Patient Note` texts of the 240 holdout cases were excluded from prompt design, repair-template iteration, and dev smoke testing (which ran exclusively on the leak-free 36-case `dev` split from `train_data.csv`, 0 overlap in `Note ID` and normalized note SHA-256). **However, during `v0.2.0` Block C (`GUARD_VERSION = 0.2.0`) calibration, aggregate holdout violation counts (without reading raw `Patient Note` texts) were used to tune negative-conflict analyte anchors and threshold-criterion exemptions. Consequently, for `GUARD_VERSION = 0.2.0` rules, the 240-case holdout should be interpreted as `dev-2` rather than a strictly untouched blind split.**
- **Curated Synthetic OOD & Adversarial Regression Suite (`N = 36`):** Packaged in [`paracelsus_harness/specs/external_ood_cohort.json`](../paracelsus_harness/specs/external_ood_cohort.json) (`24` normal OOD cases + `12` adversarial Gate 1/2/3 traps, `3` per calculator), created independently of `MedCalc-Bench-Verified` to measure Gate-3 recall and false-reject rate (`FRR`). This suite is explicitly **curated synthetic test data**, not real hospital EHR records.
- **Dual risk metrics (`FAR` vs. `FDR`):** Reports expose both **False-Answer Rate (`FAR = n_false_answers / n_total`)** over all cases and **False Discovery Rate (`FDR = n_false_answers / n_answered`)** over answered cases, each with exact-clamped 95% Wilson CIs (`lo = 0.0` at `k = 0`, `hi = 1.0` at `k = n`), alongside per-gate trigger/false-reject counts and `repair_regressions_by_final_status`.

## 2. Evaluation Modes, Policies & Safety Profiles

| Mode / Profile | Mechanism | Intended Role |
| :--- | :--- | :--- |
| **`M0@1024`** | Raw zero-shot free text (`max_tokens=1024`, `Answer: <number>` + fallback parser) | Unconstrained baseline |
| **`M1`** | Constrained JSON (`mode="eval"`), model's own `z_model_calculated_answer` | Structured self-math baseline |
| **`M2`** (*Safety-first*) | Turn 0 parameters through Gates 1–3 + Python calculator (`--max-repair-turns 0`); any red gate → `ABSTAIN` | Minimum False-Answer Rate (FAR) operating point |
| **`M3`** (*Coverage-oriented research mode*) | `M2` + live `Targeted Repair (K=2)` with programmatic `Partial Freeze` (`--max-repair-turns 2`) | Higher coverage with explicit `repair_transitions` & `repair_regressions_by_calculator` tracking |

- **Missing-criterion policies:**
  - **`strict_clinical` (default in `ParacelsusEngine` and `paracelsus run`):** Mandatory judgment criteria abstain when omitted; unmentioned optional criteria yield **`PARTIAL`** (returning a lower-bound score plus `unmentioned_fields` for deterministic clinician completion via `resume_with_operator_inputs(...)`, unless `--abstain-on-incomplete` is passed to force `ABSTAIN`). Neither `PARTIAL` nor `ABSTAIN` is counted as `ANSWERED` in `strict_clinical` ablation metrics.
  - **`benchmark_zero_fill` (explicit opt-in in `paracelsus eval`):** Mirrors MedCalc-Bench's unmentioned-equals-false convention and stamps `result_completeness = "zero_filled"`.

## 3. Published Artifact Layout

- `docs/ablation_v0.1/`: frozen `v0.1.0`/`v0.1.1` (`guard_version = 0.1.0`) baseline artifacts (preserved unchanged).
- `docs/ablation_v0.2/strict_clinical/`: `v0.2.0` (`guard_version = 0.2.0`) 4-model GPU holdout summaries under `strict_clinical`.
- `docs/ablation_v0.2/benchmark_zero_fill/`: `v0.2.0` (`guard_version = 0.2.0`) 4-model GPU holdout summaries under `benchmark_zero_fill`.
- `docs/ablation_v0.2/litert_lm/`: full 240-case in-process `LiteRT-LM` (`litert-lm==0.20.1`, `2-core ARM64 CPU`, `NoRepeatNgramConfig(6, 16)`) metrics & reproducibility config.
- `docs/ablation_v0.2/external_ood/`: `N = 36` curated synthetic OOD & adversarial Gate-3 regression summaries (`MedGemma 2 E4B` & `26B-A4B`).

## 4. Known Limitations (`v0.2.0`)

1. **Residual FAR Localization under `benchmark_zero_fill`:** Residual False-Answer Rate concentrates in subjective clinical-judgment scales (`heart_score`, `cha2ds2_vasc`, `wells_dvt`, `wells_pe`), where clinical interpretation or omission (`not_mentioned`) cannot be resolved by verbatim quote matching alone. Under `strict_clinical`, both `26B-A4B` models reach `0.0% FAR / 0.0% FDR` at `55.0–55.8%` complete-answer coverage (`46–53` cases routed to `PARTIAL`).
2. **Heuristic Temporal Filtering:** `admission_baseline` blocks post-treatment/discharge markers (`at discharge`, `post-dialysis`, `after treatment`) only when an earlier numeric mention of the same analyte is detected in the note; notes with only a single post-treatment lab are flagged as `temporally_unresolved` only when ambiguous, not rejected as `temporal_mismatch`.
3. **Synthetic External OOD Scope:** The 36-case OOD & adversarial suite validates unit conversions, contrastive negations, `PARTIAL` routing, and Gate 1/2/3 trap recall, but does not substitute for prospective validation on real clinical notes.
