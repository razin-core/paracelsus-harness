# Paracelsus Evaluation Protocol (`v0.1.x`)

> **NON-DIAGNOSTIC / RESEARCH-ONLY (`HAI-DEF`):** All metrics reported in this repository evaluate research models on de-identified benchmark notes (`nsk7153/MedCalc-Bench-Verified`). They do not establish clinical safety or regulatory clearance.

## 1. Boundary: `spec_parity` vs. `prompt-blind holdout`

All ablation numbers are measured on the frozen **Tier-1 slice** (`12 calculators × 20 cases = 240 cases`) of `nsk7153/MedCalc-Bench-Verified` (HF revision `58fc3de568bfc53a68f32327e58f60dc6eaa17f8`), frozen by SHA-256 in [`paracelsus_harness/specs/dataset_manifest.json`](../paracelsus_harness/specs/dataset_manifest.json).

- **What was inspected offline during development (`spec_parity`):** structured metadata only (`Calculator ID`, `Relevant Entities`, unit strings, and numeric ranges) via `load_holdout_cases(..., include_note=False)` to verify `240/240 (100.0%)` formula parity and ensure `physiology_bounds.json` does not reject legitimate physiological extremes (`Cr = 11.3 mg/dL`, `Ca = 23.3 mg/dL`, `Na = 172 mEq/L`, `age = 17 yr`).
- **What remained frozen (`prompt-blind holdout`):** all `Patient Note` texts of the 240 holdout cases were excluded from prompt design, repair-template iteration, and dev smoke testing. All prompt/guard calibration ran exclusively on the leak-free 36-case `dev` split (`3 × 12` from `train_data.csv`, verified 0 overlap in `Note ID` and normalized note SHA-256).
- **Guard version provenance notice:** The published `M0@1024–M3` GPU ablation table in `README.md` (`runs/ablation_holdout/`) was produced with **`guard_version = 0.1.0`** (`v0.1.0` / `v0.1.1`). Subsequent guard hardenings (`guard_version = 0.1.1` in `v0.1.2`, `guard_version = 0.2.0` in `v0.2.0-dev`) were validated offline on unit/conformance tests and saved traces; GPU holdout ablation has not yet been re-run.
- **Dual risk metrics (`FAR` vs. `FDR`):** Reports expose both **False-Answer Rate (`FAR = n_false_answers / n_total`)** over all cases and **False Discovery Rate (`FDR = n_false_answers / n_answered`)** over answered cases, each with 95% Wilson CIs, alongside per-gate trigger/false-reject counts and `repair_regressions_by_final_status`.
- **`v0.2` roadmap:** Add a completely untouched external blind evaluation split (separate from `MedCalc-Bench-Verified`) to measure generalization without even metadata exposure.

## 2. Evaluation Modes & Safety Profiles

| Mode / Profile | Mechanism | Intended Role |
| :--- | :--- | :--- |
| **`M0@1024`** | Raw zero-shot free text (`max_tokens=1024`, `Answer: <number>` + fallback parser) | Unconstrained baseline |
| **`M1`** | GBNF-constrained JSON (`mode="eval"`), model's own `z_model_calculated_answer` | Structured self-math baseline |
| **`M2`** (*Safety-first*) | Turn 0 parameters through Gates 1–3 + Python calculator (`--max-repair-turns 0`); any red gate → `ABSTAIN` | Minimum False-Answer Rate (FAR) operating point |
| **`M3`** (*Coverage-oriented research mode*) | `M2` + live `Targeted Repair (K=2)` on Turn 0 rejections (`--max-repair-turns 2`) | Higher coverage with explicit `repair_transitions` & `repair_regressions_by_calculator` tracking |

- **Missing-criterion policy:** `paracelsus run` and `ParacelsusEngine` default to **`strict_clinical`** (fail-closed on missing critical criteria). `paracelsus eval` requires an explicit `--missing-policy` flag (`benchmark_zero_fill` is strictly opt-in for `MedCalc-Bench-Verified` parity and surfaces `result_completeness="zero_filled"`).

## 3. Known Limitations (`v0.1`)

1. **Residual FAR Localization:** Across all 4 evaluated models, residual False-Answer Rate in `M2`/`M3` concentrates in the 4 subjective/judgment-heavy score scales (`heart_score`, `cha2ds2_vasc`, `wells_dvt`, `wells_pe`), where clinical interpretation or omission (`not_mentioned`) cannot be resolved by verbatim quote matching alone.
2. **Heuristic Temporal Filtering:** `admission_baseline` blocks post-treatment/discharge markers (`at discharge`, `post-dialysis`, `after treatment`) only when an earlier numeric mention of the same analyte is detected in the note; notes with only a single post-treatment lab are not flagged as `temporal_mismatch`.
