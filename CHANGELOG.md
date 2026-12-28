# Changelog

All notable changes to `paracelsus-harness` are documented in this file.
Earlier release notes (`v0.4.0`–`v0.4.5`) are published on [GitHub Releases](https://github.com/razin-core/paracelsus-harness/releases).

## [0.4.6] - 2026-12-28

> **Versions:** `__version__ = "0.4.6"` · `GUARD_VERSION = "0.3.6"` · `CALCULATOR_VERSION = "0.1.0"` · `PROMPT_VERSION = "0.2.0"` (`prompts.py` SHA-256 unchanged) · `39` verified calculators.

### Guard Engine (`GUARD_VERSION = "0.3.6"`)

- **39-Calculator `default_value` Audit (PR #27):** Audited every parameter across all 39 registered calculators (`62` fields with `default_value is not None`). Removed all 3 unsafe silent `default_value="1"` defaults on `gcs` (`eye_opening`, `verbal_response`, `motor_response`), where `"1"` represents worst-case coma rather than clinical absence. Locked the remaining `59` structural zero-fill / clinical-absence defaults (`53` boolean criteria with `default_value=False` + `6` zero-point/normal `clinical_judgment` enum defaults on `child_pugh`, `heart_score`, `isth_dic`) via a registry invariant test (`tests/test_v046_gcs_and_defaults.py`).
- **Two-Layer `gcs.verbal_response` Intubation / Unassessable Guard (PR #27):**
  - *Layer 1 (`calculators/critical_care.py`):* Removed `default_value="1"` from all 3 GCS components and documented `status="absent"` / `status="not_mentioned"` (`value=null`) handling for intubated, ETT, tracheostomized, and untestable (`1T`, `V1T`, `NT`) patients.
  - *Layer 2 (`guards/grounding.py`, `engine.py`, `eval/gate_ablation.py`):* Added deterministic EN + UK/RU active-airway & unassessable verbal-response detection scoped strictly to `gcs.verbal_response`, with clause-scoped negation, history, and extubation exclusions (`re-intubated` still caught). Degrades unassessable verbal response cleanly to `PARTIAL [E+M+1, E+M+5]` (`[11.0, 15.0]` for `E4 M6`) with auditable `ClinicalFlag(flag_code="unassessable_airway_or_not_assessed")`, while preserving exact `ANSWERED` (`E4 V1 M6 = 11`, `E1 V1 M1 = 3`) for non-intubated mute/comatose and extubated patients.
- **Two-Layer Pending / Unperformed Diagnostic Test Guard (PR #28, PR #29):**
  - *Layer A (`guards/grounding.py`):* Under `strict_clinical`, `heart_score.ecg` and `heart_score.initial_troponin` marked `status="absent"` (`value=null`) no longer silently substitute 0-point `'Normal'` / `'<= normal limit'` defaults; they degrade to `PARTIAL` with `ClinicalFlag(flag_code="unperformed_or_absent_not_normal")` (`benchmark_zero_fill` and `child_pugh` explicit absence preserved).
  - *Layer B (`guards/grounding.py`):* Detects EN + UK/RU pending/unperformed test wording (`pending`, `not yet resulted`, `has not been performed`, `awaiting`, `ordered` without result, `очікується`, `ще не готовий`, `не виконувалась`, `в работе`, `не проводилась`) on `heart_score.ecg`, `heart_score.initial_troponin`, and `isth_dic.fibrin_marker_elevation`, degrading to `PARTIAL` with `ClinicalFlag(flag_code="pending_or_unperformed")` while preserving `ANSWERED` on explicit normal findings.
  - *Prompt Stability (PR #29):* Reverted `heart_score.ecg` and `heart_score.initial_troponin` field `description` strings back to the validated `v4` wording (avoiding 4B `not_mentioned` status-collapse) while retaining deterministic Layers A+B and adding a schema invariant test.

### Evaluation Tooling & Metrics

- **Dynamic Provenance Comparison (PR #26):** `scripts/run_llama_eval_pipeline.py` builds `provenance_comparison` and `provenance_disclaimer` dynamically from the baseline `run_manifest.json` (removing the hardcoded `UD-Q4_K_XL` disclaimer).
- **Safety-Aware McNemar Modes & `PARTIAL` Bounds Summary (PR #26, PR #28):** Extended `compute_mcnemar_test(..., mode=...)` with `strict_accuracy` (default), `unanswerable_abstain` (strictly scoped to `is_unanswerable == True`, returning `n_paired=0, p_value=1.0` on pure-answerable suites), `non_false_answer`, and `clinical_utility`, plus `partial_bounds_cover_truth()` and `compute_partial_bounds_summary()` in `paracelsus_harness/eval/metrics.py`.
- **Smoke Trace Persistence (PR #26):** `scripts/run_post033_smoke.py` persists `raw_turns` per case for deterministic offline `ReplayAdapter` verification.

### Validation Summary

- **Offline Unit & Static Checks:** `1004 passed, 1 skipped` (`uv run pytest`), `ruff` 0 errors, `mypy` 0 issues (47 files), `paracelsus doctor` (`0.4.6` / `0.3.6` / `39`), `3/3` CI PASS.
- **`576`-Trace Deterministic Replay Gate (`0.3.6`):**
  - `288` `v4` (`Q8_0`) traces: `0 / 288` diffs vs `0.3.5`, **`FAR = 0.00%`**, **`FDR = 0.00%`**, **`139 / 139 = 100.0%`** selective accuracy, `PARTIAL` bounds coverage `71 / 89` (`79.78%`), Effective Clinical Utility `233 / 288` (`80.90%`).
  - `288` `v0.4.0` (`Q8_0`) traces: `2 / 288` deterministic guard wins (`synth_bsa_no_weight_03`, pediatric `holdout_122`), `0` regressions, scoped `unanswerable_abstain` on `n = 24` (`b = 0, c = 1, p = 1.0`).
- **Live `Q8_0` Verification ([docs/eval_v0.4.6_live_smoke_q8_0.md](docs/eval_v0.4.6_live_smoke_q8_0.md)):**
  - Canonical 18-case Post-`v0.3.3` Live Smoke: **`18 / 18 = 100.0%`** (up from `17 / 18` in `v0.4.5`), `0` `invalid_json`, **`0 / 18` replay diffs**, `post033_v043_gcs_intubated_partial_07` passed on Turn 0 (`PARTIAL [11.0, 15.0]`).
  - 5-case `heart_score` pre-release check (after PR #29): `3 / 3` real holdout `PARTIAL` parity restored, exact `PARTIAL [3.0, 7.0]` on `live_v046_heart_pending_01`, `0` false-positive guard triggers on normal `ecg`/`initial_troponin`, **`0 / 5` replay diffs**.

## [0.4.5] - 2026-12-24

See [GitHub Release `v0.4.5`](https://github.com/razin-core/paracelsus-harness/releases/tag/v0.4.5) and [docs/eval_v0.4.5_live_q8_0.md](docs/eval_v0.4.5_live_q8_0.md).
