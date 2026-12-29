# Changelog

All notable changes to `paracelsus-harness` are documented in this file.
Earlier release notes (`v0.4.0`–`v0.4.5`) are published on [GitHub Releases](https://github.com/razin-core/paracelsus-harness/releases).

## [0.5.0] - 2026-12-29

> **Versions:** `__version__ = "0.5.0"` · `workbench = "0.5.0"` · `GUARD_VERSION = "0.3.6"` (unchanged) · `CALCULATOR_VERSION = "0.1.0"` · `PROMPT_VERSION = "0.2.0"` (`prompts.py` SHA-256 unchanged) · `39` verified calculators.

### Evidence Workbench: Multi-Calculator Bundles, Two-Plane Chat & Deterministic Export

- **UI `absent → present` Resume Fix & Turn-1 Repair Hint (PR #31):**
  - Added backend `effective_criterion_status` (`present` | `absent` | `not_mentioned`) to `CaseDetailResponse` and `ResumeResponse` in `paracelsus_harness/ui/server.py` computed strictly from accepted final state without mixing rejected Gate 1 turns, preserving extracted `absent` statuses across `[operator_resume]` turns.
  - Added `workbench/src/utils/criterionStatus.ts`, wired `VerificationPanel.tsx`, `EvidenceNoteViewer.tsx`, `App.tsx`, and `LiveModeWorkspace.tsx`, and removed the fail-open `"present"` fallback (unknown renders neutral `—` with `.crit-unknown`).
  - Closed the `v0.4.7` backlog item strictly in `paracelsus_harness/guards/grounding.py` (`0` bytes diff in `prompts.py`, `GUARD_VERSION = "0.3.6"` unchanged): clarified the Gate 1 violation message for `bool` fields with `status='present', value=false` to direct `status='absent', value=false` with the same verbatim `raw_quote` (without mentioning `not_mentioned`), covered by a 2-turn `live_v046_heart_normal_ctrl_02` regression test (both Turn-1 repair → `ANSWERED 3.0` and fail-closed repeat → `ABSTAIN`).
  - Added [docs/QUICKSTART_LOCAL_Q4.md](docs/QUICKSTART_LOCAL_Q4.md) for local 8–16 GB RAM consumer PCs (`UD-Q4_K_XL` / `Q4_K_M`, safe `--reasoning off --reasoning-budget 0` default, plus optional GPU `Deep Think` profile).
- **Multi-Calculator Bundle Orchestrator, Canonical Scalars, SSE, Export & Plane 2 API (PR #32):**
  - Hardened Plane 1 `OpenAICompatibleAdapter` (`paracelsus_harness/adapters/openai_compat.py`) to send `reasoning_budget_tokens: 0` and `thinking_budget_tokens: 0` alongside `chat_template_kwargs: {"enable_thinking": False}` strictly when `backend_profile == "llama_server"`, plus a defensive `reasoning_content` leak warning / fail-closed guard.
  - Added `paracelsus_harness/bundles.py`: preset clinical bundles (`afib_anticoag`, `sepsis_icu`, `cardio_chest_pain`, `renal_electrolytes` — excluding `ckd_epi_2021_cr` from acute renal presets with an explicit steady-state clinical note), typed `CANONICAL_SCALAR_CONCEPTS` allowlist mapped by `(calculator_id, param_name)` (zero booleans, zero `clinical_judgment`, no serum/urine collision in `fena`), `0 ms` `cross_card_scalar_conflict` detector, `0 ms` follow-up checklist, synchronous `0 ms` `resume_bundle_with_operator_inputs()` enforcing explicit `{"value", "unit"}` for SI-safe Gate 2–3 conversion, and RAM-only `InMemoryBundleStore` (LRU `50`, TTL `2h`, zero PHI written to disk).
  - Added `paracelsus_harness/export.py` (`render_clinical_summary`, `0 ms` / `0 LLM`, `markdown` / `plain_text`, `EN`/`UK`/`RU`, SHA-256 quote redaction, strict opt-in Plane 2 warning isolation).
  - Added `paracelsus_harness/ui/commentary.py` and FastAPI routes `GET /api/bundles`, `POST /api/live/bundle/stream` (SSE with `request.is_disconnected()` cancellation and `X-Accel-Buffering: no`), `POST /api/bundle/resume`, `POST /api/export/summary`, and opt-in Plane 2 `POST /api/live/chat/commentary` (read-only frozen Plane 1 snapshot, capped 8-turn history, opt-in `deep_think` clamped `64..512`, SSRF-protected).
- **Workbench `Chat & Bundles` Two-Plane UI & Print-to-PDF (PR #33):**
  - Added topbar **`Chat & Bundles`** mode (`ChatBundleWorkspace.tsx`), **`ExportSummaryModal.tsx`** (native `<dialog closedby="any">` + Safari fallback, Copy / `.md` / Redact / `Print / PDF` via clean A4 `@media print` CSS), opt-in Plane 2 **`Deep Think (≤ 256 tok · GPU)`** toggle + collapsible native `<details>` thought accordion, and full `EN`/`UK`/`RU` translations.
- **Pre-Release Hardening & Commentary Token Budget (PR #34, PR #35, PR #36):**
  - Synchronized version `0.5.0` across Python package metadata, `CITATION.cff`, and `workbench/package.json` (`GUARD_VERSION = "0.3.6"` unchanged).
  - Replaced literal model-specific close tags in `reasoning_budget_message` with tag-free `"\nEnough analysis. Provide the concise answer now.\n"`, added `resolve_unit_conversion()` validation (`HTTP 422` on incompatible units) and cross-card SI/US scalar normalization in `bundles.py`, added `resolve_backend_profile()` auto-gating (loopback → `llama_server`, remote HTTPS → `openai_strict`), enforced an `8000`-char Plane 2 history cap, and added `streamingMsgId` race protection in `ChatBundleWorkspace.tsx` (PR #35).
  - Fixed Plane 2 `Deep Think` token budgeting in `paracelsus_harness/ui/commentary.py`: when `deep_think=True` on `llama_server` (`eff_budget > 0`), `max_tokens` now adds `+ eff_budget` with a hard ceiling of `1024` (`512 + 256 = 768`, leaving full content headroom after reasoning tokens) while keeping `512` when `deep_think=False` (PR #36).

### Validation Summary

- **Offline Unit, Static & Build Checks:** `pytest` (`1013 passed, 1 deselected` `litert_live` marker), `ruff check .`, `mypy paracelsus_harness` (`50` files), `workbench npm run build`, `paracelsus doctor` (`0.5.0` / `0.3.6` / `39`), `run_llama_eval_pipeline.py --dry-run` — **100% PASS**.
- **Live Browser QA (`chrome-devtools`, `1440×900` Desktop & `390×844` Mobile):** `0` console errors/warnings, `16/16` HTTP `200`, `0` horizontal overflow, verified `Renal & Electrolytes` clinical note and `ExportSummaryModal` normal + redacted modes.
- **`576`-Trace Deterministic Replay Gate (`GUARD_VERSION = "0.3.6"`):**
  - `288` `v4` (`Q8_0`) traces (`runs/v0.4.5_stage3/e4b_q8_0/`): `0 / 288` diffs, **`FAR = 0.00%`**, **`FDR = 0.00%`**, **`139 / 139 = 100.0%`** selective accuracy (`139 / 264 ANSWERED`).
  - `288` `v0.4.0` (`Q8_0`) traces (`runs/v0.4.0_stage3/e4b_raw/`): `0` regressions, **`FAR = 0.00%`**, **`139 / 140`** selective accuracy (`1` legacy answerable miss `holdout_545`, **`FDR = 1 / 140 = 0.71%`**).
- **Live Two-Plane GPU Verification (`medgemma-2-E4B-it-Q8_0.gguf`, `gguf_sha256 = 6078dded...2c4c7f2`, `llama-server 1.2.0-dev commit 6a1e889 --jinja --reasoning-budget -1 -ctk q8_0 -ctv q8_0`, Colab `T4 High-RAM` `sm_75`, `0 / 2` Plane 1 `ReplayAdapter` diffs):**
  - **Check 1 (`post033_v043_gcs_intubated_partial_07`, Plane 1):** per-request `reasoning_budget_tokens: 0` + `thinking_budget_tokens: 0` overrode server `--reasoning-budget -1` → `reasoning_content_len == 0`, `finish_reason == "stop"`, `162` tokens (`36.4 tok/s`), `PARTIAL [11.0, 15.0]` on Turn 0 (`PASS_WITH_FLAGS`).
  - **Check 2 (`live_v046_heart_normal_ctrl_02`, Plane 1):** `ANSWERED 3.0` (`2` turns, `reasoning_content_len == [0, 0]`, `0` FP on `ecg="Normal"` and `initial_troponin="<= normal limit"`). *Note:* in this live run `Q8_0` already emitted `status="absent", value=false` on Turn 0 (Turn 1 repaired `hypercholesterolemia:quote_not_found`); the PR #31 Turn-1 boolean-negation repair hint is verified by the 2-turn offline regression test (`ANSWERED 3.0` + fail-closed `ABSTAIN` control).
  - **Check 3a / 3b (Plane 2 `Deep Think 256` vs `deep_think=False`):** tag-free `reasoning_budget_message` cleanly separated `reasoning_content` (`947` chars) and `content` (`1128` chars) with **`0` leaked tags** and byte-identical `InMemoryBundleStore`; with `deep_think=False`, `reasoning_content_len == 0` and `finish_reason == "stop"`. Empirically validated the need for strict Two-Plane isolation: in free-form Plane 2 prose the model hallucinated `"The current GCS is 10 (4+6+0)"` (invalid since verbal minimum is `1`), while Plane 1 preserved deterministic `PARTIAL [11.0, 15.0]`. Check 3a's `finish_reason="length"` under `max_tokens=512` is resolved in PR #36 by adding `+ eff_budget` (capped at `1024`).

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
