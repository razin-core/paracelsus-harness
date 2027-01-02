# Changelog

All notable changes to `paracelsus-harness` are documented in this file.
Earlier release notes (`v0.4.0`–`v0.4.5`) are published on [GitHub Releases](https://github.com/razin-core/paracelsus-harness/releases).

## [0.6.1] - 2027-01-02

> **Versions:** `__version__ = "0.6.1"` · `workbench = "0.6.1"` · `GUARD_VERSION = "0.4.1"` · `CALCULATOR_VERSION = "0.1.0"` · `PROMPT_VERSION = "0.2.0"` (`prompts.py` & `engine_output.schema.json` `0` bytes diff) · `42` verified calculators · `DERIVATION_RULES_SHA256 = 9722d5b0...`.

### Guard Engine `GUARD_VERSION = "0.4.1"` & Tabular EHR/MIS Guard (PR #57 `ced15b0`, PR #58 `3c8c87e`, PR #59 `54284f7`)

- **ANC Bands Negation & `paco2` Cleanup:** Added `_has_affirmative_bands_mention()` in `paracelsus_harness/guards/physiology.py` so negated and explicit `0%` bands mentions (`No bands`, `0% bands`, `п/я 0%`, `без палочкоядерных`, `паличкоядерних не виявлено`) unlock `ANSWERED` instead of false `ABSTAIN (missing_bands)`, while positive unextracted bands mentions remain fail-closed; removed duplicate `pco2` anchor compilation in `paracelsus_harness/calculators/critical_care.py`.
- **Deterministic Tabular EHR/MIS Guard (`paracelsus_harness/guards/tabular.py`):** New pure-stdlib parser supporting pipe (`|`), tab (`\t`), and multi-row aligned whitespace (`>= 2` spaces across `2+` rows; `0` false positives on prose with double spaces). Masks reference-range columns strictly by explicit reference header (`col_idx > 0`, preserving true `col_index` across blank columns) or range/inequality syntax, rejects Gate 1 hallucinations pulled from reference cells (`non_patient_target_value`), enforces row-scoped anchor boundaries (`min_left_pos`), and applies compartment/context filters (`Na сыворотки` vs `Na мочи`, `BMP` vs `ABG HCO3`, Cyrillic birth-weight rows `при рождении` / `при народженні` / `новорожден*`), while strictly preserving `multi_value_conflict` on 2-date longitudinal lab tables.

### Optional `paracelsus-mcp` (`[mcp]` Extra, `mcp>=2.0,<3.0`, PR #58 `3c8c87e`, PR #59 `54284f7`)

- **Optional Packaging & Lazy CLI:** Added optional extra `mcp = ["mcp>=2.0,<3.0"]` (`mcp==2.4.1`, official `MCPServer`; core dependencies remain strictly `pydantic`, `httpx`, `typer`) and `paracelsus mcp` CLI (`stdio` JSON-RPC transport, clean `ImportError` guidance when `[mcp]` is not installed).
- **7 Strictly Scoped MCP Tools over Frozen `EngineOutput` (`answer_bounds`):**
  - **Mode A (`verify_extraction`):** Zero-LLM Verification Firewall (`< 6 ms`, 100% stateless), rejecting bare numbers without verbatim `raw_quote` spans and returning `verdict_sha256`, `answer_bounds`, `decision_sensitive_fields`, and `repair_feedback`.
  - **Mode B (`verify_and_calculate`, `run_bundle`):** Server-configured local backend (`llama-server` / `LiteRT-LM`) reusing a single adapter per bundle, server-level locked `LiteRTAdapter` cache, real configured `model_id` propagation, `litert_lm` compatibility profile (`include_max_length=False`, `max_tokens=1024`), and fail-fast `ToolError` on unknown keys in Mode A `extracted_parameters_by_calculator`.
  - **Discovery & Audit (`suggest_calculators`, `list_calculators`, `get_calculator_spec`, `explain_result`):** Exact `build_extraction_schema(slug, mode="run")` JSON Schema + explicit `Patm = 760.0 mmHg` sea-level assumption for `a_a_gradient`, and `0` LLM deterministic `explain_result` with fail-closed `expected_verdict_sha256` verification.
- **Security & Privacy:** Zero exposure of `operator_inputs`, `resume*`, `simulate*`, or backend endpoint/path arguments in MCP tool schemas (anti-SSRF loopback-only default, anti-traversal `.litertlm` validation), plus `PARACELSUS_MCP_REDACT_LOG=1` metadata-only `stderr` logging (`0` PHI). Added [docs/QUICKSTART_MCP.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/QUICKSTART_MCP.md) and published `/mcp/` on GitHub Pages.

### Deterministic `SharedEntityCache` & UI Decision-Sensitivity Sorting (PR #59 `54284f7`, PR #60 `f9f9c8b`)

- **`SharedEntityCache` (Strict Q2 Full-Hit Invariant):** Added `CachedScalarEntity` and `SharedEntityCache` in `paracelsus_harness/bundles.py`, wired into `/api/live/bundle/stream` (additive `cache_reused` in SSE `card_completed` and `bundle_completed.cards`) and MCP Mode B `run_bundle` (`cache_reused_calculators`). Full-hit `0` LLM fast-path (`< 2 ms`, full Gate 1–3 replay via `ReplayAdapter` with automatic live fallback) triggers strictly when 100% of all `spec.fields` (including optional `allow_not_mentioned=True` fields) are verified and non-conflicting in cache (`apri`, `a_a_gradient`, `anc`, `meld_3_0`, `sirs`, `heart_score`, confounded scalars, and cross-card conflicts never fast-path).
- **UI Sensitivity-Sorting:** Added `is_decision_sensitive` and `threshold_crossing_calculators` to `FollowUpChecklistItem` (`build_bundle_follow_up`), propagated `decision_sensitive_fields` into `CaseDetailResponse`/`ResumeResponse`, and pinned threshold-critical missing fields first in `PartialResumeDrawer.tsx` & `WorkspaceResumeDrawer.tsx` with localized `data-testid="threshold-critical-badge"` (`EN: Threshold-critical`, `UK: Змінює поріг`, `RU: Меняет порог`), hidden on invariant `PARTIAL` cards. Verified `9/9 PASS` via Chrome DevTools (`{360×800, 390×844, 1440×900}` × `{EN, UK, RU}`, `0px` overflow, `0` console/network errors).

### Frozen `0 CU` `Auto-Suggest` Router Benchmark — Arm A Baseline (PR #60 `f9f9c8b` + PR #61 refinements)

- **Frozen Benchmark (`data/eval/suggest_router_benchmark_v1.jsonl`):** `120` synthetic `EN`/`UK`/`RU` vignettes (`100` positive: `42 EN`, `29 UK`, `29 RU`; `20` negative: `7 EN`, `7 UK`, `6 RU`; `0` PHI, `0` overlap with MedCalc-Bench / `uk_ru_027o_holdout_v1.jsonl` / `post_v033_live_smoke.jsonl`) covering `42/42` calculators on both `EN` and Cyrillic, plus `16` paired clinical variants (zero formula-name leaks) across `8` registered confusable pairs (`qtc_bazett/qtc_fridericia`, `meld_na_2016/meld_3_0`, `ckd_epi_2021_cr/cockcroft_gault_crcl`, `pao2_fio2/a_a_gradient`, `wells_pe/wells_dvt`, `qsofa/sirs`, `anion_gap/albumin_corrected_anion_gap`, `bmi/bsa_mosteller`). Frozen SHA-256 `0e934e2540852f851e01881fb8a83dacc5fe544ef1bfb6b12fc137a5c04bfb0c` in `dataset_manifest.json`.
- **Honest Arm A Baseline (`scripts/run_suggest_benchmark.py`, `0` bytes diff in `ui/suggest.py`):** Full `120`-case run in `578.52 ms` (median `4.464 ms`, p95 `6.036 ms`): **Top-1 `85/100 (85.00%)`** (`EN 85.71%`, `UK 79.31%`, `RU 89.66%`), **Acceptable Top-1 `91/100 (91.00%)`**, **Top-3 `98/100 (98.00%)`**, **Top-5 / Top-8 `100/100 (100.00%)`** (`0` misses), **Auto-Select Precision `70/73 (95.89%)`** at `73.00%` coverage, **Paired-Variant Top-1 `11/16 (68.75%)`** / Top-3 `15/16 (93.75%)` / Peer Confusion `3/16 (18.75%)`, **Negative Auto-Select False Triggers `0/20 (0.00%)`** (Any-Suggestion `2/20 = 10.00%`).

### Validation Summary (`0.00 CU`)

- `uv run pytest`: `1340 passed, 1 skipped` · `ruff`: `0` · `mypy`: `0` (`55` files) · `workbench npm run build`: PASS · Chrome DevTools QA: `9/9 PASS` · `uvx twine check --strict`: PASSED (`0` warnings).
- `864`-trace archived live-model `ReplayAdapter` Regression Gate (`GUARD_VERSION = "0.4.1"`): `0` regressions (`v4` `139/139 = 100.00%`, `v0.4.0` `139/140 = 99.29%`, `e4b_sft_v3` `138/138 = 100.00%`, `FAR = 0.00%`).
- `120`-case frozen synthetic `UK/RU` `027/о` holdout (`--mode replay`, deterministic reference extraction): `UK 60/60`, `RU 60/60`, `TOTAL 120/120`, `FAR = 0.00%`, `FDR = 0.00%`, `PARTIAL Bounds 22/22 (100.00%)`.
- Frozen contract: `0` bytes diff in `paracelsus_harness/specs/engine_output.schema.json`, `paracelsus_harness/models.py`, and `paracelsus_harness/prompts.py`.

## [0.6.0] - 2027-01-02

> **Versions:** `__version__ = "0.6.0"` · `workbench = "0.6.0"` · `GUARD_VERSION = "0.4.0"` · `CALCULATOR_VERSION = "0.1.0"` · `PROMPT_VERSION = "0.2.0"` (`prompts.py` SHA-256 unchanged) · `42` verified calculators · `DERIVATION_RULES_SHA256 = 9722d5b0...`.

### Core Contract Freeze & Canonical Serialization (PR #52 `ff359d9` + PR #53–#55 refinements)

- **Closed Reason Enums & `qualitative_normal`:** Added closed `PartialReason` (`10` codes) and `AbstainReason` (`15` codes) enums on `EngineOutput` with mutual exclusion and full backward compatibility for legacy traces, plus fail-closed `qualitative_normal` handling on numeric fields (`EN`/`UK`/`RU`: `within normal limits`, `WNL`, `в норме`, `в межах норми`, `: N`) without midpoint substitution or `default_value` fallback (protected against false positives on numeric values annotated with `(норма)` and enum/boolean fields).
- **`decision_sensitive_fields` on `PARTIAL`:** Computed missing fields that can cross a clinical `DecisionThreshold` across all `14` scoring calculators (including sex-aware `CHA2DS2-VASc` and strict `Wells PE > 4.0`) inside the single `2^k` `answer_bounds` pass (`[]` for continuous formulas). Across the `v4` cohort (`93` `PARTIAL` outputs), `55` cases are proven invariant to clinical thresholds while `38` surface threshold-crossing missing fields.
- **Canonical Serialization & CI Schema Snapshot:** Added deterministic `EngineOutput.to_canonical_json(exclude_telemetry=...)` (excluding hardware timings and `cached_tokens` when `exclude_telemetry=True`), hardware-independent `verdict_sha256()`, and the frozen canonical (`sort_keys=True`) JSON Schema snapshot `paracelsus_harness/specs/engine_output.schema.json` enforced in CI (`tests/test_engine_output_schema_snapshot.py`).

### Functional Derivation DAG & `observed_vs_derived` Conflict Guard (PR #53 `d926c1b` + PR #54 `e806444`)

- **Acyclic Functional Derivation Engine (`paracelsus_harness/derivation.py`):** Added pure-functional `< 1 ms` `DerivationRule` registry with Kahn topological sorting, fail-closed cycle/unit/duplicate checks, and cryptographically pinned `DERIVATION_RULES_SHA256` (`9722d5b0adf0da7ad4d794124e6a0a54a78a7dfa88fe95c752bd0255bf8b33ca`) emitted in `ProvenanceMeta` and `paracelsus doctor`.
- **Six Clinical Rules & Explicit Prohibitions:** Implemented `weight + height -> bmi`, adult-only `bmi -> heart_score.obesity` (blocked on `confounded_by` or conflict), `sbp + dbp -> map`, strictly one-way `rr_interval -> heart_rate`, `GCS hi < 15 -> qsofa.altered_mentation` (only without intubation/active sedation), and interval-based `sirs -> bisap.sirs_criteria_met`, alongside explicit `PROHIBITED_DERIVATIONS` (`heart_rate -> rr_interval`, `respiratory_rate -> heart_rate`, `gcs -> curb_65.confusion`, `sbp > 160 -> has_bled.hypertension`).
- **Derived Provenance & `observed_vs_derived` Conflict Guard:** Extended `ParameterSource` with `"derived"` (`DerivedParameterProvenance` with `source_quotes` redacted under `--redact-traces`), added `ObservedVsDerivedConflict` with rounding tolerance (`max(0.2, 0.02 * abs(derived))`) and fail-closed blocking across formula and score cards, and wired pure-functional `apply_bundle_derivations()` into both `/api/live/bundle/stream` and `resume_bundle_with_operator_inputs()`.

### Guard Engine `GUARD_VERSION = "0.4.0"` — Conflicts, Panel Alignment, Confounders & Hygiene (PR #51 `3317826`, PR #54 `e806444`, PR #55 `4812b54`)

- **Hygiene, Anchor Linter & Android `8 GB` LMKD Guidance (`PR #51`):** Guarded `10^n/` prefixes (`10^3/uL`, `10⁹/л`) in `_alias_in_quote` against `1000×` scale errors, added static CI anchor linter (`tests/test_boolean_anchors_lint.py`), surfaced `boolean_anchors.json` (`5/5` specs) and low-RAM LiteRT GPU warnings (`PARACELSUS_LITERT_MAX_TOKENS=2048` on `<= 8.5 GB` RAM while preserving default `8192`) in `paracelsus doctor`, and neutralized `export.py` phrasing to `"not computed"`.
- **Canonical `multi_value_conflict` & `panel_alignment_ambiguous` (`PR #54`, `PR #55`):** Added post-Gate-2 canonical-unit duplicate/conflicting value detection with noise filters (reference ranges, therapeutic targets, foreign compartments, deltas, doses), explicit `TemporalMode` resolution (with narrowed `після`/`после` clinical-intervention matching), `risk_class_invariant` evaluation, DAG blocking, and structured operator resolution strictly via `(candidate_id, ResolutionReason)` (zero free-text PHI). Added narrow `panel_alignment_ambiguous` detection for mismatched `k != m` slash panels (`0` false positives on `BP`, `GCS`, dates, and fractions).
- **Declarative `confounded_by` & Opt-In `operator_only_subjective` (`PR #54`, `PR #55`):** Added declarative confounder flags (`fena`, `qtc_bazett` recommending `qtc_fridericia`, `bmi` with birth-history anti-FP, `winter_formula`; `ANSWERED` with warning flag by default, fail-closed `PARTIAL`/`ABSTAIN` under opt-in `strict_confounders=True`), opt-in `operator_only_subjective` (`5` subjective fields on `heart_score`/`wells_pe`/`wells_dvt`/`child_pugh`, excluding `gcs` and `centor_mcisaac`), and a `< 1 s` metamorphic + adversarial Conflict Guard test matrix.

### 3 New Calculators (`39 → 42`) & Frozen Synthetic `UK/RU` `027/о` Holdout (PR #55 `4812b54`)

- **New Calculators:**
  - **`meld_3_0`** (Kim et al. 2021 / OPTN: female `+1.33`, creatinine upper cap strictly `3.0 mg/dL` including dialysis/CVVHD, `Na [125, 137]`, `Alb [1.5, 3.5]`, integer `[6, 40]`, full SI `umol/L`/`g/L` support);
  - **`a_a_gradient`** (sea-level `Patm = 760 mmHg` default when atmospheric pressure is omitted, explicit `room air` / `кімнатне повітря` / `комнатный воздух` = `21%`, strict Gate 1/2 rejection of `FiO2` inference from O₂ flow rates `L/min`/`л/мин`/`л/хв`);
  - **`anc`** (`10^9/L`, `segmented% + bands%` or `total_neutrophils%`, fail-closed `missing_bands` when `bands`/`п/я`/`паличкоядерні` appear without `bands_percent`, Gate 3 `seg% + bands% > 100%` rejection, neutropenia thresholds `< 1.5 / < 1.0 / < 0.5`).
- **Frozen Synthetic `UK/RU` `027/о` Holdout:** Added `data/eval/uk_ru_027o_holdout_v1.jsonl` (`60 UK` + `60 RU` = `120` synthetic discharge notes, `0` PHI, SHA-256 `91307f50649fd8e2119da0ab11ea4eb5cec5f355e787253bd4650bb370b3fa86` frozen in `dataset_manifest.json`) and runner `scripts/run_uk_ru_holdout.py` (`--mode replay` / `--mode live`).

### Docs Site, Android Termux Updates & Dynamic CI Verification (PR #49 `1564d42`, PR #50 `e0481a2`, PR #51 `3317826`, PR #56)

- Added static GitHub Pages documentation site (`scripts/build_docs_site.py`, Schema.org JSON-LD, `sitemap.xml`, `llms.txt`) verified by dynamic contract tests (`tests/test_docs_site_build.py`, `42` calculators).
- Updated `docs/QUICKSTART_ANDROID_TERMUX.md` (`PARACELSUS_LITERT_MAX_TOKENS=2048` for `8 GB` Android + Adreno OpenCL, `v0.5.4` benchmarks, safe upgrade instructions) and switched `.github/workflows/ci.yml` + `.github/workflows/publish.yml` isolated smoke checks to dynamic `EXPECTED_CALCULATORS`.

### Validation Summary (`0.00 CU`)

- **Offline Unit, Static, Build & Packaging Checks:** `pytest` (`1303 passed, 1 skipped`), `ruff check .` (`0` errors), `mypy paracelsus_harness` (`0` issues across `52` files), `workbench npm run build` (`paracelsus-workbench@0.6.0`, `0` `package.json` leaks), `paracelsus doctor` (`0.6.0` / `0.4.0` / `42`, `5/5` specs), `run_llama_eval_pipeline.py --dry-run` PASS, `uvx twine check --strict` (`PASSED`, `0` warnings).
- **`864`-Trace Live-Model `ReplayAdapter` Gate (`GUARD_VERSION = "0.4.0"`):**
  - `288` `v4` (`e4b_q8_0`) traces (`runs/v0.4.5_stage3/e4b_q8_0/`): **`0` regressions**, **`139 / 139 = 100.00%`** selective accuracy, **`FAR = 0.00%`**, **`FDR = 0.00%`**, `confounded_by = 1` (`holdout_92` pregnancy).
  - `288` `v0.4.0` (`e4b_raw`) traces (`runs/v0.4.0_stage3/e4b_raw/`): **`0` regressions**, **`139 / 140 = 99.29%`** selective accuracy, **`FAR = 0.00%`**, **`FDR = 0.71%`**.
  - `288` `v0.4.0` (`e4b_sft_v3`) traces (`runs/v0.4.0_stage3/e4b_sft_v3/`): improved from `138 / 139 (FDR 0.72%)` to **`138 / 138 = 100.00%`** selective accuracy, **`FAR = 0.00%`**, **`FDR = 0.00%`** (intercepted discordant ABG bicarbonate on `holdout_529` via `multi_value_conflict`).
- **Deterministic `--mode replay` Verification on Synthetic `UK/RU` `027/о` Holdout (`reference_extraction`, not a live LLM benchmark):** **`UK 60/60`**, **`RU 60/60`**, **`TOTAL 120/120`**, selective accuracy `70 / 70 (100.00%)`, `FAR = 0 / 28 (0.00%)`, `FDR = 0 / 70 (0.00%)`, `PARTIAL` bounds coverage `22 / 22 (100.00%)`, `confounded_by = 6`.

## [0.5.4] - 2026-12-31

> **Versions:** `__version__ = "0.5.4"` · `workbench = "0.5.4"` · `GUARD_VERSION = "0.3.8"` · `CALCULATOR_VERSION = "0.1.0"` · `PROMPT_VERSION = "0.2.0"` (`prompts.py` SHA-256 unchanged) · `39` verified calculators.

### Red-Team Guard Hardening (`GUARD_VERSION = "0.3.8"`, PR #46 `c781e5f3` + PR #47 guard tail `e1144e68`)

Resolved 24 empirically reproduced defects discovered during deterministic red-team fuzzing (`462` probes + RU/UK `форма № 027/о` and EN ICU/H&P templates):

- **P0 Safety & Correctness (`5`):** Added strict word boundaries for `муж`/`чоловік` against pediatric bypass (`physiology.py`); aligned `has_unfillable_fields` parity in `resume_with_operator_inputs` under `benchmark_zero_fill` (`engine.py`); hardened `left_sentence_window`/`right_sentence_window` for decimal dots (`0.9`) and medical abbreviations (`мм рт. ст.`, `y.o.`) without merging adjacent sentences (`negation.py`); added Cyrillic airway/intubation terms (`ШВЛ`, `ИВЛ`, `ЭТТ`, `ЕТТ`) for `gcs.verbal_response` with NIV (`НИВЛ`/`НІВЛ`) and extubation exclusions (`grounding.py`); enforced strict `не`-prefixed pending/unperformed RU/UK test guards (`heart_score`) and Cyrillic `Уреа` conversion safety (`2.14×` mass-unit guard for `mg/dL`, `1:1` for `mmol/L`).
- **P1 Grounding, Units & Multilingual Hardening (`14`):** Applied systematic Cyrillic stemming across all `49` fields in `boolean_anchors.json` with per-token `*` expansion, `ё -> е` normalization, and an automated contract guard test; normalized superscript/caret powers (`10⁹`, `10¹²`, `10³`, `10*9`) prior to NFKC alongside CIS cell-count units (`тыс/мкл`, `тис/мкл`, `k` for `platelets`/`wbc`) and additive space-separated thousands parsing without altering `NUMBER_RE`; added RU/UK post-negations and `(-)` with anti-FP lookaheads (`отрицательная динамика`, `зубец T`); aligned EN/UK/RU normal antonyms (`curb_65`, `qsofa`, `bisap`, `heart_score.smoking`) with negated-antonym, `A&Ox1`/`A&Ox2`, and GCS-drop protections; excluded Ukrainian homographs (`мати`, `брати`, `матеріал`), `з дитинства`, RU/UK contrastive clauses, `FENa` `мочи`, RU/UK weight-delta/birth-weight/dose-per-kg traps, infant age (`Пацієнт 8 міс.`), bounded 3-decimal comma parsing (`0,875`/`1,125` without `1000×` `150,000 /uL` confusion), em/en-dash (`—`/`–`) normalization, and `ЧДД`/`t°` anchors.
- **Single-Unit Vital Exemption & PR #46 Tail (`grounding.py`, `units.json`, `nephrology.py`):** Added a narrow 3-condition exemption for unitless single-unit vitals (`sbp`, `dbp`, `heart_rate`, `respiratory_rate`) hardened against conflicting right-context units (`L/min`, `л/хв`, `mmHg`, `bpm`, `mL/kg`, `kPa`), fixed the left letter boundary on leading-slash aliases in `_alias_in_quote` (`L/min`, `л/хв`, `K/uL`), added `"per minute"`/`"per min"` aliases in `units.json`, and added the OCR `ci-` anchor for `chloride` with anti-FP coverage for Cardiac Index (`CI 2.5 L/min/m2`) and `CI-AKI`.
- **P1-13 & P2 Bundle / Suggest Polish (`6`):** Protected already-`ANSWERED` `qtc_*` cards (`rr_interval`/`heart_rate` alternatives) and optional `allow_not_mentioned=True` fields, added `qt_interval`/`rr_interval` to `CANONICAL_SCALAR_CONCEPTS`, filtered `ft_in` and `v.related_fields` in `bundles.py`, fixed date/GCS/hour/year and abbreviation heuristics in `ui/suggest.py`, and locally scoped mixed RU/UK age parsing.

### `LiteRT-LM` Cold-Start (`-38.86 s`), Per-Turn SSE Progress & CI/Version Hygiene (PR #47, `e1144e68`)

- **Interactive `LiteRT-LM` Cold-Start Optimization (`ui/server.py`, `export.py`):** `_LiteRTAdapterCache` now defaults to `compute_sha256=False` (overrideable via `PARACELSUS_UI_COMPUTE_MODEL_SHA256=1/true/yes/on`; CLI/eval `LiteRTAdapter` preserves `compute_sha256=True`), eliminating the `38.86 s` blocking SHA-256 hash over `4.4 GB` `.litertlm` archives (`0.44 s` warm init) while logging `size_bytes`/`mtime_ns` strictly to server logs, keeping `ProvenanceMeta.gguf_sha256 = None`, and rendering `skipped (interactive)` cleanly in `export.py`.
- **Thread-Safe Per-Turn SSE Progress (`engine.py`, `ui/server.py`, `workbench/`):** Added optional keyword-only `on_turn_progress` callback to `ParacelsusEngine.run_case()` (safe `try/except`, strictly 5 metadata keys with zero raw text/PHI), thread-safe `loop.call_soon_threadsafe` + `asyncio.Queue` emission of additive `event: turn_progress` in `/api/live/bundle/stream`, typed `onTurnProgress` in `workbench/src/api/client.ts`, and a localized live `Turn 0 (extracting)` / `Repair 1/2 (N violations)` badge (`EN`/`UK`/`RU`, ephemeral — reset on completion/abort and excluded from `sessionStorage`).
- **Version Consistency & Static Asset Smoke (`tests/`, `workbench/vite.config.ts`, `.github/workflows/`):** Replaced hardcoded version literals across 6 historical tests with a unified 4-way contract test (`tests/test_version_consistency.py`), injected `__PARACELSUS_UI_VERSION__` and `__PARACELSUS_GUARD_VERSION__` via Vite `define` without bundling `package.json`, and extended `package-smoke` in `ci.yml` and `publish.yml` to verify `GET /assets/*.js` and `/assets/*.css == 200` with non-empty bodies.

### Validation Summary

- **Offline Unit, Static, Build & Packaging Checks:** `pytest` (`1174 passed, 1 skipped`), `ruff check .` (`0` errors), `mypy paracelsus_harness` (`0` issues across `50` files), `workbench npm run build` (`paracelsus-workbench@0.5.4`, `0` `package.json` leaks), `paracelsus doctor` (`0.5.4` / `0.3.8` / `39`), `run_llama_eval_pipeline.py --dry-run` PASS, `uvx twine check --strict` (`PASSED`, `0` warnings).
- **Chrome DevTools Live QA (`360×800`, `390×844`, `1440×900` × `EN`/`UK`/`RU`):** `9/9 PASS`, `0px` horizontal overflow with active `turn-progress-badge` (`Turn 0` → `Repair 1/2`), `brand-badge` version parity, and clean ephemeral reset.
- **`864`-Trace Deterministic Replay Gate (`GUARD_VERSION = "0.3.8"`, `0 CU`):**
  - `288` `v4` (`Q8_0`) traces (`runs/v0.4.5_stage3/e4b_q8_0/`): **`0` regressions**, **`139 / 139 = 100.00%`** selective accuracy, **`FAR = 0.00%`**, **`FDR = 0.00%`**, **`+3`** deterministic `ABSTAIN → PARTIAL` wins (`holdout_133/134/140`).
  - `288` `v0.4.0` (`Q8_0`) traces (`runs/v0.4.0_stage3/e4b_raw/`): **`0` regressions**, **`139 / 140 = 99.29%`** selective accuracy, **`FAR = 0.00%`**, **`FDR = 0.71%`**.
  - `288` `v0.4.0` (`e4b_sft_v3`) traces (`runs/v0.4.0_stage3/e4b_sft_v3/`): **`0` regressions**, **`138 / 139 = 99.28%`** selective accuracy, **`FAR = 0.00%`**, **`FDR = 0.72%`**.

## [0.5.3] - 2026-12-30

> **Versions:** `__version__ = "0.5.3"` · `workbench = "0.5.3"` · `GUARD_VERSION = "0.3.7"` (unchanged) · `CALCULATOR_VERSION = "0.1.0"` · `PROMPT_VERSION = "0.2.0"` (`prompts.py` SHA-256 unchanged) · `39` verified calculators.

### Android Termux Field Guide (PR #43, `2311784`)

- **Offline Android Quickstart (`docs/QUICKSTART_ANDROID_TERMUX.md`, `README.md`):** Added a reproducible native Bionic Termux (`arm64-v8a`, without `proot-distro`) guide covering honest hardware boundaries (`8 GB` Unified RAM minimum for `medgemma-2-e4b-it.litertlm`), Qualcomm Snapdragon / Adreno OpenCL (`$PREFIX/etc/OpenCL/vendors/adreno.icd` + mandatory `unset LD_LIBRARY_PATH`) vs. portable CPU XNNPACK on ARM Mali / MediaTek Dimensity / Samsung Exynos / Google Tensor, Python 3.14 / PyO3 build flags (`ANDROID_API_LEVEL=24`, `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`), `HF_HUB_DISABLE_XET=1` against the Android `rustls-platform-verifier` panic, loopback-only `start-paracelsus.sh` (`--host 127.0.0.1 --port 8787`, `PARACELSUS_HTTP_TIMEOUT_SEC=300`, `termux-wake-lock` + `trap`, Split Screen LMKD survival), and verified Adreno 710 field benchmarks (`33.28s` OpenCL GPU vs. `120.85s` CPU XNNPACK = `3.6×` speedup).

### `LiteRT-LM` Memory, KV-Cache Control & CLI Parity (PR #44, `96370e50`)

- **Configurable KV-Cache Budget (`PARACELSUS_LITERT_MAX_TOKENS`):** Added `resolve_litert_max_num_tokens(override)` in `paracelsus_harness/adapters/litert_lm.py` (default `8192`, clamped to `[2048, 16384]`, safe fallback to `8192` on invalid/non-finite env values; explicit per-request `litert_max_num_tokens` validated with `HTTP 422` outside `[2048, 16384]`) and exposed `litert_default_max_num_tokens` in `/api/doctor` (`/api/health`) and `/api/live/status`.
- **Safe `max_entries=1` Eviction (`paracelsus_harness/ui/server.py`):** Keyed `_LiteRTAdapterCache` by `(model_path, device, effective_max_num_tokens)` in `OrderedDict` with `max_entries=1` (overrideable via `PARACELSUS_LITERT_CACHE_SIZE`). Eviction acquires `old_entry.engine_lock` with `timeout=2.0s` — returning `HTTP 409 Conflict` (`code: "engine_busy"`) / SSE `bundle_error` without closing an active `Engine` if busy, and executing `entry.closed = True`, `adapter.close()`, `del`, and `gc.collect()` strictly before allocating the next `Engine`.
- **Zero Ping-Pong Plane 1/2 Sharing, Dynamic Plane 2 Budgets & CLI Parity (`bundles.py`, `commentary.py`, `server.py`):** Propagated `litert_max_num_tokens` through Plane 1 (`LiveRunRequest`, `BundleStreamRequest`, `BundleRunRecord`) and Plane 2 (`CommentaryRequest`) so both planes share one cached `Engine` without reloads; added `resolve_litert_commentary_limits()` (`<= 2048` → `1200 chars / 384 tok`, `<= 4096` → `3500 / 512`, `> 4096` → `6000 / 768`); aligned `ui/server.py` with the `litert_lm` compatibility profile (`include_max_length=False`, `max_tokens=1024`).

### Mobile Workbench UI Fixes & State Persistence (PR #44, `96370e50`)

- **Mobile Layout & Contrast Fixes (`FormulaGatesModal.tsx`, `workbench.css`):** Replaced the nonexistent `--bg-panel` token with `--bg-surface` + `color-scheme: light`, updated `.gate-status-pass/fail/runtime` and `.pill-runtime` to WCAG AA light-theme tokens, switched modal tabs to `.segmented-toggle-3` (single-row `Formula | Dispatch | Gates 1–3`), and hardened `ABSTAIN` card wrapping (`minmax(0, 1fr)`, `min-width: 0`, `overflow-wrap: anywhere` → `0px` horizontal overflow on `360px`, `390px`, `1440px`).
- **Discrete KV-Cache Selector (`SettingsPopover.tsx`, `i18n.tsx`):** Added `Auto (<default>) | 2048 (Low RAM) | 4096 | 8192` segmented control for `LiteRT-LM` (default `Auto`, omitting `litert_max_num_tokens` when `Auto` is selected) with `EN`/`UK`/`RU` model-reload hints.
- **Versioned UI State Persistence (`workbench/src/utils/storage.ts`, `App.tsx`, `ChatBundleWorkspace.tsx`):** Persisted non-secret settings allowlist in `localStorage` (`paracelsus.settings.v1`) with priority over auto-detection and active workspace session in `sessionStorage` (`paracelsus.workspace.v1`) with fail-closed `perCalcBoolDrafts` boolean sanitization, ephemeral stream-flag reset on reload, active-stream-only `beforeunload`, `overscroll-behavior-y: contain`, `New Case` session reset button, and non-destructive `404` session-expired recovery (with automatic `Copy MD` fallback to `case_outputs`).

### Validation Summary

- **Offline Unit, Static, Build & Packaging Checks:** `pytest` (`1028 passed, 1 deselected` `litert_live` marker), `ruff check .` (`0` errors), `mypy paracelsus_harness` (`0` issues across `50` files), `workbench npm run build` (`paracelsus-workbench@0.5.3`), `paracelsus doctor` (`0.5.3` / `0.3.7` / `39`), `run_llama_eval_pipeline.py --dry-run` PASS, `uvx twine check --strict` (`PASSED`, `0` warnings).
- **Chrome DevTools Live QA (`360×800`, `390×844`, `1440×900`):** Verified `0px` horizontal overflow, light `FormulaGatesModal` contrast, 3-tab single row, `overscroll-behavior-y: contain`, `page.reload()` settings + workspace persistence, fail-closed `perCalcBoolDrafts` sanitization, `404` card preservation, and `New Case` clear.
- **`576`-Trace Deterministic Replay Gate (`GUARD_VERSION = "0.3.7"`):**
  - `288` `v4` (`Q8_0`) traces (`runs/v0.4.5_stage3/e4b_q8_0/`): **`0 / 288` diffs**, **`FAR = 0.00%`**, **`FDR = 0.00%`**, **`139 / 139 = 100.0%`** selective accuracy.
  - `288` `v0.4.0` (`Q8_0`) traces (`runs/v0.4.0_stage3/e4b_raw/`): **`0` regressions**, **`FAR = 0.00%`**, **`139 / 140`** selective accuracy (`1` legacy answerable miss `holdout_545`, **`FDR = 1 / 140 = 0.71%`**).

## [0.5.2] - 2026-12-29

> **Versions:** `__version__ = "0.5.2"` · `workbench = "0.5.2"` · `GUARD_VERSION = "0.3.7"` (unchanged) · `CALCULATOR_VERSION = "0.1.0"` · `PROMPT_VERSION = "0.2.0"` (`prompts.py` SHA-256 unchanged) · `39` verified calculators.

### In-Process `LiteRT-LM` Plane 2 Commentary (PR #40, `7605ffd1`)

- **Thread-Safe `Engine` / `Conversation` Lifecycle:** Added per-engine `threading.Lock` (`_CachedLiteRTEntry.engine_lock`) shared across Plane 1 and Plane 2 in `_LiteRTAdapterCache` (`paracelsus_harness/ui/server.py`), single-thread `Conversation` ownership (`create_conversation`, `send_message_stream` / `send_message_async`, and `conv.close()` strictly on a dedicated worker thread; asyncio thread calls only `conv.cancel_process()` synchronized via `conv_ref_lock`), lock release strictly after `conv.close()`, and FastAPI `lifespan` shutdown calling `close_all()` under `engine_lock` before `engine.close()`.
- **Plane 2 `LiteRT-LM` Streaming & Guardrails (`commentary.py`, `server.py`, `bundles.py`):** Extended `CommentaryRequest` and `BundleRunRecord` with optional `backend`, `litert_model_path`, and `litert_device`, unified `.litertlm` path validation (`_resolve_and_validate_litert_model_path`, rejecting traversal/wrong extension/missing paths with `HTTP 400`), enforced conservative `4K` KV-cache limits (`MAX_LITERT_COMMENTARY_HISTORY_CHARS = 3500`, `MAX_LITERT_COMMENTARY_TOKENS = 512`), fail-safe `ThinkingConfig(enable_thinking=False, thinking_token_budget=0)` even when `deep_think=True`, `HTTP 409 Conflict` (`code: "engine_busy"`) after `2.0s` lock timeout, and `10s` SSE `: keepalive` during CPU prefill.
- **Workbench UI (`workbench/src/`):** Unlocked Plane 2 chat for `LiteRT-LM`, disabled only the `Deep Think` checkbox with localized (`EN`/`UK`/`RU`) guidance (`cbDeepThinkLitertHint`), and added localized `HTTP 409` (`cbPlane2EngineBusy`) handling.
- **Local ARM64 CPU Smoke (`medgemma-2-e4b-it.litertlm`, `litert-lm 0.21.0`, `0 CU`):** Verified `send_message_stream` yields incremental delta chunks (`12` chunks, `0` leaked tags, immutable `BundleRunRecord`), mid-stream `cancel_process()` → `conv.close()`, and follow-up turn recovery on the same `Engine` with zero C++ crash.

### PyPI Packaging, OIDC Publishing & Docs Polish (PR #41)

- **PEP 639 & Bundled UI Packaging (`pyproject.toml`, `.gitignore`, `server.py`):** Upgraded build system to `hatchling>=1.27` with PEP 639 `license = "Apache-2.0"` + `license-files = ["LICENSE"]`, PyPI `[project.urls]`, `keywords`, and `classifiers`. Added `[tool.hatch.build] artifacts = ["paracelsus_harness/ui/static/**"]` and clean `sdist` exclusions (no `node_modules/`/`runs/`, and `paracelsus_harness/ui/static/` stays gitignored so `pip install git+...` works without Node.js). Updated `paracelsus_harness/ui/server.py` with deterministic static lookup (`paracelsus_harness/ui/static` → `workbench/dist` → clean `HTTP 503` UI-missing fallback with `/api/doctor` and `/api/health` remaining `200 OK`).
- **CI Packaging Smoke & OIDC Trusted Publishing:** Added `package-smoke` job to `.github/workflows/ci.yml` (`npm run build` → `uv build` → archive audit → `uvx twine check --strict` → isolated wheel install smoke verifying `paracelsus doctor` + `GET / == 200` + `GET /api/doctor == 200`) and `.github/workflows/publish.yml` with least-privilege OIDC (`workflow_dispatch` → TestPyPI, `release: [published]` → PyPI).
- **PyPI-Safe `README.md` & `assets/banner.svg`:** Replaced the stale `v0.1.0` pill in `assets/banner.svg` with a timeless `GATE 1–3 · VERIFIED` pill, switched the README DOI badge from slow `zenodo.org` to fast `shields.io`, converted all relative links/images to absolute GitHub/raw URLs, and documented `pip install paracelsus-harness[ui,litert]`.

### Validation Summary

- **Offline Unit, Static & Packaging Checks:** `pytest` (`1024 passed, 1 deselected` `litert_live` marker), `ruff check .` (`0` errors), `mypy paracelsus_harness` (`0` issues across `50` files), `workbench npm run build` (`paracelsus-workbench@0.5.2`), `paracelsus doctor` (`0.5.2` / `0.3.7` / `39`), `uvx twine check --strict dist/*` (`PASSED`, `0` warnings), isolated wheel install smoke (`GET / == 200` + `GET /api/doctor == 200`), and `run_llama_eval_pipeline.py --dry-run` PASS.
- **`576`-Trace Deterministic Replay Gate (`GUARD_VERSION = "0.3.7"`):**
  - `288` `v4` (`Q8_0`) traces (`runs/v0.4.5_stage3/e4b_q8_0/`): **`0 / 288` diffs**, **`FAR = 0.00%`**, **`FDR = 0.00%`**, **`139 / 139 = 100.0%`** selective accuracy.
  - `288` `v0.4.0` (`Q8_0`) traces (`runs/v0.4.0_stage3/e4b_raw/`): **`0` regressions**, **`FAR = 0.00%`**, **`139 / 140`** selective accuracy (`1` legacy answerable miss `holdout_545`, **`FDR = 1 / 140 = 0.71%`**).

## [0.5.1] - 2026-12-29

> **Versions:** `__version__ = "0.5.1"` · `workbench = "0.5.1"` · `GUARD_VERSION = "0.3.7"` · `CALCULATOR_VERSION = "0.1.0"` · `PROMPT_VERSION = "0.2.0"` (`prompts.py` SHA-256 unchanged) · `39` verified calculators.

### Workbench UI/UX Redesign (PR #37, `a84acb23`)

- **2-Tab Clinical Workbench Architecture:** Consolidated `Live` and `Chat & Bundles` into a single `Workspace` tab paired with an engineering `Audit / Replay` tab and a compact `SettingsPopover` (`llama-server` / `LiteRT-LM` selector with endpoint auto-detect and `backend_profile` controls).
- **Responsive Mobile & Desktop Layout:** Mobile-first (`390px`/`360px`) and dense desktop (`1440px`) layout preserving a clear Two-Plane visual boundary (`Plane 1 Verified · Gate 1–3` vs dashed `Plane 2 Unverified AI Commentary`), verified with `0px` horizontal overflow across `18` matrix views (`1440`/`390`/`360` × `EN`/`UK`/`RU` × `Workspace`/`Audit`).
- **Fail-Closed `Resume Drawer` UX Fix:** Replaced fail-open boolean defaults with 3-state `— | No | Yes` controls (`per_calc_inputs: {}` by default until explicitly selected by the clinician-operator).
- **Workflow, Safety & Print Polish:** Added unified `Edit Note | Evidence Spans` toggle, searchable `+ Add calculator (39)` picker, in-flight `Run / Ask → Stop` (`AbortController`) swap on active SSE streams, accurate `strict_clinical` status display (no false `zero_fill / False`), zero-dependency XSS-safe `SimpleMarkdown.tsx` (pure React nodes, no `dangerouslySetInnerHTML`, no `<a>` link rendering), and clean `@media print` A4 output hiding inactive tabs.

### Guard Engine (`GUARD_VERSION = "0.3.7"`) & Backend Hardening (PR #38, `c77a73a9`)

- **Cyrillic RU/UK Unit Aliases (`paracelsus_harness/specs/units.json`, `GUARD_VERSION = "0.3.7"`):** Added RU/UK aliases for `respiratory_rate` (`"в минуту"`, `"в мин"`, `"в мин."`, `"/мин"`, `"за хвилину"`, `"за хв"`, `"за хв."`, `"/хв"`, `"дыханий/мин"`, `"дыханий в минуту"`, `"дихань/хв"`, `"дихань за хвилину"`), achieved parity on `heart_rate` (`"уд./мин"`, `"уд./хв"`, `"в минуту"`, `"в мин"`, `"в мин."`, `"за хвилину"`, `"за хв"`, `"за хв."`, `"ударов/мин"`, `"ударов в минуту"`, `"ударів/хв"`, `"ударів за хвилину"`), and filled RU/UK lab alias parity (`"г/Л"` on `hemoglobin`/`fibrinogen`, `"х10^9/л"` / `"10^9/Л"` on `platelets`/`wbc`) while keeping fail-closed `unknown_or_incompatible_unit` rejection on incompatible units (`"кг"`, `"мм рт. ст."`, `"ммоль/л"`). Resolves the live Catch-22 observed on `"ЧДД 28 в минуту"`.
- **Plane 2 Cyrillic `max_tokens` & `8K` Context Headroom (`paracelsus_harness/ui/commentary.py`):** Raised default `max_tokens` (`512 → 768`) and `MAX_COMMENTARY_TOKENS` (`1024 → 1536`, giving `768 + 256 = 1024` under `Deep Think`), while tightening `MAX_COMMENTARY_HISTORY_CHARS` (`8000 → 6000`) to preserve `~600+` tokens of headroom inside `-c 8192` on 6-card Cyrillic bundles.
- **SSE Keepalive & Client Parser (`paracelsus_harness/ui/server.py`, `workbench/src/api/client.ts`):** Added `: keepalive\n\n` emission every `10s` with `<= 1s` `request.is_disconnected()` polling and `finally: aclose()` cleanup on both `POST /api/live/bundle/stream` and `POST /api/live/chat/commentary` (preserving `Cache-Control: no-cache`, `Connection: keep-alive`, `X-Accel-Buffering: no`), plus explicit `:`-comment skipping in `consumeSsePost`.
- **Configurable HTTP Timeout (`PARACELSUS_HTTP_TIMEOUT_SEC`):** Added `resolve_http_timeout_sec()` (default `120.0s`, clamped `[10.0, 600.0]`, safe fallback to `120.0s` on invalid/`NaN`/`inf` values, explicit constructor argument precedence) wired to both Plane 1 (`openai_compat.py`, `server.py`) and Plane 2 (`commentary.py`), documented in [docs/QUICKSTART_LOCAL_Q4.md](docs/QUICKSTART_LOCAL_Q4.md).
- **Plane 2 `LiteRT-LM` Guard:** Added localized (`EN`/`UK`/`RU`) notice and send disable in Plane 2 when `LiteRT-LM` is active in `SettingsPopover`.

### Validation Summary

- **Offline Unit, Static & Build Checks:** `pytest` (`1017 passed, 1 deselected` `litert_live` marker), `ruff check .` (`0` errors), `mypy paracelsus_harness` (`0` issues across `50` files), `workbench npm run build` PASS, `paracelsus doctor` (`0.5.1` / `0.3.7` / `39`), `run_llama_eval_pipeline.py --dry-run` PASS.
- **`576`-Trace Deterministic Replay Gate (`GUARD_VERSION = "0.3.7"`):**
  - `288` `v4` (`Q8_0`) traces (`runs/v0.4.5_stage3/e4b_q8_0/`): **`0 / 288` diffs**, **`FAR = 0.00%`**, **`FDR = 0.00%`**, **`139 / 139 = 100.0%`** selective accuracy.
  - `288` `v0.4.0` (`Q8_0`) traces (`runs/v0.4.0_stage3/e4b_raw/`): **`0` regressions**, **`FAR = 0.00%`**, **`139 / 140`** selective accuracy (`1` legacy answerable miss `holdout_545`, **`FDR = 1 / 140 = 0.71%`**).
- **Live Mobile Verification (PR #37, Android + Colab `T4`, `UD-Q4_K_XL`, `0.68 CU`):** Confirmed RU intubation guard (`gcs PARTIAL [10..14]`) and clean Plane 2 `Deep Think` thought/content separation (`0` leaked tags, refusal to prescribe anticoagulant dosage).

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
