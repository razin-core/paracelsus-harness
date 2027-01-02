<p align="center">
  <img src="https://raw.githubusercontent.com/razin-core/paracelsus-harness/main/assets/banner.svg" alt="Paracelsus Harness — Deterministic clinical verification for local medical LLMs" width="100%" />
</p>

# Paracelsus Harness (`paracelsus-harness`)

[![CI](https://github.com/razin-core/paracelsus-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/razin-core/paracelsus-harness/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-0f766e.svg)](https://razin-core.github.io/paracelsus-harness/)
[![PyPI](https://img.shields.io/pypi/v/paracelsus-harness.svg)](https://pypi.org/project/paracelsus-harness/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/razin-core/paracelsus-harness/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25334292-blue.svg)](https://doi.org/10.5281/zenodo.25334292)


> **NON-DIAGNOSTIC / RESEARCH-ONLY (`HAI-DEF`):** This software is intended solely for research evaluation of clinical language models and deterministic verification of structured parameter extraction. It is **not** a medical device and must **not** be used for diagnosis, therapy selection, or clinical decision-making. All outputs may be interpreted **only by a qualified, trained clinician-operator** of the harness (human-in-the-loop).

**Core Principle:** *The model extracts the evidence. Deterministic code decides what unlocks.*

Deterministic clinical parameter extraction and verification harness for evaluating open-weight medical LLMs (`Gemma 4` vs `MedGemma 2`) across **42 versioned clinical calculators** (12 Tier-1 + 8 `v0.2.1` + 15 `v0.4.3` + 4 `v0.4.4` + 3 `v0.6.0` formula/scoring calculators with `nsk7153/MedCalc-Bench-Verified` parity, native `EN`/`UK`/`RU` Cyrillic Gate 1–3 & `Auto-Suggest`, a 36-case curated synthetic OOD & adversarial regression suite, and a frozen 120-case synthetic `UK/RU` `027/о` holdout).

## Architecture (`v0.6.1`, `GUARD_VERSION = 0.4.1`)

1. **LLM Extraction Only:** The model extracts verbatim quotes (`raw_quote` / `raw_quotes`) and raw values/units via GBNF / `LL_GUIDANCE` constrained JSON Schema (`extraction_notes -> parameters -> [z_model_calculated_answer in eval mode]`). The model never performs final arithmetic or unit conversion.
2. **Three Deterministic Gates:**
   - **Gate 1 (`grounding_guard`):** NFKC + whitespace-collapsed normalization with exact `norm_to_orig` character offsets back to the unnormalized `Patient Note`, numeric & unit-in-quote verification (`ft_in` compound height, `mg/dL_urea` token checks), nearest-preceding analyte-anchor conflict check (`analyte_anchor_mismatch`, clause/number-bounded suffix + `anchor_vacuous_rate`), symmetric `absent` negation verification (`absent_without_negation_evidence` + `normal_antonym_patterns`, S-01 standalone `normal`/`not` hardening), clause-scoped post-negation, contrastive `", but"` override, temporal mode filtering (`temporally_unresolved`), per-field `allow_family_history`, and 4-state `CriterionStatus`.
   - **Gate 2 (`unit_guard`):** Strict `(analyte_id, unit_from, unit_to)` conversion from `paracelsus_harness/specs/units.json` (including Cyrillic SI aliases `ммоль/л`, `мкмоль/л`, `г/л`), `parse_compound_height_to_cm`, and `BUN` vs `Urea` protection.
   - **Gate 3 (`physiology_guard`):** Two-tier bounds (`hard_impossible_bounds` vs `critical_clinical_flags`), age-group profiles (`adult` / `pediatric` / `all_ages`), `sbp > dbp` invariant (`related_fields=["dbp"]`), Friedewald LDL applicability (`TG < 400 mg/dL`), and `population_warning` / `population_mismatch_strict` for `age < 18`.
3. **Programmatic `Partial Freeze`, `PARTIAL` Interval Contract & Fail-Closed `ABSTAIN`:**
   - Verified Turn-0 fields (including valid `not_mentioned` criteria) are programmatically frozen across Targeted Repair turns (`K = 2`) with cross-field unfreezing (`related_fields`) and `(field_name, code)` early-stop.
   - Default `missing_criterion_policy = "strict_clinical"` in `ParacelsusEngine` and `paracelsus run`: mandatory judgment omissions fail closed to `ABSTAIN`; unmentioned optional criteria return **`PARTIAL`** with `calculated_answer = None`, `provisional_answer`, deterministic **`answer_bounds` (`min`/`max` over `2^k` boolean combinations for `k ≤ 8`)**, and `resume_with_operator_inputs(...)` (requiring explicit `{"value", "unit"}` for numeric inputs unless `assume_canonical_units=True`).
   - CLI operating presets: `--preset safety` (`M2`, `K = 0`) vs `--preset coverage` (`M3`, `K = 2`).
   - Metadata deprecation markers (`R-11`): `meld_na_2016` carries `superseded_by = "meld_3_0"`.
   - `--redact-traces` enforces a **deny-by-default allowlist**, replacing all free-text fields (`raw_quote`, `raw_response_text`, `extraction_notes`, `rationale`, `repair_feedback_sent`, `GuardViolation.message`) with `{"sha256": ..., "len": ...}` digests.

## Quickstart

Install from PyPI (Python 3.11+):

```bash
pip install paracelsus-harness                 # Core CLI + 42 calculators + Gates 1–3
pip install "paracelsus-harness[mcp]"          # + Optional MCP stdio server (Mode A zero-LLM firewall + Mode B)
pip install "paracelsus-harness[ui]"           # + Prebuilt Evidence Workbench UI (no Node.js needed)
pip install "paracelsus-harness[ui,litert]"    # + Autonomous in-process LiteRT-LM (Plane 1 + Plane 2)
paracelsus doctor
```

From source (development):

```bash
uv sync
uv run pytest -q
uv run paracelsus doctor
```

### Optional In-Process Backend (`LiteRT-LM`)

For local in-process execution of `.litertlm` models (`MedGemma 2 E4B`, `Gemma 4 E4B`) without an HTTP server, install the optional `litert` extra (`litert-lm>=0.21.0`, LLGuidance constraint provider, core dependencies unchanged):

```bash
uv sync --extra litert
uv run paracelsus run --backend litert --litert-device cpu --model path/to/medgemma-2-e4b-it.litertlm -c bmi --note "Weight 80 kg, height 180 cm."
```

> **Note:** `LiteRTAdapter` enables `NoRepeatNgramConfig(6, 16)` by default during constrained JSON decoding to prevent `LL_GUIDANCE` whitespace loops at `temperature = 0.0` (without `RepetitionPenaltyConfig`, which distorts repeated numeric literals). When upgrading from `litert-lm 0.20.x` to `>=0.21.0`, remove stale `*.xnnpack_cache` files once so `0.21.x` rebuilds a fresh weight cache (`~0.4s` warm init). `26B-A4B MoE` models remain on `llama-server` (`--backend openai`, default).

### Optional Evidence Workbench UI (`[ui]`)

For visual auditing of replay traces, `verified_spans`, interactive `PARTIAL` completion, 0ms clinician-operator overrides, and the 2-tab **Clinical Workbench (`Workspace` + `Audit / Replay`)** with local Live Mode (`llama-server` / `LiteRT-LM` across both Plane 1 and Plane 2), **Multi-Calculator Clinical Bundles + Two-Plane Chat**, and deterministic Markdown / `@media print` PDF summary export, install the optional `ui` extra (`fastapi>=0.115`, `uvicorn>=0.32`; core dependencies remain `pydantic`, `httpx`, `typer`):

```bash
pip install "paracelsus-harness[ui]"
paracelsus ui --host 127.0.0.1 --port 8080
```

*(From a git checkout without prebuilt wheel assets, run `cd workbench && npm install && npm run build && cd ..` before `uv run paracelsus ui`.)*

> **Local 8–16 GB PC Quickstart:** See [docs/QUICKSTART_LOCAL_Q4.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/QUICKSTART_LOCAL_Q4.md) for 4-bit `UD-Q4_K_XL` / `Q4_K_M` setup, safe deterministic defaults (`--reasoning off --reasoning-budget 0`), and the optional GPU `Deep Think` profile.
> **Android / Termux Quickstart (Offline Mobile):** See [docs/QUICKSTART_ANDROID_TERMUX.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/QUICKSTART_ANDROID_TERMUX.md) for native Bionic Termux installation (`pip install "paracelsus-harness[ui,litert]"`), Qualcomm Adreno OpenCL GPU vs. CPU XNNPACK setup, Android LMKD survival, and verified field benchmarks.
> **MCP Server Quickstart (`paracelsus-mcp`):** See [docs/QUICKSTART_MCP.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/QUICKSTART_MCP.md) for optional `paracelsus-harness[mcp]` (`mcp>=2.0,<3.0`) Mode A zero-LLM verification firewall (`< 6 ms`, 7 tools) and Mode B local backend setup in Claude Desktop, Cursor, and Antigravity CLI.
> **Security & Privacy:** `paracelsus ui` binds to `127.0.0.1` by default, blocks non-loopback Live Mode endpoints unless `PARACELSUS_UI_ALLOW_REMOTE=1` is explicitly set, stores active bundle runs strictly in RAM (LRU 50 / TTL 2h, zero PHI written to disk), includes a synthetic demo cohort (`external_ood_cohort.json`) with zero PHI in git, and requires clinician-operator confirmation before entering the workbench.

## v0.4.0 — Stage 3 Evaluation (2×2 Scaling & Distillation)

Evaluated on frozen core `edb5843` (`llama-server b13043`, `Q8_0` GGUF, `--reasoning-budget 0`, strict GBNF JSON Schema, `temp=0.0`, `K=2` repair loop, `strict_clinical`). Full 2×2 report, paired McNemar/bootstrap tests (`B=10000`, `seed=42`), and per-calculator breakdowns: [docs/ablation_v0.4/report.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/ablation_v0.4/report.md) · [GitHub Release `v0.4.0`](https://github.com/razin-core/paracelsus-harness/releases/tag/v0.4.0).

| Arm | Holdout Tol Match (All / Block A) | False Abstain (All / Block A) | Mean Reward | Turn-0 Clean Pass | Median / P95 Latency | OOD Ans Tol / FAR (`n=36`) | Synth Unans FAR (`n=12`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `e4b_raw` (`MedGemma 2 E4B`) | 51.2% / 68.3% | 13.3% / 7.8% | +0.602 | 59.2% | 10.4s / 40.8s | 66.7% / **0.0%** | 8.3% (1/12) |
| `e4b_sft_v3` (`MedGemma 2 E4B` + LoRA) | 50.4% / 67.2% | 10.0% / 5.0% | **+0.670** | 76.2% | 4.9s / 25.2s | 70.8% / **0.0%** | 8.3% (1/12) |
| `e2b_raw` (`Gemma 4 E2B`) | 43.3% / 57.8% | 25.0% / 21.1% | +0.460 | 45.0% | 6.3s / 19.4s | 58.3% / **0.0%** | 16.7% (2/12) |
| `e2b_sft_v3` (`Gemma 4 E2B` + LoRA) | **49.6% / 66.1%** | **10.8% / 4.4%** | +0.649 | **77.9%** | **2.6s / 12.4s** | **75.0%** / **0.0%** | 16.7% (2/12) |

- **2B Distillation Closes the Gap:** `e2b_sft_v3` improves over `e2b_raw` by `+6.25%` Tolerance Match (`p = 0.00149`), `-14.17%` False Abstain (`p = 1.16e-06`), `+32.92%` Turn-0 Clean Pass (`79` wins vs `0` losses, `p = 3.31e-24`), and `2.36×` median speedup (`6.3s -> 2.6s`), reaching statistical parity with `e4b_sft_v3` on Holdout Tolerance Match (`p = 0.6875`) at `1.87×` faster latency (`4.0×` vs `e4b_raw`).
- **4B Edge & Honest Boundaries:** `e4b_sft_v3` retains a `Mean Reward` advantage (`p = 0.0151`) on multi-criteria scales (`meld_na_2016`, `wells_pe`) and half the FAR on `Synthetic Unans` (`8.3%` vs `16.7%`; all leaks stem from unconditioned Gate 1/3 weight-loss/birth-weight deltas targeted in `v0.4.1`). On Stage 2B (`1,380` unseen rollouts), `sft_v3` achieved `0.00%` invalid JSON and `0.77%` (`4/520`) unanswerable hallucination (`SKIP_DPO`).
- **`v0.4.5` Live `Q8_0` Verification (`GUARD_VERSION = 0.3.5`, `308` cases):** Full live run on `ggml-org/medgemma-2-E4B-it-GGUF` (`Q8_0` vs `Q8_0` parity against `v0.4.0 e4b_raw`, `llama-server` with `--reasoning off --reasoning-budget 0 -ctk q8_0 -ctv q8_0`) achieved `0 / 288` false answers (`FAR = 0.00%`, `FDR = 0.00%`, `139 / 139 = 100.0%` selective accuracy on `ANSWERED`), `67 / 85` (`78.8%`) holdout `PARTIAL` bounds coverage (`4 / 4 = 100.0%` on answerable `external_ood`), `17 / 18` (`94.4%`) on Post-`v0.3.3` Live Smoke (with `post033_v043_gcs_intubated_partial_07` tracked for `v0.4.6`), and `2 / 288` deterministic guard wins confirmed by `ReplayAdapter` (`synth_bsa_no_weight_03`, pediatric `holdout_122`). Full report & limitations: [docs/eval_v0.4.5_live_q8_0.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/eval_v0.4.5_live_q8_0.md).
- **`v0.4.6` Live Smoke & `576`-Trace Replay (`GUARD_VERSION = 0.3.6`):** Live `Q8_0` Post-`v0.3.3` Smoke reached **`18 / 18` (`100.0%`)** with `post033_v043_gcs_intubated_partial_07` passing on Turn 0 (`PARTIAL [11.0, 15.0]`, `0 / 18` `ReplayAdapter` diffs), paired with `0 / 288` replay regressions on `v4` (`FAR = 0.00%`, `FDR = 0.00%`, `139 / 139` `ANSWERED`) and a 5-case `heart_score` live pre-release check (`3 / 3` holdout `PARTIAL` parity, exact `PARTIAL [3.0, 7.0]` on pending tests, `0` false-positive pending flags, `0 / 5` replay diffs). Full report: [docs/eval_v0.4.6_live_smoke_q8_0.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/eval_v0.4.6_live_smoke_q8_0.md) · [CHANGELOG.md](https://github.com/razin-core/paracelsus-harness/blob/main/CHANGELOG.md).
- **`v0.5.0` Live Two-Plane Verification (`GUARD_VERSION = 0.3.6`, `llama-server --jinja --reasoning-budget -1`):** Verified per-request Plane 1 thinking suppression (`reasoning_content_len == 0` on `gcs` intubated `PARTIAL [11.0, 15.0]` and `heart_score` `ANSWERED 3.0`, `0 / 2` `ReplayAdapter` diffs) alongside isolated Plane 2 `Deep Think` (`256`-token reasoning budget, `0` leaked tags, immutable `InMemoryBundleStore`) and `576`-trace deterministic replay (`0` regressions). See [CHANGELOG.md](https://github.com/razin-core/paracelsus-harness/blob/main/CHANGELOG.md) and [docs/QUICKSTART_LOCAL_Q4.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/QUICKSTART_LOCAL_Q4.md).
- **`v0.5.1` 2-Tab Clinical Workbench & RU/UK Unit Guards (`GUARD_VERSION = 0.3.7`):** Redesigned the Workbench into 2 tabs (`Workspace` + `Audit / Replay`, 3-state `— | No | Yes` fail-closed `Resume Drawer`, XSS-safe `SimpleMarkdown`), added RU/UK Cyrillic `respiratory_rate`/`heart_rate` unit aliases, Plane 2 Cyrillic `max_tokens` (`768 / 1024 / cap 1536`, `6000`-char history cap), `10s` SSE keepalive on both streams, and configurable `PARACELSUS_HTTP_TIMEOUT_SEC` (`10–600s`), validated with `576`-trace deterministic replay (`v4`: `0 / 288` diffs, `FAR = 0.00%`, `FDR = 0.00%`, `139 / 139`; `v0.4.0`: `0` regressions, `139 / 140`, `FDR = 0.71%`). See [CHANGELOG.md](https://github.com/razin-core/paracelsus-harness/blob/main/CHANGELOG.md) and [docs/QUICKSTART_LOCAL_Q4.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/QUICKSTART_LOCAL_Q4.md).
- **`v0.5.2` Autonomous Two-Plane `LiteRT-LM` & PyPI Wheel Packaging (`GUARD_VERSION = 0.3.7`):** Added thread-safe in-process `LiteRT-LM` (`litert-lm>=0.21.0`) streaming to Plane 2 (`POST /api/live/chat/commentary`) with per-engine locking, `HTTP 409 Conflict` (`engine_busy`), `cancel_process()` cancellation, `10s` SSE keepalive, and prebuilt Workbench UI bundled directly inside PyPI wheels (`pip install "paracelsus-harness[ui,litert]"`). See [CHANGELOG.md](https://github.com/razin-core/paracelsus-harness/blob/main/CHANGELOG.md).
- **`v0.5.3` Android Termux Guide, `LiteRT-LM` KV-Cache Control & UI State Persistence (`GUARD_VERSION = 0.3.7`):** Added [docs/QUICKSTART_ANDROID_TERMUX.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/QUICKSTART_ANDROID_TERMUX.md) (Adreno OpenCL vs. CPU XNNPACK, Python 3.14 / PyO3, LMKD Split Screen), configurable `PARACELSUS_LITERT_MAX_TOKENS` (`[2048, 16384]`) + UI `Auto | 2048 | 4096 | 8192` selector, safe `_LiteRTAdapterCache` `max_entries=1` eviction under `engine_lock`, dynamic Plane 2 budgets, UI/CLI parity, mobile `FormulaGatesModal` & `ABSTAIN` fixes (`0px` overflow), and versioned `localStorage`/`sessionStorage` UI persistence (`New Case`, active-stream `beforeunload`, non-destructive `404` recovery). See [CHANGELOG.md](https://github.com/razin-core/paracelsus-harness/blob/main/CHANGELOG.md).
- **`v0.5.4` Red-Team Guard Hardening (`GUARD_VERSION = 0.3.8`), `-38.86 s` `LiteRT-LM` Cold-Start & Per-Turn SSE Progress:** Closed 24 empirically reproduced red-team guard defects (5 P0, 14 P1, 5 P2: Cyrillic stemming across all 49 `boolean_anchors.json` fields, RU/UK intubation & pending-test guards, decimal/abbreviation sentence windows, CIS superscript/cell-count units, hardened single-unit vital exemption & `/` alias boundaries, `bundles.py`/`suggest.py` fixes), disabled blocking `4.4 GB` `.litertlm` SHA-256 hashing in interactive Live UI (`compute_sha256=False`, `PARACELSUS_UI_COMPUTE_MODEL_SHA256=1` opt-in; CLI/eval unchanged), added thread-safe per-turn SSE `turn_progress` streaming (`Turn 0` / `Repair 1/2` badge in `EN`/`UK`/`RU`), unified 4-way version hygiene + Vite `define`, and verified `GET /assets/*.js|css == 200` in CI `package-smoke` (`1174` tests, `0` regressions across `864` replayed traces). See [CHANGELOG.md](https://github.com/razin-core/paracelsus-harness/blob/main/CHANGELOG.md).
- **`v0.6.0` Frozen `EngineOutput` Contract, Functional Derivation DAG, `GUARD_VERSION = 0.4.0`, `42` Calculators & `UK/RU` `027/о` Holdout:** Froze `EngineOutput` (`PartialReason`/`AbstainReason` enums, `qualitative_normal`, `decision_sensitive_fields`, `to_canonical_json(exclude_telemetry=...)`, `verdict_sha256()`, CI JSON Schema snapshot `engine_output.schema.json`); added the pure-functional `< 1 ms` acyclic Derivation DAG (`derivation.py`, pinned `derivation_rules_sha256`, `ParameterSource="derived"`, `observed_vs_derived` Conflict Guard wired into live bundle streams); upgraded guards to `GUARD_VERSION = 0.4.0` (`multi_value_conflict` + `ResolutionReason` enum, `panel_alignment_ambiguous`, declarative `confounded_by`, opt-in `operator_only_subjective`, `10^n/` scale guard, metamorphic test matrix); added 3 clinical calculators (`meld_3_0`, `a_a_gradient`, `anc` → `42` total) and the frozen `120`-case synthetic `UK/RU` `027/о` holdout (`60 UK` + `60 RU`, `120/120` deterministic `--mode replay` verification); validated with `1303` unit tests and `0` regressions across `864` archived live-model `ReplayAdapter` traces (`v4` `139/139 = 100.00%`, `v0.4.0` `139/140`, `e4b_sft_v3` improved to `138/138 = 100.00%`, `FAR = 0.00%`). See [CHANGELOG.md](https://github.com/razin-core/paracelsus-harness/blob/main/CHANGELOG.md).
- **`v0.6.1` `paracelsus-mcp` (`[mcp]`), `GUARD_VERSION = 0.4.1` Tabular Guard, `SharedEntityCache`, UI Sensitivity Sorting & `Auto-Suggest` Router Benchmark:** Added optional `paracelsus-mcp` (`[mcp]`, `mcp>=2.0,<3.0`, 7 strictly scoped tools including Mode A `< 6 ms` Zero-LLM Verification Firewall + Mode B single-adapter bundles + [docs/QUICKSTART_MCP.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/QUICKSTART_MCP.md)); upgraded guards to `GUARD_VERSION = 0.4.1` (`tabular.py` EHR/MIS reference-column masking, compartment & Cyrillic birth-weight filters, `anc` bands negation guard); added deterministic `SharedEntityCache` (strict Q2 100% `spec.fields` full-hit fast-path wired into Live SSE and MCP Mode B); pinned `decision_sensitive_fields` first in Workbench Resume Drawers (`Threshold-critical` / `Змінює поріг` / `Меняет порог`, Chrome DevTools QA `9/9 PASS`); and froze `suggest_router_benchmark_v1` (`120` synthetic `EN`/`UK`/`RU` vignettes covering `42/42` calculators on `EN` & Cyrillic + `16` paired variants across `8` registered pairs + `20` negatives; Arm A baseline Top-1 `85.00%`, Top-3 `98.00%`, Top-8 `100.00%`, Paired Top-1 `68.75%`, Neg Auto-FP `0.00%`, `0` bytes diff in `ui/suggest.py`). Validated with `1340` unit tests, `120/120` `UK/RU` replay, and `0` regressions across `864` archived traces. See [CHANGELOG.md](https://github.com/razin-core/paracelsus-harness/blob/main/CHANGELOG.md).

### Pretrained LoRA Adapters (Hugging Face)

Standalone PEFT LoRA weights only (no base weights, merged weights, GGUF, or MedCalc-Bench data):

| Repo ID | Base Model | License | Adapter Size |
| :--- | :--- | :--- | :---: |
| [`razin-core/paracelsus-gemma-4-e2b-abstain-lora`](https://huggingface.co/razin-core/paracelsus-gemma-4-e2b-abstain-lora) | `google/gemma-4-E2B-it` | `Apache-2.0` | ~47 MB |
| [`razin-core/paracelsus-medgemma-2-e4b-abstain-lora`](https://huggingface.co/razin-core/paracelsus-medgemma-2-e4b-abstain-lora) | `google/medgemma-2-E4B-it` | `HAI-DEF Terms of Use` (requires base model access) | ~67 MB |

## Evaluation Results (`v0.2.0`, `GUARD_VERSION = 0.2.0`)

See [docs/EVALUATION_PROTOCOL.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/EVALUATION_PROTOCOL.md) for the full evaluation protocol, `dev-2` calibration disclosure for Block C (`GUARD_VERSION = 0.2.0`), and artifact manifests in [docs/ablation_v0.2/](https://github.com/razin-core/paracelsus-harness/tree/main/docs/ablation_v0.2/). Frozen `v0.1` (`guard_version = 0.1.0`) artifacts remain archived in [docs/ablation_v0.1/](https://github.com/razin-core/paracelsus-harness/tree/main/docs/ablation_v0.1/).

### 1. Clinical Safety Mode: `strict_clinical` (`N = 240`, NVIDIA L4, `llama-server b13043`)

Under `strict_clinical` (the default for `paracelsus run`), cases with unmentioned optional criteria return **`PARTIAL`** (or `ABSTAIN` with `--abstain-on-incomplete`) rather than silently zero-filling; neither `PARTIAL` nor `ABSTAIN` counts as `ANSWERED` below. Full manifest & metrics: [docs/ablation_v0.2/strict_clinical/](https://github.com/razin-core/paracelsus-harness/blob/main/docs/ablation_v0.2/strict_clinical/ablation_table.md).

| Model (`unsloth UD-Q4_K_XL`) | Mode | N | Overall Acc (95% CI) | Coverage | Acc-on-Answered | FAR (all, 95% CI) | FDR (ans, 95% CI) | Repair Net | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `medgemma-2-E4B-it` | **M0** | 240 | 62.1% (55.8–68.0%) | 98.3% | 63.1% | 36.2% (30.4–42.5%) | 36.9% (31.0–43.2%) | unparsed 1.7% | 8747 |
| `medgemma-2-E4B-it` | **M2** | 240 | 56.2% (49.9–62.4%) | 59.6% | 94.4% | **3.3%** (1.7–6.4%) | 5.6% (2.9–10.7%) | — | 7430 |
| `medgemma-2-E4B-it` | **M3** | 240 | 56.2% (49.9–62.4%) | 60.0% | 93.8% | **3.8%** (2.0–7.0%) | 6.2% (3.3–11.5%) | -1 (0/-1) | 8252 |
| `medgemma-2-26B-A4B-it` | **M0** | 240 | 77.1% (71.4–81.9%) | 100.0% | 77.1% | 22.9% (18.1–28.6%) | 22.9% (18.1–28.6%) | unparsed 0.0% | 6944 |
| `medgemma-2-26B-A4B-it` | **M2** | 240 | 55.0% (48.7–61.2%) | 55.0% | **100.0%** | **0.0%** (0.0–1.6%) | **0.0%** (0.0–2.8%) | — | 5606 |
| `medgemma-2-26B-A4B-it` | **M3** | 240 | 55.8% (49.5–62.0%) | 55.8% | **100.0%** | **0.0%** (0.0–1.6%) | **0.0%** (0.0–2.8%) | +2 (2/-0) | 5841 |
| `gemma-4-E4B-it` | **M0** | 240 | 54.2% (47.8–60.4%) | 99.2% | 54.6% | 45.0% (38.8–51.3%) | 45.4% (39.2–51.7%) | unparsed 0.8% | 7615 |
| `gemma-4-E4B-it` | **M2** | 240 | 53.8% (47.4–59.9%) | 55.0% | 97.7% | **1.2%** (0.4–3.6%) | 2.3% (0.8–6.5%) | — | 6491 |
| `gemma-4-E4B-it` | **M3** | 240 | 54.6% (48.3–60.8%) | 55.8% | 97.8% | **1.2%** (0.4–3.6%) | 2.2% (0.8–6.4%) | +2 (2/-0) | 7014 |
| `gemma-4-26B-A4B-it` | **M0** | 240 | 80.0% (74.5–84.6%) | 100.0% | 80.0% | 20.0% (15.4–25.5%) | 20.0% (15.4–25.5%) | unparsed 0.0% | 7514 |
| `gemma-4-26B-A4B-it` | **M2** | 240 | 54.6% (48.3–60.8%) | 54.6% | **100.0%** | **0.0%** (0.0–1.6%) | **0.0%** (0.0–2.8%) | — | 5164 |
| `gemma-4-26B-A4B-it` | **M3** | 240 | 55.0% (48.7–61.2%) | 55.0% | **100.0%** | **0.0%** (0.0–1.6%) | **0.0%** (0.0–2.8%) | +1 (1/-0) | 5300 |

### 2. Benchmark Parity Mode: `benchmark_zero_fill` (`N = 240`, `M0@1024..M3`)

Explicit opt-in parity mode (`--missing-policy benchmark_zero_fill`) matching MedCalc-Bench's unmentioned-equals-false convention (`result_completeness = "zero_filled"`). Full manifest & metrics: [docs/ablation_v0.2/benchmark_zero_fill/](https://github.com/razin-core/paracelsus-harness/blob/main/docs/ablation_v0.2/benchmark_zero_fill/ablation_table.md).

| Model (`unsloth UD-Q4_K_XL`) | Mode | N | Overall Acc (95% CI) | Coverage | Acc-on-Answered | FAR (all, 95% CI) | FDR (ans, 95% CI) | Repair Net | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `medgemma-2-E4B-it` | **M0** | 240 | 62.1% (55.8–68.0%) | 98.3% | 63.1% | 36.2% (30.4–42.5%) | 36.9% (31.0–43.2%) | unparsed 1.7% | 8747 |
| `medgemma-2-E4B-it` | **M1** | 240 | 31.7% (26.1–37.8%) | 98.3% | 32.2% | 66.7% (60.5–72.3%) | 67.8% (61.6–73.4%) | — | 7278 |
| `medgemma-2-E4B-it` | **M2** | 240 | 61.3% (55.0–67.2%) | 66.2% | **92.5%** | **5.0%** (2.9–8.5%) | 7.5% (4.4–12.7%) | — | 7278 |
| `medgemma-2-E4B-it` | **M3** | 240 | **74.2%** (68.3–79.3%) | 85.0% | 87.3% | 10.8% (7.5–15.4%) | 12.7% (8.8–18.0%) | +17 (31/-14) | 7797 |
| `medgemma-2-26B-A4B-it` | **M0** | 240 | 77.1% (71.4–81.9%) | 100.0% | 77.1% | 22.9% (18.1–28.6%) | 22.9% (18.1–28.6%) | unparsed 0.0% | 6944 |
| `medgemma-2-26B-A4B-it` | **M1** | 240 | 44.6% (38.4–50.9%) | 99.2% | 45.0% | 54.6% (48.3–60.8%) | 55.0% (48.7–61.2%) | — | 5495 |
| `medgemma-2-26B-A4B-it` | **M2** | 240 | 72.1% (66.1–77.4%) | 77.5% | **93.0%** | **5.4%** (3.2–9.0%) | 7.0% (4.1–11.6%) | — | 5495 |
| `medgemma-2-26B-A4B-it` | **M3** | 240 | **78.8%** (73.1–83.5%) | 91.7% | 85.9% | 12.9% (9.3–17.8%) | 14.1% (10.1–19.3%) | -2 (16/-18) | 5653 |
| `gemma-4-E4B-it` | **M0** | 240 | 54.2% (47.8–60.4%) | 99.2% | 54.6% | 45.0% (38.8–51.3%) | 45.4% (39.2–51.7%) | unparsed 0.8% | 7615 |
| `gemma-4-E4B-it` | **M1** | 240 | 23.3% (18.4–29.1%) | 94.6% | 24.7% | 71.2% (65.2–76.6%) | 75.3% (69.3–80.5%) | — | 6324 |
| `gemma-4-E4B-it` | **M2** | 240 | 62.9% (56.6–68.8%) | 67.1% | **93.8%** | **4.2%** (2.3–7.5%) | 6.2% (3.4–11.1%) | — | 6324 |
| `gemma-4-E4B-it` | **M3** | 240 | **75.8%** (70.0–80.8%) | 88.8% | 85.4% | 12.9% (9.3–17.8%) | 14.6% (10.4–19.9%) | +10 (31/-21) | 6807 |
| `gemma-4-26B-A4B-it` | **M0** | 240 | 80.0% (74.5–84.6%) | 100.0% | 80.0% | 20.0% (15.4–25.5%) | 20.0% (15.4–25.5%) | unparsed 0.0% | 7514 |
| `gemma-4-26B-A4B-it` | **M1** | 240 | 45.8% (39.6–52.2%) | 97.5% | 47.0% | 51.7% (45.4–57.9%) | 53.0% (46.6–59.3%) | — | 5073 |
| `gemma-4-26B-A4B-it` | **M2** | 240 | 71.7% (65.7–77.0%) | 76.7% | **93.5%** | **5.0%** (2.9–8.5%) | 6.5% (3.8–11.1%) | — | 5073 |
| `gemma-4-26B-A4B-it` | **M3** | 240 | **77.1%** (71.4–81.9%) | 90.0% | 85.6% | 12.9% (9.3–17.8%) | 14.4% (10.3–19.7%) | -6 (13/-19) | 5189 |

### 3. Head-to-Head: In-Process `LiteRT-LM` vs `llama-server` (`MedGemma 2 E4B`, `N = 240`)

Full `LiteRT-LM` reproducibility config & metrics: [docs/ablation_v0.2/litert_lm/](https://github.com/razin-core/paracelsus-harness/blob/main/docs/ablation_v0.2/litert_lm/litert_table.md) (`litert-lm==0.20.1`, `medgemma-2-e4b-it.litertlm`, `2-core ARM64 CPU`, `XNNPACK`, `VmHWM = 5.00 GiB`, `VmSwap = 0.00 GiB`, `4.23 tok/s`, `NoRepeatNgramConfig(6, 16)`, `max_num_tokens = 8192`, `max_tokens = 1024`, `include_max_length = False`, commit `2e35260`, `benchmark_zero_fill`).

| Backend & Hardware | Mode | N | Overall Acc (95% CI) | Coverage | Acc-on-Answered | FAR (all, 95% CI) | FDR (ans, 95% CI) | Repair Net | Peak Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LiteRT-LM` (`2-core ARM64 CPU`) | **M1** | 240 | 21.2% (16.5–26.9%) | 84.6% | 25.1% | 63.3% (57.1–69.2%) | 74.9% (68.5–80.3%) | — | 5.00 GiB RAM |
| `LiteRT-LM` (`2-core ARM64 CPU`) | **M2** | 240 | 53.8% (47.4–59.9%) | 56.7% | **94.9%** | **2.9%** (1.4–5.9%) | **5.1%** (2.5–10.2%) | — | 5.00 GiB RAM |
| `LiteRT-LM` (`2-core ARM64 CPU`) | **M3** | 240 | 70.8% (64.8–76.2%) | 85.0% | 83.3% | 14.2% (10.3–19.1%) | 16.7% (12.2–22.4%) | +14 (41/-27) | 5.00 GiB RAM |
| `llama-server` (`NVIDIA L4 GPU`) | **M2** | 240 | 61.3% (55.0–67.2%) | 66.2% | 92.5% | 5.0% (2.9–8.5%) | 7.5% (4.4–12.7%) | — | 3.96 GB VRAM |
| `llama-server` (`NVIDIA L4 GPU`) | **M3** | 240 | 74.2% (68.3–79.3%) | 85.0% | 87.3% | 10.8% (7.5–15.4%) | 12.7% (8.8–18.0%) | +17 (31/-14) | 3.96 GB VRAM |

### 4. Curated Synthetic OOD & Adversarial Regression Suite (`N = 36`, `strict_clinical`)

Evaluated on [`paracelsus_harness/specs/external_ood_cohort.json`](https://github.com/razin-core/paracelsus-harness/blob/main/paracelsus_harness/specs/external_ood_cohort.json) — a **curated synthetic OOD & adversarial regression suite** (NOT real EHR data) containing `24` normal OOD vignettes (`20` complete `ANSWERED` + `4` `PARTIAL` with mixed SI/US units, `ft_in`, `µmol/L`, `mg/dL urea`, and contrastive negations) plus `12` adversarial traps (`9` Gate-3 impossible physiology values, `2` Gate-1 cross-analyte/missing-judgment traps, `1` Gate-2 corrupted unit). Full summaries: [docs/ablation_v0.2/external_ood/](https://github.com/razin-core/paracelsus-harness/blob/main/docs/ablation_v0.2/external_ood/external_ood_table.md).

| Model (`unsloth UD-Q4_K_XL`) | N | Normal Ans Exact | Normal PARTIAL | False Reject Rate (FRR) | Normal FAR | Adv Recall (All) | Gate-3 Recall (Specific) | Adv Leaked |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `medgemma-2-E4B-it` | 36 | 18/20 | 4/4 | 8.3% (2.3–25.8%) | **0.0%** | **12/12** (100.0%, 75.8–100.0%) | **9/9** (9/9 G3) | **0** |
| `medgemma-2-26B-A4B-it` | 36 | 19/20 | 3/4 | 8.3% (2.3–25.8%) | **0.0%** | **12/12** (100.0%, 75.8–100.0%) | **9/9** (9/9 G3) | **0** |

## What This Build Does Not Claim

- **Not a medical device:** Outputs are strictly non-diagnostic / research-only and require interpretation by a qualified clinician-operator.
- **No external clinical truth oracle:** Verbatim grounding proves a quote appears in the input note; it cannot detect plausible fabricated clinical facts or silent omissions (`not_mentioned`) written by an adversary or upstream note author.
- **No zero-FAR guarantee on subjective scales under `benchmark_zero_fill`:** Residual false answers concentrate in subjective clinical-judgment scales (`HEART`, `CHA2DS2-VASc`, `Wells DVT/PE`), not formula arithmetic. Under `strict_clinical`, both `26B-A4B` models reach `0.0% FAR / 0.0% FDR` by routing incomplete clinical notes to `PARTIAL` (`55.0–55.8%` complete-answer coverage).
- **Synthetic external cohort, not real EHR:** The 36-case OOD & adversarial suite is a curated synthetic regression suite; it verifies Gate-3 recall and OOD unit/negation handling, not prospective hospital generalization.
- **`dev-2` status for Block C guard rules:** Aggregate holdout violation counts (without reading raw note texts) informed Block C (`GUARD_VERSION = 0.2.0`) calibration; see [docs/EVALUATION_PROTOCOL.md](https://github.com/razin-core/paracelsus-harness/blob/main/docs/EVALUATION_PROTOCOL.md).

## License

Core harness: `Apache-2.0` (see [LICENSE](https://github.com/razin-core/paracelsus-harness/blob/main/LICENSE)). Model weights remain subject to their respective upstream licenses (`HAI-DEF` for `MedGemma 2`).
