# Paracelsus Roadmap

> **Core Boundary Rule:** `paracelsus-harness` remains a lightweight, framework-independent deterministic safety core (`pydantic`, `httpx`, `typer`). UI, multi-agent orchestration, RAG, and SQL live in optional extras or separate companion packages.

## v0.1 (Shipped: `v0.1.0` — `v0.1.2`)
- Deterministic 3-gate verification harness (`Grounding -> Analyte-Scoped Units -> Two-Tier Physiology`) with `Targeted Repair (K=2)` and fail-closed `ABSTAIN`.
- 12 versioned Tier-1 calculators (`MedCalc-Bench-Verified`, `240/240 spec_parity`).
- Packaged language-agnostic declarative specs (`paracelsus_harness/specs/*.json`).
- Offline `ReplayAdapter`, `OpenAICompatibleAdapter` (`llama_server` + `openai_strict` profiles, transient retries), and optional in-process `LiteRTAdapter` (`--extra litert`).
- Prompt-blind holdout `M0@1024–M3` ablation across 4 pinned `unsloth/*-UD-Q4_K_XL` models (`Gemma 4` vs `MedGemma 2`) and [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md).

## v0.2.0 (In Progress — Core Safety & Evaluation Hardening)
- **Clinical Safety Contract (Block A):** Explicit `PARTIAL` outcome under `strict_clinical`, `--abstain-on-incomplete`, and deterministic clinician-driven `resume_with_operator_inputs(...)` with `operator_supplied` provenance (zero LLM re-invocation).
- **Programmatic `Partial Freeze` (Block B):** Freeze verified Turn-0 fields (including valid `not_mentioned` criteria) across Repair turns without mutating JSON Schema / GBNF / `LL_GUIDANCE` grammars.
- **Gate 1 Structural Hardening (`GUARD_VERSION = 0.2.0`, Block C):** Modularized `guards/negation.py` & `guards/anchors.py`, nearest-preceding analyte-anchor check (`analyte_anchor_mismatch`), symmetric `absent` verification (`absent_without_negation_evidence` + `normal_antonym_patterns`), Unicode hyphen normalization, contrastive `", but"` override, and `temporally_unresolved` warning flag.
- **Evaluation Transparency & Trace Privacy (Block D):** Dual `FAR (all)` / `FDR (answered)` with 95% Wilson CIs, provenance stamping (`guard_version`, `missing_criterion_policy`), offline per-gate replay (`M2_no_guards -> M2_G1 -> M2_G1_G2 -> M2_full`), `repair_regressions_by_final_status`, and `--redact-traces` (`sha256` + `len` scrubbing).
- **Typed Callable Calculator Registry (Block E):** `CALCULATOR_DISPATCH` with 1-to-1 registry parity invariant.
- **Upcoming `v0.2.0` Evaluation Milestones (Block F):** Fresh GPU ablation (`guard_version = 0.2.0` + `Partial Freeze` under `strict_clinical` & `benchmark_zero_fill`), live `LiteRT-LM` vs `llama-server` benchmark, and external blind evaluation split (zero metadata exposure).

## v0.3 / Companion Packages (Post-`v0.2.0`)
- **Sub-Criteria Decomposition for `HEART Score`:** Decompose `ecg` into verifiable boolean sub-criteria computed deterministically in Python.
- **Thin Optional `paracelsus-mcp` Wrapper:** Expose calculators as external deterministic MCP tools (outside-in integration, default-deny host policy).
- **Standalone `Evidence Workbench UI` (Separate Package):** FastAPI + React clinician-operator audit UI over `EngineOutput` and `resume_with_operator_inputs`, overlapping span rendering, interactive `unmentioned_fields` forms, and mandatory clinician qualification confirmation modal.
- **Multimodal Lab OCR (`--mmproj`) & Voice (`MedASR`):** Opt-in windowed proximity grounding for OCR lab slips (strictly separate from text-note Gate 1) and ASR transcript verification.
- **Read-Only Synthea / MIMIC-IV Text-to-SQL & FHIR (`sqlglot` AST allowlist)** and **Local Versioned Clinical Protocol Index (MOH Ukraine / WHO / ESC / NICE)**.
- **Expanded Calculator Tiers**, **KrokFlow**, and **Android Edge Port (Kotlin / Rust)** sharing `paracelsus_harness/specs/*.json`.

> **Explicit Non-Goal:** End-to-end diagnostic interpretation of raw 2D medical imaging (Radiology, Pathology, Dermatology, Ophthalmology) is out of scope for the verification harness, because no deterministic Python oracle exists to ground pixel-level diagnoses.
