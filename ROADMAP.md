# Paracelsus Roadmap

## v0.1 (Current)
- Deterministic 3-gate verification harness (`Grounding -> Analyte-Scoped Units -> Two-Tier Physiology`) with `Targeted Repair (K=2)` and fail-closed `ABSTAIN`.
- 12 versioned Tier-1 calculators (`MedCalc-Bench-Verified`, 240/240 `spec_parity`).
- Language-agnostic declarative specs (`paracelsus_harness/specs/units.json`, `paracelsus_harness/specs/physiology_bounds.json`, `paracelsus_harness/specs/conformance_tests.json`).
- Offline `ReplayAdapter` + OpenAI-compatible `llama-server` adapter (`enable_thinking=False`, `cache_prompt=True`) + optional in-process `LiteRTAdapter` (`--extra litert`, bridge to `v0.2` in-process runtime, multimodality, and Android Edge Port).
- Resumable Colab L4 `M0..M3` ablation across `unsloth/*-UD-Q4_K_XL` (`Gemma 4` vs `MedGemma 2`).

## v0.2 (Planned)
- **Evidence Workbench UI:** Two-column local FastAPI + React audit interface highlighting verified `norm_to_orig` evidence spans, gate verdicts, `ABSTAIN` diagnostics, **interactive follow-up prompts for `unmentioned_fields`** (re-running deterministic calculation as missing data is supplied), and a **mandatory startup acknowledgment modal** requiring confirmation that outputs are interpreted solely by a trained clinician-operator.
- **Voice-to-Paracelsus (`via MedASR` / local ASR):** Dictated clinical notes transcribed to text before entering all 3 deterministic gates, catching ASR numeric/unit recognition errors (e.g., dropped decimals or missing units) via fail-closed `ABSTAIN`.
- **Document Vision (Lab Slips & Structured Forms via `--mmproj`):** Multimodal extraction from photographed lab reports routed through Gate 2 (analyte-scoped units) and Gate 3 (physiology bounds) + deterministic calculators.
- **Synthea / MIMIC-IV Demo Read-Only Text-to-SQL & FHIR:** FTS5 + FK schema pruning with strict read-only SQLite/DuckDB guardrails.
- Expanded clinical calculator tiers beyond Tier-1.

## v0.3 (Planned)
- **Differential & Protocol Assistant (Clinician-Operator Mode):**
  - Versioned local read-only clinical guideline index (**MOH Ukraine / WHO / ESC / NICE**) with `status: active | superseded`, order numbers, and effective dates — updated without retraining LLM weights.
  - Strict `Gate 1` verbatim citation grounding for every protocol reference (fail-closed `ABSTAIN` when no active guideline supports a claim).
  - Structured differential matrix (`Most Likely` / `Must-Not-Miss` / `Alternative`, grounded facts FOR/AGAINST, and targeted follow-up questions). Risk estimates come **strictly from validated clinical scales** (e.g., `HEART`, `Wells`, `CURB-65`) — **never** uncalibrated free-text LLM percentages.

> **Explicit Non-Goal:** End-to-end diagnostic interpretation of raw 2D medical imaging (Radiology, Pathology, Dermatology, Ophthalmology) is out of scope for the verification harness, because no deterministic Python oracle exists to ground pixel-level diagnoses.

## Distribution & Standalone Packaging (Post-v0.2 Hardening)
- Triggered only after core verification gaps are closed and primary `v0.2` killer features (`Evidence Workbench UI`, interactive `unmentioned_fields` follow-up, `MedASR` voice / lab-slip intake) are verified end-to-end.
- **Single-Binary Distribution (`paracelsus` / `paracelsus.exe`):** Bundle CLI, 3 deterministic gates, calculators, `specs/*.json`, and static `Evidence Workbench UI` (with startup clinician-operator acknowledgment modal) via `PyInstaller`/`Nuitka` (`--onefile`, ~25–45 MB) or native **Rust + Tauri** (~8–15 MB, sharing `specs/conformance_tests.json` with the Android Edge port).
- **Decoupled Model Weights (`paracelsus setup`):** Keep multi-GB `GGUF` weights and `llama-server` outside the binary; first-run wizard detects local `Ollama`/`llama-server` or downloads pinned `SHA-256`-verified artifacts into `~/.cache/paracelsus/`.

## Adjacent & Future Directions
- **KrokFlow:** Spaced-repetition / clinical reasoning study workflows reusing deterministic spec verification.
- **Android Edge Port (Kotlin / Rust):** Direct reuse of `paracelsus_harness/specs/units.json`, `paracelsus_harness/specs/physiology_bounds.json`, and `paracelsus_harness/specs/conformance_tests.json` for on-device offline verification.
