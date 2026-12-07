# Paracelsus Roadmap

## v0.1 (Current)
- Deterministic 3-gate verification harness (`Grounding -> Analyte-Scoped Units -> Two-Tier Physiology`) with `Targeted Repair (K=2)` and fail-closed `ABSTAIN`.
- 12 versioned Tier-1 calculators (`MedCalc-Bench-Verified`, 240/240 `spec_parity`).
- Language-agnostic declarative specs (`specs/units.json`, `specs/physiology_bounds.json`, `specs/conformance_tests.json`).
- Offline `ReplayAdapter` + OpenAI-compatible `llama-server` adapter (`enable_thinking=False`, `cache_prompt=True`).
- Resumable Colab L4 `M0..M3` ablation across `unsloth/*-UD-Q4_K_XL` (`Gemma 4` vs `MedGemma 2`).

## v0.2 (Planned)
- **Synthea / MIMIC-IV Demo Read-Only Text-to-SQL:** FTS5 + FK schema pruning with strict read-only SQLite/DuckDB guardrails.
- Expanded clinical calculator tiers beyond Tier-1.

## Adjacent & Future Directions
- **KrokFlow:** Spaced-repetition / clinical reasoning study workflows reusing deterministic spec verification.
- **Android Edge Port (Kotlin / Rust):** Direct reuse of `specs/units.json`, `specs/physiology_bounds.json`, and `specs/conformance_tests.json` for on-device offline verification.
