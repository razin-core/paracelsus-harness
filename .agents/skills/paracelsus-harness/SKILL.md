---
name: paracelsus-harness
description: Edit, verify, and debug paracelsus-harness clinical guards, engine contracts, specs, LiteRT/OpenAI adapters, compatibility matrix, tests, and ML/Colab pipelines. Use for guards/, specs/, adapters/, engine, training/, scripts/, and test/eval failures.
license: Apache-2.0
---

# Working in paracelsus-harness

This repository enforces deterministic clinical safety over probabilistic LLM outputs (`LLM extraction -> deterministic Gates 1-3 -> numeric result | PARTIAL | ABSTAIN`). Never trade safety invariants for a green test run.

Read long docs and specs by heading only (`rg -n '^#' README.md ROADMAP.md docs/`); do not dump whole files into context.

## The loop

1. **Scope before editing:** Locate the exact module, contract, and existing test file with `rg`. Check whether an active implementation spec exists before changing behavior.
2. **Fast inner loop:** Run targeted checks after each edit:
   ```sh
   uv run pytest tests/test_<target>.py -q --tb=short
   ```
   Filter long outputs (`| tail -n 80`) instead of printing full logs.
3. **Mutation check (required for guards, regexes, and rewards):** A weak guard or test can still pass. After tests go green, verify that an intentionally broken input (false negative, missing anchor, weight-loss delta, birth-weight leak, or negated value) actually fails the test or triggers `ABSTAIN`/`PARTIAL`.
4. **Full gate before finishing:**
   ```sh
   uv run pytest -q
   uv run ruff check .
   uv run mypy paracelsus_harness
   ```
   When editing `paracelsus_harness/specs/` or `paracelsus_harness/guards/`, also verify `tests/test_conformance.py` and `tests/test_spec_parity.py`. When editing dataset builders, run overlap verification (`validate_zero_overlap`) and inspect per-calculator counts.

## Hard invariants (never violate)

- **Never cheat the oracle:** Never weaken an existing assertion, relax a guard/negation regex, widen tolerance bounds, or skip tests to make a build pass unless explicitly instructed in writing.
- **Core Boundary Rule:** No RAG pipelines, external biomedical embeddings, or non-Apache-2.0 libraries in the core package.
- **Single source of truth for patterns/specs:** Reuse shared helpers (`paracelsus_harness/guards/anchors.py`, `paracelsus_harness/specs/units.json`, `paracelsus_harness/specs/physiology_bounds.json`, `paracelsus_harness/specs/model_compatibility.json`) instead of duplicating regexes or magic bounds.
- **Fail closed:** Ambiguous, missing, negated, or ungrounded clinical values must yield `ABSTAIN` or `PARTIAL` with explicit `answer_bounds` — never silently guessed numbers.
- **Stop after 2 failed attempts:** If two consecutive edits do not resolve a failure, stop and report the exact failing assertion, root cause candidates, and blocked assumption.

## Silent failures (pass without crashing)

- **Silent FAR creep:** Loosening clause boundaries or weight context rules (e.g., `"weight loss"`, `"birth weight"`, or adult age-group inference on `bmi`/`bsa_mosteller`) can pass unit tests while increasing FAR on real or unanswerable notes.
- **`PARTIAL` vs `is_unanswerable` conflation:** Mixing truly unanswerable notes with resumable `PARTIAL` states (or dropping `answer_bounds`) silently breaks downstream resume logic and reward shaping.
- **Collateral dataset stripping:** Aggressive sentence-stripping regexes can wipe valid inputs for related calculators (`0/N` dead slices) without raising an exception.
- **Silent prompt truncation & GBNF loops:** Sequences exceeding `max_length` or unbounded `raw_quotes` arrays (`maxItems` cap in `paracelsus_harness/schemas.py`) can clip JSON at `temp=0.0`.
- **Adapter/quantization mismatch:** Merging LoRA adapters onto 4-bit quantized weights (`merge_adapter + use_4bit`) or loading multimodal LoRA with `AutoModelForCausalLM` instead of `AutoModelForMultimodalLM` silently degrades or breaks weights.
- **Train/eval leakage:** Failing to exclude `sft_note_ids` from dev/eval/RL splits inflates metrics without error.

## Finding things fast

```sh
rg -n '^#' README.md ROADMAP.md docs/
rg -n 'def |class ' paracelsus_harness/guards/ paracelsus_harness/training/
rg -n 'PARTIAL|ABSTAIN|GUARD_VERSION' paracelsus_harness/ tests/
```

| Task | Start from |
|---|---|
| Grounding / negation / anchor / weight context | `paracelsus_harness/guards/grounding.py`, `paracelsus_harness/guards/negation.py`, `paracelsus_harness/guards/anchors.py`, `tests/test_grounding_guard.py`, `tests/test_v041_hardening.py` |
| Physiology bounds & age profiles | `paracelsus_harness/guards/physiology.py`, `paracelsus_harness/specs/physiology_bounds.json`, `tests/test_units_physiology.py` |
| JSON Schema / GBNF & `raw_quotes` caps | `paracelsus_harness/schemas.py`, `tests/test_v041_hardening.py` |
| LiteRTAdapter & runtime compatibility | `paracelsus_harness/adapters/litert_lm.py`, `paracelsus_harness/compatibility.py`, `paracelsus_harness/specs/model_compatibility.json`, `tests/test_litert_adapter.py` |
| Unit aliases and spec parity | `paracelsus_harness/specs/units.json`, `paracelsus_harness/specs/boolean_anchors.json`, `tests/test_conformance.py`, `tests/test_spec_parity.py` |
| Reward shaping and dataset splits | `paracelsus_harness/training/grpo_reward.py`, `scripts/build_abstain_lora_dataset.py`, `tests/test_grpo_reward.py` |
| Colab / serving / HF staging | [references/ml-loop.md](references/ml-loop.md), [references/errors.md](references/errors.md), `scripts/publish_hf_adapters.py` |

## Where to read more

| For | Open |
|---|---|
| Common test, guard, LiteRT, serving, and Colab failures | [references/errors.md](references/errors.md) |
| SFT / DPO / Stage 3 Colab workflow and `0 CU` preflight | [references/ml-loop.md](references/ml-loop.md) |
| Evaluation protocol & `v0.4.0` 2x2 report | `docs/EVALUATION_PROTOCOL.md`, `docs/ablation_v0.4/report.md` |
