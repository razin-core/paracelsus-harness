# Working with paracelsus-harness

`paracelsus-harness` is a fail-closed, Apache-2.0 clinical calculation harness — not a general medical chatbot or RAG app. A passing `pytest` run is necessary, never sufficient. Read the matching guide before editing code.

| To work on | Read |
|---|---|
| Guards, engine, specs, LiteRTAdapter, compatibility matrix, tests | [.agents/skills/paracelsus-harness/SKILL.md](.agents/skills/paracelsus-harness/SKILL.md) |
| Datasets, SFT/DPO/GRPO training, Colab scripts, Stage 3 eval runs | [.agents/skills/paracelsus-harness/SKILL.md](.agents/skills/paracelsus-harness/SKILL.md), then [.agents/skills/paracelsus-harness/references/ml-loop.md](.agents/skills/paracelsus-harness/references/ml-loop.md) |
| Failing tests, guard regressions, LiteRT/Colab/serving errors | [.agents/skills/paracelsus-harness/references/errors.md](.agents/skills/paracelsus-harness/references/errors.md) |

## Hard stop rules (expensive mistakes)

1. **Core Boundary Rule:** Keep the core strictly Apache-2.0 and deterministic. Never add Layer 2 RAG, embedding models, orchestrators, or non-Apache-2.0 / gated dependencies to the core.
2. **No blind GPU spend:** Never launch paid Colab/GPU training or eval before running `0 CU` local preflight checks (`pytest`, dataset dry-run, overlap check, `sanity5` parity) and verifying `colab sessions` is empty.
3. **Two-attempt cap:** If the same check or test fails twice after your fix, stop immediately. Report the exact error, hypothesis, and diff instead of hacking tests or adding workarounds.
