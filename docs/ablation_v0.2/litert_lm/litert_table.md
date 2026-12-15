# LiteRT-LM Holdout Evaluation (`N = 240`, `benchmark_zero_fill`)

- **Runtime:** `litert-lm==0.20.1` (`medgemma-2-e4b-it.litertlm`, `2-core ARM64 CPU`, `XNNPACK`)
- **Memory & Speed:** `VmHWM = 5.00 GiB`, `VmSwap = 0.00 GiB`, `4.23 tok/s`
- **Decoding Config:** `NoRepeatNgramConfig(6, 16)`, `max_num_tokens = 8192`, `max_tokens = 1024`, `include_max_length = False`, commit `2e35260`

| Model | Mode | N | Overall Acc (95% CI) | Coverage | Acc-on-Answered | FAR (all, 95% CI) | FDR (ans, 95% CI) | Repair Net | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `litert-community/medgemma-2-e4b-it-litert-lm` | **M1** | 240 | 21.2% (16.5–26.9%) | 84.6% | 25.1% | 63.3% (57.1–69.2%) | 74.9% (68.5–80.3%) | — | 140330 |
| `litert-community/medgemma-2-e4b-it-litert-lm` | **M2** | 240 | 53.8% (47.4–59.9%) | 56.7% | 94.9% | 2.9% (1.4–5.9%) | 5.1% (2.5–10.2%) | — | 140330 |
| `litert-community/medgemma-2-e4b-it-litert-lm` | **M3** | 240 | 70.8% (64.8–76.2%) | 85.0% | 83.3% | 14.2% (10.3–19.1%) | 16.7% (12.2–22.4%) | +14 (41/-27) | 152880 |
