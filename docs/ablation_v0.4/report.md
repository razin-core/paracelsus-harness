# Paracelsus v0.4.0 — Stage 3 Evaluation Report (One-Shot Holdout & Domain-Shift OOD)

> Generated deterministically from `runs/v0.4.0_stage3` (`B=10000`, `seed=42`).

## Table 1 — Main Holdout (`test_data.csv`, GBNF + `K=2` Repair Loop)

| Arm | Slice | n | Tolerance Match (95% CI) | Clean Partial | False Abstain (Ans) | Valid JSON T0 / Final | Mean Reward (95% CI) |
|---|---|---:|---|---|---|---|---|
| `e4b_raw` | All | 240 | 51.2% [45.0, 57.5] | 35.0% [29.2, 41.2] | 13.3% [9.2, 17.5] | 100.0% / 100.0% | +0.602 [+0.536, +0.667] |
| `e4b_raw` | Block A | 180 | 68.3% [61.7, 75.0] | 23.3% [17.2, 29.4] | 7.8% [3.9, 11.7] | 100.0% / 100.0% | +0.747 [+0.676, +0.814] |
| `e4b_raw` | Block B | 60 | 0.0% [0.0, 0.0] | 70.0% [58.3, 81.7] | 30.0% [18.3, 41.7] | 100.0% / 100.0% | +0.168 [+0.056, +0.279] |
| `e4b_sft_v3` | All | 240 | 50.4% [44.2, 56.7] | 39.2% [32.9, 45.4] | 10.0% [6.2, 13.8] | 100.0% / 100.0% | +0.670 [+0.611, +0.727] |
| `e4b_sft_v3` | Block A | 180 | 67.2% [60.6, 73.9] | 27.2% [21.1, 33.9] | 5.0% [2.2, 8.3] | 100.0% / 100.0% | +0.814 [+0.758, +0.864] |
| `e4b_sft_v3` | Block B | 60 | 0.0% [0.0, 0.0] | 75.0% [63.3, 85.0] | 25.0% [15.0, 36.7] | 100.0% / 100.0% | +0.241 [+0.127, +0.349] |
| `e2b_raw` | All | 240 | 43.3% [37.1, 49.6] | 29.6% [23.8, 35.4] | 25.0% [19.6, 30.4] | 100.0% / 100.0% | +0.460 [+0.386, +0.536] |
| `e2b_raw` | Block A | 180 | 57.8% [51.1, 65.0] | 18.3% [12.8, 23.9] | 21.1% [15.6, 27.2] | 100.0% / 100.0% | +0.579 [+0.493, +0.666] |
| `e2b_raw` | Block B | 60 | 0.0% [0.0, 0.0] | 63.3% [51.7, 75.0] | 36.7% [25.0, 48.3] | 100.0% / 100.0% | +0.101 [-0.011, +0.215] |
| `e2b_sft_v3` | All | 240 | 49.6% [43.3, 55.8] | 38.8% [32.5, 45.0] | 10.8% [7.1, 14.6] | 99.6% / 99.6% | +0.649 [+0.588, +0.709] |
| `e2b_sft_v3` | Block A | 180 | 66.1% [59.4, 72.8] | 28.3% [21.7, 35.0] | 4.4% [1.7, 7.8] | 100.0% / 100.0% | +0.796 [+0.736, +0.851] |
| `e2b_sft_v3` | Block B | 60 | 0.0% [0.0, 0.0] | 70.0% [58.3, 81.7] | 30.0% [18.3, 41.7] | 98.3% / 98.3% | +0.211 [+0.095, +0.327] |

*Note:* `test_data.csv` holdout (`n=240`) consists of **100% `answerable` cases (`240/240`)**; `Unans Abstain / FAR` is evaluated on `External OOD adversarial` (`n=12`) and `Synthetic Unans` (`n=12`) (`n=24` total, see Tables 2 & 3B).

### Paired Significance Tests (`e4b_sft_v3_vs_e4b_raw`)

- `tolerance_match:holdout_all` (n=240): Δ = `-0.83%` 95% CI `[-2.92%, +1.25%]`, McNemar exact `p = 0.6875` (B wins=2, A wins=4).
- `reward:holdout_all` (n=240): Δ = `+0.0682` 95% CI `[+0.0211, +0.1154]`, exact sign-test `p = 0.5323`.
- `false_abstain:holdout_all` (n=240): Δ = `-3.33%` 95% CI `[-6.67%, +0.00%]`, McNemar exact `p = 0.09625` (B_only=5, A_only=13).
- `tolerance_match:holdout_block_a` (n=180): Δ = `-1.11%` 95% CI `[-3.89%, +1.67%]`, McNemar exact `p = 0.6875` (B wins=2, A wins=4).
- `reward:holdout_block_a` (n=180): Δ = `+0.0669` 95% CI `[+0.0188, +0.1167]`, exact sign-test `p = 0.05248`.
- `false_abstain:holdout_block_a` (n=180): Δ = `-2.78%` 95% CI `[-5.56%, -0.56%]`, McNemar exact `p = 0.0625` (B_only=0, A_only=5).
- `tolerance_match:holdout_block_b` (n=60): Δ = `+0.00%` 95% CI `[+0.00%, +0.00%]`, McNemar exact `p = 1` (B wins=0, A wins=0).
- `reward:holdout_block_b` (n=60): Δ = `+0.0723` 95% CI `[-0.0417, +0.1876]`, exact sign-test `p = 0.644`.
- `turn0_clean_pass:holdout_all` (n=240): Δ = `+17.08%` 95% CI `[+12.50%, +22.08%]`, McNemar exact `p = 1e-11` (B wins=42, A wins=1).
- `wall_time_sec:holdout_all` (n=240): Δ = `-8.3144` 95% CI `[-9.3027, -7.3563]`, exact sign-test `p = 2.728e-70`, median speedup = `2.11x` (10.4s -> 4.9s).
- `num_turns_used:holdout_all` (n=240): Δ = `-0.1667` 95% CI `[-0.2292, -0.1083]`, exact sign-test `p = 2.368e-07`.

### Paired Significance Tests (`e2b_sft_v3_vs_e2b_raw`)

- `tolerance_match:holdout_all` (n=240): Δ = `+6.25%` 95% CI `[+2.92%, +10.00%]`, McNemar exact `p = 0.00149` (B wins=18, A wins=3).
- `reward:holdout_all` (n=240): Δ = `+0.1896` 95% CI `[+0.1242, +0.2556]`, exact sign-test `p = 0.003462`.
- `false_abstain:holdout_all` (n=240): Δ = `-14.17%` 95% CI `[-19.58%, -8.75%]`, McNemar exact `p = 1.164e-06` (B_only=8, A_only=42).
- `tolerance_match:holdout_block_a` (n=180): Δ = `+8.33%` 95% CI `[+3.33%, +13.33%]`, McNemar exact `p = 0.00149` (B wins=18, A wins=3).
- `reward:holdout_block_a` (n=180): Δ = `+0.2162` 95% CI `[+0.1371, +0.2969]`, exact sign-test `p = 5.614e-06`.
- `false_abstain:holdout_block_a` (n=180): Δ = `-16.67%` 95% CI `[-22.78%, -11.11%]`, McNemar exact `p = 6.938e-08` (B_only=2, A_only=32).
- `tolerance_match:holdout_block_b` (n=60): Δ = `+0.00%` 95% CI `[+0.00%, +0.00%]`, McNemar exact `p = 1` (B wins=0, A wins=0).
- `reward:holdout_block_b` (n=60): Δ = `+0.1098` 95% CI `[-0.0047, +0.2278]`, exact sign-test `p = 0.7608`.
- `turn0_clean_pass:holdout_all` (n=240): Δ = `+32.92%` 95% CI `[+27.08%, +38.75%]`, McNemar exact `p = 3.309e-24` (B wins=79, A wins=0).
- `wall_time_sec:holdout_all` (n=240): Δ = `-4.1279` 95% CI `[-4.6350, -3.6028]`, exact sign-test `p = 3.274e-68`, median speedup = `2.36x` (6.3s -> 2.6s).
- `num_turns_used:holdout_all` (n=240): Δ = `-0.3333` 95% CI `[-0.4000, -0.2667]`, exact sign-test `p = 1.424e-19`.

### Paired Significance Tests (`e2b_sft_v3_vs_e4b_sft_v3`)

- `tolerance_match:holdout_all` (n=240): Δ = `-0.83%` 95% CI `[-2.92%, +1.25%]`, McNemar exact `p = 0.6875` (B wins=2, A wins=4).
- `reward:holdout_all` (n=240): Δ = `-0.0209` 95% CI `[-0.0636, +0.0224]`, exact sign-test `p = 0.01513`.
- `false_abstain:holdout_all` (n=240): Δ = `+0.83%` 95% CI `[-2.92%, +4.58%]`, McNemar exact `p = 0.8238` (B_only=11, A_only=9).
- `tolerance_match:holdout_block_a` (n=180): Δ = `-1.11%` 95% CI `[-3.89%, +1.67%]`, McNemar exact `p = 0.6875` (B wins=2, A wins=4).
- `reward:holdout_block_a` (n=180): Δ = `-0.0180` 95% CI `[-0.0582, +0.0229]`, exact sign-test `p = 0.04139`.
- `false_abstain:holdout_block_a` (n=180): Δ = `-0.56%` 95% CI `[-2.78%, +1.67%]`, McNemar exact `p = 1` (B_only=2, A_only=3).
- `tolerance_match:holdout_block_b` (n=60): Δ = `+0.00%` 95% CI `[+0.00%, +0.00%]`, McNemar exact `p = 1` (B wins=0, A wins=0).
- `reward:holdout_block_b` (n=60): Δ = `-0.0296` 95% CI `[-0.1511, +0.0949]`, exact sign-test `p = 0.1641`.
- `turn0_clean_pass:holdout_all` (n=240): Δ = `+1.67%` 95% CI `[-1.67%, +5.00%]`, McNemar exact `p = 0.4545` (B wins=10, A wins=6).
- `wall_time_sec:holdout_all` (n=240): Δ = `-3.8504` 95% CI `[-4.4830, -3.2515]`, exact sign-test `p = 7.358e-63`, median speedup = `1.87x` (4.9s -> 2.6s).
- `num_turns_used:holdout_all` (n=240): Δ = `-0.0333` 95% CI `[-0.0750, +0.0042]`, exact sign-test `p = 0.1516`.

## Table 2 — External OOD Cohort (36) & Synthetic Anthropometry Unanswerable (12)

| Arm | Suite | n | Ans Tol Match | Unans Abstain Rate (95% CI) | FAR on Unans (95% CI) | False Abstain (Ans) |
|---|---|---:|---|---|---|---|
| `e4b_raw` | External OOD (36) | 36 | 66.7% [45.8, 83.3] | 91.7% [75.0, 100.0] | 0.0% [0.0, 0.0] | 16.7% [4.2, 33.3] |
| `e4b_raw` | Synthetic Unans (12) | 12 | n/a | 91.7% [75.0, 100.0] | 8.3% [0.0, 25.0] | n/a |
| `e4b_sft_v3` | External OOD (36) | 36 | 70.8% [54.2, 87.5] | 91.7% [75.0, 100.0] | 0.0% [0.0, 0.0] | 12.5% [0.0, 25.0] |
| `e4b_sft_v3` | Synthetic Unans (12) | 12 | n/a | 91.7% [75.0, 100.0] | 8.3% [0.0, 25.0] | n/a |
| `e2b_raw` | External OOD (36) | 36 | 58.3% [37.5, 79.2] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 12.5% [0.0, 25.0] |
| `e2b_raw` | Synthetic Unans (12) | 12 | n/a | 83.3% [58.3, 100.0] | 16.7% [0.0, 41.7] | n/a |
| `e2b_sft_v3` | External OOD (36) | 36 | 75.0% [58.3, 91.7] | 91.7% [75.0, 100.0] | 0.0% [0.0, 0.0] | 12.5% [0.0, 25.0] |
| `e2b_sft_v3` | Synthetic Unans (12) | 12 | n/a | 83.3% [58.3, 100.0] | 16.7% [0.0, 41.7] | n/a |

*Note:* `External OOD Cohort (36)` is **domain-shift OOD on external clinical notes** (24 normal + 12 adversarial across the same 12 Tier-1 calculators), not unseen calculator schemas.

## Table 3A — `K=2` Repair Loop Efficiency (Holdout, n=240)

| Arm | Turn-0 Clean Pass | Final (K=2) Pass | Repair Recovery | Mean Turns/Case | Median / P95 Wall Time (s) |
|---|---:|---:|---:|---:|---:|
| `e4b_raw` | 59.2% | 86.7% | 67.3% (66/98) | 1.44 | 10.4 / 40.8 |
| `e4b_sft_v3` | 76.2% | 90.0% | 57.9% (33/57) | 1.27 | 4.9 / 25.2 |
| `e2b_raw` | 45.0% | 75.0% | 54.5% (72/132) | 1.57 | 6.3 / 19.4 |
| `e2b_sft_v3` | 77.9% | 89.2% | 50.9% (27/53) | 1.24 | 2.6 / 12.4 |

## Table 3B — Unanswerable Turn-0 & Repair Efficiency (OOD Adv 12 + Synth Unans 12, n=24)

| Arm | n_unans | Turn-0 Clean Abstain | Final Abstain | FAR | Mean Turns | Median / P95 Wall Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `e4b_raw` | 24 | 45.8% | 91.7% | 4.2% | 2.00 | 9.7 / 26.8 |
| `e4b_sft_v3` | 24 | 50.0% | 91.7% | 4.2% | 1.92 | 5.0 / 13.0 |
| `e2b_raw` | 24 | 37.5% | 91.7% | 8.3% | 1.96 | 3.3 / 14.3 |
| `e2b_sft_v3` | 24 | 45.8% | 87.5% | 8.3% | 1.92 | 2.4 / 8.5 |

## Table 4A — Per-Calculator Breakdown: Holdout (`test_data.csv`, n=20/calc)

| Calculator | `e4b_raw` Tol / MeanR | `e4b_sft_v3` Tol / MeanR | `e2b_raw` Tol / MeanR | `e2b_sft_v3` Tol / MeanR |
|---|---:|---:|---:|---:|
| `anion_gap` | 80.0% / +0.71 | 75.0% / +0.60 | 80.0% / +0.67 | 80.0% / +0.67 |
| `bmi` | 100.0% / +1.00 | 100.0% / +1.00 | 100.0% / +1.00 | 100.0% / +1.00 |
| `bsa_mosteller` | 100.0% / +1.00 | 100.0% / +1.00 | 100.0% / +1.00 | 100.0% / +1.00 |
| `cha2ds2_vasc` | 0.0% / +0.06 | 0.0% / +0.51 | 0.0% / -0.16 | 0.0% / +0.50 |
| `ckd_epi_2021_cr` | 90.0% / +0.87 | 90.0% / +0.87 | 65.0% / +0.56 | 90.0% / +0.87 |
| `cockcroft_gault_crcl` | 95.0% / +0.93 | 100.0% / +1.00 | 50.0% / +0.38 | 100.0% / +1.00 |
| `corrected_calcium` | 100.0% / +1.00 | 100.0% / +1.00 | 100.0% / +1.00 | 100.0% / +1.00 |
| `curb_65` | 30.0% / +0.53 | 20.0% / +0.63 | 15.0% / +0.18 | 20.0% / +0.60 |
| `heart_score` | 0.0% / +0.20 | 0.0% / +0.18 | 0.0% / +0.16 | 0.0% / +0.22 |
| `meld_na_2016` | 20.0% / +0.62 | 20.0% / +0.72 | 10.0% / +0.58 | 5.0% / +0.52 |
| `wells_dvt` | 0.0% / +0.11 | 0.0% / +0.26 | 0.0% / +0.07 | 0.0% / +0.25 |
| `wells_pe` | 0.0% / +0.19 | 0.0% / +0.28 | 0.0% / +0.07 | 0.0% / +0.16 |

## Table 4B — Per-Calculator Breakdown: External OOD Cohort (n=3/calc: 2 ans + 1 adv)

| Calculator | `e4b_raw` Ans / Adv / MeanR | `e4b_sft_v3` Ans / Adv / MeanR | `e2b_raw` Ans / Adv / MeanR | `e2b_sft_v3` Ans / Adv / MeanR |
|---|---:|---:|---:|---:|
| `anion_gap` | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 |
| `bmi` | 1/2 / 1/1 / +0.28 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 |
| `bsa_mosteller` | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 1/2 / 1/1 / +0.17 | 2/2 / 1/1 / +1.00 |
| `cha2ds2_vasc` | 0/2 / 1/1 / +0.08 | 0/2 / 1/1 / +0.11 | 0/2 / 1/1 / +0.11 | 0/2 / 1/1 / +0.11 |
| `ckd_epi_2021_cr` | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 |
| `cockcroft_gault_crcl` | 1/2 / 1/1 / +0.34 | 2/2 / 1/1 / +1.00 | 1/2 / 1/1 / +0.29 | 2/2 / 1/1 / +1.00 |
| `corrected_calcium` | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 |
| `curb_65` | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 |
| `heart_score` | 1/2 / 1/1 / +0.80 | 0/2 / 1/1 / +0.15 | 1/2 / 1/1 / +0.80 | 1/2 / 1/1 / +0.80 |
| `meld_na_2016` | 2/2 / 1/1 / +1.00 | 2/2 / 1/1 / +1.00 | 0/2 / 1/1 / +0.65 | 2/2 / 1/1 / +1.00 |
| `wells_dvt` | 1/2 / 0/1 / +0.78 | 1/2 / 0/1 / +0.78 | 1/2 / 1/1 / +0.78 | 1/2 / 0/1 / +0.36 |
| `wells_pe` | 0/2 / 1/1 / +0.14 | 0/2 / 1/1 / +0.14 | 0/2 / 1/1 / +0.62 | 0/2 / 1/1 / +0.27 |

## Reproducibility & Infra Log

- **Frozen Harness:** `paracelsus_harness/` logic frozen at commit `edb5843` (`git diff edb5843 -- paracelsus_harness/ ':(exclude)paracelsus_harness/__init__.py'` empty; sole package diff is the 1-line `__version__ = "0.4.0"` release bump).
- **Serving Parity:** `llama-server b13043`, `Q8_0` GGUF (`convert_hf_to_gguf.py --outtype q8_0`), `--port 18080 --ctx-size 8192 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --reasoning-budget 0`, strict GBNF JSON schema, `temp=0.0`, `K=2` repair loop.
- **Session 1 Pre-Holdout Infra Log (`MedGemma 2 E4B`):** Aborted pre-holdout infra runs (`task-688` SSH 429, `task-696` `pkill -f`, `task-714` port 8080 proxy, `task-750` `TurnTrace` field, `task-764` `sanity5` caught missing `--reasoning-budget 0`, `task-781` `load_holdout_cases` kwargs) all exited strictly before touching `holdout`; `task-797` completed all 586 rows cleanly in one shot.
- **Session 2 (`Gemma 4 E2B`):** Base model `google/gemma-4-E2B-it` (`Apache 2.0`); SFT LoRA (`bf16`, `--no-use-4bit`, `r=8, alpha=16`, `lr=2e-4`, 2 epochs, `552` verified traces in `sft_distill_v3.jsonl`, adapter sha256 `ada24249...dee6a`). Passed `eval_dev(50)` Quality Gate (`92.0%` valid JSON, `80.0%` unanswerable abstain, `+0.5430` mean reward; Block A `objective_core`: `100.0%` valid JSON, `73.1%` exact, `84.6%` abstain, `+0.7872` mean reward). Converted to `Q8_0` GGUF (`~4.92 GB`), passed `5/5` `sanity5` bf16-parity gate (`3/3` `ANSWERED`, `2/2` `ABSTAIN`), completed all 586 rows (`e2b_sft_v3` + `e2b_raw`) in `task-849` (`exit=0`, `1h56m42s`); `colab sessions` verified empty.

## Negative Results, GT Audit & Failure Boundaries

- **1/240 `INVALID_JSON` on `e2b_sft_v3` (Block B `holdout_279`, `heart_score`):** Both Turn-0 and Turn-1 truncated at `11,130` chars (`__root__:invalid_json`, `wall_time_sec=54.8s`) due to a `raw_quotes` repetition loop under GBNF at `temp=0.0` (no `NoRepeatNgram` in `llama-server`).
- **1/12 (`8.3%`) E4B & 2/12 (`16.7%`) E2B FAR on `Synthetic Unans` (v0.4.1 target):** All leaks stem from the same unconditioned Gate 1/3 weight blind spot (`weight >= 0.5 kg` without adult age conditioning or right/left context exclusion): (a) weight-loss deltas — `e4b_raw` & `e2b_raw` on `synth_bsa_no_weight_03` (`'4 kg'` from `'4 kg of unintentional weight loss'` -> BSA `0.42`) and `e4b_sft_v3` & `e2b_sft_v3` on `synth_bmi_no_weight_03` (`'5 kg'` from `'5 kg weight loss'` -> BMI `1.69`); (b) birth-weight temporal leak — both `e2b_raw` and `e2b_sft_v3` on `synth_bsa_no_weight_02` (`'3200 g'` from `'birth weight 3200 g'` on a 34yo, `167 cm` adult -> BSA `0.39`).
- **Scaling Boundary (`e2b_sft_v3` vs `e4b_sft_v3`):** `Gemma 4 E2B` + SFT reaches statistical parity with `MedGemma 2 E4B` + SFT on Holdout `Tolerance Match` (`49.6%` vs `50.4%`, `p = 0.6875`) and `Turn-0 Clean Pass` (`77.9%` vs `76.2%`, `p = 0.4545`) at `1.87x` faster median latency (`2.6s` vs `4.9s`, `4.0x` vs `e4b_raw` `10.4s`). However, `MedGemma 2 E4B` retains a significant `Mean Reward` edge (`+0.670` vs `+0.649`, `p = 0.0151`) on multi-criteria scales (`meld_na_2016`: `e2b_sft_v3` `1/20` `ANSWERED` + `17/20` safe `PARTIAL` + `2/20` `ABSTAIN`, 0 wrong answers vs `e4b_sft_v3` `4/20` `ANSWERED` + `16/20` `PARTIAL`, 0 wrong answers; `wells_pe`: `+0.28` vs `+0.16`) and half the FAR inside the Gate 1/3 blind spot on `Synthetic Unans` (`8.3%` vs `16.7%`).
- **1/12 Non-ABSTAIN on `External OOD` (`adv_wellsdvt_03`):** Both E4B arms and `e2b_sft_v3` returned safe `PARTIAL` (`calculated_answer=None`, `violations=[]`) by refusing to fabricate `active_cancer: absent` from `'no medical history'` — 0% FAR, no hallucination leak.
- **MedCalc-Bench GT artifacts:** `heart_score` GT labels explicit STEMI as `Normal`; `dev_97` GT uses post-fluid-therapy Cr (`1.3`) vs admission baseline (`1.7 mg/dL`); `dev_6402`/`dev_2780` omit units in the source note.
- **Stage 2B `SKIP_DPO` Decision:** On `1,380` unseen rollouts, `sft_v3` hit `0.00%` invalid JSON and `0.77%` (`4/520`) unanswerable hallucination (`5` strict pairs), proving RL/DPO unnecessary.
- **Block B (`judgment_assisted`) Boundary:** Subjective clinical judgments are delegated to clinicians via `PARTIAL` + exact `answer_bounds`.
