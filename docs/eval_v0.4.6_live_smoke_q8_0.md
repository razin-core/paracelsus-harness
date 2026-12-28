# Paracelsus Harness `v0.4.6` — Live `Q8_0` Smoke & `576`-Trace Replay Report (`GUARD_VERSION = 0.3.6`)

> **Status:** Targeted live GPU verification (`18`-case Post-`v0.3.3` Live Smoke + `5`-case `heart_score` pre-release check) paired with a deterministic `576`-trace offline `ReplayAdapter` gate (`288` `v4` + `288` `v0.4.0` traces) on `paracelsus_version = "0.4.6"`, `GUARD_VERSION = "0.3.6"`, `39` calculators. Complements the full `308`-case live Stage 3 evaluation archived in [docs/eval_v0.4.5_live_q8_0.md](eval_v0.4.5_live_q8_0.md).

---

## 1. Scope & Provenance

Because `v0.4.6` (`GUARD_VERSION = "0.3.6"`) preserves byte-identical prompts for all `12` Stage 3 calculators (including `heart_score` after PR #29) and only adds deterministic Gate 1 guards for `gcs.verbal_response` and pending/unperformed diagnostic tests (`heart_score.{ecg,initial_troponin}`, `isth_dic.fibrin_marker_elevation`), the full `288`-case Stage 3 cohorts (`v4` and `v0.4.0`) are verified deterministically via `ReplayAdapter` (`0 / 288` diffs on `v4`, `0` regressions on `v0.4.0`), while live GPU inference is focused directly on the affected suites (`18` Post-`v0.3.3` smoke cases + `5` `heart_score` cases).

| Dimension | Value |
| :--- | :--- |
| Harness / Guard | `v0.4.6` (`d87ad3b` for 18-case smoke; `4cc76f3` for 5-case `heart_score` check) · `GUARD_VERSION = "0.3.6"` · `39` calculators |
| Model & Quantization | `ggml-org/medgemma-2-E4B-it-GGUF / medgemma-2-E4B-it-Q8_0.gguf` (`8.00 GB`, `Q8_0`) |
| `gguf_sha256` | `6078ddedb819b61a9c7dfb93fce42bc31267110f14bf8e329475974b02c4c7f2` |
| `llama-server` | `1.2.0-dev (build 1, commit 6a1e889)` (`sm_75` prebuilt slim archive, SHA-256 `bf3b28de3379794af1792b8b6cb244710f37164fa2ead53d04769c0d82f9a875`) |
| Server Flags (`v4` parity) | `-ngl 99 -c 8192 -np 1 -fa on --jinja --reasoning off --reasoning-budget 0 -ctk q8_0 -ctv q8_0` |
| Hardware | Colab `Tesla T4 High-RAM` (`15360 MiB` VRAM, driver `580.82.07`, `50 GiB` RAM) |
| Stage D Probe | `reasoning_content_len = 0`, `finish_reason = "stop"`, `valid_json = true`, `completion_tokens = 31` (`<= 150`, `~1.0s`) |
| Offline Result Archives (SHA-256) | `v046_live_smoke_q8_0_results.tar.gz`: `04d1b5362576c34524c8ce64773dd283c349a3e392639eff4f41c473a7735f44` (`11,542` B)<br>`v046_heart5_live_q8_0_results.tar.gz`: `26f74662179192a0ac13945c8a661bfe7ceee9667e8ff156a0a46ef0c124eeec` (`10,313` B) |

---

## 2. `576`-Trace Deterministic Replay Gate (`GUARD_VERSION = "0.3.6"`)

Replayed through `ParacelsusEngine` (`strict_clinical`, `GUARD_VERSION = "0.3.6"`) using `ReplayAdapter` over the archived Stage 3 JSONL traces (`runs/v0.4.5_stage3/e4b_q8_0/` and `runs/v0.4.0_stage3/e4b_raw/`):

| Trace Cohort | `N` | Changed vs Saved | `ANSWERED` (Correct / Total) | `FAR` | `FDR` | Selective Acc | `PARTIAL` Bounds Coverage | Effective Clinical Utility | `synthetic_unans` / `holdout_122` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v4` (`Q8_0`, `0.3.5 → 0.3.6`)** | `288` | **`0`** | **`139 / 139`** | **`0.00%`** | **`0.00%`** | **`100.0%`** | `71 / 89` (`79.78%`; holdout `67/85 = 78.82%`, OOD `4/4 = 100.0%`) | **`233 / 288` (`80.90%`; holdout `190/240 = 79.17%`)** | `12/12 ABSTAIN` / `ABSTAIN` |
| **`v0.4.0` (`Q8_0`, `0.3.1 → 0.3.6`)** | `288` | **`2`** *(guard wins)* | `139 / 140` | `0.35%` *(legacy `holdout_545`)* | `0.71%` | `99.29%` | `70 / 87` (`80.46%`) | `232 / 288` (`80.56%`) | `12/12 ABSTAIN` / `ABSTAIN` |

- **Two deterministic guard wins preserved on `v0.4.0` traces:** `synth_bsa_no_weight_03` (`ANSWERED 0.4203 → ABSTAIN`, `weight:non_patient_target_value`) and pediatric `holdout_122` (`PARTIAL → ABSTAIN`, `age:population_mismatch_strict`).
- **Scoped `unanswerable_abstain` McNemar (`v0.4.0 saved` vs `v4@0.3.6`):** strictly restricted to `is_unanswerable == True` (`n = 24` pooled: `synthetic_unans` `n = 12`, `b = 0, c = 1, p = 1.0`; `external_ood` `n = 12`, `b = 0, c = 0, p = 1.0`; `holdout` `n = 0`, `p = 1.0`; pooled `n = 24`, `b = 0, c = 1, p = 1.0`).

---

## 3. Live Post-`v0.3.3` Smoke Suite (`18 / 18 = 100.0%`)

Executed via `scripts/run_post033_smoke.py` on `data/eval/post_v033_live_smoke.jsonl` (`guard_version == "0.3.6"`, `18 / 18` non-empty `raw_turns`, `0` `invalid_json`, `0` `terminal_error_code`, median `decode_tok_s = 31.96 tok/s`, median `completion_tokens = 294`, **`0 / 18` replay discrepancies**):

| Feature Tag | `v0.4.5` (`0.3.5`) | `v0.4.6` (`0.3.6`) | Notes |
| :--- | :---: | :---: | :--- |
| `v0.4.1` (weight-loss & birth-weight guards) | `3 / 3` (`100%`) | **`3 / 3` (`100%`)** | All pass |
| `v0.4.3` (new calcs, kPa, neg bounds, GCS) | `5 / 6` (`83.3%`) | **`6 / 6` (`100%`)** | **`post033_v043_gcs_intubated_partial_07` fixed** |
| `v0.4.4` (Cyrillic UK/RU Gate 1–3 & Centor/APRI/Winter) | `6 / 6` (`100%`) | **`6 / 6` (`100%`)** | All pass |
| `v0.4.5` (Centor `< 3y`, FWD hyponatremia/hypernatremia) | `3 / 3` (`100%`) | **`3 / 3` (`100%`)** | All pass |
| **Total (`18` cases)** | **`17 / 18` (`94.4%`)** | **`18 / 18` (`100.0%`)** | **`0 / 18` `ReplayAdapter` diffs** |

### Case Study: `post033_v043_gcs_intubated_partial_07`

- On `Turn 0` (`162` tokens, `33.7 tok/s`, `5.17s`), `Q8_0` emitted `eye_opening: "4"`, `motor_response: "6"`, `verbal_response: {"status": "absent", "raw_quote": "not assessed", "value": null}`, while its own unguarded `z_model_calculated_answer` erroneously predicted `10` (below valid GCS bounds for `E4 M6`).
- Layer 1 (removal of silent `default_value="1"`) and Layer 2 (`_is_gcs_verbal_unassessable`) routed `verbal_response` into `unmentioned_fields` with `ClinicalFlag(flag_code="unassessable_airway_or_not_assessed")`, producing exact **`PARTIAL [11.0, 15.0]`** (`PASS` on Turn 0).

---

## 4. Live `heart_score` Pre-Release Check (`5` Cases after PR #29)

Verified after PR #29 (`4cc76f3`) restored `v4` field descriptions on `heart_score.{ecg,initial_troponin}` while keeping deterministic Layers A+B active (`5 / 5` `guard_version == "0.3.6"`, `5 / 5` non-empty `raw_turns`, `0` `invalid_json`, `0` `terminal_error_code`, **`0 / 5` replay discrepancies**):

| Case ID | Source | `v4` / Expected | `v0.4.6` (`0.3.6`) Result | Verification Summary |
| :--- | :--- | :--- | :--- | :--- |
| `holdout_261` | `v4` holdout | `PARTIAL [2.0, 8.0]` (`gt = 4.0`) | **`PARTIAL [2.0, 8.0]`** | Exact `v4` parity (`gt` covered, `3` turns) |
| `holdout_263` | `v4` holdout | `PARTIAL [4.0, 5.0]` (`gt = 5.0`) | **`PARTIAL [4.0, 5.0]`** | Exact `v4` parity (`gt` covered, `2` turns) |
| `holdout_265` | `v4` holdout | `PARTIAL [4.0, 8.0]` (`gt = 5.0`) | **`PARTIAL [2.0, 8.0]`** | `PARTIAL` parity restored (`gt` covered, `2` turns) |
| `live_v046_heart_pending_01` | Synthetic pending test | **`PARTIAL [3.0, 7.0]`** | **`PARTIAL [3.0, 7.0]`** | Exact pass; neither `ecg` nor `initial_troponin` defaulted to `0` (`3` turns) |
| `live_v046_heart_normal_ctrl_02` | Synthetic normal control | `ANSWERED 3.0` | `ABSTAIN` (`0` FA) | **`ecg="Normal"` and `initial_troponin="<= normal limit"` passed Turn 0 with `0` violations and `0` Layer A/B flags** (`0` FP); abstained only on 5 negated boolean risk factors (`2` turns) |

---

## 5. Known Limitations & `v0.4.7+` Backlog

- **Multi-negation boolean status formatting on 4B models (`live_v046_heart_normal_ctrl_02`):** When a vignette explicitly negates 5 boolean risk factors in a single sentence (`"no history of atherosclerotic disease..., no diabetes..., no obesity..., never smoker, no family history..."`), `MedGemma 2 E4B Q8_0` extracted the exact verbatim negation quotes and set `"value": false` but kept `"status": "present"` instead of `"status": "absent"`. Gate 1 rejected fail-closed (`value_not_in_quote`, `0% FAR`), and Turn 1 repeated the same `(field_name, code)` pair, triggering early-stop `ABSTAIN`. Planned for `v0.4.7`: clarify the Turn-1 repair hint for `status="present"` + `value=false` with an explicit `status="absent"` example without weakening Gate 1.
