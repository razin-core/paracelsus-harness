# Common failures and fixes

Search this table with plain words from the symptom or error. Most expensive failures come first.

| Seen | Cause | Fix |
|---|---|---|
| Paid Colab run fails mid-setup on syntax, missing file, or bad config | Local preflight was skipped before provisioning GPU | Run `0 CU` local preflight (`pytest`, `bash -n`, dry-run, `sanity5`) first; verify `colab sessions` is empty |
| `sanity5` returns `0/5` valid JSON and burns ~48s per case on `llama-server` | Missing `--reasoning-budget 0` (model spends token budget in `<thought>`) | Always pass `--port 18080 --ctx-size 8192 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --reasoning-budget 0` |
| `curl: (22) 404` probing `llama-server` on port `8080` in Colab | Colab internal proxy occupies port `8080` | Bind `llama-server` to `--host 127.0.0.1 --port 18080` |
| Remote Colab bash script dies immediately when stopping `llama-server` | `pkill -f llama-server` matches the outer SSH command string | Use `pkill -x llama-server` strictly |
| `colab ssh` fails with `HTTP 429` right after long GGUF conversion | Transient Colab control-plane rate limit | Retry `colab ssh` (`6x15s`, `--force` on attempt >= 2) and combine each arm into one SSH call |
| `colab upload` fails, hangs, or truncates large archives | Built-in upload size/stability limits | Stream over SSH (`colab ssh ... "cat > dst" < src`) and verify exact byte size on both ends (`wc -c`) |
| Standalone LoRA fails to load or drops keys on `AutoModelForCausalLM` | Multimodal Gemma 4 / MedGemma 2 weights live under `model.language_model.layers.*` | Load with `AutoModelForMultimodalLM` + `AutoProcessor` (`transformers>=5.5.0` for E2B, `>=5.16.1` for E4B) |
| `0/N` samples for specific calculators (`bmi`, `bsa_mosteller`, `corrected_calcium`) after dataset build | Over-broad `_strip_analyte_sentences()` collateral stripping | Inspect per-calculator slice counts immediately after build; narrow strip patterns and add a regression test |
| Eval metrics look suspiciously high or overlap check fails | `sft_note_ids` leaked into dev/eval/RL split | Enforce `sft_note_ids` exclusion in `scripts/build_abstain_lora_dataset.py` and run `validate_zero_overlap` |
| Severe quality drop after exporting SFT/DPO LoRA checkpoint | `merge_adapter` combined with `use_4bit` quantized weights | Block `merge_adapter + use_4bit`; merge only in 16-bit (`bf16`/`fp16`) or keep adapter standalone |
| `e2b_sft_v3` or small model truncates JSON in `raw_quotes` loop (`holdout_279`) | Unbounded `raw_quotes` array under GBNF at `temp=0.0` | Keep `maxItems` cap on `raw_quotes` in `paracelsus_harness/schemas.py` (`maxItems=8`) |
| Adult `bmi`/`bsa_mosteller` accepts `"4 kg"` weight loss or `"3200 g"` birth weight | Missing left/right context exclusion or adult age profile inference | Keep Gate 1 weight context exclusion in `grounding.py` and adult-only age inference in `physiology.py` (`GUARD_VERSION >= 0.3.2`) |
| `LiteRTAdapter` spends 2 turns on `DEADLINE_EXCEEDED` / `RESOURCE_EXHAUSTED` | Broad exception swallow without terminal error propagation | Use narrow `_classify_terminal_runtime_error` and `AdapterResponse.terminal_error_code` for 1-turn `ABSTAIN` |
| `scripts/run_external_ood.py --backend litert` raises `TypeError` | Unexpected `model_id=` kwarg passed to `LiteRTAdapter` | Pass only `model_path` and `backend` to `LiteRTAdapter`; pass `model_id` to `ParacelsusEngine` |
| `PARTIAL` note misclassified as hard `ABSTAIN` (or vice versa) | `is_unanswerable`, `PARTIAL`, and `answer_bounds` logic out of sync | Check state transitions in `paracelsus_harness/engine.py` and `paracelsus_harness/training/grpo_reward.py` |
