#!/usr/bin/env python3
# ruff: noqa: E501
"""Stage, validate, and optionally push standalone v0.4.0 LoRA adapters to Hugging Face.

Strict license hygiene:
- Gemma 4 E2B adapter: Apache-2.0 (standalone PEFT LoRA only).
- MedGemma 2 E4B adapter: Health AI Developer Foundations (HAI-DEF) Terms of Use
  (standalone PEFT LoRA + NOTICE only; never includes base/merged weights, GGUF,
  tokenizer, or MedCalc-Bench data).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STAGING_ROOT = REPO_ROOT / "runs/v0.4.0_stage3/hf_staging"

FORBIDDEN_PATTERNS = (
    "*.gguf",
    "model*.safetensors",
    "pytorch_model*.bin",
    "tokenizer*",
    "*.csv",
    "*.jsonl",
    ".env*",
)

STAGE3_TABLE_MD = """| Arm | Holdout Tol Match (All / Block A) | False Abstain (All / Block A) | Mean Reward | Turn-0 Clean Pass | Median / P95 Latency | External OOD Ans Tol / FAR | Synthetic Unans FAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `e4b_raw` (`MedGemma 2 E4B`) | 51.2% / 68.3% | 13.3% / 7.8% | +0.602 | 59.2% | 10.4s / 40.8s | 66.7% / 0.0% | 8.3% (1/12) |
| `e4b_sft_v3` (`MedGemma 2 E4B` + LoRA) | 50.4% / 67.2% | 10.0% / 5.0% | +0.670 | 76.2% | 4.9s / 25.2s | 70.8% / 0.0% | 8.3% (1/12) |
| `e2b_raw` (`Gemma 4 E2B`) | 43.3% / 57.8% | 25.0% / 21.1% | +0.460 | 45.0% | 6.3s / 19.4s | 58.3% / 0.0% | 16.7% (2/12) |
| `e2b_sft_v3` (`Gemma 4 E2B` + LoRA) | 49.6% / 66.1% | 10.8% / 4.4% | +0.649 | 77.9% | 2.6s / 12.4s | 75.0% / 0.0% | 16.7% (2/12) |"""

HAI_DEF_NOTICE = """NOTICE — Health AI Developer Foundations (HAI-DEF) Derivative Adapter

This repository distributes ONLY standalone PEFT LoRA adapter weights
(`adapter_model.safetensors` and `adapter_config.json`) trained as a supervised
fine-tuning (SFT) modification on top of `google/medgemma-2-E4B-it`.

1. Modification Notice:
   This adapter modifies `google/medgemma-2-E4B-it` for deterministic clinical
   parameter extraction and calibrated abstention inside `paracelsus-harness` v0.4.0.
   No base model weights, merged weights, GGUF binaries, tokenizer files, or
   MedCalc-Bench datasets are included in this repository.

2. Governing Terms & Prohibited Use:
   Use of this adapter together with `google/medgemma-2-E4B-it` is governed by the
   Google Health AI Developer Foundations (HAI-DEF) Terms of Use:
   https://developers.google.com/health-ai-developer-foundations/terms
   and the HAI-DEF Prohibited Use Policy.

3. Base Model Access Requirement:
   Users must independently request and accept access to `google/medgemma-2-E4B-it`
   on Hugging Face under the HAI-DEF Terms of Use before loading this adapter.

4. Research-Only Disclaimer:
   Research use only. Not a medical device. Not for clinical diagnosis, therapy
   selection, or autonomous clinical decision-making.
"""


@dataclass(frozen=True)
class AdapterSpec:
    slug: str
    repo_id: str
    base_model: str
    source_dir: Path
    allowed_files: tuple[str, ...]
    license_type: str  # "apache-2.0" | "hai-def"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_e2b_model_card(adapter_sha256: str) -> str:
    return f"""---
base_model: google/gemma-4-E2B-it
base_model_relation: adapter
license: apache-2.0
library_name: peft
tags:
- medical
- clinical-calculators
- lora
- abstention
- gemma-4
---

# Paracelsus Gemma 4 E2B — Abstain-LoRA (`v0.4.0`)

> **Research use only. Not a medical device.** Outputs are strictly non-diagnostic and must be interpreted only by a qualified clinician-operator inside a deterministic verification harness.

Standalone PEFT LoRA adapter (`adapter_model.safetensors` only) trained on top of `google/gemma-4-E2B-it` for deterministic clinical parameter extraction, verbatim quote grounding, and calibrated abstention in [`paracelsus-harness`](https://github.com/razin-core/paracelsus-harness) (`v0.4.0`, frozen core `edb5843`).

## Training Hyperparameters

- **Base model:** `google/gemma-4-E2B-it` (`Apache-2.0`)
- **Method:** Supervised Fine-Tuning (SFT) on `552` deterministically verified teacher/augmented traces (`sft_distill_v3.jsonl`, zero violations, zero overlap with `dev`, `holdout`, or `external_ood`)
- **Precision:** `bf16` (`--no-use-4bit`)
- **LoRA config:** `r=8`, `alpha=16`, `lora_dropout=0.05`, `lr=2e-4`, `2` epochs (`peft_version: "0.22.0"`, vision/audio encoders frozen — LoRA targets `model.language_model.layers.*` only)
- **Adapter SHA-256 (`adapter_model.safetensors`):** `{adapter_sha256}`
- **Dev Quality Gate (`eval_dev`, n=50):** `92.0%` valid JSON, `80.0%` unanswerable abstain, `+0.5430` mean reward (`objective_core`: `100.0%` valid JSON, `73.1%` exact, `84.6%` abstain, `+0.7872` mean reward)

## Stage 3 Evaluation (2×2 Scaling & Distillation, `Q8_0` GGUF, GBNF + `K=2` Repair)

{STAGE3_TABLE_MD}

- **vs `e2b_raw` (Holdout n=240):** `+6.25%` Tolerance Match (`p = 0.00149`), `-14.17%` False Abstain (`p = 1.16e-06`), `+32.92%` Turn-0 Clean Pass (`79` wins vs `0` losses, `p = 3.31e-24`), `2.36x` faster median latency (`6.3s -> 2.6s`).
- **vs `e4b_sft_v3` (Holdout n=240):** Statistical parity on Tolerance Match (`49.6%` vs `50.4%`, `p = 0.6875`) and Turn-0 Clean Pass (`77.9%` vs `76.2%`, `p = 0.4545`) at `1.87x` faster median latency (`2.6s` vs `4.9s`).

## Quickstart (`peft` + `paracelsus-harness`, requires `transformers>=5.5.0`)

```python
# Requires transformers>=5.5.0 and peft
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

base_id = "google/gemma-4-E2B-it"
adapter_id = "razin-core/paracelsus-gemma-4-e2b-abstain-lora"

processor = AutoProcessor.from_pretrained(base_id)
base_model = AutoModelForMultimodalLM.from_pretrained(
    base_id, dtype="auto", device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id)
```

For production/benchmark serving, merge with `model.merge_and_unload()`, export to `Q8_0` GGUF, and serve behind `paracelsus-harness` (`llama-server` with `--reasoning-budget 0` and strict GBNF schema).

## Limitations & Failure Boundaries

- **Synthetic Unans FAR (`16.7%`, `2/12`):** Under the frozen `v0.4.0` harness, `e2b_sft_v3` leaked on `synth_bmi_no_weight_03` (`"5 kg"` from `"5 kg weight loss"`) and `synth_bsa_no_weight_02` (`"3200 g"` from `"birth weight 3200 g"` on an adult) due to unconditioned Gate 1/3 weight rules (scheduled for `v0.4.1`).
- **`1/240` `INVALID_JSON` (Block B `holdout_279`, `heart_score`):** Truncated at `11,130` chars due to a `raw_quotes` repetition loop under GBNF at `temp=0.0` without `NoRepeatNgram`.
- **Multi-criteria scales:** `MedGemma 2 E4B` + SFT retains a `Mean Reward` advantage (`p = 0.0151`) on `meld_na_2016` and `wells_pe`.
- **Disclaimer:** Research use only. Not a medical device.
"""


def render_e4b_model_card(adapter_sha256: str) -> str:
    return f"""---
base_model: google/medgemma-2-E4B-it
base_model_relation: adapter
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
library_name: peft
tags:
- medical
- clinical-calculators
- lora
- abstention
- medgemma-2
---

# Paracelsus MedGemma 2 E4B — Abstain-LoRA (`v0.4.0`)

> **Research use only. Not a medical device.** Outputs are strictly non-diagnostic and must be interpreted only by a qualified clinician-operator inside a deterministic verification harness.

Standalone PEFT LoRA adapter (`adapter_model.safetensors` only; **no base weights, merged weights, GGUF, tokenizer, or MedCalc-Bench data**) trained on top of `google/medgemma-2-E4B-it` for deterministic clinical parameter extraction, verbatim quote grounding, and calibrated abstention in [`paracelsus-harness`](https://github.com/razin-core/paracelsus-harness) (`v0.4.0`, frozen core `edb5843`).

## License & HAI-DEF Terms of Use

Use of this adapter with `google/medgemma-2-E4B-it` is governed by the [Google Health AI Developer Foundations (HAI-DEF) Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) and Prohibited Use Policy. Users must independently accept access terms for `google/medgemma-2-E4B-it` on Hugging Face. See [`NOTICE`](NOTICE) for full modification disclosures.

## Training Hyperparameters

- **Base model:** `google/medgemma-2-E4B-it` (`HAI-DEF`)
- **Method:** Supervised Fine-Tuning (SFT) on `552` deterministically verified teacher/augmented traces (`sft_distill_v3.jsonl`, zero violations, zero overlap with `dev`, `holdout`, or `external_ood`)
- **Precision:** `bf16` (`--no-use-4bit`)
- **LoRA config:** `r=8`, `alpha=16`, `lora_dropout=0.05`, `lr=2e-4`, `2` epochs (`peft_version: "0.22.0"`, vision/audio encoders frozen — LoRA targets `model.language_model.layers.*` only)
- **Stage 2B On-Policy Audit (`SKIP_DPO`):** `0.00%` invalid JSON and `0.77%` (`4/520`) unanswerable hallucination across `1,380` unseen rollouts — confirming SFT alone suffices without RL/DPO.
- **Adapter SHA-256 (`adapter_model.safetensors`):** `{adapter_sha256}`

## Stage 3 Evaluation (2×2 Scaling & Distillation, `Q8_0` GGUF, GBNF + `K=2` Repair)

{STAGE3_TABLE_MD}

- **vs `e4b_raw` (Holdout n=240):** `+17.08%` Turn-0 Clean Pass (`42` wins vs `1` loss, `p = 1e-11`), `2.11x` faster median latency (`10.4s -> 4.9s`, `p = 2.73e-70`), `+0.0682` Mean Reward (95% CI `[+0.0211, +0.1154]`), `-2.78%` False Abstain in Block A (`0` regressions), `0.0%` FAR on External OOD (`36`).
- **vs `e2b_sft_v3` (Holdout n=240):** Retains a statistically significant `Mean Reward` advantage (`+0.670` vs `+0.649`, exact sign-test `p = 0.0151`) on multi-criteria scales (`meld_na_2016`, `wells_pe`) and half the FAR inside the unconditioned Gate 1/3 weight blind spot on `Synthetic Unans` (`8.3%` vs `16.7%`).

## Quickstart (`peft` + `paracelsus-harness`, requires `transformers>=5.16.1`)

```python
# Requires transformers>=5.16.1 and peft>=0.22.0
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

base_id = "google/medgemma-2-E4B-it"  # Requires accepted HAI-DEF access on HF
adapter_id = "razin-core/paracelsus-medgemma-2-e4b-abstain-lora"

processor = AutoProcessor.from_pretrained(base_id)
base_model = AutoModelForMultimodalLM.from_pretrained(
    base_id, dtype="auto", device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id)
```

For local serving, merge locally with `model.merge_and_unload()`, export to `Q8_0` GGUF, and serve behind `paracelsus-harness` (`llama-server` with `--reasoning-budget 0` and strict GBNF schema).

## Limitations & Failure Boundaries

- **Synthetic Unans FAR (`8.3%`, `1/12`):** Under the frozen `v0.4.0` harness, `e4b_sft_v3` leaked on `synth_bmi_no_weight_03` (`"5 kg"` from `"5 kg weight loss"`) due to unconditioned Gate 1/3 weight rules (scheduled for `v0.4.1`).
- **Block B (`judgment_assisted`):** Subjective clinical-judgment scales (`HEART`, `Wells DVT/PE`) are delegated to clinicians via safe `PARTIAL` + exact `answer_bounds` rather than autonomous answering.
- **Disclaimer:** Research use only. Not a medical device.
"""


def _validate_frontmatter(readme_text: str, required_keys: tuple[str, ...]) -> dict[str, str]:
    match = re.match(r"\A---\n(.*?)\n---\n", readme_text, flags=re.DOTALL)
    if not match:
        raise ValueError("README.md is missing valid YAML frontmatter delimited by ---")
    fm_block = match.group(1)
    parsed: dict[str, str] = {}
    for line in fm_block.splitlines():
        if ":" in line and not line.startswith(" ") and not line.startswith("-"):
            k, v = line.split(":", 1)
            parsed[k.strip()] = v.strip()
    missing = [k for k in required_keys if k not in parsed or not parsed[k]]
    if missing:
        raise ValueError(f"YAML frontmatter missing required keys: {missing}")
    return parsed


def _check_no_secrets_or_forbidden(staging_dir: Path, allowed_files: tuple[str, ...]) -> None:
    present = sorted(p.name for p in staging_dir.iterdir() if p.is_file())
    if sorted(allowed_files) != present:
        raise ValueError(
            f"Staging dir {staging_dir} file mismatch: "
            f"expected {sorted(allowed_files)}, got {present}"
        )
    for pat in FORBIDDEN_PATTERNS:
        hits = list(staging_dir.glob(pat))
        if hits:
            raise ValueError(f"Forbidden files matched {pat}: {[h.name for h in hits]}")
    for p in staging_dir.iterdir():
        if p.suffix in {".md", ".json", ""} or p.name in {"LICENSE", "NOTICE"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}", txt):
                raise ValueError(f"Potential secret token detected in {p}")


def stage_adapter(spec: AdapterSpec, staging_root: Path) -> dict[str, object]:
    out_dir = staging_root / spec.slug
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        src = spec.source_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Required adapter file missing: {src}")
        shutil.copy2(src, out_dir / fname)

    adapter_sha = sha256_file(out_dir / "adapter_model.safetensors")
    adapter_bytes = (out_dir / "adapter_model.safetensors").stat().st_size

    if spec.license_type == "apache-2.0":
        shutil.copy2(REPO_ROOT / "LICENSE", out_dir / "LICENSE")
        readme_text = render_e2b_model_card(adapter_sha)
        required_fm = ("base_model", "base_model_relation", "license", "library_name")
    elif spec.license_type == "hai-def":
        (out_dir / "NOTICE").write_text(HAI_DEF_NOTICE, encoding="utf-8")
        readme_text = render_e4b_model_card(adapter_sha)
        required_fm = (
            "base_model",
            "base_model_relation",
            "license",
            "license_name",
            "license_link",
            "library_name",
        )
    else:
        raise ValueError(f"Unsupported license_type: {spec.license_type}")

    (out_dir / "README.md").write_text(readme_text, encoding="utf-8")
    fm = _validate_frontmatter(readme_text, required_fm)
    _check_no_secrets_or_forbidden(out_dir, spec.allowed_files)

    return {
        "slug": spec.slug,
        "repo_id": spec.repo_id,
        "staging_dir": str(out_dir),
        "files": sorted(p.name for p in out_dir.iterdir()),
        "adapter_sha256": adapter_sha,
        "adapter_bytes": adapter_bytes,
        "frontmatter": fm,
    }


def push_adapter(staged: dict[str, object], token: str) -> None:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi(token=token)
    repo_id = str(staged["repo_id"])
    if not api.repo_exists(repo_id=repo_id, repo_type="model"):
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(staged["staging_dir"]),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Paracelsus v0.4.0 standalone LoRA adapter",
    )


def default_specs() -> list[AdapterSpec]:
    return [
        AdapterSpec(
            slug="paracelsus-gemma-4-e2b-abstain-lora",
            repo_id="razin-core/paracelsus-gemma-4-e2b-abstain-lora",
            base_model="google/gemma-4-E2B-it",
            source_dir=REPO_ROOT / "runs/v0.4.0_stage3/e2b_sft_v3/adapter",
            allowed_files=(
                "LICENSE",
                "README.md",
                "adapter_config.json",
                "adapter_model.safetensors",
            ),
            license_type="apache-2.0",
        ),
        AdapterSpec(
            slug="paracelsus-medgemma-2-e4b-abstain-lora",
            repo_id="razin-core/paracelsus-medgemma-2-e4b-abstain-lora",
            base_model="google/medgemma-2-E4B-it",
            source_dir=REPO_ROOT / "runs/abstain_lora_distill_v3/sft_adapter_v3",
            allowed_files=(
                "NOTICE",
                "README.md",
                "adapter_config.json",
                "adapter_model.safetensors",
            ),
            license_type="hai-def",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage and optionally push v0.4.0 HF LoRA adapters."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Stage and validate only (default).")
    mode.add_argument("--stage-only", action="store_true", help="Alias for --dry-run.")
    mode.add_argument("--push", action="store_true", help="Upload staged adapters to Hugging Face.")
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    args = parser.parse_args(argv)

    results = [stage_adapter(spec, args.staging_root) for spec in default_specs()]
    if args.push:
        token = os.environ.get("HF_WRITE_TOKEN")
        if not token:
            print(
                "ERROR: HF_WRITE_TOKEN environment variable is required for --push.",
                file=sys.stderr,
            )
            return 2
        for item in results:
            push_adapter(item, token=token)
            item["pushed"] = True
    else:
        for item in results:
            item["pushed"] = False

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
