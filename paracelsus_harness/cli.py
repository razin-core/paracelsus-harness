"""CLI entrypoint (`paracelsus run | eval | doctor | ui`) for Paracelsus."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Annotated, Literal, cast

import httpx
import typer

from paracelsus_harness import GUARD_VERSION, REGULATORY_DISCLAIMER, __version__
from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.litert_lm import (
    LiteRTAdapter,
    LiteRTBackendName,
    resolve_litert_max_num_tokens,
)
from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.calculators.registry import list_calculator_slugs
from paracelsus_harness.compatibility import (
    CompatibilityProfileName,
    get_compatibility_profile,
    is_version_compatible,
    load_compatibility_matrix,
    validate_runtime_compatibility,
)
from paracelsus_harness.derivation import DERIVATION_RULES_SHA256
from paracelsus_harness.engine import ParacelsusEngine, append_trace_jsonl
from paracelsus_harness.eval.dataset import load_dev_cases, load_holdout_cases
from paracelsus_harness.eval.external_ood import (
    load_external_ood_cohort,
    summarize_external_ood_jsonl,
    summarize_external_ood_outputs,
)
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.eval.metrics import CaseEvalRecord, compute_eval_metrics
from paracelsus_harness.models import (
    EngineOutput,
    MissingCriterionPolicy,
    TemporalMode,
)
from paracelsus_harness.specs import get_spec_resource

app = typer.Typer(
    name="paracelsus",
    help=f"Paracelsus v{__version__} — {REGULATORY_DISCLAIMER}",
    no_args_is_help=True,
)

_DEFAULT_MANIFEST = Path(__file__).resolve().parent / "specs" / "dataset_manifest.json"
_DEFAULT_DATA_DIR = Path("data/medcalc_bench_verified")


def _detect_total_ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024.0**3)
    except (AttributeError, ValueError, OSError):
        pass
    return None


def _profile_for_backend(backend: str) -> CompatibilityProfileName:
    if backend == "litert":
        return "litert_lm"
    return "llama_server"


def _resolve_runtime_defaults(
    *,
    backend: str,
    model: str,
    max_tokens: int | None,
    include_max_length: bool | None,
    litert_max_num_tokens: int = 8192,
) -> tuple[int, bool]:
    profile_name = _profile_for_backend(backend)
    profile = get_compatibility_profile(profile_name)
    eff_max_tokens = profile.default_max_tokens if max_tokens is None else max_tokens
    eff_include_max_length = (
        profile.default_include_max_length if include_max_length is None else include_max_length
    )
    errors = validate_runtime_compatibility(
        profile_name=profile_name,
        model=model,
        max_tokens=eff_max_tokens,
        enable_thinking=False,
        uses_json_schema=True,
    )
    if backend == "litert" and eff_max_tokens > litert_max_num_tokens:
        errors.append(
            f"max_tokens ({eff_max_tokens}) exceeds --litert-max-num-tokens "
            f"({litert_max_num_tokens})."
        )
    if errors:
        for err in errors:
            typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(code=2)
    return eff_max_tokens, eff_include_max_length


def _build_adapter(
    *,
    backend: str,
    base_url: str,
    model: str,
    litert_device: str,
    litert_max_num_tokens: int = 8192,
    litert_ngram_size: int | None = 6,
    litert_ngram_window: int = 16,
    litert_cache_dir: Path | None = None,
    skip_model_sha256: bool = False,
) -> AbstractContextManager[ModelAdapter]:
    if backend == "openai":
        return OpenAICompatibleAdapter(base_url=base_url, model=model)
    if backend == "litert":
        if litert_device not in {"cpu", "gpu", "npu"}:
            typer.echo(f"Error: invalid --litert-device: {litert_device!r}", err=True)
            raise typer.Exit(code=2)
        return LiteRTAdapter(
            model_path=model,
            backend=cast(LiteRTBackendName, litert_device),
            max_num_tokens=litert_max_num_tokens,
            cache_dir=litert_cache_dir,
            no_repeat_ngram_size=litert_ngram_size,
            no_repeat_ngram_window=litert_ngram_window,
            compute_sha256=not skip_model_sha256,
        )
    typer.echo(f"Error: invalid --backend: {backend!r} (expected 'openai' or 'litert').", err=True)
    raise typer.Exit(code=2)


@app.command("run")
def run_cmd(
    calculator: Annotated[
        str, typer.Option("--calculator", "-c", help="Calculator slug or MedCalc ID.")
    ],
    note: Annotated[str | None, typer.Option("--note", help="Inline Patient Note text.")] = None,
    note_file: Annotated[
        Path | None,
        typer.Option(
            "--note-file", exists=True, dir_okay=False, help="Path to Patient Note text file."
        ),
    ] = None,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Inference backend: openai (default) or litert."),
    ] = "openai",
    litert_device: Annotated[
        str,
        typer.Option("--litert-device", help="LiteRT-LM hardware device: cpu (default), gpu, npu."),
    ] = "cpu",
    litert_max_num_tokens: Annotated[
        int,
        typer.Option("--litert-max-num-tokens", min=256, help="LiteRT-LM max context tokens."),
    ] = 8192,
    litert_ngram_size: Annotated[
        int,
        typer.Option(
            "--litert-ngram-size",
            min=0,
            help="LiteRT-LM NoRepeatNgramConfig size (0 disables).",
        ),
    ] = 6,
    litert_ngram_window: Annotated[
        int,
        typer.Option("--litert-ngram-window", min=1, help="LiteRT-LM NoRepeatNgramConfig window."),
    ] = 16,
    litert_cache_dir: Annotated[
        Path | None,
        typer.Option("--litert-cache-dir", help="Optional LiteRT-LM compiled cache directory."),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens",
            help="Max output tokens per turn (defaults from model_compatibility.json).",
        ),
    ] = None,
    include_max_length: Annotated[
        bool | None,
        typer.Option(
            "--include-max-length/--no-include-max-length",
            help="Include maxLength in JSON Schema (defaults from model_compatibility.json).",
        ),
    ] = None,
    skip_model_sha256: Annotated[
        bool,
        typer.Option(
            "--skip-model-sha256",
            help="Skip SHA-256 hashing of large .litertlm files for faster single-case runs.",
        ),
    ] = False,
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="OpenAI-compatible llama-server base URL."),
    ] = "http://127.0.0.1:8080",
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model identifier (or path to .litertlm file when --backend litert).",
        ),
    ] = "unsloth/medgemma-2-E4B-it-GGUF",
    temporal_mode: Annotated[
        str,
        typer.Option(
            "--temporal-mode",
            help="Temporal mode: admission_baseline or latest_current.",
        ),
    ] = "admission_baseline",
    missing_policy: Annotated[
        str,
        typer.Option(
            "--missing-policy",
            help="Missing criterion policy (default: strict_clinical).",
        ),
    ] = "strict_clinical",
    max_repair_turns: Annotated[
        int, typer.Option("--max-repair-turns", min=0, max=5, help="Max Targeted Repair turns.")
    ] = 2,
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help="Operating profile preset: 'safety' (M2, K=0) or 'coverage' (M3, K=2).",
        ),
    ] = None,
    abstain_on_incomplete: Annotated[
        bool,
        typer.Option(
            "--abstain-on-incomplete",
            help="Return ABSTAIN instead of PARTIAL when strict_clinical has unmentioned fields.",
        ),
    ] = False,
    case_id: Annotated[
        str, typer.Option("--case-id", help="Identifier for provenance trace.")
    ] = "cli_case",
    output_jsonl: Annotated[
        Path | None,
        typer.Option("--output-jsonl", help="Optional path to append EngineOutput JSONL."),
    ] = None,
    redact_traces: Annotated[
        bool,
        typer.Option(
            "--redact-traces",
            help="Replace verbatim raw_quote/raw_response_text with sha256+len in JSONL traces.",
        ),
    ] = False,
) -> None:
    """Run deterministic extraction, 3-gate verification, and calculation on a single note."""
    typer.echo(REGULATORY_DISCLAIMER, err=True)

    if (note is None) == (note_file is None):
        typer.echo("Error: provide exactly one of --note or --note-file.", err=True)
        raise typer.Exit(code=2)
    if temporal_mode not in {"admission_baseline", "latest_current"}:
        typer.echo(f"Error: invalid --temporal-mode: {temporal_mode!r}", err=True)
        raise typer.Exit(code=2)
    if missing_policy not in {"strict_clinical", "benchmark_zero_fill"}:
        typer.echo(f"Error: invalid --missing-policy: {missing_policy!r}", err=True)
        raise typer.Exit(code=2)
    if preset is not None:
        if preset == "safety":
            max_repair_turns = 0
        elif preset == "coverage":
            max_repair_turns = 2
        else:
            typer.echo(
                f"Error: invalid --preset: {preset!r} (expected 'safety' or 'coverage').",
                err=True,
            )
            raise typer.Exit(code=2)

    patient_note = note if note is not None else note_file.read_text(encoding="utf-8")  # type: ignore[union-attr]

    eff_max_tokens, eff_include_max_length = _resolve_runtime_defaults(
        backend=backend,
        model=model,
        max_tokens=max_tokens,
        include_max_length=include_max_length,
        litert_max_num_tokens=litert_max_num_tokens,
    )
    eff_ngram_size = None if litert_ngram_size == 0 else litert_ngram_size

    with _build_adapter(
        backend=backend,
        base_url=base_url,
        model=model,
        litert_device=litert_device,
        litert_max_num_tokens=litert_max_num_tokens,
        litert_ngram_size=eff_ngram_size,
        litert_ngram_window=litert_ngram_window,
        litert_cache_dir=litert_cache_dir,
        skip_model_sha256=skip_model_sha256,
    ) as adapter:
        engine = ParacelsusEngine(
            adapter=adapter,
            model_id=model,
            max_repair_turns=max_repair_turns,
            include_max_length=eff_include_max_length,
            abstain_on_incomplete=abstain_on_incomplete,
        )
        result = engine.run_case(
            case_id=case_id,
            calculator_id=calculator,
            patient_note=patient_note,
            temporal_mode=cast(TemporalMode, temporal_mode),
            missing_criterion_policy=cast(MissingCriterionPolicy, missing_policy),
            mode="run",
            max_tokens=eff_max_tokens,
        )

    if result.outcome == "PARTIAL":
        bounds_str = (
            f" bounds=[{result.answer_bounds.min}, {result.answer_bounds.max}]"
            if result.answer_bounds is not None
            else ""
        )
        typer.echo(
            f"[PARTIAL] Incomplete calculation; provisional_answer={result.provisional_answer}"
            f"{bounds_str} unmentioned_fields={result.unmentioned_fields}",
            err=True,
        )

    if output_jsonl is not None:
        append_trace_jsonl(result, output_jsonl, redact_quotes=redact_traces)

    typer.echo(result.model_dump_json(indent=2))


@app.command("eval")
def eval_cmd(
    split: Annotated[
        str, typer.Option("--split", help="Dataset split: dev (36) or holdout (240).")
    ] = "dev",
    missing_policy: Annotated[
        str | None,
        typer.Option(
            "--missing-policy",
            help=(
                "Explicit missing criterion policy required for eval "
                "(e.g. --missing-policy benchmark_zero_fill or strict_clinical)."
            ),
        ),
    ] = None,
    report: Annotated[
        Path | None,
        typer.Option(
            "--report",
            exists=True,
            dir_okay=False,
            help="Summarize an existing EngineOutput JSONL trace file into EvalMetrics.",
        ),
    ] = None,
    ablation_mode: Annotated[
        str,
        typer.Option("--ablation-mode", help="Ablation mode label for --report (M0|M1|M2|M3)."),
    ] = "M3",
    backend: Annotated[
        str,
        typer.Option("--backend", help="Inference backend: openai (default) or litert."),
    ] = "openai",
    litert_device: Annotated[
        str,
        typer.Option("--litert-device", help="LiteRT-LM hardware device: cpu (default), gpu, npu."),
    ] = "cpu",
    litert_max_num_tokens: Annotated[
        int,
        typer.Option("--litert-max-num-tokens", min=256, help="LiteRT-LM max context tokens."),
    ] = 8192,
    litert_ngram_size: Annotated[
        int,
        typer.Option(
            "--litert-ngram-size",
            min=0,
            help="LiteRT-LM NoRepeatNgramConfig size (0 disables).",
        ),
    ] = 6,
    litert_ngram_window: Annotated[
        int,
        typer.Option("--litert-ngram-window", min=1, help="LiteRT-LM NoRepeatNgramConfig window."),
    ] = 16,
    litert_cache_dir: Annotated[
        Path | None,
        typer.Option("--litert-cache-dir", help="Optional LiteRT-LM compiled cache directory."),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens",
            help="Max output tokens per turn (defaults from model_compatibility.json).",
        ),
    ] = None,
    include_max_length: Annotated[
        bool | None,
        typer.Option(
            "--include-max-length/--no-include-max-length",
            help="Include maxLength in JSON Schema (defaults from model_compatibility.json).",
        ),
    ] = None,
    skip_model_sha256: Annotated[
        bool,
        typer.Option(
            "--skip-model-sha256",
            help="Skip SHA-256 hashing of large .litertlm files for faster single-case runs.",
        ),
    ] = False,
    base_url: Annotated[
        str, typer.Option("--base-url", help="OpenAI-compatible endpoint URL.")
    ] = "http://127.0.0.1:8080",
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model identifier (or path to .litertlm file when --backend litert).",
        ),
    ] = "unsloth/medgemma-2-E4B-it-GGUF",
    data_dir: Annotated[
        Path, typer.Option("--data-dir", help="MedCalc CSV directory.")
    ] = _DEFAULT_DATA_DIR,
    manifest: Annotated[
        Path, typer.Option("--manifest", help="Split manifest JSON.")
    ] = _DEFAULT_MANIFEST,
    output_jsonl: Annotated[
        Path, typer.Option("--output-jsonl", help="Output JSONL path.")
    ] = Path("runs/eval_trace.jsonl"),
    redact_traces: Annotated[
        bool,
        typer.Option(
            "--redact-traces",
            help="Replace verbatim raw_quote/raw_response_text with sha256+len in JSONL traces.",
        ),
    ] = False,
    max_repair_turns: Annotated[int, typer.Option("--max-repair-turns", min=0, max=5)] = 2,
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help="Operating profile preset: 'safety' (M2, K=0) or 'coverage' (M3, K=2).",
        ),
    ] = None,
    external_ood: Annotated[
        bool,
        typer.Option(
            "--external-ood",
            help=(
                "Evaluate (or --report) the bundled 36-case curated synthetic External OOD "
                "& Adversarial Gate-3 Cohort instead of MedCalc-Bench."
            ),
        ),
    ] = False,
) -> None:
    """Run benchmark evaluation or summarize a saved JSONL trace (--report)."""
    typer.echo(REGULATORY_DISCLAIMER, err=True)

    if preset is not None:
        if preset == "safety":
            max_repair_turns = 0
        elif preset == "coverage":
            max_repair_turns = 2
        else:
            typer.echo(
                f"Error: invalid --preset: {preset!r} (expected 'safety' or 'coverage').",
                err=True,
            )
            raise typer.Exit(code=2)

    if external_ood:
        if report is not None:
            summary = summarize_external_ood_jsonl(report)
            typer.echo(summary.model_dump_json(indent=2))
            return
        ood_cases = load_external_ood_cohort()
        eff_max_tokens, eff_include_max_length = _resolve_runtime_defaults(
            backend=backend,
            model=model,
            max_tokens=max_tokens,
            include_max_length=include_max_length,
        )
        eff_ngram_size = None if litert_ngram_size == 0 else litert_ngram_size
        outputs: list[EngineOutput] = []
        with _build_adapter(
            backend=backend,
            base_url=base_url,
            model=model,
            litert_device=litert_device,
            litert_max_num_tokens=litert_max_num_tokens,
            litert_ngram_size=eff_ngram_size,
            litert_ngram_window=litert_ngram_window,
            litert_cache_dir=litert_cache_dir,
        ) as adapter:
            engine = ParacelsusEngine(
                adapter=adapter,
                model_id=model,
                max_repair_turns=max_repair_turns,
                include_max_length=eff_include_max_length,
            )
            for ood_case in ood_cases:
                result = engine.run_case(
                    case_id=ood_case.case_id,
                    calculator_id=ood_case.calculator_id,
                    patient_note=ood_case.patient_note,
                    question=ood_case.question,
                    temporal_mode="admission_baseline",
                    missing_criterion_policy=ood_case.missing_criterion_policy,
                    mode="eval",
                    max_tokens=eff_max_tokens,
                )
                append_trace_jsonl(result, output_jsonl, redact_quotes=redact_traces)
                outputs.append(result)
        summary = summarize_external_ood_outputs(outputs, cases=ood_cases)
        typer.echo(summary.model_dump_json(indent=2))
        return

    if report is not None:
        if ablation_mode not in {"M0", "M1", "M2", "M3"}:
            typer.echo(f"Error: invalid --ablation-mode: {ablation_mode!r}", err=True)
            raise typer.Exit(code=2)
        _run_report(
            report_path=report,
            split=split,
            ablation_mode=cast(Literal["M0", "M1", "M2", "M3"], ablation_mode),
            data_dir=data_dir,
            manifest=manifest,
        )
        return

    if missing_policy not in {"benchmark_zero_fill", "strict_clinical"}:
        typer.echo(
            "Error: `paracelsus eval` requires an explicit --missing-policy "
            "(use `--missing-policy benchmark_zero_fill` for MedCalc-Bench parity "
            "or `--missing-policy strict_clinical`).",
            err=True,
        )
        raise typer.Exit(code=2)

    if split == "dev":
        cases = load_dev_cases(
            train_csv=data_dir / "train_data.csv", manifest_path=manifest, include_note=True
        )
    elif split == "holdout":
        cases = load_holdout_cases(
            test_csv=data_dir / "test_data.csv", manifest_path=manifest, include_note=True
        )
    else:
        typer.echo(f"Error: invalid --split {split!r}; expected 'dev' or 'holdout'.", err=True)
        raise typer.Exit(code=2)

    eff_max_tokens, eff_include_max_length = _resolve_runtime_defaults(
        backend=backend,
        model=model,
        max_tokens=max_tokens,
        include_max_length=include_max_length,
        litert_max_num_tokens=litert_max_num_tokens,
    )
    eff_ngram_size = None if litert_ngram_size == 0 else litert_ngram_size
    with _build_adapter(
        backend=backend,
        base_url=base_url,
        model=model,
        litert_device=litert_device,
        litert_max_num_tokens=litert_max_num_tokens,
        litert_ngram_size=eff_ngram_size,
        litert_ngram_window=litert_ngram_window,
        litert_cache_dir=litert_cache_dir,
        skip_model_sha256=skip_model_sha256,
    ) as adapter:
        engine = ParacelsusEngine(
            adapter=adapter,
            model_id=model,
            max_repair_turns=max_repair_turns,
            include_max_length=eff_include_max_length,
        )
        for case in cases:
            assert case.patient_note is not None
            result = engine.run_case(
                case_id=str(case.row_number),
                calculator_id=case.calculator_id,
                patient_note=case.patient_note,
                question=case.question,
                temporal_mode="admission_baseline",
                missing_criterion_policy=cast(MissingCriterionPolicy, missing_policy),
                mode="eval",
                max_tokens=eff_max_tokens,
            )
            append_trace_jsonl(result, output_jsonl, redact_quotes=redact_traces)

    typer.echo(f"Completed {len(cases)} cases -> {output_jsonl}")


def _run_report(
    *,
    report_path: Path,
    split: str,
    ablation_mode: Literal["M0", "M1", "M2", "M3"],
    data_dir: Path,
    manifest: Path,
) -> None:
    if split == "dev":
        cases = load_dev_cases(
            train_csv=data_dir / "train_data.csv", manifest_path=manifest, include_note=False
        )
    else:
        cases = load_holdout_cases(
            test_csv=data_dir / "test_data.csv", manifest_path=manifest, include_note=False
        )
    case_by_id = {str(c.row_number): c for c in cases}

    records: list[CaseEvalRecord] = []
    model_id = "unknown"
    llama_server_version: str | None = None
    gguf_sha256: str | None = None

    for raw_line in report_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        out = EngineOutput.model_validate_json(raw_line)
        model_id = out.provenance.model_id
        if out.provenance.llama_server_version:
            llama_server_version = out.provenance.llama_server_version
        if out.provenance.gguf_sha256:
            gguf_sha256 = out.provenance.gguf_sha256

        case = case_by_id.get(out.case_id)
        if case is None:
            continue

        pred = out.z_model_calculated_answer if ablation_mode == "M1" else out.calculated_answer
        answered = pred is not None if ablation_mode == "M1" else out.outcome == "ANSWERED"
        is_correct = grade_prediction(
            pred,
            ground_truth=case.ground_truth,
            lower_limit=case.lower_limit,
            upper_limit=case.upper_limit,
        )

        turn0 = out.turns[0] if out.turns else None
        was_candidate = bool(
            turn0 is not None and not turn0.guard_result.passed and len(out.turns) > 1
        )
        recovered = bool(was_candidate and answered and is_correct)
        regressed = bool(was_candidate and answered and not is_correct)

        total_lat = sum(t.metrics.total_latency_ms for t in out.turns)
        prefill = turn0.metrics.prefill_ms if turn0 else 0.0
        tok_s = turn0.metrics.decode_tok_s if turn0 else 0.0
        valid_json = bool(out.turns[-1].valid_json) if out.turns else False

        records.append(
            CaseEvalRecord(
                case_id=out.case_id,
                answered=answered,
                is_correct=is_correct,
                valid_json=valid_json,
                total_latency_ms=total_lat,
                prefill_ms=prefill,
                decode_tok_s=tok_s,
                was_repair_candidate=was_candidate,
                repair_recovered_correct=recovered,
                repair_regressed=regressed,
            )
        )

    metrics = compute_eval_metrics(
        model_id=model_id,
        ablation_mode=ablation_mode,
        records=records,
        llama_server_version=llama_server_version,
        gguf_sha256=gguf_sha256,
    )
    typer.echo(metrics.model_dump_json(indent=2))


def _probe_litert_runtime() -> dict[str, object]:
    """Probe installed `litert_lm` version, NoRepeatNgramConfig, and LL_GUIDANCE support."""
    spec = importlib.util.find_spec("litert_lm")
    min_ver = get_compatibility_profile("litert_lm").min_runtime_version
    if spec is None:
        return {
            "installed": False,
            "version": None,
            "min_runtime_version": min_ver,
            "version_ok": False,
            "has_no_repeat_ngram_config": False,
            "has_ll_guidance": False,
        }
    installed_ver: str | None = None
    for dist_name in ("litert-lm", "litert-lm-api"):
        try:
            installed_ver = importlib.metadata.version(dist_name)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    has_ngram = False
    has_ll_guidance = False
    import_error: str | None = None
    try:
        mod = importlib.import_module("litert_lm")
        if installed_ver is None:
            mod_ver = getattr(mod, "__version__", None)
            if isinstance(mod_ver, str) and mod_ver.strip():
                installed_ver = mod_ver.strip()
        has_ngram = hasattr(mod, "NoRepeatNgramConfig")
        provider_enum = getattr(mod, "LiteRtLmConstraintProviderType", None)
        has_ll_guidance = provider_enum is not None and hasattr(provider_enum, "LL_GUIDANCE")
    except Exception as exc:
        import_error = f"{type(exc).__name__}: {str(exc)[:200]}"
    return {
        "installed": True,
        "version": installed_ver,
        "min_runtime_version": min_ver,
        "version_ok": is_version_compatible(installed_ver, min_ver),
        "has_no_repeat_ngram_config": has_ngram,
        "has_ll_guidance": has_ll_guidance,
        "import_error": import_error,
    }


@app.command("doctor")
def doctor_cmd(
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="Optional llama-server base URL to probe.")
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="Optional backend to validate: openai or litert."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Optional model ID or .litertlm path to validate."),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Optional max_tokens to validate against matrix."),
    ] = None,
    enable_thinking: Annotated[
        bool,
        typer.Option("--enable-thinking", help="Validate enable_thinking compatibility."),
    ] = False,
) -> None:
    """Diagnose local hardware profile, spec files, compatibility matrix, and runtime."""
    ram_gb = _detect_total_ram_gb()
    if ram_gb is None:
        profile = "unknown"
        ram_warning: str | None = "Could not detect system RAM."
    elif ram_gb >= 28.0:
        profile = "workstation"
        ram_warning = None
    elif ram_gb >= 11.5:
        profile = "laptop"
        ram_warning = None
    else:
        profile = "low_ram_laptop"
        ram_warning = (
            "Detected <12 GB RAM: use smaller quantizations (IQ4_XS / Q3_K_M) for local E4B."
        )

    endpoint_status: str = "not_checked"
    if base_url is not None:
        try:
            resp = httpx.get(f"{base_url.rstrip('/')}/health", timeout=3.0, follow_redirects=False)
            endpoint_status = f"http_{resp.status_code}"
        except httpx.HTTPError as exc:
            endpoint_status = f"unreachable ({type(exc).__name__})"

    required_specs = [
        "units.json",
        "physiology_bounds.json",
        "conformance_tests.json",
        "model_compatibility.json",
        "boolean_anchors.json",
    ]
    specs_present = {name: get_spec_resource(name).is_file() for name in required_specs}
    litert_probe = _probe_litert_runtime()
    litert_default_max_num_tokens = resolve_litert_max_num_tokens()

    warnings: list[str] = []
    if ram_gb is not None and ram_gb <= 8.5 and litert_default_max_num_tokens > 2048:
        warnings.append(
            "Detected <=8.5 GB RAM with litert_default_max_num_tokens="
            f"{litert_default_max_num_tokens}: set PARACELSUS_LITERT_MAX_TOKENS=2048 "
            "for stable LiteRT-LM OpenCL GPU execution on 8 GB Unified RAM devices "
            "(4096/8192 are intended for 12+ GB RAM or CPU XNNPACK)."
        )

    compat_errors: list[str] = []
    if backend is not None:
        if backend not in {"openai", "litert"}:
            compat_errors.append(
                f"Invalid --backend: {backend!r} (expected 'openai' or 'litert')."
            )
        else:
            profile_name = _profile_for_backend(backend)
            compat_errors.extend(
                validate_runtime_compatibility(
                    profile_name=profile_name,
                    model=model,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                    uses_json_schema=True,
                )
            )
            if backend == "litert":
                if not litert_probe["installed"]:
                    compat_errors.append(
                        "litert_lm package is not installed (`uv sync --extra litert`)."
                    )
                elif not litert_probe["version_ok"]:
                    compat_errors.append(
                        f"litert-lm version {litert_probe['version']!r} is below minimum "
                        f"{litert_probe['min_runtime_version']!r}."
                    )
                elif not litert_probe["has_ll_guidance"]:
                    compat_errors.append(
                        "Installed litert_lm lacks LL_GUIDANCE constraint support."
                    )

    matrix_summary = {
        name: {
            "max_context_tokens": prof.max_context_tokens,
            "default_max_tokens": prof.default_max_tokens,
            "default_include_max_length": prof.default_include_max_length,
            "min_runtime_version": prof.min_runtime_version,
        }
        for name, prof in load_compatibility_matrix().items()
    }

    report = {
        "paracelsus_version": __version__,
        "guard_version": GUARD_VERSION,
        "derivation_rules_sha256": DERIVATION_RULES_SHA256,
        "regulatory_disclaimer": REGULATORY_DISCLAIMER,
        "calculators_registered": len(list_calculator_slugs()),
        "ram_gb": round(ram_gb, 2) if ram_gb is not None else None,
        "recommended_profile": profile,
        "ram_warning": ram_warning,
        "litert_default_max_num_tokens": litert_default_max_num_tokens,
        "warnings": warnings,
        "specs_present": specs_present,
        "litert_lm_available": bool(litert_probe["installed"]),
        "litert_lm_probe": litert_probe,
        "compatibility_profiles": matrix_summary,
        "compatibility_errors": compat_errors,
        "ui_extra_available": (
            importlib.util.find_spec("fastapi") is not None
            and importlib.util.find_spec("uvicorn") is not None
        ),
        "endpoint_status": endpoint_status,
    }
    typer.echo(json.dumps(report, indent=2))
    if compat_errors:
        raise typer.Exit(code=2)


@app.command("ui")
def ui_cmd(
    host: Annotated[
        str, typer.Option("--host", help="Bind host for the Evidence Workbench server.")
    ] = "127.0.0.1",
    port: Annotated[
        int, typer.Option("--port", min=1, max=65535, help="Bind port for the UI server.")
    ] = 8080,
    runs_dir: Annotated[
        Path,
        typer.Option("--runs-dir", help="Directory containing local replay JSONL runs."),
    ] = Path("runs"),
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Optional local MedCalc-Bench CSV directory."),
    ] = _DEFAULT_DATA_DIR,
    static_dir: Annotated[
        Path | None,
        typer.Option("--static-dir", help="Optional built workbench/dist static directory."),
    ] = None,
) -> None:
    """Launch the local Evidence Workbench UI server (requires optional extra [ui])."""
    typer.echo(REGULATORY_DISCLAIMER, err=True)
    if (
        importlib.util.find_spec("fastapi") is None
        or importlib.util.find_spec("uvicorn") is None
    ):
        typer.echo(
            "Error: optional [ui] dependencies are not installed. "
            "Install with: `uv sync --extra ui`.",
            err=True,
        )
        raise typer.Exit(code=2)

    import uvicorn

    from paracelsus_harness.ui.server import create_app

    fastapi_app = create_app(
        runs_dir=runs_dir,
        data_dir=data_dir,
        static_dir=static_dir,
        allowed_hosts=[host],
    )
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command("mcp")
def mcp_cmd(
    backend: Annotated[
        str | None,
        typer.Option(
            "--backend",
            help="Mode B backend: none (default, Mode A only), openai, or litert.",
        ),
    ] = None,
    endpoint: Annotated[
        str | None,
        typer.Option(
            "--endpoint",
            help="Loopback OpenAI-compatible base URL for Mode B (or PARACELSUS_MCP_ENDPOINT).",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Model name for Mode B openai backend (or PARACELSUS_MCP_MODEL).",
        ),
    ] = None,
    litert_model_path: Annotated[
        str | None,
        typer.Option(
            "--litert-model-path",
            help="Local .litertlm model path for Mode B (or PARACELSUS_MCP_LITERT_MODEL_PATH).",
        ),
    ] = None,
    litert_device: Annotated[
        str | None,
        typer.Option(
            "--litert-device",
            help="LiteRT-LM hardware device: cpu (default), gpu, or npu.",
        ),
    ] = None,
) -> None:
    """Launch the Paracelsus MCP stdio server (requires optional extra [mcp])."""
    try:
        from paracelsus_harness.mcp.server import McpServerConfig, run_mcp_stdio
    except ImportError:
        typer.echo(
            'Error: optional [mcp] dependency is not installed. '
            'Install MCP support: pip install "paracelsus-harness[mcp]"',
            err=True,
        )
        raise typer.Exit(code=1) from None

    try:
        config = McpServerConfig.from_env(
            backend=backend,
            endpoint_url=endpoint,
            model=model,
            litert_model_path=litert_model_path,
            litert_device=litert_device,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from None

    run_mcp_stdio(config)


if __name__ == "__main__":
    app()
