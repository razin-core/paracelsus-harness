#!/usr/bin/env python3
"""Track 2 A/B/C Autonomous Calculator Routing Experiment Runner (PR #62).

Evaluates flat 3-slot GBNF JSON-Schema routing (`{"primary", "secondary", "tertiary"}`)
for Arm B-full (Hybrid Auto-Suggest Top-8 -> LLM enum), offline Arm B-gated (0 extra LLM
calls), and Arm C (Pure LLM over full 42-slug catalog with stable KV prefix) against the
frozen `suggest_router_benchmark_v1.jsonl` dataset and Arm A deterministic baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.calculators.registry import (
    DOMAIN_MODULES,
    get_calculator_spec,
    list_calculator_slugs,
)
from paracelsus_harness.specs import load_spec_json
from paracelsus_harness.ui.suggest import suggest_calculators

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_suggest_benchmark import (  # noqa: E402
    DEFAULT_DATASET,
    compute_file_sha256,
    evaluate_suggest_benchmark,
    load_suggest_benchmark_cases,
)
from run_uk_ru_holdout import normalize_openai_base_url  # noqa: E402

_SLUG_TO_DOMAIN: dict[str, str] = {
    entry.spec.slug: mod.__name__.rsplit(".", 1)[-1]
    for mod in DOMAIN_MODULES
    for entry in mod.DOMAIN_CALCULATORS
}

_CLINICAL_CATALOG_HINTS: dict[str, str] = {
    "qtc_bazett": "standard QTc for normal heart rate (60-100 bpm)",
    "qtc_fridericia": "preferred QTc at tachycardia (>100 bpm) or bradycardia (<60 bpm)",
    "meld_na_2016": "cirrhosis severity when albumin is absent",
    "meld_3_0": "updated OPTN cirrhosis score when albumin and sex are available",
    "ckd_epi_2021_cr": "eGFR screening/staging from age, sex, creatinine (no weight)",
    "cockcroft_gault_crcl": "creatinine clearance for drug dosing when weight is provided",
    "pao2_fio2": "ARDS oxygenation ratio from PaO2 + FiO2 (without PaCO2)",
    "a_a_gradient": "alveolar-arterial O2 gradient requiring PaO2 + PaCO2 + FiO2",
    "wells_pe": "pulmonary embolism probability (dyspnea, hemoptysis, HR, DVT signs)",
    "wells_dvt": "deep vein thrombosis probability (unilateral leg swelling, tenderness)",
    "qsofa": "bedside sepsis screen (RR, SBP, altered mentation; no labs)",
    "sirs": "systemic inflammation criteria (T, HR, RR, WBC/bands)",
    "anion_gap": "standard serum anion gap without albumin",
    "albumin_corrected_anion_gap": "anion gap corrected for hypoalbuminemia when albumin present",
    "bmi": "body mass index for obesity/nutritional screening",
    "bsa_mosteller": "body surface area for chemotherapy/medication dosing",
}

_SYSTEM_INSTRUCTIONS = (
    "You are a clinical calculator router supporting English, Ukrainian, and Russian clinical "
    "notes. Given a clinical note and the allowed calculator catalog, select up to 3 most "
    "appropriate calculator slugs ranked from most relevant (primary) to least relevant "
    "(tertiary). Use strictly exact slugs from the allowed enum, or \"none\" for unused slots. "
    "If the note is routine/administrative or contains no clinical calculation scenario, set "
    "all three slots (primary, secondary, tertiary) to \"none\". Output strict JSON only."
)


def format_calculator_catalog_entry(slug: str) -> str:
    """Format one compact neutral catalog line for a registered calculator."""
    spec = get_calculator_spec(slug)
    domain = _SLUG_TO_DOMAIN.get(slug, "general")
    fields = ", ".join(f.name for f in spec.fields)
    hint = _CLINICAL_CATALOG_HINTS.get(slug)
    suffix = f" | note: {hint}" if hint else ""
    return f"- {spec.slug} | {spec.display_name} | {domain} | fields: {fields}{suffix}"


def build_routing_json_schema(allowed_slugs: Sequence[str]) -> dict[str, Any]:
    """Return flat 3-slot GBNF-friendly JSON Schema without rationale or uniqueItems."""
    enum_vals = [*list(allowed_slugs), "none"]
    return {
        "type": "object",
        "properties": {
            "primary": {"type": "string", "enum": enum_vals},
            "secondary": {"type": "string", "enum": enum_vals},
            "tertiary": {"type": "string", "enum": enum_vals},
        },
        "required": ["primary", "secondary", "tertiary"],
        "additionalProperties": False,
    }


def parse_routing_response(
    raw_text: str,
    allowed_slugs: set[str],
) -> tuple[list[str], bool, bool]:
    """Parse 3-slot routing JSON -> (deduped_ranked_without_none, valid_json, valid_schema)."""
    try:
        parsed = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return [], False, False

    if not isinstance(parsed, dict):
        return [], True, False

    expected_keys = {"primary", "secondary", "tertiary"}
    if set(parsed.keys()) != expected_keys:
        return [], True, False

    valid_vals = allowed_slugs | {"none"}
    ranked: list[str] = []
    seen: set[str] = set()
    for slot in ("primary", "secondary", "tertiary"):
        val = parsed.get(slot)
        if not isinstance(val, str) or val not in valid_vals:
            return [], True, False
        if val != "none" and val not in seen:
            seen.add(val)
            ranked.append(val)
    return ranked, True, True


def build_arm_c_system_prompt(all_slugs: Sequence[str]) -> str:
    """Build invariant system prompt for Arm C (42-slug catalog) to maximize KV-cache reuse."""
    catalog = "\n".join(format_calculator_catalog_entry(s) for s in all_slugs)
    return f"{_SYSTEM_INSTRUCTIONS}\n\nAllowed calculator catalog ({len(all_slugs)}):\n{catalog}"


def build_arm_b_messages(patient_note: str, candidate_slugs: Sequence[str]) -> list[dict[str, str]]:
    catalog = "\n".join(format_calculator_catalog_entry(s) for s in candidate_slugs)
    user_msg = (
        f"Candidate calculators ({len(candidate_slugs)}):\n{catalog}\n\n"
        f"Clinical note:\n{patient_note}\n\n"
        'Return JSON: {"primary": "<slug|none>", "secondary": "<slug|none>", '
        '"tertiary": "<slug|none>"}.'
    )
    return [
        {"role": "system", "content": _SYSTEM_INSTRUCTIONS},
        {"role": "user", "content": user_msg},
    ]


def build_arm_c_messages(patient_note: str, system_prompt: str) -> list[dict[str, str]]:
    user_msg = (
        f"Clinical note:\n{patient_note}\n\n"
        'Return JSON: {"primary": "<slug|none>", "secondary": "<slug|none>", '
        '"tertiary": "<slug|none>"}.'
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]


def _pct(num: int, den: int) -> float:
    return round((100.0 * num / den), 2) if den > 0 else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 3)


def _score_routing_record(
    case: dict[str, Any],
    ranked: list[str],
    *,
    llm_called: bool,
    valid_json: bool,
    valid_schema: bool,
    suggest_latency_ms: float,
    llm_latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    raw_response_text: str | None,
    suggest_top_k: list[str],
    suggest_auto_select_id: str | None,
) -> dict[str, Any]:
    is_pos = case["split"] == "positive"
    expected = case["expected_calculator"]
    acceptable = list(case["acceptable_calculators"])
    peer = case.get("confusable_peer")
    is_paired = bool(case.get("is_paired_variant", False))

    return {
        "case_id": case["case_id"],
        "language": case["language"],
        "split": case["split"],
        "is_paired_variant": is_paired,
        "expected": expected,
        "acceptable": acceptable,
        "confusable_peer": peer,
        "ranked": ranked,
        "top1_hit": bool(is_pos and ranked and ranked[0] == expected),
        "acceptable_top1_hit": bool(is_pos and ranked and ranked[0] in acceptable),
        "top3_hit": bool(is_pos and expected in ranked[:3]),
        "peer_confused": bool(is_pos and is_paired and peer and ranked and ranked[0] == peer),
        "llm_called": llm_called,
        "valid_json": valid_json,
        "valid_schema": valid_schema,
        "suggest_latency_ms": round(suggest_latency_ms, 3),
        "llm_latency_ms": round(llm_latency_ms, 3),
        "total_latency_ms": round(suggest_latency_ms + llm_latency_ms, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "raw_response_text": raw_response_text,
        "suggest_top_k": suggest_top_k,
        "suggest_auto_select_id": suggest_auto_select_id,
    }


def derive_arm_b_gated_records(arm_b_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive offline Arm B-gated predictions from Arm B-full logs (0 extra LLM calls)."""
    derived: list[dict[str, Any]] = []
    for row in arm_b_records:
        auto_id = row.get("suggest_auto_select_id")
        if auto_id is not None:
            top3 = list(row.get("suggest_top_k", []))[:3]
            if auto_id not in top3:
                top3 = [auto_id, *top3[:2]]
            elif top3 and top3[0] != auto_id:
                top3 = [auto_id, *[s for s in top3 if s != auto_id]][:3]
            case_stub = {
                "case_id": row["case_id"],
                "language": row["language"],
                "split": row["split"],
                "is_paired_variant": row["is_paired_variant"],
                "expected_calculator": row["expected"],
                "acceptable_calculators": row["acceptable"],
                "confusable_peer": row["confusable_peer"],
            }
            derived.append(
                _score_routing_record(
                    case_stub,
                    top3,
                    llm_called=False,
                    valid_json=True,
                    valid_schema=True,
                    suggest_latency_ms=float(row["suggest_latency_ms"]),
                    llm_latency_ms=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cached_tokens=0,
                    raw_response_text=None,
                    suggest_top_k=list(row.get("suggest_top_k", [])),
                    suggest_auto_select_id=auto_id,
                )
            )
        else:
            derived.append(dict(row))
    return derived


def _aggregate_routing_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in records if r["split"] == "positive"]
    neg = [r for r in records if r["split"] == "negative"]
    paired = [r for r in pos if r["is_paired_variant"]]

    n_all = len(records)
    n_pos = len(pos)
    n_neg = len(neg)
    n_paired = len(paired)

    top1_hits = sum(1 for r in pos if r["top1_hit"])
    acc_top1_hits = sum(1 for r in pos if r["acceptable_top1_hit"])
    top3_hits = sum(1 for r in pos if r["top3_hit"])
    paired_top1 = sum(1 for r in paired if r["top1_hit"])
    paired_top3 = sum(1 for r in paired if r["top3_hit"])
    paired_peer_conf = sum(1 for r in paired if r["peer_confused"])
    neg_fp = sum(1 for r in neg if len(r["ranked"]) > 0)

    llm_rows = [r for r in records if r["llm_called"]]
    n_llm = len(llm_rows)
    invalid_json = sum(1 for r in llm_rows if not r["valid_json"])
    schema_err = sum(1 for r in llm_rows if r["valid_json"] and not r["valid_schema"])

    latencies = [float(r["total_latency_ms"]) for r in records]
    return {
        "n_cases": n_all,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "top1_hits": top1_hits,
        "top1_recall": _pct(top1_hits, n_pos),
        "acceptable_top1_hits": acc_top1_hits,
        "acceptable_top1_recall": _pct(acc_top1_hits, n_pos),
        "top3_hits": top3_hits,
        "top3_recall": _pct(top3_hits, n_pos),
        "n_paired_variants": n_paired,
        "paired_variant_top1_hits": paired_top1,
        "paired_variant_top1_accuracy": _pct(paired_top1, n_paired),
        "paired_variant_top3_hits": paired_top3,
        "paired_variant_top3_recall": _pct(paired_top3, n_paired),
        "paired_variant_peer_confusions": paired_peer_conf,
        "paired_variant_peer_confusion_rate": _pct(paired_peer_conf, n_paired),
        "negative_false_triggers": neg_fp,
        "negative_false_trigger_rate": _pct(neg_fp, n_neg),
        "llm_calls_count": n_llm,
        "llm_bypass_rate": _pct(n_all - n_llm, n_all),
        "invalid_json_count": invalid_json,
        "invalid_json_rate": _pct(invalid_json, n_llm),
        "schema_error_count": schema_err,
        "schema_error_rate": _pct(schema_err, n_llm),
        "latency_median_ms": round(statistics.median(latencies), 3) if latencies else 0.0,
        "latency_p95_ms": _p95(latencies),
        "total_elapsed_ms": round(sum(latencies), 2),
        "prompt_tokens_total": sum(int(r["prompt_tokens"]) for r in records),
        "completion_tokens_total": sum(int(r["completion_tokens"]) for r in records),
        "cached_tokens_total": sum(int(r["cached_tokens"]) for r in records),
    }


def _build_arm_summary(
    *,
    arm: str,
    model_id: str,
    dataset_path: Path,
    dataset_sha256: str,
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    overall = _aggregate_routing_records(records)
    by_language = {
        lang: _aggregate_routing_records([r for r in records if r["language"] == lang])
        for lang in ("en", "uk", "ru")
    }
    return {
        "arm": arm,
        "model_id": model_id,
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "paracelsus_version": __version__,
        "guard_version": GUARD_VERSION,
        "calculators_count": len(list_calculator_slugs()),
        "overall": overall,
        "by_language": by_language,
    }


def _load_existing_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row["case_id"])] = row
    return out


def verify_dataset_manifest_sha256(dataset_path: Path) -> str:
    actual = compute_file_sha256(dataset_path)
    if dataset_path.resolve() == DEFAULT_DATASET.resolve():
        manifest = load_spec_json("dataset_manifest.json")
        expected = manifest["suggest_router_benchmark_v1"]["file_sha256"]
        if actual != expected:
            raise ValueError(
                f"Frozen benchmark SHA-256 mismatch: expected {expected}, got {actual}"
            )
    return actual


def run_arm_b(
    adapter: ModelAdapter,
    *,
    cases: Sequence[dict[str, Any]],
    dataset_path: Path,
    dataset_sha256: str,
    model_id: str,
    limit: int = 8,
    output_dir: Path | None = None,
    resume: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Run Arm B-full (Hybrid Top-8 -> LLM enum) and derive offline Arm B-gated."""
    pred_path = output_dir / "arm_b_predictions.jsonl" if output_dir is not None else None
    existing: dict[str, dict[str, Any]] = {}
    if pred_path is not None:
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        if resume and pred_path.exists():
            existing = _load_existing_jsonl(pred_path)
        elif not resume and pred_path.exists():
            pred_path.unlink()

    records_by_id: dict[str, dict[str, Any]] = dict(existing)
    fh = pred_path.open("a", encoding="utf-8") if pred_path is not None else None
    try:
        for case in cases:
            cid = str(case["case_id"])
            if cid in records_by_id:
                continue
            note = str(case["patient_note"])
            t_sug = time.perf_counter()
            sugs, auto_id = suggest_calculators(note, limit=limit)
            sug_ms = (time.perf_counter() - t_sug) * 1000.0
            cand_slugs = [s.calculator_id for s in sugs]

            if not cand_slugs:
                row = _score_routing_record(
                    case,
                    [],
                    llm_called=False,
                    valid_json=True,
                    valid_schema=True,
                    suggest_latency_ms=sug_ms,
                    llm_latency_ms=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cached_tokens=0,
                    raw_response_text=None,
                    suggest_top_k=[],
                    suggest_auto_select_id=auto_id,
                )
            else:
                schema = build_routing_json_schema(cand_slugs)
                messages = build_arm_b_messages(note, cand_slugs)
                t_llm = time.perf_counter()
                resp = adapter.complete(
                    messages,
                    json_schema=schema,
                    schema_name="paracelsus_route_arm_b",
                    temperature=0.0,
                    max_tokens=64,
                )
                llm_ms = (time.perf_counter() - t_llm) * 1000.0
                ranked, v_json, v_schema = parse_routing_response(
                    resp.raw_text,
                    set(cand_slugs),
                )
                row = _score_routing_record(
                    case,
                    ranked,
                    llm_called=True,
                    valid_json=v_json,
                    valid_schema=v_schema,
                    suggest_latency_ms=sug_ms,
                    llm_latency_ms=llm_ms,
                    prompt_tokens=resp.metrics.prompt_tokens,
                    completion_tokens=resp.metrics.completion_tokens,
                    cached_tokens=resp.metrics.cached_tokens,
                    raw_response_text=resp.raw_text,
                    suggest_top_k=cand_slugs,
                    suggest_auto_select_id=auto_id,
                )

            records_by_id[cid] = row
            if fh is not None:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
    finally:
        if fh is not None:
            fh.close()

    ordered = [
        records_by_id[str(c["case_id"])] for c in cases if str(c["case_id"]) in records_by_id
    ]
    gated = derive_arm_b_gated_records(ordered)
    sum_full = _build_arm_summary(
        arm="B_hybrid_top8_full",
        model_id=model_id,
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha256,
        records=ordered,
    )
    sum_gated = _build_arm_summary(
        arm="B_hybrid_top8_gated_offline",
        model_id=model_id,
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha256,
        records=gated,
    )
    return sum_full, sum_gated, ordered


def run_arm_c(
    adapter: ModelAdapter,
    *,
    cases: Sequence[dict[str, Any]],
    dataset_path: Path,
    dataset_sha256: str,
    model_id: str,
    output_dir: Path | None = None,
    resume: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Arm C (Pure LLM over all 42 calculators with invariant KV-cached system prompt)."""
    all_slugs = list(list_calculator_slugs())
    allowed_set = set(all_slugs)
    sys_prompt = build_arm_c_system_prompt(all_slugs)
    sys_prompt_sha = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()
    schema = build_routing_json_schema(all_slugs)

    pred_path = output_dir / "arm_c_predictions.jsonl" if output_dir is not None else None
    existing: dict[str, dict[str, Any]] = {}
    if pred_path is not None:
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        if resume and pred_path.exists():
            existing = _load_existing_jsonl(pred_path)
        elif not resume and pred_path.exists():
            pred_path.unlink()

    records_by_id: dict[str, dict[str, Any]] = dict(existing)
    fh = pred_path.open("a", encoding="utf-8") if pred_path is not None else None
    try:
        for case in cases:
            cid = str(case["case_id"])
            if cid in records_by_id:
                continue
            messages = build_arm_c_messages(str(case["patient_note"]), sys_prompt)
            t_llm = time.perf_counter()
            resp = adapter.complete(
                messages,
                json_schema=schema,
                schema_name="paracelsus_route_arm_c",
                temperature=0.0,
                max_tokens=64,
            )
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            ranked, v_json, v_schema = parse_routing_response(resp.raw_text, allowed_set)
            row = _score_routing_record(
                case,
                ranked,
                llm_called=True,
                valid_json=v_json,
                valid_schema=v_schema,
                suggest_latency_ms=0.0,
                llm_latency_ms=llm_ms,
                prompt_tokens=resp.metrics.prompt_tokens,
                completion_tokens=resp.metrics.completion_tokens,
                cached_tokens=resp.metrics.cached_tokens,
                raw_response_text=resp.raw_text,
                suggest_top_k=[],
                suggest_auto_select_id=None,
            )
            records_by_id[cid] = row
            if fh is not None:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
    finally:
        if fh is not None:
            fh.close()

    ordered = [
        records_by_id[str(c["case_id"])] for c in cases if str(c["case_id"]) in records_by_id
    ]
    summary = _build_arm_summary(
        arm="C_pure_llm_42",
        model_id=model_id,
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha256,
        records=ordered,
    )
    summary["system_prompt_sha256"] = sys_prompt_sha
    return summary, ordered


def render_comparison_markdown(
    *,
    arm_a: dict[str, Any],
    arm_b_full: dict[str, Any] | None = None,
    arm_b_gated: dict[str, Any] | None = None,
    arm_c: dict[str, Any] | None = None,
) -> str:
    """Render side-by-side Arm A / B-full / B-gated / C Markdown comparison table."""
    lines = [
        "# Track 2 — A/B/C Autonomous Routing Comparison",
        "",
        f"- **Dataset SHA-256:** `{arm_a['dataset_sha256']}`",
        f"- **Paracelsus / Guard / Calculators:** `{__version__}` / `{GUARD_VERSION}` / "
        f"`{arm_a['calculators_count']}`",
        "",
        (
            "| Arm | Model | Top-1 | Acc Top-1 | Top-3 | Paired Top-1 | Peer Conf "
            "| Neg FP | LLM Bypass | Med/P95 ms |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    a_ov = arm_a["overall"]
    lines.append(
        f"| `Arm A` | deterministic | {a_ov['top1_recall']:.2f}% | "
        f"{a_ov['acceptable_top1_recall']:.2f}% | {a_ov['top3_recall']:.2f}% | "
        f"{a_ov['paired_variant_top1_accuracy']:.2f}% | "
        f"{a_ov['paired_variant_peer_confusion_rate']:.2f}% | "
        f"{a_ov['negative_auto_select_false_trigger_rate']:.2f}% | 100.00% | "
        f"{a_ov['latency_median_ms']} / {a_ov['latency_p95_ms']} |"
    )
    for label, s in (
        ("Arm B-full", arm_b_full),
        ("Arm B-gated", arm_b_gated),
        ("Arm C", arm_c),
    ):
        if s is None:
            continue
        ov = s["overall"]
        lines.append(
            f"| `{label}` | `{s['model_id']}` | {ov['top1_recall']:.2f}% | "
            f"{ov['acceptable_top1_recall']:.2f}% | {ov['top3_recall']:.2f}% | "
            f"{ov['paired_variant_top1_accuracy']:.2f}% | "
            f"{ov['paired_variant_peer_confusion_rate']:.2f}% | "
            f"{ov['negative_false_trigger_rate']:.2f}% | {ov['llm_bypass_rate']:.2f}% | "
            f"{ov['latency_median_ms']} / {ov['latency_p95_ms']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track 2 A/B/C routing experiment.")
    parser.add_argument("--arm", choices=["b", "c", "both"], default="both")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument(
        "--endpoint",
        "--endpoint-url",
        dest="endpoint",
        default="http://127.0.0.1:8080",
    )
    parser.add_argument("--model", "--model-id", dest="model", default="local-model")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    dataset_sha = verify_dataset_manifest_sha256(args.dataset)
    cases = load_suggest_benchmark_cases(args.dataset)
    if args.max_cases is not None:
        cases = cases[: max(0, int(args.max_cases))]
    base_url = normalize_openai_base_url(args.endpoint)
    all_slugs = list(list_calculator_slugs())
    arm_c_schema = build_routing_json_schema(all_slugs)
    arm_b_sample_schema = build_routing_json_schema(all_slugs[: args.limit])

    if args.dry_run:
        print(
            f"[DRY-RUN] dataset={args.dataset} sha256={dataset_sha[:12]}... n_cases={len(cases)} "
            f"arm={args.arm} endpoint={base_url}/v1/chat/completions model={args.model} "
            f"arm_b_enum_n={len(arm_b_sample_schema['properties']['primary']['enum'])} "
            f"arm_c_enum_n={len(arm_c_schema['properties']['primary']['enum'])}"
        )
        return 0

    arm_a = evaluate_suggest_benchmark(args.dataset, limit=args.limit)
    sum_b_full: dict[str, Any] | None = None
    sum_b_gated: dict[str, Any] | None = None
    sum_c: dict[str, Any] | None = None

    with OpenAICompatibleAdapter(
        base_url=base_url,
        model=args.model,
        timeout_sec=args.timeout,
    ) as adapter:
        if args.arm in {"b", "both"}:
            sum_b_full, sum_b_gated, _ = run_arm_b(
                adapter,
                cases=cases,
                dataset_path=args.dataset,
                dataset_sha256=dataset_sha,
                model_id=args.model,
                limit=args.limit,
                output_dir=args.output_dir,
                resume=args.resume,
            )
        if args.arm in {"c", "both"}:
            sum_c, _ = run_arm_c(
                adapter,
                cases=cases,
                dataset_path=args.dataset,
                dataset_sha256=dataset_sha,
                model_id=args.model,
                output_dir=args.output_dir,
                resume=args.resume,
            )

    md = render_comparison_markdown(
        arm_a=arm_a,
        arm_b_full=sum_b_full,
        arm_b_gated=sum_b_gated,
        arm_c=sum_c,
    )
    print(md, end="")

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if sum_b_full is not None:
            (args.output_dir / "arm_b_full_summary.json").write_text(
                json.dumps(sum_b_full, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        if sum_b_gated is not None:
            (args.output_dir / "arm_b_gated_summary.json").write_text(
                json.dumps(sum_b_gated, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        if sum_c is not None:
            (args.output_dir / "arm_c_summary.json").write_text(
                json.dumps(sum_c, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        (args.output_dir / "routing_comparison.md").write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
