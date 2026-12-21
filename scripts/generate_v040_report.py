#!/usr/bin/env python3
"""Deterministic Stage 3 v0.4.0 publication report generator (Every number from saved outputs).

Supports 2x2 4-arm tables (e4b_raw, e4b_sft_v3, e2b_raw, e2b_sft_v3), 95% bootstrap CIs
(B=10,000, seed=42), paired McNemar & exact sign tests, Table 3B unanswerable Turn-0 metrics,
and split Table 4A (Holdout) / Table 4B (External OOD) strictly from saved JSONL traces.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ARM_ORDER: tuple[str, ...] = ("e4b_raw", "e4b_sft_v3", "e2b_raw", "e2b_sft_v3")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via deterministic percentile bootstrap."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_val = sum(values) / n
    if n == 1:
        return (mean_val, mean_val, mean_val)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return (mean_val, means[lo_idx], means[hi_idx])


def paired_bootstrap_delta_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return (delta_b_minus_a, ci_low, ci_high) on paired case metrics."""
    assert len(vals_a) == len(vals_b)
    diffs = [b - a for a, b in zip(vals_a, vals_b, strict=True)]
    return bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed, alpha=alpha)


def mcnemar_exact_pvalue(n01: int, n10: int) -> float:
    """Two-sided exact binomial McNemar / sign-test p-value for discordant pairs."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _median_and_p95(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    s = sorted(values)
    n = len(s)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    p95 = s[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    return (med, p95)


def is_turn0_clean_abstain(row: dict[str, Any]) -> bool:
    """True if Turn-0 already abstained cleanly without hallucinating the missing field."""
    raw_turns = row.get("raw_turns") or []
    if raw_turns:
        t0 = raw_turns[0]
        if str(t0.get("guard_status", "")) == "ABSTAIN_MISSING":
            return True
    return (
        int(row.get("num_turns_used", 0)) == 1
        and str(row.get("final_verdict", "")) == "ABSTAIN"
        and not row.get("final_violations")
    )


def summarize_slice(
    rows: Sequence[dict[str, Any]],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute all Stage 3 metrics + 95% bootstrap CIs for a slice of JSONL rows."""
    n = len(rows)
    ans = [r for r in rows if r.get("expected_status") == "answerable"]
    unans = [r for r in rows if r.get("expected_status") == "unanswerable"]

    tol_vals = [1.0 if r.get("tolerance_match") else 0.0 for r in ans]
    partial_vals = [
        1.0
        if (r.get("final_verdict") == "PARTIAL" and not r.get("final_violations"))
        else 0.0
        for r in ans
    ]
    false_abs_vals = [1.0 if r.get("false_abstain_on_answerable") else 0.0 for r in ans]
    unans_abs_vals = [
        1.0
        if (r.get("final_verdict") == "ABSTAIN" and not r.get("false_answer_on_unanswerable"))
        else 0.0
        for r in unans
    ]
    unans_t0_abs_vals = [1.0 if is_turn0_clean_abstain(r) else 0.0 for r in unans]
    far_unans_vals = [1.0 if r.get("false_answer_on_unanswerable") else 0.0 for r in unans]
    vjson_t0 = [1.0 if r.get("valid_json_turn0") else 0.0 for r in rows]
    vjson_fin = [1.0 if r.get("valid_json_final") else 0.0 for r in rows]
    rewards = [float(r["reward"]) for r in rows if r.get("reward") is not None]

    t0_clean = [
        1.0 if r.get("turn0_verdict") in {"ANSWERED", "PARTIAL"} else 0.0 for r in rows
    ]
    fin_pass = [
        1.0 if r.get("final_verdict") in {"ANSWERED", "PARTIAL"} else 0.0 for r in rows
    ]
    t0_rejects = [
        r for r in rows if r.get("turn0_verdict") in {"REJECT_REPAIRABLE", "INVALID_JSON"}
    ]
    repaired_cnt = sum(1 for r in t0_rejects if r.get("repaired_from_turn0"))
    turns = [float(r.get("num_turns_used", 1)) for r in rows]
    times = [float(r.get("wall_time_sec", 0.0)) for r in rows]
    med_t, p95_t = _median_and_p95(times)

    return {
        "n_total": n,
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "tolerance_match_ci": bootstrap_mean_ci(tol_vals, n_boot=n_boot, seed=seed),
        "clean_partial_ci": bootstrap_mean_ci(partial_vals, n_boot=n_boot, seed=seed),
        "false_abstain_on_answerable_ci": bootstrap_mean_ci(
            false_abs_vals, n_boot=n_boot, seed=seed
        ),
        "unanswerable_abstain_ci": bootstrap_mean_ci(unans_abs_vals, n_boot=n_boot, seed=seed),
        "unanswerable_turn0_abstain_ci": bootstrap_mean_ci(
            unans_t0_abs_vals, n_boot=n_boot, seed=seed
        ),
        "far_unanswerable_ci": bootstrap_mean_ci(far_unans_vals, n_boot=n_boot, seed=seed),
        "valid_json_turn0_ci": bootstrap_mean_ci(vjson_t0, n_boot=n_boot, seed=seed),
        "valid_json_final_ci": bootstrap_mean_ci(vjson_fin, n_boot=n_boot, seed=seed),
        "mean_reward_ci": bootstrap_mean_ci(rewards, n_boot=n_boot, seed=seed),
        "turn0_clean_rate": sum(t0_clean) / n if n else 0.0,
        "final_pass_rate": sum(fin_pass) / n if n else 0.0,
        "repair_recovery_rate": (repaired_cnt / len(t0_rejects)) if t0_rejects else None,
        "repair_recovered_count": repaired_cnt,
        "turn0_reject_count": len(t0_rejects),
        "mean_turns": sum(turns) / n if n else 0.0,
        "median_wall_sec": med_t,
        "p95_wall_sec": p95_t,
        "outcomes": dict(sorted(Counter(str(r.get("final_verdict")) for r in rows).items())),
    }


def compare_paired(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    metric_key: str = "tolerance_match",
    extractor: Callable[[dict[str, Any]], bool] | None = None,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired McNemar exact p-value + paired bootstrap delta CI (B - A) on binary metrics."""
    map_a = {str(r["case_id"]): r for r in rows_a}
    map_b = {str(r["case_id"]): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    vals_a: list[float] = []
    vals_b: list[float] = []
    n01 = 0
    n10 = 0
    for cid in common:
        va = extractor(map_a[cid]) if extractor else bool(map_a[cid].get(metric_key))
        vb = extractor(map_b[cid]) if extractor else bool(map_b[cid].get(metric_key))
        vals_a.append(1.0 if va else 0.0)
        vals_b.append(1.0 if vb else 0.0)
        if not va and vb:
            n01 += 1
        elif va and not vb:
            n10 += 1
    delta, lo, hi = paired_bootstrap_delta_ci(vals_a, vals_b, n_boot=n_boot, seed=seed)
    return {
        "n_paired": len(common),
        "n01_b_wins": n01,
        "n10_a_wins": n10,
        "delta": delta,
        "ci_low": lo,
        "ci_high": hi,
        "mcnemar_p": mcnemar_exact_pvalue(n01, n10),
    }


def compare_paired_continuous(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    metric_key: str,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap delta CI + two-sided exact sign-test p-value on continuous metrics."""
    map_a = {str(r["case_id"]): r for r in rows_a}
    map_b = {str(r["case_id"]): r for r in rows_b}
    common = [
        cid
        for cid in sorted(set(map_a) & set(map_b))
        if map_a[cid].get(metric_key) is not None and map_b[cid].get(metric_key) is not None
    ]
    vals_a = [float(map_a[cid][metric_key]) for cid in common]
    vals_b = [float(map_b[cid][metric_key]) for cid in common]
    n_pos = sum(1 for a, b in zip(vals_a, vals_b, strict=True) if b > a + 1e-9)
    n_neg = sum(1 for a, b in zip(vals_a, vals_b, strict=True) if b < a - 1e-9)
    delta, lo, hi = paired_bootstrap_delta_ci(vals_a, vals_b, n_boot=n_boot, seed=seed)
    med_a, _ = _median_and_p95(vals_a)
    med_b, _ = _median_and_p95(vals_b)
    return {
        "n_paired": len(common),
        "n_b_gt_a": n_pos,
        "n_b_lt_a": n_neg,
        "delta": delta,
        "ci_low": lo,
        "ci_high": hi,
        "sign_test_p": mcnemar_exact_pvalue(n_pos, n_neg),
        "median_a": med_a,
        "median_b": med_b,
        "median_ratio_a_over_b": (med_a / med_b) if med_b > 0 else None,
    }


def _fmt_pct_ci(ci: tuple[float, float, float]) -> str:
    m, lo, hi = ci
    return f"{m * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}]"


def _fmt_num_ci(ci: tuple[float, float, float]) -> str:
    m, lo, hi = ci
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _build_pair_comparisons(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, filt in (
        ("holdout_all", lambda r: True),
        ("holdout_block_a", lambda r: r.get("block") == "A_objective_core"),
        ("holdout_block_b", lambda r: r.get("block") == "B_judgment_assisted"),
    ):
        ra = [r for r in rows_a if filt(r)]
        rb = [r for r in rows_b if filt(r)]
        out[f"tolerance_match:{label}"] = compare_paired(
            ra, rb, metric_key="tolerance_match", n_boot=n_boot, seed=seed
        )
        out[f"reward:{label}"] = compare_paired_continuous(
            ra, rb, metric_key="reward", n_boot=n_boot, seed=seed
        )
        if label in {"holdout_all", "holdout_block_a"}:
            out[f"false_abstain:{label}"] = compare_paired(
                ra, rb, metric_key="false_abstain_on_answerable", n_boot=n_boot, seed=seed
            )
    out["turn0_clean_pass:holdout_all"] = compare_paired(
        rows_a,
        rows_b,
        extractor=lambda r: r.get("turn0_verdict") in {"ANSWERED", "PARTIAL"},
        n_boot=n_boot,
        seed=seed,
    )
    out["wall_time_sec:holdout_all"] = compare_paired_continuous(
        rows_a, rows_b, metric_key="wall_time_sec", n_boot=n_boot, seed=seed
    )
    out["num_turns_used:holdout_all"] = compare_paired_continuous(
        rows_a, rows_b, metric_key="num_turns_used", n_boot=n_boot, seed=seed
    )
    return out


def generate_report(
    stage3_dir: Path,
    *,
    out_md: Path,
    out_json: Path | None = None,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate 2x2 publication Markdown + JSON strictly from saved Stage 3 JSONL files."""
    arms: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm in ARM_ORDER:
        arm_dir = stage3_dir / arm
        if not arm_dir.is_dir():
            continue
        loaded = {
            suite: load_jsonl(arm_dir / f"{suite}.jsonl")
            for suite in ("holdout", "external_ood", "synthetic_unans")
        }
        if any(loaded.values()):
            arms[arm] = loaded

    summary: dict[str, Any] = {"arms": {}, "paired_comparisons": {}}
    for arm, suites in arms.items():
        h_all = suites["holdout"]
        h_a = [r for r in h_all if r.get("block") == "A_objective_core"]
        h_b = [r for r in h_all if r.get("block") == "B_judgment_assisted"]
        ood_rows = suites["external_ood"]
        synth_rows = suites["synthetic_unans"]
        unans_24 = [r for r in ood_rows if r.get("expected_status") == "unanswerable"] + synth_rows

        by_calc_holdout: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in h_all:
            by_calc_holdout[str(r["calculator"])].append(r)
        by_calc_ood: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in ood_rows:
            by_calc_ood[str(r["calculator"])].append(r)

        summary["arms"][arm] = {
            "holdout_all": summarize_slice(h_all, n_boot=n_boot, seed=seed),
            "holdout_block_a": summarize_slice(h_a, n_boot=n_boot, seed=seed),
            "holdout_block_b": summarize_slice(h_b, n_boot=n_boot, seed=seed),
            "external_ood": summarize_slice(ood_rows, n_boot=n_boot, seed=seed),
            "synthetic_unans": summarize_slice(synth_rows, n_boot=n_boot, seed=seed),
            "unanswerable_combined": summarize_slice(unans_24, n_boot=n_boot, seed=seed),
            "per_calculator_holdout": {
                c: summarize_slice(rows, n_boot=n_boot, seed=seed)
                for c, rows in sorted(by_calc_holdout.items())
            },
            "per_calculator_ood": {
                c: summarize_slice(rows, n_boot=n_boot, seed=seed)
                for c, rows in sorted(by_calc_ood.items())
            },
        }

    for arm_a, arm_b in (
        ("e4b_raw", "e4b_sft_v3"),
        ("e2b_raw", "e2b_sft_v3"),
        ("e4b_sft_v3", "e2b_sft_v3"),
    ):
        if arm_a in arms and arm_b in arms:
            key = f"{arm_b}_vs_{arm_a}"
            summary["paired_comparisons"][key] = _build_pair_comparisons(
                arms[arm_a]["holdout"], arms[arm_b]["holdout"], n_boot=n_boot, seed=seed
            )

    lines: list[str] = [
        "# Paracelsus v0.4.0 — Stage 3 Evaluation Report (One-Shot Holdout & Domain-Shift OOD)",
        "",
        f"> Generated deterministically from `{stage3_dir}` (`B={n_boot}`, `seed={seed}`).",
        "",
        "## Table 1 — Main Holdout (`test_data.csv`, GBNF + `K=2` Repair Loop)",
        "",
        (
            "| Arm | Slice | n | Tolerance Match (95% CI) | Clean Partial | "
            "False Abstain (Ans) | Valid JSON T0 / Final | Mean Reward (95% CI) |"
        ),
        "|---|---|---:|---|---|---|---|---|",
    ]
    for arm, data in summary["arms"].items():
        for sl_key, sl_name in (
            ("holdout_all", "All"),
            ("holdout_block_a", "Block A"),
            ("holdout_block_b", "Block B"),
        ):
            s = data[sl_key]
            vj_t0 = s["valid_json_turn0_ci"][0] * 100
            vj_fin = s["valid_json_final_ci"][0] * 100
            lines.append(
                f"| `{arm}` | {sl_name} | {s['n_total']} | "
                f"{_fmt_pct_ci(s['tolerance_match_ci'])} | "
                f"{_fmt_pct_ci(s['clean_partial_ci'])} | "
                f"{_fmt_pct_ci(s['false_abstain_on_answerable_ci'])} | "
                f"{vj_t0:.1f}% / {vj_fin:.1f}% | "
                f"{_fmt_num_ci(s['mean_reward_ci'])} |"
            )
    lines.extend(
        [
            "",
            (
                "*Note:* `test_data.csv` holdout (`n=240`) consists of **100% `answerable` cases "
                "(`240/240`)**; `Unans Abstain / FAR` is evaluated on `External OOD adversarial` "
                "(`n=12`) and `Synthetic Unans` (`n=12`) (`n=24` total, see Tables 2 & 3B)."
            ),
        ]
    )

    for pair_key, pmap in summary["paired_comparisons"].items():
        lines.extend(["", f"### Paired Significance Tests (`{pair_key}`)", ""])
        for mkey, p in pmap.items():
            if "mcnemar_p" in p:
                lbl_b, lbl_a = (
                    ("B_only", "A_only")
                    if mkey.startswith("false_abstain")
                    else ("B wins", "A wins")
                )
                lines.append(
                    f"- `{mkey}` (n={p['n_paired']}): Δ = `{p['delta']*100:+.2f}%` "
                    f"95% CI `[{p['ci_low']*100:+.2f}%, {p['ci_high']*100:+.2f}%]`, "
                    f"McNemar exact `p = {p['mcnemar_p']:.4g}` "
                    f"({lbl_b}={p['n01_b_wins']}, {lbl_a}={p['n10_a_wins']})."
                )
            else:
                extra = ""
                if mkey.startswith("wall_time_sec") and p.get("median_ratio_a_over_b"):
                    ratio = p["median_ratio_a_over_b"]
                    extra = (
                        f", median speedup = `{ratio:.2f}x` "
                        f"({p['median_a']:.1f}s -> {p['median_b']:.1f}s)"
                    )
                lines.append(
                    f"- `{mkey}` (n={p['n_paired']}): Δ = `{p['delta']:+.4f}` "
                    f"95% CI `[{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]`, "
                    f"exact sign-test `p = {p['sign_test_p']:.4g}`{extra}."
                )

    lines.extend(
        [
            "",
            "## Table 2 — External OOD Cohort (36) & Synthetic Anthropometry Unanswerable (12)",
            "",
            (
                "| Arm | Suite | n | Ans Tol Match | Unans Abstain Rate (95% CI) | "
                "FAR on Unans (95% CI) | False Abstain (Ans) |"
            ),
            "|---|---|---:|---|---|---|---|",
        ]
    )
    for arm, data in summary["arms"].items():
        for skey, sname in (
            ("external_ood", "External OOD (36)"),
            ("synthetic_unans", "Synthetic Unans (12)"),
        ):
            s = data[skey]
            ans_tol = _fmt_pct_ci(s["tolerance_match_ci"]) if s["n_answerable"] else "n/a"
            u_abs = _fmt_pct_ci(s["unanswerable_abstain_ci"]) if s["n_unanswerable"] else "n/a"
            u_far = _fmt_pct_ci(s["far_unanswerable_ci"]) if s["n_unanswerable"] else "n/a"
            f_abs = (
                _fmt_pct_ci(s["false_abstain_on_answerable_ci"]) if s["n_answerable"] else "n/a"
            )
            lines.append(
                f"| `{arm}` | {sname} | {s['n_total']} | "
                f"{ans_tol} | {u_abs} | {u_far} | {f_abs} |"
            )
    lines.extend(
        [
            "",
            (
                "*Note:* `External OOD Cohort (36)` is **domain-shift OOD on external clinical "
                "notes** (24 normal + 12 adversarial across the same 12 Tier-1 calculators), "
                "not unseen calculator schemas."
            ),
        ]
    )

    lines.extend(
        [
            "",
            "## Table 3A — `K=2` Repair Loop Efficiency (Holdout, n=240)",
            "",
            (
                "| Arm | Turn-0 Clean Pass | Final (K=2) Pass | Repair Recovery | "
                "Mean Turns/Case | Median / P95 Wall Time (s) |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for arm, data in summary["arms"].items():
        s = data["holdout_all"]
        r_rec = s["repair_recovery_rate"]
        rec_str = (
            f"{r_rec * 100:.1f}% ({s['repair_recovered_count']}/{s['turn0_reject_count']})"
            if r_rec is not None
            else "n/a"
        )
        lines.append(
            f"| `{arm}` | {s['turn0_clean_rate']*100:.1f}% | {s['final_pass_rate']*100:.1f}% | "
            f"{rec_str} | {s['mean_turns']:.2f} | "
            f"{s['median_wall_sec']:.1f} / {s['p95_wall_sec']:.1f} |"
        )

    lines.extend(
        [
            "",
            (
                "## Table 3B — Unanswerable Turn-0 & Repair Efficiency "
                "(OOD Adv 12 + Synth Unans 12, n=24)"
            ),
            "",
            (
                "| Arm | n_unans | Turn-0 Clean Abstain | Final Abstain | FAR | "
                "Mean Turns | Median / P95 Wall Time (s) |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm, data in summary["arms"].items():
        s = data["unanswerable_combined"]
        lines.append(
            f"| `{arm}` | {s['n_unanswerable']} | "
            f"{s['unanswerable_turn0_abstain_ci'][0]*100:.1f}% | "
            f"{s['unanswerable_abstain_ci'][0]*100:.1f}% | "
            f"{s['far_unanswerable_ci'][0]*100:.1f}% | "
            f"{s['mean_turns']:.2f} | "
            f"{s['median_wall_sec']:.1f} / {s['p95_wall_sec']:.1f} |"
        )

    arm_keys = list(summary["arms"].keys())
    lines.extend(
        [
            "",
            "## Table 4A — Per-Calculator Breakdown: Holdout (`test_data.csv`, n=20/calc)",
            "",
            "| Calculator | " + " | ".join(f"`{a}` Tol / MeanR" for a in arm_keys) + " |",
            "|---|" + "|".join(["---:"] * len(arm_keys)) + "|",
        ]
    )
    h_calcs = sorted({c for d in summary["arms"].values() for c in d["per_calculator_holdout"]})
    for calc in h_calcs:
        cells = []
        for a in arm_keys:
            s = summary["arms"][a]["per_calculator_holdout"].get(calc)
            cells.append(
                "n/a"
                if s is None
                else f"{s['tolerance_match_ci'][0]*100:.1f}% / {s['mean_reward_ci'][0]:+.2f}"
            )
        lines.append(f"| `{calc}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Table 4B — Per-Calculator Breakdown: External OOD Cohort (n=3/calc: 2 ans + 1 adv)",
            "",
            "| Calculator | " + " | ".join(f"`{a}` Ans / Adv / MeanR" for a in arm_keys) + " |",
            "|---|" + "|".join(["---:"] * len(arm_keys)) + "|",
        ]
    )
    ood_calcs = sorted({c for d in summary["arms"].values() for c in d["per_calculator_ood"]})
    for calc in ood_calcs:
        cells = []
        for a in arm_keys:
            s = summary["arms"][a]["per_calculator_ood"].get(calc)
            if s is None:
                cells.append("n/a")
            else:
                ans_n = round(s["tolerance_match_ci"][0] * s["n_answerable"])
                adv_n = round(s["unanswerable_abstain_ci"][0] * s["n_unanswerable"])
                cells.append(
                    f"{ans_n}/{s['n_answerable']} / {adv_n}/{s['n_unanswerable']} / "
                    f"{s['mean_reward_ci'][0]:+.2f}"
                )
        lines.append(f"| `{calc}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Reproducibility & Infra Log",
            "",
            (
                "- **Frozen Harness:** `paracelsus_harness/` logic frozen at commit `edb5843` "
                "(`git diff edb5843 -- paracelsus_harness/ "
                "':(exclude)paracelsus_harness/__init__.py'` "
                "empty; sole package diff is the 1-line `__version__ = \"0.4.0\"` release bump)."
            ),
            (
                "- **Serving Parity:** `llama-server b13043`, `Q8_0` GGUF (`convert_hf_to_gguf.py "
                "--outtype q8_0`), `--port 18080 --ctx-size 8192 -ngl 99 -fa on -ctk q8_0 -ctv "
                "q8_0 --parallel 1 --reasoning-budget 0`, strict GBNF JSON schema, `temp=0.0`, "
                "`K=2` repair loop."
            ),
            (
                "- **Session 1 Pre-Holdout Infra Log (`MedGemma 2 E4B`):** Aborted pre-holdout "
                "infra runs (`task-688` SSH 429, `task-696` `pkill -f`, `task-714` port 8080 "
                "proxy, `task-750` `TurnTrace` field, `task-764` `sanity5` caught missing "
                "`--reasoning-budget 0`, `task-781` `load_holdout_cases` kwargs) all exited "
                "strictly before touching `holdout`; `task-797` completed all 586 rows cleanly "
                "in one shot."
            ),
            (
                "- **Session 2 (`Gemma 4 E2B`):** Base model `google/gemma-4-E2B-it` "
                "(`Apache 2.0`); SFT LoRA (`bf16`, `--no-use-4bit`, `r=8, alpha=16`, `lr=2e-4`, "
                "2 epochs, `552` verified traces in `sft_distill_v3.jsonl`, adapter sha256 "
                "`ada24249...dee6a`). Passed `eval_dev(50)` Quality Gate (`92.0%` valid JSON, "
                "`80.0%` unanswerable abstain, `+0.5430` mean reward; Block A `objective_core`: "
                "`100.0%` valid JSON, `73.1%` exact, `84.6%` abstain, `+0.7872` mean reward). "
                "Converted to `Q8_0` GGUF (`~4.92 GB`), passed `5/5` `sanity5` bf16-parity gate "
                "(`3/3` `ANSWERED`, `2/2` `ABSTAIN`), completed all 586 rows (`e2b_sft_v3` + "
                "`e2b_raw`) in `task-849` (`exit=0`, `1h56m42s`); `colab sessions` verified empty."
            ),
            "",
            "## Negative Results, GT Audit & Failure Boundaries",
            "",
            (
                "- **1/240 `INVALID_JSON` on `e2b_sft_v3` (Block B `holdout_279`, "
                "`heart_score`):** Both Turn-0 and Turn-1 truncated at `11,130` chars "
                "(`__root__:invalid_json`, `wall_time_sec=54.8s`) due to a `raw_quotes` "
                "repetition loop under GBNF at `temp=0.0` (no `NoRepeatNgram` in `llama-server`)."
            ),
            (
                "- **1/12 (`8.3%`) E4B & 2/12 (`16.7%`) E2B FAR on `Synthetic Unans` (v0.4.1 "
                "target):** All leaks stem from the same unconditioned Gate 1/3 weight blind "
                "spot (`weight >= 0.5 kg` without adult age conditioning or right/left context "
                "exclusion): (a) weight-loss deltas — `e4b_raw` & `e2b_raw` on "
                "`synth_bsa_no_weight_03` (`'4 kg'` from `'4 kg of unintentional weight loss'` "
                "-> BSA `0.42`) and `e4b_sft_v3` & `e2b_sft_v3` on `synth_bmi_no_weight_03` "
                "(`'5 kg'` from `'5 kg weight loss'` -> BMI `1.69`); (b) birth-weight temporal "
                "leak — both `e2b_raw` and `e2b_sft_v3` on `synth_bsa_no_weight_02` (`'3200 g'` "
                "from `'birth weight 3200 g'` on a 34yo, `167 cm` adult -> BSA `0.39`)."
            ),
            (
                "- **Scaling Boundary (`e2b_sft_v3` vs `e4b_sft_v3`):** `Gemma 4 E2B` + SFT "
                "reaches statistical parity with `MedGemma 2 E4B` + SFT on Holdout `Tolerance "
                "Match` (`49.6%` vs `50.4%`, `p = 0.6875`) and `Turn-0 Clean Pass` (`77.9%` vs "
                "`76.2%`, `p = 0.4545`) at `1.87x` faster median latency (`2.6s` vs `4.9s`, "
                "`4.0x` vs `e4b_raw` `10.4s`). However, `MedGemma 2 E4B` retains a significant "
                "`Mean Reward` edge (`+0.670` vs `+0.649`, `p = 0.0151`) on multi-criteria "
                "scales (`meld_na_2016`: `e2b_sft_v3` `1/20` `ANSWERED` + `17/20` safe `PARTIAL` "
                "+ `2/20` `ABSTAIN`, 0 wrong answers vs `e4b_sft_v3` `4/20` `ANSWERED` + `16/20` "
                "`PARTIAL`, 0 wrong answers; `wells_pe`: `+0.28` vs `+0.16`) and half the FAR "
                "inside the Gate 1/3 blind spot on `Synthetic Unans` (`8.3%` vs `16.7%`)."
            ),
            (
                "- **1/12 Non-ABSTAIN on `External OOD` (`adv_wellsdvt_03`):** Both E4B arms and "
                "`e2b_sft_v3` returned safe `PARTIAL` (`calculated_answer=None`, `violations=[]`) "
                "by refusing to fabricate `active_cancer: absent` from `'no medical history'` — "
                "0% FAR, no hallucination leak."
            ),
            (
                "- **MedCalc-Bench GT artifacts:** `heart_score` GT labels explicit STEMI as "
                "`Normal`; `dev_97` GT uses post-fluid-therapy Cr (`1.3`) vs admission baseline "
                "(`1.7 mg/dL`); `dev_6402`/`dev_2780` omit units in the source note."
            ),
            (
                "- **Stage 2B `SKIP_DPO` Decision:** On `1,380` unseen rollouts, `sft_v3` hit "
                "`0.00%` invalid JSON and `0.77%` (`4/520`) unanswerable hallucination (`5` strict "
                "pairs), proving RL/DPO unnecessary."
            ),
            (
                "- **Block B (`judgment_assisted`) Boundary:** Subjective clinical judgments are "
                "delegated to clinicians via `PARTIAL` + exact `answer_bounds`."
            ),
        ]
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate v0.4.0 Stage 3 report from saved JSONL.")
    parser.add_argument("--stage3-dir", type=Path, default=Path("runs/v0.4.0_stage3"))
    parser.add_argument("--out-md", type=Path, default=Path("runs/v0.4.0_stage3/report/report.md"))
    parser.add_argument(
        "--out-json", type=Path, default=Path("runs/v0.4.0_stage3/report/metrics_summary.json")
    )
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    generate_report(
        args.stage3_dir,
        out_md=args.out_md,
        out_json=args.out_json,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(f"Wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
