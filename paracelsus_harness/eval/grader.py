"""MedCalc-Bench-Verified grader and M0 answer parser."""

from __future__ import annotations

import math
import re

_ANSWER_LINE_RE = re.compile(
    r"answer\s*[:=]\s*[*_`]*\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?<!\d\.)([+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?!(?:\d|_|\.\d|(?:st|nd|rd|th)(?![A-Za-z0-9_])))",
    re.IGNORECASE,
)


def grade_prediction(
    pred: float | int | None,
    *,
    ground_truth: float,
    lower_limit: float,
    upper_limit: float,
) -> bool:
    """Grade a predicted answer strictly via [lower_limit, upper_limit] (ignoring Output Type)."""
    if pred is None:
        return False
    val = float(pred)
    gt = float(ground_truth)
    raw_lo = float(lower_limit)
    raw_hi = float(upper_limit)
    if not (
        math.isfinite(val)
        and math.isfinite(gt)
        and math.isfinite(raw_lo)
        and math.isfinite(raw_hi)
    ):
        return False
    lo = min(raw_lo, raw_hi)
    hi = max(raw_lo, raw_hi)
    if abs(hi - lo) < 1e-9:
        return abs(val - gt) < 1e-6
    return (lo - 1e-9) <= val <= (hi + 1e-9)


def parse_m0_answer(raw_text: str) -> float | None:
    """Parse M0 free-text output: explicit 'Answer: <number>' first, then last-line fallback."""
    if not raw_text or not raw_text.strip():
        return None

    explicit_matches = _ANSWER_LINE_RE.findall(raw_text)
    if explicit_matches:
        token = explicit_matches[-1].replace(",", "")
        try:
            val = float(token)
            return val if math.isfinite(val) else None
        except ValueError:
            return None

    non_empty_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not non_empty_lines:
        return None
    last_line = non_empty_lines[-1]
    fallback_matches = _NUMBER_RE.findall(last_line)
    if not fallback_matches:
        return None
    token = fallback_matches[-1].replace(",", "")
    try:
        val = float(token)
        return val if math.isfinite(val) else None
    except ValueError:
        return None
