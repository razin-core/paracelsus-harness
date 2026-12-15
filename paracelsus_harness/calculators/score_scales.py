"""Backwards-compatible re-exports of clinical point-score calculators from domain modules."""

from __future__ import annotations

from paracelsus_harness.calculators.base import SexLiteral
from paracelsus_harness.calculators.cardiology import cha2ds2_vasc, heart_score
from paracelsus_harness.calculators.critical_care import curb_65, wells_dvt, wells_pe

__all__ = [
    "SexLiteral",
    "cha2ds2_vasc",
    "curb_65",
    "heart_score",
    "wells_dvt",
    "wells_pe",
]
