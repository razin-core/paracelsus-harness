"""Backwards-compatible re-exports of clinical point-score calculators from domain modules."""

from __future__ import annotations

from paracelsus_harness.calculators.base import SexLiteral
from paracelsus_harness.calculators.cardiology import cha2ds2_vasc, heart_score
from paracelsus_harness.calculators.critical_care import (
    centor_mcisaac,
    curb_65,
    gcs,
    qsofa,
    sirs,
    wells_dvt,
    wells_pe,
)
from paracelsus_harness.calculators.hematology import isth_dic
from paracelsus_harness.calculators.hepatology import bisap, child_pugh, glasgow_blatchford

__all__ = [
    "SexLiteral",
    "bisap",
    "centor_mcisaac",
    "cha2ds2_vasc",
    "child_pugh",
    "curb_65",
    "gcs",
    "glasgow_blatchford",
    "heart_score",
    "isth_dic",
    "qsofa",
    "sirs",
    "wells_dvt",
    "wells_pe",
]
