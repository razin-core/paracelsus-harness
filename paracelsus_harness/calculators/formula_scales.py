"""Backwards-compatible re-exports of clinical formula calculators from domain modules."""

from __future__ import annotations

from paracelsus_harness.calculators.base import SexLiteral
from paracelsus_harness.calculators.cardiology import bmi, bsa_mosteller
from paracelsus_harness.calculators.hepatology import meld_na_2016
from paracelsus_harness.calculators.nephrology import (
    anion_gap,
    ckd_epi_2021_cr,
    cockcroft_gault_crcl,
    corrected_calcium,
)

__all__ = [
    "SexLiteral",
    "anion_gap",
    "bmi",
    "bsa_mosteller",
    "ckd_epi_2021_cr",
    "cockcroft_gault_crcl",
    "corrected_calcium",
    "meld_na_2016",
]
