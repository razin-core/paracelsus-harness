"""Hematology & hemostasis clinical calculators (scaffold for v0.4.2: ISTH DIC, Mentzer)."""

from __future__ import annotations

import re

from paracelsus_harness.calculators.base import DomainCalculator

DOMAIN_ANALYTE_ANCHORS: dict[str, tuple[re.Pattern[str], ...]] = {}

DOMAIN_CALCULATORS: tuple[DomainCalculator, ...] = ()
