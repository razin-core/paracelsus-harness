"""Unit tests for domain module auto-assembly, R-11 metadata, and Cyrillic SI unit aliases."""

from __future__ import annotations

from paracelsus_harness.calculators import (
    cardiology,
    critical_care,
    hematology,
    hepatology,
    nephrology,
)
from paracelsus_harness.calculators.dispatch import CALCULATOR_DISPATCH
from paracelsus_harness.calculators.registry import (
    CALCULATOR_REGISTRY,
    DOMAIN_MODULES,
    get_calculator_spec,
)
from paracelsus_harness.guards.anchors import ANALYTE_ANCHOR_PATTERNS
from paracelsus_harness.guards.units import resolve_unit_conversion


def test_domain_registry_and_dispatch_1_to_1_parity() -> None:
    assert set(DOMAIN_MODULES) == {
        nephrology,
        cardiology,
        critical_care,
        hepatology,
        hematology,
    }
    assert set(CALCULATOR_DISPATCH.keys()) == set(CALCULATOR_REGISTRY.keys())
    assert len(CALCULATOR_REGISTRY) == 12
    # Every domain analyte anchor is merged into ANALYTE_ANCHOR_PATTERNS
    for expected in (
        "creatinine",
        "calcium",
        "albumin",
        "bun",
        "sodium",
        "chloride",
        "bicarbonate",
        "bilirubin",
        "inr",
        "height",
        "weight",
        "age",
        "heart_rate",
        "respiratory_rate",
        "sbp",
        "dbp",
    ):
        assert expected in ANALYTE_ANCHOR_PATTERNS


def test_r11_meld_na_superseded_by_metadata() -> None:
    meld = get_calculator_spec("meld_na_2016")
    assert meld.superseded_by == "meld_3_0"
    bmi = get_calculator_spec("bmi")
    assert bmi.superseded_by is None


def test_cyrillic_si_unit_aliases() -> None:
    cr_rule = resolve_unit_conversion("creatinine", "мкмоль/л")
    assert cr_rule is not None and cr_rule.scale == 0.011312

    ca_rule = resolve_unit_conversion("calcium", "ммоль/л")
    assert ca_rule is not None and ca_rule.scale == 4.008

    alb_rule = resolve_unit_conversion("albumin", "г/л")
    assert alb_rule is not None and alb_rule.scale == 0.1

    na_rule = resolve_unit_conversion("sodium", "ммоль/л")
    assert na_rule is not None and na_rule.scale == 1.0
