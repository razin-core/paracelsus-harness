"""Tests for the static GitHub Pages documentation & Knowledge Graph generator."""

from __future__ import annotations

import json
import re
from pathlib import Path

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.calculators.registry import CALCULATOR_SPECS, list_calculator_slugs
from scripts.build_docs_site import BASE_URL, SAME_AS_URLS, build_site


def test_build_docs_site_emits_pages_jsonld_sitemap_and_bounds(tmp_path: Path) -> None:
    out_dir = tmp_path / "_site"
    urls = build_site(out_dir, today_iso="2026-12-31")
    assert len(urls) == 6

    for rel in (
        "index.html",
        "calculators/index.html",
        "physiology-bounds/index.html",
        "mcp/index.html",
        "android-termux/index.html",
        "local-q4/index.html",
        "assets/style.css",
        "assets/nav.js",
        "assets/banner.svg",
        "sitemap.xml",
        "robots.txt",
        "google22de59805ac3265c.html",
        "llms.txt",
        ".nojekyll",
    ):
        p = out_dir / rel
        assert p.is_file(), f"Missing generated artifact: {rel}"

    # Verify JSON-LD entity disambiguation on home page
    home_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert '<meta name="color-scheme" content="light dark">' in home_html
    assert f'<link rel="canonical" href="{BASE_URL}/">' in home_html
    assert f"v{__version__}" in home_html
    assert GUARD_VERSION in home_html

    ld_match = re.search(
        r'<script type="application/ld\+json">\s*(.*?)\s*</script>',
        home_html,
        re.DOTALL,
    )
    assert ld_match is not None
    ld_data = json.loads(ld_match.group(1))
    assert ld_data["@context"] == "https://schema.org"
    software = next(
        n for n in ld_data["@graph"] if "SoftwareSourceCode" in n.get("@type", [])
    )
    assert software["name"] == "Paracelsus Harness"
    assert software["softwareVersion"] == __version__
    assert software["sameAs"] == SAME_AS_URLS
    assert software["identifier"] == "https://doi.org/10.5281/zenodo.25334292"

    # Verify all 39 calculators appear on calculators page
    calc_html = (out_dir / "calculators" / "index.html").read_text(encoding="utf-8")
    for spec in CALCULATOR_SPECS:
        assert f"<code>{spec.slug}</code>" in calc_html

    # Verify creatinine 30.0 mg/dL hard_impossible_bound appears on physiology-bounds page
    phys_html = (out_dir / "physiology-bounds" / "index.html").read_text(encoding="utf-8")
    assert "<code>creatinine</code>" in phys_html
    assert "[0.1 .. 30.0]" in phys_html
    assert "hard_impossible_bound" in phys_html

    # Verify sitemap.xml and robots.txt
    sitemap = (out_dir / "sitemap.xml").read_text(encoding="utf-8")
    for url in urls:
        assert f"<loc>{url}</loc>" in sitemap
    robots = (out_dir / "robots.txt").read_text(encoding="utf-8")
    assert f"Sitemap: {BASE_URL}/sitemap.xml" in robots


def test_build_docs_site_dynamic_version_and_calculator_contract(tmp_path: Path) -> None:
    out_dir = tmp_path / "_site_dynamic"
    build_site(out_dir, today_iso="2027-01-01")

    expected_calc_count = str(len(list_calculator_slugs()))
    assert expected_calc_count == str(len(CALCULATOR_SPECS))

    home_html = (out_dir / "index.html").read_text(encoding="utf-8")
    llms_txt = (out_dir / "llms.txt").read_text(encoding="utf-8")

    # Home HTML must carry live package version, GUARD_VERSION, and calculator count
    assert f'<span class="version-pill">v{__version__} · G{GUARD_VERSION}</span>' in home_html
    assert f"GUARD_VERSION = {GUARD_VERSION}" in home_html
    assert f"GUARD_VERSION {GUARD_VERSION}" in home_html
    assert f"{expected_calc_count} Calculators" in home_html
    assert f"{expected_calc_count} versioned clinical calculators" in home_html

    # Embedded Schema.org JSON-LD must carry live softwareVersion and dynamic calculator count
    ld_match = re.search(
        r'<script type="application/ld\+json">\s*(.*?)\s*</script>',
        home_html,
        re.DOTALL,
    )
    assert ld_match is not None
    ld_raw = ld_match.group(1)
    ld_data = json.loads(ld_raw)
    software = next(
        n for n in ld_data["@graph"] if "SoftwareSourceCode" in n.get("@type", [])
    )
    assert software["softwareVersion"] == __version__
    assert software["downloadUrl"] == f"https://pypi.org/project/paracelsus-harness/{__version__}/"
    assert f"across {expected_calc_count} versioned" in software["description"]

    # llms.txt must carry live versions, calculator count, and /mcp/ documentation link
    assert f"# Paracelsus Harness (`paracelsus-harness` v{__version__})" in llms_txt
    assert f"- Version: `v{__version__}` (`GUARD_VERSION = {GUARD_VERSION}`," in llms_txt
    assert f"`{expected_calc_count}` verified calculators" in llms_txt
    assert f"All {expected_calc_count} Clinical Calculators" in llms_txt
    assert f"{BASE_URL}/mcp/" in llms_txt
    assert "paracelsus-harness[mcp]" in llms_txt

    mcp_html = (out_dir / "mcp" / "index.html").read_text(encoding="utf-8")
    assert "verify_extraction" in mcp_html
    assert "paracelsus mcp" in mcp_html
    sitemap = (out_dir / "sitemap.xml").read_text(encoding="utf-8")
    assert f"<loc>{BASE_URL}/mcp/</loc>" in sitemap
