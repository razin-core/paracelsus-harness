"""Tests for the static GitHub Pages documentation & Knowledge Graph generator."""

from __future__ import annotations

import json
import re
from pathlib import Path

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.calculators.registry import CALCULATOR_SPECS
from scripts.build_docs_site import BASE_URL, SAME_AS_URLS, build_site


def test_build_docs_site_emits_pages_jsonld_sitemap_and_bounds(tmp_path: Path) -> None:
    out_dir = tmp_path / "_site"
    urls = build_site(out_dir, today_iso="2026-12-31")
    assert len(urls) == 5

    for rel in (
        "index.html",
        "calculators/index.html",
        "physiology-bounds/index.html",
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
