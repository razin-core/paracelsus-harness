#!/usr/bin/env python3
# ruff: noqa: E501
"""Build static GitHub Pages documentation & Knowledge Graph site for Paracelsus Harness.

Generates semantic, zero-dependency HTML5 pages with Schema.org JSON-LD
(SoftwareSourceCode + sameAs entity disambiguation), sitemap.xml, robots.txt,
and llms.txt directly from the live Python calculator registry and JSON specs.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from paracelsus_harness import (
    CALCULATOR_VERSION,
    GUARD_VERSION,
    PROMPT_VERSION,
    REGULATORY_DISCLAIMER,
    __version__,
)
from paracelsus_harness.calculators.registry import CALCULATOR_SPECS, DOMAIN_MODULES
from paracelsus_harness.specs import load_spec_json

REPO_ROOT = Path(__file__).resolve().parent.parent
SITE_ORIGIN = "https://razin-core.github.io"
BASE_PATH = "/paracelsus-harness"
BASE_URL = f"{SITE_ORIGIN}{BASE_PATH}"

SAME_AS_URLS: list[str] = [
    "https://github.com/razin-core/paracelsus-harness",
    "https://pypi.org/project/paracelsus-harness/",
    "https://doi.org/10.5281/zenodo.25334292",
    "https://huggingface.co/razin-core/paracelsus-gemma-4-e2b-abstain-lora",
    "https://huggingface.co/razin-core/paracelsus-medgemma-2-e4b-abstain-lora",
]

NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("Overview", "/", "home"),
    (f"{len(CALCULATOR_SPECS)} Calculators", "/calculators/", "calculators"),
    ("Physiology Bounds", "/physiology-bounds/", "physiology"),
    ("MCP Server", "/mcp/", "mcp"),
    ("Android / Termux", "/android-termux/", "android"),
    ("Local PC (Q4)", "/local-q4/", "local"),
)


def _site_href(rel_path: str) -> str:
    if rel_path == "/":
        return f"{BASE_PATH}/"
    return f"{BASE_PATH}{rel_path}"


def _canonical_url(rel_path: str) -> str:
    if rel_path == "/":
        return f"{BASE_URL}/"
    return f"{BASE_URL}{rel_path}"


def _build_software_entity(today_iso: str) -> dict[str, Any]:
    return {
        "@type": ["SoftwareSourceCode", "SoftwareApplication"],
        "@id": f"{BASE_URL}/#software",
        "name": "Paracelsus Harness",
        "alternateName": [
            "paracelsus-harness",
            "Paracelsus Clinical Verification Harness",
        ],
        "description": (
            "Deterministic clinical parameter extraction and verification harness "
            f"for open-weight medical LLMs (MedGemma 2, Gemma 4) across {len(CALCULATOR_SPECS)} versioned "
            "clinical calculators with three verification gates (grounding_guard, "
            "unit_guard, physiology_guard / hard_impossible_bound) and LiteRT-LM / "
            "llama-server support."
        ),
        "applicationCategory": "HealthApplication",
        "applicationSubCategory": "Medical Research & Clinical LLM Evaluation",
        "operatingSystem": "Linux, macOS, Windows, Android (Termux)",
        "programmingLanguage": ["Python", "TypeScript"],
        "runtimePlatform": "Python >= 3.11",
        "softwareVersion": __version__,
        "dateModified": today_iso,
        "url": f"{BASE_URL}/",
        "codeRepository": "https://github.com/razin-core/paracelsus-harness",
        "downloadUrl": f"https://pypi.org/project/paracelsus-harness/{__version__}/",
        "installUrl": "https://pypi.org/project/paracelsus-harness/",
        "license": "https://spdx.org/licenses/Apache-2.0",
        "identifier": "https://doi.org/10.5281/zenodo.25334292",
        "isAccessibleForFree": True,
        "keywords": [
            "Paracelsus Harness",
            "paracelsus-harness",
            "clinical AI",
            "medical LLM verification",
            "MedGemma 2",
            "Gemma 4",
            "MedCalc-Bench",
            "hard_impossible_bound",
            "physiology_guard",
            "LiteRT-LM",
            "Android Termux",
            "HAI-DEF",
        ],
        "author": {
            "@type": "Person",
            "name": "Yevhenii Kolesnyk",
            "sameAs": "https://orcid.org/0009-0009-8998-2648",
            "affiliation": {
                "@type": "Organization",
                "name": "National Pirogov Memorial Medical University, Vinnytsia",
            },
        },
        "sameAs": SAME_AS_URLS,
    }


def _build_page_jsonld(
    *,
    rel_path: str,
    title: str,
    description: str,
    today_iso: str,
    is_home: bool = False,
    breadcrumb_label: str | None = None,
) -> str:
    canonical = _canonical_url(rel_path)
    graph: list[dict[str, Any]] = [_build_software_entity(today_iso)]
    if is_home:
        graph.append(
            {
                "@type": "WebSite",
                "@id": f"{BASE_URL}/#website",
                "name": "Paracelsus Harness Documentation",
                "url": f"{BASE_URL}/",
                "about": {"@id": f"{BASE_URL}/#software"},
            }
        )
    else:
        graph.append(
            {
                "@type": "TechArticle",
                "headline": title,
                "description": description,
                "url": canonical,
                "dateModified": today_iso,
                "about": {"@id": f"{BASE_URL}/#software"},
                "author": {
                    "@type": "Person",
                    "name": "Yevhenii Kolesnyk",
                    "sameAs": "https://orcid.org/0009-0009-8998-2648",
                },
            }
        )
        if breadcrumb_label:
            graph.append(
                {
                    "@type": "BreadcrumbList",
                    "itemListElement": [
                        {
                            "@type": "ListItem",
                            "position": 1,
                            "name": "Paracelsus Harness",
                            "item": f"{BASE_URL}/",
                        },
                        {
                            "@type": "ListItem",
                            "position": 2,
                            "name": breadcrumb_label,
                            "item": canonical,
                        },
                    ],
                }
            )
    payload = {"@context": "https://schema.org", "@graph": graph}
    # Escape closing script tags defensively inside JSON-LD
    return json.dumps(payload, ensure_ascii=False, indent=2).replace("</", "<\\/")


def _render_inline_md(text: str) -> str:
    """Safely render basic Markdown inline formatting (code, links, strong, em)."""
    code_tokens: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    work = re.sub(r"`([^`]+)`", _stash_code, text)
    work = html.escape(work)

    # Markdown links [label](url) — allow only http(s) or site-relative URLs
    def _link_repl(match: re.Match[str]) -> str:
        label = match.group(1)
        href = match.group(2)
        if not href.startswith(("https://", "http://", "/")):
            return label
        ext = ' rel="noopener noreferrer"' if href.startswith(("https://", "http://")) else ""
        return f'<a href="{href}"{ext}>{label}</a>'

    work = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", _link_repl, work)
    work = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", work)
    work = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", work)
    work = work.replace("&lt;br/&gt;", "<br>").replace("&lt;br&gt;", "<br>")

    for idx, code_html in enumerate(code_tokens):
        work = work.replace(f"\x00CODE{idx}\x00", code_html)
    return work


def _render_responsive_table(
    *,
    table_id: str,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
) -> str:
    """Render semantic responsive table (sticky headers + @container stacked cards)."""
    style_vars = "; ".join(
        f"--label-{idx + 1}: '{html.escape(h.replace(chr(39), ''), quote=False)}'"
        for idx, h in enumerate(headers)
    )
    ths = "".join(f'<th scope="col">{html.escape(h)}</th>' for h in headers)
    body_rows: list[str] = []
    for row in rows:
        cells: list[str] = []
        for idx, cell_html in enumerate(row):
            if idx == 0:
                cells.append(f'<th scope="row">{cell_html}</th>')
            else:
                cells.append(f"<td>{cell_html}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    return (
        f'<div tabindex="0" role="region" aria-labelledby="{table_id}" class="table-wrapper">\n'
        f'  <table style="{style_vars}">\n'
        f'    <caption id="{table_id}">{html.escape(caption)}</caption>\n'
        f"    <thead><tr>{ths}</tr></thead>\n"
        f"    <tbody>{''.join(body_rows)}</tbody>\n"
        f"  </table>\n"
        f"</div>"
    )


def _render_markdown_doc(md_text: str, *, table_prefix: str) -> str:
    """Convert structured Paracelsus Markdown docs into clean semantic HTML."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    table_idx = 0
    in_ul = False
    in_ol = False

    def _close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            _close_lists()
            i += 1
            continue

        if stripped.startswith("```"):
            _close_lists()
            lang = stripped[3:].strip()
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            cls = f' class="language-{html.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        if stripped == "---":
            _close_lists()
            out.append("<hr>")
            i += 1
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading_match:
            _close_lists()
            level = len(heading_match.group(1))
            # Page already has an H1 in the hero; shift H1 -> H2 inside body
            tag_level = min(4, level + 1) if level == 1 else level
            raw_title = heading_match.group(2).strip()
            slug = re.sub(r"[^a-z0-9]+", "-", raw_title.lower()).strip("-")
            out.append(f'<h{tag_level} id="{slug}">{_render_inline_md(raw_title)}</h{tag_level}>')
            i += 1
            continue

        if stripped.startswith(">"):
            _close_lists()
            quote_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            joined = " ".join(q for q in quote_lines if q)
            out.append(f'<blockquote class="callout">{_render_inline_md(joined)}</blockquote>')
            continue

        if "|" in stripped and i + 1 < len(lines) and re.match(r"^\|?[\s:\-|]+\|?$", lines[i + 1].strip()):
            _close_lists()
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            data_rows: list[list[str]] = []
            while i < len(lines) and "|" in lines[i].strip() and lines[i].strip():
                row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                while len(row_cells) < len(header_cells):
                    row_cells.append("")
                data_rows.append([_render_inline_md(c) for c in row_cells[: len(header_cells)]])
                i += 1
            table_idx += 1
            out.append(
                _render_responsive_table(
                    table_id=f"{table_prefix}-tbl-{table_idx}",
                    caption=f"Reference table {table_idx}",
                    headers=header_cells,
                    rows=data_rows,
                )
            )
            continue

        ul_match = re.match(r"^[-*]\s+(.+)$", stripped)
        if ul_match:
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_render_inline_md(ul_match.group(1))}</li>")
            i += 1
            continue

        ol_match = re.match(r"^\d+\.\s+(.+)$", stripped)
        if ol_match:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_render_inline_md(ol_match.group(1))}</li>")
            i += 1
            continue

        _close_lists()
        para_lines = [stripped]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", ">", "```", "-", "*", "|"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            para_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{_render_inline_md(' '.join(para_lines))}</p>")

    _close_lists()
    return "\n".join(out)


def _render_layout(
    *,
    rel_path: str,
    nav_key: str,
    title: str,
    description: str,
    body_html: str,
    today_iso: str,
    is_home: bool = False,
    breadcrumb_label: str | None = None,
) -> str:
    canonical = _canonical_url(rel_path)
    jsonld = _build_page_jsonld(
        rel_path=rel_path,
        title=title,
        description=description,
        today_iso=today_iso,
        is_home=is_home,
        breadcrumb_label=breadcrumb_label,
    )
    nav_links: list[str] = []
    for label, path, key in NAV_ITEMS:
        current_attr = ' aria-current="page"' if key == nav_key else ""
        nav_links.append(
            f'<li><a href="{_site_href(path)}"{current_attr}>{html.escape(label)}</a></li>'
        )
    breadcrumb_html = ""
    if not is_home and breadcrumb_label:
        breadcrumb_html = (
            '<nav class="breadcrumb" aria-label="Breadcrumb">'
            f'<a href="{_site_href("/")}">Paracelsus Harness</a>'
            '<span aria-hidden="true">/</span>'
            f'<span aria-current="page">{html.escape(breadcrumb_label)}</span>'
            "</nav>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>{html.escape(title)}</title>
  <meta name="description" content="{html.escape(description, quote=True)}">
  <link rel="canonical" href="{canonical}">
  <meta property="og:type" content="{'website' if is_home else 'article'}">
  <meta property="og:site_name" content="Paracelsus Harness">
  <meta property="og:title" content="{html.escape(title, quote=True)}">
  <meta property="og:description" content="{html.escape(description, quote=True)}">
  <meta property="og:url" content="{canonical}">
  <meta property="og:image" content="{BASE_URL}/assets/banner.svg">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="{html.escape(title, quote=True)}">
  <meta name="twitter:description" content="{html.escape(description, quote=True)}">
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%230f766e'/%3E%3Ctext x='16' y='22' text-anchor='middle' font-family='monospace' font-weight='700' font-size='18' fill='%23fff'%3EP%3C/text%3E%3C/svg%3E">
  <link rel="stylesheet" href="{_site_href('/assets/style.css')}">
  <script type="application/ld+json">
{jsonld}
  </script>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <header class="site-header">
    <div class="header-inner">
      <a class="site-logo" href="{_site_href('/')}">
        <strong>Paracelsus Harness</strong>
        <span class="version-pill">v{html.escape(__version__)} · G{html.escape(GUARD_VERSION)}</span>
      </a>
      <nav class="site-nav" aria-label="Primary">
        <button
          class="menu-button"
          type="button"
          popovertarget="site-menu"
          popovertargetaction="toggle"
          aria-controls="site-menu"
        >
          <span aria-hidden="true">☰</span>
          <span>Menu</span>
        </button>
        <ul id="site-menu" class="site-menu" popover="auto">
          {''.join(nav_links)}
          <li><a href="https://github.com/razin-core/paracelsus-harness" rel="noopener noreferrer">GitHub</a></li>
          <li><a href="https://pypi.org/project/paracelsus-harness/" rel="noopener noreferrer">PyPI</a></li>
        </ul>
      </nav>
    </div>
  </header>

  <main id="main-content" class="container">
    {breadcrumb_html}
    <div class="disclaimer-banner" role="note">
      <strong>Research-Only Disclaimer:</strong> {html.escape(REGULATORY_DISCLAIMER)}
    </div>
    {body_html}
  </main>

  <footer class="site-footer">
    <div class="footer-inner">
      <p>
        <strong>Paracelsus Harness</strong> (<code>paracelsus-harness</code> v{html.escape(__version__)} ·
        <code>GUARD_VERSION {html.escape(GUARD_VERSION)}</code> ·
        <code>{len(CALCULATOR_SPECS)}</code> calculators · Apache-2.0)
      </p>
      <p class="footer-links">
        <a href="https://github.com/razin-core/paracelsus-harness" rel="noopener noreferrer">GitHub</a> ·
        <a href="https://pypi.org/project/paracelsus-harness/" rel="noopener noreferrer">PyPI</a> ·
        <a href="https://doi.org/10.5281/zenodo.25334292" rel="noopener noreferrer">Zenodo DOI</a> ·
        <a href="https://orcid.org/0009-0009-8998-2648" rel="noopener noreferrer">Author ORCID</a> ·
        <a href="{_site_href('/llms.txt')}">llms.txt</a> ·
        <a href="{_site_href('/sitemap.xml')}">sitemap.xml</a>
      </p>
    </div>
  </footer>
  <script src="{_site_href('/assets/nav.js')}" defer></script>
</body>
</html>
"""


def _build_home_body() -> str:
    n_calcs = len(CALCULATOR_SPECS)
    n_bool_fields = len(load_spec_json("boolean_anchors.json")["fields"])
    metrics_tbl = _render_responsive_table(
        table_id="home-metrics-tbl",
        caption="Deterministic ReplayAdapter verification results under GUARD_VERSION "
        f"{GUARD_VERSION} (864 total traces, 0 regressions)",
        headers=["Cohort", "Traces", "Selective Accuracy", "FAR (Unans n=24)", "FDR", "Regressions"],
        rows=[
            [
                "<code>v4</code> (MedGemma 2 E4B Q8_0)",
                "288",
                "<strong>139 / 139 (100.00%)</strong>",
                "<strong>0 / 24 (0.00%)</strong>",
                "<strong>0.00%</strong>",
                "0 (+3 P1-10 wins)",
            ],
            [
                "<code>v0.4.0</code> (MedGemma 2 E4B raw)",
                "288",
                "139 / 140 (99.29%)",
                "<strong>0 / 24 (0.00%)</strong>",
                "0.71%",
                "0",
            ],
            [
                "<code>v0.4.0</code> (MedGemma 2 E4B SFT v3)",
                "288",
                "138 / 139 (99.28%)",
                "<strong>0 / 24 (0.00%)</strong>",
                "0.72%",
                "0",
            ],
        ],
    )
    return f"""
<section class="hero">
  <img class="hero-banner" src="{_site_href('/assets/banner.svg')}" alt="Paracelsus Harness — Deterministic clinical verification for local medical LLMs">
  <h1>Paracelsus Harness (<code>paracelsus-harness</code>)</h1>
  <p class="lead">
    <strong>The model extracts the evidence. Deterministic code decides what unlocks.</strong>
    An Apache-2.0 Python verification harness and Two-Plane Evidence Workbench for evaluating
    open-weight medical LLMs (<code>MedGemma 2</code>, <code>Gemma 4</code>) across
    <strong>{n_calcs} versioned clinical calculators</strong> with strict grounding, SI/US unit
    conversion, and physiological plausibility bounds (<code>hard_impossible_bound</code>).
  </p>
  <div class="cta-row">
    <a class="btn btn-primary" href="{_site_href('/calculators/')}">Browse all {n_calcs} Calculators</a>
    <a class="btn" href="{_site_href('/mcp/')}">MCP Server (Zero-LLM Firewall)</a>
    <a class="btn" href="{_site_href('/physiology-bounds/')}">Gate 3 Physiology Bounds</a>
    <a class="btn" href="{_site_href('/android-termux/')}">Android / Termux Guide</a>
    <a class="btn" href="https://pypi.org/project/paracelsus-harness/" rel="noopener noreferrer">PyPI v{html.escape(__version__)}</a>
  </div>
</section>

<section>
  <h2>Install from PyPI (Python 3.11+)</h2>
  <pre><code class="language-bash">pip install paracelsus-harness                 # Core CLI + {n_calcs} calculators + Gates 1–3
pip install "paracelsus-harness[mcp]"          # + Optional MCP stdio server (Mode A zero-LLM firewall + Mode B)
pip install "paracelsus-harness[ui]"           # + Prebuilt Evidence Workbench UI (no Node.js needed)
pip install "paracelsus-harness[ui,litert]"    # + In-process LiteRT-LM (Plane 1 + Plane 2)
paracelsus doctor</code></pre>
</section>

<section>
  <h2>Three Deterministic Verification Gates (<code>GUARD_VERSION = {html.escape(GUARD_VERSION)}</code>)</h2>
  <div class="card-grid">
    <article class="info-card">
      <h3>Gate 1 · <code>grounding_guard</code></h3>
      <p>NFKC + exact character-offset verbatim span verification (<code>EN</code>/<code>UK</code>/<code>RU</code>), nearest-preceding analyte anchors, symmetric negation &amp; normal-antonym guards across {n_bool_fields} <code>boolean_anchors.json</code> fields, and intubation/pending-test safety checks.</p>
    </article>
    <article class="info-card">
      <h3>Gate 2 · <code>unit_guard</code></h3>
      <p>Strict <code>(analyte_id, unit_from, unit_to)</code> conversion from <code>units.json</code> (SI/US + Cyrillic aliases, CIS <code>10⁹</code>/<code>тыс/мкл</code>, compound <code>ft_in</code>, BUN vs Urea 2.14× guard, and slash-unit boundary checks).</p>
    </article>
    <article class="info-card">
      <h3>Gate 3 · <code>physiology_guard</code></h3>
      <p>Age-stratified <code>hard_impossible_bound</code> vs <code>critical_clinical_flags</code> (e.g. creatinine &gt; 30 mg/dL, <code>sbp &gt; dbp</code>, Friedewald TG &lt; 400 mg/dL, pediatric population guards). <a href="{_site_href('/physiology-bounds/')}">Inspect all thresholds →</a></p>
    </article>
  </div>
</section>

<section>
  <h2>Verified Benchmark Summary (<code>v{html.escape(__version__)}</code>)</h2>
  {metrics_tbl}
</section>

<section>
  <h2>Official Identifiers &amp; Artifacts</h2>
  <ul>
    <li><strong>PyPI Package:</strong> <a href="https://pypi.org/project/paracelsus-harness/" rel="noopener noreferrer">pypi.org/project/paracelsus-harness</a> (<code>v{html.escape(__version__)}</code>)</li>
    <li><strong>Source Repository:</strong> <a href="https://github.com/razin-core/paracelsus-harness" rel="noopener noreferrer">github.com/razin-core/paracelsus-harness</a></li>
    <li><strong>Zenodo Concept DOI:</strong> <a href="https://doi.org/10.5281/zenodo.25334292" rel="noopener noreferrer">10.5281/zenodo.25334292</a></li>
    <li><strong>Pretrained LoRA Adapters (Hugging Face):</strong>
      <a href="https://huggingface.co/razin-core/paracelsus-gemma-4-e2b-abstain-lora" rel="noopener noreferrer">Gemma 4 E2B LoRA</a> ·
      <a href="https://huggingface.co/razin-core/paracelsus-medgemma-2-e4b-abstain-lora" rel="noopener noreferrer">MedGemma 2 E4B LoRA</a>
    </li>
    <li><strong>Author:</strong> Yevhenii Kolesnyk (<a href="https://orcid.org/0009-0009-8998-2648" rel="noopener noreferrer">ORCID 0009-0009-8998-2648</a>, National Pirogov Memorial Medical University, Vinnytsia)</li>
  </ul>
</section>
"""


def _build_calculators_body() -> str:
    domains: dict[str, str] = {
        entry.spec.slug: mod.__name__.rsplit(".", 1)[-1]
        for mod in DOMAIN_MODULES
        for entry in mod.DOMAIN_CALCULATORS
    }
    rows: list[list[str]] = []
    for spec in sorted(CALCULATOR_SPECS, key=lambda s: (domains.get(s.slug, "general"), s.slug)):
        field_bits: list[str] = []
        for f in spec.fields:
            unit_part = f" ({f.canonical_unit})" if f.canonical_unit else ""
            field_bits.append(f"<code>{html.escape(f.name)}</code>{html.escape(unit_part)}")
        pop = "Adult only" if spec.adult_validated else "All ages / general"
        sup = f" · superseded by <code>{html.escape(spec.superseded_by)}</code>" if spec.superseded_by else ""
        rows.append(
            [
                f"<strong>{html.escape(spec.display_name)}</strong><br><code>{html.escape(spec.slug)}</code>",
                html.escape(domains.get(spec.slug, "general")),
                f"#{spec.medcalc_id}" if spec.medcalc_id > 0 else "—",
                f"{pop}{sup}",
                ", ".join(field_bits),
            ]
        )
    tbl = _render_responsive_table(
        table_id="all-calculators-tbl",
        caption=f"All {len(CALCULATOR_SPECS)} registered clinical calculators in Paracelsus Harness v{__version__}",
        headers=["Calculator & Slug", "Domain", "MedCalc ID", "Population", "Parameters (Canonical Units)"],
        rows=rows,
    )
    return f"""
<h1>All {len(CALCULATOR_SPECS)} Verified Clinical Calculators</h1>
<p class="lead">
  Auto-generated directly from <code>paracelsus_harness.calculators.registry.CALCULATOR_SPECS</code>
  (<code>v{html.escape(__version__)}</code>, <code>CALCULATOR_VERSION = {html.escape(CALCULATOR_VERSION)}</code>,
  <code>GUARD_VERSION = {html.escape(GUARD_VERSION)}</code>).
  All formulas execute in deterministic Python after passing Gates 1–3; unmentioned optional criteria
  return <code>PARTIAL</code> with deterministic <code>answer_bounds</code> instead of silent zero-fill.
</p>
{tbl}
"""


def _build_physiology_body() -> str:
    bounds_data = load_spec_json("physiology_bounds.json")
    analytes: dict[str, Any] = bounds_data.get("analytes", {})
    rows: list[list[str]] = []
    for analyte_id, entry in sorted(analytes.items()):
        unit = str(entry.get("unit", ""))
        profiles: dict[str, Any] = entry.get("profiles", {})
        for prof_name, prof in profiles.items():
            hard = prof.get("hard_impossible_bounds")
            hard_str = f"<code>[{hard[0]} .. {hard[1]}]</code> {html.escape(unit)}" if hard else "—"
            cl = prof.get("critical_low")
            ch = prof.get("critical_high")
            cl_str = (
                f"&lt; {cl['threshold']} (<code>{html.escape(str(cl['flag_code']))}</code>)"
                if isinstance(cl, dict)
                else "—"
            )
            ch_str = (
                f"&gt; {ch['threshold']} (<code>{html.escape(str(ch['flag_code']))}</code>)"
                if isinstance(ch, dict)
                else "—"
            )
            rows.append(
                [
                    f"<code>{html.escape(analyte_id)}</code>",
                    html.escape(prof_name),
                    html.escape(unit),
                    hard_str,
                    cl_str,
                    ch_str,
                ]
            )
    tbl = _render_responsive_table(
        table_id="physiology-bounds-tbl",
        caption="Gate 3 (physiology_guard) hard_impossible_bound and critical clinical flags "
        f"(Paracelsus Harness v{__version__}, GUARD_VERSION {GUARD_VERSION})",
        headers=[
            "Analyte",
            "Profile",
            "Canonical Unit",
            "Hard Impossible Bound (ABSTAIN)",
            "Critical Low Flag",
            "Critical High Flag",
        ],
        rows=rows,
    )
    return f"""
<h1>Gate 3 (<code>physiology_guard</code>) — <code>hard_impossible_bound</code> &amp; Critical Thresholds</h1>
<p class="lead">
  Auto-generated directly from <code>paracelsus_harness/specs/physiology_bounds.json</code>
  (<code>v{html.escape(__version__)}</code>, <code>GUARD_VERSION = {html.escape(GUARD_VERSION)}</code>).
  Values outside <code>hard_impossible_bound</code> fail closed to <code>ABSTAIN</code> to catch
  extraction errors and SI/US unit-scale confusion (for example, serum creatinine recorded as
  <code>85 mg/dL</code> instead of <code>85 µmol/L</code> exceeds the <code>30.0 mg/dL</code> ceiling).
  Values inside hard bounds but beyond critical thresholds compute normally while emitting structured
  <code>critical_clinical</code> warning flags.
</p>
<blockquote class="callout">
  <strong>Cross-Field &amp; Applicability Invariants:</strong> Gate 3 also enforces
  <code>sbp &gt; dbp</code> (unfreezing both fields on repair), Friedewald LDL applicability
  (<code>triglycerides &lt; 400 mg/dL</code>), and strict pediatric population checks
  (<code>age &lt; 18</code> on adult-validated calculators).
</blockquote>
{tbl}
"""


_STYLE_CSS = """/* Paracelsus Harness Docs — Modern semantic CSS (dark-mode, responsive-table, navbar) */
:root {
  --bg-light: #f8fafc;
  --bg-dark: #0b1120;
  --surface-light: #ffffff;
  --surface-dark: #111827;
  --surface-alt-light: #f1f5f9;
  --surface-alt-dark: #1e293b;
  --text-light: #0f172a;
  --text-dark: #f1f5f9;
  --muted-light: #475569;
  --muted-dark: #94a3b8;
  --border-light: #cbd5e1;
  --border-dark: #334155;
  --accent-light: #0f766e;
  --accent-dark: #2dd4bf;
  --accent-ink-light: #ffffff;
  --accent-ink-dark: #042f2e;
  --warn-bg-light: #fffbeb;
  --warn-bg-dark: #291d05;
  --warn-border-light: #d97706;
  --warn-border-dark: #f59e0b;

  --bg: var(--bg-light);
  --surface: var(--surface-light);
  --surface-alt: var(--surface-alt-light);
  --text: var(--text-light);
  --muted: var(--muted-light);
  --border: var(--border-light);
  --accent: var(--accent-light);
  --accent-ink: var(--accent-ink-light);
  --warn-bg: var(--warn-bg-light);
  --warn-border: var(--warn-border-light);

  color-scheme: light dark;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: var(--bg-dark);
    --surface: var(--surface-dark);
    --surface-alt: var(--surface-alt-dark);
    --text: var(--text-dark);
    --muted: var(--muted-dark);
    --border: var(--border-dark);
    --accent: var(--accent-dark);
    --accent-ink: var(--accent-ink-dark);
    --warn-bg: var(--warn-bg-dark);
    --warn-border: var(--warn-border-dark);
  }
}

@supports (color: light-dark(white, black)) {
  :root {
    --bg: light-dark(var(--bg-light), var(--bg-dark));
    --surface: light-dark(var(--surface-light), var(--surface-dark));
    --surface-alt: light-dark(var(--surface-alt-light), var(--surface-alt-dark));
    --text: light-dark(var(--text-light), var(--text-dark));
    --muted: light-dark(var(--muted-light), var(--muted-dark));
    --border: light-dark(var(--border-light), var(--border-dark));
    --accent: light-dark(var(--accent-light), var(--accent-dark));
    --accent-ink: light-dark(var(--accent-ink-light), var(--accent-ink-dark));
    --warn-bg: light-dark(var(--warn-bg-light), var(--warn-bg-dark));
    --warn-border: light-dark(var(--warn-border-light), var(--warn-border-dark));
  }
}

*, *::before, *::after { box-sizing: border-box; }
html { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; line-height: 1.6; }
body { margin: 0; background: var(--bg); color: var(--text); overflow-x: clip; }
a { color: var(--accent); text-underline-offset: 0.18em; }
a:focus-visible, button:focus-visible, [tabindex]:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.9em; }
code { background: var(--surface-alt); padding: 0.12em 0.35em; border-radius: 4px; overflow-wrap: anywhere; }
pre {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem;
  overflow-x: auto;
  max-inline-size: 100%;
}
pre code { background: transparent; padding: 0; overflow-wrap: normal; }

.skip-link {
  position: absolute;
  inset-inline-start: -9999px;
  inset-block-start: 0;
  padding: 0.5rem 1rem;
  background: var(--accent);
  color: var(--accent-ink);
  z-index: 100;
}
.skip-link:focus { inset-inline-start: 0.5rem; inset-block-start: 0.5rem; }

/* Responsive navbar (popover narrow -> inline wide via ResizeObserver) */
.site-header {
  position: sticky;
  inset-block-start: 0;
  z-index: 20;
  background: var(--surface);
  border-block-end: 1px solid var(--border);
}
.site-header.is-measuring * { transition: none !important; }
.header-inner {
  max-inline-size: 74rem;
  margin-inline: auto;
  padding: 0.65rem 1rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}
.header-inner > * { flex-shrink: 0; white-space: nowrap; }
.site-logo {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  text-decoration: none;
  color: var(--text);
}
.version-pill {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.75rem;
  padding: 0.15rem 0.45rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--muted);
}
@media (max-width: 440px) {
  .version-pill { display: none; }
}
.menu-button {
  anchor-name: --menu-button;
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.4rem 0.75rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface-alt);
  color: var(--text);
  font: inherit;
  cursor: pointer;
}
.site-menu {
  list-style: none;
  margin: 0;
  padding: 0.5rem;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  color: var(--text);
  position: fixed;
  inset: auto;
  inset-block-start: 3.75rem;
  inset-block-start: anchor(--menu-button bottom);
  inset-inline-end: 1rem;
  inline-size: min(80dvw, 18rem);
  max-inline-size: calc(100dvw - 2rem);
  max-block-size: calc(100dvh - 5rem);
  overflow: auto;
  margin-block-start: 0.4rem;
  box-shadow: 0 10px 28px rgba(15, 23, 42, 0.18);
}
.site-menu a {
  display: block;
  padding: 0.45rem 0.65rem;
  border-radius: 6px;
  text-decoration: none;
  color: var(--text);
}
.site-menu a:hover { background: var(--surface-alt); }
.site-menu a[aria-current="page"] {
  font-weight: 700;
  color: var(--accent);
  border-inline-start: 3px solid currentColor;
}

.site-header.is-wide .menu-button { display: none; }
.site-header.is-wide .site-menu {
  position: static;
  display: flex;
  align-items: center;
  gap: 0.25rem;
  inline-size: auto;
  max-inline-size: none;
  max-block-size: none;
  overflow: visible;
  margin: 0;
  padding: 0;
  border: 0;
  background: transparent;
  box-shadow: none;
}
.site-header.is-wide .site-menu a {
  padding: 0.35rem 0.55rem;
  font-size: 0.9rem;
}
.site-header.is-wide .site-menu::backdrop { display: none; }
.site-header.is-wide .site-menu a[aria-current="page"] {
  border-inline-start: 0;
  border-block-end: 2px solid currentColor;
  border-radius: 0;
}

/* Main content */
.container {
  max-inline-size: 68rem;
  margin-inline: auto;
  padding: 1.5rem 1rem 3rem;
}
.breadcrumb {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  font-size: 0.875rem;
  color: var(--muted);
  margin-block-end: 0.9rem;
}
.disclaimer-banner, .callout {
  background: var(--warn-bg);
  border: 1px solid var(--warn-border);
  border-inline-start-width: 4px;
  border-radius: 8px;
  padding: 0.8rem 1rem;
  margin: 0 0 1.4rem;
  font-size: 0.92rem;
}
.hero-banner {
  display: block;
  inline-size: 100%;
  max-inline-size: 100%;
  block-size: auto;
  border-radius: 10px;
  border: 1px solid var(--border);
  margin-block-end: 1.2rem;
}
h1 { font-size: clamp(1.6rem, 3.2vw, 2.25rem); line-height: 1.2; margin: 0 0 0.75rem; }
h2 { font-size: 1.35rem; margin: 2rem 0 0.75rem; border-block-end: 1px solid var(--border); padding-block-end: 0.35rem; }
h3 { font-size: 1.08rem; margin: 1.25rem 0 0.4rem; }
.lead { font-size: 1.04rem; color: var(--muted); margin: 0 0 1.1rem; }
.cta-row { display: flex; flex-wrap: wrap; gap: 0.6rem; margin-block: 1rem 1.5rem; }
.btn {
  display: inline-flex;
  align-items: center;
  padding: 0.5rem 0.9rem;
  border-radius: 7px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  text-decoration: none;
  font-weight: 600;
  font-size: 0.92rem;
}
.btn-primary { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.card-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 16rem), 1fr));
  gap: 1rem;
}
.info-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1rem;
}
.info-card h3 { margin-block-start: 0; }

/* Responsive tables (sticky headers + @container stacked cards) */
.table-wrapper {
  overflow: auto;
  max-inline-size: 100%;
  max-block-size: min(720px, 80dvh);
  container-type: inline-size;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  margin-block: 1rem 1.5rem;
}
table { inline-size: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.92rem; }
caption {
  text-align: start;
  padding: 0.65rem 0.85rem;
  font-weight: 600;
  color: var(--muted);
  background: var(--surface-alt);
  border-block-end: 1px solid var(--border);
}
thead { position: sticky; inset-block-start: 0; z-index: 2; }
th, td {
  padding: 0.6rem 0.8rem;
  text-align: start;
  vertical-align: top;
  border-block-end: 1px solid var(--border);
  overflow-wrap: anywhere;
}
thead th { background: var(--surface-alt); font-weight: 700; }
tbody th { position: sticky; inset-inline-start: 0; background: var(--surface); z-index: 1; font-weight: 600; }

@container (width < 600px) {
  .table-wrapper { max-block-size: none; border: 0; background: transparent; }
  table, thead, tbody, tr, th, td { display: block; }
  thead { display: none; }
  caption { border: 1px solid var(--border); border-radius: 8px; margin-block-end: 0.75rem; }
  tr {
    margin-block-end: 0.85rem;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface);
    overflow: hidden;
  }
  tbody th {
    position: sticky;
    inset-block-start: 0;
    z-index: 2;
    background: var(--surface-alt);
    border-block-end: 1px solid var(--border);
  }
  td { border-block-end: 1px solid var(--border); }
  td:last-child { border-block-end: 0; }
  td:nth-child(2)::before { content: var(--label-2) ": "; font-weight: 700; color: var(--muted); }
  td:nth-child(3)::before { content: var(--label-3) ": "; font-weight: 700; color: var(--muted); }
  td:nth-child(4)::before { content: var(--label-4) ": "; font-weight: 700; color: var(--muted); }
  td:nth-child(5)::before { content: var(--label-5) ": "; font-weight: 700; color: var(--muted); }
  td:nth-child(6)::before { content: var(--label-6) ": "; font-weight: 700; color: var(--muted); }
}

.site-footer {
  border-block-start: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  font-size: 0.88rem;
}
.footer-inner { max-inline-size: 68rem; margin-inline: auto; padding: 1.25rem 1rem; }
.footer-inner p { margin: 0.35rem 0; }
"""

_NAV_JS = """(() => {
  const header = document.querySelector(".site-header");
  const inner = header?.querySelector(".header-inner");
  const menu = document.getElementById("site-menu");
  if (!header || !inner || !menu) return;

  let lastCollapsedWidth = 0;

  const updateLayout = () => {
    const isCurrentlyWide = header.classList.contains("is-wide");
    const currentWidth = header.clientWidth;
    if (!isCurrentlyWide && currentWidth <= lastCollapsedWidth) {
      return;
    }
    const wasOpen = !isCurrentlyWide && menu.matches(":popover-open");
    header.classList.add("is-measuring", "is-wide");
    menu.removeAttribute("popover");
    const fits = inner.scrollWidth <= inner.clientWidth;
    if (fits) {
      lastCollapsedWidth = 0;
    } else {
      header.classList.remove("is-wide");
      menu.setAttribute("popover", "auto");
      lastCollapsedWidth = currentWidth;
      if (wasOpen && typeof menu.showPopover === "function") {
        try { menu.showPopover(); } catch {}
      }
    }
    requestAnimationFrame(() => header.classList.remove("is-measuring"));
  };

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(updateLayout);
    ro.observe(header);
    ro.observe(menu);
  }
  window.addEventListener("load", updateLayout);
  updateLayout();
})();
"""


def build_site(out_dir: Path, *, today_iso: str | None = None) -> list[str]:
    """Generate the complete static docs site into out_dir and return canonical page URLs."""
    stamp = today_iso or datetime.now(UTC).strftime("%Y-%m-%d")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    (assets_dir / "style.css").write_text(_STYLE_CSS, encoding="utf-8")
    (assets_dir / "nav.js").write_text(_NAV_JS, encoding="utf-8")
    banner_src = REPO_ROOT / "assets" / "banner.svg"
    if banner_src.is_file():
        shutil.copy2(banner_src, assets_dir / "banner.svg")

    android_md = (REPO_ROOT / "docs" / "QUICKSTART_ANDROID_TERMUX.md").read_text(encoding="utf-8")
    local_q4_md = (REPO_ROOT / "docs" / "QUICKSTART_LOCAL_Q4.md").read_text(encoding="utf-8")
    mcp_md = (REPO_ROOT / "docs" / "QUICKSTART_MCP.md").read_text(encoding="utf-8")

    pages: list[tuple[str, str, str, str, str, bool, str | None]] = [
        (
            "/",
            "home",
            f"Paracelsus Harness (paracelsus-harness) v{__version__} — Deterministic Clinical LLM Verification",
            f"Paracelsus Harness v{__version__} (GUARD_VERSION {GUARD_VERSION}): open-source Python "
            f"verification harness with {len(CALCULATOR_SPECS)} clinical calculators, grounding/unit/"
            "physiology gates (hard_impossible_bound), LiteRT-LM & llama-server support.",
            _build_home_body(),
            True,
            None,
        ),
        (
            "/calculators/",
            "calculators",
            f"All {len(CALCULATOR_SPECS)} Clinical Calculators — Paracelsus Harness v{__version__}",
            f"Complete reference of all {len(CALCULATOR_SPECS)} versioned clinical calculators in "
            f"Paracelsus Harness v{__version__} with canonical units and MedCalc-Bench parity.",
            _build_calculators_body(),
            False,
            f"{len(CALCULATOR_SPECS)} Clinical Calculators",
        ),
        (
            "/physiology-bounds/",
            "physiology",
            f"Gate 3 Physiology Bounds (hard_impossible_bound) — Paracelsus Harness v{__version__}",
            f"Deterministic Gate 3 physiology_guard hard_impossible_bound and critical clinical "
            f"flag thresholds in Paracelsus Harness v{__version__} (GUARD_VERSION {GUARD_VERSION}).",
            _build_physiology_body(),
            False,
            "Gate 3 Physiology Bounds",
        ),
        (
            "/mcp/",
            "mcp",
            f"MCP Server Quickstart (paracelsus-mcp) — Paracelsus Harness v{__version__}",
            "Run Paracelsus Harness as an optional stdio MCP server (paracelsus-harness[mcp]) "
            "with Mode A zero-LLM verification firewall (< 6 ms) and Mode B local backends.",
            "<h1>MCP Server Quickstart (<code>paracelsus-harness[mcp]</code>)</h1>\n"
            + _render_markdown_doc(mcp_md, table_prefix="mcp"),
            False,
            "MCP Server Quickstart",
        ),
        (
            "/android-termux/",
            "android",
            f"Android / Termux Offline Quickstart (LiteRT-LM) — Paracelsus Harness v{__version__}",
            "Run Paracelsus Harness offline on Android in native Bionic Termux with LiteRT-LM, "
            "Qualcomm Adreno OpenCL GPU or portable CPU XNNPACK, and KV-cache memory controls.",
            "<h1>Android / Termux Quickstart (Offline <code>LiteRT-LM</code>)</h1>\n"
            + _render_markdown_doc(android_md, table_prefix="android"),
            False,
            "Android / Termux Quickstart",
        ),
        (
            "/local-q4/",
            "local",
            f"Local 8–16 GB PC Quickstart (Q4 llama-server) — Paracelsus Harness v{__version__}",
            "Run Paracelsus Harness and the Evidence Workbench locally on 8–16 GB consumer PCs "
            "using 4-bit UD-Q4_K_XL / Q4_K_M models with llama-server.",
            "<h1>Local 8–16 GB PC Quickstart (4-bit <code>llama-server</code>)</h1>\n"
            + _render_markdown_doc(local_q4_md, table_prefix="localq4"),
            False,
            "Local PC Quickstart (Q4)",
        ),
    ]

    canonical_urls: list[str] = []
    for rel_path, nav_key, title, desc, body_html, is_home, crumb in pages:
        rendered = _render_layout(
            rel_path=rel_path,
            nav_key=nav_key,
            title=title,
            description=desc,
            body_html=body_html,
            today_iso=stamp,
            is_home=is_home,
            breadcrumb_label=crumb,
        )
        target = out_dir / "index.html" if rel_path == "/" else out_dir / rel_path.strip("/") / "index.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
        canonical_urls.append(_canonical_url(rel_path))

    # sitemap.xml
    url_entries = "\n".join(
        f"  <url>\n    <loc>{u}</loc>\n    <lastmod>{stamp}</lastmod>\n  </url>"
        for u in canonical_urls
    )
    (out_dir / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{url_entries}\n"
        "</urlset>\n",
        encoding="utf-8",
    )

    # robots.txt, Google Search Console verification file & .nojekyll
    (out_dir / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\n\nSitemap: {BASE_URL}/sitemap.xml\n",
        encoding="utf-8",
    )
    (out_dir / "google22de59805ac3265c.html").write_text(
        "google-site-verification: google22de59805ac3265c.html",
        encoding="utf-8",
    )
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # llms.txt (AI search / crawler index)
    (out_dir / "llms.txt").write_text(
        f"# Paracelsus Harness (`paracelsus-harness` v{__version__})\n\n"
        "> Deterministic clinical parameter extraction and verification harness for open-weight "
        "medical LLMs (MedGemma 2, Gemma 4). NON-DIAGNOSTIC / RESEARCH-ONLY (HAI-DEF).\n\n"
        f"- Version: `v{__version__}` (`GUARD_VERSION = {GUARD_VERSION}`, "
        f"`CALCULATOR_VERSION = {CALCULATOR_VERSION}`, `PROMPT_VERSION = {PROMPT_VERSION}`, "
        f"`{len(CALCULATOR_SPECS)}` verified calculators)\n"
        "- License: Apache-2.0\n"
        "- Zenodo Concept DOI: https://doi.org/10.5281/zenodo.25334292\n"
        "- PyPI: https://pypi.org/project/paracelsus-harness/\n"
        "- GitHub: https://github.com/razin-core/paracelsus-harness\n\n"
        "## Documentation Pages\n\n"
        f"- [Overview]({BASE_URL}/): Architecture, PyPI install, verified benchmarks, and identifiers.\n"
        f"- [All {len(CALCULATOR_SPECS)} Clinical Calculators]({BASE_URL}/calculators/): Complete calculator registry with canonical units.\n"
        f"- [Gate 3 Physiology Bounds (`hard_impossible_bound`)]({BASE_URL}/physiology-bounds/): Adult/pediatric hard impossible bounds and critical clinical flags.\n"
        f"- [MCP Server Quickstart (`paracelsus-harness[mcp]`)]({BASE_URL}/mcp/): Optional stdio MCP server with Mode A zero-LLM verification firewall (`< 6 ms`, 7 tools) and Mode B local backends.\n"
        f"- [Android / Termux Quickstart]({BASE_URL}/android-termux/): Offline `LiteRT-LM` setup with Adreno OpenCL GPU and CPU XNNPACK.\n"
        f"- [Local 8–16 GB PC Quickstart]({BASE_URL}/local-q4/): 4-bit `llama-server` setup and Evidence Workbench UI.\n",
        encoding="utf-8",
    )

    return canonical_urls


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Paracelsus Harness GitHub Pages docs site.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "_site")
    args = parser.parse_args()
    urls = build_site(args.out_dir)
    print(f"Built Paracelsus Harness docs site ({len(urls)} pages) -> {args.out_dir}")


if __name__ == "__main__":
    main()
