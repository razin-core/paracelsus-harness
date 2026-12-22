"""Release metadata parity & CITATION.cff / Zenodo Concept DOI validation tests."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from paracelsus_harness import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_simple_cff(text: str) -> dict[str, object]:
    """Parse CFF 1.2.0 YAML structure without requiring optional PyYAML."""
    top: dict[str, object] = {}
    current_list_key: str | None = None
    current_item: dict[str, str] | None = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if indent == 0:
            current_item = None
            k, _, v = stripped.partition(":")
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if val:
                top[key] = val
                current_list_key = None
            else:
                top[key] = []
                current_list_key = key
        elif current_list_key is not None:
            lst = top[current_list_key]
            assert isinstance(lst, list)
            if stripped.startswith("- "):
                rest = stripped[2:].strip()
                if ":" in rest:
                    k, _, v = rest.partition(":")
                    current_item = {k.strip(): v.strip().strip('"').strip("'")}
                    lst.append(current_item)
                else:
                    current_item = None
                    lst.append(rest.strip('"').strip("'"))
            elif current_item is not None and ":" in stripped:
                k, _, v = stripped.partition(":")
                current_item[k.strip()] = v.strip().strip('"').strip("'")
    return top


def _load_cff(text: str) -> dict[str, object]:
    """Load CITATION.cff via PyYAML if installed, falling back to simple parser."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        return _parse_simple_cff(text)
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def test_release_version_parity_and_cff_validity() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pyproject_ver = pyproject["project"]["version"]
    cff = _load_cff((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))

    # 1. Exact version parity across pyproject.toml, __init__.py, and CITATION.cff
    assert pyproject_ver == __version__
    assert cff["version"] == __version__

    # 2. CFF 1.2.0 required fields & ISO date
    assert cff["cff-version"] == "1.2.0"
    assert cff["type"] == "software"
    assert cff["license"] == "Apache-2.0"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(cff["date-released"]))

    # 3. Authors with ORCID
    authors = cff.get("authors")
    assert isinstance(authors, list) and len(authors) >= 1
    assert any(
        isinstance(a, dict) and str(a.get("orcid", "")).startswith("https://orcid.org/")
        for a in authors
    )

    # 4. No top-level `doi:` (Zenodo webhook must mint per-version DOI cleanly)
    assert "doi" not in cff

    # 5. Concept DOI present in `identifiers` and matches README.md badge
    identifiers = cff.get("identifiers")
    assert isinstance(identifiers, list)
    doi_entries = [
        item for item in identifiers if isinstance(item, dict) and item.get("type") == "doi"
    ]
    assert len(doi_entries) >= 1
    concept_doi = doi_entries[0]["value"]
    assert concept_doi.startswith("10.5281/zenodo.")

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert concept_doi in readme

    # 6. No duplicate/unsynced .zenodo.json file
    assert not (REPO_ROOT / ".zenodo.json").exists()
