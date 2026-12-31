"""Unified version & build-define consistency contract tests (B3)."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from paracelsus_harness import (
    CALCULATOR_VERSION,
    GUARD_VERSION,
    PROMPT_VERSION,
    __version__,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


def test_versions_are_strict_semver() -> None:
    for label, value in [
        ("__version__", __version__),
        ("GUARD_VERSION", GUARD_VERSION),
        ("CALCULATOR_VERSION", CALCULATOR_VERSION),
        ("PROMPT_VERSION", PROMPT_VERSION),
    ]:
        assert _SEMVER_RE.fullmatch(value), f"{label} is not strict X.Y.Z semver: {value!r}"


def test_four_way_package_version_consistency() -> None:
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pyproject_ver = pyproject_data["project"]["version"]

    citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    citation_match = re.search(r'^version:\s*"([^"]+)"\s*$', citation_text, re.MULTILINE)
    assert citation_match is not None, "Missing version field in CITATION.cff"
    citation_ver = citation_match.group(1)

    pkg_json = json.loads((REPO_ROOT / "workbench" / "package.json").read_text(encoding="utf-8"))
    workbench_ver = pkg_json["version"]

    assert __version__ == pyproject_ver == citation_ver == workbench_ver, (
        f"Version mismatch: __version__={__version__!r}, pyproject={pyproject_ver!r}, "
        f"CITATION.cff={citation_ver!r}, workbench/package.json={workbench_ver!r}"
    )


def test_workbench_uses_vite_define_without_importing_package_json() -> None:
    vite_cfg = (REPO_ROOT / "workbench" / "vite.config.ts").read_text(encoding="utf-8")
    app_tsx = (REPO_ROOT / "workbench" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "__PARACELSUS_UI_VERSION__" in vite_cfg
    assert "__PARACELSUS_GUARD_VERSION__" in vite_cfg
    assert "__PARACELSUS_UI_VERSION__" in app_tsx
    assert "__PARACELSUS_GUARD_VERSION__" in app_tsx
    assert "package.json" not in app_tsx
