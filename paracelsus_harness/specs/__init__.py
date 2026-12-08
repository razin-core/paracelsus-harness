"""Packaged language-agnostic declarative specifications for Paracelsus."""

from __future__ import annotations

import json
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import Any


def get_spec_resource(filename: str) -> Traversable:
    """Return a Traversable handle for a packaged JSON spec file."""
    return files("paracelsus_harness.specs").joinpath(filename)


def load_spec_json(filename: str) -> Any:
    """Load and parse a packaged JSON specification file."""
    return json.loads(get_spec_resource(filename).read_text(encoding="utf-8"))
