"""Skip helpers for upstream packages that are installed but cannot be imported.

``pytest.importorskip`` only covers missing packages. An upstream can also fail
on import because its own dependencies clash (for example a new xarray with an
old pandas). That is a broken environment, not a broken patch.
"""
from __future__ import annotations

import importlib

import pytest


def upstream_import_error(packages) -> str | None:
    """First import failure among ``packages``, or None if all import."""
    for pkg in packages:
        try:
            importlib.import_module(pkg)
        except Exception as e:
            return f"{pkg} does not import here: {type(e).__name__}: {str(e).strip()[:160]}"
    return None


def import_upstream(name: str):
    """``importorskip`` that also skips when the package is installed but broken."""
    err = upstream_import_error([name])
    if err:
        pytest.skip(err, allow_module_level=True)
    return importlib.import_module(name)
