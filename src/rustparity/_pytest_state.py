"""Command-line overrides set by the pytest plugin (kept free of pytest imports)."""

from __future__ import annotations

from typing import Any

OPTIONS: dict[str, Any] = {"n": None, "seed": None}


def apply(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return check() kwargs with --rustparity-n / --rustparity-seed applied (they win over code)."""
    out = dict(kwargs)
    for key in ("n", "seed"):
        if OPTIONS[key] is not None:
            out[key] = OPTIONS[key]
    return out
