"""Command-line overrides set by the pytest plugin (kept free of pytest imports)."""

from __future__ import annotations

from typing import Any

OPTIONS: dict[str, Any] = {"n": None, "seed": None, "search_time": None}


def apply(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return check() kwargs with the --rustparity-... options applied (they win over code)."""
    out = dict(kwargs)
    for key in OPTIONS:
        if OPTIONS[key] is not None:
            out[key] = OPTIONS[key]
    return out


REPORTS: list[Any] | None = None  # of the tests run so far; None without --rustparity-html


def keep(report: Any) -> Any:
    if REPORTS is not None:
        REPORTS.append(report)
    return report
