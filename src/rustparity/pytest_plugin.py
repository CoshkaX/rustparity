"""pytest plugin (auto-registered when rustparity is installed).

Adds ``--rustparity-n`` / ``--rustparity-seed`` / ``--rustparity-time`` / ``--rustparity-html``
and a ``parity`` fixture. Tests made with :func:`rustparity.parity_test` / :func:`rustparity.parity_tests` and the
fixture all honour those options; plain ``check()`` calls are not affected.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest

from . import _pytest_state
from ._html import save_html
from .classes import check_class
from .runner import Report, check


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("rustparity", "rustparity parity checks")
    group.addoption("--rustparity-n", type=int, default=None, metavar="N",
                    help="number of generated cases per parity test (overrides the value in code)")
    group.addoption("--rustparity-seed", type=int, default=None, metavar="SEED",
                    help="seed for generated inputs (overrides the value in code)")
    group.addoption("--rustparity-time", type=float, default=None, metavar="SECONDS",
                    help="search time per parity test, in seconds (overrides the value in code)")
    group.addoption("--rustparity-html", default=None, metavar="FILE",
                    help="write the reports of all parity tests to one HTML page")


def pytest_configure(config: pytest.Config) -> None:
    _pytest_state.OPTIONS["n"] = config.getoption("--rustparity-n")
    _pytest_state.OPTIONS["seed"] = config.getoption("--rustparity-seed")
    _pytest_state.OPTIONS["search_time"] = config.getoption("--rustparity-time")
    _pytest_state.REPORTS = [] if config.getoption("--rustparity-html") else None


def pytest_unconfigure(config: pytest.Config) -> None:
    _pytest_state.OPTIONS.update(n=None, seed=None, search_time=None)
    _pytest_state.REPORTS = None


def pytest_terminal_summary(terminalreporter: Any, config: pytest.Config) -> None:
    path = config.getoption("--rustparity-html")
    if not path:
        return
    if not _pytest_state.REPORTS:
        line = "rustparity: no HTML report, no parity tests ran in this process (pytest-xdist needs -n 0)"
    else:
        try:
            save_html(path, *_pytest_state.REPORTS)
            line = f"rustparity: wrote {path}"
        except OSError as exc:
            line = f"rustparity: cannot write the HTML report: {exc}"
    terminalreporter.write_line(line)


class _Fixture:
    """Value of the ``parity`` fixture."""

    def check(self, ref: Callable, impl: Callable, inputs: Any = None, **kwargs: Any) -> Report:
        """Run :func:`rustparity.check`; fail the test with the full report on any mismatch."""
        kwargs.setdefault("bench", False)
        report = _pytest_state.keep(check(ref, impl, inputs, **_pytest_state.apply(kwargs)))
        if not report.ok:
            pytest.fail(str(report), pytrace=False)
        return report

    def check_class(self, ref_cls: type | str, impl_cls: type | str, **kwargs: Any) -> Report:
        """The same for :func:`rustparity.check_class`; ``--rustparity-n`` counts sequences."""
        kwargs.setdefault("bench", False)
        report = _pytest_state.keep(check_class(ref_cls, impl_cls, **_pytest_state.apply(kwargs)))
        if not report.ok:
            pytest.fail(str(report), pytrace=False)
        return report


@pytest.fixture
def parity() -> _Fixture:
    """``parity.check(ref, impl, ...)`` runs a parity check and fails the test on any mismatch."""
    return _Fixture()
