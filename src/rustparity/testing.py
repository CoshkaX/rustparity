"""Turn parity checks into pytest tests with one line."""

from __future__ import annotations

import types
from typing import Any, Callable, Iterable

from . import _pytest_state
from .runner import check


def parity_test(ref: Callable, impl: Callable, inputs: Any = None, **kwargs: Any) -> Callable[[], None]:
    """Return a test function; assign it to a ``test_*`` name and pytest collects it::

        test_softmax = parity_test(reference.softmax, my_ext.softmax, rtol=1e-9)

    The test fails with the full report when any case differs. Benchmarks are off
    unless you pass ``bench=True``. ``--rustparity-n`` / ``--rustparity-seed`` apply.
    """
    kwargs.setdefault("bench", False)

    def test() -> None:
        report = _pytest_state.keep(check(ref, impl, inputs, **_pytest_state.apply(kwargs)))
        if not report.ok:
            raise AssertionError(str(report))

    name = getattr(ref, "__name__", "function")
    test.__name__ = test.__qualname__ = f"test_parity_{name}"
    test.__doc__ = f"parity: {name}"
    return test


def parity_tests(
    ref_module: str | types.ModuleType,
    impl_module: str | types.ModuleType,
    *,
    only: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
    overrides: dict[str, dict[str, Any]] | None = None,
    **kwargs: Any,
) -> Callable[..., None]:
    """One parametrized pytest test per function the two modules share::

        test_ext = parity_tests(reference, my_ext, rtol=1e-9, overrides={"dot": {"inputs": [...]}})

    Functions without type hints are reported as skipped tests.
    """
    import pytest  # only needed when this is actually used inside pytest

    from .generate import GenerationError
    from .scan import match_functions

    overrides = overrides or {}
    pairs, missing, _ = match_functions(ref_module, impl_module, only=only, exclude=exclude)
    unknown = set(overrides) - {n for n, _, _ in pairs} - set(missing)
    if unknown:
        raise ValueError(f"overrides for functions that are not being checked: {sorted(unknown)}")
    kwargs.setdefault("bench", False)

    @pytest.mark.parametrize("pair", [pytest.param(p, id=p[0]) for p in pairs])
    def test(pair: tuple[str, Callable, Callable]) -> None:
        name, ref_fn, impl_fn = pair
        opts = _pytest_state.apply({**kwargs, **overrides.get(name, {})})
        try:
            report = _pytest_state.keep(check(ref_fn, impl_fn, **opts))
        except GenerationError as exc:
            pytest.skip(str(exc))
        if not report.ok:
            raise AssertionError(str(report))

    test.__name__ = test.__qualname__ = "test_parity"
    return test
