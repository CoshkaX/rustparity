"""Draw inputs from Hypothesis strategies (optional dependency)."""

from __future__ import annotations

from typing import Any


def is_strategy(obj: Any) -> bool:
    """True for a Hypothesis strategy, without importing Hypothesis when it is not in use."""
    if not str(getattr(type(obj), "__module__", "") or "").startswith("hypothesis"):
        return False
    try:
        from hypothesis.strategies import SearchStrategy
    except ImportError:  # pragma: no cover
        return False
    return isinstance(obj, SearchStrategy)


def draw(strategy: Any, n: int, seed: int) -> list[Any]:
    """Up to ``n`` values drawn from ``strategy``; the same ``seed`` gives the same values.

    Fewer than ``n`` come back when the strategy has fewer distinct values (``st.booleans()``).
    """
    try:
        import hypothesis
        import hypothesis.errors
        from hypothesis import HealthCheck, Phase, given, settings
    except ImportError:  # pragma: no cover - only reached with a strategy, so Hypothesis is installed
        raise ImportError("Hypothesis strategies need the hypothesis package: pip install hypothesis") from None
    try:
        from hypothesis.control import currently_in_test_context
    except ImportError:  # pragma: no cover - older Hypothesis
        currently_in_test_context = None
    if currently_in_test_context is not None and currently_in_test_context():
        raise RuntimeError("Hypothesis strategies cannot be drawn inside a running @given test. "
                           "Inside one, compare single calls with rustparity.assert_same(ref, impl, *args), "
                           "or pass concrete `inputs=`.")
    if n <= 0:
        return []
    out: list[Any] = []

    @hypothesis.seed(seed)
    @settings(max_examples=n, database=None, phases=[Phase.generate], deadline=None,
              suppress_health_check=list(HealthCheck), derandomize=False, print_blob=False)
    @given(strategy)
    def collect(value: Any) -> None:
        out.append(value)

    try:
        collect()
    except hypothesis.errors.Unsatisfiable:
        if not out:
            raise ValueError(f"the strategy {strategy!r} produced no values (are its filters too strict?)") from None
    return out[:n]
