"""Fixes in 0.6.1."""

import inspect
import io

import pytest

from rustparity import check, check_class
from rustparity.generate import _param_plan


def test_optional_parameters_from_strategies_go_by_position_when_nothing_is_skipped():
    def f(a: int, b: int = 0, c: int = 0, *, d: int = 0):
        return (a, b, c, d)

    def kinds(provided):
        return {n: k for n, k, _h, _r in _param_plan(f, None, provided)}

    assert kinds(["b"])["b"] == inspect.Parameter.POSITIONAL_ONLY
    assert kinds(["b", "c"])["c"] == inspect.Parameter.POSITIONAL_ONLY
    # `b` is skipped, so `c` can only go by name; keyword-only stays keyword-only
    assert kinds(["c"])["c"] == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert kinds(["d"])["d"] == inspect.Parameter.KEYWORD_ONLY


def test_optional_parameter_named_differently_or_positional_only_on_the_other_side():
    st = pytest.importorskip("hypothesis.strategies")

    # io.BytesIO.read takes `size` by position only; the port names it `n_bytes`
    class Buffer:
        def __init__(self, data: bytes = b""):
            self._b = io.BytesIO(data)

        def read(self, n_bytes: int = -1) -> bytes:
            return self._b.read(n_bytes)

    r = check_class(io.BytesIO, Buffer, n=30, steps=4, init=[(b"abc",)], methods=["read"],
                    strategies={"read": {"n_bytes": st.integers(-2, 5)}}, bench=False)
    assert r.ok, r

    def ref(size: int = -1) -> bytes:
        return b"xyz"[: None if size < 0 else size]

    def impl(n: int = -1) -> bytes:
        return b"xyz"[: None if n < 0 else n]

    assert check(ref, impl, strategies={"size": st.integers(-2, 5)}, n=20).ok


def test_reports_are_false_when_something_failed():
    from rustparity import scale

    def double(x: int) -> int:
        return x * 2

    assert check(double, double, [1, 2])
    assert not check(double, lambda x: x * 3, [1, 2])
    with pytest.raises(AssertionError):
        assert check(double, lambda x: x * 3, [1, 2])
    assert scale(lambda xs: sum(xs), sum, sizes=[5, 50], make_input=lambda n: list(range(n)))
