"""Regression tests for problems found in the 0.5.1/0.5.2 changes (not released yet)."""

import dataclasses
import time
from typing import Literal

import numpy as np

from rustparity import check, compare
from rustparity.generate import Generator, case_for_size


@dataclasses.dataclass(eq=False)
class Money:
    cents: int
    note: str = ""

    def __eq__(self, other):  # the note is ignored on purpose
        return isinstance(other, Money) and self.cents == other.cents


@dataclasses.dataclass
class Money2:
    cents: int
    note: str = ""

    def __eq__(self, other):  # eq=True, but the class defines its own __eq__, so dataclass keeps it
        return isinstance(other, Money2) and self.cents == other.cents


def test_dataclass_with_its_own_eq_keeps_it():
    assert compare(Money(5, "a"), Money(5, "b")) is None
    assert compare(Money2(5, "a"), Money2(5, "b")) is None
    assert compare(Money(5), Money(6)) is not None


def test_generated_dataclass_eq_is_still_field_by_field():
    @dataclasses.dataclass
    class P:
        x: float

    assert compare(P(float("nan")), P(float("nan"))) is None
    assert compare(P(1.0), P(1.0 + 1e-12)) is None


def test_literal_sizes_in_shape_hints_are_kept():
    g = Generator(0)
    hint = np.ndarray[tuple[int, Literal[3]], np.dtype[np.float64]]
    assert {g.value(hint).shape[1] for _ in range(30)} == {3}
    assert g.value(np.ndarray[tuple[Literal[2], Literal[5]], np.dtype[np.int32]]).shape == (2, 5)

    def ref(a: np.ndarray[tuple[int, Literal[3]], np.dtype[np.float64]]) -> float:
        return float(a.sum())

    def fixed_width(a):  # like a Rust function taking an (n, 3) array
        if a.shape[1] != 3:
            raise TypeError("expected shape (n, 3)")
        return float(a.sum())

    assert check(ref, fixed_width, n=100, bench=False).ok
    assert case_for_size(ref, 40).args[0].shape == (40, 3)


def test_large_number_sets_with_rounding_are_fast():
    def ref(xs: set[float]) -> set[float]:
        return set(xs)

    def impl(xs: set[float]) -> set[float]:
        return {x * (1 + 1e-12) for x in xs}

    inputs = [({float(i) + k for i in range(300)},) for k in range(50)]
    start = time.monotonic()
    assert check(ref, impl, inputs=inputs, bench=False).ok
    assert time.monotonic() - start < 3


def test_number_sets_nan_rules():
    from rustparity import Tolerance

    nan1, nan2 = float("nan"), float("nan") + 0.0
    assert compare({nan1, 1.0}, {nan2, 1.0}) is None
    assert compare({nan1}, {nan2}, Tolerance(equal_nan=False)) is not None
    assert compare({1.0, 2.0}, {1.0, 2.5}) is not None


def test_thread_check_sees_races_on_a_shared_returned_object():
    shared: list = []

    def ref(xs: list[int]) -> list[int]:
        return list(xs)

    def returns_shared(xs: list[int]) -> list[int]:
        shared[:] = xs
        time.sleep(0.0002)  # let another thread overwrite it
        return shared

    report = check(ref, returns_shared, n=60, threads=8, bench=False)
    assert report.n_mismatches == 0
    assert report.thread_failures > 0
