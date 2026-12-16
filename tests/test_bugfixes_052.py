"""Regression tests for the bugs fixed in 0.5.2."""

import typing

import numpy as np
import numpy.typing as npt
import pytest

from rustparity import Case, GenConfig, Tolerance, check, compare
from rustparity.cli import main
from rustparity.generate import Generator, case_for_size
from rustparity.shrink import shrink_case


def test_shape_hint_gives_arrays_with_that_many_dimensions():
    g = Generator(0)
    assert g.value(np.ndarray[tuple[int, int], np.dtype[np.float64]]).ndim == 2
    assert g.value(np.ndarray[tuple[int, int, int], np.dtype[np.int16]]).ndim == 3
    assert g.value(np.ndarray[tuple[()], np.dtype[np.float64]]).shape == ()
    assert g.value(np.ndarray[tuple[int, ...], np.dtype[np.float64]]).ndim == 1
    assert g.value(npt.NDArray[np.float32]).ndim == 1


def test_2d_arrays_in_check_and_scale():
    def total(a: np.ndarray[tuple[int, int], np.dtype[np.float64]]) -> float:
        return float(a.sum())

    assert check(total, total, n=50, bench=False).ok
    assert case_for_size(total, 30).args[0].shape[0] == 30
    assert case_for_size(total, 30).args[0].ndim == 2


def test_numpy_scalar_hints():
    g = Generator(0)
    for t in (np.float32, np.float16, np.int8, np.uint64, np.complex64):
        assert isinstance(g.value(t), t)
    assert isinstance(g.value(np.bool_), np.bool_)
    assert all(-128 <= int(Generator(s).value(np.int8)) <= 127 for s in range(100))
    assert all(np.isfinite(Generator(s, GenConfig(special_floats=False)).value(np.float16)) for s in range(100))


def test_bare_tuple_hint():
    assert isinstance(Generator(0).value(tuple), tuple)


def test_namedtuple_inputs_keep_their_type_when_shrunk():
    P = typing.NamedTuple("P", [("a", int), ("b", int)])
    small = shrink_case(Case((P(500, 600),)), lambda c: c.args[0].a > 0)
    assert small.args[0] == P(1, 0) and type(small.args[0]) is P


def test_sets_with_nan_inside_tuples():
    assert compare({(1, float("nan"))}, {(1, float("nan"))}) is None
    assert compare({float("nan")}, {float("nan")}, Tolerance(equal_nan=False)) is not None


def test_set_elements_use_the_tolerance():
    assert compare({0.1 + 0.2, 1.0}, {0.3, 1.0}) is None
    assert compare({1.0, 2.0}, {1.0, 3.0}) is not None
    # one-to-one: both 1.0 and 1.0+1e-9 are close to 1.0+5e-10, but 5.0 matches neither
    assert compare({1.0, 1.0 + 1e-9}, {1.0 + 5e-10, 5.0}, Tolerance(rtol=1e-8)) is not None


def test_large_sets_are_compared_quickly():
    big = {float(i) for i in range(2000)}
    assert compare(big, {x * (1 + 1e-12) for x in big}) is None
    assert compare(big, {x + 1 for x in big}) is not None


def test_dataframe_mismatch_message_does_not_leak_internal_names():
    pd = pytest.importorskip("pandas")
    assert compare(pd.DataFrame({"a": [1]}), {"a": [1]}).reason == "DataFrame vs dict"


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("rustparity ")
