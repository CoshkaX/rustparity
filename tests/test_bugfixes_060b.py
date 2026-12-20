"""Fixes from the last sweep before 0.6.0."""

from rustparity.compare import Tolerance, compare

LAX = Tolerance()
STRICT = Tolerance(strict_types=True)


def test_containers_that_hold_themselves():
    a = [1]
    a.append(a)
    b = [1]
    b.append(b)
    assert compare(a, b, LAX) is None
    c = [2]
    c.append(c)
    assert "integer mismatch" in str(compare(a, c, LAX))
    d, e = {}, {}
    d["x"], e["x"] = [d], [e]
    assert compare(d, e, LAX) is None


def test_strict_types_tells_bytes_from_bytearray_and_set_from_frozenset():
    assert compare(b"a", bytearray(b"a"), LAX) is None
    assert "bytes vs bytearray" in str(compare(b"a", bytearray(b"a"), STRICT))
    assert compare(frozenset({1}), {1}, LAX) is None
    assert "frozenset vs set" in str(compare(frozenset({1}), {1}, STRICT))


def test_exception_objects_returned_as_values():
    assert compare([ValueError("x", 1)], [ValueError("x", 1)], LAX) is None
    assert ".args" in str(compare(ValueError("x"), ValueError("y"), LAX))
    assert "ValueError vs KeyError" in str(compare(ValueError("x"), KeyError("x"), LAX))


def test_complex_arrays_compare_real_and_imaginary_parts_separately():
    import numpy as np

    nan = float("nan")
    assert compare(np.array([complex(nan, 1)]), np.array([complex(nan, 1)]), LAX) is None
    assert compare(np.array([complex(nan, 1)]), np.array([complex(nan, 2)]), LAX) is not None
    assert compare(np.array([complex(nan, 1)]), np.array([complex(nan, 1)]), Tolerance(equal_nan=False)) is not None


def test_invalid_numbers_are_rejected_up_front():
    import pytest

    from rustparity import check

    def f(x: int) -> int:
        return x

    for kwargs in ({"rtol": -1}, {"atol": float("nan")}, {"n": -1}, {"max_reported": -1}, {"bench_repeat": 0}):
        with pytest.raises(ValueError):
            check(f, f, [1], **kwargs)


def test_a_named_stub_must_exist_even_when_hints_make_it_unneeded():
    import pytest

    from rustparity import check

    def f(x: int) -> int:
        return x

    with pytest.raises(FileNotFoundError, match="no such stub file"):
        check(f, f, stub="does-not-exist.pyi")


def test_float_edge_values_respect_float_range_and_genconfig_is_validated():
    import pytest

    from rustparity.generate import GenConfig, cases_from_signature

    def fn(y: float):
        pass

    cases = cases_from_signature(fn, 300, 0, GenConfig(float_range=(1.0, 2.0), special_floats=False))
    assert all(1.0 <= c.args[0] <= 2.0 for c in cases)
    for kwargs in ({"max_len": -1}, {"edge_prob": 1.5}, {"int_range": (5, 1)}):
        with pytest.raises(ValueError):
            GenConfig(**kwargs)


def test_check_class_skips_methods_whose_hints_have_no_generator():
    import enum

    from rustparity import check_class

    class Day(enum.Enum):
        MON = 1

    class Cal:
        def __init__(self, n: int):
            self.n = n

        def shift(self, k: int) -> int:
            return self.n + k

        def on(self, day: Day) -> int:
            return day.value

    r = check_class(Cal, Cal, n=10, steps=3, bench=False)
    assert r.ok and any("on (no generator" in note for note in r.notes)


def test_check_class_compares_properties():
    from rustparity import check_class

    class Box:
        def __init__(self, n: int):
            self.n = n

        @property
        def double(self) -> int:
            return self.n * 2

    ns = {k: v for k, v in vars(Box).items() if k not in ("__dict__", "__weakref__")}
    wrong = type("Box", (), dict(ns, double=property(lambda self: self.n * 2 + 1)))
    r = check_class(Box, wrong, n=5, steps=1, bench=False)
    assert not r.ok and ".double" in r.mismatches[0].detail


def test_custom_exception_objects_compare_their_attributes():
    class VErr(Exception):
        def __init__(self, msg, path):
            super().__init__(msg)
            self.path = path

    assert compare(VErr("m", [1]), VErr("m", [1]), LAX) is None
    assert ".path" in str(compare(VErr("m", [1]), VErr("m", [2]), LAX))
