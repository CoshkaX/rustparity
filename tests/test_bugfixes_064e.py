"""0.6.4, module by module from the oldest code to the newest."""

import dataclasses
import datetime as dt
import importlib
import math
import sys
import threading

import pytest

from rustparity import (Case, GenConfig, GenerationError, Generator, Tolerance, check, check_class, compare, in_python,
                        load_calls, record, scan)
from rustparity.generate import cases_from_signature

NAN = float("nan")
STRICT = Tolerance(strict_types=True)


# ---- compare ----

def test_masked_arrays():
    np = pytest.importorskip("numpy")
    m = np.ma.array
    assert compare(m([1.0, 2.0], mask=[0, 1]), m([1.0, 9.0], mask=[0, 1])) is None  # behind the mask
    assert compare(m([1.0, 2.0], mask=[0, 1]), m([1.0, 2.0], mask=[0, 0])).path == "$.mask[1]"
    assert compare(m([1.0, 2.0], mask=[0, 1]), np.array([1.0, 2.0])) is not None
    assert compare(m([1.0, 2.0], mask=[0, 1]), m([5.0, 2.0], mask=[0, 1])) is not None
    assert compare(m([1.0, 2.0]), np.array([1.0, 2.0])) is None
    assert compare(np.ma.masked, np.ma.masked) is None and compare(np.ma.masked, 1.0) is not None
    a = m([1, 2], mask=[0, 1])
    compare(a, a.copy())
    assert a.data[1] == 2  # the caller's array is left alone


def test_types_inside_object_arrays():
    np = pytest.importorskip("numpy")

    def o(*x):
        return np.array(x, dtype=object)
    assert compare(o(1, "a"), o(True, "a")) is not None and compare(o(1, "a"), o(1.0, "a")) is None
    assert compare(o(1, "a"), o(1.0, "a"), STRICT) is not None and compare(o(0.0), o(-0.0), STRICT) is not None
    assert compare(o(1, None, NAN, "x"), o(1, None, float("nan"), "x"), STRICT) is None
    assert compare(np.array(None), np.array(None)) is None and compare(np.array(None), np.array(1, object)) is not None


def test_sets_of_numbers_of_different_sizes(recwarn):
    np = pytest.importorskip("numpy")
    with np.errstate(all="raise"):
        assert compare({np.float32(1.5), 1e308, 0.3}, {np.float32(1.5), 1e308, 0.1 + 0.2}) is None
        assert compare({np.float32(1.5), 1e308}, {np.float32(2.5), 1e308}) is not None
        assert compare({np.float32(1.5), 1e308, 0.3}, {np.float32(1.5), 1e308, 0.1 + 0.2}, STRICT) is None
    assert not recwarn.list


def test_numpy_times_with_other_values():
    np = pytest.importorskip("numpy")
    ns, nat, delta = np.datetime64(0, "ns"), np.datetime64("NaT", "ns"), np.timedelta64(1000, "ns")
    assert compare(ns, dt.datetime(1970, 1, 1)) is None and compare(dt.datetime(1970, 1, 1), ns) is None
    assert compare(delta, dt.timedelta(microseconds=1)) is None and compare(ns, delta) is not None
    assert compare(ns, dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)) is not None
    assert compare(np.datetime64("2020-01-01"), dt.date(2020, 1, 1)) is None
    for t in (ns, nat, delta):
        for other in (None, 1, "x", object(), dt.datetime(2000, 1, 1), NAN, np.array(None), np.array([1])):
            assert compare(t, other) is not None and compare(other, t) is not None
        assert compare([t], [t]) is None and compare(np.array([t, None], object), np.array([t, None], object)) is None
    assert compare(nat, nat, Tolerance(equal_nan=False)) is not None
    assert compare(np.datetime64(1, "s"), np.datetime64(1000, "ms"), STRICT) is not None


def test_numpy_times_with_pandas():
    np, pd = pytest.importorskip("numpy"), pytest.importorskip("pandas")
    assert compare(pd.Timestamp(5), np.datetime64(5, "ns")) is None  # nanoseconds
    assert compare(pd.Timestamp(5), np.datetime64(6, "ns")) is not None
    assert compare(np.timedelta64(5, "ns"), pd.Timedelta(5)) is None and compare(pd.NaT, np.datetime64("NaT")) is None


def test_structured_arrays_with_other_fields():
    np = pytest.importorskip("numpy")
    a = np.array([(1,)], dtype=[("a", "i4")])
    assert "dtype" in compare(a, np.array([(1,)], dtype=[("b", "i4")])).reason and compare(a, np.array([1])) is not None


def test_dataclass_fields_that_are_not_set():
    @dataclasses.dataclass
    class D:
        a: int
        b: int = dataclasses.field(init=False)
    one, two = D(1), D(1)
    assert compare(one, two) is None
    two.b = 3
    assert "only one side" in compare(one, two).reason


def test_equal_nan_off_inside_sets_and_keys():
    off = Tolerance(equal_nan=False)
    for v in ({NAN}, {NAN: 1}, {(NAN, 1): 1}, [NAN]):
        assert compare(v, v) is None and compare(v, v, off) is not None


# ---- generate ----

def test_float_ranges_wider_than_a_float():
    np = pytest.importorskip("numpy")
    g = Generator(0, GenConfig(float_range=(-1.7e308, 1.7e308), special_floats=False))
    values = [g.value(float) for _ in range(300)]
    assert all(map(math.isfinite, values)) and max(values) > 1e308 and min(values) < -1e308
    assert np.isfinite(g.sized(np.ndarray, 300)).all()
    with pytest.raises(ValueError, match="finite"):
        GenConfig(float_range=(0, math.inf))
    with pytest.raises(GenerationError, match="does not overlap"):
        Generator(0, GenConfig(float_range=(1e30, 2e30))).sized(np.ndarray[tuple[int], np.dtype[np.float16]], 3)


# ---- stubs ----

def test_stub_blocks_and_quotes(tmp_path, monkeypatch):
    (tmp_path / "rp064_stub.py").write_text(
        "def cond(a): return a\ndef tc(a): return a\ndef quoted(a): return a\ndef lit(a): return a\n"
        "def fallback(a): return a\ndef tried(a): return a\ndef text(a): return a\n"
        "class Tok:\n    def __init__(self, n): self.n = n\n    def add(self, x): self.n += x\n")
    (tmp_path / "rp064_stub.pyi").write_text(
        "import sys, typing\nfrom typing import TYPE_CHECKING, Annotated, Literal\n"
        "if TYPE_CHECKING:\n    from collections.abc import Mapping as M\n"
        "if sys.version_info >= (3, 8):\n    def cond(a: int) -> int: ...\n"
        "else:\n    def cond(a: str) -> str: ...\n"
        "try:\n    from no_such_module import Num\nexcept ImportError:\n    Num = int\n"
        "def tc(a: M[str, int]) -> int: ...\ndef tried(a: Num) -> int: ...\n"
        "def text(a: Annotated[int, 'x']) -> int: ...\n"
        "def quoted(a: \"list['int']\") -> int: ...\n"
        "def lit(a: Annotated[Literal['int', 'x'], 'doc']) -> int: ...\n"
        "class Tok:\n    def __init__(self, n: int) -> None: ...\n"
        "    if sys.version_info >= (3, 9):\n        def add(self, x: int) -> None: ...\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    m = importlib.import_module("rp064_stub")

    def first(fn):
        return [c.args[0] for c in cases_from_signature(fn, 30)]
    assert all(type(x) is int for x in first(m.cond)) and all(type(x) is dict for x in first(m.tc))
    assert all(type(x) is int for x in first(m.tried) + first(m.text))
    assert all(type(y) is int for x in first(m.quoted) for y in x) and set(first(m.lit)) == {"int", "x"}
    r = check_class(m.Tok, m.Tok, n=3, bench=False)
    assert r.ok and not r.notes
    assert {e.name: e.status for e in scan(m, m, n=5, bench=False).entries}["fallback"] == "skipped"


def test_check_class_skips_a_method_whose_hint_only_sometimes_fails():
    class A:
        def ok(self, x: int) -> int:
            return x

        def bad(self, x: set[list[int]]) -> int:
            return 1
    r = check_class(A, A, n=20, bench=False)
    assert r.ok and any("bad" in note for note in r.notes)


# ---- in_python and recording ----

def test_reading_stdin_in_the_other_process(tmp_path):
    # it used to take the messages between the two processes, and both waited forever
    (tmp_path / "rp064_stdin.py").write_text(
        "import sys\ndef ask(x): return input()\ndef read(x): return sys.stdin.read()\ndef plain(x): return x\n")
    ask, read, plain = (in_python(sys.executable, f"{tmp_path / 'rp064_stdin.py'}:{n}") for n in ("ask", "read", "plain"))
    got = []

    def run():
        for fn in (ask, read, plain):
            try:
                got.append(fn(3))
            except EOFError:
                got.append("EOF")
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(30)
    assert got == ["EOF", "", 3]


def test_recording_leaves_other_files_alone(tmp_path):
    data, empty = tmp_path / "data.csv", tmp_path / "empty"
    data.write_text("a,b\n")
    empty.write_bytes(b"")

    @record(data)
    def f(x):
        return x

    @record(empty)
    def g(x):
        return x
    with pytest.warns(RuntimeWarning, match="not a rustparity call recording"):
        assert f(1) == 1
    assert data.read_text() == "a,b\n"
    g(1), g(2)
    assert load_calls(empty) == [Case((1,)), Case((2,))]


def test_state_that_cannot_be_read_or_shown():
    class Broken(Exception):
        def __str__(self):
            raise RuntimeError

    class A:
        @property
        def v(self):
            return 1

    class B:
        @property
        def v(self):
            raise Broken()
    r = check_class(A, B, n=1, bench=False)
    assert not r.ok and "raised Broken only in impl" in str(r)
    assert not check(lambda x: Broken(), lambda x: 1, [1], bench=False).ok


def test_a_port_that_stores_what_the_reference_computes():
    # uuid.UUID stores `int` and computes `hex`; uuid_utils' UUID has a getter for each
    class Stored:
        def __init__(self, x, double):
            self.x, self.double = x, double

    class Computed:
        def __init__(self, x):
            self.x = x

        @property
        def double(self):
            return self.x * 2
    Stored.__name__ = Computed.__name__ = "Thing"
    for a, b in ((Computed(0.3), Stored(0.1 + 0.2, 0.6)), (Stored(0.3, 0.6), Computed(0.3))):
        assert compare(a, b) is None
    assert compare(Computed(1), Stored(1, 3)).path == "$.double"

    class Less:
        def __init__(self, x):
            self.x = x
    Less.__name__ = "Thing"
    assert "fields differ" in compare(Stored(1, 2), Less(1)).reason


@dataclasses.dataclass
class Branch:
    n: int
    parts: list["Branch"]
    by_name: "dict[str, Branch] | None"
    pair: tuple[int, "list[Branch]"]


def walk(b: list["Branch"], c: Branch) -> int:
    return len(b) + c.n


def test_quoted_names_inside_other_hints():
    # Python 3.10 leaves these as strings
    cases = list(cases_from_signature(walk, 40))
    assert all(type(x) is Branch for c in cases for x in [*c.args[0], c.args[1], *c.args[1].parts])
    assert any(c.args[0] for c in cases) and any(c.args[1].parts for c in cases)
