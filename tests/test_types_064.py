"""0.6.4: more generated types, exception_map, sets in scale."""

import collections
import copy
import enum
import io
import ipaddress
import json
import pathlib
import sys
import typing
import uuid
from dataclasses import dataclass
from typing import AnyStr, NamedTuple, NewType, Optional, TypedDict, TypeVar

import pytest

from rustparity import (Case, GenConfig, GenerationError, Generator, assert_same, check, check_class, parity_test,
                        scale, scan, shrink_case)
from rustparity.cli import main
from rustparity.generate import cases_from_signature
from rustparity.shrink import candidates


class Color(enum.Enum):
    RED = 1
    GREEN = 2
    CRIMSON = 1  # an alias


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 5


class Perm(enum.Flag):
    R = 4
    W = 2
    X = 1


UserId = NewType("UserId", int)
AdminId = NewType("AdminId", UserId)


class Point(NamedTuple):
    x: float
    label: str = "p"


class Movie(TypedDict):
    title: str
    year: int


class Rated(Movie, total=False):
    stars: float


@dataclass
class Tree:
    value: int
    children: "list[Tree]"


@dataclass
class Node:
    a: "Optional[Node]"
    b: "Optional[Node]"
    c: "Optional[Node]"
    d: "Optional[Node]"


def values(hint, n=300, **config):
    g = Generator(0, GenConfig(**config))
    return [g.value(hint) for _ in range(n)]


def test_enums():
    assert set(values(Color)) == {Color.RED, Color.GREEN}
    assert {type(v) for v in values(Level)} == {Level}
    flags = values(Perm)
    assert set(flags) == {Perm(i) for i in range(8)}

    class Empty(enum.Enum):
        pass
    with pytest.raises(GenerationError, match="no members"):
        values(Empty, 1)


def test_names_for_other_types():
    assert all(type(v) is int for v in values(AdminId))
    assert all(type(v) is str for v in values(typing.Annotated[str, "a note"]))
    assert all(isinstance(v, list) for v in values(collections.abc.Container[int]))


def test_named_tuples_and_typed_dicts():
    assert all(type(v) is Point and type(v.x) is float and type(v.label) is str for v in values(Point))
    rated = values(Rated)
    assert {frozenset(v) for v in rated} == {frozenset({"title", "year"}), frozenset({"title", "year", "stars"})}
    untyped = collections.namedtuple("untyped", "a b")
    with pytest.raises(GenerationError, match="without type hints"):
        values(untyped, 1)


@pytest.mark.parametrize("hint, kind", [
    (collections.deque, collections.deque), (typing.Deque[str], collections.deque),
    (collections.OrderedDict[str, int], collections.OrderedDict), (collections.Counter[str], collections.Counter),
    (collections.defaultdict[str, list[int]], collections.defaultdict),
    (uuid.UUID, uuid.UUID), (range, range), (slice, slice),
    (pathlib.PurePosixPath, pathlib.PurePosixPath), (pathlib.PureWindowsPath, pathlib.PureWindowsPath),
    (ipaddress.IPv4Address, ipaddress.IPv4Address), (ipaddress.IPv6Address, ipaddress.IPv6Address),
    (ipaddress.IPv4Network, ipaddress.IPv4Network), (ipaddress.IPv6Network, ipaddress.IPv6Network),
    (ipaddress.IPv4Interface, ipaddress.IPv4Interface), (ipaddress.IPv6Interface, ipaddress.IPv6Interface),
    (typing.BinaryIO, io.BytesIO), (typing.IO[bytes], io.BytesIO), (typing.IO[str], io.StringIO),
    (typing.TextIO, io.StringIO),
])
def test_standard_library_types(hint, kind):
    vs = values(hint, 200)
    assert {type(v) for v in vs} == {kind}
    assert len({repr(v) for v in vs}) > 20 or kind in (io.BytesIO, io.StringIO)
    assert [repr(v) for v in vs] == [repr(v) for v in values(hint, 200)] or kind in (io.BytesIO, io.StringIO)
    for v in vs[:50]:
        copy.deepcopy(v)

    def same(x):
        return x
    same.__annotations__["x"] = hint
    assert check(same, same, n=50, bench=False).ok


def test_generated_paths_are_safe_to_touch(tmp_path, monkeypatch):
    # the function under test may write to or delete the path it gets
    monkeypatch.chdir(tmp_path)
    for p in values(pathlib.Path, 2000):
        assert not p.is_absolute() and ".." not in p.parts and p.parts[0].startswith("rustparity-")
        assert len(p.parts) >= 2 and not p.exists() and not p.parent.exists()
    assert list(candidates(pathlib.Path("/home/me/file"))) == []  # shrinking must not name other files


def test_type_variables_agree_within_a_case():
    def join(a: AnyStr, b: AnyStr) -> AnyStr:
        return a + b
    cases = list(cases_from_signature(join, 50))
    assert all(type(c.args[0]) is type(c.args[1]) for c in cases)
    assert {type(c.args[0]) for c in cases} == {str, bytes}
    N = TypeVar("N", bound=int)
    assert all(type(v) is int for v in values(N, 20))
    with pytest.raises(GenerationError, match="unconstrained"):
        values(TypeVar("Free"), 1)


def test_classes_that_contain_themselves_end():
    trees = values(Tree, 200)
    assert any(t.children for t in trees)

    def size(n):
        return 0 if n is None else 1 + sum(size(x) for x in (n.a, n.b, n.c, n.d))
    assert max(size(n) for n in values(Node, 200)) < 2000


@pytest.mark.skipif(sys.version_info < (3, 12), reason="`type` statement")
def test_type_statement():
    ns: dict = {}
    exec("type Ids = list[int]\ntype Buf = __import__('collections').abc.Buffer", ns)
    assert all(isinstance(v, list) for v in values(ns["Ids"]))
    assert all(type(v) is bytes for v in values(ns["Buf"]))
    assert len(Generator().sized(ns["Ids"], 7)) == 7


# ---- shrinking keeps the type ----

def shrunk(value, fails):
    return shrink_case(Case((value,)), lambda c: fails(c.args[0])).args[0]


def test_shrinking_keeps_types():
    assert shrunk(Level.HIGH, lambda v: v >= 1) is Level.LOW
    assert shrunk(Perm.R | Perm.W | Perm.X, lambda v: Perm.W in v) == Perm.W
    small = shrunk(collections.Counter("aabbc"), lambda v: v["b"] > 0)
    assert small == {"b": 1} and type(small) is collections.Counter
    d = shrunk(collections.deque([5, 6, 7], maxlen=4), lambda v: 6 in v)
    assert d == collections.deque([6]) and d.maxlen == 4
    s = shrunk(io.BytesIO(b"abcXdef"), lambda v: b"X" in v.getvalue())
    assert s.getvalue() == b"X" and s.tell() == 0
    assert shrunk(bytearray(b"abcXdef"), lambda v: b"X" in v) == bytearray(b"X")
    r = shrunk(range(-3, 50, 2), lambda v: len(v) >= 3)
    assert isinstance(r, range) and len(r) == 3
    dd = shrunk(collections.defaultdict(int, a=1, b=2), lambda v: "b" in v)
    assert dd == {"b": 0} and dd.default_factory is int


def test_shrinking_keeps_numpy_scalars():
    np = pytest.importorskip("numpy")
    v = shrunk(np.float32(1000.5), lambda v: v > 10)
    assert type(v) is np.float32 and v < 1000
    assert type(shrunk(np.float64(1000.5), lambda v: v > 10)) is np.float64


# ---- exception_map ----

class ParserError(ValueError):
    pass


class DecodeError(ValueError):
    pass


def ref_parse(x: int) -> int:
    if x % 2:
        raise DecodeError("odd")
    if x % 3 == 0:
        raise KeyError("three")
    return x


def impl_parse(x: int) -> int:
    if x % 2:
        raise ParserError("odd")
    if x % 3 == 0:
        raise ParserError("three")
    return x


def test_exception_map():
    inputs = [1, 2, 3, 4, 6]
    assert check(ref_parse, impl_parse, inputs, bench=False).n_mismatches == 3
    r = check(ref_parse, impl_parse, inputs, bench=False, exception_map={"ParserError": "DecodeError"})
    assert r.n_mismatches == 1 and "KeyError" in r.mismatches[0].detail
    for m in ({"ParserError": ["DecodeError", "KeyError"]}, {ParserError: (DecodeError, KeyError)},
              {"pkg.ParserError": {"tomllib.DecodeError", "KeyError"}}):
        assert check(ref_parse, impl_parse, inputs, bench=False, exception_map=m).ok
    # one way only: the names belong to a side
    assert not check(ref_parse, impl_parse, [1], bench=False, exception_map={"DecodeError": "ParserError"}).ok
    # an unmapped class still matches itself
    assert check(ref_parse, ref_parse, inputs, bench=False, exception_map={"DecodeError": "KeyError"}).ok


def test_exception_map_with_messages():
    both = {"ParserError": ["DecodeError", "KeyError"]}
    assert check(ref_parse, impl_parse, [1], bench=False, exceptions="message", exception_map=both).ok
    r = check(ref_parse, impl_parse, [6], bench=False, exceptions="message", exception_map=both)
    assert not r.ok  # str(KeyError("three")) has quotes


def test_exception_map_everywhere(tmp_path, capsys, monkeypatch):
    both = {"ParserError": ["DecodeError", "KeyError"]}
    assert_same(ref_parse, impl_parse, 3, exception_map=both)
    with pytest.raises(AssertionError):
        assert_same(ref_parse, impl_parse, 3)
    parity_test(ref_parse, impl_parse, exception_map=both)()

    class A:
        def get(self, x: int) -> int:
            return ref_parse(x)

    class B:
        def get(self, x: int) -> int:
            return impl_parse(x)
    assert not check_class(A, B, n=5, bench=False).ok
    assert check_class(A, B, n=5, bench=False, exception_map=both).ok

    (tmp_path / "em_ref.py").write_text("class E1(Exception): ...\ndef f(x: int) -> int: raise E1(x)\n")
    (tmp_path / "em_impl.py").write_text("class E2(Exception): ...\ndef f(x: int) -> int: raise E2(x)\n")
    ref, impl = str(tmp_path / "em_ref.py"), str(tmp_path / "em_impl.py")
    assert scan(ref, impl, bench=False, exception_map={"E2": "E1"}).ok
    assert main([f"{ref}:f", f"{impl}:f", "--no-bench"]) == 1
    logs = tmp_path / "logs"
    assert main([f"{ref}:f", f"{impl}:f", "--no-bench", "--exception-map", "E2=E3", "--exception-map", "X=Y",
                 "--log-dir", str(logs)]) == 1
    log = json.loads(next(logs.iterdir()).read_text(encoding="utf-8"))
    assert log["settings"]["exception_map"] == {"E2": ["E3"], "X": ["Y"]}
    assert main([f"{ref}:f", f"{impl}:f", "--no-bench", "--exception-map", "E2=E3", "--exception-map", "E2=E1"]) == 0
    assert main(["scan", ref, impl, "--no-bench", "--exception-map", "E2=E1"]) == 0
    capsys.readouterr()
    assert main([f"{ref}:f", f"{impl}:f", "--exception-map", "E2"]) == 2
    assert "IMPL=REF" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["E2=E1", [("a", "b")], {"A": 3}, {3: "A"}, {"": "A"}, {"A": int}])
def test_exception_map_rejects_other_values(bad):
    with pytest.raises(TypeError, match="exception_map"):
        check(ref_parse, impl_parse, [1], exception_map=bad)


# ---- sets in scale ----

def test_sized_sets():
    g = Generator(0)
    for hint, kind in ((set[int], set), (frozenset[str], frozenset), (set, set),
                       (typing.AbstractSet[float], set), (collections.deque[int], collections.deque),
                       (tuple, tuple), (bytearray, bytearray)):
        for n in (0, 1, 500):
            v = g.sized(hint, n)
            assert type(v) is kind and len(v) == n
    assert g.sized(set[bool], 2) == {False, True}
    with pytest.raises(GenerationError, match="3 distinct elements of type bool"):
        g.sized(set[bool], 3)
    with pytest.raises(GenerationError, match="distinct"):
        g.sized(frozenset[Color], 3)


def test_scale_takes_sets():
    def total(xs: set[int]) -> int:
        return sum(xs)
    r = scale(total, total, [10, 100], min_time=0.001, repeat=1)
    assert r.ok and [p.size for p in r.points] == [10, 100]

    def few(xs: frozenset[bool]) -> int:
        return len(xs)
    with pytest.raises(GenerationError, match="make_input"):
        scale(few, few, [10], min_time=0.001, repeat=1)
