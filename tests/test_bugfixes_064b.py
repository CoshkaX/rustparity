"""0.6.4, found while testing the new types: classes that check their fields, unhashable elements,
recursive type aliases, streams as inputs, grouped in-place changes, write-back from in_python."""

import collections
import io
import sys
from dataclasses import InitVar, dataclass

import pytest

from rustparity import Case, GenerationError, Generator, check, compare, in_python, scan


@dataclass
class Checked:
    a: int

    def __post_init__(self):
        if self.a < 0:
            raise ValueError("negative")


@dataclass
class Never:
    a: int

    def __post_init__(self):
        raise ValueError("always")


@dataclass
class WithInitVar:
    a: int
    scale: InitVar[int]

    def __post_init__(self, scale):
        self.scaled = self.a * scale


def test_classes_that_reject_fields_do_not_stop_the_run():
    g = Generator(0)
    assert all(g.value(Checked).a >= 0 for _ in range(100))
    assert isinstance(g.value(WithInitVar).scaled, int)
    with pytest.raises(GenerationError, match="rejected 100 random sets.*always"):
        g.value(Never)


def test_unhashable_elements_are_a_generation_error():
    for hint in (set[list[int]], dict[list[int], int], collections.Counter[dict]):
        with pytest.raises(GenerationError, match="unhashable"):
            g = Generator(0)
            for _ in range(20):
                g.value(hint)
    with pytest.raises(GenerationError, match="unhashable"):
        Generator(0).sized(set[list[int]], 3)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="`type` statement")
def test_recursive_type_alias():
    ns: dict = {}
    exec("type Json = None | bool | int | str | list[Json] | dict[str, Json]\ntype Loop = Loop", ns)
    g = Generator(0)
    values = [g.value(ns["Json"]) for _ in range(500)]
    assert any(isinstance(v, list) and v for v in values) and max(len(repr(v)) for v in values) < 100_000
    with pytest.raises(GenerationError, match="without end"):
        g.value(ns["Loop"])


def test_streams_are_shown_by_their_contents():
    f = io.BytesIO(b"abc")
    f.read(1)
    assert repr(Case((f,), {"t": io.StringIO("x")})) == "(BytesIO(b'abc') at 1, t=StringIO('x'))"
    f.close()
    assert repr(Case((f,))) == "(<closed BytesIO>,)"


def test_deques_are_compared_item_by_item():
    d = collections.deque
    assert compare(d([0.1 + 0.2, float("nan")]), d([0.3, float("nan")])) is None
    assert compare(d([1, 2]), d([1, 3])).path == "$[1]"
    assert "length" in compare(d([1, 2]), d([1])).reason
    loop: collections.deque = d([1])
    loop.append(loop)
    other: collections.deque = d([1])
    other.append(other)
    assert compare(loop, other) is None


def test_in_place_changes_are_grouped():
    def ref(xs: list[int]) -> int:
        xs.sort()
        return 1

    def impl(xs):
        return 1
    r = check(ref, impl, bench=False)
    assert len(r.mismatches) == 1 and r.mismatches[0].similar > 50
    assert "same kind of difference" in str(r)

    def backwards(xs):
        xs.sort(reverse=True)
        return 1
    kinds = {m.group.split("|")[1] for m in check(ref, backwards, bench=False).mismatches}
    assert kinds == {"both", "ref", "impl"}


@pytest.fixture
def module(tmp_path, monkeypatch):
    (tmp_path / "rp064_args.py").write_text(
        "import collections, io, pathlib\nfrom dataclasses import dataclass\n"
        "from typing import BinaryIO\n"
        "class Slots:\n    __slots__ = ('a',)\n    def __init__(self, a: int): self.a = a\n"
        "def dq(q: collections.deque[int]): q.append(1)\n"
        "def read(f: BinaryIO) -> bytes: return f.read(3)\n"
        "def text(f: io.StringIO) -> str: f.write('ab'); return f.getvalue()\n"
        "def close(f: BinaryIO) -> None: f.close()\n"
        "def inner(p: tuple[list[int], int]) -> None: p[0].append(1)\n"
        "def slots(s): s.a += 1\n"
        "def name(p: pathlib.Path) -> str: return p.name\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    import rp064_args
    yield rp064_args
    del sys.modules["rp064_args"]


def test_arguments_changed_in_the_other_process(module):
    r = scan(in_python(sys.executable, "rp064_args"), module, only=["dq", "read", "text", "close", "inner", "name"],
             n=40, bench=False)
    assert r.ok and len(r.entries) == 6, str(r)
    old = in_python(sys.executable, "rp064_args:slots")
    assert check(old, module.slots, [module.Slots(3)], bench=False).ok
