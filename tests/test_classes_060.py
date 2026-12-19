"""0.6.0: check_class, comparing a class and its port through sequences of method calls."""

import asyncio
import importlib
import sys
import textwrap

import pytest

from rustparity import CallSequence, Case, check_class

st = pytest.importorskip("hypothesis.strategies")


class Counter:
    def __init__(self, start: int):
        self.total = start
        self.items: list[int] = []

    def add(self, x: int) -> "Counter":
        self.total += x
        self.items.append(x)
        return self

    def pop(self) -> int:
        value = self.items.pop()
        self.total -= value
        return value

    def size(self) -> int:
        return len(self.items)


def port(**changes):
    """A copy of Counter named Counter, with some methods replaced (a stand-in for a #[pyclass])."""
    ns = dict(vars(Counter))
    ns.pop("__dict__", None)
    ns.pop("__weakref__", None)
    ns.update(changes)
    return type("Counter", (), ns)


def test_identical_classes_pass_and_report_sequences():
    r = check_class(Counter, port(), n=40, steps=8)
    assert r.ok and r.n_cases == 40 and r.unit == "sequences"
    assert "40/40 sequences match" in str(r) and r.speedup is not None


def test_wrong_method_is_found_and_the_sequence_shrunk():
    def pop(self) -> int:  # returns 0 on an empty counter instead of raising
        if not self.items:
            return 0
        value = self.items.pop()
        self.total -= value
        return value

    r = check_class(Counter, port(pop=pop), n=100, steps=10)
    assert not r.ok
    m = r.mismatches[0]
    assert isinstance(m.case, CallSequence) and repr(m.case) == "Counter(0).pop()"
    assert m.kind == "raised_only_in_ref" and "in .pop" in m.detail
    assert m.original is not None and m.similar > 0


def test_state_difference_is_found():
    def add(self, x: int):  # forgets to update the total
        self.items.append(x)
        return self

    r = check_class(Counter, port(add=add), n=50, steps=5)
    m = r.mismatches[0]
    assert m.kind == "state" and "after .add" in m.detail and "$.total" in m.detail
    assert repr(m.case).startswith("Counter(0).add(")
    assert check_class(Counter, port(add=add), n=50, steps=5, compare_state=False, methods=["add"]).ok


def test_returning_self_on_one_side_only():
    def add(self, x: int):
        self.total += x
        self.items.append(x)  # returns None instead of self

    r = check_class(Counter, port(add=add), n=20, steps=3, methods=["add"])
    assert not r.ok and "only ref returned its own object" in r.mismatches[0].detail


def test_differently_named_ports_that_both_chain_pass():
    renamed = port()
    renamed.__name__ = renamed.__qualname__ = "RsCounter"
    assert check_class(Counter, renamed, n=20, steps=5).ok


def test_constructor_errors():
    class Strict:
        def __init__(self, n: int):
            if n < 0:
                raise ValueError("negative")
            self.n = n

        def get(self) -> int:
            return self.n

    class Lenient:
        def __init__(self, n: int):
            self.n = n

        def get(self) -> int:
            return self.n
    Lenient.__name__ = "Strict"

    same = check_class(Strict, Strict, init=[-1, -2, 3], n=3, steps=2)
    assert same.ok and same.n_both_raised == 2
    r = check_class(Strict, Lenient, init=[-1], n=1, steps=2)
    assert r.mismatches[0].kind == "raised_only_in_ref" and "in the constructor" in r.mismatches[0].detail


def test_init_inputs_strategies_methods_and_exclude():
    seen = []

    class Recorder(Counter):
        def add(self, x: int) -> "Counter":
            seen.append(x)
            return super().add(x)
    Recorder.__name__ = "Counter"

    r = check_class(Counter, Recorder, init=[Case((5,))], n=10, steps=4, methods=["add", "size"],
                    strategies={"add": {"x": st.integers(1, 3)}})
    assert r.ok and seen and set(seen) <= {1, 2, 3}
    assert check_class(Counter, port(), n=5, steps=3, exclude=["pop"]).ok
    with pytest.raises(ValueError, match="not called"):
        check_class(Counter, port(), strategies={"nope": {"x": st.integers()}})
    with pytest.raises(ValueError, match="do not both have"):
        check_class(Counter, port(), methods=["missing"])
    with pytest.raises(TypeError, match="not a Hypothesis strategy"):
        check_class(Counter, port(), strategies={"add": {"x": [1]}})


def test_notes_for_missing_and_untyped_methods():
    class Untyped(Counter):
        def scale(self, factor):  # no type hint
            return self.total * factor

        def only_here(self) -> int:
            return 1

    class Port(Counter):
        def scale(self, factor):
            return self.total * factor
    Port.__name__ = "Untyped"

    r = check_class(Untyped, Port, n=5, steps=3)
    assert r.ok
    notes = " ".join(r.warnings)
    assert "only_here" in notes and "scale" in notes


def test_iterator_objects_are_not_consumed_but_generator_results_are():
    class Tokens:
        def __init__(self, text: str):
            self.parts = text.split()

        def __iter__(self):
            return self

        def __next__(self):
            if not self.parts:
                raise StopIteration
            return self.parts.pop(0)

        def rest(self):
            yield from list(self.parts)

        def take(self) -> "Tokens":
            next(self, None)
            return self

    class Port(Tokens):
        def rest(self):
            return list(self.parts)
    Port.__name__ = "Tokens"

    assert check_class(Tokens, Port, n=30, steps=6, methods=["rest", "take"]).ok


def test_argument_changed_in_place_differently():
    class Box:
        def __init__(self):
            self.n = 0

        def fill(self, xs: list[int]) -> int:
            xs.append(1)
            return len(xs)

    class Port(Box):
        def fill(self, xs: list[int]) -> int:
            return len(xs) + 1
    Port.__name__ = "Box"
    r = check_class(Box, Port, n=10, steps=2)
    assert not r.ok and r.mismatches[0].kind == "mutation"


def test_async_methods():
    class A:
        def __init__(self, n: int):
            self.n = n

        async def double(self) -> int:
            await asyncio.sleep(0)
            return self.n * 2

    class B(A):
        async def double(self) -> int:
            return self.n * 2 + (self.n == 7)
    B.__name__ = "A"
    assert check_class(A, A, n=10, steps=3).ok
    r = check_class(A, B, init=[1, 7], n=2, steps=2)
    assert not r.ok and repr(r.mismatches[0].case) == "A(7).double()"


def test_same_seed_same_sequences():
    calls = []

    class Logged(Counter):
        def add(self, x: int) -> "Counter":
            calls.append(x)
            return super().add(x)
    Logged.__name__ = "Counter"
    check_class(Counter, Logged, n=10, steps=5, seed=4, bench=False)
    first = list(calls)
    calls.clear()
    check_class(Counter, Logged, n=10, steps=5, seed=4, bench=False)
    assert calls == first and first


def test_hints_from_a_stub_for_an_untyped_port(tmp_path, monkeypatch):
    (tmp_path / "m060cls.py").write_text(textwrap.dedent("""
        class Acc:
            def __init__(self, start):
                self.value = start
            def add(self, x):
                self.value += x
                return self.value
    """))
    (tmp_path / "m060cls.pyi").write_text(textwrap.dedent("""
        class Acc:
            value: int
            def __init__(self, start: int) -> None: ...
            def add(self, x: int) -> int: ...
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    mod = importlib.import_module("m060cls")
    try:
        class Reference:  # an untyped Python reference: hints come from the port's stub
            def __init__(self, start):
                self.value = start

            def add(self, x):
                self.value += x
                return self.value
        Reference.__name__ = "Acc"
        r = check_class(Reference, mod.Acc, n=20, steps=5)
        assert r.ok and r.n_cases == 20 and not r.warnings
    finally:
        sys.modules.pop("m060cls", None)


def test_no_methods_only_constructors_and_state():
    class P:
        def __init__(self, x: int):
            self.x = x

    class Q:
        def __init__(self, x: int):
            self.x = -x if x == 3 else x
    Q.__name__ = "P"
    r = check_class(P, Q, init=[1, 3], n=2, steps=5)
    assert not r.ok and r.mismatches[0].kind == "state" and "after the constructor" in r.mismatches[0].detail
    assert any("no methods to call" in w for w in r.warnings)
