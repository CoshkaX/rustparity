"""0.6.0: type hints from .pyi stubs, Hypothesis strategies, grouped mismatches."""

from pathlib import Path
import importlib
import sys
import textwrap
import types

import pytest

from rustparity import GenerationError, cases_from_signature, check, scan
from rustparity._stubs import candidate_stubs

st = pytest.importorskip("hypothesis.strategies")


@pytest.fixture
def make_module(tmp_path, monkeypatch):
    """Write a module (and optionally its stub) into a temporary folder and import it."""
    monkeypatch.syspath_prepend(str(tmp_path))
    names = []

    def make(name, source, stub=None, package=False):
        folder = tmp_path / name if package else tmp_path
        folder.mkdir(exist_ok=True)
        py = folder / ("__init__.py" if package else f"{name}.py")
        py.write_text(textwrap.dedent(source))
        if stub is not None:
            (folder / ("__init__.pyi" if package else f"{name}.pyi")).write_text(textwrap.dedent(stub))
        names.append(name)
        importlib.invalidate_caches()
        return importlib.import_module(name)

    yield make
    for name in names:
        sys.modules.pop(name, None)


# --- .pyi stubs --------------------------------------------------------------------------------

def test_hints_come_from_the_stub_next_to_the_module(make_module):
    mod = make_module("m060a", "def add(a, b):\n    return a + b\n", "def add(a: int, b: int) -> int: ...\n")
    cases = list(cases_from_signature(mod.add, 50))
    assert all(isinstance(x, int) for c in cases for x in c.args) and all(len(c.args) == 2 for c in cases)


def test_check_falls_back_to_the_impl_stub_when_ref_has_no_hints(make_module):
    ref = make_module("m060b_ref", "def mean(xs):\n    return sum(xs) / len(xs) if xs else 0.0\n")
    impl = make_module("m060b", "def mean(xs):\n    return sum(xs) / len(xs) if xs else 0.0\n",
                       "def mean(xs: list[float]) -> float: ...\n")
    r = check(ref.mean, impl.mean, n=50, bench=False)
    assert r.ok and r.n_cases == 50
    with pytest.raises(GenerationError, match="without type hints"):
        check(ref.mean, ref.mean, n=5)


def test_stub_features(make_module):
    stub = """
        from __future__ import annotations
        import numpy as np
        import numpy.typing as npt
        from typing import Sequence, Optional
        Vector = list[float]

        def f(a: Vector, b: "Sequence[int]", c: Optional[str], *, k: npt.NDArray[np.float64],
              opt: int = 3, kopt: bool = False) -> float: ...
    """
    mod = make_module("m060c", "def f(a, b, c, *, k, opt=3, kopt=False):\n    return 0.0\n", stub)
    import numpy as np
    for case in cases_from_signature(mod.f, 30):
        a, b, c = case.args
        assert isinstance(a, list) and all(isinstance(x, float) for x in a)
        assert all(isinstance(x, int) for x in b) and (c is None or isinstance(c, str))
        assert set(case.kwargs) == {"k"} and isinstance(case.kwargs["k"], np.ndarray)


def test_stub_for_a_package_and_explicit_stub_path(make_module, tmp_path):
    mod = make_module("m060d", "def g(x):\n    return x\n", "def g(x: str) -> str: ...\n", package=True)
    assert all(isinstance(c.args[0], str) for c in cases_from_signature(mod.g, 10))
    other = tmp_path / "custom.pyi"
    other.write_text("def g(x: bytes) -> bytes: ...\n")
    assert all(isinstance(c.args[0], bytes) for c in cases_from_signature(mod.g, 10, stub=other))
    with pytest.raises(FileNotFoundError):
        list(cases_from_signature(mod.g, 1, stub=tmp_path / "nope.pyi"))


def test_stub_that_does_not_match_the_function_is_rejected(make_module):
    mod = make_module("m060e", "def h(a, b):\n    return a\n", "def h(a: int) -> int: ...\n")
    with pytest.raises(GenerationError, match="declares required parameters"):
        list(cases_from_signature(mod.h, 1))


def test_overload_only_stub_is_reported(make_module):
    stub = """
        from typing import overload
        @overload
        def o(x: int) -> int: ...
        @overload
        def o(x: str) -> str: ...
    """
    mod = make_module("m060f", "def o(x):\n    return x\n", stub)
    with pytest.raises(GenerationError, match="@overload"):
        list(cases_from_signature(mod.o, 1))


def test_bad_annotation_in_the_stub_is_reported(make_module):
    mod = make_module("m060g", "def p(x):\n    return x\n", "def p(x: Undefined[int]) -> int: ...\n")
    with pytest.raises(GenerationError, match="Undefined"):
        list(cases_from_signature(mod.p, 1))


def test_stub_of_a_compiled_extension_module_name(tmp_path, monkeypatch):
    # _core.cpython-312-x86_64-linux-gnu.so -> _core.pyi
    pkg = tmp_path / "pk060"
    pkg.mkdir()
    (pkg / "_core.pyi").write_text("def q(n: int) -> int: ...\n")
    mod = types.ModuleType("pk060._core")
    mod.__file__ = str(pkg / "_core.cpython-312-x86_64-linux-gnu.so")
    monkeypatch.setitem(sys.modules, "pk060._core", mod)

    def q(n):
        return n
    q.__module__ = "pk060._core"
    assert candidate_stubs(q) == [pkg / "_core.pyi"]
    assert all(isinstance(c.args[0], int) for c in cases_from_signature(q, 10))


def test_stub_only_package(tmp_path, monkeypatch):
    (tmp_path / "pk061-stubs").mkdir()
    (tmp_path / "pk061-stubs" / "__init__.pyi").write_text("def r(s: str) -> int: ...\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = types.ModuleType("pk061")
    monkeypatch.setitem(sys.modules, "pk061", mod)

    def r(s):
        return len(s)
    r.__module__ = "pk061"
    assert all(isinstance(c.args[0], str) for c in cases_from_signature(r, 5))


def test_method_in_a_stub_class(make_module):
    src = "class Tok:\n    def count(self, text):\n        return len(text)\n"
    stub = "class Tok:\n    def count(self, text: str) -> int: ...\n"
    mod = make_module("m060h", src, stub)
    cases = list(cases_from_signature(mod.Tok().count, 5))
    assert all(len(c.args) == 1 and isinstance(c.args[0], str) for c in cases)


def test_annotated_python_function_ignores_the_stub(make_module):
    mod = make_module("m060i", "def s(x: int):\n    return x\n", "def s(x: str) -> str: ...\n")
    assert all(isinstance(c.args[0], int) for c in cases_from_signature(mod.s, 10))


def test_scan_uses_stubs_and_says_how_to_fix_a_skip(make_module):
    ref = make_module("m060j_ref", "def a(x):\n    return x\ndef b(x):\n    return x\n")
    impl = make_module("m060j", "def a(x):\n    return x\ndef b(x):\n    return x\n",
                       "def a(x: int) -> int: ...\n")
    rep = scan(ref, impl, n=20, bench=False)
    status = {e.name: e.status for e in rep.entries}
    assert status == {"a": "pass", "b": "skipped"}
    assert ".pyi stub" in next(e.skipped for e in rep.entries if e.name == "b")


# --- Hypothesis strategies ---------------------------------------------------------------------

def test_inputs_can_be_a_strategy_and_are_reproducible():
    def ref(x):
        return x * 2

    r1 = check(ref, ref, inputs=st.integers(), n=40, seed=3, bench=False)
    assert r1.ok and r1.n_cases == 40

    seen = []

    def impl(x):
        seen.append(x)
        return x * 2
    check(ref, impl, inputs=st.integers(), n=40, seed=3, bench=False, check_mutation=False)
    first = list(seen)
    seen.clear()
    check(ref, impl, inputs=st.integers(), n=40, seed=3, bench=False, check_mutation=False)
    assert seen == first


def test_strategies_for_some_parameters_hints_for_the_rest():
    def ref(text: str, count: int, *, flag: bool) -> str:
        return text * (count % 3) if flag else text

    calls = []

    def impl(text, count, *, flag):
        calls.append(text)
        return ref(text, count, flag=flag)

    r = check(ref, impl, strategies={"text": st.sampled_from(["{}", "[]", "1"])}, n=30, bench=False)
    assert r.ok and r.n_cases == 30
    assert set(calls) <= {"{}", "[]", "1"}


def test_strategies_cover_parameters_without_hints_and_optional_ones():
    def ref(a, b=1):
        return a + b

    got = []

    def impl(a, b=1):
        got.append((a, b))
        return a + b

    r = check(ref, impl, strategies={"a": st.integers(0, 5), "b": st.just(10)}, n=20, bench=False)
    assert r.ok and all(b == 10 for _a, b in got)


def test_strategy_failures_are_shrunk():
    def ref(xs):
        return sorted(xs)

    def impl(xs):
        return sorted(xs) if all(x >= 0 for x in xs) else xs

    r = check(ref, impl, inputs=st.lists(st.integers(-50, 50), min_size=3), n=100, bench=False)
    assert not r.ok
    assert len(repr(r.mismatches[0].case)) < 40


def test_strategy_argument_errors():
    def f(x: int) -> int:
        return x
    with pytest.raises(ValueError, match="does not have"):
        check(f, f, strategies={"y": st.integers()})

    def g(z: int) -> int:
        return z
    with pytest.raises(ValueError, match="neither function has"):
        check(f, g, strategies={"y": st.integers()})
    with pytest.raises(TypeError, match="not a Hypothesis strategy"):
        check(f, f, strategies={"x": [1, 2]})
    with pytest.raises(ValueError, match="either"):
        check(f, f, inputs=[1], strategies={"x": st.integers()})


def test_small_strategy_gives_fewer_distinct_values_but_still_n_cases():
    def f(flag, x: int):
        return x if flag else -x
    r = check(f, f, strategies={"flag": st.booleans()}, n=25, bench=False)
    assert r.ok and r.n_cases == 25


# --- grouped mismatches -------------------------------------------------------------------------

def test_different_kinds_of_difference_stay_separate():
    def ref(xs: list[int]) -> list[int]:
        return xs

    def impl(xs: list[int]) -> list[int]:
        if len(xs) > 3:
            return xs[:-1]  # length differs
        return [x + 1 for x in xs]  # values differ

    r = check(ref, impl, n=200, bench=False)
    reasons = sorted(m.detail.splitlines()[0] for m in r.mismatches)
    assert len(r.mismatches) == 2, reasons
    assert any("length" in x for x in reasons) and any("integer mismatch" in x for x in reasons)
    assert sum(m.similar for m in r.mismatches) + 2 <= r.n_mismatches


def test_group_count_in_json_and_markdown():
    def ref(xs: list[float]) -> list[float]:
        return xs

    def impl(xs: list[float]) -> list:
        return [None if x != x else x for x in xs]  # NaN -> None, like orjson's NaN -> null

    r = check(ref, impl, n=300, bench=False)
    assert len(r.mismatches) == 1 and r.mismatches[0].similar >= 1
    assert r.to_dict()["failures"][0]["similar"] == r.mismatches[0].similar
    assert "same kind of difference" in r.to_markdown()


def test_same_exception_mismatches_are_counted_under_one_entry():
    def ref(x: int) -> int:
        if x < 0:
            raise ValueError("neg")
        return x

    def impl(x: int) -> int:
        if x < 0:
            raise KeyError("neg")
        return x

    r = check(ref, impl, n=100, bench=False)
    assert len(r.mismatches) == 1 and r.mismatches[0].kind == "exception"
    # the other inputs with the same exceptions are counted under the listed one
    distinct_failing = {repr(c) for c in cases_from_signature(ref, 100, 0) if c.args[0] < 0}
    # all but the listed input (and its shrunk form, when that input also came up on its own)
    assert len(distinct_failing) - 2 <= r.mismatches[0].similar <= len(distinct_failing) - 1
    assert "more failing inputs with the same result" in str(r)


def test_strategy_inputs_inside_a_hypothesis_test_give_a_clear_error():
    from hypothesis import given, settings

    def f(x):
        return x + 1

    @settings(max_examples=3, database=None)
    @given(st.integers(0, 3))
    def inner(k):
        with pytest.raises(RuntimeError, match="assert_same"):
            check(f, f, inputs=st.integers(), n=10, seed=k, bench=False)
        assert check(f, f, inputs=[k, k + 1], bench=False).ok  # concrete inputs still work there

    inner()


# --- found in the 0.6.0 bug sweep ---------------------------------------------------------------

def test_var_args_function_uses_its_stub(make_module):
    mod = make_module("m060k", "def va(*args, **kwargs):\n    return args\n", "def va(x: int, y: str) -> tuple: ...\n")
    cases = list(cases_from_signature(mod.va, 10))
    assert all(len(c.args) == 2 and isinstance(c.args[0], int) and isinstance(c.args[1], str) for c in cases)


def test_positional_parameter_names_may_differ_from_the_stub(make_module):
    # old-style stubs mark positional-only parameters as __x; generated values go by position
    mod = make_module("m060l", "def pos(x, y, *, k):\n    return x\n",
                      "def pos(__a: int, __b: int, *, k: int) -> int: ...\n")
    assert all(len(c.args) == 2 and set(c.kwargs) == {"k"} for c in cases_from_signature(mod.pos, 5))
    bad = make_module("m060m", "def pos(x, y, *, k):\n    return x\n",
                      "def pos(a: int, b: int, *, other: int) -> int: ...\n")
    with pytest.raises(GenerationError, match="declares required parameters"):
        list(cases_from_signature(bad.pos, 1))


def test_optional_parameter_from_strategies_goes_by_name_without_a_live_signature(make_module):
    mod = make_module("m060n", "def opt(a, b=1, c=2):\n    return (a, b, c)\n",
                      "def opt(a: int, b: int = 1, c: int = 2) -> tuple: ...\n")

    class NoSignature:  # like a compiled function without a text signature
        __module__, __name__, __qualname__ = "m060n", "opt", "opt"

        @property
        def __signature__(self):
            raise ValueError("no signature")

        def __call__(self, *a, **k):
            return mod.opt(*a, **k)

    for case in cases_from_signature(NoSignature(), 5, provided={"c": [99]}):
        assert len(case.args) == 1 and case.kwargs == {"c": 99}
        assert mod.opt(*case.args, **case.kwargs)[2] == 99


def test_strategy_that_produces_nothing_is_a_clear_error():
    with pytest.raises(ValueError, match="produced no values"):
        check(lambda x: x, lambda x: x, inputs=st.integers().filter(lambda v: False), n=5)


def test_log_records_seed_for_strategy_inputs(tmp_path):
    import json

    def ref(x):
        return x

    def impl(x):
        return x + 1 if x > 5 else x
    r = check(ref, impl, inputs=st.integers(0, 100), n=50, seed=7, bench=False, log_dir=tmp_path)
    settings = json.loads(Path(r.log_path).read_text(encoding="utf-8"))["settings"]
    assert settings["inputs_strategy"] is True and settings["seed"] == 7 and settings["n"] == 50


# --- dates and ported result objects (from testing pendulum) ------------------------------------

def test_dates_and_times_are_generated():
    import datetime as dt
    from rustparity import Generator
    g = Generator(3)
    for hint in (dt.date, dt.datetime, dt.time, dt.timedelta):
        values = [g.value(hint) for _ in range(300)]
        assert all(type(v) is hint for v in values)
        assert len({repr(v) for v in values}) > 50
    edges = [g.value(dt.date) for _ in range(2000)]
    assert dt.date.min in edges and dt.date.max in edges and dt.date(2000, 2, 29) in edges


def _python_and_ported_diff():
    from typing import NamedTuple

    class Diff(NamedTuple):  # the reference's result type
        years: int
        seconds: float

    class Ported:  # what a #[pyclass] with #[pyo3(get)] fields looks like from Python
        __slots__ = ("years", "seconds")

        def __init__(self, years, seconds):
            self.years, self.seconds = years, seconds

        def __repr__(self):
            return f"Diff(years={self.years}, seconds={self.seconds})"
    Ported.__name__ = Ported.__qualname__ = "Diff"
    return Diff, Ported


def test_same_named_result_classes_are_compared_field_by_field():
    from rustparity import Tolerance, compare
    Diff, Ported = _python_and_ported_diff()
    assert compare(Diff(3, 1.0), Ported(3, 1.0 + 1e-12)) is None
    d = compare(Diff(3, 1.0), Ported(4, 1.0))
    assert d.path == "$.years" and "integer mismatch" in d.reason
    assert compare(Diff(3, float("nan")), Ported(3, float("nan"))) is None
    assert compare(Diff(3, 1.0), Ported(3, 1.0), Tolerance(strict_types=True)) is not None
    assert compare([Diff(1, 2.0)], [Ported(1, 2.0)]) is None  # inside containers too


def test_ported_object_rules_only_apply_to_the_same_class_name():
    from rustparity import compare
    Diff, Ported = _python_and_ported_diff()
    Ported.__name__ = "Other"
    assert compare(Diff(3, 1.0), Ported(3, 1.0)) is not None

    class A:
        def __init__(self):
            self.x, self.y = 1, 2

    class B:
        def __init__(self):
            self.x = 1
    B.__name__ = "A"
    d = compare(A(), B())
    assert d is not None and "fields differ" in d.reason


def test_ported_object_with_instance_attributes_and_slots():
    from rustparity import compare

    class R:
        def __init__(self, v):
            self.v = v

    class S:
        __slots__ = ("v",)

        def __init__(self, v):
            self.v = v
    S.__name__ = "R"
    assert compare(R([1.0, 2.0]), S([1.0, 2.0])) is None
    assert compare(R([1.0, 2.0]), S([1.0, 3.0])).path == "$.v[1]"


def test_ported_object_getter_returning_its_own_class_does_not_recurse_forever():
    from rustparity import compare

    def make(name):
        class Node:
            __slots__ = ("value",)

            def __init__(self, value):
                self.value = value
        Node.__name__ = name
        return Node
    A, B = make("Node"), make("Node")
    # a getset-like descriptor that builds a new object each time (like a #[getter] returning Self)
    A.again = property(lambda self: A(self.value))
    A.again.__class__  # properties are not fields, so this alone is ignored
    assert compare(A(1), B(1)) is None

    class Getter:  # behaves like PyO3's getset_descriptor
        def __init__(self, cls):
            self.cls = cls

        def __get__(self, obj, owner=None):
            return self if obj is None else self.cls(obj.value)
    Getter.__name__ = "getset_descriptor"
    A.again, B.again = Getter(A), Getter(B)
    d = compare(A(1), B(1))
    assert d is not None and "nested too deeply" in d.reason


def test_union_skips_members_without_a_generator():
    # orjson.loads is typed `bytes | bytearray | memoryview | str` in its stub
    from typing import Optional, Union
    from rustparity import Generator
    g = Generator(0)
    kinds = {type(g.value(Union[bytes, bytearray, memoryview, str])).__name__ for _ in range(300)}
    assert kinds == {"bytes", "bytearray", "str"}
    assert all(g.value(Optional[memoryview]) is None for _ in range(20))
    with pytest.raises(GenerationError, match="any member"):
        g.value(Union[memoryview, object])


def test_stub_imports_only_what_the_annotations_need(make_module, tmp_path):
    (tmp_path / "m060_heavy.py").write_text("import sys\nsys.modules['m060_heavy_ran'] = True\nX = int\n")
    stub = ("import m060_heavy\nfrom m060_heavy import X\nimport json as _json\n"
            "def f(a: int) -> int: ...\ndef g(a: X) -> int: ...\n")
    mod = make_module("m060o", "def f(a):\n    return a\ndef g(a):\n    return a\n", stub)
    list(cases_from_signature(mod.f, 3))
    assert "m060_heavy_ran" not in sys.modules  # not needed for f's annotations
    assert all(isinstance(c.args[0], int) for c in cases_from_signature(mod.g, 3))
    assert "m060_heavy_ran" in sys.modules
    sys.modules.pop("m060_heavy_ran"), sys.modules.pop("m060_heavy")


def test_strategies_may_use_the_implementations_parameter_names():
    # tomllib.loads(s) vs rtoml.loads(toml), json.loads(s) vs jiter.from_json(json_data)
    def ref(s: str) -> int:
        return len(s)

    def impl(toml):
        return len(toml)

    r = check(ref, impl, strategies={"toml": st.text(max_size=5)}, n=20, bench=False)
    assert r.ok and r.n_cases == 20


def test_text_results_are_grouped_by_how_they_differ():
    # one entry per kind of text change (from testing markdown-it-pyrs and orjson)
    def ref(xs: list[int]) -> str:
        return "<p>" + ",".join(map(str, xs)) + "</p>"

    def impl(xs: list[int]) -> str:
        out = ref(xs)
        if len(xs) > 3:
            return out + "\n"  # a missing/extra final newline
        if len(xs) == 2:
            return out.replace("<p>", "<P>")  # a different change
        return out

    r = check(ref, impl, n=300, bench=False)
    assert len(r.mismatches) == 2, [m.detail for m in r.mismatches]
    assert all(m.similar > 0 for m in r.mismatches)

    def fmt(x: float) -> str:
        return repr(x)

    def fmt2(x: float) -> str:
        return f"{x:.17g}" if x == x and abs(x) != float("inf") else repr(x)
    r = check(fmt, fmt2, n=300, bench=False)  # numbers written differently: one entry
    assert len(r.mismatches) <= 1


def test_shrinking_keeps_the_length_of_tuples():
    # from testing rustworkx: edges (a, b, w) were shrunk to (), which fails for another reason
    def ref(edges):
        return sum(w for _a, _b, w in edges)

    def impl(edges):
        return sum(w for _a, _b, w in edges if w < 50)

    r = check(ref, impl, inputs=[([(1, 2, 3), (4, 5, 60), (7, 8, 9)],)], bench=False)
    small = r.mismatches[0].case.args[0]
    assert all(len(e) == 3 for e in small) and len(small) == 1


def test_ported_objects_with_only_private_state_are_compared_by_repr():
    # from testing whenever: Python and Rust TimeDelta keep their state private
    from rustparity import Tolerance, compare

    def make(name):
        class Delta:
            __slots__ = ("_secs",)

            def __init__(self, secs):
                self._secs = secs

            def __eq__(self, other):
                return isinstance(other, Delta) and other._secs == self._secs

            __hash__ = None

            def __repr__(self):
                return f"Delta({self._secs}s)"
        Delta.__name__ = name
        return Delta

    Py, Rs = make("Delta"), make("Delta")
    assert compare(Py(5), Rs(5)) is None
    d = compare(Py(5), Rs(6))
    assert d is not None and "compared by repr" in d.reason
    assert compare(Py(5), Rs(5), Tolerance(strict_types=True)) is not None

    class Opaque:  # default repr: nothing to compare, still different
        pass
    Other = type("Opaque", (), {})
    assert compare(Opaque(), Other()) is not None


def test_decimal_and_fraction_are_compared_exactly_and_generated():
    # going through float called 1.00000001 and 1.00000002 equal, and every Decimal beyond the
    # float range infinite (a rust_decimal port's rounding bug would have passed)
    from decimal import Decimal as D
    from fractions import Fraction as F
    from rustparity import Generator, Tolerance, compare

    assert compare(D("1.00000001"), D("1.00000002")).reason == "exact number mismatch"
    assert compare(D("1e400"), D("2e400")) is not None
    assert compare(F(1, 3), F(333333333, 10**9)) is not None
    assert compare(D("1.0"), D("1.00")) is None and compare(D("0.5"), F(1, 2)) is None
    assert compare(D(3), 3) is None and compare(F(4, 2), 2) is None
    assert compare(D("NaN"), D("NaN")) is None
    assert compare(D("NaN"), D("NaN"), Tolerance(equal_nan=False)) is not None
    assert compare(D("-0"), D("0")) is None
    assert compare(D("-0"), D("0"), Tolerance(strict_types=True)).reason == "signed zero mismatch"
    assert compare(D("0.1"), 0.1) is None  # against a float the tolerance still applies

    g = Generator(1)
    ds = [g.value(D) for _ in range(300)]
    fs = [g.value(F) for _ in range(300)]
    assert all(type(x) is D for x in ds) and len(set(map(str, ds))) > 100 and any(x.is_nan() for x in ds)
    assert all(type(x) is F for x in fs) and len(set(fs)) > 100

    def round2(x: D) -> D:
        return x.quantize(D("0.01")) if x.is_finite() and abs(x) < D("1e20") else x

    def round2_float(x: D) -> D:  # a port that goes through float
        return D(round(float(x), 2)) if x.is_finite() and abs(x) < D("1e20") else x

    assert check(round2, round2, n=200, bench=False).ok
    assert not check(round2, round2_float, n=200, bench=False).ok


def test_similar_counts_keep_going_once_the_list_is_full():
    def ref(x):
        if x >= 100:
            raise ValueError("v")
        return x

    def impl(x):
        if x >= 100:
            raise KeyError("k")  # the same pair of exceptions for every x >= 100
        raise RuntimeError(f"distinct {x}")  # below 100: a different message every time

    r = check(ref, impl, inputs=[100, 1, 2, 3, 4, 5] + list(range(101, 140)), bench=False, shrink=False)
    assert r.mismatches[0].kind == "exception" and r.mismatches[0].similar == 39


def test_listed_plus_similar_never_exceeds_the_failures():
    import random as _random
    rng = _random.Random(3)
    for trial in range(40):
        a, b, c = rng.randint(2, 9), rng.randint(2, 9), rng.randint(0, 2)

        def ref(xs: list[int]) -> int:
            return sum(xs)

        def impl(xs: list[int], a=a, b=b, c=c) -> int:
            if len(xs) % a == 0 and xs:
                raise [ValueError, KeyError, ZeroDivisionError][c]("x")
            return sum(xs) + (len(xs) % b == 1)

        for shrink in (True, False):
            r = check(ref, impl, n=120, seed=trial, bench=False, shrink=shrink)
            assert len(r.mismatches) + sum(m.similar for m in r.mismatches) <= r.n_mismatches


def test_a_named_stub_that_does_not_parse_is_an_error(tmp_path):
    from rustparity._stubs import StubError, stub_params

    bad = tmp_path / "bad.pyi"
    bad.write_text("def broken(:\n")

    def broken(x):
        return x

    with pytest.raises(StubError, match="cannot read the stub"):
        stub_params(broken, bad)
