"""0.7.0: the deep search (search_time= / --time)."""

import gc
import collections
import dataclasses
import enum
import json
import random
import sys
import time
import typing

import numpy as np
import pytest

from rustparity import Case, GenConfig, Generator, check, check_class, scan
from rustparity._search import Coverage, Mutator, constants, infer, outcome
from rustparity.cli import main
from rustparity.generate import fingerprint

FOUND = dict(search_time=60, max_reported=1, bench=False)  # ends as soon as the failure is found


def deep(xs: list[int]) -> int:
    if len(xs) > 40:
        if xs[0] == 7:
            return 1
    return 0


def magic(x: int, y: int) -> int:
    if x == 123456:
        if y == x + 1:
            return 5
        return 1
    return 0


def nested(s: str) -> int:
    depth = most = 0
    for ch in s:
        if ch == "(":
            depth += 1
            most = max(most, depth)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced")
    if depth:
        raise ValueError("unbalanced")
    return most


@pytest.mark.parametrize("ref, impl, small", [
    (deep, lambda xs: 0, None),
    (magic, lambda x, y: 1 if x == 123456 else 0, Case((123456, 123457))),
    (nested, lambda s: min(nested(s), 2), Case(("((()))",))),
])
def test_finds_what_random_inputs_miss(ref, impl, small):
    assert check(ref, impl, n=1000, bench=False).ok
    report = check(ref, impl, **FOUND)
    assert not report.ok
    assert report.search_seconds < 60 and report.search_cases > 0
    if small is not None:
        assert repr(report.mismatches[0].case) == repr(small)


def test_equal_arguments_are_tried():
    def same(a: list[int], b: list[int]) -> bool:
        return a == b
    assert not check(same, lambda a, b: len(a) < 4 and a == b, **FOUND).ok


def test_without_it_nothing_changes():
    a, b = check(magic, magic, bench=False), check(magic, magic, bench=False, search_time=0)
    assert str(a) == str(b) and a.search_seconds is None and a.to_dict()["search"] is None
    seen = []

    def spy(xs: list[int]) -> int:
        seen.append(repr(xs))
        return 0
    check(spy, lambda xs: 0, n=50, bench=False)
    plain, seen[:] = list(seen), []
    check(spy, lambda xs: 0, n=50, bench=False, search_time=0.05)
    assert seen[:50] == plain  # the usual cases come first, unchanged


def test_time_is_kept_and_reported():
    start = time.monotonic()
    report = check(magic, magic, search_time=0.5)
    assert 0.4 < time.monotonic() - start < 10
    assert report.ok and report.n_cases == 200 + report.search_cases
    assert report.n_timed == 200
    assert check(magic, magic, n=3, search_time=1).n_timed == check(magic, magic, n=0, search_time=1).n_timed == 20
    assert "deep search:" in str(report) and "deep search:" in report.to_markdown()
    found = json.loads(report.to_json())["search"]
    assert found["cases"] == report.search_cases and found["stopped_early"] is None


def test_stops_when_no_inputs_are_left():
    def flip(b: bool) -> bool:
        return not b
    report = check(flip, flip, search_time=60, bench=False)
    assert report.search_seconds < 30 and "no inputs left" in str(report)
    assert not report.warnings


def test_starts_from_given_inputs():
    report = check(json.loads, lambda s: json.loads(s) if s != "[]" else {}, ['{"a": 1}', "[1]"], **FOUND)
    assert report.mismatches[0].case.args == ("[]",)
    assert check(magic, magic, [], search_time=60).search_cases == 0  # nothing to start from


def test_hypothesis_strategies_stay_in_charge():
    st = pytest.importorskip("hypothesis").strategies
    seen = []

    def spy(x):
        seen.append(x)
        return 0
    check(spy, lambda x: 0, st.integers(10, 10**6).map(lambda v: v * 2), n=20, search_time=3, bench=False)
    assert len(seen) > 20 and all(v % 2 == 0 and v >= 20 for v in seen)

    def two(a, b: int):
        return 0
    pairs = []
    check(lambda a, b: pairs.append((a, b)), lambda a, b: None, n=20, bench=False, search_time=3,
          strategies={"a": st.sampled_from("xyz"), "b": st.integers(0, 10**6)})
    assert len(pairs) > 20 and {a for a, _ in pairs} == set("xyz")


def test_no_hints_is_still_an_error():
    from rustparity.generate import GenerationError
    with pytest.raises(GenerationError):
        check(lambda x: x, lambda x: x, search_time=1)

    def f(cb: typing.Callable) -> int:
        return 0
    with pytest.raises(GenerationError):
        check(f, f, n=0, search_time=1)


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "5", True, None])
def test_bad_times(bad):
    for run in (lambda: check(magic, magic, search_time=bad), lambda: scan("math", "math", search_time=bad),
                lambda: check_class(Stack, Stack, search_time=bad)):
        with pytest.raises((TypeError, ValueError), match="search_time"):
            run()


class Stack:
    def __init__(self) -> None:
        self.items: list = []

    def push(self, x: int) -> int:
        self.items.append(x)
        return len(self.items)

    def pop(self) -> int:
        return self.items.pop()


class Stack33(Stack):  # wrong once it holds 33
    def push(self, x: int) -> int:
        self.items.append(x)
        return min(len(self.items), 32)


def test_class_sequences_get_longer():
    assert check_class(Stack, Stack33, bench=False).ok
    report = check_class(Stack, Stack33, **FOUND)
    assert not report.ok and "deep search" in str(report)
    assert check_class(Stack, Stack, search_time=0.3).n_timed == 100


def test_scan_shares_the_time(tmp_path):
    (tmp_path / "shared_ref.py").write_text(
        "def a(x: int) -> int: return x\ndef b(x): return x\ndef c(s: str) -> str: return s\n")
    path = str(tmp_path / "shared_ref.py")
    start = time.monotonic()
    report = scan(path, path, search_time=1, bench=False, overrides={"c": {"search_time": 0}})
    assert time.monotonic() - start < 10
    by_name = {e.name: e for e in report.entries}
    assert by_name["a"].report.search_cases and by_name["b"].skipped and by_name["c"].report.search_seconds is None
    assert "deep search: 1 functions" in str(report) and "deep search" in report.to_markdown()


def test_command_line(tmp_path, capsys):
    (tmp_path / "cli_ref.py").write_text(
        "def f(x: int) -> int:\n    return 1 if x == 987654 else 0\ndef g(x: int) -> int:\n    return 0\n"
        "class C:\n    def f(self, x: int) -> int:\n        return f(x)\n"
        "class D:\n    def f(self, x: int) -> int:\n        return 0\n")
    path = str(tmp_path / "cli_ref.py")
    assert main([f"{path}:f", f"{path}:g", "--no-bench"]) == 0
    assert main([f"{path}:f", f"{path}:g", "--no-bench", "--time", "60", "--max-reported", "1"]) == 1
    assert "input (987654,)" in capsys.readouterr().out
    assert main(["class", f"{path}:C", f"{path}:D", "--no-bench", "--time", "60", "--max-reported", "1"]) == 1
    assert main(["scan", path, path, "--no-bench", "--time", "0.2"]) == 0
    assert main([f"{path}:f", f"{path}:g", "--time", "-3"]) == 2
    assert "search_time" in capsys.readouterr().err


def test_max_reported_option(tmp_path, capsys):
    (tmp_path / "cli_max.py").write_text("def f(s: str) -> str:\n    return s\ndef g(s: str) -> str:\n    return s + s[:1] + '!'\n")
    path = str(tmp_path / "cli_max.py")
    for wanted in (1, 3):
        assert main([f"{path}:f", f"{path}:g", "--no-bench", "--no-group", "--no-shrink", "--max-reported", str(wanted), "--time", "30"]) == 1
        out = capsys.readouterr().out
        assert out.count("- input") == wanted and "stopped early" in out
    assert main([f"{path}:f", f"{path}:g", "--max-reported", "-1"]) == 2


def test_coverage_leaves_nothing_behind():
    before = sys.gettrace()
    with pytest.raises(KeyboardInterrupt):
        def stop(x: int) -> int:
            raise KeyboardInterrupt
        check(stop, stop, search_time=1)
    assert sys.gettrace() is before
    if sys.version_info >= (3, 12):
        assert "rustparity" not in (sys.monitoring.get_tool(3), sys.monitoring.get_tool(4))
    with Coverage() as outer, Coverage() as inner:  # a check inside a checked function
        outer.resume()
        magic(1, 2)
        outer.pause()
    assert outer.found and inner is not outer


def test_constants():
    LIMIT = 77  # noqa: N806, F841 - a local name, not a constant of `f`

    def f(x):
        "not this"
        return x in (5, "ab", b"cd") or x == 2.5 or helper(x) or x == 300
    found = constants([f])
    assert {5, 300, 41} <= set(found[int]) and 2.5 in found[float]
    assert "ab" in found[str] and "not this" not in found[str] and found[bytes] == [b"cd"]


TABLE = {"key": 41}


def helper(x):
    return TABLE.get(x)


def test_outcome():
    assert outcome(True, 3) != outcome(True, 4) and outcome(True, 10**6) == outcome(True, 10**6 + 1)
    assert outcome(False, ValueError("a")) == outcome(False, ValueError("b"))
    for value in (None, np.zeros((2, 2)), np.float64(1), [], [[1]], (1, "a"), {"a": 1}, object(), np.array(1), 1j):
        hash(outcome(True, value))


class Color(enum.Enum):
    RED = 1
    BLUE = 2


@dataclasses.dataclass
class Point:
    x: int
    tags: list[str]
    extra: dataclasses.InitVar[int] = 0


class Row(typing.NamedTuple):
    name: str
    value: float


class Options(typing.TypedDict, total=False):
    depth: int
    sep: str


HINTS = [int, float, bool, str, bytes, bytearray, complex, None, list[int], list[list[int]], set[int], frozenset[str],
         tuple[int, str], tuple[float, ...], dict[str, int], dict[int, list[str]], typing.Optional[str],
         typing.Union[int, str, list[int]], typing.Literal["a", 1, None], Color, Point, Row, Options,
         collections.deque[int], collections.OrderedDict[str, int], collections.defaultdict[str, list],
         collections.Counter[str], np.ndarray, np.ndarray[typing.Any, np.dtype[np.uint8]],
         np.ndarray[tuple[int, int], np.dtype[np.float32]], typing.Sequence[int], range, list, dict, tuple]


@pytest.mark.parametrize("hint", HINTS, ids=str)
def test_changes_keep_the_type(hint):
    config = GenConfig(int_range=(-50, 1000), special_floats=False, max_len=8)
    gen = Generator(1, config)
    mutator = Mutator(gen, constants([helper, test_constants]))

    def ok(v, model):
        assert type(v) is type(model) or typing.get_origin(hint) in (typing.Union, typing.Literal), (v, model)
        if isinstance(v, bool):
            return
        if isinstance(v, int):
            assert -50 <= v <= 1000
        elif isinstance(v, float):
            assert v == v and abs(v) <= 1e6 and repr(v) != "-0.0"
        elif isinstance(v, (str, bytes, bytearray)):
            assert len(v) <= 8 + 8  # a kept value is never cut
        elif isinstance(v, collections.Counter):
            assert all(1 <= c <= 20 for c in v.values())
        elif isinstance(v, (list, tuple, set)):
            for item in v:
                if not isinstance(item, (str, float)):
                    ok(item, item)
    for _ in range(30):
        value = gen.value(hint)
        for _ in range(40):
            before = fingerprint(value)
            new = mutator.value(value, hint)
            assert fingerprint(value) == before  # the old input is left alone
            ok(new, value)
            value = new


def test_no_object_twice():
    """[a, a] with one object twice would show both changes when a function changes the first."""
    gen = Generator(0, GenConfig(max_len=6))
    mutator = Mutator(gen, constants([]))
    value = [[1], [2]]
    for _ in range(3000):
        value = mutator.value(value, list[list[int]]) or [[1], [2]]
        assert len({id(x) for x in value}) == len(value)


def test_infer():
    assert infer([1, 2]) == list[int] and infer((1, "a")) == tuple[int, str] and infer({"a": 1.0}) == dict[str, float]
    assert infer(Color.RED) is Color and infer(None) is type(None)
    for odd in (object(), [], [object()], Point(1, []), ()):
        infer(odd)


def test_given_arrays_keep_dtype_and_dimensions():
    seen = set()

    def ref(a, b, c):
        seen.add((a.dtype, a.ndim, b.dtype, b.ndim, c.dtype))
        return a.sum()
    first = (np.ones((2, 3), np.int16), np.float32([1, 2]), np.array(["x"]))
    assert check(ref, lambda a, b, c: a.sum(), [first], search_time=2, bench=False).search_cases > 20
    assert seen == {(np.dtype("i2"), 2, np.dtype("f4"), 1, np.dtype("<U1"))}
    assert infer(np.array(1.5)) == np.ndarray[tuple[()], np.dtype[np.float64]]


def test_slow_functions_do_not_run_away():
    """2**n steps: fine for the usual 16 elements, endless for 64."""
    def subsets(xs: list[int]) -> int:
        return sum(1 for _ in range(2 ** len(xs)))
    start = time.monotonic()
    assert check(subsets, subsets, n=20, search_time=1, bench=False).ok
    assert time.monotonic() - start < 30


def test_same_seed_same_search():
    def run(seed):
        seen = []

        def spy(xs: list[int], s: str) -> int:
            seen.append((tuple(xs), s))
            return len(xs)
        check(spy, lambda xs, s: len(xs), n=5, seed=seed, search_time=0.3, bench=False)
        return seen
    gc.collect()
    gc.disable()  # a finalizer of an earlier test's object is Python code too: it would count as new code
    try:
        a, b, c = run(1), run(1), run(2)
    finally:
        gc.enable()
    k = min(len(a), len(b), 100)
    assert a[:k] == b[:k] and a[5:k] != c[5:k]


def test_random_module_is_untouched():
    random.seed(5)
    want = random.random()
    random.seed(5)
    check(magic, magic, search_time=0.1, bench=False)
    assert random.random() == want


def test_messages_that_quote_the_input_are_one_failure():
    def ref(s: str, n: int) -> int:
        return 0

    def impl(s, n):
        if len(s) > 12:
            raise KeyError(f"too long at {n}")
        if s:
            raise ValueError(f"cannot parse {s!r} at {n}")
        return 0
    report = check(ref, impl, bench=False, shrink=False)
    assert len(report.mismatches) == 2 and report.n_mismatches > 100
    assert sum(m.similar + 1 for m in report.mismatches) == report.n_mismatches
    assert len(check(ref, impl, bench=False, shrink=False, group_mismatches=False).mismatches) == 5

    class Ref:
        def f(self, s: str) -> int:
            return 0

    class Impl(Ref):
        def f(self, s):
            raise ValueError(f"bad: {s!r}")
    assert len(check_class(Ref, Impl, bench=False, shrink=False).mismatches) == 1


def test_different_messages_stay_apart():
    def impl(kind: str) -> int:
        raise KeyError("host" if len(kind) % 2 else "port")
    assert len(check(lambda kind: 0, impl, ["a", "bb", "ccc"], bench=False, shrink=False).mismatches) == 2


@dataclasses.dataclass
class Tree:
    value: int
    children: list["Tree"]


def test_nested_inputs_do_not_grow_without_end():
    from rustparity._search import _size
    sizes, depths = [], []

    def depth(t):
        return 1 + max(map(depth, t.children), default=0)

    def ref(t: Tree) -> int:
        sizes.append(_size(t))
        depths.append(depth(t))
        return min(depths[-1], 40)
    start = time.monotonic()
    assert check(ref, lambda t: min(depth(t), 40), search_time=3, bench=False).ok
    assert max(sizes) <= 4000 and max(depths) > 3 and time.monotonic() - start < 20
    assert _size([1, [2, 3]]) == 5 and _size({"a": (1,)}) == 4 and _size([0] * 100, 10) == 10
    loop: list = []
    loop.append(loop)
    assert _size(loop) == float("inf")


def test_type_variables_stay_the_same_type():
    seen = set()

    def ref(a: typing.AnyStr, b: list[typing.AnyStr]) -> int:
        seen.add((type(a), *{type(x) for x in b}))
        return len(a) * len(b)
    assert check(ref, lambda a, b: len(a) * len(b), search_time=1, bench=False).ok
    assert seen == {(str,), (bytes,), (str, str), (bytes, bytes)}


def test_odd_objects_in_the_module_do_not_stop_the_search():
    class Odd:
        def __getattr__(self, name):
            raise RuntimeError(name)

    class Ref:
        odd = Odd()

        def f(self, x: int) -> int:
            return x
    assert check_class(Ref, Ref, search_time=0.1).ok


def test_warning_about_few_values_counts_values_not_shares():
    def parse(s: str) -> int:
        if s[:1] != "a":
            raise ValueError
        return len(s)
    assert "rests on few" in str(check(parse, parse, bench=False))
    report = check(parse, parse, search_time=3, bench=False)
    assert report.n_cases - report.n_both_raised > 20 and not report.warnings


def test_star_args_are_not_a_reason_to_call_without_arguments():
    from rustparity.generate import GenerationError

    class Ref:
        def f(self, x):
            return x

    class Impl:
        def f(self, *args):
            return args[0]
    with pytest.raises(GenerationError, match="without type hints"):
        check(lambda x: x, lambda *args: args[0])
    assert "methods skipped" in str(check_class(Ref, Impl))
    assert check(type("NoSignature", (), {"__call__": lambda self: 3, "__signature__": 5})(), lambda: 3).ok


def test_a_noisy_failure_does_not_hide_a_rare_one():
    """The first bug gives a new text difference for every input, and all shrink to a few inputs."""
    def ref(s: str) -> str:
        if s.startswith("zz") and s.endswith("yy"):
            return ""
        return s

    def impl(s):
        if s.startswith("zz") and s.endswith("yy"):
            raise OverflowError
        return "?" if s else ""
    report = check(ref, impl, search_time=8, bench=False)
    rare = [m for m in report.mismatches if m.kind == "raised_only_in_impl"]
    assert len(rare) == 1 and rare[0].case.args == ("zzyy",), str(report)
    assert len(report.mismatches) == 5 and report.search_seconds > 7
    assert sum(m.kind == "value" for m in report.mismatches) == 4
    plain = check(ref, impl, bench=False)  # without a search, the first ones found
    assert [m.kind for m in plain.mismatches] == ["value"] * 5
