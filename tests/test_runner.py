from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pytest

from rustparity import Case, GenConfig, Generator, Tolerance, assert_parity, assert_same, cases_from_signature, check, shrink_case
from rustparity.cli import main


def ref_sum(xs: List[float]) -> float:
    total = 0.0
    for x in xs:
        total += x
    return total


def impl_sum(xs: List[float]) -> float:
    return float(np.sum(np.asarray(xs, dtype=float))) if xs else 0.0


def buggy_mean(xs: List[float]) -> float:
    return sum(xs) / max(len(xs) - 1, 1)  # off-by-one


def test_pass_with_generated_inputs():
    r = check(ref_sum, impl_sum, n=300, rtol=1e-6, atol=1e-6)
    assert r.ok, str(r)
    assert r.n_cases == 300 and r.speedup is not None


def test_detects_bug():
    def ref_mean(xs: List[float]) -> float:
        return sum(xs) / len(xs)
    r = check(ref_mean, buggy_mean, n=100)
    assert not r.ok and r.mismatches
    assert "FAIL" in str(r)
    with pytest.raises(AssertionError):
        r.assert_ok()


def test_exception_handling():
    def a(x: int) -> int:
        if x < 0:
            raise ValueError("neg")
        return x

    def b(x: int) -> int:
        if x < 0:
            raise OverflowError("neg")
        return x

    def c(x: int) -> int:
        return x

    assert not check(a, b, inputs=[-1, 2]).ok
    assert check(a, b, inputs=[-1, 2], exceptions="any").ok
    r = check(a, c, inputs=[-1])
    assert r.mismatches[0].kind == "raised_only_in_ref"


def test_inputs_forms_and_kwargs():
    def f(a, b=1):
        return a * b
    assert check(f, f, inputs=[3, (2, 5), Case((2,), {"b": 7})], bench=False).n_cases == 3


def test_mutation_isolated():
    def mutates(xs: List[int]) -> int:
        xs.append(1)
        return len(xs)
    assert check(mutates, mutates, inputs=[([1, 2],)], bench=False).ok


def test_generator_types_and_determinism():
    def f(a: int, b: Optional[str], c: Tuple[int, float], d: Dict[str, List[bool]], e: np.ndarray) -> None: ...
    c1 = list(cases_from_signature(f, 50, seed=7))
    c2 = list(cases_from_signature(f, 50, seed=7))
    assert repr(c1) == repr(c2)
    assert all(isinstance(c.args[4], np.ndarray) for c in c1)


def test_generator_typed_array():
    import numpy.typing as npt
    def f(x: npt.NDArray[np.int32]) -> None: ...
    arrs = [c.args[0] for c in cases_from_signature(f, 20)]
    assert all(a.dtype == np.int32 for a in arrs)


@pytest.mark.parametrize("hint, result_type", [
    (set, set), (set[int], set), (Set[int], set),
    (frozenset, frozenset), (frozenset[int], frozenset), (FrozenSet[int], frozenset),
])
def test_generator_sets_are_bounded_and_deterministic(hint, result_type):
    cfg = GenConfig(max_len=4, edge_prob=0)
    left = Generator(seed=17, config=cfg)
    right = Generator(seed=17, config=cfg)
    values = [left.value(hint) for _ in range(20)]
    assert values == [right.value(hint) for _ in values]
    assert any(values)
    assert all(type(value) is result_type and len(value) <= 4 for value in values)
    assert all(isinstance(item, int) for value in values for item in value)
    assert Generator(config=GenConfig(edge_prob=1)).value(hint) == result_type()


def test_set_type_hint_from_signature():
    def takes_strings(items: frozenset[str]) -> None: ...
    cases = list(cases_from_signature(takes_strings, 20, seed=2))
    assert any(case.args[0] for case in cases)
    assert all(isinstance(case.args[0], frozenset) for case in cases)
    assert all(isinstance(item, str) for case in cases for item in case.args[0])


@dataclass
class ExampleRecord:
    count: int
    ratio: "float"
    tags: list[str] = field(kw_only=True)
    computed: int = field(init=False)

    def __post_init__(self):
        self.computed = len(self.tags)


def test_generator_builds_dataclass_from_a_parameter_hint():
    def accepts_record(record: ExampleRecord) -> None: ...

    first = list(cases_from_signature(accepts_record, 20, seed=1))
    second = list(cases_from_signature(accepts_record, 20, seed=1))
    assert repr(first) == repr(second)
    for case in first:
        record = case.args[0]
        assert isinstance(record, ExampleRecord)
        assert isinstance(record.count, int)
        assert isinstance(record.ratio, float)
        assert isinstance(record.tags, list)
        assert all(isinstance(tag, str) for tag in record.tags)
        assert record.computed == len(record.tags)


def test_missing_hints_error():
    def f(x): ...
    with pytest.raises(TypeError, match="without type hints"):
        list(cases_from_signature(f, 1))
    with pytest.raises(TypeError):
        Generator().value(object)


def test_assert_parity():
    assert_parity(ref_sum, impl_sum, inputs=[([1.0, 2.0],)])


def test_cli(tmp_path, capsys):
    mod = tmp_path / "m.py"
    mod.write_text(
        "from typing import List\n"
        "def ref(x: List[int]) -> int: return sum(x)\n"
        "def good(x: List[int]) -> int: return sum(sorted(x))\n"
        "def bad(x: List[int]) -> int: return sum(x) + (1 if len(x) > 3 else 0)\n"
    )
    assert main([f"{mod}:ref", f"{mod}:good", "-n", "50"]) == 0
    assert main([f"{mod}:ref", f"{mod}:bad", "-n", "50", "--no-bench"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_mismatches_deduplicated():
    def a(x: int) -> int:
        return 0
    def b(x: int) -> int:
        return 1
    r = check(a, b, inputs=[1, 1, 1, 2], bench=False, shrink=False, group_mismatches=False)
    assert r.n_mismatches == 4 and len(r.mismatches) == 2
    r = check(a, b, inputs=[1, 1, 1, 2], bench=False, shrink=False)  # same difference: grouped
    assert r.n_mismatches == 4 and len(r.mismatches) == 1 and r.mismatches[0].similar == 1
    r = check(a, b, inputs=[1, 1, 1, 2], bench=False)  # both shrink to (0), shown once
    assert r.n_mismatches == 4 and len(r.mismatches) == 1 and r.mismatches[0].case.args == (0,)


def test_shrinks_to_minimal_input():
    def ref(xs: List[int]) -> int:
        return sum(xs)
    def impl(xs: List[int]) -> int:  # wrong whenever a negative number is present
        return sum(abs(x) for x in xs)
    r = check(ref, impl, n=200, bench=False)
    m = r.mismatches[0]
    assert m.original is not None
    assert m.case.args == ([-1],)
    assert "shrunk from" in str(r)


def test_shrink_disabled():
    def ref(xs: List[int]) -> int:
        return len(xs)
    def impl(xs: List[int]) -> int:
        return min(len(xs), 3)
    r = check(ref, impl, inputs=[([1, 2, 3, 4, 5, 6],)], shrink=False, bench=False)
    assert r.mismatches[0].original is None
    r2 = check(ref, impl, inputs=[([1, 2, 3, 4, 5, 6],)], bench=False)
    assert r2.mismatches[0].case.args == ([0, 0, 0, 0],)


def test_shrink_case_respects_predicate():
    c = shrink_case(Case(([5, 9, 2],)), lambda c: 9 in c.args[0])
    assert c.args == ([9],)


def test_assert_same():
    assert_same(ref_sum, impl_sum, [1.0, 2.0])
    assert_same(ref_sum, impl_sum, [0.1] * 10, tolerance=Tolerance(rtol=1e-9))
    with pytest.raises(AssertionError, match="value"):
        assert_same(ref_sum, lambda xs: 0.0, [1.0])


def test_with_hypothesis():
    hyp = pytest.importorskip("hypothesis")
    st = pytest.importorskip("hypothesis.strategies")

    @hyp.settings(max_examples=100, database=None)
    @hyp.given(st.lists(st.floats(-1e6, 1e6)))
    def prop(xs):
        assert_same(ref_sum, impl_sum, xs, tolerance=Tolerance(rtol=1e-6, atol=1e-6))

    prop()

    @hyp.settings(max_examples=100, database=None)
    @hyp.given(st.lists(st.integers()))
    def bad(xs):
        assert_same(lambda v: sum(v), lambda v: sum(abs(x) for x in v), xs)

    with pytest.raises(AssertionError):
        bad()


def test_report_formats(tmp_path):
    import json
    def ref(xs: List[int]) -> int:
        return sum(xs)
    def impl(xs: List[int]) -> int:
        return sum(abs(x) for x in xs)
    r = check(ref, impl, n=50)
    d = json.loads(r.to_json())
    assert d["ok"] is False and d["failures"][0]["input"] == "([-1],)"
    md = r.to_markdown()
    assert md.startswith("### ❌") and "| cases |" in md and "<details>" in md
    ok = check(ref, ref, n=20)
    assert ok.to_markdown().startswith("### ✅") and "x**" in ok.to_markdown()


def test_cli_formats_and_github_summary(tmp_path, monkeypatch, capsys):
    import json
    mod = tmp_path / "m.py"
    mod.write_text("from typing import List\n"
                   "def ref(x: List[int]) -> int: return sum(x)\n"
                   "def good(x: List[int]) -> int: return sum(sorted(x))\n")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    out = tmp_path / "r.json"
    assert main([f"{mod}:ref", f"{mod}:good", "-n", "20", "--format", "json", "-o", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is True
    assert json.loads(capsys.readouterr().out)["cases"] == 20
    assert summary.read_text(encoding="utf-8").startswith("### ✅")


@dataclass
class _Loop:
    child: "_Loop"


@dataclass
class _Unresolvable:
    x: "DoesNotExist"  # noqa: F821


def test_dataclass_edge_cases_raise_generation_error():
    from rustparity import GenerationError, scan
    import types
    with pytest.raises(GenerationError, match="nested more than"):
        Generator(1).value(_Loop)
    with pytest.raises(GenerationError, match="cannot resolve"):
        Generator(1).value(_Unresolvable)
    ref, impl = types.ModuleType("dc_ref"), types.ModuleType("dc_impl")
    def f(x: _Loop) -> int: return 1
    f.__module__ = "dc_ref"
    ref.f, impl.f = f, f
    r = scan(ref, impl, bench=False)  # skipped, not a crash
    assert r.entries[0].status == "skipped" and r.ok


def test_shrinks_sets_and_dataclasses():
    def ref(xs: Set[int]) -> int:
        return sum(xs)
    def impl(xs: Set[int]) -> int:
        return sum(x for x in xs if x >= 0)
    m = check(ref, impl, n=200, bench=False).mismatches[0]
    assert m.case.args == ({-1},)

    def total(o: ExampleRecord) -> int:
        return o.count
    def total_bad(o: ExampleRecord) -> int:
        return abs(o.count)
    m = check(total, total_bad, n=200, bench=False).mismatches[0]
    rec = m.case.args[0]
    assert rec.count == -1 and rec.ratio == 0.0 and rec.tags == [] and rec.computed == 0
