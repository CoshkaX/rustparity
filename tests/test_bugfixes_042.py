"""Regression tests for the bugs fixed in 0.4.2 (one test per bug)."""
import json
import math
from typing import List

import numpy as np
import numpy.typing as npt
import pytest

from rustparity import Case, GenConfig, GenerationError, Generator, check, compare, scale, shrink_case
from rustparity.cli import main

nan = float("nan")


def test_keyword_only_parameters_are_generated():
    # used to be a false PASS: k was never passed, so both sides raised TypeError
    def ref(x: int, *, k: int) -> int:
        return x * k

    def bad(x: int, *, k: int) -> int:
        return x * k if k < 100 else 0

    r = check(ref, bad, n=200, bench=False)
    assert not r.ok and r.n_both_raised == 0
    assert r.mismatches[0].case.kwargs == {"k": 100}  # keyword args are shrunk too


def test_warnings_for_runs_that_compared_nothing():
    def always_raises(xs: List[int]) -> int:
        raise ValueError("nope")

    r = check(always_raises, always_raises, n=10, bench=False)
    assert r.ok and r.n_both_raised == 10 and "every case raised" in r.warnings[0]
    assert "WARNING" in str(r) and "⚠️" in r.to_markdown()
    empty = check(abs, abs, inputs=[], bench=False)
    assert empty.warnings == ["no cases were run, so nothing was compared"]
    assert json.loads(empty.to_json())["warnings"]


def test_huge_ints_do_not_crash():
    assert "too large" in compare(10**400, float("inf")).reason
    assert not check(lambda: 10**400, lambda: float("inf"), inputs=[()], bench=False).ok
    assert shrink_case(Case((10**400,)), lambda c: c.args[0] > 5).args == (6,)


def test_uncomparable_results_are_reported_not_raised():
    class Tensor:  # mimics a torch tensor whose dtype numpy cannot represent
        __module__ = "torch"

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            raise TypeError("unsupported ScalarType BFloat16")

        def float(self):
            return self

    r = check(lambda: 1.0, lambda: Tensor(), inputs=[()], bench=False)
    assert not r.ok and r.mismatches[0].kind == "compare_error"


def test_benchmark_failure_does_not_crash():
    calls = {"n": 0}

    def flaky(x: int) -> int:
        calls["n"] += 1
        if calls["n"] > 60:
            raise RuntimeError("flaky")
        return x

    r = check(lambda x: x, flaky, inputs=list(range(50)))
    assert r.ok and r.speedup is None and "benchmark skipped" in r.warnings[0]


def test_user_dict_with_frame_like_keys():
    assert compare({"__frame__": True, "a": 1}, {"__frame__": True, "a": 1}) is None
    assert compare({"__frame__": True, "a": 1}, {"__frame__": True, "a": 2}) is not None


def test_nan_aware_comparisons():
    assert compare({nan}, {float("nan")}) is None
    assert compare({nan, 1.0}, {float("nan"), 2.0}) is not None
    assert compare(complex(nan, 0), complex(nan, 0)) is None
    assert compare(complex(1, 2), complex(1, 3)) is not None
    nat = np.array(["NaT", "2020-01-01"], dtype="datetime64[ns]")
    assert compare(nat, nat.copy()) is None
    obj = np.array(["x", None, nan], dtype=object)
    assert compare(obj, obj.copy()) is None
    assert compare(obj, np.array(["x", None, 1.0], dtype=object)) is not None


def test_pandas_columns_with_missing_values():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"a": ["x", None, nan], "b": [1.0, nan, 3.0]})
    assert compare(df, df.copy()) is None


def test_int_range_outside_dtype_is_a_clear_error():
    with pytest.raises(GenerationError, match="does not overlap"):
        Generator(3, GenConfig(int_range=(1000, 2000), edge_prob=0)).value(npt.NDArray[np.int8])


def test_single_argument_repr_is_a_tuple():
    assert repr(Case(([1],))) == "([1],)"
    assert repr(Case((1, 2))) == "(1, 2)"
    assert repr(Case((), {"k": 1})) == "(k=1)"


def test_reference_file_cannot_shadow_an_imported_module(tmp_path, capsys):
    (tmp_path / "json.py").write_text("def f(x: int) -> int:\n    return x\n")
    assert main([f"{tmp_path}/json.py:f", f"{tmp_path}/json.py:f", "-n", "3", "--no-bench"]) == 2
    assert "already imported" in capsys.readouterr().err
    assert hasattr(json, "dumps")  # the real json module is untouched


def test_scale_reports_functions_that_mutate_inputs():
    def ref(xs: List[int]) -> int:
        return len(xs)

    def impl(xs: List[int]) -> int:
        xs.pop()
        return len(xs) + 1

    r = scale(ref, impl, [5], min_time=0.002, repeat=1)
    assert not r.ok and "mutate" in r.points[0].error


def test_scale_generates_keyword_only_parameters():
    def f(xs: List[float], *, factor: float) -> float:
        return math.fsum(xs) * factor

    r = scale(f, f, [10, 100], min_time=0.002, repeat=1)
    assert r.ok and all(p.error is None for p in r.points)
