"""Regression tests for the bugs fixed in 0.5.1 (one test per bug)."""

import dataclasses
import threading

import numpy as np
import numpy.typing as npt
import pytest

from rustparity import GenConfig, GenerationError, check, compare, scale
from rustparity.cli import main
from rustparity.generate import cases_from_signature
from rustparity.scaling import ScalePoint, _interpolate


class PanicException(BaseException):
    """Same name and base class as pyo3_runtime.PanicException (raised for a Rust panic)."""


def length(xs: list[int]) -> int:
    return len(xs)


def first_ref(xs: list[int]) -> int:
    return xs[0]


def first_panics(xs: list[int]) -> int:
    if not xs:
        raise PanicException("index out of bounds: the len is 0 but the index is 0")
    return xs[0]


def test_rust_panic_is_reported_not_raised():
    report = check(first_ref, first_panics, n=50, bench=False)
    assert not report.ok
    assert "ref raised IndexError, impl raised PanicException" in str(report)


def test_rust_panic_during_benchmark_is_a_note():
    calls = {"n": 0}

    def late_panic(xs: list[int]) -> int:
        calls["n"] += 1
        if calls["n"] > 60:
            raise PanicException("late")
        return len(xs)

    report = check(length, late_panic, n=50)
    assert any("PanicException" in note for note in report.notes)


def test_rust_panic_under_threads_is_a_thread_failure_not_a_deadlock():
    def panics_in_threads(xs: list[int]) -> int:
        if threading.current_thread().name.startswith("rustparity") and len(xs) == 3:
            raise PanicException("boom")
        return len(xs)

    report = check(length, panics_in_threads, n=100, threads=2, bench=False)
    assert report.thread_failures > 0
    assert "raised PanicException" in report.thread_mismatches[0].detail
    assert not any("deadlock" in w for w in report.warnings)


def test_rust_panic_in_scale_is_a_point_error():
    def panics_on_big(xs: list[int]) -> int:
        if len(xs) > 50:
            raise PanicException("big")
        return len(xs)

    report = scale(length, panics_on_big, [10, 100], min_time=0.002, repeat=2)
    assert report.points[1].error == "impl raised PanicException: big"


def test_keyboard_interrupt_still_stops_the_run():
    def interrupted(xs: list[int]) -> int:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        check(length, interrupted, n=3)


@dataclasses.dataclass
class Point:
    x: float
    label: str = ""


def test_dataclass_results_use_tolerance_and_nan_rules():
    assert compare(Point(float("nan")), Point(float("nan"))) is None
    assert compare(Point(1.0), Point(1.0 + 1e-12)) is None
    diff = compare(Point(1.0, "a"), Point(1.0, "b"))
    assert diff is not None and diff.path == "$.label"


def test_dataclass_results_of_different_types():
    @dataclasses.dataclass
    class Other:
        x: float
        label: str = ""

    assert compare(Point(1.0), Other(1.0)) is None  # same fields, like list vs tuple
    assert compare(Point(1.0), Other(1.0), tol=dataclasses.replace(_tol(), strict_types=True)) is not None


def _tol():
    from rustparity import Tolerance
    return Tolerance()


def test_object_arrays_holding_arrays():
    e = np.empty(2, dtype=object)
    a = np.empty(2, dtype=object)
    e[0], e[1] = np.array([1, 2]), np.array([3])
    a[0], a[1] = np.array([1, 2]), np.array([3])
    assert compare(e, a) is None
    a[1] = np.array([4])
    assert compare(e, a).path == "$[1]"


def test_float32_nan_inside_sets():
    assert compare({np.float32("nan")}, {np.float32("nan")}) is None


def test_unresolvable_type_hint_message():
    ns: dict = {}
    exec("from __future__ import annotations\ndef f(x: Undefined) -> int:\n    return 1", ns)
    with pytest.raises(GenerationError, match="cannot resolve the type hints"):
        list(cases_from_signature(ns["f"], 1))


def test_callable_object_hints_are_used():
    class Doubler:
        def __call__(self, x: int) -> int:
            return 2 * x

    assert check(Doubler(), Doubler(), n=10, bench=False).n_cases == 10


def test_float16_arrays_stay_finite():
    def fn(a: npt.NDArray[np.float16]) -> float:
        return 0.0

    cases = list(cases_from_signature(fn, 50, config=GenConfig(special_floats=False)))
    assert all(np.isfinite(c.args[0]).all() for c in cases)


def test_non_numeric_array_dtype_is_a_generation_error():
    def fn(a: npt.NDArray[np.datetime64]) -> int:
        return 0

    with pytest.raises(GenerationError, match="datetime64"):
        list(cases_from_signature(fn, 3))


def test_max_len_zero_arrays():
    def fn(a: npt.NDArray[np.float64]) -> float:
        return 0.0

    cases = list(cases_from_signature(fn, 5, config=GenConfig(max_len=0)))
    assert all(c.args[0].shape == (0,) for c in cases)


def test_scale_crossover_with_size_zero():
    assert _interpolate(ScalePoint(0, 1.0, 2.0), ScalePoint(10, 2.0, 1.0)) > 0


def test_scale_reports_in_place_changes_instead_of_timing_them():
    def sorts(xs: list[int]) -> None:
        xs.sort()

    report = scale(sorts, sorts, [10, 100], min_time=0.002, repeat=2)
    assert all("mutated the input in place" in p.error for p in report.points)
    assert all(p.ref_seconds is None for p in report.points)


def test_uncopyable_input_has_a_clear_error():
    def fn(x: object) -> int:
        return 1

    with pytest.raises(TypeError, match="must support copy.deepcopy"):
        check(fn, fn, inputs=[threading.Lock()])


def test_cli_exit_code_2_when_reference_file_has_a_syntax_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    (tmp_path / "broken_ref.py").write_text("def f(x: int) -> int:\n    return x\ndef (:\n")
    (tmp_path / "fine_impl.py").write_text("def f(x: int) -> int:\n    return x\n")
    assert main(["broken_ref.py:f", "fine_impl.py:f", "-n", "3"]) == 2
    assert "SyntaxError" in capsys.readouterr().err


def test_file_can_import_modules_next_to_it(tmp_path, monkeypatch):
    sub = tmp_path / "pkgdir"
    sub.mkdir()
    (sub / "sibling_helper_051.py").write_text("def g(x):\n    return x\n")
    (sub / "uses_sibling_051.py").write_text(
        "import sibling_helper_051\ndef f(x: int) -> int:\n    return sibling_helper_051.g(x)\n")
    (tmp_path / "plain_impl_051.py").write_text("def f(x: int) -> int:\n    return x\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr("sys.path", list(__import__("sys").path))
    assert main(["pkgdir/uses_sibling_051.py:f", "plain_impl_051.py:f", "-n", "5", "--no-bench"]) == 0


# --- NaN dict keys (fixed after 0.5.1, unreleased) ----------------------------

def _nan():
    return float("nan") + 0.0  # a new NaN object every time, like a value converted back from Rust


def test_nan_dict_keys_made_by_the_implementation_match():
    def ref(d: dict[float, float]) -> dict[float, float]:
        return dict(d)

    def impl(d: dict[float, float]) -> dict[float, float]:
        return {k + 0.0: v for k, v in d.items()}

    assert check(ref, impl, n=300, bench=False).ok


def test_nan_dict_keys_values_are_still_compared():
    assert compare({_nan(): 1.0}, {_nan(): 2.0}).path == "$[nan]"
    assert compare({_nan(): {"a": 1}}, {_nan(): {"a": 2}}).path == "$[nan]['a']"
    assert compare({_nan(): [1.0]}, {_nan(): [1.0 + 1e-12]}) is None


def test_several_nan_dict_keys_are_matched_by_value():
    from rustparity import Tolerance

    assert compare({_nan(): 1, _nan(): 2}, {_nan(): 2, _nan(): 1}) is None
    assert "NaN keys differ" in compare({_nan(): 1, _nan(): 2}, {_nan(): 2, _nan(): 3}).reason
    # pairing 1.0 with 1.02 first would leave 1.05 without a partner; a full matching exists
    assert compare({_nan(): 1.0, _nan(): 1.05}, {_nan(): 1.02, _nan(): 0.99}, Tolerance(rtol=0.03)) is None


def test_nan_dict_keys_other_differences_and_equal_nan_off():
    from rustparity import Tolerance

    assert compare({_nan(): 1}, {_nan(): 1, _nan(): 1}).reason == "dict keys differ"
    assert compare({_nan(): 1, 2.0: 1}, {_nan(): 1, 3.0: 1}).reason == "dict keys differ"
    assert compare({_nan(): 1}, {_nan(): 1}, Tolerance(equal_nan=False)).reason == "dict keys differ"
    assert compare({np.float32("nan"): 1.0}, {np.float32("nan"): 1.0}) is None


def test_many_nan_dict_keys_do_not_overflow_the_stack():
    e = {_nan(): i for i in range(400)}
    a = {_nan(): i for i in range(400)}
    assert compare(e, a) is None
