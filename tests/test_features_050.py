"""Tests for the 0.5.0 features: mutation check, thread check, failure logs."""

import json
import math
import threading
import time

import numpy as np
import pytest

from rustparity import assert_same, check
from rustparity.cli import main


# --- mutation check ---------------------------------------------------------

def ref_sort(xs: list[int]) -> None:
    xs.sort()


def pure_sort(xs: list[int]) -> None:
    sorted(xs)


def test_mutation_only_in_ref_is_reported_and_shrunk():
    report = check(ref_sort, pure_sort, n=50, bench=False)
    assert not report.ok
    m = report.mismatches[0]
    assert m.kind == "mutation"
    assert "ref changed argument 'xs' in place, impl left it unchanged" in m.detail
    assert len(m.case.args[0]) == 2  # shrunk to the smallest unsorted list


def test_mutation_only_in_impl():
    report = check(pure_sort, ref_sort, n=50, bench=False)
    assert report.mismatches[0].detail.startswith("impl changed argument 'xs' in place")


def test_same_mutation_on_both_sides_passes():
    assert check(ref_sort, ref_sort, n=50, bench=False).ok


def test_different_mutation_on_both_sides():
    def a(xs: list[int]) -> None:
        xs.append(1)

    def b(xs: list[int]) -> None:
        xs.append(2)

    assert "both changed argument 'xs' in place, but differently" in check(a, b, n=5, bench=False).mismatches[0].detail


def test_numpy_in_place():
    def ref(a: np.ndarray) -> float:
        a *= 2
        return 0.0

    def impl(a: np.ndarray) -> float:
        return 0.0

    assert check(ref, impl, inputs=[np.ones(3)], bench=False).mismatches[0].kind == "mutation"


def test_keyword_argument_label():
    def ref(x: int, *, acc: list[int]) -> int:
        acc.append(x)
        return x

    def impl(x: int, *, acc: list[int]) -> int:
        return x

    assert "argument 'acc'" in check(ref, impl, n=10, bench=False).mismatches[0].detail


def test_uncomparable_argument_is_not_a_false_mutation():
    class Obj:  # no __eq__, so two copies never compare equal
        pass

    def fn(o: object) -> int:
        return 1

    assert check(fn, fn, inputs=[Obj()], bench=False).ok


def test_nan_argument_without_equal_nan_is_not_a_false_mutation():
    def fn(xs: list[float]) -> float:
        return 0.0

    assert check(fn, fn, inputs=[([math.nan],)], equal_nan=False, bench=False).ok


def test_value_mismatch_wins_over_mutation():
    def ref(xs: list[int]) -> int:
        xs.clear()
        return 1

    def impl(xs: list[int]) -> int:
        return 2

    assert check(ref, impl, n=5, bench=False).mismatches[0].kind == "value"


def test_mutation_check_can_be_turned_off():
    assert check(ref_sort, pure_sort, n=20, bench=False, check_mutation=False).ok


def test_assert_same_checks_mutation():
    with pytest.raises(AssertionError, match="mutation"):
        assert_same(ref_sort, pure_sort, [3, 1])
    assert_same(ref_sort, pure_sort, [3, 1], check_mutation=False)


# --- thread check -----------------------------------------------------------

def total(xs: list[float]) -> float:
    return sum(xs)


def test_thread_check_passes_for_pure_function():
    report = check(total, total, n=50, threads=4, bench=False)
    assert report.ok
    assert report.threads == 4
    assert report.thread_calls >= 4 * 200
    assert report.thread_failures == 0
    assert "threads: 4 threads" in str(report)
    assert report.to_dict()["threads"]["failures"] == 0


def test_thread_check_finds_shared_state():
    buf = []

    def racy(xs: list[float]) -> float:
        buf.clear()
        buf.extend(xs)
        time.sleep(0.0005)  # let another thread overwrite buf
        return sum(buf)

    report = check(total, racy, n=40, threads=8, bench=False)
    assert report.n_mismatches == 0  # fine when called alone
    assert not report.ok
    assert report.thread_failures > 0
    assert report.thread_mismatches[0].kind == "thread"
    assert "threads at once" in report.thread_mismatches[0].detail


def test_thread_check_reports_exceptions_under_concurrency():
    lock = threading.Lock()
    calls = {"n": 0}

    def flaky(xs: list[float]) -> float:
        with lock:
            calls["n"] += 1
            k = calls["n"]
        if threading.current_thread().name.startswith("rustparity") and k % 25 == 0:
            raise RuntimeError("boom")
        return sum(xs)

    report = check(total, flaky, n=20, threads=4, bench=False)
    assert "raised RuntimeError: boom" in report.thread_mismatches[0].detail


def test_thread_check_reports_deadlock():
    lock = threading.Lock()

    def deadlocks(xs: list[float]) -> float:
        if threading.current_thread().name.startswith("rustparity"):
            lock.acquire()  # never released: every thread after the first blocks forever
        return sum(xs)

    start = time.monotonic()
    report = check(total, deadlocks, n=5, threads=3, bench=False, thread_timeout=1)
    assert time.monotonic() - start < 10
    assert not report.ok
    assert any("deadlock" in w for w in report.warnings)


def test_thread_check_validation_and_skip():
    with pytest.raises(ValueError):
        check(total, total, n=5, threads=1)

    def err(xs: list[float]) -> float:
        raise ValueError

    report = check(err, err, n=5, threads=4, bench=False)
    assert report.threads == 0
    assert any("thread check skipped" in w for w in report.warnings)


# --- failure logs -----------------------------------------------------------

def test_log_written_only_on_failure_and_never_overwritten(tmp_path):
    assert check(total, total, n=10, bench=False, log_dir=tmp_path).log_path is None
    assert list(tmp_path.iterdir()) == []

    r1 = check(ref_sort, pure_sort, n=10, bench=False, log_dir=tmp_path)
    r2 = check(ref_sort, pure_sort, n=10, bench=False, log_dir=tmp_path)
    assert r1.log_path != r2.log_path
    assert len(list(tmp_path.iterdir())) == 2
    name = (tmp_path / r1.log_path).name
    assert name[:19].count("-") == 4 and name[10] == "_"  # 2026-12-17_14-03-05_...
    assert name.endswith("pure_sort.json")

    data = json.loads((tmp_path / r1.log_path).read_text(encoding="utf-8"))
    assert data["ok"] is False
    assert data["failures"][0]["kind"] == "mutation"
    assert data["settings"]["seed"] == 0
    assert "time" in data and "python" in data and "rustparity" in data
    assert f"log: {r1.log_path}" in str(r1)


def test_log_folder_is_created(tmp_path):
    report = check(ref_sort, pure_sort, n=5, bench=False, log_dir=tmp_path / "a" / "b")
    assert (tmp_path / "a" / "b").is_dir() and report.log_path


def test_unwritable_log_is_a_note_not_a_crash(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    report = check(ref_sort, pure_sort, n=5, bench=False, log_dir=blocker / "sub")
    assert report.log_path is None
    assert any("could not write the log" in w for w in report.warnings)


# --- CLI --------------------------------------------------------------------

def test_cli_flags(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ref_m.py").write_text("def f(xs: list[int]) -> None:\n    xs.sort()\n")
    (tmp_path / "impl_m.py").write_text("def f(xs: list[int]) -> None:\n    sorted(xs)\n")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert main(["ref_m.py:f", "impl_m.py:f", "-n", "20", "--no-bench", "--log-dir", "logs"]) == 1
    assert "mutation" in capsys.readouterr().out
    assert len(list((tmp_path / "logs").iterdir())) == 1
    assert main(["ref_m.py:f", "impl_m.py:f", "-n", "20", "--no-bench", "--no-mutation-check",
                 "--threads", "2"]) == 0
    assert "threads: 2 threads" in capsys.readouterr().out


def test_no_unshrunk_duplicates_after_shrink_budget_runs_out():
    report = check(ref_sort, pure_sort, n=200, bench=False)
    assert report.n_mismatches > 50
    assert all(m.original is not None or len(m.case.args[0]) <= 2 for m in report.mismatches)
