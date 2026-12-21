"""Comparing two versions of a module, one loaded in another Python process (in_python)."""

import sys
import textwrap

import pytest

from rustparity import ProcessCrashed, RemoteError, check, in_python, scan
from rustparity.cli import main

OLD = '''
import asyncio, os

class ParseFailed(Exception):
    pass

class Unpicklable:
    def __init__(self, v):
        self.value = v
        self._lock = __import__("threading").Lock()

def slug(text: str) -> str:
    return "-".join(text.lower().split())

def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)

def sort_in_place(xs: list[int]) -> None:
    xs.sort()

def pairs(n: int):
    for i in range(n % 20):
        yield (i, i * i)

async def twice(n: int) -> int:
    await asyncio.sleep(0)
    return n * 2

def opaque(v: int) -> "Unpicklable":
    return Unpicklable(v)

def strict(s: str) -> str:
    if not s.isascii():
        raise ParseFailed("non-ascii: " + s)
    return s

def crash(x: int) -> int:
    if x == 13:
        os.abort()
    return x
'''

NEW = OLD.replace('return "-".join(text.lower().split())', 'return "-".join(text.lower().split()).strip("-")') \
         .replace("    return sum(xs) / len(xs)",
                  '    if not xs:\n        raise ValueError("empty")\n    return sum(xs) / len(xs)') \
         .replace("    return Unpicklable(v)", "    return Unpicklable(v + (v == 7))") \
         .replace("    if x == 13:\n        os.abort()\n", "")


@pytest.fixture()
def versions(tmp_path, monkeypatch):
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    (tmp_path / "old" / "verlib.py").write_text(textwrap.dedent(OLD))
    (tmp_path / "new" / "verlib.py").write_text(textwrap.dedent(NEW))
    monkeypatch.syspath_prepend(str(tmp_path / "new"))
    monkeypatch.delitem(sys.modules, "verlib", raising=False)
    import verlib
    return str(tmp_path / "old" / "verlib.py"), verlib


def old(path, name):
    return in_python(sys.executable, f"{path}:{name}")


def test_behaviour_changes_between_versions_are_found(versions):
    path, new = versions
    r = check(old(path, "slug"), new.slug, ["a b", "-x-", "-"])
    assert not r.ok and "(in " in r.impl_name + r.ref_name
    r = check(old(path, "mean"), new.mean, [[1.0, 2.0], []])
    assert r.mismatches[0].case.args == ([],) and "ZeroDivisionError" in r.mismatches[0].detail


def test_same_behaviour_passes_for_mutation_generators_async_and_exceptions(versions):
    path, new = versions
    assert check(old(path, "sort_in_place"), new.sort_in_place, n=50).ok  # the change is copied back
    assert check(old(path, "pairs"), new.pairs, n=50).ok
    assert check(old(path, "twice"), new.twice, n=30).ok
    assert check(old(path, "strict"), new.strict, ["abc", "çay"]).ok  # same exception class name


def test_unpicklable_results_are_compared_by_their_data(versions):
    path, new = versions
    r = check(old(path, "opaque"), new.opaque, list(range(10)))
    assert not r.ok and r.mismatches[0].case.args == (7,) and ".value" in r.mismatches[0].detail


def test_a_crash_of_the_other_process_is_a_result_and_the_run_goes_on(versions):
    path, new = versions
    r = check(old(path, "crash"), new.crash, [1, 13, 2])
    assert r.n_cases == 3 and r.n_mismatches == 1 and "ProcessCrashed" in r.mismatches[0].detail
    assert old(path, "slug")("A B") == "a-b"  # a fresh process took over


def test_scan_a_module_of_another_process(versions):
    path, new = versions
    r = scan(in_python(sys.executable, path), new, only=["slug", "sort_in_place"], n=50, bench=False)
    assert [e.name for e in r.entries] == ["slug", "sort_in_place"]
    assert not r.entries[0].report.ok and r.entries[1].report.ok


def test_timing_is_skipped_and_errors_are_clear(versions):
    path, new = versions
    r = check(old(path, "slug"), new.slug, ["a"], bench=True)
    assert r.ref_seconds is None and any("another Python process" in note for note in r.notes)
    with pytest.raises(RemoteError, match="nosuch"):
        old(path, "nosuch")
    with pytest.raises(RemoteError, match="cannot start"):
        in_python("/no/such/python", f"{path}:slug")
    assert issubclass(ProcessCrashed, Exception)


def test_command_line(versions, capsys):
    path, new = versions
    assert main(["check", f"{path}:slug", "verlib:slug", "-n", "50", "--ref-python", sys.executable]) == 1
    assert "(in " in capsys.readouterr().out
    assert main(["scan", path, "verlib", "--only", "sort_in_place", "-n", "20",
                 "--ref-python", sys.executable]) == 0


EDGE = '''
def cyclic(x: int):
    a = [x]
    a.append(a)
    return a

def echo(x):
    return x

def interrupt(x: int):
    raise KeyboardInterrupt
'''


def test_edge_cases(tmp_path, monkeypatch):
    from rustparity._errors import UsageError

    (tmp_path / "edgelib.py").write_text(EDGE)
    monkeypatch.chdir(tmp_path)  # the other process looks for modules in this folder
    cyclic = in_python(sys.executable, "edgelib:cyclic")(3)
    assert cyclic[0] == 3 and cyclic[1] is cyclic  # rebuilt without endless recursion
    with pytest.raises(UsageError, match="picklable"):
        in_python(sys.executable, "edgelib:echo")(lambda: 1)
    with pytest.raises(KeyboardInterrupt):  # stops the caller, as it would here
        in_python(sys.executable, "edgelib:interrupt")(1)
    assert in_python(sys.executable, "edgelib:echo")(5) == 5


def test_a_class_of_another_process_is_for_api_diff_only(tmp_path, monkeypatch):
    from rustparity import api_diff, check_class
    from rustparity._errors import UsageError

    (tmp_path / "clslib.py").write_text("class Box:\n    def get(self, default=None): ...\n")
    monkeypatch.chdir(tmp_path)
    remote_box = in_python(sys.executable, "clslib:Box")

    class Box:
        def get(self, default=None): ...

    assert api_diff(remote_box, Box).ok
    with pytest.raises(UsageError, match="another Python process"):
        remote_box()
    with pytest.raises(TypeError, match="can't drive a class of another Python process"):
        check_class(remote_box, Box)


def test_output_written_straight_to_stdout_does_not_break_the_messages(tmp_path, monkeypatch):
    # Rust's println! and C's printf bypass sys.stdout
    (tmp_path / "fdlib.py").write_text("import os\ndef noisy(x: int) -> int:\n"
                                       "    os.write(1, b'debug output\\n')\n    return x\n")
    monkeypatch.chdir(tmp_path)
    assert in_python(sys.executable, "fdlib:noisy")(5) == 5
