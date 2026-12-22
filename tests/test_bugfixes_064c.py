"""0.6.4, second sweep: older modules."""

import array
import collections
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import rustparity
from rustparity import Case, Tolerance, assert_same, check, compare, load_calls, record
from rustparity.cli import main
from rustparity.generate import fingerprint

STRICT = Tolerance(strict_types=True)
X, Y, NAN = 0.3, 0.1 + 0.2, float("nan")


@pytest.mark.parametrize("make", [
    lambda x: array.array("d", [x]), lambda x: types.MappingProxyType({1: x}), lambda x: collections.UserDict(a=x),
    lambda x: collections.UserList([x]), lambda x: collections.ChainMap({1: x}), lambda x: types.SimpleNamespace(a=x),
    lambda x: {1: x}.values(), lambda x: {1: x}.items(), lambda x: collections.deque([x]),
], ids=["array", "mappingproxy", "UserDict", "UserList", "ChainMap", "SimpleNamespace", "values", "items", "deque"])
def test_tolerance_and_nan_inside_standard_containers(make):
    assert compare(make(X), make(Y)) is None and compare(make(NAN), make(float("nan"))) is None
    assert compare(make(X), make(X), STRICT) is None
    assert compare(make(X), make(0.4)) is not None and compare(make(X), make(0.4), STRICT) is not None


def test_strict_types_tells_wrappers_from_what_they_hold():
    assert compare(collections.UserDict(a=1), {"a": 1}) is None
    assert "type UserDict vs dict" in compare(collections.UserDict(a=1), {"a": 1}, STRICT).reason


def test_strict_types_reaches_set_elements_and_dict_keys():
    for a, b in (({1}, {1.0}), ({1}, {True}), ({1: "x"}, {1.0: "x"}), (frozenset({(1, 2)}), frozenset({(1, 2.0)}))):
        assert compare(a, b) is None and compare(a, b, STRICT) is not None
        assert compare(a, a.copy(), STRICT) is None


def test_numpy_times_and_structured_arrays():
    np = pytest.importorskip("numpy")
    t = np.datetime64
    assert compare(t(1000, "ns"), t(1, "us")) is None
    assert compare(t(1, "ns"), t(2, "ns")) is not None and compare(t(1, "ns"), 1) is not None
    row = [("a", "i4"), ("b", "f8")]
    assert compare(np.array([(1, X), (2, NAN)], dtype=row), np.array([(1, Y), (2, NAN)], dtype=row)) is None
    d = compare(np.array([(1, X)], dtype=row), np.array([(1, 0.4)], dtype=row))
    assert d.path == "$['b'][0]"


def test_things_that_are_not_functions_are_rejected():
    # calling them raises the same TypeError on both sides, which counted as a match
    with pytest.raises(TypeError, match="ref must be a function.*3"):
        check(3, abs, [1])
    with pytest.raises(TypeError, match="impl must be a function"):
        assert_same(abs, None, 1)
    with pytest.raises(TypeError, match="impl must be a function"):
        rustparity.scale(abs, 4, [1], make_input=lambda n: n)


def test_different_arrays_are_different_inputs(tmp_path):
    np = pytest.importorskip("numpy")

    @record(tmp_path / "a.calls")
    def f(x):
        return x.sum()
    long1, long2 = np.zeros(5000), np.zeros(5000)
    long2[2500] = 1  # repr() shows neither the middle of an array nor all digits
    for x in (long1, long1, long2, np.array([0.123456789012]), np.array([0.123456789013])):
        f(x)
    assert len(load_calls(tmp_path / "a.calls", unique=True)) == 4
    assert fingerprint(Case(([long1],))) != fingerprint(Case(([long2],)))
    r = check(lambda x: 1, lambda x: 2, [(long1,), (long2,)], bench=False, shrink=False)
    assert r.mismatches[0].similar == 1


def _run(tmp_path, *args, encoding="cp1254"):
    env = {**os.environ, "PYTHONIOENCODING": encoding, "PYTHONPATH": str(Path(rustparity.__file__).parents[1])}
    env.pop("GITHUB_STEP_SUMMARY", None)
    return subprocess.run([sys.executable, "-m", "rustparity", *args], cwd=tmp_path, env=env, capture_output=True)


@pytest.fixture
def pair(tmp_path):
    (tmp_path / "u_ref.py").write_text("def f(s: str) -> str: return s\n", encoding="utf-8")
    (tmp_path / "u_impl.py").write_text("def f(s: str) -> str: return s + '\\u2705\\u011f'\n", encoding="utf-8")
    return "u_ref.py:f", "u_impl.py:f"


@pytest.mark.parametrize("fmt", ["text", "markdown", "json"])
def test_output_redirected_on_windows(tmp_path, pair, fmt):
    # sent to a file there, stdout uses the system code page, which has no emoji
    p = _run(tmp_path, *pair, "--no-bench", "--format", fmt)
    out = p.stdout.decode("cp1254")
    assert p.returncode == 1 and not p.stderr and "\\u2705" in out and "ğ" in out
    assert "✅" in _run(tmp_path, *pair, "--no-bench", "--format", fmt, encoding="utf-8").stdout.decode("utf-8")


def test_output_folder_is_created(tmp_path, pair, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main([*pair, "--no-bench", "-o", "new/folder/r.txt"]) == 1
    assert (tmp_path / "new/folder/r.txt").read_text(encoding="utf-8").startswith("[FAIL]")
    assert main([*pair, "--no-bench", "-o", "u_ref.py/r.txt"]) == 2
    assert "cannot write the report" in capsys.readouterr().err
