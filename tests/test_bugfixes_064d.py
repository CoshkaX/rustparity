"""0.6.4, third sweep: values that can't be shown, Windows paths, frames, what the README promises."""

import decimal
import json
import sys
from pathlib import Path

import pytest

from rustparity import Case, Tolerance, api_diff, check, compare, in_python, load_calls, record
from rustparity._loading import load_callable, load_module, split_spec
from rustparity._text import message, show
from rustparity.generate import fingerprint

NAN = float("nan")
STRICT = Tolerance(strict_types=True)


class NoRepr:
    def __repr__(self):
        raise RuntimeError("no repr")


class NoStr(Exception):
    def __str__(self):
        raise RuntimeError("no str")


def fails(error):
    def f(x):
        raise error
    return f


@pytest.mark.parametrize("ref, impl", [
    (lambda x: NoRepr(), lambda x: 1), (lambda x: [NoRepr()], lambda x: [1]), (fails(NoStr()), abs),
    (lambda x: 10**5000, lambda x: 10**5000 + 1), (lambda x: {10**5000: 1}, lambda x: {10**5000: 2}),
    (lambda x: 10**200_000, lambda x: 0), (fails(ValueError(10**5000)), abs), (lambda x: "\ud800", lambda x: "x"),
], ids=["repr", "nested-repr", "str", "long-int", "long-int-key", "very-long-int", "long-int-error", "surrogate"])
def test_values_that_cannot_be_shown_do_not_cost_the_report(ref, impl, tmp_path):
    limit = getattr(sys, "get_int_max_str_digits", lambda: None)()
    r = check(ref, impl, [1], bench=False, log_dir=tmp_path)
    assert not r.ok and len(str(r)) < 6000 and r.to_markdown() and json.loads(r.to_json())
    assert json.loads(Path(r.log_path).read_text(encoding="utf-8"))["mismatches"] == 1
    assert getattr(sys, "get_int_max_str_digits", lambda: None)() == limit


def test_inputs_that_cannot_be_shown():
    r = check(lambda x: 1, lambda x: 2, [(NoRepr(),), (10**5000,)], bench=False)
    assert "NoRepr whose repr() raises RuntimeError" in str(r)
    assert show(3) == "3" and message(ValueError("a")) == "a"

    class Broken(list):
        def __len__(self):
            raise RuntimeError("len")
    assert not check(lambda x: 1, lambda x: 2, [(Broken(),)], bench=False).ok


# ---- specs and loading ----

def test_the_colon_of_a_windows_drive_is_part_of_the_path():
    assert split_spec(r"C:\dir\mod.py") == (r"C:\dir\mod.py", None)
    assert split_spec("C:/dir/mod.py:f") == ("C:/dir/mod.py", "f")
    assert split_spec("m:f") == ("m", "f") and split_spec("pkg.mod:C.f") == ("pkg.mod", "C.f")
    assert split_spec("mod") == ("mod", None)
    with pytest.raises(ValueError, match="must look like"):
        load_callable(r"C:\dir\mod.py")


def test_a_file_that_fails_to_load_leaves_no_module(tmp_path):
    bad = tmp_path / "rp064_bad.py"
    bad.write_text("x = 1\nraise ValueError('no')\n")
    with pytest.raises(ValueError):
        load_module(str(bad))
    assert "rp064_bad" not in sys.modules


def test_files_with_the_same_name_in_the_other_process(tmp_path):
    for i in (1, 2):
        (tmp_path / str(i)).mkdir()
        (tmp_path / str(i) / "rp064_twin.py").write_text(f"def f(x): return {i}\n")
    f1, f2 = (in_python(sys.executable, f"{tmp_path / str(i) / 'rp064_twin.py'}:f") for i in (1, 2))
    assert (f1(0), f2(0), f1(0)) == (1, 2, 1)  # the second used to be the first again


def test_callable_attributes_of_another_process(tmp_path, monkeypatch):
    (tmp_path / "rp064_res.py").write_text(
        "class Res:\n    def __init__(self, x):\n        self.x = x\n        self.f = lambda: 1\n"
        "def make(x: int): return Res(x)\ndef other(x: int): return Res(x + 1)\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    import rp064_res
    make = in_python(sys.executable, "rp064_res:make")
    assert check(make, rp064_res.make, n=5, bench=False).ok
    assert check(rp064_res.make, make, n=5, bench=False).ok
    assert not check(make, rp064_res.other, n=5, bench=False).ok


def test_api_diff_leaves_out_what_every_exception_and_enum_has(tmp_path):
    (tmp_path / "rp064_api1.py").write_text(
        "import enum\nclass E(Exception):\n    def code(self): ...\nclass K(enum.Enum):\n    A = 1\n    B = 2\n")
    (tmp_path / "rp064_api2.py").write_text(
        "import enum\nfrom typing import Optional, List\nclass E(Exception):\n    def code(self): ...\n"
        "class K(enum.Enum):\n    A = 1\ndef more(): ...\n")
    r = api_diff(str(tmp_path / "rp064_api1.py"), str(tmp_path / "rp064_api2.py"))
    got = {e.name: e.status for e in r.entries}
    assert got == {"E": "same", "E.code": "same", "K": "same", "K.A": "same", "K.B": "missing", "more": "extra"} or \
        got == {"E": "unknown", "E.code": "same", "K": "same", "K.A": "same", "K.B": "missing", "more": "extra"}


# ---- comparing ----

def test_a_bool_never_equals_a_number():
    assert compare({1}, {True}) is not None and compare({0: "a"}, {False: "a"}) is not None
    assert compare({1, 2}, {2, 1}) is None and compare({True: 1}, {True: 1}) is None
    np = pytest.importorskip("numpy")
    mask = np.array([True, False])
    assert "bool" in compare(mask, np.array([1, 0])).reason and compare(mask, mask.copy()) is None
    assert compare(np.array([], dtype=bool), np.array([])) is None


def test_nan_inside_tuple_keys():
    def d(v, k=1):
        return {(float("nan"), k): v, "x": 1}
    assert compare(d(1), d(1)) is None and compare(d(0.3), d(0.1 + 0.2)) is None
    assert compare(d(1), d(2)) is not None and compare(d(1), d(1, k=2)) is not None
    assert compare(d(1), d(1), Tolerance(equal_nan=False)) is not None
    for make in (lambda: decimal.Decimal("NaN"), lambda: complex(float("nan"), 1)):
        assert compare({make(): 1, 2: 3}, {make(): 1, 2: 3}) is None and compare({make(): 1}, {make(): 2}) is not None
        assert compare({make(), 1}, {make(), 1}) is None
    assert compare({complex(NAN, 1): 1}, {complex(NAN, 2): 1}) is not None


def test_numpy_errors_of_the_caller():
    np = pytest.importorskip("numpy")
    with np.errstate(all="raise"):
        assert compare(np.array([1e308, np.inf]), np.array([-1e308, np.inf])).path == "$[0]"


def test_data_frames():
    pd = pytest.importorskip("pandas")
    a, b = pd.DataFrame([[1, 2]], columns=[1, "1"]), pd.DataFrame([[3, 2]], columns=[1, "1"])
    assert compare(a, a.copy()) is None and compare(a, b).path == "$['1'][0]"
    assert "rows" in compare(pd.DataFrame(index=range(3)), pd.DataFrame(index=range(2))).reason
    assert compare(pd.NA, pd.NA) is None and compare(pd.NaT, pd.NaT) is None and compare(pd.NA, 1) is not None
    assert compare(pd.Index([0.3]), pd.Index([0.1 + 0.2])) is None and compare(pd.Index([1]), pd.Index([2])) is not None


def test_arrow():
    pa = pytest.importorskip("pyarrow")
    assert compare(pa.array([0.3, NAN]), pa.array([0.1 + 0.2, NAN])) is None
    assert compare(pa.table({"a": [1, None]}), pa.table({"a": [1, None]})) is None
    assert compare(pa.table({"a": [1, None]}), pa.table({"a": [1, 2]})).path == "$['a'][1]"
    assert compare(pa.scalar(1), pa.scalar(2)) is not None
    small, big = pa.array([1], pa.int32()), pa.array([1], pa.int64())
    assert compare(small, big) is None and compare(small, big, STRICT) is not None
    assert compare(pa.table({"a": small}), pa.table({"a": big}), STRICT) is not None
    assert compare(pa.table({"a": small}), pa.table({"a": small}), STRICT) is None


def test_recording_a_call_whose_error_has_no_text(tmp_path):
    class Unpicklable:
        def __reduce__(self):
            raise NoStr()

    @record(tmp_path / "r.calls")
    def f(x):
        return 1
    with pytest.warns(RuntimeWarning, match="could not save"):
        assert f(Unpicklable()) == 1
    f(3)
    assert load_calls(tmp_path / "r.calls") == [Case((3,))]


def test_enum_arguments_survive_a_call_in_the_other_process(tmp_path, monkeypatch):
    # writing the changed list back also "wrote back" the enum member, which emptied it
    (tmp_path / "rp064_enum.py").write_text(
        "import enum\nclass C(enum.Enum):\n    A = 1\ndef f(xs: list[int], c: C):\n    xs.sort()\n    return c\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    import rp064_enum
    assert check(in_python(sys.executable, "rp064_enum:f"), rp064_enum.f, n=20, bench=False).ok
    assert rp064_enum.C.A.value == 1 and rp064_enum.C.A.name == "A"


# ---- gaps that mutation testing showed ----

def test_unknown_exception_mode():
    with pytest.raises(ValueError, match="'type', 'any' or 'message'"):
        check(abs, abs, [1], exceptions="bogus")


def test_equality_that_raises_is_reported_as_such():
    class BadEq:
        def __eq__(self, other):
            raise RuntimeError("no eq")
    assert compare(BadEq(), BadEq()).reason == "not comparable (no eq)"


def test_fingerprints_tell_inputs_apart():
    assert fingerprint({"a": 1}) != fingerprint({"a": 2}) and fingerprint({"a": [1]}) == fingerprint({"a": [1]})
    assert fingerprint([1]) != fingerprint((1,)) and fingerprint(1) != fingerprint(True)


def test_a_log_with_text_that_utf8_cannot_hold(tmp_path):
    r = check(fails(ValueError("a\ud800")), abs, [1], bench=False, log_dir=tmp_path)
    assert "a\ud800" in json.loads(Path(r.log_path).read_text(encoding="utf-8"))["failures"][0]["detail"]


def test_nanoseconds_and_arrays():
    np = pytest.importorskip("numpy")
    ns = np.datetime64(1, "ns")
    assert compare(ns, np.array(ns)) is None and compare(np.array(ns), ns) is None
    assert compare(np.array([ns]), np.array([1])) is not None


def test_polars():
    pl = pytest.importorskip("polars")
    a = pl.DataFrame({"x": [0.3, None], "y": [[1], [2]]})
    assert compare(a, pl.DataFrame({"x": [0.1 + 0.2, None], "y": [[1], [2]]})) is None
    assert compare(a, pl.DataFrame({"x": [0.3, 1.0], "y": [[1], [2]]})) is not None
    assert compare(a, pl.DataFrame({"x": [0.3, None], "y": [[1], [3]]})) is not None


def test_five_arrays_from_the_other_process(tmp_path):
    # results come back with 5-tuples as stand-ins for objects, told apart by their first item
    np = pytest.importorskip("numpy")
    (tmp_path / "rp064_five.py").write_text("def same(x): return x\n")
    same = in_python(sys.executable, f"{tmp_path / 'rp064_five.py'}:same")
    for size in (0, 1, 3):
        five = tuple(np.zeros(size) for _ in range(5))
        assert compare(same(five), five) is None
