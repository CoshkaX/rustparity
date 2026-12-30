"""Regression tests for the bugs fixed in 0.7.2."""

import asyncio
import collections
import dataclasses
import decimal
import json
import os
import subprocess
import sys

import numpy as np
import numpy.typing as npt
import pytest

import rustparity as rp
from rustparity import Case, Tolerance, check, check_class, load_calls, record, scan
from rustparity.compare import compare
from rustparity.generate import Generator, fingerprint
from rustparity.remote import ProcessCrashed
from rustparity.scaling import _fmt_time

STRICT = Tolerance(strict_types=True)


def _cli(tmp_path, *args):
    return subprocess.run([sys.executable, "-m", "rustparity", *args], cwd=tmp_path, capture_output=True, text=True,
                          timeout=60)


@pytest.mark.parametrize("body", ["def f(x: int) -> int:\n    sys.exit(0)\n",
                                  "def f(x: int) -> int:\n    return x\nsys.exit()\n"])
def test_sys_exit_in_tested_code_is_not_a_pass(tmp_path, body):
    (tmp_path / "exits.py").write_text("import sys\n" + body)
    (tmp_path / "other.py").write_text("def f(x: int) -> int:\n    return x + 1\n")
    done = _cli(tmp_path, "exits.py:f", "other.py:f")
    assert done.returncode == 2 and "sys.exit" in done.stderr


def test_sys_exit_in_async_function_does_not_hang(tmp_path):
    (tmp_path / "exits.py").write_text("import sys\nasync def f(x: int) -> int:\n    sys.exit(3)\n")
    assert _cli(tmp_path, "exits.py:f", "exits.py:f").returncode == 2  # TimeoutExpired before


def test_generator_that_reuses_its_buffer():
    def ref():
        out = []
        for k in range(3):
            out.append(k)
            yield out
        out[:] = [9]

    def wrong():
        out = []
        for k in range(3):
            out.append(-k)
            yield out
        out[:] = [9]

    def port():
        yield from ([0], [0, 1], [0, 1, 2])

    assert not check(ref, wrong, inputs=[()], bench=False).ok
    assert check(ref, port, inputs=[()], bench=False).ok


def test_async_generator_that_reuses_its_buffer():
    def make(sign):
        async def gen():
            out = [0]
            for k in range(3):
                out[0] = sign * k
                await asyncio.sleep(0)
                yield out
            out[0] = 9
        return gen
    assert not check(make(1), make(-1), inputs=[()], bench=False).ok


def test_generator_that_reuses_its_buffer_in_python(tmp_path):
    (tmp_path / "gens.py").write_text("def f(n):\n    out = []\n    for k in range(n):\n        out.append(k)\n        yield out\n")
    remote = rp.in_python(sys.executable, "gens:f", cwd=tmp_path)
    assert check(remote, lambda n: iter([[0], [0, 1]]), inputs=[2]).ok


@pytest.mark.parametrize("array, other, match", [
    (np.array(["1", "a"]), [1, "a"], False), (np.array(["1", "a"]), ["1", "a"], True),
    (np.array(["a"]), ["a\0"], False), (np.array([b"a"]), [b"a\0"], False),
    (np.array([1.5, 1.0]), [1.5, True], False), (np.array([1.5, 1.0]), [1.5, 1], True),
    (np.array([True, False]), [True, False], True), (np.array([[1, 2]]), [(1, 2)], True)])
def test_array_against_a_list(array, other, match):
    assert (compare(array, other) is None) == match
    assert (compare(other, array) is None) == match


@pytest.mark.parametrize("a, b", [({(1, 2)}, {(True, 2)}), ({(1, 2): 0}, {(True, 2): 0}),
                                  ({frozenset({1})}, {frozenset({True})}), ({1, 0.3}, {True, 0.1 + 0.2})])
def test_bool_inside_set_elements_and_keys(a, b):
    assert compare(a, b) is not None
    assert compare(a, a) is None


def test_tuples_in_sets_still_match():
    assert compare({(1, 2.0), (3, 4)}, {(1.0, 2), (3, 4)}) is None


def test_strict_types_of_dicts_and_numpy_scalars():
    assert compare(collections.OrderedDict(a=1), {"a": 1}, STRICT) is not None
    assert compare(collections.OrderedDict(a=1), {"a": 1}) is None
    assert compare(np.float32(1.5), np.float64(1.5), STRICT) is not None
    assert compare(np.float32(1.5), np.float64(1.5)) is None


def test_signaling_nan_against_a_float():
    assert compare(decimal.Decimal("sNaN"), 1.0) is not None
    assert compare(decimal.Decimal("sNaN"), float("nan")) is None


@pytest.mark.parametrize("scalar, dtype", [(np.floating, np.float64), (np.integer, np.int64), (np.number, np.float64),
                                           (np.unsignedinteger, np.uint64), (np.complexfloating, np.complex128)])
def test_abstract_numpy_types(scalar, dtype):
    assert Generator(0).value(npt.NDArray[scalar]).dtype == dtype
    assert type(Generator(0).value(scalar)) is dtype


def test_abstract_numpy_type_does_not_stop_a_scan(tmp_path):
    (tmp_path / "abstract_np.py").write_text(
        "import numpy as np, numpy.typing as npt\ndef a(x: int) -> int: return x\n"
        "def b(x: npt.NDArray[np.floating]) -> int: return x.size\n")
    path = str(tmp_path / "abstract_np.py")
    assert scan(path, path, bench=False, n=5).counts() == {"pass": 2, "fail": 0, "skipped": 0}


def test_replaying_a_recording_does_not_add_to_it(tmp_path):
    path = tmp_path / "f.calls"

    @record(path)
    def f(x):
        return x

    f(1)
    check(f, lambda x: x + 1, inputs=load_calls(path))
    rp.assert_same(f, lambda x: x, 5)
    assert len(load_calls(path)) == 1
    f(2)
    assert len(load_calls(path)) == 2


def test_fingerprint_of_arrays_inside_other_values():
    @dataclasses.dataclass
    class Slots:
        __slots__ = ("a",)
        a: object
    x = np.arange(5000.0)
    y = x.copy()
    y[2500] = 1
    Pair = collections.namedtuple("Pair", "a b")
    for wrap in (Slots, lambda v: collections.deque([v]), lambda v: Pair(v, 1),
                 lambda v: collections.defaultdict(list, a=v)):
        assert fingerprint(wrap(x)) != fingerprint(wrap(y))
        assert fingerprint(wrap(x)) == fingerprint(wrap(x.copy()))


def test_input_that_holds_itself():
    xs = [1]
    xs.append(xs)
    assert not check(len, lambda v: len(v) + 1, inputs=[(xs,)]).ok


def test_argument_the_other_python_cannot_load(tmp_path):
    (tmp_path / "plain.py").write_text("def f(x):\n    return 1\n")
    remote = rp.in_python(sys.executable, "plain:f", cwd=tmp_path)
    module = type(sys)("only_here")
    exec("class Local:\n    pass\n", module.__dict__)
    sys.modules["only_here"] = module
    try:
        with pytest.raises(RuntimeError, match="cannot load the arguments"):
            check(remote, lambda x: 1, inputs=[(module.Local(),)])
    finally:
        del sys.modules["only_here"]
    assert check(remote, lambda x: 1, inputs=[1]).ok  # the process is still in order


def test_markdown_of_multiline_inputs_and_details():
    def fail(_):
        raise ValueError("a ``` b")
    text = check(lambda a: a, fail, inputs=[(np.zeros((2, 2, 2)),)], shrink=False).to_markdown()
    line = next(ln for ln in text.splitlines() if ln.startswith("- `"))
    assert line.endswith("→ **raised_only_in_impl**")
    assert text.count("  ````\n") == 2


class _Hidden:
    def __init__(self, v: int):
        self._v = v

    def copy(self):
        return type(self)(self._v)




class _Port:
    def __init__(self, v: int):
        self._w = v

    def copy(self):
        return _Port(0)


def test_note_when_returned_objects_show_nothing():
    assert any("was not compared" in w for w in check_class(_Hidden, _Port, bench=False, n=5).warnings)


def test_time_units():
    assert _fmt_time(9.999e-7) == "1 µs" and _fmt_time(0.9999) == "1 s"
    assert _fmt_time(2.5e-3) == "2.5 ms" and _fmt_time(0.0) == "0 ns"


def test_torch_views_sparse_and_subclasses():
    torch = pytest.importorskip("torch")

    class Sub(torch.Tensor):
        pass

    c = torch.tensor([1 + 1j])
    assert compare(c.conj(), torch.tensor([1 - 1j])) is None
    assert compare(c.conj().imag, torch.tensor([-1.0])) is None
    assert compare(torch.eye(3).to_sparse(), torch.eye(3)) is None
    assert compare(torch.eye(3).to_sparse(), 2 * torch.eye(3)) is not None
    assert compare(torch.ones(2).as_subclass(Sub), torch.ones(2).as_subclass(Sub)) is None
    half = torch.tensor([1.5], dtype=torch.bfloat16)
    assert compare(half, half.float(), STRICT) is not None and compare(half, half.float()) is None


def test_case_equality_is_unchanged():
    assert fingerprint(Case((1, [2.0]), {"k": {3}})) == fingerprint(Case((1, [2.0]), {"k": {3}}))


# ---- second round ----

def test_buffer_inside_a_yielded_tuple():
    def make(sign):
        def gen():
            out = []
            for k in range(3):
                out.append(sign * k)
                yield k, out
            out[:] = [9]
        return gen
    assert not check(make(1), make(-1), inputs=[()], bench=False).ok
    assert check(make(1), make(1), inputs=[()], bench=False).ok


@pytest.mark.parametrize("hint", [np.timedelta64, npt.NDArray[np.timedelta64], npt.NDArray[np.datetime64]])
def test_numpy_times_are_skipped_not_a_crash(hint):
    with pytest.raises(rp.GenerationError):
        Generator(0).value(hint)


def test_api_of_a_module_against_itself_has_no_extras(tmp_path):
    (tmp_path / "imports_072.py").write_text("from textwrap import dedent\nfrom numpy.linalg import norm\ndef f(x): ...\n")
    path = str(tmp_path / "imports_072.py")
    assert [e.status for e in rp.api_diff(path, path).entries] == ["same"]


def test_command_line_output_problems(tmp_path):
    (tmp_path / "noisy.py").write_text("def f(x: int) -> int:\n    print('noise')\n    return x\n"
                                       "def g(x: list[int]) -> int:\n    return len(x)\n")
    done = _cli(tmp_path, "noisy.py:f", "noisy.py:f", "-n", "2", "--format", "json")
    assert json.loads(done.stdout)["ok"] and "noise" in done.stderr
    scale = ("scale", "noisy.py:g", "noisy.py:g", "--sizes", "5", "--min-time", "0.001", "--svg")
    assert _cli(tmp_path, *scale, "charts/a.svg").returncode == 0 and (tmp_path / "charts" / "a.svg").is_file()
    failed = _cli(tmp_path, *scale, "noisy.py/a.svg")
    assert failed.returncode == 2 and "scaling" in failed.stdout
    env = {**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "no" / "summary")}
    done = subprocess.run([sys.executable, "-m", "rustparity", "noisy.py:g", "noisy.py:g", "-n", "2"], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "cannot write the job summary" in done.stderr


# ---- modules next to the files ----

def _two_versions(tmp_path, body, **files):
    files = {"helper.py": "V = VALUE\n", "mod.py": body, **{k.replace("__", "/", 1) + ".py": v for k, v in files.items()}}
    for folder, value in (("old", "1"), ("new", "2")):
        for name, text in files.items():
            (tmp_path / folder / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / folder / name).write_text(text.replace("VALUE", value))
    return "old/mod.py:f", "new/mod.py:f"


@pytest.mark.parametrize("body", [
    "import helper\ndef f(x: int) -> int: return helper.V\n",
    "def f(x: int) -> int:\n    from helper import V\n    return V\n",
    "from pkg import sub\ndef f(x: int) -> int: return sub.V\n",
    "import between\ndef f(x: int) -> int: return between.V\n",
    "from importlib import import_module\ndef f(x: int) -> int: return import_module('helper').V\n",
    "def f(x: int) -> int: return __import__('helper').V\n"],
    ids=["top", "in a function", "package", "through another", "import_module", "__import__"])
def test_two_files_with_their_own_helpers(tmp_path, body):
    ref, impl = _two_versions(tmp_path, body, pkg__sub="V = VALUE\n", between="from helper import V\n")
    done = _cli(tmp_path, ref, impl)  # PASS before
    assert done.returncode == 2 and "both have their own" in done.stderr and "--impl-python python" in done.stderr
    for option in ("--impl-python", "--ref-python"):  # the advice works
        done = _cli(tmp_path, ref, impl, option, sys.executable)
        assert done.returncode == 1 and "integer mismatch" in done.stdout, done.stderr
    assert _cli(tmp_path, ref, ref).returncode == 0


def test_own_helpers_from_inside_one_of_the_folders(tmp_path):
    _two_versions(tmp_path, "import helper\ndef f(x: int) -> int: return helper.V\n")
    for args in (("mod.py:f", "../new/mod.py:f"), ("../new/mod.py:f", "mod.py:f"),
                 ("mod.py:f", "../new/mod.py:f", "--impl-python", sys.executable)):
        done = _cli(tmp_path / "old", *args)
        assert done.returncode == 2 and "both have their own helper.py" in done.stderr, done.stdout


@pytest.mark.parametrize("body, files", [
    ("import same\ndef f(x: int) -> int: return same.V\n", {"same": "V = 1\n"}),
    ("import same.a\ndef f(x: int) -> int: return same.a.V\n", {"same__a": "V = 1\n"}),
    ("def f(x: int) -> int: return x\n", {}),
    ("import json\ndef f(x: int) -> str: return json.dumps(x)\n", {"json": "V = VALUE\n"})],
    ids=["same file", "same package", "not imported", "standard library"])
def test_helpers_that_are_no_problem(tmp_path, body, files):
    done = _cli(tmp_path, *_two_versions(tmp_path, body, **files))
    assert done.returncode == 0, done.stderr


def test_a_file_below_the_working_folder_uses_the_project(tmp_path):
    (tmp_path / "mypkg").mkdir()
    (tmp_path / "mypkg" / "__init__.py").write_text("V = 1\n")
    (tmp_path / "tests" / "mypkg").mkdir(parents=True)
    (tmp_path / "tests" / "mypkg" / "test_a.py").write_text("")
    (tmp_path / "tests" / "ref.py").write_text("import mypkg\ndef f(x: int) -> int: return mypkg.V\n")
    (tmp_path / "impl.py").write_text("def f(x: int) -> int: return 1\n")
    done = _cli(tmp_path, "tests/ref.py:f", "impl.py:f")
    assert done.returncode == 0, done.stderr


# ---- what a generator yields ----

class _Box:
    def __init__(self):
        self.v = [0]


class _Slots:
    __slots__ = ("v",)

    def __init__(self):
        self.v = [0]


class _Rows(collections.namedtuple("_Rows", "k rows")):
    __slots__ = ()


def _set_item(b, x):
    b["a"] = x


def _set_nested(b, x):
    b.v[0] = x


@pytest.mark.parametrize("make, change", [
    (collections.OrderedDict, _set_item), (lambda: collections.defaultdict(int), _set_item),
    (collections.Counter, _set_item), (_Box, lambda b, x: setattr(b, "v", x)), (_Box, _set_nested),
    (_Slots, _set_nested), (lambda: _Rows(1, []), lambda b, x: b.rows.append(x)),
    (lambda: [{"a": [0]}], lambda b, x: b[0]["a"].append(x)),
    (lambda: np.array([[0], None], dtype=object), lambda b, x: b[0].append(x)),
    (lambda: np.array({"a": 0}, dtype=object), lambda b, x: b.item().update(a=x))],
    ids=["OrderedDict", "defaultdict", "Counter", "object", "nested", "slots", "namedtuple", "containers", "object array", "0-d array"])
def test_anything_a_generator_reuses(make, change):
    def gen(sign):
        def f():
            b = make()
            for k in range(1, 4):
                change(b, sign * k)
                yield b
            change(b, 9)
        return f

    def agen(sign):
        async def f():
            for b in gen(sign)():
                yield b
        return f
    for g in (gen, agen):
        assert not check(g(1), g(-1), inputs=[()], bench=False).ok
        assert check(g(1), g(1), inputs=[()], bench=False).ok


def test_yielded_objects_stay_themselves():
    missing, box, loop = object(), _Box(), []
    loop.append(loop)

    def gen():
        yield (1, missing)
        yield [missing, {"a": missing}]
        yield missing
        yield box
        yield loop
        yield {1, 2}
    assert check(gen, gen, inputs=[()], bench=False).ok  # deepcopy made another object of missing
    from rustparity._worker import Items
    items = Items()
    for item in gen():
        items.add(item)
    kept = items.restore()
    assert kept[0][1] is missing and kept[3] is box and kept[4][0] is kept[4]


def test_process_that_crashes_while_loading_is_replaced(tmp_path):
    (tmp_path / "dies_072.py").write_text("import os\nos._exit(3)\n")
    (tmp_path / "fine_072.py").write_text("def f(x): return x\n")
    fine = rp.in_python(sys.executable, "fine_072:f", cwd=tmp_path)
    with pytest.raises(ProcessCrashed):
        rp.in_python(sys.executable, "dies_072:f", cwd=tmp_path)
    assert fine(1) == 1  # ProcessCrashed before
