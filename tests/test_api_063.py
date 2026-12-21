"""api_diff: comparing signatures without running anything."""

import io
import json
import sys
import textwrap

import pytest

from rustparity import api_diff, in_python
from rustparity.cli import main

REF = '''
from typing import Any
import math
exp = math.exp

def parse(text: str, *, strict: bool = False, encoding: str = "utf-8") -> dict: ...
def dump(obj, indent=2, /, sort_keys=False): ...
def only_ref(x): ...
def renamed(size: int = -1): ...
def varargs(*items, **opts): ...

class Box:
    def __init__(self, value, label="box"):
        self.value = value
    def get(self, default=None): ...
    def put(self, value, /): ...
    @staticmethod
    def make(n): ...
    @property
    def size(self):
        return 1
    def only_ref_method(self): ...

class Failed(Exception):
    pass
'''

IMPL = '''
def parse(text: str, strict: bool = False, *, encoding: str = "latin-1") -> dict: ...
def dump(obj, indent=4, *, sort_keys=False): ...
def renamed(n_bytes: int = -1): ...
def varargs(*items): ...
def extra_fn(x): ...

class Box:
    def __init__(self, value):
        self.value = value
    def get(self, default): ...
    def put(self, value): ...
    def make(self, n): ...
    size = 1
    def extra_method(self): ...

class Failed(Exception):
    pass
'''


@pytest.fixture()
def modules(tmp_path):
    (tmp_path / "api_ref.py").write_text(textwrap.dedent(REF))
    (tmp_path / "api_impl.py").write_text(textwrap.dedent(IMPL))
    return str(tmp_path / "api_ref.py"), str(tmp_path / "api_impl.py")


def details(report, name):
    return next(e for e in report.entries if e.name == name)


def test_signature_differences(modules):
    r = api_diff(*modules)
    assert not r and not r.ok
    assert details(r, "renamed").details == ["parameter 1: ref names it `size`, impl `n_bytes`"]
    assert details(r, "parse").details == ["`strict`: keyword-only in ref, positional or keyword in impl",
                                           "`encoding`: default 'utf-8' in ref, 'latin-1' in impl"]
    dump = details(r, "dump").details
    assert "`indent`: default 2 in ref, 4 in impl" in dump
    assert "`sort_keys`: positional in ref, keyword-only in impl" in dump
    assert not any("has no parameter `sort_keys`" in d for d in dump)  # not also called missing
    assert details(r, "varargs").details == ["**kwargs: only in ref"]
    assert details(r, "Box").details == ["impl has no parameter `label` (positional or keyword, optional)"]
    assert details(r, "Box.get").details == ["`default`: optional in ref, required in impl"]
    assert details(r, "Box.make").details == ["a staticmethod in ref, a method in impl"]
    assert details(r, "Box.size").status == "same"  # a property and a class attribute: both data
    assert details(r, "Failed").status == "same"  # exception classes: no constructor to read


def test_missing_extra_and_imported_names(modules):
    r = api_diff(*modules)
    status = {e.name: e.status for e in r.entries}
    assert status["only_ref"] == "missing" and status["Box.only_ref_method"] == "missing"
    assert status["extra_fn"] == "extra" and status["Box.extra_method"] == "extra"
    assert "exp" not in status and "Any" not in status  # imported into the reference, not its API


def test_identical_api_passes_and_formats(modules):
    r = api_diff(modules[0], modules[0])
    assert r.ok and bool(r) and "0 different" in str(r)
    r = api_diff(*modules)
    assert json.loads(r.to_json())["ok"] is False
    assert "| `renamed` | function | different |" in r.to_markdown()


def test_real_classes():
    class Buffer:  # a port of io.BytesIO with other parameter names
        def __init__(self, data=None):
            pass

        def read(self, n_bytes=None):
            pass

    r = api_diff(io.BytesIO, Buffer)
    read = details(r, "BytesIO.read").details
    assert "parameter 1: ref names it `size`, impl `n_bytes`" in read
    assert details(r, "BytesIO.getvalue").status == "missing"


def test_other_python_and_command_line(modules, capsys):
    ref, impl = modules
    r = api_diff(in_python(sys.executable, ref), impl)
    assert "(in " in r.ref_name and details(r, "renamed").status == "different"
    assert main(["api", ref, impl]) == 1
    assert "missing in impl" in capsys.readouterr().out
    assert main(["api", ref, ref, "--format", "json"]) == 0
    assert main(["api", ref, f"{impl}:Box"]) == 2


def test_all_defines_the_api(tmp_path):
    (tmp_path / "with_all.py").write_text(
        "import functools\n__all__ = ['part', 'f']\n"
        "def _base(a, b, c=3): return a\npart = functools.partial(_base, 1)\n"
        "def f(x): ...\ndef helper(y): ...\nclass Internal: ...\n")
    (tmp_path / "port.py").write_text("def part(b, c=3): ...\ndef f(x): ...\n")
    r = api_diff(str(tmp_path / "with_all.py"), str(tmp_path / "port.py"))
    assert r.ok and {e.name for e in r.entries} == {"part", "f"}, r


def test_sentinel_defaults_with_addresses_match_across_processes(tmp_path, monkeypatch):
    # numpy.errstate: a default `<_unspecified object at 0x7f...>` has another address in each process
    (tmp_path / "sentinel_mod.py").write_text(
        "class _Unset:\n    pass\n_UNSET = _Unset()\ndef f(x, call=_UNSET): ...\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert api_diff(in_python(sys.executable, "sentinel_mod"), "sentinel_mod").ok
