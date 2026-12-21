"""0.6.4: a package that defines its API in a submodule (idna 2.x: everything in idna.core,
imported into idna, no __all__) lost every member in api_diff and scan."""

import sys

import pytest

from rustparity import api_diff, in_python, scan
from rustparity._loading import defined_in
from rustparity.scan import match_functions


@pytest.fixture
def packages(tmp_path, monkeypatch):
    old = tmp_path / "rp064_old"
    old.mkdir()
    (old / "core.py").write_text(
        "def encode(s: str, strict: bool = False) -> bytes:\n    return s.encode()\n"
        "def decode(b: bytes) -> str:\n    return b.decode()\n"
        "class CodecError(Exception):\n    pass\n")
    (old / "__init__.py").write_text(
        "from math import exp\nfrom rp064_oldplus import lookalike\nfrom .core import *\n")
    # same prefix, different module: still imported from elsewhere
    (tmp_path / "rp064_oldplus.py").write_text("def lookalike(x): ...\n")
    (tmp_path / "rp064_new.py").write_text(
        "def encode(s: str, strict: bool = False, *, uts46: bool = False) -> bytes:\n"
        "    return s.encode()\n"
        "def decode(b: bytes) -> str:\n    return b.decode().upper()\n"
        "class CodecError(Exception):\n    pass\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    return "rp064_old", "rp064_new"


def test_defined_in():
    assert defined_in("idna", "idna") and defined_in("idna.core", "idna")
    assert not defined_in("idnax", "idna") and not defined_in("math", "idna")
    assert not defined_in(None, "idna") and not defined_in(3, "idna")


@pytest.mark.parametrize("remote", [False, True])
def test_api_diff_keeps_members_of_submodules(packages, remote):
    old, new = packages
    ref = in_python(sys.executable, old) if remote else old
    r = api_diff(ref, new)
    names = {e.name: e.status for e in r.entries if "." not in e.name}
    assert names == {"encode": "different", "decode": "same", "CodecError": "same"}, r
    assert not r.ok  # a signature difference fails, as everywhere else


@pytest.mark.parametrize("remote", [False, True])
def test_scan_finds_functions_of_submodules(packages, remote):
    old, new = packages
    ref = in_python(sys.executable, old) if remote else old
    r = scan(ref, new, n=20, bench=False)
    assert [e.name for e in r.entries] == ["decode", "encode"], r
    assert not r.entries[0].report.ok and r.entries[1].report.ok


def test_imported_helpers_are_still_skipped(packages):
    old, new = packages
    pairs, missing, _ = match_functions(old, new)
    assert [p[0] for p in pairs] == ["decode", "encode"] and missing == []
