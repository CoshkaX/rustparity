import json

import pytest

from rustparity import match_functions, scan
from rustparity.cli import main

REF = '''
from math import sqrt
from typing import List

def total(xs: List[int]) -> int:
    return sum(xs)

def double(x: int) -> int:
    return 2 * x

def nohints(x):
    return x

def only_in_ref(x: int) -> int:
    return x

def _private(x: int) -> int:
    return x

class Thing:
    pass
'''

IMPL = '''
from typing import List

def total(xs: List[int]) -> int:
    return sum(abs(x) for x in xs)   # wrong for negatives

def double(x: int) -> int:
    return x + x

def nohints(x):
    return x

def extra(x: int) -> int:
    return x
'''


@pytest.fixture
def mods(tmp_path, request):
    stem = request.node.name.replace("[", "_").replace("]", "_")
    ref = tmp_path / f"ref_{stem}.py"
    impl = tmp_path / f"impl_{stem}.py"
    ref.write_text(REF)
    impl.write_text(IMPL)
    return str(ref), str(impl)


def test_match_functions(mods):
    pairs, missing, extra = match_functions(*mods)
    assert [p[0] for p in pairs] == ["double", "nohints", "total"]  # no sqrt, List, _private, Thing
    assert missing == ["only_in_ref"]
    assert "extra" in extra and "List" not in [p[0] for p in pairs]
    pairs, _, _ = match_functions(*mods, only=["double"])
    assert [p[0] for p in pairs] == ["double"]
    with pytest.raises(ValueError, match="not public functions"):
        match_functions(*mods, only=["nope"])


def test_scan_report(mods):
    r = scan(*mods, n=100, bench=False)
    status = {e.name: e.status for e in r.entries}
    assert status == {"double": "pass", "nohints": "skipped", "total": "fail"}
    assert not r.ok and not r.strict_ok and r.counts() == {"pass": 1, "fail": 1, "skipped": 1}
    total = next(e for e in r.entries if e.name == "total").report
    assert total.mismatches[0].case.args == ([-1],)  # shrunk
    text = str(r)
    assert "[FAIL] scan" in text and "not in implementation: only_in_ref" in text
    md = r.to_markdown()
    assert md.startswith("### ❌ Scan") and "| `double` | ✅ pass |" in md
    d = json.loads(r.to_json())
    assert d["counts"]["fail"] == 1 and d["missing_in_impl"] == ["only_in_ref"]


def test_scan_overrides_exclude_and_strict(mods):
    r = scan(*mods, exclude=["total"], overrides={"nohints": {"inputs": [1, 2]}}, bench=False)
    assert r.ok and {e.name: e.status for e in r.entries} == {"double": "pass", "nohints": "pass"}
    assert not r.strict_ok  # only_in_ref is missing from the implementation
    r = scan(*mods, only=["double"], bench=False)
    assert r.ok and r.strict_ok
    with pytest.raises(ValueError, match="not being checked"):
        scan(*mods, overrides={"typo": {}})


def test_cli_scan(mods, capsys):
    ref, impl = mods
    assert main(["scan", ref, impl, "-n", "50", "--no-bench"]) == 1
    assert "[FAIL] scan" in capsys.readouterr().out
    assert main(["scan", ref, impl, "--only", "double", "--no-bench"]) == 0
    assert main(["scan", ref, impl, "--exclude", "total", "--no-bench", "--strict"]) == 1
    capsys.readouterr()
    assert main(["scan", ref, impl, "--only", "double", "--format", "json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is True and d["counts"] == {"pass": 1, "fail": 0, "skipped": 0}
    assert main(["scan", ref, "no_such_module_xyz"]) == 2
    assert "error:" in capsys.readouterr().err


def test_only_accepts_functions_whose_module_points_elsewhere():
    # rapidfuzz's pure-Python functions report the public module as their __module__
    import types
    from rustparity import scan
    ref = types.ModuleType("ref_elsewhere")
    impl = types.ModuleType("impl_elsewhere")
    exec("def distance(a: str, b: str) -> int:\n    return abs(len(a) - len(b))\n", ref.__dict__)
    ref.distance.__module__ = "somewhere.public"
    impl.distance = ref.distance
    assert [e.name for e in scan(ref, impl).entries] == []  # not defined here: not picked by default
    rep = scan(ref, impl, only=["distance"], n=20, bench=False)
    assert [e.name for e in rep.entries] == ["distance"] and rep.ok
