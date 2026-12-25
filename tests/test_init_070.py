"""0.7.0: rustparity init writes the parity tests of a package."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rustparity._init import NothingFound, find_pairs, render
from rustparity.cli import main

FAKE = '''
"""Makes PACKAGE._fast, which stands in for a compiled module that has no file in the package."""
import sys, types

class Builtin:  # callable, and not a Python function
    def __init__(self, fn):
        self.fn, self.__name__, self.__module__ = fn, fn.__name__, None
    def __call__(self, *args):
        return self.fn(*args)

def add(a, b): return a + b
def shout(s): return s.upper()
def untyped(x): return x
def helper(x): return x
def wrapped(x): return x
class Counter:
    def __init__(self, start): self.total = start
    def add(self, x):
        self.total += x
        return self.total
class NeedsHelp:
    def __init__(self, odd): pass
class PkgError(Exception): pass

fast = types.ModuleType("PACKAGE._fast")
fast.__file__ = "_fast.abi3.so" if sys.platform != "win32" else "_fast.pyd"
for f in (add, shout, untyped, wrapped):
    setattr(fast, f.__name__, Builtin(f))
fast.helper = helper  # a Python function it imported
import functools; fast.partial = functools.partial  # and something of the standard library
for c in (Counter, NeedsHelp, PkgError):
    c.__module__ = fast.__name__
fast.Counter, fast.NeedsHelp, fast.PkgError, fast.VERSION, fast._private = Counter, NeedsHelp, PkgError, 1, add
sys.modules[fast.__name__] = fast
'''
PYTHON = '''
from . import _fast
from functools import partial
def add(a: int, b: int) -> int: return partial(int.__add__, a)(b)
def partial_(x): return x
def shout(s: str) -> str: return s.upper() if s != "abc" else "?"
def untyped(x): return x
def helper(x: int) -> int: return x
def wrapped(x: int) -> int: return _fast.wrapped(x)
class Counter:
    def __init__(self, start: int) -> None: self.total = start
    def add(self, x: int) -> int:
        self.total += x
        return self.total
class NeedsHelp:
    def __init__(self, odd): pass
class PkgError(Exception): pass
'''


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A package with a fake compiled module, and the current folder next to it."""
    name = f"initpkg{len(sys.modules)}"
    folder = tmp_path / name
    (folder / "sub").mkdir(parents=True)
    (folder / "tests").mkdir()
    (tmp_path / f"fake_{name}.py").write_text(FAKE.replace("PACKAGE", name))
    (folder / "__init__.py").write_text(f"import fake_{name}\n_fast = fake_{name}.fast\n")
    (folder / "_pure.py").write_text(PYTHON)
    (folder / "sub" / "__init__.py").write_text("def add(a: int, b: int) -> int: return b + a\n")
    (folder / "unrelated.py").write_text("raise RuntimeError('must not be imported')\n")
    (folder / "broken.py").write_text("def add(:\n")
    (folder / "tests" / "__init__.py").write_text("raise RuntimeError('must not be imported')\ndef add(): pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    yield name
    for module in [m for m in sys.modules if m.split(".")[0] in (name, f"fake_{name}")]:
        del sys.modules[module]


def test_finds_the_pairs(package):
    pairs, notes = find_pairs(package)
    assert [(p.ref, p.impl) for p in pairs] == [(f"{package}._pure", f"{package}._fast")]
    assert pairs[0].functions == ["add", "shout", "untyped"] and pairs[0].classes == ["Counter", "NeedsHelp"]
    assert set(pairs[0].no_inputs) == {"untyped", "NeedsHelp"}
    assert set(pairs[0].exclude) == {"wrapped"}
    assert notes == [f"{package}._pure.wrapped calls the compiled code itself"]


def test_written_file_runs(package, capsys):
    assert main(["init", package]) == 0
    out = capsys.readouterr().out
    assert "wrote test_parity.py" in out and "3 functions and 2 classes (no inputs yet for 2 of them" in out
    text = Path("test_parity.py").read_text(encoding="utf-8")
    ast.parse(text)
    assert '        "add",\n' in text and "helper" not in text and "wrapped" not in text
    assert '# "untyped": {"inputs"' in text and "init=[(...,)]" in text
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path.cwd()), *sys.path])}

    def run(*args):
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_parity.py", *args],
                              capture_output=True, text=True, env=env).stdout
    result = run()
    assert "1 skipped" in result and "failed" not in result and "error" not in result, result
    assert "1 failed" in run("--rustparity-time", "3", "-k", "shout")


def test_wrappers_are_excluded(package):
    fake = Path(f"fake_{package}.py")
    fake.write_text(fake.read_text().replace("fast.helper = helper", ""))
    pairs, _ = find_pairs(package)
    assert not pairs[0].only and '        "wrapped",  # ' in render(pairs, "x")


def test_never_overwrites(package, capsys):
    Path("test_parity.py").write_text("mine")
    assert main(["init", package]) == 2
    assert "already exists" in capsys.readouterr().err and Path("test_parity.py").read_text() == "mine"
    assert main(["init", package, "--force"]) == 0
    assert "parity_tests(" in Path("test_parity.py").read_text(encoding="utf-8")
    assert main(["init", package, "-o", "new/dir/test_x.py"]) == 0 and Path("new/dir/test_x.py").exists()
    Path("tests").mkdir()
    assert main(["init", package]) == 0 and Path("tests/test_parity.py").exists()


def test_screen(package, capsys):
    assert main(["init", package, "-o", "-"]) == 0
    assert ast.parse(capsys.readouterr().out) and not Path("test_parity.py").exists()


def test_two_modules(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a dir").mkdir()
    (tmp_path / "init_one.py").write_text("from typing import List\ndef f(x: int) -> int: return x\ndef g(x: int): return x\n")
    (tmp_path / "init_two.py").write_text("from typing import List\ndef f(x): return x\n")
    assert main(["init", "init_one.py", "init_two.py", "-o", "a dir/test it.py"]) == 0
    assert 'now run: pytest "a dir/test it.py"' in capsys.readouterr().out
    text = (tmp_path / "a dir" / "test it.py").read_text(encoding="utf-8")
    assert 'f"{HERE}/../init_one.py"' in text and "only=" not in text and "List" not in text
    space: dict = {"__file__": str(tmp_path / "a dir" / "test it.py"), "__name__": "x"}
    exec(compile(text, "test it.py", "exec"), space)
    assert callable(space["test_functions"])


@pytest.mark.parametrize("args, says", [
    (["json"], "no compiled module"), (["im-portlib"], "im_portlib"), (["init_missing_package"], "init_missing_package"), (["math"], "math"),
    (["json", "json"], "same module"), (["json", "math"], "in common"), (["x.py"], "two modules"),
])
def test_errors_say_what_to_do(args, says, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init", *args]) == 2
    err = capsys.readouterr().err
    assert says in err and "Traceback" not in err and not list(tmp_path.iterdir())


def test_only_compiled(package):
    (Path(package) / "_pure.py").write_text("")
    (Path(package) / "sub" / "__init__.py").write_text("")
    with pytest.raises(NothingFound, match="rustparity init REF_MODULE"):
        find_pairs(package)


def test_windows_paths_in_the_docstring():
    ast.parse(render([], r"rustparity init C:\users\x.py mod"))


def test_modules_given_by_name():
    from rustparity import check, check_class
    assert check("math:sqrt", "math:sqrt", [4.0]).ok
    assert check_class("collections:OrderedDict", "collections:OrderedDict", methods=[], init=[()]).ok
    with pytest.raises(ValueError, match="module:function"):
        check("math", "math", [1])
