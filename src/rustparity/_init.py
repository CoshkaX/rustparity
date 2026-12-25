"""``rustparity init``: find the Python originals of a package's compiled functions and classes, and
write a pytest file that compares them.

Nothing is called while looking. The source files are only read, and a Python module is imported
only when it defines something that a compiled module has too.
"""

from __future__ import annotations

import ast
import enum
import importlib.machinery
import importlib.util
import inspect
import os
import pkgutil
import re
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import __version__
from ._loading import defined_in, load_module
from ._text import message

_SKIP = re.compile(r"(tests?|testing|conftest|__main__|setup|test_.*|.*_test|benchmarks?)$")
_EXTENSIONS = tuple(importlib.machinery.EXTENSION_SUFFIXES)


class NothingFound(ValueError):
    """There is no pair to compare; the message says what to do."""


@dataclass
class Pair:
    """A Python module and a compiled one that share names."""

    ref: str
    impl: str
    functions: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    exclude: dict[str, str] = field(default_factory=dict)  # functions left out on purpose -> why
    only: bool = False  # the test must name its functions: more or others would be found by default
    no_inputs: dict[str, str] = field(default_factory=dict)  # name -> why no input can be generated


@dataclass
class _Found:
    compiled: dict[str, types.ModuleType] = field(default_factory=dict)
    sources: dict[str, Path] = field(default_factory=dict)  # Python modules, not imported yet


# ---- looking ----

def find_pairs(package: str) -> tuple[list[Pair], list[str]]:
    """The pairs of modules inside ``package`` worth comparing, and notes about what was left out."""
    if package.endswith(".py") or ":" in package:
        raise ValueError(f"init needs the name of an installed package, or two modules: "
                         f"rustparity init REF_MODULE IMPL_MODULE (got {package!r})")
    package = package.replace("-", "_")  # markdown-it-pyrs on PyPI is markdown_it_pyrs in Python
    root = load_module(package)
    found, notes = _modules(root), []
    if not found.compiled:
        where = next(iter(getattr(root, "__path__", [])), None) or getattr(root, "__file__", None)
        raise NothingFound(f"no compiled module found in {package}{f' ({where})' if where else ''}. If the Rust version is another package: "
                           f"rustparity init {package} THE_RUST_MODULE")
    names = _compiled_members(found)
    wanted = {n for by_name in names.values() for n in by_name}
    defined = {name: _defined_names(path) & wanted for name, path in found.sources.items()}

    pairs: list[Pair] = []
    left_out: dict[str, str] = {}  # name -> why, unless another module turns out to have an original
    for impl_name, members in names.items():
        # a name defined in several Python modules belongs to the one that shares most names
        modules = sorted((m for m in defined if defined[m] & set(members)),
                         key=lambda m: (-len(defined[m] & set(members)), len(m), m))
        taken: set[str] = set()
        for ref_name in modules:
            shared = sorted((defined[ref_name] & set(members)) - taken)
            if not shared:
                continue
            try:
                ref = load_module(ref_name)
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - an optional dependency is missing, ...
                notes.append(f"{ref_name} could not be imported ({type(exc).__name__}: {message(exc)})")
                continue
            pair = _pair(ref, found.compiled[impl_name], ref_name, impl_name, shared, found, left_out)
            if pair is not None:
                taken |= {*pair.functions, *pair.classes}
                pairs.append(pair)
    compared = {n for pair in pairs for n in (*pair.functions, *pair.classes)}
    notes += [why for name, why in left_out.items() if name not in compared]
    if not pairs:
        listed = ", ".join(sorted(found.compiled)[:5])
        why = "".join(f"\n  - {n}" for n in notes)
        raise NothingFound(f"{package} has compiled code ({listed}), but no Python version of the same functions "
                           f"to compare it with. If that is another module or file: "
                           f"rustparity init REF_MODULE {sorted(found.compiled)[0]}{why}")
    return pairs, notes


def pair_of(ref: str, impl: str) -> tuple[list[Pair], list[str]]:
    """The pair for two given modules (names or .py files)."""
    ref_mod, impl_mod = load_module(ref), load_module(impl)
    if ref_mod is impl_mod or (ref.endswith(".py") and Path(ref).resolve() == Path(impl).resolve()):
        raise ValueError(f"{ref} and {impl} are the same module")
    left_out: dict[str, str] = {}
    file = getattr(ref_mod, "__file__", None) or ""
    written_here = _defined_names(Path(file)) if file.endswith(".py") else set()
    impl_names = _public(impl_mod)
    shared = [n for n, value in sorted(_public(ref_mod).items()) if n in impl_names and
              (n in written_here or defined_in(getattr(value, "__module__", None), ref_mod.__name__))]
    found = _Found({impl: impl_mod})
    pair = _pair(ref_mod, impl_mod, ref, impl, shared, found, left_out)
    notes = list(left_out.values())
    if pair is None:
        why = "".join(f"\n  - {n}" for n in notes)
        raise NothingFound(f"{ref} and {impl} have no public functions or classes in common{why}")
    return [pair], notes


def _modules(root: types.ModuleType) -> _Found:
    """The compiled modules and the Python source files of a package."""
    found = _Found()
    names: list[str] = []
    for name, spec in [(root.__name__, root.__spec__), *_specs(getattr(root, "__path__", ()), root.__name__)]:
        origin = getattr(spec, "origin", None) or ""
        if origin.endswith(_EXTENSIONS):
            names.append(name)
        elif origin.endswith(".py"):
            found.sources[name] = Path(origin)
    # loaded in a way that leaves no file in the package folder (an import hook, an editable install)
    for name, mod in list(sys.modules.items()):
        if name.startswith(root.__name__ + ".") and str(getattr(mod, "__file__", None) or "").endswith(_EXTENSIONS):
            names.append(name)
    for name in dict.fromkeys(names):
        try:
            _add_compiled(found, name, load_module(name))
        except (Exception, SystemExit):  # noqa: BLE001 - built for another system or Python version
            continue
    return found


def _specs(path: Iterable[str], prefix: str, depth: int = 0) -> Iterator[tuple[str, Any]]:
    for info in pkgutil.iter_modules(path):
        if _SKIP.fullmatch(info.name):
            continue
        name = f"{prefix}.{info.name}"
        try:
            spec = info.module_finder.find_spec(name, None)  # type: ignore[call-arg]
        except Exception:  # noqa: BLE001
            continue
        if spec is None:
            continue
        yield name, spec
        if spec.submodule_search_locations and depth < 10:
            yield from _specs(spec.submodule_search_locations, name, depth + 1)


def _add_compiled(found: _Found, name: str, module: types.ModuleType) -> None:
    if name in found.compiled or any(m is module for m in found.compiled.values()):
        return
    found.compiled[name] = module
    for attr, value in list(vars(module).items()):  # PyO3 submodules exist only as attributes
        if isinstance(value, types.ModuleType) and not attr.startswith("_") \
                and getattr(value, "__file__", None) is None and value.__name__ not in sys.builtin_module_names \
                and getattr(value, "__spec__", None) is None:
            _add_compiled(found, f"{name}.{attr}", value)


def _compiled_members(found: _Found) -> dict[str, dict[str, Any]]:
    """What each compiled module has to compare. What it only imported (functools.partial, Python
    functions) doesn't count, and something that several of them share belongs to the one it names
    as its own, or the first."""
    compiled = {id(m) for m in found.compiled.values()}
    out: dict[str, dict[str, Any]] = {name: {} for name in found.compiled}
    owner: dict[int, str] = {}
    everything = [(name, attr, value) for name, mod in found.compiled.items() for attr, value in _public(mod).items()
                  if not isinstance(value, types.FunctionType) and not _imported(value, name, compiled)]
    for name, _, value in everything:
        if id(value) not in owner or getattr(value, "__module__", None) == name:
            owner[id(value)] = name
    for name, attr, value in everything:
        if owner[id(value)] == name:
            out[name][attr] = value
    return out


def _imported(value: Any, into: str, compiled: set[int]) -> bool:
    """Whether a compiled module has this only because it imported it from another package."""
    home = getattr(value, "__module__", None)
    if not isinstance(home, str) or home.split(".")[0] == into.split(".")[0]:
        return False
    module = sys.modules.get(home)
    return module is not None and id(module) not in compiled \
        and getattr(module, getattr(value, "__name__", ""), None) is value


def _public(module: types.ModuleType) -> dict[str, Any]:
    """Functions and classes worth comparing."""
    out = {}
    for name, value in list(vars(module).items()):
        if name.startswith("_") or name == "main" or not callable(value) or isinstance(value, types.ModuleType):
            continue  # every program has its own main()
        if isinstance(value, type) and issubclass(value, (BaseException, enum.Enum)):
            continue
        out[name] = value
    return out


def _defined_names(path: Path) -> set[str]:
    """Names of the functions and classes that a source file defines at the top level."""
    from ._stubs import _statements
    try:
        tree = ast.parse(path.read_bytes())
        return {node.name for node in _statements(tree.body)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    except (OSError, SyntaxError, ValueError, RecursionError):
        return set()


def _pair(ref: types.ModuleType, impl: types.ModuleType, ref_name: str, impl_name: str, shared: list[str],
          found: _Found, left_out: dict[str, str]) -> Pair | None:
    from .scan import match_functions
    pair = Pair(ref_name, impl_name)
    for name in shared:
        r, i = getattr(ref, name, None), getattr(impl, name, None)
        if r is None or i is None:
            continue
        if r is i:
            why = f"{ref_name}.{name} is the compiled one itself"
        elif isinstance(r, type) != isinstance(i, type):
            why = f"{name} is a class in only one of {ref_name} and {impl_name}"
        elif _uses_compiled(r, found):
            why = f"{ref_name}.{name} calls the compiled code itself"
        else:
            (pair.classes if isinstance(r, type) else pair.functions).append(name)
            continue
        left_out.setdefault(name, why)
        if not isinstance(r, type):
            pair.exclude[name] = why
    if not pair.functions and not pair.classes:
        return None
    default = {n for n, _, _ in match_functions(ref, impl)[0]}
    pair.exclude = {n: why for n, why in pair.exclude.items() if n in default}
    pair.only = default - set(pair.exclude) != set(pair.functions)
    for name in pair.functions + pair.classes:
        problem = _input_problem(getattr(ref, name), getattr(impl, name))
        if problem:
            pair.no_inputs[name] = problem
    return pair


def _uses_compiled(obj: Any, found: _Found) -> bool:
    """Whether Python code hands its work to the compiled module: a wrapper, not an original."""
    modules = {id(m) for m in found.compiled.values()}
    members = {id(v) for by_name in _compiled_members(found).values() for v in by_name.values()}
    if isinstance(obj, type):
        if any(id(klass) in members for klass in obj.__mro__):
            return True
        functions = [getattr(m, "__func__", getattr(m, "fget", m)) for m in vars(obj).values()]
    else:
        functions = [obj]
    for fn in functions:
        fn = inspect.unwrap(fn) if callable(fn) else fn
        code, scope = getattr(fn, "__code__", None), getattr(fn, "__globals__", {})
        codes = [code] if isinstance(code, types.CodeType) else []
        while codes:
            code = codes.pop()
            codes += [c for c in code.co_consts if isinstance(c, types.CodeType)]
            if any(id(scope.get(n)) in modules or id(scope.get(n)) in members for n in code.co_names):
                return True
    return False


def _input_problem(ref: Any, impl: Any) -> str:
    """Why no inputs can be generated ("" when they can)."""
    from .classes import _plan
    from .runner import _generate_cases
    try:
        if isinstance(ref, type):
            _plan([ref, impl], None, ())
        else:
            _generate_cases(ref, impl, 5, 0, None, None, None)
    except Exception as exc:  # noqa: BLE001 - whatever is odd about one function, the others matter
        text = re.split(r"(?:;|\.) (?:pass|Pass|Annotate|Add) ", " ".join(str(exc).split()))[0]
        return text if text.startswith(ref.__name__) else f"{ref.__name__}: {text}"
    return ""


# ---- writing ----

def render(pairs: list[Pair], command: str, path: Path | None = None) -> str:
    """The text of the test file. ``path``: where it will be, for relative paths to .py files."""
    folder = path.resolve().parent if path is not None else Path.cwd()
    name = shown_path(path) if path is not None else "test_parity.py"
    command = command.replace("\\", "/")  # in a docstring, C:\\users would be an escape

    def spec(module: str) -> str:
        if not module.endswith(".py"):
            return _quote(module)
        try:
            rel = os.path.relpath(Path(module).resolve(), folder).replace(os.sep, "/")
        except ValueError:  # on another drive (Windows)
            return _quote(Path(module).resolve().as_posix())
        return f"f{_quote('{HERE}/' + rel.replace('{', '{{').replace('}', '}}'))}"

    parts, slugs = [], set()  # type: ignore[var-annotated]
    for pair in pairs:
        slug = _slug(pair, slugs) if len(pairs) > 1 else ""
        ref, impl = spec(pair.ref), spec(pair.impl)
        if pair.functions:
            parts.append(_functions_test(pair, f"test_{slug}functions", ref, impl))
        if pair.classes:
            parts.append(_classes_test(pair, f"test_{slug}classes", ref, impl))
    body = "\n\n\n".join(parts)
    head = ['"""Does the compiled code do the same as the Python original?', "",
            f"Written by `{command}` (rustparity {__version__}). It is yours now: edit it as you like.", "",
            f"    pytest {name}                        # 200 generated inputs per function",
            f"    pytest {name} --rustparity-n 5000    # more of them",
            f"    pytest {name} --rustparity-time 60   # search every function for a minute",
            '"""', ""]
    if "{HERE}" in body:
        head += ["from pathlib import Path", ""]
    if "@pytest." in body:
        head += ["import pytest", ""]
    if "parity_tests(" in body:
        head += ["from rustparity import parity_tests", ""]
    if "{HERE}" in body:
        head += ["HERE = Path(__file__).parent", ""]
    return "\n".join(head) + "\n" * (2 if body.startswith("@") else 1) + body + "\n"


def shown_path(path: Path) -> str:
    """The path as an argument of a command."""
    text = path.as_posix()
    return f'"{text}"' if any(char.isspace() for char in text) else text


def count(pair: Pair) -> str:
    """``3 functions and 1 class``"""
    parts = []
    for n, one, many in ((len(pair.functions), "function", "functions"), (len(pair.classes), "class", "classes")):
        if n:
            parts.append(f"{n} {one if n == 1 else many}")
    return " and ".join(parts)


def _functions_test(pair: Pair, name: str, ref: str, impl: str) -> str:
    lines = [f"{name} = parity_tests(", f"    {ref},  # the Python original", f"    {impl},  # the compiled version"]
    if pair.only:
        lines += ["    only=[", *(f"        {_quote(n)}," for n in pair.functions), "    ],"]
    elif pair.exclude:
        lines += ["    exclude=[", *(f"        {_quote(n)},  # {_comment(why)}" for n, why in pair.exclude.items()), "    ],"]
    missing = [n for n in pair.functions if n in pair.no_inputs]
    if missing:
        lines += ["    overrides={",
                  "        # rustparity can't make up inputs for these, so they are skipped until you give some:"]
        for n in missing:
            lines += [f"        # {_comment(pair.no_inputs[n])}",
                      f'        # {_quote(n)}: {{"inputs": [("first", "call"), ("second", "call")]}},']
        lines += ["    },"]
    return "\n".join([*lines, ")"])


def _classes_test(pair: Pair, name: str, ref: str, impl: str) -> str:
    usable = [n for n in pair.classes if n not in pair.no_inputs]
    lines = []
    if len(usable) < len(pair.classes):
        lines.append("# rustparity can't make up constructor arguments for these; give some to test them:")
        for n in pair.classes:
            if n in pair.no_inputs:
                lines += [f"# {_comment(pair.no_inputs[n])}",
                          f"# def test_{n}(parity):",
                          f"#     parity.check_class({_member(ref, n)}, {_member(impl, n)}, init=[(...,)])"]
        lines += [""] * (2 if usable else 0)
    if usable:
        lines += ['@pytest.mark.parametrize("name", [', *(f"    {_quote(n)}," for n in usable), "])",
                  f"def {name}(parity, name):",
                  "    # random sequences of method calls on one object of each",
                  f"    parity.check_class({_member(ref, '{name}')}, {_member(impl, '{name}')})"]
    return "\n".join(lines)


def _member(module: str, name: str) -> str:
    """The code of a "module:name" string; ``name`` may be a ``{placeholder}``."""
    text = module[:-1] + f":{name}\""
    return text if text.startswith("f") or "{" not in name else "f" + text


def _quote(text: str) -> str:
    import json
    return json.dumps(text, ensure_ascii=False)


def _comment(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 200 else text[:197] + "..."


def _slug(pair: Pair, used: set[str]) -> str:
    """A short name for a pair that no other pair has: ``fuzz_`` for pkg.fuzz_py / pkg.fuzz_cpp."""
    def clean(module: str) -> str:
        stem = Path(module).stem if module.endswith(".py") else module.rsplit(".", 1)[-1]
        return re.sub(r"\W", "_", stem).strip("_").lower()

    ref = clean(pair.ref)
    options = [re.sub(r"_?(py|python|pure|fallback|impl)$", "", ref), ref, f"{ref}_{clean(pair.impl)}"]
    options += [f"{ref}_{k}" for k in range(2, len(used) + 3)]
    slug = next(o for o in options if o and o not in used)
    used.add(slug)
    return slug + "_"
