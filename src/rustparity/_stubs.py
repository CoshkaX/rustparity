"""Read parameter type hints from ``.pyi`` stub files.

Compiled functions (PyO3, Cython, C extensions) carry no annotations at runtime, but
packages often ship a stub file next to the extension module (``_core.pyi``) or as
``__init__.pyi``. This module finds that file, parses it with :mod:`ast` (nothing in the
stub is executed except its imports) and evaluates the parameter annotations.
"""

from __future__ import annotations

import ast
import builtins
import collections.abc
import functools
import importlib
import importlib.util
import inspect
import sys
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_MISSING = object()


@dataclass
class StubParam:
    name: str
    kind: inspect._ParameterKind
    hint: Any  # _MISSING when the stub has no annotation
    required: bool


class StubError(Exception):
    """The stub exists but cannot be used for this function (message says why)."""


def _module_file(name: str) -> Path | None:
    mod = sys.modules.get(name)
    file = getattr(mod, "__file__", None)
    if file is None:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, AttributeError):
            spec = None
        file = getattr(spec, "origin", None) if spec is not None else None
        if file in (None, "built-in", "frozen"):
            return None
    return Path(file)


def candidate_stubs(fn: Callable) -> list[Path]:
    """Stub files that may describe ``fn``, most specific first (only existing files)."""
    module = getattr(fn, "__module__", None)
    if not isinstance(module, str) or not module:
        self_mod = getattr(fn, "__self__", None)  # PyO3 functions: __self__ is the module
        module = getattr(self_mod, "__name__", None) if inspect.ismodule(self_mod) else None
    if not module:
        return []
    found: list[Path] = []

    def add(p: Path) -> None:
        if p.is_file() and p not in found:
            found.append(p)

    parts = module.split(".")
    for i in range(len(parts), 0, -1):  # "pkg._core" -> try pkg._core, then pkg
        name = ".".join(parts[:i])
        file = _module_file(name)
        if file is not None:
            stem = file.name.split(".")[0]  # _core.cpython-312-x86_64-linux-gnu.so -> _core
            if stem == "__init__":
                add(file.parent / "__init__.pyi")
            else:
                add(file.parent / f"{stem}.pyi")
                add(file.parent / stem / "__init__.pyi")
        # PEP 561 stub-only package: pkg-stubs/_core.pyi or pkg-stubs/__init__.pyi
        rest = parts[1:i]
        for entry in sys.path:
            base = Path(entry or ".") / f"{parts[0]}-stubs"
            if base.is_dir():
                add(base.joinpath(*rest).with_suffix(".pyi") if rest else base / "__init__.pyi")
                add(base.joinpath(*rest, "__init__.pyi"))
    return found


def _namespace(tree: ast.Module, stub: Path, runtime_module: Any) -> dict[str, Any]:
    ns: dict[str, Any] = dict(vars(builtins))
    ns.update({k: getattr(typing, k) for k in typing.__all__})
    ns.update({k: getattr(collections.abc, k) for k in collections.abc.__all__})
    ns["typing"] = typing
    package = getattr(runtime_module, "__package__", None) or getattr(runtime_module, "__name__", None)
    for node in tree.body:
        try:
            if isinstance(node, ast.Import):
                for a in node.names:
                    mod = importlib.import_module(a.name)
                    if a.asname:
                        ns[a.asname] = mod
                    else:
                        top = a.name.split(".")[0]
                        ns[top] = importlib.import_module(top)
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                name = "." * node.level + (node.module or "")
                if node.module in ("typing_extensions",):
                    try:
                        mod = importlib.import_module(name)
                    except ImportError:
                        mod = typing
                else:
                    mod = importlib.import_module(name, package if node.level else None)
                for a in node.names:
                    if a.name == "*":
                        continue
                    if hasattr(mod, a.name):
                        ns[a.asname or a.name] = getattr(mod, a.name)
            elif isinstance(node, ast.ClassDef) and runtime_module is not None:
                if hasattr(runtime_module, node.name):  # a class the stub declares: use the real one
                    ns[node.name] = getattr(runtime_module, node.name)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                ns[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(stub), "eval"), ns)
            elif (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                  and node.value is not None):
                ns[node.target.id] = eval(compile(ast.Expression(node.value), str(stub), "eval"), ns)
            elif sys.version_info >= (3, 12) and isinstance(node, ast.TypeAlias) and not node.type_params:
                ns[node.name.id] = eval(compile(ast.Expression(node.value), str(stub), "eval"), ns)
        except Exception:  # noqa: BLE001 - an unusable line only matters if a parameter needs it
            continue
    return ns


def _find_def(tree: ast.Module, qualname: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    *owners, name = qualname.split(".")
    body = tree.body
    for owner in owners:
        cls = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == owner), None)
        if cls is None:
            return []
        body = cls.body
    return [n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]


def _is_overload(node: ast.AST) -> bool:
    for d in getattr(node, "decorator_list", []):
        target = d.attr if isinstance(d, ast.Attribute) else getattr(d, "id", None)
        if target == "overload":
            return True
    return False


def _qualname(fn: Callable) -> str | None:
    q = getattr(fn, "__qualname__", None)
    if not isinstance(q, str) or "<" in q:  # e.g. a function defined inside another one
        q = getattr(fn, "__name__", None)
    return q if isinstance(q, str) and "<" not in q else None


@functools.lru_cache(maxsize=64)
def _parse(path: str, _mtime_ns: int) -> ast.Module:
    """Parsed stub, cached per file and modification time (``scan`` reads one stub per function)."""
    return ast.parse(Path(path).read_text(encoding="utf-8"), path)


def stub_params(fn: Callable, stub: str | Path | None = None) -> tuple[Path, list[StubParam]] | None:
    """Parameters of ``fn`` as declared in a stub file, or None when no stub declares it.

    ``stub`` is an explicit .pyi path; otherwise stubs are looked up next to ``fn``'s module.
    Raises StubError when the stub declares the function in a way that cannot be used.
    """
    qualname = _qualname(fn)
    if qualname is None:
        return None
    paths = [Path(stub)] if stub is not None else candidate_stubs(fn)
    if stub is not None and not paths[0].is_file():
        raise FileNotFoundError(f"no such stub file: {stub}")
    for path in paths:
        try:
            tree = _parse(str(path), path.stat().st_mtime_ns)
        except (OSError, SyntaxError, ValueError):
            continue
        defs = _find_def(tree, qualname)
        if not defs and "." in qualname:  # e.g. a method looked up by its plain name in a flat stub
            defs = _find_def(tree, qualname.rsplit(".", 1)[1])
        if not defs:
            continue
        plain = [d for d in defs if not _is_overload(d)]
        if not plain:
            raise StubError(f"{path.name}: {qualname} has only @overload signatures; pass `inputs=` "
                            "or `strategies=`")
        node = plain[-1]
        runtime_module = sys.modules.get(getattr(fn, "__module__", "") or "")
        if runtime_module is None and inspect.ismodule(getattr(fn, "__self__", None)):
            runtime_module = fn.__self__
        ns = _namespace(tree, path, runtime_module)
        return path, _params(node, ns, fn, path)
    return None


def _params(node: ast.FunctionDef | ast.AsyncFunctionDef, ns: dict, fn: Callable, path: Path) -> list[StubParam]:
    a = node.args
    positional = [*a.posonlyargs, *a.args]
    n_required_pos = len(positional) - len(a.defaults)
    out: list[StubParam] = []
    P = inspect.Parameter
    for i, arg in enumerate(positional):
        kind = P.POSITIONAL_ONLY if i < len(a.posonlyargs) else P.POSITIONAL_OR_KEYWORD
        out.append(StubParam(arg.arg, kind, _eval(arg.annotation, ns, path), i < n_required_pos))
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        out.append(StubParam(arg.arg, P.KEYWORD_ONLY, _eval(arg.annotation, ns, path), default is None))
    bound = getattr(fn, "__self__", None)
    if out and out[0].name in ("self", "cls") and bound is not None and not inspect.ismodule(bound):
        out = out[1:]  # bound method: the stub lists self, the callable does not take it
    return out


def _eval(annotation: ast.expr | None, ns: dict, path: Path) -> Any:
    if annotation is None:
        return _MISSING
    expr = annotation
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):  # "list[int]"
        try:
            expr = ast.parse(expr.value, mode="eval").body
        except SyntaxError:
            raise StubError(f"{path.name}: cannot parse the annotation {annotation.value!r}") from None
    try:
        return eval(compile(ast.Expression(expr), str(path), "eval"), ns)
    except Exception as exc:  # noqa: BLE001
        raise StubError(f"{path.name}: cannot evaluate the annotation {ast.unparse(expr)!r} "
                        f"({type(exc).__name__}: {exc})") from None
