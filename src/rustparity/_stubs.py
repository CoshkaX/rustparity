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
import copy
import functools
import importlib
import importlib.util
import inspect
import sys
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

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


def _module_name(fn: Callable) -> str | None:
    """Module that defines ``fn``: its __module__, or for compiled functions and methods (which
    may not have one) the module they are bound to, or the module of their object's class."""
    module = getattr(fn, "__module__", None)
    if isinstance(module, str) and module:
        return module
    owner = getattr(fn, "__self__", None)
    if inspect.ismodule(owner):  # PyO3 functions: __self__ is the module
        return owner.__name__
    klass = getattr(fn, "__objclass__", None) or (type(owner) if owner is not None else None)
    module = getattr(klass, "__module__", None)
    return module if isinstance(module, str) and module else None


def candidate_stubs(fn: Callable) -> list[Path]:
    """Stub files that may describe ``fn``, most specific first (only existing files)."""
    module = _module_name(fn)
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


class _LazyNames(dict):
    """Names visible in a stub, resolved only when an annotation uses them.

    A stub often imports far more than one function needs (numpy's imports dozens of modules);
    importing only what the evaluated annotations refer to keeps this fast and free of side effects.
    """

    def __init__(self, tree: ast.Module, stub: Path, runtime_module: Any):
        super().__init__()
        self.stub, self.runtime_module = stub, runtime_module
        self.package = (getattr(runtime_module, "__package__", None)
                        or getattr(runtime_module, "__name__", None))
        self.bindings: dict[str, list[ast.stmt]] = {}
        for node in _statements(tree.body):  # the last binding of a name wins, as when a module runs
            for name in _bound_names(node):
                self.bindings.setdefault(name, []).append(node)
        self.resolving: set[str] = set()

    def __missing__(self, name: str) -> Any:
        if name in self.bindings and name not in self.resolving:
            # the last binding that works: `try: from a import X / except ImportError: X = int`
            for node in reversed(self.bindings[name]):
                self.resolving.add(name)
                try:
                    value = self._resolve(name, node)
                except Exception:  # noqa: BLE001 - fall back to the defaults below
                    value = _UNRESOLVED
                finally:
                    self.resolving.discard(name)
                if value is not _UNRESOLVED:
                    self[name] = value
                    return value
        if name == "typing":
            return typing
        if name in typing.__all__:
            return getattr(typing, name)
        if name in collections.abc.__all__:
            return getattr(collections.abc, name)
        raise KeyError(name)

    def _eval(self, expr: ast.expr) -> Any:
        return eval(compile(ast.Expression(expr), str(self.stub), "eval"), _BUILTINS, self)

    def _resolve(self, name: str, node: ast.stmt) -> Any:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname == name:
                    return importlib.import_module(a.name)
                if a.asname is None and a.name.split(".")[0] == name:
                    importlib.import_module(a.name)  # `import numpy.typing` also binds numpy
                    return importlib.import_module(name)
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if (a.asname or a.name) != name:
                    continue
                module = "." * node.level + (node.module or "")
                try:
                    mod = importlib.import_module(module, self.package if node.level else None)
                except ImportError:
                    if node.module != "typing_extensions":
                        raise
                    mod = typing
                try:
                    return getattr(mod, a.name)
                except AttributeError:  # `from pkg import submodule`
                    return importlib.import_module(f"{mod.__name__}.{a.name}")
        if isinstance(node, ast.ClassDef):  # a class the stub declares: use the real one
            return getattr(self.runtime_module, name)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                # a quoted alias (`Number: TypeAlias = "int | float"`) names a type, like a quoted annotation
                try:
                    value = ast.parse(value.value, mode="eval").body
                except SyntaxError:
                    return value.value  # a plain string, such as __version__
            return self._eval(value)
        if sys.version_info >= (3, 12) and isinstance(node, ast.TypeAlias) and not node.type_params:
            return self._eval(node.value)
        return _UNRESOLVED


def _statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """The statements of a stub that count here: the branch of ``if sys.version_info >= ...`` or
    ``if TYPE_CHECKING:`` that type checkers would take (both when that can't be told)."""
    for node in body:
        if isinstance(node, ast.If):
            try:
                taken = eval(compile(ast.Expression(node.test), "<stub>", "eval"),  # noqa: S307
                             {"__builtins__": {}, "sys": sys, "typing": _Checking, "TYPE_CHECKING": True})
            except Exception:  # noqa: BLE001
                yield from _statements(node.orelse)
                taken = True
            yield from _statements(node.body if taken else node.orelse)
        elif isinstance(node, ast.Try):
            for part in (*(h.body for h in node.handlers), node.orelse, node.body):
                yield from _statements(part)  # the names of the `try` body win
        else:
            yield node


class _Checking:
    TYPE_CHECKING = True


class _Unquote(ast.NodeTransformer):
    """Quoted parts of an annotation as expressions: ``list["Item"]`` -> ``list[Item]``."""

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        name = node.value.attr if isinstance(node.value, ast.Attribute) else getattr(node.value, "id", "")
        if name == "Literal":
            return node  # its strings are values
        if name == "Annotated" and isinstance(node.slice, ast.Tuple) and node.slice.elts:
            node.slice.elts[0] = self.visit(node.slice.elts[0])
            return node
        node.slice = self.visit(node.slice)
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        return node  # TypeVar("T"): not an annotation

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        if isinstance(node.value, str):
            try:
                return self.visit(ast.parse(node.value.strip(), mode="eval").body)
            except SyntaxError:
                return node
        return node


_UNRESOLVED = object()
_BUILTINS = {"__builtins__": builtins}


def _bound_names(node: ast.stmt) -> list[str]:
    if isinstance(node, ast.Import):
        return [a.asname or a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom):
        return [] if node.module == "__future__" else [a.asname or a.name for a in node.names if a.name != "*"]
    if isinstance(node, ast.ClassDef):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    if sys.version_info >= (3, 12) and isinstance(node, ast.TypeAlias):
        return [node.name.id]
    return []


def _find_def(tree: ast.Module, qualname: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    *owners, name = qualname.split(".")
    body = tree.body
    for owner in owners:
        cls = next((n for n in _statements(body) if isinstance(n, ast.ClassDef) and n.name == owner), None)
        if cls is None:
            return []
        body = cls.body
    return [n for n in _statements(body) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]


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


def require_stub(stub: str | Path | None) -> None:
    """A stub the caller names must exist, even when the functions' own hints make it unneeded,
    so a mistyped path is not silently ignored."""
    if stub is not None and not Path(stub).is_file():
        raise FileNotFoundError(f"no such stub file: {stub}")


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
        except (OSError, SyntaxError, ValueError) as exc:
            if stub is not None:  # a stub the caller named must be usable; found ones are skipped
                raise StubError(f"{path}: cannot read the stub ({type(exc).__name__}: {exc})") from None
            continue
        is_class = isinstance(fn, type)
        if is_class:  # a class: its constructor, __init__ or else __new__, without self / cls
            defs = _find_def(tree, qualname + ".__init__") or _find_def(tree, qualname + ".__new__")
        else:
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
        runtime_module = sys.modules.get(_module_name(fn) or "")
        if runtime_module is None and inspect.ismodule(getattr(fn, "__self__", None)):
            runtime_module = fn.__self__
        ns = _LazyNames(tree, path, runtime_module)
        return path, _params(node, ns, fn, path, drop_first=is_class)
    return None


def _params(node: ast.FunctionDef | ast.AsyncFunctionDef, ns: _LazyNames, fn: Callable, path: Path,
            drop_first: bool = False) -> list[StubParam]:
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
    if out and out[0].name in ("self", "cls") and (drop_first or (bound is not None and not inspect.ismodule(bound))):
        out = out[1:]  # a constructor or bound method: the stub lists self / cls, the call does not pass it
    return out


def _eval(annotation: ast.expr | None, ns: _LazyNames, path: Path) -> Any:
    if annotation is None:
        return _MISSING
    expr = annotation
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):  # "list[int]"
        try:
            expr = ast.parse(expr.value, mode="eval").body
        except SyntaxError:
            raise StubError(f"{path.name}: cannot parse the annotation {annotation.value!r}") from None
    if any(isinstance(n, ast.Constant) and isinstance(n.value, str) for n in ast.walk(expr)):
        try:
            return ns._eval(_Unquote().visit(copy.deepcopy(expr)))  # a copy: parsed stubs are cached
        except Exception:  # noqa: BLE001 - a string that is not a quoted type, e.g. np.dtype["f8"]
            pass
    try:
        return ns._eval(expr)
    except Exception as exc:  # noqa: BLE001
        raise StubError(f"{path.name}: cannot evaluate the annotation {ast.unparse(expr)!r} "
                        f"({type(exc).__name__}: {exc})") from None
