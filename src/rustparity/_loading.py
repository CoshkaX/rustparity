"""Load modules and callables from ``module``, ``module:attr``, ``file.py`` or ``file.py:attr`` specs."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Callable

from ._worker import check_siblings
from ._worker import _split_spec as split_spec  # the same rule in both processes


_LOADED_FROM_FILES: set[str] = set()  # module names this process loaded from .py paths


def defined_in(member_module: object, module_name: str) -> bool:
    """Whether something whose ``__module__`` is ``member_module`` belongs to the module
    ``module_name``: defined there or in one of its submodules (a package such as idna 2.x defines
    everything in idna.core and imports it into idna), not imported from elsewhere."""
    return isinstance(member_module, str) and (
        member_module == module_name or member_module.startswith(module_name + ".")
    )


def load_module(target: str | types.ModuleType) -> types.ModuleType:
    if isinstance(target, types.ModuleType):
        return target
    if target.endswith(".py"):
        path = Path(target).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        existing = sys.modules.get(path.stem)
        if existing is not None and path.stem not in _LOADED_FROM_FILES:
            # never replace a real module (e.g. a reference file called json.py would break json)
            raise ImportError(f"{path.name}: a module named {path.stem!r} is already imported "
                              f"(for example from the standard library); rename the file")
        check_siblings(str(path))
        folder = str(path.parent)
        if folder not in sys.path:  # so the file can import modules next to it, like `python file.py`
            sys.path.append(folder)  # appended: files there never shadow installed modules
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        _LOADED_FROM_FILES.add(path.stem)
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(path.stem, None)  # as the import system does: no half-loaded module stays
            raise
        return module
    return _import(target)


def _import(target: str) -> types.ModuleType:
    """importlib.import_module, also for submodules that are only attributes of their package,
    as PyO3 extensions make them (``cramjam.snappy``)."""
    try:
        return importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name is None or not target.startswith(exc.name) or "." not in target:
            raise  # a module the target itself imports is missing: that is the error to show
        error = exc
    parts = target.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj: object = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        try:
            for part in parts[cut:]:
                obj = getattr(obj, part)
        except AttributeError:
            break
        if isinstance(obj, types.ModuleType):
            return obj
        break
    raise error


def load_callable(spec: str) -> Callable:
    target, attr = split_spec(spec)
    if attr is None:
        raise ValueError(f"{spec!r} must look like module:function or file.py:function")
    obj: object = load_module(target)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec!r} is not callable")
    return obj  # type: ignore[return-value]
