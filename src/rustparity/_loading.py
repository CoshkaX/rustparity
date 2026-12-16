"""Load modules and callables from ``module``, ``module:attr``, ``file.py`` or ``file.py:attr`` specs."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Callable


_LOADED_FROM_FILES: set[str] = set()  # module names this process loaded from .py paths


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
        folder = str(path.parent)
        if folder not in sys.path:  # so the file can import modules next to it, like `python file.py`
            sys.path.append(folder)  # appended: files there never shadow installed modules
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        _LOADED_FROM_FILES.add(path.stem)
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(target)


def load_callable(spec: str) -> Callable:
    if ":" not in spec:
        raise ValueError(f"{spec!r} must look like module:function or file.py:function")
    target, attr = spec.rsplit(":", 1)
    obj: object = load_module(target)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec!r} is not callable")
    return obj  # type: ignore[return-value]
