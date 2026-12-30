"""Call functions that live in another Python environment, to compare two versions of a package.

Two versions of one package can't be imported in one process: they share their module names.
``in_python`` loads a function (or a whole module) in another interpreter, such as the ``python``
of a virtual environment that has the older release installed, and returns a stand-in that
:func:`check` and :func:`scan` use like the real thing::

    old = in_python("venv-old/bin/python", "cramjam:snappy.decompress")
    check(old, cramjam.snappy.decompress)          # the installed version against the old one

The other interpreter does not need rustparity, only the package. Arguments and results travel
by pickle; a result that can't be pickled (a PyO3 object, say) arrives as an object with the same
class name and the same public data, which rustparity compares field by field. Exceptions keep
their class name, so ``exceptions="type"`` works as usual, and a crash of the other process (a
Rust abort) is reported as ``ProcessCrashed`` instead of ending the run.
"""

from __future__ import annotations

import atexit
import builtins
import collections
import datetime
import decimal
import fractions
import inspect
import io
import ipaddress
import os
import pathlib
import pickle
import struct
import subprocess
import threading
import types
import typing
import uuid
from pathlib import Path
from typing import Any

from ._errors import UsageError
from ._invoke import DEFAULT_MAX_ITEMS, Iterated
from ._text import message as error_text

_PROTOCOL = 4


class ProcessCrashed(Exception):
    """The other Python process died during a call (a segfault or a Rust abort, for example)."""


class RemoteError(RuntimeError):
    """The other Python process could not do what was asked (load a module, say)."""


class _Worker:
    """One interpreter running rustparity's worker script; calls are serialized by a lock."""

    def __init__(self, python: str, cwd: str | None):
        self.python, self.cwd = python, cwd
        self.lock = threading.RLock()  # load() calls request()
        self.proc: subprocess.Popen | None = None
        self.loaded: dict[str, tuple[int, dict]] = {}  # spec -> (id, description), for restarts
        self.info: dict = {}
        self.restarts = 0
        self._start()

    def _start(self) -> None:
        self._discard()  # after a crash: release the dead process's pipes
        source = Path(__file__).with_name("_worker.py").read_text(encoding="utf-8")
        try:
            self.proc = subprocess.Popen([self.python, "-I", "-c", source], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, cwd=self.cwd)
        except OSError as exc:
            raise RemoteError(f"cannot start {self.python}: {exc}") from None
        self.info = self._request(("hello",))
        # like the command line and `python file.py`: modules next to the working folder load
        self._request(("path", [self.cwd or os.getcwd()]))
        ids = {}
        for spec in list(self.loaded):  # after a crash: load the same things again, same order
            key, _ = self._request(("load", spec))
            ids[spec] = key
        self.loaded = {spec: (ids[spec], desc) for spec, (_, desc) in self.loaded.items()}

    def _send(self, message: tuple) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        try:
            data = pickle.dumps(message, protocol=_PROTOCOL)
        except Exception as exc:  # noqa: BLE001 - e.g. a lambda among the arguments
            raise UsageError(f"cannot send the arguments to the other Python process: they must be "
                             f"picklable ({type(exc).__name__}: {error_text(exc)})") from None
        self.proc.stdin.write(struct.pack(">Q", len(data)) + data)
        self.proc.stdin.flush()

    def _receive(self) -> Any:
        assert self.proc is not None and self.proc.stdout is not None
        head = self.proc.stdout.read(8)
        if len(head) < 8:
            raise EOFError
        (size,) = struct.unpack(">Q", head)
        return pickle.loads(self.proc.stdout.read(size))

    def _request(self, message: tuple) -> Any:
        try:
            self._send(message)
            reply = self._receive()
        except (BrokenPipeError, EOFError, OSError):
            raise ProcessCrashed(self._crash_text()) from None
        if reply[0] == "ok":
            return reply[1]
        if reply[0] == "unreadable":
            raise UsageError(f"{self.python} cannot load the arguments: {reply[1]}. Their classes must be "
                             f"importable there too (not defined in the script you run)")
        raise RemoteError(f"in {self.python}: {reply[1]}")

    def _crash_text(self) -> str:
        if self.proc is None:
            return f"the Python process {self.python} is gone"
        try:
            code = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:  # it closed its pipe but kept running: end it
            self.proc.kill()
            code = self.proc.wait()
        return f"the Python process {self.python} exited with code {code} during the call"

    def request(self, message: tuple) -> Any:
        with self.lock:
            try:
                return self._request(message)
            except ProcessCrashed:
                self.restarts += 1
                self._start()  # the next call gets a fresh process
                raise

    def load(self, spec: str) -> tuple[int, dict]:
        with self.lock:
            if spec not in self.loaded:
                self.loaded[spec] = tuple(self.request(("load", spec)))  # type: ignore[assignment]
            return self.loaded[spec]

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self._send(("close",))
                self.proc.stdin.close()  # type: ignore[union-attr]
                self.proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        self._discard()

    def _discard(self) -> None:
        """Close the pipes of the current process and reap it."""
        proc, self.proc = self.proc, None
        if proc is None:
            return
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
        proc.wait()


_WORKERS: dict[tuple[str, str], _Worker] = {}
_WORKERS_LOCK = threading.Lock()


def _worker(python: str | os.PathLike, cwd: str | None) -> _Worker:
    key = (os.fspath(python), cwd or os.getcwd())
    with _WORKERS_LOCK:
        worker = _WORKERS.get(key)
        if worker is None or worker.proc is None:
            worker = _WORKERS[key] = _Worker(key[0], key[1])
        return worker


@atexit.register
def _close_all() -> None:
    for worker in list(_WORKERS.values()):
        worker.close()
    _WORKERS.clear()


# ---- values coming back ----------------------------------------------------------------------

_CLASSES: dict[tuple[str, str, type], type] = {}


def _stand_in_class(module: str, qualname: str, base: type = object) -> type:
    """A class named like one of the other process that this one can't load. Comparisons go by
    class name and public data, so an object of it compares like the original."""
    key = (module, qualname, base)
    if key not in _CLASSES:
        name = qualname.rsplit(".", 1)[-1]
        body: dict[str, Any] = {"__module__": module, "__qualname__": qualname}
        if base is object:
            body["__repr__"] = lambda self: self.__dict__.get("_rp_repr", object.__repr__(self))
        else:  # an exception: its message as the other process wrote it
            body["__str__"] = lambda self: getattr(self, "_rp_text", BaseException.__str__(self))
        _CLASSES[key] = type(name, (base,), body)
    return _CLASSES[key]


def _rebuild(value: Any, seen: dict[int, Any] | None = None) -> Any:
    """Turn the stand-ins for unpicklable objects back into objects, keeping shared and cyclic
    containers as they are (a list holding itself stays one list)."""
    if seen is None:
        seen = {}
    if id(value) in seen:
        return seen[id(value)]
    if type(value) is tuple and len(value) == 5 and type(value[0]) is str and value[0] == "__rp_obj__":
        _, module, qualname, fields, text = value
        cls = _stand_in_class(module, qualname)
        obj = cls.__new__(cls)
        seen[id(value)] = obj
        obj.__dict__.update({k: _rebuild(v, seen) for k, v in fields.items()})
        obj.__dict__["_rp_repr"] = text  # private: never compared as a field
        return obj
    if type(value) is list:
        seen[id(value)] = value
        value[:] = [_rebuild(v, seen) for v in value]  # in place, so cycles keep pointing at it
        return value
    if type(value) is dict:
        seen[id(value)] = value
        items = [(_rebuild(k, seen), _rebuild(v, seen)) for k, v in value.items()]
        value.clear()
        value.update(items)
        return value
    if type(value) is tuple:
        rebuilt = tuple(_rebuild(v, seen) for v in value)
        seen[id(value)] = rebuilt
        return rebuilt
    return value


def _loads(data: bytes | None, what: str) -> Any:
    if data is None:
        raise RemoteError(f"the other Python process could not pickle the {what}")
    try:
        return _rebuild(pickle.loads(data))
    except Exception as exc:  # noqa: BLE001
        raise RemoteError(f"cannot load the {what} from the other Python process: "
                          f"{type(exc).__name__}: {error_text(exc)}") from None


def _exception(pickled: bytes | None, described: tuple) -> BaseException:
    if pickled is not None:
        try:
            exc = pickle.loads(pickled)
            if isinstance(exc, BaseException):
                return exc
        except Exception:  # noqa: BLE001 - its class lives only over there: rebuild it by name
            pass
    module, qualname, args, text, mro = described
    base = Exception if "Exception" in mro else BaseException
    cls = _stand_in_class(module, qualname, base)
    try:
        exc_args = tuple(pickle.loads(args)) if args is not None else ()
    except Exception:  # noqa: BLE001
        exc_args = (text,)
    exc = cls(*exc_args)
    exc._rp_text = text  # type: ignore[attr-defined]
    return exc


def _write_back(arg: Any, new: Any) -> None:
    """Make an argument the caller passed look the way the other process left its copy."""
    try:
        import numpy as np
    except ImportError:
        np = None
    if new is arg:
        return  # an Enum member and other objects of which there is only one
    if isinstance(arg, list) and isinstance(new, list):
        arg[:] = new
    elif isinstance(arg, bytearray) and isinstance(new, (bytes, bytearray)):
        arg[:] = new
    elif isinstance(arg, dict) and isinstance(new, dict):
        arg.clear()
        arg.update(new)
    elif isinstance(arg, set) and isinstance(new, set):
        arg.clear()
        arg.update(new)
    elif isinstance(arg, collections.deque) and isinstance(new, collections.deque):
        arg.clear()
        arg.extend(new)
    elif type(arg) in (io.BytesIO, io.StringIO) and type(new).__name__ == type(arg).__name__:
        # a closed stream can't be pickled, so it comes back as a stand-in that says closed=True
        _write_back_stream(arg, new)
    elif isinstance(arg, tuple) and isinstance(new, tuple) and len(arg) == len(new):
        for old_item, new_item in zip(arg, new):  # the tuple can't change, a list in it can
            _write_back(old_item, new_item)
    elif np is not None and isinstance(arg, np.ndarray) and isinstance(new, np.ndarray) and arg.shape == new.shape:
        arg[...] = new
    elif hasattr(arg, "__dict__") and hasattr(new, "__dict__") and type(arg).__name__ == type(new).__name__:
        arg.__dict__.clear()
        arg.__dict__.update(new.__dict__)
    elif type(arg) is type(new):  # __slots__
        for klass in type(arg).__mro__:
            slots = vars(klass).get("__slots__", ())
            for name in [slots] if isinstance(slots, str) else slots:
                if name not in ("__dict__", "__weakref__") and hasattr(new, name):
                    try:
                        object.__setattr__(arg, name, getattr(new, name))
                    except (AttributeError, TypeError):
                        pass


def _write_back_stream(arg: Any, new: Any) -> None:
    if arg.closed:
        return
    if getattr(new, "closed", False):
        arg.close()
        return
    if type(new) is not type(arg):
        return
    arg.seek(0)
    arg.truncate()
    arg.write(new.getvalue())
    arg.seek(new.tell())


# ---- stand-ins -------------------------------------------------------------------------------

def _signature_from(desc: list | None) -> inspect.Signature | None:
    """A signature from the other process's description; annotations that name only builtins, typing
    constructs and the standard library types inputs are generated for are evaluated here, others
    are left out."""
    if desc is None:
        return None
    names = {**vars(typing), **{k: getattr(builtins, k) for k in (
        "int", "float", "str", "bytes", "bool", "list", "dict", "tuple", "set", "frozenset",
        "complex", "bytearray", "type", "object", "range", "slice")}, "None": None,
             **{m.__name__: m for m in (collections, datetime, decimal, fractions, io, ipaddress, pathlib, uuid)}}
    params = []
    for name, kind, has_default, default_repr, ann in desc:
        annotation = inspect.Parameter.empty
        if ann:
            try:
                annotation = eval(ann.replace("typing.", "").replace("pathlib._local.", "pathlib."), {"__builtins__": {}}, names)  # noqa: S307
            except Exception:  # noqa: BLE001
                annotation = inspect.Parameter.empty
        default = _Default(default_repr) if has_default else inspect.Parameter.empty
        params.append(inspect.Parameter(name, inspect._ParameterKind(kind), default=default, annotation=annotation))
    try:
        return inspect.Signature(params)
    except ValueError:
        return None


class _Default:
    """A default value of the other process, shown as it is written there."""

    def __init__(self, text: str):
        self.text = text

    def __repr__(self) -> str:
        return self.text


class RemoteFunction:
    """A function of another Python process; calling it runs it there."""

    _rustparity_remote = True

    def __init__(self, worker: _Worker, spec: str, key: int, desc: dict, max_items: int = DEFAULT_MAX_ITEMS):
        self._worker, self._spec, self._key, self._desc = worker, spec, key, desc
        self.max_items = max_items
        self.__name__ = desc["name"]
        self.__qualname__ = desc.get("qualname") or desc["name"]
        self.__module__ = desc.get("module") or ""
        self.__doc__ = desc.get("doc") or None
        sig = _signature_from(desc.get("signature"))
        if sig is not None:
            self.__signature__ = sig

    @property
    def python(self) -> str:
        return self._worker.python

    def __repr__(self) -> str:
        return f"<{self.__module__}.{self.__qualname__} in {self._worker.python}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        key = self._worker.loaded.get(self._spec, (self._key,))[0] if self._spec else self._key
        kind, payload, truncated, changed = self._worker.request(("call", key, args, kwargs, self.max_items))
        if changed is not None:
            new_args, new_kwargs = _loads(changed, "arguments after the call")
            for old, new in zip(args, new_args):
                _write_back(old, new)
            for name, old in kwargs.items():
                if name in new_kwargs:
                    _write_back(old, new_kwargs[name])
        if kind == "stop":
            raise KeyboardInterrupt if payload == "KeyboardInterrupt" else SystemExit
        if kind == "raise":
            raise _exception(*payload)
        value = _loads(payload, "result")
        if kind == "iter":
            return Iterated(value, truncated, "iterator")
        return value


class RemoteModule(types.ModuleType):
    """A module of another Python process: its public functions as RemoteFunction objects."""

    _rustparity_remote = True

    def __init__(self, worker: _Worker, spec: str, desc: dict):
        super().__init__(desc.get("module") or spec)
        self.__file__ = f"{spec} in {worker.python}"
        self._rp_python = worker.python
        self._rp_desc = desc
        for name, member in (desc.get("members") or {}).items():
            if member["kind"] == "function":
                key, member_desc = worker.load(f"{spec}:{name}")
                setattr(self, name, RemoteFunction(worker, f"{spec}:{name}", key, member_desc))
            elif member["kind"] == "class":
                setattr(self, name, RemoteClass(member, worker.python))


class RemoteClass:
    """A class of another Python process, as that process describes it: for api_diff. Its objects
    can't be driven from here, so check_class does not take it."""

    _rustparity_remote = True

    def __init__(self, desc: dict, python: str = ""):
        self._desc = desc
        self.python = python
        self.__name__ = desc["name"]
        self.__qualname__ = desc.get("qualname") or desc["name"]
        self.__module__ = desc.get("module") or ""

    def __repr__(self) -> str:
        return f"<class {self.__module__}.{self.__qualname__} in {self.python}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise UsageError(f"{self.__qualname__} lives in another Python process ({self.python}); its "
                         f"objects can't be used here. Compare its methods with "
                         f"in_python(python, 'module:{self.__qualname__}.method'), or its API with api_diff.")


def in_python(python: str | os.PathLike, target: str, *, cwd: str | os.PathLike | None = None,
              max_items: int = DEFAULT_MAX_ITEMS) -> Any:
    """Load ``target`` in another Python interpreter and return a stand-in for it.

    python: the interpreter, e.g. ``venv-old/bin/python`` (``venv-old\\Scripts\\python.exe`` on
        Windows) or plain ``python3.11``.
    target: ``module:function``, ``module:Class.method``, ``file.py:function``, a module name
        (or ``file.py``) for :func:`scan`, or ``module:Class`` for :func:`api_diff`.
    cwd: the working folder of the other process (default: this one's), where it finds files
        and local modules.

    One process is started per interpreter and reused; it ends when this program does.
    """
    worker = _worker(python, os.fspath(cwd) if cwd is not None else None)
    key, desc = worker.load(target)
    if desc["kind"] == "module":
        return RemoteModule(worker, target, desc)
    if desc["kind"] == "class":
        return RemoteClass(desc, worker.python)
    return RemoteFunction(worker, target, key, desc, max_items)


def is_remote(obj: Any) -> bool:
    return bool(getattr(obj, "_rustparity_remote", False))
