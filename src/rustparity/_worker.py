"""Runs functions in another Python interpreter for rustparity.in_python.

This file is executed by that interpreter as a script (``python -I -c <source>``), so it uses
only the standard library: the other environment does not need rustparity installed. It must
run on old Pythons too (3.8+), since an older release is often installed next to an older one.

Messages are pickles with an 8-byte length in front, read from stdin and written to stdout.
"""

import asyncio
import enum
import importlib
import importlib.util
import inspect
import io
import itertools
import os
import pickle
import struct
import sys
import traceback

PROTOCOL = 4  # readable by every Python 3 that rustparity supports
_STREAMS = {}  # set by main(); rustparity also imports this file to describe local objects


def _send(message):
    data = pickle.dumps(message, protocol=PROTOCOL)
    _STREAMS["out"].write(struct.pack(">Q", len(data)) + data)
    _STREAMS["out"].flush()


def _receive():
    head = _STREAMS["in"].read(8)
    if len(head) < 8:
        return None
    (size,) = struct.unpack(">Q", head)
    return pickle.loads(_STREAMS["in"].read(size))


# ---- loading ---------------------------------------------------------------------------------

def _split_spec(spec):
    """"module:attr" -> ("module", "attr"); without an attribute -> (spec, None). The colon of a
    Windows drive (C:\\folder\\file.py) is part of the path."""
    target, colon, attr = spec.rpartition(":")
    if not colon or (len(target) == 1 and target.isalpha() and attr[:1] in ("\\", "/")):
        return spec, None
    return target, attr


_FROM_FILES = {}  # module name -> the file this process loaded it from


def _load_module(target):
    if target.endswith(".py"):
        path = os.path.abspath(target)
        if not os.path.isfile(path):
            raise FileNotFoundError("no such file: " + path)
        name = os.path.splitext(os.path.basename(path))[0]
        if name in sys.modules:
            if _FROM_FILES.get(name) == path:
                return sys.modules[name]
            if name not in _FROM_FILES:  # a real module, e.g. a reference file called json.py
                raise ImportError("%s: a module named %r is already imported (for example from the "
                                  "standard library); rename the file" % (os.path.basename(path), name))
        folder = os.path.dirname(path)
        if folder not in sys.path:
            sys.path.append(folder)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        _FROM_FILES[name] = path
        return module
    try:
        return importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name is None or not target.startswith(exc.name) or "." not in target:
            raise
        error = exc
    # a submodule that is only an attribute of its package, as PyO3 makes them (cramjam.snappy)
    parts = target.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        try:
            for part in parts[cut:]:
                obj = getattr(obj, part)
        except AttributeError:
            break
        if inspect.ismodule(obj):
            return obj
        break
    raise error


def _load(spec):
    target, attr = _split_spec(spec)
    if attr is None:
        return _load_module(spec)
    obj = _load_module(target)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


# ---- describing ------------------------------------------------------------------------------

def _signature(obj):
    """Parameters as (name, kind, has_default, default repr, annotation text), or None."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    out = []
    for p in sig.parameters.values():
        if p.annotation is inspect.Parameter.empty:
            ann = None
        elif isinstance(p.annotation, str):
            ann = p.annotation
        else:
            ann = inspect.formatannotation(p.annotation)
        has_default = p.default is not inspect.Parameter.empty
        out.append((p.name, int(p.kind), has_default, repr(p.default) if has_default else None, ann))
    return out


def _describe(obj, name):
    if inspect.ismodule(obj):
        kind = "module"
    elif inspect.isclass(obj):
        kind = "class"
    else:
        kind = "function"
    info = {"name": name, "kind": kind, "qualname": getattr(obj, "__qualname__", name),
            "module": getattr(obj, "__module__", None) if kind != "module" else obj.__name__,
            "doc": (inspect.getdoc(obj) or "").split("\n\n")[0][:200], "signature": None, "members": None}
    if kind == "function":
        info["signature"] = _signature(obj)
        info["async"] = inspect.iscoroutinefunction(obj) or inspect.isasyncgenfunction(obj)
    elif kind == "class":
        # calling an Enum looks a member up; the signature inspect gives for that is not its own
        info["signature"] = None if issubclass(obj, enum.Enum) else _signature(obj)
        members = {}
        # what every exception has says nothing about this one, and differs between Python versions
        inherited = dir(BaseException) if issubclass(obj, BaseException) else ()
        for attr in sorted(dir(obj)):
            if attr.startswith("_"):
                continue
            try:
                raw = inspect.getattr_static(obj, attr)
                if attr in inherited and raw is inspect.getattr_static(BaseException, attr):
                    continue
                value = getattr(obj, attr)
            except Exception:  # noqa: BLE001
                continue
            if (isinstance(raw, property) or type(raw).__name__ in ("getset_descriptor", "member_descriptor")
                    or not callable(value)):
                members[attr] = {"name": attr, "kind": "attribute", "signature": None}
            else:
                d = {"name": attr, "kind": "method", "signature": _signature(value)}
                if isinstance(raw, staticmethod):
                    d["kind"] = "staticmethod"
                elif isinstance(raw, classmethod) or type(raw).__name__ == "classmethod_descriptor":
                    d["kind"] = "classmethod"
                members[attr] = d
        info["members"] = members
    else:
        info["file"] = getattr(obj, "__file__", None)
        exported = getattr(obj, "__all__", None)
        info["exports"] = isinstance(exported, (list, tuple)) and all(isinstance(n, str) for n in exported)
        if info["exports"]:  # the module says what its API is
            names = [(n, getattr(obj, n, None)) for n in exported]
        else:
            names = [(n, v) for n, v in vars(obj).items() if not n.startswith("_")]
        members = {}
        for attr, value in sorted(names, key=lambda item: item[0]):
            if inspect.ismodule(value) or not callable(value):
                continue
            try:
                members[attr] = _describe(value, attr)
            except Exception:  # noqa: BLE001
                continue
        info["members"] = members
    return info


# ---- results ---------------------------------------------------------------------------------

class _Obj:
    """An object that could not be pickled, as its class name, public data and repr."""


def _picklable(value):
    try:
        pickle.dumps(value, protocol=PROTOCOL)
        return True
    except Exception:  # noqa: BLE001
        return False


def _snapshot(value, depth=0):
    if _picklable(value):
        return value
    if depth > 6:
        return ("__rp_obj__", type(value).__module__, type(value).__qualname__, {}, _safe_repr(value))
    if isinstance(value, list):
        return [_snapshot(v, depth + 1) for v in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_snapshot(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return {_snapshot(k, depth + 1): _snapshot(v, depth + 1) for k, v in value.items()}
    fields = {}
    for attr in dir(value):
        if attr.startswith("_"):
            continue
        try:
            item = getattr(value, attr)
        except Exception:  # noqa: BLE001
            continue
        if callable(item):
            continue
        fields[attr] = _snapshot(item, depth + 1)
    return ("__rp_obj__", type(value).__module__, type(value).__qualname__, fields, _safe_repr(value))


def _safe_repr(value):
    try:
        return repr(value)
    except Exception as exc:  # noqa: BLE001
        return "<unrepresentable %s: %s>" % (type(value).__name__, exc)


def _text(exc):
    try:
        return str(exc)
    except Exception as error:  # noqa: BLE001
        return "<%s whose str() raises %s>" % (type(exc).__name__, type(error).__name__)


def _dumps(value):
    """Pickled separately, so a value the other process cannot load spoils only itself."""
    try:
        return pickle.dumps(value, protocol=PROTOCOL)
    except Exception:  # noqa: BLE001
        return None


def _exception(exc):
    """The exception pickled (when it can be) and described (for when the other side can't load it)."""
    mro = [k.__name__ for k in type(exc).__mro__]
    described = (type(exc).__module__, type(exc).__qualname__, _dumps(_snapshot(exc.args)), _text(exc), mro)
    return _dumps(exc), described


def _finish(result, max_items):
    """Await coroutines and run iterators to a list here, where they belong."""
    if inspect.isawaitable(result):
        async def wait():
            return await result
        result = asyncio.run(wait())
    if inspect.isasyncgen(result):
        async def collect():
            items = []
            async for item in result:
                items.append(item)
                if len(items) > max_items:
                    break
            return items
        items = asyncio.run(collect())
        return ("iter", items[:max_items], len(items) > max_items)
    if (hasattr(result, "__next__") and hasattr(result, "__iter__")
            and not isinstance(result, (str, bytes, bytearray, io.IOBase))):
        items = list(itertools.islice(result, max_items + 1))
        return ("iter", items[:max_items], len(items) > max_items)
    return ("value", result, False)


def _call(fn, args, kwargs, max_items):
    """("value" | "iter" | "raise", payload, truncated, changed arguments); payloads are pickles."""
    before = _dumps((args, kwargs))
    try:
        kind, value, truncated = _finish(fn(*args, **kwargs), max_items)
    except (KeyboardInterrupt, SystemExit) as exc:
        # raised by the function: the caller stops, as it would if the function ran there
        return ("stop", type(exc).__name__, False, None)
    except BaseException as exc:  # noqa: BLE001 - Rust panics are BaseExceptions
        return ("raise", _exception(exc), False, _changed_args(before, args, kwargs))
    if kind == "iter":
        value = [_snapshot(v) for v in value]
    else:
        value = _snapshot(value)
    return (kind, _dumps(value), truncated, _changed_args(before, args, kwargs))


def _changed_args(before, args, kwargs):
    """The arguments after the call (pickled), when the call changed them in place."""
    if before is None:
        return None
    after = _dumps((args, kwargs))
    if after is None:  # they could be pickled before the call: e.g. a stream is closed now
        after = _dumps(_snapshot((args, kwargs)))
    return None if after is None or after == before else after


def main():
    # Messages go to a copy of the original stdout. File descriptor 1 itself is pointed at stderr,
    # so that output written straight to it (Rust's println!, C's printf) can't corrupt them.
    sys.stdout.flush()
    _STREAMS["out"] = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    # The same for input: a function that reads stdin finds it empty, instead of taking the messages.
    _STREAMS["in"] = os.fdopen(os.dup(0), "rb")
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    sys.stdin = open(0, closefd=False)  # noqa: SIM115
    sys.stdout = sys.stderr
    loaded = {}
    while True:
        message = _receive()
        if message is None or message[0] == "close":
            return
        op = message[0]
        try:
            if op == "hello":
                _send(("ok", {"python": sys.version.split()[0], "executable": sys.executable}))
            elif op == "path":
                for folder in message[1]:
                    if folder not in sys.path:
                        sys.path.insert(0, folder)
                _send(("ok", None))
            elif op == "load":
                spec = message[1]
                obj = _load(spec)
                key = len(loaded)
                loaded[key] = obj
                attr = _split_spec(spec)[1]
                name = spec if attr is None else attr.split(".")[-1]
                _send(("ok", (key, _describe(obj, name))))
            elif op == "attr":
                key, name = message[1], message[2]
                obj = getattr(loaded[key], name)
                new = len(loaded)
                loaded[new] = obj
                _send(("ok", (new, _describe(obj, name))))
            elif op == "call":
                _, key, args, kwargs, max_items = message
                _send(("ok", _call(loaded[key], args, kwargs, max_items)))
            else:
                _send(("error", "unknown operation %r" % (op,)))
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001
            _send(("error", "%s: %s" % (type(exc).__name__, exc), traceback.format_exc()))


if __name__ == "__main__":
    main()
