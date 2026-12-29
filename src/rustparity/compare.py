"""Tolerant, recursive comparison of results from two implementations.

Handles Python scalars, containers, numpy arrays/scalars, and (without
importing them) torch / jax tensors, CuPy arrays, xarray objects, and pandas / polars frames and series.
"""

from __future__ import annotations

import array
import collections
import dataclasses
import datetime
import decimal
import fractions
import functools
import io
import math
import numbers
import re
import threading
import types
import warnings
from dataclasses import dataclass
from typing import Any

from ._invoke import Iterated
from ._text import message, show

try:  # numpy is optional at import time
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

_BOOLS = (bool, np.bool_) if np is not None else (bool,)
_NP_TIMES = (np.datetime64, np.timedelta64) if np is not None else ()


@dataclass(frozen=True)
class Tolerance:
    rtol: float = 1e-7
    atol: float = 0.0
    equal_nan: bool = True
    strict_types: bool = False  # list vs tuple, int vs float, dtype must match

    def __post_init__(self) -> None:
        if not (self.rtol >= 0 and self.atol >= 0):  # also rejects NaN
            raise ValueError(f"rtol and atol must be >= 0 (got rtol={self.rtol!r}, atol={self.atol!r})")


@dataclass(frozen=True)
class Difference:
    path: str
    reason: str
    expected: Any
    actual: Any

    def __str__(self) -> str:
        return f"at {self.path}: {self.reason}\n  expected: {_short(self.expected)}\n  actual:   {_short(self.actual)}"


def _short(x: Any, limit: int = 200) -> str:
    s = show(x)
    return s if len(s) <= limit else s[: limit - 3] + "..."


@dataclass(frozen=True)
class _Frame:
    """Normalized pandas / polars / Arrow table: column names, the values of each column (by
    position: names can repeat) and the number of rows."""

    columns: tuple
    data: list
    rows: int


def _kind(x: Any) -> tuple[str, str]:
    t = type(x)
    return (t.__module__.split(".")[0], t.__name__)


def _is_torch_tensor(x: Any) -> bool:
    """A tensor, a Parameter or an object of another subclass of torch.Tensor."""
    return _is_tensor_class(type(x))


@functools.lru_cache(maxsize=1024)  # asked for every number in a list of numpy scalars
def _is_tensor_class(t: type) -> bool:
    return any(k.__name__ == "Tensor" and str(k.__module__).split(".")[0] == "torch" for k in t.__mro__)


def _own_dtype(x: Any) -> Any:
    """The dtype of a numpy scalar or torch tensor, which normalize() can lose; None for other values."""
    return x.dtype if (np is not None and isinstance(x, np.generic)) or _is_torch_tensor(x) else None


def normalize(x: Any) -> Any:
    """Convert framework objects to numpy / plain Python, without importing frameworks."""
    mod, name = _kind(x)
    if _is_torch_tensor(x):
        t = x.detach().cpu()
        if str(t.layout) != "torch.strided":  # sparse
            t = t.to_dense()
        t = t.resolve_conj().resolve_neg()  # views that numpy() refuses
        try:
            return t.numpy()
        except TypeError:  # dtypes numpy has no equivalent for, e.g. bfloat16
            return t.float().numpy()
    if mod == "cupy" and name == "ndarray":
        return x.get()
    if mod in ("jax", "jaxlib") or name == "ArrayImpl":
        return np.asarray(x)
    if mod in ("pandas", "polars") and name == "DataFrame":
        columns = [x.iloc[:, i] for i in range(x.shape[1])] if mod == "pandas" else x.get_columns()
        return _Frame(tuple(str(c) for c in x.columns), [np.asarray(c.to_numpy()) for c in columns], x.shape[0])
    if mod in ("pandas", "polars") and (name == "Series" or name.endswith("Index")):
        return np.asarray(x.to_numpy())
    if mod == "pyarrow":
        if name in ("Table", "RecordBatch"):
            return _Frame(tuple(x.schema.names), [c.to_pylist() for c in x.columns], x.num_rows)
        if name.endswith("Array"):
            return x.to_pylist()
        if name.endswith("Scalar"):
            return x.as_py()
    if np is not None and isinstance(x, np.generic):
        return x if isinstance(x, _NP_TIMES) else x.item()
    return x


def compare(expected: Any, actual: Any, tol: Tolerance = Tolerance(), path: str = "$") -> Difference | None:
    """Return the first Difference, or None if the values match within tolerance."""
    global _GUARDING
    try:
        return _compare(expected, actual, tol, path)
    except RecursionError:
        if _GUARDING:
            raise
    # A list or dict that holds itself recurses forever. Such results are rare, so containers are
    # only checked for cycles on this second pass (which still fails on structures that are simply
    # nested too deeply).
    with _GUARD_LOCK:
        _GUARDING += 1
    try:
        return _compare(expected, actual, tol, path)
    finally:
        with _GUARD_LOCK:
            _GUARDING -= 1


_NO_BOOL = frozenset({int, float, str, bytes, type(None)})


def _holds_bool(key: Any) -> bool:
    """A bool, or a tuple or frozenset with one inside."""
    if isinstance(key, _KEY_CONTAINERS):
        return not _NO_BOOL.issuperset(map(type, key)) and any(map(_holds_bool, key))
    return isinstance(key, _BOOLS)


def _strict_keys(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    """Equal sets, or dicts with equal keys: 1, 1.0 and True are one key to Python, but a bool never
    matches a number, and under strict_types no type matches another."""
    if not tol.equal_nan and any(map(_has_nan, e)):
        return Difference(path, "NaN mismatch", e, a)  # the same NaN object: equal to Python
    if not tol.strict_types and 0 not in e and 1 not in e and not any(isinstance(k, _KEY_CONTAINERS) for k in e):
        return None  # only these two equal a bool, on their own or inside a tuple or frozenset
    if not tol.strict_types and not any(map(_holds_bool, e)) and not any(map(_holds_bool, a)):
        return None
    others = {k: k for k in a}
    for k in e:
        if k is not others[k] and (tol.strict_types or _holds_bool(k) or _holds_bool(others[k])):
            d = _compare(k, others[k], tol, f"{path}[key {_short(k, 100)}]")
            if d:
                return d
    return None


_SEQUENCES = (list, tuple, collections.deque)  # compared item by item
_KEY_CONTAINERS = (tuple, frozenset)  # hashable, so they can hold a bool inside a set element or dict key

_GUARDING = 0  # > 0 while some thread compares with the container cycle check on
_GUARD_LOCK = threading.Lock()


def _compare_times(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    """np.datetime64 / timedelta64 scalars, with each other or with datetime and pandas values.
    (Not through .item(): that gives a datetime for microseconds, but an int for nanoseconds.)"""
    if isinstance(e, np.ndarray) or isinstance(a, np.ndarray):
        return _compare_arrays(np.asarray(e), np.asarray(a), tol, path)
    x, y = _np_time(e), _np_time(a)
    if x is None or y is None or x.dtype.kind != y.dtype.kind:
        return Difference(path, f"{type(e).__name__} vs {type(a).__name__} not equal", e, a)
    if tol.strict_types and isinstance(e, _NP_TIMES) and isinstance(a, _NP_TIMES) and e.dtype != a.dtype:
        return Difference(path, f"dtype {e.dtype} vs {a.dtype}", e, a)
    if np.isnat(x) or np.isnat(y):
        return None if np.isnat(x) and np.isnat(y) and tol.equal_nan else Difference(path, "NaT mismatch", e, a)
    return None if x == y else Difference(path, f"{type(e).__name__} mismatch", e, a)


def _np_time(x: Any) -> Any:
    """A time as a numpy scalar; None for anything else and for times with a time zone."""
    if isinstance(x, _NP_TIMES):
        return x
    if getattr(x, "tzinfo", None) is not None:
        return None
    for name in ("to_datetime64", "to_timedelta64"):  # pandas, which has nanoseconds
        if hasattr(x, name):
            return getattr(x, name)()
    if isinstance(x, datetime.date):  # datetimes too
        return np.datetime64(x)
    return np.timedelta64(x) if isinstance(x, datetime.timedelta) else None


def _arrow_type(x: Any) -> Any:
    """The type of an Arrow array or scalar, or the schema of a table; None for other values."""
    if type(x).__module__.split(".")[0] != "pyarrow":
        return None
    return getattr(x, "schema", None) or getattr(x, "type", None)


def _unwrap(x: Any) -> Any:
    """Containers of the standard library that hold a dict or list -> that dict or list, so their
    items are compared with the tolerances; with their own ``==`` they are not."""
    if isinstance(x, (types.MappingProxyType, collections.UserDict, collections.ChainMap)):
        return dict(x)
    if isinstance(x, (collections.UserList, _DICT_VALUES, array.array)):
        return list(x)
    if isinstance(x, _DICT_ITEMS):
        return dict(x)
    return x


# the most common results, which normalize() and _unwrap() leave alone
_PLAIN = frozenset({int, float, str, bytes, bool, type(None), list, tuple, dict, set, frozenset})
_SCALARS = frozenset({int, float, str, bytes, bool, type(None)})
_DICT_VALUES, _DICT_ITEMS = type({}.values()), type({}.items())


def _compare(expected: Any, actual: Any, tol: Tolerance, path: str = "$", _held: bool = False) -> Difference | None:
    if type(expected) in _PLAIN and type(actual) in _PLAIN:
        e, a = expected, actual
    else:
        if isinstance(expected, _NP_TIMES) or isinstance(actual, _NP_TIMES):
            return _compare_times(expected, actual, tol, path)
        if _xarray_type(expected) or _xarray_type(actual):
            try:
                return _compare_xarray(expected, actual, tol, path)
            except Exception as exc:  # noqa: BLE001 - e.g. values in a file that is closed by now
                if isinstance(exc, RecursionError):
                    raise
                return Difference(path, f"not comparable ({type(exc).__name__}: {message(exc)})", expected, actual)
        if tol.strict_types:
            e_dtype, a_dtype = _own_dtype(expected), _own_dtype(actual)
            if e_dtype is not None and a_dtype is not None and type(e_dtype).__module__ == type(a_dtype).__module__ \
                    and e_dtype != a_dtype:
                return Difference(path, f"dtype {e_dtype} vs {a_dtype}", expected, actual)
        e, a = _unwrap(normalize(expected)), _unwrap(normalize(actual))
        if type(e) is type(a) and type(e).__name__ in ("NAType", "NaTType"):  # pandas' missing values
            return None if tol.equal_nan else Difference(path, "missing value (equal_nan=False)", e, a)
        if tol.strict_types and _arrow_type(expected) != _arrow_type(actual):
            return Difference(path, f"type {_arrow_type(expected)} vs {_arrow_type(actual)}", expected, actual)
        if (tol.strict_types and type(expected) is not type(actual)
                and (_unwrap(expected) is not expected or _unwrap(actual) is not actual)):
            return Difference(path, f"type {type(expected).__name__} vs {type(actual).__name__}", expected, actual)

    if isinstance(e, Iterated) or isinstance(a, Iterated):
        return _compare_iterated(e, a, tol, path)

    if np is not None and (isinstance(e, np.ndarray) or isinstance(a, np.ndarray)):
        return _compare_arrays(e, a, tol, path)

    if isinstance(e, bool) or isinstance(a, bool):
        if type(e) is not type(a) or e != a:
            return Difference(path, "bool mismatch", e, a)
        return None

    if isinstance(e, numbers.Number) and isinstance(a, numbers.Number):
        return _compare_numbers(e, a, tol, path)

    if isinstance(e, _Frame) or isinstance(a, _Frame):
        if not (isinstance(e, _Frame) and isinstance(a, _Frame)):
            return Difference(path, f"{type(expected).__name__} vs {type(actual).__name__}", expected, actual)
        if e.columns != a.columns:
            return Difference(path, "frame columns differ", list(e.columns), list(a.columns))
        if e.rows != a.rows:
            return Difference(path, f"{e.rows} vs {a.rows} rows", expected, actual)
        for c, x, y in zip(e.columns, e.data, a.data):
            d = _compare(x, y, tol, f"{path}[{c!r}]")
            if d:
                return d
        return None

    if _GUARDING and not _held and isinstance(e, (dict, *_SEQUENCES)) and isinstance(a, (dict, *_SEQUENCES)):
        pair = (id(e), id(a))
        active = _ACTIVE_PAIRS.__dict__.setdefault("pairs", set())
        if pair in active:
            return None  # a container that holds itself: this pair is already being compared above
        active.add(pair)
        try:
            return _compare(e, a, tol, path, True)
        finally:
            active.discard(pair)

    if isinstance(e, dict) and isinstance(a, dict):
        if tol.strict_types and type(e) is not type(a):
            return Difference(path, f"type {type(e).__name__} vs {type(a).__name__}", e, a)
        if set(e) != set(a):
            if tol.equal_nan:
                d = _compare_nan_keyed(e, a, tol, path)
                if d is not _NOT_NAN_KEYS:
                    return d
            return Difference(path, "dict keys differ", sorted(map(show, e)), sorted(map(show, a)))
        d = _strict_keys(e, a, tol, path)
        if d:
            return d
        for k in e:
            d = _compare(e[k], a[k], tol, f"{path}[{_short(k, 100)}]")
            if d:
                return d
        return None

    if isinstance(e, _SEQUENCES) and isinstance(a, _SEQUENCES):
        if tol.strict_types and type(e) is not type(a):
            return Difference(path, f"type {type(e).__name__} vs {type(a).__name__}", e, a)
        if len(e) != len(a):
            return Difference(path, f"length {len(e)} vs {len(a)}", e, a)
        for i, (x, y) in enumerate(zip(e, a)):
            d = _compare(x, y, tol, f"{path}[{i}]")
            if d:
                return d
        return None

    if isinstance(e, (set, frozenset)) and isinstance(a, (set, frozenset)):
        if tol.strict_types and type(e) is not type(a):
            return Difference(path, f"type {type(e).__name__} vs {type(a).__name__}", e, a)
        if e == a:
            return _strict_keys(e, a, tol, path)
        if len(e) == len(a):
            # Elements only one side has exactly (NaN != NaN, floats off by rounding, tuples holding
            # NaN, ...) are paired up with the normal rules; the match must be one-to-one.
            e_only, a_only = [x for x in e if x not in a], [x for x in a if x not in e]
            if len(e_only) == len(a_only) and _sets_match(e_only, a_only, tol):
                return _strict_keys({x for x in e if x in a}, a, tol, path)  # the others: 1 is "in" {True}
        return Difference(path, "set mismatch", e, a)

    if _fieldwise_dataclass(e) and _fieldwise_dataclass(a):
        e_fields = [f.name for f in dataclasses.fields(e) if f.compare]
        a_fields = [f.name for f in dataclasses.fields(a) if f.compare]
        if type(e) is not type(a) and (tol.strict_types or e_fields != a_fields):
            return Difference(path, f"type {type(e).__name__} vs {type(a).__name__}", e, a)
        for name in e_fields:  # field by field, so tolerances and NaN rules apply inside
            if hasattr(e, name) != hasattr(a, name):
                return Difference(f"{path}.{name}", "only one side has set this field", e, a)
            if not hasattr(e, name):
                continue  # field(init=False) that neither side has set
            d = _compare(getattr(e, name), getattr(a, name), tol, f"{path}.{name}")
            if d:
                return d
        return None

    _bytes = (bytes, bytearray, memoryview)
    if tol.strict_types and isinstance(e, _bytes) and isinstance(a, _bytes) and type(e) is not type(a):
        return Difference(path, f"type {type(e).__name__} vs {type(a).__name__}", e, a)

    if isinstance(e, (io.BytesIO, io.StringIO)) and isinstance(a, (io.BytesIO, io.StringIO)):
        return _compare_streams(e, a, tol, path)

    if isinstance(e, types.SimpleNamespace) and isinstance(a, types.SimpleNamespace):
        return _compare(vars(e), vars(a), tol, path)

    if isinstance(e, BaseException) and isinstance(a, BaseException):
        # exception objects returned as values (a validator's list of errors) compare by identity;
        # they agree when they are of the same class with the same arguments
        if type(e) is not type(a) and (tol.strict_types or type(e).__name__ != type(a).__name__):
            return Difference(path, f"exception {type(e).__name__} vs {type(a).__name__}", e, a)
        d = _compare(list(e.args), list(a.args), tol, f"{path}.args")
        if d is not None:
            return d
        d = _compare_ported_object(e, a, tol, path)  # attributes a custom exception class adds
        return None if d is _NOT_PORTED else d

    unclear = ""
    try:
        result = e == a
        equal = _verdict(result)
        if equal is None:
            unclear = f"== returns a {type(result).__name__}, not True or False"
    except Exception as exc:  # noqa: BLE001
        equal, unclear = None, message(exc)
    if equal is None:
        if e is a and tol.equal_nan:
            return None
        d = _compare_ported_object(e, a, tol, path)
        return d if d is not _NOT_PORTED else Difference(path, f"not comparable ({unclear})", e, a)
    if not equal:
        d = _compare_ported_object(e, a, tol, path)
        if d is not _NOT_PORTED:
            return d
        return Difference(path, f"{type(e).__name__} vs {type(a).__name__} not equal", e, a)
    return None


_NOT_PORTED = object()


def _verdict(result: Any) -> bool | None:
    """What the result of ``==`` says; None when it is no yes or no. Libraries that compare element
    by element return a whole container, which is "true" when it isn't empty, whatever it holds."""
    if isinstance(result, _BOOLS):
        return bool(result)
    t = type(result)
    if getattr(t, "size", None) is not None and result.size == 1:
        return bool(result)  # an array with one element
    return bool(result) if hasattr(t, "__bool__") and not hasattr(t, "__len__") else None


def _xarray_type(x: Any) -> str | None:
    """"DataArray", "Dataset" or "Variable" for xarray's classes and their subclasses."""
    for klass in type(x).__mro__:
        if klass.__module__.split(".")[0] == "xarray" and klass.__name__ in ("DataArray", "Dataset", "Variable"):
            return klass.__name__
    return None


def _xarray_values(x: Any) -> Any:
    data = x.data
    if _kind(data)[0] == "dask":
        data = data.compute()
    data = normalize(data)
    return np.asarray(data) if _kind(data)[0] in ("pandas", "xarray") else data


def _compare_xarray(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    """Dimensions, coordinates and values, like xarray's ``equals()`` but with the tolerances. With
    ``strict_types`` also names and attributes, like ``identical()``."""
    e_type, a_type = _xarray_type(e), _xarray_type(a)
    if e_type != a_type or (tol.strict_types and type(e) is not type(a)):
        if tol.strict_types or "Dataset" in (e_type, a_type) or (e_type and a_type):
            return Difference(path, f"type {type(e).__name__} vs {type(a).__name__}", e, a)
        # a port that returns a plain array: it has no labels to compare
        return _compare(_xarray_values(e) if e_type else e, _xarray_values(a) if a_type else a, tol, path)
    if e_type != "Dataset":
        if e.dims != a.dims:
            return Difference(path, f"dimensions {e.dims} vs {a.dims}", e, a)
        d = _compare(_xarray_values(e), _xarray_values(a), tol, path)
        if d:
            return d
    for kind in {"DataArray": ("coords",), "Dataset": ("data_vars", "coords")}.get(e_type, ()):
        e_names, a_names = list(getattr(e, kind)), list(getattr(a, kind))
        what = "variables" if kind == "data_vars" else "coordinates"
        if set(e_names) != set(a_names):
            return Difference(path, f"{what} differ", sorted(map(show, e_names)), sorted(map(show, a_names)))
        for name in e_names:
            x, y = getattr(e, kind)[name].variable, getattr(a, kind)[name].variable
            d = _compare_xarray(x, y, tol, f"{path}[{name!r}]" if kind == "data_vars" else f"{path}.coords[{name!r}]")
            if d:
                return d
    if tol.strict_types:
        if e_type == "DataArray" and e.name != a.name:
            return Difference(f"{path}.name", "names differ", e.name, a.name)
        return _compare(dict(e.attrs), dict(a.attrs), tol, f"{path}.attrs")
    return None


def _compare_ported_object(e: Any, a: Any, tol: Tolerance, path: str) -> Any:
    """Compare two objects field by field where ``==`` cannot tell whether they agree.

    * A port often returns its own class in place of the Python one: a ``#[pyclass]`` named like
      the reference's ``NamedTuple`` or dataclass, with the same fields. Such objects never compare
      equal with ``==``, but they agree when every field does (not with ``strict_types``).
    * Two objects of the same class that has no ``__eq__`` of its own compare by identity, so two
      results computed separately are never "equal"; their attributes are compared instead.

    An object that refers back to itself (or two that refer to each other) is compared once: a
    pair met again while it is being compared counts as equal. Returns _NOT_PORTED when this does
    not apply.
    """
    if type(e) is type(a):
        if type(e).__eq__ is not object.__eq__:
            return _NOT_PORTED  # the class's own equality already said no
        if not _is_heap_type(type(e)):
            if isinstance(e, _FUNCTION_TYPES):
                # two function objects (lru_cache() makes a new one per call): their names say
                # nothing about what they compute (make_adder(1) and make_adder(2) share one)
                return Difference(path, "function objects can't be compared (only the same function is "
                                        "equal); compare what they return instead", e, a)
            if not _field_names(e) and not _field_names(a):
                return _opaque(e, a, path)
            # other interpreter internals (generators, frames, modules, ...): their attributes
            # lead into frames and globals, which says nothing about the results
            return _NOT_PORTED
        e_fields, a_fields = _all_fields(e), _all_fields(a)
        if not e_fields and not a_fields:
            return _opaque(e, a, path)
    else:
        if tol.strict_types or type(e).__name__ != type(a).__name__:
            return _NOT_PORTED
        e_fields, a_fields = _field_names(e), _field_names(a)
        if not e_fields and not a_fields:
            # no public data on either side (whenever's TimeDelta keeps it private): value objects
            # usually show their whole value in repr(), so compare that, unless it is the default
            # "<X object at 0x...>", which says nothing
            r_e, r_a = _safe_repr(e), _safe_repr(a)
            if r_e is None or r_a is None:
                return _NOT_PORTED
            if r_e == r_a:
                return None
            return Difference(path, f"{type(e).__name__} objects differ (compared by repr)", e, a)
        # an object of another process (in_python) comes without its callables: a stored function
        # or lambda can't be compared anyway
        if "_rp_repr" in getattr(e, "__dict__", ()):
            a_fields = [n for n in a_fields if n in e_fields or not callable(getattr(a, n, None))]
        elif "_rp_repr" in getattr(a, "__dict__", ()):
            e_fields = [n for n in e_fields if n in a_fields or not callable(getattr(e, n, None))]
    if not e_fields and not a_fields:
        return _NOT_PORTED
    names = e_fields or a_fields
    one_sided = set(e_fields) ^ set(a_fields) if e_fields and a_fields else set()
    if one_sided:
        # what one class stores can be a @property of the other (uuid.UUID stores `int` and computes
        # `hex`; a Rust port has a getter for each), so it counts as a field when both can read it.
        # A getter that only the port has is an addition, which a port may make.
        a_fields = [n for n in a_fields if n in e_fields or _readable(e, n) or not _is_getter(a, n)]
        one_sided = set(e_fields) ^ set(a_fields)
        if not all(_readable(a if n in e_fields else e, n) for n in one_sided):
            return Difference(path, f"{type(e).__name__} fields differ", sorted(e_fields), sorted(a_fields))
        names = [*e_fields, *(n for n in a_fields if n not in e_fields)]
    pair = (id(e), id(a))
    active = _ACTIVE_PAIRS.__dict__.setdefault("pairs", set())
    if pair in active:
        return None  # already being compared further up: a cycle, decided there
    # Stored attributes are finite and their cycles are caught above. A computed field (a
    # #[pyo3(get)] getter) can return a new object of the same class on every read, forever,
    # so only nesting through computed fields is limited.
    computed = bool(one_sided) or any(_is_getter(x, n) for x, names in ((e, e_fields), (a, a_fields)) for n in names)
    depth = getattr(_PORTED_DEPTH, "value", 0)
    if computed and depth >= 16:
        return Difference(path, "objects nested too deeply to compare field by field", e, a)
    _PORTED_DEPTH.value = depth + (1 if computed else 0)
    active.add(pair)
    try:
        for name in names:
            try:
                ev, av = getattr(e, name), getattr(a, name)
            except Exception as exc:  # noqa: BLE001
                return Difference(f"{path}.{name}", f"cannot read the field ({type(exc).__name__}: {message(exc)})", e, a)
            d = _compare(ev, av, tol, f"{path}.{name}")
            if d:
                return d
        return None
    finally:
        _PORTED_DEPTH.value = depth
        active.discard(pair)


_DEFAULT_REPR = re.compile(r"^<.* at 0x[0-9a-fA-F]+>$")


def _safe_repr(x: Any) -> str | None:
    """repr(x), or None if it fails or is the uninformative default object repr."""
    try:
        text = repr(x)
    except Exception:  # noqa: BLE001
        return None
    return None if _DEFAULT_REPR.match(text) else text


_HEAPTYPE = 1 << 9  # Py_TPFLAGS_HEAPTYPE


def _compare_streams(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    """io.BytesIO / io.StringIO: by their contents and position, which their methods hide from
    the field-by-field comparison (where only `closed` is public)."""
    if type(e) is not type(a) and (tol.strict_types or type(e).__name__ != type(a).__name__):
        return Difference(path, f"{type(e).__name__} vs {type(a).__name__}", e, a)
    if e.closed or a.closed:
        return None if e.closed and a.closed else Difference(f"{path}.closed", "one is closed", e.closed, a.closed)
    return (_compare(e.getvalue(), a.getvalue(), tol, f"{path}.getvalue()")
            or _compare(e.tell(), a.tell(), tol, f"{path}.tell()"))


def _opaque(e: Any, a: Any, path: str) -> Difference:
    """Two objects whose state can't be seen (zlib.compressobj(), io.BytesIO): their state may be
    behind methods, so they are not assumed equal; say why they can't be compared."""
    name = type(e).__name__
    return Difference(path, f"{name} objects can't be compared: they have no public data and no __eq__; "
                            f"compare something they produce instead (wrap the functions)", e, a)


_FUNCTION_TYPES = (types.FunctionType, types.BuiltinFunctionType, types.MethodType, types.BuiltinMethodType,
                   types.MethodWrapperType, types.WrapperDescriptorType, types.MethodDescriptorType)


def _is_heap_type(t: type) -> bool:
    """True for classes made at run time: Python classes and PyO3 / heap C classes, but not the
    interpreter's static types (generator, frame, function, module, ...)."""
    return bool(getattr(t, "__flags__", 0) & _HEAPTYPE)


def _readable(x: Any, name: str) -> bool:
    try:
        return not callable(getattr(x, name))
    except Exception:  # noqa: BLE001
        return False


def _is_getter(x: Any, name: str) -> bool:
    """True if ``name`` is computed by a getter on the class (``#[pyo3(get)]``, C getset)."""
    for klass in type(x).__mro__:
        if name in vars(klass):
            return type(vars(klass)[name]).__name__ == "getset_descriptor"
    return False


def _all_fields(x: Any) -> list[str]:
    """Every stored attribute of an object, private ones included (both objects are of the same
    class here, so their private state is comparable): ``__dict__`` and ``__slots__`` entries,
    plus public getters such as ``#[pyo3(get)]``."""
    names = [n for n in (getattr(x, "__dict__", None) or {})]
    for klass in type(x).__mro__[:-1]:
        slots = vars(klass).get("__slots__", ())
        for n in ([slots] if isinstance(slots, str) else slots):
            if n not in ("__dict__", "__weakref__") and n not in names and hasattr(x, n):
                names.append(n)
    for n in _field_names(x):
        if n not in names:
            names.append(n)
    return names


_ACTIVE_PAIRS = threading.local()  # (id, id) pairs being compared field by field, per thread
_PORTED_DEPTH = threading.local()  # nesting of _compare_ported_object, per thread


def _field_names(x: Any) -> list[str]:
    """Public data fields: a NamedTuple's or dataclass's fields, else stored attributes:
    ``#[pyo3(get)]`` getters and ``__slots__`` on the class, and the instance ``__dict__``.
    Python properties are left out: they can compute anything (or have side effects)."""
    if isinstance(x, tuple) and hasattr(type(x), "_fields"):
        return list(type(x)._fields)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return [f.name for f in dataclasses.fields(x)]
    names: list[str] = []
    for klass in type(x).__mro__[:-1]:  # skip object
        for name, attr in vars(klass).items():
            if name.startswith("_") or name in names:
                continue
            if type(attr).__name__ in ("getset_descriptor", "member_descriptor"):
                names.append(name)
    for name in getattr(x, "__dict__", {}) or {}:
        if not name.startswith("_") and name not in names:
            names.append(name)
    return names


def _compare_iterated(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    """Iterator results (consumed into Iterated): compared item by item. An iterator and a list
    with the same items match, unless ``strict_types`` is set."""
    def items(x: Any) -> list | None:
        if isinstance(x, Iterated):
            return x.items
        if isinstance(x, _SEQUENCES):
            return list(x)
        if np is not None and isinstance(x, np.ndarray) and x.ndim >= 1:
            return list(x)  # a port often returns an array where Python yields numbers
        return None

    def kind(x: Any) -> str:
        return x.source if isinstance(x, Iterated) else type(x).__name__

    e_items, a_items = items(e), items(a)
    if e_items is None or a_items is None:
        return Difference(path, f"{kind(e)} vs {kind(a)}", e, a)
    if tol.strict_types and isinstance(e, Iterated) != isinstance(a, Iterated):
        return Difference(path, f"type {kind(e)} vs {kind(a)}", e, a)
    def count(x: Any, xs: list) -> str:
        return f"more than {len(xs)}" if isinstance(x, Iterated) and x.truncated else str(len(xs))

    if len(e_items) != len(a_items) or (getattr(e, "truncated", False) != getattr(a, "truncated", False)):
        return Difference(path, f"produced {count(e, e_items)} vs {count(a, a_items)} items", e, a)
    for i, (x, y) in enumerate(zip(e_items, a_items)):
        d = _compare(x, y, tol, f"{path}[{i}]")
        if d:
            return d
    return None


def _is_nan(x: Any) -> bool:
    floating = (float, np.floating) if np is not None else float
    if isinstance(x, floating):
        return math.isnan(x)
    if isinstance(x, decimal.Decimal):
        return x.is_nan()
    return isinstance(x, complex) and (math.isnan(x.real) or math.isnan(x.imag))


def _has_nan(key: Any) -> bool:
    return any(map(_has_nan, key)) if isinstance(key, tuple) else _is_nan(key)


_NOT_NAN_KEYS = object()  # the key sets differ for a reason other than NaN keys


def _compare_nan_keyed(e: dict, a: dict, tol: Tolerance, path: str) -> Any:
    """Compare dicts whose key sets differ only because of NaN keys.

    NaN != NaN, so a NaN key made by the implementation (e.g. converted back from
    Rust) is never "the same key" as the reference's NaN key. With ``equal_nan``,
    the NaN keys are matched by their values instead. Returns None (match), a
    Difference, or ``_NOT_NAN_KEYS`` if NaN keys don't explain the difference.
    """
    e_nan, a_nan = [k for k in e if _has_nan(k)], [k for k in a if _has_nan(k)]
    if not (e_nan or a_nan) or len(e_nan) != len(a_nan):
        return _NOT_NAN_KEYS
    if {k for k in e if not _has_nan(k)} != {k for k in a if not _has_nan(k)}:
        return _NOT_NAN_KEYS
    if any(isinstance(k, (tuple, complex)) for k in e_nan + a_nan):  # (nan, 1): the rest of the key counts too
        exact = dataclasses.replace(tol, rtol=0.0, atol=0.0)
        if len(e_nan) > 300 or not _perfect_matching(e_nan, a_nan, exact):
            return _NOT_NAN_KEYS
        if not _match_all([[_compare(x, y, exact) is None and _compare(e[x], a[y], tol) is None
                            for y in a_nan] for x in e_nan]):
            return Difference(path, "values under the keys with NaN differ", e, a)
    for k in e:
        if not _has_nan(k):
            d = _compare(e[k], a[k], tol, f"{path}[{_short(k, 100)}]")
            if d:
                return d
    if any(isinstance(k, (tuple, complex)) for k in e_nan):
        return None
    e_vals, a_vals = [e[k] for k in e_nan], [a[k] for k in a_nan]
    if len(e_vals) == 1:
        return _compare(e_vals[0], a_vals[0], tol, f"{path}[nan]")
    if len(e_vals) > 300:  # avoid deep recursion; such dicts are unrealistic, so compare in order
        for x, y in zip(e_vals, a_vals):
            d = _compare(x, y, tol, f"{path}[nan]")
            if d:
                return d
        return None
    if _perfect_matching(e_vals, a_vals, tol):
        return None
    return Difference(f"{path}[nan]", f"values under the {len(e_vals)} NaN keys differ", e_vals, a_vals)


def _sets_match(xs: list, ys: list, tol: Tolerance) -> bool:
    if all(_plain_real(v) for v in xs + ys):
        # numbers: pair NaNs with NaNs and the rest in sorted order (fast, and exact for a line),
        # sorted as Python numbers because np.float32(1) < 1e308 overflows
        x_nan, y_nan = [v for v in xs if _is_nan(v)], [v for v in ys if _is_nan(v)]
        if len(x_nan) != len(y_nan) or (x_nan and not tol.equal_nan):
            return False
        xs, ys = (sorted((v for v in side if not _is_nan(v)), key=normalize) for side in (xs, ys))
        return all(_compare(x, y, tol) is None for x, y in zip(xs, ys))
    if len(xs) <= 300:
        return _perfect_matching(xs, ys, tol)
    try:  # large sets: pair the elements in sorted order (exact for numbers)
        xs, ys = sorted(xs), sorted(ys)
    except TypeError:
        return False
    return all(_compare(x, y, tol) is None for x, y in zip(xs, ys))


def _plain_real(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _perfect_matching(xs: list, ys: list, tol: Tolerance) -> bool:
    """Can every x be paired with a different y that it compares equal to? (Kuhn's algorithm)"""
    return _match_all([[_compare(x, y, tol) is None for y in ys] for x in xs])


def _match_all(ok: list[list[bool]]) -> bool:
    """ok[i][j]: may i be paired with j? True when every i can get a j of its own."""
    owner = [-1] * len(ok)  # owner[j] = the i paired with j

    def place(i: int, seen: list) -> bool:
        for j in range(len(ok)):
            if ok[i][j] and not seen[j]:
                seen[j] = True
                if owner[j] == -1 or place(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return all(place(i, [False] * len(ok)) for i in range(len(ok)))


def _fieldwise_dataclass(x: Any) -> bool:
    """Dataclass instance whose equality is the generated field-by-field one (or identity).

    A class that defines its own ``__eq__`` keeps it: it may ignore some fields on purpose.
    """
    if not dataclasses.is_dataclass(x) or isinstance(x, type):
        return False
    eq = type(x).__eq__
    if eq is object.__eq__:  # eq=False: identity, which is useless for comparing two results
        return True
    code = getattr(eq, "__code__", None)
    # dataclasses builds __eq__ with exec(), so its code comes from "<string>" (Python 3.10-3.14)
    return bool(type(x).__dataclass_params__.eq and code is not None and code.co_filename == "<string>")


def _is_exact(x: Any) -> bool:
    return isinstance(x, (decimal.Decimal, fractions.Fraction, numbers.Integral)) and not isinstance(x, bool)


def _compare_exact(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    """Decimal and Fraction values (possibly against ints) are exact, so they are compared exactly:
    the rtol / atol tolerances are for floats. Going through float would call 1.00000001 and
    1.00000002 equal, and every Decimal beyond the float range infinite."""
    def nan(x: Any) -> bool:
        return isinstance(x, decimal.Decimal) and x.is_nan()

    if nan(e) or nan(a):
        if nan(e) and nan(a) and tol.equal_nan:
            return None
        return Difference(path, "NaN mismatch", e, a)
    try:
        equal = bool(e == a)
    except (ArithmeticError, TypeError):  # e.g. a signaling comparison in a strict decimal context
        equal = False
    if not equal:
        return Difference(path, "exact number mismatch", e, a)
    if (tol.strict_types and isinstance(e, decimal.Decimal) and isinstance(a, decimal.Decimal)
            and e.is_zero() and a.is_zero() and e.is_signed() != a.is_signed()):
        return Difference(path, "signed zero mismatch", e, a)
    return None


def _compare_numbers(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    if tol.strict_types and type(e) is not type(a):
        return Difference(path, f"type {type(e).__name__} vs {type(a).__name__}", e, a)
    if isinstance(e, numbers.Integral) and isinstance(a, numbers.Integral):
        return None if e == a else Difference(path, "integer mismatch", e, a)
    if _is_exact(e) and _is_exact(a):
        return _compare_exact(e, a, tol, path)
    if isinstance(e, complex) or isinstance(a, complex):
        ce, ca = complex(e), complex(a)
        for part, xe, xa in (("real", ce.real, ca.real), ("imag", ce.imag, ca.imag)):
            d = _compare_numbers(xe, xa, tol, path)  # keeps strict_types, so signed zeros count here too
            if d is not None:
                return Difference(path, f"complex mismatch ({part} part: {d.reason})", e, a)
        return None
    try:
        fe, fa = (math.nan if _is_nan(x) else float(x) for x in (e, a))  # float(Decimal("sNaN")) raises
    except OverflowError:  # e.g. an exact Python int beyond the float range vs a float
        return Difference(path, "number too large to compare as float", e, a)
    if math.isnan(fe) or math.isnan(fa):
        if math.isnan(fe) and math.isnan(fa) and tol.equal_nan:
            return None
        return Difference(path, "NaN mismatch", e, a)
    if math.isinf(fe) or math.isinf(fa):
        return None if fe == fa else Difference(path, "infinity mismatch", e, a)
    if tol.strict_types and fe == 0.0 and fa == 0.0 and math.copysign(1.0, fe) != math.copysign(1.0, fa):
        return Difference(path, "signed zero mismatch", e, a)
    # numpy-style asymmetric check: |a - e| <= atol + rtol * |e|
    if abs(fa - fe) <= tol.atol + tol.rtol * abs(fe):
        return None
    return Difference(path, f"float mismatch (abs diff {abs(fa - fe):.3g})", e, a)


def _compare_arrays(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    with np.errstate(all="ignore"):  # inf - inf, overflow: the caller may have made them errors
        return _compare_arrays_quietly(e, a, tol, path)


def _to_array(x: Any) -> Any:
    """A list or another value as an array. numpy gives all elements one type: [1, "a"] becomes
    ["1", "a"], True among numbers 1.0, and text loses NULs at its end. Such values are kept as they are."""
    if isinstance(x, np.ndarray):
        return x
    arr = np.asarray(x)
    if arr.dtype.kind not in "iufcSU":
        return arr
    raw = np.asarray(x, dtype=object)
    if raw.shape != arr.shape:
        return arr
    kinds = set(map(type, raw.flat))
    if arr.dtype.kind in "SU":
        nul = "\0" if arr.dtype.kind == "U" else b"\0"
        lossy = len(kinds) > 1 or not kinds <= {str, bytes} or any(v.endswith(nul) for v in raw.flat)
    else:
        lossy = any(issubclass(t, _BOOLS) for t in kinds)
    return raw if lossy else arr


def _compare_arrays_quietly(e: Any, a: Any, tol: Tolerance, path: str) -> Difference | None:
    if not (isinstance(e, np.ndarray) and isinstance(a, np.ndarray)):
        if tol.strict_types:
            return Difference(path, f"type {type(e).__name__} vs {type(a).__name__}", e, a)
        try:
            e, a = _to_array(e), _to_array(a)
        except Exception as exc:  # noqa: BLE001
            return Difference(path, f"cannot convert to array ({message(exc)})", e, a)
    if e.shape != a.shape:
        return Difference(path, f"shape {e.shape} vs {a.shape}", e.shape, a.shape)
    if tol.strict_types and e.dtype != a.dtype:
        return Difference(path, f"dtype {e.dtype} vs {a.dtype}", e.dtype, a.dtype)

    if e.dtype.names and e.dtype.names == a.dtype.names:  # structured: field by field
        for name in e.dtype.names:
            d = _compare_arrays(e[name], a[name], tol, f"{path}[{name!r}]")
            if d:
                return d
        return None

    if e.dtype.names or a.dtype.names:
        return Difference(path, f"dtype {e.dtype} vs {a.dtype}", e, a)

    if isinstance(e, np.ma.MaskedArray) or isinstance(a, np.ma.MaskedArray):
        e_mask, a_mask = np.ma.getmaskarray(e), np.ma.getmaskarray(a)
        d = _compare_arrays(e_mask, a_mask, tol, f"{path}.mask")
        if d:
            return d
        e, a = np.array(np.ma.getdata(e)), np.array(np.ma.getdata(a))  # copies
        for x in (e, a):
            x[e_mask] = np.zeros(1, x.dtype)[0]  # what is behind the mask does not count

    if (e.dtype.kind in "mM") != (a.dtype.kind in "mM") and "O" not in (e.dtype.kind, a.dtype.kind):
        return Difference(path, f"dtype {e.dtype} vs {a.dtype}", e, a) if e.size else None  # a time, a number

    if e.size and (e.dtype.kind == "b") != (a.dtype.kind == "b") and e.dtype.kind in "biufc" and a.dtype.kind in "biufc":
        # like single values: a mask turned into 0s and 1s selects other elements as an index
        return Difference(path, f"bool mismatch (dtype {e.dtype} vs {a.dtype})", e, a)

    numeric = e.dtype.kind in "biufc" and a.dtype.kind in "biufc"
    signed_zero = None
    if numeric and (e.dtype.kind in "fc" or a.dtype.kind in "fc"):
        if e.dtype.kind == "c" or a.dtype.kind == "c":
            # real and imaginary parts separately, as for complex scalars: np.isclose counts any two
            # complex values with a NaN part as equal, whatever the other part is
            close = (np.isclose(np.real(a), np.real(e), rtol=tol.rtol, atol=tol.atol, equal_nan=tol.equal_nan)
                     & np.isclose(np.imag(a), np.imag(e), rtol=tol.rtol, atol=tol.atol, equal_nan=tol.equal_nan))
        else:
            close = np.isclose(a, e, rtol=tol.rtol, atol=tol.atol, equal_nan=tol.equal_nan)
        if tol.strict_types:  # np.isclose treats -0.0 and 0.0 as equal; strict mode must not
            signed_zero = np.zeros(e.shape, bool)
            parts = [(np.real(e), np.real(a))]
            if e.dtype.kind == "c" or a.dtype.kind == "c":
                parts.append((np.imag(e), np.imag(a)))
            for pe, pa in parts:
                signed_zero |= (pe == 0) & (pa == 0) & (np.signbit(pe) != np.signbit(pa))
            close = close & ~signed_zero
    else:
        is_object = e.dtype.kind == "O" or a.dtype.kind == "O"
        try:
            if is_object:
                # numpy < 1.25 warns (DeprecationWarning) when == fails on object arrays holding
                # arrays; the failure is handled below, so the warning would only be noise
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    close = np.asarray(e == a)
            else:
                close = np.asarray(e == a)
            if close.shape != e.shape:  # elementwise comparison failed
                raise ValueError("no elementwise result")
            close = close.astype(bool)
        except Exception:  # noqa: BLE001 - e.g. object arrays holding arrays
            # object arrays: mark everything as different, then compare element by element below
            close = np.zeros(e.shape, bool) if is_object else np.full(e.shape, bool(np.array_equal(e, a)))
        if tol.equal_nan and e.dtype.kind in "mM" and a.dtype.kind in "mM":
            close = close | (np.isnat(e) & np.isnat(a))
    if e.dtype.kind == "O" or a.dtype.kind == "O":
        # == calls 1, 1.0 and True the same, and 0.0 and -0.0; the rules for single values do not always.
        # And == of a container or another object can be "true" without a match (see _verdict).
        same = (not tol.strict_types and type(x) is type(y) and type(x) in _SCALARS for x, y in zip(e.flat, a.flat))
        close = np.array(np.asarray(close) & np.fromiter(same, bool, e.size).reshape(e.shape))
    if not close.all() and (e.dtype.kind == "O" or a.dtype.kind == "O"):
        # object arrays (e.g. pandas columns holding None / NaN / strings): compare the
        # differing elements one by one with the normal rules
        close = close.copy()
        for idx in map(tuple, np.argwhere(~close)):
            close[idx] = _compare(e[idx], a[idx], tol) is None
    if close.all():
        return None
    bad = np.argwhere(~close)
    idx = tuple(int(i) for i in bad[0])
    where = f"{path}[{', '.join(map(str, idx))}]" if idx else path
    reason = f"{len(bad)} of {e.size} elements differ"
    if signed_zero is not None and signed_zero[idx]:
        reason += " (signed zero mismatch)"
    return Difference(where, reason, e[idx] if idx else e, a[idx] if idx else a)
