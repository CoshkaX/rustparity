"""Deterministic input generation from type hints.

No Hypothesis dependency: a seeded ``random.Random`` drives generation and
edge cases (0, -1, empty, inf, nan, ...) are mixed in on purpose, since those
are where ports usually diverge.
"""

from __future__ import annotations

import collections
import collections.abc
import dataclasses
import datetime as dt
import decimal
import enum
import fractions
import hashlib
import inspect
import io
import ipaddress
import math
import pathlib
import pickle
import random
import sys
import types
import typing
import uuid
from dataclasses import InitVar, dataclass, field, fields, is_dataclass
from typing import Any, Callable, Iterator

from ._text import message, show
from ._stubs import _MISSING  # a parameter without a type hint

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


_ABSTRACT = {  # abstract types common in stubs -> the concrete type generated for them
    collections.abc.Sequence: list, collections.abc.MutableSequence: list,
    collections.abc.Iterable: list, collections.abc.Collection: list,
    collections.abc.Mapping: dict, collections.abc.MutableMapping: dict,
    collections.abc.Set: set, collections.abc.MutableSet: set,
    collections.abc.Container: list, collections.abc.Reversible: list,
    typing.BinaryIO: io.BytesIO, typing.TextIO: io.StringIO,
}
if sys.version_info >= (3, 11):
    _ABSTRACT[typing.LiteralString] = str
if sys.version_info >= (3, 12):
    _ABSTRACT[collections.abc.Buffer] = bytes


def _type_hints(obj: Any) -> dict[str, Any]:
    hints = typing.get_type_hints(obj)
    if sys.version_info >= (3, 11):
        return hints
    # Python 3.10 leaves the quoted part of list["Node"] as a string
    fn = inspect.unwrap(obj) if callable(obj) and not isinstance(obj, type) else obj
    names = getattr(fn, "__globals__", None) or vars(sys.modules.get(getattr(obj, "__module__", None) or "", typing))
    if isinstance(obj, type):
        names = {obj.__name__: obj, **names}
    return {k: _unquote(h, names) for k, h in hints.items()}


def _unquote(hint: Any, names: dict[str, Any]) -> Any:
    if isinstance(hint, str):
        try:
            return _unquote(eval(hint, dict(names)), names)  # noqa: S307 - as get_type_hints does
        except Exception:  # noqa: BLE001 - reported later as a hint without a generator
            return hint
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if not args or origin in (typing.Literal, collections.abc.Callable):
        return hint
    new = tuple(_unquote(a, names) for a in args)
    if all(a is b for a, b in zip(args, new)):
        return hint
    if origin is typing.Union or origin is types.UnionType:
        return typing.Union[new]
    return types.GenericAlias(origin, new)


_NEW_TYPE = type(typing.NewType("_probe", int))
_ALIAS_TYPE = getattr(typing, "TypeAliasType", None)  # `type X = ...`, Python 3.12+


def _concrete(hint: Any) -> Any:
    """``Sequence[int]`` -> ``list[int]``, ``Mapping[str, int]`` -> ``dict[str, int]``, ...
    Names for another type (``NewType``, ``type X = ...``, ``Annotated``) -> that type."""
    for _ in range(100):  # a NewType of a NewType, ...
        if typing.get_origin(hint) is typing.Annotated:
            hint = typing.get_args(hint)[0]
        elif isinstance(hint, _NEW_TYPE) and hasattr(hint, "__supertype__"):
            hint = hint.__supertype__
        elif _ALIAS_TYPE is not None and isinstance(hint, _ALIAS_TYPE):
            hint = hint.__value__
        else:
            break
    origin = typing.get_origin(hint) or hint
    if origin is typing.IO:
        return io.StringIO if typing.get_args(hint) == (str,) else io.BytesIO
    try:
        target = _ABSTRACT.get(origin)
    except TypeError:  # unhashable hint
        return hint
    if target is None:
        return hint
    args = typing.get_args(hint)
    return target[args] if args else target


class GenerationError(TypeError):
    """Inputs cannot be generated automatically (missing or unsupported type hints). Pass ``inputs=``."""


def fingerprint(value: Any) -> Any:
    """Something hashable that two inputs share only when they are the same input. Their repr()
    does not do: arrays, tensors and data frames round their numbers in it and leave out the middle."""
    try:
        return _fingerprint(value)
    except RecursionError:  # a list that holds itself
        return show(value)


def _fingerprint(value: Any) -> Any:
    if isinstance(value, Case):
        return ("Case", _fingerprint(value.args), _fingerprint(value.kwargs))
    name = type(value).__name__
    if type(value) in (list, tuple, collections.deque) or isinstance(value, tuple) and hasattr(value, "_fields"):
        return (name, getattr(value, "maxlen", None), tuple(_fingerprint(v) for v in value))
    if type(value) in (set, frozenset):
        return (name, len(value), frozenset(_fingerprint(v) for v in value))  # two NaNs look the same
    if type(value) in (dict, collections.defaultdict):
        return (name, tuple((_fingerprint(k), _fingerprint(v)) for k, v in value.items()))
    if is_dataclass(value) and not isinstance(value, type) and not hasattr(value, "__dict__"):  # slots=True
        return (name, tuple((f.name, _fingerprint(getattr(value, f.name, None))) for f in fields(value)))
    module = type(value).__module__.split(".")[0]
    if module in ("numpy", "pandas", "polars", "torch", "jax", "jaxlib", "cupy") or hasattr(value, "__dict__"):
        try:
            return (type(value).__name__, hashlib.blake2b(pickle.dumps(value)).digest())  # not kept: it can be big
        except Exception:  # noqa: BLE001 - not picklable: repr has to do
            pass
    return show(value)


@dataclass
class Case:
    """One call: ``fn(*args, **kwargs)``."""

    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        parts = [show(a) for a in self.args] + [f"{k}={show(v)}" for k, v in self.kwargs.items()]
        if len(parts) == 1 and self.args:
            return f"({parts[0]},)"  # like a 1-tuple, so ([1],) is not read as a list
        return f"({', '.join(parts)})"


@dataclass
class GenConfig:
    int_range: tuple[int, int] = (-(2**31), 2**31 - 1)
    float_range: tuple[float, float] = (-1e6, 1e6)
    special_floats: bool = True  # include inf, -inf, nan, -0.0
    max_len: int = 16  # for str / list / set / dict / 1-D arrays
    edge_prob: float = 0.2

    def __post_init__(self) -> None:
        if self.max_len < 0:
            raise ValueError(f"max_len must be >= 0 (got {self.max_len!r})")
        if not 0.0 <= self.edge_prob <= 1.0:
            raise ValueError(f"edge_prob must be between 0 and 1 (got {self.edge_prob!r})")
        for name in ("int_range", "float_range"):
            lo, hi = getattr(self, name)
            if not lo <= hi:
                raise ValueError(f"{name} must be (low, high) with low <= high (got {(lo, hi)!r})")
            if name == "float_range" and not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"float_range must be finite (got {(lo, hi)!r}); special_floats adds inf and nan")


_MAX_DATACLASS_DEPTH = 20

_ALPHABET = "abcXYZ019 _-.çğıİöşüÇĞÖŞÜ€😀\n\t"

_SPECIAL_FLOATS = [0.0, -0.0, 1.0, -1.0, 1e-308, 5e-324, float("inf"), float("-inf"), float("nan")]


class Generator:
    def __init__(self, seed: int = 0, config: GenConfig | None = None):
        self.rng = random.Random(seed)
        self.cfg = config or GenConfig()
        self._building: list[type] = []  # classes whose fields are being generated, outermost first
        self._typevars: dict[Any, Any] = {}  # the type each TypeVar stands for in the current case

    def new_case(self) -> None:
        """Forget the types chosen for TypeVars: ``f(a: AnyStr, b: AnyStr)`` gets two values of
        the same type within a case, but not the same type in every case."""
        self._typevars.clear()

    def _nesting(self) -> int:
        """How many times the innermost class being built occurs in itself (1 = not nested)."""
        return self._building.count(self._building[-1]) if self._building else 0

    def _length(self) -> int:
        """A random container length. Inside a class that contains itself (a tree node with a
        list of nodes) it shrinks with every level, or the value would grow without end."""
        most = self.cfg.max_len >> 2 * max(0, self._nesting() - 1)
        return 0 if self._edge() else self.rng.randint(0, most)

    def _edge(self) -> bool:
        return self.rng.random() < self.cfg.edge_prob

    def value(self, hint: Any) -> Any:
        """A random value of the type; GenerationError when there is no generator for it."""
        if _ALIAS_TYPE is not None and isinstance(hint, _ALIAS_TYPE):
            self._building.append(hint)  # `type Json = int | list[Json]` contains itself, like a class
            try:
                if self._nesting() > _MAX_DATACLASS_DEPTH:
                    raise GenerationError(f"type {hint} contains itself without end; pass explicit inputs")
                return self.value(hint.__value__)
            finally:
                self._building.pop()
        try:
            return self._value(hint)
        except GenerationError:
            raise
        except TypeError as exc:
            if "unhashable" in str(exc):  # set[list[int]], dict[list[int], str]
                raise GenerationError(f"cannot generate {_type_name(hint)}: {exc}; pass explicit inputs") from None
            raise

    def _value(self, hint: Any) -> Any:
        r, cfg = self.rng, self.cfg
        hint = _concrete(hint)
        origin, args = typing.get_origin(hint), typing.get_args(hint)

        if hint is Any or hint is inspect.Parameter.empty:
            raise GenerationError("cannot generate a value without a type hint; pass explicit inputs")
        if origin is typing.Union or (sys.version_info >= (3, 10) and origin is types.UnionType):
            return self._union(args)
        if origin is typing.Literal:
            return r.choice(args)
        if hint is type(None) or hint is None:
            return None
        if hint is bool:
            return r.random() < 0.5
        if hint is int:
            lo, hi = cfg.int_range
            if self._edge():
                return r.choice([v for v in (0, 1, -1, lo, hi) if lo <= v <= hi])
            return r.randint(lo, hi)
        if hint is float:
            if self._edge():
                lo, hi = cfg.float_range
                pool = _SPECIAL_FLOATS if cfg.special_floats else [0.0, 1.0, -1.0, 1e-308]
                # finite edge values only inside float_range, like the int edges; inf and nan are
                # governed by special_floats
                pool = [v for v in pool if not math.isfinite(v) or lo <= v <= hi]
                if pool:
                    return r.choice(pool)
            lo, hi = cfg.float_range
            if math.isinf(hi - lo):  # nearly every float: the width itself does not fit in one
                return 2 * r.uniform(lo / 2, hi / 2)
            return r.uniform(lo, hi)
        if hint is str:
            n = self._length()
            return "".join(r.choice(_ALPHABET) for _ in range(n))
        if hint is bytes:
            n = self._length()
            return bytes(r.randrange(256) for _ in range(n))
        if hint is bytearray:
            return bytearray(self.value(bytes))
        if hint is decimal.Decimal:
            if self._edge():
                pool = ["0", "-0", "1", "-1", "0.1", "1E+30", "1E-30", "9999999999999999999999999999"]
                if cfg.special_floats:
                    pool += ["NaN", "Infinity", "-Infinity"]
                return decimal.Decimal(r.choice(pool))
            return decimal.Decimal(r.randint(-10**12, 10**12)).scaleb(-r.randint(0, 12))
        if hint is fractions.Fraction:
            if self._edge():
                return fractions.Fraction(r.choice([0, 1, -1]))
            return fractions.Fraction(r.randint(-10**6, 10**6), r.randint(1, 10**6))
        if hint is complex:
            return complex(self.value(float), self.value(float))
        if hint in (dt.datetime, dt.date, dt.time, dt.timedelta):
            return self._datetime(hint)
        if origin in (list, typing.List) or hint is list:
            inner = args[0] if args else int
            n = self._length()
            return [self.value(inner) for _ in range(n)]
        if (collection := origin or hint) in (set, frozenset):
            inner = args[0] if args else int
            n = self._length()
            return collection(self.value(inner) for _ in range(n))
        if hint is tuple:
            return tuple(self.value(int) for _ in range(self._length()))
        if origin in (tuple, typing.Tuple):
            if len(args) == 2 and args[1] is Ellipsis:
                if self._nesting() > 1:
                    return tuple(self.value(args[0]) for _ in range(self._length()))
                return tuple(self.value(args[0]) for _ in range(r.randint(0, cfg.max_len)))
            return tuple(self.value(a) for a in args)
        if origin in (dict, typing.Dict) or hint is dict:
            k, v = args if args else (str, int)
            n = self._length()
            return {self.value(k): self.value(v) for _ in range(n)}
        if isinstance(hint, type) and is_dataclass(hint):
            return self._dataclass(hint)
        if isinstance(hint, typing.TypeVar):
            return self._typevar(hint)
        if _is_typeddict(hint):
            return self._typeddict(hint)
        if isinstance(hint, type) and origin is None:
            if issubclass(hint, enum.Enum):
                return self._enum(hint)
            if issubclass(hint, tuple) and hasattr(hint, "_fields"):
                return self._namedtuple(hint)
            if hint in _STDLIB:
                return _STDLIB[hint](self)
        if (kind := origin or hint) in _COLLECTIONS:
            return self._collection(kind, args, self._length())
        if np is not None and _is_ndarray(hint, origin):
            return self._array(_find_np_scalar(args), ndim=_find_ndim(args), dims=_find_dims(args))
        if np is not None and isinstance(hint, type) and issubclass(hint, np.generic):
            return self._np_scalar(hint)
        raise GenerationError(f"no generator for type hint {hint!r}; pass explicit inputs")

    def _union(self, args: tuple) -> Any:
        """A value of one member of a Union, chosen among the members that can be generated
        (``bytes | memoryview`` gives bytes: memoryviews cannot be deep-copied)."""
        first = self.rng.choice(args)  # one draw, as before, so seeds give the same cases as in 0.5
        options = [first, *(a for a in args if a is not first)]
        if self._nesting() > 3:
            # deep inside a class that contains itself (`left: Node | None`): end it here
            options.sort(key=_has_fields)
        for option in options:
            try:
                return self.value(option)
            except GenerationError:
                continue
        raise GenerationError(f"no generator for any member of Union{list(args)!r}; pass explicit inputs")

    def _datetime(self, hint: type) -> Any:
        """Naive dates and times across the whole supported range, with the usual edge cases."""
        r = self.rng
        if hint is dt.timedelta:
            if self._edge():
                return r.choice([dt.timedelta(0), dt.timedelta(microseconds=1), dt.timedelta(microseconds=-1),
                                 dt.timedelta(days=1), dt.timedelta.min, dt.timedelta.max])
            return dt.timedelta(days=r.randint(-100_000, 100_000), seconds=r.randrange(86_400),
                                microseconds=r.randrange(1_000_000))
        if hint is dt.time:
            if self._edge():
                return r.choice([dt.time.min, dt.time.max, dt.time(12)])
            return dt.time(r.randrange(24), r.randrange(60), r.randrange(60), r.randrange(1_000_000))
        if self._edge():
            day = r.choice([dt.date.min, dt.date.max, dt.date(1970, 1, 1), dt.date(2000, 2, 29),
                            dt.date(1900, 3, 1), dt.date(2038, 1, 19), dt.date(1969, 12, 31)])
        else:
            day = dt.date.fromordinal(r.randint(1, dt.date.max.toordinal()))
        if hint is dt.date:
            return day
        moment = self._datetime(dt.time) if not self._edge() else r.choice([dt.time.min, dt.time.max])
        return dt.datetime.combine(day, moment)

    def _np_scalar(self, scalar: type) -> Any:
        """A numpy scalar such as ``np.float32(1.5)``, within the range of its type."""
        scalar = _concrete_scalar(scalar)
        if issubclass(scalar, np.timedelta64):  # numpy counts it among the integers
            raise GenerationError("no generator for numpy scalar type timedelta64; pass explicit inputs")
        if issubclass(scalar, np.bool_):
            return scalar(self.rng.random() < 0.5)
        if issubclass(scalar, np.integer):
            info = np.iinfo(scalar)
            lo, hi = max(int(info.min), self.cfg.int_range[0]), min(int(info.max), self.cfg.int_range[1])
            if lo > hi:
                raise GenerationError(f"int_range {self.cfg.int_range} does not overlap the range of {scalar.__name__}")
            if self._edge():
                return scalar(self.rng.choice([v for v in (0, 1, -1, lo, hi) if lo <= v <= hi]))
            return scalar(self.rng.randint(lo, hi))
        if issubclass(scalar, np.inexact):
            v = self.value(float)
            biggest = float(np.finfo(scalar).max)
            if math.isfinite(v):
                v = max(-biggest, min(biggest, v))
            return scalar(v)
        raise GenerationError(f"no generator for numpy scalar type {scalar.__name__}; pass explicit inputs")

    def _fields(self, cls: type, what: str, names: Any) -> dict[str, Any]:
        """A value for each named field of a dataclass, NamedTuple or TypedDict."""
        if len(self._building) >= _MAX_DATACLASS_DEPTH:
            raise GenerationError(
                f"{cls.__name__}: {what} nested more than {_MAX_DATACLASS_DEPTH} levels deep "
                f"(does a field always contain the same {what}?); pass explicit inputs")
        try:
            hints = _type_hints(cls)
        except Exception as exc:  # unresolvable forward reference, bad annotation, ...
            raise GenerationError(f"cannot resolve the type hints of {what} {cls.__name__}: {exc}") from exc
        untyped = [n for n in names if n not in hints]
        if untyped:
            raise GenerationError(f"{cls.__name__}: fields without type hints: {untyped}; pass explicit inputs")
        self._building.append(cls)
        try:
            return {n: self.value(h.type if isinstance(h := hints[n], InitVar) else h) for n in names}
        finally:
            self._building.pop()

    def _build(self, cls: Any, what: str, names: Any) -> Any:
        """An object of a class from random fields, drawn again when the class rejects them."""
        for _ in range(100):
            values = self._fields(cls, what, names)
            try:
                return cls(**values)
            except Exception as exc:  # noqa: BLE001 - __post_init__ checks its fields
                error = exc
        raise GenerationError(f"{cls.__name__} rejected 100 random sets of fields (the last with "
                              f"{type(error).__name__}: {message(error)}); pass explicit inputs") from error

    def _dataclass(self, cls: type) -> Any:
        init_vars = [n for n, f in cls.__dataclass_fields__.items()  # type: ignore[attr-defined]
                     if f._field_type is dataclasses._FIELD_INITVAR and f.init]  # type: ignore[attr-defined]
        return self._build(cls, "dataclass", [f.name for f in fields(cls) if f.init] + init_vars)

    def _namedtuple(self, cls: Any) -> Any:
        return self._build(cls, "NamedTuple", cls._fields)

    def _typeddict(self, cls: Any) -> dict:
        """Required keys always, each optional one half of the time."""
        optional = [k for k in sorted(cls.__optional_keys__) if self.rng.random() < 0.5]
        return self._fields(cls, "TypedDict", sorted(cls.__required_keys__) + optional)

    def _enum(self, cls: Any) -> Any:
        """A member; for a Flag, any combination of members, the empty one included."""
        members = list(cls)
        if not members:
            raise GenerationError(f"{cls.__name__} has no members; pass explicit inputs")
        if not issubclass(cls, enum.Flag):
            return self.rng.choice(members)
        value = cls(0)
        if not self._edge():
            for m in self.rng.sample(members, self.rng.randint(1, len(members))):
                value |= m
        return value

    def _typevar(self, var: Any) -> Any:
        """One of the constraints (the same one all through a case), or a value of the bound."""
        if var not in self._typevars:
            if var.__constraints__:
                self._typevars[var] = self.rng.choice(var.__constraints__)
            elif var.__bound__ is not None and not isinstance(var.__bound__, typing.ForwardRef):
                self._typevars[var] = var.__bound__
            else:
                raise GenerationError(f"no generator for the unconstrained type variable {var}; "
                                      "pass explicit inputs")
        return self.value(self._typevars[var])

    def _collection(self, kind: Any, args: tuple, n: int) -> Any:
        """deque, OrderedDict, defaultdict and Counter with up to ``n`` elements."""
        if kind is collections.deque:
            return collections.deque(self.value(args[0] if args else int) for _ in range(n))
        if kind is collections.Counter:
            return collections.Counter({self.value(args[0] if args else str): self.rng.randint(1, 20)
                                        for _ in range(n)})
        k, v = args if args else (str, int)
        items = {self.value(k): self.value(v) for _ in range(n)}
        if kind is collections.defaultdict:
            factory = typing.get_origin(v) or v
            return kind(factory if factory in _FACTORIES else None, items)
        return kind(items)

    def sized(self, hint: Any, n: int) -> Any:
        """Like :meth:`value`, but a size-dependent top-level value gets exactly ``n`` elements.

        Nested containers keep their normal (small) random sizes. Non-sized hints
        (``int``, ``float``...) are generated as usual.
        """
        if n < 0:
            raise ValueError("size must be >= 0")
        r = self.rng
        hint = _concrete(hint)
        origin, args = typing.get_origin(hint), typing.get_args(hint)
        if origin is typing.Union or (sys.version_info >= (3, 10) and origin is types.UnionType):
            sized = [a for a in args if is_sized_hint(a)]
            return self.sized(sized[0], n) if sized else self.value(hint)
        if hint is str:
            return "".join(r.choice(_ALPHABET) for _ in range(n))
        if hint in (bytes, bytearray):
            return hint(r.randrange(256) for _ in range(n))
        if origin in (list, typing.List) or hint is list:
            inner = args[0] if args else int
            return [self.value(inner) for _ in range(n)]
        if (collection := origin or hint) in (set, frozenset):
            return collection(self._distinct(args[0] if args else int, n, collection.__name__, "elements"))
        if collection is collections.deque:
            return self._collection(collection, args, n)
        if hint is tuple:
            return tuple(self.value(int) for _ in range(n))
        if origin in (tuple, typing.Tuple) and len(args) == 2 and args[1] is Ellipsis:
            return tuple(self.value(args[0]) for _ in range(n))
        if origin in (dict, typing.Dict) or hint is dict:
            k, v = args if args else (str, int)
            return {key: self.value(v) for key in self._distinct(k, n, "dict", "keys")}
        if np is not None and _is_ndarray(hint, origin):
            dims = _find_dims(args)
            if dims:  # scale the rows, keep sizes the hint fixes for the other dimensions
                dims = (None,) + dims[1:]
            return self._array(_find_np_scalar(args), n, ndim=_find_ndim(args), dims=dims)
        return self.value(hint)

    def _distinct(self, hint: Any, n: int, kind: str, what: str) -> list:
        """Exactly ``n`` different values of a type; GenerationError when it hasn't that many."""
        found: dict = {}  # not a set: the order must not depend on string hashing
        misses = 0
        while len(found) < n:
            before = len(found)
            try:
                found[self.value(hint)] = None
            except GenerationError:
                raise
            except TypeError as exc:
                raise GenerationError(f"cannot build a {kind} of type {_type_name(hint)}: {exc}") from None
            misses = 0 if len(found) > before else misses + 1
            if misses > 10_000:
                raise GenerationError(f"cannot build a {kind} with {n} distinct {what} of type {_type_name(hint)} "
                                      f"(found {len(found)}); pass smaller sizes or `make_input=`")
        return list(found)

    def _array(self, dtype: Any, n: int | None = None, ndim: int = 1, dims: tuple | None = None) -> Any:
        """An array with ``n`` rows (random if None). Other dimensions use the size a shape hint
        fixes with ``Literal[k]``, or else 1-4 elements."""
        if ndim == 0:
            shape: tuple = ()
        else:
            if dims and dims[0] is not None:
                n = dims[0]  # the hint fixes the number of rows too
            if n is None:
                n = 0 if self._edge() else self.rng.randint(min(1, self.cfg.max_len), self.cfg.max_len)
            fixed = list(dims or ())[1:]
            shape = (n,) + tuple(fixed[i] if i < len(fixed) and fixed[i] is not None else self.rng.randint(1, 4)
                                 for i in range(ndim - 1))
        size = int(np.prod(shape, dtype=np.int64))
        flat = self._flat_array(dtype, size)
        return flat.reshape(shape)

    def _flat_array(self, dtype: Any, n: int) -> Any:
        seed = self.rng.randrange(2**32)
        g = np.random.default_rng(seed)
        if np.issubdtype(dtype, np.integer) and not np.issubdtype(dtype, np.timedelta64):
            info = np.iinfo(dtype)
            lo, hi = max(info.min, self.cfg.int_range[0]), min(info.max, self.cfg.int_range[1])
            if lo > hi:
                raise GenerationError(f"int_range {self.cfg.int_range} does not overlap the range of {np.dtype(dtype)}")
            return g.integers(lo, hi, size=n, endpoint=True, dtype=dtype)
        if np.issubdtype(dtype, np.bool_):
            return g.random(n) < 0.5
        if not np.issubdtype(dtype, np.number) or np.issubdtype(dtype, np.timedelta64):
            raise GenerationError(f"no generator for arrays of {np.dtype(dtype)}; pass explicit inputs")
        lo, hi = self.cfg.float_range
        biggest = float(np.finfo(dtype).max)  # e.g. 65504 for float16: stay finite
        lo, hi = max(lo, -biggest), min(hi, biggest)
        if lo > hi:
            raise GenerationError(f"float_range {self.cfg.float_range} does not overlap the range of {np.dtype(dtype)}")
        if math.isinf(hi - lo):
            arr = (2 * g.uniform(lo / 2, hi / 2, size=n)).astype(dtype)
        else:
            arr = g.uniform(lo, hi, size=n).astype(dtype)
        if self.cfg.special_floats and n and self._edge():
            arr[g.integers(0, n)] = self.rng.choice([np.inf, -np.inf, np.nan, -0.0])
        return arr


_COLLECTIONS = (collections.deque, collections.OrderedDict, collections.defaultdict, collections.Counter)
_FACTORIES = (int, float, str, bytes, bool, list, dict, set, tuple)


def _type_name(hint: Any) -> str:
    return hint.__name__ if isinstance(hint, type) and not typing.get_args(hint) else str(hint)


def _has_fields(hint: Any) -> bool:
    """A class whose values are generated field by field, so it may contain itself."""
    return _is_typeddict(hint) or (isinstance(hint, type) and (is_dataclass(hint) or hasattr(hint, "_fields")))


def _is_typeddict(hint: Any) -> bool:
    return isinstance(hint, type) and issubclass(hint, dict) and hasattr(hint, "__required_keys__")


# ---- standard library value types ----

_PATH_WORDS = ["data", "src", "a", "readme", "my file", "çığ", "archive", "v1.2", ".hidden", "UPPER"]
_PATH_SUFFIXES = ["", "", ".txt", ".py", ".tar.gz", ".JSON", "."]


def _path_parts(gen: Generator) -> list[str]:
    r = gen.rng
    parts = [r.choice(_PATH_WORDS) for _ in range(r.randint(0, 3))]
    return [*parts, r.choice(_PATH_WORDS) + r.choice(_PATH_SUFFIXES)]


def _path(gen: Generator) -> pathlib.Path:
    """A relative path below a folder that does not exist: the function under test may open,
    write or delete what it is given, so never the current folder, ``..`` or an absolute path."""
    return pathlib.Path(f"rustparity-{gen.rng.getrandbits(32):08x}", *_path_parts(gen))


def _pure_path(kind: Any) -> Callable[[Generator], Any]:
    def make(gen: Generator) -> Any:
        if gen._edge():
            return kind(gen.rng.choice(["", ".", "..", "/", "a/../b", "/a//b/", "C:\\x\\y.txt"]))
        return kind(gen.rng.choice(["", "", "/", ".."]), *_path_parts(gen))
    return make


def _uuid(gen: Generator) -> uuid.UUID:
    if gen._edge():
        return uuid.UUID(int=gen.rng.choice([0, 2**128 - 1, 1]))
    bits, version = gen.rng.getrandbits(128), gen.rng.choice([1, 3, 4, 5, None])
    return uuid.UUID(int=bits) if version is None else uuid.UUID(int=bits, version=version)


def _ip(kind: Any, bits: int) -> Callable[[Generator], Any]:
    """An address, or a network / interface, which also have a prefix length."""
    def make(gen: Generator) -> Any:
        r = gen.rng
        loopback = 1 if bits == 128 else 0x7F000001
        address = r.choice([0, 1, loopback, 2**bits - 1]) if gen._edge() else r.getrandbits(bits)
        if kind in (ipaddress.IPv4Address, ipaddress.IPv6Address):
            return kind(address)
        prefix = r.choice([0, bits]) if gen._edge() else r.randint(0, bits)
        if kind in (ipaddress.IPv4Network, ipaddress.IPv6Network):
            address = address >> (bits - prefix) << (bits - prefix)  # no bits set after the prefix
        return kind((address, prefix))
    return make


def _range(gen: Generator) -> range:
    """Small bounds: the function under test probably loops over it."""
    r, most = gen.rng, gen.cfg.max_len
    start = r.randint(-most, most)
    return range(start, start + r.randint(-most, 2 * most), r.choice([1, 1, 1, 2, 3, -1, -2]))


def _slice(gen: Generator) -> slice:
    r, most = gen.rng, gen.cfg.max_len

    def bound() -> int | None:
        return None if r.random() < 0.3 else r.randint(-most - 2, most + 2)
    return slice(bound(), bound(), r.choice([None, None, 1, 2, -1, -3]))


_STDLIB: dict[Any, Callable[[Generator], Any]] = {
    pathlib.Path: _path, type(pathlib.Path()): _path,
    pathlib.PurePath: _pure_path(pathlib.PurePath),
    pathlib.PurePosixPath: _pure_path(pathlib.PurePosixPath),
    pathlib.PureWindowsPath: _pure_path(pathlib.PureWindowsPath),
    uuid.UUID: _uuid, range: _range, slice: _slice,
    ipaddress.IPv4Address: _ip(ipaddress.IPv4Address, 32), ipaddress.IPv6Address: _ip(ipaddress.IPv6Address, 128),
    ipaddress.IPv4Network: _ip(ipaddress.IPv4Network, 32), ipaddress.IPv6Network: _ip(ipaddress.IPv6Network, 128),
    ipaddress.IPv4Interface: _ip(ipaddress.IPv4Interface, 32),
    ipaddress.IPv6Interface: _ip(ipaddress.IPv6Interface, 128),
    io.BytesIO: lambda gen: io.BytesIO(gen.value(bytes)), io.StringIO: lambda gen: io.StringIO(gen.value(str)),
}


def _is_ndarray(hint: Any, origin: Any) -> bool:
    if hint is np.ndarray or origin is np.ndarray:
        return True
    # numpy>=2: npt.NDArray is a TypeAliasType whose __value__ is np.ndarray[...]
    value = getattr(origin, "__value__", None)
    return value is not None and typing.get_origin(value) is np.ndarray


def _find_ndim(args: tuple) -> int:
    """Number of dimensions from a shape hint such as ``np.ndarray[tuple[int, int], ...]``; default 1."""
    for a in args:
        if typing.get_origin(a) in (tuple, typing.Tuple):
            dims = typing.get_args(a)
            if Ellipsis in dims:
                return 1
            return len(dims)  # tuple[()] -> 0-d
    return 1


def _find_dims(args: tuple) -> tuple | None:
    """Per-dimension sizes fixed by ``Literal[k]`` in a shape hint (None where not fixed)."""
    for a in args:
        if typing.get_origin(a) in (tuple, typing.Tuple):
            dims = typing.get_args(a)
            if Ellipsis in dims:
                return None
            out = []
            for d in dims:
                lit = typing.get_args(d) if typing.get_origin(d) is typing.Literal else ()
                out.append(lit[0] if len(lit) == 1 and isinstance(lit[0], int) and lit[0] >= 0 else None)
            return tuple(out)
    return None


def _concrete_scalar(scalar: Any) -> Any:
    """``npt.NDArray[np.floating]`` names a family of types: the usual member of it."""
    return {np.generic: np.float64, np.number: np.float64, np.inexact: np.float64, np.floating: np.float64,
            np.integer: np.int64, np.signedinteger: np.int64, np.unsignedinteger: np.uint64,
            np.complexfloating: np.complex128}.get(scalar, scalar)


def _find_np_scalar(args: tuple) -> Any:
    """Find the numpy scalar type inside e.g. (Shape, np.dtype[np.int32]); default float64."""
    for a in args:
        if isinstance(a, type) and issubclass(a, np.generic):
            return _concrete_scalar(a)
        found = _find_np_scalar(typing.get_args(a))
        if found is not np.float64 or np.float64 in typing.get_args(a):
            return found
    return np.float64


def is_sized_hint(hint: Any) -> bool:
    """True if values of this type have a length that :meth:`Generator.sized` controls."""
    hint = _concrete(hint)
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is typing.Union or (sys.version_info >= (3, 10) and origin is types.UnionType):
        return any(is_sized_hint(a) for a in args)
    if hint in (str, bytes, bytearray, list, dict, tuple, set, frozenset, collections.deque):
        return True
    if origin in (list, typing.List, dict, typing.Dict, set, frozenset, collections.deque):
        return True
    if origin in (tuple, typing.Tuple) and len(args) == 2 and args[1] is Ellipsis:
        return True
    return np is not None and _is_ndarray(hint, origin)


_PROVIDED = object()  # marks a parameter whose values come from `strategies=` instead of its type hint


def _runtime_params(fn: Callable) -> tuple[list[tuple[str, Any, Any, bool]] | None, Exception | None, bool, bool]:
    """(name, kind, hint or _MISSING, required) from the live signature, the hint-resolution error,
    whether any parameter carries an annotation, and whether it takes *args / **kwargs.
    The list is None when there is no signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # e.g. a compiled function without a text signature
        return None, None, False, False
    resolve_error: Exception | None = None
    try:
        source = _hint_source(fn)
        hints = _type_hints(source) if source is not None else {}
    except Exception as exc:  # noqa: BLE001 - e.g. a forward reference to an undefined name
        hints, resolve_error = {}, exc
    out, annotated, variadic = [], False, False
    for p in sig.parameters.values():
        if p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            variadic = True
            annotated = annotated or p.annotation is not p.empty
            continue
        annotated = annotated or p.annotation is not p.empty
        hint = hints.get(p.name, _MISSING)
        if hint is _MISSING and p.annotation is not p.empty and not isinstance(p.annotation, str):
            hint = p.annotation  # callable objects, functools.partial, ...: the signature's annotations
        out.append((p.name, p.kind, hint, p.default is p.empty))
    return out, resolve_error, annotated, variadic


def _hint_source(fn: Callable) -> Any:
    """Where the parameter hints of ``fn`` live: for a class, its ``__init__`` (or ``__new__``),
    not the class itself, whose annotations describe its attributes."""
    if isinstance(fn, type):
        for name in ("__init__", "__new__"):
            for klass in fn.__mro__:
                if name in vars(klass) and klass is not object:
                    member = vars(klass)[name]
                    member = getattr(member, "__func__", member)  # staticmethod __new__
                    return member if inspect.isfunction(member) else None
        return None
    return fn


def _param_plan(fn: Callable, stub: Any = None, provided: Any = ()) -> list[tuple[str, Any, Any, bool]]:
    """The parameters to fill for each case, as (name, kind, hint, required); hint is _PROVIDED for names in
    ``provided``. Required parameters come from the live signature, or from a ``.pyi`` stub when the
    function carries no annotations (compiled functions)."""
    from ._stubs import StubError, stub_params

    provided = set(provided)
    params, resolve_error, annotated, variadic = _runtime_params(fn)
    source = ""

    def incomplete(ps: list) -> list[str]:
        return [n for n, _k, h, req in ps if req and n not in provided and h is _MISSING]

    if params is None or (not annotated and (incomplete(params) or variadic)):
        try:
            found = stub_params(fn, stub)
        except StubError as exc:
            raise GenerationError(f"{_fn_name(fn)}: {exc}") from None
        if found is not None:
            path, sps = found
            from_stub = [(sp.name, sp.kind, sp.hint, sp.required) for sp in sps]
            if params is not None and not variadic:
                # generated positional arguments are passed by position, so only their number must
                # match (stubs often write positional-only names as __x); keyword-only ones by name
                def shape(ps: list) -> tuple[int, set]:
                    kw = inspect.Parameter.KEYWORD_ONLY
                    return (sum(1 for _n, k, _h, req in ps if req and k != kw),
                            {n for n, k, _h, req in ps if req and k == kw})
                if shape(params) != shape(from_stub):
                    live = [n for n, _k, _h, req in params if req]
                    declared = [n for n, _k, _h, req in from_stub if req]
                    raise GenerationError(
                        f"{_fn_name(fn)}: the stub {path.name} declares required parameters {declared}, "
                        f"but the function takes {live}; fix the stub or pass `inputs=`")
            params, source = from_stub, f" in {path.name}"
    if params is None:
        raise GenerationError(f"{_fn_name(fn)}: cannot read its signature and found no .pyi stub for it. "
                              "Pass `inputs=` or `strategies=`, or `stub=` with the path of a .pyi file.")
    unknown = provided - {n for n, *_ in params}
    if unknown:
        raise ValueError(f"{_fn_name(fn)}: `strategies=` names parameters it does not have: {sorted(unknown)} "
                         f"(its parameters: {[n for n, *_ in params]})")
    for i, (n, k, _h, req) in enumerate(params):
        if n in provided and not req and k == inspect.Parameter.POSITIONAL_ONLY:
            # it can only go by position, so every positional parameter before it needs a value too
            gaps = [m for m, mk, _mh, mreq in params[:i]
                    if mk != inspect.Parameter.KEYWORD_ONLY and not mreq and m not in provided]
            if gaps:
                raise ValueError(f"{_fn_name(fn)}: the positional-only parameter {n!r} comes after {gaps}, "
                                 "so give those values through `strategies=` too")
    missing = incomplete(params)
    if missing and resolve_error is not None and annotated:
        raise GenerationError(f"{_fn_name(fn)}: cannot resolve the type hints "
                              f"({type(resolve_error).__name__}: {resolve_error}). Pass `inputs=`.")
    if missing:
        hint = ("Annotate them, add a .pyi stub, or pass `inputs=` / `strategies=`." if not source
                else "Add annotations to the stub or pass `inputs=` / `strategies=`.")
        raise GenerationError(f"{_fn_name(fn)}: parameters without type hints{source}: {missing}. {hint}")
    plan, gap = [], False
    for n, k, h, req in params:
        if not (req or n in provided):
            gap = gap or k != inspect.Parameter.KEYWORD_ONLY
            continue
        if not req and k == inspect.Parameter.POSITIONAL_OR_KEYWORD and not gap:
            # an optional parameter given through `strategies=` goes by position when every
            # positional parameter before it has a value: the other function may name it
            # differently (BytesIO.read(size) vs Buffer.read(n_bytes)) or take it only by position
            k = inspect.Parameter.POSITIONAL_ONLY
        plan.append((n, k, _PROVIDED if n in provided else h, req))
    return plan


def says_nothing(fn: Callable, plan: list) -> bool:
    """Whether a function has no plan only because it takes ``(*args, **kwargs)``: calling it
    without arguments would just raise an error."""
    return not plan and _runtime_params(fn)[3]


def _required_param_hints(fn: Callable, stub: Any = None) -> tuple[list[Any], dict[str, Any]]:
    """Type hints of the required parameters: (positional, keyword-only by name)."""
    plan = _param_plan(fn, stub)
    positional = [h for _n, k, h, _r in plan if k != inspect.Parameter.KEYWORD_ONLY]
    keyword = {n: h for n, k, h, _r in plan if k == inspect.Parameter.KEYWORD_ONLY}
    return positional, keyword


def _fn_name(fn: Callable) -> str:
    return getattr(fn, "__name__", None) or type(fn).__name__


def cases_from_signature(fn: Callable, n: int, seed: int = 0, config: GenConfig | None = None, *,
                         stub: Any = None, provided: dict[str, list] | None = None) -> Iterator[Case]:
    """Yield ``n`` Cases for ``fn`` based on its parameter annotations (keyword-only ones included).

    stub: path of a .pyi file to read the annotations from when ``fn`` has none.
    provided: values to use for some parameters instead of generating them, by parameter name
        (one list per name, all the same length; case ``i`` uses item ``i % len``).
    """
    provided = provided or {}
    empty = [name for name, values in provided.items() if not values]
    if empty and n > 0:
        raise ValueError(f"no values given for {empty}")
    plan = _param_plan(fn, stub, provided)
    gen = Generator(seed, config)
    for i in range(n):
        yield _case_from_plan(plan, gen, provided, i)


def _case_from_plan(plan: list[tuple[str, Any, Any, bool]], gen: Generator,
                    provided: dict[str, list] | None, i: int) -> Case:
    """One Case for a parameter plan; parameters in ``provided`` take item ``i`` of their list."""
    args, kwargs = [], {}
    gen.new_case()
    for name, kind, hint, required in plan:
        value = provided[name][i % len(provided[name])] if hint is _PROVIDED else gen.value(hint)
        # required positional parameters come first, so they go by position; an optional one
        # (only present when given through `strategies=`) goes by position too when nothing
        # before it was skipped (see _param_plan), and by name otherwise
        if kind == inspect.Parameter.POSITIONAL_ONLY or (required and kind != inspect.Parameter.KEYWORD_ONLY):
            args.append(value)
        else:
            kwargs[name] = value
    return Case(tuple(args), kwargs)


def case_for_size(fn: Callable, size: int, seed: int = 0, config: GenConfig | None = None, *,
                  stub: Any = None) -> Case:
    """One Case for ``fn`` in which every size-dependent argument has exactly ``size`` elements."""
    positional, keyword = _required_param_hints(fn, stub)
    if not any(is_sized_hint(h) for h in [*positional, *keyword.values()]):
        raise GenerationError(f"{getattr(fn, '__name__', fn)}: no list/str/dict/set/array parameter to scale; "
                              "pass `make_input=`.")
    gen = Generator(seed, config)

    def make(h: Any) -> Any:
        return gen.sized(h, size) if is_sized_hint(h) else gen.value(h)

    return Case(tuple(make(h) for h in positional), {k: make(h) for k, h in keyword.items()})
