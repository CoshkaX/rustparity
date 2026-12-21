"""Deterministic input generation from type hints.

No Hypothesis dependency: a seeded ``random.Random`` drives generation and
edge cases (0, -1, empty, inf, nan, ...) are mixed in on purpose, since those
are where ports usually diverge.
"""

from __future__ import annotations

import collections.abc
import datetime as dt
import decimal
import fractions
import inspect
import math
import random
import sys
import types
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Callable, Iterator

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
}


def _concrete(hint: Any) -> Any:
    """``Sequence[int]`` -> ``list[int]``, ``Mapping[str, int]`` -> ``dict[str, int]``, ..."""
    origin = typing.get_origin(hint) or hint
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


@dataclass
class Case:
    """One call: ``fn(*args, **kwargs)``."""

    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        parts = [repr(a) for a in self.args] + [f"{k}={v!r}" for k, v in self.kwargs.items()]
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


_MAX_DATACLASS_DEPTH = 20

_ALPHABET = "abcXYZ019 _-.çğıİöşüÇĞÖŞÜ€😀\n\t"

_SPECIAL_FLOATS = [0.0, -0.0, 1.0, -1.0, 1e-308, 5e-324, float("inf"), float("-inf"), float("nan")]


class Generator:
    def __init__(self, seed: int = 0, config: GenConfig | None = None):
        self.rng = random.Random(seed)
        self.cfg = config or GenConfig()
        self._dataclass_depth = 0

    def _edge(self) -> bool:
        return self.rng.random() < self.cfg.edge_prob

    def value(self, hint: Any) -> Any:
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
            return r.uniform(*cfg.float_range)
        if hint is str:
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return "".join(r.choice(_ALPHABET) for _ in range(n))
        if hint is bytes:
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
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
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return [self.value(inner) for _ in range(n)]
        if (collection := origin or hint) in (set, frozenset):
            inner = args[0] if args else int
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return collection(self.value(inner) for _ in range(n))
        if hint is tuple:
            return tuple(self.value(int) for _ in range(0 if self._edge() else r.randint(0, cfg.max_len)))
        if origin in (tuple, typing.Tuple):
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(self.value(args[0]) for _ in range(r.randint(0, cfg.max_len)))
            return tuple(self.value(a) for a in args)
        if origin in (dict, typing.Dict) or hint is dict:
            k, v = args if args else (str, int)
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return {self.value(k): self.value(v) for _ in range(n)}
        if isinstance(hint, type) and is_dataclass(hint):
            return self._dataclass(hint)
        if np is not None and _is_ndarray(hint, origin):
            return self._array(_find_np_scalar(args), ndim=_find_ndim(args), dims=_find_dims(args))
        if np is not None and isinstance(hint, type) and issubclass(hint, np.generic):
            return self._np_scalar(hint)
        raise GenerationError(f"no generator for type hint {hint!r}; pass explicit inputs")

    def _union(self, args: tuple) -> Any:
        """A value of one member of a Union, chosen among the members that can be generated
        (``bytes | memoryview`` gives bytes: memoryviews cannot be deep-copied)."""
        first = self.rng.choice(args)  # one draw, as before, so seeds give the same cases as in 0.5
        for option in [first, *(a for a in args if a is not first)]:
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

    def _dataclass(self, cls: type) -> Any:
        if self._dataclass_depth >= _MAX_DATACLASS_DEPTH:
            raise GenerationError(
                f"{cls.__name__}: dataclasses nested more than {_MAX_DATACLASS_DEPTH} levels deep "
                "(does a field always contain the same dataclass?); pass explicit inputs")
        try:
            field_hints = typing.get_type_hints(cls)
        except Exception as exc:  # unresolvable forward reference, bad annotation, ...
            raise GenerationError(f"cannot resolve the type hints of dataclass {cls.__name__}: {exc}") from exc
        self._dataclass_depth += 1
        try:
            values = {f.name: self.value(field_hints[f.name]) for f in fields(cls) if f.init}
        finally:
            self._dataclass_depth -= 1
        return cls(**values)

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
        if hint is bytes:
            return bytes(r.randrange(256) for _ in range(n))
        if origin in (list, typing.List) or hint is list:
            inner = args[0] if args else int
            return [self.value(inner) for _ in range(n)]
        if origin in (tuple, typing.Tuple) and len(args) == 2 and args[1] is Ellipsis:
            return tuple(self.value(args[0]) for _ in range(n))
        if origin in (dict, typing.Dict) or hint is dict:
            k, v = args if args else (str, int)
            out: dict = {}
            attempts = 0
            while len(out) < n:
                attempts += 1
                if attempts > 20 * n + 100:
                    raise ValueError(f"cannot build a dict with {n} distinct keys of type {k!r}")
                out[self.value(k)] = self.value(v)
            return out
        if np is not None and _is_ndarray(hint, origin):
            dims = _find_dims(args)
            if dims:  # scale the rows, keep sizes the hint fixes for the other dimensions
                dims = (None,) + dims[1:]
            return self._array(_find_np_scalar(args), n, ndim=_find_ndim(args), dims=dims)
        return self.value(hint)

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
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            lo, hi = max(info.min, self.cfg.int_range[0]), min(info.max, self.cfg.int_range[1])
            if lo > hi:
                raise GenerationError(f"int_range {self.cfg.int_range} does not overlap the range of {np.dtype(dtype)}")
            return g.integers(lo, hi, size=n, endpoint=True, dtype=dtype)
        if np.issubdtype(dtype, np.bool_):
            return g.random(n) < 0.5
        if not np.issubdtype(dtype, np.number):
            raise GenerationError(f"no generator for arrays of {np.dtype(dtype)}; pass explicit inputs")
        lo, hi = self.cfg.float_range
        biggest = float(np.finfo(dtype).max)  # e.g. 65504 for float16: stay finite
        arr = g.uniform(max(lo, -biggest), min(hi, biggest), size=n).astype(dtype)
        if self.cfg.special_floats and n and self._edge():
            arr[g.integers(0, n)] = self.rng.choice([np.inf, -np.inf, np.nan, -0.0])
        return arr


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


def _find_np_scalar(args: tuple) -> Any:
    """Find the numpy scalar type inside e.g. (Shape, np.dtype[np.int32]); default float64."""
    for a in args:
        if isinstance(a, type) and issubclass(a, np.generic):
            return a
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
    if hint in (str, bytes, list, dict):
        return True
    if origin in (list, typing.List, dict, typing.Dict):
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
        hints = typing.get_type_hints(source) if source is not None else {}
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
        raise GenerationError(f"{getattr(fn, '__name__', fn)}: no list/str/dict/array parameter to scale; "
                              "pass `make_input=`.")
    gen = Generator(seed, config)

    def make(h: Any) -> Any:
        return gen.sized(h, size) if is_sized_hint(h) else gen.value(h)

    return Case(tuple(make(h) for h in positional), {k: make(h) for k, h in keyword.items()})
