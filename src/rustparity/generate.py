"""Deterministic input generation from type hints.

No Hypothesis dependency: a seeded ``random.Random`` drives generation and
edge cases (0, -1, empty, inf, nan, ...) are mixed in on purpose, since those
are where ports usually diverge.
"""

from __future__ import annotations

import inspect
import math
import random
import sys
import types
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Callable, Iterator

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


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
        origin, args = typing.get_origin(hint), typing.get_args(hint)

        if hint is Any or hint is inspect.Parameter.empty:
            raise GenerationError("cannot generate a value without a type hint; pass explicit inputs")
        if origin is typing.Union or (sys.version_info >= (3, 10) and origin is types.UnionType):
            return self.value(r.choice(args))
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
                pool = _SPECIAL_FLOATS if cfg.special_floats else [0.0, 1.0, -1.0, 1e-308]
                return r.choice(pool)
            return r.uniform(*cfg.float_range)
        if hint is str:
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return "".join(r.choice(_ALPHABET) for _ in range(n))
        if hint is bytes:
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return bytes(r.randrange(256) for _ in range(n))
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


def _required_param_hints(fn: Callable) -> tuple[list[Any], dict[str, Any]]:
    """Type hints of the required parameters: (positional, keyword-only by name)."""
    sig = inspect.signature(fn)
    resolve_error: Exception | None = None
    try:
        hints = typing.get_type_hints(fn)
    except Exception as exc:  # noqa: BLE001 - e.g. a forward reference to an undefined name
        hints, resolve_error = {}, exc
    params = [p for p in sig.parameters.values()
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.default is p.empty]
    for p in params:  # callable objects, functools.partial, ...: use the signature's annotations
        if p.name not in hints and p.annotation is not p.empty and not isinstance(p.annotation, str):
            hints[p.name] = p.annotation
    missing = [p.name for p in params if p.name not in hints]
    if missing and resolve_error is not None and any(p.annotation is not p.empty for p in params):
        raise GenerationError(f"{_fn_name(fn)}: cannot resolve the type hints "
                              f"({type(resolve_error).__name__}: {resolve_error}). Pass `inputs=`.")
    if missing:
        raise GenerationError(f"{_fn_name(fn)}: parameters without type hints: {missing}. "
                              "Annotate them or pass `inputs=`.")
    positional = [hints[p.name] for p in params if p.kind != p.KEYWORD_ONLY]
    keyword = {p.name: hints[p.name] for p in params if p.kind == p.KEYWORD_ONLY}
    return positional, keyword


def _fn_name(fn: Callable) -> str:
    return getattr(fn, "__name__", None) or type(fn).__name__


def cases_from_signature(fn: Callable, n: int, seed: int = 0, config: GenConfig | None = None) -> Iterator[Case]:
    """Yield ``n`` Cases for ``fn`` based on its parameter annotations (keyword-only ones included)."""
    positional, keyword = _required_param_hints(fn)
    gen = Generator(seed, config)
    for _ in range(n):
        yield Case(tuple(gen.value(h) for h in positional), {k: gen.value(h) for k, h in keyword.items()})


def case_for_size(fn: Callable, size: int, seed: int = 0, config: GenConfig | None = None) -> Case:
    """One Case for ``fn`` in which every size-dependent argument has exactly ``size`` elements."""
    positional, keyword = _required_param_hints(fn)
    if not any(is_sized_hint(h) for h in [*positional, *keyword.values()]):
        raise GenerationError(f"{getattr(fn, '__name__', fn)}: no list/str/dict/array parameter to scale; "
                              "pass `make_input=`.")
    gen = Generator(seed, config)

    def make(h: Any) -> Any:
        return gen.sized(h, size) if is_sized_hint(h) else gen.value(h)

    return Case(tuple(make(h) for h in positional), {k: make(h) for k, h in keyword.items()})
