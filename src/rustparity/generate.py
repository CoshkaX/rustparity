"""Deterministic input generation from type hints.

No Hypothesis dependency: a seeded ``random.Random`` drives generation and
edge cases (0, -1, empty, inf, nan, ...) are mixed in on purpose, since those
are where ports usually diverge.
"""

from __future__ import annotations

import inspect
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


@dataclass
class Case:
    """One call: ``fn(*args, **kwargs)``."""

    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        parts = [repr(a) for a in self.args] + [f"{k}={v!r}" for k, v in self.kwargs.items()]
        return f"({', '.join(parts)})"


@dataclass
class GenConfig:
    int_range: tuple[int, int] = (-(2**31), 2**31 - 1)
    float_range: tuple[float, float] = (-1e6, 1e6)
    special_floats: bool = True  # include inf, -inf, nan, -0.0
    max_len: int = 16  # for str / list / dict / 1-D arrays
    edge_prob: float = 0.2


_SPECIAL_FLOATS = [0.0, -0.0, 1.0, -1.0, 1e-308, 5e-324, float("inf"), float("-inf"), float("nan")]


class Generator:
    def __init__(self, seed: int = 0, config: GenConfig | None = None):
        self.rng = random.Random(seed)
        self.cfg = config or GenConfig()

    def _edge(self) -> bool:
        return self.rng.random() < self.cfg.edge_prob

    def value(self, hint: Any) -> Any:
        r, cfg = self.rng, self.cfg
        origin, args = typing.get_origin(hint), typing.get_args(hint)

        if hint is Any or hint is inspect.Parameter.empty:
            raise TypeError("cannot generate a value without a type hint; pass explicit inputs")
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
            alphabet = "abcXYZ019 _-.çğıİöşüÇĞÖŞÜ€😀\n\t"
            return "".join(r.choice(alphabet) for _ in range(n))
        if hint is bytes:
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return bytes(r.randrange(256) for _ in range(n))
        if origin in (list, typing.List) or hint is list:
            inner = args[0] if args else int
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return [self.value(inner) for _ in range(n)]
        if origin in (tuple, typing.Tuple):
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(self.value(args[0]) for _ in range(r.randint(0, cfg.max_len)))
            return tuple(self.value(a) for a in args)
        if origin in (dict, typing.Dict) or hint is dict:
            k, v = args if args else (str, int)
            n = 0 if self._edge() else r.randint(0, cfg.max_len)
            return {self.value(k): self.value(v) for _ in range(n)}
        if isinstance(hint, type) and is_dataclass(hint):
            field_hints = typing.get_type_hints(hint)
            values = {f.name: self.value(field_hints[f.name]) for f in fields(hint) if f.init}
            return hint(**values)
        if np is not None and _is_ndarray(hint, origin):
            return self._array(_find_np_scalar(args))
        raise TypeError(f"no generator for type hint {hint!r}; pass explicit inputs")

    def _array(self, dtype: Any) -> Any:
        n = 0 if self._edge() else self.rng.randint(1, self.cfg.max_len)
        seed = self.rng.randrange(2**32)
        g = np.random.default_rng(seed)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            lo, hi = max(info.min, self.cfg.int_range[0]), min(info.max, self.cfg.int_range[1])
            return g.integers(lo, hi, size=n, endpoint=True, dtype=dtype)
        if np.issubdtype(dtype, np.bool_):
            return g.random(n) < 0.5
        arr = g.uniform(*self.cfg.float_range, size=n).astype(dtype)
        if self.cfg.special_floats and n and self._edge():
            arr[g.integers(0, n)] = self.rng.choice([np.inf, -np.inf, np.nan, -0.0])
        return arr


def _is_ndarray(hint: Any, origin: Any) -> bool:
    if hint is np.ndarray or origin is np.ndarray:
        return True
    # numpy>=2: npt.NDArray is a TypeAliasType whose __value__ is np.ndarray[...]
    value = getattr(origin, "__value__", None)
    return value is not None and typing.get_origin(value) is np.ndarray


def _find_np_scalar(args: tuple) -> Any:
    """Find the numpy scalar type inside e.g. (Shape, np.dtype[np.int32]); default float64."""
    for a in args:
        if isinstance(a, type) and issubclass(a, np.generic):
            return a
        found = _find_np_scalar(typing.get_args(a))
        if found is not np.float64 or np.float64 in typing.get_args(a):
            return found
    return np.float64


def cases_from_signature(fn: Callable, n: int, seed: int = 0, config: GenConfig | None = None) -> Iterator[Case]:
    """Yield ``n`` Cases for ``fn`` based on its parameter annotations."""
    sig = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # noqa: BLE001
        hints = {}
    params = [p for p in sig.parameters.values()
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
    missing = [p.name for p in params if p.name not in hints]
    if missing:
        raise TypeError(f"{getattr(fn, '__name__', fn)}: parameters without type hints: {missing}. "
                        "Annotate them or pass `inputs=`.")
    gen = Generator(seed, config)
    for _ in range(n):
        yield Case(tuple(gen.value(hints[p.name]) for p in params))
