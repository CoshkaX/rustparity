"""Greedy input shrinking: find a smaller input that fails the same way.

A failing case like ``([3.1, -7.0, 0.0, 12.5, ...],)`` is hard to debug;
``([],)`` or ``([0.0],)`` is not. We try simpler candidates for each argument
and keep any that still fail with the same mismatch kind.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Iterator

from .generate import Case

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


def _seq_candidates(v: Any) -> Iterator[Any]:
    n = len(v)
    if n == 0:
        return
    # A tuple usually has a fixed shape (an edge (a, b, weight), a point (x, y)): dropping an
    # element gives an input the function was never meant to take, which may fail for an
    # unrelated reason. Tuples keep their length; only their elements get simpler.
    if not isinstance(v, tuple):
        yield v[:0]
        k = n // 2
        while k >= 1:  # remove chunks of decreasing size
            for i in range(0, n, k):
                yield v[:i] + v[i + k:]
            k //= 2
    if isinstance(v, (str, bytes)):
        return
    for i, item in enumerate(v):  # simplify individual elements
        for c in candidates(item):
            yield v[:i] + (type(v)([c]) if isinstance(v, list) else (c,)) + v[i + 1:]


def candidates(v: Any) -> Iterator[Any]:
    """Yield values 'simpler' than ``v``, roughly simplest first."""
    if isinstance(v, bool):
        if v:
            yield False
    elif isinstance(v, int):
        if v != 0:
            yield 0
            sign, mag = (1, v) if v > 0 else (-1, -v)
            if mag.bit_length() > 16:  # huge: halve the number of digits first
                yield sign * (mag >> (mag.bit_length() // 2))
            k = 1
            while mag >> k:  # v - v/2, v - v/4, ..., v - 1: a binary search toward the boundary
                yield v - sign * (mag >> k)
                k += 1
            yield v - sign
    elif isinstance(v, float):
        if v != 0.0 or math.copysign(1.0, v) < 0:
            yield 0.0
            yield 1.0
            if math.isfinite(v):
                if v != int(v):
                    yield float(int(v))
                if abs(v) > 2:
                    yield v / 2
    elif isinstance(v, tuple) and hasattr(type(v), "_fields"):  # namedtuple: fixed fields, keep the type
        for name, item in zip(v._fields, v):
            for c in candidates(item):
                yield v._replace(**{name: c})
    elif isinstance(v, (str, bytes, list, tuple)):
        yield from _seq_candidates(v)
    elif isinstance(v, (set, frozenset)):
        items = sorted(v, key=repr)  # deterministic order for a stable shrink
        for c in _seq_candidates(items):
            yield type(v)(c)
    elif isinstance(v, dict):
        for k in list(v):
            yield {kk: vv for kk, vv in v.items() if kk != k}
        for k, val in v.items():
            for c in candidates(val):
                yield {**v, k: c}
    elif dataclasses.is_dataclass(v) and not isinstance(v, type):
        for f in dataclasses.fields(v):
            if not f.init:
                continue
            for c in candidates(getattr(v, f.name)):
                try:
                    yield dataclasses.replace(v, **{f.name: c})
                except Exception:  # __post_init__ may reject the simpler value
                    continue
    elif np is not None and isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] > 0:
        n = v.shape[0]
        yield v[:0]
        k = n // 2
        while k >= 1:
            for i in range(0, n, k):
                yield np.concatenate([v[:i], v[i + k:]])
            k //= 2
        if v.ndim == 1 and v.dtype.kind in "biuf":
            for i in range(n):
                if v[i] != 0:
                    w = v.copy()
                    w[i] = 0
                    yield w


def _same(a: Any, b: Any) -> bool:
    """True if ``b`` is not actually simpler than ``a`` (avoids repr, which elides large arrays)."""
    if np is not None and (isinstance(a, np.ndarray) or isinstance(b, np.ndarray)):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape
                and a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")))
    return type(a) is type(b) and repr(a) == repr(b)


def shrink_case(case: Case, still_fails: Callable[[Case], bool], max_steps: int = 500) -> Case:
    """Greedily shrink the positional and keyword arguments of ``case`` while ``still_fails`` holds."""
    best, steps = case, 0
    improved = True
    while improved:
        improved = False
        slots = [("arg", i) for i in range(len(best.args))] + [("kw", k) for k in best.kwargs]
        for where, key in slots:
            current = best.args[key] if where == "arg" else best.kwargs[key]
            for cand in candidates(current):
                if _same(current, cand):
                    continue
                steps += 1
                if steps > max_steps:
                    return best
                if where == "arg":
                    trial = Case(best.args[:key] + (cand,) + best.args[key + 1:], best.kwargs)
                else:
                    trial = Case(best.args, {**best.kwargs, key: cand})
                if still_fails(trial):
                    best, improved = trial, True
                    break
            if improved:
                break
    return best
