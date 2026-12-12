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
            if abs(v) > 2:
                yield int(v / 2)
            yield v - 1 if v > 0 else v + 1
    elif isinstance(v, float):
        if v != 0.0 or math.copysign(1.0, v) < 0:
            yield 0.0
            yield 1.0
            if math.isfinite(v):
                if v != int(v):
                    yield float(int(v))
                if abs(v) > 2:
                    yield v / 2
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


def shrink_case(case: Case, still_fails: Callable[[Case], bool], max_steps: int = 500) -> Case:
    """Greedily shrink positional args of ``case`` while ``still_fails`` holds."""
    best, steps = case, 0
    improved = True
    while improved:
        improved = False
        for idx, arg in enumerate(best.args):
            current = repr(arg)
            for cand in candidates(arg):
                if repr(cand) == current:
                    continue
                steps += 1
                if steps > max_steps:
                    return best
                trial = Case(best.args[:idx] + (cand,) + best.args[idx + 1:], best.kwargs)
                if still_fails(trial):
                    best, improved = trial, True
                    break
            if improved:
                break
    return best
