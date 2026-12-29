"""Greedy input shrinking: find a smaller input that fails the same way.

A failing case like ``([3.1, -7.0, 0.0, 12.5, ...],)`` is hard to debug;
``([],)`` or ``([0.0],)`` is not. We try simpler candidates for each argument
and keep any that still fail with the same mismatch kind.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import enum
import io
import math
from typing import Any, Callable, Iterator

from .generate import Case, fingerprint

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
    if isinstance(v, (str, bytes, bytearray)):
        return
    for i, item in enumerate(v):  # simplify individual elements
        for c in candidates(item):
            yield v[:i] + (type(v)([c]) if isinstance(v, list) else (c,)) + v[i + 1:]


def _scalar_subclass(v: Any) -> bool:
    if np is not None and isinstance(v, np.generic):
        return v.dtype.kind in "biufcSU"
    return isinstance(v, (int, float, str, bytes)) and type(v) not in (bool, int, float, str, bytes)


def _dict_like(v: dict, changes: dict) -> dict:
    """``changes`` as the same kind of dict as ``v`` (Counter, OrderedDict, defaultdict...)."""
    if type(v) is dict:
        return changes
    out = copy.copy(v)
    out.clear()
    out.update(changes)
    return out


def _enum_candidates(v: Any) -> Iterator[Any]:
    """Members defined before this one; for a Flag, the same value with fewer members."""
    if isinstance(v, enum.Flag):
        if v.value:
            yield type(v)(0)
            for m in type(v):
                if m.value and m in v and m != v:
                    yield v & ~m
        return
    for m in type(v):
        if m is v:
            return
        yield m


def _collection_candidates(v: Any) -> Iterator[Any]:
    """deque, BytesIO, StringIO and range: like their contents, in the same type."""
    if isinstance(v, collections.deque):
        for c in _seq_candidates(list(v)):
            yield collections.deque(c, v.maxlen)
    elif isinstance(v, range):
        for start, stop, step in ((0, 0, 1), (0, v.stop, v.step), (v.start, v.stop, 1),
                                  *((v.start, s, v.step) for s in candidates(v.stop))):
            if len(c := range(start, stop, step)) <= len(v):
                yield c
    elif type(v) in (io.BytesIO, io.StringIO) and not v.closed and v.tell() == 0:
        for c in candidates(v.getvalue()):
            yield type(v)(c)


def candidates(v: Any) -> Iterator[Any]:
    """Yield values 'simpler' than ``v``, roughly simplest first."""
    if isinstance(v, enum.Enum):  # before int and str: an IntEnum member must stay a member
        yield from _enum_candidates(v)
    elif _scalar_subclass(v):  # np.float32(1.5), a str subclass: keep the type
        plain = next((t for t in (int, float, str, bytes) if isinstance(v, t)), None)
        for c in candidates(plain(v) if plain is not None else v.item()):
            try:
                yield type(v)(c)
            except Exception:  # noqa: BLE001 - its constructor may take something else
                return
    elif isinstance(v, bool):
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
    elif isinstance(v, (str, bytes, bytearray, list, tuple)):
        yield from _seq_candidates(v)
    elif isinstance(v, (collections.deque, range, io.BytesIO, io.StringIO)):
        yield from _collection_candidates(v)
    elif isinstance(v, (set, frozenset)):
        items = sorted(v, key=repr)  # deterministic order for a stable shrink
        for c in _seq_candidates(items):
            yield type(v)(c)
    elif isinstance(v, dict):
        for k in list(v):
            yield _dict_like(v, {kk: vv for kk, vv in v.items() if kk is not k})
        for k, val in v.items():
            for c in candidates(val):
                yield _dict_like(v, {**v, k: c})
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
    return type(a) is type(b) and fingerprint(a) == fingerprint(b)


def _candidates_until_error(v: Any) -> Iterator[Any]:
    """A list subclass whose len() raises, a dataclass with an unreadable field, ...: such an input
    is reported as it was found."""
    try:
        yield from candidates(v)
    except Exception:  # noqa: BLE001
        return


def shrink_case(case: Case, still_fails: Callable[[Case], bool], max_steps: int = 500) -> Case:
    """Greedily shrink the positional and keyword arguments of ``case`` while ``still_fails`` holds."""
    best, steps = case, 0
    improved = True
    while improved:
        improved = False
        slots = [("arg", i) for i in range(len(best.args))] + [("kw", k) for k in best.kwargs]
        for where, key in slots:
            current = best.args[key] if where == "arg" else best.kwargs[key]
            for cand in _candidates_until_error(current):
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
