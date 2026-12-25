"""Deep search (``search_time=``, ``--time``): keep trying inputs until the time is up.

Random inputs rarely reach the branch behind ``if len(xs) > 40 and xs[0] == 7``. So inputs that
made the reference run a new line or take a new branch are kept, and most later inputs are small
changes of those, with the constants that the reference's own code mentions mixed in. For a
compiled reference, where lines can't be seen, a new kind of outcome counts instead.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import dis
import enum
import inspect
import math
import os
import random
import sys
import time
import types
import typing
from typing import Any, Callable, Iterable

import numpy as np

from .generate import (_ALPHABET, _COLLECTIONS, _PROVIDED, _SPECIAL_FLOATS, Case, GenConfig, GenerationError, Generator,
                       _case_from_plan, _concrete, _find_dims, _is_ndarray, _is_typeddict, _type_hints, fingerprint)

_HERE = os.path.dirname(os.path.abspath(__file__)) + os.sep
# code that runs around every call and says nothing about the function under test
_IGNORED = (_HERE, copy.__file__, os.path.dirname(os.path.abspath(np.__file__)) + os.sep)
_KEEP = object()  # in place of a hint: leave such a value alone


def check_seconds(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"search_time must be a number of seconds, not {value!r}")
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"search_time must be a finite number of seconds >= 0 (got {value!r})")
    return float(value)


# ---- which lines and branches of Python code have run ----

class Coverage:
    """Counts lines and branches the first time they run, in all Python code but rustparity's own.
    Uses ``sys.monitoring`` (Python 3.12+), or ``sys.settrace`` when no debugger or coverage tool
    has it. ``found`` stays 0 when neither is possible."""

    def __init__(self) -> None:
        self.found = 0
        self._tool: int | None = None
        self._tracing = False
        self._seen: set = set()
        self._branches: dict = {}

    def __enter__(self) -> Coverage:
        if sys.version_info >= (3, 12):
            self._start_monitoring()
        else:
            self._tracing = sys.gettrace() is None
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def stop(self) -> None:
        if self._tool is not None:
            mon = sys.monitoring
            mon.set_events(self._tool, 0)
            for event in self._callbacks:
                mon.register_callback(self._tool, event, None)
            mon.free_tool_id(self._tool)
            self._tool = None
        self.pause()
        self._tracing = False

    def resume(self) -> None:
        """Around the calls only: tracing slows down everything, also making the inputs."""
        if self._tracing:
            sys.settrace(self._trace)

    def pause(self) -> None:
        if self._tracing:
            sys.settrace(None)

    # Python 3.12+: an event is switched off where it has been seen, so this costs almost nothing

    def _start_monitoring(self) -> None:
        mon = sys.monitoring
        events = mon.events
        for tool in (4, 3):  # the ids without a fixed meaning (0-2 and 5: debugger, coverage, ...)
            if mon.get_tool(tool) is None:
                try:
                    mon.use_tool_id(tool, "rustparity")
                except ValueError:  # taken by another thread just now
                    continue
                self._tool = tool
                break
        else:
            return
        self._callbacks = {events.LINE: self._on_first}
        if hasattr(events, "BRANCH_LEFT"):  # 3.14
            self._callbacks[events.BRANCH_LEFT] = self._on_first
            self._callbacks[events.BRANCH_RIGHT] = self._on_first
        else:
            self._callbacks[events.BRANCH] = self._on_branch
        mask = 0
        for event, callback in self._callbacks.items():
            mon.register_callback(self._tool, event, callback)
            mask |= event
        mon.restart_events()  # an earlier search switched them off
        mon.set_events(self._tool, mask)

    def _on_first(self, code: Any, *where: Any) -> Any:
        if not code.co_filename.startswith(_IGNORED):
            self.found += 1
        return sys.monitoring.DISABLE

    def _on_branch(self, code: Any, offset: int, target: int) -> Any:
        if code.co_filename.startswith(_IGNORED):
            return sys.monitoring.DISABLE
        taken = self._branches.setdefault((code, offset), set())
        if target not in taken:
            taken.add(target)
            self.found += 1
        return sys.monitoring.DISABLE if len(taken) > 1 else None

    # Python 3.10 and 3.11

    def _trace(self, frame: Any, event: str, arg: Any) -> Any:
        code = frame.f_code
        if code.co_filename.startswith(_IGNORED):
            return None
        last = [0]

        def on_line(frame: Any, event: str, arg: Any) -> Any:
            if event == "line":
                step = (code, last[0], frame.f_lineno)
                last[0] = frame.f_lineno
                if step not in self._seen:
                    self._seen.add(step)
                    self.found += 1
            return on_line
        return on_line


def outcome(ok: bool, value: Any) -> tuple:
    """A coarse description of a result, for references whose lines can't be seen."""
    if not ok:
        return ("raised", type(value).__name__)
    try:
        first = (_kind(value[0]),) if isinstance(value, (list, tuple)) and len(value) else ()
        return ("value", _kind(value), *first)
    except Exception:  # noqa: BLE001 - a len() that raises, ...
        return ("value", type(value).__name__)


def _kind(value: Any) -> tuple:
    name = type(value).__name__
    if isinstance(value, bool) or value is None:
        return (name, value)
    if isinstance(value, int):
        return (name, value) if -8 <= value <= 8 else (name, value > 0, min(value.bit_length(), 65))
    if isinstance(value, float):
        return (name, value > 0, math.isfinite(value), value != value)
    if isinstance(value, (str, bytes, list, tuple, dict, set, frozenset, np.ndarray)):
        n = value.size if isinstance(value, np.ndarray) else len(value)
        return (name, n if n <= 4 else min(n.bit_length(), 8) + 2)
    return (name,)


# ---- constants in the reference's code ----

def constants(functions: Iterable[Any]) -> dict[type, list]:
    """The numbers and strings that the code of these functions mentions, and that of the functions
    and tables of the same package they use, by type."""
    found: dict[type, dict] = {int: {}, float: {}, str: {}, bytes: {}}

    def add(value: Any, depth: int = 0) -> None:
        kind = type(value)
        if kind in found:
            if (kind in (int, float) or 0 < len(value) <= 64) and len(found[kind]) < 500:
                if kind is not int or value.bit_length() <= 256:
                    found[kind][value] = None
        elif isinstance(value, (tuple, list, set, frozenset, dict)) and depth < 3 and len(value) <= 1000:
            items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else list(value)
            for item in items + (list(value.values()) if isinstance(value, dict) else []):
                add(item, depth + 1)

    todo = [f for f in functions]
    seen: set[int] = set()
    while todo and len(seen) < 300:
        fn = todo.pop(0)
        try:
            fn = inspect.unwrap(getattr(fn, "__func__", fn))
        except (ValueError, AttributeError):
            continue
        if isinstance(fn, type):
            package = str(fn.__module__).split(".")[0]
            for klass in fn.__mro__:
                if str(klass.__module__).split(".")[0] == package:
                    todo += [getattr(m, "__func__", getattr(m, "fget", m)) for m in vars(klass).values()]
            continue
        code, scope = getattr(fn, "__code__", None), getattr(fn, "__globals__", {})
        if not isinstance(code, types.CodeType) or id(code) in seen:
            continue
        package = str(getattr(fn, "__module__", "")).split(".")[0]
        codes = [code]
        while codes:
            code = codes.pop()
            seen.add(id(code))
            for step in dis.get_instructions(code):
                if step.opname == "LOAD_SMALL_INT":  # Python 3.14 keeps 0-255 out of co_consts
                    add(step.arg)
            for const in code.co_consts:
                if isinstance(const, types.CodeType):
                    codes.append(const)
                elif not (isinstance(const, str) and const == getattr(fn, "__doc__", None)):
                    add(const)
            for name in code.co_names:
                value = scope.get(name)
                if isinstance(value, (types.FunctionType, type)):
                    if str(getattr(value, "__module__", "")).split(".")[0] == package:
                        todo.append(value)
                else:
                    add(value)
    return {kind: list(values) for kind, values in found.items()}


# ---- changing an input a little ----

class Mutator:
    """New inputs from old ones. Follows the type hints, so an input stays one that the hints
    allow (a ``Literal`` keeps to its values, a ``TypedDict`` its keys, ints their range)."""

    def __init__(self, gen: Generator, consts: dict[type, list]):
        self.gen, self.rng, self.cfg = gen, gen.rng, gen.cfg
        lo, hi = self.cfg.int_range
        self.ints = [v for v in consts[int] if lo <= v <= hi]
        self.floats = [v for v in map(_as_float, [*consts[float], *consts[int]]) if self._float_ok(v)]
        self.strings, self.bytes = consts[str], consts[bytes]
        self.max_len = self.cfg.max_len

    def _float_ok(self, v: float) -> bool:
        lo, hi = self.cfg.float_range
        return lo <= v <= hi if math.isfinite(v) else self.cfg.special_floats

    def value(self, v: Any, hint: Any) -> Any:
        """A value near ``v`` (a new object: ``v`` itself is never changed)."""
        if hint is _KEEP:
            return v
        try:
            if self.rng.random() < 0.1:
                return self.gen.value(hint)
            return self._near(v, hint)
        except GenerationError:
            return v

    def _near(self, v: Any, hint: Any) -> Any:
        hint = _concrete(hint)
        origin, args = typing.get_origin(hint), typing.get_args(hint)
        if isinstance(hint, typing.TypeVar):
            chosen = self.gen._typevars.get(hint)
            return self.value(v, infer(v) if chosen is None else chosen)
        if origin is typing.Union or origin is types.UnionType:
            fitting = [a for a in args if _fits(v, a)]
            # now and then another member of the union
            return self.value(v, fitting[0]) if fitting and self.rng.random() < 0.85 else self.gen.value(hint)
        kind = origin or hint
        if kind is int and type(v) is int:
            return self._int(v)
        if kind is float and type(v) is float:
            return self._float(v)
        if kind is complex and type(v) is complex:
            return complex(self._float(v.real), v.imag) if self.rng.random() < 0.5 else complex(v.real, self._float(v.imag))
        if kind is str and type(v) is str:
            return self._text(v, self.strings, lambda: self.rng.choice(_ALPHABET))
        if kind in (bytes, bytearray) and type(v) is kind:
            return kind(self._text(bytes(v), self.bytes, lambda: bytes([self.rng.randrange(256)])))
        if kind in (list, collections.deque) and type(v) is kind:
            return kind(self._items(list(v), args[0] if args else int))
        if kind in (set, frozenset) and type(v) is kind:
            return kind(self._items(sorted(v, key=repr), args[0] if args else int))
        if kind is tuple and type(v) is tuple:
            if hint is tuple or len(args) == 2 and args[1] is Ellipsis:
                return tuple(self._items(list(v), args[0] if args else int))
            return self._one_of(v, list(args)) if len(args) == len(v) and v else v
        if _is_typeddict(hint) and isinstance(v, dict):
            return self._fields(v, dict(v), _type_hints(hint), dict)
        if (kind is dict or kind in _COLLECTIONS) and type(v) is kind:
            return self._dict(v, kind, args)
        if isinstance(hint, type) and type(v) is hint:
            if dataclasses.is_dataclass(hint):
                return self._fields(v, {f.name: getattr(v, f.name) for f in dataclasses.fields(hint) if f.init},
                                    _type_hints(hint), lambda new: dataclasses.replace(v, **new))
            if issubclass(hint, tuple) and hasattr(hint, "_fields"):
                return self._fields(v, v._asdict(), _type_hints(hint), lambda new: hint(**new))
        if isinstance(v, np.ndarray) and _is_ndarray(hint, origin):
            return self._array(v, resize=v.ndim == 1 and not any(d is not None for d in _find_dims(args) or ()))
        return self.gen.value(hint)  # an Enum, a date, a path, ...: another one

    def _int(self, v: int) -> int:
        lo, hi = self.cfg.int_range
        r = self.rng
        new = r.choice([lambda: v + 1, lambda: v - 1, lambda: -v, lambda: v * 2, lambda: v // 2,
                        lambda: v ^ (1 << r.randrange(max(1, min(hi.bit_length(), 64)))),
                        lambda: v + r.randint(-16, 16), lambda: r.randint(max(lo, -100), min(hi, 100)),
                        lambda: r.choice(self.ints or [v]), lambda: r.choice(self.ints or [v]) + r.choice([-1, 1])]
                       if lo <= 100 and hi >= -100 else [lambda: v + 1, lambda: v - 1, lambda: r.randint(lo, hi)])()
        return min(max(new, lo), hi)

    def _float(self, v: float) -> float:
        r = self.rng
        new = r.choice([lambda: v + 1.0, lambda: -v, lambda: v * 2, lambda: v / 2, lambda: float(round(v)),
                        lambda: math.nextafter(v, math.inf), lambda: math.nextafter(v, -math.inf),
                        lambda: r.choice(self.floats or [v]), lambda: r.choice(_SPECIAL_FLOATS),
                        lambda: r.uniform(-1, 1)])  # noqa: E501
        try:
            out = new()
        except (OverflowError, ValueError):  # round(inf)
            return v
        if not self.cfg.special_floats:
            if out == 0:
                out = 0.0  # not -0.0
            elif abs(out) < 1e-308:
                return v
        return out if self._float_ok(out) else v

    def _text(self, v: Any, consts: list, char: Callable[[], Any]) -> Any:
        r, n = self.rng, len(v)
        i, j = sorted((r.randint(0, n), r.randint(0, n)))
        new = r.choice([lambda: v[:i] + char() + v[i:], lambda: v[:i] + v[i + 1:], lambda: v[:i] + char() + v[i + 1:],
                        lambda: v[:i] + v[j:], lambda: v[:j] + v[i:j] + v[j:], lambda: v + v,
                        lambda: v[:i] + r.choice(consts or [v[:0]]) + v[i:], lambda: v[:i] + r.choice(consts or [v[:0]]) + v[j:],
                        lambda: r.choice(consts or [v]), lambda: v[::-1]])()
        return new[:max(self.max_len, n)]

    def _items(self, items: list, hint: Any) -> list:
        r, n = self.rng, len(items)
        if not items:
            return items if hint is _KEEP else [self.gen.value(hint) for _ in range(r.randint(1, 3))][:self.max_len]
        i, j = sorted((r.randrange(n), r.randrange(n)))
        op = r.randrange(8)
        if op == 0:
            new = items[:i] + items[i + 1:]
        elif op == 1:
            new = items[:i] + [copy.deepcopy(items[j])] + items[i:]  # never the same object twice
        elif op == 2 and hint is not _KEEP:
            new = items[:i] + [self.gen.value(hint)] + items[i:]
        elif op == 3:
            new = items[:i] + [items[j]] + items[i + 1:j] + [items[i]] + items[j + 1:] if i != j else items[::-1]
        elif op == 4:
            new = items + copy.deepcopy(items)
        elif op == 5:
            new = items[:i] + items[j:]
        else:
            new = items[:i] + [self.value(items[i], hint)] + items[i + 1:]
        return new[:max(self.max_len, n)]

    def _one_of(self, items: tuple, hints: list) -> tuple:
        i = self.rng.randrange(len(items))
        return (*items[:i], self.value(items[i], hints[i]), *items[i + 1:])

    def _dict(self, v: Any, kind: Any, args: tuple) -> Any:
        r = self.rng
        k_hint = args[0] if args else (str if kind is dict else _KEEP)
        counter = kind is collections.Counter
        v_hint = _KEEP if counter else args[1] if len(args) > 1 else int if kind is dict else _KEEP
        items = list(v.items())
        op = r.randrange(5)
        if op == 0 and items:
            items.pop(r.randrange(len(items)))
        elif op == 1 and k_hint is not _KEEP and (counter or v_hint is not _KEEP) and len(items) < self.max_len:
            # small counts: Counter.elements() repeats every key that often
            items.append((self.gen.value(k_hint), r.randint(1, 20) if counter else self.gen.value(v_hint)))
        elif op == 2 and len(items) > 1:
            items.reverse()
        elif items:
            i = r.randrange(len(items))
            key, val = items[i]
            items[i] = (self.value(key, k_hint), val) if op == 3 else (key, self.value(val, v_hint))
        if kind is collections.defaultdict:
            return kind(v.default_factory, items)
        return kind(dict(items))

    def _fields(self, v: Any, values: dict, hints: dict, build: Callable[[dict], Any]) -> Any:
        names = [n for n in values if n in hints]
        if not names:
            return v
        for _ in range(3):
            name = self.rng.choice(names)
            try:
                return build({**values, name: self.value(values[name], hints[name])})
            except Exception:  # noqa: BLE001 - __post_init__ checks its fields
                continue
        return v

    def _array(self, v: Any, resize: bool) -> Any:
        r = self.rng
        if v.size == 0 or v.dtype.kind not in "iufb":
            return v
        out = v.copy()
        if resize and r.random() < 0.3:
            i = r.randrange(len(out))
            out = r.choice([lambda: out[:i], lambda: out[i:], lambda: np.concatenate([out, out])])()
            return out[:max(self.max_len, len(v))].copy()
        i = tuple(r.randrange(d) for d in out.shape)
        j = tuple(r.randrange(d) for d in out.shape)
        if r.random() < 0.3:
            out[i] = out[j]
        elif out.dtype.kind == "b":
            out[i] = not out[i]
        elif out.dtype.kind == "f":
            new = self._float(float(out[i]))
            if not math.isfinite(new) or abs(new) <= float(np.finfo(out.dtype).max):
                out[i] = new
        else:
            info = np.iinfo(out.dtype)
            out[i] = min(max(self._int(int(out[i])), int(info.min)), int(info.max))
        return out


def _as_float(v: Any) -> float:
    try:
        return float(v)
    except OverflowError:
        return math.inf


def _fits(v: Any, hint: Any) -> bool:
    """Whether ``v`` can be a value of this member of a Union."""
    hint = _concrete(hint)
    if hint is None or hint is type(None):
        return v is None
    kind = typing.get_origin(hint) or hint
    if kind is typing.Literal:
        return any(v is a or type(v) is type(a) and v == a for a in typing.get_args(hint))
    if _is_typeddict(hint):
        return isinstance(v, dict)
    return isinstance(kind, type) and type(v) is kind


def infer(v: Any) -> Any:
    """A type hint for a given value (``[1, 2]`` -> ``list[int]``), or _KEEP to leave it alone."""
    kind = type(v)
    if v is None or kind in (bool, int, float, complex, str, bytes, bytearray):
        return kind
    if kind in (list, set, frozenset, collections.deque):
        return types.GenericAlias(kind, (_common(v),))
    if kind is tuple:
        return types.GenericAlias(tuple, tuple(map(infer, v))) if v else _KEEP
    if kind is dict:
        return types.GenericAlias(dict, (_common(v), _common(v.values())))
    if kind is np.ndarray and v.dtype.kind in "iufb":  # others like it: the same dtype and dimensions
        return np.ndarray[types.GenericAlias(tuple, (int,) * v.ndim), np.dtype[v.dtype.type]]
    if isinstance(v, enum.Enum):
        return kind
    return _KEEP


def _common(values: Iterable[Any]) -> Any:
    hints: list = []
    for v in values:
        hint = infer(v)
        if hint is _KEEP:
            return _KEEP
        if hint not in hints:
            hints.append(hint)
        if len(hints) > 8:
            return _KEEP
    return (typing.Union[tuple(hints)] if len(hints) > 1 else hints[0]) if hints else _KEEP


# ---- the search itself ----

@dataclasses.dataclass
class Entry:
    case: Any
    typevars: dict


_LONGEST = 64  # inputs grow up to this length when the default max_len is in use
_QUICK = 0.02  # ... and only while no call takes longer than this many seconds
_GROW_EVERY = 200  # inputs
_BIGGEST = 2_000  # values in one input: one nested list at each level adds up
_STUCK = 5_000  # inputs in a row that were all tried before: there are no more


class Search:
    """Hands out inputs until the time is up. Tell it about every input that is run with
    :meth:`begin` and :meth:`ran`; those that reach something new become the starting points of
    others."""

    def __init__(self, seconds: float, seed: int, config: GenConfig | None, functions: Iterable[Any]):
        self.seconds = seconds
        self.gen = Generator(random.Random(f"search-{seed}").getrandbits(64), config)
        self.base = self.gen.cfg
        try:
            consts = constants(functions)
        except Exception:  # noqa: BLE001 - objects in the module that raise when looked at
            consts = {int: [], float: [], str: [], bytes: []}
        self.mutator = Mutator(self.gen, consts)
        self.coverage = Coverage()
        self.reached_code: list[Entry] = []  # inputs that ran new lines or branches
        self.reached_result: list[Entry] = []  # inputs with a new kind of result
        self.cases = 0  # inputs handed out by the search
        self.useful = 0  # those that reached something new
        self.stopped = ""  # why it ended before the time was up
        self.elapsed = 0.0
        self.shrinking = 0.0  # seconds spent on making failing inputs smaller
        self._t0 = time.monotonic()
        self._started = 0.0
        self._reached = 0
        self._outcomes: set = set()
        self._tried: set[int] = set()
        self._typevars: dict = {}
        self._slowest = 0.0
        self._run = 0

    @property
    def rng(self) -> random.Random:
        return self.gen.rng

    def begin(self) -> None:
        """An input is about to be run."""
        self._reached = self.coverage.found
        self._started = time.monotonic()
        self.coverage.resume()

    def ran(self, case: Any, seen: Iterable[tuple], keep: bool = False) -> None:
        """The input was run; ``seen`` describes what the reference did with it."""
        self.coverage.pause()
        self._slowest = max(self._slowest, time.monotonic() - self._started)
        self._run += 1
        entry = Entry(case, self._typevars)
        self._typevars = {}
        new_code = self.coverage.found > self._reached
        new_result = False
        for what in seen:
            if what not in self._outcomes and len(self._outcomes) < 1000:
                self._outcomes.add(what)
                new_result = True
        if new_code:
            self.reached_code.append(entry)
        elif new_result or keep:
            self.reached_result.append(entry)
        if self.cases and (new_code or new_result):
            self.useful += 1
        if self._run % _GROW_EVERY == 0:
            # step by step: a function that takes 2**n steps is quick at 16 and never ends at 64
            if self._slowest < _QUICK and self.base.max_len == GenConfig.max_len:
                self.mutator.max_len = min(self.mutator.max_len + 4, _LONGEST)
            self._slowest = 0.0

    def inputs(self, make: Callable[[Entry | None], Any]) -> Iterable[Any]:
        """Inputs not tried before, until the time is up. ``make`` returns a change of the given
        entry, or a fresh input for None; it may raise GenerationError."""
        repeated = 0
        while True:
            self.elapsed = time.monotonic() - self._t0
            if self.elapsed >= self.seconds:
                return
            if repeated >= _STUCK:
                self.stopped = "no inputs left that it had not tried"
                return
            entry = self._pick()
            self._typevars = {}
            try:
                case = make(entry)
            except GenerationError:
                if not self._run:
                    raise  # not one input could be made
                case = None
            if case is None or not self._is_new(case):
                repeated += 1
                continue
            repeated = 0
            self.cases += 1
            yield case

    def may_shrink(self) -> bool:
        """Beyond the usual number of failures to shrink, as long as it takes little of the time."""
        return self.shrinking < 0.2 * (time.monotonic() - self._t0)

    def full(self, report: Any, max_reported: int) -> bool:
        """Whether to stop before running this input: the report lists all the failures it may."""
        if not self.cases or not report.n_mismatches or len(report.mismatches) < max_reported:
            return False
        self.cases -= 1
        self.stopped = (f"found {len(report.mismatches)} different failures, the limit set by max_reported"
                        if max_reported else "there is a mismatch")
        return True

    def report(self, report: Any) -> None:
        """The search is over: write down what it did, and stop watching the code before it is timed."""
        self.coverage.stop()
        report.search_seconds, report.search_cases, report.search_useful = self.elapsed, self.cases, self.useful
        report.search_stopped = self.stopped

    def _pick(self) -> Entry | None:
        kept = self.reached_code or self.reached_result
        if not kept or self.rng.random() < 0.2:
            return None
        if self.reached_result and self.rng.random() < 0.25:
            kept = self.reached_result
        # the latest more often: they got furthest
        return self.rng.choice(kept[-8:] if self.rng.random() < 0.5 else kept)

    def _is_new(self, case: Any) -> bool:
        if len(self._tried) >= 500_000:
            return True  # enough memory spent on this
        key = hash(fingerprint(case))
        if key in self._tried:
            return False
        self._tried.add(key)
        return True

    def fresh(self, plan: list, provided: dict | None = None, i: int = 0) -> Case:
        """A random input, with other lengths and number ranges from time to time."""
        cfg, r = self.base, self.rng
        changes: dict[str, Any] = {}
        if r.random() < 0.5:
            changes["max_len"] = r.choice([min(cfg.max_len, 4), self.mutator.max_len])
        lo, hi = max(cfg.int_range[0], -9), min(cfg.int_range[1], 9)
        if lo <= hi and r.random() < 0.3:
            changes["int_range"] = (lo, hi)  # small numbers repeat, and match lengths and indexes
        self.gen.cfg = dataclasses.replace(cfg, **changes)
        try:
            case = _case_from_plan(plan, self.gen, provided, i)
        finally:
            self.gen.cfg = cfg
        self._typevars = dict(self.gen._typevars)
        return case

    def change(self, entry: Entry, plan: list | None) -> Case | None:
        """A few small changes to a kept input. ``plan``: the hints of its parameters, or None to
        go by the values themselves. None when nothing in it may be changed."""
        self.gen._typevars.clear()
        self.gen._typevars.update(entry.typevars)
        self._typevars = dict(entry.typevars)
        args, kwargs = list(entry.case.args), dict(entry.case.kwargs)
        slots: list[tuple[Any, Any]] = [*((args, i) for i in range(len(args))), *((kwargs, k) for k in kwargs)]
        hints = _slot_hints(plan, args, kwargs)
        if not entry.typevars and any(map(_has_typevar, hints)):
            return None  # AnyStr: not known which type it stood for, and a mix would be wrong
        free = [i for i, h in enumerate(hints) if h is not _PROVIDED and h is not _KEEP]
        if not free:
            return None
        for _ in range(self.rng.choice([1, 1, 1, 2, 2, 4])):
            i = self.rng.choice(free)
            where, key = slots[i]
            alike = [j for j in free if j != i and hints[j] == hints[i]]
            if alike and self.rng.random() < 0.1:  # equal arguments: a == b, find(s, s)
                other, other_key = slots[self.rng.choice(alike)]
                where[key] = copy.deepcopy(other[other_key])
            else:
                where[key] = self.mutator.value(where[key], hints[i])
        limit = max(_BIGGEST, 2 * _size((entry.case.args, entry.case.kwargs)))
        if _size((args, kwargs), limit) >= limit:
            return None  # nested containers would double at every level, again and again
        return Case(tuple(args), kwargs)


def _has_typevar(hint: Any) -> bool:
    return isinstance(hint, typing.TypeVar) or any(map(_has_typevar, typing.get_args(hint)))


def _size(value: Any, limit: float = math.inf, depth: int = 0) -> float:
    """How many values a value holds, counted up to ``limit``. Nested too deeply counts as infinite:
    copy.deepcopy would not get through it."""
    if depth > 60:
        return math.inf
    inner: Iterable[Any]
    if isinstance(value, dict):
        inner = [*value.keys(), *value.values()]
    elif isinstance(value, (list, tuple, set, frozenset, collections.deque)):
        inner = value
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        inner = [getattr(value, f.name, None) for f in dataclasses.fields(value)]
    else:
        return 1
    total: float = 1
    for item in inner:
        total += _size(item, limit - total, depth + 1)
        if total >= limit:
            break
    return total


def _slot_hints(plan: list | None, args: list, kwargs: dict) -> list:
    """The type hint of each positional and then of each keyword argument."""
    if plan is None:
        return [infer(v) for v in (*args, *kwargs.values())]
    by_name = {name: hint for name, _, hint, _ in plan}
    return [hint for name, _, hint, _ in plan if name not in kwargs] + [by_name[k] for k in kwargs]
