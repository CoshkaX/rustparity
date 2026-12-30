"""Compare a Python class with its port (for example a ``#[pyclass]``) through random sequences of
method calls on one object of each.

Each sequence builds one object of each class with the same constructor arguments, then calls the
same randomly chosen methods with the same random arguments on both. After every call the results,
the exceptions, in-place changes to the arguments and the objects' public state are compared. A
failing sequence is shrunk: calls that are not needed to reproduce the failure are dropped and the
remaining arguments are simplified.
"""

from __future__ import annotations

import copy
import inspect
import time
import types
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Callable, Iterable, Mapping

from ._errors import ExceptionRule, is_result
from ._hypothesis import draw, is_strategy
from ._loading import load_callable
from ._stubs import require_stub
from ._text import message, show
from ._invoke import DEFAULT_MAX_ITEMS, Invoker, wants_async
from .compare import Difference, Tolerance, _field_names, _short, compare
from .generate import Case, GenConfig, GenerationError, Generator, _PROVIDED, _case_from_plan, _param_plan, fingerprint, says_nothing
from .runner import _FILL_UP, Mismatch, Report, _copy_inputs, _name, _to_case, _verdict, _without_input
from ._search import Entry, Search, check_seconds, outcome
from .shrink import shrink_case

INIT = "__init__"


@dataclass
class Step:
    """One call in a sequence: the constructor (``name == "__init__"``) or a method."""

    name: str
    case: Case


@dataclass
class CallSequence:
    """The calls of one sequence; shown as ``Counter(3).add(5).total()``."""

    cls_name: str
    steps: list[Step] = field(default_factory=list)

    def __repr__(self) -> str:
        if not self.steps:
            return f"{self.cls_name}()"
        init, *calls = self.steps
        return self.cls_name + _call_args(init.case) + "".join(f".{s.name}{_call_args(s.case)}" for s in calls)


def _call_args(case: Case) -> str:
    parts = [show(a) for a in case.args] + [f"{k}={show(v)}" for k, v in case.kwargs.items()]
    return f"({', '.join(parts)})"


class _Probe:
    """Stand-in ``self`` for reading a method's signature without making an object."""


def public_methods(ref_cls: type, impl_cls: type) -> tuple[list[str], list[str]]:
    """Public methods of ``ref_cls`` that ``impl_cls`` also has, and those it lacks."""
    shared, missing = [], []
    for name in dir(ref_cls):
        if name.startswith("_"):
            continue
        attr = inspect.getattr_static(ref_cls, name)
        if isinstance(attr, property) or type(attr).__name__ in ("getset_descriptor", "member_descriptor"):
            continue  # data, compared as state
        if not callable(getattr(ref_cls, name, None)):
            continue
        (shared if hasattr(impl_cls, name) else missing).append(name)
    return shared, missing


def _signature_target(cls: type, name: str) -> Callable:
    """Something whose signature is the method's without ``self``."""
    static = inspect.getattr_static(cls, name)
    if isinstance(static, (staticmethod, classmethod)):
        return getattr(cls, name)
    return types.MethodType(getattr(cls, name), _Probe())


def _plan(targets: list[Callable], stub: Any, provided: Iterable[str]) -> list:
    """The parameter plan of the first target that has usable hints (ref first, then impl)."""
    first: Exception | None = None
    for target in targets:
        try:
            plan = _param_plan(target, stub, provided)
            if first is not None and says_nothing(target, plan):
                break
            probe = Generator(0)
            for _, _, hint, _ in plan:  # a hint without a generator (Callable, say) fails here, not mid-run
                if hint is not _PROVIDED:
                    for _ in range(5):  # set[list[int]] only fails once the set is not empty
                        probe.value(hint)
            return plan
        except (GenerationError, ValueError) as exc:
            if first is None:
                first = exc
    assert first is not None
    raise first


def check_class(
    ref_cls: type | str,
    impl_cls: type | str,
    *,
    n: int = 100,
    steps: int = 20,
    seed: int = 0,
    methods: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
    init: Iterable[Any] | None = None,
    strategies: dict[str, dict[str, Any]] | None = None,
    rtol: float = 1e-7,
    atol: float = 0.0,
    equal_nan: bool = True,
    strict_types: bool = False,
    exceptions: str = "type",
    exception_map: Mapping[Any, Any] | None = None,
    compare_state: bool = True,
    check_mutation: bool = True,
    shrink: bool = True,
    max_reported: int = 10,
    bench: bool = True,
    bench_repeat: int = 5,
    gen_config: GenConfig | None = None,
    stub: Any = None,
    run_async: bool | None = None,
    max_items: int = DEFAULT_MAX_ITEMS,
    search_time: float = 0.0,
) -> Report:
    """Compare ``impl_cls`` against ``ref_cls`` with ``n`` random sequences of ``steps`` method calls.

    ref_cls, impl_cls: the classes, or where to load them from: ``"module:Class"``.
    methods: the methods to call; by default every public method of ``ref_cls`` that ``impl_cls``
        also has (minus ``exclude``). Arguments are generated from the methods' type hints, or from
        the implementation's or a ``.pyi`` stub's when the reference has none.
    init: constructor inputs to use (cycled), in the same forms as ``check``'s ``inputs``; by
        default they are generated from the constructor's type hints.
    strategies: Hypothesis strategies by method and parameter name, ``"__init__"`` for the
        constructor, e.g. ``{"add": {"text": st.text()}}``.
    compare_state: after every call, also compare the public data attributes the two objects
        share (instance attributes, ``__slots__``, ``#[pyo3(get)]`` fields).
    search_time: after the ``n`` sequences, go on trying new ones until this many seconds have
        passed since the start; those that reach new code are changed little by little.
    max_reported: list at most this many different failures.
    Other options work as in :func:`rustparity.check`.
    """
    from .remote import is_remote
    ref_cls, impl_cls = (load_callable(c) if isinstance(c, str) else c for c in (ref_cls, impl_cls))
    if is_remote(ref_cls) or is_remote(impl_cls):
        raise TypeError("check_class can't drive a class of another Python process (in_python); compare "
                        "its methods with in_python(python, 'module:Class.method') or its API with api_diff")
    for label, cls in (("ref_cls", ref_cls), ("impl_cls", impl_cls)):
        if not isinstance(cls, type):
            raise TypeError(f"check_class compares classes, but {label} is {cls!r}; use check() for functions")
    rule = ExceptionRule.of(exceptions, exception_map)
    from .runner import _check_counts
    search_time = check_seconds(search_time)
    _check_counts(n=n, steps=steps, max_reported=max_reported, bench_repeat=bench_repeat)
    require_stub(stub)
    strategies = dict(strategies or {})
    for owner, by_param in strategies.items():
        for pname, strat in by_param.items():
            if not is_strategy(strat):
                raise TypeError(f"strategies[{owner!r}][{pname!r}] is not a Hypothesis strategy: {strat!r}")
    tol = Tolerance(rtol, atol, equal_nan, strict_types)
    report = Report(_name(ref_cls), _name(impl_cls), unit="sequences")

    shared, missing = public_methods(ref_cls, impl_cls)
    if methods is None:
        names = [m for m in shared if m not in set(exclude)]
        if missing:
            report.notes.append(f"methods not in the implementation (not called): {', '.join(missing)}")
    else:
        names = list(methods)
        absent = [m for m in names if not (hasattr(ref_cls, m) and hasattr(impl_cls, m))]
        if absent:
            raise ValueError(f"methods that the two classes do not both have: {absent}")
    unknown = set(strategies) - set(names) - {INIT}
    if unknown:
        raise ValueError(f"strategies for methods that are not called: {sorted(unknown)}")

    # constructor and method parameter plans
    init_cases = [_to_case(x) for x in init] if init is not None else None
    init_plan = None
    if init_cases is None:
        init_plan = _plan([ref_cls, impl_cls], stub, strategies.get(INIT, {}))
    plans: dict[str, list] = {}
    skipped = []
    for name in names:
        try:
            plans[name] = _plan([_signature_target(ref_cls, name), _signature_target(impl_cls, name)],
                                stub, strategies.get(name, {}))
        except GenerationError as exc:
            skipped.append(f"{name} ({exc})")
    if skipped:
        report.notes.append("methods skipped (no type hints, or no generator for a hint): " + "; ".join(skipped))
    callable_names = [m for m in names if m in plans]
    if not callable_names:
        report.notes.append("no methods to call: only the constructors and the objects' state were compared")

    # values drawn from Hypothesis strategies
    provided: dict[str, dict[str, list]] = {}
    for owner, by_param in strategies.items():
        if not by_param:
            continue
        from hypothesis import strategies as st
        # at most 2000 draws per method (cycled): drawing is linear, ~0.25 ms per value
        count = min(n if owner == INIT else max(1, n * steps), 2000)
        rows = draw(st.fixed_dictionaries(dict(by_param)), count, seed)
        provided[owner] = {p: [row[p] for row in rows] for p in by_param}

    # the sequences, generated up front so a failing one can be replayed and shrunk
    gen = Generator(seed, gen_config)
    used = {name: 0 for name in callable_names}
    sequences = []
    for i in range(n):
        if init_cases is not None:
            first = init_cases[i % len(init_cases)] if init_cases else Case()
        else:
            first = _case_from_plan(init_plan, gen, provided.get(INIT), i)
        seq = CallSequence(ref_cls.__name__, [Step(INIT, first)])
        for _ in range(steps if callable_names else 0):
            name = gen.rng.choice(callable_names)
            seq.steps.append(Step(name, _case_from_plan(plans[name], gen, provided.get(name), used[name])))
            used[name] += 1
        sequences.append(seq)

    if run_async is None:
        run_async = wants_async(*(getattr(ref_cls, m) for m in callable_names),
                                *(getattr(impl_cls, m) for m in callable_names))
    search, supply = None, sequences
    if search_time:
        search = Search(search_time, seed, gen_config, (ref_cls, impl_cls))
        maker = _SequenceMaker(search, ref_cls.__name__, init_cases, init_plan, plans, provided, steps)
        supply = chain(sequences, search.inputs(maker.make))
    with Invoker(run_async, max_items) as invoker, search.coverage if search else nullcontext():
        runner = _Runner(ref_cls, impl_cls, tol, rule, check_mutation, compare_state, invoker)
        passing = _run_all(runner, supply, report, max_reported, shrink, search)
        if search:
            search.report(report)
        if runner.unseen:
            report.notes.append(f"the {ref_cls.__name__} objects returned by {', '.join(runner.unseen)} have no public "
                                "attributes in common, so what they hold was not compared")
        if bench and passing:
            try:
                invoker.timing = True
                report.ref_seconds = _time(ref_cls, passing, bench_repeat, invoker)
                report.impl_seconds = _time(impl_cls, passing, bench_repeat, invoker)
                report.n_timed = len(passing)
            except BaseException as exc:  # noqa: BLE001
                if not is_result(exc):
                    raise
                report.notes.append(f"benchmark skipped: a call raised {type(exc).__name__} during timing ({message(exc)})")
    return report


class _SequenceMaker:
    """New call sequences for the deep search."""

    def __init__(self, search: Search, cls_name: str, init_cases: list[Case] | None, init_plan: list | None,
                 plans: dict[str, list], provided: dict[str, dict[str, list]], steps: int):
        self.search, self.cls_name, self.init_cases, self.init_plan = search, cls_name, init_cases, init_plan
        self.plans, self.provided, self.steps = plans, provided, steps
        self.names = list(plans) if steps else []

    def _fresh_case(self, name: str, plan: list) -> Case:
        return self.search.fresh(plan, self.provided.get(name), self.search.rng.randrange(1 << 30))

    def _init(self) -> Step:
        if self.init_cases is None:
            return Step(INIT, self._fresh_case(INIT, self.init_plan or []))
        return Step(INIT, self.search.rng.choice(self.init_cases) if self.init_cases else Case())

    def _calls(self, count: int) -> list[Step]:
        names = [self.search.rng.choice(self.names) for _ in range(count)] if self.names else []
        return [Step(name, self._fresh_case(name, self.plans[name])) for name in names]

    def make(self, entry: Any) -> CallSequence:
        r = self.search.rng
        if entry is None:
            seq = CallSequence(self.cls_name, [self._init()])
            seq.steps += self._calls(r.randint(1, self.steps) if self.names else 0)
            return seq
        init, *calls = entry.case.steps
        for _ in range(r.choice([1, 1, 2, 3])):
            op = r.randrange(7) if calls else r.randrange(2)
            i = r.randrange(len(calls)) if calls else 0
            if op == 0:
                new = self._init()
                if self.init_plan is not None and r.random() < 0.7:
                    changed = self.search.change(Entry(init.case, {}), self.init_plan)
                    new = Step(INIT, changed) if changed is not None else new
                init = new
            elif op == 1:
                calls[i:i] = self._calls(r.randint(1, 3))
            elif op == 2:
                del calls[i]
            elif op == 3:
                # sometimes many times: a buffer that only misbehaves once it is full
                calls[i:i] = [copy.deepcopy(calls[i]) for _ in range(r.choice([1, 1, 4, 16]))]
            elif op == 4:
                j = r.randrange(len(calls))
                calls[i], calls[j] = calls[j], calls[i]
            else:
                changed = self.search.change(Entry(calls[i].case, {}), self.plans[calls[i].name])
                if changed is not None:
                    calls[i] = Step(calls[i].name, changed)
        # longer than the usual sequences: some states take many calls to reach
        return CallSequence(self.cls_name, [init, *calls[:4 * self.steps]])


class _Runner:
    trail: set | None = None  # what the reference returned, for the deep search

    def __init__(self, ref_cls: type, impl_cls: type, tol: Tolerance, exceptions: ExceptionRule, mutation: bool,
                 compare_state: bool, invoker: Invoker):
        self.ref_cls, self.impl_cls, self.tol = ref_cls, impl_cls, tol
        self.exceptions, self.mutation, self.compare_state, self.invoker = exceptions, mutation, compare_state, invoker
        self.unseen: dict[str, None] = {}  # methods that returned objects with nothing to compare

    def _call(self, fn: Callable, case: Case, obj: Any = None, construct: bool = False) -> tuple[bool, Any, tuple, dict]:
        args, kwargs = _copy_inputs(case)
        try:
            if construct:
                value = fn(*args, **kwargs)  # the object itself: never consumed, even if iterable
            elif self.invoker.run_async:
                value = self.invoker(fn, args, kwargs)
            else:
                value = fn(*args, **kwargs)
                if value is not obj:  # a method returning its own object (chaining) keeps it as is
                    value = self.invoker.process(value)
            return True, value, args, kwargs
        except BaseException as exc:  # noqa: BLE001 - Rust panics are BaseExceptions
            if not is_result(exc):
                raise
            return False, exc, args, kwargs

    def run(self, seq: CallSequence) -> tuple[Mismatch | None, bool]:
        """Replay ``seq``. Returns (the first mismatch, with the sequence cut after the failing call,
        or None; whether both constructors returned an object)."""
        init = seq.steps[0]
        r_res = self._call(self.ref_cls, init.case, construct=True)
        i_res = self._call(self.impl_cls, init.case, construct=True)
        if self.trail is not None:
            self.trail.add((INIT, *outcome(r_res[0], r_res[1])))
        if not (r_res[0] and i_res[0]):
            m, _ = _verdict(self.ref_cls, init.case, r_res, i_res, self.tol, self.exceptions, False)
            if m is None:
                return None, False  # both constructors raised the same way
            return self._fail(seq, 0, m.kind, f"in the constructor: {m.detail}"), False
        r_obj, i_obj = r_res[1], i_res[1]
        d = self._state(r_obj, i_obj)
        if d is not None:
            return self._fail(seq, 0, "state", f"after the constructor: {d}", d), True
        for k, step in enumerate(seq.steps[1:], 1):
            try:
                r_fn, i_fn = getattr(r_obj, step.name), getattr(i_obj, step.name)
            except AttributeError as exc:
                return self._fail(seq, k, "compare_error", f"cannot call .{step.name}: {message(exc)}"), True
            rr = self._call(r_fn, step.case, r_obj)
            ii = self._call(i_fn, step.case, i_obj)
            if self.trail is not None:
                self.trail.add((step.name, *outcome(rr[0], rr[1])))
            r_self, i_self = rr[0] and rr[1] is r_obj, ii[0] and ii[1] is i_obj
            if rr[0] and ii[0] and r_self != i_self:
                # one returned its own object, the other a different one (copy() returning self is an
                # aliasing bug even when the values agree: changing the "copy" changes the original)
                who, other = ("ref", "impl") if r_self else ("impl", "ref")
                detail = (f"only {who} returned its own object; {other} returned "
                          f"{_short(ii[1] if r_self else rr[1])}")
                return self._fail(seq, k, "value", f"in .{step.name}: {detail}", group="own-object"), True
            pair_diff: list = []

            def same(a: Any, b: Any) -> bool:
                if a is r_obj and b is i_obj:
                    return True  # both returned their own object (chaining)
                if isinstance(a, self.ref_cls) and isinstance(b, self.impl_cls):
                    # new objects of the two classes (copy(), alternative constructors): the class
                    # names may differ, so compare them by their shared attributes
                    d = self._fields(a, b)
                    if not set(_state_names(a)) & set(_state_names(b)):
                        self.unseen[step.name] = None
                    pair_diff.append(d)
                    return d is None
                return False

            m, _ = _verdict(r_fn, step.case, rr, ii, self.tol, self.exceptions, self.mutation, same=same)
            if m is not None and pair_diff and pair_diff[-1] is not None and m.kind == "value":
                m.detail = f"the returned {self.ref_cls.__name__} objects differ: {pair_diff[-1]}"
            if m is not None:
                return self._fail(seq, k, m.kind, f"in .{step.name}: {m.detail}", group=m.group), True
            d = self._state(r_obj, i_obj)
            if d is not None:
                return self._fail(seq, k, "state", f"after .{step.name}: {d}", d), True
        return None, True

    def _state(self, r_obj: Any, i_obj: Any) -> Difference | str | None:
        if not self.compare_state:
            return None
        return self._fields(r_obj, i_obj)

    def _fields(self, r_obj: Any, i_obj: Any) -> Difference | str | None:
        """The first difference in the public attributes the two objects share, or None."""
        i_names = set(_state_names(i_obj))
        for name in [x for x in _state_names(r_obj) if x in i_names]:
            got = []
            for obj in (r_obj, i_obj):
                try:
                    got.append((True, getattr(obj, name)))
                except BaseException as exc:  # noqa: BLE001
                    if not is_result(exc):
                        raise
                    got.append((False, exc))
            (r_ok, r_val), (i_ok, i_val) = got
            if not r_ok and not i_ok:
                continue
            if r_ok != i_ok:
                bad = i_val if r_ok else r_val
                return f"reading .{name} raised {type(bad).__name__} only in {'impl' if r_ok else 'ref'}: {message(bad)}"
            try:
                d = compare(r_val, i_val, self.tol, f"$.{name}")
            except Exception as exc:  # noqa: BLE001
                return f"could not compare .{name}: {type(exc).__name__}: {message(exc)}"
            if d is not None:
                return d
        return None

    def _fail(self, seq: CallSequence, k: int, kind: str, detail: str, diff: Any = None,
              group: str = "") -> Mismatch:
        from .runner import _group_key
        cut = CallSequence(seq.cls_name, seq.steps[: k + 1])
        step = seq.steps[k].name
        if not group and isinstance(diff, Difference):
            group = f"{step}|{_group_key(diff)}"
        elif group:
            group = f"{step}|{group}"
        return Mismatch(cut, kind, str(detail), group=group)  # type: ignore[arg-type]


def _state_names(obj: Any) -> list[str]:
    """Public data of an object for the state comparison: stored attributes and getters, plus
    public properties. A Python class's ``@property`` is the counterpart of a ``#[getter]``, and
    methods are the only thing check_class calls, so properties are read here."""
    names = list(_field_names(obj))
    for klass in type(obj).__mro__[:-1]:
        for name, attr in vars(klass).items():
            if not name.startswith("_") and name not in names and isinstance(attr, property):
                names.append(name)
    return names


def _run_all(runner: _Runner, sequences: Iterable[CallSequence], report: Report, max_reported: int,
             shrink: bool, search: Search | None = None) -> list[CallSequence]:
    """Run the sequences and fill in the report. Returns the passing ones to time."""
    passing: list[CallSequence] = []
    shown: dict[tuple[str, str], Mismatch] = {}
    budget = 3 * max_reported
    for seq in sequences:
        if search and search.full(report, max_reported):
            break
        report.n_cases += 1
        if search:
            search.begin()
            runner.trail = set()
        m, constructed = runner.run(seq)
        if search:
            search.ran(seq, runner.trail or ())
            runner.trail = None  # not while shrinking
        if m is None:
            if constructed:
                if not (search and search.cases) or len(passing) < _FILL_UP:
                    passing.append(seq)
            else:
                report.n_both_raised += 1
            continue
        report.n_mismatches += 1
        key = (m.kind, m.group or _without_input(m))
        if key in shown:
            shown[key].similar += 1
            continue
        if len(report.mismatches) >= max_reported:
            continue
        if search and budget <= 0 and search.may_shrink():
            budget = 1
        if shrink and budget > 0:
            budget -= 1
            started = time.monotonic()
            small = _shrink(runner, m)
            if search:
                search.shrinking += time.monotonic() - started
            if small is not None and fingerprint(small.case) != fingerprint(m.case):
                small.original = m.case
                m = small
            # different failures often shrink to the same one: list it once
            small_key = (m.kind, m.group or _without_input(m))
            twin = shown.get(small_key) or next(
                (x for x in report.mismatches if fingerprint(x.case) == fingerprint(m.case) and x.kind == m.kind), None)
            if twin is not None:
                twin.similar += 1
                shown[key] = twin
                continue
            shown[small_key] = m
        shown[key] = m
        report.mismatches.append(m)
    return passing


def _shrink(runner: _Runner, failure: Mismatch, budget: int = 400) -> Mismatch | None:
    """A shorter / simpler sequence that fails the same way (same kind, same step name)."""
    kind = failure.kind
    last = failure.case.steps[-1].name
    best = failure
    calls = [0]

    def attempt(seq: CallSequence) -> Mismatch | None:
        if calls[0] >= budget:
            return None
        calls[0] += 1
        m, _ = runner.run(seq)
        if m is not None and m.kind == kind and m.case.steps[-1].name == last:
            return m
        return None

    # drop calls that are not needed (never the constructor)
    improved = True
    while improved and calls[0] < budget:
        improved = False
        steps = best.case.steps
        for j in range(1, len(steps) - 1):
            m = attempt(CallSequence(best.case.cls_name, steps[:j] + steps[j + 1:]))
            if m is not None:
                best, improved = m, True
                break
    # simplify the arguments of each remaining call; a simpler argument that makes the failure
    # come earlier (a shorter sequence) is better still
    j = 0
    while j < len(best.case.steps) and calls[0] < budget:
        steps = best.case.steps
        found: list[Mismatch] = []

        def still_fails(case: Case, j: int = j, steps: list = steps) -> bool:
            trial = CallSequence(best.case.cls_name, steps[:j] + [Step(steps[j].name, case)] + steps[j + 1:])
            m = attempt(trial)
            if m is not None and len(m.case.steps) > j:  # the changed call is still part of it
                found.append(m)
                return True
            return False

        small = shrink_case(steps[j].case, still_fails, max_steps=max(0, (budget - calls[0]) // 2))
        if fingerprint(small) != fingerprint(steps[j].case):
            for m in reversed(found):  # the last accepted trial is the one with `small`
                if fingerprint(m.case.steps[j].case) == fingerprint(small):
                    best = m
                    break
        j += 1
    return best


def _time(cls: type, sequences: list[CallSequence], repeat: int, invoker: Invoker) -> float:
    """Best-of-``repeat`` seconds to replay the passing sequences on one class (calls only)."""
    best = float("inf")
    for _ in range(max(1, repeat)):
        prepared = [[(s.name, copy.deepcopy(s.case.args), copy.deepcopy(s.case.kwargs)) for s in seq.steps]
                    for seq in sequences]
        t0 = time.perf_counter()
        for seq in prepared:
            (_, args, kwargs), *calls = seq
            obj = cls(*args, **kwargs)
            for name, a, k in calls:
                try:
                    if invoker.run_async:
                        invoker(getattr(obj, name), a, k)
                    else:
                        value = getattr(obj, name)(*a, **k)
                        if value is not obj:
                            invoker.process(value)
                except BaseException as exc:  # noqa: BLE001 - calls that raise in both are part of the work
                    if not is_result(exc):
                        raise
        best = min(best, time.perf_counter() - t0)
    return best
