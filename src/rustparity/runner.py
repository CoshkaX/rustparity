"""Run a reference and a candidate implementation side by side."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .compare import Difference, Tolerance, compare
from .generate import Case, GenConfig, cases_from_signature


@dataclass
class Mismatch:
    case: Case
    kind: str  # "value" | "exception" | "raised_only_in_ref" | "raised_only_in_impl"
    detail: str

    def __str__(self) -> str:
        return f"input {self.case!r}\n  {self.kind}: {self.detail}"


@dataclass
class Report:
    ref_name: str
    impl_name: str
    n_cases: int = 0
    n_mismatches: int = 0
    mismatches: list[Mismatch] = field(default_factory=list)
    ref_seconds: float | None = None
    impl_seconds: float | None = None
    n_timed: int = 0

    @property
    def ok(self) -> bool:
        return self.n_mismatches == 0

    @property
    def speedup(self) -> float | None:
        if self.ref_seconds and self.impl_seconds:
            return self.ref_seconds / self.impl_seconds
        return None

    def __str__(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [f"[{status}] {self.impl_name} vs {self.ref_name}: "
                 f"{self.n_cases - self.n_mismatches}/{self.n_cases} cases match"]
        if self.speedup is not None:
            lines.append(f"  time over {self.n_timed} cases: ref {self.ref_seconds * 1e3:.3f} ms, "
                         f"impl {self.impl_seconds * 1e3:.3f} ms -> {self.speedup:.2f}x")
        for m in self.mismatches:
            lines.append("  - " + str(m).replace("\n", "\n    "))
        if self.n_mismatches > len(self.mismatches):
            lines.append(f"  ({self.n_mismatches} failing cases in total, {len(self.mismatches)} distinct shown)")
        return "\n".join(lines)

    def assert_ok(self) -> None:
        if not self.ok:
            raise AssertionError(str(self))


def _to_case(item: Any) -> Case:
    if isinstance(item, Case):
        return item
    if isinstance(item, tuple):
        return Case(item)
    return Case((item,))


def _call(fn: Callable, case: Case) -> tuple[bool, Any]:
    # Deep-copy inputs so an implementation that mutates them cannot affect the other.
    try:
        return True, fn(*copy.deepcopy(case.args), **copy.deepcopy(case.kwargs))
    except Exception as exc:  # noqa: BLE001
        return False, exc


def _name(fn: Callable) -> str:
    mod = getattr(fn, "__module__", None) or ""
    qual = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or repr(fn)
    parts = mod.split(".")
    if len(parts) >= 2 and parts[-1] == parts[-2]:  # PyO3 reports e.g. "pkg.pkg"
        parts = parts[:-1]
    mod = ".".join(p for p in parts if p)
    return f"{mod}.{qual}" if mod and not qual.startswith(mod + ".") else qual


def check(
    ref: Callable,
    impl: Callable,
    inputs: Iterable[Any] | None = None,
    *,
    n: int = 200,
    seed: int = 0,
    rtol: float = 1e-7,
    atol: float = 0.0,
    equal_nan: bool = True,
    strict_types: bool = False,
    exceptions: str = "type",
    gen_config: GenConfig | None = None,
    bench: bool = True,
    bench_repeat: int = 5,
    max_reported: int = 5,
) -> Report:
    """Compare ``impl`` against the reference ``ref``.

    inputs: iterable of cases. A ``tuple`` is positional args, a ``Case`` gives
        args + kwargs, anything else is a single argument. If omitted, ``n`` cases
        are generated from ``ref``'s type hints (seeded by ``seed``).
    exceptions: "type" (same exception class name), "any" (both raise), or
        "message" (same class name and message).
    """
    if exceptions not in ("type", "any", "message"):
        raise ValueError("exceptions must be 'type', 'any' or 'message'")
    tol = Tolerance(rtol, atol, equal_nan, strict_types)
    cases = [_to_case(x) for x in inputs] if inputs is not None else list(
        cases_from_signature(ref, n, seed, gen_config))

    report = Report(_name(ref), _name(impl))
    ok_cases: list[Case] = []
    seen: set[tuple[str, str]] = set()

    for case in cases:
        report.n_cases += 1
        r_ok, r_val = _call(ref, case)
        i_ok, i_val = _call(impl, case)
        mismatch: Mismatch | None = None

        if r_ok and i_ok:
            diff: Difference | None = compare(r_val, i_val, tol)
            if diff:
                mismatch = Mismatch(case, "value", str(diff))
            else:
                ok_cases.append(case)
        elif not r_ok and not i_ok:
            rt, it = type(r_val).__name__, type(i_val).__name__
            if exceptions == "type" and rt != it:
                mismatch = Mismatch(case, "exception", f"ref raised {rt}, impl raised {it}")
            elif exceptions == "message" and (rt, str(r_val)) != (it, str(i_val)):
                mismatch = Mismatch(case, "exception", f"ref: {rt}({r_val}) / impl: {it}({i_val})")
        elif r_ok:
            mismatch = Mismatch(case, "raised_only_in_impl", f"{type(i_val).__name__}: {i_val}")
        else:
            mismatch = Mismatch(case, "raised_only_in_ref", f"{type(r_val).__name__}: {r_val}")

        if mismatch:
            report.n_mismatches += 1
            key = (repr(case), mismatch.kind)
            if key not in seen and len(report.mismatches) < max_reported:
                seen.add(key)
                report.mismatches.append(mismatch)

    if bench and ok_cases:
        report.ref_seconds = _time(ref, ok_cases, bench_repeat)
        report.impl_seconds = _time(impl, ok_cases, bench_repeat)
        report.n_timed = len(ok_cases)
    return report


def _time(fn: Callable, cases: list[Case], repeat: int) -> float:
    # Copies are made outside the timed region; best-of-N reduces noise.
    best = float("inf")
    for _ in range(max(1, repeat)):
        prepared = [(copy.deepcopy(c.args), copy.deepcopy(c.kwargs)) for c in cases]
        t0 = time.perf_counter()
        for args, kwargs in prepared:
            fn(*args, **kwargs)
        best = min(best, time.perf_counter() - t0)
    return best


def assert_parity(ref: Callable, impl: Callable, inputs: Iterable[Any] | None = None, **kwargs: Any) -> Report:
    """pytest-friendly: run :func:`check` and raise AssertionError on mismatch."""
    kwargs.setdefault("bench", False)
    report = check(ref, impl, inputs, **kwargs)
    report.assert_ok()
    return report
