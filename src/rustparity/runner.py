"""Run a reference and a candidate implementation side by side."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .compare import Difference, Tolerance, compare
from .generate import Case, GenConfig, cases_from_signature
from .shrink import shrink_case


@dataclass
class Mismatch:
    case: Case
    kind: str  # "value" | "exception" | "raised_only_in_ref" | "raised_only_in_impl" | "compare_error"
    detail: str
    original: Case | None = None  # set when the input was shrunk

    def __str__(self) -> str:
        head = f"input {self.case!r}"
        if self.original is not None:
            head += f"  (shrunk from {_trim(repr(self.original))})"
        return f"{head}\n  {self.kind}: {self.detail}"


def _md(s: str) -> str:
    return s.replace("`", "'").replace("|", "\\|")


def _trim(s: str, limit: int = 80) -> str:
    return s if len(s) <= limit else s[: limit - 3] + "..."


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
    n_both_raised: int = 0  # cases where both raised the same kind of exception
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_mismatches == 0

    @property
    def warnings(self) -> list[str]:
        """Things that make a PASS less meaningful than it looks."""
        out = []
        if self.n_cases == 0:
            out.append("no cases were run, so nothing was compared")
        elif self.n_both_raised == self.n_cases:
            out.append(f"every case raised an exception in both implementations, so no return values "
                       f"were compared (check the inputs or type hints)")
        return out + self.notes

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
        if self.n_both_raised and self.n_both_raised < self.n_cases:
            lines.append(f"  ({self.n_both_raised} of these raised the same exception in both)")
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        for m in self.mismatches:
            lines.append("  - " + str(m).replace("\n", "\n    "))
        if self.n_mismatches > len(self.mismatches):
            lines.append(f"  ({self.n_mismatches} failing cases in total, {len(self.mismatches)} distinct shown)")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """JSON-serializable summary (inputs and details as strings)."""
        return {
            "ok": self.ok,
            "ref": self.ref_name,
            "impl": self.impl_name,
            "cases": self.n_cases,
            "mismatches": self.n_mismatches,
            "ref_seconds": self.ref_seconds,
            "impl_seconds": self.impl_seconds,
            "speedup": self.speedup,
            "timed_cases": self.n_timed,
            "both_raised": self.n_both_raised,
            "warnings": self.warnings,
            "failures": [
                {"input": repr(m.case), "kind": m.kind, "detail": m.detail,
                 "shrunk_from": repr(m.original) if m.original is not None else None}
                for m in self.mismatches
            ],
        }

    def to_json(self, indent: int | None = 2) -> str:
        import json
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        """Markdown summary for PR comments and GitHub Actions job summaries."""
        icon = "✅" if self.ok else "❌"
        lines = [f"### {icon} `{self.impl_name}` vs `{self.ref_name}`", "",
                 "| cases | matching | mismatches | ref time | impl time | speedup |",
                 "|---:|---:|---:|---:|---:|---:|"]
        if self.speedup is not None:
            times = f"{self.ref_seconds * 1e3:.3f} ms | {self.impl_seconds * 1e3:.3f} ms | **{self.speedup:.2f}x**"
        else:
            times = "– | – | –"
        lines.append(f"| {self.n_cases} | {self.n_cases - self.n_mismatches} | {self.n_mismatches} | {times} |")
        for w in self.warnings:
            lines += ["", f"> ⚠️ {_md(w)}"]
        if self.mismatches:
            lines += ["", "<details><summary>Failing inputs</summary>", ""]
            for m in self.mismatches:
                lines.append(f"- `{_md(repr(m.case))}` → **{m.kind}**")
                if m.original is not None:
                    lines.append(f"  - shrunk from `{_md(_trim(repr(m.original)))}`")
                lines.append("")
                lines.append("  ```")
                lines += ["  " + ln for ln in m.detail.splitlines()]
                lines.append("  ```")
            lines += ["", "</details>"]
        return "\n".join(lines) + "\n"

    def assert_ok(self) -> None:
        if not self.ok:
            raise AssertionError(str(self))


class _NoMismatch:
    kind = None


_NONE = _NoMismatch()


def _judge(ref: Callable, impl: Callable, case: Case, tol: Tolerance, exceptions: str) -> tuple[Mismatch | None, bool]:
    """Run both implementations on one case. Returns (mismatch or None, both returned normally)."""
    r_ok, r_val = _call(ref, case)
    i_ok, i_val = _call(impl, case)
    if r_ok and i_ok:
        try:
            diff: Difference | None = compare(r_val, i_val, tol)
        except Exception as exc:  # noqa: BLE001 - a result rustparity cannot compare is a finding, not a crash
            return Mismatch(case, "compare_error", f"could not compare the results: {type(exc).__name__}: {exc}"), False
        return (Mismatch(case, "value", str(diff)) if diff else None), True
    if not r_ok and not i_ok:
        rt, it = type(r_val).__name__, type(i_val).__name__
        if exceptions == "type" and rt != it:
            return Mismatch(case, "exception", f"ref raised {rt}, impl raised {it}"), False
        if exceptions == "message" and (rt, str(r_val)) != (it, str(i_val)):
            return Mismatch(case, "exception", f"ref: {rt}({r_val}) / impl: {it}({i_val})"), False
        return None, False
    if r_ok:
        return Mismatch(case, "raised_only_in_impl", f"{type(i_val).__name__}: {i_val}"), False
    return Mismatch(case, "raised_only_in_ref", f"{type(r_val).__name__}: {r_val}"), False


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
    shrink: bool = True,
) -> Report:
    """Compare ``impl`` against the reference ``ref``.

    inputs: iterable of cases. A ``tuple`` is positional args, a ``Case`` gives
        args + kwargs, anything else is a single argument. If omitted, ``n`` cases
        are generated from ``ref``'s type hints (seeded by ``seed``).
    exceptions: "type" (same exception class name), "any" (both raise), or
        "message" (same class name and message).
    shrink: reduce each reported failing input to a smaller one that fails the same way.
    """
    if exceptions not in ("type", "any", "message"):
        raise ValueError("exceptions must be 'type', 'any' or 'message'")
    tol = Tolerance(rtol, atol, equal_nan, strict_types)
    cases = [_to_case(x) for x in inputs] if inputs is not None else list(
        cases_from_signature(ref, n, seed, gen_config))

    report = Report(_name(ref), _name(impl))
    ok_cases: list[Case] = []
    seen: set[tuple[str, str]] = set()
    shrink_budget = 3 * max_reported

    for case in cases:
        report.n_cases += 1
        mismatch, both_ok = _judge(ref, impl, case, tol, exceptions)
        if mismatch is None:
            if both_ok:
                ok_cases.append(case)
            else:
                report.n_both_raised += 1
            continue
        report.n_mismatches += 1
        if len(report.mismatches) >= max_reported or (repr(case), mismatch.kind) in seen:
            continue
        seen.add((repr(case), mismatch.kind))
        if shrink and shrink_budget > 0:
            shrink_budget -= 1
            kind = mismatch.kind
            small = shrink_case(case, lambda c: (_judge(ref, impl, c, tol, exceptions)[0] or _NONE).kind == kind)
            if repr(small) != repr(case):
                key = (repr(small), kind)
                if key in seen:
                    continue
                seen.add(key)
                shrunk = _judge(ref, impl, small, tol, exceptions)[0]
                if shrunk is not None:
                    shrunk.original = case
                    mismatch = shrunk
        report.mismatches.append(mismatch)

    if bench and ok_cases:
        try:
            ref_s = _time(ref, ok_cases, bench_repeat)
            impl_s = _time(impl, ok_cases, bench_repeat)
        except Exception as exc:  # noqa: BLE001 - e.g. a function that fails only sometimes
            report.notes.append(f"benchmark skipped: a call raised {type(exc).__name__} during timing "
                                f"({exc}); the function may not be deterministic")
        else:
            report.ref_seconds, report.impl_seconds, report.n_timed = ref_s, impl_s, len(ok_cases)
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


def assert_same(ref: Callable, impl: Callable, *args: Any, tolerance: Tolerance | None = None,
                exceptions: str = "type", **kwargs: Any) -> None:
    """Check one call. Designed for Hypothesis, which then generates and shrinks inputs::

        @given(st.lists(st.floats(allow_nan=False)))
        def test_mean(xs):
            assert_same(mean_py, rust_ext.mean, xs, tolerance=Tolerance(rtol=1e-9))
    """
    if exceptions not in ("type", "any", "message"):
        raise ValueError("exceptions must be 'type', 'any' or 'message'")
    mismatch, _ = _judge(ref, impl, Case(args, kwargs), tolerance or Tolerance(), exceptions)
    if mismatch is not None:
        raise AssertionError(str(mismatch))
