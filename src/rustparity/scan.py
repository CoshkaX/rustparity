"""Check a whole module at once: pair functions by name and run :func:`check` on each pair."""

from __future__ import annotations

import inspect
import json
import time
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ._loading import defined_in, load_module
from ._search import check_seconds
from .generate import GenerationError
from .runner import Report, check


def _public_functions(module: types.ModuleType, *, defined_here: bool) -> dict[str, Callable]:
    out = {}
    for name, obj in vars(module).items():
        if name.startswith("_") or inspect.isclass(obj) or inspect.ismodule(obj) or not callable(obj):
            continue
        if defined_here and not defined_in(getattr(obj, "__module__", None), module.__name__):
            continue  # skip helpers imported into the reference module (math.exp, typing.List, ...)
        out[name] = obj
    return out


def match_functions(
    ref_module: str | types.ModuleType,
    impl_module: str | types.ModuleType,
    *,
    only: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
) -> tuple[list[tuple[str, Callable, Callable]], list[str], list[str]]:
    """Pair public functions defined in ``ref_module`` with same-named callables in ``impl_module``.

    Returns (pairs, missing_in_impl, extra_in_impl), each sorted by name.
    """
    ref_mod, impl_mod = load_module(ref_module), load_module(impl_module)
    ref_fns = _public_functions(ref_mod, defined_here=True)
    impl_fns = _public_functions(impl_mod, defined_here=False)
    wanted = set(only) if only is not None else None
    skip = set(exclude)
    if wanted is not None:
        # a function named in `only` counts even when it says it was defined elsewhere
        # (rapidfuzz sets __module__ of its pure-Python functions to the public module)
        everywhere = _public_functions(ref_mod, defined_here=False)
        for name in wanted - set(ref_fns):
            if name in everywhere:
                ref_fns[name] = everywhere[name]
        unknown = wanted - set(ref_fns)
        if unknown:
            raise ValueError(f"not public functions of {ref_mod.__name__}: {sorted(unknown)}")
    names = sorted(n for n in ref_fns if (wanted is None or n in wanted) and n not in skip)
    pairs = [(n, ref_fns[n], impl_fns[n]) for n in names if n in impl_fns]
    missing = [n for n in names if n not in impl_fns]
    extra = sorted(n for n in impl_fns if n not in ref_fns and n not in skip)
    return pairs, missing, extra


@dataclass
class ScanEntry:
    name: str
    report: Report | None = None
    skipped: str | None = None  # why it could not be checked (e.g. missing type hints)

    @property
    def status(self) -> str:
        if self.skipped is not None:
            return "skipped"
        return "pass" if self.report and self.report.ok else "fail"


@dataclass
class ScanReport:
    ref_module: str
    impl_module: str
    entries: list[ScanEntry] = field(default_factory=list)
    missing_in_impl: list[str] = field(default_factory=list)
    extra_in_impl: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        """True when everything matched, so `assert report` and `if not report:` work."""
        return self.ok

    @property
    def ok(self) -> bool:
        """No checked function has a mismatch. Skipped and missing functions don't count as failures."""
        return all(e.status != "fail" for e in self.entries)

    @property
    def strict_ok(self) -> bool:
        """Like ``ok``, but skipped functions and functions missing from the implementation also fail."""
        return self.ok and not self.missing_in_impl and all(e.status != "skipped" for e in self.entries)

    def counts(self) -> dict[str, int]:
        c = {"pass": 0, "fail": 0, "skipped": 0}
        for e in self.entries:
            c[e.status] += 1
        return c

    def __str__(self) -> str:
        c = self.counts()
        status = "PASS" if self.ok else "FAIL"
        w = max([24] + [len(e.name) for e in self.entries])
        lines = [f"[{status}] scan {self.impl_module} vs {self.ref_module}: "
                 f"{c['pass']} pass, {c['fail']} fail, {c['skipped']} skipped",
                 f"  {'function':<{w}} {'status':<8} {'cases':>7} {'mismatch':>9} {'speedup':>9}"]
        for e in self.entries:
            if e.report is None:
                lines.append(f"  {e.name:<{w}} {e.status:<8} {'-':>7} {'-':>9} {'-':>9}  ({e.skipped})")
                continue
            r = e.report
            sp = f"{r.speedup:.2f}x" if r.speedup is not None else "-"
            lines.append(f"  {e.name:<{w}} {e.status:<8} {r.n_cases:>7} {r.n_mismatches:>9} {sp:>9}")
        if self.missing_in_impl:
            lines.append(f"  not in implementation: {', '.join(self.missing_in_impl)}")
        for e in self.entries:  # failing reports below show their own warnings
            if e.status == "pass" and e.report is not None:
                for warning in e.report.warnings:
                    lines.append(f"  WARNING ({e.name}): {warning}")
        for summary in filter(None, (self._search_summary(), self._thread_summary())):
            lines.append("  " + summary)
        for e in self.entries:
            if e.status == "fail":
                lines.append("")
                lines.append("  " + str(e.report).replace("\n", "\n  "))
        return "\n".join(lines)

    def _search_summary(self) -> str | None:
        searched = [e.report for e in self.entries if e.report is not None and e.report.search_seconds is not None]
        if not searched:
            return None
        return (f"deep search: {len(searched)} functions, {sum(r.search_cases for r in searched)} more cases "
                f"in {sum(r.search_seconds or 0 for r in searched):.1f} s")

    def _thread_summary(self) -> str | None:
        checked = [e.report for e in self.entries if e.report is not None and e.report.threads]
        if not checked:
            return None
        calls = sum(r.thread_calls for r in checked)
        failures = sum(r.thread_failures for r in checked)
        return (f"thread check: {len(checked)} functions, {checked[0].threads} threads, "
                f"{calls} concurrent calls, {failures} failures")

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "ref_module": self.ref_module, "impl_module": self.impl_module,
            "counts": self.counts(), "missing_in_impl": self.missing_in_impl, "extra_in_impl": self.extra_in_impl,
            "functions": [{"name": e.name, "status": e.status, "skipped": e.skipped,
                           "report": e.report.to_dict() if e.report is not None else None} for e in self.entries],
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        c = self.counts()
        icon = "✅" if self.ok else "❌"
        lines = [f"### {icon} Scan: `{self.impl_module}` vs `{self.ref_module}`", "",
                 f"{c['pass']} pass · {c['fail']} fail · {c['skipped']} skipped", "",
                 "| function | status | cases | mismatches | speedup |", "|:---|:---|---:|---:|---:|"]
        icons = {"pass": "✅ pass", "fail": "❌ fail", "skipped": "⏭️ skipped"}
        for e in self.entries:
            if e.report is None:
                lines.append(f"| `{e.name}` | {icons[e.status]} | – | – | – |")
                continue
            r = e.report
            sp = f"{r.speedup:.2f}x" if r.speedup is not None else "–"
            lines.append(f"| `{e.name}` | {icons[e.status]} | {r.n_cases} | {r.n_mismatches} | {sp} |")
        if self.missing_in_impl:
            lines += ["", "Not in implementation: " + ", ".join(f"`{n}`" for n in self.missing_in_impl)]
        for e in self.entries:
            if e.status == "pass" and e.report is not None:
                for warning in e.report.warnings:
                    lines += ["", f"> ⚠️ `{e.name}`: {warning.replace('|', '/')}"]
        if self._search_summary():
            lines += ["", f"🔎 {self._search_summary()}"]
        if self._thread_summary():
            lines += ["", f"🧵 {self._thread_summary()}"]
        for e in self.entries:
            if e.status == "fail" and e.report is not None:
                lines += ["", e.report.to_markdown()]
        return "\n".join(lines) + "\n"


def scan(
    ref_module: str | types.ModuleType,
    impl_module: str | types.ModuleType,
    *,
    only: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
    overrides: dict[str, dict[str, Any]] | None = None,
    search_time: float = 0.0,
    **check_kwargs: Any,
) -> ScanReport:
    """Run :func:`check` on every public function of ``ref_module`` that ``impl_module`` also has.

    overrides: per-function keyword arguments for ``check``, e.g.
        ``{"dot": {"inputs": [([1.0], [2.0])]}, "mean": {"rtol": 1e-6}}``.
    search_time: seconds for the deep search (see ``check``) of all functions together, shared
        evenly; a ``search_time`` in ``overrides`` is for that function and comes on top.
    Functions without type hints (and no ``inputs`` override) are reported as skipped.
    """
    remaining = check_seconds(search_time)
    overrides = overrides or {}
    pairs, missing, extra = match_functions(ref_module, impl_module, only=only, exclude=exclude)
    selected = {n for n, _, _ in pairs} | set(missing)
    unknown = set(overrides) - selected
    if unknown:
        raise ValueError(f"overrides for functions that are not being checked: {sorted(unknown)}")
    rep = ScanReport(_mod_name(ref_module), _mod_name(impl_module), missing_in_impl=missing, extra_in_impl=extra)
    waiting = sum(1 for name, _, _ in pairs if "search_time" not in overrides.get(name, {}))
    for name, ref_fn, impl_fn in pairs:
        kwargs = {**check_kwargs, **overrides.get(name, {})}
        shares = "search_time" not in kwargs
        if shares:  # what a skipped function or one with few inputs leaves goes to the others
            kwargs["search_time"] = max(0.0, remaining) / waiting
            waiting -= 1
        started = time.monotonic()
        try:
            rep.entries.append(ScanEntry(name, report=check(ref_fn, impl_fn, **kwargs)))
        except GenerationError as exc:
            rep.entries.append(ScanEntry(name, skipped=str(exc)))
        if shares:
            remaining -= time.monotonic() - started
    return rep


def _mod_name(m: str | types.ModuleType) -> str:
    if isinstance(m, types.ModuleType):
        python = getattr(m, "_rp_python", None)  # a module of another Python process (in_python)
        return f"{m.__name__} (in {python})" if python else m.__name__
    return m[:-3].replace("\\", "/").rsplit("/", 1)[-1] if m.endswith(".py") else m
