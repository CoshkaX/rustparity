"""Run a reference and a candidate implementation side by side."""

from __future__ import annotations

import copy
import inspect
import json
import os
import platform
import re
import sys
import threading
import time
from contextlib import nullcontext
from datetime import datetime
from itertools import chain, count
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping

from ._errors import ExceptionRule, is_result
from .compare import Difference, Tolerance, compare
from ._hypothesis import draw, is_strategy
from ._loading import load_callable
from ._stubs import require_stub
from ._text import message, show
from ._invoke import DEFAULT_MAX_ITEMS, Invoker, checking, wants_async
from .remote import is_remote
from .generate import Case, GenConfig, GenerationError, _param_plan, cases_from_signature, fingerprint, says_nothing
from .shrink import shrink_case
from ._search import Entry, Search, check_seconds, outcome


@dataclass
class Mismatch:
    case: Case
    # "value" | "exception" | "raised_only_in_ref" | "raised_only_in_impl" | "compare_error"
    # | "mutation" (an argument was changed in place differently) | "thread" (wrong under concurrency)
    kind: str
    detail: str
    original: Case | None = None  # set when the input was shrunk
    similar: int = 0  # other failing inputs grouped under this one (same kind of difference)
    group: str = field(default="", repr=False, compare=False)
    # like `group`, with only the shape of a text change (inserted, removed or replaced, at the
    # end or not) instead of its content: what shrinking keeps when `group` changes with every input
    shrink_key: str = field(default="", repr=False, compare=False)

    def __str__(self) -> str:
        head = f"input {self.case!r}"
        if self.original is not None:
            head += f"  (shrunk from {_trim(repr(self.original))})"
        text = f"{head}\n  {self.kind}: {self.detail}"
        if self.similar:
            same = "the same kind of difference" if self.kind in ("value", "mutation") else "the same result"
            text += f"\n  (+{self.similar} more failing {_inputs(self.similar)} with {same})"
        return text


def _inputs(k: int) -> str:
    return "input" if k == 1 else "inputs"


# a bracketed index or key in a result path: [3], ['a]'], [1, 2]
_PATH_INDEX = re.compile(r"\[(?:'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|[^\]'\"])*\]")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?")
_WORDS = re.compile(r"[^\W\d_]+(?:[ \t]+[^\W\d_]+)*")  # words, and words separated by spaces


def _place_key(diff: Difference) -> str:
    """The place in the result (indexes and keys ignored) and the reason (numbers ignored)."""
    return f"{_PATH_INDEX.sub('[*]', diff.path)}|{_NUMBER.sub('#', diff.reason)}"


def _shape_key(diff: Difference) -> str:
    """_group_key with only the shape of a text change: inserted, removed or replaced text, and
    whether it is at the end. Unlike the changed text itself, that survives shrinking the input."""
    key = _place_key(diff)
    e, a = diff.expected, diff.actual
    if isinstance(e, (bytes, bytearray)) and isinstance(a, (bytes, bytearray)):
        e, a = bytes(e).decode("latin-1"), bytes(a).decode("latin-1")
    if isinstance(e, str) and isinstance(a, str):
        e, a = _NUMBER.sub("#", e), _NUMBER.sub("#", a)
        if e == a:
            return key + "|numbers written differently"
        start, end = _changed_span(e, a)
        removed, added = e[start:len(e) - end], a[start:len(a) - end]
        change = "inserted" if not removed else "removed" if not added else "replaced"
        key += f"|{change}{' at the end' if end == 0 else ''}"
    return key


def _group_key(diff: Difference) -> str:
    """What two value differences must share to be listed as one: the place in the result
    (indexes and keys ignored), the reason (numbers ignored) and, for text, how it differs."""
    key = _place_key(diff)
    e, a = diff.expected, diff.actual
    if isinstance(e, (bytes, bytearray)) and isinstance(a, (bytes, bytearray)):
        e, a = bytes(e).decode("latin-1"), bytes(a).decode("latin-1")
    if isinstance(e, str) and isinstance(a, str):
        key += "|" + _text_change(e, a)
    return key


def _changed_span(e: str, a: str) -> tuple[int, int]:
    """Length of the common start and of the common end (not overlapping it) of two texts."""
    start, limit = 0, min(len(e), len(a))
    while start < limit and e[start] == a[start]:
        start += 1
    end = 0
    while end < limit - start and e[-1 - end] == a[-1 - end]:
        end += 1
    return start, end


def _text_change(e: str, a: str) -> str:
    """Where two texts first differ and how: the text just before the change, what the
    expected text has there and what the actual has, with numbers ignored. Texts that differ
    only in how numbers are written (6.1e-05 vs 0.000061) give the same answer."""
    e, a = _NUMBER.sub("#", e), _NUMBER.sub("#", a)
    if e == a:
        return "numbers written differently"
    start, end = _changed_span(e, a)
    if end == 0 and start in (len(e), len(a)):
        before = "<end of text>"  # e.g. a missing final newline, whatever the text was
    elif start == 0:
        before = "<start of text>"
    else:
        # the text just before is markup more than content: words in it are left out, so the same
        # change after "<pre><code>a" and after "<pre><code>b" is one kind
        before = _WORDS.sub("w", e[max(0, start - 200):start])[-12:]
    return repr((before, e[start:len(e) - end][:20], a[start:len(a) - end][:20]))


def _md(s: str) -> str:
    """Text for one line of Markdown. The repr of a 3-D array has blank lines, which end a code span."""
    return re.sub(r"\s*\n\s*", " ", s).replace("`", "'").replace("|", "\\|")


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
    threads: int = 0  # threads used by the concurrency check (0 = not run)
    thread_calls: int = 0
    thread_failures: int = 0  # failed concurrent calls (+1 if threads did not finish)
    thread_mismatches: list[Mismatch] = field(default_factory=list)
    gil_enabled: bool | None = None
    log_path: str | None = None
    unit: str = "cases"  # what n_cases counts ("sequences" for check_class)
    search_seconds: float | None = None  # how long the deep search ran (None = no search_time given)
    search_cases: int = 0  # the cases it added
    search_useful: int = 0  # those of them that reached new code or a new kind of result
    search_stopped: str = ""  # why it ended before the time was up

    def __bool__(self) -> bool:
        """True when everything matched, so `assert report` and `if not report:` work."""
        return self.ok

    @property
    def ok(self) -> bool:
        return self.n_mismatches == 0 and self.thread_failures == 0

    def _search_line(self) -> str | None:
        if self.search_seconds is None:
            return None
        line = (f"deep search: {self.search_cases} more {self.unit} in {self.search_seconds:.1f} s, "
                f"{self.search_useful} of them reached something new")
        return line + (f" (stopped early: {self.search_stopped})" if self.search_stopped else "")

    def _thread_line(self) -> str | None:
        if not self.threads:
            return None
        gil = {True: "GIL enabled", False: "GIL disabled", None: "GIL unknown"}[self.gil_enabled]
        return (f"threads: {self.threads} threads, {self.thread_calls} concurrent calls, "
                f"{self.thread_failures} failures ({gil})")

    @property
    def warnings(self) -> list[str]:
        """Things that make a PASS less meaningful than it looks."""
        out = []
        if self.n_cases == 0:
            out.append("no cases were run, so nothing was compared")
        elif self.n_both_raised == self.n_cases:
            out.append("every case raised an exception in both implementations, so no return values "
                       "were compared (check the inputs or type hints)")
        elif self.n_cases >= 20 and self.n_cases - self.n_both_raised <= 0.1 * (self.n_cases - self.search_cases):
            # (a deep search on a parser gets mostly errors, and still thousands of values)
            out.append(f"only {self.n_cases - self.n_both_raised} of {self.n_cases} cases returned a value "
                       f"(the rest raised the same exception in both), so this result rests on few "
                       f"comparisons; pass `inputs=` that fit the function")
        return out + self.notes

    @property
    def speedup(self) -> float | None:
        if self.ref_seconds and self.impl_seconds:
            return self.ref_seconds / self.impl_seconds
        return None

    def __str__(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [f"[{status}] {self.impl_name} vs {self.ref_name}: "
                 f"{self.n_cases - self.n_mismatches}/{self.n_cases} {self.unit} match"]
        if self.speedup is not None:
            lines.append(f"  time over {self.n_timed} {self.unit}: ref {self.ref_seconds * 1e3:.3f} ms, "
                         f"impl {self.impl_seconds * 1e3:.3f} ms -> {self.speedup:.2f}x")
        if self.n_both_raised and self.n_both_raised < self.n_cases:
            lines.append(f"  ({self.n_both_raised} of these raised the same exception in both)")
        if self._search_line():
            lines.append("  " + self._search_line())
        if self._thread_line():
            lines.append("  " + self._thread_line())
            if self.gil_enabled:
                lines.append("  (with the GIL on, threads rarely run at the same moment; for a stronger test "
                             "use a free-threaded Python such as python3.14t)")
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        for m in self.mismatches:
            lines.append("  - " + str(m).replace("\n", "\n    "))
        if self.n_mismatches > len(self.mismatches):
            lines.append(f"  ({self.n_mismatches} failing {self.unit} in total, {len(self.mismatches)} distinct shown)")
        for m in self.thread_mismatches:
            lines.append("  - " + str(m).replace("\n", "\n    "))
        if self.log_path:
            lines.append(f"  log: {self.log_path}")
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
            "failures": [_failure_dict(m) for m in self.mismatches],
            "threads": None if not self.threads else {
                "threads": self.threads, "calls": self.thread_calls, "failures": self.thread_failures,
                "gil_enabled": self.gil_enabled,
                "failing_inputs": [_failure_dict(m) for m in self.thread_mismatches],
            },
            "log": self.log_path,
            "search": None if self.search_seconds is None else {
                "seconds": self.search_seconds, "cases": self.search_cases,
                "reached_something_new": self.search_useful, "stopped_early": self.search_stopped or None},
        }

    def to_json(self, indent: int | None = 2) -> str:
        import json
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        """Markdown summary for PR comments and GitHub Actions job summaries."""
        icon = "✅" if self.ok else "❌"
        lines = [f"### {icon} `{self.impl_name}` vs `{self.ref_name}`", "",
                 f"| {self.unit} | matching | mismatches | ref time | impl time | speedup |",
                 "|---:|---:|---:|---:|---:|---:|"]
        if self.speedup is not None:
            times = f"{self.ref_seconds * 1e3:.3f} ms | {self.impl_seconds * 1e3:.3f} ms | **{self.speedup:.2f}x**"
        else:
            times = "– | – | –"
        lines.append(f"| {self.n_cases} | {self.n_cases - self.n_mismatches} | {self.n_mismatches} | {times} |")
        if self._search_line():
            lines += ["", f"🔎 {self._search_line()}"]
        if self._thread_line():
            lines += ["", f"🧵 {self._thread_line()}"]
        for w in self.warnings:
            lines += ["", f"> ⚠️ {_md(w)}"]
        shown = self.mismatches + self.thread_mismatches
        if shown:
            lines += ["", "<details><summary>Failing inputs</summary>", ""]
            for m in shown:
                lines.append(f"- `{_md(repr(m.case))}` → **{m.kind}**")
                if m.original is not None:
                    lines.append(f"  - shrunk from `{_md(_trim(repr(m.original)))}`")
                if m.similar:
                    same = "the same kind of difference" if m.kind in ("value", "mutation") else "the same result"
                    lines.append(f"  - +{m.similar} more failing {_inputs(m.similar)} with {same}")
                lines.append("")
                fence = "`" * max(3, 1 + max(map(len, re.findall("`+", m.detail)), default=0))
                lines.append("  " + fence)
                lines += ["  " + ln for ln in m.detail.splitlines()]
                lines.append("  " + fence)
            lines += ["", "</details>"]
        return "\n".join(lines) + "\n"

    def assert_ok(self) -> None:
        if not self.ok:
            raise AssertionError(str(self))


def _failure_dict(m: Mismatch) -> dict:
    return {"input": repr(m.case), "kind": m.kind, "detail": m.detail,
            "shrunk_from": repr(m.original) if m.original is not None else None, "similar": m.similar}


def _listed(shown: dict[tuple[str, str], Mismatch], mismatch: Mismatch, group: bool) -> Mismatch | None:
    """The mismatch already in the report with the same outcome, if any. With ``group``, messages
    that differ only in the input they quote are the same: "invalid date: 'x'" and "invalid date: 'y'"."""
    found = shown.get((mismatch.kind, mismatch.detail))
    if found is None and group and not mismatch.group:
        found = shown.get((mismatch.kind, _without_input(mismatch)))
    return found


def _without_input(mismatch: Mismatch) -> str:
    """The detail without numbers and without the arguments that an error message repeats."""
    text, case = mismatch.detail, mismatch.case
    if hasattr(case, "steps"):  # a call sequence: the last call failed
        case = case.steps[-1].case
    for arg in (*case.args, *case.kwargs.values()):
        if isinstance(arg, str):
            forms = [repr(arg), f'"{arg}"', f"'{arg}'", *([arg] if len(arg) > 3 else [])]
        elif isinstance(arg, (bytes, list, tuple, dict, set, frozenset)):
            forms = [show(arg)]
        else:
            continue
        for form in forms:
            text = text.replace(form, "<input>")
        if isinstance(arg, str) and arg and len(arg) <= 3:  # only as a word of its own: "a" is also in "ValueError"
            text = re.sub(rf"(?<!\w){re.escape(arg)}(?!\w)", "<input>", text)
    return _NUMBER.sub("#", text)


def _likeness(mismatch: Mismatch) -> tuple[str, str]:
    """Coarser than the groups: for text, not what differs but only whether text was inserted, removed
    or replaced."""
    return mismatch.kind, mismatch.shrink_key or mismatch.group or _without_input(mismatch)


def _is_unlike(report: Report, mismatch: Mismatch) -> bool:
    return _likeness(mismatch) not in map(_likeness, report.mismatches)


def _crowded(report: Report) -> tuple[Mismatch, Mismatch] | None:
    """The last listed mismatch that resembles an earlier one, and that one."""
    first: dict[tuple[str, str], Mismatch] = {}
    found = None
    for m in report.mismatches:
        like = first.setdefault(_likeness(m), m)
        if like is not m:
            found = m, like
    return found


class _NoMismatch:
    kind = None


_NONE = _NoMismatch()


def _judge(ref: Callable, impl: Callable, case: Case, tol: Tolerance, exceptions: ExceptionRule,
           mutation: bool = True, invoker: Invoker | None = None) -> tuple[Mismatch | None, bool]:
    """Run both implementations on one case. Returns (mismatch or None, both returned normally)."""
    return _verdict(ref, case, _call(ref, case, invoker), _call(impl, case, invoker), tol, exceptions, mutation)


def _verdict(ref: Callable, case: Case, r_res: tuple[bool, Any, tuple, dict], i_res: tuple[bool, Any, tuple, dict],
             tol: Tolerance, exceptions: ExceptionRule, mutation: bool = True,
             same: Callable[[Any, Any], bool] | None = None) -> tuple[Mismatch | None, bool]:
    """Judge two results of :func:`_call`. ``same(r_val, i_val)`` can declare a pair equal before
    comparing (e.g. two methods that both return their own object)."""
    r_ok, r_val, r_args, r_kw = r_res
    i_ok, i_val, i_args, i_kw = i_res
    if r_ok and i_ok:
        if same is not None and same(r_val, i_val):
            r_val = i_val = None
        try:
            diff: Difference | None = compare(r_val, i_val, tol)
        except Exception as exc:  # noqa: BLE001 - a result rustparity cannot compare is a finding, not a crash
            return Mismatch(case, "compare_error", f"could not compare the results: {type(exc).__name__}: {message(exc)}"), False
        if diff:
            return Mismatch(case, "value", str(diff), group=_group_key(diff), shrink_key=_shape_key(diff)), True
        if mutation:
            found = _mutation(ref, case, (r_args, r_kw), (i_args, i_kw), tol)
            if found:
                return Mismatch(case, "mutation", found[0], group=found[1]), False
        return None, True
    if not r_ok and not i_ok:
        rt, it = type(r_val).__name__, type(i_val).__name__
        same_class = exceptions.same_class(r_val, i_val)
        if exceptions.mode == "type" and not same_class:
            return Mismatch(case, "exception", f"ref raised {rt}, impl raised {it}"), False
        if exceptions.mode == "message" and not (same_class and message(r_val) == message(i_val)):
            return Mismatch(case, "exception", f"ref: {rt}({message(r_val)}) / impl: {it}({message(i_val)})"), False
        return None, False
    if r_ok:
        return Mismatch(case, "raised_only_in_impl", f"{type(i_val).__name__}: {message(i_val)}"), False
    return Mismatch(case, "raised_only_in_ref", f"{type(r_val).__name__}: {message(r_val)}"), False


# For calls outside `check` (assert_same): it only starts an event loop if a result needs one.
_DEFAULT_INVOKER = Invoker()


def _with_max_items(fn: Callable, max_items: int) -> Callable:
    """A function of another process that stops iterators where this run does."""
    if not is_remote(fn) or getattr(fn, "max_items", max_items) == max_items:
        return fn
    fn = copy.copy(fn)
    fn.max_items = max_items  # type: ignore[attr-defined]
    return fn


def _check_callable(ref: Any, impl: Any) -> None:
    """Calling something that isn't a function raises the same TypeError on both sides: a match."""
    for label, fn in (("ref", ref), ("impl", impl)):
        if not callable(fn):
            raise TypeError(f"{label} must be a function or another callable, not {show(fn)[:80]} "
                            f"({type(fn).__name__})")


def _check_counts(**counts: int) -> None:
    """Reject negative counts (and a bench_repeat / repeat below 1) up front."""
    for name, value in counts.items():
        least = 1 if name in ("bench_repeat", "repeat") else 0
        if value < least:
            raise ValueError(f"{name} must be at least {least} (got {value!r})")


def _to_case(item: Any) -> Case:
    if isinstance(item, Case):
        return item
    if isinstance(item, tuple):
        return Case(item)
    return Case((item,))


def _call(fn: Callable, case: Case, invoker: Invoker | None = None) -> tuple[bool, Any, tuple, dict]:
    """Call ``fn`` on a deep copy of the inputs. Returns (returned normally, value or exception,
    the copied args and kwargs as they are after the call). Iterators are consumed and awaitables
    awaited by ``invoker``, so errors raised there count as errors of the call."""
    # Deep-copy inputs so an implementation that mutates them cannot affect the other.
    args, kwargs = _copy_inputs(case)
    try:
        return True, (invoker or _DEFAULT_INVOKER)(fn, args, kwargs), args, kwargs
    except BaseException as exc:  # noqa: BLE001 - Rust panics are BaseExceptions
        if not is_result(exc):
            raise
        return False, exc, args, kwargs


def _copy_inputs(case: Case) -> tuple[tuple, dict]:
    try:
        return copy.deepcopy(case.args), copy.deepcopy(case.kwargs)
    except Exception as exc:  # noqa: BLE001
        raise TypeError(f"cannot copy the input {_trim(repr(case))} ({type(exc).__name__}: {exc}). "
                        "rustparity gives each implementation its own deep copy of every input, "
                        "so inputs must support copy.deepcopy") from exc


def _same(a: Any, b: Any, tol: Tolerance) -> bool | None:
    """True/False if equal within tolerance, None if the values cannot be compared."""
    try:
        return compare(a, b, tol) is None
    except Exception:  # noqa: BLE001
        return None


def _changed(before: tuple[tuple, dict], after: tuple[tuple, dict], tol: Tolerance) -> bool:
    """True if some argument in ``after`` clearly differs from ``before`` (uncomparable ones are ignored)."""
    pairs = list(zip(before[0], after[0])) + [(before[1][k], after[1][k]) for k in before[1]]
    for old, new in pairs:
        if _same(old, new, tol) is False and _same(old, copy.deepcopy(old), tol):
            return True
    return False


def _arg_label(fn: Callable, index: int) -> str:
    try:
        params = [p for p in inspect.signature(fn).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        return f"argument {params[index].name!r}"
    except (TypeError, ValueError, IndexError):
        return f"argument {index + 1}"


def _mutation(ref: Callable, case: Case, ref_after: tuple[tuple, dict], impl_after: tuple[tuple, dict],
              tol: Tolerance) -> tuple[str, str] | None:
    """Describe the first argument that one side changed in place differently from the other, with
    the key under which such mismatches are grouped."""
    (r_args, r_kw), (i_args, i_kw) = ref_after, impl_after
    items = [(i, case.args[i], r_args[i], i_args[i]) for i in range(len(case.args))]
    items += [(k, case.kwargs[k], r_kw[k], i_kw[k]) for k in case.kwargs]
    for key, before, r_after, i_after in items:
        if _same(r_after, i_after, tol) is not False:
            continue  # same state on both sides (or not comparable)
        if not _same(before, copy.deepcopy(before), tol):
            continue  # this type cannot be compared reliably, so a difference means nothing
        label = _arg_label(ref, key) if isinstance(key, int) else f"argument {key!r}"
        r_changed = _same(before, r_after, tol) is False
        i_changed = _same(before, i_after, tol) is False
        states = f"(after the call: ref has {_trim(show(r_after))}, impl has {_trim(show(i_after))})"
        if r_changed and not i_changed:
            return f"ref changed {label} in place, impl left it unchanged {states}", f"mutation|ref|{label}"
        if i_changed and not r_changed:
            return f"impl changed {label} in place, ref left it unchanged {states}", f"mutation|impl|{label}"
        diff = compare(r_after, i_after, tol)
        return (f"both changed {label} in place, but differently {states}",
                f"mutation|both|{label}|{_group_key(diff) if diff else ''}")
    return None


def _name(fn: Callable) -> str:
    mod = getattr(fn, "__module__", None) or ""
    qual = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or show(fn)
    parts = mod.split(".")
    if len(parts) >= 2 and parts[-1] == parts[-2]:  # PyO3 reports e.g. "pkg.pkg"
        parts = parts[:-1]
    mod = ".".join(p for p in parts if p)
    if mod == "builtins":  # PyO3 classes without a module name claim to be builtins
        import builtins
        if getattr(builtins, qual, None) is not fn:
            mod = ""
    name = f"{mod}.{qual}" if mod and not qual.startswith(mod + ".") else qual
    if is_remote(fn) and getattr(fn, "python", None):
        name += f" (in {fn.python})"  # comparing two versions: say which one this is
    return name


def check(
    ref: Callable | str,
    impl: Callable | str,
    inputs: Iterable[Any] | None = None,
    *,
    n: int = 200,
    seed: int = 0,
    rtol: float = 1e-7,
    atol: float = 0.0,
    equal_nan: bool = True,
    strict_types: bool = False,
    exceptions: str = "type",
    exception_map: Mapping[Any, Any] | None = None,
    gen_config: GenConfig | None = None,
    bench: bool = True,
    bench_repeat: int = 5,
    max_reported: int = 5,
    shrink: bool = True,
    check_mutation: bool = True,
    threads: int = 0,
    thread_timeout: float = 60.0,
    log_dir: str | Path | None = None,
    strategies: dict[str, Any] | None = None,
    stub: str | Path | None = None,
    group_mismatches: bool = True,
    run_async: bool | None = None,
    max_items: int = DEFAULT_MAX_ITEMS,
    search_time: float = 0.0,
) -> Report:
    """Compare ``impl`` against the reference ``ref``.

    ref, impl: the functions, or where to load them from: ``"module:function"`` or
        ``"path/to/file.py:function"``, as on the command line.
    inputs: iterable of cases. A ``tuple`` is positional args, a ``Case`` gives
        args + kwargs, anything else is a single argument. If omitted, ``n`` cases
        are generated from ``ref``'s type hints (seeded by ``seed``); when ``ref`` has none,
        ``impl``'s are used, and for compiled functions the hints of a ``.pyi`` stub.
        A Hypothesis strategy is also accepted: ``n`` values are drawn from it.
    exceptions: "type" (same exception class name), "any" (both raise), or
        "message" (same class name and message).
    exception_map: exception classes of ``impl`` that stand for differently named ones of ``ref``,
        e.g. ``{"TomlParsingError": "TOMLDecodeError"}``; a list gives several. Names or classes.
    shrink: reduce each reported failing input to a smaller one that fails the same way.
    check_mutation: also fail when one side changes an argument in place and the other
        does not (or changes it differently).
    threads: if 2 or more, call ``impl`` from that many threads at once on the passing
        cases and check that every result is still the same as a single-threaded call.
    thread_timeout: seconds to wait for the threads before reporting a possible deadlock.
    log_dir: if the check fails, write a JSON log of the failures to this folder, named
        by date and time (e.g. ``2026-12-17_14-03-05_mymod.mean.json``).
    strategies: Hypothesis strategies for some parameters, by name, e.g.
        ``{"text": st.text(alphabet="{}[]0123456789,")}``; the other required parameters are
        generated from their type hints.
    stub: path of a ``.pyi`` file to read the type hints from (by default a stub next to the
        compiled module is found automatically).
    group_mismatches: list value mismatches that differ in the same way (same place in the
        result, same kind of difference) once, with a count of the similar inputs.
    run_async: call both functions inside an asyncio event loop (run in a background thread).
        By default this is on when either is an ``async def`` function. Turn it on for compiled
        async functions that need a running loop when called (pyo3-async-runtimes). Awaitable
        results are awaited either way.
    max_items: a generator or other iterator result is consumed into a list of at most this
        many items, which are compared one by one.
    search_time: after the usual cases, go on trying new inputs until this many seconds have
        passed since the start. Inputs that make the Python code run new lines or branches are
        changed little by little to get further. With ``inputs=``, it starts from those.
    """
    ref, impl = (load_callable(fn) if isinstance(fn, str) else fn for fn in (ref, impl))
    _check_callable(ref, impl)
    search_time = check_seconds(search_time)
    rule = ExceptionRule.of(exceptions, exception_map)
    if threads < 0 or threads == 1:
        raise ValueError("threads must be 0 (off) or at least 2")
    _check_counts(n=n, max_reported=max_reported, bench_repeat=bench_repeat)
    require_stub(stub)
    tol = Tolerance(rtol, atol, equal_nan, strict_types)
    ref, impl = (_with_max_items(fn, max_items) for fn in (ref, impl))
    if run_async is None:
        run_async = wants_async(ref, impl)
    search = Search(search_time, seed, gen_config, (ref, impl)) if search_time else None
    with Invoker(run_async, max_items) as invoker, search.coverage if search else nullcontext():
        return _check(ref, impl, inputs, invoker, tol, n=n, seed=seed, rtol=rtol, atol=atol,
                      equal_nan=equal_nan, strict_types=strict_types, rule=rule,
                      gen_config=gen_config, bench=bench, bench_repeat=bench_repeat,
                      max_reported=max_reported, shrink=shrink, check_mutation=check_mutation,
                      threads=threads, thread_timeout=thread_timeout, log_dir=log_dir,
                      strategies=strategies, stub=stub, group_mismatches=group_mismatches, search=search)


def _check(ref: Callable, impl: Callable, inputs: Iterable[Any] | None, invoker: Invoker, tol: Tolerance, *,
           n: int, seed: int, rtol: float, atol: float, equal_nan: bool, strict_types: bool, rule: ExceptionRule,
           gen_config: GenConfig | None, bench: bool, bench_repeat: int, max_reported: int, shrink: bool,
           check_mutation: bool, threads: int, thread_timeout: float, log_dir: str | Path | None,
           strategies: dict[str, Any] | None, stub: str | Path | None, group_mismatches: bool,
           search: Search | None) -> Report:
    if inputs is not None and strategies:
        raise ValueError("pass either `inputs=` or `strategies=`, not both")
    if isinstance(inputs, (str, bytes, os.PathLike)):
        raise TypeError("`inputs=` got a string or path, which would be split into one case per character; "
                        "pass a list of cases, or rustparity.load_calls(path) to replay recorded calls")
    drawn = inputs is not None and is_strategy(inputs)
    strategy, plan, provided = None, None, None
    if drawn:
        strategy, inputs = inputs, draw(inputs, n, seed)
    if inputs is not None:
        cases = [_to_case(x) for x in inputs]
    else:
        if strategies:
            for name, strat in strategies.items():
                if not is_strategy(strat):
                    raise TypeError(f"strategies[{name!r}] is not a Hypothesis strategy: {strat!r}")
            from hypothesis import strategies as st  # installed: the values above are its strategies
            strategy = st.fixed_dictionaries(dict(strategies))
            provided_rows = draw(strategy, n, seed)
            provided = {name: [row[name] for row in provided_rows] for name in strategies}
        cases, source = _generate_cases(ref, impl, n, seed, gen_config, stub, provided)
        if search:
            plan = _param_plan(source, stub, strategies or ())

    report = Report(_name(ref), _name(impl))
    ok_cases: list[Case] = []
    seen: set[tuple[Any, str]] = set()
    shown_details: dict[tuple[str, str], Mismatch] = {}  # (kind, detail) of reported failures
    shrink_budget = 3 * max_reported

    groups: dict[str, Mismatch] = {}  # group key -> the reported mismatch it is counted under

    supply: Iterable[Case] = cases
    if search:
        supply = chain(cases, search.inputs(_input_maker(search, cases, plan, strategy, drawn, seed)))
    for case in supply:
        if search and not (group_mismatches and _crowded(report)) and search.full(report, max_reported):
            break
        report.n_cases += 1
        if search:
            search.begin()
        r_res, i_res = _call(ref, case, invoker), _call(impl, case, invoker)
        if search:
            search.ran(case, [outcome(r_res[0], r_res[1])], keep=inputs is not None and report.n_cases <= 200)
        mismatch, both_ok = _verdict(ref, case, r_res, i_res, tol, rule, check_mutation)
        if mismatch is None:
            if both_ok:
                if not (search and search.cases) or len(ok_cases) < _FILL_UP:
                    ok_cases.append(case)
            else:
                report.n_both_raised += 1
            continue
        report.n_mismatches += 1
        this = (fingerprint(case), mismatch.kind)
        first_time = this not in seen  # the same input twice is not "another input"
        if len(seen) < max(len(cases), 10_000):  # a search does not repeat inputs, but can find many
            seen.add(this)
        # an entry that is already listed covers it: same kind of value difference, or the same
        # exceptions ("ref raised X, impl raised Y") again. Counted there, even once the list is full.
        owner = None
        if group_mismatches and mismatch.group and mismatch.group in groups:
            owner = groups[mismatch.group]
        elif mismatch.kind != "value":
            owner = _listed(shown_details, mismatch, group_mismatches)
        if owner is not None:
            if first_time:
                owner.similar += 1
            continue
        if not first_time:
            continue
        crowded = None
        if len(report.mismatches) >= max_reported:
            # A deep search makes room for a failure unlike all those listed, in place of one that
            # resembles another: a noisy bug found early would hide the others.
            crowded = _crowded(report) if search and group_mismatches and _is_unlike(report, mismatch) else None
            if crowded is None:
                continue
        group_key_before = mismatch.group
        if search and shrink_budget <= 0 and search.may_shrink():
            shrink_budget = 1
        if shrink and shrink_budget <= 0 and any(m.kind == mismatch.kind for m in report.mismatches):
            continue  # out of shrink budget: don't add long unshrunk inputs of a kind already shown
        if shrink and shrink_budget > 0:
            shrink_budget -= 1
            kind = mismatch.kind

            def fails_like(attr: str, want: str) -> Callable[[Case], bool]:
                def check_case(c: Case) -> bool:
                    m = _judge(ref, impl, c, tol, rule, check_mutation, invoker)[0] or _NONE
                    return m.kind == kind and (not want or getattr(m, attr, "") == want)
                return check_case

            # with grouping, keep the kind of difference too (a length bug must not shrink into an
            # input that shows some other value difference). The text that differs is part of
            # that, and shorter inputs change it (an upper-cased result), so after shrinking as far
            # as it stays the same, go on keeping only the shape of the text change.
            started = time.monotonic()
            small = shrink_case(case, fails_like("group", mismatch.group if group_mismatches else ""))
            if group_mismatches and mismatch.shrink_key and mismatch.shrink_key != mismatch.group:
                small = shrink_case(small, fails_like("shrink_key", mismatch.shrink_key))
            if search:
                search.shrinking += time.monotonic() - started
            if small is not case:
                key = (fingerprint(small), kind)
                if key in seen:  # it shrank to an input already met: count it under that entry if listed
                    twin = next((m for m in report.mismatches if fingerprint(m.case) == key[0] and m.kind == kind), None)
                    if twin is not None:
                        twin.similar += 1
                        if group_mismatches and group_key_before:
                            groups.setdefault(group_key_before, twin)  # don't shrink more of them
                    continue
                seen.add(key)
                shrunk = _judge(ref, impl, small, tol, rule, check_mutation, invoker)[0]
                if shrunk is not None:
                    shrunk.original = case
                    mismatch = shrunk
        if mismatch.kind != "value" and (owner := _listed(shown_details, mismatch, group_mismatches)) is not None:
            owner.similar += 1
            continue
        if crowded and not _is_unlike(report, mismatch):
            continue
        if group_mismatches and mismatch.group:
            if mismatch.group in groups:  # the shrunk input differs like one already listed
                groups[mismatch.group].similar += 1
                if group_key_before:
                    groups.setdefault(group_key_before, groups[mismatch.group])
                continue
            groups[mismatch.group] = mismatch
            if group_key_before and group_key_before != mismatch.group:
                groups.setdefault(group_key_before, mismatch)
        shown_details[(mismatch.kind, mismatch.detail)] = mismatch
        shown_details.setdefault((mismatch.kind, _without_input(mismatch)), mismatch)
        if crowded:
            extra, like = crowded
            report.mismatches = [m for m in report.mismatches if m is not extra]
            like.similar += extra.similar + 1
            for table in (groups, shown_details):
                table.update({key: like for key, m in table.items() if m is extra})  # type: ignore[attr-defined]
        report.mismatches.append(mismatch)

    if search:
        search.report(report)

    remote = [fn.__qualname__ for fn in (ref, impl) if is_remote(fn)]
    if bench and ok_cases and remote:
        report.notes.append(f"timing skipped: {remote[0]} runs in another Python process, so its time would "
                            f"include sending the data there")
    elif bench and ok_cases:
        try:
            invoker.timing = True
            ref_s = _time(ref, ok_cases, bench_repeat, invoker)
            impl_s = _time(impl, ok_cases, bench_repeat, invoker)
        except BaseException as exc:  # noqa: BLE001 - e.g. a function that fails only sometimes
            if not is_result(exc):
                raise
            report.notes.append(f"benchmark skipped: a call raised {type(exc).__name__} during timing "
                                f"({message(exc)}); the function may not be deterministic")
        else:
            report.ref_seconds, report.impl_seconds, report.n_timed = ref_s, impl_s, len(ok_cases)
        finally:
            invoker.timing = False

    if threads and invoker.run_async:
        report.notes.append("thread check skipped: async functions run on one event loop, not from several threads")
    elif threads and is_remote(impl):
        report.notes.append("thread check skipped: the implementation runs in another Python process, "
                            "which takes one call at a time")
    elif threads:
        if ok_cases:
            _thread_check(impl, ok_cases, threads, tol, thread_timeout, max_reported, report, invoker)
        else:
            report.notes.append("thread check skipped: no case returned the same value in both implementations")

    if log_dir is not None and not report.ok:
        generated = inputs is None or drawn
        settings = {"n": n if generated else None, "seed": seed if generated else None,
                    "inputs_given": inputs is not None and not drawn, "inputs_strategy": drawn, "rtol": rtol, "atol": atol, "equal_nan": equal_nan,
                    "strict_types": strict_types, "exceptions": rule.mode, "exception_map": rule.settings(), "check_mutation": check_mutation,
                    "threads": threads, "run_async": invoker.run_async, "group_mismatches": group_mismatches,
                    "strategies": sorted(strategies) if strategies else None,
                    "stub": str(stub) if stub is not None else None,
                    "search_time": search.seconds if search else None}
        try:
            report.log_path = str(_write_log(report, Path(log_dir), settings))
        except OSError as exc:
            report.notes.append(f"could not write the log to {log_dir}: {exc}")
    return report


def _generate_cases(ref: Callable, impl: Callable, n: int, seed: int, config: GenConfig | None,
                    stub: str | Path | None, provided: dict[str, list] | None) -> tuple[list[Case], Callable]:
    """Cases from ``ref``'s type hints; if ``ref`` has none usable, from ``impl``'s (or its stub).
    Also returns the function whose hints were used."""
    try:
        return list(cases_from_signature(ref, n, seed, config, stub=stub, provided=provided)), ref
    except (GenerationError, ValueError) as first:
        # e.g. no hints on ref, or `strategies=` uses impl's parameter names
        # (json.loads(s) vs jiter.from_json(json_data)); required arguments go by position
        if impl is ref or (isinstance(first, ValueError) and not isinstance(first, GenerationError)
                           and "names parameters" not in str(first)):
            raise
        try:
            if says_nothing(impl, _param_plan(impl, stub, provided or ())):
                raise first
            return list(cases_from_signature(impl, n, seed, config, stub=stub, provided=provided)), impl
        except (GenerationError, ValueError) as second:
            if second is first:
                raise
            if "names parameters" in str(first) and "names parameters" in str(second):
                raise ValueError(f"`strategies=` names parameters that neither function has: {first}; "
                                 f"{second}") from None
            raise first from None


# The benchmark and the thread check use the cases asked for. Only if fewer than this many of them
# pass are cases of the deep search added.
_FILL_UP = 20


def _input_maker(search: Search, cases: list[Case], plan: list | None, strategy: Any, drawn: bool,
                 seed: int) -> Callable[[Any], Case | None]:
    """How the deep search gets an input: a change of a kept one, or for None a new one."""
    draws = _draw_forever(strategy, seed) if strategy is not None else None

    def make(entry: Any) -> Case | None:
        if drawn:  # only the strategy knows which inputs are valid
            value = next(draws, None)  # type: ignore[arg-type]
            return None if value is None else _to_case(value[0])
        changed = search.change(entry, plan) if entry is not None else None
        if changed is not None:
            return changed
        if plan is None:  # inputs were given: a change of one of those
            return search.change(Entry(search.rng.choice(cases), {}), None) if cases else None
        if draws is None:
            return search.fresh(plan)
        row = next(draws, None)
        return None if row is None else search.fresh(plan, {name: [value] for name, value in row[0].items()})
    return make


def _draw_forever(strategy: Any, seed: int) -> Iterator[tuple[Any]]:
    """Values of a Hypothesis strategy, each in a 1-tuple; ends if the strategy gives none."""
    for k in count(1):
        try:
            values = draw(strategy, 100, seed + 1_000_003 * k)
        except ValueError:  # nothing got through the strategy's filters this time
            return
        if not values:
            return
        yield from ((v,) for v in values)


def _gil_enabled() -> bool | None:
    probe = getattr(sys, "_is_gil_enabled", None)  # Python 3.13+
    return bool(probe()) if probe is not None else True


def _thread_check(impl: Callable, cases: list[Case], threads: int, tol: Tolerance, timeout: float,
                  max_reported: int, report: Report, invoker: Invoker | None = None) -> None:
    """Call ``impl`` from ``threads`` threads at once and compare each result with a single-threaded call."""
    expected = []
    for case in cases:
        ok, val, _, _ = _call(impl, case, invoker)
        if ok:
            # Keep a snapshot: if impl returns the same shared object every time, comparing that
            # object with itself later would hide every race.
            try:
                val = copy.deepcopy(val)
            except Exception:  # noqa: BLE001 - uncopyable results are compared as they are
                pass
            expected.append((case, val))
    if not expected:
        report.notes.append("thread check skipped: the implementation raised on every case when called again")
        return
    passes = max(1, -(-200 // len(expected)))  # at least ~200 calls per thread
    work = []  # each thread starts at a different case, so different inputs overlap
    for k in range(threads):
        start = k * len(expected) // threads
        work.append((expected[start:] + expected[:start]) * passes)
    failures: list[list[tuple[Case, str]]] = [[] for _ in range(threads)]
    finished = [False] * threads
    barrier = threading.Barrier(threads)

    def run(k: int) -> None:
        try:
            barrier.wait(timeout)
        except threading.BrokenBarrierError:
            return
        for case, want in work[k]:
            # Each call gets its own copy (made here, so memory stays small for large inputs).
            args, kwargs = copy.deepcopy(case.args), copy.deepcopy(case.kwargs)
            try:
                got = (invoker or _DEFAULT_INVOKER)(impl, args, kwargs)
            except BaseException as exc:  # noqa: BLE001 - Rust panics are BaseExceptions
                if not is_result(exc):
                    raise
                failures[k].append((case, f"raised {type(exc).__name__}: {message(exc)} when called from {threads} "
                                          f"threads at once (it returned normally when called alone)"))
                continue
            try:
                diff = compare(want, got, tol)
            except Exception as exc:  # noqa: BLE001
                diff = f"could not compare the results: {type(exc).__name__}: {message(exc)}"
            if diff:
                failures[k].append((case, f"result changed when called from {threads} threads at once: {diff}"))
        finished[k] = True

    # Daemon threads: a deadlocked implementation must not stop Python from exiting.
    pool = [threading.Thread(target=run, args=(k,), daemon=True, name=f"rustparity-{k}") for k in range(threads)]
    deadline = time.monotonic() + timeout
    for t in pool:
        t.start()
    for t in pool:
        t.join(max(0.0, deadline - time.monotonic()))

    report.threads = threads
    report.gil_enabled = _gil_enabled()
    report.thread_calls = sum(len(w) for w in work)
    found = [f for per_thread in failures for f in list(per_thread)]
    report.thread_failures = len(found)
    stuck = finished.count(False)
    if stuck:
        report.thread_failures += 1
        report.notes.append(f"{stuck} of {threads} threads did not finish within {timeout:g} s; the "
                            f"implementation may deadlock when called from several threads")
    seen: set = set()
    for case, detail in found:
        if len(report.thread_mismatches) >= max_reported:
            break
        if fingerprint(case) not in seen:
            seen.add(fingerprint(case))
            report.thread_mismatches.append(Mismatch(case, "thread", detail))


def _write_log(report: Report, folder: Path, settings: dict) -> Path:
    """Write the failures as JSON to ``folder/<date>_<time>_<impl>.json``; never overwrites."""
    from . import __version__

    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    stem = f"{now:%Y-%m-%d_%H-%M-%S}_{re.sub(r'[^A-Za-z0-9._-]+', '_', report.impl_name)[:80]}"
    data = {"time": now.isoformat(timespec="seconds"), "rustparity": __version__,
            "python": platform.python_version(), "platform": platform.platform(),
            "settings": settings, **report.to_dict()}
    text = json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n"
    if any("\ud800" <= ch <= "\udfff" for ch in text):  # lone surrogates can't be written as UTF-8
        text = json.dumps(data, indent=2, default=str) + "\n"
    for i in range(1, 1000):
        path = folder / (f"{stem}.json" if i == 1 else f"{stem}_{i}.json")
        try:
            with open(path, "x", encoding="utf-8") as fh:  # "x": fail instead of overwriting
                fh.write(text)
            return path
        except FileExistsError:
            continue
    raise OSError(f"too many logs named {stem}*.json in {folder}")


def _time(fn: Callable, cases: list[Case], repeat: int, invoker: Invoker | None = None) -> float:
    # Copies are made outside the timed region; best-of-N reduces noise. The invoker consumes
    # iterators (a generator's work happens while it is consumed) and awaits awaitables.
    call = invoker or _DEFAULT_INVOKER
    best = float("inf")
    for _ in range(max(1, repeat)):
        prepared = [(copy.deepcopy(c.args), copy.deepcopy(c.kwargs)) for c in cases]
        t0 = time.perf_counter()
        for args, kwargs in prepared:
            call(fn, args, kwargs)
        best = min(best, time.perf_counter() - t0)
    return best


def assert_parity(ref: Callable, impl: Callable, inputs: Iterable[Any] | None = None, **kwargs: Any) -> Report:
    """pytest-friendly: run :func:`check` and raise AssertionError on mismatch."""
    kwargs.setdefault("bench", False)
    report = check(ref, impl, inputs, **kwargs)
    report.assert_ok()
    return report


def assert_same(ref: Callable, impl: Callable, *args: Any, tolerance: Tolerance | None = None,
                exceptions: str = "type", check_mutation: bool = True,
                exception_map: Mapping[Any, Any] | None = None, **kwargs: Any) -> None:
    """Check one call. Designed for Hypothesis, which then generates and shrinks inputs::

        @given(st.lists(st.floats(allow_nan=False)))
        def test_mean(xs):
            assert_same(mean_py, rust_ext.mean, xs, tolerance=Tolerance(rtol=1e-9))
    """
    _check_callable(ref, impl)
    rule = ExceptionRule.of(exceptions, exception_map)
    with checking:
        mismatch, _ = _judge(ref, impl, Case(args, kwargs), tolerance or Tolerance(), rule, check_mutation)
    if mismatch is not None:
        raise AssertionError(str(mismatch))
