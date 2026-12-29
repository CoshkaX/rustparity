"""Scaling benchmarks: at which input size does the fast implementation start to win?

Per-call cost of a PyO3 function = fixed boundary/conversion overhead + work that
grows with the input. For small inputs the overhead can make the port *slower*
than pure Python; for large inputs it usually wins. :func:`scale` measures both
implementations across input sizes, checks that their results still match at
every size, and estimates the crossover size.
"""

from __future__ import annotations

import copy
import json
import math
import operator
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence
from xml.sax.saxutils import escape

from ._errors import is_result
from ._stubs import require_stub
from ._text import message
from ._invoke import Invoker, wants_async
from .compare import Tolerance, compare
from .generate import Case, GenConfig, GenerationError, case_for_size

_ATTR = {'"': "&quot;"}  # escape() leaves quotes alone; inside an attribute they end it

DEFAULT_SIZES = (10, 100, 1_000, 10_000, 100_000)


@dataclass
class ScalePoint:
    size: int
    ref_seconds: float | None = None  # per call
    impl_seconds: float | None = None  # per call
    mismatch: str | None = None  # results differ at this size
    error: str | None = None  # one side raised; no timing

    @property
    def speedup(self) -> float | None:
        if self.ref_seconds and self.impl_seconds:
            return self.ref_seconds / self.impl_seconds
        return None


@dataclass
class ScalingReport:
    ref_name: str
    impl_name: str
    points: list[ScalePoint] = field(default_factory=list)
    noise: float = 0.05  # speedups within [1/(1+noise), 1+noise] count as "about the same"

    # ---- verdict -------------------------------------------------------------
    def __bool__(self) -> bool:
        """True when everything matched, so `assert report` and `if not report:` work."""
        return self.ok

    @property
    def ok(self) -> bool:
        """True when the results matched (and nothing raised) at every size."""
        return all(p.mismatch is None and p.error is None for p in self.points)

    def _timed(self) -> list[ScalePoint]:
        return sorted((p for p in self.points if p.speedup is not None), key=lambda p: p.size)

    def _side(self, p: ScalePoint) -> int:
        """+1 clearly faster, -1 clearly slower, 0 within the noise band."""
        hi = 1.0 + self.noise
        if p.speedup >= hi:  # type: ignore[operator]
            return 1
        if p.speedup <= 1.0 / hi:  # type: ignore[operator]
            return -1
        return 0

    @property
    def crossover(self) -> tuple[str, float | None]:
        """("always" | "never" | "similar" | "faster_above" | "faster_below" | "unknown", estimated size).

        Points whose speedup is within the noise band are ignored when looking
        for the crossover, so timing jitter around 1.0x doesn't create one.
        """
        pts = self._timed()
        if not pts:
            return "unknown", None
        clear = [(p, self._side(p)) for p in pts if self._side(p) != 0]
        if not clear:
            return "similar", None
        sides = [s for _, s in clear]
        if all(s > 0 for s in sides):
            return "always", None
        if all(s < 0 for s in sides):
            return "never", None
        last = sides[-1]
        j = max(i for i, s in enumerate(sides) if s != last)  # last change of side
        kind = "faster_above" if last > 0 else "faster_below"
        return kind, _interpolate(clear[j][0], clear[j + 1][0])

    @property
    def verdict(self) -> str:
        kind, n = self.crossover
        if kind == "always":
            return "candidate is faster at every measured size"
        if kind == "never":
            return "candidate is not faster at any measured size"
        if kind == "similar":
            return "both run at about the same speed at every measured size"
        if kind == "faster_above":
            return f"candidate is faster from about {_fmt_size(n)} elements up"
        if kind == "faster_below":
            return f"candidate is faster only below about {_fmt_size(n)} elements"
        return "no timing data (every size raised an error)"

    # ---- renderers -----------------------------------------------------------
    def __str__(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [f"[{status}] scaling {self.impl_name} vs {self.ref_name}: {self.verdict}",
                 f"  {'size':>10}  {'ref/call':>11}  {'impl/call':>11}  {'speedup':>8}"]
        for p in sorted(self.points, key=lambda p: p.size):
            if p.error:
                lines.append(f"  {p.size:>10}  error: {p.error}")
                continue
            sp = f"{p.speedup:.2f}x" if p.speedup is not None else "-"
            row = f"  {p.size:>10}  {_fmt_time(p.ref_seconds):>11}  {_fmt_time(p.impl_seconds):>11}  {sp:>8}"
            if p.mismatch:
                row += "  MISMATCH"
            lines.append(row)
        for p in self.points:
            if p.mismatch:
                lines.append(f"  - size {p.size}: {p.mismatch}".replace("\n", "\n    "))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        kind, n = self.crossover
        return {
            "ok": self.ok, "ref": self.ref_name, "impl": self.impl_name,
            "crossover": {"kind": kind, "size": n}, "verdict": self.verdict,
            "points": [{"size": p.size, "ref_seconds": p.ref_seconds, "impl_seconds": p.impl_seconds,
                        "speedup": p.speedup, "mismatch": p.mismatch, "error": p.error}
                       for p in sorted(self.points, key=lambda p: p.size)],
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        icon = "✅" if self.ok else "❌"
        lines = [f"### {icon} Scaling: `{self.impl_name}` vs `{self.ref_name}`", "",
                 f"**{self.verdict}**", "",
                 "| size | ref / call | impl / call | speedup | results |",
                 "|---:|---:|---:|---:|:---|"]
        for p in sorted(self.points, key=lambda p: p.size):
            if p.error:
                lines.append(f"| {p.size} | – | – | – | error: {_md(p.error)} |")
                continue
            sp = f"**{p.speedup:.2f}x**" if p.speedup is not None else "–"
            res = "mismatch" if p.mismatch else "match"
            lines.append(f"| {p.size} | {_fmt_time(p.ref_seconds)} | {_fmt_time(p.impl_seconds)} | {sp} | {res} |")
        return "\n".join(lines) + "\n"

    def to_svg(self, title: str | None = None) -> str:
        return _render_svg(self, title)

    def save_svg(self, path: str, title: str | None = None) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_svg(title))


def _interpolate(a: ScalePoint, b: ScalePoint) -> float:
    """Size where speedup crosses 1.0, interpolating log(speedup) against log(size)."""
    xa, xb = math.log(max(a.size, 1)), math.log(max(b.size, 1))  # size 0 is allowed
    ya, yb = math.log(a.speedup), math.log(b.speedup)  # type: ignore[arg-type]
    if yb == ya:
        return float(b.size)
    x = xa + (0.0 - ya) * (xb - xa) / (yb - ya)
    return math.exp(x)


def _fmt_size(n: float | None) -> str:
    if n is None:
        return "?"
    # two significant digits: 734 -> "730", 12345 -> "12,000"
    digits = max(0, int(math.floor(math.log10(max(n, 1)))) - 1)
    return f"{int(round(n, -digits)):,}"


def _fmt_time(s: float | None) -> str:
    if s is None:
        return "–"
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6)):
        if float(f"{s / scale:.3g}") >= 1:  # 999.9 µs is written 1 ms, not 1e+03 µs
            return f"{s / scale:.3g} {unit}"
    return f"{s / 1e-9:.3g} ns"


def _md(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _per_call(fn: Callable, args: tuple, kwargs: dict, min_time: float, repeat: int,
              call: Callable[[Callable, tuple, dict], Any] | None = None) -> float:
    """Best-of-``repeat`` seconds per call; loop count calibrated so each round takes ~min_time/repeat."""
    target = min_time / max(1, repeat)
    if call is None:
        def call(f: Callable, a: tuple, k: dict) -> Any:
            return f(*a, **k)
    loops = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(loops):
            call(fn, args, kwargs)
        dt = time.perf_counter() - t0
        if dt >= target or loops >= 1_000_000:
            break
        # grow towards the target without overshooting by more than ~2x
        loops = min(1_000_000, max(loops * 2, int(loops * target / max(dt, 1e-9))))
    best = dt / loops
    for _ in range(repeat - 1):
        t0 = time.perf_counter()
        for _ in range(loops):
            call(fn, args, kwargs)
        best = min(best, (time.perf_counter() - t0) / loops)
    return best


def _sized_case(ref: Callable, impl: Callable, size: int, seed: int, cfg: GenConfig,
                stub: str | Path | None) -> Case:
    try:
        return case_for_size(ref, size, seed, cfg, stub=stub)
    except GenerationError as first:
        if impl is ref:
            raise
        try:
            return case_for_size(impl, size, seed, cfg, stub=stub)
        except GenerationError:
            raise first from None


def scale(
    ref: Callable,
    impl: Callable,
    sizes: Sequence[int] = DEFAULT_SIZES,
    *,
    make_input: Callable[[int], Any] | None = None,
    seed: int = 0,
    rtol: float = 1e-7,
    atol: float = 0.0,
    equal_nan: bool = True,
    strict_types: bool = False,
    gen_config: GenConfig | None = None,
    min_time: float = 0.05,
    repeat: int = 5,
    noise: float = 0.05,
    stub: str | Path | None = None,
) -> ScalingReport:
    """Time ``ref`` and ``impl`` at each input size and find where ``impl`` starts to win.

    Inputs: every list/str/bytes/dict/ndarray parameter of ``ref`` gets exactly
    ``size`` elements (other parameters are generated normally). Generated
    values avoid inf/nan and empty-container edge cases unless ``gen_config``
    says otherwise. Speedups within ``noise`` of 1.0x (default 5%) count as
    "about the same" when estimating the crossover. Or pass ``make_input(size)`` returning a tuple of args, a
    ``Case``, or a single argument. Type hints come from ``ref``, else from ``impl``, else from a
    ``.pyi`` stub (found next to the compiled module, or the file given as ``stub``).

    Results are compared at every size; a size where they differ is reported as
    a mismatch (and still timed). The same argument objects are reused across
    timing loops, so a size where either function changes its input in place is
    reported as an error and not timed.
    """
    from .remote import is_remote
    from .runner import _name  # local import avoids a cycle

    if is_remote(ref) or is_remote(impl):
        raise TypeError("scale can't time a function that runs in another Python process (in_python): "
                        "its time would include sending the data there. Run scale in each environment instead.")

    given = list(sizes)
    try:
        # operator.index accepts ints (numpy's too) and rejects 1.5 or "10" instead of truncating them
        sizes = sorted({operator.index(s) for s in given})
    except TypeError:
        raise TypeError(f"sizes must be integers, got {given!r}") from None
    if not sizes or sizes[0] < 0:
        raise ValueError("sizes must be non-negative integers")
    cfg = gen_config or GenConfig(special_floats=False, edge_prob=0.0)
    tol = Tolerance(rtol, atol, equal_nan, strict_types)
    if noise < 0:
        raise ValueError("noise must be >= 0")
    if min_time < 0:
        raise ValueError("min_time must be >= 0")
    from .runner import _check_counts
    _check_counts(repeat=repeat)
    require_stub(stub)
    report = ScalingReport(_name(ref), _name(impl), noise=noise)
    from .runner import _check_callable  # local import avoids a cycle
    _check_callable(ref, impl)
    with Invoker(wants_async(ref, impl)) as invoker:
        _measure(report, ref, impl, sizes, make_input, seed, cfg, stub, tol, min_time, repeat, invoker)
    return report


def _measure(report: ScalingReport, ref: Callable, impl: Callable, sizes: list[int],
             make_input: Callable[[int], Any] | None, seed: int, cfg: GenConfig, stub: str | Path | None,
             tol: Tolerance, min_time: float, repeat: int, invoker: Invoker) -> None:
    from .runner import _changed, _to_case  # local import avoids a cycle

    for size in sizes:
        case: Case = _to_case(make_input(size)) if make_input else _sized_case(ref, impl, size, seed, cfg, stub)
        point = ScalePoint(size)
        report.points.append(point)
        r_args, r_kw = copy.deepcopy(case.args), copy.deepcopy(case.kwargs)
        i_args, i_kw = copy.deepcopy(case.args), copy.deepcopy(case.kwargs)
        r_in = (copy.deepcopy(r_args), copy.deepcopy(r_kw))
        i_in = (copy.deepcopy(i_args), copy.deepcopy(i_kw))
        try:
            r_val = invoker(ref, r_in[0], r_in[1])
        except BaseException as exc:  # noqa: BLE001 - Rust panics are BaseExceptions
            if not is_result(exc):
                raise
            point.error = f"ref raised {type(exc).__name__}: {message(exc)}"
            continue
        try:
            i_val = invoker(impl, i_in[0], i_in[1])
        except BaseException as exc:  # noqa: BLE001
            if not is_result(exc):
                raise
            point.error = f"impl raised {type(exc).__name__}: {message(exc)}"
            continue
        try:
            diff = compare(r_val, i_val, tol)
        except Exception as exc:  # noqa: BLE001
            point.mismatch = f"could not compare the results: {type(exc).__name__}: {message(exc)}"
        else:
            if diff is not None:
                point.mismatch = str(diff)
        changed = [side for side, (args, kw) in (("ref", r_in), ("impl", i_in))
                   if _changed((case.args, case.kwargs), (args, kw), tol)]
        if changed:  # timing reuses the same input, so a function that changes it is timed on other data
            point.error = (f"{' and '.join(changed)} mutated the input in place; scale() reuses inputs "
                           "across timing loops, so timings would be wrong")
            continue
        try:
            invoker.timing = True
            point.ref_seconds = _per_call(ref, r_args, r_kw, min_time, repeat, invoker)
            point.impl_seconds = _per_call(impl, i_args, i_kw, min_time, repeat, invoker)
        except BaseException as exc:  # noqa: BLE001 - e.g. the function mutates its input and fails on reuse
            if not is_result(exc):
                raise
            point.ref_seconds = point.impl_seconds = None
            point.error = (f"raised {type(exc).__name__} while timing ({message(exc)}); functions must not mutate "
                           "their inputs, because scale() reuses them across timing loops")
        finally:
            invoker.timing = False


# ---- SVG chart ----------------------------------------------------------------
# Colors: validated categorical slots 1 (blue) and 2 (orange); light and dark
# variants switch with prefers-color-scheme. Text uses ink tokens, not series colors.

def _render_svg(rep: ScalingReport, title: str | None) -> str:
    W, H = 720, 400
    left, right, top, bottom = 72, 150, 56, 52
    pw, ph = W - left - right, H - top - bottom
    pts = rep._timed()
    title = title or f"{rep.impl_name} vs {rep.ref_name}"

    head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'role="img" aria-label="{escape(title, _ATTR)}: {escape(rep.verdict, _ATTR)}">',
            "<style>"
            ".bg{fill:#ffffff}.ink{fill:#191919}.ink2{fill:#666666}.grid{stroke:#e7e7e7}.axis{stroke:#c2c2c2}"
            ".cross{stroke:#666666}"
            ".ref-line{stroke:#257de0;fill:none}.impl-line{stroke:#f47230;fill:none}"
            ".ref-dot{fill:#257de0;stroke:#ffffff}.impl-dot{fill:#f47230;stroke:#ffffff}"
            ".ref-key{fill:#257de0}.impl-key{fill:#f47230}"
            "@media (prefers-color-scheme: dark){.bg{fill:#191919}.ink{fill:#efefef}.ink2{fill:#9c9c9c}"
            ".grid{stroke:#303030}.axis{stroke:#474747}.cross{stroke:#9c9c9c}"
            ".ref-line{stroke:#338ced}.impl-line{stroke:#e76624}"
            ".ref-dot{fill:#338ced;stroke:#191919}.impl-dot{fill:#e76624;stroke:#191919}"
            ".ref-key{fill:#338ced}.impl-key{fill:#e76624}}"
            "text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}"
            "</style>",
            f'<rect class="bg" width="{W}" height="{H}"/>',
            f'<text class="ink" x="{left}" y="24" font-size="15" font-weight="600">{escape(_clip(title, 70))}</text>',
            f'<text class="ink2" x="{left}" y="42" font-size="12">Time per call (log scale). {escape(rep.verdict)}.</text>']
    if len(pts) < 1:
        return "\n".join(head + [f'<text class="ink2" x="{left}" y="{top + ph / 2}" font-size="13">'
                                 "No timing data.</text>", "</svg>"])

    xs = [p.size for p in pts]
    ys = [v for p in pts for v in (p.ref_seconds, p.impl_seconds)]
    x0, x1 = math.log10(max(min(xs), 1)), math.log10(max(max(xs), 1))
    if x1 - x0 < 1e-9:
        x0, x1 = x0 - 0.5, x1 + 0.5
    y0 = math.floor(math.log10(min(ys)))
    y1 = math.ceil(math.log10(max(ys)))
    if y1 == y0:
        y1 += 1

    def X(n: float) -> float:
        return left + (math.log10(max(n, 1)) - x0) / (x1 - x0) * pw

    def Y(s: float) -> float:
        return top + ph - (math.log10(s) - y0) / (y1 - y0) * ph

    out = list(head)
    for d in range(y0, y1 + 1):  # horizontal gridlines at each decade
        y = Y(10.0 ** d)
        out.append(f'<line class="grid" x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke-width="1"/>')
        out.append(f'<text class="ink2" x="{left - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end">'
                   f"{escape(_fmt_time(10.0 ** d))}</text>")
    out.append(f'<line class="axis" x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" stroke-width="1"/>')
    for n in xs:  # x ticks at the measured sizes
        out.append(f'<text class="ink2" x="{X(n):.1f}" y="{top + ph + 18}" font-size="11" text-anchor="middle">'
                   f"{n:,}</text>")
    out.append(f'<text class="ink2" x="{left + pw / 2}" y="{H - 12}" font-size="12" text-anchor="middle">'
               "input size (elements)</text>")

    kind, cn = rep.crossover
    if kind in ("faster_above", "faster_below") and cn is not None:
        cx = X(cn)
        out.append(f'<line class="cross" x1="{cx:.1f}" x2="{cx:.1f}" y1="{top}" y2="{top + ph}" '
                   'stroke-width="1" stroke-dasharray="4 4"/>')
        out.append(f'<text class="ink2" x="{cx + 6:.1f}" y="{top + 12}" font-size="11">'
                   f"crossover ≈ {escape(_fmt_size(cn))}</text>")

    ends = []
    for cls, attr, label in (("ref", "ref_seconds", rep.ref_name), ("impl", "impl_seconds", rep.impl_name)):
        coords = [(X(p.size), Y(getattr(p, attr)), p) for p in pts]
        path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(coords))
        out.append(f'<path class="{cls}-line" d="{path}" fill="none" stroke-width="2" stroke-linejoin="round"/>')
        for x, y, p in coords:
            tip = f"{label} @ {p.size:,}: {_fmt_time(getattr(p, attr))}/call"
            if cls == "impl" and p.speedup is not None:
                tip += f" ({p.speedup:.2f}x)"
            out.append(f'<circle class="{cls}-dot" cx="{x:.1f}" cy="{y:.1f}" r="5" stroke-width="2">'
                       f"<title>{escape(tip)}</title></circle>")
        ends.append([coords[-1][1], cls, label])
    # direct labels at line ends, nudged apart so they never overlap
    ends.sort()
    if len(ends) == 2 and ends[1][0] - ends[0][0] < 16:
        mid = (ends[0][0] + ends[1][0]) / 2
        ends[0][0], ends[1][0] = mid - 8, mid + 8
    for y, cls, label in ends:
        out.append(f'<text class="ink" x="{left + pw + 10}" y="{y + 4:.1f}" font-size="12">'
                   f'<tspan class="{cls}-key">●</tspan> {escape(_clip(label, 18))}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"
