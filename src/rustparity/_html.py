"""One self-contained HTML page for any number of reports: ``save_html("report.html", scan(...), scale(...))``.

Each kind of report is turned into pages (one per function, chart or API) by a function in ``_PAGES``.
A new kind of report needs one such function; the menu, search, filters and overview come from the pages."""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any, Iterator

_ICONS = {"fail": "✕", "pass": "✓", "skipped": "–"}
_KINDS = {
    "value": "Different result", "exception": "Different exception", "mutation": "Argument changed differently",
    "raised_only_in_ref": "Only the reference raised", "raised_only_in_impl": "Only the implementation raised",
    "compare_error": "Could not compare", "thread": "Wrong when called from several threads",
}


@dataclass
class Page:
    """One entry of the menu. ``facts`` are short (label, value) pairs; ``body`` is HTML."""

    group: str  # heading in the menu
    name: str
    status: str  # "pass" | "fail" | "skipped"
    facts: list[tuple[str, str]] = field(default_factory=list)
    body: str = ""


def _table(head: list[str], rows: list[list[str]]) -> str:
    """A table of plain text cells."""
    def line(tag: str, cells: list[str]) -> str:
        return "<tr>" + "".join(f"<{tag}>{escape(str(c))}</{tag}>" for c in cells) + "</tr>"
    return (f"<div class=wide><table><thead>{line('th', head)}</thead><tbody>"
            f"{''.join(line('td', r) for r in rows)}</tbody></table></div>")


def _pre(text: str, limit: int = 20_000) -> str:
    more = f"\n... and {len(text) - limit:,} more characters" if len(text) > limit else ""
    return f"<pre>{escape(text[:limit] + more)}</pre>"


def _failure(m: Any) -> str:
    out = [f"<section class=failure><h3>{escape(_KINDS.get(m.kind, m.kind))}</h3>",
           f"<h4>Input</h4>{_pre(repr(m.case))}<h4>Difference</h4>{_pre(m.detail)}"]
    if m.similar:
        out.append(f"<p>{m.similar} more failing input{'s' * (m.similar > 1)} with the same kind of difference.</p>")
    if m.original is not None:
        out.append(f"<details><summary>Input before shrinking</summary>{_pre(repr(m.original))}</details>")
    return "".join(out) + "</section>"


def _check(r: Any, group: str = "Comparisons", name: str | None = None) -> Iterator[Page]:
    facts = [("Compared", f"{r.n_cases} {r.unit}"), ("Differ", str(r.n_mismatches))]
    if r.speedup is not None:
        facts.append(("Speedup", f"{r.speedup:.2f}x"))
    if r.warnings:
        facts.append(("Warnings", str(len(r.warnings))))
    notes = [*r.warnings, *filter(None, (r._search_line(), r._thread_line()))]
    body = "".join(f"<p class=note>{escape(n)}</p>" for n in notes)
    body += "".join(map(_failure, [*r.mismatches, *r.thread_mismatches]))
    if r.n_mismatches > len(r.mismatches):
        body += f"<p>{r.n_mismatches} failing {r.unit} in total, {len(r.mismatches)} distinct shown.</p>"
    yield Page(group, name or r.impl_name, "fail" if not r.ok else "pass" if r.n_cases else "skipped", facts, body)


def _scan(r: Any) -> Iterator[Page]:
    group = f"{r.impl_module} vs {r.ref_module}"
    for e in r.entries:
        if e.report is not None:
            yield from _check(e.report, group, e.name)
        else:
            yield Page(group, e.name, "skipped", [], f"<p class=note>{escape(e.skipped or 'not compared')}</p>")
    for name in r.missing_in_impl:
        yield Page(group, name, "skipped", [], "<p class=note>The implementation has no function of this name.</p>")


def _scale(r: Any) -> Iterator[Page]:
    from .scaling import _fmt_time
    points = sorted(r.points, key=lambda p: p.size)
    rows = [[p.size, _fmt_time(p.ref_seconds), _fmt_time(p.impl_seconds),
             "–" if p.speedup is None else f"{p.speedup:.2f}x", p.error or p.mismatch or "match"] for p in points]
    yield Page("Speed by input size", r.impl_name, "pass" if r.ok else "fail", [("Sizes", str(len(points)))],
               f"<p><b>{escape(r.verdict)}</b></p><div class='wide chart'>{r.to_svg()}</div>"
               + _table(["Size", "Reference / call", "Implementation / call", "Speedup", "Results"], rows))


def _api(r: Any) -> Iterator[Page]:
    entries = sorted(r.entries, key=lambda e: e.status == "same")  # differences first
    yield Page("API", r.impl_name, "pass" if r.ok else "fail",
               [(s.capitalize(), str(r._count(s))) for s in ("same", "different", "missing", "extra") if r._count(s)],
               _table(["Name", "Kind", "Status", "Details"], [[e.name, e.kind, e.status, "; ".join(e.details)] for e in entries]))


_PAGES = {"Report": _check, "ScanReport": _scan, "ScalingReport": _scale, "ApiReport": _api}


def render(*reports: Any, title: str = "rustparity report") -> str:
    """The page as a string."""
    from . import __version__
    pages: list[Page] = []
    for r in reports:
        if type(r).__name__ not in _PAGES:
            raise TypeError(f"save_html takes the reports of check, check_class, scan, scale and api_diff, not {r!r}")
        pages += _PAGES[type(r).__name__](r)
    groups = list(dict.fromkeys(p.group for p in pages))
    pages.sort(key=lambda p: (groups.index(p.group), list(_ICONS).index(p.status)))  # failures first
    count = {s: sum(p.status == s for p in pages) for s in _ICONS}
    compared = count["pass"] + count["fail"]
    if count["fail"]:
        state, verdict = "fail", f"{count['fail']} of {compared} {'differs' if count['fail'] == 1 else 'differ'}"
    elif compared:
        state, verdict = "pass", "Everything compared matches"
    else:
        state, verdict = "skipped", "Nothing was compared"
    rest = [f"{count['pass']} match", f"{count['fail']} differ", f"{count['skipped']} not compared"]

    menu, rows, articles, last = [], [], [], None
    for k, p in enumerate(pages):
        if p.group != last:
            menu.append(f"<h2>{escape(p.group)}</h2>")
            last = p.group
        icon, name = f"<i class={p.status}>{_ICONS[p.status]}</i>", escape(p.name)
        link = f"<a href='#p{k}' data-status={p.status} data-name='{escape(p.name.lower())}'>{icon}<span>{name}</span></a>"
        menu.append(link)
        facts = dict(p.facts)
        rows.append(f"<tr data-status={p.status} data-name='{escape(p.name.lower())}'><td>{icon}<a href='#p{k}'>{name}</a></td>"
                    + "".join(f"<td>{escape(facts.get(c, '–'))}</td>" for c in ("Compared", "Differ", "Speedup", "Warnings")) + "</tr>")
        articles.append(f"<article id=p{k}><p class=group>{escape(p.group)}</p><h1>{icon}{name}</h1><dl>"
                        + "".join(f"<div><dt>{escape(a)}</dt><dd>{escape(b)}</dd></div>" for a, b in p.facts)
                        + f"</dl>{p.body or '<p>Every result matched.</p>'}</article>")
    buttons = "".join(f"<button data-show={s}>{label} {n}</button>" for s, label, n in (
        ("all", "All", len(pages)), ("fail", "Differ", count["fail"]), ("pass", "Match", count["pass"]),
        ("skipped", "Not compared", count["skipped"])) if n or s == "all")
    parts = {"TITLE": escape(title), "STATE": state, "ICON": _ICONS[state], "VERDICT": verdict, "COUNTS": " · ".join(rest),
             "MENU": "".join(menu), "BUTTONS": buttons, "ROWS": "".join(rows), "ARTICLES": "".join(articles),
             "VERSION": __version__}
    template = (Path(__file__).parent / "_report.html").read_text(encoding="utf-8")
    head, *chunks = template.split("{{")
    return head + "".join(parts[c.split("}}", 1)[0]] + c.split("}}", 1)[1] for c in chunks)


def save_html(path: Any, *reports: Any, title: str = "rustparity report") -> None:
    """Write one HTML page with any number of reports (of ``check``, ``check_class``, ``scan``,
    ``scale`` and ``api_diff``). It needs no network and no other files."""
    text = render(*reports, title=title)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8", errors="backslashreplace")
