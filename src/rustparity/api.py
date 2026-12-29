"""Compare the APIs of a module, class or function and its port, without running anything.

    report = api_diff("mypkg.reference", "mypkg_rs")
    print(report)          # missing functions and methods, renamed parameters, other defaults...

Signatures come from ``inspect.signature`` (PyO3 functions have one), or from a ``.pyi`` stub
when that fails. Either side may be loaded in another Python with :func:`rustparity.in_python`,
to compare two releases of one package.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any

from . import _worker
from ._loading import defined_in, load_callable, load_module, split_spec
from ._stubs import StubError, require_stub, stub_params
from .remote import is_remote

_KIND_TEXT = {
    int(inspect.Parameter.POSITIONAL_ONLY): "positional-only",
    int(inspect.Parameter.POSITIONAL_OR_KEYWORD): "positional or keyword",
    int(inspect.Parameter.VAR_POSITIONAL): "*args",
    int(inspect.Parameter.KEYWORD_ONLY): "keyword-only",
    int(inspect.Parameter.VAR_KEYWORD): "**kwargs",
}
_UNKNOWN_DEFAULTS = {"Ellipsis", "...", "<unrepresentable>"}


@dataclass
class ApiEntry:
    name: str  # "parse", "Buffer.read"
    kind: str  # "function" | "class" | "method" | "staticmethod" | "classmethod" | "attribute"
    status: str  # "same" | "different" | "missing" (not in impl) | "extra" (only in impl) | "unknown"
    details: list[str] = field(default_factory=list)


@dataclass
class ApiReport:
    ref_name: str
    impl_name: str
    entries: list[ApiEntry] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok

    @property
    def ok(self) -> bool:
        """Nothing missing from the implementation and no signature differs. Extra names are fine."""
        return not any(e.status in ("different", "missing") for e in self.entries)

    def _count(self, status: str) -> int:
        return sum(e.status == status for e in self.entries)

    def __str__(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [f"[{status}] API of {self.impl_name} vs {self.ref_name}: {self._count('same')} same, "
                 f"{self._count('different')} different, {self._count('missing')} missing, "
                 f"{self._count('extra')} extra" + (f", {self._count('unknown')} unknown"
                                                     if self._count("unknown") else "")]
        for e in self.entries:
            if e.status == "same":
                continue
            head = {"different": "differs", "missing": "missing in impl", "extra": "only in impl",
                    "unknown": "signature unknown"}[e.status]
            lines.append(f"  - {e.name} ({e.kind}): {head}")
            lines.extend(f"      {d}" for d in e.details)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "ref": self.ref_name, "impl": self.impl_name,
                "entries": [{"name": e.name, "kind": e.kind, "status": e.status, "details": e.details}
                            for e in self.entries]}

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        def md(s: str) -> str:
            return s.replace("|", "\\|").replace("\n", " ")

        status = "PASS" if self.ok else "FAIL"
        lines = [f"### API of `{md(self.impl_name)}` vs `{md(self.ref_name)}`: {status}", "",
                 "| name | kind | status | details |", "|---|---|---|---|"]
        for e in self.entries:
            if e.status != "same":
                lines.append(f"| `{md(e.name)}` | {e.kind} | {e.status} | {md('; '.join(e.details))} |")
        lines.append("")
        lines.append(f"{self._count('same')} same, {self._count('different')} different, "
                     f"{self._count('missing')} missing, {self._count('extra')} extra.")
        return "\n".join(lines)


# ---- describing both sides -------------------------------------------------------------------

def _resolve(target: Any) -> Any:
    if isinstance(target, str):
        return load_module(target) if split_spec(target)[1] is None else load_callable(target)
    return target


def _description(obj: Any, stub: Any) -> dict:
    if is_remote(obj):
        desc = getattr(obj, "_desc", None) or getattr(obj, "_rp_desc", None)
        if desc is None:
            raise TypeError(f"cannot describe {obj!r}")
        return desc
    name = getattr(obj, "__name__", None) or repr(obj)
    desc = _worker._describe(obj, name)
    _fill_from_stubs(obj, desc, stub)
    return desc


def _fill_from_stubs(obj: Any, desc: dict, stub: Any) -> None:
    """Signatures inspect could not read (some compiled functions), taken from a .pyi stub."""
    if desc["kind"] in ("function", "class") and desc.get("signature") is None:
        desc["signature"] = _stub_signature(obj, stub, drop_self=False)
    for name, member in (desc.get("members") or {}).items():
        if member.get("signature") is None and member["kind"] != "attribute":
            try:
                child = getattr(obj, name)
            except Exception:  # noqa: BLE001
                continue
            if desc["kind"] == "module":
                _fill_from_stubs(child, member, stub)
            else:
                member["signature"] = _stub_signature(child, stub, drop_self=member["kind"] == "method")


def _stub_signature(obj: Any, stub: Any, *, drop_self: bool) -> list | None:
    try:
        _path, params = stub_params(obj, stub)
    except (StubError, LookupError, TypeError, ValueError, OSError):
        return None
    if params is None:
        return None
    out = [(p.name, int(p.kind), not p.required, None, None) for p in params]
    if drop_self and out and out[0][0] in ("self", "cls"):
        out = out[1:]
    return out


def _params(desc: dict) -> list | None:
    sig = desc.get("signature")
    if sig is None:
        return None
    sig = [tuple(p) for p in sig]
    if desc["kind"] == "method" and sig and sig[0][0] == "self":
        sig = sig[1:]  # Python methods take self explicitly, PyO3 methods as $self
    return sig


# ---- comparing -------------------------------------------------------------------------------

def _compare_params(ref: list, impl: list) -> list[str]:
    """Differences between two parameter lists, as sentences."""
    out: list[str] = []
    var = {int(inspect.Parameter.VAR_POSITIONAL), int(inspect.Parameter.VAR_KEYWORD)}
    keyword_only = int(inspect.Parameter.KEYWORD_ONLY)
    r_pos = [p for p in ref if p[1] not in var and p[1] != keyword_only]
    i_pos = [p for p in impl if p[1] not in var and p[1] != keyword_only]
    r_kw = {p[0]: p for p in ref if p[1] == keyword_only}
    i_kw = {p[0]: p for p in impl if p[1] == keyword_only}
    # positional parameters by position: a rename matters to callers who pass it by name
    for k, (r, i) in enumerate(zip(r_pos, i_pos)):
        if r[0] != i[0]:
            out.append(f"parameter {k + 1}: ref names it `{r[0]}`, impl `{i[0]}`")
        out.extend(_compare_one(r[0] if r[0] == i[0] else f"{r[0]}`/`{i[0]}", r, i))
    for r in r_pos[len(i_pos):]:
        if r[0] not in i_kw:  # keyword-only in impl: said below
            out.append(f"impl has no parameter `{r[0]}` ({_what(r)})")
    for i in i_pos[len(r_pos):]:
        if i[0] not in r_kw:
            out.append(f"impl takes an extra parameter `{i[0]}` ({_what(i)})")
    # keyword-only parameters by name
    i_pos_names = {p[0] for p in i_pos}
    r_pos_names = {p[0] for p in r_pos}
    for name, r in r_kw.items():
        if name in i_kw:
            out.extend(_compare_one(name, r, i_kw[name]))
        elif name not in i_pos_names:
            out.append(f"impl has no parameter `{name}` ({_what(r)})")
        else:
            out.append(f"`{name}`: keyword-only in ref, positional or keyword in impl")
    for name, i in i_kw.items():
        if name not in r_kw:
            if name in r_pos_names:
                out.append(f"`{name}`: positional in ref, keyword-only in impl")
            else:
                out.append(f"impl takes an extra parameter `{name}` ({_what(i)})")
    for kind, label in ((int(inspect.Parameter.VAR_POSITIONAL), "*args"),
                        (int(inspect.Parameter.VAR_KEYWORD), "**kwargs")):
        r_has, i_has = any(p[1] == kind for p in ref), any(p[1] == kind for p in impl)
        if r_has != i_has:
            out.append(f"{label}: {'only in ref' if r_has else 'only in impl'}")
    return out


def _compare_one(label: str, r: tuple, i: tuple) -> list[str]:
    out = []
    if r[1] != i[1]:
        out.append(f"`{label}`: {_KIND_TEXT[r[1]]} in ref, {_KIND_TEXT[i[1]]} in impl")
    if r[2] != i[2]:
        out.append(f"`{label}`: {'optional' if r[2] else 'required'} in ref, "
                   f"{'optional' if i[2] else 'required'} in impl")
    elif r[2] and r[3] is not None and i[3] is not None and _default(r[3]) != _default(i[3]) \
            and r[3] not in _UNKNOWN_DEFAULTS and i[3] not in _UNKNOWN_DEFAULTS:
        out.append(f"`{label}`: default {r[3]} in ref, {i[3]} in impl")
    return out


_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _default(text: str) -> str:
    """A default as written, without memory addresses: a sentinel object (`<_unspecified object at
    0x7f08...>`) is the same default in two processes even though its address differs."""
    return _ADDRESS.sub("", text)


def _what(p: tuple) -> str:
    return f"{_KIND_TEXT[p[1]]}, {'optional' if p[2] else 'required'}"


def _entry(name: str, kind: str, ref: dict, impl: dict) -> ApiEntry:
    r, i = _params(ref), _params(impl)
    if r is None and i is None and kind == "class":
        return ApiEntry(name, kind, "same")  # exception classes and the like: no constructor to read
    if r is None or i is None:
        side = "ref" if r is None else "impl"
        both = r is None and i is None
        return ApiEntry(name, kind, "unknown", [f"no signature for {'either side' if both else side}; "
                                                f"add a .pyi stub (stub=)"])
    details = _compare_params(r, i)
    return ApiEntry(name, kind, "different" if details else "same", details)


def _from_stdlib(module: Any, own: str) -> bool:
    top = str(module or "").split(".")[0]
    # builtins stays: PyO3 classes without a module name claim to be from there
    return top != own and top != "builtins" and top in sys.stdlib_module_names


def _compare_members(prefix: str, ref: dict, impl: dict, entries: list[ApiEntry]) -> None:
    r_members, i_members = ref.get("members") or {}, impl.get("members") or {}
    for name in sorted(set(r_members) | set(i_members)):
        full = f"{prefix}{name}"
        if name not in i_members:
            entries.append(ApiEntry(full, r_members[name]["kind"], "missing"))
        elif name not in r_members:
            entries.append(ApiEntry(full, i_members[name]["kind"], "extra"))
        else:
            r, i = r_members[name], i_members[name]
            _compare_described(full, r, i, entries)


def _compare_described(name: str, r: dict, i: dict, entries: list[ApiEntry]) -> None:
    if r["kind"] == "class" and i["kind"] == "class":
        entries.append(_entry(name, "class", r, i))  # the constructor
        _compare_members(f"{name}.", r, i, entries)
    elif r["kind"] == "attribute" or i["kind"] == "attribute":
        if r["kind"] != i["kind"]:
            entries.append(ApiEntry(name, r["kind"], "different",
                                    [f"a {r['kind']} in ref, a {i['kind']} in impl"]))
        else:
            entries.append(ApiEntry(name, "attribute", "same"))
    else:
        entry = _entry(name, r["kind"], r, i)
        if r["kind"] != i["kind"] and {r["kind"], i["kind"]} != {"function", "method"}:
            entry.status = "different"
            entry.details.insert(0, f"a {r['kind']} in ref, a {i['kind']} in impl")
        entries.append(entry)


def _display(obj: Any, desc: dict) -> str:
    base = desc.get("qualname") if desc["kind"] != "module" else desc.get("module")
    base = base or desc["name"]
    python = getattr(obj, "python", None) or getattr(obj, "_rp_python", None)
    return f"{base} (in {python})" if python else base


def api_diff(ref: Any, impl: Any, *, stub: Any = None) -> ApiReport:
    """Compare the public API of ``ref`` (a module, class or function, or its name such as
    ``"pkg.module"`` or ``"pkg:Class"``) with ``impl``, without calling anything.

    Reports names missing from ``impl`` (a failure), names only ``impl`` has (fine: a port may add
    things), and for names both have: parameters renamed, missing or added, of another kind
    (positional-only, keyword-only), required on one side only, or with other defaults.

    stub: a .pyi file for signatures that can't be read from compiled functions (found next to
        the module otherwise).
    """
    require_stub(stub)
    ref_obj, impl_obj = _resolve(ref), _resolve(impl)
    r, i = _description(ref_obj, stub), _description(impl_obj, stub)
    report = ApiReport(_display(ref_obj, r), _display(impl_obj, i))
    if r["kind"] == "module" or i["kind"] == "module":
        if r["kind"] != i["kind"]:
            raise TypeError(f"compare a module with a module (got a {r['kind']} and a {i['kind']})")
        if str(r.get("file") or "").endswith(".py") and not r.get("exports"):
            # like scan: only what a Python reference module defines, not what it imports
            # (typing.Any, math.exp...). Not for extension modules: PyO3 gives the classes of a
            # submodule such as cramjam.snappy another __module__ than the submodule's name.
            all_names = set(r.get("members") or {})
            r = dict(r, members={k: v for k, v in (r.get("members") or {}).items()
                                 if v.get("module") is None
                                 or defined_in(v.get("module"), str(r.get("module")))})
            # what ref only imports is not compared, so it is not "only in impl" either
            left_out = all_names - set(r["members"])
            i = dict(i, members={k: v for k, v in (i.get("members") or {}).items() if k not in left_out})
        if str(i.get("file") or "").endswith(".py") and not i.get("exports"):
            # and what the port imports from the standard library (typing.Optional) is not an extra
            own = str(i.get("module")).split(".")[0]
            i = dict(i, members={k: v for k, v in (i.get("members") or {}).items()
                                 if k in r["members"] or not _from_stdlib(v.get("module"), own)})
        _compare_members("", r, i, report.entries)
    else:
        _compare_described(r["name"], r, i, report.entries)  # the header names both
    return report
