"""Command line.

    rustparity [check] REF IMPL [options]        compare two functions
    rustparity scan REF_MODULE IMPL_MODULE [...] compare every function the modules share
    rustparity scale REF IMPL [--sizes ...]      find the input size where IMPL starts to win
    rustparity class REF IMPL [...]              compare a class and its port through method calls
    rustparity api REF IMPL [...]                compare the signatures of two modules, classes or functions
    rustparity init PACKAGE                      write a pytest file that compares PACKAGE's compiled code
                                                 with its Python version

REF / IMPL are ``module:function`` or ``path/to/file.py:function``; modules are
``module`` or ``path/to/file.py``. ``check`` is the default, so the 0.x form
``rustparity REF IMPL`` keeps working.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

from ._html import save_html
from ._loading import load_callable
from .remote import RemoteError
from . import __version__
from .generate import GenConfig

COMMANDS = ("check", "scan", "scale", "class", "api", "init")


def load(spec: str) -> Callable:  # kept for backwards compatibility
    try:
        return load_callable(spec)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None


def _common(p: argparse.ArgumentParser, *, cases: bool = True) -> None:
    if cases:
        p.add_argument("-n", type=int, default=200, help="generated cases per function (default 200)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rtol", type=float, default=1e-7)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--strict-types", action="store_true", help="list!=tuple, int!=float, dtypes must match")
    p.add_argument("--format", choices=["text", "markdown", "json"], default="text", help="output format")
    p.add_argument("-o", "--output", help="also write the report to this file (in --format)")
    p.add_argument("--html", metavar="FILE", help="also write the report as an HTML page")
    p.add_argument("--version", action="version", version=f"rustparity {__version__}")


def _exception_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-reported", type=int, default=5, metavar="N",
                   help="list at most N different failures (default 5, for class 10)")
    p.add_argument("--exceptions", choices=["type", "any", "message"], default="type")
    p.add_argument("--exception-map", action="append", metavar="IMPL=REF", default=[],
                   help="IMPL's exception class IMPL stands for REF's class REF, e.g. "
                        "TomlParsingError=TOMLDecodeError (can be repeated)")


def _time_opt(p: argparse.ArgumentParser, more: str = "") -> None:
    p.add_argument("--time", type=float, default=0.0, metavar="SECONDS",
                   help="go on searching for failing inputs until this many seconds have passed, starting "
                        "from inputs that made the Python code run new lines" + more)


def _exception_map(pairs: list[str]) -> dict[str, list[str]] | None:
    out: dict[str, list[str]] = {}
    for pair in pairs:
        impl, eq, ref = pair.partition("=")
        if not (eq and impl.strip() and ref.strip()):
            raise ValueError(f"--exception-map must look like IMPL=REF, got {pair!r}")
        out.setdefault(impl.strip(), []).append(ref.strip())
    return out or None


def _check_opts(p: argparse.ArgumentParser) -> None:
    _exception_opts(p)
    p.add_argument("--no-special-floats", action="store_true", help="do not generate inf/nan/-0.0")
    p.add_argument("--no-bench", action="store_true")
    p.add_argument("--no-shrink", action="store_true", help="report failing inputs as found, without shrinking")
    p.add_argument("--no-mutation-check", action="store_true",
                   help="do not fail when an argument is changed in place differently")
    p.add_argument("--threads", type=int, default=0, metavar="N",
                   help="also call the implementation from N threads at once (N >= 2)")
    p.add_argument("--log-dir", metavar="DIR", help="on failure, write a JSON log named by date and time to DIR")
    p.add_argument("--stub", metavar="FILE.pyi", help="read type hints from this stub file")
    p.add_argument("--no-group", action="store_true",
                   help="list every failing input instead of grouping ones that differ the same way")
    _python_opts(p)


def _python_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ref-python", metavar="PYTHON",
                   help="load REF in this Python interpreter, e.g. the python of a virtual environment "
                        "with another version of the package")
    p.add_argument("--impl-python", metavar="PYTHON", help="load IMPL in this Python interpreter")


def _parser(command: str) -> argparse.ArgumentParser:
    if command == "check":
        p = argparse.ArgumentParser(
            prog="rustparity [check]",
            description="Check a Rust (PyO3) port against its Python reference. "
                        "Other commands: 'rustparity scan -h', 'rustparity scale -h', 'rustparity class -h', "
                        "'rustparity api -h', 'rustparity init -h'.")
        p.add_argument("ref", help="reference implementation, module:function or file.py:function")
        p.add_argument("impl", help="candidate implementation, same format")
        p.add_argument("--replay", metavar="FILE",
                       help="use the calls recorded in FILE (by rustparity.record) as inputs")
        p.add_argument("--unique", action="store_true", help="with --replay: skip repeated calls")
        _common(p)
        _time_opt(p)
        _check_opts(p)
    elif command == "scan":
        p = argparse.ArgumentParser(prog="rustparity scan",
                                    description="Check every public function of REF_MODULE that IMPL_MODULE also has.")
        p.add_argument("ref", help="reference module, e.g. reference.py or mypkg.reference")
        p.add_argument("impl", help="implementation module, e.g. my_ext")
        p.add_argument("--only", help="comma-separated function names to check")
        p.add_argument("--exclude", help="comma-separated function names to skip")
        p.add_argument("--strict", action="store_true",
                       help="also fail when functions are skipped or missing from IMPL_MODULE")
        _common(p)
        _time_opt(p, "; the functions share the time")
        _check_opts(p)
    elif command == "class":
        p = argparse.ArgumentParser(prog="rustparity class",
                                    description="Compare a class and its port through random sequences of "
                                                "method calls on one object of each.")
        p.add_argument("ref", help="reference class, module:Class or file.py:Class")
        p.add_argument("impl", help="implementation class, same format")
        p.add_argument("--steps", type=int, default=20, help="method calls per sequence (default 20)")
        p.add_argument("--methods", help="comma-separated methods to call (default: all shared public methods)")
        p.add_argument("--exclude", help="comma-separated methods not to call")
        p.add_argument("--no-state", action="store_true", help="do not compare the objects' public attributes")
        _exception_opts(p)
        p.set_defaults(max_reported=10)  # as in check_class
        p.add_argument("--no-special-floats", action="store_true", help="do not generate inf/nan/-0.0")
        p.add_argument("--no-bench", action="store_true")
        p.add_argument("--no-shrink", action="store_true", help="report failing sequences as found")
        p.add_argument("--no-mutation-check", action="store_true",
                       help="ignore arguments changed in place by the methods")
        p.add_argument("--stub", metavar="FILE.pyi", help="read type hints from this stub file")
        _common(p)
        _time_opt(p)
    elif command == "api":
        p = argparse.ArgumentParser(prog="rustparity api",
                                    description="Compare the public API (names and signatures) of REF and IMPL "
                                                "without running anything. Exit code 1 when IMPL lacks something "
                                                "or a signature differs.")
        p.add_argument("ref", help="reference module, module:Class or module:function")
        p.add_argument("impl", help="implementation, same format")
        p.add_argument("--stub", metavar="FILE.pyi", help="read signatures that inspect can't from this stub")
        p.add_argument("--format", choices=["text", "markdown", "json"], default="text", help="output format")
        p.add_argument("-o", "--output", help="also write the report to this file (in --format)")
        p.add_argument("--html", metavar="FILE", help="also write the report as an HTML page")
        p.add_argument("--version", action="version", version=f"rustparity {__version__}")
        _python_opts(p)
    elif command == "init":
        p = argparse.ArgumentParser(prog="rustparity init",
                                    description="Find the compiled functions and classes of PACKAGE that also have "
                                                "a Python version, and write a pytest file that compares them.")
        p.add_argument("package", help="an installed package, or the module with the Python originals "
                                       "(also file.py) when IMPL is given")
        p.add_argument("impl", nargs="?", help="the compiled module, when it is not part of PACKAGE")
        p.add_argument("-o", "--output", metavar="FILE",
                       help="the file to write, - for the screen (default: tests/test_parity.py if there is a "
                            "tests folder here, otherwise test_parity.py)")
        p.add_argument("--force", action="store_true", help="replace the file if it exists")
        p.add_argument("--version", action="version", version=f"rustparity {__version__}")
    else:
        p = argparse.ArgumentParser(prog="rustparity scale",
                                    description="Time both implementations across input sizes and find the "
                                                "size where IMPL becomes faster.")
        p.add_argument("ref", help="reference implementation, module:function or file.py:function")
        p.add_argument("impl", help="candidate implementation, same format")
        p.add_argument("--sizes", default="10,100,1000,10000,100000",
                       help="comma-separated input sizes (default 10,100,1000,10000,100000)")
        p.add_argument("--svg", help="write a chart to this .svg file")
        p.add_argument("--min-time", type=float, default=0.05, help="seconds of timing per size and side")
        p.add_argument("--stub", metavar="FILE.pyi", help="read type hints from this stub file")
        _common(p, cases=False)
    return p


def _names(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv.pop(0) if argv and argv[0] in COMMANDS else "check"
    args = _parser(command).parse_args(argv)
    sys.path.insert(0, str(Path.cwd()))

    try:
        if command == "init":
            return _init(args)
        # what the tested code prints must not end up inside a JSON or Markdown report
        with contextlib.redirect_stdout(sys.stderr) if args.format != "text" else contextlib.nullcontext():
            report, ok = _run(command, args)
    except SystemExit as exc:  # its exit code (0!) would pass for "everything matches"
        print(f"error: the code under test called sys.exit({exc.code!r}), so the comparison did not finish",
              file=sys.stderr)
        return 2
    except (ImportError, FileNotFoundError, AttributeError, ValueError, TypeError, RemoteError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - e.g. a SyntaxError in a reference file: exit 2, not 1
        traceback.print_exc()
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    rendered = {"text": lambda: str(report) + "\n", "markdown": report.to_markdown,
                "json": lambda: report.to_json() + "\n"}[args.format]()
    _write_stdout(rendered)
    if args.output:
        try:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(rendered, encoding="utf-8", errors="backslashreplace")
        except OSError as exc:
            print(f"error: cannot write the report to {args.output}: {exc}", file=sys.stderr)
            return 2
    if args.html:
        try:
            save_html(args.html, report)
        except OSError as exc:
            print(f"error: cannot write the HTML report to {args.html}: {exc}", file=sys.stderr)
            return 2
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:  # inside GitHub Actions: add a table to the job summary page
        try:
            with open(summary, "a", encoding="utf-8", errors="backslashreplace") as fh:
                fh.write(report.to_markdown() + "\n")
        except OSError as exc:  # not a parity failure
            print(f"warning: cannot write the job summary to {summary}: {exc}", file=sys.stderr)
    if getattr(args, "failed", False):
        return 2
    return 0 if ok else 1


def _init(args: argparse.Namespace) -> int:
    from ._init import count, find_pairs, pair_of, render, shown_path
    screen = args.output == "-"
    path = Path(args.output) if args.output else Path("tests" if Path("tests").is_dir() else "", "test_parity.py")
    if not screen and path.exists() and not args.force:
        raise ValueError(f"{path} already exists; --force replaces it, -o writes another file")
    pairs, notes = pair_of(args.package, args.impl) if args.impl else find_pairs(args.package)
    command = " ".join(["rustparity init", args.package, *([args.impl] if args.impl else [])])
    text = render(pairs, command, None if screen else path)
    if screen:
        _write_stdout(text)
        return 0
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot write {path}: {exc}") from None
    out = [f"wrote {path}"]
    for pair in pairs:
        ready = [n for n in pair.functions + pair.classes if n not in pair.no_inputs]
        out.append(f"  {pair.impl} vs {pair.ref}: {count(pair)}"
                   + (f" (no inputs yet for {len(pair.no_inputs)} of them, see the file)" if pair.no_inputs else ""))
        if not ready:
            out.append("  nothing is compared until you give inputs there")
    out += [f"  left out: {note}" for note in notes[:10]]
    if len(notes) > 10:
        out.append(f"  ... and {len(notes) - 10} more")
    out.append(f"now run: pytest {shown_path(path)}")
    _write_stdout("\n".join(out) + "\n")
    return 0


def _write_stdout(text: str) -> None:
    """Print the report also where the encoding lacks some of its characters: on Windows, output
    sent to a file or a pipe uses the system code page (cp1254...), which has no emoji."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        text = text.encode(encoding, "backslashreplace").decode(encoding)
    except LookupError:
        pass
    sys.stdout.write(text)


def _run(command: str, args: argparse.Namespace) -> tuple[Any, bool]:
    if command == "api":
        from .api import api_diff
        ref = _other(args.ref_python, args.ref) if args.ref_python else args.ref
        impl = _other(args.impl_python, args.impl) if args.impl_python else args.impl
        report = api_diff(ref, impl, stub=args.stub)
        return report, report.ok

    tol = dict(rtol=args.rtol, atol=args.atol, strict_types=args.strict_types)
    if command == "scale":
        from .scaling import scale
        try:
            sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
        except ValueError:
            raise ValueError(f"--sizes must be comma-separated integers, got {args.sizes!r}") from None
        report = scale(load_callable(args.ref), load_callable(args.impl), sizes, seed=args.seed,
                       min_time=args.min_time, stub=args.stub, **tol)
        if args.svg:
            try:
                Path(args.svg).parent.mkdir(parents=True, exist_ok=True)
                report.save_svg(args.svg)
            except OSError as exc:  # the measurements took a while: still show them
                print(f"error: cannot write the chart to {args.svg}: {exc}", file=sys.stderr)
                args.failed = True
        return report, report.ok

    if command == "class":
        from .classes import check_class
        report = check_class(
            load_callable(args.ref), load_callable(args.impl), n=args.n, steps=args.steps, seed=args.seed,
            methods=_names(args.methods), exclude=_names(args.exclude) or (), compare_state=not args.no_state,
            exceptions=args.exceptions, exception_map=_exception_map(args.exception_map),
            gen_config=GenConfig(special_floats=not args.no_special_floats),
            bench=not args.no_bench, shrink=not args.no_shrink, check_mutation=not args.no_mutation_check,
            stub=args.stub, search_time=args.time, max_reported=args.max_reported, **tol)
        return report, report.ok

    opts = dict(n=args.n, seed=args.seed, exceptions=args.exceptions,
                exception_map=_exception_map(args.exception_map),
                gen_config=GenConfig(special_floats=not args.no_special_floats),
                bench=not args.no_bench, shrink=not args.no_shrink,
                check_mutation=not args.no_mutation_check, threads=args.threads, log_dir=args.log_dir,
                stub=args.stub, group_mismatches=not args.no_group, search_time=args.time,
                max_reported=args.max_reported, **tol)
    if command == "scan":
        from .scan import scan
        ref_mod = _other(args.ref_python, args.ref) if args.ref_python else args.ref
        impl_mod = _other(args.impl_python, args.impl) if args.impl_python else args.impl
        report = scan(ref_mod, impl_mod, only=_names(args.only), exclude=_names(args.exclude) or (), **opts)
        return report, (report.strict_ok if args.strict else report.ok)

    from .runner import check
    if args.unique and not args.replay:
        raise ValueError("--unique only works with --replay")
    inputs = None
    if args.replay:
        from .recording import load_calls
        inputs = load_calls(args.replay, unique=args.unique)
    ref = _other(args.ref_python, args.ref) if args.ref_python else load_callable(args.ref)
    impl = _other(args.impl_python, args.impl) if args.impl_python else load_callable(args.impl)
    report = check(ref, impl, inputs, **opts)
    return report, report.ok


def _other(python: str, spec: str) -> Any:
    from .remote import in_python
    return in_python(python, spec)
