"""Command line: ``rustparity REF IMPL [-n 500] [--rtol 1e-6]``.

REF / IMPL are ``module:function`` or ``path/to/file.py:function``.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Callable

from .runner import check


def load(spec: str) -> Callable:
    if ":" not in spec:
        raise SystemExit(f"error: {spec!r} must look like module:function or file.py:function")
    target, attr = spec.rsplit(":", 1)
    if target.endswith(".py"):
        path = Path(target).resolve()
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        if mod_spec is None or mod_spec.loader is None:
            raise SystemExit(f"error: cannot load {path}")
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[path.stem] = module
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    obj = module
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rustparity", description="Check a Rust (PyO3) port against its Python reference.")
    p.add_argument("ref", help="reference implementation, module:function or file.py:function")
    p.add_argument("impl", help="candidate implementation, same format")
    p.add_argument("-n", type=int, default=200, help="number of generated cases (default 200)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rtol", type=float, default=1e-7)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--strict-types", action="store_true", help="list!=tuple, int!=float, dtypes must match")
    p.add_argument("--exceptions", choices=["type", "any", "message"], default="type")
    p.add_argument("--no-special-floats", action="store_true", help="do not generate inf/nan/-0.0")
    p.add_argument("--no-bench", action="store_true")
    args = p.parse_args(argv)

    sys.path.insert(0, str(Path.cwd()))
    from .generate import GenConfig
    cfg = GenConfig(special_floats=not args.no_special_floats)
    report = check(load(args.ref), load(args.impl), n=args.n, seed=args.seed, rtol=args.rtol, atol=args.atol,
                   strict_types=args.strict_types, exceptions=args.exceptions, gen_config=cfg,
                   bench=not args.no_bench)
    print(report)
    return 0 if report.ok else 1
