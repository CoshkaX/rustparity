"""Which exceptions raised by a checked function count as a result (and not as a reason to stop)."""

from __future__ import annotations


class UsageError(RuntimeError):
    """rustparity used in a way that cannot work. Never counted as a result of the checked function,
    so it stops the run instead of being compared (and maybe matched) like an ordinary error."""


def is_result(exc: BaseException) -> bool:
    """True for ordinary exceptions and for Rust panics.

    PyO3 turns a Rust panic into ``pyo3_runtime.PanicException``, which derives from
    ``BaseException`` (not ``Exception``), so ``except Exception`` would let it crash the
    whole run. KeyboardInterrupt, SystemExit and other BaseExceptions still propagate.
    """
    if isinstance(exc, UsageError):
        return False
    return isinstance(exc, Exception) or type(exc).__name__ == "PanicException"
