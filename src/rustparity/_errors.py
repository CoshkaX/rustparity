"""Which exceptions raised by a checked function count as a result (and not as a reason to stop)."""

from __future__ import annotations


def is_result(exc: BaseException) -> bool:
    """True for ordinary exceptions and for Rust panics.

    PyO3 turns a Rust panic into ``pyo3_runtime.PanicException``, which derives from
    ``BaseException`` (not ``Exception``), so ``except Exception`` would let it crash the
    whole run. KeyboardInterrupt, SystemExit and other BaseExceptions still propagate.
    """
    return isinstance(exc, Exception) or type(exc).__name__ == "PanicException"
