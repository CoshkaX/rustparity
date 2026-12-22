"""Which exceptions raised by a checked function count as a result (and not as a reason to stop)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class ExceptionRule:
    """When two raised exceptions count as the same: ``mode`` is check()'s ``exceptions``, and
    ``names`` its ``exception_map`` (implementation's class name -> reference names it stands for)."""

    mode: str = "type"
    names: dict[str, frozenset[str]] = field(default_factory=dict)

    @classmethod
    def of(cls, mode: str, exception_map: Mapping[Any, Any] | None) -> ExceptionRule:
        if mode not in ("type", "any", "message"):
            raise ValueError("exceptions must be 'type', 'any' or 'message'")
        if exception_map is None:
            return cls(mode)
        if not isinstance(exception_map, Mapping):
            raise TypeError("exception_map must be a dict of the implementation's exception names to the "
                            f"reference's, e.g. {{'TomlParsingError': 'TOMLDecodeError'}} (got {exception_map!r})")
        return cls(mode, {_class_name(impl): frozenset(map(_class_name, _several(ref)))
                          for impl, ref in exception_map.items()})

    def same_class(self, ref: BaseException, impl: BaseException) -> bool:
        r, i = type(ref).__name__, type(impl).__name__
        return r == i or r in self.names.get(i, ())

    def settings(self) -> dict[str, list[str]] | None:
        """The map as it goes into the JSON log."""
        return {impl: sorted(refs) for impl, refs in self.names.items()} or None


def _several(value: Any) -> Any:
    return value if isinstance(value, (list, tuple, set, frozenset)) else (value,)


def _class_name(value: Any) -> str:
    """The class name of an exception given as a class or by name, with or without its module."""
    if isinstance(value, type) and issubclass(value, BaseException):
        return value.__name__
    if isinstance(value, str) and value.strip():
        return value.strip().rsplit(".", 1)[-1]
    raise TypeError(f"exception_map takes exception classes or their names, not {value!r}")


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
