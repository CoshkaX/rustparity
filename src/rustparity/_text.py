"""Values and errors as text for reports. Never raises: the functions under test decide what their
results and exceptions can do, and a repr() or str() that fails must not cost the whole report."""

from __future__ import annotations

import io
import sys
from typing import Any, Callable

_MAX_DIGITS = 100_000  # writing an int in decimal takes quadratic time


def show(value: Any) -> str:
    """repr(value), but for BytesIO and StringIO their contents and position, not their address."""
    if type(value) in (io.BytesIO, io.StringIO):
        if value.closed:
            return f"<closed {type(value).__name__}>"
        at = f" at {value.tell()}" if value.tell() else ""
        return f"{type(value).__name__}({value.getvalue()!r}){at}"
    return _convert(repr, value)


def message(exc: BaseException) -> str:
    """str(exc)"""
    return _convert(str, exc)


def _convert(to_text: Callable[[Any], str], value: Any) -> str:
    try:
        return to_text(value)
    except Exception as exc:  # noqa: BLE001
        error = exc
    if isinstance(error, ValueError) and "integer string conversion" in str(error):
        # Python refuses to write ints of more than 4300 digits, also deep inside other values
        limit = sys.get_int_max_str_digits()
        try:
            sys.set_int_max_str_digits(max(limit, _MAX_DIGITS))
            return to_text(value)
        except Exception:  # noqa: BLE001 - even longer
            if type(value) is int:
                return f"<int of {value.bit_length()} bits, {value % 2**64:#x} in the lowest 64>"
        finally:
            sys.set_int_max_str_digits(limit)
    return f"<{type(value).__name__} whose {to_text.__name__}() raises {type(error).__name__}>"
