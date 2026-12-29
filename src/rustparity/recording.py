"""Record the inputs of real calls, then replay them against a port.

Random inputs find edge cases; recorded inputs show that the port gives the same results on the
data your program actually sees::

    @rustparity.record("calls/parse.calls")      # in the Python program, while it runs as usual
    def parse(text: str) -> dict: ...

    rustparity.check(parse, my_ext.parse, inputs=rustparity.load_calls("calls/parse.calls"))

The file holds pickles. Load only files you recorded yourself: unpickling a file made by someone
else can run arbitrary code.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import os
import pickle
import random
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from ._invoke import checking
from ._text import message
from .generate import Case, fingerprint

try:
    import msvcrt
except ImportError:  # not Windows
    msvcrt = None  # type: ignore[assignment]

_LOCK_AT = 2**31 - 2  # the byte that is locked: far from the header, which readers need

FORMAT = "rustparity-calls"
VERSION = 1
# Files start with these bytes, checked before anything is unpickled: a file that is not a
# recording (or a source file passed by mistake) is rejected without running pickle on it.
MAGIC = b"RUSTPARITY-CALLS\n"


def _recording_enabled() -> bool:
    return os.environ.get("RUSTPARITY_RECORD", "1").strip().lower() not in ("0", "false", "no", "off")


@contextlib.contextmanager
def _exclusive(f: Any) -> Iterator[None]:
    """Keep other processes from appending at the same moment. On Windows appending is a seek to the
    end and then a write, so two processes can overwrite each other; elsewhere it is one step."""
    if msvcrt is None:
        yield
        return
    fd, deadline = f.fileno(), time.monotonic() + 30
    while True:
        os.lseek(fd, _LOCK_AT, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            break
        except OSError:  # another process holds it
            if time.monotonic() > deadline:
                raise
            time.sleep(0.001)
    try:
        yield
    finally:
        os.lseek(fd, _LOCK_AT, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


class _Recorder:
    def __init__(self, path: str | os.PathLike, function: str, limit: int | None, sample: float,
                 seed: int | None):
        if limit is not None and limit < 0:
            raise ValueError("limit must not be negative")
        if not 0.0 <= sample <= 1.0:
            raise ValueError("sample must be between 0 and 1")
        self.path = Path(path).absolute()  # fixed now: a later os.chdir must not move the recording
        self.function = function
        self.limit, self.sample = limit, sample
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.written = 0
        self.failed = 0
        self._warned = False
        self._checked = False  # the file is known to be a recording

    def save(self, args: tuple, kwargs: dict) -> None:
        """Append one call. Never raises: recording must not break the program."""
        try:
            if checking.running or not _recording_enabled():  # replaying calls must not record them again
                return
            with self.lock:
                if self.limit is not None and self.written >= self.limit:
                    return
                if self.sample < 1.0 and self.rng.random() >= self.sample:
                    return
                # pickling now is also the snapshot: the call may change its arguments
                blob = pickle.dumps((args, kwargs), protocol=pickle.HIGHEST_PROTOCOL)
                self._append(blob)
                self.written += 1
        except Exception as exc:  # noqa: BLE001
            self.failed += 1
            if not self._warned:
                self._warned = True
                warnings.warn(f"rustparity.record could not save a call of {self.function} to {self.path} "
                              f"({type(exc).__name__}: {message(exc)}); such calls are skipped", RuntimeWarning, stacklevel=3)

    def _append(self, blob: bytes) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._create()
        elif not self._checked:
            # never add pickles to some other file whose name was given by mistake
            with open(self.path, "rb") as f:
                start = f.read(len(MAGIC))
            if not start:
                with open(self.path, "ab") as f:
                    f.write(self._header())
            elif start != MAGIC:
                raise ValueError("the file exists and is not a rustparity call recording")
        self._checked = True
        # one write per call keeps records from different threads or processes whole
        with open(self.path, "ab") as f, _exclusive(f):
            f.write(blob)
            f.flush()

    def _header(self) -> bytes:
        return MAGIC + pickle.dumps({"format": FORMAT, "version": VERSION, "function": self.function,
                                     "created": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                    protocol=pickle.HIGHEST_PROTOCOL)

    def _create(self) -> None:
        """Create the file with its header in one step, so another process appending at the same
        moment can never put a record before the header."""
        header = self._header()
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(header)
        try:
            os.link(tmp, self.path)  # fails if the file exists: someone else created it first
        except FileExistsError:
            pass
        except OSError:  # no hard links here: exclusive create, then write the header at once
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "wb") as f:
                    f.write(header)
        finally:
            tmp.unlink(missing_ok=True)


def record(path: str | os.PathLike, *, limit: int | None = 10_000, sample: float = 1.0,
           seed: int | None = None) -> Callable[[Callable], Callable]:
    """Decorator that saves the arguments of every call of the function to ``path``.

    The function itself runs exactly as before; arguments are saved before the call (so calls
    that raise are kept too, and later changes to the arguments don't matter). Calls whose
    arguments can't be pickled are skipped with one warning. Calls that rustparity itself makes
    (``check(parse, ...)`` on the decorated function) are not saved.

    limit: stop after this many saved calls in this process (None: no limit).
    sample: save this fraction of the calls, chosen at random (``seed`` makes it repeatable).

    Set the environment variable ``RUSTPARITY_RECORD=0`` to turn recording off without changing
    the code. Replay the calls with :func:`load_calls`.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    if not 0.0 <= sample <= 1.0:
        raise ValueError("sample must be between 0 and 1")

    def decorate(fn: Callable) -> Callable:
        name = f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', getattr(fn, '__name__', repr(fn)))}"
        recorder = _Recorder(path, name, limit, sample, seed)

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                recorder.save(args, kwargs)
                return await fn(*args, **kwargs)
            wrapper: Callable = async_wrapper
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                recorder.save(args, kwargs)
                return fn(*args, **kwargs)
            wrapper = sync_wrapper
        wrapper.rustparity_recorder = recorder  # type: ignore[attr-defined]
        return wrapper

    return decorate


def load_calls(path: str | os.PathLike, *, limit: int | None = None, unique: bool = False) -> list[Case]:
    """The calls recorded in ``path`` by :func:`record`, as Cases for ``check(..., inputs=...)``.

    limit: return at most this many calls. unique: drop repeated calls (same arguments), which
    makes replaying real traffic much faster.

    Only load files you recorded yourself: the file is unpickled, which can run code.
    """
    cases: list[Case] = []
    seen: set = set()
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path} is not a rustparity call recording")
        try:
            header = pickle.load(f)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{path} is not a rustparity call recording ({type(exc).__name__})") from None
        if not (isinstance(header, dict) and header.get("format") == FORMAT):
            raise ValueError(f"{path} is not a rustparity call recording")
        if header.get("version", 0) > VERSION:
            raise ValueError(f"{path} was recorded by a newer rustparity (format version {header['version']})")
        while limit is None or len(cases) < limit:
            try:
                item = pickle.load(f)
            except EOFError:
                break
            except Exception as exc:  # noqa: BLE001 - e.g. the last record was cut off mid-write
                warnings.warn(f"{path}: stopped at an unreadable record ({type(exc).__name__}: {message(exc)}); "
                              f"{len(cases)} calls loaded", RuntimeWarning, stacklevel=2)
                break
            if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], tuple)
                    and isinstance(item[1], dict)):
                raise ValueError(f"{path}: unexpected record {item!r:.80}")
            case = Case(item[0], item[1])
            if unique:
                key = fingerprint(case)
                if key in seen:
                    continue
                seen.add(key)
            cases.append(case)
    return cases
