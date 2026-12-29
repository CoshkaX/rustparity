"""Call a function and turn its result into a value that can be compared.

* A generator or other iterator is consumed into a list (up to a limit), inside the call, so an
  exception raised while iterating counts as an exception of the call, as it would for a caller
  that loops over the result.
* A coroutine or other awaitable is awaited on an event loop that runs in a background thread,
  so it works the same whether or not the caller is itself inside a running loop (pytest-asyncio).
* With ``run_async=True`` the function itself is called inside that loop, for functions that need
  a running loop at call time (PyO3 functions built with pyo3-async-runtimes).
"""

from __future__ import annotations

import asyncio
import collections.abc
import inspect
import io
import itertools
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from ._errors import UsageError
from ._text import show
from ._worker import Items

DEFAULT_MAX_ITEMS = 100_000

class _Checks:
    """How many checks are running. Their calls are not real ones, so ``record`` leaves them out."""

    running = 0
    lock = threading.Lock()

    def __enter__(self) -> None:
        with self.lock:
            _Checks.running += 1

    def __exit__(self, *exc: Any) -> None:
        with self.lock:
            _Checks.running -= 1


checking = _Checks()


@dataclass
class Iterated:
    """The items an iterator produced (consumed by rustparity), and whether there were more."""

    items: list = field(default_factory=list)
    truncated: bool = False
    source: str = "iterator"  # type name of what produced the items, for messages

    def __repr__(self) -> str:
        more = ", ..." if self.truncated else ""
        inner = show(self.items)[1:-1]
        return f"<{self.source}: [{inner}{more}]>"


def _is_plain_iterator(value: Any) -> bool:
    if not isinstance(value, collections.abc.Iterator):
        return False
    # files are iterators too, but a function that returns one returns the file, not its lines
    return not isinstance(value, io.IOBase)


class Invoker:
    """Calls functions for rustparity; see the module docstring. Close it when done."""

    def __init__(self, run_async: bool = False, max_items: int = DEFAULT_MAX_ITEMS):
        if max_items < 1:
            raise ValueError("max_items must be at least 1")
        self.run_async = run_async
        self.max_items = max_items
        self.timing = False  # the items are not looked at, so don't spend time on copying them
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # -- event loop in a background thread ---------------------------------------------------------
    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                ready = threading.Event()

                def run() -> None:
                    asyncio.set_event_loop(loop)
                    ready.set()
                    loop.run_forever()

                thread = threading.Thread(target=run, name="rustparity-asyncio", daemon=True)
                thread.start()
                ready.wait()
                self._loop, self._thread = loop, thread
            return self._loop

    def _run(self, coro: Any) -> Any:
        loop = self._ensure_loop()
        if threading.current_thread() is self._thread:
            coro.close()
            raise UsageError("rustparity was called from inside a function it is running on its own event "
                               "loop (e.g. assert_same inside an async function under assert_same); waiting "
                               "for itself would never finish. Use check(), which runs its own loop.")

        async def guarded() -> tuple[bool, Any]:
            try:
                return True, await coro
            except (SystemExit, KeyboardInterrupt) as exc:
                return False, exc  # raised inside the loop they would end it, and result() never return

        ok, value = asyncio.run_coroutine_threadsafe(guarded(), loop).result()
        if not ok:
            raise value
        return value

    def close(self) -> None:
        with self._lock:
            loop, thread, self._loop, self._thread = self._loop, self._thread, None, None
        if loop is not None:
            async def shutdown() -> None:
                current = asyncio.current_task()
                tasks = [t for t in asyncio.all_tasks() if t is not current]
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await loop.shutdown_asyncgens()

            try:
                asyncio.run_coroutine_threadsafe(shutdown(), loop).result(timeout=5)
            except Exception:  # noqa: BLE001 - best effort
                pass
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=5)
            if not loop.is_running():
                loop.close()

    def __enter__(self) -> Invoker:
        checking.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        checking.__exit__()
        self.close()

    # -- calling -----------------------------------------------------------------------------------
    def __call__(self, fn: Callable, args: tuple, kwargs: dict) -> Any:
        """Call ``fn(*args, **kwargs)`` and return a comparable result; exceptions propagate."""
        if self.run_async:
            return self._run(self._acall(fn, args, kwargs))
        value = fn(*args, **kwargs)
        if inspect.isawaitable(value) or isinstance(value, collections.abc.AsyncIterator):
            return self._run_value(value)
        return self._finish(value)

    def _run_value(self, value: Any) -> Any:
        try:
            return self._run(self._afinish(value))
        except UsageError:
            close = getattr(value, "close", None)
            if inspect.iscoroutine(value) and close is not None:
                close()
            raise

    def process(self, value: Any) -> Any:
        """Await / consume a value that a function already returned (see the module docstring)."""
        if inspect.isawaitable(value) or isinstance(value, collections.abc.AsyncIterator):
            return self._run_value(value)
        return self._finish(value)

    async def _acall(self, fn: Callable, args: tuple, kwargs: dict) -> Any:
        return await self._afinish(fn(*args, **kwargs))

    async def _afinish(self, value: Any) -> Any:
        if inspect.isawaitable(value):
            value = await value
        if isinstance(value, collections.abc.AsyncIterator):
            items = Items()
            truncated = False
            async for item in value:
                if len(items) == self.max_items:
                    truncated = True
                    break
                items.append(item) if self.timing else items.add(item)
            return Iterated(items.restore(), truncated, type(value).__name__)
        return self._finish(value)

    def _finish(self, value: Any) -> Any:
        if _is_plain_iterator(value):
            some = itertools.islice(value, self.max_items + 1)
            if self.timing:
                items = list(some)
            else:
                kept = Items()
                for item in some:
                    kept.add(item)
                items = kept.restore()
            truncated = len(items) > self.max_items
            return Iterated(items[: self.max_items], truncated, type(value).__name__)
        return value


def wants_async(*fns: Callable) -> bool:
    """True when one of the functions is a coroutine or async generator function."""
    for fn in fns:
        target = getattr(fn, "__func__", fn)
        if inspect.iscoroutinefunction(target) or inspect.isasyncgenfunction(target):
            return True
        call = getattr(type(fn), "__call__", None)  # an object whose __call__ is async
        if call is not None and not inspect.isfunction(fn) and (
                inspect.iscoroutinefunction(call) or inspect.isasyncgenfunction(call)):
            return True
    return False
