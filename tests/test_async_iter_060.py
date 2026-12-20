"""0.6.0: generator, iterator and async results."""

import asyncio
import io
import itertools

import pytest

from rustparity import Tolerance, assert_same, check, compare, scale
from rustparity._invoke import Invoker, Iterated, wants_async


def gen_squares(n: int):
    for i in range(abs(n) % 30):
        yield i * i


def list_squares(n: int) -> list[int]:
    return [i * i for i in range(abs(n) % 30)]


# --- iterators ---------------------------------------------------------------------------------

def test_generator_and_list_with_the_same_items_match():
    r = check(gen_squares, list_squares, n=100, bench=False)
    assert r.ok
    assert not check(gen_squares, list_squares, n=100, bench=False, strict_types=True).ok


def test_iterator_items_are_compared_one_by_one():
    def wrong(n: int):
        for i in range(abs(n) % 30):
            yield i * i + (1 if i == 3 else 0)

    r = check(gen_squares, wrong, n=100, bench=False)
    assert not r.ok
    m = r.mismatches[0]
    assert "at $[3]" in m.detail and abs(m.case.args[0]) % 30 >= 4


def test_error_raised_while_iterating_counts_as_an_error_of_the_call():
    def lazy(n: int):  # raises only once iterated, like many generators
        yield 1
        raise ValueError("bad")

    def eager(n: int):
        raise ValueError("bad")

    assert check(lazy, eager, n=20, bench=False).ok  # both raise ValueError
    r = check(gen_squares, lazy, n=20, bench=False)
    assert not r.ok and r.mismatches[0].kind == "raised_only_in_impl"


def test_infinite_iterators_are_capped():
    def count_from(n: int):
        return itertools.count(n)

    def count_from_too(n: int):
        return itertools.count(n)

    def stops(n: int):
        return iter(range(n, n + 50))

    assert check(count_from, count_from_too, n=5, bench=False, max_items=100).ok
    r = check(count_from, stops, inputs=[1], bench=False, max_items=50)
    assert not r.ok and "more than 50 vs 50 items" in r.mismatches[0].detail


def test_files_are_not_consumed():
    assert Invoker()._finish(io.StringIO("a\nb\n")).__class__ is io.StringIO
    assert isinstance(Invoker()._finish(iter([1, 2])), Iterated)


def test_iterated_values_in_compare_and_repr():
    assert compare(Iterated([1.0, 2.0]), [1.0, 2.0 + 1e-12]) is None
    assert compare(Iterated([1]), (1,)) is None
    assert compare(Iterated([1]), [1], Tolerance(strict_types=True)) is not None
    assert compare(Iterated([1]), 5).reason == "iterator vs int"
    assert repr(Iterated([1, 2], True, "generator")) == "<generator: [1, 2, ...]>"


def test_assert_same_and_scale_consume_generators():
    assert_same(gen_squares, list_squares, 7)

    def gen_sum(xs: list[int]):
        yield sum(xs)

    def list_sum(xs: list[int]):
        return [sum(xs)]

    rep = scale(gen_sum, list_sum, [10, 100], min_time=0.001, repeat=1)
    assert all(p.mismatch is None and p.error is None for p in rep.points)


def test_thread_check_with_generators():
    r = check(gen_squares, gen_squares, n=20, bench=False, threads=4)
    assert r.ok and r.thread_calls > 0


# --- async -------------------------------------------------------------------------------------

async def async_double(x: int) -> int:
    await asyncio.sleep(0)
    return x * 2


def sync_double(x: int) -> int:
    return x * 2


async def async_wrong(x: int) -> int:
    return x * 2 + (x == 5)


def test_async_functions_are_awaited():
    assert check(async_double, sync_double, n=50, bench=False).ok
    assert check(sync_double, async_double, n=50, bench=False).ok
    r = check(async_double, async_wrong, inputs=[1, 5, 7], bench=False)
    assert not r.ok and r.mismatches[0].case.args == (5,)


def test_async_inside_a_running_event_loop():
    async def main():  # as in a pytest-asyncio test
        return check(async_double, sync_double, n=20, bench=False)

    assert asyncio.run(main()).ok


def test_run_async_for_functions_that_need_a_running_loop():
    def needs_loop(x: int):  # like a pyo3-async-runtimes function: it needs a running loop
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        loop.call_soon(fut.set_result, x * 2)
        return fut

    r = check(sync_double, needs_loop, n=10, bench=False)
    assert not r.ok and "no running event loop" in r.mismatches[0].detail
    assert check(sync_double, needs_loop, n=10, bench=False, run_async=True).ok


def test_async_generators_and_exceptions():
    async def agen(n: int):
        for i in range(abs(n) % 10):
            yield i

    async def araise(x: int) -> int:
        raise KeyError(x)

    def sraise(x: int) -> int:
        raise KeyError(x)

    assert check(agen, lambda n: list(range(abs(n) % 10)), n=30, bench=False).ok
    assert check(araise, sraise, n=10, bench=False).ok


def test_thread_check_is_skipped_for_async_and_benchmarks_run():
    r = check(async_double, sync_double, n=20, threads=4)
    assert r.ok and r.threads == 0 and any("thread check skipped" in w for w in r.warnings)
    assert r.speedup is not None


def test_wants_async_detection():
    class Awaitable:
        async def __call__(self, x):
            return x

    assert wants_async(async_double) and wants_async(sync_double, Awaitable())
    assert not wants_async(sync_double, gen_squares)


def test_invoker_closes_its_loop():
    inv = Invoker(run_async=True)
    assert inv(async_double, (3,), {}) == 6
    thread = inv._thread
    inv.close()
    assert thread is not None and not thread.is_alive()
    with pytest.raises(ValueError):
        Invoker(max_items=0)


def test_calling_rustparity_from_inside_its_own_loop_is_an_error_not_a_pass():
    from rustparity._errors import UsageError

    async def inner(x):
        return x

    async def outer(x):
        assert_same(inner, inner, x)  # runs on the same shared loop as the outer call
        return x

    with pytest.raises(UsageError, match="own event loop"):
        assert_same(outer, outer, 1)
    # check() runs its own loop, so nesting it inside an async function works
    async def outer_check(x: int) -> int:
        return check(inner, inner, inputs=[x], bench=False).n_cases

    assert check(outer_check, outer_check, inputs=[1], bench=False).ok


def test_generator_and_numpy_array_with_the_same_items_match():
    np = pytest.importorskip("numpy")

    def gen(n: int):
        yield from (float(i) for i in range(abs(n) % 5))

    def arr(n: int):
        return np.arange(abs(n) % 5, dtype=float)

    assert check(gen, arr, n=30, bench=False).ok
    assert not check(gen, arr, n=30, bench=False, strict_types=True).ok
    wrong = lambda n: np.arange(abs(n) % 5, dtype=float) + (abs(n) % 5 == 3)  # noqa: E731
    assert not check(gen, wrong, inputs=[3], bench=False).ok
