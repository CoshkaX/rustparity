"""0.6.0: recording real calls and replaying them."""

import asyncio
import pickle
import subprocess
import sys
import textwrap
import threading
import warnings

import pytest

from rustparity import check, load_calls, record
from rustparity.cli import main


def test_record_and_replay_round_trip(tmp_path):
    path = tmp_path / "calls" / "f.calls"  # the folder is created

    @record(path)
    def f(xs, *, scale=1):
        xs.append(0)  # changes its argument: the recording keeps the input as it was
        return [x * scale for x in xs]

    assert f([1, 2], scale=3) == [3, 6, 0]
    assert f([5]) == [5, 0]
    assert f.__name__ == "f"
    cases = load_calls(path)
    assert [(c.args, c.kwargs) for c in cases] == [(([1, 2],), {"scale": 3}), (([5],), {})]


def test_calls_that_raise_are_recorded_too(tmp_path):
    @record(tmp_path / "g.calls")
    def g(x):
        raise ValueError(x)

    with pytest.raises(ValueError):
        g(7)
    assert load_calls(tmp_path / "g.calls")[0].args == (7,)


def test_replayed_calls_find_a_difference(tmp_path):
    @record(tmp_path / "mean.calls")
    def mean(xs):
        return sum(xs) / len(xs)

    for xs in ([1.0, 2.0], [3.0], [0.5, 0.25, 4.0]):
        mean(xs)

    def port(xs):
        return sum(xs) / len(xs) if len(xs) < 3 else 0.0

    r = check(mean, port, inputs=load_calls(tmp_path / "mean.calls"), bench=False)
    assert not r.ok and r.n_cases == 3


def test_limit_sample_and_env_switch(tmp_path, monkeypatch):
    @record(tmp_path / "a.calls", limit=3)
    def a(x):
        return x

    for i in range(10):
        a(i)
    assert len(load_calls(tmp_path / "a.calls")) == 3

    @record(tmp_path / "b.calls", sample=0.5, seed=1)
    def b(x):
        return x

    for i in range(200):
        b(i)
    assert 60 < len(load_calls(tmp_path / "b.calls")) < 140

    monkeypatch.setenv("RUSTPARITY_RECORD", "0")

    @record(tmp_path / "c.calls")
    def c(x):
        return x

    assert c(1) == 1 and not (tmp_path / "c.calls").exists()
    with pytest.raises(ValueError):
        record(tmp_path / "d.calls", sample=2)
    with pytest.raises(ValueError):
        record(tmp_path / "d.calls", limit=-1)


def test_unpicklable_arguments_never_break_the_program(tmp_path):
    @record(tmp_path / "u.calls")
    def u(fn, x):
        return fn(x)

    with pytest.warns(RuntimeWarning, match="could not save"):
        assert u(lambda v: v + 1, 1) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # warned only once
        assert u(lambda v: v * 2, 2) == 4
    assert u.rustparity_recorder.failed == 2
    assert u(abs, -3) == 3 and len(load_calls(tmp_path / "u.calls")) == 1


def test_async_functions_are_recorded(tmp_path):
    @record(tmp_path / "async.calls")
    async def double(x):
        return x * 2

    assert asyncio.run(double(4)) == 8
    assert load_calls(tmp_path / "async.calls")[0].args == (4,)


def test_load_options_and_bad_files(tmp_path):
    @record(tmp_path / "r.calls")
    def r(x):
        return x

    for x in [1, 1, 2, 1, 3]:
        r(x)
    path = tmp_path / "r.calls"
    assert [c.args[0] for c in load_calls(path, unique=True)] == [1, 2, 3]
    assert len(load_calls(path, limit=2)) == 2

    data = path.read_bytes()
    (tmp_path / "cut.calls").write_bytes(data[:-3])  # last record cut off mid-write
    with pytest.warns(RuntimeWarning, match="unreadable record"):
        assert len(load_calls(tmp_path / "cut.calls")) == 4

    (tmp_path / "other.pkl").write_bytes(pickle.dumps({"something": "else"}))
    with pytest.raises(ValueError, match="not a rustparity call recording"):
        load_calls(tmp_path / "other.pkl")
    (tmp_path / "junk").write_bytes(b"\x00\x01")
    with pytest.raises(ValueError, match="not a rustparity call recording"):
        load_calls(tmp_path / "junk")
    (tmp_path / "new.calls").write_bytes(b"RUSTPARITY-CALLS\n" + pickle.dumps({"format": "rustparity-calls", "version": 99}))
    with pytest.raises(ValueError, match="newer rustparity"):
        load_calls(tmp_path / "new.calls")


def test_inputs_given_as_a_path_is_an_error(tmp_path):
    with pytest.raises(TypeError, match="load_calls"):
        check(abs, abs, inputs=str(tmp_path / "x.calls"))
    with pytest.raises(TypeError, match="load_calls"):
        check(abs, abs, inputs=tmp_path / "x.calls")


def test_threads_write_whole_records(tmp_path):
    @record(tmp_path / "t.calls", limit=None)
    def t(x):
        return x

    def work(k):
        for i in range(200):
            t((k, i, "x" * 50))

    pool = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for th in pool:
        th.start()
    for th in pool:
        th.join()
    calls = load_calls(tmp_path / "t.calls")
    assert len(calls) == 1600 and len({c.args[0] for c in calls}) == 1600


def test_processes_append_to_the_same_file(tmp_path):
    script = textwrap.dedent(f"""
        import sys
        from rustparity import record
        @record({str(tmp_path / 'p.calls')!r}, limit=None)
        def p(x):
            return x
        for i in range(300):
            p((sys.argv[1], i))
    """)
    procs = [subprocess.Popen([sys.executable, "-c", script, str(k)]) for k in range(4)]
    assert all(proc.wait(60) == 0 for proc in procs)
    calls = load_calls(tmp_path / "p.calls")
    assert len(calls) == 1200 and len({c.args[0] for c in calls}) == 1200


def test_cli_replay(tmp_path, capsys):
    (tmp_path / "ref_rec.py").write_text("def total(xs):\n    return sum(xs)\n")
    (tmp_path / "impl_rec.py").write_text("def total(xs):\n    return sum(xs) if len(xs) < 3 else 0\n")
    try:
        @record(tmp_path / "total.calls")
        def total(xs):
            return sum(xs)

        for xs in ([1], [1, 2], [1], [1, 2, 3]):
            total(xs)
        rc = main([str(tmp_path / "ref_rec.py") + ":total", str(tmp_path / "impl_rec.py") + ":total",
                   "--replay", str(tmp_path / "total.calls"), "--unique", "--no-bench"])
        out = capsys.readouterr().out
        assert rc == 1 and "2/3 cases match" in out
        assert main([str(tmp_path / "ref_rec.py") + ":total", str(tmp_path / "ref_rec.py") + ":total",
                     "--unique"]) == 2
    finally:
        sys.modules.pop("ref_rec", None)
        sys.modules.pop("impl_rec", None)


def test_recording_path_is_fixed_when_decorated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()

    @record("calls/x.calls")
    def f(x):
        return x

    f(1)
    monkeypatch.chdir(tmp_path / "sub")  # a later chdir must not split the recording
    f(2)
    assert len(load_calls(tmp_path / "calls" / "x.calls")) == 2
    assert not (tmp_path / "sub" / "calls").exists()


def test_files_that_are_not_recordings_are_never_unpickled(tmp_path):
    # a pickle that would import a module: rejected by the magic bytes before pickle runs
    (tmp_path / "evil.calls").write_bytes(b"cos\nsystem\n(S'echo hi'\ntR.")
    (tmp_path / "src.py").write_text("class Stack:\n    pass\n")
    for name in ("evil.calls", "src.py"):
        with pytest.raises(ValueError, match="not a rustparity call recording"):
            load_calls(tmp_path / name)
