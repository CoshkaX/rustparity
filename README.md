# rustparity

[![PyPI](https://img.shields.io/pypi/v/rustparity.svg)](https://pypi.org/project/rustparity/)
[![CI](https://github.com/CoshkaX/rustparity/actions/workflows/ci.yml/badge.svg)](https://github.com/CoshkaX/rustparity/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

**Prove your Rust (PyO3) port behaves like the Python original, and measure the speedup, in one call.**

You rewrote a hot Python function in Rust with PyO3 / maturin. Before you ship it, you need to know two things:

1. Does it return the same results for every input, including the empty list, `-0.0`, `NaN`, `inf`, and non-ASCII strings?
2. How much faster is it, really?

Most teams answer this with one-off scripts. `rustparity` packages that workflow: it generates inputs from your type hints, runs both implementations side by side, compares results with ML-aware tolerances, and reports the first divergence plus a timing table.

```python
import rustparity
import reference      # pure-Python originals
import rp_example     # your PyO3 module

print(rustparity.check(reference.softmax, rp_example.softmax, n=1000, rtol=1e-9))
print(rustparity.check(reference.mean, rp_example.mean, n=1000, rtol=1e-9))
```

Real output from [`examples/rust_example`](examples/rust_example):

```
[PASS] rp_example.softmax vs reference.softmax: 1000/1000 cases match
  time over 1000 cases: ref 1.912 ms, impl 0.726 ms -> 2.63x

[FAIL] rp_example.mean vs reference.mean: 797/1000 cases match
  time over 797 cases: ref 0.172 ms, impl 0.444 ms -> 0.39x
  - input ([],)
      raised_only_in_ref: ZeroDivisionError: division by zero
  (203 failing cases in total, 1 distinct shown)
```

This output shows two things that are easy to miss:

- **A behavior change.** The Rust `mean` returns `NaN` for an empty list, while Python raises.
- **A slowdown.** The Rust `mean` is *slower* than Python's built-in `sum`, because converting `list[float]` to `Vec<f64>` costs more than the arithmetic saves. The port is only worth it for heavier functions like `softmax`.

## Install

```bash
pip install rustparity
```

The only runtime dependency is `numpy`.

## Start in one command

If your package ships both versions (a Python fallback next to the compiled module), its name is enough:

```console
$ rustparity init jellyfish
wrote test_parity.py
  jellyfish._rustyfish vs jellyfish._jellyfish: 10 functions
now run: pytest test_parity.py
```

`init` pairs the functions and classes of every compiled module with the Python code that defines the same names, and writes a pytest file you can edit. Python functions that only call the compiled ones are left out, and functions for which no input can be generated get a commented line where you fill some in. Nothing is called while it looks. If the originals live somewhere else, name both sides: `rustparity init reference.py my_ext`.

## What it compares

| Type | How |
|---|---|
| `int` | exact |
| `float`, `complex` | `\|a - e\| <= atol + rtol·\|e\|`, NaN==NaN (configurable), signed infinities; `-0.0` equals `0.0` (not with `strict_types=True`) |
| `bool` | exact, never equal to `int`, also as a set element, dict key or array dtype |
| `list` / `tuple` / `dict` / `set`, `deque`, `array.array`, `collections` containers | recursive; `list` and `tuple` count as the same unless `strict_types=True`. Set elements and NaN dict keys are paired one-to-one with the same rules |
| `numpy.ndarray`, numpy scalars | shape, then `isclose` elementwise; reports the first bad index |
| `torch.Tensor`, JAX arrays, CuPy arrays | converted to numpy (torch/jax/cupy are never imported by rustparity) |
| `pandas` / `polars` `DataFrame` and `Series`, Arrow tables and arrays | column names, then column-by-column (the index is not compared) |
| `xarray` `DataArray` and `Dataset` | dimensions, coordinates and values, like `equals()` but with the tolerances; with `strict_types=True` also names and attributes, like `identical()`. A port may return a plain array in place of a `DataArray` (not with `strict_types=True`) |
| dataclasses, and objects whose class has no `__eq__` of its own | field by field, with the same tolerance and NaN rules (cycles are compared once) |
| a port's own class (e.g. a `#[pyclass]`) in place of the reference's `NamedTuple`, dataclass or class of the same name | field by field when `==` says they differ (`#[pyo3(get)]` fields, slots and instance attributes); not with `strict_types=True` |
| generators and other iterators | a returned iterator is consumed into a list (at most `max_items`, default 100,000) inside the call, so an error raised while iterating counts as an error of the call; an iterator and a list with the same items match unless `strict_types=True`. Iterators nested inside other results are not consumed |
| `async def` functions, awaitables, async generators | awaited on an event loop in a background thread (works inside pytest-asyncio too); pass `run_async=True` for compiled async functions that need a running loop when called (pyo3-async-runtimes) |
| exceptions | same class name (`"type"`), both raise (`"any"`), or class + message (`"message"`). When the port names its errors differently, `exception_map={"TomlParsingError": "TOMLDecodeError"}` says which of its classes stands for which of the reference's (a list for several; CLI: `--exception-map TomlParsingError=TOMLDecodeError`). A Rust panic counts as an exception named `PanicException` |

Differences come with a path such as `$['scores'][3]` or `$[1, 2]`, so you can see where the results diverged.

## Input generation

When you don't pass `inputs=`, `rustparity` reads the reference function's type hints (or, if it has none, the implementation's) and generates `n` deterministic cases (set the seed with `seed=`). Required keyword-only parameters (`def f(x, *, k)`) are generated too and passed by keyword. Edge cases are mixed in on purpose: `0`, `±1`, the integer range limits, empty containers, `inf`, `-inf`, `nan`, `-0.0`, and subnormal floats. Strings include Turkish characters, emoji, tabs, and newlines.

Supported hints: `int`, `float`, `complex`, `bool`, `str`, `bytes`, `None`, `datetime.date` / `datetime` / `time` / `timedelta` (naive, across the whole range, with leap days and the min/max values as edge cases), `Optional`/`Union`, `Literal`, `list[T]`, `tuple[...]`, `dict[K, V]`, `set[T]`, `frozenset[T]`, dataclasses, `NamedTuple` and `TypedDict` (built from their field types; a class may contain itself), `Enum` / `IntEnum` / `Flag` members, `Decimal`, `Fraction`, `UUID`, `pathlib` paths, `ipaddress` addresses, networks and interfaces, `deque`, `Counter`, `OrderedDict`, `defaultdict`, `range`, `slice`, `io.BytesIO` / `StringIO` (also for `BinaryIO` / `TextIO`), `NewType`, `type X = ...`, type variables with constraints or a bound (`AnyStr`), `np.ndarray`, `npt.NDArray[np.int32]` (and other numeric and bool dtypes), shape hints such as `np.ndarray[tuple[int, int], np.dtype[np.float64]]` (2-D), and numpy scalars such as `np.float32`. Abstract types common in stubs are generated as their concrete counterpart: `Sequence[T]` and `Iterable[T]` as lists, `Mapping[K, V]` as dicts, `AbstractSet[T]` as sets. A generated `Path` is always a relative path below a folder that does not exist, because the function under test may write to or delete what it is given.

### Type hints from `.pyi` stubs

Compiled functions carry no annotations, but most PyO3 packages ship a stub file. rustparity reads it, so you don't need a typed Python reference or a wrapper:

```python
# my_ext.pyi, installed by maturin as my_ext/__init__.pyi
def tokenize(text: str, *, lowercase: bool = False) -> list[str]: ...
```

```python
rustparity.check(legacy.tokenize, my_ext.tokenize)  # legacy.tokenize has no hints: the stub's are used
```

Stubs are looked up next to the compiled module (`_core.pyi` for `_core.cpython-312-...so`, or the package's `__init__.pyi`) and in `<package>-stubs` folders. Pass `stub="path/to/file.pyi"` (CLI: `--stub`) to use another one. The stub is parsed, not run; only its imports and annotations are evaluated. If its required parameters don't match the function's, rustparity says so instead of guessing.

You can tune generation, for example to match a Rust `i32` argument:

```python
from rustparity import GenConfig
rustparity.check(ref, impl, gen_config=GenConfig(int_range=(-2**31, 2**31 - 1), special_floats=False))
```

To supply your own cases, pass `inputs=`. Each item can be a tuple (positional args), a `Case(args, kwargs)`, or a single value:

```python
from rustparity import Case
rustparity.check(ref, impl, inputs=[([1.0, 2.0],), Case(([3.0],), {"ddof": 1})])
```

When random values of the right type are not enough (a parser fed random strings mostly sees invalid input), give a [Hypothesis](https://hypothesis.readthedocs.io) strategy for the parameters that need it. The others are still generated from their type hints, and the same `seed` gives the same cases:

```python
from hypothesis import strategies as st
json_text = st.recursive(st.none() | st.integers() | st.text(), lambda c: st.lists(c) | st.dictionaries(st.text(), c)).map(json.dumps)
rustparity.check(json.loads, my_ext.loads, strategies={"s": json_text})
rustparity.check(ref, impl, inputs=st.tuples(st.integers(), st.text()))  # or one strategy for all arguments
```

Inputs are deep-copied before each call, so an implementation that mutates its arguments can't affect the other one. Changing an argument in place is still compared, though: see [In-place changes](#in-place-changes).

If a run compares nothing, the report says so with a `WARNING`: for example when no cases ran, or when every case raised the same exception in both implementations (usually a sign that the inputs don't fit the function).

## Deep search

200 random inputs rarely reach the branch behind `if len(xs) > 40 and xs[0] == 7`. With a time limit, rustparity goes on after the usual cases and looks for such inputs until the time is up:

```bash
rustparity reference.py:parse my_ext:parse --time 60
```

```python
rustparity.check(reference.parse, my_ext.parse, search_time=60)
```

It watches which lines and branches of the Python code run. An input that reaches a new one is kept and changed a little, again and again, and the numbers and strings that the Python code mentions are tried too, so each step gets further into the code. When there is no Python code to watch (both sides are compiled), inputs that give a new kind of result are kept instead.

- `scan --time 60` shares the time between the functions; `check_class(..., search_time=60)` searches for call sequences; `pytest --rustparity-time 60` gives every parity test that long.
- With `inputs=` (or `--replay`), the search starts from your inputs. Values that come from a Hypothesis strategy are always drawn from it, never changed.
- It ends early when the report is full (`max_reported` failures of different kinds) or no new inputs are left. A single call is never interrupted, so a slow function can take longer.
- If compiled code brings the whole process down (a segfault, an abort), run it in a process of its own: `--impl-python python` reports the crash together with its input.
- To compare two versions of a file that each have their own `helper.py` (`old/mod.py` and `new/mod.py`), add `--impl-python python` too. Python loads only one `helper` per process, so without it this is an error.
- The usual cases stay the same for a `seed`. How far the search gets depends on the speed of the machine, so keep the input it reports, for example as a test with `inputs=[...]`.

## Shrinking

A failing input found among random cases is often long and noisy. rustparity automatically shrinks each reported failure to a smaller input that fails *the same way*: it drops list and set elements, moves numbers toward zero, removes dict keys, and simplifies dataclass fields.

```
[FAIL] my_ext.total vs reference.total: 56/200 cases match
  - input ([-1],)  (shrunk from ([2147483647, 1416707424, -1549307622, 0, 1727289611, 987119867, 790204970...)
      value: at $: integer mismatch
      expected: -1
      actual:   1
```

Pass `shrink=False` to turn this off.

Failures that differ in the same way are listed once. Two failures count as the same when the difference is at the same place in the result (list indexes and dict keys ignored) and has the same reason (numbers ignored); for text results, the change itself must match too (an extra final newline is one kind, a missing `<em>` another). So a port that turns every `NaN` into `None` gives one entry instead of five:

```
[FAIL] my_ext.clean vs reference.clean: 174/200 cases match
  - input ([nan],)  (shrunk from ([nan, 836468.6635702637, 935599.9898403429, 783321.319641365, -721452.589603...)
      value: at $[0]: float vs NoneType not equal
      expected: nan
      actual:   None
      (+25 more failing inputs with the same kind of difference)
  (26 failing cases in total, 1 distinct shown)
```

Pass `group_mismatches=False` (CLI: `--no-group`) to list each failing input separately.

## In-place changes

A Python function that sorts or edits a list in place, ported to Rust with a `Vec<T>` argument, returns the same value but no longer changes the caller's list, because PyO3 gives Rust a copy. Code that relied on the in-place change breaks silently. rustparity compares every argument after the call and reports it:

```
[FAIL] my_ext.normalize vs reference.normalize: 53/200 cases match
  - input ([0, -1],)  (shrunk from ([2147483647, 1416707424, -1549307622, 0, 1727289611, 987119867, 790204970, -...)
      mutation: ref changed argument 'xs' in place, impl left it unchanged (after the call: ref has [-1, 0], impl has [0, -1])
```

It also catches the opposite case (the Rust side writes into a numpy array that Python left alone) and both sides changing an argument differently. Arguments that can't be compared reliably, such as objects without `__eq__`, are skipped. Turn it off with `check_mutation=False` or `--no-mutation-check`.

## Thread safety

```python
rustparity.check(reference.softmax, rp_example.softmax, threads=8)
```

With `threads=N`, after the normal comparison rustparity calls the implementation from N threads at once on the cases that passed, and checks that every result is still the same as a single-threaded call. It catches shared state such as a global buffer or cache, exceptions that only happen under concurrency, and deadlocks (threads that don't finish within `thread_timeout`, 60 s by default):

```
[FAIL] my_ext.scale vs reference.scale: 200/200 cases match
  threads: 8 threads, 1600 concurrent calls, 1447 failures (GIL enabled)
  - input ([1e-308, 567597.1780695452, -46806.09169528843, ...],)
      thread: result changed when called from 8 threads at once: at $: length 13 vs 0
```

(Here `scale` keeps its work in a module-level list, so the threads overwrite each other's data. Every single-threaded case passed.)

The report says whether the GIL was on. With the GIL on, threads rarely run at the same moment, so for a real test run it on a free-threaded Python (`python3.14t`). A PyO3 module only runs without the GIL if it declares that it supports it; otherwise Python turns the GIL back on when the module is imported, and the report will show "GIL enabled".

## Failure logs

```python
rustparity.check(ref, impl, log_dir="parity-logs")
```

When a check fails, rustparity writes a JSON file named by date and time, for example `parity-logs/2026-12-17_14-03-05_my_ext.mean.json`. It holds the failing inputs, the differences, the settings (seed, `n`, tolerances) and the Python and rustparity versions. Passing runs write nothing, and an existing log is never overwritten. The logs are only a record: they are not replayed on the next run. On the CLI, use `--log-dir DIR`.

## Scan a whole module

Porting a module with many functions? Pair them up by name and check all of them in one go:

```bash
rustparity scan reference.py my_ext
```

```
[FAIL] scan rp_example vs reference: 2 pass, 1 fail, 0 skipped
  function                 status     cases  mismatch   speedup
  dot                      pass         300         0     1.27x
  mean                     fail         300        80     0.81x
  softmax                  pass         300         0     2.61x
```

Every public function defined in the reference module is matched with a same-named function in the implementation module. Functions without type hints are reported as `skipped`, not failed. Functions missing from the implementation are listed so you can track how far the port has come.

Useful options: `--only a,b`, `--exclude c`, and `--strict` (which also fails on skipped or missing functions). From Python:

```python
report = rustparity.scan(reference, my_ext, rtol=1e-9,
                         overrides={"dot": {"inputs": [([1.0, 2.0], [3.0, 4.0])]}})
print(report)
```

## Classes (`#[pyclass]`)

Many ports are classes with state: a parser, a cache, a tokenizer. `check_class` builds one object of each class with the same constructor arguments, calls the same random methods with the same random arguments on both, and compares every result, exception and argument changed in place. After each call it also compares the public attributes the two objects share (instance attributes, `__slots__`, properties, `#[pyo3(get)]` and `#[getter]` fields). A failing sequence is shrunk to the shortest one that still fails:

```python
rustparity.check_class(counter_py.Counter, counter_rs.Counter)
```

```
[FAIL] counter_rs.Counter vs counter_py.Counter: 16/100 sequences match
  - input Counter(0).pop()  (shrunk from Counter(-341142443).pop())
      raised_only_in_ref: in .pop: IndexError: pop from empty list
      (+83 more failing inputs with the same result)
  (84 failing sequences in total, 1 distinct shown)
```

Arguments are generated from the type hints of the constructor and the methods, or from the port's `.pyi` stub. Options: `n` sequences of `steps` calls (default 100 × 20), `methods=` / `exclude=` to choose the methods, `init=` for constructor inputs, `strategies={"add": {"x": st.integers(0, 9)}}` (use `"__init__"` for the constructor), and `compare_state=False`. CLI: `rustparity class reference.py:Counter my_ext:Counter`.

## Replay real calls

Random inputs find edge cases; your program's real inputs show that the port works on the data it will actually get. Record the calls of the Python function while the program runs as usual, then replay them against the port:

```python
@rustparity.record("calls/parse.calls")   # saves the arguments of each call; the function is unchanged
def parse(text: str) -> dict: ...
```

```python
rustparity.check(parse, my_ext.parse, inputs=rustparity.load_calls("calls/parse.calls", unique=True))
```

```bash
rustparity reference.py:parse my_ext:parse --replay calls/parse.calls --unique
```

Arguments are saved before each call, so calls that raise are kept too. Recording never breaks the program: arguments that can't be pickled are skipped with one warning. Use `limit=` (default 10,000 per process) and `sample=0.1` to keep the file small, and set `RUSTPARITY_RECORD=0` to turn recording off without changing the code. Several threads and processes can record to the same file. The file holds pickles, so only load recordings you made yourself.

## Compare two versions of a package

A new release of a Rust extension should behave like the last one, unless the change was meant. Two versions can't be imported in one process, so rustparity runs the old one in the Python of another environment and compares it with the one installed here:

```bash
python -m venv old && old/bin/pip install my_ext==1.4.0      # the release to compare against
```

```python
import my_ext, rustparity

old_parse = rustparity.in_python("old/bin/python", "my_ext:parse")   # old\Scripts\python.exe on Windows
rustparity.check(old_parse, my_ext.parse)
rustparity.scan(rustparity.in_python("old/bin/python", "my_ext"), my_ext)   # every function
```

```bash
rustparity scan my_ext my_ext --ref-python old/bin/python
```

The other environment needs only the package, not rustparity. Results that can't be pickled (most `#[pyclass]` objects) come back as objects with the same class name and public data, and are compared field by field; exceptions keep their class name. Arguments changed in place there are changed here too, so the in-place check works. If the old version crashes the process (a segfault or a Rust abort), the call is reported as `ProcessCrashed` and a new process takes over. Timing is skipped, since it would include sending the data between the processes. The two sides can also be different Python versions.

## Compare APIs

Before any input is generated, check that the port has the same functions, methods and parameters:

```python
print(rustparity.api_diff("reference", "my_ext"))   # modules, "pkg:Class" or functions
```

```text
[FAIL] API of my_ext vs reference: 18 same, 2 different, 1 missing, 3 extra
  - Buffer.read (method): differs
      parameter 1: ref names it `size`, impl `n_bytes`
      `size`/`n_bytes`: positional-only in ref, positional or keyword in impl
  - parse (function): differs
      `encoding`: default 'utf-8' in ref, 'latin-1' in impl
  - Buffer.getvalue (method): missing in impl
```

It reports names missing from the port, names only the port has, and for the rest: renamed, missing or extra parameters, positional-only or keyword-only parameters on one side only, required ones the other side makes optional, and different defaults. Nothing is called. Signatures come from `inspect.signature`, which PyO3 functions support, or from a `.pyi` stub (`stub=`). With `in_python` it compares the APIs of two releases. CLI: `rustparity api reference.py my_ext`, exit code `1` when something is missing or differs.

## Where does Rust start to win? (scaling)

Every PyO3 call has a fixed cost for crossing the boundary and converting arguments. For small inputs that cost can make the port **slower** than Python. `scale` times both versions across input sizes, checks the results still match at every size, and estimates the crossover:

```bash
rustparity scale reference.py:parse my_ext:parse --svg scaling.svg
```

![Scaling chart with illustrative data: the candidate is slower below about 50 elements and about 12x faster at 100,000](docs/scaling-example.svg)

*The chart above uses illustrative numbers to show what a crossover looks like; it is not a measurement.*

Every list, str, bytes, dict, set, deque and ndarray argument gets exactly `size` elements (default sizes: 10, 100, 1,000, 10,000, 100,000). Speedups within 5% of 1.0x count as "about the same", so timing noise doesn't produce a fake crossover. On the example crate, `scale` showed that the Rust `mean` is **not faster at any size**: converting `list[float]` to `Vec<f64>` costs more than Python's built-in `sum`. The port isn't worth it.

```python
report = rustparity.scale(reference.parse, my_ext.parse, sizes=[10, 100, 1000, 10000])
print(report.verdict)          # "candidate is faster from about 50 elements up"
report.save_svg("scaling.svg")
```

Use `make_input=lambda n: ...` when the size-dependent input can't be generated from type hints. The same input objects are reused across timing loops, so a size where a function changes its input in place is reported as an error instead of being timed.

## Using with Hypothesis

Already use [Hypothesis](https://hypothesis.readthedocs.io)? Keep your strategies and let rustparity do the comparison. `assert_same` checks a single call with the same tolerance and exception rules as `check`, and Hypothesis handles generation and shrinking:

```python
from hypothesis import given, strategies as st
from rustparity import Tolerance, assert_same

@given(st.lists(st.floats(allow_nan=False, allow_infinity=False)))
def test_mean_parity(xs):
    assert_same(mean_py, my_rust_ext.mean, xs, tolerance=Tolerance(rtol=1e-9))
```

Use `check` when you also want the speedup numbers or don't want to write strategies. Use `assert_same` inside your existing Hypothesis tests. `check` also takes strategies directly (`inputs=` or `strategies=`, see [Input generation](#input-generation)), but not from inside a running `@given` test.

## pytest

Installing rustparity also installs a pytest plugin. One line gives you one test per shared function:

```python
# test_parity.py
import reference, my_ext
from rustparity import parity_test, parity_tests

test_my_ext = parity_tests(reference, my_ext, rtol=1e-9)            # test_my_ext[softmax], test_my_ext[dot], ...
test_mean = parity_test(reference.mean, my_ext.mean, rtol=1e-9)    # a single function
```

Or use the `parity` fixture inside your own tests:

```python
def test_softmax(parity):
    parity.check(reference.softmax, my_ext.softmax, rtol=1e-9)
```

Failing tests show the full report, including the shrunk input. `parity.check_class(...)` does the same for classes. Raise or lower the effort from the command line without touching code: `pytest --rustparity-n 2000 --rustparity-seed 7 --rustparity-time 30`. `pytest --rustparity-html report.html` puts the reports of all these tests on [one page](#html-report). Plain `assert_parity(ref, impl, ...)` still works too.

## CLI

```bash
rustparity reference.py:mean_py my_ext:mean -n 1000 --rtol 1e-9    # compare two functions (same as `rustparity check ...`)
rustparity scan reference.py my_ext --exclude helper               # every function the two modules share
rustparity scale reference.py:parse my_ext:parse --svg chart.svg   # timing across input sizes + crossover
rustparity scan reference.py my_ext --threads 8 --log-dir logs      # also from 8 threads; log failures
rustparity class reference.py:Counter my_ext:Counter --steps 30     # a class and its #[pyclass] port
rustparity reference.py:parse my_ext:parse --replay calls/parse.calls  # replay recorded real calls
rustparity scan my_ext my_ext --ref-python old/bin/python          # this version against an older one
rustparity api reference.py my_ext                                 # names and signatures only
rustparity reference.py:parse my_ext:parse --time 60               # search for failing inputs for a minute
rustparity init my_package                                         # write test_parity.py for a package
```

Exit codes: `0` when everything matches, `1` when any case differs, and `2` when a module or function can't be loaded. That makes each command usable as a CI gate. Run `rustparity -h`, `rustparity scan -h`, `rustparity scale -h`, `rustparity class -h`, `rustparity api -h` or `rustparity init -h` to see all options. Common ones are `--time SECONDS`, `--rtol`, `--atol`, `--strict-types`, `--seed`, `--threads N`, `--log-dir DIR`, `--stub FILE.pyi`, `--no-group`, `--max-reported N`, `--no-mutation-check`, `--ref-python PYTHON`, `--format {text,markdown,json}`, `-o FILE` and `--html FILE`.

### HTML report

`--html report.html` also writes the report as one page you can open or send: what differs comes first, with a menu, search and filters. It works offline.

![HTML report: a menu with the compared functions on the left, and the input on which mean differs](https://raw.githubusercontent.com/CoshkaX/rustparity/main/docs/html-report.png)

To put several reports on one page, use Python:

```python
from rustparity import api_diff, save_html, scan

save_html("report.html", scan("reference.py", "my_ext"), api_diff("reference.py", "my_ext"))
```

## In CI: reports for pull requests

This repository is also a GitHub Action. It runs rustparity and writes the report to the pull request, in one comment that every new push updates ([example](https://github.com/CoshkaX/rustparity/pull/13)):

```yaml
name: Parity
on: pull_request
jobs:
  parity:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      pull-requests: write   # for the comment
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.13"
      - run: pip install .   # builds and installs your extension
      - uses: CoshkaX/rustparity@v0.8.0
        with:
          args: scan reference.py my_ext --time 60 --rtol 1e-9
```

`args` is a rustparity command without the word `rustparity`; put several on separate lines. The step fails when any of them finds a difference. Other inputs: `comment: "false"` for no comment, `name` for the title (give each its own if several jobs use the action), `working-directory`, and `python` when your extension is not installed in the `python` on `PATH`. For pull requests from forks GitHub gives a read-only token, so there the report is only on the run's summary page.

Without the action, the CLI can print the report as Markdown or JSON, and write it to a file:

```bash
rustparity reference.py:softmax my_ext:softmax -n 500 --format markdown -o parity.md
rustparity reference.py:softmax my_ext:softmax --format json   # for dashboards and scripts
```

**Inside GitHub Actions** you don't need any flags: when `GITHUB_STEP_SUMMARY` is set, rustparity adds a table to the run's summary page automatically:

```yaml
- name: Parity gate
  run: rustparity reference.py:softmax my_ext:softmax -n 500 --rtol 1e-9
```

> ### ✅ `rp_example.softmax` vs `reference.softmax`
>
> | cases | matching | mismatches | ref time | impl time | speedup |
> |---:|---:|---:|---:|---:|---:|
> | 500 | 500 | 0 | 0.372 ms | 0.142 ms | **2.62x** |

The step fails when any case diverges, so a pull request that breaks parity can't be merged unnoticed. From Python, use `report.to_markdown()`, `report.to_json()` or `report.to_dict()`.

## Benchmarks

Timing runs only on cases where both implementations returned matching results. Each implementation runs over the full case list `bench_repeat` times (default 5), and the best run is reported. Argument copying happens outside the timed region. These are per-call timings that include Python↔Rust conversion overhead, which is the cost your users will actually pay.

## Example: a real PyO3 port

[`examples/rust_example`](examples/rust_example) contains a small PyO3 crate with a pure-Python reference and a parity test. One of its functions has a subtle bug on purpose, so you can see how a failure is reported:

```bash
cd examples/rust_example
pip install maturin && maturin develop --release
python parity_check.py
```

## Bugs found with rustparity

Bugs that rustparity found in real projects and that were reported upstream with a fix:

| Project | What rustparity found | Fix |
|---|---|---|
| [cramjam](https://github.com/milesgranger/cramjam) 2.15.0 | On an owned `Buffer`, `seek(-1)` wrapped the position around to 2**64 - 1 and the next `write` panicked; growing the buffer past what can be allocated (`seek(2**34)` then `write`, or `set_len`) aborted the whole Python process. Found by comparing `Buffer` with `io.BytesIO` through `check_class`. | [PR #274](https://github.com/milesgranger/cramjam/pull/274) (merged) |
| [dulwich](https://github.com/jelmer/dulwich) 1.2.22 | `apply_delta` accepted a complete delta followed by one more op that doesn't fit in the target: a trailing `b"\x80"` in both versions, a trailing `b"a"` only in Rust. `git index-pack` rejects both. | [PR #2650](https://github.com/jelmer/dulwich/pull/2650) (merged) |
| [emval](https://github.com/bnkc/emval) 0.1.13 | With `allow_quoted_local=True`, `"@example.com` panicked, and in the Polars plugin one such row failed the whole query. Quoted local parts also kept unnecessary backslashes, and some invalid ones were accepted. | [PR #37](https://github.com/bnkc/emval/pull/37) (open) |
| [jellyfish](https://codeberg.org/jpt/jellyfish) 1.3.0 | The Rust `match_rating_codex` / `match_rating_comparison` counted lengths in bytes instead of characters, so non-ASCII names got repeated letters (`Łódź` → `ŁÓDÓDŹ`) and `Dvořák` vs `Dvorak` returned `None`. Spaces also ended up in the codex (`Ann Lee` → `AN L`). | [PR #241](https://codeberg.org/jpt/jellyfish/pulls/241) (open) |
| [jellyfish](https://codeberg.org/jpt/jellyfish) 1.3.0 | `metaphone` differs between the Python and Rust implementations for the dotless `ı` and the German `ß` (`straße`: `STR` vs `STRS`), because one lowercases and the other uppercases before normalizing. | [Issue #242](https://codeberg.org/jpt/jellyfish/issues/242) (open) |
| [jh2](https://github.com/jawah/h2) 5.0.15 | When the peer changed `SETTINGS_HEADER_TABLE_SIZE` more than once before a header block (65536, then 100), the encoder signaled every size in between, so `h2` closed the connection. | [PR #66](https://github.com/jawah/h2/pull/66) (open) |
| [minijinja](https://github.com/mitsuhiko/minijinja) 3.1.0 | `urlencode` differed from Jinja2: `{"q": "a/b c"}` gave `q=a/b%20c` instead of `q=a%2Fb+c`, and for a list of pairs it encoded the text of the list instead of `tag=a&tag=b`. | [PR #1128](https://github.com/mitsuhiko/minijinja/pull/1128) (open) |
| [ormsgpack](https://github.com/ormsgpack/ormsgpack) 1.13.1 | `unpackb` silently ignored bytes after the first object (`unpackb(b"\x01\x02")` returned `1`), unlike msgpack and ormsgpack's own `Fragment`, which reject trailing data. | [PR #706](https://github.com/ormsgpack/ormsgpack/pull/706) (maintainer agreed, planned for the next major release) |
| [pendulum](https://github.com/python-pendulum/pendulum) 3.3.0 | `pendulum.helpers.week_day` panicked in the Rust extension for a month outside 1..12 (a `PanicException`, which `except Exception` does not catch), while the Python fallback raised `IndexError` or returned a wrong weekday. | [PR #1130](https://github.com/python-pendulum/pendulum/pull/1130) (open) |
| [rpds-py](https://github.com/crate-py/rpds) 2026.12.2 | `HashTrieMap.keys()` and `items()` are registered as `collections.abc.Set` but had no `-`, `^`, `isdisjoint` or reflected operators, so `m.keys() - {1}` raised `TypeError`. Found by comparing `HashTrieMap` with a `dict` through `check_class`. | [PR #348](https://github.com/crate-py/rpds/pull/348) (open) |
| [rustworkx](https://github.com/Qiskit/rustworkx) 0.18.1 | `degree_centrality` counted a self-loop once on a `PyGraph`, while `PyGraph.degree()` and networkx count it twice, so a node's centrality didn't match its own degree. | [Issue #1728](https://github.com/Qiskit/rustworkx/issues/1728) (open), fix in [PR #1729](https://github.com/Qiskit/rustworkx/pull/1729) (open) |
| [ua-parser](https://github.com/ua-parser/uap-python) 1.0.2 | The pure-Python `basic` resolver raised `ValueError` for a Huawei user agent with a blank model (`... Android 9;  Build/HUAWEI)`), while the Rust `regex` resolver parses it. | [PR #339](https://github.com/ua-parser/uap-python/pull/339), fixed by the maintainer in [#344](https://github.com/ua-parser/uap-python/pull/344) |

## Roadmap

- A report as an HTML page
- Size-scaling for dataclass arguments in `scale`
- More [good first issues](https://github.com/CoshkaX/rustparity/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
- More real-world example ports (numba and Cython work too, not only PyO3)

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and good first contributions.

## See also

- [awesome-python-to-rust](https://github.com/CoshkaX/awesome-python-to-rust) - A curated list of tools and resources for moving Python code to Rust: profiling, bindings, interop, verification and benchmarks.

## License

MIT
