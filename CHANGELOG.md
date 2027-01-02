# Changelog

## Unreleased

- **HTML reports.** `--html report.html` with `check`, `scan`, `class`, `scale` and `api` writes one page with a menu, search and filters, failures first. It needs no network and no other files. From Python, `save_html("report.html", scan(...), scale(...))` puts any number of reports on one page.
- `pytest --rustparity-html report.html` does the same for the parity tests of a project.
- `scan --format json`: the `report` of a function that failed was `null`.

## 0.7.3

- **False PASS fixed:** a generator that yields one 0-d object array (`np.array({...}, dtype=object)`) again and again was still compared by its last state only.
- `in_python`: a process that crashes while loading a module is replaced at once. The next call to another function in it failed.
- `check_class` lists up to 10 different failures instead of 5 (`max_reported`), so a long `search_time` shows more of what it found.

## 0.7.2

Some results may change: `strict_types=True` now tells `dict` from `OrderedDict` and the like, numpy scalars of different dtypes, and `bfloat16` from `float32` tensors.

- **False PASS fixed: `sys.exit()`.** When the code under test called `sys.exit()` or `sys.exit(0)`, also while being imported, the command line ended with exit code 0 and no report, so a CI gate passed. It is exit code 2 with an error now. In an `async def` function it made the run wait forever.
- **False PASS fixed: generators that reuse a buffer.** A generator that yields one list (or dict, set, array, or an object of a Python class) again and again and changes it in between was compared by the last state only: different items matched, and a port that yields a new list each time differed. Every item is now kept as it was when it was yielded, also with `in_python`. Not for objects of extension modules, or of your own subclasses of `list` and the like: those can't be copied safely.
- **False PASS fixed: arrays against lists.** `np.array(["1", "a"])` matched `[1, "a"]`, `[1.0]` matched `[True]` and `["a"]` matched `["a\0"]`, because numpy gives all elements of a list one type. A masked array differs from a list, as it already did from an array.
- **False PASS fixed: two files with their own helpers.** When `old/mod.py` and `new/mod.py` both import the `helper.py` next to them, the second one got the first one's helper, so a change in it was missed. That is an error now, which says how to keep them apart: `--impl-python python` loads the second file in a process of its own. Helpers with the same content are fine.
- `True` and `1` are told apart inside tuples and frozensets that are set elements or dict keys (`{(1, 2)}` vs `{(True, 2)}`), and in sets that also differ by rounding.
- `npt.NDArray[np.floating]`, `np.integer` and the other abstract numpy types are generated as their usual member; they raised a `ValueError` that ended a whole `scan`.
- torch: conjugated, negated and sparse tensors, and objects of subclasses of `torch.Tensor`, are compared; they were reported as failures.
- Replaying a recording with the decorated function (`check(parse, ..., inputs=load_calls(...))`) added its own calls to the recording.
- `load_calls(unique=True)` and the report took inputs for repeated when they differed only in an array inside a `deque`, `NamedTuple`, `defaultdict` or dataclass with slots.
- `in_python`: arguments whose class the other Python can't load are an error that says so, instead of a `ProcessCrashed` failure.
- `check_class` warns when a method returns objects without public attributes in common, whose contents it can't compare.
- `np.timedelta64` hints are skipped with a reason; they ended a whole `scan` too.
- `--format json` and `markdown`: what the tested Python code prints goes to stderr, not into the report. `scale --svg` creates the folder it writes to, and shows the timings even when the chart can't be written. An unwritable `GITHUB_STEP_SUMMARY` is a warning; it gave exit code 1, which means "differs".
- `api_diff` listed names that both modules only import as "only in impl".
- A failing input that contains itself, and a signaling NaN against a float, no longer raise an error.
- Markdown reports: inputs of several lines (3-D arrays) and messages with backticks no longer break the layout. Times are written `1 µs` instead of `1e+03 ns`.

## 0.7.1

- **False PASS fixed.** Some classes compare element by element: `a == b` returns a new container, which Python counts as true whenever it isn't empty. Two `xarray.Dataset` results with the same variable names passed whatever their values were. Only a real yes or no counts as an answer now; anything else is reported as "not comparable". The same goes for objects inside numpy arrays of dtype `object`.
- **xarray support.** `DataArray` and `Dataset` are compared by dimensions, coordinates and values, with the usual tolerances and the place of the first difference. Two identical `DataArray` results always failed before.
- A function that changes a `Dataset` argument in place, unlike the reference, is noticed.
- Lists, tuples and other containers inside object arrays follow the same rules as outside: `[1]` and `[True]` differ, and float tolerances apply.

## 0.7.0

- **Deep search.** `check(..., search_time=60)`, `scan`, `check_class` and `--time 60` go on looking for failing inputs after the usual cases until the time is up. Inputs that make the Python code run new lines or branches are kept and changed step by step, with the constants in the code mixed in, so rare branches are reached that random inputs miss. In pytest: `--rustparity-time SECONDS`.
- **`rustparity init PACKAGE`** finds the compiled functions and classes of a package that also have a Python version and writes a ready pytest file for them. `rustparity init REF IMPL` does it for two given modules.
- **GitHub Action.** `uses: CoshkaX/rustparity@v0.7.0` runs rustparity in a workflow and writes the report as one comment on the pull request, updated by every push.
- `--max-reported N` on the command line.
- `check` and `check_class` also take `"module:name"` or `"file.py:name"` strings, and the pytest fixture has `parity.check_class`.
- Failures whose error messages differ only in the input they quote (`invalid date: 'x'`, `invalid date: 'y'`) are listed once with a count, instead of filling the report.
- When the reference has no type hints and the implementation's signature is only `(*args, **kwargs)`, both were called without arguments and the raised errors counted as matches. It is now an error that asks for inputs, as for other functions without hints.

## 0.6.4 B
A "B" release is a big update within the same series. The package version on PyPI is 0.6.4.

Two results may change: a numpy mask against an array of 0s and 1s now differs, and `scale` raises `GenerationError` instead of `ValueError` when a dict key type has too few values.

- **Many more types are generated.** `Enum` / `IntEnum` / `Flag`, `NamedTuple`, `TypedDict`, `NewType`, `type X = ...`, constrained or bound type variables (`AnyStr`: the same type for every parameter of a case), `UUID`, `pathlib` paths, `ipaddress` types, `deque`, `Counter`, `OrderedDict`, `defaultdict`, `range`, `slice`, and `BytesIO` / `StringIO` (also for `BinaryIO`, `TextIO` and `IO[...]`). Functions with such parameters used to be skipped with "no generator for type hint". A generated `Path` is always below a folder that does not exist, so a function that writes or deletes files cannot touch real ones.
- **`exception_map=`** for `check`, `scan`, `check_class`, `assert_same` and `parity_test(s)` (CLI: `--exception-map IMPL=REF`, repeatable): exception classes of the implementation that stand for differently named ones of the reference, such as `{"TomlParsingError": "TOMLDecodeError"}` (#10).
- **`scale` grows sets**: `set[T]` and `frozenset[T]` get exactly `n` distinct elements, or a `GenerationError` when the type has fewer values (`set[bool]`). `deque[T]`, `bytearray` and plain `tuple` are sized too (#11).
- A dataclass that contains a list of itself (a tree) can be generated; it always failed with "nested more than 20 levels deep". On Python 3.10, `list["Node"]` with quotes inside is understood too.
- One function whose inputs could not be built stopped a whole `scan` with an error: a dataclass whose `__post_init__` rejects some values (its fields are now drawn again), one with an `InitVar`, and element types that can't be hashed (`set[list[int]]`, now "skipped").
- `deque` results are compared item by item, so float tolerances and NaN rules apply inside them.
- Arguments changed in place differently are grouped like value differences, instead of filling the report with the same finding five times. `BytesIO` / `StringIO` inputs are shown by their contents.
- `in_python`: changes to a `deque`, `BytesIO`, `StringIO`, an object with `__slots__`, or a list inside a tuple argument are brought back to the caller; they were lost and reported as a difference.
- The command line crashed instead of printing the report when a character of it was missing from the output encoding, as on Windows with the output sent to a file (`rustparity ... --format markdown > report.md`). Such characters are now escaped. `-o` creates the folder it writes to.
- Tolerances and NaN rules apply inside `array.array`, `UserDict`, `UserList`, `ChainMap`, `MappingProxyType`, `SimpleNamespace`, `dict.values()` / `.items()` and structured numpy arrays, which were compared with `==`.
- `strict_types=True` also looks at set elements and dict keys (`{1}` vs `{1.0}` passed).
- `np.datetime64` / `timedelta64` scalars in nanoseconds were compared as plain integers, so `1000 ns` differed from `1 us` and matched the number 1000.
- `check(3, 4, ...)` and other arguments that can't be called are a `TypeError`; both sides raised the same error, which counted as a match.
- `load_calls(unique=True)` dropped calls whose arrays differ only in their middle or in the last digits, because it compared their `repr`.
- Windows: `api_diff` and `in_python` took the `C` of `C:\folder\file.py` for a module name, and programs recording to one file at the same moment lost calls. The tests now also run on Windows and macOS.
- Results, inputs or errors that can't be written as text (an int of more than 4300 digits, a `repr()` or `str()` that raises, lone surrogates in a log) stopped the run instead of being reported.
- A bool no longer equals 0 or 1 as a set element, dict key or in a numpy array (a mask against 0s and 1s), as documented and as for single values.
- NaN inside a tuple used as a dict key, and `Decimal` and complex NaN keys, match like a float NaN key. `pandas.NA`, `NaT` and `Index`, and Arrow arrays, scalars and tables are compared with the same rules as other data. Data frames whose column names look the same (`1` and `"1"`) or repeat are compared column by column; one of them was skipped.
- `in_python`: a result of exactly five items that starts with a numpy array could not be loaded. Two files with the same name in different folders gave the functions of the first one. Objects that hold a function or lambda differed from the local ones.
- `in_python`: a function that reads stdin (`input()`) took the messages between the two processes, and the run never ended. It now finds stdin empty.
- Masked numpy arrays of floats matched when only their masks differed. In object arrays, 1 and True (and 1 and 1.0 with `strict_types`) are told apart. `equal_nan=False` also applies to set elements and dict keys.
- A port's object that stores what the reference computes with a `@property` (or the other way round) is compared by value instead of reported as "fields differ", and a `#[pyo3(get)]` field that only the port has is an addition: `uuid_utils.uuid5` now matches `uuid.uuid5`.
- `.pyi` stubs: definitions inside `if sys.version_info >= ...`, `if TYPE_CHECKING:` and `try:` blocks are read, and quoted parts of an annotation (`list["int"]`) are understood.
- `record` never adds to an existing file that is not a recording, and uses an empty one.
- `GenConfig(float_range=...)` wider than the largest float gave `inf` or an error; infinite limits are rejected.
- `api_diff` leaves out the methods every exception has, `Enum` constructors and names the port imports from the standard library; the first two differ between Python versions.
- A `.py` file that fails to load no longer stays behind half loaded.
- Shrinking keeps the type of enum members, numpy scalars, `Counter`, `OrderedDict` and `defaultdict` (an `IntEnum` member was replaced by a plain `int`), and also shrinks `bytearray`, `deque`, `range`, `BytesIO` and `StringIO`.

## 0.6.3-1
A fix for 0.6.3; on PyPI this version is written 0.6.3.post1 (the standard spelling of 0.6.3-1).

- `api_diff` and `scan` found nothing in a Python package without `__all__` that defines its functions in a submodule and imports them into the package (idna 2.x: everything lives in `idna.core`), and still reported PASS. Members defined in the package's own submodules now count; names imported from other modules are still skipped. Found while trying `in_python` on Windows.

## 0.6.3 B
A "B" release is a big update within the same series: new features, no breaking changes. The package version on PyPI is 0.6.3.

- **Compare two versions of a package.** `in_python(python, "pkg:function")` loads a function, or a whole module for `scan`, in another Python interpreter, such as the `python` of a virtual environment that has the previous release installed, and `check` and `scan` compare it with the installed one (CLI: `--ref-python` / `--impl-python`). The other environment needs only the package. Results that can't be pickled are compared by class name and public data, exceptions keep their class name, arguments changed in place there are changed here too, and a crash of the other process is reported as `ProcessCrashed` without stopping the run. Timing is skipped for such functions.
- **Compare APIs.** `api_diff(ref, impl)` (CLI: `rustparity api`) compares the public names and signatures of two modules, classes or functions without calling anything: missing and extra functions, methods and attributes; renamed, missing or extra parameters; positional-only or keyword-only on one side only; required on one side only; different defaults. Signatures come from `inspect.signature` or a `.pyi` stub, and either side may be in another Python (`in_python`). A module's `__all__`, when it has one, says what its API is.
- `io.BytesIO` and `io.StringIO` results are compared by their contents and position. Since 0.6.0 they were compared by their public fields, of which they have only `closed`, so two streams with different contents matched.
- Objects whose state can't be seen (no public data and no `__eq__`, such as `zlib.compressobj()` or an empty class) and separate function objects are reported with the reason they can't be compared, instead of a bare "not equal".
- Modules that are only attributes of their package, as PyO3 makes submodules (`cramjam.snappy`), can be named everywhere a module is expected (`rustparity scan cramjam.snappy ...`); they failed with `ModuleNotFoundError`.

## 0.6.2
- Failing inputs of functions that return text are shrunk again. Since 0.6.0 shrinking had to keep the text that differs, which changes with every shorter input, so such inputs were barely shrunk (`'hello world! this is long'` instead of `'!'`). Shrinking now keeps the text change as far as it can and then only its shape (text inserted, removed or replaced, at the end or not), so a missing final newline still never shrinks into another kind of difference.
- The same text change after different words is grouped once: the words just before the change are left out of the grouping. Testing markdown-it-pyrs, a newline added at the end of a code block was listed once per word in the block; the report went from 12 entries to 7.
- The SVG from `scale` is valid when a function's name contains a quote (`"`), which ended the `aria-label` attribute; names such as `f.<locals>.g` and `<lambda>` were already escaped elsewhere.
- `scale(sizes=...)` rejects sizes that are not integers (`1.5`, `"10"`) instead of truncating them or failing with a bare `int()` error.
- Quoted type aliases in stubs (`Number: TypeAlias = "int | float"`) are resolved; they were left as text, so no inputs could be generated for parameters that use them.

## 0.6.1
- An optional parameter given through `strategies=` is passed by position when every positional parameter before it has a value, instead of by name. Passing it by name failed when the other function named it differently or took it only by position: comparing `io.BytesIO` with cramjam's `Buffer` (`read(size, /)` vs `read(n_bytes)`) needed a wrapper class.
- `Report`, `ScanReport` and `ScalingReport` are false when something failed, so `assert check(ref, impl)` and `if not report:` work. They used to be always true, so such an assert passed whatever the result.

## 0.6.0
- **Type hints from `.pyi` stubs.** Compiled functions have no annotations, so rustparity now reads the stub file that most PyO3 packages ship (`_core.pyi` next to the extension, the package's `__init__.pyi`, or a `<package>-stubs` folder). A Rust function can be checked against an untyped Python reference without writing a typed wrapper. Use `stub=` (CLI: `--stub`) to point to another file. A stub whose required parameters don't match the function is reported instead of used. Only the imports that the needed annotations use are run.
- When the reference has no usable type hints, `check` and `scale` use the implementation's.
- **Hypothesis strategies as inputs.** `strategies={"text": st.text(...)}` draws the values of some parameters from Hypothesis while the rest are still generated from their type hints; `inputs=` also accepts a single strategy. Draws are reproducible with `seed=`, and failing inputs are shrunk as before. The names may be the reference's or the implementation's (`tomllib.loads(s)` vs `rtoml.loads(toml)`).
- **Similar failures are grouped.** Value mismatches at the same place in the result with the same reason are listed once, with a count of the other failing inputs (`+25 more failing inputs with the same kind of difference`). For text results, how the text differs counts too (an extra final newline and a missing `<em>` are listed separately), while texts that differ only in how numbers are written are one kind. Failing inputs that raise the same exceptions are counted the same way (`+357 more failing inputs with the same result`). The count is also in the JSON (`similar`) and Markdown reports. `group_mismatches=False` (CLI: `--no-group`) lists value mismatches separately.
- Shrinking keeps the kind of difference: a failure in the length of the result no longer shrinks into an input that fails some other way.
- **A port's own result class is compared field by field.** When the Rust side returns a `#[pyclass]` named like the reference's `NamedTuple`, dataclass or class (pendulum's `PreciseDiff`, for example), the two are compared field by field instead of failing because `==` is false. `strict_types=True` keeps them different.
- A `Union` hint uses only the members that can be generated (orjson's `bytes | bytearray | memoryview | str` gives bytes, bytearrays and strings instead of failing on `memoryview`). Seeds give the same cases as in 0.5.
- New generated types: `bytearray`, `complex`, `datetime.date`, `datetime.datetime`, `datetime.time`, `datetime.timedelta`, and the abstract types common in stubs (`Sequence`, `Iterable`, `Mapping`, `AbstractSet`, ...).
- **Classes.** `check_class(ref_cls, impl_cls)` (CLI: `rustparity class`) compares a class and its port, such as a `#[pyclass]`, through random sequences of constructor and method calls on one object of each. Results, exceptions, arguments changed in place and the public attributes the objects share are compared after every call, and a failing sequence is shrunk to the shortest one that still fails (`Counter(0).pop()`).
- **Replay real calls.** `@record(path)` saves the arguments of a function's real calls while the program runs, without changing what it does; `load_calls(path)` (CLI: `--replay`) replays them as inputs. Recording is safe for threads and several processes, skips arguments it can't pickle, and can be limited, sampled or switched off with `RUSTPARITY_RECORD=0`.
- **Generators and async functions.** Iterator results are consumed into lists (`max_items`) inside the call, so errors raised while iterating count; coroutines, awaitables and async generators are awaited on a background event loop (also inside pytest-asyncio). `run_async=True` calls compiled async functions inside that loop.
- Constructor hints of a class come from its `__init__` (or `__new__`), also with `from __future__ import annotations`, where they used to come from its attribute annotations.
- `inputs=` given as a string or path is an error that points to `load_calls`, instead of becoming one case per character.
- Objects of a class without its own `__eq__` are compared attribute by attribute. Two separately built results of such a class used to be reported as different every time. Objects that refer to themselves or to each other are compared once.
- `strategies=` can give a value to an optional positional-only parameter, such as `io.BytesIO.read(size=-1, /)`.
- PyO3 classes without a module name are shown as `Buffer`, not `builtins.Buffer`.
- Objects of two same-named classes with no public data (whenever's Python and Rust `TimeDelta`) are compared by their `repr()`, unless it is the default `<X object at 0x...>`.
- An iterator result and a numpy array with the same items match (not with `strict_types`).
- `check_class` compares new objects of the two classes that a method returns (`copy()`) by their shared attributes, also when the port's class has another name.
- `scan(..., only=[...])` accepts functions whose `__module__` names another module (rapidfuzz's pure-Python functions).
- Call recordings start with a fixed marker, so a file that is not a recording is rejected before anything is unpickled.
- Calling `assert_same` from inside an async function that `assert_same` is running raises an error, where it could hang or pass without comparing.
- No `DeprecationWarning` from numpy < 1.25 when comparing object arrays that hold arrays.
- `Decimal` and `Fraction` results are compared exactly. They used to go through `float` with the tolerance, so `Decimal("1.00000001")` and `Decimal("1.00000002")` matched; `Decimal` and `Fraction` hints are now generated too.
- Generators, frames, functions and other interpreter objects inside a result are no longer compared attribute by attribute.
- The count of similar failures keeps going after `max_reported` failures are listed, and inputs that shrink to a listed failure are counted with it.
- `check_class` reports a method that returns its own object on one side and another object on the other (`copy()` returning `self`), even when the values agree.
- A stub passed with `stub=` that cannot be parsed or does not exist is an error, also when the functions' own hints make it unneeded.
- `check_class` also compares public properties after each call (a Python `@property` is the counterpart of a `#[getter]`), and skips a method whose arguments cannot be generated (an `Enum` parameter, say) with a note, where it used to stop with an error.
- Lists and dicts that hold themselves are compared instead of failing with `RecursionError`.
- With `strict_types=True`, `bytes` vs `bytearray` and `set` vs `frozenset` count as different, like `list` vs `tuple`.
- Exception objects returned as values (a validator's list of errors) are compared by class, arguments and attributes; two equal ones used to be reported as different.
- Complex numpy arrays compare real and imaginary parts separately, as complex numbers already did: `nan+1j` and `nan+2j` no longer match.
- Finite edge values for `float` (`0.0`, `-1.0`, `1e-308`, ...) stay inside `GenConfig.float_range`, as the `int` ones already did.
- Invalid settings are rejected up front: negative `rtol`, `atol`, `n` or `max_reported`, `bench_repeat` / `repeat` below 1, and a `GenConfig` with a negative `max_len`, an `edge_prob` outside 0–1 or a range whose low end is above its high end.
- The example crate ships `rp_example.pyi`.

## 0.5.5 (bug fix)
- With `strict_types=True`, `-0.0` and `0.0` are now reported as different (#9). Thanks @haseemajaz for #12!
  This also covers the real and imaginary parts of complex numbers and the elements of float and complex numpy arrays. The default comparison is unchanged.

## 0.5.4 (bug fixes)
Found by running rustparity on real Python-to-Rust ports (jellyfish, orjson, jiter, rtoml, markdown-it-pyrs, cramjam).
- **A PASS that compared almost nothing now says so.** When 90% or more of the cases raised the same exception in both implementations (e.g. random strings fed to a JSON parser), the report warns that only a few values were compared. `scan` shows these warnings for passing functions too (it used to show a plain "pass").
- The same exception mismatch (e.g. `ref raised TOMLDecodeError, impl raised TomlParsingError`) is listed once instead of once per input; the count of failing cases is unchanged.
- The `scan` table stays aligned with long function names.

## 0.5.3 (bug fixes)
- A dataclass that defines its own `__eq__` is compared with it again (0.5.1 compared every dataclass field by field, so fields the class ignores on purpose made results differ).
- Sizes fixed with `Literal` in shape hints are kept: `np.ndarray[tuple[int, Literal[3]], ...]` always has 3 columns (0.5.2 picked a random width, so a port expecting 3 columns failed).
- Comparing large sets of numbers that differ only by rounding is fast again (pairs in sorted order instead of a general matching).
- Thread check: an implementation that returns the same shared object on every call (e.g. a reused buffer) no longer hides races, because the single-threaded result is kept as a snapshot.
- README: `-0.0` and `0.0` count as equal (this was already the case).

## 0.5.2 (bug fixes)
- Dicts with NaN keys no longer fail by mistake. NaN != NaN, so a NaN key created by the implementation (for example converted back from Rust) never counted as the same key as the reference's NaN key. With `equal_nan=True` (the default), NaN keys are now matched by their values; the other keys must still be identical.
- Sets are compared element by element when they differ: tuples holding NaN no longer fail with `equal_nan=True`, and float elements use the tolerance (`{0.1 + 0.2}` matches `{0.3}`). Elements are paired one-to-one.
- Shape hints such as `np.ndarray[tuple[int, int], np.dtype[np.float64]]` generate arrays with that many dimensions (they were always 1-D, so a port expecting 2-D input failed).
- numpy scalar hints (`np.float32`, `np.int8`, `np.bool_`, ...) and a bare `tuple` hint are supported.
- Shrinking keeps namedtuple inputs as namedtuples.
- A DataFrame compared with another type no longer shows an internal class name.
- `rustparity --version`.
- README: the pandas index is not compared (this was already the case).

## 0.5.1 (bug fixes)
- **Rust panics no longer crash the run.** PyO3 raises `PanicException`, which is a `BaseException`, so a panicking port stopped `check`, `scan` and `scale` with a traceback. A panic is now reported like any exception (e.g. `ref raised IndexError, impl raised PanicException`), also during benchmarks and in the thread check (where it was reported as a deadlock). `KeyboardInterrupt` still stops the run.
- Dataclass results are compared field by field, so tolerances and NaN rules apply (a NaN field always failed before).
- Object arrays that hold arrays no longer fail with "could not compare".
- `float32` NaN inside sets no longer fails with `equal_nan=True`.
- Generated `float16` arrays stay finite (most values used to overflow to `inf`).
- Arrays of non-numeric dtypes (e.g. `datetime64`) give a clear `GenerationError` instead of a crash that also stopped `scan`.
- `GenConfig(max_len=0)` works for arrays.
- Type hints that can't be resolved now say so (and why) instead of "parameters without type hints". Callable objects use their `__call__` hints.
- Inputs that can't be deep-copied give a clear error.
- `scale`: a size of `0` no longer crashes the crossover estimate, and a function that changes its input in place is reported instead of being timed on already-changed data.
- CLI: an exception while loading a file (e.g. a `SyntaxError`) exits with code `2`, not `1`, so CI doesn't mistake it for a mismatch. A `file.py` can import modules that sit next to it.
- The thread check copies each input right before the call, so memory no longer grows with `threads × cases`.

## 0.5.0
- **In-place changes are compared.** If one side changes an argument in place and the other doesn't (a Python `xs.sort()` ported to a Rust `Vec<T>`, or Rust writing into a numpy array), or both change it differently, the case fails with kind `mutation`. Uncomparable arguments are skipped. Turn off with `check_mutation=False` / `--no-mutation-check`. Also in `assert_same`.
- **Thread check:** `check(..., threads=N)` / `--threads N` calls the implementation from N threads at once on the passing cases and compares every result with a single-threaded call. Reports wrong results, exceptions and deadlocks (`thread_timeout`), and whether the GIL was on. `scan` shows a summary line.
- **Failure logs:** `log_dir=` / `--log-dir DIR` writes a JSON log of a failing check, named by date and time. Passing runs write nothing; logs are never overwritten or replayed.
- CI runs the test suite on free-threaded Python 3.14 (`3.14t`).
- Fixed: once the shrink budget ran out, later failures of a kind already shown were listed with long unshrunk inputs. They are now left out (the total count is unchanged).
- Note: because of the mutation check, a port that used to pass can now fail if it changes its arguments differently from the reference.

## 0.4.3 (maintenance)
- Tested on Python 3.14 (CI now runs 3.10, 3.12, 3.13 and 3.14).
- The Rust example uses PyO3 0.30.
- CI and release workflows use the current major versions of the GitHub actions (Node 24).
- PyPI metadata lists the supported Python versions.

## 0.4.2 (bug fixes)
- **Fixed a false PASS:** required keyword-only parameters (`def f(x, *, k)`) were never generated, so both sides raised `TypeError` and the check passed without comparing anything. They are now generated, passed as keyword arguments, and shrunk.
- Reports now warn when nothing was compared: no cases, or every case raised an exception in both implementations (`Report.warnings`, also in Markdown and JSON).
- No more crashes: comparing a huge Python int with a float, shrinking huge ints, a function that raises during benchmarking, and results that can't be converted (e.g. bfloat16 tensors) are now reported instead of raising.
- No more false FAILs with `equal_nan=True`: NaN inside sets, NaN in complex numbers, `NaT` in datetime arrays, and `None`/NaN in object arrays (e.g. pandas string columns).
- A user dict containing a `"__frame__"` key is no longer mistaken for a DataFrame.
- Integer shrinking uses a binary search, so failing inputs shrink to the exact boundary (e.g. `k=100`, not `k=110`).
- Single-argument inputs are shown as tuples, `([1],)` instead of `([1])`.
- A reference file whose name matches an already imported module (e.g. `json.py`) is rejected with a clear error instead of replacing that module.
- `scale` reports functions that mutate their inputs instead of crashing, and generates keyword-only parameters.
- `GenConfig.int_range` outside an integer array dtype raises a clear `GenerationError`.

## 0.4.1
- Generate inputs for `set[T]` / `frozenset[T]` (and `typing.Set` / `typing.FrozenSet`) type hints. Thanks @Aaditya1305 (#6).
- Generate dataclass inputs from their field types. Thanks @Aaditya1305 (#7).
- Compare CuPy arrays through their NumPy host values. Thanks @Aaditya1305 (#8).
- Shrinking now also reduces sets and dataclass fields.
- Self-referencing dataclasses and unresolvable annotations raise `GenerationError` (reported as skipped by `scan`) instead of crashing.

## 0.4.0
- **`rustparity scale`** / `rustparity.scale()`: time both implementations across input sizes, check results at every size, estimate the crossover size where the candidate starts to win, and draw an SVG chart (`--svg`). Speedups within 5% of 1.0x are treated as noise.
- **`rustparity scan`** / `rustparity.scan()`: match every public function of a reference module with the implementation module by name and check them all; `--only`, `--exclude`, `--strict`, per-function `overrides`.
- **pytest plugin**: `parity_test(...)` and `parity_tests(module, module)` turn checks into tests (one per function), a `parity` fixture, and `--rustparity-n` / `--rustparity-seed` options.
- `GenerationError` for inputs that can't be generated from type hints; `case_for_size()` and `Generator.sized()`.
- CLI uses subcommands (`check`, `scan`, `scale`); `rustparity REF IMPL` still works. Load errors exit with code 2.

## 0.3.0
- Reports as Markdown or JSON: `report.to_markdown()`, `report.to_json()`, `report.to_dict()`.
- CLI: `--format {text,markdown,json}`, `-o/--output FILE`, `--no-shrink`.
- In GitHub Actions the CLI automatically adds a results table to the job summary page.
- Release workflow for publishing to PyPI with trusted publishing (no API tokens).
- Example crate updated to PyO3 0.29 (fixes two upstream security advisories).

## 0.2.0
- Shrinking: each reported failure is reduced to a smaller input that fails the same way (`shrink=True` by default).
- `assert_same(ref, impl, *args, **kwargs)`: single-call parity check for use inside Hypothesis `@given` tests.
- Failures that shrink to the same input are reported once.
- Minimum Python is now 3.10.

## 0.1.0
- First release: `check`, `assert_parity`, CLI, type-hint input generation, ML-aware comparison, benchmarks.
