# Changelog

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
