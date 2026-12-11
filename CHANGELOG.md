# Changelog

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
