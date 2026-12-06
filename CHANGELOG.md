# Changelog

## 0.2.0
- Shrinking: each reported failure is reduced to a smaller input that fails the same way (`shrink=True` by default).
- `assert_same(ref, impl, *args, **kwargs)`: single-call parity check for use inside Hypothesis `@given` tests.
- Failures that shrink to the same input are reported once.
- Minimum Python is now 3.10.

## 0.1.0
- First release: `check`, `assert_parity`, CLI, type-hint input generation, ML-aware comparison, benchmarks.
