# Contributing

Thanks for helping! Bug reports, ideas and pull requests are all welcome.

## Setup

```bash
git clone https://github.com/CoshkaX/rustparity
cd rustparity
pip install -e ".[dev]"
pytest
```

To run the Rust example you also need a Rust toolchain and `maturin`:

```bash
cd examples/rust_example
pip install maturin && maturin develop --release
python parity_check.py
```

## Good first contributions

- The issues labeled [good first issue](https://github.com/CoshkaX/rustparity/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
- Support for another type hint in `generate.py`
- Comparison support for another library in `compare.py` (e.g. SciPy sparse matrices)
- A new example port in `examples/` (a real function you sped up with Rust)

## Pull request rules

Every pull request should explain itself. The PR template asks for these, so please fill it in:

1. **What it does.** One or two sentences in plain words, e.g. "Adds input generation for `set[T]` type hints."
2. **Why.** The problem it solves or the use case. Link the issue if there is one (`Closes #12`).
3. **How it works.** A short note on the approach, especially if it isn't obvious from the diff.
4. **How you tested it.** Which tests you added or ran. New behavior needs a test, and `pytest` must pass.
5. **Anything to watch out for.** Edge cases you know about, limitations, or follow-up work.

A few more things:

- **Keep it focused.** One feature or fix per PR is easier to review and merge than a mix of unrelated changes.
- **Don't change unrelated files.** In particular, ask in an issue before changing CI workflows, `pyproject.toml` or dependencies.
- **Comment on an issue before starting on it,** so two people don't do the same work.

## Using AI tools

You're welcome to use AI tools (Copilot, ChatGPT, Claude, ...) to write code or text. We only ask that:

- **You understand what you submit.** You should be able to explain the change and answer review questions about it yourself.
- **You have actually run it.** Run the tests locally and check that the feature does what the PR says.
- **You say so in the PR.** Tick the box in the template. It doesn't count against your PR; it just helps the review.

PRs that look like unreviewed AI output (for example, code that doesn't run, tests that don't test anything, or a description that doesn't match the diff) may be closed. We're happy to help you get a PR into shape, so ask if you're unsure.

## Reporting a parity bug in rustparity itself

Please include the `rustparity` version, the two functions (or a minimal version), and the report output (`--format json` is easiest to read).
