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

- Support for another type hint in `generate.py` (e.g. `set[T]`, `datetime`, dataclasses)
- Comparison support for another framework in `compare.py` (e.g. CuPy, xarray)
- A new example port in `examples/` (a real function you sped up with Rust)

## Reporting a parity bug in rustparity itself

Please include the `rustparity` version, the two functions (or a minimal version), and the report output (`--format json` is easiest to read).
