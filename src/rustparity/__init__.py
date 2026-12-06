"""rustparity: prove your Rust (PyO3) port behaves like the Python original, and measure the speedup."""

from .compare import Difference, Tolerance, compare
from .generate import Case, GenConfig, Generator, cases_from_signature
from .runner import Mismatch, Report, assert_parity, check

__all__ = [
    "Case", "Difference", "GenConfig", "Generator", "Mismatch", "Report", "Tolerance",
    "assert_parity", "cases_from_signature", "check", "compare",
]
__version__ = "0.1.0"
