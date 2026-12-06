"""rustparity: prove your Rust (PyO3) port behaves like the Python original, and measure the speedup."""

from .compare import Difference, Tolerance, compare
from .generate import Case, GenConfig, Generator, cases_from_signature
from .runner import Mismatch, Report, assert_parity, assert_same, check
from .shrink import shrink_case

__all__ = [
    "Case", "Difference", "GenConfig", "Generator", "Mismatch", "Report", "Tolerance",
    "assert_parity", "assert_same", "cases_from_signature", "check", "compare", "shrink_case",
]
__version__ = "0.2.0"
