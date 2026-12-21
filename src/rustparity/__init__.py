"""rustparity: prove your Rust (PyO3) port behaves like the Python original, and measure the speedup."""

from .classes import CallSequence, Step, check_class
from .compare import Difference, Tolerance, compare
from .generate import Case, GenConfig, GenerationError, Generator, case_for_size, cases_from_signature
from .runner import Mismatch, Report, assert_parity, assert_same, check
from .recording import load_calls, record
from .scaling import ScalePoint, ScalingReport, scale
from .scan import ScanEntry, ScanReport, match_functions, scan
from .shrink import shrink_case
from .testing import parity_test, parity_tests

__all__ = [
    "CallSequence", "Case", "Difference", "GenConfig", "GenerationError", "Generator", "Mismatch", "Report",
    "ScalePoint", "ScalingReport", "ScanEntry", "ScanReport", "Step", "Tolerance",
    "assert_parity", "assert_same", "case_for_size", "cases_from_signature", "check", "check_class", "compare",
    "load_calls", "match_functions", "parity_test", "parity_tests", "record", "scale", "scan", "shrink_case",
]
__version__ = "0.6.2"
