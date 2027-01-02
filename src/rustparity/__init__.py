"""rustparity: prove your Rust (PyO3) port behaves like the Python original, and measure the speedup."""

from ._html import save_html
from .api import ApiEntry, ApiReport, api_diff
from .classes import CallSequence, Step, check_class
from .compare import Difference, Tolerance, compare
from .generate import Case, GenConfig, GenerationError, Generator, case_for_size, cases_from_signature
from .runner import Mismatch, Report, assert_parity, assert_same, check
from .recording import load_calls, record
from .remote import ProcessCrashed, RemoteError, in_python
from .scaling import ScalePoint, ScalingReport, scale
from .scan import ScanEntry, ScanReport, match_functions, scan
from .shrink import shrink_case
from .testing import parity_test, parity_tests

__all__ = [
    "ApiEntry", "ApiReport", "CallSequence", "Case", "Difference", "GenConfig", "GenerationError", "Generator", "Mismatch",
    "ProcessCrashed", "RemoteError", "Report",
    "ScalePoint", "ScalingReport", "ScanEntry", "ScanReport", "Step", "Tolerance",
    "api_diff", "assert_parity", "assert_same", "case_for_size", "cases_from_signature", "check", "check_class", "compare",
    "in_python", "load_calls", "match_functions", "parity_test", "parity_tests", "record", "save_html", "scale", "scan", "shrink_case",
]
__version__ = "0.8.0"
