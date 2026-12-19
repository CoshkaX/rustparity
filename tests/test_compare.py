import math

import numpy as np
import pytest

from rustparity import Tolerance, compare


@pytest.mark.parametrize("a,b", [
    (1, 1), (1.0, 1.0 + 1e-12), (float("nan"), float("nan")), (float("inf"), float("inf")),
    ([1, 2.0], (1, 2.0)), ({"a": [1.0]}, {"a": [1.0]}), ("ç", "ç"), (None, None),
    (np.float32(1.5), 1.5), (np.int64(3), 3), (1, 1.0),
])
def test_equal(a, b):
    assert compare(a, b) is None


@pytest.mark.parametrize("a,b,frag", [
    (1, 2, "integer"), (1.0, 1.1, "float"), (float("nan"), 1.0, "NaN"),
    (float("inf"), float("-inf"), "infinity"), ([1, 2], [1], "length"),
    ({"a": 1}, {"b": 1}, "keys"), (True, 1, "bool"), ("a", "b", "not equal"),
])
def test_different(a, b, frag):
    d = compare(a, b)
    assert d is not None and frag in d.reason


def test_nested_path():
    d = compare({"x": [1, 2, {"y": 3.0}]}, {"x": [1, 2, {"y": 4.0}]})
    assert d.path == "$['x'][2]['y']"


def test_strict_types():
    t = Tolerance(strict_types=True)
    assert compare([1], (1,), t) is not None
    assert compare(1, 1.0, t) is not None
    assert compare(np.zeros(2, np.float32), np.zeros(2, np.float64), t) is not None


def test_tolerance():
    assert compare(1.0, 1.001, Tolerance(rtol=1e-2)) is None
    assert compare(0.0, 1e-9, Tolerance(atol=1e-8)) is None
    assert compare(float("nan"), float("nan"), Tolerance(equal_nan=False)) is not None


def test_arrays():
    a = np.arange(6, dtype=float).reshape(2, 3)
    b = a.copy()
    assert compare(a, b) is None
    b[1, 2] += 1
    d = compare(a, b)
    assert d.path == "$[1, 2]" and "1 of 6" in d.reason
    assert "shape" in compare(a, a.ravel()).reason
    assert compare(np.array([np.nan]), np.array([np.nan])) is None
    assert compare(a, a.tolist()) is None  # list vs array allowed unless strict
    assert compare(np.array(["a", "b"]), np.array(["a", "c"])) is not None
    assert compare(np.array(2.0), np.array(2.0)) is None  # 0-d


def test_pandas_frame():
    pd = pytest.importorskip("pandas")
    a = pd.DataFrame({"x": [1.0, 2.0], "y": ["p", "q"]})
    assert compare(a, a.copy()) is None
    b = a.copy()
    b.loc[1, "x"] = 2.5
    assert compare(a, b).path == "$['x'][1]"
    assert "columns" in compare(a, a[["y", "x"]]).reason


def test_torch_tensor():
    torch = pytest.importorskip("torch")
    assert compare(torch.ones(3), np.ones(3, dtype=np.float32)) is None


def test_cupy_ndarray_uses_host_values():
    class ndarray:
        __module__ = "cupy._core.core"

        def get(self):
            return np.array([1.0, 2.0])

    assert compare(ndarray(), np.array([1.0, 2.0])) is None
    assert compare(np.array([1.0, 3.0]), ndarray()).path == "$[1]"


def test_cupy_array():
    cupy = pytest.importorskip("cupy")
    if not cupy.cuda.is_available():
        pytest.skip("CuPy needs an available GPU")
    assert compare(cupy.arange(3), np.arange(3)) is None


def test_math_isclose_consistency():
    assert compare(1e300, 1e300 * (1 + 1e-9)) is None
    assert not math.isnan(1.0)


def test_signed_zero_strict_types():
    strict = Tolerance(strict_types=True)
    assert compare(-0.0, 0.0, strict) is not None
    assert compare(0.0, -0.0, strict) is not None
    assert compare(-0.0, -0.0, strict) is None
    assert compare(0.0, 0.0, strict) is None
    assert compare([-0.0], [0.0], strict).path == "$[0]"


def test_signed_zero_default_unchanged():
    assert compare(-0.0, 0.0) is None
    assert compare([-0.0], [0.0]) is None


def test_signed_zero_strict_types_complex():
    strict = Tolerance(strict_types=True)
    assert "signed zero mismatch" in compare(complex(-0.0, 1), complex(0.0, 1), strict).reason
    assert "imag part" in compare(complex(1, -0.0), complex(1, 0.0), strict).reason
    assert compare(complex(-0.0, -0.0), complex(-0.0, -0.0), strict) is None
    assert compare(complex(-0.0, 1), complex(0.0, 1)) is None  # default unchanged


def test_signed_zero_strict_types_arrays():
    strict = Tolerance(strict_types=True)
    d = compare(np.array([1.0, -0.0, 2.0]), np.array([1.0, 0.0, 2.0]), strict)
    assert d.path == "$[1]" and "signed zero mismatch" in d.reason
    assert compare(np.array([-0.0]), np.array([-0.0]), strict) is None
    assert compare(np.array([[0.0, -0.0]]), np.array([[0.0, 0.0]]), strict).path == "$[0, 1]"
    assert compare(np.array([complex(1, -0.0)]), np.array([complex(1, 0.0)]), strict) is not None
    assert compare(np.array(-0.0), np.array(0.0), strict) is not None  # 0-d array
    assert compare(np.array([np.nan]), np.array([np.nan]), strict) is None
    # default mode keeps treating them as equal
    assert compare(np.array([-0.0]), np.array([0.0])) is None
    assert compare(np.array([complex(1, -0.0)]), np.array([complex(1, 0.0)])) is None

