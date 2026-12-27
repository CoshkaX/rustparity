"""0.7.1: ``==`` that is no yes or no, and xarray objects."""

import numpy as np
import pytest

from rustparity import check
from rustparity.compare import Tolerance, compare

STRICT = Tolerance(strict_types=True)


class Elementwise:
    """Compares element by element and returns another of its kind, like xarray.Dataset."""

    def __init__(self, *values):
        self.values = values

    def __eq__(self, other):
        return Elementwise(*(x == y for x, y in zip(self.values, other.values)))

    __hash__ = None


class Answers:
    def __init__(self, answer):
        self.answer = answer

    def __eq__(self, other):
        return self.answer

    __hash__ = None


def boxed(value):
    out = np.empty(1, object)
    out[0] = value
    return out


def test_elementwise_equality_is_no_match():
    d = compare(Elementwise(1, 2), Elementwise(3, 4))
    assert d.reason == "not comparable (== returns a Elementwise, not True or False)"
    same = Elementwise(1, 2)
    assert compare(same, same) is None  # the very same object
    assert compare([Elementwise(1)], [Elementwise(2)]).path == "$[0]"


@pytest.mark.parametrize("answer, match", [
    (True, True), (False, False), (1, True), (0, False), (np.True_, True), (np.False_, False),
    (np.array([True]), True), (np.array([False]), False), (np.array(True), True),
    ([True], False), ([False], False), ("no", False), (None, False), (np.array([True, True]), False),
])
def test_answers_of_eq(answer, match):
    assert (compare(Answers(answer), Answers(answer)) is None) is match


def test_objects_in_object_arrays():
    assert compare(boxed(Elementwise(1)), boxed(Elementwise(2))) is not None
    assert compare(boxed([1]), boxed([True])) is not None  # as outside an array
    assert compare(boxed((1.0,)), boxed((1.0 + 1e-13,))) is None
    assert compare(boxed("a"), boxed("a")) is None


@pytest.fixture
def xr():
    return pytest.importorskip("xarray")


def test_dataset_values(xr):
    a = xr.Dataset({"a": ("x", [1.0, 2.0]), "b": 3}, coords={"x": [10, 20]})
    assert compare(a, a.copy(deep=True)) is None
    assert compare(a, a.assign(a=a["a"] + 1e-13)) is None
    d = compare(a, a.assign(a=("x", [1.0, 9.0])))
    assert d.path == "$['a'][1]"
    assert compare(a, a.assign_coords(x=[10, 21])).path == "$.coords['x'][1]"
    assert "variables differ" in compare(a, a.drop_vars("b")).reason
    assert "coordinates differ" in compare(a, a.drop_vars("x")).reason
    assert "type Dataset vs dict" in compare(a, {"a": 1}).reason
    assert compare({"r": [a]}, {"r": [a.assign(b=4)]}).path == "$['r'][0]['b']"


def test_dataarray(xr):
    a = xr.DataArray([[1.0, np.nan]], dims=("x", "y"), coords={"y": [0.1, 0.2]}, name="t", attrs={"unit": "K"})
    assert compare(a, a.copy(deep=True)) is None
    assert compare(a, a.copy(deep=True), Tolerance(equal_nan=False)) is not None
    assert compare(a, a.T).reason.startswith("dimensions")
    assert compare(a, a.assign_coords(y=[0.1, 0.3])).path == "$.coords['y'][1]"
    assert compare(a, a.rename("other")) is None
    assert compare(a, a.rename("other"), STRICT).path == "$.name"
    assert compare(a, a.assign_attrs(unit="C")) is None
    assert compare(a, a.assign_attrs(unit="C"), STRICT).path == "$.attrs['unit']"
    assert compare(a, a.astype("f4")) is None
    assert compare(a, a.astype("f4"), STRICT) is not None
    assert compare(xr.DataArray(1.0), xr.DataArray(2.0)) is not None


def test_dataarray_against_a_plain_array(xr):
    a = xr.DataArray([1.0, 2.0], dims="x")
    assert compare(a, a.values) is None
    assert compare(a.values, a) is None
    assert compare(a, np.array([1.0, 3.0])).path == "$[1]"
    assert compare(a, a.values, STRICT) is not None
    assert compare(a, a.to_dataset(name="q")) is not None
    assert compare(a, None) is not None


def test_a_variable_may_have_the_name_of_an_attribute(xr):
    a = xr.Dataset({"size": ("x", [1]), "coords": ("x", [2])})
    assert compare(a, a.copy(deep=True)) is None
    assert compare(a, a.assign(coords=("x", [3]))).path == "$['coords'][0]"


def test_values_that_cannot_be_read(xr):
    class Closed(xr.DataArray):
        __slots__ = ()

        @property
        def data(self):
            raise RuntimeError("file is closed")

    assert compare(Closed([1]), Closed([1])).reason == "not comparable (RuntimeError: file is closed)"


def test_changing_a_dataset_in_place_is_noticed(xr):
    def ref(d):
        return 1

    def impl(d):
        d["a"][0] = 9
        return 1

    report = check(ref, impl, inputs=[(xr.Dataset({"a": ("x", [1.0, 2.0])}),)], bench=False)
    assert [m.kind for m in report.mismatches] == ["mutation"]
    assert check(ref, ref, inputs=[(xr.Dataset({"a": ("x", [1.0])}),)], bench=False).ok
