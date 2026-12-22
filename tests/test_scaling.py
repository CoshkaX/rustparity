import json
import math
import xml.etree.ElementTree as ET
from typing import Dict, List

import numpy as np
import pytest

from rustparity import GenConfig, GenerationError, Generator, ScalePoint, ScalingReport, case_for_size, scale
from rustparity.cli import main
from rustparity.scaling import _fmt_size, _fmt_time, _interpolate


def rep(speedups, sizes=(10, 100, 1000, 10000)):
    r = ScalingReport("ref", "impl")
    for n, s in zip(sizes, speedups):
        r.points.append(ScalePoint(n, ref_seconds=s * 1e-6, impl_seconds=1e-6))
    return r


@pytest.mark.parametrize("speedups,kind", [
    ([2, 3, 4, 5], "always"), ([0.1, 0.5, 0.9, 0.99], "never"),
    ([0.5, 0.8, 2, 4], "faster_above"), ([2, 1.5, 0.5, 0.2], "faster_below"),
    ([0.5, 2, 0.8, 3], "faster_above"),
    ([1.01, 0.8, 0.5, 0.4], "never"),       # 1.01x is noise, not a crossover
    ([0.99, 1.02, 1.0, 0.97], "similar"),
    ([1.02, 0.5, 1.03, 2.0], "faster_above"),
])
def test_crossover_kind(speedups, kind):
    assert rep(speedups).crossover[0] == kind


def test_crossover_interpolation():
    k, n = rep([0.5, 0.8, 2, 4]).crossover
    # between 100 (0.8x) and 1000 (2x) on log-log axes
    expected = math.exp(math.log(100) + (0 - math.log(0.8)) * (math.log(1000) - math.log(100))
                        / (math.log(2) - math.log(0.8)))
    assert k == "faster_above" and n == pytest.approx(expected) and 100 < n < 1000
    # non-monotone: uses the LAST slow->fast transition (1000 -> 10000)
    assert 1000 < rep([0.5, 2, 0.8, 3]).crossover[1] < 10000
    assert 100 < rep([2, 1.5, 0.5, 0.2]).crossover[1] < 1000
    # noise points are skipped: crossover is between 100 (0.5x) and 10000 (2.0x)
    assert 100 < rep([1.02, 0.5, 1.03, 2.0]).crossover[1] < 10000
    # speedup exactly 1.0 at the faster point
    assert _interpolate(ScalePoint(10, 0.5, 1.0), ScalePoint(100, 1.0, 1.0)) == pytest.approx(100)


def test_verdict_and_formatting():
    assert "every measured size" in rep([2, 2, 2, 2]).verdict
    assert "from about" in rep([0.5, 0.8, 2, 4]).verdict
    assert "about the same" in rep([1.0, 1.01, 0.99, 1.0]).verdict
    assert ScalingReport("a", "b").crossover == ("unknown", None)
    assert _fmt_size(734.2) == "730" and _fmt_size(12345) == "12,000" and _fmt_size(7.4) == "7"
    assert _fmt_time(2.5e-3) == "2.5 ms" and _fmt_time(4e-8) == "40 ns" and _fmt_time(None) == "–"


def py_sum(xs: List[float]) -> float:
    total = 0.0
    for x in xs:
        total += x
    return total


def np_sum(xs: List[float]) -> float:
    return float(np.sum(np.asarray(xs, dtype=float))) if xs else 0.0


def test_scale_real_run():
    r = scale(py_sum, np_sum, [10, 1000, 20000], rtol=1e-9, atol=1e-6, min_time=0.01, repeat=2)
    assert r.ok, str(r)
    assert [p.size for p in r.points] == [10, 1000, 20000]
    assert all(p.ref_seconds > 0 and p.impl_seconds > 0 for p in r.points)
    assert "size" in str(r) and r.to_markdown().startswith("### ✅ Scaling")
    d = json.loads(r.to_json())
    assert d["ok"] and len(d["points"]) == 3 and d["crossover"]["kind"] in (
        "always", "never", "faster_above", "faster_below")


def test_scale_detects_mismatch_and_errors():
    def ref(xs: List[int]) -> int:
        return len(xs)

    def impl(xs: List[int]) -> int:
        return min(len(xs), 50)  # wrong above 50 elements

    r = scale(ref, impl, [10, 100], min_time=0.002, repeat=1)
    assert not r.ok
    assert r.points[0].mismatch is None and r.points[1].mismatch is not None
    assert r.points[1].speedup is not None  # still timed
    assert "MISMATCH" in str(r)

    def boom(xs: List[int]) -> int:
        if len(xs) > 10:
            raise OverflowError("too big")
        return len(xs)

    r = scale(ref, boom, [10, 100], min_time=0.002, repeat=1)
    assert not r.ok and r.points[1].error.startswith("impl raised OverflowError")
    assert r.points[1].speedup is None and "error" in str(r)


def test_scale_inputs():
    def two(a: List[float], b: List[float], k: int) -> int:
        return len(a) + len(b)
    c = case_for_size(two, 37, config=GenConfig(special_floats=False, edge_prob=0.0))
    assert len(c.args[0]) == 37 and len(c.args[1]) == 37 and isinstance(c.args[2], int)

    def scalar(x: int) -> int:
        return x
    with pytest.raises(GenerationError, match="make_input"):
        scale(scalar, scalar, [1])
    r = scale(scalar, scalar, [1, 5], make_input=lambda n: n, min_time=0.002, repeat=1)
    assert r.ok and [p.size for p in r.points] == [1, 5]
    with pytest.raises(ValueError):
        scale(scalar, scalar, [], make_input=lambda n: n)


def test_sized_generator_types():
    g = Generator(1, GenConfig(special_floats=False, edge_prob=0.0))
    assert len(g.sized(str, 5)) == 5 and len(g.sized(bytes, 5)) == 5
    assert len(g.sized(Dict[str, int], 20)) == 20
    a = g.sized(np.ndarray, 50)
    assert a.shape == (50,) and np.isfinite(a).all()
    assert len(g.sized(List[List[int]], 3)) == 3  # nested lists keep small random sizes
    with pytest.raises(GenerationError, match="distinct keys"):
        g.sized(Dict[bool, int], 10)


def test_svg_is_valid_and_labelled(tmp_path):
    r = rep([0.5, 0.8, 2, 4])
    svg = r.to_svg()
    root = ET.fromstring(svg)  # well-formed XML
    assert root.tag.endswith("svg")
    assert "crossover" in svg and "prefers-color-scheme: dark" in svg and "<title>" in svg
    path = tmp_path / "c.svg"
    r.save_svg(str(path))
    assert path.read_text(encoding="utf-8") == svg
    ET.fromstring(ScalingReport("a<b", "c&d").to_svg())  # no data + escaping


def test_cli_scale(tmp_path, capsys):
    mod = tmp_path / "sc.py"
    mod.write_text(
        "from typing import List\n"
        "def ref(x: List[int]) -> int: return sum(x)\n"
        "def good(x: List[int]) -> int: return sum(sorted(x))\n"
        "def bad(x: List[int]) -> int: return sum(x) + (1 if len(x) > 50 else 0)\n")
    svg = tmp_path / "out.svg"
    assert main(["scale", f"{mod}:ref", f"{mod}:good", "--sizes", "10,100", "--min-time", "0.002",
                 "--svg", str(svg), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    ET.fromstring(svg.read_text(encoding="utf-8"))
    assert main(["scale", f"{mod}:ref", f"{mod}:bad", "--sizes", "10,100", "--min-time", "0.002"]) == 1
    assert main(["scale", f"{mod}:ref", f"{mod}:good", "--sizes", "ten"]) == 2
