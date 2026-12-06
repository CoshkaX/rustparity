from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from rustparity import Case, Generator, assert_parity, cases_from_signature, check
from rustparity.cli import main


def ref_sum(xs: List[float]) -> float:
    total = 0.0
    for x in xs:
        total += x
    return total


def impl_sum(xs: List[float]) -> float:
    return float(np.sum(np.asarray(xs, dtype=float))) if xs else 0.0


def buggy_mean(xs: List[float]) -> float:
    return sum(xs) / max(len(xs) - 1, 1)  # off-by-one


def test_pass_with_generated_inputs():
    r = check(ref_sum, impl_sum, n=300, rtol=1e-6, atol=1e-6)
    assert r.ok, str(r)
    assert r.n_cases == 300 and r.speedup is not None


def test_detects_bug():
    def ref_mean(xs: List[float]) -> float:
        return sum(xs) / len(xs)
    r = check(ref_mean, buggy_mean, n=100)
    assert not r.ok and r.mismatches
    assert "FAIL" in str(r)
    with pytest.raises(AssertionError):
        r.assert_ok()


def test_exception_handling():
    def a(x: int) -> int:
        if x < 0:
            raise ValueError("neg")
        return x

    def b(x: int) -> int:
        if x < 0:
            raise OverflowError("neg")
        return x

    def c(x: int) -> int:
        return x

    assert not check(a, b, inputs=[-1, 2]).ok
    assert check(a, b, inputs=[-1, 2], exceptions="any").ok
    r = check(a, c, inputs=[-1])
    assert r.mismatches[0].kind == "raised_only_in_ref"


def test_inputs_forms_and_kwargs():
    def f(a, b=1):
        return a * b
    assert check(f, f, inputs=[3, (2, 5), Case((2,), {"b": 7})], bench=False).n_cases == 3


def test_mutation_isolated():
    def mutates(xs: List[int]) -> int:
        xs.append(1)
        return len(xs)
    assert check(mutates, mutates, inputs=[([1, 2],)], bench=False).ok


def test_generator_types_and_determinism():
    def f(a: int, b: Optional[str], c: Tuple[int, float], d: Dict[str, List[bool]], e: np.ndarray) -> None: ...
    c1 = list(cases_from_signature(f, 50, seed=7))
    c2 = list(cases_from_signature(f, 50, seed=7))
    assert repr(c1) == repr(c2)
    assert all(isinstance(c.args[4], np.ndarray) for c in c1)


def test_generator_typed_array():
    import numpy.typing as npt
    def f(x: npt.NDArray[np.int32]) -> None: ...
    arrs = [c.args[0] for c in cases_from_signature(f, 20)]
    assert all(a.dtype == np.int32 for a in arrs)


def test_missing_hints_error():
    def f(x): ...
    with pytest.raises(TypeError, match="without type hints"):
        list(cases_from_signature(f, 1))
    with pytest.raises(TypeError):
        Generator().value(set)


def test_assert_parity():
    assert_parity(ref_sum, impl_sum, inputs=[([1.0, 2.0],)])


def test_cli(tmp_path, capsys):
    mod = tmp_path / "m.py"
    mod.write_text(
        "from typing import List\n"
        "def ref(x: List[int]) -> int: return sum(x)\n"
        "def good(x: List[int]) -> int: return sum(sorted(x))\n"
        "def bad(x: List[int]) -> int: return sum(x) + (1 if len(x) > 3 else 0)\n"
    )
    assert main([f"{mod}:ref", f"{mod}:good", "-n", "50"]) == 0
    assert main([f"{mod}:ref", f"{mod}:bad", "-n", "50", "--no-bench"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_mismatches_deduplicated():
    def a(x: int) -> int:
        return 0
    def b(x: int) -> int:
        return 1
    r = check(a, b, inputs=[1, 1, 1, 2], bench=False)
    assert r.n_mismatches == 4 and len(r.mismatches) == 2
