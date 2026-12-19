"""Parity tests for the example crate, one per function, via the rustparity pytest plugin.

Run:  pytest examples/rust_example/test_parity.py
`mean` is excluded on purpose: its Rust version returns NaN for an empty list
where Python raises, which is the bug the README uses as an example.
"""
import reference
import rp_example

from rustparity import Case, GenConfig, parity_test, parity_tests

finite = GenConfig(special_floats=False)

# every function the two modules share, except the deliberately broken one
test_example = parity_tests(
    reference, rp_example,
    exclude=["mean"],
    rtol=1e-9, atol=1e-12, gen_config=finite,
)

# a single function with hand-picked inputs
test_dot_same_length = parity_test(
    reference.dot, rp_example.dot,
    inputs=[Case(([1.0, 2.0], [3.0, 4.0])), Case(([], [])), Case(([1.0], [1.0, 2.0]))],
)


def test_inputs_from_the_stub():
    """rp_example.pyi (installed as rp_example/__init__.pyi) gives the compiled functions type hints,
    so inputs can be generated for them even without a typed Python reference."""
    from rustparity import cases_from_signature

    cases = list(cases_from_signature(rp_example.dot, 20))
    assert all(len(c.args) == 2 and all(isinstance(x, list) for x in c.args) for c in cases)
