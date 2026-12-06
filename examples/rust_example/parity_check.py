"""Check the Rust port against the Python reference."""
import rp_example
import reference
from rustparity import Case, GenConfig, check

# Finite, moderate floats: summation order legitimately differs between
# implementations, so compare with a small tolerance.
cfg = GenConfig(special_floats=False, float_range=(-50.0, 50.0), max_len=64)
same_len = [Case(([1.0, 2.0], [3.0, 4.0])), Case(([], [])), Case(([1.0], [1.0, 2.0]))]

for name, kwargs in [
    ("dot", dict(inputs=same_len)),
    ("softmax", dict(n=1000, gen_config=cfg)),
    ("mean", dict(n=1000, gen_config=cfg)),
]:
    report = check(getattr(reference, name), getattr(rp_example, name), rtol=1e-9, atol=1e-12, **kwargs)
    print(report, end="\n\n")
