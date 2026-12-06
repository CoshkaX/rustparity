"""Pure-Python reference implementations."""
import math
from typing import List


def dot(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        raise ValueError("length mismatch")
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def softmax(xs: List[float]) -> List[float]:
    m = max(xs, default=float("-inf"))
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs)
