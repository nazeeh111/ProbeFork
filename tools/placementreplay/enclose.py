"""Integer intervals for the exact-real scores of the smooth scalar heads."""

from functools import lru_cache
from math import factorial

import numpy as np

from tools.unknownreplay.grid import LAYERS, NEXT, POWER

from . import require

SCALE = 10**16
UNIT = SCALE // 10**6
B = 1 << 120
TAIL = (2 * B - 1) // (2**25 * factorial(25)) + 1


@lru_cache(maxsize=120000)
def lower(weights, s, q):
    """Enclose 3s*tanh(4*(a/s+b*q/(8s)+c)) in two consecutive integer ticks."""
    if not s:
        return 0
    a, b, c, den = weights
    z = 8 * (a + c * s) + b * q
    x = abs(z)
    divisor = s * den
    maximum = 3 * s * SCALE
    if x >= 64 * divisor:
        # exp(x/divisor) > 2^64 and 2*maximum < 2^64.
        return maximum - 1 if z > 0 else -maximum
    # Enclose exp(x/(128*divisor)) on [0, 1/2] by directed rounding.
    lo = hi = left = right = B
    for k in range(1, 25):
        d = 128 * divisor * k
        left = (left * x) // d
        right = (right * x + d - 1) // d
        lo += left
        hi += right
    hi += TAIL
    for _ in range(7):
        lo = lo * lo // B
        hi = (hi * hi + B - 1) // B
    # tanh(t/2) = (exp(t)-1)/(exp(t)+1).
    bottom = maximum * (lo - B) // (lo + B)
    top = (maximum * (hi - B) + hi + B - 1) // (hi + B)
    require(0 <= bottom <= top <= bottom + 1, "inconclusive leaf interval")
    return bottom if z >= 0 else -top


def descriptors(g, masked):
    # q/16 is the real intersection or its mean after independent relabeling.
    q = g.a * g.b if masked else 16 * g.matched
    values, at = np.unique(257 * g.w + q, return_inverse=True)
    return [divmod(int(v), 257) for v in values], at.reshape(g.w.shape)


def verify(g, cells, mode, weights, rounded):
    """Prove the six-decimal bins via independent integer Bellman backups."""
    ratios = [float(x).as_integer_ratio() for x in weights]
    den = max(d for _, d in ratios)
    exact = tuple(x * (den // d) for x, d in ratios) + (den,)
    distinct, index = cells
    base = np.array([lower(exact, s, q) for s, q in distinct], np.int64)[index]
    future = base.copy()
    margin = UNIT // 2
    possible = np.empty(g.legal.shape[:2], np.uint8)
    for d in (2, 1, 0):
        sl = LAYERS[d]
        valid = g.legal[:, sl]
        a, b = NEXT[sl, :, 0], NEXT[sl, :, 1]
        price = future[:, a] + future[:, b]
        center = UNIT * rounded[:, sl].astype(np.int64)
        error = np.where(valid, np.abs(price - center), 0)
        # A depth-three tree has at most eight leaves. Max never widens
        # the largest interval among its alternatives.
        width = 2 ** (3 - d)
        margin = min(margin, UNIT // 2 - int(error.max()) - width)
        best = np.where(valid, price, -100 * SCALE).max(axis=2)
        possible[:, sl] = (valid & (price + width >= best[:, :, None])) @ POWER
        if mode == "near" or d == 0:
            continue
        if mode == "next" and d == 1:
            price = base[:, a] + base[:, b]
            best = np.where(valid, price, -100 * SCALE).max(axis=2)
        future[:, sl] = np.where(best == -100 * SCALE, base[:, sl], best)
    require(margin > 0, "unresolved quantization boundary", mode, margin)
    return margin, possible
