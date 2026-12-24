"""Exact tail-count formulas. No candidate table is used in these calculations."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import comb

from . import require


def layout(k):
    d = k - 3
    if d >= 15:
        p = min(t for t in range(3, d // 2 + 1) if 2 ** (t - 1) >= comb(d - t, 3))
        drops = 7 * (comb(p, 3) + comb(d - p, 3))
    elif d >= 2:
        drops = 7 * sum((x + 2) // 3 for x in (d // 2, d - d // 2))
    else:
        drops = 4 if d else 0
    return 15 * 2**k - 66 - 2 * drops, drops


def channels(k, j):
    """Histograms per sign for k >= 7. Each tail counts c >= 1, c >= 2, ..."""
    require(k >= 7 and 0 <= j <= 3, "tail formula range")
    _, h = layout(k)
    K = 1 << k
    if j == 0:
        unique = (K, K - 2, K - 4, K - 5, K - 6, K - 8, K - 8 - h)
        return unique, (unique,)
    if j == 1:
        return (
            (K - 3, K - 8, K - 8 - h),
            ((K - 1, K - 7, K - 8 - h), (K - 2, K - 3, K - 6), (K - 1, K - 5, K - 8)),
        )
    if j == 2:
        return (K - 8,), ((K - 4,), (K - 6,), (K - 4,))
    return (), ((),)


def encode(k, tail):
    n, _ = layout(k)
    K = 1 << k
    entries = []
    for t, (u, v) in enumerate(zip((K, *tail), (*tail, 0), strict=True)):
        require(u >= v, "nonmonotone tail")
        if u > v:
            entries.extend([((t + 1, t), u - v), ((t, t + 1), u - v)])
    failure = n - K - 2 * sum(tail)
    require(failure >= 0, "negative common mass")
    if failure:
        entries.append(((failure, failure), 1))
    return tuple(sorted(entries))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def one_gain(k, j, weights):
    """One-specimen error reduction from choosing the flags after the high bits.

    At k >= 7 a singleton fixed choice switches from flag 0 to flag 1 at
    prior odds 9:5. With two flags the same fixed pair is always optimal.
    """
    require(k >= 7 and j in (1, 2), "one-specimen formula range")
    u, v = sorted(weights, reverse=True)
    d = u - v
    first = min(v, d)
    second = min(v, 2 * d) - first
    if j == 2:
        loss = 2 * first
    elif 5 * d <= 4 * v:
        loss = 2 * first + second
    else:
        loss = first + 5 * second
    return Fraction(loss, (u + v) * layout(k)[0])


def two(k, best, options):
    """Balanced Bayes classification errors, using ordered tail inner products."""
    N, _ = layout(k)
    K = 1 << k
    increments = []
    before = 0
    for t in range(1, len(best) + 1):
        current = min(sum(z[:t]) for z in options)
        increments.append(current - before)
        before = current
    costs = (
        dot(best, best),
        min(dot(line, increments) for line in options),
        min(dot(i, j) for i, j in product(options, repeat=2)),
    )
    return tuple(Fraction((N - K) ** 2 + 2 * cost, 2 * N**2) for cost in costs)


def binary_error(k, t, n, weights):
    """Closed form when signal costs can only be zero or one."""
    u, v = weights
    N, _ = layout(k)
    K = 1 << k
    F = N - K - 2 * n
    total = 0
    for q in range(t + 1):
        subtotal = sum(comb(q, i) * min(u * 2**i, v * 2 ** (q - i)) for i in range(q + 1))
        total += comb(t, q) * n**q * F ** (t - q) * subtotal
    return Fraction(total, (u + v) * N**t)
