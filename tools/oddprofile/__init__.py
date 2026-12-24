"""Recover an odd binary population from indexed mean survivor counts.

Inputs use exact integers. Entry J of the summary is N times the mean
surviving set size when a uniform row supplies the readings on tests J.
Bit j of a response word is test j. Column identities are fixed.
"""

from __future__ import annotations

from math import isqrt


def _validate(values):
    size = len(values)
    if size == 0 or size & (size - 1) or any(type(x) is not int or x < 0 for x in values):
        raise ValueError("expected nonnegative integer counts on the whole cube")
    return size.bit_length() - 1


def _walsh(values):
    """Unnormalized transform. Squaring the operator multiplies by the size."""
    a = list(values)
    step = 1
    while step < len(a):
        for lo in range(0, len(a), step * 2):
            for i in range(lo, lo + step):
                v, w = a[i], a[i + step]
                a[i], a[i + step] = v + w, v - w
        step *= 2
    return a


def _subsets(a, multiplier):
    for bit in range(len(a).bit_length() - 1):
        mask = 1 << bit
        for j in range(len(a)):
            if j & mask:
                a[j] += multiplier * a[j ^ mask]
    return a


def moments(counts):
    """One histogram of full words to all sums of squared cell sizes."""
    _validate(counts)
    z = _subsets([x * x for x in _walsh(counts)], 1)
    return tuple(value >> j.bit_count() for j, value in enumerate(z))


def recover(summary, ones=None):
    """Return the full histogram, putting minority outcomes at one by default.

    Pass each test's actual number of ones to fix the orientation. Without
    these labels an independent reversal of each bit is unobservable.
    """
    width = _validate(summary)
    n = isqrt(summary[0])
    if n * n != summary[0] or n % 2 == 0:
        raise ValueError("expected the square of an odd population at the empty mask")
    squares = _subsets([v << j.bit_count() for j, v in enumerate(summary)], -1)
    if any(v < 0 or isqrt(v) ** 2 != v for v in squares):
        raise ValueError("incompatible second moments")
    if ones is None:
        ones = [(n - isqrt(squares[1 << i])) // 2 for i in range(width)]
    if len(ones) != width or any(type(v) is not int or not 0 <= v <= n for v in ones):
        raise ValueError("one valid marginal count per coordinate required")
    # For odd N the two candidate signs have different residues modulo four.
    # Only the parity of the number of ones in each singleton column is needed.
    odd = sum((v & 1) << j for j, v in enumerate(ones))
    coefficients = []
    for mask, square in enumerate(squares):
        magnitude = isqrt(square)
        residue = (n - 2 * (mask & odd).bit_count()) % 4
        if magnitude % 2 == 0:
            raise ValueError("invalid parity")
        coefficients.append(magnitude if magnitude % 4 == residue else -magnitude)
    if any(coefficients[1 << i] != n - 2 * v for i, v in enumerate(ones)):
        raise ValueError("marginals inconsistent with the supplied summaries")
    expanded = _walsh(coefficients)
    if any(x < 0 or x % len(summary) for x in expanded):
        raise ValueError("no nonnegative integer population has these measurements")
    return tuple(x // len(summary) for x in expanded)
