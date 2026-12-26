"""Certified smooth opening scores. No simulator, planner or floating-point imports."""

from __future__ import annotations

from fractions import Fraction
from functools import cache
from typing import NamedTuple

SCALE = 10**12


@cache
def interval(worlds: int, names: int, a: Fraction) -> tuple[int, int]:
    """Outward integer bounds on SCALE * 3s tanh(4(a-2n)/s)."""
    z = Fraction(4, worlds) * (a - 2 * names)
    if not isinstance(z, Fraction):
        raise TypeError("use an exact rational offset")
    x = 2 * abs(z)
    degree = 64
    if x >= degree + 2:
        raise ValueError("Taylor tail ratio must be less than one")
    term = lower = Fraction(1)
    for j in range(1, degree + 1):
        term *= x / j
        lower += term
    # The first omitted term times a geometric series bounds the entire tail.
    upper = lower + term * x / (degree + 1) / (1 - x / (degree + 2))

    def score(exp_x):
        return 3 * worlds * SCALE * (exp_x - 1) / (exp_x + 1)

    lo, hi = score(lower) // 1, -(-score(upper) // 1)
    return (lo, hi) if z >= 0 else (-hi, -lo)


class Bounds(NamedTuple):
    public: int
    lower: int
    upper: int
    fewest: int
    most: int


def optimum(actions: list[Bounds]) -> Bounds:
    """Include every action that could still maximize the exact smooth score."""
    best = max(x.lower for x in actions)
    possible = [x for x in actions if x.upper >= best]
    return Bounds(
        max(x.public for x in actions),
        best,
        max(x.upper for x in possible),
        min(x.fewest for x in possible),
        max(x.most for x in possible),
    )


def openings(n: int, columns: tuple[int, ...], h: int, a: Fraction) -> list[Bounds]:
    """Maximize public wins and smooth score separately, over all informative splits.

    A state consists of one live-name mask per setting. Only the two versions
    of e differ, and the uninstalled control is never available to the tree.
    """
    *ordinary, x, y, _ = columns
    tests = [(c, c) for c in ordinary] + [(x, y)]
    full = (1 << n) - 1

    def actions(left, right, remaining):
        for u, v in tests:
            yes = left & u, right & v
            no = left & ~u, right & ~v
            if not any(yes) or not any(no):
                continue
            p, q = solve(*yes, remaining - 1), solve(*no, remaining - 1)
            yield Bounds(*(i + j for i, j in zip(p, q, strict=True)))

    @cache
    def solve(left, right, remaining):
        if remaining and (choices := list(actions(left, right, remaining))):
            return optimum(choices)
        s = left.bit_count() + right.bit_count()
        names = (left | right).bit_count()
        wins = s if names == 1 else 0
        return Bounds(wins, *interval(s, names, a), wins, wins)

    if h < 1:
        raise ValueError("an opening requires a positive budget")
    result = list(actions(full, full, h))
    solve.cache_clear()
    if len(result) != len(tests):
        raise ValueError("all root actions must be informative")
    return result
