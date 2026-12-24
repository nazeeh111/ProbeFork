"""Exhaust the adaptive decision problem directly, using only the two finite supports.

There is no designated set of preferred tests here. At the next reading all
informative tests are allowed, including tests not selected in any candidate
structured strategy. Stopping is allowed after every history.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import gcd

from tools.highstarts.construction import rows

from . import require


def outcomes(cells):
    """Pool only outputs giving exactly the same two integer likelihoods."""
    return tuple(sorted(Counter(cells).items()))


def candidates(k):
    paired = tuple(rows(k))
    n, m = len(paired), k + 4
    a, b = map(set, zip(*paired, strict=True))
    require(len(a) == len(b) == n, "full response words must be distinct")
    require(all(0 <= w < 1 << m for w in a | b), "response outside test width")
    return a, b


def fixed_batches(a, b, m, budget):
    """All predetermined batches, including those omitting informative coordinates.

    An early stop in a fixed batch can be simulated by ignoring later bits.
    We nevertheless include all shorter batches in the comparison.
    """
    channels = {}
    for size in range(budget + 1):
        for tests in combinations(range(m), size):
            mask = sum(1 << j for j in tests)
            x, y = (Counter(w & mask for w in support) for support in (a, b))
            counts = outcomes((x[z], y[z]) for z in x.keys() | y.keys())
            channels.setdefault(counts, tests)
    return tuple(channels)


def risk(n, trials, weights, amount):
    return Fraction(amount, sum(weights) * n**trials)


def feedback(channels, n):
    """Choose a new fixed batch after each full prior transcript."""

    @cache
    def classify(t, u, v):
        if not t or not u or not v:
            return min(u, v)
        common = gcd(u, v)
        if common > 1:
            return common * classify(t, u // common, v // common)
        return min(
            sum(count * classify(t - 1, u * x, v * y) for (x, y), count in experiment)
            for experiment in channels
        )

    return lambda trials, weights: risk(n, trials, weights, classify(trials, *weights))


def precommit(channels, n, weights):
    """Fix both batches before the first sample, allowing different batches."""
    a, b = weights
    mistake = min(
        sum(
            count * frequency * min(a * x * p, b * y * q)
            for ((x, y), count), ((p, q), frequency) in product(first, second)
        )
        for first, second in product(channels, repeat=2)
    )
    return risk(n, 2, weights, mistake)


def adaptive(a, b, m, budget):
    """Bayes recursion over every possible next split of a response-word set.

    Each bit of a support mask denotes a complete binary response word. A
    repeated or constant test cannot change this set. No query is required
    when the current specimen cannot improve the posterior.
    """
    n = len(a)
    first, second = (sum(1 << w for w in support) for support in (a, b))
    full = first | second
    tests = [sum(1 << w for w in a | b if (w >> j) & 1) for j in range(m)]

    @cache
    def options(live):
        x, y = (live & first).bit_count(), (live & second).bit_count()
        children = [(s, live ^ s) for col in tests if 0 < (s := col & live) < live]
        return x, y, children

    @cache
    def fresh(t, u, v):
        if not t or not u or not v:
            return min(u, v)
        common = gcd(u, v)
        if common > 1:
            return common * fresh(t, u // common, v // common)

        @cache
        def visit(live, left):
            x, y, splits = options(live)
            best = fresh(t - 1, u * x, v * y)
            if left and best:
                for yes, no in splits:
                    best = min(best, visit(yes, left - 1) + visit(no, left - 1))
            return best

        answer = visit(full, budget)
        visit.cache_clear()
        return answer

    return lambda trials, weights: risk(n, trials, weights, fresh(trials, *weights))
