"""Bound analytic smooth regret on the observed four-purchase Plan failures.

All bounds use integers and the stored binary64 weights as exact rationals.
This is a post hoc diagnostic. It never changes the deployed model.
"""

from fractions import Fraction
from functools import cache

from .measurements import check

Q = 10**24
STEP = Q // 10**6


def up(p, q):
    return -(-p // q)


def utility(s, n, abc):
    """Enclose Q times total smooth score at one nonempty terminal cell."""
    a, b, c = abc
    y = 8 * (a + 2 * b * (s - n) + c * s) / s
    u, v = abs(y).as_integer_ratio()
    # Sum exp(|y|) through order 80. Bound the remaining terms geometrically.
    check(u < 82 * v, "exponential outside supported interval")
    lo = hi = lower = upper = Q
    for j in range(1, 81):
        lower = lower * u // (j * v)
        upper = up(upper * u, j * v)
        lo += lower
        hi += upper
    hi += up(upper * u * 82, 81 * (82 * v - u))
    left = 3 * s * Q * (lo - Q) // (lo + Q)
    right = up(3 * s * Q * (hi - Q), hi + Q)
    check(0 <= right - left < Q // 10**15, "insufficient precision")
    return (left, right) if y >= 0 else (-right, -left)


def certify(words, params, stop):
    """Return public optimum, smooth gap bound, and all eligible public counts."""
    coeff = tuple(map(Fraction, params))
    a, b, c = coeff
    for mass, repeats in ((1, 0), (2, 1), (2, 0), (4, 2)):
        check((a + 2 * b * repeats + c * mass > 0) == (mass - repeats == 1), "incorrect sign")

    @cache
    def score(s, n):
        return utility(s, n, coeff)

    @cache
    def recurse(worlds, remaining):
        # Each row is (public optimum, smooth lower, smooth upper,
        # best smooth upper at public optimum, least and most public wins
        # across potential smooth choices within a rounding unit).
        values = []
        if remaining:
            for j in range(7):
                yes = frozenset(w for w in worlds if words[w] & (1 << j))
                if not yes or yes == worlds:
                    continue
                low = recurse(worlds - yes, remaining - 1)
                high = recurse(yes, remaining - 1)
                values.append(tuple(x + y for x, y in zip(low, high, strict=True)))
        if not values or stop:
            size = len(worlds)
            names = len({w % 16 for w in worlds})
            wins = size if names == 1 else 0
            lo, hi = score(size, names)
            values.append((wins, lo, hi, hi, wins, wins))
        bound = max(r[0] for r in values)
        lower = max(r[1] for r in values)
        upper = max(r[2] for r in values)
        target = max(r[3] for r in values if r[0] == bound)
        # This superset includes exact maximizing actions and any choice
        # after rounding each true action score to integer millionths.
        possible = [r for r in values if r[2] >= lower - STEP]
        return bound, lower, upper, target, min(r[4] for r in possible), max(r[5] for r in possible)

    optimum, lower, _, target, least, most = recurse(frozenset(range(32)), 4)
    recurse.cache_clear()
    return optimum, (lower - target) // STEP, least, most


def investigate(rows, params, instruments):
    out = {}
    for record in rows:
        key, which = record["id"], record["runs"]["4"]
        target = which["limits"]["public"]
        labels = [
            label
            for label, tree in which["runs"].items()
            if label.startswith("plan-") and tree["public"].bit_count() < target
        ]
        if not labels:
            continue
        optimum = target
        cases = {}
        for label in labels:
            solutions = [certify(instruments[key], params[label], stop) for stop in (False, True)]
            check(all(t[0] == optimum for t in solutions), "second optimum", key)
            trial = which["runs"][label]
            price = which["limits"]["public_openings"][trial["tree"][0]][0]
            cases[label] = {
                "opening_loss": optimum - price,
                "public": trial["public"].bit_count(),
                "split": solutions[0][1:],
                "allow_stop": solutions[1][1:],
            }
        out[key] = {"public_optimum": optimum, "fits": cases}
    return out
