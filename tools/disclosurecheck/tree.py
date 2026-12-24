"""Exhaust the choices on the literal answer strings of the remaining tests.

Each repetition of a word carries one unit of prior mass. Strip a coordinate
after a purchase. Earlier coordinates are equal on a branch, so two complete
signatures on one arm agree there exactly when the stripped strings agree.
"""

from functools import cache

from . import VIEWS, require


def divide(words, j):
    zero, one = [], []
    for word in words:
        group = one if word[j] == "1" else zero
        group.append(word[:j] + word[j + 1 :])
    # For a fixed answer, deletion preserves lexicographic order.
    return tuple(zero), tuple(one)


def optimize(arms, budgets, openings=None):
    """Return maxima as (successes, measurements) and both informed totals."""
    left, right = (tuple(sorted(rows)) for rows in arms)
    mass = len(left) + len(right)
    # Every tree costs strictly less than this, including on failures.
    unit = 1 + mass * max(budgets)

    def decode(value):
        wins = (value + unit - 1) // unit
        tests = unit * wins - value
        require(0 <= wins <= mass and 0 <= tests < unit, "invalid objective")
        return wins, tests

    split = cache(divide)

    @cache
    def alone(rows, h):
        if not rows:
            return 0
        if rows[0] == rows[-1]:
            return len(rows) * unit
        best = 0
        if h:
            for j in range(len(rows[0])):
                zero, one = split(rows, j)
                if zero and one:
                    best = max(best, alone(zero, h - 1) + alone(one, h - 1) - len(rows))
        return best

    @cache
    def together(a, b, h):
        """At entry both arms still possible, before the new disclosure."""
        informed = alone(a, h) + alone(b, h)
        if not a or not b or not h:
            return (informed,) * 3
        paid = len(a) + len(b)
        stop = alone(a, 0) + alone(b, 0)
        if stop == paid * unit:
            return (stop,) * 3
        best = [stop] * 3
        same_mask = same_counts = True
        for j in range(len(a[0])):
            x, y = split(a, j)
            u, v = split(b, j)
            if bool(x and y) != bool(u and v):
                same_mask = False
            if (len(x), len(y)) != (len(u), len(v)):
                same_counts = False
            # Ignore globally constant answers. They leave the belief
            # unchanged, only delete a common coordinate and cost a turn.
            if (x or u) and (y or v):
                z = together(x, u, h - 1)
                o = together(y, v, h - 1)
                for i in range(3):
                    best[i] = max(best[i], z[i] + o[i] - paid)
        # If a current message identifies the arm, it can be remembered
        # thereafter, even if later messages happen to agree.
        if not same_mask:
            best[1] = informed
        if not same_counts:
            best[2] = informed
        require(best[0] <= best[1] <= best[2] <= informed, "observation order")
        return tuple(best)

    output = {}
    for h in budgets:
        values = together(left, right, h)
        single = alone(left, h), alone(right, h)
        totals = dict(zip(VIEWS, map(decode, (*values, sum(single))), strict=True))
        output[h] = totals, tuple(map(decode, single))
    if openings:
        # A separate optimization with no side message for two purchases,
        # followed by full information. On each census all words are distinct.
        # The actual Counts controller must attain this exact value and cost.
        def delayed(a, b, h):
            if h == 1 or not a or not b:
                return alone(a, h) + alone(b, h)
            best = alone(a, 0) + alone(b, 0)
            for j in range(len(a[0])):
                x, y = split(a, j)
                u, v = split(b, j)
                value = delayed(x, u, h - 1) + delayed(y, v, h - 1)
                best = max(best, value - len(a) - len(b))
            return best

        require(decode(delayed(left, right, 3)) == output[3][0]["counts"], "delayed disclosure")
        for arm, expected in zip((left, right), openings, strict=True):
            first = tuple(
                decode(sum(alone(group, 2) for group in split(arm, j)))[0]
                for j in range(len(arm[0]))
            )
            require(first == expected, "census forced starts")
        x, y = openings
        require(all(a < max(x) or b < max(y) for a, b in zip(x, y)), "common first test")
    split.cache_clear()
    alone.cache_clear()
    together.cache_clear()
    return output
