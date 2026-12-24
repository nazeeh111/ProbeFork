"""All common-history diagnostic trees and the prescribed tie-independent policies."""

from functools import cache

from probefork.implicit import Implicit, shared_start

from . import require


def check_final(a, b, k):
    m, budget = k + 4, k + 1
    tests = [frozenset(word for word in a | b if (word >> j) & 1) for j in range(m)]
    whole = frozenset(a | b)

    def pareto(values):
        return tuple(
            sorted(
                point
                for point in values
                if not any(x >= point[0] and y >= point[1] and (x, y) != point for x, y in values)
            )
        )

    @cache
    def reach(live, remaining):
        attainable = {(int(len(live & a) == 1), int(len(live & b) == 1))}
        if remaining:
            for cut in tests:
                if live & cut and live - cut:
                    attainable.update(combine(live, cut, remaining))
        return pareto(attainable)

    def combine(live, cut, remaining):
        return {
            (i + u, j + v)
            for i, j in reach(live & cut, remaining - 1)
            for u, v in reach(live - cut, remaining - 1)
        }

    first = [combine(whole, cut, budget) for cut in tests]
    forced = [
        [max(score[arm] for score in possibilities) for possibilities in first] for arm in (0, 1)
    ]
    va, vb = map(max, forced)
    upper = max(x + y for x, y in zip(*forced, strict=True))
    require(upper == va + vb - 1 and va == vb + 1, "unexpected individual bounds")
    frontier = reach(whole, budget)
    reach.cache_clear()
    require(frontier == ((va - 1, vb), (va, vb - 1)), "unexpected common-history frontier")

    def execute(arm, live, history=()):
        action = shared_start(k, history, opening=arm)
        if action is None:
            return int(len(live & a) == 1), int(len(live & b) == 1)
        require(action not in dict(history) and len(history) < budget, "invalid common tree")
        low = (
            execute(arm, live - tests[action], history + ((action, 0),))
            if live - tests[action]
            else (0, 0)
        )
        high = (
            execute(arm, live & tests[action], history + ((action, 1),))
            if live & tests[action]
            else (0, 0)
        )
        return low[0] + high[0], low[1] + high[1]

    require(
        frontier == tuple(execute(arm, whole) for arm in ("right", "left")), "wrong attained scores"
    )
    require(
        Implicit(k, "left").branches() == Implicit(k, "right").branches(),
        "initial forecasts differ",
    )
    for u in range(13):
        for v in range(13):
            aware = u * va + v * vb
            start_only = max(u * x + v * y for x, y in zip(*forced, strict=True))
            common = max(u * x + v * y for x, y in frontier)
            require(common == start_only == aware - min(u, v), "wrong posterior decision cost")
    return {"forced": forced, "common_frontier": frontier}
