"""Check the independent optima against the paper before loading any package code."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q

from .direct import Experiment, Line, Table, family, require, seeds


CHANNELS = ("flip", "erase")
GRID = {Q(0), Q(1, 1000), Q(1, 6), Q(1, 4), Q(1, 3), Q(1, 2), Q(999, 1000), Q(1)}


def cases():
    yield from seeds()
    for k in range(3, 8):
        for guarded in (False, True):
            yield family(k, guarded)


def claimed(table):
    """Predictions checked only after the independent optimizer has run."""
    n, k = table.size, table.order
    if k == 2:
        return [(3 if n == 30 else 6, 0)]
    if table.name.startswith("core"):
        return [(n, n)]
    if k == 3:
        return [(24, 2)]
    if k == 4:
        return [(44, 4), (42, 12), (40, 18)]
    return [(n + 8, n - 56), (n + 6, n - 44), (n + 2, n - 28), (n, n - 22)]


@dataclass
class Audit:
    table: Table
    pieces: dict[str, list[tuple[Q, Q, Line]]]
    values: dict[tuple[str, Q], tuple[Q, Q]]
    fixed: dict[tuple[str, Q], tuple[Q, Q]]
    receipt: dict


def independent(table: Table) -> Audit:
    experiment = Experiment(table)
    pieces = {ch: experiment.intervals(ch) for ch in CHANNELS}
    known = [experiment.known(i) for i in range(2)]
    expected = claimed(table)
    grid, knots = set(GRID), {Q(0), Q(1)}
    for ch, intervals in pieces.items():
        require([line[:2] for _, _, line in intervals] == expected, (table.name, ch, intervals))
        for lo, hi, line in intervals:
            knots.update((lo, hi))
            grid.update(((2 * lo + hi) / 3, (lo + 2 * hi) / 3))
        if table.order == 7:
            # Force the actual prescribed first test, without reducing to order six.
            require(experiment.intervals(ch, first=5) == intervals, "prefix changed an open segment")
    values, fixed = {}, {}
    for x in sorted(grid | knots):
        for ch in CHANNELS:
            key = ch, x
            count, cost = values[key] = experiment.solve(ch, x).at(x)
            require(count == max(r + s*x for r, s in expected), (table.name, key, count))
            for lo, hi, line in pieces[ch]:
                if lo < x < hi:
                    require(line.at(x) == values[key], (table.name, key, line))
                elif x in (lo, hi):
                    require(cost <= line.at(x)[1], "point costs exceed a feasible policy")
            if table.order == 7:
                fixed[key] = experiment.solve(ch, x, first=5).at(x)
                require(fixed[key][0] == count and fixed[key][1] >= cost, (table.name, key))
                if x != 0:
                    require(fixed[key] == values[key], (table.name, key, "prefix cost"))
            if table.order == 2:
                initial, saving, perfect = (112, 7, 105) if table.size == 30 else (228, 17, 188)
                price = initial - (saving * x if ch == "erase" else 0)
                require(cost == (perfect if x == 1 else price), (table.name, key, cost))
        require(values["flip", x][1] >= values["erase", x][1], "negative erasure saving")
    if table.order >= 3:
        require(pieces["flip"] == pieces["erase"], "family channel curves differ")
        require(all(values["flip", x] == values["erase", x] for x in knots), "point costs")
        arm_max = table.size - 11 if table.name.startswith("guard") else table.size
        known_counts = [arm_max, arm_max]
    else:
        known_counts = [2, 1] if table.size == 30 else [3, 4]
    require([total for total, _ in known] == known_counts, (table.name, known))
    if table.name == "seed38":
        require(values["erase", Q(1, 2)] == (6, Q(439, 2)), "midpoint cost")
        require(pieces["erase"][0][2].at(1)[1] == 211, "wrong erasure limit")
    if table.name == "guard6":
        require(values["flip", Q(1, 4)][0] == 165, "quarter example")

    # Store a common success curve, with separate erasure prices only if different.
    receipt = {
        "n": table.size,
        "histories": experiment.history_count,
        "known": known,
        "strengths": len(grid | knots),
        "open": [[lo, hi, *line] for lo, hi, line in pieces["flip"]],
        "points": [[x, *values["flip", x]] for x in sorted(knots)],
    }
    if pieces["erase"] != pieces["flip"]:
        receipt["erase_open"] = [[lo, hi, *line] for lo, hi, line in pieces["erase"]]
    if fixed:
        require(fixed["flip", 0] == fixed["erase", 0], "unequal raw prefix prices")
        receipt["prefix_cost_at_zero"] = fixed["flip", 0][1]
    return Audit(table, pieces, values, fixed or values, receipt)
