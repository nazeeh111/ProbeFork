"""Equal-prior control by direct recursion on two sets of surviving names."""

from __future__ import annotations

from functools import cache
from math import comb

from . import RULES, bits, check, survivor, table
from .dynamic import full as rolling

MODES = ("left", "right", "raw", "counts", "known")


def add(a, b, charge=0):
    """Values are (success count, negative cost), ordered lexicographically."""
    return a[0] + b[0], a[1] + b[1] - charge


def display(v):
    return [v[0], -v[1]]


class Direct:
    """One arm, including tied complete words on the base instrument."""

    def __init__(self, words, width):
        self.full = (1 << len(words)) - 1
        self.columns = bits(words, width)
        self.best = cache(self._best)

    def buy(self, live, h, col):
        x = live & col
        return add(self.best(x, h - 1), self.best(live ^ x, h - 1), live.bit_count())

    def _best(self, live, h):
        n = live.bit_count()
        active = [col for col in self.columns if 0 < live & col < live]
        if not active:
            return n, 0
        if h == 0:
            return 0, 0
        return max([(0, 0)] + [self.buy(live, h, col) for col in active])

    def q(self, live, h, used):
        if h == 0:
            return {}
        return {
            j: self.buy(live, h, col) for j, col in enumerate(self.columns) if not used >> j & 1
        }


def local(t, b, rule):
    """Optimize the two hidden-arm regimes on explicit names.

    A payment is charged to every name in the live set of each arm. Only
    the terminal verifier may distinguish the arms in the raw regime.
    """
    words = table(t, b, rule)
    left, right = (Direct(words[arm], 6 + t) for arm in ("left", "right"))
    budget = t + 3
    n = left.full.bit_count()
    pairs = tuple(zip(left.columns, right.columns, strict=True))
    informative_menus = 0
    last_conflicts = 0

    @cache
    def both(x, y, h):
        nonlocal informative_menus, last_conflicts
        na, nb = x.bit_count(), y.bit_count()
        stop = (int(na == 1) + int(nb == 1), 0)
        if not h:
            return stop, stop
        check(na == nb, "arm sizes diverged before the final test")
        if na <= 1:
            return stop, stop
        raw = counts = stop
        distinguish = False
        for ca, cb in pairs:
            p, q = x & ca, y & cb
            if p.bit_count() != q.bit_count():
                distinguish = True
            if (p == 0 and q == 0) or (p == x and q == y):
                continue
            a0, b0 = both(x ^ p, y ^ q, h - 1)
            a1, b1 = both(p, q, h - 1)
            raw = max(raw, add(a0, a1, na + nb))
            counts = max(counts, add(b0, b1, na + nb))
        if distinguish:
            check(h == 1, "forecast identifies arm too early")
            informative_menus += 1
            counts = add(left.best(x, h), right.best(y, h))
            last_conflicts += int(counts[0] > raw[0])
        if h == 1:
            check(counts == add(left.best(x, h), right.best(y, h)), "last decision")
        return raw, counts

    raw, counts = both(left.full, right.full, budget)
    a = left.best(left.full, budget)
    c = right.best(right.full, budget)
    known = add(a, c)
    check(raw <= counts <= known, "information order")
    check(raw[0] == counts[0] and last_conflicts == 0, "forecast changed success")
    record = {"rows": n, "forecasts": informative_menus, "conflicts": last_conflicts}
    record.update(
        {mode: display(v) for mode, v in zip(MODES, (a, c, raw, counts, known), strict=True)}
    )
    both.cache_clear()
    left.best.cache_clear()
    right.best.cache_clear()
    return record


def prefix(local_tables, t=32, b=16):
    """Cost includes the compulsory purchase of t-3 tags before residual control."""
    check(t >= 3, "prefix too short")
    out = {"rows": 0, **{mode: [0, 0] for mode in MODES}}
    for q in range(t - 2):
        unit = local_tables[str(min(4, max(-1, b - q)))]
        repeats = comb(t - 3, q)
        out["rows"] += repeats * unit["rows"]
        for mode in MODES:
            size = unit["rows"] * (1 if mode in ("left", "right") else 2)
            solved, cost = unit[mode]
            out[mode][0] += repeats * solved
            out[mode][1] += repeats * (cost + size * (t - 3))
    return out


def example():
    """After tags 000, test 3 positive and masked test negative, one purchase remains."""
    hist = ((5, 0), (6, 0), (7, 0), (3, 1), (8, 0))
    menus = []
    data = table(3, 3, "distance")
    for arm in ("left", "right"):
        words = data[arm]
        cols = bits(words, 9)
        live = survivor(cols, len(words), hist)
        branch = [
            [(live & ~cols[j]).bit_count(), (live & cols[j]).bit_count()] for j in (0, 1, 2, 4)
        ]
        menus.append(branch)
    check(
        menus == [[[5, 2], [3, 4], [2, 5], [1, 6]], [[5, 2], [3, 4], [2, 5], [2, 5]]],
        "cost example",
    )
    return {"history": [list(x) for x in hist], "tests": [0, 1, 2, 4], "forecasts": menus}


def run():
    result = {"example": example()}
    for rule in RULES:
        units = {str(b): local(3, b, rule) for b in range(-1, 5)}
        large = prefix(units)
        for b in range(-1, 5):
            check_table = rolling(3, b, rule)
            for mode in MODES:
                check(units[str(b)][mode] == check_table[mode], "different local optima", b, mode)
        short = [local(t, b, rule) for t in (1, 2) for b in range(t + 1)]
        for b in range(5):
            full = local(4, b, rule)
            reduced = prefix(units, 4, b)
            for mode in MODES:
                check(full[mode][0] == reduced[mode][0], "prefix loses successes", mode)
                check(full[mode][1] <= reduced[mode][1], "prefix cost", mode)
        expected = 2 * comb(29, 13) if rule == "distance" else 0
        check(large["known"][0] - large["raw"][0] == expected, "deficit")
        result[rule] = {"local": units, "prefix": large, "small_controls": len(short) + 5}
    return result
