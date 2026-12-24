"""Translate the three Lean seeds and their parity extensions to Python tables."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from probefork.blind import alias_pair
from probefork.core import Table
from probefork.feedback import FeedbackOracle, ForecastInstrument

from . import census

# Detector masks, ordinary masks, changed names and four pooled optima at k=1.
SEEDS = (
    ("routing", 4, 12, 3, (2, 8), 4, (4, 8, 8, 8)),
    ("unnamed", 4, 12, 6, (2, 8), 2, (4, 8, 8, 8)),
    ("balance", 8, 240, 15, (97, 22, 170), 8, (2, 2, 4, 4)),
)


def require(value, *where):
    if not value:
        raise ValueError(where)


def tables(order, size, detector, ordinary):
    # Match names by the entire left word. The ordinary table order is
    # irrelevant as long as the same permutation is used on both arms.
    d = order - 1
    rows = []
    for row in range(size):
        shared = tuple((q >> row) & 1 for q in ordinary)
        for context in range(1 << d):
            bits = tuple((context >> j) & 1 for j in range(d))
            e = tuple(((n >> row) ^ context.bit_count()) & 1 for n in detector)
            rows.append((bits + shared + e[:1], bits + shared + e[1:]))
    rows.sort(key=lambda pair: (pair[0][-2::-1], pair[0][-1]))
    for side in range(2):
        yield Table(len(rows), tuple(
            sum(pair[side][j] << i for i, pair in enumerate(rows))
            for j in range(d + len(ordinary) + 1)
        ))


def fixed(left, right, k, family):
    named = True
    mismatch = left.m + 1
    a, b = left.rows(), right.rows()
    for length in range(left.m + 1):
        for tests in combinations(range(left.m), length):
            x, y = [[tuple(r[q] for q in tests) for r in rows] for rows in (a, b)]
            f, g = Counter(x), Counter(y)
            require(sorted(f.values()) == sorted(g.values()), family, k, tests, "profiles")
            if f != g:
                mismatch = min(mismatch, length)
            named &= [f[z] == 1 for z in x] == [g[z] == 1 for z in y]
    require(mismatch == k + 1, family, k, "first mismatch")
    require(named == (family != "unnamed"), family, k, "named certificates")


def words(rows):
    return Table(len(rows), tuple(sum(int(row[j]) << i for i, row in enumerate(rows))
                                  for j in range(len(rows[0]))))


def classes():
    # The single-purchase example has largest classes W+1 and W.
    # The three candidate tests have equal masks in the two settings.
    # The best choices are different. Both bounds use the smaller cap.
    for w in (1, 2, 3, 10, 101):
        a = words(["000"] * (w + 1) + ["100", "111"])
        b = words(["000"] * w + ["011", "110", "111"])
        for left, right in ((a, b), (b, a)):
            sizes = [max(x.bit_count() for x in t.blocks) for t in (left, right)]
            require(sorted(sizes) == [w, w + 1], w, "asymmetric capacities")
            solver = FeedbackOracle(left, right, classes=True)
            actual = [solver.value(1, v).solved for v in ("raw", "mask", "counts", "known")]
            require(actual == [w + 1, w + 1, 2 * w + 1, 2 * w + 1], w, "asymmetric scores")
        for k in range(1, 5):
            pair = alias_pair(k, w)
            solver = FeedbackOracle(*pair, classes=True)
            r, m, c = [solver.value(k + 1, v).solved for v in ("raw", "mask", "counts")]
            require((r, m, c) == (w << k, w << k, 2 * w << k), k, w, "alias scores")
            require((w + 3) * c == w * r + 3 * m + w * pair[0].n, k, w, "alias size")
            require(2 * c == r + m + (2 * w << k), k, w, "alias count")
    print("Whole-class controls passed for ten asymmetric pairs and twenty parity pairs")


def run():
    for family, n, a, b, old, changed, answers in SEEDS:
        for k in range(1, 5):
            repeat = 1 << (k - 1)
            left, right = tables(k, n, (a, b), old)
            f = (left.columns[-1] ^ right.columns[-1]).bit_count()
            require(f == repeat * changed, family, k, "changed")
            if family != "unnamed" and k >= 3:
                actual = [ForecastInstrument(k, arm, False, family).explicit()
                          for arm in ("left", "right")]
                require(actual == [left, right], family, k, "public tables")
            fixed(left, right, k, family)
            solver = FeedbackOracle(left, right)
            views = ("raw", "mask", "counts", "known")
            values = [solver.value(k + 1, v).solved for v in views]
            require(values == [repeat * s for s in answers], family, k, "pooled scores")
            early = [solver.value(k, v).solved for v in views]
            require(len(set(early)) == 1, family, k, "early disclosure")
            r, m, c, full = values
            require(m - r + 4 * (c - m) == n * repeat, family, k, "population")
            require(m - r + 2 * (c - m) == 2 << k, family, k, "prefix bound")
            if family == "unnamed":
                require(full - r == 2 * f > f, family, k, "factor two")
        print(f"{family} passed at orders 1 through 4")
    classes()
    census.run()


if __name__ == "__main__":
    run()
