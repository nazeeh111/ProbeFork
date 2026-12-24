"""Exhaustively check the one-purchase integer inequalities on short word lists."""

from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement, product

from probefork.core import Table
from probefork.feedback import FeedbackOracle


def populations(n):
    for rows in combinations_with_replacement(range(8), n):
        size = max(Counter(rows).values())
        ones = tuple(sum(x >> j & 1 for x in rows) for j in range(3))
        mask = tuple(0 < v < n for v in ones)
        scores = []
        for j in range(3):
            cells = [[x for x in rows if x >> j & 1 == i] for i in (0, 1)]
            scores.append(sum(len(g) for g in cells if len(set(g)) == 1))
        # Buying a test never reduces the score of an immediate stop.
        yield rows, size, ones, mask, tuple(scores), max(scores)


def materialize(rows):
    return Table(len(rows), tuple(
        sum(((x >> j) & 1) << i for i, x in enumerate(rows)) for j in range(3)
    ))


def all_pairs(n):
    pairs = positive = nonmultiples = unequal = 0
    representatives = {}
    for a, b in product(populations(n), repeat=2):
        pairs += 1
        w = min(a[1], b[1])
        r = max(a[4][0] + b[4][0], a[4][1] + b[4][1], a[4][2] + b[4][2])
        known = a[5] + b[5]
        m = r if a[3] == b[3] else known
        c = r if a[2] == b[2] else known
        z = (c - m + w - 1) // w
        if not (r <= m <= c <= known and z <= 1 and c + 3*z <= r+n and c + w*z <= r + 2*w):
            raise ValueError((a, b, r, m, c, z))
        if c > m:
            positive += 1
            nonmultiples += (c - m) % w != 0
            unequal += a[1] != b[1]
        representatives.setdefault((a[1], b[1], r, m, c, known), (a[0], b[0]))
    for key, rows in representatives.items():
        planner = FeedbackOracle(*(materialize(x) for x in rows), classes=True)
        scores = tuple(planner.value(1, v).solved for v in ("raw", "mask", "counts", "known"))
        if key[2:] != scores:
            raise ValueError((key, rows, scores))
    return pairs, positive, nonmultiples, unequal, len(representatives)


def run():
    for n, expected in (
        (4, (108900, 5760, 2688, 2304, 73)),
        (5, (627264, 67680, 53040, 28224, 160)),
    ):
        actual = all_pairs(n)
        if actual != expected:
            raise ValueError((n, actual, expected))
        pairs, positive, nonmultiples, unequal, cases = actual
        print(f"N={n} over {pairs} ordered pairs. C>M in {positive} cases, "
              f"{nonmultiples} with nonmultiple gains, {unequal} with unequal caps. "
              f"Verified {cases} score and size tuples against FeedbackOracle.")


if __name__ == "__main__":
    run()
