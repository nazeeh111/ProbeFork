"""Two clarification bits can be necessary at width h+3. Python stdlib."""

import argparse
from collections import Counter
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path


CHOICES = (0, 1, 4, 5)
BASE_ROOTS = (
    (4, 4, 3, 2, 2, 2),
    (2, 2, 2, 2, 2, 2),
    (2, 2, 3, 2, 2, 2),
    (4, 4, 2, 2, 2, 2),
)


def check(ok, *reason):
    if not ok:
        raise ValueError(*reason)


def panel(h, d, short):
    """Return name-aligned packed words. Only primary bit h-1 can move."""
    check(
        h >= 3 and d in CHOICES and 1 <= short <= h // 2,
        "budget, setting or group size",
    )
    a = h - short
    rows = []
    for p, tag in enumerate((5, 7, 4, 2, 6)):
        for x in range(1 << (h - 1)):
            high = (x.bit_count() + int(p >= d)) % 2
            rows.append(x + (high << (h - 1)) + (tag << h))
    for x in range(1 << h):
        left, right = x % (1 << a), x >> a
        if left.bit_count() % 2:
            tag = 1 if right.bit_count() % 2 else (3 if left & 1 else 0)
            rows.append(x + (tag << h))
    return tuple(rows)


def seed_trees(rows):
    """Every complete depth-three tree with no repeated test on a path."""
    menu = set(range(6))
    roots, tried = [], 0
    for first in range(6):
        best = 0
        for second in product(menu - {first}, repeat=2):
            possible = [menu - {first, second[b]} for b in (0, 0, 1, 1)]
            for last in product(*possible):
                leaf = [0] * 8
                for x in rows:
                    bit = x >> first & 1
                    child = 2 * bit + (x >> second[bit] & 1)
                    leaf[2 * child + (x >> last[child] & 1)] += 1
                best = max(best, leaf.count(1))
                tried += 1
        roots.append(best)
    check(tried == 38400, "tree count")
    return tuple(roots)


def optimum(m, rows, h):
    columns = [
        sum(1 << i for i, word in enumerate(rows) if word >> j & 1) for j in range(m)
    ]
    full = (1 << len(rows)) - 1

    @cache
    def count(live, left):
        if live.bit_count() < 2:
            return live.bit_count()
        if left == 1:
            return max(
                int((live & c).bit_count() == 1) + int((live & ~c).bit_count() == 1)
                for c in columns
            )
        return max(
            count(live & c, left - 1) + count(live & ~c, left - 1)
            for c in columns
            if live & c and live & ~c
        )

    roots = tuple(count(c, h - 1) + count(full ^ c, h - 1) for c in columns)
    count.cache_clear()
    return roots


def project(rows, mask):
    return Counter(x & mask for x in rows)


def verify(h, short):
    m = h + 3
    arms = [panel(h, d, short) for d in CHOICES]
    n = 6 << (h - 1)
    check(all(len(set(side)) == len(side) == n for side in arms), "distinct")
    check(
        all(
            {x ^ y for x, y in zip(u, v, strict=True)} == {0, 1 << (h - 1)}
            for u, v in combinations(arms, 2)
        ),
        "one change",
    )
    for j in range(h):
        # This comparison simultaneously includes every fixed batch missing j.
        mask = ((1 << m) - 1) ^ (1 << j)
        a = project(arms[0], mask)
        check(all(project(side, mask) == a for side in arms[1:]), "projection", j)

    winners = []
    for rows in arms:
        grid = project(rows, (1 << h) - 1)
        winners.append({x for x, k in grid.items() if k == 1})
    check(
        len(set.union(*winners)) == 1 << h
        and all(len(g) == 1 << (h - 2) for g in winners),
        "singleton partition",
    )
    # Include every subset missing an index on each side of the omitted
    # complementary pair, independently of its cardinality.
    left = (1 << (h - short)) - 1
    right = ((1 << h) - 1) ^ left
    matches = 0
    for mask in range(1 << h):
        cells = [project(g, mask) for g in winners]
        if (mask & left) == left or (mask & right) == right:
            check(any(c != cells[0] for c in cells[1:]), "should separate", mask)
        else:
            expected = 1 << (h - 2 - mask.bit_count())
            check(all(set(c.values()) == {expected} for c in cells), "uniformity", mask)
            matches += 1
    check(matches == left * ((1 << short) - 1), "joint count")
    roots = [optimum(m, rows, h) for rows in arms]
    if h == 3:
        literal = tuple(seed_trees(rows) for rows in arms)
        check(literal == tuple(roots) == BASE_ROOTS, "seed enumeration")
    scores = [max(q) for q in roots]
    check(scores == [max(q) << (h - 3) for q in BASE_ROOTS], "lift")
    return dict(
        width=m,
        names=n,
        groups=[h - short, short],
        uniform_subsets=matches,
        optimal=scores,
        forced=[list(v) for v in roots],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare with threshold.json"
    )
    args = parser.parse_args()
    report = {str(h): [verify(h, j) for j in range(1, h // 2 + 1)] for h in range(3, 9)}
    if args.check:
        saved = json.loads(
            Path(__file__).with_suffix(".json").read_text(encoding="utf8")
        )
        check(saved == report, "threshold receipt")
        print("Threshold examples verified at all 15 group sizes through budget eight.")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
