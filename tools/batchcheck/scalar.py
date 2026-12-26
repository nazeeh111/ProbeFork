"""Rebuild the two-spare scalar obstruction. Python 3.11+, standard library."""

import argparse
from collections import Counter
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path


SEEDS = (0x96969E07, 0x96699E07, 0x69699E07)
ROOTS = ((4, 4, 4, 2, 2), (3, 3, 2, 2, 2), (2, 2, 2, 2, 2))
WINNERS = ((0, 0), (1, 1), (0, 1))


def require(condition, *reason):
    if not condition:
        raise ValueError(*reason)


def rows(a, b, d):
    """Labels 0 and 1 keep their names. Labels 2 and 3 align on h-1 primary bits."""
    require(a >= 2 and b >= 1 and d in range(3), "groups or setting")
    h = a + b
    for label, lookup in enumerate(((0, 1, 2), (1, 2, 3, 4, 7))):
        for x in range(1 << h):
            u = x & 1
            v = ((x % (1 << a)) >> 1).bit_count() % 2
            q = (x >> a).bit_count() % 2
            if u + 2 * v + 4 * q in lookup:
                yield x + (label << h)
    for label in (2, 3):
        for x in range(1 << (h - 1)):
            high = (x.bit_count() + int(label >= d + 2)) % 2
            yield x + (high << (h - 1)) + (label << h)


def short_table(words):
    """After fixing two answers, count singleton outcomes of each last test."""

    def score(i, j, x, y):
        cell = [w for w in words if (w >> i & 1, w >> j & 1) == (x, y)]
        return max(
            sum(n == 1 for n in Counter(w >> k & 1 for w in cell).values())
            for k in set(range(5)) - {i, j}
        )

    return [
        "".join(str(score(i, j, x, y)) for x, y in product(range(2), repeat=2))
        for i, j in combinations(range(5), 2)
    ]


def trees(words):
    """Count singleton leaves, retaining even unproductive and constant choices."""
    menu = set(range(5))
    tried, roots = 0, []
    for first in sorted(menu):
        yields = Counter()
        for middle in product(menu - {first}, repeat=2):
            available = [menu - {first, j} for j in middle for _ in range(2)]
            for last in product(*available):
                counts = [0] * 8
                for w in words:
                    i = w >> first & 1
                    j = 2 * i + (w >> middle[i] & 1)
                    counts[2 * j + (w >> last[j] & 1)] += 1
                yields[counts.count(1)] += 1
                tried += 1
        roots.append(max(yields))
    require(tried == 5 * 4**2 * 3**4, "tree count")
    return tuple(roots)


def force(words, h):
    """A recursion on sets of full response words, separate from seed trees."""
    cuts = [
        sum(1 << i for i, w in enumerate(words) if w >> j & 1) for j in range(h + 2)
    ]
    n = len(words)
    full = (1 << n) - 1
    require(all(0 < mask < full for mask in cuts), "constant test")
    require(len({min(mask, full ^ mask) for mask in cuts}) == h + 2, "duplicate cut")

    @cache
    def solve(names, left):
        if not left or names.bit_count() <= 1:
            return int(names.bit_count() == 1)
        values = (
            solve(names & cut, left - 1) + solve(names & ~cut, left - 1)
            for cut in cuts
            if names & cut and names & ~cut
        )
        return max(values)

    roots = tuple(solve(c, h - 1) + solve(full ^ c, h - 1) for c in cuts)
    solve.cache_clear()
    return roots


def cells(words, mask):
    return Counter(x & mask for x in words)


def verify(h, a):
    b = h - a
    arms = [tuple(rows(a, b, d)) for d in range(3)]
    all_bits = (1 << (h + 2)) - 1
    names = 1 << (h + 1)
    for words in arms:
        require(len(set(words)) == len(words) == names, "word count")
        require(all(0 <= w <= all_bits for w in words), "range")
    for left, right in combinations(arms, 2):
        changes = {x ^ y for x, y in zip(left, right, strict=True)}
        require(changes == {0, 1 << (h - 1)}, "one test change")
    for j in range(h):
        mask = all_bits ^ (1 << j)
        grids = [cells(x, mask) for x in arms]
        require(grids[0] == grids[1] == grids[2], "omitted primary bit", j)

    J, A = (1 << h) - 1, (1 << a) - 1
    B = J ^ A
    winners = []
    for words, target in zip(arms, WINNERS, strict=True):
        singles = {x for x, n in cells(words, J).items() if n == 1}
        expected = {
            x
            for x in range(1 << h)
            if ((x & A).bit_count() % 2, (x & B).bit_count() % 2) == target
        }
        require(singles == expected and len(singles) == 1 << (h - 2), "winner set")
        winners.append(singles)
    common = 0
    for mask in range(1 << h):
        grids = [cells(x, mask) for x in winners]
        if mask & A == A or mask & B == B:
            require(not grids[0] == grids[1] == grids[2], "distinguishing subset")
        else:
            size = 1 << mask.bit_count()
            require(grids[0] == grids[1] == grids[2], "winner histogram")
            require(len(grids[0]) == size, "missing cell")
            require(set(grids[0].values()) == {(1 << (h - 2)) // size}, "uniformity")
            common += 1
    require(common == A * ((1 << b) - 1), "common subset count")
    roots = tuple(force(x, h) for x in arms)
    if h == 3:
        require(tuple(sum(1 << w for w in x) for x in arms) == SEEDS, "seed masks")
        require(tuple(trees(x) for x in arms) == roots == ROOTS, "seed trees")
    counts = [max(q) for q in roots]
    require(counts == [v << (h - 3) for v in (4, 3, 2)], "scalar lift")
    return {
        "budget": h,
        "width": h + 2,
        "groups": [a, b],
        "names": names,
        "equal_winner_projections": common,
        "forced": [list(x) for x in roots],
        "optima": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare to scalar.json")
    args = parser.parse_args()
    report = {
        "seed_trees_per_setting": 5 * 4**2 * 3**4,
        "seed_masks": [hex(m) for m in SEEDS],
        "seed_final_yields": [short_table(tuple(rows(2, 1, d))) for d in range(3)],
        "splits": [verify(h, a) for h in range(3, 9) for a in range(2, h)],
    }
    if args.check:
        saved = json.loads(Path(__file__).with_suffix(".json").read_text("utf-8"))
        require(saved == report, "scalar receipt")
        print("Verified 19,440 complete seed trees and 21 splits through budget eight.")
    else:
        print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
