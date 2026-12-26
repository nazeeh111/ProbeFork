"""Three spare binary tests, four distinct scalar values. Standard library only."""

import argparse
from collections import Counter
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path


ORDINARY = frozenset({1, 3, 4, 11, 12, 14, 15})
WINNERS = (
    frozenset({0, 3, 12, 15}),
    frozenset({5, 6, 9, 10}),
    frozenset({2, 7, 8, 13}),
    frozenset({1, 4, 11, 14}),
)
SEED_ROOTS = {
    4: (
        (8, 8, 8, 8, 5, 5, 1),
        (6, 6, 6, 6, 5, 5, 1),
        (5, 5, 5, 5, 5, 5, 1),
        (9, 8, 9, 8, 5, 5, 1),
    ),
    5: (
        (8, 8, 9, 9, 9, 4, 4, 4),
        (10, 10, 12, 12, 11, 4, 4, 4),
        (10, 10, 10, 10, 10, 4, 4, 4),
        (8, 8, 11, 11, 11, 4, 4, 4),
    ),
}


def require(condition, *reason):
    if not condition:
        raise ValueError(*reason)


def devices(groups):
    """Keep the names fixed on all but the last primary test."""
    size = len(groups)
    h = sum(groups)
    require(size in (4, 5) and min(groups) >= 1, "share groups")
    masks = [((1 << n) - 1) << sum(groups[:i]) for i, n in enumerate(groups)]
    if size == 4:
        forbidden = [masks[i] | masks[j] for i in (0, 3) for j in (1, 2)]
        tags = (0, 1, 2)
    else:
        forbidden = [sum(masks[:2]), sum(masks[2:])]
        tags = (0, 2, 3, 4, 5)
    extras = []
    for x in range(1 << h):
        seed = sum(((x & f).bit_count() % 2) << j for j, f in enumerate(masks))
        if size == 4:
            if seed == 0 or seed in ORDINARY:
                extras.append(x + ((4 if seed == 0 else 3) << h))
        elif seed % 4 in (1, 2):
            extras.append(x + ((6 if seed in (5, 9, 14, 17) else 1) << h))
    arms = []
    for d in (0, 1, len(tags) - 1, len(tags)):
        rows = extras.copy()
        for j, tag in enumerate(tags):
            for x in range(1 << (h - 1)):
                high = (x.bit_count() + int(j >= d)) % 2
                rows.append(x + (high << (h - 1)) + (tag << h))
        arms.append(rows)
    return arms, forbidden


def short_check(d, rows, solve):
    """Check the primary-only reduction against every unrestricted seed prefix."""
    cube = frozenset(range(16))
    cuts = tuple(frozenset(x for x in cube if x >> i & 1) for i in range(4))

    def children(p):
        return ((p & cut, p - cut) for cut in cuts if p & cut and p - cut)

    @cache
    def empty(p):
        if len(p) == 2:
            return int(not p & ORDINARY)
        return max(empty(x) + empty(y) for x, y in children(p))

    @cache
    def value(p):
        if len(p) == 1:
            result = len(p & WINNERS[d])
        else:
            exceptional = int(0 in p)
            take = empty(p) + exceptional
            if len(p) == 2:
                take = max(empty(p), exceptional)
            skip = max(value(x) + value(y) for x, y in children(p))
            result = max(skip, take)
        live = sum(1 << i for i, row in enumerate(rows) if row % 16 in p)
        direct = solve(live, len(p).bit_length() - 1)
        require(direct == result, "primary recursion", d, p)
        return result

    require(value(cube) == max(SEED_ROOTS[4][d]), "seed value")
    require(value.cache_info().currsize == 3**4, "all primary prefixes")
    require(empty(cube) == 4, "root empty edges")
    require(all(empty(p) == 2 for pair in children(cube) for p in pair), "first edges")
    cells = {}
    for i, j in combinations(range(4), 2):
        squares = [
            frozenset(x for x in cube if (x >> i & 1, x >> j & 1) == z)
            for z in product(range(2), repeat=2)
        ]
        cells[f"{i}{j}"] = "".join(str(value(p)) for p in squares)
    return cells


def forced(rows, h, setting):
    n = len(rows)
    full = (1 << n) - 1
    cuts = [
        sum(1 << i for i, row in enumerate(rows) if row >> j & 1) for j in range(h + 3)
    ]
    require(all(0 < c < full for c in cuts), "constant test")
    require(len({min(c, full ^ c) for c in cuts}) == h + 3, "duplicate cut")

    @cache
    def solve(live, left):
        if not left or live.bit_count() <= 1:
            return int(live.bit_count() == 1)
        return max(
            solve(live & cut, left - 1) + solve(live & ~cut, left - 1)
            for cut in cuts
            if live & cut and live & ~cut
        )

    roots = tuple(solve(c, h - 1) + solve(full ^ c, h - 1) for c in cuts)
    cells = short_check(setting, rows, solve) if h == 4 else None
    solve.cache_clear()
    return roots, cells


def verify(groups):
    h = sum(groups)
    size = len(groups)
    all_bits = (1 << (h + 3)) - 1
    J = (1 << h) - 1
    arms, forbidden = devices(groups)
    names = (32 if size == 4 else 96) << (h - size)
    for rows in arms:
        require(len(rows) == len(set(rows)) == names, "word count")
        require(all(0 <= w <= all_bits for w in rows), "range")
    for x, y in combinations(arms, 2):
        require(
            {u ^ v for u, v in zip(x, y, strict=True)} == {0, 1 << (h - 1)},
            "one change",
        )
    for j in range(h):
        f = all_bits ^ (1 << j)
        grids = [Counter(x & f for x in rows) for rows in arms]
        require(grids.count(grids[0]) == 4, "other batch", j)
    winners = [
        {x for x, n in Counter(w & J for w in rows).items() if n == 1} for rows in arms
    ]
    if h == 4:
        require(tuple(winners) == WINNERS, "seed winners")
    require(len(set.union(*winners)) == 1 << h, "all words covered")
    require(all(len(w) == 1 << (h - 2) for w in winners), "winner count")
    matches = 0
    for mask in range(1 << h):
        grids = [Counter(x & mask for x in ws) for ws in winners]
        if any(mask & ban == ban for ban in forbidden):
            require(grids.count(grids[0]) < 4, "distinguishing subset", mask)
        else:
            require(grids.count(grids[0]) == 4, "equal winner projection", mask)
            require(len(grids[0]) == 1 << mask.bit_count(), "support")
            require(len(set(grids[0].values())) == 1, "uniform projection")
            matches += 1
    roots, cells = zip(
        *(forced(rows, h, d) for d, rows in enumerate(arms)), strict=True
    )
    if h == size:
        require(roots == SEED_ROOTS[size], "seed forced counts")
    scores = [max(q) for q in roots]
    require(scores == [max(q) << (h - size) for q in SEED_ROOTS[size]], "lift")
    require(len(set(scores)) == 4, "four different outcomes")
    dispersion = 8 * (max(scores) - min(scores))
    if size == 4:
        require(dispersion == names, "sharp range")
        require(min(x.bit_count() for x in forbidden) == h // 2, "first mismatch")
    else:
        require(dispersion < names, "secondary range")
    result = {
        "groups": list(groups),
        "budget": h,
        "width": h + 3,
        "names": names,
        "common_projections": matches,
        "forced": [list(q) for q in roots],
        "optima": scores,
    }
    if h == 4:
        result["short_table_by_setting"] = list(cells)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare to narrow.json")
    args = parser.parse_args()
    report = {
        "two_pairs": [verify((1, h // 2 - 1, h - h // 2 - 1, 1)) for h in range(4, 9)],
        "one_pair": [
            verify((1, a - 1, 1, 1, h - a - 2))
            for h in range(5, 9)
            for a in range(2, h - 2)
        ],
    }
    if args.check:
        saved = json.loads(Path(__file__).with_suffix(".json").read_text("utf-8"))
        require(saved == report, "narrow receipt")
        print("Verified four optima in 15 configurations through budget eight.")
    else:
        print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
