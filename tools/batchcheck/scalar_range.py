"""Sharp spreads of adaptive success under incomplete fixed-batch counts."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path


def require(condition, *details):
    if not condition:
        raise ValueError(*details)


def primary_codes(h, sides):
    """Return named arms in primary-label coding. Only column zero moves."""
    if type(h) is not int or h < 3 or h > 14 or sides not in (2, 3):
        raise ValueError("expected a budget from 3 to 14 and two or three settings")
    H = 1 << h
    f = H // 3
    # Index edges along coordinate zero by all the other primary bits.
    pairs = list(range(H // 2))
    if sides == 2:
        if h == 3:
            c = [(1, 1), (1, 1), (1, 0), (0, 0)]
        elif h % 2 == 0:
            c = [(1, 1)] * f + [(0, 1)] + [(0, 0)] * ((f - 1) // 2)
        else:
            protected = sorted(pairs, key=int.bit_count)[: 1 + f // 2]
            require({0} | {1 << i for i in range(h - 1)} <= set(protected))
            c = [(0, 0) if i in protected else (1, 1) for i in pairs]
    elif h % 2 == 0:
        c = [(1, 1)] * (f - 1) + [(2, 1), (1, 0)] + [(0, 0)] * ((f - 1) // 2)
    else:
        c = [(1, 1)] * f + [(0, 0)] * (f // 2) + [(2, 2)]
    require(len(c) == len(pairs))
    fixed = []
    for x in range(H):
        p = x.bit_count() % 2
        if sides == 2 and p and not (h % 2 and h >= 5 and x == 1):
            fixed.append(x + H)
        v = c[x // 2][p]
        if v:
            tag = 3 - p if sides == 2 else 2 + p
            fixed.append(x + H * tag)
        if v == 2:
            fixed.append(x + H * (3 - p))
    result = []
    for d in range(sides):
        rows = fixed.copy()
        for label in range(sides - 1):
            for edge in pairs:
                low = (edge.bit_count() + int(label >= d)) % 2
                rows.append(2 * edge + low + H * label)
        result.append(rows)
    return result


def solve(words, h):
    """Bottom-up planning. Keep explicit positions even on empty branches."""
    m = h + 2
    scores = {}
    first = None
    for depth in range(h, -1, -1):
        level = {}
        for tests in combinations(range(m), depth):
            mask = sum(1 << j for j in tests)
            if depth == h:
                cells = Counter(w & mask for w in words)
                level[mask] = {x: 1 for x, n in cells.items() if n == 1}
                continue
            best = {}
            forced = []
            for j in range(m):
                bit = 1 << j
                if bit & mask:
                    continue
                combined = Counter()
                for x, count in scores[mask | bit].items():
                    combined[x & mask] += count
                for x, count in combined.items():
                    if count > best.get(x, 0):
                        best[x] = count
                if not depth:
                    forced.append(combined[0])
            level[mask] = best
            if not depth:
                first = forced
        scores = level
    return first


def projections(arms, h, sides, resolution=0):
    full = (1 << (h + 2)) - 1
    J = (1 << h) - 1
    for w in arms:
        require(len(w) == len(set(w)), "word collision")
        require(all(0 <= x <= full for x in w), "word out of range")
    for a, b in combinations(arms, 2):
        require({x ^ y for x, y in zip(a, b, strict=True)} == {0, 1}, "alignment")
    for bit in range(h):
        mask = full ^ (1 << bit)
        views = [Counter(x & mask for x in w) for w in arms]
        require(views.count(views[0]) == sides, "nonprimary counts", h, bit)
    cells = [Counter(x & J for x in w) for w in arms]
    F = sum(n == 1 for n in cells[0].values())
    require(F > 0)
    for mask in range(1 << h):
        if mask.bit_count() <= resolution:
            hits = [Counter(x & mask for x, n in c.items() if n == 1) for c in cells]
            require(hits.count(hits[0]) == sides, "winner disagreement", h, mask)

    # Enumerate all integral offsets allowed by the primary cell capacity.
    offsets = []
    for d in range(-4, 5):
        row = {
            x: cells[0][x] + (-1 if x.bit_count() % 2 else 1) * d for x in range(J + 1)
        }
        if (
            all(0 <= n <= 4 for n in row.values())
            and sum(n == 1 for n in row.values()) == F
        ):
            offsets.append(Counter({x: n for x, n in row.items() if n}))
    require(offsets == cells, "additional offset", h, sides, resolution)
    return F


def expected(h, sides):
    H = 1 << h
    f = H // 3
    if sides == 3:
        return 3 * H - 4 * f, [2 * f - int(h % 2 == 0), f, 2 * f]
    if h == 3:
        return 13, [5, 3]
    if h % 2 == 0:
        return 5 * f + 2, [2 * f, f]
    return 5 * f + 1, [2 * f + 1, f + 1]


def check_case(h, sides, res=0):
    arms = primary_codes(h, sides)
    N, counts = expected(h, sides)
    if res:
        # Keep each original coordinate as the low bit in its share group.
        size = res + 1
        lifted = []
        for w in arms:
            new = []
            for x in w:
                for tape in product(range(1 << res), repeat=h):
                    v = (x >> h) << (size * h)
                    for j, z in enumerate(tape):
                        low = ((x >> j) ^ z.bit_count()) & 1
                        v |= (2 * z + low) << (size * j)
                    new.append(v)
            lifted.append(new)
        arms = lifted
        N <<= res * h
        counts = [c << (res * h) for c in counts]
        h *= size
    require(all(len(w) == N for w in arms))
    F = projections(arms, h, sides, res)
    roots = [solve(w, h) for w in arms]
    optima = [max(q) for q in roots]
    require(optima == counts, "root mismatch", h, sides, optima, counts)
    return dict(
        budget=h,
        width=h + 2,
        settings=sides,
        resolution=res,
        names=N,
        winners=F,
        optima=optima,
        forced=roots,
        spread=str(Fraction(max(optima) - min(optima), N)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare to scalar_range.json"
    )
    args = parser.parse_args()
    base = [check_case(h, n) for h in range(3, 10) for n in (2, 3)]
    extensions = [check_case(4, n, 1) for n in (2, 3)]
    report = dict(base=base, extensions=extensions)
    if args.check:
        saved = json.loads(
            Path(__file__).with_suffix(".json").read_text(encoding="utf8")
        )
        require(saved == report, "scalar range receipt")
        print("Verified sharp ranges on fourteen examples and two parity extensions.")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
