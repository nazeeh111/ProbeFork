"""Classify all sufficient triples of exact selector coordinates with two purchases left."""

import argparse
import json
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from struct import pack

N, M, PREFIX = 16, 11, 7
RECEIPT = Path(__file__).with_name("classification.json")
AXES = (*range(8), 20, 30)
# (Live words in dense test order, number of active tests, exchanged tests.)
# Insert the zero-valued prior reading just above position 6 on wider examples.
CASES = [
    ((0, 3, 5, 8, 9, 12, 13, 14, 15, 19, 24, 28, 30), 5, 0, 2),
    ((2, 4, 7, 8, 13, 19, 22, 23, 25, 26, 27), 5, 3, 2),
    ((23, 39, 53, 54, 58, 114), 7, 2, 0),
    ((1, 11, 12, 13, 14, 16, 22, 24, 25, 26, 27), 5, 4, 1),
    ((0, 6, 7, 15, 26, 31, 32, 43, 46, 51, 60, 63), 6, 3, 2),
    ((8, 18, 21, 29, 34, 70, 72, 74), 7, 0, 1),
    ((697, 345, 6, 10, 18, 98, 480, 384), 10, 0, 1),
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def embed(live, width):
    """Every case has 16 distinct full words, the same width and prefix."""
    n = len(live)
    require(0 < n < N and 4 <= width < M, "invalid embedding dimensions")
    require(all(0 <= w < 1 << width for w in live), "live word exceeds active width")
    active = tuple(j for j in range(M) if j != PREFIX)[:width]
    columns = [0] * M
    for j, t in enumerate(active):
        columns[t] = sum(((w >> j) & 1) << r for r, w in enumerate(live))
    # Extra rows have distinct low bits and all return one on the prefix.
    for i in range(N - n):
        for j in range(4):
            columns[j] |= ((i >> j) & 1) << (n + i)
        columns[PREFIX] |= 1 << (n + i)
    # Make every inactive column distinct, including up to complement.
    spare = [j for j in range(M) if j not in (*active, PREFIX)]
    for h, j in enumerate(spare, 1):
        columns[j] = h << n
    return columns


def split(rows, c):
    return (rows & ~c, rows & c)


def predicted(axis, v, low, high, total, live, width):
    """Exact count at horizon two. The value 3 denotes any size of at least three."""
    if axis == 20:
        small = min(3, 1 + width * v)
    elif axis == 30:
        small = 1 if not v else 2 if low == 1 and v == F(1, 2) else 3
    else:
        if axis < 4:
            described = total * v
        elif axis < 6:
            described = 2 * v / (1 - v)
        else:
            described = 1 / v
        small = min(3, live - described if axis % 2 else described)
    large = live - small if small < 3 else 3
    return (small if small < 3 else int(low > 0)) + (large if large < 3 else int(high > 0))


def describe(columns, rows):
    ids = [i for i in range(N) if rows >> i & 1]
    s = len(ids)
    sizes = []
    partitions = set()
    for col in columns:
        a, b = split(rows, col)
        if a and b:
            sizes.append(min(a.bit_count(), b.bit_count()))
            partitions.add(tuple(sorted((a, b))))
    result = (
        F(s, N),
        F(s, N),
        F(s, s + 2),
        F(1, s),
        F(1),
        F(2 * max(sizes, default=0), s),
        F(2 * max(sizes, default=0), s),
        F(2 * sum(sizes), M * s),
        F(2 * sum(sizes), M * s),
        F(len(sizes), M),
        F(len(partitions), M),
    )
    if s == 1:
        return (*result, *([F(0)] * 5))
    pair_counts = [0] * (M + 1)
    nearest = 0
    minima = []
    for i in ids:
        distances = [sum(((c >> i) ^ (c >> j)) & 1 for c in columns) for j in ids if i != j]
        for v in distances:
            pair_counts[v] += 1
        nearest += min(distances)
        minima.append(
            min(side.bit_count() for pair in partitions for side in pair if side >> i & 1)
        )
    return (
        *result,
        F(pair_counts[1], s * (s - 1)),
        F(pair_counts[2], s * (s - 1)),
        F(nearest, s * M),
        F(minima.count(1), s),
        F(max(minima), s),
    )


def check_one(cols, use_api):
    full = (1 << N) - 1
    live = full ^ cols[PREFIX]
    support = {tuple(c >> i & 1 for c in cols) for i in range(N)}
    require(len(support) == N, "duplicate words")
    require(all(0 < c < full for c in cols), "constant column")
    require(len({min(c, full ^ c) for c in cols}) == M, "duplicate or opposite columns")
    obs = {}
    scores = {}
    for j, c in enumerate(cols):
        left, right = split(live, c)
        if not left or not right:
            continue
        lo, hi = sorted((describe(cols, left), describe(cols, right)))
        obs[j] = tuple(v for pair in zip(lo, hi, strict=True) for v in pair) + (F(2, 8), F(M, 25))
        # Enumerate every pair of follow-up tests separately, permitting a
        # wasted purchase. No credit is assigned to empty cells.
        scores[j] = max(
            sum(x.bit_count() == 1 for x in (*split(left, k), *split(right, l)))
            for k, l in product(cols, repeat=2)
        )
        f = obs[j]
        for axis in AXES:
            require(
                predicted(axis, f[axis], f[28], f[29], N, live.bit_count(), M) == scores[j],
                f"upper formula on coordinate {axis}",
            )
    require(
        len({min(split(live, cols[j])) for j in obs}) == len(obs),
        "repeated active split up to complement",
    )
    if use_api:
        from probefork import Oracle, Selector, Table, TwoStep

        table = Table(N, tuple(cols))
        require(table.survivors(((PREFIX, 0),)) == live, "prefix mismatch")
        model = Selector(table)
        require(tuple(obs) == table.splitters(live), "legal mask")
        q = Oracle(table).q(2, live)
        for j, feature in obs.items():
            actual = model.features(live, 2, j)
            require(tuple(map(float, feature)) == actual, "rational/API discrepancy")
            require(pack("<34f", *feature) == pack("<34f", *actual), "float discrepancy")
            require(q[j].solved == scores[j], "continuation discrepancy")
        require(scores[TwoStep(table).choose(live, 2)] == max(scores.values()), "policy failure")
    return live, obs, scores


def certify(use_api):
    hits = []
    examples = []
    for words, width, x, y in CASES:
        cols = embed(words, width)
        live, a, q = check_one(cols, use_api)
        require(len(a) == width and x in a and y in a and x != y, "invalid swap")
        bcols = cols.copy()
        bcols[x], bcols[y] = bcols[y], bcols[x]
        other_live, b, r = check_one(bcols, use_api)
        require(
            live == other_live == (1 << len(words)) - 1 and a.keys() == b.keys(),
            "different observation context",
        )
        require([k for k in q if q[k] == max(q.values())] == [x], "first winner")
        require([k for k in r if r[k] == max(r.values())] == [y], "second winner")
        diff = {k for k in range(34) if any(a[j][k] != b[j][k] for j in a)}
        hits.append(diff)
        examples.append(
            {
                "live": len(words),
                "columns": cols,
                "swap": [x, y],
                "active": list(a),
                "q": list(q.values()),
                "changed": sorted(diff),
            }
        )
    survived = {}
    for size in (1, 2, 3):
        survived[size] = [
            c for c in combinations(range(34), size) if all(not d.isdisjoint(c) for d in hits)
        ]
    target = {tuple(sorted((i, 28, 29))) for i in AXES}
    require(not survived[1] and not survived[2] and set(survived[3]) == target, "classification")
    return {
        "n": N,
        "m": M,
        "prefix": [PREFIX, 0],
        "examples": examples,
        "surviving_subsets": survived,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone", action="store_true", help="skip the package API checks")
    parser.add_argument("--print", action="store_true", dest="emit", help="emit recomputed JSON")
    args = parser.parse_args()
    data = certify(not args.standalone)
    text = json.dumps(data, indent=2) + "\n"
    if args.emit:
        print(text, end="")
    else:
        require(RECEIPT.read_text(encoding="utf8") == text, "classification evidence differs")
        print("Verified seven swaps. Exactly ten triples and no smaller subsets suffice.")


if __name__ == "__main__":
    main()
