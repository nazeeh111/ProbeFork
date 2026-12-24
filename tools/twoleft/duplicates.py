"""Two purchases with repeated words. Check an exact full-menu collision."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from struct import pack

N = 16
OLD = (61680, 4080, 67, 119, 140, 255, 35000)
LAST = (15360, 49920)
M = len(OLD) + 1
Q = ((4, 3, 3, 2, 1, 0, 3, 2), (3, 4, 3, 2, 1, 0, 3, 2))
RECEIPT = Path(__file__).with_suffix(".json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def classes(columns):
    """Group names by their complete responses. Bit j records test j."""
    groups = defaultdict(list)
    for i in range(N):
        word = sum(((c >> i) & 1) << j for j, c in enumerate(columns))
        groups[word].append(i)
    return {word: tuple(ids) for word, ids in groups.items()}


def branch(rows):
    """All sixteen child summaries, using one word per class and exact ratios."""
    weight = {word: len(ids) for word, ids in rows.items()}
    k, w = len(weight), sum(weight.values())
    require(k >= 2, "this witness has no pure children")
    # Complement each bipartition so its first word is on the zero side.
    head = min(weight)
    cuts = [frozenset(word for word in weight if (word ^ head) & (1 << j)) for j in range(M)]
    sizes = [sum(weight[v] for v in side) for side in cuts]
    by_row = [min(a, w - a) for a in sizes]
    by_class = [min(len(c), k - len(c)) for c in cuts]
    distinct = set(cuts) - {frozenset()}
    distances = Counter((x ^ y).bit_count() for x, y in combinations(weight, 2))
    nearest = sum(r * min((x ^ y).bit_count() for y in weight if y != x) for x, r in weight.items())
    smallest = {x: min(len(c) if x in c else k - len(c) for c in distinct) for x in weight}
    isolated = sorted(weight[x] for x in weight if smallest[x] == 1)
    f = Fraction
    vector = (
        f(w, N),
        f(k, N),
        f(k, k + 2),
        f(sum(v**2 for v in weight.values()), w**2),
        f(sum(v == 1 for v in weight.values()), k),
        f(2 * max(by_row), w),
        f(2 * max(by_class), k),
        f(2 * sum(by_row), w * M),
        f(2 * sum(by_class), k * M),
        f(sum(bool(c) for c in cuts), M),
        f(len(distinct), M),
        f(2 * distances[1], k * (k - 1)),
        f(2 * distances[2], k * (k - 1)),
        f(nearest, w * M),
        f(sum(isolated), w),
        f(max(smallest.values()), k),
    )
    return vector, isolated


def cells(groups, mask):
    """Named row cells for a fixed batch and rows certified by that batch."""
    partition = defaultdict(list)
    for word, ids in groups.items():
        partition[word & mask].append(ids)
    counts = {key: sum(map(len, parts)) for key, parts in partition.items()}
    certified = sorted(i for parts in partition.values() if len(parts) == 1 for i in parts[0])
    return counts, certified


def inspect(groups):
    observations, q, isolatable = [], [], []
    for first in range(M):
        halves = [
            {x: ids for x, ids in groups.items() if ((x >> first) & 1) == b} for b in range(2)
        ]
        branches = [branch(half) for half in halves]
        low, high = sorted(v for v, _ in branches)
        vector = tuple(x for pair in zip(low, high, strict=True) for x in pair) + (
            Fraction(1, 4),
            Fraction(M, 25),
        )
        require(len(vector) == 34, "missing coordinate")
        observations.append(vector)
        # Recompute counts from terminal evidence after every possible second test.
        values = [
            max(len(cells(half, 1 << j)[1]) for j in range(M) if j != first) for half in halves
        ]
        weights = [part[1] for part in branches]
        expected = [
            sum(side) if len(half) == 2 else max(side, default=0)
            for side, half in zip(weights, halves, strict=True)
        ]
        require(values == expected, "final-test mismatch")
        q.append(sum(values))
        isolatable.append(weights)
    return observations, tuple(q), isolatable


def batches(left, right):
    """Compare every indexed batch, keeping certification distinct from uniqueness."""
    counts = []
    changed_names = []
    changed_profiles = []
    fixed = [0, 0]
    for size in range(M + 1):
        diff = Counter()
        for tests in combinations(range(M), size):
            mask = sum(1 << j for j in tests)
            (x, a), (y, b) = cells(left, mask), cells(right, mask)
            diff["labeled"] += x != y
            if sorted(x.values()) != sorted(y.values()):
                changed_profiles.append(tests)
                diff["profile"] += 1
            diff["certified_count"] += len(a) != len(b)
            diff["certified_names"] += a != b
            if size <= 2:
                require(x == y and len(a) == len(b), "unmatched fixed batch within budget")
                fixed = [max(fixed[0], len(a)), max(fixed[1], len(b))]
                if a != b:
                    changed_names.append({"tests": tests, "left": a, "right": b})
        counts.append(
            {k: diff[k] for k in ("labeled", "profile", "certified_count", "certified_names")}
        )
    return {
        "mismatches_by_size": counts,
        "fixed": fixed,
        "different_names_within_budget": changed_names,
        "different_profiles": changed_profiles,
    }


def api(columns, features, native):
    from probefork import Oracle, Selector, Table

    tables = [Table(N, c) for c in columns]
    require(tables[0].blocks == tables[1].blocks, "different native targets")
    for t, q in zip(tables, Q, strict=True):
        selector = Selector(t)
        actual = [selector.features(t.full, 2, j) for j in range(M)]
        require(actual == [tuple(map(float, f)) for f in features], "public features differ")
        oracle = Oracle(t)
        require(tuple(v.solved for v in oracle.q(2)) == q, "public forced counts differ")
        require(oracle.fixed(2)[0] == 3 and oracle.value(2).solved == 4, "public optima differ")
    if native:
        from experiments.native import inputs, oracle

        x, mask = inputs(N, columns, 2)
        expected = b"".join(pack("<34f", *f) for f in features)
        require(
            mask.all() and x.astype("<f4", copy=False).tobytes() == expected * 2, "native inputs"
        )
        values, _, fixed, _ = oracle(N, columns, 2, fixed=True)
        require(
            values.tolist() == [[4, *q] for q in Q] and fixed.tolist() == [3, 3], "native values"
        )


def evidence(standalone=False, native=False):
    columns = [(*OLD, tail) for tail in LAST]
    require(LAST[0] != LAST[1], "no replacement")
    full = (1 << N) - 1
    for candidate in columns:
        require(all(0 < c < full for c in candidate), "bad column")
        require(len({min(c, full ^ c) for c in candidate}) == M, "redundant tests")
    left, right = map(classes, columns)
    blocks = sorted(left.values())
    old_blocks = sorted(classes(OLD).values())
    require(
        blocks == sorted(right.values())
        and len(old_blocks) == 10
        and len(blocks) == 12
        and sorted(map(len, blocks)) == [1] * 8 + [2] * 4,
        "wrong target partition",
    )
    x, a, u = inspect(left)
    y, b, v = inspect(right)
    require(x == y and x[0] == x[1], "unequal rational features")
    require((a, b) == Q and max(a[1:]) < a[0] and max(b[:1] + b[2:]) < b[1], "opening counts")
    shared = max(i + j for i, j in zip(a, b, strict=True))
    require(shared == 7, "shared opening value")
    require(
        u[:2] == [[[2], [1, 1, 2]], [[2, 2], [1, 1]]] and v[:2] == u[1::-1],
        "unexpected isolated class weights",
    )
    fixed = batches(left, right)
    require(fixed["fixed"] == [3, 3] and len(fixed["different_profiles"]) == 8, "fixed batches")
    require(
        [row["tests"] for row in fixed["different_names_within_budget"]]
        == [(0, 7), (1, 7), (6, 7)],
        "changed named successes",
    )
    if not standalone:
        api(columns, x, native)
    return {
        "n": N,
        "common": OLD,
        "replacement": LAST,
        "old_blocks": old_blocks,
        "full_blocks": blocks,
        "features": [list(map(str, vector)) for vector in x],
        "forced": Q,
        "best_shared_rate": str(Fraction(shared, 2 * N)),
        "adaptive_rate": str(Fraction(max(a) + max(b), 2 * N)),
        "shared_regret": str(Fraction(max(a) + max(b) - shared, 2 * N)),
        "isolatable_weights_by_test_and_answer": [u, v],
        **fixed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--standalone", action="store_true", help="skip public APIs")
    checks.add_argument("--native", action="store_true", help="also compare the built CPU kernel")
    parser.add_argument("--print", action="store_true", dest="emit", help="print new evidence")
    args = parser.parse_args()
    data = json.dumps(evidence(args.standalone, args.native), sort_keys=True, indent=2) + "\n"
    if args.emit:
        print(data, end="")
    else:
        require(RECEIPT.read_text(encoding="utf8") == data, "receipt differs")
        print(f"Verified {M} identical 34-coordinate observations and different unique openings.")
