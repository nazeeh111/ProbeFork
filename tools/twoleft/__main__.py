"""Rational feature collisions and a greedy failure over all six-test representatives."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations
from pathlib import Path
from struct import pack

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = (
    (5, (0, 3, 5, 8, 9, 12, 13, 14, 15, 19, 24, 28, 30), 0, 2),
    (5, (2, 4, 7, 8, 13, 19, 22, 23, 25, 26, 27), 3, 2),
    (7, (23, 39, 53, 54, 58, 114), 2, 0),
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def branch(words, n, m):
    """One h=2 branch with distinct words. Retain exact ratios throughout."""
    s = len(words)
    cuts = {frozenset(w for w in words if ((w ^ words[0]) >> j) & 1) for j in range(m)} - {
        frozenset()
    }
    sizes = [sum((w >> j) & 1 for w in words) for j in range(m)]
    sizes = [min(x, s - x) for x in sizes]
    mass = Fraction(s, n)
    best = Fraction(2 * max(sizes), s)
    mean = Fraction(2 * sum(sizes), m * s)
    first = (
        mass,
        mass,
        Fraction(s, s + 2),
        Fraction(1, s),
        1,
        best,
        best,
        mean,
        mean,
        Fraction(sum(b > 0 for b in sizes), m),
        Fraction(len(cuts), m),
    )
    if s == 1:
        return first + (0,) * 5
    distances = Counter((v ^ w).bit_count() for v, w in combinations(words, 2))
    pairs = s * (s - 1) // 2
    total = sum(min((v ^ w).bit_count() for w in words if v != w) for v in words)
    smallest = [min(len(c) if w in c else s - len(c) for c in cuts) for w in words]
    return first + (
        Fraction(distances[1], pairs),
        Fraction(distances[2], pairs),
        Fraction(total, m * s),
        Fraction(smallest.count(1), s),
        Fraction(max(smallest), s),
    )


def feature(words, j):
    parts = [tuple(w for w in words if w >> j & 1 == b) for b in (0, 1)]
    lo, hi = sorted(branch(p, 16, 8) for p in parts)
    return tuple(x for pair in zip(lo, hi, strict=True) for x in pair) + (
        Fraction(1, 4),
        Fraction(8, 25),
    )


def responses(words):
    return tuple(sum((w >> j & 1) << i for i, w in enumerate(words)) for j in range(8))


def forced(words, j):
    """Count singleton terminal cells under every legal second-test choice."""
    best = 0
    for b in (0, 1):
        child = [w for w in words if w >> j & 1 == b]
        best += max(
            sum(a == 1 for a in Counter(w >> k & 1 for w in child).values())
            for k in range(7)
            if k != j
        )
    return best


def certificate(width, live, top, competitor):
    # Embed all three examples at N=16, m=8 and the same observed prefix.
    outside = tuple(128 | ((i << 5) if i < 4 else i + 8) for i in range(16 - len(live)))
    words = live + outside
    columns = responses(words)
    require(len(set(words)) == 16 and max(words) < 256, "invalid full signatures")
    require(len({min(c, 65535 ^ c) for c in columns} - {0}) == 8, "redundant columns")
    valid = tuple(j for j in range(8) if len({w >> j & 1 for w in live}) == 2)
    require(valid == tuple(range(width)), "unexpected legal actions")
    q = [forced(live, j) for j in valid]
    require(q.index(max(q)) == top and q.count(max(q)) == 1, "opening not unique")
    features = [feature(live, j) for j in valid]
    diff = [
        i
        for i, (a, b) in enumerate(zip(features[top], features[competitor], strict=True))
        if a != b
    ]
    changed = list(columns)
    changed[top], changed[competitor] = changed[competitor], changed[top]
    new = [sum((c >> i & 1) << j for j, c in enumerate(changed)) for i in range(len(live))]
    moved = [forced(new, j) for j in valid]
    require(
        moved.index(max(moved)) == competitor and moved.count(max(moved)) == 1, "unchanged root"
    )
    for j in valid:
        current = feature(new, j)
        require(
            all(
                a == b
                for i, (a, b) in enumerate(zip(features[j], current, strict=True))
                if i not in diff
            ),
            "leaked swap",
        )
    return dict(columns=columns, swap=[top, competitor], q=q, distinct=diff)


def api(witnesses):
    """Check the shipped encoder and policy independently of the lower-bound calculation."""
    from probefork import Oracle, Selector, Table, TwoStep

    for case, entry in zip(CASES, witnesses, strict=True):
        live = (1 << len(case[1])) - 1
        cols = list(entry["columns"])
        a, b = entry["swap"]
        for target in (a, b):
            t = Table(16, cols)
            require(live == t.full ^ t.columns[7], "wrong history")
            encoder = Selector(t)
            q = Oracle(t).q(2, live)
            words = [
                sum(((c >> i) & 1) << j for j, c in enumerate(cols))
                for i in range(live.bit_count())
            ]
            for j in t.splitters(live):
                reference = feature(words, j)
                actual = encoder.features(live, 2, j)
                require(
                    tuple(map(float, reference)) == actual,
                    "rational and portable features disagree",
                )
                require(pack("<34f", *reference) == pack("<34f", *actual), "float32 mismatch")
                require(q[j].solved == forced(words, j), "different optimal count")
            require(TwoStep(t).choose(live, 2) == target, "wrong terminal policy")
            cols[a], cols[b] = cols[b], cols[a]


def greedy():
    """Allow any maximally balanced test at every history, with independent tie choices."""
    hist = [Counter() for _ in range(4)]
    records = mass = 0
    path = ROOT / "results/namedsix/population.tsv"
    with path.open() as f:
        for d in csv.DictReader(f, delimiter="\t"):
            records += 1
            mass += int(d["weight"])
            for name in ("x", "y"):
                data = int(d[name])
                root = tuple(i for i in range(64) if data >> i & 1)

                @cache
                def visit(words, k):
                    hist[3 - k][len(words)] += 1
                    if not k or len(words) <= 1:
                        require(len(words) > 1, "greedy has a success")
                        return
                    candidates = []
                    for j in range(6):
                        parts = tuple(tuple(w for w in words if w >> j & 1 == b) for b in (0, 1))
                        candidates.append((min(map(len, parts)), parts))
                    best = max(size for size, _ in candidates)
                    require(best > 0, "no informative test")
                    for size, parts in candidates:
                        if size == best:
                            for subset in parts:
                                visit(subset, k - 1)

                visit(root, 3)
    require((records, mass) == (150, 1520640), "incomplete coverage")
    return dict(
        arms=2 * records,
        ordered_pairs=mass,
        minimum_by_depth=[min(c) for c in hist],
        maximum_by_depth=[max(c) for c in hist],
        reachable_states=[dict(sorted(c.items())) for c in hist],
    )


def check(use_api=True):
    samples = [certificate(*c) for c in CASES]
    axes = [set(s["distinct"]) for s in samples]
    require(all(axes) and all(a.isdisjoint(b) for a, b in combinations(axes, 2)), "overlap")
    failures = sum(any(set(k).isdisjoint(a) for a in axes) for k in combinations(range(34), 2))
    require(failures == 561, "an input pair escaped the test")
    if use_api:
        api(samples)
    return dict(cases=samples, failed_coordinate_pairs=failures, entropy=greedy())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--standalone", action="store_true", help="skip the package cross-check")
    p.add_argument("--print", action="store_true", dest="emit", help="print new evidence")
    args = p.parse_args()
    text = json.dumps(check(not args.standalone), sort_keys=True, indent=2) + "\n"
    if args.emit:
        print(text, end="")
    else:
        require(text == (HERE / "checked.json").read_text(), "different evidence")
        print("All 561 feature pairs and 300 greedy menus checked.")
