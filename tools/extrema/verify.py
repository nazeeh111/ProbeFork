"""Replay the finite witnesses with the project's own Oracle and labeled rows.

Run python3 -I -S -B tools/extrema/verify.py at the repository root.
"""

from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import prod
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from probefork import Table  # noqa: E402
from probefork.hierarchy import lift  # noqa: E402
from probefork.oracle import Oracle, blind_regret  # noqa: E402


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def unpack(support, m):
    """Sort by old test word, breaking ties by new bit."""
    words = [w for w in range(1 << m) if (support >> w) & 1]
    words.sort(key=lambda w: w & ((1 << (m - 1)) - 1))
    columns = tuple(
        sum(((x >> j) & 1) << i for i, x in enumerate(words)) for j in range(m)
    )
    return Table(len(words), columns)


def match(tables, k):
    a, b = tables
    n, m = a.n, a.m
    require((n, m) == (b.n, b.m) and m == k + 3, "dimensions")
    require(a.columns[:-1] == b.columns[:-1], "old tests")
    require(len(Table(n, a.columns[:-1]).blocks) < n, "no old duplicate")
    require(len(a.blocks) == len(b.blocks) == n, "full signatures")
    rows = [t.rows() for t in tables]
    for j in range(m + 1):
        for tests in combinations(range(m), j):
            u, v = [Counter(tuple(r[i] for i in tests) for r in arm) for arm in rows]
            require(sorted(u.values()) == sorted(v.values()), ("bad profile", tests))
            if j <= k:
                require(u == v, ("bad labeled law", tests))


def metrics(tables, k):
    match(tables, k)
    planners = tuple(Oracle(t) for t in tables)
    x, y = (tuple(v.solved for v in p.q(k + 1)) for p in planners)
    a, b = (p.fixed(k + 1)[0] for p in planners)
    require(a == b, "different fixed optima")
    penalty = max(x) + max(y) - max(m + n for m, n in zip(x, y))
    require(blind_regret(*tables, k + 1) == Fraction(penalty, 2 * tables[0].n), "regret")
    return x, y, a, max(x) - max(y), penalty


def entries(path):
    active = False
    for line in path.read_text().splitlines():
        cols = line.split("\t")
        if cols[0] in {"witness", "target"}:
            active = True
            continue
        if cols[0] in {"rows", "changed", "information", "metric"}:
            active = False
        if not active:
            continue
        name, n, a, b, x, y, fixed, gap, penalty = cols
        def scores(text):
            v = text.strip(",").split(",") if "," in text else text
            return tuple(map(int, v))
        yield name, int(n), (int(a), int(b)), (scores(x), scores(y), int(fixed), int(gap), int(penalty))


def check_file(path, k):
    total = 0
    minima = {}
    for name, n, masks, expected in entries(path):
        tables = tuple(unpack(s, k + 3) for s in masks)
        require(tables[0].n == n, "size")
        actual = metrics(tables, k)
        require(actual == expected, (masks, expected, actual))
        x, y, fixed, gap, penalty = actual
        if "disjoint" in name:
            require(penalty > 0, name)
        if "gap" in name or "benefit" in name:
            require(gap > 0, name)
        if "benefit" in name:
            require(max(y) == fixed, name)
        if "unique" in name:
            require(x.count(max(x)) == y.count(max(y)) == 1, name)
        minima[name] = min(n, minima.get(name, n))
        total += 1
    print(path.name, "verified witnessed rows", total, "smallest per label", minima)


def brute_information(table):
    """Route all 6,480 complete depth-three trees with no repeated tests."""
    tests = set(range(5))
    rows = table.rows()
    low_product = low_square = None
    total = 0
    for i in tests:
        for a, b in product(tests - {i}, repeat=2):
            la = tests - {i, a}
            lb = tests - {i, b}
            partial = [(2 * r[i] + r[(a, b)[r[i]]], r) for r in rows]
            for end in product(la, la, lb, lb):
                sizes = [0] * 8
                for prefix, row in partial:
                    sizes[2 * prefix + row[end[prefix]]] += 1
                tree = (i, a, b, *end)
                p = prod(s ** s for s in sizes)
                q = sum(s ** 2 for s in sizes)
                if low_product is None or p < low_product[0]:
                    low_product = p, tree, sizes
                if low_square is None or q < low_square[0]:
                    low_square = q, tree, sizes
                total += 1
    require(total == 6480, "tree enumeration")
    return low_product, low_square


def check_information(path):
    seen = set()
    for line in path.read_text().splitlines():
        if not line.startswith("cost\t"):
            continue
        n, a, b, pa, pb, qa, qb = map(int, line.split("\t")[1:])
        if (a, b) in seen:
            continue
        tables = tuple(unpack(s, 5) for s in (a, b))
        match(tables, 2)
        seen.add((a, b))
        for t, p, q in zip(tables, (pa, pb), (qa, qb)):
            left, right = brute_information(t)
            require((n, p, q) == (t.n, left[0], right[0]), (a, b, left, right))
        print("verified information", n, (a, b), (pa, pb), (qa, qb))
    for n in (10, 16):
        values = [brute_information(t) for t in lift(2, n)]
        outcomes = [tuple(x[0] for x in v) for v in values]
        require(outcomes[0] == outcomes[1], ("negative control", n, values))
        print("negative control", n, "both arms", outcomes[0])


def expand(pair, k, base=2):
    d = k - base
    result = []
    for support in pair:
        seed = unpack(support, base + 3)
        n = seed.n
        repeat = sum(1 << (n * z) for z in range(1 << d))
        extra = tuple(
            sum(((1 << n) - 1) << (n * z) for z in range(1 << d) if (z >> j) & 1)
            for j in range(d)
        )
        parity = 0
        for c in extra:
            parity ^= c
        old = tuple(c * repeat for c in seed.columns[:-1])
        new = seed.columns[-1] * repeat ^ parity
        result.append(Table(n * (1 << d), (*old, *extra, new)))
    return tuple(result)


def information(table, k):
    @cache
    def best(cell, mask):
        if mask.bit_count() == k + 1:
            s = cell.bit_count()
            return s ** s, s * s
        candidates = []
        for j, col in enumerate(table.columns):
            if mask & (1 << j):
                continue
            after = mask | (1 << j)
            pa, qa = best(cell & col, after)
            pb, qb = best(cell & ~col, after)
            candidates.append((pa * pb, qa + qb))
        return tuple(map(min, zip(*candidates)))

    adaptive = best(table.full, 0)
    fixed = []
    for js in combinations(range(table.m), k + 1):
        profile = Table(table.n, tuple(table.columns[j] for j in js)).blocks
        sizes = [s.bit_count() for s in profile]
        fixed.append((prod(s ** s for s in sizes), sum(s * s for s in sizes)))
    return adaptive, tuple(map(min, zip(*fixed)))


def check_cost_lifts():
    for pair, a, b in (
        ((2399570953, 2399767558), (256, 20), (432, 22)),
        ((3894318976, 3784220176), (4096, 26), (6912, 28)),
        ((3442068294, 3441871689), (65536, 32), (186624, 36)),
    ):
        for k in range(2, 6):
            scale = 1 << (k - 2)
            tables = expand(pair, k)
            match(tables, k)
            for t, target in zip(tables, (a, b)):
                expected = tuple((p ** scale, q * scale) for p, q in (target, b))
                require(information(t, k) == expected, ("information lift", pair, k))
        print("exact adaptive and fixed information costs verified through k=5", pair)


if __name__ == "__main__":
    check_file(HERE / "enumeration.tsv", 2)
    check_file(HERE / "six.tsv", 3)
    check_file(HERE / "eighteen.tsv", 3)
    check_information(HERE / "enumeration.tsv")
    check_cost_lifts()
    for n in (10, 16):
        print("repository seed", n, metrics(lift(2, n), 2))
    for pair in ((2249810405, 2250596825), (3458189184, 3348090384), (3894318976, 3784220176)):
        x, y, f, gap, penalty = metrics(expand(pair, 2), 2)
        for k in range(3, 6):
            a, b, batch, diff, _ = metrics(expand(pair, k), k)
            scale = 1 << (k - 2)
            require((max(a), max(b), batch, diff) == tuple(
                v * scale for v in (max(x), max(y), f, gap)
            ), ("bad lifted metrics", pair, k))
        print("lift through k=5", pair, "seed forced scores", x, y, "seed penalty", penalty)
    for pair, target in (
        ((2452219244218237078, 2452219437491765353), (13, 12, 10)),
        ((4629713155826723945, 4629712962553195670), (15, 14, 14)),
    ):
        for k in range(3, 6):
            x, y, fixed, _, _ = metrics(expand(pair, k, 3), k)
            expected = tuple(w << (k - 3) for w in target)
            require((max(x), max(y), fixed) == expected, ("six-test lift", pair, k))
        print("six-test lift through k=5", pair)
