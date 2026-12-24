"""Directly check selected five-test pairs without imports from ProbeFork."""

from collections import Counter
from itertools import combinations, product
from math import prod

PAIRS = [
    ("information", 2399570953, 2399767558),
    ("joint", 3894318976, 3784220176),
    ("penalty", 2249810405, 2250596825),
    ("disjoint", 3292963369, 3293159974),
    ("large value gap", 3458189184, 3348090384),
    ("large information gap", 3442068294, 3441871689),
]


def require(value):
    if not value:
        raise ValueError("witness mismatch")


def unfold(s):
    words = sorted((w for w in range(32) if (s >> w) & 1), key=lambda w: w & 15)
    return [tuple((w >> j) & 1 for j in range(5)) for w in words]


def run(rows):
    # Independent minima for negative singleton count, product and square sum.
    roots = [[0, 2**64, 1000] for _ in range(5)]
    fixed = [0, 2**64, 1000]
    witnesses = [None] * 3
    tested = 0
    menu = set(range(5))
    for i in menu:
        for a, b in product(menu - {i}, repeat=2):
            branch = [(2 * r[i] + r[(a, b)[r[i]]], r) for r in rows]
            for end in product(menu - {i, a}, menu - {i, a}, menu - {i, b}, menu - {i, b}):
                counts = [0] * 8
                for prefix, r in branch:
                    counts[2 * prefix + r[end[prefix]]] += 1
                cost = -counts.count(1), prod(s ** s for s in counts), sum(s * s for s in counts)
                tree = "".join("abcde"[v] for v in (i, a, b, *end))
                for j, v in enumerate(cost):
                    if witnesses[j] is None or v < witnesses[j][0]:
                        witnesses[j] = v, tree, "".join(map(str, counts))
                    roots[i][j] = min(roots[i][j], v)
                    if a == b and len(set(end)) == 1:
                        fixed[j] = min(fixed[j], v)
                tested += 1
    require(tested == 6480)
    for label, scores, witness in zip(("singleton", "product", "squares"), zip(*roots), witnesses):
        print(label, "per root", scores, "best", witness)
    return fixed


def show(tag, left, right):
    a, b = unfold(left), unfold(right)
    require([r[:4] for r in a] == [r[:4] for r in b])
    require(len({r[:4] for r in a}) < len(a))
    for k in range(6):
        for js in combinations(range(5), k):
            x, y = (Counter(tuple(row[j] for j in js) for row in rows) for rows in (a, b))
            require(sorted(x.values()) == sorted(y.values()) and (k > 2 or x == y))
    columns = list(zip(*a)) + [list(zip(*b))[-1]]
    print(tag, len(a), "rows", left, right)
    print("column masks", [sum(v << i for i, v in enumerate(c)) for c in columns])
    print("columns", " ".join("".join(map(str, c)) for c in columns))
    fixed_a, fixed_b = run(a), run(b)
    require(fixed_a == fixed_b)
    print("common fixed", fixed_a)
    print()


if __name__ == "__main__":
    for record in PAIRS:
        show(*record)
