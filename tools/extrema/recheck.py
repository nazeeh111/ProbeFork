"""A second enumeration for k=2, m=5. Standard library only.

Run python3 -I -S -B tools/extrema/recheck.py at the repository root.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path


def check(ok, where):
    if not ok:
        raise ValueError(where)


def trade_space():
    """Split delta into two halves on the fourth old bit."""
    slices = defaultdict(list)
    for d in product((-1, 0, 1), repeat=8):
        if sum(d):
            continue
        moments = tuple(sum(d[x] for x in range(8) if x & t) for t in (1, 2, 4))
        plus, minus = (sum(1 << i for i, z in enumerate(d) if z == sign)
                       for sign in (1, -1))
        slices[moments].append((plus, minus))
    trades = set()
    for moments, group in slices.items():
        for x, y in group:
            for z, t in slices[tuple(-v for v in moments)]:
                p, q = x | (z << 8), y | (t << 8)
                if p < q:
                    trades.add((p, q))
    return trades


def classify():
    """Generate old-test symmetries by adjacent swaps and one complement."""
    maps = [[x ^ 1 for x in range(16)]]
    for j in range(3):
        maps.append([x ^ (3 << j if ((x ^ (x >> 1)) >> j) & 1 else 0) for x in range(16)])
    trades = trade_space()
    while trades:
        first = min(trades)
        trades.remove(first)
        queue = [first]
        for p, q in queue:
            for perm in maps:
                x, y = (sum(1 << perm[i] for i in range(16) if (m >> i) & 1) for m in (p, q))
                t = (x, y) if x < y else (y, x)
                if t in trades:
                    trades.remove(t)
                    queue.append(t)
        yield first, len(queue)


def cells(m, tests):
    splits = defaultdict(int)
    for x in range(1 << m):
        splits[tuple((x >> j) & 1 for j in tests)] |= 1 << x
    return tuple(splits.values())


OLD = [cells(4, js) for n in (2, 3) for js in combinations(range(4), n)]
TRIPLES = [cells(5, js) for js in combinations(range(5), 3)]
ONE = [cells(5, (j,))[1] for j in range(5)]
PAIRS = [
    (i, j, cells(5, (i, j)), tuple(col for k, col in enumerate(ONE) if k not in (i, j)))
    for i, j in combinations(range(5), 2)
]


def families(p, q):
    """Accumulate profile keys as exact base-32 integers, including zeros."""
    data = defaultdict(list)
    allowed = 65535 ^ (p | q)
    common = allowed
    while common:
        left, right = p | common, q | common
        key = tuple(sum((1 << (5 * (left & s).bit_count()))
                        - (1 << (5 * (right & s).bit_count())) for s in parts)
                    for parts in OLD)
        data[key].append(common)
        common = (common - 1) & allowed
    return data.values()


def roots(s):
    # At three bits the best information split is balanced unless a
    # four-point support admits no 2/2 split. Check balance directly there.
    best = [[0, 0] for _ in range(5)]
    product = [[2**64, 2**64] for _ in range(5)]
    square = [[100, 100] for _ in range(5)]
    for i, j, part, cols in PAIRS:
        v, entropy, collision = [], [], []
        for block in part:
            w = block & s
            n = w.bit_count()
            left = n // 2
            if n in (4, 5):
                sizes = tuple((w & c).bit_count() for c in cols)
                v.append(int(1 in sizes or n - 1 in sizes))
                if n == 4 and 2 not in sizes:
                    left = 1
            else:
                v.append((0, 1, 2, 1, 0, 0, 0, 0, 0)[n])
            right = n - left
            entropy.append((left ** left) * (right ** right))
            collision.append(left * left + right * right)
        # First varying coordinate is i.
        for col, bit, a, b in ((i, 0, 0, 2), (i, 1, 1, 3), (j, 0, 0, 1), (j, 1, 2, 3)):
            best[col][bit] = max(best[col][bit], v[a] + v[b])
            product[col][bit] = min(product[col][bit], entropy[a] * entropy[b])
            square[col][bit] = min(square[col][bit], collision[a] + collision[b])
    return [a + b for a, b in best], min(a * b for a, b in product), min(a + b for a, b in square)


def fixed(s):
    return max(sum((s & mask).bit_count() == 1 for mask in part) for part in TRIPLES)


def enumerate_all():
    trade_counts, rows = defaultdict(Counter), defaultdict(Counter)
    information = Counter()
    tested = 0
    for (p, q), orbit in classify():
        changed = (p | q).bit_count()
        trade_counts[changed]["number"] += orbit
        trade_counts[changed]["orbits"] += 1
        f = 16 - changed
        # Coefficients of (1+2x+x^2)^f - (1+2x)^f by direct recurrence.
        any_count, strict = Counter({0: 1}), Counter()
        for _ in range(f):
            a, b = Counter(), Counter()
            for k, v in any_count.items():
                a[k] += v
                a[k + 1] += 2 * v
                a[k + 2] += v
                b[k + 2] += v
            for k, v in strict.items():
                b[k] += v
                b[k + 1] += 2 * v
            any_count, strict = a, b
        for k, v in strict.items():
            rows[k + changed]["strict"] += 2 * orbit * v
        for bucket in families(p, q):
            for t in bucket:
                rows[changed + 2 * t.bit_count()]["matched"] += 2 * orbit
            for l, h in combinations(bucket, 2):
                if not l & h:
                    continue
                a = (p | l) | ((q | h) << 16)
                b = (q | l) | ((p | h) << 16)
                (x, px, qx), (y, py, qy) = roots(a), roots(b)
                tested += 1
                gap = abs(max(x) - max(y))
                penalty = max(x) + max(y) - max(i + j for i, j in zip(x, y))
                disc = bool(gap) and fixed(a) == min(max(x), max(y))
                if px != py or qx != qy:
                    if px > py:
                        px, py, qx, qy = py, px, qy, qx
                    information[a.bit_count(), Fraction(py, px), qy - qx] += 4 * orbit
                d = rows[a.bit_count()]
                for key, value in (
                    ("matched", True), ("gap", gap), ("benefit", disc), ("disjoint", penalty),
                    ("gap_disjoint", gap and penalty), ("benefit_disjoint", disc and penalty),
                    ("unique_disjoint", penalty and x.count(max(x)) == y.count(max(y)) == 1),
                    ("product_diff", px != py), ("square_diff", qx != qy),
                    ("both", px != py and qx != qy),
                    ("both_and_value_gap", gap and px != py and qx != qy),
                ):
                    if value:
                        d[key] += 4 * orbit
                d["max_gap"] = max(d["max_gap"], gap)
                d["max_penalty"] = max(d["max_penalty"], penalty)
                if disc:
                    d["max_benefit_gap"] = max(d["max_benefit_gap"], gap)
    return trade_counts, rows, tested, information


if __name__ == "__main__":
    trades, rows, tested, information = enumerate_all()
    section = None
    pending = set(rows)
    for line in Path(__file__).with_name("enumeration.tsv").read_text().splitlines():
        name, *fields = line.split("\t")
        if name == "metric":
            break
        if name in ("changed", "rows", "witness", "information"):
            section, labels = name, fields
        elif section == "changed":
            actual = trades.pop(int(name))
            check([actual["number"], actual["orbits"]] == list(map(int, fields)), name)
        elif section in ("rows", "information"):
            if section == "rows":
                pending.remove(int(name))
            actual = rows[int(name)]
            check([actual[key] for key in labels] == list(map(int, fields)), (name, actual))
    check(not pending and not trades, "missing records")
    print("all trade, profile, threshold and extremum counts verified")
    print("nontrivial completion pairs scored after reductions", tested)
    for (n, ratio, delta), pairs in sorted(information.items()):
        print("rows", n, "product ratio", ratio, "square difference", delta, "pairs", pairs)
