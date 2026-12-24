"""A matched pair of critical weights with *every* indexed fixed profile equal.

The exact tree enumeration counts ordered decisions on both branches,
including unreachable branches. Repeated tests on a path are prohibited.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import cache
from fractions import Fraction
from itertools import product
import json

from .common import require
from .utility import columns, lexicographic, meter

SEED = (0, 5, 6, 3, 8, 10, 21, 17, 13, 13, 9, 9, 14, 14, 12, 12)
STANDARD = (0, 5, 6, 3, 104, 105, 118, 114, 32, 32, 33, 33, 67, 67, 71, 71)


def lift(extra=0, standard=False):
    """Append fair bits and combine their parity with the changed detector."""
    require(type(extra) is int and extra >= 0, "nonnegative number of bits")
    seed, width = (STANDARD, 7) if standard else (SEED, 5)
    a, b = [], []
    for z in range(1 << extra):
        for i, base in enumerate(seed):
            v = (base | z << width) ^ (z.bit_count() & 1)
            a.append(v)
            b.append(v ^ (i < 4))
    control = sum((((w >> 1) ^ (w >> 2)) & 1) << i for i, w in enumerate(a))
    if standard:
        control = sum(((1 ^ (w >> 2) ^ (w >> 3) ^ (w >> 7)) & 1) << i for i, w in enumerate(a))
    return a, b, width + extra, control


def profile(rows, subset):
    """A cell contains a multiset of full class sizes, including repeated sizes."""
    cells = defaultdict(list)
    for word, n in Counter(rows).items():
        cells[word & subset].append(n)
    return {t: tuple(sorted(v)) for t, v in cells.items()}


def law(a, b, width, budget, control):
    from .population import partition

    left, right = columns(a, width), columns(b, width)
    require(left[1:] == right[1:] and left[0] != right[0], "one changed detector")
    base = partition([w >> 1 for w in a])
    fixed = partition([(w & ~1) | (control >> i & 1) for i, w in enumerate(a)])
    require(
        base == fixed and partition(a) == partition(b) and len(base) < len(partition(a)),
        "resolution or control",
    )
    n = len(a)
    all_rows = (1 << n) - 1
    for x in (left[0], right[0], control):
        require(x.bit_count() == control.bit_count(), "changed detector marginal")
        cuts = {min(c, c ^ all_rows) for c in [*left[1:], x]}
        require(len(cuts) == width and 0 not in cuts, "degenerate menu")
    count = different = 0
    best = {}
    for mask in range(1 << width):
        x, y = profile(a, mask), profile(b, mask)
        require(Counter(x.values()) == Counter(y.values()), "fixed batch profile")
        if mask.bit_count() < budget:
            require(x == y, "low-order counts by class size")
            count += 1
        elif mask.bit_count() == budget and x != y:
            different += 1
        if mask.bit_count() <= budget:
            c = sum(v[0] for v in x.values() if len(v) == 1)
            p = sum(v == (1,) for v in x.values())
            best[c] = max(best.get(c, -1), p)
    require(different > 0, "no labeled boundary difference")
    return dict(projections=1 << width, labeled=count, different_at_budget=different, fixed=best)


def summarize(attained):
    """Compute the best singleton count for each total and the strict threshold."""
    max_p = {}
    for c, p in attained:
        max_p[c] = max(max_p.get(c, -1), p)
    c = max(max_p)
    score = {k: 2 * u - k for k, u in max_p.items()}
    price = max(Fraction(v - score[c], c - k) for k, v in score.items() if k < c)
    meter(score, price)
    return dict(
        c=c,
        p=max_p[c],
        pmax=max(max_p.values()),
        signed=max(score.values()),
        critical=str(price),
        frontier=max_p,
        trees=sum(attained.values()),
    )


def enumerate_trees(rows, width, budget, full):
    """Histogram of all outcomes, with multiplicities of ordered tree encodings."""

    @cache
    def visit(mask, bits):
        live = [w for w in rows if w & mask == bits]
        s = len(live)
        out = Counter()
        more = mask.bit_count() < budget
        if not full or not more:
            if s and min(live) == max(live):
                out[s, int(s == 1)] += 1
            else:
                out[0, 0] += 1
        if more:
            for j in range(width):
                if mask >> j & 1:
                    continue
                low = visit(mask | 1 << j, bits)
                high = visit(mask | 1 << j, bits | 1 << j)
                for ((c, p), u), ((d, q), v) in product(low.items(), high.items()):
                    out[c + d, p + q] += u * v
        return out

    hist = visit(0, 0)
    size = 1
    for m in range(width - budget + 1, width + 1):
        size = int(not full) + m * size * size
    require(sum(hist.values()) == size, "missed acquisition trees")
    result = summarize(hist)
    result["states"] = visit.cache_info().currsize
    visit.cache_clear()
    return result


def check(extra, standard=False):
    a, b, width, control = lift(extra, standard)
    h = 3 + extra
    fixed = law(a, b, width, h, control)
    sides = []
    for i, rows in enumerate((a, b)):
        free = enumerate_trees(rows, width, h, False)
        complete = enumerate_trees(rows, width, h, True)
        scale = 1 << extra
        pmax = (6 if standard else 5) * scale
        if standard:
            expected = (9 * scale, (1 + 2 * i) * scale, pmax, pmax, str(11 - 4 * i))
        else:
            expected = (8 * scale, (4 - 2 * i) * scale, pmax, pmax, str(3 + 4 * i))
        require(
            tuple(free[key] for key in ("c", "p", "signed", "pmax", "critical")) == expected,
            "adaptive frontier",
        )
        require(
            free["frontier"][pmax] == free["frontier"][expected[0] - scale] == pmax,
            "switching witnesses",
        )
        c, p = expected[:2]
        require(max(lexicographic(rows, width, h)) == (c, 2 * p - c), "distinct-word replay")
        sides.append(dict(free=free, complete=complete))
    return dict(n=len(a), b=h, width=width, matches=fixed, arms=sides)


def run():
    return [check(extra) for extra in range(3)] + [check(extra, True) for extra in range(2)]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
