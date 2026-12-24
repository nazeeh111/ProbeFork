"""Enumerate all one-device depth laws and exact two-device decision optima.

This module uses only the Python standard library. No simulator, planner,
learned policy or archived values are imported.
"""

from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import atan, pi, sqrt

# Ordinary column masks, A and B. Index 0 is in the low bit.
DESIGNS = {
    "pooled": (24, (15945702, 16547064, 12611712, 8421120, 16744448, 7006805, 10131125)),
    "pooled-perfect": (16, (64510, 33784, 58144, 64960, 65024, 45165, 21397)),
}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def words(n, columns):
    return tuple(sum(((c >> i) & 1) << j for j, c in enumerate(columns)) for i in range(n))


def children(s, j):
    return tuple(tuple(x for x in s if x >> j & 1 == y) for y in (0, 1))


def laws(rows, width):
    """Enumerate all histograms of informative full trees, including suboptimal ones."""

    @cache
    def visit(s):
        if len(s) == 1:
            return ((1,) + (0,) * width,)
        return tuple(sorted(set().union(*(split(s, j) for j in range(width)))))

    def split(s, j):
        a, b = children(s, j)
        if not a or not b:
            return set()
        return {
            (0,) + tuple(l[i] + r[i] for i in range(width)) for l, r in product(visit(a), visit(b))
        }

    all_laws = visit(rows)
    require(all_laws and all(sum(h) == len(rows) for h in all_laws), "tree counts")
    # Also certify all reachable partial states with a nonunique mean-optimal law.
    seen = set()
    fork = {}

    def follow(s):
        if s in seen or len(s) == 1:
            return
        seen.add(s)
        m = min(map(total, visit(s)))
        optimal = {}
        for j in range(width):
            winners = sorted(h for h in split(s, j) if total(h) == m)
            if winners:
                optimal[j] = winners
                for child in children(s, j):
                    follow(child)
        if len(set().union(*optimal.values())) > 1:
            key = sum(1 << i for i, r in enumerate(rows) if r in s)
            fork[key] = optimal

    follow(rows)
    return all_laws, fork


def total(h):
    return sum(i * c for i, c in enumerate(h))


def moment(h, z):
    return sum(c * z**i for i, c in enumerate(h)) / sum(h)


def forced(rows, width):
    """One row per horizon, including every possible first test."""

    @cache
    def value(s, b):
        if len(s) <= 1:
            return len(s)
        if not b:
            return 0
        return max(sum(value(t, b - 1) for t in children(s, j)) for j in range(width))

    return [
        [sum(value(t, b - 1) for t in children(rows, j)) for j in range(width)]
        for b in range(1, width + 1)
    ]


def expanded(rows, width):
    """A single unconstrained tree on the full pair library, ignoring factor structure."""
    full = tuple(x + (y << width) for x in rows for y in rows)
    cuts = tuple(sum(1 << i for i, x in enumerate(full) if x >> j & 1) for j in range(2 * width))

    @cache
    def opt(s, b):
        if not s & (s - 1):
            return 1
        if not b:
            return 0
        ceiling = min(s.bit_count(), 1 << b)
        best = 0
        for cut in cuts:
            a = s & cut
            if not a or a == s:
                continue
            best = max(best, opt(a, b - 1) + opt(s ^ a, b - 1))
            if best == ceiling:
                break
        return best

    result = [opt((1 << len(full)) - 1, b) for b in range(2 * width + 1)]
    opt.cache_clear()
    return result


def matched(a, b, m):
    checked = []
    for s in range(1 << m):
        aa, bb = [[w & s for w in rows] for rows in (a, b)]
        l, r = Counter(aa), Counter(bb)
        require(sorted(l.values()) == sorted(r.values()), "indexed profile")
        if s.bit_count() <= 2:
            require(l == r, "labeled counts")
        ll, rr = [[i for i, w in enumerate(xs) if f[w] == 1] for xs, f in ((aa, l), (bb, r))]
        require(ll == rr, "named isolation")
        checked.append([s, sorted(l.values()), ll])
    return checked


def mean_family(histograms):
    m = min(map(total, histograms))
    return tuple(h for h in histograms if total(h) == m)


def variance(h):
    n = sum(h)
    return Fraction(n * sum(i * i * c for i, c in enumerate(h)) - total(h) ** 2, n * n)


def critical_comparison(fork):
    """Check readiness for the exact reduction to a controlled sum of 11-row subtrees."""
    full = (1 << 24) - 1
    yes = 10131125
    no = full ^ yes
    fixed = (0, 0, 0, 4, 7, 2, 0)
    low = (0, 0, 1, 2, 8, 0, 0)
    high = (0, 0, 0, 6, 3, 2, 0)
    arm = lambda h: (0,) + tuple(x + y for x, y in zip(h[:-1], fixed[:-1], strict=True))
    require(set(fork) == {full, no}, "extra decision with variable optimal law")
    require(fork[no] == {3: [high], 4: [low]}, "conditional laws")
    require(
        fork[full] == {3: [arm(high)], 4: [arm(low)], 5: sorted([arm(high), arm(low)])},
        "mean-optimal first purchases",
    )
    n, columns = DESIGNS["pooled"]
    rows = words(n, (*columns[:-2], columns[-1]))
    require(mean_family(laws(children(rows, 5)[1], 6)[0]) == (fixed,), "fixed branch")
    require(total(low) == total(high) == 40, "conditional means")
    a, b = [variance(x) * Fraction(11, 24) for x in (low, high)]
    v = variance(arm(low)) - a
    require(v == variance(arm(high)) - b == Fraction(131, 528), "shared variance")
    l, h = sqrt(a), sqrt(b)
    serial = sqrt(v + b) / (sqrt(v + b) + sqrt(v + a))
    inter = 0.5 + (h * atan(h / sqrt(v)) - l * atan(l / sqrt(v))) / (pi * (l + h))
    require(0.5217 < serial < 0.5219 and 0.5365 < inter < 0.5367, "limiting values")
    return dict(common=str(v), residual=[str(a), str(b)], serial=serial, interleaved=inter)


def verify_pair(name):
    n, columns = DESIGNS[name]
    a, b = [words(n, (*columns[:-2], e)) for e in columns[-2:]]
    require(len(set(a)) == n == len(set(b)), "full resolution")
    require(len({w & 31 for w in a}) < n, "strict refinement")
    data = dict(matching=matched(a, b, 6))
    for label, rows in [("a", a), ("b", b)]:
        hist, fork = laws(rows, 6)
        winners = mean_family(hist)
        data[label] = dict(
            words=rows,
            forced=forced(rows, 6),
            histograms=hist,
            optimal=winners,
            variable_nodes=fork,
            mean=str(Fraction(total(winners[0]), n)),
            variances=sorted(str(variance(h)) for h in winners),
            two_devices=expanded(rows, 6),
        )
        if name == "pooled" and label == "b":
            data["critical"] = critical_comparison(fork)
    if name == "pooled":
        require(data["a"]["forced"] == data["b"]["forced"], "all forced values")
        require([data[l]["mean"] for l in "ab"] == ["113/24", "19/4"], "completion time")
        require([data[l]["two_devices"][9] for l in "ab"] == [390, 384], "two devices")
    else:
        require(data["a"]["optimal"] == ((0, 0, 0, 0, 16, 0, 0),), "guarantee in A")
        z = Fraction(3, 4)
        require(
            max(moment(h, z) for h in data["b"]["histograms"]) / z**4 == Fraction(95, 96),
            "deadline certificate",
        )
    return data
