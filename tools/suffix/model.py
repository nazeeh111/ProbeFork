"""Integer statistics of possible last purchases. No training code is needed."""

from __future__ import annotations

import struct
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations
from math import comb


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=65536)
def side(words: tuple[int, ...]):
    """Sufficient integers for one potential survivor set, including repeats."""
    masses = Counter(words)
    n, k = len(words), len(masses)
    first = words[0]
    cuts = []
    small = Counter({w: k for w in masses})
    row_counts = []
    class_counts = []
    for j in range(max(words).bit_length()):
        # Complement each column so that the first word is a zero.
        pos = tuple(w for w in masses if ((w ^ first) >> j) & 1)
        if not pos:
            continue
        cuts.append(pos)
        total = sum(masses[w] for w in pos)
        row_counts.append(min(total, n - total))
        class_counts.append(min(len(pos), k - len(pos)))
        for w in masses:
            small[w] = min(small[w], len(pos) if w in pos else k - len(pos))
    head = (
        n,
        k,
        sum(r * r for r in masses.values()),
        sum(r == 1 for r in masses.values()),
        max(row_counts, default=0),
        max(class_counts, default=0),
        sum(row_counts),
        sum(class_counts),
        len(cuts),
        len(set(cuts)),
    )
    if k == 1:
        return head + (0,) * 5
    pairs = [(a ^ b).bit_count() for a, b in combinations(masses, 2)]
    nearest = sum(
        count * min((a ^ b).bit_count() for b in masses if b != a) for a, count in masses.items()
    )
    return (
        *head,
        pairs.count(1),
        pairs.count(2),
        nearest,
        sum(masses[w] for w, v in small.items() if v == 1),
        max(small.values()),
    )


def actions(words):
    """Split index, row count certified and sorted branch descriptors."""
    for j in range(max(words).bit_length()):
        lo = tuple(x for x in words if not ((x >> j) & 1))
        hi = tuple(x for x in words if (x >> j) & 1)
        if lo and hi:
            a, b = sorted((side(lo), side(hi)))
            yield j, a[0] * (a[1] == 1) + b[0] * (b[1] == 1), (a, b)


def normalize(n, m, key, limited):
    def describe(stats):
        w, k, sq, unique, maxw, maxk, sumw, sumk, r, cuts, one, two, near, iso, hard = stats
        common = (
            w / n,
            k / n,
            k / (k + 1),
            sq / (w * w),
            unique / k,
            2 * maxw / w,
            2 * maxk / k,
            2 * sumw / (m * w),
            2 * sumk / (m * k),
            r / m,
        )
        if limited:
            return common + (0,) * 6
        pairs = max(comb(k, 2), 1)
        return (*common, cuts / m, one / pairs, two / pairs, near / (w * m), iso / w, hard / k)

    a, b = map(describe, key)
    fields = [v for pair in zip(a, b, strict=True) for v in pair]
    return (*fields, 1 / 8, m / 25)


def vector(n, m, key, limited):
    return struct.pack("<34f", *normalize(n, m, key, limited))


def anchored(d, s):
    """One good test is the highest bit, its sole 1 is the last row.

    After complementing the other d-1 bits to zero there, all remaining
    rows are an unordered subset in dimension d-1. Their coordinate
    permutations preserve every score and class size.
    """
    high = 1 << (d - 1)
    if not 4 <= s <= high + 1:
        return
    ensure(comb(high, s - 1) <= 1_000_000, "requested layer exceeds enumeration limit")
    maps = [
        tuple(sum(((v >> i) & 1) << j for j, i in enumerate(order)) for v in range(high))
        for order in permutations(range(d - 1))
    ]
    seen = set()
    for combination in combinations(range(high), s - 1):
        key = sum(1 << v for v in combination)
        if key in seen:
            continue
        for perm in maps:
            seen.add(sum(1 << perm[v] for v in combination))
        yield (*combination, high)
    ensure(len(seen) == comb(high, s - 1), "missed orbit")


def decisive(candidates):
    """A counterexample needs unequal gains. Keep one witness for each action menu."""
    seen = set()
    for words in candidates:
        choices = list(actions(words))
        if len({v for _, v, _ in choices}) < 2:
            continue
        signature = tuple(sorted({(v, key) for _, v, key in choices}))
        if signature not in seen:
            seen.add(signature)
            yield words, signature


def weighted(d, s, k):
    """All sets of k clean classes and positive multiplicities up to symmetry.

    Normalize polarity by placing the first class on the zero side of every
    remaining test. A nonconstant test then selects a nonempty subset of the
    other k-1 classes. Its index is immaterial to strict logit comparisons.
    """
    from itertools import combinations_with_replacement

    ensure(2 <= d <= 5 and 3 <= k <= min(5, s - 1), "unsupported weighted layer")
    weights = []
    for cuts in combinations(range(1, s), k - 1):
        group = tuple(b - a for a, b in zip((0, *cuts), (*cuts, s), strict=True))
        if tuple(sorted(group)) == group:
            weights.append(group)
    for cols in combinations_with_replacement(range(1, 1 << (k - 1)), d):
        names = (0, *(sum(((x >> i) & 1) << j for j, x in enumerate(cols)) for i in range(k - 1)))
        if len(set(names)) != k:
            continue
        for counts in weights:
            yield tuple(
                sorted(w for w, mass in zip(names, counts, strict=True) for _ in range(mass))
            )
