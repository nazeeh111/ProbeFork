"""Count all compatible ordered multiset pairs. No construction or planner imports."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb
from operator import add


def _orbits(m, n):
    """Ordinary word histograms, reducing by simultaneous signed permutations."""
    bits = m - 1
    size = 1 << bits
    transforms = []
    for order in permutations(range(bits)):
        dest = [sum(((i >> j) & 1) << t for t, j in enumerate(order)) for i in range(size)]
        transforms.extend(tuple(i ^ flips for i in dest) for flips in range(size))
    seen = set()
    for labels in combinations_with_replacement(range(size), n):
        freq = tuple(labels.count(i) for i in range(size))
        if freq in seen:
            continue
        images = {tuple(freq[j] for j in order) for order in transforms}
        seen.update(images)
        yield freq, len(images)
    if len(seen) != comb(size + n - 1, n):
        raise ValueError("incomplete ordinary projection census")


def _allocations(freq, m):
    """Every assignment of counts to test e on one setting, grouped by payoff."""
    records = Counter()
    n = sum(freq)
    # An ordinary branch can be pure only if it contains exactly one occupied site.
    branches = []
    for j in range(m - 1):
        for bit in (0, 1):
            sites = [i for i, f in enumerate(freq) if f and (i >> j & 1) == bit]
            if len(sites) == 1:
                branches.append((j, sites[0]))
    for positive in product(*(range(f + 1) for f in freq)):
        ones = sum(positive)
        if ones in (0, n):
            # A pair with only one constant e has distinct masks. With two
            # constants all one-step payoffs are identical on the two sides.
            continue
        negative = tuple(f - p for f, p in zip(freq, positive, strict=True))
        a, b = max(positive), max(negative)
        gain = [0] * m
        gain[-1] = (a if a == ones else 0) + (b if b == n - ones else 0)
        for j, i in branches:
            if positive[i] in (0, freq[i]):
                gain[j] += freq[i]
        records[ones, max(a, b), max(gain), tuple(gain)] += 1
    return records


def scan(m, n):
    """No width or cap formulas enter this enumeration."""
    pairs = positive = orbits = 0
    one, both = Counter(), Counter()
    peaks = (Counter(), Counter())
    for freq, orbit in _orbits(m, n):
        orbits += 1
        size = 1
        for f in freq:
            size *= f + 1
        pairs += orbit * size * size
        groups = _allocations(freq, m)
        for (a, na), (b, nb) in combinations(groups.items(), 2):
            if a[0] == b[0]:
                continue
            # e varies in both tables, masks agree, counts differ.
            premium = a[2] + b[2] - max(map(add, a[3], b[3]))
            w = min(a[1], b[1])
            if not 0 <= premium <= w:
                raise ValueError("inconsistent local premium")
            if premium:
                positive += 2 * orbit * na * nb
                for best, cap in zip(peaks, (w, max(a[1], b[1])), strict=True):
                    best[cap] = max(best[cap], premium)
            if premium == w:
                one[w] += 2 * orbit * na * nb
                if a[1] == b[1]:
                    both[w] += 2 * orbit * na * nb
    labels = 1 << (m - 1)
    coefficient = sum(
        comb(labels, j) * comb(3 * labels + n - j - 1, n - j) for j in range(min(labels, n) + 1)
    )
    if pairs != coefficient:
        raise ValueError("wrong multiplicity of ordered pairs")
    maxima = []
    for w in range(1, n + 1):
        values = [max((v for cap, v in best.items() if cap <= w), default=0) for best in peaks]
        if any(values):
            maxima.append([w, *values])
    return {
        "m": m,
        "n": n,
        "ordered": pairs,
        "positive": positive,
        "orbits": orbits,
        "maxima": maxima,
        "saturated": [[w, one[w], both[w]] for w in sorted(one)],
    }


def run():
    return [scan(m, n) for m, cap in ((2, 13), (3, 13), (4, 9)) for n in range(1, cap + 1)]
