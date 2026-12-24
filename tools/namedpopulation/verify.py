"""Audit coverage by re-anchoring normalized patterns, independently of the C++ orbit code."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from math import factorial

from .catalog import (
    Entry,
    aligned,
    check,
    inputs,
    population_text,
    records_text,
    support,
)

GROUP = factorial(5) * 32 * 2 * 2
CUTS = tuple(sum(1 << w for w in range(64) if w >> i & 1) for i in range(6))
PERMUTATIONS = [
    tuple(sum(((w >> i) & 1) << j for j, i in enumerate(p)) for w in range(32))
    for p in permutations(range(5))
]


def parse_records(text):
    data = [tuple(map(int, row.split("\t"))) for row in text.splitlines()[1:]]
    check(text == records_text(data), "unsorted or malformed normalized records")
    check(len({(i, d) for i, d, _ in data}) == len(data), "alignment counted twice")
    return data


def parse_population(text):
    entries = []
    for row in text.splitlines()[1:]:
        n, weight, x, y, cols, qa, qb = row.split("\t")
        vectors = [tuple(map(int, s.split(","))) for s in (cols, qa, qb)]
        entries.append(Entry(int(n), int(weight), int(x), int(y), *vectors))
    check(text == population_text(entries), "unsorted or malformed population")
    return entries


@lru_cache(maxsize=16384)
def best(mask, remaining):
    """Independent recursive optimizer on support subsets."""
    if mask.bit_count() <= 1:
        return mask.bit_count()
    if not remaining:
        return 0
    # A deterministic test cannot improve the remaining optimum.
    return max(
        best(mask & cut, remaining - 1) + best(mask & ~cut, remaining - 1)
        for cut in CUTS
        if mask & cut not in (0, mask)
    )


def scores(mask):
    return tuple(best(mask & cut, 2) + best(mask & ~cut, 2) for cut in CUTS)


def verify_rows(a, b):
    n = len(a)
    check(0 < n == len(b) <= 64, "bad row count")
    check(len(set(a)) == len(set(b)) == n, "repeated complete word")
    check(all((s ^ t) in (0, 32) for s, t in zip(a, b, strict=True)), "ordinary test changed")
    for subset in range(64):
        u, v = (Counter(w & subset for w in rows) for rows in (a, b))
        check(subset.bit_count() > 2 or u == v, f"labeled counts at {subset}")
        check(sorted(u.values()) == sorted(v.values()), f"profile at {subset}")
        check(
            all((u[s & subset] == 1) == (v[t & subset] == 1) for s, t in zip(a, b, strict=True)),
            f"named mismatch at {subset}",
        )
    qa, qb = scores(support(a)), scores(support(b))
    va, vb = max(qa), max(qb)
    check(
        {j for j in range(6) if qa[j] == va}.isdisjoint(j for j in range(6) if qb[j] == vb),
        "shared optimal opening",
    )
    forced = max(abs(s - t) for s, t in zip(qa, qb, strict=True))
    common = va + vb - max(s + t for s, t in zip(qa, qb, strict=True))
    return n, min(va, vb), max(va, vb), forced, common


def normalized_targets(coverage):
    targets = {}
    for i, line in enumerate(coverage, 1):
        code = line.split()[1]
        a = sum(1 << (j + 32 * c.isupper()) for j, c in enumerate(code) if c != ".")
        b = sum(1 << (j + 32 * (c in "aB")) for j, c in enumerate(code) if c != ".")
        targets[a, b] = i
    check(len(targets) == len(coverage), "repeated pattern")
    return targets


def anchored_mass(coverage):
    """Undo the original singleton normalization by counting marked anchors."""
    mass = {}
    for i, line in enumerate(coverage, 1):
        code = line.split()[1]
        signed = set()
        for perm in PERMUTATIONS:
            a, b = (sum(1 << perm[w] for w, c in enumerate(code) if c == sign) for sign in "aA")
            signed.update(((a, b), (b, a)))
        # Choose the marked ordinary word and the original reading there.
        # Then remove the mark by dividing by the number of eligible sites.
        mass[i] = Fraction(32 * 2 * len(signed), code.lower().count("b"))
    return mass


def anchors(a, b, targets):
    """Count every group element carrying this pair to each normalized record.

    Choosing the preimage of the unchanged positive singleton at zero
    fixes the translation and common replacement sign after permutation.
    This covers all normalizing elements, including all arm exchanges.
    """
    sites = Counter(w & 31 for w in a)
    singles = [(s & 31, s & 32, t & 32) for s, t in zip(a, b, strict=True) if sites[s & 31] == 1]
    doubles = [w for w in sites if sites[w] == 2]
    hits = Counter()
    for anchor, left, right in singles:
        if left != right:
            continue
        sign = 32 ^ left
        for perm in PERMUTATIONS:
            x = sum(1 << (perm[w ^ anchor] | (s ^ sign)) for w, s, _ in singles)
            y = sum(1 << (perm[w ^ anchor] | (t ^ sign)) for w, _, t in singles)
            for pair in ((x, y), (y, x)):
                if pair in targets:
                    d = sum(1 << perm[w ^ anchor] for w in doubles)
                    hits[targets[pair], d] += 1
    return hits


def unpack(entry):
    n, weight, x, y, cols, qa, qb = entry
    check(1 <= n <= 64 and 0 < x < y < 1 << 64, "support order or range")
    check(1 <= weight <= GROUP, "weight out of range")
    check(len(cols) == 7 and all(0 <= c < 1 << n for c in cols), "column range")
    a, b = [
        [sum(((c >> i) & 1) << j for j, c in enumerate(cs)) for i in range(n)]
        for cs in (cols[:6], cols[:5] + cols[6:])
    ]
    check((support(a), support(b)) == (x, y), "columns disagree with support masks")
    check((a, b) == aligned(x, y), "unexpected row order or alignment")
    check((qa, qb) == (scores(x), scores(y)), "incorrect forced counts")
    return a, b


def audit(records, entries, coverage, spectrum):
    pairs = inputs(records, coverage)
    bins = {}
    for (i, d, _), (a, b) in zip(records, pairs, strict=True):
        bins[i, d] = verify_rows(a, b)
    check(Counter(bins.values()) == spectrum, "different disjoint-opening spectrum")
    check(len({(support(a), support(b)) for a, b in pairs}) == len(records), "duplicate support")
    targets = normalized_targets(coverage)
    mass = anchored_mass(coverage)
    remaining = set(bins)
    for entry in entries:
        a, b = unpack(entry)
        metric = verify_rows(a, b)
        hits = anchors(a, b, targets)
        check(hits and hits.keys() <= remaining, "unknown or overlapping normalized records")
        for key, multiplicity in hits.items():
            check(bins[key] == metric, "inconsistent orbit metrics")
            check(multiplicity * entry.weight == GROUP, "wrong orbit mass")
        check(sum(mass[i] for i, _ in hits) == entry.weight, "marked-anchor mass mismatch")
        remaining.difference_update(hits)
    check(not remaining, "incomplete support coverage")
    return pairs
