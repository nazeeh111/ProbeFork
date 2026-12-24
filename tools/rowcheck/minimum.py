"""Exact population search at order two, six tests, three purchases.

The five low bits encode old responses. Bit 5 encodes the upgrade.
Coordinates of a signed assignment are old words. Signs describe their
response to the first upgrade. See README.md for the reduction.
"""

from __future__ import annotations

import argparse
import itertools as it
import json
import sys
from collections import Counter
from functools import cache, lru_cache
from math import comb

from .verify import check, flags, ids

WORDS = tuple(range(32))
TRIPLES = tuple(w for w in WORDS if w.bit_count() == 3)
LOW = tuple(w for w in WORDS if w.bit_count() <= 2)
TESTS = tuple(sum(1 << x for x in range(64) if x & (1 << j)) for j in range(6))


def changes():
    """Anchor an unchanged singleton at zero. Enumerate the changed signs."""
    # A nonzero term must have weight >= 3. Assign the ten triples.
    # The total and the five zero-side marginal counts fix the other six.
    permutations = []
    for p in it.permutations(range(5)):
        images = [sum(1 << p[j] for j in ids(t)) for t in TRIPLES]
        permutations.append(tuple(TRIPLES.index(t) for t in images))
    seen = set()
    for v in it.product((-1, 0, 1), repeat=10):
        if not any(v) or v in seen:
            continue
        f = dict(zip(TRIPLES, v, strict=True))
        for j in range(5):
            w = 31 ^ (1 << j)
            f[w] = -sum(f[t] for t in TRIPLES if t & w == t)
        f[31] = -sum(f.values())
        if any(abs(x) > 1 for x in f.values()):
            continue
        # Coordinate permutations and exchange of the upgrades preserve gaps.
        for p in permutations:
            seen.add(tuple(v[i] for i in p))
            seen.add(tuple(-v[i] for i in p))
        yield {w: s for w, s in f.items() if s}


def dot(f, g, tests):
    """Half the difference of squared cell counts after adding the upgrade."""
    return sum(a * b for x, a in f.items() for y, b in g.items() if (x ^ y) & tests == 0)


def unchanged(f):
    available = [x for x in WORDS[1:] if all((x ^ y).bit_count() >= 3 for y in f)]
    for signs in it.product((-1, 0, 1), repeat=len(available)):
        # Complement both final tests, if needed, to give g(0) = 1.
        g = {0: 1, **{x: s for x, s in zip(available, signs, strict=True) if s}}
        if all(dot(f, g, t) == 0 for t in LOW):
            yield g


@cache
def interval(a, b):
    """Every old word agreeing where these two endpoints agree."""
    return sum(1 << x for x in WORDS if (x ^ a) & (x ^ b) == 0)


def placements(f, g, size, counts):
    """Generate each feasible position set of this many old doubletons once."""
    unused = sum(1 << w for w in WORDS if w not in f and w not in g)
    # Every opposite singleton pair must span at least two doubletons.
    required = sorted(
        {interval(x, y) & unused for x in f for y in g}, key=lambda w: (w.bit_count(), w)
    )
    # A doubleton with no other doubleton between it and a singleton
    # must have that singleton's color. Test each proposed doubleton for a
    # consistent choice of color. Doubleton pairs impose no constraints.
    force = {
        1 << z: [tuple(interval(z, x) & unused & ~(1 << z) for x in color) for color in (f, g)]
        for z in ids(unused)
    }
    counts["positions"] += comb(unused.bit_count(), size)
    # Partition by the exact contents of the smallest compulsory interval.
    # This skips only placements that fail its two-doubleton requirement.
    inside = tuple(1 << z for z in ids(required[0]))
    outside = tuple(1 << z for z in ids(unused ^ required[0]))
    for i in range(2, min(size, len(inside)) + 1):
        for first in it.combinations(inside, i):
            for rest in it.combinations(outside, size - i):
                bits = first + rest
                d = sum(bits)
                if any((d & zone).bit_count() < 2 for zone in required[1:]):
                    continue
                counts["two_per_interval"] += 1
                flip = 0
                for z in bits:
                    red, blue = force[z]
                    if any(d & mask == 0 for mask in red):
                        if any(d & mask == 0 for mask in blue):
                            break
                        flip |= z
                else:
                    counts["alignable"] += 1
                    yield d, flip


def arms(f, g, d, flip):
    rows = []
    for x in WORDS:
        if x in f:
            rows.append((x, int(f[x] > 0), int(f[x] < 0)))
        elif x in g:
            rows.append((x, int(g[x] > 0), int(g[x] > 0)))
        elif d >> x & 1:
            for i in (0, 1):
                rows.append((x, i, i ^ (flip >> x & 1)))
    return tuple(tuple(x + (r[j] << 5) for x, *r in rows) for j in (0, 1))


def profile_tests(f, g):
    """Keep only old cells where changing the signs can alter both counts."""
    for t in LOW:
        # Larger old projections separate the two colors of singletons.
        # Every cell then has unchanged or exchanged final-bit counts.
        cells = []
        for word in sorted({x & t for x in f} & {x & t for x in g}):
            red = [s for x, s in f.items() if x & t == word]
            blue = [s for x, s in g.items() if x & t == word]
            if not sum(red) or not sum(blue):
                continue
            n = len(red) + len(blue)
            a = red.count(1) + blue.count(1)
            b = red.count(-1) + blue.count(1)
            zone = sum(1 << x for x in WORDS if x & t == word)
            cells.append((zone, a, n - a, b, n - b))
        if cells:
            yield cells


def matched(tests, d):
    for cells in tests:
        left, right = [], []
        for zone, a, a0, b, b0 in cells:
            extra = (d & zone).bit_count()
            left.extend((a + extra, a0 + extra))
            right.extend((b + extra, b0 + extra))
        if sorted(left) != sorted(right):
            return False
    return True


def validate_gap(a, b):
    """Recheck the retained separations directly without any search filters."""
    check(len(set(a)) == len(set(b)) == len(a) == len(b), "not resolved")
    check([w & 31 for w in a] == [w & 31 for w in b], "old tests differ")
    for t in range(64):
        left = Counter(x & t for x in a)
        right = Counter(x & t for x in b)
        check(t.bit_count() > 2 or left == right, "low-order counts")
        check(sorted(left.values()) == sorted(right.values()), "profile")
        check(flags(a, t) == flags(b, t), "row flags")


@lru_cache(maxsize=65536)
def last(live):
    n = live.bit_count()
    if n <= 2:
        return n
    # At most one side can be a singleton.
    return int(any((live & c).bit_count() in (1, n - 1) for c in TESTS))


def value(rows):
    """Unroll two purchases, then test for the best final singleton split."""
    support = sum(1 << x for x in rows)

    def second(live):
        return max(last(live & c) + last(live & ~c) for c in TESTS)

    return max(second(support & c) + second(support & ~c) for c in TESTS)


def audit(bound=22, *, progress=False):
    forms = 0
    pairs = []
    for f in changes():
        forms += 1
        pairs.extend((f, g, tuple(profile_tests(f, g))) for g in unchanged(f))
    report = {"changed_forms": forms, "signed_pairs": len(pairs), "by_population": {}}
    for n in range(1, bound + 1):
        counts = Counter()
        for f, g, tests in pairs:
            size, odd = divmod(n - len(f) - len(g), 2)
            if odd or size < 0:
                continue
            for d, flip in placements(f, g, size, counts):
                if not matched(tests, d):
                    continue
                counts["profiles"] += 1
                a, b = arms(f, g, d, flip)
                x, y = value(a), value(b)
                if x != y:
                    validate_gap(a, b)
                    counts["gaps"] += 1
                    check(n >= 22, f"smaller witness {a} {b} has scores {x} and {y}")
                    if "first" not in report:
                        report["first"] = {"n": n, "a": a, "b": b, "scores": [x, y]}
        if counts:
            report["by_population"][str(n)] = dict(counts)
            if progress:
                print(n, dict(counts), file=sys.stderr, flush=True)
    check(bound < 22 or "first" in report, "did not recover a 22-row witness")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bound", type=int, choices=range(1, 23), default=22)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.bound, progress=args.progress), indent=2))
