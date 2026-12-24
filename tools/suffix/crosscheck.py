"""Check the symmetry reduction by enumerating every anchored assignment.

No native solver is needed. This routine uses an independent description of
test sides on distinct complete words with positive integer multiplicities.
"""

from __future__ import annotations

import json
import struct
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

from probefork import Selector, Table

from .bounds import catalog
from .model import actions, ensure, vector


@lru_cache(maxsize=180000)
def independent_side(sequence):
    """sequence contains (full word, multiplicity), sorted by word."""
    size = len(sequence)
    total = sum(v for _, v in sequence)
    squares = sum(v * v for _, v in sequence)
    ones = sum(v == 1 for _, v in sequence)
    geometry = [0] * 5
    direction = []
    for axis in (1, 2, 4, 8, 16):
        cell = sum(1 << i for i, (w, _) in enumerate(sequence) if w & axis)
        if cell == 0 or cell == (1 << size) - 1:
            continue
        # Use a canonical minority by integer encoding, independent of row zero.
        direction.append(min(cell, ((1 << size) - 1) ^ cell))
        positive = sum(mass for w, mass in sequence if w & axis)
        weight = min(positive, total - positive)
        classes = min(cell.bit_count(), size - cell.bit_count())
        geometry[0] = max(geometry[0], weight)
        geometry[1] = max(geometry[1], classes)
        geometry[2] += weight
        geometry[3] += classes
        geometry[4] += 1
    distinct = set(direction)
    pairs = [0, 0, 0, 0, 0]
    nearest = isolated = hard = 0
    for i, (w, mass) in enumerate(sequence):
        near, least = 6, size
        for j, (u, _) in enumerate(sequence):
            if i == j:
                continue
            distance = (w ^ u).bit_count()
            near = min(near, distance)
            if i < j:
                pairs[distance - 1] += 1
        if near < 6:
            nearest += mass * near
            for mask in distinct:
                same = mask.bit_count() if (mask >> i) & 1 else size - mask.bit_count()
                least = min(least, same)
            isolated += mass * (least == 1)
            hard = max(hard, least)
    return (
        total,
        size,
        squares,
        ones,
        *geometry,
        len(distinct),
        pairs[0],
        pairs[1],
        nearest,
        isolated,
        hard,
    )


def exhaustive():
    """Fix one test that isolates a *class*, orient it, and set that word to 16.

    At least one such test exists in every decision with unequal gains.
    All lower words are distinct 4-bit words. Enumerate them directly,
    with every ordered allocation of masses for repeated signatures.
    """
    out = defaultdict(set)
    count = Counter()
    for s in range(4, 18):
        for k in range(3, s + 1):
            if k == s:
                kind = "distinct"
            elif k == 3 and s <= 16:
                kind = "triples"
            elif s <= 6:
                kind = "other"
            else:
                continue
            allocations = [
                tuple(y - x for x, y in zip((0, *cut), (*cut, s), strict=True))
                for cut in combinations(range(1, s), k - 1)
            ]
            for remainder in combinations(range(16), k - 1):
                words = (*remainder, 16)
                tests = [x for x in (1, 2, 4, 8, 16) if any(x & word for word in words)]
                for masses in allocations:
                    count[kind] += 1
                    descriptors = set()
                    for axis in tests:
                        groups = [[], []]
                        for word, mass in zip(words, masses, strict=True):
                            groups[int(bool(word & axis))].append((word, mass))
                        value = sum(g[0][1] for g in groups if len(g) == 1)
                        a, b = sorted(independent_side(tuple(g)) for g in groups)
                        descriptors.add((value, (a, b)))
                    if len({entry[0] for entry in descriptors}) > 1:
                        out[kind, len(tests), s].add(tuple(sorted(descriptors)))
    independent_side.cache_clear()
    return out, count


def table(words, n, m, d):
    """Place the residual at an all-zero prefix. Split at each step if feasible."""
    p = m - d
    needed = n - len(words)
    extras = [1 << j for j in range(d, m)][:needed]
    extras += [v for v in range(1 << d, 1 << m) if v not in extras][: needed - len(extras)]
    complete = (*words, *extras)
    ensure(len(complete) == n and all(w < 1 << d for w in words), "invalid residual")
    result = Table(
        n, tuple(sum(((w >> j) & 1) << i for i, w in enumerate(complete)) for j in range(m))
    )
    live = result.full
    for j in range(d, m):
        if needed >= p:
            ensure(j in result.splitters(live), "constant prefix choice")
        live &= ~result.columns[j]
    ensure(live == (1 << len(words)) - 1, "wrong reconstructed survivors")
    return result, live


def compare_features(cases):
    """Use actual Table objects with the portable selector and score every unequal split."""
    seen = set()
    for row in cases:
        n = max(16, row.size)
        m = 7
        by_key = {k: (j, v) for j, v, k in actions(row.words)}
        untested = set(by_key) - seen
        if not untested:
            continue
        t, live = table(row.words, n, m, 5)
        agent = Selector(t)
        for key in untested:
            j, expected = by_key[key]
            v = agent.features(live, 1, j)
            ensure(struct.pack("<34f", *v) == vector(n, m, key, False), "wrong input vector")
            bit = live & t.columns[j]
            gain = sum(g.bit_count() for g in (bit, live ^ bit) if g in t.blocks)
            ensure(gain == expected, "wrong gain")
            seen.add(key)
    return len(seen)


def audit():
    reference, original = exhaustive()
    cases = list(catalog())
    reduced = defaultdict(set)
    for row in cases:
        reduced[row.kind, row.r, row.size].add(row.choices)
    ensure(reduced == reference, "orbit or class enumeration mismatch")
    return {
        "anchored_assignments": dict(original),
        "buckets": len(reference),
        "representatives": len(cases),
        "portable_features": compare_features(cases),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
