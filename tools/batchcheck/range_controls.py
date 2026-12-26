"""Check the two exceptional cases of the scalar range proof. Python 3.11+."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path


def par(x):
    return x.bit_count() % 2


def allocations(total, k=8):
    if k == 1:
        yield (total,)
        return
    for a in range(total + 1):
        for v in allocations(total - a, k - 1):
            yield (a, *v)


def edges(a, b):
    for i in (0, 3, 5, 6):
        for j in (i ^ 1, i ^ 2, i ^ 4):
            if a[i] + a[j] >= 4 and 1 in (a[i], a[j]) and 1 not in (b[i], b[j]):
                yield i, j


def eliminate():
    """Enumerate primary edge matchings passing the necessary numerical conditions."""
    checked = 0
    hist = Counter()
    left = Counter()
    for N in range(1, 13):
        # There cannot be 3 losses since each requires 4 names and the
        # other arm has F>=3 nonoverlapping winners. No loss of >2 is possible.
        for s in range(1, N // 4 + 1):
            for z in allocations(N - 4 * s):
                checked += 1
                a = tuple(v + par(i) * s for i, v in enumerate(z))
                b = tuple(v + (1 - par(i)) * s for i, v in enumerate(z))
                F = a.count(1)
                if b.count(1) != F or not F:
                    continue
                assert sum(a) == sum(b) == N
                for q in (1, 2):
                    if 13 * q <= 2 * N:
                        continue
                    for match in combinations(edges(a, b), q):
                        endpoints = {x for e in match for x in e}
                        if len(endpoints) != q * 2:
                            continue
                        hist[N, q, s] += 1
                        assert q == 2 and N >= 11 and s == 1 and F == 3
                        assert sum(b[i] for i in endpoints) == N - 3
                        assert all(
                            (b[i] == 2 and b[j] >= 2) or (b[i] >= 4 and b[j] == 0)
                            for i, j in match
                        )
                        choices = [
                            (i, j)
                            for i in range(8)
                            if b[i] == 2
                            for j in (i ^ 1, i ^ 2, i ^ 4)
                            if b[j] == 0
                        ]
                        if choices:
                            # Keep every old J success, but split this edge last
                            # with whichever nonprimary test separates the pair.
                            lower = F + 2
                            left["double-adjacent-zero"] += 1
                        else:
                            assert sorted((b[i], b[j]) for i, j in match) in (
                                [(4, 0), (4, 0)],
                                [(4, 0), (5, 0)],
                            )
                            # Distinct responses and no singleton splitter permit
                            # 2+2 or 2+3 only. Reintroduce the three outside names.
                            lower = sum(4 if b[i] == 4 else 3 for i, j in match) - 3
                            left["balanced"] += 1
                        upper = q + (N - sum(a[i] for i in endpoints))
                        assert 13 * (upper - lower) <= 2 * N
    return {
        "pairs": checked,
        "matches": sorted([*k, n] for k, n in hist.items()),
        "bounds": dict(left),
    }


def deletion():
    """Buy five of seven tests. Drop the same core at vertex one throughout."""
    # Bit i in a support denotes the presence of seven-bit word i.
    raw = range(128)
    tests = [sum(1 << x for x in raw if x >> j & 1) for j in range(7)]

    @lru_cache(maxsize=65536)
    def opt(live, budget):
        if not budget or live.bit_count() <= 1:
            return int(live.bit_count() == 1)
        return max(
            opt(live & mask, budget - 1) + opt(live & ~mask, budget - 1)
            for mask in tests
            if live & mask and live & ~mask
        )

    original = sum(1 << (x + 32 * par(x)) for x in range(32) if x != 1)
    moved = sum(1 << ((x ^ (1 - par(x))) + 32 * par(x)) for x in range(32) if x != 1)
    totals = Counter()
    for others in combinations(range(1, 16), 5):
        empty = {0, *others}
        extras = sum(
            1 << (x + 32 * (3 - par(x))) for x in range(32) if x // 2 not in empty
        )
        a, b = opt(moved | extras, 5), opt(original | extras, 5)
        allowed = {0, 1, 2, 4, 8} <= empty
        totals[allowed, a, b] += 1
        if allowed:
            assert (a, b) == (21, 11)
    return sorted([*key, value] for key, value in totals.items())


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    record = {"three": eliminate(), "five": deletion()}
    if args.check:
        target = Path(__file__).with_suffix(".json")
        if record != json.loads(target.read_bytes()):
            raise ValueError("scalar range control drift")
        print(
            "Checked 13,366 pairs of primary tables and 3,003 placements of the empty edges."
        )
    else:
        print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
