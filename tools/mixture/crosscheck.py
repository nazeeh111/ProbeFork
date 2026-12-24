"""Independent checks of threshold mixtures. See crosscheck.md for the finite reduction."""

import argparse
import json
from collections import Counter
from functools import cache
from math import comb
from pathlib import Path

from tools.highstarts.construction import rows


def parity(x):
    return x.bit_count() % 2


def single(site, m, b, changed):
    return site + ((b ^ changed) << m), site + (b << m)


def small(k):
    """A changed doubleton in the first seed coincides with a fixed singleton in the second."""
    m = k + 3
    a = []
    b = []
    for x in range(1 << k):
        p = single(x, m, parity(x), 1)
        a.append(p)
        b.append(p)
        for h in range(2):
            a.append(single(x | 7 << k, m, h, 1))
            b.append(single(x | 1 << k, m, h, 1))
            b.append(single(x | 3 << k, m, h, 0))
        b.append(single(x | 7 << k, m, 0, 0))
    return m, (a, b)


def high():
    """Order-three highstarts and a second seed with the same changed singletons."""
    a = list(rows(3))
    b = [(u, v) for u, v in a if u & 7 == 7]
    for x in (0, 56):
        for h in range(2):
            b.append(single(x, 6, h, 1))
    return 6, (a, b)


def classify(m, seed):
    mask = (1 << m) - 1
    counts = Counter(a & mask for a, b in seed)
    p = {}
    y = set()
    d = set()
    for a, b in seed:
        site = a & mask
        assert b & mask == site
        if a != b and counts[site] == 1:
            p[site] = (a, b)
        elif a != b:
            d.add(site)
        elif counts[site] == 1:
            y.add(site)
    return p, y, d


def boundary(m, seeds, kind):
    """Use a full cube, distance-one sites, or changed sites from the two seeds."""
    (p, y, d), (p1, y1, d1) = (classify(m, s) for s in seeds)
    assert p == p1
    y |= y1
    assert all((u ^ v).bit_count() >= 3 for u in p for v in y)
    if kind == "union":
        d = (d | d1) - y
    else:
        d = {x ^ (1 << i) for x in p for i in range(m)} - p.keys()
        if kind == "dense":
            y = set(range(1 << m)) - p.keys() - d
    assert not y & d
    result = list(p.values()) + [
        single(site, m, h, int(site in d)) for site in sorted(d | y) for h in range(2)
    ]
    if kind == "union":
        assert len(result) <= 2 * sum(map(len, seeds))
    return result


def lift(m, seeds, border, t, b):
    mask = (1 << m) - 1
    lifted = []
    for z in range(1 << t):
        j = z.bit_count()
        seed = seeds[0] if j < b else border if j == b else seeds[1]
        for row in seed:
            lifted.append(
                tuple((w & mask) | (z << m) | (((w >> m) ^ parity(z)) << (m + t)) for w in row)
            )
    return lifted


def observations(m, k, seed, negative=False):
    """Check identifiable names, profiles and the labeled counts through order k."""
    assert all((a ^ b) in (0, 1 << m) and 0 <= a < (2 << m) for a, b in seed)
    columns = tuple(zip(*seed, strict=True))
    assert all(len(set(col)) == len(seed) for col in columns)
    failures = 0
    for ordinary in range(1 << m):
        mask = (1 << m) | ordinary
        a, b = [[w & mask for w in col] for col in columns]
        x, y = Counter(a), Counter(b)
        if ordinary.bit_count() < k:
            assert x == y
        assert sorted(x.values()) == sorted(y.values())
        failures += any((x[u] == 1) != (y[v] == 1) for u, v in zip(a, b, strict=True))
    assert bool(failures) == negative
    return failures


def optimal(m, k, seed):
    """Full Bellman search on distinct row identities, without symmetry reduction."""

    def solve(words):
        masks = [sum(1 << i for i, w in enumerate(words) if w & (1 << j)) for j in range(m + 1)]

        @cache
        def best(live, b):
            if live.bit_count() < 2:
                return live.bit_count()
            if not b:
                return 0
            # An informative split decreases the live size on each branch.
            if b >= live.bit_count() - 1:
                return live.bit_count()
            answer = 0
            for u in masks:
                x = live & u
                if x and x != live:
                    answer = max(answer, best(x, b - 1) + best(live ^ x, b - 1))
            return answer

        result = best((1 << len(seed)) - 1, k + 1)
        best.cache_clear()
        return result

    return tuple(solve(col) for col in zip(*seed, strict=True))


def check(name, m, k, seeds, trials):
    for seed in seeds:
        observations(m, k, seed)
    values = [optimal(m, k, seed) for seed in seeds]
    unprotected = lift(m, seeds, seeds[1], 1, 1)
    failures = observations(m + 1, k + 1, unprotected, True)
    assert failures == {"synthetic": 4, "highstarts": 12}[name]
    print(name, "seed optima", values, "unprotected named failures", failures)
    for kind in ("dense", "distance", "union"):
        border = boundary(m, seeds, kind)
        observations(m, k, border)
        for t, b in trials:
            table = lift(m, seeds, border, t, b)
            observations(m + t, k + t, table)
            actual = optimal(m + t, k + t, table)
            counts = (
                sum(comb(t, j) for j in range(b)),
                sum(comb(t, j) for j in range(b + 1, t + 1)),
            )
            expected = sum(q * len(seed) for q, seed in zip(counts, seeds, strict=True))
            assert len(table) == expected + comb(t, b) * len(border)
            bound = sum(comb(t, j) for j in range(t + 1) if abs(j - b) <= 2)
            upper_error = bound * max(len(border), *map(len, seeds))
            lower = [sum(q * v[i] for q, v in zip(counts, values, strict=True)) for i in (0, 1)]
            assert all(0 <= actual[i] - lower[i] <= upper_error for i in (0, 1))
            print(name, kind, "t,b", (t, b), "rows", len(table), "optima", actual, flush=True)


def tape(m, seeds):
    """Vary the order of share purchases using past answers and ordinary readings."""
    used = 0
    for t in (5, 8):
        for arm in (0, 1):
            for w in {row[arm] for seed in seeds for row in seed}:
                old, hidden = w % (1 << m), w >> m
                for mode in (0, 1, 2, 3):
                    tapes = set()
                    for z in range(1 << t):
                        shares = z | (parity(z) ^ hidden) << t
                        avail = list(range(t + 1))
                        u = 0
                        stopped = False
                        for j in range(t):
                            if mode == 0:  # distinguished test first
                                i = -1
                            elif mode == 1:  # last share would be distinguished test
                                i = 0
                            elif mode == 2 or not stopped:  # adaptive choice
                                i = (old * (1 + j) + u) % len(avail)
                                stopped = mode == 3 and (u ^ old ^ j) % 5 == 0
                            else:  # deterministic post-stop padding
                                i = 0
                            bit = shares >> avail.pop(i) & 1
                            u = 2 * u + bit
                        assert abs(u.bit_count() - z.bit_count()) <= 1
                        assert parity(u) ^ hidden == shares >> avail[0] & 1
                        tapes.add(u)
                        used += 1
                    assert len(tapes) == 1 << t
    assert used == 129_024
    print("tape evaluations", used)


def ratio():
    """Read the 30 names directly from the seven column masks in first-horizon.tex."""
    columns = 638186392, 946740766, 1066377184, 1072700416, 1073733632
    distinguished = 357390677, 725796557
    large = []
    for j in range(30):
        site = sum(((col >> j) & 1) << i for i, col in enumerate(columns))
        large.append(tuple(site | (((e >> j) & 1) << 5) for e in distinguished))
    p, _, _ = classify(5, large)
    tiny = list(p.values()) + [(0, 32), (32, 0)]
    return large, tiny


# Each row is (population, A optimum, B optimum) for three remaining tags.
# Local thresholds run from -1 (pure six-row seed) to 4 (pure 30-row seed).
EXPECTED = {
    "distance": [
        (48, 48, 48),
        (74, 50, 50),
        (150, 40, 40),
        (222, 25, 25),
        (242, 20, 18),
        (240, 16, 8),
    ],
    "union": [
        (48, 48, 48),
        (64, 50, 50),
        (120, 45, 44),
        (192, 29, 25),
        (232, 18, 11),
        (240, 16, 8),
    ],
}


def convolve(local, t, b):
    """Buy t-3 tags first, then solve each remaining three-tag mixture."""
    assert t >= 3
    totals = [0, 0, 0]
    for q in range(t - 2):
        multiplicity = comb(t - 3, q)
        region = min(4, max(-1, b - q))
        for i, v in enumerate(local[region + 1]):
            totals[i] += multiplicity * v
    return tuple(totals)


def verify_ratio(kind):
    seeds = ratio()
    assert tuple(map(len, seeds)) == (30, 6)
    for seed in seeds:
        observations(5, 2, seed)
    assert [optimal(5, 2, seed) for seed in seeds] == [(2, 1), (6, 6)]
    border = boundary(5, seeds, kind)
    observations(5, 2, border)

    def direct(t, b):
        table = lift(5, seeds, border, t, b)
        observations(5 + t, 2 + t, table)
        return len(table), *optimal(5 + t, 2 + t, table)

    local = [direct(3, b) for b in range(-1, 5)]
    assert local == EXPECTED[kind]
    print("ratio", kind, "three-tag counts", local, flush=True)
    records = {}
    for t in (0, 1, 2, 3, 4, 6, 10, 16, 24, 32):
        for b in range(t + 1):
            result = direct(t, b) if t < 3 else convolve(local, t, b)
            if t == 4:
                assert result == direct(t, b)
            n, a, c = result
            left = sum(comb(t, i) for i in range(b))
            middle = comb(t, b)
            right = (1 << t) - left - middle
            assert n == 30 * left + len(border) * middle + 6 * right
            if kind == "union":
                assert a - c == left
            if b == t // 2:
                records[kind == "union", t] = result
    target = records[kind == "union", 32]
    assert (
        target
        == {
            "distance": (85_724_536_788, 17_664_611_434, 16_544_781_356),
            "union": (79_713_732_888, 18_226_912_444, 16_379_968_991),
        }[kind]
    )
    print("ratio", kind, "32 tags, threshold 16, budget 35", target)
    return records


def run():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the cross-check")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="also check saved cases from tools.mixture")
    options = parser.parse_args()
    m, tables = small(1)
    check("synthetic", m, 1, tables, [(2, 1), (3, 1), (6, 3)])
    m, tables = high()
    check("highstarts", m, 3, tables, [(2, 1), (3, 1)])
    tape(m, tables)
    records = verify_ratio("union") | verify_ratio("distance")
    if options.compare:
        cases = json.loads(options.compare.read_text(encoding="utf-8"))["cases"]
        assert cases and any(case["shares"] == 32 and not case["compact"] for case in cases)
        for case in cases:
            assert case["budget"] == case["shares"] + 3
            result = records[case["compact"], case["shares"]]
            assert result == (case["rows"], *case["solved"])
        print("saved cases matched", len(cases))
    print("All checks passed.")


if __name__ == "__main__":
    run()
