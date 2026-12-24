"""Check the narrow family at all integer W>=2 and census every small table pair."""

import argparse
import json
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path

from . import require

# Each mass is its value at W=2 and its slope in W. Zero slope at
# positive mass denotes one name for every W.
ZERO = (0, 0)
VIEWS = ("raw", "mask", "counts", "A", "B")


def rows(low, high):
    """One remaining context bit. The payload precedes that bit and e."""
    for c, mode in enumerate((low, high)):
        for p in (0, 1):
            site = 1 << p
            payload = {
                "A": ((site, (2, 1)), (3 - site, (1, 0)), (0, (1, 0))),
                "B": ((site, (1, 1)), (0, (1, 1))),
                "C": ((site, (1, 1)),),
            }[mode]
            for bits, mass in payload:
                word = bits | (c << 2) | ((c ^ p) << 3)
                yield word, word ^ 8, mass


def plus(a, b):
    return a[0] + b[0], a[1] + b[1]


def combine(x, y):
    return {plus(u, v) for u in x for v in y}


def coefficients(table, width):
    """Enumerate all affine success pairs at budget three, including dominated choices."""
    bits = tuple(1 << j for j in range(width))
    for side in (0, 1):
        require(len({row[side] for row in table}) == len(table), "duplicate full response")
    require(all(x > 0 and y >= 0 for _, _, (x, y) in table), "support change")

    @cache
    def live(used, pattern, side):
        return tuple(r[2] for r in table if r[side] & used == pattern)

    def total(masses):
        return sum(m for m, _ in masses), sum(s for _, s in masses)

    @cache
    def solve(used, pattern):
        a, b = (live(used, pattern, side) for side in (0, 1))
        u = a[0] if len(a) == 1 else ZERO
        v = b[0] if len(b) == 1 else ZERO
        scores = [{plus(u, v)} for _ in range(3)] + [{u}, {v}]
        if used.bit_count() == 3 or not (a or b):
            return scores
        require(total(a) == total(b), "unequal projected names")
        mask = counts = False
        for bit in bits:
            if bit & used:
                continue
            args = used | bit, pattern | bit
            x, y = (live(*args, side) for side in (0, 1))
            mask |= (0 < len(x) < len(a)) != (0 < len(y) < len(b))
            if total(x) != total(y):
                counts = True
                require(used.bit_count() == 2, "early count discrepancy")
                f, g = total(x)
                h, j = total(y)
                require(f != h and ((g - j) == 0 or f - h == g - j), "possible disclosure change")
            lo, hi = solve(used | bit, pattern), solve(*args)
            for s, t, target in zip(lo, hi, scores, strict=True):
                target.update(combine(s, t))
        if counts:
            scores[2] = combine(scores[3], scores[4])
        if mask:
            scores[1] = combine(scores[3], scores[4])
        return scores

    data = {}
    for view, candidates in zip(VIEWS, solve(0, 0), strict=True):
        bound = max(x for x, _ in candidates), max(y for _, y in candidates)
        require(bound in candidates, "optimum switches as W changes")
        data[view] = list(bound)
    solve.cache_clear()
    live.cache_clear()
    return data


def expected(low, high, w):
    a = 2 * (w + 1)
    b = 4 * (w - 1)
    pure = {"A": (a, a, 4 * w, 4 * w), "B": (b, 2 * b, 2 * b, 2 * b), "C": (b, b, b, b)}
    correction = {
        "AB": (2, 0, 0, 0),
        "BC": (b, 0, 0, 0),
        "AC": (6, a, 4, 8),
    }.get(low + high, (0, 0, 0, 0))
    return tuple(x + y + z for x, y, z in zip(pure[low], pure[high], correction, strict=True))


def residuals():
    result = {}
    for x, y in combinations_with_replacement("ABC", 2):
        data = coefficients(tuple(rows(x, y)), 4)
        # Equality of affine functions at two distinct arguments is sufficient
        # after checking that both component maxima are jointly attainable.
        for w in (2, 3):
            r, m, c, a, b = (data[v][0] + (w - 2) * data[v][1] for v in VIEWS)
            require((r, m, c, a + b) == expected(x, y, w), "residual formula")
        result[x + y] = data
    return result


def compile_words(words):
    """Two-step policy data for a single three-test response multiset."""
    splits, marginals = [], []
    for bit in (1, 2, 4):
        branches = []
        for side in (0, bit):
            cell = [w for w in words if w & bit == side]
            if side:
                marginals.append(len(cell))
            options, mask, counts = [], [], []
            for j in (1, 2, 4):
                if bit == j:
                    continue
                outcomes = [[w for w in cell if w & j == v] for v in (0, j)]
                options.append(sum(len(r) for r in outcomes if len(set(r)) == 1))
                mask.append(all(outcomes))
                counts.append(len(outcomes[1]))
            branches.append((options[0], options[1], max(options), tuple(mask), tuple(counts)))
        splits.append(branches)
    return tuple(marginals), (max(Counter(words).values()), splits)


def census(n):
    """All unordered pairs with equal one-test marginals, including self pairs."""
    groups = defaultdict(list)
    for words in combinations_with_replacement(range(8), n):
        key, data = compile_words(words)
        groups[key].append(data)
    counts = Counter()
    for group in groups.values():
        for (u, a), (v, b) in combinations_with_replacement(group, 2):
            w = min(u, v)
            r = m = c = 0
            for left, right in zip(a, b, strict=True):
                raw = mask = signal = 0
                for (f, g, j, h, p), (x, y, k, i, q) in zip(left, right, strict=True):
                    val = max(f + x, g + y)
                    raw += val
                    mask += val if h == i else j + k
                    signal += val if p == q else j + k
                r, m, c = max(r, raw), max(m, mask), max(c, signal)
            require(r <= m <= c, "information order")
            z = (c - m + w - 1) // w
            require(c - r + 3 * z <= n and c - r + w * z <= 4 * w, "integer bound")
            if w > 1:
                z2 = (c - m + w - 2) // (w - 1)
                require(
                    c - r + 3 * z2 <= n and c - r + (w + 1) * z2 <= 4 * w, "integer narrow bound"
                )
            else:
                require(c == m, "gain at unit cap")
            blocked = (w - 1) * (m - r) + (w + 2) * (c - m)
            require(blocked <= n * (w - 1), "narrow tradeoff")
            counts["pairs"] += 1
            counts["asymmetric"] += u != v
            counts["mask_gain"] += m > r
            counts["counts_gain"] += c > m
            counts["both_gains"] += c > m > r
            counts["tight_with_count_gain"] += w > 1 and c > m and blocked == n * (w - 1)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="emit fresh JSON instead of comparing")
    args = parser.parse_args()
    data = {"residuals": residuals(), "census": {str(n): census(n) for n in range(1, 9)}}
    if args.print:
        print(json.dumps(data, sort_keys=True, indent=2))
        return
    receipt = Path(__file__).with_name("narrow.json")
    require(data == json.loads(receipt.read_text(encoding="utf8")), "narrow record differs")
    print("Matched all six affine residuals and 108,981 pairs of small tables")


if __name__ == "__main__":
    main()
