"""Exact boundary corrections for mixing balance, routing and two singleton sites."""

from collections import Counter
from functools import cache
from itertools import combinations_with_replacement
from math import comb

from . import require, tables
from .direct import audit, reject, report, solve, validate_ceiling


def build(t, b, d, guarded=False):
    """Use t context bits. Add changed doubletons according to Hamming weight."""
    slots = 3 + guarded
    e = 1 << (t + slots)
    rows = []
    for c in range(1 << t):
        h = c.bit_count()
        base = c << slots
        for p, code in enumerate((6, 5)):
            a = base | code | ((p ^ (h % 2)) * e)
            rows.append((a, a ^ e))
        for code in (1, 2, 4) if h <= b else (4,) if h <= d else ():
            a = base | code
            rows.extend(((a, a ^ e), (a ^ e, a)))
    if guarded:
        _, arms = tables(t + 1, "balance", True)
        rows.extend(zip(arms[0][-8:], arms[1][-8:], strict=True))
    return e.bit_length(), tuple(zip(*rows, strict=True))


def obstruction(width, arms):
    """Rule out matching a guarded B support to A under signed column permutations."""
    a, b = arms
    bits = [1 << j for j in range(width)]
    v = 8

    # Only necessary marginal conditions are used. No exhaustive search.
    def ones(rows, bit):
        return sum(bool(w & bit) for w in rows)

    n = len(a)
    for rows in arms:
        small = [bit for bit in bits if min(ones(rows, bit), n - ones(rows, bit)) <= 4]
        require(small == [v] and ones(rows, v) == 4 and n > 8, "v is not pinned")
    va, vb = ([w for w in rows if w & v] for rows in arms)
    candidates = {}
    for x in bits:
        allowed = set()
        for y in bits:
            for flip in (0, 1):
                if ones(a, y) != sum(bool(w & x) ^ flip for w in b):
                    continue
                if ones(va, y) != sum(bool(w & x) ^ flip for w in vb):
                    continue
                require(not flip, "possible polarity change")
                allowed.add(y)
        candidates[x] = {y for y in allowed if (x in b) == (y in a)}
    require(candidates[1] == {1}, "possible move of x")
    require(candidates[4] <= {2, 4}, "possible move of t")
    require(5 in b and 5 not in a and 3 not in a, "x+t support obstruction missing")


def choose(t, j):
    return comb(t, j) if 0 <= j <= t else 0


def formula(t, b, d, guarded=False):
    """Population and pooled successes including the boundary and guard corrections."""
    require(t >= 2 and -1 <= b <= d <= t, "invalid threshold")
    require(not guarded or b >= 5, "guard correction requires b >= 5")
    low = sum(comb(t, j) for j in range(b + 1))
    mid = sum(comb(t, j) for j in range(b + 1, d + 1))
    high = (1 << t) - low - mid
    n = 8 * low + 4 * mid + 2 * high
    raw = 2 * low + 4 * mid + 4 * high
    mask = 2 * low + 8 * mid + 4 * high
    counts = 4 * low + 8 * mid + 4 * high
    u, v = choose(t - 1, b), choose(t - 1, d)
    if b < d:
        dr, dm, dc = 6 * u + 4 * v, 2 * u, 0
    else:
        dr, dm, dc = 8 * u, 8 * u, 6 * u
    return (
        n + 8 * guarded,
        raw + dr + 16 * guarded,
        mask + dm + 16 * guarded,
        counts + dc + 2 * guarded,
    )


def high_tags(t, arms, slots=4):
    """Reoptimize a guarded mixture without assuming any mandatory opening.

    The permanent bits are the payload and flags followed by c0, c1, e.
    The visible classes must each have multiplicity one for this check.
    """
    require(all(len(set(a)) == len(a) for a in arms), "orbit solver needs singletons")
    high = t - 2
    rank = slots + 2
    e = 1 << rank
    permanent = tuple(1 << j for j in range(rank + 1))
    groups = {}
    for tag in range(1 << high):
        pattern = tuple(
            tuple(
                sorted(
                    (w & (e - 1)) | ((w >> high) & e)
                    for w in rows
                    if (w >> rank) & ((1 << high) - 1) == tag
                )
            )
            for rows in arms
        )
        q = tag.bit_count()
        require(pattern == groups.setdefault(q, pattern), "nonexchangeable high tags")
    reference = {
        (q, used): tuple(Counter(w & used for w in arm) for arm in patterns)
        for q, patterns in groups.items()
        for used in range(2 * e)
    }

    @cache
    def mass(h, q, used, bits):
        if h == 0:
            a, b = reference[q, used]
            return a[bits], b[bits]
        x, y = mass(h - 1, q, used, bits)
        u, v = mass(h - 1, q + 1, used, bits)
        return x + u, y + v

    @cache
    def value(h, q, used, bits):
        left = h + 4 - used.bit_count()
        a, b = mass(h, q, used, bits)
        if left:
            require(a == b, "early arm leakage")
        u, v = int(a == 1), int(b == 1)
        best = [u + v, u + v, u + v, u, v]
        if not left or a <= 1:
            return tuple(best)
        # Every unused permanent test and a representative unused high tag.
        children = [
            ((h, q, used | bit, bits), (h, q, used | bit, bits | bit))
            for bit in permanent
            if not bit & used
        ]
        if h:
            children.append(((h - 1, q, used, bits), (h - 1, q + 1, used, bits)))
        mask = counts = False
        for zero, one in children:
            n, m = mass(*one)
            mask |= (0 < n < a) != (0 < m < b)
            counts |= n != m
            for j, (x, y) in enumerate(zip(value(*zero), value(*one), strict=True)):
                best[j] = max(best[j], x + y)
        require(not counts or left == 1, "early conditional counts")
        if mask:
            best[1] = best[3] + best[4]
        if counts:
            best[2] = best[3] + best[4]
        return tuple(best)

    result = value(high, 0, 0, 0)
    nodes = value.cache_info().currsize
    require(mass(high, 0, 0, 0) == tuple(map(len, arms)), "orbit populations")
    value.cache_clear()
    mass.cache_clear()
    return result, nodes


def direct(t, b, d, guarded=False):
    k = t + 1
    width, arms = build(t, b, d, guarded)
    if guarded:
        obstruction(width, arms)
    parts, first = audit(width, arms, k)
    require(first == k + 1, "matching order")
    scores, signals = solve(width, parts, k)
    require(all(depth == k for _, depth in signals), "early revelation")
    n = len(arms[0])
    validate_ceiling(n, scores, k, 1)
    r, m, c, a, z = [x[0] for x in scores]
    if not guarded:
        require((n, r, m, c) == formula(t, b, d), ("boundary formula", t, b, d))
        require(a + z == c, "known success")
    return report(n, width, first, scores, signals), (r, m, c, a, z)


def orbit(t, b, d):
    width, arms = build(t, b, d, True)
    obstruction(width, arms)
    require(all(len(set(a)) == len(a) for a in arms), "repeated word")
    scores, nodes = high_tags(t, arms)
    r, m, c, a, z = scores
    n = len(arms[0])
    if b >= 5:
        require((n, r, m, c) == formula(t, b, d, True), ("guard formula", t, b, d, scores))
        require(a + z == c, "guarded known success")
    else:
        _, reference = direct(t, b, d, True)
        require(scores == reference, "high-tag oracle diverges from direct optimization")
    return {"n": n, "width": width, "states": nodes, "scores": list(scores)}


def verify():
    width, (a, _) = build(3, 1, 2, True)
    reject("x+t support obstruction missing", obstruction, width, (a, a))
    result = {"identical_support": "no obstruction"}
    base = {}
    for t in (2, 3):
        for b, d in combinations_with_replacement(range(-1, t + 1), 2):
            row, (r, m, c, _, _) = direct(t, b, d)
            result[f"direct-{t}-{b}-{d}"] = row
            if t == 2:
                base[b, d] = row["n"], r, m, c
    # A coalesced threshold and two separated ones under the actual guard
    # condition. At t=3 compare the orbit method to a full search instead.
    for t, b, d in ((3, 1, 2), (7, 5, 5), (7, 5, 6), (8, 5, 7)):
        result[f"guard-{t}-{b}-{d}"] = orbit(t, b, d)

    def reduce(t, b, d):
        def residual(v):
            return max(-1, min(2, v))

        parts = [(comb(t - 2, q), base[residual(b - q), residual(d - q)]) for q in range(t - 1)]
        return tuple(sum(n * v[i] for n, v in parts) for i in range(4))

    trials = 0
    for t in range(2, 25):
        for b, d in combinations_with_replacement(range(-1, t + 1), 2):
            require(reduce(t, b, d) == formula(t, b, d), "binomial convolution")
            trials += 1
    result["convolutions"] = trials
    return result
