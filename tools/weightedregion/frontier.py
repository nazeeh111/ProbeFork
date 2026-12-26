"""Weighted disclosure region, independent integer verifier."""

from collections import Counter
from functools import cache
from itertools import combinations
from math import comb


def bits(word):
    return sum(int(value) << i for i, value in enumerate(word))


marker = (bits("010"), bits("100"))
guard = bits("101")


def base(mode, p):
    if mode == "X":
        return [(0, 1)]
    if mode == "Z":
        return []
    if mode in "AB":
        if (p == 0) ^ (mode == "B"):
            return [(bits("110"), None), (bits("000"), 1), (bits("001"), 1)]
        return [(bits("000"), None), (bits("110"), 1), (bits("111"), 1)]
    raise ValueError(mode)


def word(modes, w, extra):
    """Emit aligned pairs of complete classes plus multiplicity, detector at the top."""
    t = len(modes) - 1
    for a in range(1 << t):
        mode = modes[a.bit_count()]
        for e in (0, 1):
            prefix = (a << 3) | (e << (t + 3))
            p = (a.bit_count() + e) % 2
            x = prefix | marker[p]
            yield x, (x ^ (1 << (t + 3))), 1
            for payload, mass in base(mode, p):
                x = prefix | payload
                yield x, x, mass or w
            if extra and not a:
                yield prefix | guard, prefix | guard, 1


def modes(t, a, b):
    assert t % 2 == 1 and 1 <= a < b <= (t - 1) // 2
    side = "Z" * a + "X" * (b - a) + "A" * ((t + 1) // 2 - b)
    return side + side[::-1].replace("A", "B")


def moments(rows, width, budget):
    """Fixed-batch profiles, labeled laws by class size, and per-name status changes."""
    status = {}
    first = width + 1
    k = budget - 1
    for batch in range(1 << width):
        views = []
        for arm in (0, 1):
            table = {}
            for row in rows:
                table.setdefault(row[arm] & batch, Counter())[row[2]] += 1
            views.append(table)
        if views[0] != views[1]:
            first = min(first, batch.bit_count())
            assert batch.bit_count() > k
            assert batch >> 3 == (1 << k) - 1
        profile = [sorted(tuple(sorted(cell.items())) for cell in view.values()) for view in views]
        assert profile[0] == profile[1]
        mismatch = sum(
            row[2]
            for row in rows
            if (sum(views[0][row[0] & batch].values()) == 1)
            != (sum(views[1][row[1] & batch].values()) == 1)
        )
        if mismatch:
            status[batch] = mismatch
    assert first == budget
    return {"batches": len(status), "peak": max(status.values(), default=0)}


def check_signed(rows, layout, w):
    t = len(layout) - 1
    k = t + 1
    m = k + 3
    N = sum(v for _, _, v in rows)
    X = 2 * sum(comb(t, h) for h, mode in enumerate(layout) if mode == "X")
    Y = 2 * sum(comb(t, h) for h, mode in enumerate(layout) if mode in "AB")
    assert Y and X > 4
    j = (N - 2 - X) // 2
    expected = [j + 2, j, Y + 2, *((N - 2) // 2 for _ in range(t)), N // 2]
    assert 0 < expected[2] < expected[1] < expected[0] < expected[3] < N // 2
    tables = []
    for arm in (0, 1):
        counts = [sum(v for x, y, v in rows if (x, y)[arm] >> i & 1) for i in range(m)]
        assert counts == expected, (counts, expected)
        tables.append({row[arm]: row[2] for row in rows})
        assert len(tables[-1]) == len(rows)
        assert max(tables[-1].values()) == w
        # Verify invariance under all adjacent ordinary transpositions.
        for i in range(3, m - 2):

            def swap(x, i=i):
                return x ^ (3 << i) if (x >> i) & 3 in (1, 2) else x

            assert {swap(x): v for x, v in tables[-1].items()} == tables[-1]
    for flip in (0, 1 << (m - 1)):
        assert {x ^ flip: v for x, v in tables[0].items()} != tables[1]


def solve(rows, width):
    """All policies under four access levels, no symmetry reduction."""
    budget = width - 2
    masks = [1 << i for i in range(width)]

    @cache
    def cell(used, answer):
        counts = []
        for arm in (0, 1):
            masses = [r[2] for r in rows if r[arm] & used == answer]
            counts.append((len(masses), sum(masses)))
        return counts

    @cache
    def recurse(used, answer):
        a, b = cell(used, answer)
        s, t = (n if d == 1 else 0 for d, n in (a, b))
        best = [s + t, s + t, s + t, s, t]
        if used.bit_count() == budget or a[1] + b[1] == 0:
            return tuple(best)
        n = a[1]
        assert n == b[1]
        mask = count = False
        for m in masks:
            if used & m:
                continue
            v = used | m
            pos = answer | m
            p, q = (pair[1] for pair in cell(v, pos))
            mask |= (0 < p < n) != (0 < q < n)
            count |= p != q
            lo = recurse(v, answer)
            hi = recurse(v, pos)
            best = [max(old, left + right) for old, left, right in zip(best, lo, hi, strict=True)]
        if count:
            assert used.bit_count() == budget - 1
            best[2] = best[3] + best[4]
        if mask:
            best[1] = best[2]
        return tuple(best)

    values = recurse(0, 0)
    cell.cache_clear()
    recurse.cache_clear()
    return values


def totals(layout, w, extra):
    t = len(layout) - 1
    X = 2 * sum(comb(t, h) for h, mode in enumerate(layout) if mode == "X")
    Y = 2 * sum(comb(t, h) for h, mode in enumerate(layout) if mode in "AB")
    Z = (2 << t) - X - Y
    n = (w + 3) * Y + 2 * X + Z + 2 * extra
    r = w * Y + 2 * X + 2 * Z
    v = w * Y + 2 * X + Z
    return n, (r, r + 2 * X, 2 * v, v, v)


@cache
def direct(layout, w, extra=False):
    rows = tuple(word(layout, w, extra))
    assert sum(v for _, _, v in rows) == totals(layout, w, extra)[0]
    ans = solve(rows, len(layout) + 3)
    if len(set(layout)) == 1 and not extra:
        assert ans == totals(layout, w, extra)[1]
    return ans


def residual(layout, w, extra):
    t = len(layout) - 1
    assert t >= 2
    values = []
    bad = 0
    for q in range(t - 1):
        sub = layout[q : q + 3]
        guarded = extra and q == 0
        cnt = comb(t - 2, q)
        # At odd q complementing e removes the prefix parity in both settings.
        row = direct(sub, w, guarded)
        if len(set(sub)) > 1 or guarded:
            bad += cnt
        values.append(tuple(x * cnt for x in row))
    aggregate = tuple(map(sum, zip(*values)))
    n, predicted = totals(layout, w, extra)
    assert all(abs(x - y) <= bad * (16 * (w + 3) + 4) for x, y in zip(predicted, aggregate))
    assert bad <= 1 + 10 * comb(t - 2, (t - 2) // 2)
    r, m, c, ka, kb = aggregate
    assert r <= m <= c <= ka + kb <= 2 * n
    assert w * (m - r) + (w + 3) * (c - m) <= w * n
    return n, aggregate


def main():
    direct.cache_clear()
    sample = []
    for w in (2, 3, 5, 11):
        for mode in "ABXZ":
            for t in range(4):
                direct(mode * (t + 1), w)
        for t in (5, 7):
            for a, b in combinations(range(1, (t + 1) // 2), 2):
                layout = modes(t, a, b)
                rows = tuple(word(layout, w, True))
                check_signed(rows, layout, w)
                n, solution = residual(layout, w, True)
                if t == 5:
                    named = moments(rows, t + 4, t + 2)
                    assert named["batches"] > 0
                    assert direct(layout, w, True) == solution
                    sample.append(
                        {
                            "w": w,
                            "layout": layout,
                            "n": n,
                            "raw_mask_count_knownA_knownB": solution,
                            "named_disagreements": named,
                        }
                    )
    # Without the reversed polarity at the center the fixed profiles do not match.
    wrong = "A"
    assert direct(wrong, 2) == (4, 4, 8, 4, 4)
    try:
        moments(tuple(word(wrong, 2, False)), 4, 2)
        raise RuntimeError("expected mismatched profile")
    except AssertionError:
        pass
    # With W=1 the payload-first policy gives four pooled successes.
    assert solve(tuple(word("A", 1, False)), 4)[0] == 4
    return {
        "sample": sample,
        "direct_instances": direct.cache_info().misses,
        "checks": [
            "fixed profiles",
            "through k by class size",
            "non-equivalence",
            "named disagreements retained",
            "full search vs prepaid",
            "homogeneous values",
            "two negative controls",
        ],
    }
