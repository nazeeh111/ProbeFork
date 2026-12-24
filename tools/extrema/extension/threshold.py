"""Check the sharpness examples for the conditional weight criterion.

The recursion ranges over all possible regular and flag choices, grouping
exchangeable coordinates of the actual supports. It never expands the full
parity half-cube. These backgrounds demonstrate the local lemma, not the
additional profile constraints of the two-menu construction.
"""

from functools import cache
from math import comb


def profile(r, remove):
    d = r * (r + 1) // 2 + r
    p = r + 1
    # I has p coordinates, J has d-p. With removal, mark one pair
    # of I coordinates and one J coordinate. The corresponding locations
    # are absent from the common background.
    initial = (p - 2, 2, d - p - 1, 1) if remove else (p, 0, d - p, 0)
    zeros = (0, 0, 0, 0)

    def change(v, j, k):
        return v[:j] + (v[j] + k,) + v[j + 1 :]

    @cache
    def size(v, w):
        center = int(not any(w))
        i = w[0] + w[1]
        j = w[2] + w[3]
        pairs = comb(v[0] + v[1], 2 - i) if not j and i <= 2 else 0
        if remove and not j and not w[0] and v[1] + w[1] == 2:
            pairs -= 1
        units = comb(v[2], 1 - w[2]) if not i and not w[3] and w[2] <= 1 else 0
        return center, pairs + units

    @cache
    def extras(v, w, flags, budget):
        # The all-positive cluster has the center, pairs and units. The
        # second flag can additionally single out its companion at zero.
        center, rest = size(v, w)
        rows = (1 + flags) * center + rest
        if rows <= 1:
            return 0
        if not budget:
            return rows
        loss = rows
        if flags and center:
            loss = extras(v, w, 0, budget - 1)
        for j, n in enumerate(v):
            if n and loss:
                u = change(v, j, -1)
                a = extras(u, w, flags, budget - 1)
                if a < loss:
                    b = extras(u, change(w, j, 1), flags, budget - 1)
                    loss = min(loss, a + b)
        return loss

    @cache
    def best(v, w, parity):
        center, rest = size(v, w)
        n = sum(v)
        if not n:
            total = int(parity == 0) + 3 * center + rest
            return 0 if total <= 1 else total
        if not center and not rest:
            return 0
        # Both flags are interchangeable. The negative branch has only
        # residual rows plus the opposite single-color center when present.
        # Capacity forces two losses then, attained by reading n-1 axes.
        loss = 2 * center + extras(v, w, 1, n - 1)
        for j, m in enumerate(v):
            if m and loss:
                u = change(v, j, -1)
                a = best(u, w, parity)
                if a < loss:
                    b = best(u, change(w, j, 1), 1 - parity)
                    loss = min(loss, a + b)
        return loss

    target = d - r
    value = tuple(best(initial, zeros, t) for t in (0, 1))
    expected = (2, 2) if remove else (4, 3)
    assert value == expected, (d, remove, value)
    size.cache_clear()
    extras.cache_clear()
    best.cache_clear()
    if r < 10:
        import sys
        from itertools import combinations
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from star import solve

        u, v = 1 << d, 2 << d
        pairs = [(1 << i) | (1 << j) for i, j in combinations(range(p), 2)]
        units = [1 << i for i in range(p, d)]
        if remove:
            pairs.pop()
            units.pop()
        extra = [u, v, u | v] + [x | u | v for x in pairs + units]
        for t in (0, 1):
            words = extra + [x for x in range(1 << d) if x.bit_count() % 2 == t]
            assert len(words) - max(solve(words, d)) == value[t]
        print("direct check", d, remove, value, flush=True)
    else:
        print(
            "d",
            d,
            "T",
            target,
            "both weights",
            target + 1 - int(remove),
            "losses",
            value,
            flush=True,
        )


if __name__ == "__main__":
    for r in (2, 3, 10, 12, 15):
        for remove in (True, False):
            profile(r, remove)
