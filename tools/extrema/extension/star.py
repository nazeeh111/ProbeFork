"""Two centers and unit vectors give a linear number of extra rows."""

import sys
from functools import cache
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refine import counts, verify


def star(q, theta, *, balance=True):
    """Low q bits are x_1,...,x_q. The high bits are flags u,v."""
    u, v = 1 << q, 2 << q
    residual = [x for x in range(1 << q) if x.bit_count() % 2 == theta]
    centers = [0]
    purple = [1 << i for i in range(q)]
    if balance:
        if q < 5:
            raise ValueError("The balanced construction requires at least five regular bits.")
        centers.append(7)  # e1 + e2 + e3
        purple.append(10)  # e2 + e4
        # Add x_1 to each cyclic triple on the other q-1 coordinates.
        for start in range(q - 1):
            triple = sum(1 << (1 + (start + j) % (q - 1)) for j in range(3))
            purple.append(1 | triple)
    return tuple(residual + [x | c for x in centers for c in (u, v)] + [x | u | v for x in purple])


def match(a, b, q):
    assert len(a) == (1 << (q - 1)) + 2 * q + 4
    verify(q, a, b, 8)


def solve(words, q):
    """Exact optimization over live row sets using the physical probe indices."""
    m = q + 2
    cols = [sum(1 << i for i, x in enumerate(words) if (x >> j) & 1) for j in range(m)]

    @cache
    def solve_cell(cell, budget):
        if cell.bit_count() <= 1 or budget == 0:
            return int(cell.bit_count() == 1)
        result = 0
        for col in cols:
            left, right = cell & col, cell & ~col
            if left and right:
                result = max(result, solve_cell(left, budget - 1) + solve_cell(right, budget - 1))
            if result == cell.bit_count():
                break
        return result

    full = (1 << len(words)) - 1
    roots = [solve_cell(full & c, q - 1) + solve_cell(full & ~c, q - 1) for c in cols]
    solve_cell.cache_clear()
    return roots


def fixed(words, q):
    return max(
        sum(v == 1 for v in counts(words, sum(1 << i for i in subset)).values())
        for subset in combinations(range(q + 2), q)
    )


if __name__ == "__main__":
    for q in range(1, 9):
        for theta in (0, 1):
            w = star(q, theta, balance=False)
            assert len(w) - max(solve(w, q)) == 3 + theta
        print("active core", q, "passed", flush=True)
    for q in range(5, 10):
        a, b = (star(q, theta) for theta in (0, 1))
        match(a, b, q)
        x, y = solve(a, q), solve(b, q)
        assert (max(x), max(y)) == (len(a) - 5, len(a) - 6), (q, x, y)
        assert fixed(a, q) == fixed(b, q) == len(a) - 6
        print("k", q - 1, "N", len(a), "roots", x, y, "fixed", fixed(a, q), flush=True)
