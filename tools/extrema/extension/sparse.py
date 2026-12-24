"""Exact compressed dynamic program for the sparse extension with one common slice."""

from functools import cache


def solve(pair, width, through=3):
    tests = tuple(sum(1 << x for x in range(1 << width) if (x >> i) & 1) for i in range(width))
    blocks = (pair[0] & ~pair[1], pair[1] & ~pair[0], pair[0] & pair[1])

    @cache
    def best(a, b, c, left, r):
        n = c.bit_count() + (
            a.bit_count() if not r else (a.bit_count() + b.bit_count()) * (1 << (r - 1))
        )
        budget = left.bit_count() + r - 2
        if n < 2 or not budget:
            return int(n == 1)
        v = 0
        if r:
            v = best(a, b, c, left, r - 1) + best(b, a, 0, left, r - 1)
        for j, col in enumerate(tests):
            if v == n:
                break
            bit = 1 << j
            if not (bit & left):
                continue
            x = best(a & col, b & col, c & col, left ^ bit, r)
            y = best(a & ~col, b & ~col, c & ~col, left ^ bit, r)
            v = max(v, x + y)
        return v

    a, b, c = blocks
    menu = (1 << width) - 1
    result = [(best(a, b, c, menu, r), best(b, a, c, menu, r)) for r in range(through + 1)]
    best.cache_clear()
    return result


if __name__ == "__main__":
    import sys
    from pathlib import Path

    extrema = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(extrema))
    # Read the parent finite certificates from the same source checkout.
    from verify import entries

    for where, m in (("enumeration.tsv", 5), ("six.tsv", 6), ("eighteen.tsv", 6)):
        seen = set()
        for name, n, pair, scores in entries(extrema / where):
            if pair in seen:
                continue
            seen.add(pair)
            results = solve(pair, m)
            assert results[0] == (max(scores[0]), max(scores[1]))
            v = (pair[0] & ~pair[1]).bit_count()
            print(m, name, n, v, pair, results, flush=True)
