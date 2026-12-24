"""Integer checks for the threshold, rounding, constructions and reported ranges."""

from math import comb, isqrt


def r(n):
    v = (isqrt(8 * n + 1) - 1) // 2
    assert comb(v + 1, 2) <= n < comb(v + 2, 2)
    return v


def T(n):
    return max(0, n - max(10, r(n)))


def offsets(k):
    q = k + 1
    return (2 * max((k + 5) // 2, T(q - 2) + 1), 2 * (q - r(q)) + 6, 2 * q + 2)


reported = {5: (42, 44, 46), 6: (74, 78, 80), 7: (140, 144, 146), 8: (268, 274, 276)}
for k, expected in reported.items():
    actual = tuple((1 << k) + n for n in offsets(k))
    assert actual == expected
    print("k", k, "lower and upper n, upper b", actual)
exceptions = []
for n in range(1, 100001):
    assert T(n) - T(n - 1) in (0, 1)
    if T(n) > 0 and 2 * T(n) > n - 2:
        assert n >= 19 and T(n) > 8
    if n < 5:
        continue
    lo, hi, benefit = offsets(n)
    assert lo <= hi <= benefit
    assert lo <= 2 * n + 4  # Covered by the nonminimal volume case for k >= 5.
    q = n + 1
    assert q - r(q) <= comb(r(q) + 1, 2)
    assert 0 <= q - r(q) - comb(r(q), 2) <= r(q)
    if hi - lo > 8:
        exceptions.append(n)
    if n >= 54:
        assert q - r(q) == T(q)
        assert hi - lo <= 8
print("Last k with displayed n-bound width > 8", max(exceptions))
print("k, lower offset, upper offset, difference")
for k in (53, 54, 55, 56, 63, 64, 65, 66, 100, 1000, 100000):
    lo, hi, _ = offsets(k)
    print(k, lo, hi, hi - lo)
