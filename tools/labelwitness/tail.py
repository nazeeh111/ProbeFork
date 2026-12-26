"""Certify the recovered tree signatures for every real multiplicity d >= 11."""

from collections import Counter
from fractions import Fraction
from functools import cache
from math import lcm

from .bounds import FULL, SCALE, leaf, require, solve
from .records import catalog, optical

DEGREE = 12
START = 11


def signatures(columns):
    """All terminal multisets at three purchases, including optional submission."""

    @cache
    def visit(live, h):
        n = ((live >> 16) | (live & 65535)).bit_count()
        found = {((live.bit_count(), n),)}
        if h:
            for test in columns:
                yes = test & live
                if 0 < yes < live:
                    left = visit(live - yes, h - 1)
                    right = visit(yes, h - 1)
                    found.update(tuple(sorted(a + b)) for a in left for b in right)
        return found

    result = visit(FULL, 3)
    visit.cache_clear()
    return result


def coefficients(eta):
    """Enclose the Taylor coefficients of tanh at 4 eta, scaled by SCALE."""
    # This call bounds 3 tanh(4 eta) using the same integer exponential enclosure.
    f = leaf((eta, Fraction(0), Fraction(0)), 1, 1, 1)
    result = [(f.low // 3, -(-f.high // 3))]
    for k in range(DEGREE):
        # y' = 1-y^2. Each endpoint product is scaled by SCALE squared.
        lo = hi = 0
        for i in range(k + 1):
            products = [-u * v for u in result[i] for v in result[k - i]]
            lo += min(products)
            hi += max(products)
        denom = (k + 1) * SCALE
        one = SCALE if k == 0 else 0
        result.append((one + lo // denom, one - (-hi // denom)))
    return result


def compare(weights, candidate, alternatives):
    a, b, c = weights
    coeff = coefficients(2 * b + c)
    scale = lcm(a.denominator, b.denominator) * lcm(*range(1, 33))

    @cache
    def contribution(s, n):
        q = 4 * (a - 2 * b * n) * scale / s
        require(q.denominator == 1, "slope scale")
        return tuple(s * q.numerator**i for i in range(DEGREE + 1)) + (
            s * abs(q.numerator) ** (DEGREE + 1),
        )

    def moments(parts):
        return tuple(map(sum, zip(*(contribution(s, n) for s, n in parts), strict=True)))

    ref = moments(candidate)
    require(candidate in alternatives and ref[0] == 32, "wrong root mass or profile")
    orders = Counter()
    for rival in alternatives:
        if rival == candidate:
            continue
        other = moments(rival)
        require(other[0] == ref[0], "different population")
        # After dividing score by 3d and putting z=1/(d*scale), the ordered
        # difference starts at z^r. The absolute term-13 remainder coefficient
        # is bounded by the sum of the two absolute 13th moments.
        r = next((i for i in range(1, DEGREE + 1) if ref[i] != other[i]), None)
        require(r is not None, "more terms needed")
        lower = -(ref[-1] + other[-1]) * SCALE
        for i in range(DEGREE, r - 1, -1):
            delta = ref[i] - other[i]
            # If negative the worst contribution occurs at the largest z.
            lower = min(t * delta for t in coeff[i]) + min(0, lower // (START * scale))
        require(lower > 0, "strict dominance not certified", candidate, rival)
        orders[r] += 1
    require(sum(orders.values()) == len(alternatives) - 1, "unexamined signature")
    return dict(orders)


def main():
    weights, rows, _ = catalog()
    cases = ((298, (3003, 3531)), (20, (5780, 6335)))
    for index, sizes in cases:
        for arm, cols, expected in zip("AB", optical(rows[index]), sizes, strict=True):
            all_shapes = signatures(cols)
            require(len(all_shapes) == expected, "signature count")
            best, _, _, decisions, _ = solve(weights, cols, 1, True)
            leading_orders = compare(weights, best.score.cells, all_shapes)
            print(
                rows[index]["id"],
                arm,
                len(all_shapes),
                "leading orders",
                leading_orders,
                "first",
                decisions[FULL, 3][0],
                "wins",
                best.min_wins,
                flush=True,
            )

    # An analytic statement need not extend to fixed-resolution deployment.
    first = optical(rows[298])[0]
    _, _, _, decisions, span = solve(weights, first, 2**23, False)
    require(decisions[FULL, 3] == ((4,), (0, 1, 4)) and span == (10, 14), "rounded example")
    print("At d=2^23 the unique analytic opening 4 ties with 0 and 1 at millionth precision.")


if __name__ == "__main__":
    main()
