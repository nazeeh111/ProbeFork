"""Rational enclosures for the limiting optimal ratio and the finite-budget tail."""

from fractions import Fraction as F


def price(r):
    """Extra nodes needed to capture r terminal parents in a perfect binary tree."""
    return 2*(r-1) - (r-1).bit_count()


def recovery(j):
    """Best product of parent count and reset probability with j spare tests."""
    # price(r) >= r-1, so no terms beyond r=j+1 can give positive value.
    return max(r*(1-F(1, 1 << (j+1-price(r)))) for r in range(1, j+2) if price(r) <= j)


def enclosure(terms):
    """The first 'terms' levels give a lower bound. Each recovery factor is >=1/2."""
    if type(terms) is not int or terms < 1:
        raise ValueError("positive term count required")
    lower = sum(F(1, 2 << (2*j))/recovery(j) for j in range(terms))
    return lower, lower+F(4, 3 << (2*terms))


def verify():
    # For D=b-2, all d>D/2 can share the unconstrained single-level construction.
    # The omitted levels give at most the same geometric tail, in either direction.
    import json
    from pathlib import Path

    records = json.loads(Path(__file__).parents[1].joinpath("resetlp/certificates.json").read_bytes())
    for rec in records:
        d = rec["budget"]-2
        lower, upper = enclosure((d+1)//2)
        ratio = F(rec["ratio"])/(1 << (d-1))
        if not lower <= ratio <= upper or ratio > F(7, 6):
            raise ValueError("finite-budget discrepancy", d)
    lo, hi = enclosure(32)
    if not F("1.151") < lo <= hi < F("1.152"):
        raise ValueError("asymptotic bound")
    return lo, hi


if __name__ == "__main__":
    a, b = verify()
    print("Lower", a)
    print("Upper", b)
    print("Width", b-a)
    print("Outward rounded in units of 10^-15", int(a*10**15), int(b*10**15)+1)
