"""Exact combinatorial bounds. Large rows are estimates from proof, not simulations."""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import comb

from tools.retestbound.limit import enclosure, recovery

from .linear import require


def slope():
    """Bound the single root with rounded logs separated from zero by > 1e-14."""
    with localcontext() as ctx:
        ctx.prec = 50
        two = Decimal(2).ln()

        def residual(x):
            return x*x.ln()-(x-1)*(x-1).ln()-two

        lo, hi = Decimal("1.29381537334"), Decimal("1.29381537335")
        require(residual(lo) < Decimal("-1e-14") < 0 < Decimal("1e-14") < residual(hi),
                "entropy root")
        return [str(lo), str(hi)]


def packable(pool, k, radius):
    removed = sum(comb(k, t)*comb(pool-k, t) for t in range(radius+1))
    return comb(pool, k) >= removed << k


def capacity(k, depth):
    """Sufficient size of a pool for the greedy constant weight construction."""
    radius = depth.bit_length()-1
    require(0 <= radius < k, "block too short for this bound")
    lo, hi = k, 2*k
    while not packable(hi, k, radius):
        hi *= 2
    while lo+1 < hi:
        mid = (lo+hi)//2
        if packable(mid, k, radius):
            hi = mid
        else:
            lo = mid
    require(packable(hi, k, radius) and not packable(hi-1, k, radius), "packing count")
    return hi


def size(k):
    """Use exact counts for D=k^3, without generating the name population."""
    D, J = k**3, k.bit_length()-1
    blocks = (D-k*(J+1)-J)//k
    prefix = k*blocks
    require(prefix >= k and D-J-prefix >= k*(J+1) and 2*(D-J)-prefix > D, "tail length")
    pool = capacity(k, D)
    # Each tail index contains one bit of the last block and up to j+1 recent bits.
    ordinary = 3+k+(blocks-1)*pool
    total = F(0)
    for j in range(J+1):
        length = D-j-prefix
        ordinary += (2 << (j+1))-2+(length-j-1)*(2 << (j+1))
        total += F(int(D // recovery(j)), 2 << (2*j))/D
    lower, upper = enclosure(J+1)
    require(0 <= lower-total < F(2, 3*D) and
            upper-total < F(2, 3*D)+F(1, 3 << (2*J)), "normalized ratio")
    return dict(depth=D, block=k, spare=J, pool=pool, ordinary_upper=ordinary,
                ratio_lower=str(total))


def estimates():
    return dict(alpha=slope(), bounds=[size(k) for k in (32, 128, 512, 2048, 8192)])
