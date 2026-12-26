"""Counterexamples to inferring good smooth plans from correct terminal signs."""

from __future__ import annotations

# Ordinary masks followed by e on each setting, then the control.
SMALL = (5, 10, 22, 85, 51, 60, 15)
CIRCUIT = (51234, 51238, 41593, 2648, 38223, 49111, 40984, 609, 165)


def masks(h: int) -> tuple[int, ...]:
    """Explicit tables for 3 to 12 purchases. The construction has no upper cap."""
    if type(h) is not int or not 3 <= h <= 12:
        raise ValueError("use an integer budget from three through twelve")
    leaves = 1 << h
    half = leaves // 2
    # Order the names X_0,...,X_{half-1}, Y_0,...,Y_{half-1}, U_0,...,U_{leaves-1}.
    x = (1 << half) - 1
    y = x << half
    u = ((1 << leaves) - 1) << leaves
    low = tuple(sum(1 << i for i in range(leaves) if i >> p & 1) for p in range(h))
    address = tuple(col << leaves for col in low)
    mark = (1 << 1) | (1 << (half + 2))
    return (u, *low[:-1], *address, mark, x, y, address[0] ^ address[1])
