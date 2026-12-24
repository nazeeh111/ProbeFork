"""Pairs with unique, opposite first probes and a sharp-order first-action loss.

Integer bit positions 0,1 are x,y. The next r=k-1 positions are z. Positions
k+1,k+2 are u,v. The changed test is x in every pair, including k=2,3.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from operator import xor


# Rearrangements of the 12-row and 18-row witnesses in tools/extrema.
_SMALL_COMMON = {
    2: (9, 14, 17, 22, 25, 27, 30, 31),
    3: (16, 18, 21, 24, 25, 30, 42, 45, 50, 53),
}
# Each entry gives the odd center, then (x=y, lower z endpoint, z direction).
_SMALL_LAYOUT = {
    4: (7, ((0, 2, 2), (1, 2, 2))),
    5: (13, ((0, 3, 2), (0, 2, 3), (1, 4, 0), (1, 8, 1))),
    6: (31, ((0, 1, 2), (0, 2, 3), (0, 9, 4), (1, 4, 0), (1, 8, 1))),
}
# (N, best adaptive loss per arm, D).
_SMALL_SCORES = {
    2: (12, 6, 1),
    3: (18, 3, 1),
    4: (48, 23, 1),
    5: (76, 24, 2),
    6: (116, 27, 2),
}


def parity(x: int) -> int:
    return x.bit_count() & 1


def embed(word: int, positions: tuple[int, ...]) -> int:
    return sum(((word >> j) & 1) << i for j, i in enumerate(positions))


def scores(k: int) -> tuple[int, int, int]:
    """Return (N, optimal loss in either arm, D) without enumerating rows."""
    if type(k) is not int or k < 2:
        raise ValueError("order must be at least two")
    if k < 7:
        return _SMALL_SCORES[k]
    r = k - 1
    centers = 1 << (r - 2 - r.bit_length())
    edges = 1 << (r - 3)
    n = (1 << k) + (2 * r + 6) * centers + 4 * edges
    return n, 6 * centers + 3 * edges, centers


def regret(k: int) -> Fraction:
    n, _, d = scores(k)
    return Fraction(d, 2 * n)


@dataclass
class Layout:
    """Coordinates in this layout index z only, starting at zero."""

    blocks: tuple[tuple[int, ...], tuple[int, ...]]
    centers: tuple[int, ...]
    edges: tuple[tuple[int, int, int], ...]
    # (side, positioned marker) maps to two directions and a selector.
    directions: dict[tuple[int, int], tuple[int, int, int]]


def layout(k: int) -> Layout:
    if k < 4:
        raise ValueError("orders two and three use the small common row lists")
    r = k - 1
    p = r // 2
    blocks = tuple(range(p)), tuple(range(p, r))
    if k < 7:
        odd, edges = _SMALL_LAYOUT[k]
        return Layout(blocks, (0, odd), edges, {})

    # The first position of each block is 1 at every center.
    h = r.bit_length()
    free = tuple(i for i in range(r) if i not in (0, p))
    basis = [1 << j for j in range(h)]
    labels = list(dict.fromkeys([*basis, 3, *range(1, 1 << h)]))[: r - 2]
    centers = tuple(
        embed(w, free) | 1 | (1 << p)
        for w in range(1 << (r - 2))
        if reduce(xor, (v for i, v in enumerate(labels) if (w >> i) & 1), 0) == 0
    )

    result = []
    directions = {}
    for side, markers in enumerate(blocks):
        payload = blocks[1 - side]
        tags = (v for v in range(1 << len(markers)) if not (v & 1 or parity(v)))
        for i, tag in enumerate(tags):
            marker = embed(tag, markers)
            a, b, s = (payload[(2 * i + j) % len(payload)] for j in range(3))
            directions[side, marker] = a, b, s
            for bit, j in enumerate((a, b)):
                other = tuple(u for u in payload if u not in (j, s))
                for word in range(1 << len(other)):
                    if not parity(word):
                        base = marker | embed(word, other) | (bit << s)
                        result.append((side, base, j))
    return Layout(blocks, centers, tuple(result), directions)


def common(k: int, design: Layout | None = None) -> tuple[int, ...]:
    if k in _SMALL_COMMON:
        return _SMALL_COMMON[k]
    if design is None:
        design = layout(k)
    q = k + 1
    rows = []

    def add(xy: int, z: int, flags: tuple[int, ...]) -> None:
        rows.extend(xy | (z << 2) | (f << q) for f in flags)

    for center in design.centers:
        first = 2 if parity(center) else 1
        add(first, center, (1, 2, 3))
        add(3 ^ first, center, (1, 3))
        add(3, center, (3,))
        for i in range(k - 1):
            for xy in (1, 2):
                add(xy, center ^ (1 << i), (3,))
    for side, base, j in design.edges:
        for z in (base, base ^ (1 << j)):
            add(3 * side, z, (1, 2))
    return tuple(rows)


def pair(k: int, design: Layout | None = None) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return aligned A and B. All columns except bit zero agree row by row."""
    if type(k) is not int or k < 2:
        raise ValueError("order must be at least two")
    background = common(k, design)
    a = tuple((v << 1) | parity(v) for v in range(1 << k))
    b = tuple(w ^ 1 for w in a)
    return a + background, b + background


def tables(k: int):
    """Explicit matched tables, with x and y in columns zero and one."""
    from .core import Table

    if type(k) is not int or not 2 <= k <= 14:
        raise ValueError("explicit conversion supports orders two to fourteen")

    def convert(rows):
        return Table(
            len(rows),
            tuple(sum(((r >> j) & 1) << i for i, r in enumerate(rows)) for j in range(k + 3)),
        )

    return tuple(convert(rows) for rows in pair(k))
