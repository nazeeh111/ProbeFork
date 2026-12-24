"""Explicit rows for the higher-order construction. All bit indices start at zero."""

from itertools import combinations, product
from math import comb
from typing import NamedTuple

CHANGED_PAIRS = (3, 6, 11, 14, 20, 26, 29, 37, 41, 46, 51, 59, 62)
UNCHANGED_PAIRS = (2, 4, 25, 40, 42, 44, 50, 58, 60)


class Face(NamedTuple):
    side: int
    anchor: int
    free: tuple[int, int, int]


def lengths(d):
    """For the all-triples variant give the first marker just enough odd words."""
    if d < 15:
        return d // 2, d - d // 2
    left = next(p for p in range(3, d // 2 + 1) if 2 ** (p - 1) >= comb(d - p, 3))
    return left, d - left


def faces(d):
    """Three free coordinates per face, with the all-triples version from d=15."""
    if d < 2:
        return
    p, _ = lengths(d)
    blocks = (list(range(6, 6 + p)), list(range(6 + p, 6 + d)))
    for side, w in enumerate((1, 25)):
        marker, payload = blocks[side], blocks[1 - side]
        if d >= 15:
            odd = (v for v in range(1 << len(marker)) if v.bit_count() % 2)
            for triple in combinations(payload, 3):
                yield Face(side, w | (next(odd) << marker[0]), triple)
            continue
        for i, start in enumerate(range(0, len(payload), 3)):
            group = payload[start : start + 3]
            if len(group) < 3:
                group = payload[-3:]
            # For d=2,...,5 complete a short payload with old tests.
            free = tuple(group + [5, 1][: 3 - len(group)])
            yield Face(side, w | (1 << marker[i]), free)


def deletions(d):
    if d == 1:
        return {64 + v for v in (24, 26, 28, 30)}
    removed = set()
    anchors = set()
    for _, anchor, free in faces(d):
        if len(set(free)) != 3:
            raise ValueError("expected three different free positions")
        anchors.add(anchor)
        for bits in product(range(2), repeat=3):
            if not any(bits):
                continue
            w = anchor ^ sum(b << j for b, j in zip(bits, free, strict=True))
            if w in removed or w < 64 or (w & 7) == 7 or (w & 63) in (0, 56):
                raise ValueError("overlapping deletions or a protected site")
            removed.add(w)
    if not anchors.isdisjoint(removed):
        raise ValueError("deleted a retained pair")
    return removed


def rows(k):
    """Yield pairs of complete words, in ordinary order then A reading."""
    if k < 3:
        raise ValueError("the construction starts at k=3")
    d = k - 3
    e = 1 << (6 + d)
    removed = deletions(d)
    for site in range(e):
        w = site & 63
        if (w & 7) == 7:
            bit = (site >> 3).bit_count() % 2
            yield site + bit * e, site + (1 - bit) * e
        elif site in (0, 56):
            yield site + e, site + e
        elif site < 64:
            if w in CHANGED_PAIRS:
                yield site, site + e
                yield site + e, site
            elif w in UNCHANGED_PAIRS:
                yield site, site
                yield site + e, site + e
        elif site not in removed:
            flipped = w not in (0, 56)
            yield site, site + flipped * e
            yield site + e, site + (1 - flipped) * e
