"""Finite structural checks for large orders. No table of exponential size is built."""

from collections import Counter
from itertools import combinations, product
from math import comb

from .check import require
from .construction import deletions, faces, lengths


def slice_bounds():
    """Worst cell sizes with e fixed in any allowed nonzero slice, for r = 0, 1, 2."""
    lower = [8, 4, 2]
    for phase, drop_first, drop_second in product(range(2), repeat=3):
        # For either fixed reading and arm, phase specifies which x parities survive.
        allowed = []
        for w in range(64):
            if (w == 1 and drop_first) or (w == 25 and drop_second):
                continue
            if w % 8 != 7 or (w // 8).bit_count() % 2 == phase:
                allowed.append(w)
        for r in range(3):
            for fixed in combinations(range(6), 3 + r):
                mask = sum(1 << i for i in fixed)
                counts = Counter(w & mask for w in allowed)
                # Include empty response cells in the lower bound.
                require(len(counts) == 1 << len(fixed), "empty ordinary cell")
                lower[r] = min(lower[r], min(counts.values()))
    require(all(a >= b for a, b in zip(lower, (2, 2, 1), strict=True)), "thin slice")
    return lower


def layout(d):
    """Check marker assignments, disjoint triples and exact counts using only the faces."""
    require(d >= 6, "small orders use direct projections")
    p, s = lengths(d)
    require(p + s == d and 3 <= p <= s, "block lengths")
    if d >= 15:
        valid = [j for j in range(3, d // 2 + 1) if comb(d - j, 3) <= 2 ** (j - 1)]
        require(p == valid[0], "marker length is not minimal")
    else:
        require(p == d // 2, "small block lengths")
    blocks = (range(6, 6 + p), range(6 + p, 6 + d))
    used = [set(), set()]
    triples = set()
    for side, anchor, free in faces(d):
        require(side in (0, 1) and anchor.bit_length() <= 6 + d, "face outside cube")
        require(anchor % 64 == (1, 25)[side], "wrong routing word")
        marker, payload = blocks[side], blocks[1 - side]
        marker_word = sum((anchor >> j & 1) << i for i, j in enumerate(marker))
        require(marker_word.bit_count() % 2 == 1, "marker parity")
        require(marker_word not in used[side], "marker has two faces")
        used[side].add(marker_word)
        require(all(not (anchor >> j & 1) for j in payload), "nonzero payload")
        require(len(set(free)) == 3 and set(free) <= set(payload), "invalid triple")
        triple = tuple(sorted(free))
        require(triple not in triples, "a fixed batch could certify two pairs")
        triples.add(triple)
    require(set().union(*triples) == set(range(6, 6 + d)), "uncovered z bit")
    if d >= 15:
        require(len(triples) == comb(s, 3) + comb(p, 3), "missing payload triples")
    t = len(triples)
    require(len(deletions(d)) == 7 * t, "overlapping deletions")
    return {
        "d": d,
        "blocks": [p, s],
        "faces": t,
        "rows": 54 + 120 * (2**d - 1) - 14 * t,
        "fixed": 2,
        "optima": [6 + 2 * t, 5 + 2 * t],
        "batch_count": comb(d + 7, 3),
    }
