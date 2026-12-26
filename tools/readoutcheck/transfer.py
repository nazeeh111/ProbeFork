"""Range of unassisted scores when only the assisted score is optimized."""

from __future__ import annotations

from collections import Counter
from functools import cache

from .literal import ALL, SETTINGS, members, require
from .messages import codes


def comparison(h):
    """Try every measurement order in a row-list recursion. No cost tie break here."""
    n = 1 << (h - 2)
    # Each record contains the actual indicator index and the ordinary context
    # bits in the shared naming convention. Allocate the changed bit last.
    rows = tuple(
        (s, j, u, tuple(x >> k & 1 for k in range(h - 1)) + tuple(int(i == j) for i in range(4)))
        for j in range(4)
        for u in range(n)
        for s, even in enumerate(SETTINGS)
        for x in (u + n * ((u.bit_count() + int(not (even >> j & 1))) % 2),)
    )

    @cache
    def recurse(live, left):
        votes = Counter(s for s, _, _, _ in live)
        assisted = sum(k == 1 for k in votes.values())
        specimen = len(live) if len({(j, u) for _, j, u, _ in live}) == 1 else 0
        full = len(live) if len({v for _, _, _, v in live}) == 1 else 0
        best = (assisted, specimen, specimen, full, full)
        if left:
            for test in range(h + 3):
                a = tuple(w for w in live if w[-1][test])
                b = tuple(w for w in live if not w[-1][test])
                if not a or not b:
                    continue
                p, q = recurse(a, left - 1), recurse(b, left - 1)
                candidate = tuple(i + j for i, j in zip(p, q, strict=True))
                if candidate[0] > best[0]:
                    best = candidate
                elif candidate[0] == best[0]:
                    best = (
                        best[0],
                        min(best[1], candidate[1]),
                        max(best[2], candidate[2]),
                        min(best[3], candidate[3]),
                        max(best[4], candidate[4]),
                    )
        return best

    def evaluate(g):
        return recurse(tuple(w for w in rows if w[0] in members(g)), h)

    groups = {g: evaluate(g) for g in range(1, ALL + 1)}
    count = recurse.cache_info().currsize
    recurse.cache_clear()
    checked = 0
    for mask in groups:
        # Nontrivial group with a nonconstant degree sequence.
        degrees = [sum(SETTINGS[i] >> j & 1 for i in members(mask)) for j in range(4)]
        if mask.bit_count() == 1 or min(degrees) == max(degrees):
            continue
        target = 2 * n * (mask.bit_count() + max(degrees) - min(degrees))
        require(
            groups[mask] == (target, *(target // 2 for _ in range(4))),
            "transfer by message",
            h,
            mask,
            groups[mask],
        )
        checked += 1
    result = dict(budget=h, checked=checked, states=count, worlds=len(rows))
    for bits, local, choices in codes():
        if bits != 1:
            continue
        outcomes = [tuple(sum(groups[g][j] for g in p) for j in range(5)) for p in choices]
        optimum = max(s[0] for s in outcomes)
        top = [s for s in outcomes if s[0] == optimum]
        require(set(top) == {(20 * n, 10 * n, 10 * n, 10 * n, 10 * n)}, "one-bit transfer extremum")
        result["local" if local else "central"] = dict(partitions=len(top), record=top[0])
    return result
