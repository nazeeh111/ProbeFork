"""Finite check for the smallest critical-price examples.

For each of two disjoint families of b tests, taking the full batch resolves
every row of one type. The mixed optimum is checked on all partial signatures
by enumerating each test whose answer is still unknown.
"""

from __future__ import annotations

from functools import cache
import json

from .utility import checkpoint_101, schedules
from .common import require

SCHEDULES = {
    3: ([0, 1, 2, 2, 1, 0, 0], [3, 4, 5, 6]),
    4: ([14, 14, 2, 13, 1, 0, 12, 12, 0, 1, 13, 2, 12, 12, 0], [3, 4, 5, 6, 8, 9, 10, 15]),
}


def solve(b, spare, groups):
    size = 1 << b
    require(len(spare) == size - 1 and len(groups) == size // 2, "wrong case count")
    require(len(set(groups)) == len(groups) and set(spare).isdisjoint(groups), "word overlap")
    rows = [((x << b) | y) for y, x in enumerate(spare, 1)] + [
        x << b for x in groups for _ in range(2)
    ]
    require(all(0 <= word < 1 << (2 * b) for word in rows), "invalid code")

    @cache
    def optimal(tested, seen):
        live = [word for word in rows if word & tested == seen]
        if not live:
            return 0, 0
        if min(live) == max(live):
            return len(live), int(len(live) == 1)
        if tested.bit_count() == b:
            return 0, 0
        return max(
            (split(tested, seen, j) for j in range(2 * b) if not tested >> j & 1), default=(0, 0)
        )

    def split(tested, seen, j):
        a, u = optimal(tested | 1 << j, seen)
        c, v = optimal(tested | 1 << j, seen | 1 << j)
        return a + c, u + v

    values = [split(0, 0, j) for j in range(2 * b)]
    require(values == [(size - 1, size - 1)] * b + [(size, 0)] * b, "unexpected forced optimum")
    records = schedules(rows, 2 * b, [range(b), range(b, 2 * b)], checkpoint_101())
    require(
        [(q["evidence"], q["score"]) for q in records] == [(size - 1, size - 1), (size, -size)],
        "fixed batches",
    )
    states = optimal.cache_info().currsize + 1
    optimal.cache_clear()
    return dict(
        b=b,
        n=len(rows),
        states=states,
        threshold=2 * size - 1,
        forced_conclusive_and_verified=values,
        actual=records,
    )


def run():
    return [solve(b, *code) for b, code in SCHEDULES.items()]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
