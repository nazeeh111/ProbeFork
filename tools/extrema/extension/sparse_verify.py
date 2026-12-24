"""Compare the sparse recurrence with materialized tables and the local Oracle."""

import sys
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parents[2]))
from sparse import solve

from probefork import Oracle, Table
from probefork.hierarchy import lift


def supports(n):
    return tuple(
        sum(1 << sum(bit << i for i, bit in enumerate(row)) for row in t.rows()) for t in lift(2, n)
    )


def extend(a, b, r):
    both = a & b
    changed = a & ~b
    common = [w for w in range(32) if (both >> w) & 1]
    rows = common + [
        (w ^ (16 * (z.bit_count() % 2))) | (z << 5)
        for z in range(1 << r)
        for w in range(32)
        if (changed >> w) & 1
    ]
    return sorted(rows, key=lambda u: (u & ~16, u & 16))


def check(pair, r):
    arms = tuple(extend(x, y, r) for x, y in (pair, pair[::-1]))
    m = r + 5
    cols = [
        tuple(
            sum(((w >> j) & 1) << i for i, w in enumerate(arm))
            for j in [0, 1, 2, 3, *range(5, m), 4]
        )
        for arm in arms
    ]
    assert cols[0][:-1] == cols[1][:-1]
    n = len(arms[0])
    assert len(Table(n, cols[0][:-1]).blocks) < n
    for mask in range(1 << m):
        a, b = (Counter(w & mask for w in arm) for arm in arms)
        assert sorted(a.values()) == sorted(b.values())
        if mask.bit_count() <= 2 + r:
            assert a == b
    result = []
    for c in cols:
        table = Table(n, c)
        assert len(table.blocks) == n
        result.append(Oracle(table).value(r + 3).solved)
    return n, tuple(result)


for name, pair in [
    ("spectrum", supports(10)),
    ("switch", supports(16)),
    ("reversal", (4021742809, 4021939414)),
    ("six-changed", (3664235964, 3644772069)),
    ("eight-changed", (3385041724, 3376194499)),
]:
    expected = solve(pair, 5, through=9)
    if name == "six-changed":
        assert expected[:2] == [(2, 2), (11, 11)]
        assert expected[2:] == [((6 << r) + 4, (6 << r) + 5) for r in range(2, 10)]
    elif name == "eight-changed":
        assert expected == [((8 << r) - 4, (8 << r) - 5) for r in range(10)]
    else:
        assert all(a == b for a, b in expected[2:])
    if name in ("six-changed", "eight-changed"):
        print(name, pair, "through 9 bits", expected, flush=True)
    for r in range(4):
        n, actual = check(pair, r)
        assert actual == expected[r]
        print(name, "auxiliary bits", r, "N", n, "certified", actual, flush=True)
