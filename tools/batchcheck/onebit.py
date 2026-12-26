"""The six-test value seed requires one winner face even at width h+3."""

import argparse
import json
from pathlib import Path

if __package__:
    from .threshold import check, optimum, project, seed_trees
else:
    from threshold import check, optimum, project, seed_trees

# Explicit name alignment of value6 from tools/bindingcheck.
SEED = (
    (
        32,
        1,
        33,
        2,
        34,
        3,
        35,
        5,
        37,
        7,
        11,
        43,
        47,
        48,
        17,
        49,
        18,
        50,
        21,
        53,
        22,
        54,
        55,
        27,
        59,
        31,
    ),
    (
        32,
        1,
        33,
        2,
        34,
        35,
        3,
        37,
        5,
        39,
        43,
        11,
        15,
        48,
        17,
        49,
        18,
        50,
        53,
        21,
        54,
        22,
        23,
        59,
        27,
        63,
    ),
)
BASE = ((2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 3, 3))


def panel(h, side):
    """The final h-2 primary coordinates mask the seed's last reading."""
    check(h >= 3 and side in (0, 1), "budget or setting")
    return tuple(
        (w & 31) + (tag << 5) + (((w >> 5) ^ (tag.bit_count() % 2)) << (h + 2))
        for tag in range(1 << (h - 3))
        for w in SEED[side]
    )


def verify(h):
    width = h + 3
    full = (1 << width) - 1
    primary = full ^ 7
    left, right = (panel(h, side) for side in (0, 1))
    for arm in (left, right):
        check(len(arm) == len(set(arm)) == 26 << (h - 3), "distinctness")
    check(
        {x ^ y for x, y in zip(left, right, strict=True)} == {0, 1 << (width - 1)},
        "one change",
    )
    for j in range(3, width):
        mask = full ^ (1 << j)
        check(project(left, mask) == project(right, mask), "outside primary batch", j)
    a, b = (project(arm, primary) for arm in (left, right))
    check(sorted(a.values()) == sorted(b.values()), "fixed profile")
    u, v = ({x for x, n in d.items() if n == 1} for d in (a, b))
    check(not u.intersection(v) and len(u) == len(v) == 1 << (h - 2), "winners")
    missing = [
        mask for mask in range(0, primary, 8) if project(u, mask) != project(v, mask)
    ]
    check(missing == [primary ^ 8], "unique missing face")
    q = tuple(optimum(width, rows, h) for rows in (left, right))
    if h == 3:
        check(
            q == BASE == tuple(seed_trees(rows) for rows in (left, right)),
            "seed values",
        )
        check(u == {8, 56} and v == {24, 40}, "seed winners")
        for mask in range(64):
            p, qm = (project(arm, mask) for arm in (left, right))
            check(sorted(p.values()) == sorted(qm.values()), "all fixed profiles")
            check(
                all(
                    (p[x & mask] == 1) == (qm[y & mask] == 1)
                    for x, y in zip(left, right, strict=True)
                ),
                "named diagnoses",
            )
    scores = [max(row) for row in q]
    check(scores == [2 << (h - 3), 3 << (h - 3)], "lifted values")
    return dict(
        width=width,
        names=len(left),
        missing_mask=missing[0],
        optimal=scores,
        forced=[list(row) for row in q],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with onebit.json")
    args = parser.parse_args()
    data = {str(h): verify(h) for h in range(3, 9)}
    if args.check:
        saved = json.loads(
            Path(__file__).with_suffix(".json").read_text(encoding="utf8")
        )
        check(data == saved, "one-bit receipt")
        print("One missing face verified through budget eight.")
    else:
        print(json.dumps(data, indent=2, sort_keys=True))
