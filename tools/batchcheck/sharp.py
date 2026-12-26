"""Four compatible reports with distinct optimal adaptive scores. No package imports."""

import argparse
from collections import Counter
from functools import cache
from itertools import combinations
import json
from pathlib import Path


def check(ok, *reason):
    if not ok:
        raise ValueError(*reason)


def generate(h, d):
    check(h >= 6, "budget")
    a = h // 2
    b = h - a
    w = h + b + a - 1
    x = 1 << a
    y = 1 << b
    # First auxiliary label has b bits, second has a-1 bits.
    tags = [
        (i, j)
        for i in range(y)
        for j in range(x // 2)
        if i.bit_count() % 2 == j.bit_count() % 2 == 0
    ]
    t = len(tags)
    check(t == 1 << (h - 3), "number of core labels")
    check(d in (0, 1, t - 1, t), "setting")

    def word(u, v, i, j):
        return u + x * (v + y * (i + y * j))

    rows = []
    # For each u and b-1 free bits choose the final B bit so row membership
    # in the parity half is determined by the fixed tag index.
    for p, (i, j) in enumerate(tags):
        for u in range(x):
            for v in range(y // 2):
                high = (u.bit_count() + v.bit_count() + int(p >= d)) % 2
                rows.append(word(u, v + high * (y // 2), i, j))
    for u in range(x):
        if u.bit_count() % 2:
            for v in range(y):
                tag = (
                    (2, 0)
                    if u == 1 and v == 0
                    else (2, 1)
                    if u == 2 and v.bit_count() % 2 == 0
                    else (1, 0)
                )
                rows.append(word(u, v, *tag))
    check(len(rows) == len(set(rows)) == (t + 1) << (h - 1), "distinct words and mass")
    return w, rows


def marginal(rows, mask):
    return Counter(x & mask for x in rows)


def compare(h):
    a = h // 2
    b = h - a
    t = 1 << (h - 3)
    ds = (0, 1, t - 1, t)
    all_rows = [generate(h, d)[1] for d in ds]
    width = 2 * h - 1
    base = all_rows[0]
    observed = Counter()
    for left, arm in combinations(all_rows, 2):
        check(
            {u ^ v for u, v in zip(left, arm, strict=True)} == {0, 1 << (h - 1)},
            "one changed bit",
        )
    # Pointwise equality after omitting each primary coordinate includes
    # every proper primary projection, with any subset of tags.
    full = (1 << width) - 1
    for i in range(h):
        mask = full ^ (1 << i)
        m = marginal(base, mask)
        check(
            all(marginal(rows, mask) == m for rows in all_rows), "labeled projections"
        )
        observed["equal_extensions"] += 1
    J = (1 << h) - 1
    wins = [
        tuple(u for u, n in marginal(rows, J).items() if n == 1) for rows in all_rows
    ]
    check(all(len(z) == 1 << (h - 2) for z in wins), "size of winner classes")
    parities = ({(1, 1)}, {(0, 0)}, {(0, 1)}, {(1, 0)})
    for keys, target in zip(wins, parities, strict=True):
        check(
            {((x % (1 << a)).bit_count() % 2, (x >> a).bit_count() % 2) for x in keys}
            == target,
            "winner class",
        )
    for k in range(a + 1):
        for axes in combinations(range(h), k):
            mask = sum(1 << i for i in axes)
            eq = (
                len({tuple(sorted(marginal(rows, mask).items())) for rows in wins}) == 1
            )
            if k < a:
                check(eq, "winner margin")
            observed[
                "matching_winner_margins" if eq else "different_winner_margins"
            ] += 1
    check(
        observed["different_winner_margins"] == 1 + int(a == b),
        "first differing projections",
    )
    scores, roots = [], []
    for d, rows in zip(ds, all_rows, strict=True):
        ans, q = optimum(rows, width, h)
        expected = (
            (1 << (h - 2))
            + int(d in (1, t - 1))
            + (1 << (b - 1)) * int(d in (0, t - 1))
        )
        check(ans == expected, "predicted adaptive count")
        scores.append(ans)
        roots.append(list(q))
    check(len(set(scores)) == 4, "four scalar optima")
    return dict(
        width=width,
        names=len(base),
        settings=list(ds),
        optimal=scores,
        forced=roots,
        reports=dict(observed),
    )


def optimum(rows, m, h):
    slices = [
        sum(1 << i for i, row in enumerate(rows) if (row >> j) & 1) for j in range(m)
    ]
    full = (1 << len(rows)) - 1

    @cache
    def solve(pool, k):
        if pool.bit_count() <= 1:
            return pool.bit_count()
        if k == 1:
            if pool.bit_count() == 2:
                return 2
            return int(
                any(
                    (pool & s).bit_count() == 1 or (pool & ~s).bit_count() == 1
                    for s in slices
                )
            )
        best = 0
        for s in slices:
            yes = pool & s
            if yes and yes != pool:
                best = max(best, solve(yes, k - 1) + solve(pool ^ yes, k - 1))
        return best

    q = tuple(solve(t, h - 1) + solve(full ^ t, h - 1) for t in slices)
    solve.cache_clear()
    return max(q), q


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with sharp.json")
    args = parser.parse_args()
    result = {str(h): compare(h) for h in (6, 7)}
    if args.check:
        saved = json.loads(
            Path(__file__).with_suffix(".json").read_text(encoding="utf8")
        )
        check(result == saved, "four-value receipt")
        print("Four different optimal scores verified at budgets six and seven.")
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
