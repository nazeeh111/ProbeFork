"""Check sharing by a weight threshold, including the direct-switch negative control."""

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path

from probefork import Oracle

from . import example, expanded, optimize, region, require


def audit(pair, order):
    left, right = pair
    require(left.columns[:-1] == right.columns[:-1] and left.n == right.n, "unaligned")
    mismatch = Counter()
    words = [
        [sum(bit << j for j, bit in enumerate(row)) for row in table.rows()]
        for table in pair
    ]
    require(all(len(set(x)) == left.n for x in words), "duplicate words")
    e = 1 << (left.m - 1)
    for mask in range(e, 2 * e):
        a, b = [Counter(w & mask for w in x) for x in words]
        if a != b and mask.bit_count() <= order:
            mismatch["labeled"] += 1
        if sorted(a.values()) != sorted(b.values()):
            mismatch["profile"] += 1
        if any((a[x & mask] == 1) != (b[y & mask] == 1) for x, y in zip(*words)):
            mismatch["named"] += 1
    return dict(mismatch)


def solve(shares, compact):
    seeds = example(compact=compact)
    threshold, budget = shares // 2, shares + 3
    values = [optimize(seeds, 5, shares, threshold, budget, i) for i in (0, 1)]
    masses = [sum(
        comb(shares, w)
        for w in range(shares + 1)
        if region(w, threshold) == j
    ) for j in range(3)]
    total = sum(len(rows) * m for rows, m in zip(seeds, masses, strict=True))
    require(all(v["rows"] == total for v in values), "wrong population")
    scores = [v["solved"] for v in values]
    # Buy the shares first, then solve the selected finite seed.
    lower = []
    for i in (0, 1):
        sol = optimize(seeds, 5, 0, 0, 3, i)["solved"]
        lower.append((2 - i) * masses[0] + sol * masses[1] + 6 * masses[2])
    require(all(w >= z for w, z in zip(scores, lower)), "worse than measuring the tags first")
    strip = sum(
        comb(shares, w) * len(seeds[region(w, threshold)])
        for w in range(shares + 1) if abs(w - threshold) <= 2
    )
    require(all(
        score <= (2 - i) * masses[0] + 6 * masses[2] + strip
        for i, score in enumerate(scores)
    ), "exceptional-strip bound violated")
    result = dict(
        shares=shares, budget=budget, compact=compact, size_by_slice=list(map(len, seeds)),
        slices=masses, rows=total, states=[v["states"] for v in values],
        solved=scores, all_shares_first=lower,
    )
    if shares <= 4:
        pair = expanded(seeds, 5, shares, threshold)
        require(not audit(pair, budget - 1), "fixed matches")
        direct = [Oracle(t).value(budget).solved for t in pair]
        require(direct == scores, "disagreement with explicit adaptive search")
        result.update(all_batches=1 << pair[0].m, direct=direct)
    return result


def run():
    failures = audit(expanded(example(), 5, 2, 1, guards=False), 4)
    require(set(failures) == {"named"}, "missing counterexample")
    cases = [solve(t, compact) for compact in (False, True) for t in range(1, 5)]
    cases.extend(solve(t, False) for t in (6, 10, 16, 24, 32))
    return dict(without_boundary=failures, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shares", type=int, help="solve just one threshold example")
    parser.add_argument("--compact", action="store_true", help="use the union of seed sites")
    parser.add_argument("--print", action="store_true", help="display the full recomputed record")
    options = parser.parse_args()
    if options.shares is not None:
        if options.shares < 1:
            parser.error("positive number of shares expected")
        print(json.dumps(solve(options.shares, options.compact), indent=2))
    else:
        output = json.dumps(run(), sort_keys=True, indent=2) + "\n"
        if not options.print:
            saved = Path(__file__).with_name("checked.json").read_text()
            require(saved == output, "stale mixture evidence")
        print(output, end="")
