"""Direct audits of fixed flags and individual constraint prices after parity lifting."""

from __future__ import annotations

import json
from collections import Counter
from functools import cache
from itertools import combinations

from .verify import CASES, Independent, check, flags, ids, inspect, pack


def lift(n, columns, d, endings=1):
    """Expand one row at a time. Last 'endings' sensors get the same parity."""
    rows = []
    for z in range(1 << d):
        aux = [z >> j & 1 for j in range(d)]
        parity = z.bit_count() % 2
        for i in range(n):
            row = [c >> i & 1 for c in columns]
            rows.append(row[:-endings] + aux + [x ^ parity for x in row[-endings:]])
    return tuple(sum(x << i for i, x in enumerate(c)) for c in zip(*rows, strict=True))


def prices(algo, budget):
    """Reward one row by ±(N+1) in addition to the usual unit reward."""
    scale = algo.n + 1
    top = algo.best(algo.full, budget)
    check(len(algo.classes) == algo.n, "expected distinct words")

    @cache
    def score(state, h, target, bonus):
        if state == target:
            return 1 + bonus
        best = 0  # stop with an unresolved diagnosis
        if h:
            for a, b in algo.parts(state):
                x, y = (a, b) if a & target else (b, a)
                best = max(best, score(x, h - 1, target, bonus) + algo.best(y, h - 1))
        return best

    rows = []
    for i in range(algo.n):
        win = score(algo.full, budget, 1 << i, scale) - scale
        lose = score(algo.full, budget, 1 << i, -scale)
        check(0 <= top - lose <= 2, "miss costs more than two")
        rows.append((None if win < 0 else top - win, top - lose))
    score.cache_clear()
    return top, rows


def check_flags(n, columns, d, lifted):
    """Every lifted singleton test is a seed singleton test or impossible."""
    m = len(columns)
    words = pack(n, columns)
    expanded = pack(n << d, lifted)
    before = {s: flags(words, s) for s in range(1 << m)}
    for s in range(1 << (m + d)):
        count = (s >> (m - 1)).bit_count()
        ordinary = s & ((1 << (m - 1)) - 1)
        effective = ordinary | (int(count == d + 1) << (m - 1))
        expected = before[effective] if count >= d else 0
        mask = sum(expected << (n * z) for z in range(1 << d))
        check(flags(expanded, s) == mask, f"bad projection {s}")


def census():
    """Cross-check weighted optimization against every attainable solved mask."""
    count = Counter()
    for m, largest, ds in ((2, 4, (1, 2)), (3, 4, (1,))):
        for n in range(2, largest + 1):
            for words in combinations(range(1 << m), n):
                columns = tuple(
                    sum((w >> j & 1) << i for i, w in enumerate(words)) for j in range(m)
                )
                base = Independent(n, columns)
                count["seeds"] += 1
                seed = [prices(base, b) for b in range(m + 1)]
                for d in ds:
                    cols = lift(n, columns, d)
                    lifted = Independent(n << d, cols)
                    check_flags(n, columns, d, cols)
                    for b, (top, rows) in enumerate(seed):
                        ref = lifted.report(b + d)
                        costs = [(r["solve_loss"], r["miss_loss"]) for r in ref["rows"]]
                        check(ref["optimum"] == top << d and costs == rows * (1 << d), "lift")
                        count["horizons"] += 1
                        count["rows"] += len(costs)
                        count["miss_at_two"] += sum(p[1] == 2 for p in costs)
    return dict(count)


def first_lift():
    """Compare all optima with the subclass that reads the auxiliary bit first."""
    n, budget, cols = CASES["same-rows"]
    seed = (*cols[:-3], cols[-2])
    base = Independent(n, seed)
    lifted = Independent(2 * n, lift(n, seed, 1))
    best = base.report(budget)["optimal_masks"]
    product = {a | (b << n) for a in best for b in best}
    masks = lifted.masks(lifted.full, budget + 1)
    score = max(x.bit_count() for x in masks)
    winners = {x for x in masks if x.bit_count() == score}
    check(product < winners, "expected additional optima beyond the auxiliary-first trees")
    balance = Counter((w & base.full).bit_count() for w in winners)
    return {
        "optimum": score,
        "attainable": len(masks),
        "optimal_sets": len(winners),
        "auxiliary_first": len(product),
        "by_z_zero_count": {str(i): balance[i] for i in sorted(balance)},
        "additional_set": list(ids(min(winners - product))),
    }


def audit():
    n, budget, cols = CASES["same-rows"]
    seed = [Independent(n, (*cols[:-3], c)).report(budget) for c in cols[-3:-1]]
    out = []
    for d in range(3):
        joint = lift(n, cols, d, 3)
        item = inspect(n << d, joint, 2 + d, budget + d)
        check(item["fixed"] == 3 << d and len(item["possible"]) == 9 << d, "fixed lift")
        item["reachable"] = len(item.pop("possible"))
        for i, key in enumerate(("left", "right")):
            original = (*cols[:-3], cols[i - 3])
            upgraded = (*joint[:-3], joint[i - 3])
            check_flags(n, original, d, upgraded)
            top, costs = prices(Independent(n << d, upgraded), budget + d)
            expected = [(r["solve_loss"], r["miss_loss"]) for r in seed[i]["rows"]]
            check(top == seed[i]["optimum"] << d, "score lift")
            check(costs == expected * (1 << d), "individual price lift")
            item[key] = {
                "optimum": top,
                "mandatory": sum(miss > 0 for _, miss in costs),
                "costly": sum(solve == 1 for solve, _ in costs),
                "optional": costs.count((0, 0)),
                "impossible": costs.count((None, 0)),
            }
        out.append(item)
    return {"headline": out, "small": census(), "first_lift_right": first_lift()}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
