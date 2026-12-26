"""Rebuild primal and dual witnesses for the reset experiment using rational pivots."""

import json
from fractions import Fraction


def switch(t):
    return 1 - Fraction(1, 1 << (t - 1))


def plans(left, start=1):
    """Nonempty purchases as (depth, number of groups, cost) triples."""
    for d in range(start, left + 1):
        for r in range(1, (1 << (d - 1)) + 1):
            cost = d + 2 * (r - 1) - (r - 1).bit_count()
            if cost > left:
                break
            item = (d, r, cost)
            yield (item,)
            for tail in plans(left - cost, d + 1):
                yield (item, *tail)


def coefficients(b, plan):
    """The probability a type i target is covered, including the reset cost."""
    changed = switch(b - sum(c for _, _, c in plan))
    miss = Fraction(1)
    probs = {d: Fraction(r, 1 << (d - 1)) for d, r, _ in plan}
    row = []
    for d in range(b - 2, 0, -1):
        miss *= 1 - probs.get(d, 0)
        row.append(changed * (1 - miss))
    return row[::-1]


def maximize(matrix, objective):
    """Solve max c·y, A y ≤ 1, y ≥ 0 with a dictionary and Bland's pivot rule.

    Entries store basic = rhs - row·nonbasic. Only the n nonbasic columns
    need to be stored. At optimum the negated reduced costs of slack
    variables are dual multipliers. The verifier does not use this routine.
    """
    n = len(objective)
    basic = list(range(n, n + len(matrix)))
    free = list(range(n))
    rows = [row + [Fraction(1)] for row in matrix]
    reduced = list(objective)
    while any(v > 0 for v in reduced):
        j = min((j for j, v in enumerate(reduced) if v > 0), key=free.__getitem__)
        _, _, i = min((row[-1] / row[j], basic[i], i) for i, row in enumerate(rows) if row[j] > 0)
        pivot = rows[i]
        divisor = pivot[j]
        pivot[j] = Fraction(1)
        pivot = rows[i] = [v / divisor for v in pivot]
        basic[i], free[j] = free[j], basic[i]
        for k, row in enumerate([*rows, reduced]):
            if k != i and row[j]:
                multiplier = row[j]
                row[j] = Fraction(0)
                for col, coeff in enumerate(pivot[: len(row)]):
                    if coeff:
                        row[col] -= multiplier * coeff
    primal = [Fraction(0)] * n
    for var, row in zip(basic, rows, strict=True):
        if var < n:
            primal[var] = row[-1]
    dual = {var - n: -v for var, v in zip(free, reduced, strict=True) if var >= n and v}
    return primal, dual


def certificate(b):
    available = list(plans(b - 2))
    objective = [switch(b - i) for i in range(1, b - 1)]
    primal, dual = maximize([coefficients(b, p) for p in available], objective)
    return {
        "budget": b,
        "ratio": str(sum(dual.values())),
        "increments": list(map(str, primal)),
        "dual": [
            [str(weight), [[d, r] for d, r, _ in available[key]]]
            for key, weight in sorted(dual.items())
        ],
    }


if __name__ == "__main__":
    records = [certificate(b) for b in range(3, 13)]
    print("[\n" + ",\n".join(json.dumps(r) for r in records) + "\n]")
