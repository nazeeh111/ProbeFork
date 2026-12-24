"""Exact check of the partner trial's assignment rules on two repeated menus.

Run as python -B -S -m tools.gradcheck.repeated from the repository root.
Only the standard library and the independent binary witness are needed.
"""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from itertools import product

from .exact import SIMPLE, check, lift, openings, replay

HALF = Fraction(1, 2)
BASE = Fraction(5, 32)
RULES = ("conventional", "reciprocal", "cycle", "average")
EXCHANGES = ((0, 1, 2, 3), (2, 1, 0, 3), (0, 3, 2, 1), (2, 3, 0, 1))


def contributions(draw):
    """The argument lists the four (tree choice, reward) pairs in L1,R1,L2,R2 order."""
    x = [choice - HALF for choice, _ in draw]
    y = [reward - BASE for _, reward in draw]
    single = [y[1], y[0], y[3], y[2]]
    cycle = [y[1], y[2], y[3], y[0]]
    left, right = (y[0] + y[2]) / 2, (y[1] + y[3]) / 2
    controls = ([0] * 4, single, cycle, [right, left, right, left])
    return [tuple(x[i] * (y[i] - HALF * control[i]) for i in range(4)) for control in controls]


def scaled_variance(values, scale):
    mean = sum(values) / len(values)
    check(mean == Fraction(1, 64), "incorrect ascent expectation")
    result = scale * sum((g - mean) ** 2 for g in values) / len(values)
    check(result.denominator == 1, "unexpected variance denominator")
    return int(result)


def evaluate(left, right):
    """Integrate over one uniform row and four independent fair choices."""
    groups = (left, right, left, right)
    batches = [[] for _ in RULES]
    individuals = [[[] for _ in range(4)] for _ in RULES]
    product_mean = 0
    for truth in range(16):
        # Conditional expected score times return, separately for each side.
        vl, vr = [
            Fraction(int(truth in one) - int(truth in zero), 4) for zero, one in (left, right)
        ]
        product_mean += vl * vr / 16
        observations = [[Counter() for _ in range(4)] for _ in range(2)]
        for choices in product((0, 1), repeat=4):
            data = tuple((k, int(truth in group[k])) for k, group in zip(choices, groups))
            for i in range(4):
                observations[0][i][data[i], data[i ^ 1]] += 1
                observations[1][i][data[i], data[(i + 1) % 4]] += 1
            values = contributions(data)
            for j, vector in enumerate(values):
                batches[j].append(sum(vector) / 4)
                for i, component in enumerate(vector):
                    individuals[j][i].append(component)
            relabeled = [contributions([data[i] for i in swap]) for swap in EXCHANGES]
            for j in (1, 2):
                check(sum(sum(v[j]) for v in relabeled) / 16 == batches[3][-1], "orbit mean")
            yl, yr = data[0][1] - data[2][1], data[1][1] - data[3][1]
            xl, xr = choices[0] - choices[2], choices[1] - choices[3]
            for j, sign in ((1, 1), (2, -1)):
                residual = batches[j][-1] - batches[3][-1]
                check(residual == -HALF * (xl * yr + sign * xr * yl) / 8, "orbit residual")
        check(observations[0] == observations[1], "individual joint law changed within a row")
    single = {}
    for key, per_role in zip(RULES, individuals, strict=True):
        laws = [Counter(v) for v in per_role]
        check(all(law == laws[0] for law in laws), "unequal individual laws across positions")
        single[key] = scaled_variance(per_role[0], 16384)
    by_rule = {
        key: scaled_variance(values, 65536) for key, values in zip(RULES, batches, strict=True)
    }
    check(
        by_rule["reciprocal"] - by_rule["cycle"] == 65536 * HALF**2 * product_mean / 4,
        "alignment formula",
    )
    check(by_rule["average"] <= min(by_rule["cycle"], by_rule["reciprocal"]), "conditioning")
    return {
        "draws": len(batches[0]),
        "rows_with_identical_individual_joint_laws": 16,
        "expected_gradient": "1/64",
        "mean_conditional_alignment": str(product_mean),
        "individual_variance_times_16384": single,
        "batch_variance_times_65536": by_rule,
    }


def main():
    tables = lift(2)
    wins = [[replay(table, i, tree, 2) for tree in SIMPLE] for i, table in enumerate(tables)]
    output = {}
    for role in (2, 3):
        ql, qr = openings(tables[0]), openings(tables[role])
        check(
            max(a + b for a, b in zip(ql, qr)) < max(ql) + max(qr),
            "common optimal first test",
        )
        output[f"0,{role},0,{role}"] = evaluate(wins[0], wins[role])
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
