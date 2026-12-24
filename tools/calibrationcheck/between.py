"""Exact checks of the value of feedback between predetermined calibration batches."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement, pairwise
from math import comb, gcd
from pathlib import Path

from . import require
from .direct import candidates, feedback
from .formula import channels, encode, layout
from .inform import experiments

ORDERS = (*range(3, 11), 12, 17, 18, 19, 32, 40, 65)
RUNS = 6


def triple_numerator(k):
    """Return N^3 times the advantage at r=3 for k>=7."""
    require(k >= 7, "three-specimen formula range")
    _, h = layout(k)
    return (12 * h + 174) * (1 << k) - 14 * h**2 - 124 * h - 800


def committed(options, n):
    """Tabulate likelihood products for each multiset of preassigned batches.

    Order does not change the risk of a plan fixed before the first answer.
    The entries are posterior integer weights. Removing a common factor
    multiplies the multiplicity by that factor. A conclusive result contributes
    no further error.
    """

    @cache
    def records(plan):
        if not plan:
            return {(1, 1): 1}
        out = Counter()
        for (x, y), mass in records(plan[:-1]).items():
            for (a, b), copies in options[plan[-1]]:
                if not a or not b:
                    continue
                u, v = x * a, y * b
                factor = gcd(u, v)
                out[u // factor, v // factor] += mass * copies * factor
        return out

    def evaluate(r):
        plans = combinations_with_replacement(range(len(options)), r)
        return {
            plan: Fraction(
                sum(min(x, y) * mass for (x, y), mass in records(plan).items()), 2 * n**r
            )
            for plan in plans
        }

    return evaluate


def decisions(k, n, fixed):
    """Verify all four continuation comparisons in the exact r=3 formula."""
    K = 1 << k
    _, h = layout(k)
    require(h >= 14 and (h + 1) ** 2 + 11 < 5 * K and h < K // 4, "size bound")
    for channel in fixed:
        counts = dict(channel)
        residual = sum(c * a for (a, b), c in channel if a == b)
        require(
            counts[4, 3] == counts[3, 4] >= K // 2 and residual >= 7 * K,
            "rare histories too frequent",
        )
    predictions = {
        (1, 1): (0, 12),
        (2, 1): (1, 16 * K - 62 - 3 * h - h**2),
        (3, 2): (0, 6 * K - 32 - 2 * h),
        (4, 3): (0, 24 + 6 * h),
    }
    parts = {
        (1, 1): (12, 2, 6 * (h + 1)),
        (2, 1): (11 * K - 50 - h, 11 * K - 55 - 2 * h, h**2 + 6 * K - 43),
        (3, 2): (6 * K - 32 - 2 * h, 6 * K - 22, 3 * (8 * K - 34)),
        (4, 3): (24 + 6 * h, 21, (h + 5) * (8 * K - 34)),
    }
    smart = feedback(fixed, n)
    always0 = feedback([fixed[0]], n)
    always1 = feedback([fixed[1]], n)

    def variation(i, u, v):
        positive = negative = 0
        for (x, y), copies in fixed[i]:
            weights = (u * x, v * y)
            delta = (always0(1, weights) - always1(1, weights)) * sum(weights) * n
            minority, step = min(weights), abs(weights[0] - weights[1])
            levels = [min(minority, t * step) for t in range(4)]
            a, b, c = (hi - lo for lo, hi in pairwise(levels))
            require(delta == a - 4 * b - (h + 2) * c, "last-choice identity")
            positive += copies * max(delta, 0)
            negative += copies * max(-delta, 0)
        return positive, negative

    def forced(j, r, u, v):
        return sum(
            copies * (u * a + v * b) * smart(r - 1, (u * a, v * b)) for (a, b), copies in fixed[j]
        ) / ((u + v) * n)

    for prior, (flag, savings) in predictions.items():
        l0, r0 = variation(0, *prior)
        l1, _ = variation(1, *prior)
        goal0, goal1, minimum = parts[prior]
        require(l0 == goal0 and l1 == goal1 and r0 >= minimum, "continuation table")
        if prior == (2, 1):
            require(r0 == minimum, "exact negative total")
        require(l0 + max(0, l1 - r0) == savings, "commutation identity")
        cost = [forced(j, 2, *prior) for j in range(3)]
        require(cost[flag] == min(cost) == smart(2, prior), "two-stage choice")
        require(
            (always0(2, prior) - min(cost)) * sum(prior) * n**2 == savings,
            "two-stage improvement",
        )
    first = [forced(j, 3, 1, 1) for j in range(3)]
    require(first[0] == min(first) == smart(3, (1, 1)), "three-stage choice")
    for u, v, flag in ((4, 3, 0), (16, 9, 0), (64, 27, 1)):
        costs = [feedback([z], n)(1, (u, v)) for z in fixed]
        require(costs[flag] < min(costs[:flag] + costs[flag + 1 :]), "sign conflict")


def compare(k):
    known = candidates(k) if k <= 9 else None
    n, _ = layout(k)
    output = {}
    for j in (1, 2):
        if known:
            fixed = experiments(*known, k, k + 1 + j)[1]
        else:
            fixed = tuple(encode(k, tail) for tail in channels(k, j)[1])
        if j == 1 and k >= 7:
            decisions(k, n, fixed)
        select = feedback(fixed, n)
        plans = committed(fixed, n)
        two = None
        for r in range(1, RUNS + 1):
            values = plans(r)
            best = min(values.values())
            gain = best - select(r, (1, 1))
            if j == 2 or r == 1:
                require(not gain, "feedback improves a tied case")
                if j == 2:
                    require(best == min(values[(i,) * r] for i in range(3)), "no repeated optimum")
                continue
            if r == 2:
                two = gain
                expected = {3: 3, 4: 6, 5: 12, 6: 9}.get(k, 6)
                require(two * n**2 == expected, "two-specimen identity")
            require(gain >= Fraction(2, 27) ** (r - 2) * two > 0, "failure-history bound")
            if k >= 7:
                require(gain <= Fraction(54 * r, n), "coupling bound")
                if r == 3:
                    require(best == values[0, 0, 0], "wrong three-batch precommitment")
                    for plan, error in values.items():
                        if 1 in plan:
                            require(
                                2 * n**3 * (error - best) >= 41 * (1 << k) ** 2,
                                "strict loss of a precommitted flag 1",
                            )
                    require(gain * n**3 == triple_numerator(k), "three-specimen identity")
                if r >= 4:
                    lower = Fraction(27, 91000 * n) * Fraction(7, 15) ** (r - 4)
                    require(gain >= lower, "three-sign bound")
            output[r] = str(gain * n**r)
    return {"N": str(n), "j1_gain_times_N_to_r": output}


def audit():
    # Base comparisons for the uniform envelope used in the order bound.
    envelope = [1 + 7 * (35 + comb(d - 7, 3)) for d in (15, 16, 17)]
    require(envelope[0] ** 2 + 11 < 5 * 2**18, "envelope start")
    for a, b in pairwise(envelope):
        require(b**2 < 2 * a**2, "envelope growth")
    require(11**2 < 2 * 8**2, "envelope induction")
    results = {}
    for k in ORDERS:
        results[k] = compare(k)
        print(f"Checked all fixed plans and feedback through r={RUNS} at k={k}", file=sys.stderr)
    return {
        "j2_gain": 0,
        "trial_counts": list(range(1, RUNS + 1)),
        "orders": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", dest="emit")
    args = parser.parse_args()
    text = json.dumps(audit(), indent=2, sort_keys=True) + "\n"
    if args.emit:
        print(text, end="")
    else:
        require(text == Path(__file__).with_suffix(".json").read_text(), "feedback check differs")
        print("All feedback bounds and the three-specimen identity matched.")
