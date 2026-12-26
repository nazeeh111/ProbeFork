"""Exact packing optimization by dynamic programming and sparse dual pivots.

The polynomial-size formulation is given in article/reset-proof.tex. This
implementation instead prices all costs in one pass and adds only violated
packing inequalities. The number of simplex pivots is not bounded here.
"""

from __future__ import annotations

import argparse
from fractions import Fraction as F
from functools import cache
from itertools import accumulate
import json
from math import lcm

from .solve import switch


def cost(depth, count):
    return depth+2*(count-1)-(count-1).bit_count()


@cache
def options(limit, depth):
    out = []
    for r in range(1, min(1 << (depth-1), limit-depth+1)+1):
        used = cost(depth, r)
        if used > limit:
            break
        out.append((r, used))
    return tuple(out)


def prices(budget, totals):
    """Best LHS and an attaining plan at each exact cost. All DP entries are integers."""
    limit = budget-2
    if len(totals) != limit or any(x < 0 for x in totals):
        raise ValueError("expected one nonnegative cumulative mass per depth")
    unit = lcm(*(x.denominator for x in totals))
    # entries[c] has units of 1/(unit*2^c). Even one path costs d
    # tests, so multiplying by a fraction with denominator 2^(d-1) is exact.
    entries = [0]+[-1]*limit
    plans = [()]*(limit+1)
    for d, mass in enumerate(totals, 1):
        s = int(mass*unit)
        n = 1 << (d-1)
        choices = options(limit, d)
        for c in range(limit, d-1, -1):
            for r, used in choices:
                if used > c:
                    break
                before = c-used
                old = entries[before]
                if old < 0:
                    continue
                gain = (((r*s) << before) + (n-r)*old) << (used-d+1)
                if gain > entries[c]:
                    entries[c] = gain
                    plans[c] = (*plans[before], (d, r))
    denom = unit << (limit+1)
    return [(F(entries[c]*((1 << (limit+1-c))-1), denom), plans[c])
            for c in range(1, limit+1)]


def coefficients(budget, plan):
    """Coefficients for cumulative masses, ordered by increasing depth."""
    factor = switch(budget-sum(cost(d, r) for d, r in plan))
    coefs = {}
    for d, r in reversed(plan):
        p = F(r, 1 << (d-1))
        coefs[d] = factor*p
        factor *= 1-p
    return coefs


def add_scaled(row, other, scale):
    """Sparse substitution into a row, with key 0 denoting its constant term."""
    for key, value in other.items():
        v = row.get(key, 0)+scale*value
        if v:
            row[key] = v
        else:
            row.pop(key, None)


class Dictionary:
    """Basic variables are row constants plus linear forms in the nonbasic slacks."""

    def __init__(self, budget):
        self.budget = budget
        self.limit = limit = budget-2
        self.plans = {}
        self.cap = [F(0)]
        self.rows = {}
        self.penalty = {}
        self.pivots = 0
        for d in range(1, limit+1):
            r, taken = max(options(limit, d), key=lambda q: q[0]*switch(budget-q[1]))
            cap = F(1 << (d-1), r)/switch(budget-taken)
            self.cap.append(cap)
            # Nonbasic d is cap[d] - x[d]. The initial basic row is y[d].
            self.plans[d] = (((d, r),), cap)
            self.penalty[d] = F(1, 1 << (limit+1-d))
            self.rows[limit+d] = {0: cap-self.cap[d-1], d: F(-1)}
            if d > 1:
                self.rows[limit+d][d-1] = F(1)

    def append(self, plan):
        row = {0: F(1)}
        for d, factor in coefficients(self.budget, plan).items():
            row[0] = row.get(0, 0)-factor*self.cap[d]
            add_scaled(row, self.rows.get(d, {d: F(1)}), factor)
        if row.get(0, 0) >= 0:
            raise ValueError("separator disagrees with dictionary")
        key = self.limit+len(self.plans)+1
        self.rows[key] = row
        self.plans[key] = (plan, F(1))

    def restore(self):
        while True:
            bad = [i for i, row in self.rows.items() if row.get(0, 0) < 0]
            if not bad:
                return
            # Bland's rule in the dual. All arithmetic remains rational.
            leave = min(bad)
            row = self.rows.pop(leave)
            _, enter = min((self.penalty.get(j, 0)/v, j)
                           for j, v in row.items() if j and v > 0)
            divisor = row.pop(enter)
            row[leave] = F(-1)
            replacement = {j: -v/divisor for j, v in row.items() if v}
            for other in self.rows.values():
                if enter in other:
                    add_scaled(other, replacement, other.pop(enter))
            self.rows[enter] = replacement
            add_scaled(self.penalty, replacement, self.penalty.pop(enter, F(0)))
            self.penalty.pop(0, None)
            if any(v < 0 for v in self.penalty.values()):
                raise ValueError("lost dual feasibility")
            self.pivots += 1

    def solution(self):
        return [self.rows.get(d+self.limit, {}).get(0, F(0))
                for d in range(1, self.limit+1)]

    def witness(self):
        active = []
        for i, (plan, scale) in self.plans.items():
            price = self.penalty.get(i, 0)*scale
            if price:
                active.append([str(price), [list(pair) for pair in plan]])
        return active


def certificate(budget):
    if type(budget) is not int or budget < 3:
        raise ValueError("budget must be an integer of at least three")
    lp = Dictionary(budget)
    while True:
        lp.restore()
        y = lp.solution()
        x = list(accumulate(y))
        violations = [(value, plan) for value, plan in prices(budget, x) if value > 1]
        if not violations:
            break
        for _, plan in violations:
            lp.append(plan)
    value = sum(v*switch(budget-i) for i, v in enumerate(y, 1))
    dual = lp.witness()
    if sum(F(c) for c, _ in dual) != value:
        raise ValueError("primal and dual costs differ")
    return dict(budget=budget, ratio=str(value), increments=list(map(str, y)), dual=dual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budgets", nargs="+", type=int)
    args = parser.parse_args()
    print(json.dumps([certificate(b) for b in args.budgets], indent=2))
