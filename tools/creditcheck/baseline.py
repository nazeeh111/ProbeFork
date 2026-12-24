"""Check the partner-baseline variance reversal by exact enumeration.

The calculation conditions on two fixed instruments and their common true
row. The only stochastic decision is the third measurement. No claim
about the empirical adjuster or learned-model performance follows.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
import json

from .common import require
from .paired import pair


def case(q=Fraction(1, 4)):
    require(isinstance(q, Fraction) and 0 < q < 1, "use a rational probability in (0,1)")
    a, b, _, _ = pair(3, True)
    n = len(a)
    row = n // 2 + 1
    grades = []
    # Tests y0 and y1 give 1,0. The agent can then take the tag (a
    # redundant measurement on this cell) or y2 (a perfect split).
    for words in (a, b):
        outcomes = []
        for test in (1, 4):
            chosen = (1 << 2) | (1 << 3) | (1 << test)
            live = [w for w in words if not (w ^ words[row]) & chosen]
            conclusive = int(len(set(live)) == 1)
            outcomes.append(conclusive)
            require(len(live) == 2 - conclusive, "unexpected terminal cell")
        require(outcomes == [0, 1], "unexpected evidence")
        grades.append(outcomes)

    def expectation(fn):
        total = Fraction()
        for i, j in product((0, 1), repeat=2):
            mass = (q if i else 1 - q) * (q if j else 1 - q)
            z, w = i - q, j - q
            first, second = (grades[0][i], grades[1][j])
            x = (first + Fraction(first + 1, 2 * n)) * z
            y = (second + Fraction(second + 1, 2 * n)) * w
            total += mass * fn(x, y, second * z, first * w)
        return total

    def score(t, joint=True):
        def outcome(x, y, u, v):
            return x - t * u + (y - t * v if joint else 0)

        mean = expectation(outcome)
        second = expectation(lambda *args: outcome(*args) ** 2)
        return mean, second - mean**2

    alignment = expectation(lambda x, y, u, v: (x + y) * (u + v))
    baseline_power = expectation(lambda x, y, u, v: (u + v) ** 2)
    require(baseline_power > 0, "degenerate baseline")
    opt = alignment / baseline_power
    single = [score(t, False) for t in (0, 1)]
    coupled = [score(t) for t in (0, 1, opt)]
    require(single[0][0] == single[1][0], "changed single expectation")
    require(len({r for r, _ in coupled}) == 1, "changed joint expectation")
    delta = single[1][1] - single[0][1]
    joint = coupled[1][1] - coupled[0][1]
    eps = Fraction(1, 2 * n)
    scale = q * q * (1 - q)
    require(delta == scale * (1 - 2 * eps - 2 * (1 + eps) * (1 - q)), "marginal variance")
    require(
        joint == baseline_power - 2 * alignment == 2 * scale * ((1 + 2 * eps) * q - 4 * eps),
        "coupled variance",
    )
    require(joint - 2 * delta == 2 * (q * (1 - q)) ** 2, "omitted covariance")
    require(
        coupled[2][1] == coupled[0][1] - alignment * alignment / baseline_power, "optimal scalar"
    )
    return dict(
        q=str(q),
        marginal_change=str(delta),
        joint_change=str(joint),
        common_mean=str(coupled[0][0]),
        optimal_multiplier=str(opt),
        priority_variance=str(coupled[0][1]),
        paired_variance=str(coupled[1][1]),
        minimum_variance=str(coupled[2][1]),
    )


def run():
    result = case()
    require(
        result["marginal_change"] == "-117/4096" and result["joint_change"] == "27/2048",
        "expected variance reversal",
    )
    for q in [*(Fraction(i, 32) for i in range(1, 32)), Fraction(2, 17), Fraction(6, 11)]:
        value = case(q)
        require((Fraction(value["joint_change"]) < 0) == (q < Fraction(2, 17)), "joint sign")
        require((Fraction(value["marginal_change"]) < 0) == (q < Fraction(6, 11)), "marginal sign")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
