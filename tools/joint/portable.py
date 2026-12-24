"""Pure Python deployment with exact comparisons after rounding exp once.

The agent's public callable accepts only a ProbeFork Observation. It does
not request a compatible set, evidence report or optimal action.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from probefork import Observation, Report, indices

DEPLOYMENTS = {
    "count": "",
    "pattern": "",
    "row": "",
    "frozen": "",
    "blind": "",
    "initial": "",
    "basis": "basis",
    **{
        f"{design}-{method}": "sensitivity"
        for design in ("uniform-moving", "sparse-fixed", "sparse-moving")
        for method in ("count", "row")
    },
}


def clear(values):
    """A common positive scale for a sequence of dyadic floating-point values."""
    fractions = [v.as_integer_ratio() for v in values]
    largest = max(d for _, d in fractions)
    return tuple(n * (largest // d) for n, d in fractions)


def transcript_groups(table, history):
    """Partition all rows by mismatch count. This leaves the selection of groups open."""
    buckets = (table.full,)
    for test, bit in history:
        yes = table.columns[test]
        agree = yes if bit else table.full ^ yes
        disagree = table.full ^ agree
        buckets = tuple(
            (same & agree) | (previous & disagree)
            for same, previous in zip((*buckets, 0), (0, *buckets), strict=True)
        )
    return buckets


def deployment(weights):
    return dict(
        params=weights, heads=[[math.exp(d * t) for d in range(5)] for t in weights["temperatures"]]
    )


class JointPolicy:
    """Greedy 22-parameter policy for budgets up to four noiseless tests."""

    def __init__(self, record, *, blind=False):
        self.blind = blind
        model = record["params"]
        self.heads = tuple(clear(h) for h in record["heads"])
        self.scales = tuple(clear(k) for k in model["scales"])
        self.membership = tuple(model["membership"])
        self.verdict = clear(model["verdict"])
        if (
            len(self.scales) != 4
            or any(len(x) != 2 for x in self.scales)
            or len(self.heads) != 2
            or any(len(x) != 5 or min(x) <= 0 for x in self.heads)
            or len(self.membership) != 5
            or len(self.verdict) != 7
            or not all(math.isfinite(v) for v in self.membership)
        ):
            raise ValueError("incorrect joint deployment")

    @classmethod
    def released(cls, seed=101, mode="count", *, folder=None):
        """Load any archived condition or a corresponding local replication."""
        if type(seed) is not int or type(mode) is not str or mode not in DEPLOYMENTS:
            raise ValueError("expected an integer seed and a supported policy name")
        root = Path(__file__).resolve().parent / "evidence" if folder is None else Path(folder)
        directory = root / DEPLOYMENTS[mode] / "deploy"
        return cls(
            json.loads((directory / f"{seed}.json").read_text())[mode], blind=(mode == "blind")
        )

    def choose(self, table, buckets, used, remaining):
        if self.blind:
            buckets = (table.full,)
        p, q = self.heads
        a, b = self.scales[remaining - 1]
        u = sum(x.bit_count() * p[d] for d, x in enumerate(buckets))
        v = sum(x.bit_count() * q[d] for d, x in enumerate(buckets))
        # Clear both positive denominators. Omit the common factor four.
        alpha, beta = a * v * v, b * u * u
        best = j_best = None
        for j, col in enumerate(table.columns):
            if (used >> j) & 1:
                continue
            x = y = 0
            for d, rows in enumerate(buckets):
                count = (col & rows).bit_count()
                x += count * p[d]
                y += count * q[d]
            score = alpha * x * (u - x) + beta * y * (v - y)
            if best is None or score > best:
                best, j_best = score, j
        if j_best is None:
            raise ValueError("not enough distinct measurements")
        return j_best

    def report(self, table, buckets):
        mask = sum(rows for i, rows in enumerate(buckets) if self.membership[i] >= 0)
        size = mask.bit_count()
        denom = max(1, size)
        a, b, c, d, e, f, g = self.verdict
        values = [a * denom + b, c * denom + d]
        for col in table.columns:
            yes = (mask & col).bit_count()
            values.append((e + g * min(yes, size - yes)) * denom + f)
        return mask, values.index(max(values))

    def __call__(self, obs: Observation) -> int | Report:
        b = obs.remaining + len(obs.history)
        if type(obs) is not Observation or not 1 <= b <= min(obs.table.m, 4):
            raise ValueError("expected 1–4 distinct noiseless tests")
        buckets = transcript_groups(obs.table, obs.history)
        if obs.remaining:
            used = sum(1 << j for j, _ in obs.history)
            return self.choose(obs.table, buckets, used, obs.remaining)
        mask, choice = self.report(obs.table, buckets)
        if choice == 0:
            return Report("identified", indices(mask))
        if choice == 1:
            return Report("ambiguous", indices(mask))
        return Report("unresolved", indices(mask), choice - 2)
