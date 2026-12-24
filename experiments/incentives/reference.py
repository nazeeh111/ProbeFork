"""Two implementations of the reference policies on the two new populations."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from probefork import Table, Oracle
from probefork.policies import Planner
from tools import replicate
from tools.joint.signals import csv_text
from tools.joint.study import BUDGETS, emit, require
from .data import SPEC, load


def scores(t, h):
    """Count every truth once. In an entropy tie use the lowest test index."""
    oracle = Oracle(t)
    exact = oracle.value(h).solved
    fixed = oracle.fixed(h)[0]
    agent = Planner(t, "entropy", h)
    words = t.rows()
    other = replicate.Planner(["".join(map(str, row)) for row in words])
    require(exact == other.best(other.all, h)[0], "adaptive count")
    require(fixed == other.fixed(h)["fixed_count"], "fixed count")

    def visit(group, b):
        live = sum(1 << i for i in group)
        if b == 0 or len({words[i] for i in group}) == 1:
            return len(group) if len({words[i] for i in group}) == 1 else 0
        chosen = agent.choose(live, b)
        balance = [abs(sum(2 * words[i][j] - 1 for i in group)) for j in range(t.m)]
        require(chosen == balance.index(min(balance)), "entropy tie rule")
        left = tuple(i for i in group if not words[i][chosen])
        right = tuple(i for i in group if words[i][chosen])
        return visit(left, b - 1) + visit(right, b - 1)

    entropy = visit(range(t.n), h)
    require(max(fixed, entropy) <= exact <= t.n, "invalid bound")
    return dict(fixed=fixed, entropy=entropy, exact=exact)


def run(folder):
    for cohort in SPEC:
        n, systems = load(folder, cohort)
        results = []
        total = Counter()
        for i, system in enumerate(systems):
            for arm, c in zip(("left", "right"), system, strict=True):
                t = Table(n, tuple(map(int, c)))
                for b in BUDGETS:
                    values = scores(t, b)
                    total.update(values)
                    results.append(dict(system=i, arm=arm, budget=b, n=n, **values))
        emit(folder / f"reference/{cohort}.csv", csv_text(results))
        print(cohort, len(results) * n, dict(total), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
