"""Price a second tie rule for the known common-opening optimum.

The original experiment takes the first maximizing action by the
per-instrument permutation, then minimizes cost at optimal continuation.
This additional check minimizes the combined cost at the opening as well.
"""

import argparse
from pathlib import Path

import numpy as np

from probefork import Table, UnknownOracle
from .tree import STUDY, require
from experiments.unknown.analyze import csv_content, save


def evaluate(key, path):
    with np.load(path, allow_pickle=False) as f:
        ids = f["ids"].tolist()
        index = f["roster"].tolist().index("shared")
        forced, order, cases = f["forced"], f["priority"], f["columns"]
        opened, cost = f["actions"][index, :, 0], f["spent"][index].sum(1)
        outcome = f["specimen"][index].sum(1)
    for i, label in enumerate(ids):
        arms = [tuple(Table(16, tuple(map(int, row))) for row in c) for c in cases[2*i:2*i+2]]
        prices = [UnknownOracle(group, target="specimen").q(3) for group in arms]
        require([[x.solved for x in q] for q in prices] == forced[i].tolist(),
                "opening prices", label)
        q = [a+b for a, b in zip(*prices, strict=True)]
        priority = order[2*i].tolist()
        actual = max(priority, key=lambda j: q[j].solved)
        cheapest = max(priority, key=q.__getitem__)
        require(actual == opened[2*i] == opened[2*i+1], "opening", label)
        require(q[actual].solved == q[cheapest].solved == outcome[2*i]+outcome[2*i+1],
                "outcome", label)
        require(-q[actual].neg_cost == cost[2*i]+cost[2*i+1], "expense", label)
        yield dict(cohort=key, id=label, actual=actual, cheapest=cheapest,
                   wins=q[actual].solved, cost=-q[actual].neg_cost,
                   minimum_cost=-q[cheapest].neg_cost)


def run(folder, check):
    output = []
    for key in ("aperture", "phase", "homometry", "rewire", "adder"):
        rows = list(evaluate(key, STUDY/f"deployment/{key}.npz"))
        print(key, len(rows), sum(r["actual"] != r["cheapest"] for r in rows),
              [sum(r[k] for r in rows) for k in ("wins", "cost", "minimum_cost")], flush=True)
        output.extend(rows)
    save(folder/"shared-costs.csv", csv_content(output), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    run(opts.folder, opts.check)
