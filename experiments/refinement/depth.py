"""Transfer the original weights to a controlled depth and size extrapolation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from probefork import DepthChallenge
from experiments.merge import write_npz
from experiments.unknown.analyze import csv_content, save
from .tree import build, greedy, require, roster, tied, utilities


def evaluate(k, models, folder, check):
    design = DepthChallenge(k)
    tables = [design.tables(arm) for arm in "AB"]
    cases = [tuple(x | (y << design.names)
                   for x, y in zip(a.columns, b.columns, strict=True)) for a, b in tables]
    grid = build(cases, design.names, design.budget)
    prices = design.prices()
    arms = np.array(list(prices["forced"].values()))
    info = dict(roster=np.array(list(models)), nodes=np.array([len(g.mass) for g in grid]))
    for d in range(1, design.budget+1):
        # The pooled distribution and counts on each root forecast are
        # matched through k purchases. Check this for every shorter pass.
        weights = roster(models)
        choices = greedy(grid, weights, d)
        root = choices[0]
        if d <= k:
            require(np.array_equal(*root), "visible change too early", k, d)
        if d not in (2, k, k+1):
            continue
        for step, m in enumerate(choices):
            info[f"depth_{d}_step_{step}"] = m
        first = (root[:, :, None] >> np.arange(design.width)) & 1
        require(np.all(first.sum(2)), "no starting purchase")
        values = (first*arms[:, None, :]).sum(2)/first.sum(2)
        means, charges, lows, highs = tied(grid, choices)
        require(np.all(lows <= means+1e-8) and np.all(means <= highs+1e-8)
                and np.all(highs <= arms.max(1)[:, None]), "tie envelope")
        if d <= k:
            require(np.all(values.sum(0) <= prices["shared"]+1e-8), "common bound")
        for j, label in enumerate(models):
            policy, _, seed = label.partition("-")
            yield dict(order=k, budget=k+1, depth=d, policy=policy, seed=seed,
                       names=design.names, worlds=prices["worlds"], states=sum(info["nodes"]),
                       shared=prices["shared"], optimum=prices["separate"],
                       mask_a=int(root[0, j]), mask_b=int(root[1, j]),
                       a=means[0, j], b=means[1, j], wins=means[:, j].sum(),
                       continuation=values[:, j].sum(), purchases=charges[:, j].sum(),
                       low=lows[:, j].sum(), high=highs[:, j].sum(),
                       sign_pass=models[label].sign.counterexample(2) is None)
    target = folder/f"depth-{k}.npz"
    require(not check or target.is_file(), "missing decisions")
    write_npz(target, **info)


def run(folder, check=False):
    models = utilities(("plan", "sample", "next"))
    rows = []
    for k in range(2, 6):
        cases = list(evaluate(k, models, folder, check))
        rows.extend(cases)
        print("order", k, "states", cases[0]["states"], flush=True)
        for d in sorted(set(r["depth"] for r in cases)):
            for m in ("plan", "sample", "next", "hand"):
                selection = [r for r in cases if r["depth"] == d and r["policy"] == m]
                value = np.mean([r["wins"] for r in selection])
                print(k, d, m, round(value, 4), "of", cases[0]["optimum"], flush=True)
    save(folder/"depth.csv", csv_content(rows), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.check)
