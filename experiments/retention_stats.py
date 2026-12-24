"""Regenerate retention rates, raw counts, paired differences and loss intervals."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import stats
from .retention import PLAN, COHORTS, load, source_data, verify, require
from .variance import write

SALT = 721013
PRIMARY = ("optics", "repoptics")
MEASURES = (
    "step_gain",
    "safe_gain",
    "step_loss",
    "zero_loss_gain",
    "cost",
    "forced_loss",
    "avoidable_loss",
)


def measures(wins, paths, n):
    def count(mask):
        return np.bitwise_count(mask).astype(np.int32)

    start = wins["base"]
    data = {}
    for tag, mask in wins.items():
        data[tag] = count(mask)
        data[tag + "_added"] = count(mask & ~start)
        data[tag + "_lost"] = count(start & ~mask)
        data[tag + "_any_loss"] = (data[tag + "_lost"] > 0).astype(int)
        if tag in ("base", "step", "safe"):
            data[tag + "_tests"] = (paths[tag] >= 0).sum((2, 3))
        require(
            np.array_equal(data[tag] - data["base"], data[tag + "_added"] - data[tag + "_lost"]),
            "unaccounted transition",
        )
    data.update(
        step_gain=data["step"] - data["base"],
        safe_gain=data["safe"] - data["base"],
        step_loss=data["step_lost"],
        zero_loss_gain=data["keep"] - data["base"],
        cost=data["total"] - data["keep"],
        forced_loss=data["total_lost"],
        avoidable_loss=data["keep"] - data["safe"],
    )
    require(all((data[k] >= 0).all() for k in MEASURES), "negative gain or bound")
    require((data["total"] <= n).all(), "impossible total")
    return data


def collect(folder, cohort):
    budgets = PLAN["horizons"]
    names, ids = None, None
    axes = defaultdict(list)
    for h in budgets:
        for arm in ("left", "right"):
            file = f"{cohort}-{h}-{arm}.npz"
            released, source = source_data(file)
            guard = load(folder / "paths" / file)
            if names is None:
                names = guard["names"]
                ids = guard["ids"]
            require(
                np.array_equal(names, guard["names"]) and np.array_equal(ids, guard["ids"]),
                "system or policy reorder",
            )
            wins, paths = verify(guard, released, source)
            n = released["cell"].shape[-1]
            for metric, v in measures(wins, paths, n).items():
                axes[metric].append(v)
    return n, names, {k: np.stack(v, axis=-1) for k, v in axes.items()}


def summarize(folder):
    outcomes, contrasts, individuals = [], [], []
    for cohort in COHORTS:
        n, names, values = collect(folder, cohort)
        print("checked", cohort, flush=True)
        for policy, idx in stats.groups(names).items():
            if len(idx) > 1:
                require(
                    [int(names[i].split(":")[1]) for i in idx] == PLAN["seeds"],
                    "incomplete model set",
                )
            for horizon, region in (("3", slice(0, 2)), ("4", slice(2, 4)), ("both", slice(4))):
                panel = {k: z[idx, :, region] for k, z in values.items()}
                size = panel["base"].size
                co = dict(cohort=cohort, budget=horizon, policy=policy)
                outcomes.append(
                    dict(
                        **co,
                        runs=len(idx),
                        menus=size,
                        episodes=n * size,
                        **{k: int(x.sum()) for k, x in panel.items()},
                    )
                )
                for j, i in enumerate(idx):
                    runs = panel["base"][j].size
                    individuals.append(
                        dict(
                            **co,
                            model=str(names[i]),
                            menus=runs,
                            episodes=runs * n,
                            **{k: int(x[j].sum()) for k, x in panel.items()},
                        )
                    )
                if policy == "smol":
                    for metric in MEASURES:
                        y = panel[metric].mean(-1) / n
                        lo, hi = np.quantile(
                            stats.bootstrap(y, draws=10000, seed=SALT), [0.025, 0.975]
                        )
                        contrasts.append(
                            dict(
                                **co,
                                metric=metric,
                                value=y.mean(),
                                lo=lo,
                                hi=hi,
                                by_seed=" ".join(map(str, y.mean(1))),
                            )
                        )
    tables = folder / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    write(outcomes, tables / "outcomes.csv")
    write(contrasts, tables / "effects.csv")
    write(individuals, tables / "seedwise.csv")
    for rec in outcomes:
        if rec["cohort"] in PRIMARY and rec["policy"] == "smol" and rec["budget"] == "both":
            print(rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    summarize(p.parse_args().folder)
