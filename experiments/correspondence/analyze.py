"""Estimate transfer from aligned and reassigned training credits on the same held-out rows."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments import stats
from experiments.merge import load
from experiments.variance import write
from .data import MODES, SPEC, plan, require
from .evaluate import joint_witnesses
from .train import SEEDS


def measures(success, spent, cell):
    """Return [policy,system] means. Preserve shared truth through both runs."""
    require(success.shape == spent.shape and success.shape[-2:] == (16, 2), "bad episode shape")
    joint = success.all(-1)
    single = np.bitwise_count(cell) == 1
    both = joint.mean(-1)
    independent = success.mean(-2).prod(-1)
    return dict(
        both=both,
        marginal=success.mean((-2, -1)),
        either=success.any(-1).mean(-1),
        identified=(joint & single).mean(-1),
        ambiguous=(joint & ~single).mean(-1),
        independent=independent,
        covariance=both - independent,
        tests=spent.mean((-2, -1)),
    )


def outcomes(folder, cohort, b):
    panels = [load(folder / "paths" / f"{cohort}-{b}-{arm}.npz") for arm in ("left", "right")]
    require(np.array_equal(panels[0]["cell"], panels[1]["cell"]), "different targets")
    require(np.array_equal(panels[0]["names"], panels[1]["names"]), "policy roster mismatch")
    names = list(map(str, panels[0]["names"]))
    cols = np.stack([t["columns"] for t in panels], axis=1)
    ref = joint_witnesses(folder, cohort, b, cols)
    scores = np.stack([t["live"] == t["cell"] for t in panels], axis=-1)
    costs = np.stack([(t["traces"] >= 0).sum(-1) for t in panels], axis=-1)
    for j, key in enumerate(("joint_oracle", "marginal_joint")):
        names.append(key)
        mask = ref["wins"][:, j]
        hit = ((mask[:, None, :] >> np.arange(16)[:, None]) & 1).astype(bool)
        shots = (ref["traces"][:, j] >= 0).sum(-1).transpose(0, 2, 1)
        scores = np.concatenate((scores, hit[None]))
        costs = np.concatenate((costs, shots[None]))
    summary = measures(scores, costs, panels[0]["cell"])
    require((summary["both"] <= summary["both"][-2]).all(), "joint upper bound")
    require((summary["marginal"] <= summary["marginal"][-1]).all(), "individual upper bound")
    require(
        np.array_equal(summary["marginal"][names.index("oracle")], summary["marginal"][-1]),
        "wrong tie resolution",
    )
    require(
        np.array_equal(summary["both"] + summary["either"], 2 * summary["marginal"]),
        "union/intersection equation",
    )
    require(
        np.array_equal(summary["identified"] + summary["ambiguous"], summary["both"]),
        "certificate accounting",
    )
    require(len(names) == len(set(names)), "duplicate policy names")
    return names, summary


def summarize(folder, *, check=False):
    plan()
    tables = defaultdict(list)
    for cohort in SPEC:
        names, x = outcomes(folder, cohort, 3)
        other, y = outcomes(folder, cohort, 4)
        require(names == other, "different roster across budgets")
        groups = stats.groups(names)
        for group in (*MODES, "initial"):
            require(
                [names[i] for i in groups[group]] == [f"{group}:{s}" for s in SEEDS],
                "wrong optimization seed order",
            )
        pooled = {k: (x[k] + y[k]) * 0.5 for k in x}
        for b, stats_by_method in (("3", x), ("4", y), ("both", pooled)):
            label = dict(cohort=cohort, budget=b, systems=SPEC[cohort]["count"])
            for group, ix in groups.items():
                totals = {k: float(v[ix].mean()) for k, v in stats_by_method.items()}
                tables["policies"].append(dict(**label, method=group, replicates=len(ix), **totals))
                for j in ix:
                    tables["seedwise"].append(
                        dict(
                            **label,
                            method=names[j],
                            **{k: float(v[j].mean()) for k, v in stats_by_method.items()},
                        )
                    )
            for control in (
                "shuffled",
                "own",
                "averaged",
                "initial",
                "entropy",
                "rollout",
                "joint_oracle",
            ):
                for metric, values in stats_by_method.items():
                    focus = (
                        cohort == "aperture"
                        and control in ("shuffled", "own")
                        and b == "both"
                        and metric == "both"
                    )
                    delta = values[groups["aligned"]] - values[groups[control]]
                    require(delta.shape == (len(SEEDS), label["systems"]), "wrong resampling unit")
                    conf = stats.interval(delta, level=0.975 if focus else 0.95)
                    z = delta.mean(axis=1)
                    tables["contrasts"].append(
                        dict(
                            **label,
                            policy="aligned",
                            control=control,
                            metric=metric,
                            primary=int(focus),
                            diff=float(delta.mean()),
                            **conf,
                            positive=int((z > 0).sum()),
                            negative=int((z < 0).sum()),
                            by_seed=" ".join(map(str, z)),
                        )
                    )
        for i in range(label["systems"]):
            for b, agg in ((3, x), (4, y)):
                j = agg["both"][-2, i]
                p = agg["both"][-1, i]
                tables["joint"].append(
                    dict(
                        cohort=cohort,
                        index=i,
                        budget=b,
                        optimal_intersection=int(round(16 * j)),
                        individual_best_intersection=int(round(16 * p)),
                        maximum_total=int(round(32 * agg["marginal"][-1, i])),
                        best_total_at_intersection=int(round(32 * agg["marginal"][-2, i])),
                    )
                )
    primary = [r for r in tables["contrasts"] if r["primary"]]
    require(len(primary) == 2, "should have two planned comparisons")
    for k, rows in tables.items():
        path = folder / "tables" / f"{k}.csv"
        if check:
            require(path.is_file(), "missing archived table")
        write(rows, path)
    for r in primary:
        print(r["control"], r["diff"], r["lo"], r["hi"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    summarize(args.folder, check=args.check)
