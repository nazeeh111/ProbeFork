"""Weight conditional counts by ordered prefix multiplicity, then resample training seeds."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import argparse

import numpy as np

from experiments.census import write_table
from experiments.merge import load
from probefork import Mixture, MixturePlanner

from .decisions import METRICS, denominators
from .evaluate import design, digest, record
from .graph import BUDGET, CASES, ORDER, PLAN, PREFIX, THRESHOLD, require

RESAMPLES = 50_000
RNG = 689147
CONTROLS = ("smol_init", "smol_standard")
PRESETS = ("oracle", "random", "entropy", "entropy_two", "rollout:entropy")


def policy_seed(key):
    if key in PRESETS:
        return key, None
    method, code = key.rsplit(":", 1)
    return method, int(code)


def detail(names, total, rows, scope, arm):
    for key, counts in zip(names, total, strict=True):
        policy, seed = policy_seed(key)
        rates = {}
        for metric, count in zip(METRICS, counts, strict=True):
            val = count / rows
            if metric == "purchases":
                val += PREFIX
            rates[metric] = float(val)
            rates[metric + "_exact"] = str(val)
        yield dict(boundary=scope, arm=arm, policy=policy, seed=seed, n=rows, **rates)


def tables(folder, cfg):
    data = json.loads((folder / "evaluation.json").read_text())
    require(data["protocol"] == digest(PLAN), "protocol")
    require(set(data["cases"]) == {case.name for case in CASES}, "residual case list")
    labels = load(folder / "scores.npz")["names"].tolist()
    names = [*PRESETS, *labels, *("rollout:" + name for name in labels)]
    require(len(set(names)) == len(names) == 293, "wrong policy count")
    by_menu, per_seed, groups, mass = [], [], defaultdict(list), defaultdict(int)
    for key in ("distance", "union"):
        for arm in ("left", "right", "both"):
            groups[key, arm] = [[Fraction() for _ in METRICS] for _ in names]
    for case in CASES:
        x = load(folder / "graphs" / (case.name + ".npz"))
        ref = data["cases"][case.name]
        require(x["names"].tolist() == names and x["metrics"].tolist() == list(METRICS), "roster")
        n, k = int(x["size"][-1]), case.multiplicity
        require(
            n == ref["rows"] and k == ref["occurrences"]
            and ref["optimal"] == int(x["optimal"][-1]) and ref["charges"] == int(x["cost"][-1])
            and ref["states"] == len(x["h"]), "menu metadata",
        )
        denom = int(x["unit"].item())
        require(denom == denominators(BUDGET)[-1], "tie weighting")
        require(x["totals"].shape == (len(names), 4) and x["totals"].dtype == np.int64, "totals")
        totals = [[Fraction(int(v), denom) for v in row] for row in x["totals"]]
        require(totals[0][:2] == [ref["optimal"], ref["charges"]], "wrong optima")
        for solved, cost, tie, opening in totals:
            require(0 <= solved <= opening <= ref["optimal"] <= n, "above ceiling")
            require(0 <= tie <= cost <= BUDGET * n, "bad charge accounting")
        for row in detail(names, totals, n, case.boundary, case.arm):
            by_menu.append(dict(
                threshold=case.threshold, occurrences=k, **row,
            ))
        for arm in (case.arm, "both"):
            group = case.boundary, arm
            mass[group] += k * n
            for dest, source in zip(groups[group], totals, strict=True):
                for i, v in enumerate(source):
                    dest[i] += k * v

    for (key, arm), totals in groups.items():
        n = mass[key, arm]
        menu = Mixture(ORDER, "left" if arm == "both" else arm, THRESHOLD, key == "union")
        require(n == (2 if arm == "both" else 1) * menu.n, "wrong integrated population")
        if arm != "both":
            require(MixturePlanner(menu).maximum(35) == totals[0][0], "prefix count")
        per_seed.extend(detail(names, totals, n, key, arm))

    means = []
    collect = defaultdict(dict)
    for row in per_seed:
        key = row["boundary"], row["arm"], row["policy"]
        require(row["seed"] not in collect[key], "repeated seed")
        collect[key][row["seed"]] = row
    for (boundary, arm, name), members in collect.items():
        require(list(members) == ([None] if name in PRESETS else cfg["seeds"]), "seed set")
        mean = dict(boundary=boundary, arm=arm, policy=name, models=len(members))
        for k in METRICS:
            v = sum(Fraction(a[k + "_exact"]) for a in members.values()) / len(members)
            mean[k] = float(v)
            mean[k + "_exact"] = str(v)
        means.append(mean)

    return dict(
        regimes=by_menu, per_seed=per_seed, policies=means,
        contrasts=contrasts(collect, cfg["seeds"]),
    )


def contrasts(groups, seeds):
    def success(name, seed):
        return Fraction(groups["distance", "both", name][seed]["solved_exact"])

    draws = np.random.default_rng(RNG).integers(0, len(seeds), (RESAMPLES, len(seeds)))
    output = []
    for name in CONTROLS:
        deltas = [success("smol", s) - success(name, s) for s in seeds]
        x = np.array(list(map(float, deltas)))
        lo, hi = np.quantile(x[draws].mean(axis=1), [0.0125, 0.9875], method="linear")
        value = sum(deltas) / len(seeds)
        output.append(dict(
            boundary="distance", policy="smol", control=name, metric="solved",
            level=0.975, difference=float(value), exact=str(value),
            lo=float(lo), hi=float(hi), positive=bool(lo > 0),
            above=sum(v > 0 for v in deltas), equal=sum(v == 0 for v in deltas),
            below=sum(v < 0 for v in deltas), by_seed=" ".join(map(str, deltas)),
        ))
    return output


def run(folder, check=False):
    cfg = design()
    results = tables(folder, cfg)
    target = folder / "tables"
    if not check:
        target.mkdir(exist_ok=True)
    for name, rows in results.items():
        file = target / (name + ".csv")
        require(not check or file.is_file(), "missing table")
        write_table(rows, file)
        print(name, len(rows), flush=True)
    result = dict(
        protocol=digest(PLAN), seeds=cfg["seeds"], resamples=RESAMPLES, generator=RNG,
        positive_vs={r["control"]: r["positive"] for r in results["contrasts"]},
    )
    record(target / "decision.json", result, check)
    print(result["positive_vs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.check)
