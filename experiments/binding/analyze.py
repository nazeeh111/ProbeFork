"""Exact ordered-pair means and paired optimization-seed uncertainty."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction as F
from io import StringIO
import json
from math import factorial
from pathlib import Path

import numpy as np

from experiments.merge import load

from .data import MODES, PROTOCOL, SEEDS, SETS, STEPS, VIEWS, digest, plan, require
from .scoring import BASELINES

FIELDS = ("success", "opening", "purchases", "switch", "both")
GROUPS = {
    "named": (26, 28, 30, 32, 34),
    "heldout": (12, 14, 18, 20),
    "train": (16,),
    "figure": (38,),
    **{str(s): (s,) for s in SETS if s not in (16, 38)},
}
MODELS = ("initial", *MODES)
CONTRASTS = [
    ("joint", "shared"), ("joint", "marginal"), ("joint", "total"),
    ("joint", "initial"), ("partner", "sampled"),
]


def native(fit):
    if fit in BASELINES:
        return ""
    return fit if fit in VIEWS else "joint"


def average(numbers):
    return sum(numbers, F(0))/len(numbers)


def per_size(n, table):
    """Reduce over priorities and arms within each instrument pair before weighting."""
    names = table["names"].tolist()
    planned = [f"{m}:{s}:{v}" for s in SEEDS for m in MODELS for v in VIEWS] + list(BASELINES)
    require(names == planned, "model order")
    actions = table["actions"]
    weights = table["weights"]
    q = table["q"]
    labels = table["ids"]
    sides, m = q.shape
    p = factorial(m)
    mass = int(weights.sum())
    require(len(labels) == len(set(labels.tolist())) == len(weights) == sides//2
            and (weights > 0).all() and table["bits"].shape == (sides, n, m), "support")
    require(actions.shape == (len(names), sides, p, 3) and actions.dtype == np.uint8, "actions")
    max_q = q.max(1)
    require(np.all((q[::2]+q[1::2]).max(1) < max_q[::2]+max_q[1::2]), "common optimum")
    var = np.repeat(weights, 2)
    total = p*mass
    result = {}
    for label, decisions in zip(names, actions, strict=True):
        j, certified, tests = decisions.transpose(2, 0, 1)
        require(j.max() < m and (tests >= n).all() and tests.max() <= 3*n, "charges or actions")
        best = np.take_along_axis(q, j, axis=1)
        require((certified <= best).all(), "illegal continuation", label)
        optimal = best == max_q[:, None]
        both = optimal[::2] & optimal[1::2]
        switched = j[::2] != j[1::2]
        require((~both | switched).all(), "impossible shared choice")
        if label.endswith(":total") or label in ("shared", "random", "witness", "entropy", "last"):
            require(not switched.any(), "inconsistent common openings", label)
        if label == "fixed":
            # Optimal fixed counts agree. Minimum-charge ordering can differ.
            require(np.array_equal(certified[::2], certified[1::2]), "fixed counts")
        if label == "analytic":
            require(both.all() and (certified == best).all(), "analytic consistency")
        if label == "shared":
            require((certified == best).all(), "shared continuation")
        values = {}
        for name, z in zip(FIELDS, (certified, best, tests, switched, both), strict=True):
            aggregate = z.sum(axis=1, dtype=np.int64)
            by_pair = name in ("switch", "both")
            numerator = int(aggregate @ (weights if by_pair else var))
            values[name] = F(numerator, total if by_pair else 2*n*total)
        result[label] = values
    common = result["shared"]["success"]
    for key in names:
        if key.endswith(":total"):
            require(result[key]["opening"] <= common, "Total exceeds shared ceiling")
    return mass, result


def reduce_group(raw, sizes):
    denominator = sum(raw[s][0] for s in sizes)
    first = raw[sizes[0]][1]
    return {k: {field: sum(raw[n][0]*raw[n][1][k][field] for n in sizes) / denominator
                for field in FIELDS} for k in first}


def compress(result):
    """One row per deployment view after averaging over optimization seeds."""
    out = {}
    for fit in MODELS:
        for view in VIEWS:
            out[fit, view] = {
                k: average([result[f"{fit}:{s}:{view}"][k] for s in SEEDS]) for k in FIELDS
            }
    for fit in BASELINES:
        out[fit, ""] = result[fit]
    return out


def summary_row(population, mode, view, seed, fields):
    row = dict(population=population, mode=mode, view=view, native=view == native(mode), seed=seed)
    for name, value in fields.items():
        row[name] = float(value)
        row[name+"_exact"] = str(value)
    return row


def methods(folder):
    meta = json.loads((folder / "evaluation.json").read_bytes())
    require(meta["protocol"] == PROTOCOL and meta["pilot"] is False, "not the full study")
    paths = {f"{d}/{n}.npz" for n in SETS for d in ("deploy", "scores")}
    paths.update(f"time/{n}.json" for n in SETS)
    require(len(meta["weights"]) == 96 and set(meta["results"]) == paths, "incomplete evaluation")
    for name, value in meta["results"].items():
        require(digest(folder / name) == value, "result changed", name)
    for name, value in meta["weights"].items():
        file = folder / "fit" / (name.replace(":", "-")+".npz")
        require(digest(file) == value, "checkpoint changed", name)
    measures, norms = {}, []
    for n in SETS:
        rec = load(folder / f"deploy/{n}.npz")
        measures[n] = per_size(n, rec)
        for view, same in zip(VIEWS, rec["same"], strict=True):
            norms.append(dict(n=n, view=view, pairs=measures[n][0], representatives=len(same),
                              same=int(same.sum()), identical=int(rec["weights"][same].sum())))
        del rec
    require(sum(measures[n][0] for n in GROUPS["named"]) == 1520640
            and sum(measures[n][0] for n in GROUPS["heldout"]) == 195072, "population")
    require(measures[16][0] == 161280 and measures[38][0] == 1, "training or figure")
    return {g: reduce_group(measures, sizes) for g, sizes in GROUPS.items()}, norms


def differences(pop):
    """The four fixed primary comparisons and one descriptive comparison."""
    ix = np.random.default_rng(240327).integers(0, 16, (50000, 16))

    def success(k, s):
        key = k if k in BASELINES else f"{k}:{s}:{native(k)}"
        return pop[key]["success"]

    out = []
    for i, (a, b) in enumerate(CONTRASTS):
        primary = i < 4
        tail = .00625 if primary else .025
        delta = [success(a, s)-success(b, s) for s in SEEDS]
        exact = average(delta)
        per_seed = np.array(list(map(float, delta)))
        lo, hi = np.quantile(per_seed[ix].mean(1), [tail, 1-tail], method="linear")
        out.append(dict(a=a, b=b, primary=primary, mean=float(exact), exact=str(exact),
                        median=float(np.median(per_seed)), level=1-2*tail,
                        lo=float(lo), hi=float(hi), passed=bool(lo > 0) if primary else "",
                        positive=int((per_seed > 0).sum()), tied=int((per_seed == 0).sum()),
                        negative=int((per_seed < 0).sum()), by_seed=" ".join(map(str, delta))))
    return out


def training(folder):
    records = []
    for s in SEEDS:
        stream = digest(folder / f"draws/{s}.npz")
        for mode in MODES:
            spec = f"{mode}-{s}"
            record = json.loads((folder / f"reports/{spec}.json").read_bytes())
            c = record["config"]
            require(c["seed"] == s and c["mode"] == mode and c["steps"] == STEPS
                    and c["pairs"] == 32 and c["protocol"] == PROTOCOL and c["draws"] == stream
                    and record["training"] == digest(folder / f"training/{spec}.npz")
                    and record["fit"] == digest(folder / f"fit/{spec}.npz")
                    and record["initial"] == digest(folder / f"fit/initial-{s}.npz"), "fit", spec)
            trace = load(folder / f"training/{spec}.npz")
            reward = trace["reward"]
            require(reward.shape == (STEPS, 64) and np.isfinite(trace["loss"]).all()
                    and np.isfinite(trace["norm"]).all() and np.all((0 <= reward) & (reward <= 1))
                    and float(reward.mean()) == record["average"], "training rewards")
            if mode in VIEWS:
                require(np.array_equal(trace["loss"], -reward.mean(1)) or np.allclose(
                    trace["loss"], -reward.mean(1), rtol=0, atol=1e-15), "expectation")
                require("tests" not in trace and record["measured"] is None, "exact interaction")
            else:
                require(np.array_equal(reward, reward.astype(bool))
                        and int((trace["tests"] >= 0).sum()) == record["measured"], "sampled")
                own = reward-trace["baseline"][:, None]
                other = own.reshape(STEPS, 32, 2)[:, :, ::-1].reshape(STEPS, 64)
                require(np.array_equal(own if mode == "sampled" else own-0.5*other,
                                       trace["multiplier"]), "credit", spec)
            records.append(dict(mode=mode, seed=s, updates=STEPS, presentations=reward.size,
                                sampled_episodes=reward.size if mode not in VIEWS else 0,
                                purchases=record["measured"] or "", first32=reward[:32].mean(),
                                last32=reward[-32:].mean(), cpu=record["cpu"], elapsed=record["wall"],
                                weights=record["fit"], draws=stream, training=record["training"]))
    return records


def save(path, data, check):
    if not check and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(data)
    require(path.read_bytes() == data, "summary mismatch", path.name)


def run(folder, check=False):
    plan()
    tables = folder / "tables"
    fit = training(folder)
    population, info = methods(folder)
    comparisons = differences(population["named"])
    decision = dict(protocol=PROTOCOL, population="named", draws=50000, rng=240327,
                    level=.9875, positive={r["b"]: r["passed"] for r in comparisons if r["primary"]})
    pooled, seedwise = [], []
    for key, entry in population.items():
        for (mode, view), vals in compress(entry).items():
            pooled.append(summary_row(key, mode, view, "", vals))
        for code, vals in entry.items():
            if code in BASELINES:
                seedwise.append(summary_row(key, code, "", "", vals))
            else:
                mode, seed, view = code.split(":")
                seedwise.append(summary_row(key, mode, view, seed, vals))
    for name, rows in (("policies", pooled), ("per_seed", seedwise), ("contrasts", comparisons),
                       ("training", fit), ("information", info)):
        dest = StringIO()
        writer = csv.DictWriter(dest, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        save(tables / (name+".csv"), dest.getvalue().encode(), check)
    save(tables / "decision.json", (json.dumps(decision, sort_keys=True, indent=2)+"\n").encode(),
         check)
    for r in pooled:
        if r["population"] == "named" and r["native"]:
            print(r["mode"], *(f"{r[k]:.7f}" for k in FIELDS))
    for q in comparisons:
        print(q["a"], q["b"], q["mean"], q["lo"], q["hi"], q["positive"])
    print("checked", len(fit), "fits", len(seedwise), "rows", decision)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.folder, args.check)
