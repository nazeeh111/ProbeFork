"""Verify the numerical report from exact, independently reconstructed tree totals."""

import csv
from fractions import Fraction as Q
import json
from statistics import median

import numpy as np

from . import PROTOCOL, SEEDS, digest, require
from .inference import MODES, VIEWS
from .metrics import FIELDS, across_sizes, average, contrasts
from .run import CLASSICAL, SPLITS

KEYS = ("population", "mode", "view", "native", "seed")


def records(folder, stem, expected):
    with (folder / f"tables/{stem}.csv").open("r", encoding="utf8", newline="") as f:
        data = csv.reader(f)
        header = next(data)
        require(set(header) == set(expected) and len(header) == len(expected), "header", stem)
        for row in data:
            yield dict(zip(header, row, strict=True))


def numbers(folder, stem, collection, pooled):
    keys = tuple("purchases" if k == "tests" else k for k in FIELDS)
    fields = [*KEYS, *keys, *(v + "_exact" for v in keys)]
    missing = {}
    for population, methods in collection.items():
        for k in CLASSICAL:
            missing[population, k, "", "True", ""] = methods[k]
        for mode in MODES:
            for view in VIEWS:
                native = view == (mode if mode in VIEWS else "joint")
                key = population, mode, view, str(native)
                rows = [methods[f"{mode}:{seed}:{view}"] for seed in SEEDS]
                if pooled:
                    missing[(*key, "")] = average(rows, [1] * 16)
                else:
                    for seed, one in zip(SEEDS, rows, strict=True):
                        missing[(*key, str(seed))] = one
    count = len(missing)
    for r in records(folder, stem, fields):
        key = tuple(r[k] for k in KEYS)
        require(key in missing, "unexpected or repeated rate", stem, key)
        values = missing.pop(key)
        for name, ref in zip(keys, FIELDS, strict=True):
            require(r[name + "_exact"] == str(values[ref]), "incorrect ratio", stem, key, name)
            require(float(r[name]) == float(values[ref]), "incorrect rendering", stem, key, name)
    require(not missing, "missing rates", stem)
    return count


def information(folder, header):
    remaining = {}
    for n, item in header["populations"].items():
        for kind, (reps, mass) in item["agree"].items():
            remaining[n, kind] = (item["population"], item["pairs"], reps, mass)
    count = len(remaining)
    fields = ("pairs", "representatives", "same", "identical")
    for row in records(folder, "information", ("n", "view", *fields)):
        key = row["n"], row["view"]
        require(key in remaining, "unexpected agreement", key)
        require(tuple(int(row[k]) for k in fields) == remaining.pop(key), "agreement counts", key)
    require(not remaining, "missing agreement")
    return count


def optimization(folder, header):
    pending = {(mode, seed) for seed in SEEDS for mode in MODES if mode != "initial"}
    count = len(pending)
    fields = (
        "mode",
        "seed",
        "updates",
        "presentations",
        "sampled_episodes",
        "purchases",
        "first32",
        "last32",
        "cpu",
        "elapsed",
        "weights",
        "draws",
        "training",
    )
    interactions = 0
    measured = 0
    for r in records(folder, "training", fields):
        mode, seed = r["mode"], int(r["seed"])
        key = mode, seed
        require(key in pending, "fit roster discrepancy", key)
        pending.remove(key)
        stem = f"{mode}-{seed}"
        path = folder / f"training/{stem}.npz"
        metadata = json.loads((folder / f"reports/{stem}.json").read_bytes())
        require(
            float(r["cpu"]) == metadata["cpu"] > 0 and float(r["elapsed"]) == metadata["wall"] > 0,
            "inconsistent time",
            key,
        )
        require(r["weights"] == header["fits"][f"{mode}:{seed}"], "fit", key)
        require(r["training"] == digest(path) == metadata["training"], "learning record", key)
        require(
            r["draws"] == digest(folder / f"draws/{seed}.npz") == metadata["config"]["draws"],
            "draw record",
            key,
        )
        require(int(r["updates"]) == 512 and int(r["presentations"]) == 32768, "exposure", key)
        with np.load(path, allow_pickle=False) as z:
            sampled = mode in ("sampled", "partner")
            reward = z["reward"]
            require(reward.shape == (512, 64), "reward shape", key)
            require(np.all((0 <= reward) & (reward <= 1)), "reward range", key)
            require(
                float(r["first32"]) == reward[:32].mean()
                and float(r["last32"]) == reward[-32:].mean(),
                "learning endpoints",
                key,
            )
            require(int(r["sampled_episodes"]) == 32768 * int(sampled), "episode accounting", key)
            if not sampled:
                require(not r["purchases"] and "tests" not in z, "analytic episode claim", key)
            else:
                require(np.isin(reward, (0, 1)).all(), "nonbinary payoff", key)
                n = int((z["tests"] >= 0).sum())
                require(int(r["purchases"]) == n, "sampled cost", key)
                interactions += 32768
                measured += n
    require(not pending, "missing training report")
    return {"rows": count, "sampled_episodes": interactions, "sampled_purchases": measured}


def intervals(folder, planned):
    remaining = dict(planned["effects"])
    positive = {}
    fields = (
        "a",
        "b",
        "primary",
        "mean",
        "exact",
        "median",
        "level",
        "lo",
        "hi",
        "passed",
        "positive",
        "tied",
        "negative",
        "by_seed",
    )
    count = len(remaining)
    for r in records(folder, "contrasts", fields):
        key = r["a"] + "-" + r["b"]
        require(key in remaining, "unexpected contrast", key)
        ref = remaining.pop(key)
        delta = list(map(Q, ref["deltas"]))
        primary = key != "partner-sampled"
        require(r["primary"] == str(primary) and r["exact"] == ref["mean"], "estimand", key)
        require(r["by_seed"].split() == ref["deltas"], "per-seed differences", key)
        require(
            int(r["positive"]) == ref["positive"]
            and int(r["negative"]) == ref["negative"]
            and int(r["tied"]) == ref["ties"],
            "direction counts",
            key,
        )
        for label, value in (
            ("median", median(delta)),
            ("mean", Q(ref["mean"])),
            ("level", Q(ref["coverage"])),
            ("lo", Q(ref["low"])),
            ("hi", Q(ref["high"])),
        ):
            require(
                abs(float(r[label]) - float(value)) <= 2e-15,
                "incorrect interval or central estimate",
                key,
                label,
            )
        verdict = Q(ref["low"]) > 0
        require(r["passed"] == (str(verdict) if primary else ""), "directional decision", key)
        if primary:
            positive[r["b"]] = verdict
    require(not remaining, "missing comparison")
    expected = dict(
        protocol=PROTOCOL,
        population="named",
        draws=50000,
        rng=240327,
        level=0.9875,
        positive=positive,
    )
    decision = json.loads((folder / "tables/decision.json").read_bytes())
    require(decision == expected, "decision file")
    return count


def native(rows):
    """Keep independently computed rates alongside the row count checks."""
    result = {k: rows[k] for k in CLASSICAL}
    for mode in MODES:
        view = mode if mode in VIEWS else "joint"
        result[mode] = average([rows[f"{mode}:{s}:{view}"] for s in SEEDS], [1] * len(SEEDS))
    return {k: {field: str(x) for field, x in values.items()} for k, values in result.items()}


def verify(folder, source, header):
    raw = json.loads((source / "rates.json").read_bytes())
    rates = {
        n: {k: {field: Q(v) for field, v in values.items()} for k, values in raw[str(n)].items()}
        for n in SPLITS
    }
    pop = {int(n): x["population"] for n, x in header["populations"].items()}
    report = {str(n): rows for n, rows in rates.items() if n not in (16, 38)}
    report["train"] = rates[16]
    report["figure"] = rates[38]
    report["named"] = across_sizes(rates, pop, (26, 28, 30, 32, 34))
    report["heldout"] = across_sizes(rates, pop, (12, 14, 18, 20))
    plan = contrasts(report["named"])
    require(plan == header["planned"], "inconsistent seed directions")
    return {
        "per_seed": numbers(folder, "per_seed", report, pooled=False),
        "policies": numbers(folder, "policies", report, pooled=True),
        "information": information(folder, header),
        "training": optimization(folder, header),
        "contrasts": intervals(folder, plan),
        "native": {k: native(report[k]) for k in ("named", "heldout")},
    }
