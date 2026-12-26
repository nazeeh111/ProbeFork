"""Reduce all acquisition records, with optimization and instrument uncertainty separated."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from io import StringIO
import json
from math import factorial
from pathlib import Path

import numpy as np

from probefork.profiles import _seven_records

from experiments.binding.data import digest, require
from experiments.merge import load
from .evaluate import CHUNKS, PANELS, cases, data_hashes, reference_names, roster
from .model import MODES, native
from .population import save
from .train import PAIRS, PROTOCOL, SEEDS, STEPS, check_fit, design

FIELDS = ("success", "opening", "purchases", "optimal", "switch", "both", "slot")
PRIMARY = (("next", "shared"), ("next", "mean"), ("next", "eligible"),
           ("next", "opposite"), ("max", "shared"), ("max", "mean"))
SECONDARY = (*((m, "rollout") for m in MODES),
             *((m, f"initial-{native(m)}") for m in MODES), ("partner", "sampled"))
CROSSED = (("next", "mean"), ("max", "mean"), ("next", "rollout"), ("max", "rollout"))


def training(folder):
    require(json.loads((folder / "design.json").read_bytes()) == design(False), "training protocol")
    rows = []
    for seed in SEEDS:
        for mode in MODES:
            rec = check_fit(folder, seed, mode)
            log = load(folder / f"training/{mode}-{seed}.npz")
            rewards = log["reward"]
            require(rewards.shape == (STEPS, 2*PAIRS) and rewards.mean() == rec["mean"]
                    and np.all((0 <= rewards) & (rewards <= 1))
                    and np.isfinite(log["loss"]).all(), "rewards")
            sampled = mode in ("sampled", "partner")
            if sampled:
                own = rewards - log["baseline"][:, None]
                paired = own.reshape(STEPS, PAIRS, 2)[:, :, ::-1].reshape(own.shape)
                require(np.array_equal(log["multiplier"], own if mode == "sampled" else own-.5*paired)
                        and np.array_equal(rewards, rewards.astype(bool))
                        and (log["tests"] >= 0).sum() == rec["measurements"], "sampled credit")
            else:
                require("tests" not in log and rec["measurements"] is None and
                        np.allclose(log["loss"], -rewards.mean(1), atol=1e-15, rtol=0),
                        "expectation credit")
            rows.append(dict(mode=mode, seed=seed, presentations=rewards.size, updates=STEPS,
                             episodes=rewards.size if sampled else 0, tests=rec["measurements"],
                             first32=rewards[:32].mean(), last32=rewards[-32:].mean(),
                             cpu=rec["cpu"], elapsed=rec["wall"], weights=rec["trained"]))
    return rows


def totals(actions, q, n, paired):
    """Per instrument, priority sums. Keep both settings together for paired rates."""
    arms, m = q.shape
    p = factorial(m)
    require(actions.shape == (arms, p, 3) and actions.dtype == np.uint8, "priority records")
    first, wins, purchases = actions.transpose((2, 0, 1))
    require(first.max() < m and purchases.min() >= n and purchases.max() <= 3*n,
            "root or measurement budget")
    best = np.take_along_axis(q, first, axis=1)
    optimal = best == q.max(1)[:, None]
    require((wins <= best).all(), "excess certification")
    values = [wins, best, purchases, optimal]
    divisor = 2 if paired else 1
    out = np.zeros((arms//divisor, len(FIELDS)), dtype=np.int64)
    for i, v in enumerate(values):
        out[:, i] = v.sum(1).reshape(-1, divisor).sum(1)
    if paired:
        # Duplicate these pair indicators to give one common arm denominator.
        switched = first[::2] != first[1::2]
        both = optimal[::2] & optimal[1::2]
        require((~both | switched).all(), "shared optimum on a conflict pair")
        out[:, 4] = 2 * switched.sum(1)
        out[:, 5] = 2 * both.sum(1)
        out[:, 6] = (first == m-1).sum(1).reshape(-1, 2).sum(1)
    return out


def reduce_chunk(chunk, panels, record, actors):
    pop = cases(chunk, panels)
    for k in ("bits", "weights", "ids"):
        require(np.array_equal(record[k], getattr(pop, k)), "different population", k)
    kind = chunk.split("-")[0]
    paired = kind in ("named", "paired")
    arms, n, m = pop.bits.shape
    named = [*actors, *reference_names(chunk)]
    require(record["names"].tolist() == named and record["q"].shape == (arms, m),
            "policy order or oracle")
    values = []
    for label, paths in zip(named, record["actions"], strict=True):
        if label in ("shared", "random", "entropy", "last", "witness") and paired:
            require(np.array_equal(paths[::2, :, 0], paths[1::2, :, 0]), "shared action", label)
        if label in ("changed", "other"):
            require(((paths[..., 0] == m-1) == (label == "changed")).all(), "slot restriction")
        tab = totals(paths, record["q"], n, paired)
        if label in ("changed", "other", "shared", "analytic"):
            require(np.array_equal(tab[:, 0], tab[:, 1]), "continuation", label)
        if label == "analytic":
            require((tab[:, 3] == factorial(m)*(2 if paired else 1)).all(), "suboptimal opening")
        values.append(tab)
    denominator = np.array([n, n, n, 1, 1, 1, 1], np.int64)*factorial(m)*(2 if paired else 1)
    return dict(kind=kind, names=named, ids=pop.ids, weights=pop.weights, data=np.stack(values),
                denom=denominator, paired=paired)


def indices(chunk):
    """Each stratum is an explicit subset. Source order is used in crossed draws."""
    kind, ids = chunk["kind"], chunk["ids"]
    all_rows = np.ones(len(ids), bool)
    yield kind, all_rows
    if kind == "paired":
        rows = _seven_records()
        equal = np.array([rows[i][3] == rows[i][4] for i in ids])
        yield "equal", equal
        yield "different", ~equal
    if not chunk["paired"]:
        yield "single", all_rows
        yield kind+"-mechanism", ids % 2 == 0
        yield kind+"-structure", ids % 2 == 1


def summarize(parts):
    """Use integer sums within a size and exact rationals across sizes."""
    groups = defaultdict(list)
    for part in parts:
        for tag, mask in indices(part):
            if not mask.any():
                continue
            weights = part["weights"][mask]
            data = part["data"][:, mask]
            rows = np.einsum("b,mbk->mk", weights, data)
            groups[tag].append((part["names"], rows, part["denom"], int(weights.sum()),
                                part["paired"]))
    out = {}
    for key, items in groups.items():
        names = items[0][0]
        require(all(item[0] == names for item in items), "changed roster")
        den = sum(x[3] for x in items)
        fields = FIELDS if items[0][4] else FIELDS[:4]
        means = {name: {} for name in names}
        for j, field in enumerate(fields):
            for i, label in enumerate(names):
                means[label][field] = sum(Fraction(int(row[i, j]), int(d[j]))
                                          for _, row, d, _, _ in items)/den
        out[key] = (den, means)
    expected = dict(paired=192, equal=96, different=96, named=1520640,
                    circuit=128, optics=128, single=256)
    for group in ("circuit", "optics"):
        for mode in ("mechanism", "structure"):
            expected[group+"-"+mode] = 64
    require({k: v[0] for k, v in out.items()} == expected, "population weights")
    return out


def label(mode, seed):
    if mode.startswith("initial-"):
        return f"initial:{seed}:{mode.removeprefix('initial-')}"
    return f"{mode}:{seed}:{native(mode)}" if mode in MODES else mode


def difference_row(key, means, a, b, matrix, primary):
    diff = [means[label(a, s)]["success"] - means[label(b, s)]["success"] for s in SEEDS]
    exact = sum(diff)/len(diff)
    values = np.array(list(map(float, diff)))
    edge = .025/len(PRIMARY) if primary else .025
    lower, upper = np.quantile(values[matrix].mean(1), (edge, 1-edge), method="linear")
    return dict(population=key, a=a, b=b, primary=primary, mean=float(exact), exact=str(exact),
                level=1-2*edge, lo=lower, hi=upper, passed=bool(lower > 0) if primary else "",
                positive=int((values > 0).sum()), tied=int((values == 0).sum()),
                negative=int((values < 0).sum()), by_seed=" ".join(map(str, diff)))


def multiplicities(rng, n):
    draws = rng.integers(0, n, size=(20000, n))
    offsets = np.arange(len(draws))[:, None] * n
    return np.bincount((draws + offsets).ravel(), minlength=len(draws)*n).reshape(-1, n)


def crossed(parts, groups):
    rng = np.random.default_rng(240144)
    opt = multiplicities(rng, len(SEEDS))
    draws, values = {}, {}
    for domain in ("circuit", "optics"):
        sections = [x for x in parts if x["kind"] == domain]
        ids = np.concatenate([x["ids"] for x in sections])
        require(np.array_equal(ids, np.arange(128)), "crossed source order")
        earned = np.concatenate([x["data"][:, :, 0] for x in sections], axis=1)
        denominator = int(sections[0]["denom"][0])
        names = sections[0]["names"]
        by_fit = {method: earned[[names.index(label(method, seed)) for seed in SEEDS]]
                  for method in ("next", "mean", "max", "rollout")}
        draws[domain], values[domain] = {}, {}
        for choice in CROSSED:
            a, b = choice
            diff = by_fit[a]-by_fit[b]
            values[domain][choice] = Fraction(int(diff.sum()), denominator * diff.size)
            draws[domain][choice] = np.zeros(len(opt), dtype=np.int64)
        for side in (0, 1):
            counts = multiplicities(rng, 64)
            for a, b in CROSSED:
                change = (by_fit[a]-by_fit[b])[:, side::2]
                draws[domain][a, b] += ((opt @ change) * counts).sum(1)

    out = []
    for key, sources in (("single", ("circuit", "optics")),
                         ("circuit", ("circuit",)), ("optics", ("optics",))):
        means = groups[key][1]
        for a, b in CROSSED:
            exact = sum(values[k][a, b] for k in sources)/len(sources)
            expected = sum(means[label(a, s)]["success"] - means[label(b, s)]["success"]
                           for s in SEEDS)/len(SEEDS)
            require(exact == expected, "crossed mean")
            total = sum(draws[k][a, b] for k in sources)
            scores = total/(len(sources) * 128 * len(SEEDS) * 16 * factorial(7))
            lower, upper = np.quantile(scores, (.025, .975), method="linear")
            out.append(dict(population=key, a=a, b=b, level=.95, mean=float(exact),
                            exact=str(exact), lo=lower, hi=upper))
    return out


def tables(groups):
    detail, pooled, results = [], [], []
    matrix = np.random.default_rng(240143).integers(0, 24, (60000, 24))

    def row(pop, weight, mode, pool, seed, metrics):
        default = mode == "initial" or not pool or native(mode) == pool
        item = dict(population=pop, size=weight, mode=mode, pool=pool, native=default, seed=seed)
        for key in FIELDS:
            val = metrics.get(key)
            item[key] = "" if val is None else float(val)
            item[key+"_exact"] = "" if val is None else str(val)
        return item

    for key, (weight, data) in groups.items():
        catalog = defaultdict(list)
        for code, vals in data.items():
            if ":" in code:
                m, s, kind = code.split(":")
                detail.append(row(key, weight, m, kind, s, vals))
            else:
                m, kind = code, ""
                detail.append(row(key, weight, m, kind, "", vals))
            catalog[m, kind].append(vals)
        for (m, kind), samples in catalog.items():
            require(len(samples) == (len(SEEDS) if kind else 1), "pooled count")
            agg = {k: sum(x[k] for x in samples)/len(samples) for k in samples[0]}
            pooled.append(row(key, weight, m, kind, "", agg))
        if key == "paired":
            results.extend(difference_row(key, data, a, b, matrix, True) for a, b in PRIMARY)
        results.extend(difference_row(key, data, a, b, matrix, False) for a, b in SECONDARY)
    return detail, pooled, results


def analyze(folder, panels=PANELS, check=False):
    fit = training(folder)
    summary = json.loads((folder / "evaluation.json").read_bytes())
    require(summary["design"] == digest(folder / "design.json")
            and summary["protocol"] == PROTOCOL and not summary["pilot"]
            and summary["inputs"] == data_hashes(panels), "evaluation inputs")
    require(set(summary["results"]) == {path for c in CHUNKS for path in
                                        (f"time/{c}.json", f"deploy/{c}.npz")}, "incomplete data")
    for key, recorded in summary["results"].items():
        require(recorded == digest(folder / key), "changed archive", key)
    for name, recorded in summary["weights"].items():
        require(recorded == digest(folder / "fit" / name), "checkpoint changed", name)
    parts = []
    actors = roster(SEEDS)
    for chunk in CHUNKS:
        parts.append(reduce_chunk(chunk, panels, load(folder / f"deploy/{chunk}.npz"), actors))
    out = summarize(parts)
    detail, methods, results = tables(out)
    mixed = crossed(parts, out)
    for key, rows in (("per_seed", detail), ("policies", methods), ("contrasts", results),
                      ("crossed", mixed), ("training", fit)):
        output = StringIO()
        writer = csv.DictWriter(output, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        save(folder / f"tables/{key}.csv", output.getvalue().encode(), check)
    decision = dict(protocol=PROTOCOL, population="paired", resamples=60000,
                    rng=240143, covered=1-.05/len(PRIMARY), crossed_seed=240144,
                    decisions={r["a"]+"-"+r["b"]: r["passed"] for r in results if r["primary"]})
    save(folder / "tables/decision.json",
         (json.dumps(decision, sort_keys=True, indent=2)+"\n").encode(), check)
    for r in methods:
        if r["population"] == "paired" and r["native"]:
            print(r["mode"], r["pool"], *(f"{r[k]:.7f}" for k in FIELDS))
    for row in results:
        if row["primary"]:
            print(*(row[k] for k in ("a", "b", "mean", "lo", "hi", "positive")))
    print(len(fit), "fits", len(detail), "seed rows", decision)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--panels", type=Path, default=PANELS)
    cmd.add_argument("--check", action="store_true")
    args = cmd.parse_args()
    analyze(args.folder, args.panels, args.check)
