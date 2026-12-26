"""Eight paired comparisons across seeds and complete optical instruments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.merge import load, write_npz
from experiments.temperature.analyze import frequencies, table
from experiments.temperature.data import save_json
from probefork import Utility
from .data import METHODS, POOLS, PROTOCOL, SEEDS, require, sha

N = 320
WORLD = N*64
RESAMPLES = 20_000
ENDS = (.003125, .996875)
MARGIN = 1/512
CONTRASTS = ("shuffle", "iid", "fixed", "iid_interaction")


def read(folder, receipt, d):
    path = folder/f"deployment/{d}.npz"
    require(sha(path) == receipt["archives"][str(d)], "wrong deployment", d)
    data = load(path)
    expected = [f"{m}-{p}-{s}" for m in METHODS for p in POOLS for s in SEEDS]
    expected += [f"initial-{s}" for s in SEEDS]+["hand", "flat"]
    require(data["roster"].tolist() == expected and
            data["specimen"].shape == (N*2, len(expected), 32), "incomplete deployment")
    require(np.array_equal(data["specimen"], np.bitwise_count(
        (data["live"] & 65535) | (data["live"] >> 16)) == 1), "invalid identity")
    require(np.array_equal(data["spent"], sum(
        ((data["record"] >> (3*i)) & 7) > 0 for i in range(3))), "invalid cost")
    return data


def summarize(data, d):
    prices = data["forced"].max(-1)
    for i, label in enumerate(data["roster"].tolist()):
        tags = label.split("-")
        method = tags[0]
        pool = tags[1] if method in METHODS else ""
        seed = int(tags[-1]) if len(tags) > 1 else ""
        u = Utility(*data["weights"][i].tolist())
        wins, positive = data["specimen"][:, i], data["positive"][:, i]
        opening = data["actions"][:, i, 0].reshape(N, 2)
        possible = data["continuation"][:, i].reshape(N, 2)
        outcomes = wins.sum(-1).reshape(N, 2)
        costs = int(data["spent"][:, i].sum())
        require(np.all(outcomes <= possible) and np.all(possible <= prices), "upper bound")
        yield dict(copies=d, method=method, pool=pool, seed=seed,
                   worlds=wins.size, wins=int(wins.sum()), purchases=costs,
                   systems=N, switches=int((opening[:, 0] != opening[:, 1]).sum()),
                   both_best=int((possible == prices).all(1).sum()),
                   both_optimal=int((outcomes == prices).all(1).sum()),
                   continuation=int(possible.sum()), signed=int(u.sign.counterexample(2*d) is None),
                   false_positive=int((positive & ~wins).sum()),
                   false_negative=int((~positive & wins).sum()),
                   rate=float(wins.mean()), cost=costs/wins.size)


def collapse(rows):
    result = {}
    for row in rows:
        group = row["copies"], row["method"], row["pool"]
        out = result.setdefault(group, dict(copies=group[0], method=group[1], pool=group[2], runs=0))
        out["runs"] += 1
        for name in ("worlds", "wins", "purchases", "systems", "switches", "both_best",
                     "both_optimal", "continuation", "signed", "false_positive", "false_negative"):
            out[name] = out.get(name, 0)+row[name]
    for out in result.values():
        out.update(rate=out["wins"]/out["worlds"], mean_cost=out["purchases"]/out["worlds"],
                   switch_rate=out["switches"]/out["systems"],
                   best_rate=out["both_best"]/out["systems"])
        yield out


def gains(method, name, d, delta):
    require(delta.shape == (N, len(SEEDS), 64), "expected whole instruments")
    totals = delta.sum(-1)
    aggregate = totals.sum(1)
    return dict(method=method, control=name, copies=d, worlds=delta.size,
                gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                gain_units=int(delta.clip(min=0).sum()), loss_units=int(-delta.clip(max=0).sum()),
                pair_seeds=totals.size, better=int((totals > 0).sum()),
                worse=int((totals < 0).sum()), pairs=len(aggregate),
                net_better=int((aggregate > 0).sum()), net_worse=int((aggregate < 0).sum()))


def changes(data):
    counts, effects = [], []
    for method in METHODS:
        differences = []
        for d in (1, 2):
            records = data[d]
            wins = records["specimen"].astype(np.int8)
            roster = records["roster"].tolist()

            def outcomes(pool):
                ix = [roster.index(f"{method}-{pool}-{s}") for s in SEEDS]
                return wins[:, ix].reshape(N, 2, len(SEEDS), 32).transpose(
                    0, 2, 1, 3).reshape(N, len(SEEDS), 64)

            base = outcomes("circuit")
            delta = {}
            for pool in POOLS[1:]:
                delta[pool] = outcomes(pool)-base
                counts.append(gains(method, pool, d, delta[pool]))
            differences.append(delta)
        extra = differences[1]["iid"]-differences[0]["iid"]
        counts.append(gains(method, CONTRASTS[-1], "change", extra))
        effects.append([v.mean(2).T for v in (*differences[0].values(), extra)])
    return counts, np.asarray(effects)


def resample(effects, draws=RESAMPLES):
    rng = np.random.default_rng(261413)
    shape = effects.shape[-2:]
    seed, pair = [rng.integers(0, n, size=(draws, n), dtype=np.int64) for n in shape]
    w, v = frequencies(seed), frequencies(pair)
    results = np.empty((draws, *effects.shape[:2]))
    for i, block in enumerate(effects):
        for j, matrix in enumerate(block):
            results[:, i, j] = ((w @ matrix)*v).sum(1)/(shape[0]*shape[1])
    bounds = np.quantile(results, ENDS, axis=0, method="linear")
    return dict(seeds=seed, pairs=pair, effects=effects, draws=results, endpoints=bounds)


def contrasts(archive):
    for i, method in enumerate(METHODS):
        for j, label in enumerate(CONTRASTS):
            lo, hi = archive["endpoints"][:, i, j].tolist()
            seeds = archive["effects"][i, j].mean(1)
            yield dict(method=method, control=label, difference=float(seeds.mean()),
                       low=lo, high=hi, positive=int((seeds > 0).sum()),
                       negative=int((seeds < 0).sum()), directional=lo > 0 or hi < 0,
                       inside_tolerance=lo > -MARGIN and hi < MARGIN if j < 3 else "")


def exposures(folder):
    for method in METHODS:
        for pool in POOLS:
            for seed in SEEDS:
                key = f"{method}-{pool}-{seed}"
                log = folder/f"reports/{key}.json"
                row = json.loads(log.read_bytes())
                require(row["config"]["protocol"] == PROTOCOL
                        and row["fit"] == sha(folder/f"fit/{key}.npz")
                        and row["training"] == sha(folder/f"training/{key}.npz"),
                        "inconsistent optimizer report", key)
                n = row["config"]["steps"]*row["config"]["batch"]
                yield dict(method=method, pool=pool, seed=seed, presentations=n,
                           sampled_episodes=2*n if method == "sample" else 0,
                           sampled_purchases=row["purchases"], cpu=row["cpu"], elapsed=row["wall"])


def analyze(folder, check=False):
    receipt = json.loads((folder/"evaluation.json").read_bytes())
    require(receipt["protocol"] == PROTOCOL and receipt["fits"] == sha(folder/"fitted.json"),
            "wrong evaluation receipt")
    data = {d: read(folder, receipt, d) for d in (1, 2)}
    for name in ("priority", "ids", "roster", "forced", "columns", "weights"):
        require(np.array_equal(data[1][name], data[2][name]), "unpaired inputs", name)
    runs = [r for d, samples in data.items() for r in summarize(samples, d)]
    totals = list(collapse(runs))
    gain, effects = changes(data)
    archive = resample(effects)
    path = folder/"bootstrap.npz"
    require(not check or path.exists(), "missing bootstrap")
    write_npz(path, **archive)
    comparisons = list(contrasts(archive))
    by_seed = [dict(method=m, control=k, seed=s, difference=float(value))
               for i, m in enumerate(METHODS) for j, k in enumerate(CONTRASTS)
               for s, value in zip(SEEDS, effects[i, j].mean(1), strict=True)]
    tables = dict(per_seed=runs, summary=totals, gains=gain, contrasts=comparisons,
                  effects=by_seed, training=list(exposures(folder)))
    products = {"bootstrap.npz": sha(path)}
    for name, rows in tables.items():
        target = folder/f"tables/{name}.csv"
        table(target, rows, check)
        products[f"tables/{name}.csv"] = sha(target)
    q = data[1]["forced"]
    result = dict(evaluation=sha(folder/"evaluation.json"), analysis=sha(Path(__file__)),
                  products=products, rng=261413, draws=RESAMPLES, endpoints=ENDS, margin=MARGIN,
                  worlds=WORLD, independent=int(q.max(2).sum()), shared=int(q.sum(1).max(1).sum()))
    save_json(folder/"analysis.json", result, check)
    for row in comparisons:
        print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    analyze(args.folder, args.check)
