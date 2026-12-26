"""Six paired comparisons with a common crossed bootstrap over seeds and systems."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.merge import load, write_npz
from experiments.structure.analyze import collapse, gains, summarize
from experiments.structure.data import METHODS, SEEDS
from experiments.temperature.analyze import frequencies, table
from experiments.temperature.data import save_json
from .data import DESIGN, SIZE, SOURCE, plan, require, sha
from .evaluate import sources

DRAWS, SEED = 20_000, 261422
QUANTILES = (1/240, 239/240)
CONTROLS = ("fixed", "circuit", "projected")
MARGIN = 1/512


def validate(data):
    labels = [f"{m}-{kind}" for m in METHODS for kind in ("fixed", "extended", "circuit")]
    labels += ["initial", "projected"]
    roster = [f"{tag}-{seed}" for tag in labels for seed in SEEDS]+["hand", "flat"]
    require(roster == data["roster"].tolist() and
            data["specimen"].shape == (2*SIZE, len(roster), 32), "incomplete deployment")
    live = data["live"]
    require(np.all((live >> np.arange(32)) & 1), "truth missing")
    require(np.array_equal(np.bitwise_count((live & 65535) | (live >> 16)) == 1,
                           data["specimen"]), "incorrect grading")
    require(np.array_equal(data["spent"], sum(((data["record"] >> shift) & 7) > 0
                                                for shift in (0, 3, 6))), "costs")


def changes(data):
    labels = data["roster"].tolist()

    def score(prefix):
        keys = [labels.index(f"{prefix}-{s}") for s in SEEDS]
        return data["specimen"][:, keys].astype(np.int8).reshape(
            SIZE, 2, len(keys), 32).transpose(0, 2, 1, 3).reshape(SIZE, len(keys), 64)

    comparisons, hist = [], []
    for m in METHODS:
        treatment = score(m+"-extended")
        block = []
        for c in CONTROLS:
            control = score(c if c == "projected" else f"{m}-{c}")
            difference = treatment-control
            hist.append(gains(m, c, 1, difference))
            block.append(difference.mean(-1).T)
        comparisons.append(block)
    return np.array(comparisons), hist


def bootstrap(effects, count=DRAWS):
    require(effects.ndim == 4 and effects.shape[:2] == (2, 3), "six contrasts")
    rng = np.random.default_rng(SEED)
    s, p = effects.shape[-2:]
    seeds = rng.integers(s, size=(count, s), dtype=np.int64)
    pairs = rng.integers(p, size=(count, p), dtype=np.int64)
    u, v = frequencies(seeds), frequencies(pairs)
    draws = np.empty((count, 2, 3))
    for i, j in np.ndindex(2, 3):
        draws[:, i, j] = ((u @ effects[i, j])*v).sum(1)/(s*p)
    return dict(seeds=seeds, pairs=pairs, effects=effects, draws=draws,
                endpoints=np.quantile(draws, QUANTILES, axis=0, method="linear"))


def results(archive):
    per_seed, contrasts = [], []
    for i, m in enumerate(METHODS):
        for j, c in enumerate(CONTROLS):
            values = archive["effects"][i, j].mean(1)
            lo, hi = map(float, archive["endpoints"][:, i, j])
            for seed, value in zip(SEEDS, values, strict=True):
                per_seed.append(dict(method=m, control=c, seed=seed, difference=float(value)))
            contrasts.append(dict(method=m, control=c, difference=float(values.mean()), low=lo,
                                  high=hi, positive=int((values > 0).sum()),
                                  negative=int((values < 0).sum()),
                                  inside_tolerance=(-MARGIN < lo and hi < MARGIN)
                                  if c == "circuit" else ""))
    return per_seed, contrasts


def analyze(folder, check=False):
    plan()
    receipt = json.loads((folder/"evaluation.json").read_bytes())
    path = folder/"deployment.npz"
    require(receipt["protocol"] == DESIGN and receipt["programs"] == sources()
            and receipt["archive"] == sha(path) and receipt["fits"] == sha(SOURCE/"fitted.json")
            and receipt["invariance"] == sha(folder/"tables/invariance.csv")
            and receipt["catalog"] == sha(folder/"data/receipt.json"), "deployment integrity")
    data = load(path)
    validate(data)
    runs = list(summarize(data, 1))
    effects, gains_by_method = changes(data)
    archive = bootstrap(effects)
    resamples = folder/"bootstrap.npz"
    require(not check or resamples.is_file(), "missing bootstrap")
    write_npz(resamples, **archive)
    per_seed, contrasts = results(archive)
    tables = dict(per_seed=runs, summary=list(collapse(runs)), gains=gains_by_method,
                  effects=per_seed, contrasts=contrasts)
    files = {"bootstrap.npz": sha(resamples)}
    for key, entries in tables.items():
        name = f"tables/{key}.csv"
        table(folder/name, entries, check)
        files[name] = sha(folder/name)
    q = data["forced"]
    info = dict(protocol=DESIGN, code=sha(Path(__file__)), files=files, trials=SIZE*64,
                evaluation=sha(folder/"evaluation.json"), seed=SEED, draws=DRAWS,
                endpoints=QUANTILES, margin=MARGIN, shared=int(q.sum(1).max(1).sum()),
                optimal=int(q.max(2).sum()))
    save_json(folder/"analysis.json", info, check)
    for item in contrasts:
        print(item)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    analyze(args.folder, args.check)
