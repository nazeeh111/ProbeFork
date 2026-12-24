"""Post-design crossed comparisons with three exact or classical references.

This is separate from the two planned contrasts. Both parameterizations
remain paired in every resample. The comparison against a reported
certificate uses an ideal reader for the classical procedure.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import BASES, COHORTS, HERE, SEEDS, SOURCE, get_pins, records, require
from .deployment import METHODS, trial_tokens
from .population import words
from .transitions import classify


def counts(folder, name, n):
    design = np.asarray(
        [
            [words(r["columns"][q]) for q in ("left", "right")]
            for r in records(folder / "data" / f"{name}.jsonl.gz")
        ]
    )
    require(design.shape == (n, 2, 16), "unrecognized study design")
    indices = [METHODS.index(f"{k}-priority") for k in BASES]
    a, c = [], []
    for seed in SEEDS:
        data = trial_tokens(folder / "evaluation" / f"{name}-{seed}.npz", n, seed)[indices]
        outcomes = classify(data, design[None, :, :, None, :])
        a.append((outcomes >= 2).sum((2, 3, 4)).mean(0))
        c.append(((outcomes == 3) | (outcomes == 5)).sum((2, 3, 4)).mean(0))
    return {"available": np.stack(a), "certified": np.stack(c)}


def comparison(folder, name, p):
    values = counts(folder, name, p)
    with (folder / "reference" / f"{name}.csv").open(newline="") as f:
        reference = list(csv.DictReader(f))
    require(len(reference) == 4 * p, "reference roster")
    rng = np.random.default_rng(81281)
    n = len(SEEDS)
    draws = 10000
    seeds = rng.integers(n, size=(draws, n))
    systems = rng.integers(p, size=(draws, p))
    axes = np.arange(draws)[:, None]
    left = np.zeros((draws, n))
    right = np.zeros((draws, p))
    np.add.at(left, (axes, seeds), 1)
    np.add.at(right, (axes, systems), 1)
    result = {}
    for kind in ("fixed", "entropy", "exact"):
        control = np.asarray([int(x[kind]) for x in reference]).reshape(p, 4).sum(1)
        output = {}
        for label, current in values.items():
            effect = (current - control) / 64
            estimates = np.einsum("ij,ij->i", left @ effect, right) / (p * n)
            for i in (0, 9, 990, 9999):
                direct = effect[np.ix_(seeds[i], systems[i])].mean()
                require(abs(estimates[i] - direct) < 1e-15, "incorrect resampling")
            lo, hi = np.quantile(estimates, [0.025, 0.975])
            output[label] = dict(
                priority=current.mean() / 64,
                baseline=control.mean() / 64,
                diff=effect.mean(),
                lo=lo,
                hi=hi,
                positive_seeds=int((effect.mean(1) > 0).sum()),
            )
        result[kind] = output
    return result


def main():
    from .__main__ import matches

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=SOURCE)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    if args.write and args.write.exists():
        parser.error("output already exists")
    get_pins()
    out = {name: comparison(args.folder, name, count) for name, (_, count) in COHORTS.items()}
    if args.write:
        with args.write.open("x") as f:
            json.dump(out, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        target = json.loads((HERE / "classical.json").read_text())
        require(
            matches(json.loads(json.dumps(out, allow_nan=False)), target),
            "changed reference comparison",
        )
        print("Classical comparisons agree")


if __name__ == "__main__":
    main()
