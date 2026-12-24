"""Evaluate and compare the secondary prior/baseline interventions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import panel_archives
from .portable import JointPolicy, deployment
from .replay import audit, library
from .sensitivity import DESIGNS, EXTRAS, GROUPS
from .signals import csv_text
from .study import DEPLOY, SEEDS, archive, arrays, emit, json_text, panels, require
from .tables import bounds, check_trace


def evaluate(root, seed, name, n, systems):
    folder = root / "sensitivity"
    modes = {}
    for label in EXTRAS:
        file = folder / "training" / f"{label}-{seed}.json"
        state = json.loads(file.read_text())
        require(
            (state["config"]["mode"], state["config"]["seed"]) == (label, seed),
            "incompatible stress model",
        )
        modes[label] = deployment(state["weights"])
    emit(folder / "deploy" / f"{seed}.json", json_text(modes))
    policies = {k: JointPolicy(v) for k, v in modes.items()}
    raw = panel_archives(policies, n, systems)
    archive(folder / "evaluation" / f"{name}-{seed}.npz", seed=np.array(seed, np.int64), **raw)


def summarize(root, roster, name, n, systems):
    folder = root / "sensitivity"
    collected = []
    for seed in roster:
        results = []
        for source, methods, positions in (
            (root, DEPLOY, [0, 2]),
            (folder, EXTRAS, list(range(6))),
        ):
            raw = arrays(source / "evaluation" / f"{name}-{seed}.npz")
            scores = check_trace(raw, systems, n, seed, methods=methods)
            results.append({k: r[positions].mean(axis=(2, 3, 4)) for k, r in scores.items()})
        collected.append({k: np.concatenate([r[k] for r in results]) for k in results[0]})
    stacked = {k: np.stack([r[k] for r in collected]) for k in collected[0]}
    rows, means, comparisons = [], [], []
    for i, d in enumerate(DESIGNS):
        for j, g in enumerate(GROUPS):
            base = dict(cohort=name, design=d, policy=g)
            metrics = {k: t[:, 2 * i + j] for k, t in stacked.items()}
            means.append(dict(**base, **{k: float(t.mean()) for k, t in metrics.items()}))
            for s, seed in enumerate(roster):
                rows.append(
                    dict(**base, seed=seed, **{k: float(t[s].mean()) for k, t in metrics.items()})
                )
        for k in ("certified", "available", "valid", "reward", "exact_set", "unsupported"):
            diff = stacked[k][:, 2 * i] - stacked[k][:, 2 * i + 1]
            lo, hi = bounds(diff)
            comparisons.append(
                dict(
                    cohort=name,
                    design=d,
                    metric=k,
                    count_minus_row=float(diff.mean()),
                    lo=lo,
                    hi=hi,
                    positive_seeds=int((diff.mean(1) > 0).sum()),
                    systems=len(systems),
                    seeds=len(roster),
                )
            )
    emit(folder / "rates.csv", csv_text(means))
    emit(folder / "seedwise.csv", csv_text(rows))
    emit(folder / "estimates.csv", csv_text(comparisons))


def run(root, stage, pilot):
    name = "matched" if pilot else "optics"
    n, systems = panels(name)
    roster = [107] if pilot else SEEDS
    if pilot:
        systems = systems[:8]
    if stage == "evaluate":
        for seed in roster:
            evaluate(root, seed, name, n, systems)
            print("completed sensitivity deployments", name, seed, flush=True)
    elif stage == "replay":
        design = library(name)[: len(systems)]
        for seed in roster:
            result = audit(root / "sensitivity", seed, name, design, methods=EXTRAS)
            print(json.dumps(result, sort_keys=True), flush=True)
    elif stage == "tables":
        summarize(root, roster, name, n, systems)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("evaluate", "replay", "tables"))
    p.add_argument("folder", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    run(args.folder, args.stage, args.pilot)
