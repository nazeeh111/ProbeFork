"""Blindly replay the additional optimization intervention and regenerate all rates."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .certify import challenge, counterexample, report_conditions
from .evaluate import checkpoint, panel_archives
from .portable import JointPolicy, deployment
from .referee import replay_training
from .replay import audit, library
from .signals import csv_text
from .study import (
    BATCH,
    BUDGETS,
    DEPLOY,
    EVALUATE,
    HERE,
    LR,
    SEEDS,
    STEPS,
    archive,
    arrays,
    digest,
    emit,
    json_text,
    panels,
    require,
)
from .tables import bounds, check_trace


def audit_training(root):
    n, pairs = panels("matched")
    folder = root / "basis/training"
    summary = []
    for s in SEEDS:
        base = checkpoint(root / "training", s, "count")
        model = checkpoint(folder, s, "basis")
        cfg = model["config"]
        require(
            cfg["design"] == digest(HERE / "BASIS.md")
            and cfg["protocol"] == base["config"]["protocol"]
            and cfg["group"] == "count"
            and cfg["baseline"] == -1
            and tuple(cfg["horizons"]) == BUDGETS
            and cfg["batch"] == BATCH
            and cfg["grad_clip"] == 1
            and cfg["lr"] == LR,
            "basis experiment confounded",
        )
        raw = arrays(folder / f"basis-{s}.npz")
        original = arrays(root / "training" / f"count-{s}.npz")
        hits = np.flatnonzero(raw["reward"].ravel() >= 0)
        start = int(hits[0]) + 1 if len(hits) else None
        stop = STEPS if start is None else 1 + (start - 1) // (BATCH * 2)
        require(
            model["initial"] == base["initial"]
            and start == model["first_valid"] == base["first_valid"]
            and all(np.array_equal(raw[k][:stop], original[k][:stop]) for k in raw)
            and all(np.array_equal(raw[k], original[k]) for k in ("systems", "truth")),
            "changed start or training examples",
        )
        token = sha256()
        completed = 0
        for entry, reference in zip(model["progress"], base["progress"], strict=True):
            for j in range(completed, entry["step"]):
                for key in ("purchase", "claims", "masks", "reward"):
                    token.update(raw[key][j].tobytes())
            completed = entry["step"]
            require(
                token.hexdigest() == entry["trace"]
                and entry["draws"] == reference["draws"]
                and entry["step"] == reference["step"],
                "mismatched training hashes",
            )
            a, b, c, d, e, f, g = entry["coordinates"]
            mapped = [
                a - 3 * b,
                4 * b,
                c - 3 * d,
                4 * d,
                e - 3 * f - 4 * g,
                4 * f,
                8 * g,
            ]
            require(
                np.allclose(
                    mapped, entry["parameters"]["verdict"], rtol=1e-14, atol=1e-14
                ),
                "wrong coordinate map",
            )
        require(completed == STEPS, "truncated training")
        outcomes = replay_training(folder, s, "basis", n, pairs, steps=STEPS)
        weights = model["weights"]
        kind, size = counterexample(weights)
        margins = report_conditions(weights)
        summary.append(
            dict(
                seed=s,
                episodes=outcomes.total(),
                valid=outcomes[0] + outcomes[1],
                positive=outcomes[1],
                first_valid=start,
                all_sizes=int(kind == "none"),
                through_22=int(challenge(weights) is None),
                counterexample=kind,
                size_or_disagreements=size,
                **{k + "_margin": float(v) for k, v in margins.items()},
                cpu_s=model["seconds"]["cpu"],
                wall_s=model["seconds"]["wall"],
            )
        )
        print("Audited training", s, outcomes.total(), "episodes", flush=True)
    emit(root / "basis/certificates.csv", csv_text(summary))


def evaluate(root):
    folder = root / "basis"
    populations = {name: panels(name) for name in EVALUATE}
    for s in SEEDS:
        model = checkpoint(folder / "training", s, "basis")
        stored = deployment(model["weights"])
        emit(folder / f"deploy/{s}.json", json_text(dict(basis=stored)))
        player = JointPolicy(stored)
        for name, (n, systems) in populations.items():
            raw = panel_archives(dict(basis=player), n, systems)
            path = folder / f"evaluation/{name}-{s}.npz"
            archive(path, seed=np.array(s, np.int64), **raw)
            print(s, name, raw["reward"].size, flush=True)


def replay(root):
    libraries = {name: library(name) for name in EVALUATE}
    for s in SEEDS:
        for name, inputs in libraries.items():
            target = audit(root / "basis", s, name, inputs, methods=("basis",))
            print(json.dumps(target, sort_keys=True), flush=True)


def tables(root):
    rates = []
    seedwise = []
    estimates = []
    for name in EVALUATE:
        n, cols = panels(name)
        both = []
        for s in SEEDS:
            current = arrays(root / "basis/evaluation" / f"{name}-{s}.npz")
            reference = arrays(root / "evaluation" / f"{name}-{s}.npz")
            left = check_trace(current, cols, n, s, methods=("basis",))
            right = check_trace(reference, cols, n, s, methods=DEPLOY)
            require(DEPLOY[0] == "count", "changed count index")
            by_system = {
                k: np.stack((left[k][0], right[k][0])).mean((2, 3, 4)) for k in left
            }
            both.append(by_system)
            for i, mode in enumerate(("basis", "count")):
                seedwise.append(
                    dict(
                        cohort=name,
                        policy=mode,
                        seed=s,
                        episodes=len(cols) * n * 4,
                        **{k: float(x[i].mean()) for k, x in by_system.items()},
                    )
                )
        results = {k: np.stack([x[k] for x in both]) for k in both[0]}
        for i, mode in enumerate(("basis", "count")):
            rates.append(
                dict(
                    cohort=name,
                    policy=mode,
                    systems=len(cols),
                    seeds=len(SEEDS),
                    episodes=len(cols) * n * 4 * len(SEEDS),
                    **{k: float(x[:, i].mean()) for k, x in results.items()},
                )
            )
        for k, x in results.items():
            diff = x[:, 0] - x[:, 1]
            lo, hi = bounds(diff)
            estimates.append(
                dict(
                    cohort=name,
                    metric=k,
                    basis_minus_count=float(diff.mean()),
                    lo=lo,
                    hi=hi,
                    positive_seeds=int((diff.mean(-1) > 0).sum()),
                    systems=len(cols),
                    seeds=len(SEEDS),
                )
            )
    for filename, rows in (
        ("rates", rates),
        ("seedwise", seedwise),
        ("estimates", estimates),
    ):
        emit(root / f"basis/{filename}.csv", csv_text(rows))


if __name__ == "__main__":
    tasks = dict(
        training=audit_training, evaluate=evaluate, replay=replay, tables=tables
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=tasks)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    tasks[args.stage](args.folder)
