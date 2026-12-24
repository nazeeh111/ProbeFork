"""Independent checks for the sensitivity runs, including the sparse prior law."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from .certify import counterexample
from .sensitivity import DESIGNS, GROUPS
from .signals import csv_text, draws, groups, neutral_predictions
from .study import (
    BATCH,
    BUDGETS,
    DIGESTS,
    HERE,
    LR,
    SEEDS,
    STEPS,
    arrays,
    digest,
    emit,
    panels,
    require,
)


def grade(panel, h, truth, data, index, n):
    encoded = data["purchase"][index]
    actions = encoded[:, :h] & 127
    response = encoded[:, :h] >> 7
    require(
        (np.diff(np.sort(actions.astype(int), axis=-1)) > 0).all()
        and actions.max() < panel.shape[1]
        and (encoded[:, h:] == 255).all(),
        "bad test order",
    )
    raw = ((panel[:, :, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(bool)
    picked = raw[np.arange(len(truth))[:, None], actions]
    actual = picked[np.arange(len(truth)), :, truth]
    require(np.array_equal(response, actual), "measurement is inconsistent with truth")
    mask = (picked == actual[:, :, None]).all(1)
    expected = mask @ (1 << np.arange(n))
    y = data["claims"][index].astype(int)
    require(y.min() >= 0 and y.max() < panel.shape[1] + 2, "invalid verdict code")
    differs = raw != raw[np.arange(len(truth)), :, truth][:, :, None]
    splits = (differs & mask[:, None, :]).any(2)
    any_split = splits.any(1)
    table_size = mask.sum(1)
    correct = np.where(
        any_split,
        (y >= 2) & splits[np.arange(len(y)), np.maximum(0, y - 2)],
        y == (table_size > 1),
    )
    payoff = np.where(
        correct & (expected == data["masks"][index]), (y < 2).astype(int), -1
    )
    require(np.array_equal(payoff, data["reward"][index]), "training reward mismatch")


def audit_seed(root, seed, n, pairs, steps):
    runs = {}
    for design in DESIGNS:
        for g in GROUPS:
            name = f"{design}-{g}"
            parent = design == DESIGNS[0]
            directory = root if parent else root / "sensitivity"
            filename = (g if parent else name) + f"-{seed}"
            path = directory / "training" / f"{filename}.json"
            meta = json.loads(path.read_text())
            data = arrays(path.with_suffix(".npz"))
            require(
                meta["archive"] == digest(path.with_suffix(".npz")),
                "corrupt stress archive",
            )
            cfg = meta["config"]
            require(
                cfg["mode"] == (g if parent else name)
                and cfg["steps"] == steps
                and cfg["seed"] == seed
                and cfg["n"] == n
                and cfg["lr"] == LR
                and cfg["batch"] == BATCH,
                "confounded hyperparameters",
            )
            if parent:
                refit = json.loads(
                    (root / "sensitivity/refit" / f"{filename}.json").read_text()
                )
                require(
                    refit["parameters"] == digest(path)
                    and refit["evidence"] == meta["archive"],
                    "incorrect second-loop replay",
                )
            else:
                require(
                    cfg["input"] == DIGESTS["matched"]
                    and cfg["design"] == digest(HERE / "SENSITIVITY.md")
                    and f"{cfg['prior']}-{cfg['baseline']}-{cfg['group']}" == name,
                    "mislabelled stress condition",
                )
            shape = (steps, BATCH * 2)
            for key, sz, dt in (
                ("purchase", (*shape, 4), np.uint8),
                ("masks", shape, np.uint16),
                ("claims", shape, np.uint8),
                ("reward", shape, np.int8),
            ):
                require(
                    data[key].shape == sz and data[key].dtype == dt,
                    "invalid array encoding",
                )
            runs[name] = dict(
                data=data,
                meta=meta,
                trace=sha256(),
                logs={z["step"]: z for z in meta["progress"]},
                silent=0.0,
                initial_accepted=0.0,
                group=g,
                refit=(refit["seconds"]["cpu"] if parent else 0.0),
            )
    initial = runs["uniform-fixed-count"]["meta"]["initial"]
    for tick, event in enumerate(draws(seed, n, pairs)):
        if tick == steps:
            break
        ix, cols, hidden, noise, coins, labels, common, exposure = event
        h = BUDGETS[tick % len(BUDGETS)]
        history, d, _, legal, gap = neutral_predictions(initial, cols, hidden, noise, n)
        require(gap == 0 or gap > 1e-9, "nonzero gap below tolerance")
        group_count, representative = groups(d)
        for name, test in runs.items():
            meta, data = test["meta"], test["data"]
            grade(cols, h, hidden, data, tick, n)
            for key in ("purchase", "claims", "masks", "reward"):
                test["trace"].update(data[key][tick].tobytes())
            if tick + 1 in test["logs"]:
                log = test["logs"][tick + 1]
                require(
                    log["trace"] == test["trace"].hexdigest()
                    and log["draws"] == exposure
                    and log["base_draws"] == common,
                    "hash mismatch",
                )
            if "-fixed-" not in name:
                continue
            p = 1 / n if name.startswith("sparse") else 0.5
            if test["group"] == "row":
                count = n
                included = (d == 0).sum(1)
                location = coins
            else:
                count = group_count
                included = 1
                location = np.take_along_axis(coins, representative, axis=1)
            accepted = (
                (p**included)
                * ((1 - p) ** (count - included))
                * legal
                / (cols.shape[1] + 2)
            )
            test["silent"] += float(np.log1p(-accepted).sum())
            test["initial_accepted"] += float(accepted.sum())
            if meta["first_valid"] is None or meta["first_valid"] > tick * BATCH * 2:
                proposed = (location >= math.log((1 - p) / p)) @ (1 << np.arange(n))
                require(
                    np.array_equal(history, data["purchase"][tick])
                    and np.array_equal(proposed, data["masks"][tick])
                    and np.array_equal(labels.argmax(1), data["claims"][tick]),
                    "pre-signal trajectory mismatch",
                )
    for name, test in runs.items():
        meta = test["meta"]
        hits = np.flatnonzero(test["data"]["reward"].ravel() >= 0)
        require(
            (int(hits[0]) + 1 if len(hits) else None) == meta["first_valid"],
            "wrong first signal",
        )
        require(
            meta["weights"] == test["logs"][steps]["parameters"],
            "wrong last checkpoint",
        )
        fixed = "-fixed-" in name
        yield dict(
            seed=seed,
            design=name.rsplit("-", 1)[0],
            group=test["group"],
            first_valid=meta["first_valid"],
            valid=len(hits),
            all_sizes=int(counterexample(meta["weights"])[0] == "none"),
            log10_silence=test["silent"] / math.log(10) if fixed else None,
            neutral_valid_expectation=test["initial_accepted"] if fixed else None,
            fit_seconds=meta["seconds"]["cpu"],
            refit_seconds=test["refit"],
        )


def run(folder, pilot=False):
    n, pairs = panels("matched")
    outputs = []
    for seed in [107] if pilot else SEEDS:
        outputs.extend(audit_seed(folder, seed, n, pairs, 8 if pilot else STEPS))
        print("Verified stress training", seed, flush=True)
    emit(folder / "sensitivity/signals.csv", csv_text(outputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.pilot)
