"""Runtime certificate checks, independent of the gradient code."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from probefork import Report, Table, indices, verify

from .study import BATCH, BUDGETS, SEEDS, STEPS, TRAIN, arrays, digest, panels, require


def examine(table, history, mask, choice, horizon):
    """Check a proposed claim directly with the package verifier."""
    if choice < 2:
        report = Report(("identified", "ambiguous")[choice], indices(mask))
    else:
        report = Report("unresolved", indices(mask), choice - 2)
    valid = verify(table, history, report, budget=horizon)
    return int(choice < 2) if valid else -1


def replay_training(folder: Path, seed: int, mode: str, n: int, pairs, *, steps: int):
    path = folder / f"{mode}-{seed}.json"
    report = json.loads(path.read_text())
    raw = path.with_suffix(".npz")
    require(digest(raw) == report["archive"], "changed training data")
    cfg = report["config"]
    require((cfg["seed"], cfg["mode"], cfg["steps"]) == (seed, mode, steps), "run identity")
    records = arrays(raw)
    for key, shape, dt in [
        ("purchase", (steps, 2 * BATCH, 4), np.uint8),
        ("masks", (steps, 2 * BATCH), np.uint16),
        ("claims", (steps, 2 * BATCH), np.uint8),
        ("reward", (steps, 2 * BATCH), np.int8),
        ("systems", (steps, BATCH), np.uint16),
        ("truth", (steps, BATCH), np.uint8),
    ]:
        require(records[key].shape == shape and records[key].dtype == dt, "wrong array type")
    outcomes = Counter()
    for t in range(steps):
        h = BUDGETS[t % 2]
        for i in range(2 * BATCH):
            tab = Table(n, tuple(map(int, pairs[records["systems"][t, i // 2], i % 2])))
            hidden = int(records["truth"][t, i // 2])
            tests = records["purchase"][t, i].tolist()
            seq = tuple((k & 127, k >> 7) for k in tests[:h])
            require(
                tests[h:] == [255] * (4 - h) and len(set(j for j, b in seq)) == h,
                "invalid test padding or duplicate purchase",
            )
            require(all(tab.read(hidden, j) == bit for j, bit in seq), "fabricated outcome")
            mask = int(records["masks"][t, i])
            choice = int(records["claims"][t, i])
            require(0 <= mask < 2**n and 0 <= choice < 2 + tab.m, "out of range report")
            scored = examine(tab, seq, mask, choice, h)
            require(scored == int(records["reward"][t, i]), "invalid training reward")
            outcomes[scored] += 1
    end = report["progress"][-1]
    require(
        outcomes[1] == end["positives"] and outcomes[-1] + end["valid"] == steps * (2 * BATCH),
        "incorrect training summary",
    )
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    n, pairs = panels("matched")
    roster = (107,) if args.pilot else SEEDS
    total = 0
    for seed in roster:
        for mode in TRAIN:
            counts = replay_training(
                args.folder, seed, mode, n, pairs, steps=8 if args.pilot else STEPS
            )
            total += counts.total()
            print(seed, mode, dict(sorted(counts.items())), flush=True)
    print(total, "training reports checked")


if __name__ == "__main__":
    main()
