"""Recount initial and paired successes from raw words and purchased subsets.

This calculation uses neither terminal masks nor the stored class partitions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import require

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(18101, 18117))
LABELS = ("initial", "paired")


def projections(file):
    with np.load(file, allow_pickle=False) as z:
        original = z["original"]
        order = z["perm"]
        names = z["names"].tolist()
        indices = [[names.index(f"{label}:{s}") for s in SEEDS] for label in LABELS]
        tests = z["tests"][:, indices]
        q = z["q"]
    require(np.all((tests >= -1) & (tests < 7)), "invalid archived choice")
    n = len(original)
    cols = np.take_along_axis(original, order[:, None, :], axis=2).transpose(1, 0, 2)
    # Pack each row's seven responses in priority order.
    bits = np.arange(16, dtype=np.uint32)
    responses = ((cols[..., None] >> bits) & 1).astype(np.uint8)
    words = (responses << np.arange(7, dtype=np.uint8)[None, None, :, None]).sum(2, dtype=np.uint8)
    diffs = words[..., None] ^ words[..., None, :]
    size = np.count_nonzero(diffs == 0, axis=-1)
    # Every rival with a different full word must disagree on some purchase.
    purchased = np.bitwise_or.reduce((1 << (tests.astype(np.int16) + 1)) >> 1, axis=-1).astype(
        np.uint8
    )
    rivals = diffs[:, None, None]
    wins = ~(((rivals & purchased[..., None]) == 0) & (rivals != 0)).any(-1)
    first = tests[..., 0, 0]
    require(np.all(tests[..., 0] == first[..., None]) and np.all(first >= 0), "opening")
    ceiling = q[np.arange(2)[:, None, None, None], np.arange(n), first + 1]
    require((ceiling >= wins.sum(-1)).all(), "continuation score")
    return wins, size, ceiling


def count(folder, cohort, budget, rows):
    wins, sizes, after = projections(folder / "deploy" / f"{cohort}-{budget}.npz")
    unit = wins[:, 0].size
    out = {"episodes_per_policy": unit}
    for label, eligible in (
        ("success", sizes > 0),
        ("identified", sizes == 1),
        ("ambiguous", sizes > 1),
    ):
        left, right = (wins[:, j] & eligible[:, None] for j in range(2))
        before, now = int(left.sum()), int(right.sum())
        diff = right.astype(np.int8) - left
        signs = diff.sum(axis=(0, 2, 3))
        for name, total in zip(LABELS, (before, now), strict=True):
            require(total / unit == float(rows[cohort, budget, name][label]), "panel " + label)
        out[label] = {
            "eligible": int(eligible.sum()) * len(SEEDS),
            "initial": before,
            "paired": now,
            "gained": int(np.count_nonzero(diff == 1)),
            "lost": int(np.count_nonzero(diff == -1)),
            "delta_points": 100 * (now - before) / unit,
            "better_seeds": int((signs > 0).sum()),
            "worse_seeds": int((signs < 0).sum()),
        }
    for k in ("eligible", "initial", "paired", "gained", "lost"):
        require(out["success"][k] == out["identified"][k] + out["ambiguous"][k], "decomposition")
    before, now = (int(after[:, i].sum()) for i in range(2))
    for name, total in zip(LABELS, (before, now), strict=True):
        require(total / unit == float(rows[cohort, budget, name]["opening"]), "conditional optimum")
    out["opening_delta_points"] = 100 * (now - before) / unit
    out["remaining_delta_points"] = out["success"]["delta_points"] - out["opening_delta_points"]
    return out


def evidence(folder):
    with (folder / "tables/policies.csv").open(encoding="utf8", newline="") as src:
        rows = {(r["cohort"], r["budget"], r["policy"]): r for r in csv.DictReader(src)}
    return {
        f"{cohort}-{budget}": count(folder, cohort, budget, rows)
        for cohort in ("aperture", "phase", "adder")
        for budget in ("3", "4")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results/incidence")
    args = parser.parse_args()
    print(json.dumps(evidence(args.folder), sort_keys=True, indent=2))
