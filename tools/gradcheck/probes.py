"""Non-destructive negative controls for the derivative audits.

Perturb only in-memory copies. The expected path through each checker is
made explicit. A run is invalid if it missed a perturbation or rejected
the unmodified inputs.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import verify_neural as vn, verify_variance as vv
from .exact import check

ROOT = Path(__file__).resolve().parents[2]


def rejects(function, target):
    try:
        function()
    except ValueError as error:
        if target not in str(error):
            raise
        return target
    raise AssertionError("Missed a negative control. Expected " + target)


def menu_probes(folder):
    vn.reference.load_numeric()
    with np.load(folder / "geometry.npz", allow_pickle=False) as f:
        data = dict(f)
    clean = vn.geometry(data)
    result = {}
    for name, field, expected in (
        ("row_labels", "truth", "unaligned menu"),
        ("feature", "features", "transformed feature mismatch"),
        ("missing_leaf", "paths", "history coverage"),
        ("wrong_action", "choices", "transformed feature mismatch"),
    ):
        copy = data[field].copy()
        if name == "row_labels":
            copy[2, :2] = copy[2, :2][::-1]
        elif name == "feature":
            copy[0, -1] += 0.01
        elif name == "missing_leaf":
            copy[0] = copy[1]
        else:
            copy[0, 1] = 1
        changed = {**data, field: copy}
        result[name] = rejects(lambda: vn.geometry(changed), expected)
    return dict(checked=clean, rejected=result)


def encoded(source):
    bio = BytesIO()
    np.savez(bio, **source)
    bio.seek(0)
    return bio


def variance_probes(folder, replay):
    def source(family, seed):
        path = folder / "draws" / f"{family}-{seed}-3.npz"
        return vv.read_panel(path, family, seed, 3)

    base = source("smol", 101)
    name = replay / "smol-101-3.npz"
    vv.compare(base, name)
    modified = {}
    # These two changes would not affect the reported means.
    for field in ("pilot", "traces"):
        permuted = np.roll(base[field], 1)
        local = {**base, field: permuted}
        record = vv.read_panel(encoded(local), "smol", 101, 3)
        modified[field] = rejects(lambda: vv.compare(record, name), "replay mismatch " + field)
    # Replace every stochastic draw with another valid model's record.
    swapped = source("smol_init", 113)
    swapped["policy"] = np.array("smol_init:101")
    candidate = vv.read_panel(encoded(swapped), "smol_init", 101, 3)
    other_path = replay / "smol_init-101-3.npz"
    vv.compare(source("smol_init", 101), other_path)
    modified["relabel"] = rejects(
        lambda: vv.compare(candidate, other_path), "replay mismatch traces"
    )
    # Swapping the two Gram controls can be locally plausible. Vary one
    # block and preserve every reported norm. Find a passing block first.
    count = 0
    for j in range(64):
        changed = base["gram"].copy()
        changed[j] = changed[j][[0, 2, 1]][:, [0, 2, 1]]
        try:
            checked = vv.read_panel(encoded({**base, "gram": changed}), "smol", 101, 3)
        except ValueError:
            continue
        count += 1
        modified["swapped_controls"] = rejects(
            lambda: vv.compare(checked, name), "replay tolerance"
        )
        break
    check(count == 1, "no locally plausible Gram swap")
    # A reciprocal product can never represent an odd number of ordered
    # joint successes. Keep the perturbation otherwise feasible.
    scores = base["metrics"].copy()
    good = False
    for j in range(len(scores)):
        r, b, ab = scores[j, 0], float(base["baseline"]), scores[j, 2]
        joint = int(round(96 * (ab + 2 * b * r - b * b)))
        if joint + 1 < 96 * r:
            scores[j, 2] += 1 / 96
            good = True
            break
    check(good, "no interior Bernoulli product")
    altered = encoded({**base, "metrics": scores})
    modified["odd_product"] = rejects(
        lambda: vv.read_panel(altered, "smol", 101, 3), "asymmetric reciprocal overlap"
    )
    return dict(checked=["smol-101-3", "smol_init-101-3"], rejected=modified)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("--quartet", type=Path, default=ROOT / "results/quartet")
    p.add_argument("--variance", type=Path, default=ROOT / "results/variance")
    args = p.parse_args()
    print(
        json.dumps(
            dict(
                neural=menu_probes(args.quartet),
                variance=variance_probes(args.variance, args.replay),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
