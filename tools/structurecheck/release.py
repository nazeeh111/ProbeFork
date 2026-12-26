"""Check the released files, including fields beyond the original replay schema.

The original solver, populations, decision trees and statistics stay pinned.
This adapter reconstructs three additional arrays from the independent runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import COPIES, HERE, ROOT, digest, equal, fingerprint, require
from .__main__ import (compare_archive, load_models, model_inputs, unique, verify_array,
                       verify_inputs)


def encode(actions, columns):
    """Walk each specimen forward and pack purchases in base eight."""
    n, count, slots = actions.shape
    require(slots == 7 and columns.shape == (n, 2, 7), "wrong tree dimensions")
    cases = np.arange(n)[:, None]
    heads = np.arange(count)[None, :]
    codes = np.zeros((n, count, 32), dtype=np.int16)
    # Chunk by world so the comparison is also suitable for a laptop.
    for world in range(32):
        setting, name = divmod(world, 16)
        node = np.zeros((n, count), dtype=np.int8)
        active = np.ones_like(node, dtype=bool)
        for step in (1, 8, 64):
            col = actions[cases, heads, node]
            require(np.all((-1 <= col) & (col < 7)), "invalid action")
            active &= col != -1
            codes[:, :, world] += np.where(active, col.astype(np.int16)+1, 0)*step
            if step != 64:
                observed = (columns[cases, setting, np.maximum(col, 0)] >> name) & 1
                node = np.where(active, 2*node+1+observed, 0).astype(np.int8)
    return codes


def derive(archive, models):
    actions = archive["actions"]
    forced = archive["forced"].reshape(-1, 7)
    first = actions[:, :, 0]
    require(np.all((first >= 0) & (first < 7)), "missing opening")
    equal(archive["roster"], np.array([m.label for m in models]), "policy order")
    return {
        "weights": np.asarray([m.weights for m in models]),
        "continuation": forced[np.arange(len(first))[:, None], first],
        "record": encode(actions, archive["columns"]),
    }


def compare(study, out, receipt):
    source = out / "audit.json"
    record = json.loads(source.read_bytes(), object_pairs_hook=unique)
    if receipt:
        expected = json.loads(receipt.read_bytes(), object_pairs_hook=unique)
        require(record == expected, "independent audit receipt changed")
    verify_inputs(study, out, record)
    models = load_models(study / "fit")
    require(model_inputs(models) == record["models"], "model inventory drift")
    print("Independent audit", digest(source), flush=True)
    for d in COPIES:
        with (np.load(study / f"deployment/{d}.npz", allow_pickle=False) as actual,
              np.load(out / f"{d}.npz", allow_pickle=False) as replay):
            manifest = record["deployment"][str(d)]["arrays"]
            require(sorted(replay.files) == sorted(manifest), "replay inventory")
            for key in sorted(manifest):
                values = replay[key]
                require(fingerprint({key: values})[key] == manifest[key], "altered replay", key)
                verify_array(key, actual[key], values)
            extra = derive(replay, models)
            require(sorted(actual.files) == sorted([*manifest, *extra]), "release inventory")
            for k, v in extra.items():
                verify_array(k, actual[k], v)
            print("Matched", d, "copies,", len(actual.files), "fields,",
                  replay["spent"].size, "trajectories", flush=True)
    compare_archive(study / "bootstrap.npz", out / "bootstrap.npz", record["bootstrap"]["arrays"])
    print("All five inference fields and interval decisions checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--study", type=Path, default=ROOT / "results/structure")
    parser.add_argument("--receipt", type=Path, default=HERE / "audit.json")
    parser.add_argument("--first", action="store_true", help="compare before publishing a receipt")
    args = parser.parse_args()
    compare(args.study, args.out, None if args.first else args.receipt)
