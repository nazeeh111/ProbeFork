"""Test whether full optimizer replay catches self-consistent but false pilot records."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from . import digest, require
from .__main__ import verify
from .population import training
from .records import inventory, load, samples, training_record
from .streams import schedule


def reorder(rec, words, draws):
    """Find a legal alternative of the same length with the same final evidence."""
    traces = rec["tests"]
    for step in range(1, len(traces)-1):
        for i, tests in enumerate(traces[step]):
            if tests[2] < 0:
                continue
            original = tests.copy()
            tests[1:] = original[2:0:-1]
            try:
                samples("sampled", words, draws, rec)
            except ValueError:
                tests[:] = original
                continue
            return {"step_index": step, "trajectory_index": i,
                    "original": original.tolist(), "changed": tests.tolist()}
    raise ValueError("no legal reordering")


def change(folder, scratch, block, key, words, draws, initial, cache):
    """Alter private copies only. Refresh the local file digest after each edit."""
    subdir = scratch / key
    subdir.mkdir()
    shutil.copyfile(folder / "design.json", subdir / "design.json")
    for p in ("training", "reports", "draws", "fit"):
        shutil.copytree(folder / p, subdir / p)
    path = subdir / block / "sampled-233.npz"
    report = subdir / "reports/sampled-233.json"
    obj = load(path)
    info = json.loads(report.read_bytes())
    require(info[block] == digest(path), "pilot source drift")
    evidence = {}
    if key == "tests":
        evidence = reorder(obj, words, draws)
    elif key == "gradient_7":
        obj[key] = obj[key][::-1].copy()
    elif key == "cell.weight":
        obj[key][1, 1] = np.nextafter(obj[key][1, 1], np.inf)
    else:
        raise ValueError(key)
    np.savez(path, **obj)
    require(digest(path) != info[block], "pilot edit")
    info[block] = digest(path)
    report.write_text(json.dumps(info, sort_keys=True, indent=2)+"\n", encoding="utf8")
    # Headline numbers, local metadata, rewards, legality, baseline and norms still pass.
    training_record(subdir, 233, "sampled", words, draws, initial)
    try:
        verify(subdir, pilot=True, cache=cache)
    except ValueError as error:
        require(error.args == (f"sampled-233 {block}", key, "different array"),
                "unexpected failure", error)
        return {"rejected_field": key, **evidence}
    raise ValueError("accepted forged pilot record", key)


def run(folder, scratch):
    inventory(folder, (233,), 8)
    weights, words = training()
    draws = schedule(233, weights, 8)
    initial = load(folder / "fit/initial-233.npz")
    require(not scratch.exists(), "choose a fresh directory to keep the test archives")
    require(not scratch.resolve().is_relative_to(folder.resolve()), "separate the outputs")
    scratch.mkdir(parents=True)
    cache = scratch / "reconstructed"
    verify(folder, pilot=True, cache=cache)
    damaged = []
    for key in ("tests", "gradient_7", "cell.weight"):
        block = "fit" if key == "cell.weight" else "training"
        damaged.append(change(folder, scratch, block, key, words, draws, initial, cache))
    return damaged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path, help="directory produced by the excluded pilot")
    parser.add_argument("scratch", type=Path, help="new directory to retain damaged copies")
    args = parser.parse_args()
    result = run(args.pilot, args.scratch)
    require(result == json.loads(Path(__file__).with_suffix(".json").read_bytes()),
            "changed pilot control")
    print(json.dumps(result, indent=2, sort_keys=True))
