"""Refit from the training catalog and design alone, committing each completed fit."""

from __future__ import annotations

import argparse
import json
import os
from functools import partial
from pathlib import Path
from platform import python_version
from tempfile import NamedTemporaryFile
from time import process_time

import numpy as np
import torch

from tools.placementfit.__main__ import fingerprint, read, signature
from tools.placementfit.cells import digest, grid, require
from tools.placementfit.fit import draws, fit

from . import METHODS, POOLS, PROTOCOL, ROOT, SEEDS, STEPS, TRAINING
from .inputs import circuits, pools


def publish(path, write):
    """Only link complete files into the inventory. Never replace an existing fit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as f:
        write(f)
        f.flush()
        os.link(f.name, path)


def pin(path, data):
    if path.exists():
        require(json.loads(path.read_bytes()) == data, path, "changed since previous run")
    else:
        raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
        publish(path, lambda f: f.write(raw))


def design(path):
    columns, catalog = circuits(path)
    spec = pools(columns)
    files = (
        "structurefit/__init__.py",
        "structurefit/inputs.py",
        "structurefit/reconstruct.py",
        "unknownfit/circuits.py",
        "unknownfit/__init__.py",
        "placementfit/cells.py",
        "placementfit/fit.py",
        "placementfit/__main__.py",
    )
    metadata = {
        "protocol": PROTOCOL,
        "canonical_training": catalog,
        "inputs": fingerprint(spec),
        "code": {p: digest((ROOT / "tools" / p).read_bytes()) for p in files},
        "python": python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }
    return spec, metadata


def schedule(seed):
    records, batches = draws(seed, STEPS)
    return {k: v for k, v in records.items() if k.startswith("natural_")}, batches["natural"]


def features(source):
    # Intersection uses unsigned 32-bit complements, including name 15 of setting two.
    grids = {k: grid(p.astype(np.uint32), "plan") for k, p in source.items()}
    for level in grids["fixed"].features:
        size, _, repeat = level.numpy().transpose(2, 0, 1)
        require(np.all(size % 2 == 0) and np.all(repeat[size > 0] == 1), "Fixed feature")
    return grids


def record(folder, tag, run, train=None):
    """The record binds the schedule, source, implementation, condition and all array bytes."""
    path = folder / "fits" / f"{tag}.npz"

    def token(arrays):
        return signature([run, tag, fingerprint(arrays)])

    if not path.exists() and train is not None:
        weights, trace = train()
        payload = dict(**weights, **trace)
        stamp = token(payload)
        publish(path, lambda f: np.savez(f, stamp=stamp, **payload))
    arrays = read(path)
    expected = arrays.pop("stamp").item()
    require(expected == token(arrays), tag, "record changed")
    return arrays, expected


def worker(folder, path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source, metadata = design(path)
    pin(folder / "design.json", metadata)
    grids = features(source)
    completed = {}
    for seed in SEEDS:
        arrays, batch = schedule(seed)
        run = signature([metadata, fingerprint(arrays)])
        for mode in METHODS:
            for pool in POOLS:
                tag = f"{mode}-{pool}-{seed}"
                started = process_time()
                _, completed[tag] = record(
                    folder, tag, run, partial(fit, mode, seed, grids[pool], batch)
                )
                print(tag, round(process_time() - started, 3), "CPU seconds", flush=True)
    pin(folder / "complete.json", completed)
    print(len(completed), "verified refits", signature(completed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="fresh or resumable scratch directory")
    parser.add_argument("--train", type=Path, default=TRAINING, help="training JSONL gzip file")
    args = parser.parse_args()
    worker(args.folder, args.train)
