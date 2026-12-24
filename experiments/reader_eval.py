"""Score neural reports against the evidence acquired by a matched-seed selector."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
from safetensors.torch import load_file
import torch

from probefork.core import Table, Report, indices, verify
from .merge import load, write_npz
from .reader import Reader, assess, LABELS
from .witness import WitnessReader


def first_separator(cols, proposal):
    yes = proposal[...,None] & cols[None, :, None, :]
    different = (yes != 0) & (yes != proposal[..., None])
    return np.where(different.any(-1), different.argmax(-1), -1).astype(np.int8)


def restore(folder, seed):
    name = folder / f"reader-{seed}.safetensors"
    config = json.loads(name.with_suffix(".json").read_text())
    model = WitnessReader() if "certificate" in config else Reader()
    model.load_state_dict(load_file(str(name)), strict=True)
    if "certificate" in config and config["certificate"] != model.certificate():
        raise ValueError("incorrect certificate for witness model")
    if config["seed"] != seed or config["temperature"] <= 0:
        raise ValueError("reader configuration mismatch")
    return model.eval(), config["temperature"]


def predict(d, readers, mode="smol"):
    seeds = list(readers)
    idx = [list(d["names"]).index(f"{mode}:{s}") for s in seeds]
    paths = d["traces"][idx]
    cols, live = d["columns"], d["live"][idx]
    cell = d["cell"][None, ...]
    truth = np.where(live != cell, 2, np.where(np.bitwise_count(cell) == 1, 0, 1))
    all_sets, logits, scales = [], [], []
    for (model, temp), traces in zip(readers.values(), paths, strict=True):
        members, pred = assess(model, cols, traces)
        all_sets.append(members)
        logits.append(pred)
        scales.append(temp)
    proposal, z = np.stack(all_sets), np.stack(logits)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite confidence")
    verdict = z.argmax(-1)
    separator = np.where(verdict == 2, first_separator(cols, proposal), -1)
    accepted = (verdict == truth) & (proposal == live)
    if (accepted & (verdict == 2) & (separator < 0)).any():
        raise AssertionError("missing separator")
    # Compare a deterministic sample of the vectorized grading to the public
    # checker. The checker has access to the transcript, never to the row ID.
    _, p, n, b = paths.shape
    for i, c in enumerate(cols):
        table = Table(n, tuple(map(int, c)))
        for s in range(len(seeds)):
            a = (s, i, (s + i) % n)
            hist = tuple((int(j), table.read(a[-1], int(j))) for j in paths[a] if j >= 0)
            j = int(separator[a])
            report = Report(LABELS[verdict[a]], indices(int(proposal[a])), None if j < 0 else j)
            if verify(table, hist, report, budget=b) != accepted[a]:
                raise ValueError("batch grading disagrees with proof checker")
    return dict(ids=d["ids"], seeds=np.asarray(seeds), logits=z, proposal=proposal,
                temperature=np.asarray(scales), separator=separator,
                truth=truth.astype(np.int8), accepted=accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readers", type=Path)
    parser.add_argument("paths", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--cohorts", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).parent
    spec = json.loads((root / "test.json").read_text())
    run = json.loads((root / "run.json").read_text())
    readers = {s: restore(args.readers, s) for s in (args.seeds or run["seeds"])}
    for name in args.cohorts or spec:
        arms = ["random"] if spec[name]["kind"] == "ordinary" else ["left", "right", "base", "control"]
        for b in run["horizons"]:
            for arm in arms:
                file = f"{name}-{b}-{arm}.npz"
                predictions = predict(load(args.paths / file), readers)
                write_npz(args.out / file, **predictions)
                print(file, "valid", predictions["accepted"].mean(), flush=True)


if __name__ == "__main__":
    main()
