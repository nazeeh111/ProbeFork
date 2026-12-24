"""Reconstruct expanded certification and seed intervals with no ProbeFork imports.

Run from a checkout with python tools/netlists/validate_transfer.py.
This second scorer uses purchased masks and direct response histograms.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def score(batch, ambient):
    tests = batch["traces"]
    bit = np.where(tests < 0, 0, 1 << tests.clip(min=0).astype(np.uint32))
    mask = np.bitwise_or.reduce(bit, axis=-1)
    np.testing.assert_array_equal(np.bitwise_count(mask), (tests >= 0).sum(-1))
    bits = (batch["columns"][:, None, :] >> np.arange(16)[None, :, None]) & 1
    panels = (bits << np.arange(7)).sum(-1)
    strata = defaultdict(list)
    for i, key in enumerate(batch["ids"]):
        regime = "pins" if key.endswith("/ordinary") else "parity"
        words = panels[i]
        diff = words[:, None] ^ words
        full = ambient[key]
        selected = mask[:, i, :]
        # Nominal rows must agree on all purchased coordinates.
        ok = (selected[:, :, None] & diff) == 0
        live = ok @ (1 << np.arange(16))
        np.testing.assert_array_equal(live, batch["live"][:, i])
        np.testing.assert_array_equal((diff == 0) @ (1 << np.arange(16)), batch["cell"][i])
        primary = live == batch["cell"][i]
        # One histogram per purchased subset. No zeta transform or planning.
        counts = np.empty((128, 16), np.int32)
        for u in np.unique(selected):
            counts[u] = np.bincount(full & u, minlength=128)[words & u]
        wide = counts[selected, np.arange(16)]
        final = np.bincount(full, minlength=128)[words]
        stable = primary & (ok.sum(-1) == wide)
        resolved = wide == final
        scores = np.stack([primary, resolved, stable, resolved & (wide == 1)], axis=-1).mean(axis=1)
        strata[regime].append(scores)
    return {key: np.mean(values, axis=0) for key, values in strata.items()}


def audit(folder):
    with gzip.open(folder / "expanded.jsonl.gz", "rt") as f:
        ambient = {r["id"]: np.asarray(r["words"], np.uint8) for r in map(json.loads, f)}
    with (folder / "expansion.csv").open() as f:
        summaries = {
            (r["design"], r["regime"], r["budget"], r["policy"]): r for r in csv.DictReader(f)
        }
    aggregate = defaultdict(list)
    fields = ("original", "expanded", "preserved", "unique")
    paths = cells = 0
    for path in sorted(folder.glob("*.npz")):
        name, h = path.stem.rsplit("-", 1)
        with np.load(path, allow_pickle=False) as data:
            batch = {k: data[k] for k in data}
        groups = defaultdict(list)
        for j, label in enumerate(batch["names"]):
            groups[str(label).split(":")[0]].append(j)
        paths += batch["live"].size
        for mode, observed in score(batch, ambient).items():
            for method, idx in groups.items():
                ref = summaries[name, mode, h, method]
                expect = [float(ref[k]) for k in fields]
                np.testing.assert_allclose(observed[idx].mean(axis=0), expect, rtol=0, atol=1e-11)
                cells += len(fields)
            order = sorted(groups["smol"], key=lambda j: int(batch["names"][j].split(":")[1]))
            aggregate[mode].append(observed[order])
    if paths != 3_420_160 or cells != 1920:
        raise ValueError("incomplete raw evidence")
    out = dict(trajectories=paths, checked_cells=cells)
    for mode, values in aggregate.items():
        x = np.mean(values, axis=0)
        rng = np.random.default_rng(81281)
        order = rng.integers(12, size=(10_000, 12))
        intervals = np.quantile(x[order].mean(1), [0.025, 0.975], axis=0)
        out[mode] = {
            k: dict(mean=float(v), lo=float(lower), hi=float(upper))
            for k, v, lower, upper in zip(fields, x.mean(0), *intervals, strict=True)
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).parent / "evidence")
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
