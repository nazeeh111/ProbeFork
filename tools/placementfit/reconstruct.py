"""Train locally using only the two training archives and the fixed design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch

from .cells import PLAN, ROOT, digest, grid, require, training
from .fit import MODES, SEEDS, draws, fit


def store(path, fields):
    """The scratch files never update an existing fit or a published result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **fields)


def worker(folder, seeds):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(digest((ROOT/"experiments/placement/PROTOCOL.md").read_bytes()) == PLAN, "plan")
    require(seeds and len(set(seeds)) == len(seeds), "seed request")
    pilot = seeds == [619]
    require(pilot or set(seeds) <= set(SEEDS), "seed not in plan")
    pool = training(False, pilot)
    grids = {k: grid(pool, k) for k in ("plan", "masked", "assisted", "net")}
    grids["paired"] = grid(training(True, pilot), "plan")
    for seed in seeds:
        arrays, schedules = draws(seed, 8 if pilot else 384)
        store(folder/f"draws/{seed}.npz", arrays)
        for mode in MODES:
            group = mode.removesuffix("_rl")
            if group in ("apart", "together"):
                key = "paired"
            else:
                group = "natural"
                key = mode if mode in grids else "plan"
            started = process_time()
            weights, trace = fit(mode, seed, grids[key], schedules[group])
            tag = f"{mode}-{seed}"
            store(folder/f"fit/{tag}.npz", weights)
            store(folder/f"training/{tag}.npz", trace)
            print(tag, round(process_time()-started, 3), "CPU seconds", flush=True)
        meta = {"numpy": np.__version__, "torch": str(torch.__version__)}
        with (folder/f"{seed}.json").open("x") as f:
            json.dump(meta, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = p.parse_args()
    worker(args.folder, args.seeds)
