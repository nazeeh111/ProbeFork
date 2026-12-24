"""Paired or conventional RL on fixed yes/no prompts with final-layer LoRA."""
from __future__ import annotations

import argparse
from pathlib import Path
from functools import partial
import hashlib
import json

import torch

from .optimize import fit_twins
from .text_policy import agent
from .train import read_pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("banks", type=Path, nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--steps", type=int)
    p.add_argument("--lr", type=float)
    args = p.parse_args()
    run = json.loads(Path(__file__).with_name("run.json").read_text())
    if args.steps is not None:
        run["steps"] = args.steps
    if args.lr is not None:
        run["lr"] = args.lr
    if run["steps"] < 1 or run["lr"] <= 0:
        p.error("positive steps and learning rate required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n, pairs = read_pairs(args.data)
    if n != 16:
        p.error("text study requires 16 candidates")
    for seed in args.seeds or run["seeds"]:
        for bank in args.banks:
            source = hashlib.sha256(bank.read_bytes()).hexdigest()
            factory = partial(agent, bank)
            fit_twins(factory, bank.stem, seed, n, pairs, args.out, run, source=source)


if __name__ == "__main__":
    main()
