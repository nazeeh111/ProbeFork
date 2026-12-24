"""Evaluate the frozen circuit policies on the exact conditional experiments."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from experiments.evaluate import load_agents
from experiments.merge import write_npz
from experiments.train import tip
from probefork import Oracle

from .decisions import decide
from .graph import CASES, PLAN, ROOT, enumerate_graphs, require


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def design():
    cfg = ROOT / "experiments" / "run.json"
    require(digest(PLAN) == "a4e58c2d496c2115317eae95976bbc9276884f2acaa20e89327e014861245905",
            "protocol changed")
    require(digest(cfg) == "d10c6418d2e2eb440c166708dfe0b81461fd27fbe5e32b8b9520bb9918cd9e99",
            "primary run changed")
    return json.loads(cfg.read_text())


@torch.no_grad()
def score(bank, cfg):
    checkpoints = ROOT / "results" / "weights"
    models = load_agents(checkpoints, cfg["modes"], cfg["seeds"])
    mask = torch.ones((2048, 1), dtype=torch.bool)
    names, values, ids = [], [], {}
    for name, model, mode in models:
        x = tip(bank.copy()[:, None, :], mode)
        pieces = []
        for start in range(0, len(bank), len(mask)):
            batch = x[start : start + len(mask)]
            pieces.append(model(batch, mask[: len(batch)])[:, 0])
        values.append(torch.cat(pieces).numpy())
        names.append(name)
        label, seed = name.split(":")
        if label in cfg["modes"]:
            ids[name] = digest(checkpoints / f"{label}-{seed}.safetensors")
    require(len(names) == len(set(names)) == 144 and len(ids) == 120, "policy roster")
    return np.stack(values), names, ids


def record(path, data, check):
    content = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if check or path.exists():
        require(path.read_text() == content, f"changed {path.name}")
    else:
        with path.open("x") as f:
            f.write(content)


def run(folder, check=False):
    cfg = design()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    graphs, bank = enumerate_graphs()
    logits, names, ids = score(bank, cfg)
    file = folder / "scores.npz"
    require(not check or file.is_file(), "missing scores")
    write_npz(file, bank=bank, logits=logits, names=np.array(names))
    print(len(names), "policies,", len(bank), "unique feature vectors", flush=True)
    counts = {}
    for case in CASES:
        table = case.menu()
        g = graphs.pop(case.name)
        decisions = decide(g, logits, names)
        solved = int(decisions["optimal"][-1])
        charges = int(decisions["cost"][-1])
        reference = Oracle(table).value(6)
        require((solved, charges) == (reference.solved, -reference.neg_cost), "wrong adaptive value")
        file = folder / "graphs" / (case.name + ".npz")
        require(not check or file.is_file(), "missing graph")
        write_npz(file, **g, **decisions)
        counts[case.name] = dict(
            rows=table.n, occurrences=case.multiplicity, states=len(g["size"]),
            optimal=solved, charges=charges,
        )
        print(case.name, solved, charges, "optimum, minimum cost after the prefix", flush=True)
    require({p.stem for p in file.parent.iterdir()} == set(counts), "extra graph")
    record(
        folder / "evaluation.json",
        dict(protocol=digest(PLAN), weights=ids, features=len(bank), cases=counts),
        check,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.folder, args.check)
