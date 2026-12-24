"""Validate the fixed fit roster before scoring the incidence policies."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from ..census import write_table
from ..train import read_pairs, schedule
from .policy import N, make
from .rules import BUDGETS, MODES, PAIRS, SEEDS, STEPS, TRIAL, configuration, design, require
from .train import read_run


def outcome(cols, rows, tests, budget):
    """Reconstruct survivors and reject illegal actions including early exits."""
    full = (1 << N) - 1
    live = np.full(len(cols), full, dtype=np.uint32)
    require((tests[:, budget:] == -1).all(), "acted after the budget")
    for choice in tests[:, :budget].T:
        split = cols & live[:, None]
        allowed = (split > 0) & (split < live[:, None])
        active = choice >= 0
        require((choice >= -1).all() and (choice < cols.shape[1]).all(), "bad action")
        require(np.array_equal(active, allowed.any(1)), "spurious stop")
        idx = np.flatnonzero(active)
        chosen = choice[idx]
        require(allowed[idx, chosen].all(), "non-informative purchase")
        col = cols[idx, chosen]
        live[idx] &= np.where((col >> rows[idx]) & 1, col, col ^ full)
    truth = ((cols >> rows[:, None]) & 1).astype(bool)
    cell = np.bitwise_and.reduce(np.where(truth, cols, cols ^ full), axis=1)
    require(np.array_equal(cell, live & cell), "eliminated a compatible word")
    return live, (live == cell).astype(np.uint8)


def verify(pairs, spec, history, record):
    ledger, trace = sha256(), sha256()
    examples = schedule(spec["seed"], N, pairs, spec["pairs"], spec["steps"], BUDGETS)
    measured = padded = 0
    baseline = {b: 0.5 for b in BUDGETS}
    for j, (ids, cols, truth, budget, noise, _, _) in enumerate(examples):
        h = history[j + 1]
        require(np.array_equal(record["ids"][j], ids), "schedule")
        require(np.array_equal(record["truth"][j], truth), "truth")
        acts = record["tests"][j]
        live, reward = outcome(cols, truth, acts, budget)
        require(np.array_equal(live, record["live"][j]), "terminal live set")
        require(np.array_equal(reward, record["reward"][j]), "reward")
        active = int((acts >= 0).sum())
        require(h["measured"] == active and h["budget"] == budget, "training cost")
        r = float(reward.mean(dtype=np.float32))
        require(h["baseline"] == baseline[budget] and h["reward"] == r, "baseline")
        adv = reward.astype(np.float32) - np.float32(baseline[budget])
        adv -= np.float32(spec["alpha"]) * adv.reshape(-1, 2)[:, ::-1].flatten()
        require(np.array_equal(adv, record["multiplier"][j]), "credit")
        baseline[budget] = 0.95 * baseline[budget] + 0.05 * r
        padded += budget * len(ids) * 2
        measured += active
        for item in (ids, cols, truth, noise.numpy()):
            ledger.update(item.tobytes())
        for key in ("ids", "truth", "tests", "live", "reward", "multiplier"):
            trace.update(record[key][j].tobytes())
        require(h["trace"] == trace.hexdigest() and h["exposure"] == ledger.hexdigest(), "digests")
    return dict(
        method=spec["mode"],
        seed=spec["seed"],
        steps=spec["steps"],
        episodes=96 * spec["steps"],
        padded=padded,
        measured=measured,
        solved=int(record["reward"].sum()),
        exposure=ledger.hexdigest(),
        history=trace.hexdigest(),
        gradient=sha256(record["gradient"].tobytes()).hexdigest(),
        weights=h["weights"],
        cpu=h["cpu"],
        wall=h["wall"],
    )


def checkpoints(folder, *, smoke=False, check=False):
    design()
    seeds, steps = (TRIAL, 8) if smoke else (SEEDS, STEPS)
    expected = {
        f"{mode}-{seed}.{ext}"
        for mode in MODES for seed in seeds for ext in ("jsonl", "npz", "safetensors")
    }
    require({p.name for p in (folder / "weights").iterdir()} == expected, "fit roster")
    _, pairs = read_pairs(PAIRS)
    models, scores = {}, []
    for seed in seeds:
        models[f"initial:{seed}"] = make(seed).double().eval()
        for mode in MODES:
            spec = configuration(mode, seed, steps)
            agent, history, record = read_run(folder, spec)
            scores.append(verify(pairs, spec, history, record))
            models[f"{mode}:{seed}"] = agent.double().eval()
        require(len({r["exposure"] for r in scores[-len(MODES):]}) == 1, "unmatched fits")
        print(seed, "three training ledgers verified", flush=True)
    file = folder / "tables/training.csv"
    require(not check or file.is_file(), "missing training table")
    file.parent.mkdir(exist_ok=True, parents=True)
    write_table(scores, file)
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoints(args.folder, check=args.check, smoke=args.smoke)
