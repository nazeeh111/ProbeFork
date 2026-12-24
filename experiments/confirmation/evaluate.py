"""Replay credit assignment and score the confirmation on both census splits."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from experiments import census
from experiments.merge import load, write_npz
from experiments.partners import checked_run
from experiments.strict.data import arrange, population, require, schedule
from experiments.strict.evaluate import CENSUS, identical, logits, outcome

from .train import MODES, SEEDS, SMOKE, archive, configuration


def credit(wins, mode, offsets):
    """Replay with opposite circular shifts in each direction, without training code."""
    require(mode in MODES, "unknown treatment")
    require(wins.shape == (len(offsets), 96) and wins.dtype == np.bool_, "outcome array")
    require(offsets.dtype == np.int64 and np.all((0 < offsets) & (offsets < 48)), "offsets")
    baseline = 0.5
    scaled = np.empty(wins.shape, dtype=np.float32)
    for i, values in enumerate(wins):
        centered = values.astype(np.float32) - np.float32(baseline)
        scaled[i] = centered
        if mode != "together":
            offset = int(offsets[i]) if mode == "rotated" else 0
            scaled[i, ::2] -= 0.5 * np.roll(centered[1::2], -offset)
            scaled[i, 1::2] -= 0.5 * np.roll(centered[::2], offset)
        baseline = 0.95 * baseline + 0.05 * float(values.mean(dtype=np.float32))
    return scaled


def records(folder, seed, mode, steps, data, inputs, offsets):
    path = folder / "weights" / f"{mode}-{seed}"
    agent, history, rec = checked_run(path, configuration(seed, mode, steps, data))
    ids, cols, rows, noise = inputs
    require(np.array_equal(rec["ids"], ids), "draw order changed")
    tests = rec["tests"]
    require(tests.dtype == np.int8 and tests.shape == (steps, 96, 3), "test format")
    wins = outcome(cols, rows, tests)
    require(np.array_equal(wins, rec["reward"]), "different reward")
    require(np.array_equal(credit(wins, mode, offsets), rec["multiplier"]), "credit assignment")
    require(rec["gradient"].shape == (28033,) and np.isfinite(rec["gradient"]).all(), "gradient")
    exposure, trace = sha256(), sha256()
    logs = {e["step"]: e for e in history[1:]}
    used = 0
    for k in range(steps):
        for field in inputs:
            exposure.update(field[k].tobytes())
        for field in ("tests", "reward", "multiplier"):
            trace.update(rec[field][k].tobytes())
        used += int((tests[k] >= 0).sum())
        if k + 1 in logs:
            point = logs[k + 1]
            require(
                point["trace"] == trace.hexdigest()
                and point["exposure"] == exposure.hexdigest()
                and point["measurements"] == used
                and point["episodes"] == 96 * (k + 1),
                "window record differs",
            )
    last = history[-1]
    audit = dict(
        method=mode,
        seed=seed,
        steps=steps,
        episodes=int(wins.size),
        padded=int(tests.size),
        measured=used,
        solved=int(wins.sum()),
        exposure=exposure.hexdigest(),
        history=trace.hexdigest(),
        gradient=sha256(rec["gradient"].tobytes()).hexdigest(),
        weights=last["weights"],
        cpu=last["cpu"],
        wall=last["wall"],
    )
    return agent, audit, tests[0]


def checkpoints(folder, smoke):
    data = population()
    steps = 8 if smoke else 384
    logs, agents = [], []
    for seed in SMOKE if smoke else SEEDS:
        draw = schedule(seed, data["weights"], steps)
        saved = load(folder / "draws" / f"{seed}.npz")
        require(identical(saved, archive(draw, seed)), "random inputs differ")
        inputs = arrange(data, draw, "together")
        first, exposures = set(), set()
        for mode in MODES:
            policy, record, decisions = records(
                folder, seed, mode, steps, data, inputs, saved["offsets"]
            )
            first.add(decisions.tobytes())
            exposures.add(record["exposure"])
            agents.append((f"{mode}:{seed}", policy))
            logs.append(record)
        require(
            len(first) == len(exposures) == 1,
            "conditions used different draws or initial decisions",
        )
        print(seed, "credit, decisions and exposures replayed", flush=True)
    return logs, agents


def run(folder, *, check=False, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    logs, agents = checkpoints(folder, smoke)
    dest = folder / "deploy"
    file = folder / "tables" / "training.csv"
    require(not check or file.is_file(), "missing training ledger")
    file.parent.mkdir(parents=True, exist_ok=True)
    census.write_table(logs, file)
    with np.load(CENSUS / "logits.npz", allow_pickle=False) as f:
        scores = logits(agents, f["bank"])
    require(not check or (dest / "logits.npz").is_file(), "missing logits")
    write_npz(dest / "logits.npz", **scores)
    for n in census.COUNT:
        with np.load(CENSUS / f"rows{n}.npz", allow_pickle=False) as f:
            graph = {key: f[key] for key in ("features", "nodes", "last", "q")}
        out = census.deployments(graph, scores)
        path = dest / f"rows{n}.npz"
        require(not check or path.is_file(), "missing deployment")
        write_npz(path, events=out["events"], ties=out["ties"], names=out["names"])
        print(n, "rows", len(graph["q"]), "menus, 120 priorities", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.folder, check=args.check, smoke=args.smoke)
