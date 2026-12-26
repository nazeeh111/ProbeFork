"""Fit public-identity policies on circuits. The training loader reads no transfer systems."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from experiments import catalog
from experiments.merge import write_npz
from experiments.unknown import model as base
from experiments.unknown.data import require, sha
from experiments.unknown.train import TRAINING, columns, parameters, record
from .generate import DATA, HERE
from .model import (
    BATCH, MODES, SAMPLED, SEEDS, STEPS, actors, banks, schedules, score, training_inputs,
)

PLACED = "05ac0c343595eeb390adfefc15fba900d6f6b55b2e448136de0a938a8ae50a72"
PROTOCOL = "8e36d69a8d840fcb76b1ebd08891cda8dc8606477382f595605f98eec5018007"


def sources():
    require(sha(HERE/"PROTOCOL.md") == PROTOCOL, "plan drift")
    files = ("DATA.md", "cohorts.json", "generate.py", "model.py", "train.py",
             "../unknown/model.py", "../unknown/train.py", "../merge.py")
    return {f: sha(HERE/f) for f in files}


def examples(rows):
    """Keep paired installations adjacent. Exclude seeds and all prices."""
    return np.array([[r["columns"]["x"], r["columns"][k]]
                     for r in rows for k in ("y", "z")], dtype=np.int64)


def pools(pilot=False):
    rows = list(catalog.records(DATA/"train.jsonl.gz"))
    require(len(rows) == 512 and catalog.digest(rows) == PLACED, "changed training pairs")
    size = 64 if pilot else 1024
    return columns()[:size], examples(rows[:size//2])


def learn(model, bank, mode, schedule):
    """Optimize only end-of-trial credit. Preserve the draws and clipped updates."""
    require(mode in MODES, "unknown condition")
    sampled = mode in SAMPLED
    goal = int(mode == "assisted")
    steps, count = schedule.indices.shape
    require(count == BATCH, "batch width")
    batch_rewards = 2*count if sampled else count
    history = dict(loss=np.empty(steps), norm=np.empty(steps),
                   rewards=np.empty((steps, batch_rewards)))
    if sampled:
        history.update(baseline=np.empty(steps), multiplier=np.empty((steps, batch_rewards)),
                       actions=np.empty((steps, batch_rewards, 3), np.int8))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, foreach=False)
    baseline = 0.5
    for k, indices in enumerate(schedule.indices):
        batch = bank.take(indices)
        optimizer.zero_grad(set_to_none=True)
        logits = score(model, batch.features, batch.legal, mode)
        if sampled:
            actions, reward, logp = base.interact(logits, batch, goal, schedule.names[k],
                                                  schedule.gumbel[k])
            multiplier = reward-baseline
            loss = -(logp*multiplier).mean()
            history["actions"][k] = actions.numpy()
            history["baseline"][k] = baseline
            history["multiplier"][k] = multiplier.numpy()
            baseline = 0.95*baseline+0.05*reward.mean().item()
        else:
            reward = base.expectation(logits, batch, goal)
            loss = -reward.mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.,
                                              error_if_nonfinite=True, foreach=False)
        history["loss"][k] = loss.item()
        history["norm"][k] = norm.item()
        history["rewards"][k] = reward.detach().numpy()
        if k in (0, steps-1):
            history["first" if k == 0 else "last"] = np.concatenate(
                [p.grad.detach().numpy().ravel() for p in model.parameters()])
        optimizer.step()
    require(all(np.isfinite(x).all() for x in history.values()), "nonfinite fit")
    return history


def configuration(folder, mode, seed, pilot):
    return dict(seed=seed, mode=mode, batch=BATCH, steps=8 if pilot else STEPS,
                parameters=240 if mode == "net" else 3, protocol=PROTOCOL, source=sources(),
                natural=TRAINING, placement=PLACED, pilot=pilot,
                draws=sha(folder / f"draws/{seed}.npz"))


def check(folder, seed, mode, pilot=False):
    name = f"{mode}-{seed}"
    report = json.loads((folder/f"reports/{name}.json").read_bytes())
    require(report["config"] == configuration(folder, mode, seed, pilot), "fit metadata", name)
    for group in ("fit", "training"):
        require(sha(folder/f"{group}/{name}.npz") == report[group], "fit hash", name, group)
    return report


def save_draws(path, all_draws):
    archive = {}
    for label, (indices, names, noise) in all_draws.items():
        archive[label+"_indices"] = indices.numpy()
        archive[label+"_names"] = names.numpy()
        digest = sha256(noise.numpy().tobytes()).digest()
        archive[label+"_gumbel"] = np.frombuffer(digest, dtype=np.uint8)
    write_npz(path, **archive)


def train(folder, seeds, pilot=False, refit=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sources()
    start = process_time()
    plain, matched = pools(pilot)
    standard, conflicts = banks(plain), banks(matched)
    print("Loading and projection", len(plain)+len(matched),
          round(process_time()-start, 4), "CPU s", flush=True)
    for seed in seeds:
        require(seed == 619 if pilot else seed in SEEDS, "invalid training seed")
        schedule = schedules(seed, 8 if pilot else STEPS, len(plain))
        save_draws(folder / f"draws/{seed}.npz", schedule)
        for mode in MODES:
            name = f"{mode}-{seed}"
            report = folder / f"reports/{name}.json"
            if report.exists():
                check(folder, seed, mode, pilot)
                if not refit:
                    print("Verified", name, flush=True)
                    continue
            bank, draws = training_inputs(mode, standard, conflicts, schedule)
            model = actors(seed, mode)
            now, start = perf_counter(), process_time()
            hist = learn(model, bank, mode, draws)
            cpu, wall = process_time()-start, perf_counter()-now
            fit, trace = (folder/f"{k}/{name}.npz" for k in ("fit", "training"))
            params = parameters(model)
            config = configuration(folder, mode, seed, pilot)
            require(sum(v.size for v in params.values()) == config["parameters"]
                    and all(np.isfinite(v).all() for v in params.values()), "invalid model")
            write_npz(fit, **params)
            write_npz(trace, **hist)
            if not report.exists():
                record(report, dict(config=config, fit=sha(fit), training=sha(trace),
                                    torch=str(torch.__version__), numpy=np.__version__,
                                    purchases=int((hist["actions"] >= 0).sum())
                                    if "actions" in hist else None, cpu=cpu, wall=wall))
            check(folder, seed, mode, pilot)
            print(name, "match" if refit else "fit", round(cpu, 4), "CPU s,",
                  round(wall, 4), "elapsed s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    train(args.folder, [619] if args.pilot else args.seeds, args.pilot, args.refit)
