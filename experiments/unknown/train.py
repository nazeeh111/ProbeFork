"""Seven CPU fits per optimization seed. Training panels are the only examples read."""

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
from .data import HERE, PAIRS, ROOT, require, sha
from .model import (BATCH, MODES, OUTCOME, SAMPLED, SEEDS, STEPS, draws, encode, expectation,
                    interact, make, scores)

PROTOCOL = "db366f9ac5cf01e2dbf72159bd6ab6d80a8e2aba2b9f1032504d814b4a089192"
TRAINING = "224038a16baa384f90d96fb65ca4d22c29785141df68de698ae09e62574c93b9"
DATA = ROOT / "results/unknown/data"


def source():
    require(sha(HERE / "PROTOCOL.md") == PROTOCOL, "plan drift")
    return {file: sha(HERE / file) for file in ("data.py", "model.py", "train.py", "cohorts.json")}


def record(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with path.open("x", encoding="utf8") as stream:
            json.dump(obj, stream, allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")
    require(json.loads(path.read_bytes()) == obj, "metadata drift", path)


def columns(path=DATA/"train.jsonl.gz"):
    rows = list(catalog.records(path))
    require(catalog.digest(rows) == TRAINING, "wrong training systems")
    return np.array([[r["columns"][key] for key in PAIRS] for r in rows], dtype=np.int64)


def parameters(model):
    return {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}


def learn(model, bank, mode, schedule):
    idx, names, noise = schedule
    steps, count = idx.shape
    require(count == BATCH and mode in MODES, "condition")
    target = OUTCOME[mode]
    sampled = mode in SAMPLED
    episodes = count * (2 if sampled else 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, foreach=False)
    history = dict(loss=np.empty(steps), norm=np.empty(steps),
                   rewards=np.empty((steps, episodes)))
    if sampled:
        history.update(actions=np.empty((steps, episodes, 3), dtype=np.int8),
                       multiplier=np.empty((steps, episodes)), baseline=np.empty(steps))
    baseline = 0.5
    for d, ids in enumerate(idx):
        batch = bank.take(ids)
        optimizer.zero_grad(set_to_none=True)
        logits = scores(model, batch)
        if sampled:
            actions, reward, logp = interact(logits, batch, target, names[d], noise[d])
            multiplier = reward-baseline
            if mode == "partner":
                multiplier = multiplier-0.5*multiplier.reshape(-1, 2).flip(1).flatten()
            loss = -(logp*multiplier).mean()
            history["baseline"][d] = baseline
            history["actions"][d] = actions.numpy()
            history["multiplier"][d] = multiplier.numpy()
            baseline = 0.95*baseline + 0.05*reward.mean().item()
        else:
            reward = expectation(logits, batch, target)
            loss = -reward.mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True,
                                              foreach=False)
        history["norm"][d] = norm.item()
        history["loss"][d] = loss.item()
        history["rewards"][d] = reward.detach().numpy()
        if d == 0 or d == steps-1:
            key = "first" if d == 0 else "last"
            history[key] = np.concatenate([p.grad.numpy().ravel() for p in model.parameters()])
        optimizer.step()
    require(all(np.isfinite(v).all() for v in history.values()), "nonfinite history")
    return history


def config(seed, mode, steps, draw):
    return dict(mode=mode, seed=seed, steps=steps, systems=BATCH, parameters=720,
                training=TRAINING, protocol=PROTOCOL, draws=sha(draw), source=source())


def check(folder, seed, mode, steps=STEPS):
    name = f"{mode}-{seed}"
    row = json.loads((folder / f"reports/{name}.json").read_bytes())
    draw = folder / f"draws/{seed}.npz"
    require(row["config"] == config(seed, mode, steps, draw), "fit identity", name)
    for key in ("fit", "training"):
        require(sha(folder / f"{key}/{name}.npz") == row[key], "fit integrity", key, name)
    return row


def train(folder, seeds, *, refit=False, pilot=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source()
    start = process_time()
    x = columns()
    if pilot:
        x = x[:64]
    steps = 8 if pilot else STEPS
    full, masked = encode(x), encode(x, masked=True)
    print("Projection and features", len(x), "systems", process_time()-start, "CPU s", flush=True)
    for seed in seeds:
        require(seed == 257 if pilot else seed in SEEDS, "unknown seed")
        schedule = draws(seed, steps, len(x))
        draw = folder / f"draws/{seed}.npz"
        # Seeds, RNG version and a digest reproduce the padded action noise.
        write_npz(draw, systems=schedule[0].numpy(), names=schedule[1].numpy(),
                  gumbel=np.frombuffer(sha256(schedule[2].numpy().tobytes()).digest(), np.uint8))
        for mode in MODES:
            key = f"{mode}-{seed}"
            report = folder / f"reports/{key}.json"
            if report.exists():
                check(folder, seed, mode, steps)
                if not refit:
                    print("Verified", key, flush=True)
                    continue
            fit = folder / f"fit/{key}.npz"
            trace = folder / f"training/{key}.npz"
            model = make(seed)
            cpu, wall = process_time(), perf_counter()
            hist = learn(model, masked if mode == "masked" else full, mode, schedule)
            duration = dict(cpu=process_time()-cpu, wall=perf_counter()-wall)
            params = parameters(model)
            require(sum(a.size for a in params.values()) == 720
                    and all(np.isfinite(a).all() for a in params.values()), "parameters")
            write_npz(fit, **params)
            write_npz(trace, **hist)
            if not report.exists():
                record(report, dict(config=config(seed, mode, steps, draw), fit=sha(fit),
                                    training=sha(trace), cpu=duration["cpu"], wall=duration["wall"],
                                    purchases=int((hist["actions"] >= 0).sum()) if "actions" in hist
                                    else None, torch=str(torch.__version__), numpy=np.__version__))
            check(folder, seed, mode, steps)
            print(key, "match" if refit else "fit", round(duration["cpu"], 3), "CPU s,",
                  round(duration["wall"], 3), "elapsed s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    train(args.folder, [257] if args.pilot else args.seeds, refit=args.refit, pilot=args.pilot)
