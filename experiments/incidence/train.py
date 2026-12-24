"""Matched-exposure RL on intersections of binary outcomes. Use --smoke for eight updates."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from ..catalog import canonical
from ..merge import load, write_npz
from ..train import read_pairs, schedule
from .policy import N, make, statistics
from .rules import (
    BUDGETS,
    MODES,
    PAIRS,
    PARAMS,
    SEEDS,
    STEPS,
    TRIAL,
    configuration,
    design,
    digest,
    require,
)


def episode(agent, cols, truth, horizon, noise):
    """One batch of finite games. Sampling is independent across arms."""
    batch = len(cols)
    at = np.arange(batch)
    full = (1 << N) - 1
    live = np.full(batch, full, dtype=np.uint32)
    actions = np.full((batch, 4), -1, dtype=np.int8)
    lp, entropy = 0.0, 0.0
    for i in range(horizon):
        inp = statistics(cols, live, horizon - i)
        active = inp.legal.any(1)
        # Inactive rows have no legal actions. Their padded cost, entropy
        # and score gradient are zero. They cannot change the live set.
        logits = agent(inp)
        scores = torch.log_softmax(logits, dim=1)
        act = (logits.detach() + noise[i]).argmax(1)
        lp = lp + active * scores.gather(1, act[:, None]).squeeze(1)
        entropy = entropy - active * (scores.exp() * scores).sum(1)
        choice = act.numpy()
        ok = active.numpy()
        actions[ok, i] = choice[ok]
        column = cols[at, choice]
        live &= np.where((column >> truth) & 1, column, full ^ column)
    left = cols & live[:, None]
    reward = ((left == 0) | (left == live[:, None])).all(1)
    return torch.from_numpy(reward.astype(np.float32)), lp, entropy, actions, live


def paths(folder, spec):
    name = f"{spec['mode']}-{spec['seed']}"
    base = folder / "weights" / name
    return tuple(base.with_suffix(ext) for ext in (".jsonl", ".npz", ".safetensors"))


def read_run(folder, spec):
    log, archive, parameters = paths(folder, spec)
    rows = [json.loads(s) for s in log.read_text("utf8").splitlines()]
    require(rows[0] == {"config": spec}, "incompatible study")
    steps = spec["steps"]
    require(
        len(rows) == steps + 1 and all(r["step"] == i for i, r in enumerate(rows[1:], 1)),
        "wrong update sequence",
    )
    require(rows[-1]["archive"] == digest(archive), "training trace checksum")
    require(rows[-1]["weights"] == digest(parameters), "parameter checksum")
    with safe_open(str(parameters), framework="pt") as src:
        require(src.metadata() == {"config": canonical(spec)}, "checkpoint metadata")
    agent = make(spec["seed"], spec["mode"] == "pooled")
    agent.load_state_dict(load_file(str(parameters)), strict=True)
    require(all(torch.isfinite(p).all() for p in agent.parameters()), "nonfinite weights")
    arrays = load(archive)
    layout = dict(
        ids=((steps, 48), np.int64),
        truth=((steps, 96), np.uint32),
        tests=((steps, 96, 4), np.int8),
        live=((steps, 96), np.uint32),
        reward=((steps, 96), np.uint8),
        multiplier=((steps, 96), np.float32),
        gradient=((PARAMS,), np.float32),
    )
    require(set(arrays) == set(layout), "training record fields")
    for key, (shape, dtype) in layout.items():
        arr = arrays[key]
        require(
            arr.shape == shape and arr.dtype == dtype and np.isfinite(arr).all(),
            "bad training field " + key,
        )
    return agent.eval(), rows, arrays


def optimize(spec, pairs, pilot=False):
    seed = spec["seed"]
    agent = make(seed, spec["mode"] == "pooled")
    require(sum(p.numel() for p in agent.parameters()) == PARAMS, "incorrect architecture")
    optim = torch.optim.Adam(agent.parameters(), lr=spec["lr"])
    stats = [{"config": spec}]
    ledger, trace = sha256(), sha256()
    baselines = {b: 0.5 for b in BUDGETS}
    store = {key: [] for key in ("ids", "truth", "tests", "live", "reward", "multiplier")}
    examples = schedule(seed, N, pairs, spec["pairs"], spec["steps"], BUDGETS)
    start, wall = time.process_time(), time.perf_counter()
    for step, (ids, cols, truth, b, noise, partner, _) in enumerate(examples, 1):
        for array in (ids, cols, truth, noise.numpy()):
            ledger.update(array.tobytes())
        reward, logp, entropy, tests, live = episode(agent, cols, truth, b, noise)
        centered = reward - baselines[b]
        multiplier = centered - spec["alpha"] * centered[partner]
        loss = -(logp * multiplier + spec["entropy"] * entropy).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0, error_if_nonfinite=True)
        if step == 1:
            grad = torch.cat([p.grad.flatten() for p in agent.parameters()]).numpy().copy()
        optim.step()
        parts = dict(
            ids=ids,
            truth=truth,
            tests=tests,
            live=live,
            reward=reward.numpy().astype(np.uint8),
            multiplier=multiplier.numpy(),
        )
        for key, value in parts.items():
            store[key].append(value)
            trace.update(value.tobytes())
        r = reward.mean().item()
        item = dict(
            step=step, budget=b, reward=r, baseline=baselines[b], entropy=entropy.mean().item(),
            loss=loss.item(), norm=norm.item(), measured=int((tests >= 0).sum()),
            exposure=ledger.hexdigest(), trace=trace.hexdigest(),
        )
        stats.append(item)
        baselines[b] = 0.95 * baselines[b] + 0.05 * r
        if not pilot and step % 96 == 0:
            print(spec["mode"], seed, step, "updates", flush=True)
    stats[-1].update(cpu=time.process_time() - start, wall=time.perf_counter() - wall)
    return agent, stats, dict(gradient=grad, **{k: np.stack(v) for k, v in store.items()})


def fit(folder, pairs, spec, refit):
    log, archive, weights = paths(folder, spec)
    logged = log.is_file()
    if logged:
        prior = read_run(folder, spec)
        if not refit:
            print(log.stem, "checked completed fit", flush=True)
            return
    elif refit:
        raise FileNotFoundError(log)
    agent, history, arrays = optimize(spec, pairs, spec["seed"] in TRIAL)
    if not logged:
        write_npz(archive, **arrays)
        pending = weights.with_suffix(".pending")
        if not weights.exists() and not pending.exists():
            save_file(agent.state_dict(), str(pending), metadata={"config": canonical(spec)})
        candidate = weights if weights.exists() else pending
        check = load_file(str(candidate))
        require(
            set(check) == set(agent.state_dict())
            and all(torch.equal(check[k], v) for k, v in agent.state_dict().items()),
            "stale checkpoint",
        )
        with safe_open(str(candidate), framework="pt") as src:
            require(src.metadata() == {"config": canonical(spec)}, "stale configuration")
        if candidate == pending:
            pending.rename(weights)
        history[-1].update(archive=digest(archive), weights=digest(weights))
        with log.open("x", encoding="utf8") as f:
            for item in history:
                print(canonical(item), file=f)
        prior = read_run(folder, spec)
    other, previous, records = prior
    for old, new in zip(previous, history, strict=True):
        require(
            all(old[k] == v for k, v in new.items() if k not in ("wall", "cpu")),
            "optimizer history changed",
        )
    require(
        all(torch.equal(v, other.state_dict()[k]) for k, v in agent.state_dict().items()),
        "parameter mismatch",
    )
    require(all(np.array_equal(a, records[k]) for k, a in arrays.items()), "trace changed")
    print(
        log.stem, spec["steps"], "refit" if refit else "fit",
        round(history[-1]["cpu"], 3), "CPU seconds", flush=True,
    )


def run(folder, *, seeds=SEEDS, smoke=False, refit=False):
    design()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n, pairs = read_pairs(PAIRS)
    require(n == N and pairs.shape == (1536, 2, 7), "training population")
    if smoke:
        seeds = TRIAL
    require(len(set(seeds)) == len(seeds) and seeds, "empty or repeated shard")
    for seed in seeds:
        for mode in MODES:
            fit(folder, pairs, configuration(mode, seed, 8 if smoke else STEPS), refit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--refit", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    run(args.folder, seeds=args.seeds, smoke=args.smoke, refit=args.refit)
