"""Repeat count training with one fixed optimization basis for the verdict logits."""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .policy import Agent, Noise, interact
from .sensitivity import independent_reward
from .signals import draws
from .study import (
    BATCH,
    BUDGETS,
    DIGESTS,
    HERE,
    LR,
    PROTOCOL,
    SEEDS,
    STEPS,
    archive,
    arrays,
    digest,
    emit,
    encode,
    json_text,
    matrix,
    panels,
    require,
)

PLAN = "f93b949bb0e11f4f29abe966fccc2692a4e4beed20518ca6ef3002606640f87d"


def basis():
    """A fixed 7 x 7 change of coordinates. No input or parameter dependence."""
    return torch.tensor(
        [
            [1, -3, 0, 0, 0, 0, 0],
            [0, 4, 0, 0, 0, 0, 0],
            [0, 0, 1, -3, 0, 0, 0],
            [0, 0, 0, 4, 0, 0, 0],
            [0, 0, 0, 0, 1, -3, -4],
            [0, 0, 0, 0, 0, 4, 0],
            [0, 0, 0, 0, 0, 0, 8],
        ],
        dtype=torch.float64,
    )


def fit(folder, seed, n, pairs, *, replay):
    path = folder / "basis/training" / f"basis-{seed}.json"
    raw = path.with_suffix(".npz")
    cfg = dict(
        mode="basis",
        group="count",
        seed=seed,
        steps=STEPS,
        n=n,
        batch=BATCH,
        lr=LR,
        horizons=BUDGETS,
        grad_clip=1.0,
        baseline=-1,
        data=DIGESTS["matched"],
        protocol=PROTOCOL,
        design=PLAN,
    )
    if path.exists() and not replay:
        record = json.loads(path.read_text())
        require(
            record["config"] == json.loads(json_text(cfg))
            and record["archive"] == digest(raw),
            "inconsistent existing basis run",
        )
        return record
    actor = Agent(seed)
    initial = actor.weights()
    # The canonical last block is used in the forward call and for storage.
    # Optimize seven independent coordinates q such that verdict = map @ q.
    transform = basis()
    q = torch.nn.Parameter(torch.zeros(7, dtype=torch.float64))
    free = [actor.temperatures, actor.scales, actor.membership, q]
    optimizer = torch.optim.Adam(free, lr=LR, foreach=False)
    stream = sha256()
    b = 2 * BATCH
    first = None
    trajectory = dict(
        systems=np.empty((STEPS, BATCH), np.uint16),
        truth=np.empty((STEPS, BATCH), np.uint8),
        purchase=np.full((STEPS, b, 4), 255, np.uint8),
        claims=np.empty((STEPS, b), np.uint8),
        masks=np.empty((STEPS, b), np.uint16),
        reward=np.empty((STEPS, b), np.int8),
    )
    progress = []
    start = time.perf_counter()
    cpu = time.process_time()
    for j, event in enumerate(draws(seed, n, pairs)):
        ix, cols, hidden, tests, coin, verdict, common, exposure = event
        h = len(tests)
        noise = Noise(
            torch.from_numpy(tests).double(),
            torch.from_numpy(coin),
            torch.from_numpy(verdict),
        )
        play = interact(
            actor,
            torch.from_numpy(matrix(cols, n)),
            torch.from_numpy(hidden.astype(np.int64)),
            h,
            "count",
            noise,
        )
        query, response = play.tests.numpy(), play.readings.numpy()
        mask, label = encode(play.members.numpy()), play.choice.numpy()
        reward = independent_reward(cols, hidden, query, response, mask, label, n)
        trajectory["systems"][j] = ix
        trajectory["truth"][j] = hidden[::2]
        trajectory["purchase"][j, :, :h] = query + 128 * response
        trajectory["masks"][j] = mask
        trajectory["claims"][j] = label
        trajectory["reward"][j] = reward
        for key in ("purchase", "claims", "masks", "reward"):
            stream.update(trajectory[key][j].tobytes())
        if first is None and np.any(reward >= 0):
            first = j * b + 1 + int(np.flatnonzero(reward >= 0)[0])
        advantage = torch.from_numpy(reward + 1)
        loss = -(advantage * play.log_probability).mean()
        optimizer.zero_grad(set_to_none=True)
        actor.verdict.grad = None
        loss.backward()
        # Chain rule. Neither forward scoring nor the input features change.
        q.grad = transform.T @ actor.verdict.grad
        torch.nn.utils.clip_grad_norm_(free, 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            actor.verdict.copy_(transform @ q)
        t = j + 1
        if t == 1 or t == STEPS or t % 32 == 0:
            outcome = trajectory["reward"][:t]
            progress.append(
                dict(
                    step=t,
                    draws=exposure,
                    base_draws=common,
                    trace=stream.hexdigest(),
                    parameters=actor.weights(),
                    coordinates=q.detach().tolist(),
                    positives=int((outcome == 1).sum()),
                    valid=int((outcome >= 0).sum()),
                    reward_total=int(outcome.sum()),
                )
            )
    timing = dict(cpu=time.process_time() - cpu, wall=time.perf_counter() - start)
    # Comparison draws are loaded only after every update is complete.
    ref = folder / "training" / f"count-{seed}.json"
    base = json.loads(ref.read_text())
    logs = arrays(ref.with_suffix(".npz"))
    stop = STEPS if first is None else (first - 1) // b + 1
    require(
        initial == base["initial"]
        and first == base["first_valid"]
        and all(
            np.array_equal(trajectory[key][:stop], logs[key][:stop]) for key in logs
        )
        and all(
            np.array_equal(trajectory[key], logs[key]) for key in ("systems", "truth")
        )
        and all(
            a["draws"] == c["draws"] and a["step"] == c["step"]
            for a, c in zip(progress, base["progress"], strict=True)
        ),
        "changed count exposure or initial trajectories",
    )
    archive(raw, **trajectory)
    data = dict(
        config=cfg,
        archive=digest(raw),
        first_valid=first,
        initial=initial,
        progress=progress,
        weights=actor.weights(),
        seconds=timing,
        torch=torch.__version__,
        numpy=np.__version__,
    )
    if path.exists():
        data["seconds"] = json.loads(path.read_text())["seconds"]
    emit(path, json_text(data))
    print(
        seed,
        "CPU",
        round(timing["cpu"], 3),
        "wall",
        round(timing["wall"], 1),
        flush=True,
    )
    return data


def run(root, *, replay):
    require(digest(HERE / "BASIS.md") == PLAN, "changed intervention")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n, pairs = panels("matched")
    seconds = sum(
        fit(root, s, n, pairs, replay=replay)["seconds"]["cpu"] for s in SEEDS
    )
    print("Basis training CPU seconds", seconds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run(args.folder, replay=args.replay)
