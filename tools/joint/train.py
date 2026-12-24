"""Single-thread training of joint policies, preserving each sampled interaction."""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from experiments.train import schedule

from .policy import Agent, Noise, interact
from .study import (
    BATCH,
    BUDGETS,
    DIGESTS,
    LR,
    PROTOCOL,
    SEEDS,
    STEPS,
    TRAIN,
    archive,
    digest,
    emit,
    encode,
    json_text,
    matrix,
    panels,
    require,
)


def reward(predictions, tests, readings, proposal, verdict):
    """Only the scalar per episode crosses back to the optimizer."""
    # Reconstruct the warrant directly from the transcript, without the
    # model's disagreement counts, attention probabilities or noise groups.
    n = predictions.shape[1]
    recorded = predictions.gather(2, tests[:, None, :].expand(-1, n, -1))
    possible = (recorded == readings[:, None, :]).all(2)
    signed = predictions.to(torch.bool)
    ones = (signed & possible[:, :, None]).any(1)
    zeros = (~signed & possible[:, :, None]).any(1)
    split = ones & zeros
    specific = torch.where(possible.sum(1) == 1, verdict == 0, verdict == 1)
    solved = ~split.any(1)
    separates = split.gather(1, (verdict - 2).clamp_min(0)[:, None]).squeeze(1)
    valid = (
        possible.any(1)
        & (possible == proposal).all(1)
        & torch.where(solved, specific, (verdict >= 2) & separates)
    )
    return torch.where(valid, solved.long(), -1)


def draw_batches(seed, n, pairs, *, steps=STEPS):
    noise = np.random.default_rng(seed + 394317)
    draws = schedule(seed, n, pairs, BATCH, steps, BUDGETS)
    for ix, cols, rows, horizon, shake, _partner, shuffle in draws:
        eps = Noise(
            shake.double(),
            torch.from_numpy(noise.logistic(size=(len(rows), n))),
            torch.from_numpy(noise.gumbel(size=(len(rows), pairs.shape[-1] + 2))),
        )
        yield ix, cols, rows, horizon, shake, shuffle, eps


def configuration(seed, mode, steps):
    return dict(
        mode=mode,
        seed=seed,
        systems=1536,
        n=16,
        width=7,
        steps=steps,
        batch=BATCH,
        horizons=list(BUDGETS),
        lr=LR,
        grad_clip=1.0,
        baseline=-1.0,
        parameters=22,
        trained=12 if mode == "frozen" else 22,
        data=DIGESTS["matched"],
        protocol=PROTOCOL,
    )


def train(seed, mode, n, pairs, out, *, steps=STEPS, replay=False):
    description = configuration(seed, mode, steps)
    path = out / f"{mode}-{seed}.json"
    raw = path.with_suffix(".npz")
    if path.exists() and not replay:
        recorded = json.loads(path.read_text())
        require(recorded["config"] == description, "unexpected configuration")
        require(digest(raw) == recorded["archive"], "training evidence changed")
        Agent.from_weights(recorded["weights"])
        print("verified existing", path.name, flush=True)
        return recorded
    actor = Agent(seed)
    initial = actor.weights()
    optimizer = torch.optim.Adam(actor.parameters(), lr=LR, foreach=False)
    base_draws, all_draws, trace = sha256(), sha256(), sha256()
    first, first_gradient = None, ""
    batch = 2 * BATCH
    # Coding. A verdict code is 0 for identification, 1 for ambiguity or
    # 2 + separator. The high bit of a test stores its observed response.
    purchase = np.full((steps, batch, 4), 255, np.uint8)
    masks = np.empty((steps, batch), np.uint16)
    claims = np.empty((steps, batch), np.uint8)
    returns = np.empty((steps, batch), np.int8)
    source = np.empty((steps, BATCH), np.uint16)
    truth = np.empty((steps, BATCH), np.uint8)
    progress = []
    cpu = time.process_time()
    elapsed = time.perf_counter()
    training = draw_batches(seed, n, pairs, steps=steps)
    for j, (ix, cols, rows, h, shake, shuffle, noise) in enumerate(training):
        event = ix.tobytes() + rows.tobytes() + shake.numpy().tobytes() + shuffle.tobytes()
        base_draws.update(event)
        all_draws.update(
            event
            + cols.tobytes()
            + noise.inclusion.numpy().tobytes()
            + noise.verdict.numpy().tobytes()
        )
        table = torch.from_numpy(matrix(cols, n))
        episode = interact(actor, table, torch.from_numpy(rows.astype(np.int64)), h, mode, noise)
        r = reward(table, episode.tests, episode.readings, episode.members, episode.choice)
        advantage = r + 1
        source[j], truth[j] = ix, rows[::2]
        purchase[j, :, :h] = (episode.tests + 128 * episode.readings.long()).numpy()
        claims[j] = episode.choice.numpy()
        masks[j] = encode(episode.members.numpy())
        returns[j] = r.numpy()
        for data in (purchase, claims, masks, returns):
            trace.update(data[j].tobytes())
        loss = -(advantage * episode.log_probability).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        if first is None and (r >= 0).any():
            first = j * batch + int((r >= 0).nonzero()[0, 0]) + 1
            first_gradient = sha256(
                b"".join(p.grad.numpy().tobytes() for p in actor.parameters() if p.grad is not None)
            ).hexdigest()
        if first is None:
            require(norm.item() == 0, "gradient in a silent run")
        optimizer.step()
        step = j + 1
        if step % 32 == 0 or step == 1 or step == steps:
            progress.append(
                dict(
                    step=step,
                    episodes=step * batch,
                    trace=trace.hexdigest(),
                    draws=all_draws.hexdigest(),
                    base_draws=base_draws.hexdigest(),
                    reward_total=int(returns[:step].sum()),
                    positives=int((returns[:step] == 1).sum()),
                    valid=int((returns[:step] >= 0).sum()),
                    parameters=actor.weights(),
                )
            )
    timing = dict(cpu=time.process_time() - cpu, wall=time.perf_counter() - elapsed)
    weights = actor.weights()
    if first is None:
        require(weights == initial, "unrewarded run drifted")
    if mode == "frozen":
        for key in ("scales", "temperatures"):
            require(weights[key] == initial[key], "frozen measurement weights drifted")
    archive(
        raw,
        purchase=purchase,
        masks=masks,
        claims=claims,
        reward=returns,
        systems=source,
        truth=truth,
    )
    report = dict(
        config=description,
        torch=torch.__version__,
        numpy=np.__version__,
        first_valid=first,
        first_gradient=first_gradient,
        progress=progress,
        weights=weights,
        initial=initial,
        archive=digest(raw),
        seconds=timing,
    )
    if path.exists():
        old = json.loads(path.read_text())
        report["seconds"] = old["seconds"]
        require(report == old, "retraining failed to match")
    else:
        emit(path, json_text(report))
    print(
        mode,
        seed,
        "first",
        first,
        "cpu",
        round(timing["cpu"], 2),
        "wall",
        round(timing["wall"], 1),
        flush=True,
    )
    return report


def train_suite(out, *, pilot=False, replay=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n, pairs = panels("matched")
    elapsed = 0.0
    for seed in [107] if pilot else SEEDS:
        same = set()
        for mode in TRAIN:
            report = train(seed, mode, n, pairs, out, steps=8 if pilot else STEPS, replay=replay)
            same.add(report["progress"][-1]["draws"])
            elapsed += report["seconds"]["cpu"]
        require(len(same) == 1, "exposure mismatch")
    print("original optimization CPU seconds", elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for model and raw trajectories")
    parser.add_argument(
        "--pilot", action="store_true", help="eight training-only updates at seed 107"
    )
    parser.add_argument("--replay", action="store_true", help="retrain and require exact agreement")
    args = parser.parse_args()
    train_suite(args.output, pilot=args.pilot, replay=args.replay)
