"""Stress the inclusion prior and gradient baseline in a second training loop.

The source of trajectories and gradients is the same actor. A separately
implemented random stream and a bitset referee change the code paths for
inputs and rewards. Replay the original count and row runs first.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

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
    panels,
    require,
)

GROUPS = ("count", "row")
DESIGNS = ("uniform-fixed", "sparse-fixed", "uniform-moving", "sparse-moving")
EXTRAS = tuple(f"{d}-{g}" for d in DESIGNS[1:] for g in GROUPS)


def independent_reward(columns, truth, tests, readings, mask, claims, n):
    """Compute the scalar reward without relying on the vectorized torch referee."""
    i = np.arange(len(columns))
    used = columns[i[:, None], tests]
    measured = (used >> truth[:, None]) & 1
    require(np.array_equal(measured, readings), "noncausal response")
    require(np.all(np.diff(np.sort(tests, axis=1), axis=1) > 0), "repeated test")
    live = np.bitwise_and.reduce(np.where(measured, used, (2**n - 1) ^ used), axis=1)
    signature = columns & live[:, None]
    testable = (signature > 0) & (signature < live[:, None])
    split = testable[i, np.maximum(claims - 2, 0)]
    ambiguous = (live & (live - 1)) != 0
    proved = (claims == ambiguous.astype(int)) & ~testable.any(1)
    valid = (live == mask) & (proved | ((claims >= 2) & split))
    return np.where(valid, proved.astype(np.int64), -1)


def fit(seed, mode, n, pairs, root, *, recreate, steps):
    import torch

    from .policy import Agent, Noise, interact

    prior, baseline, group = mode.split("-")
    original = prior == "uniform" and baseline == "fixed"
    stem = group if original else mode
    folder = root / "training" if original else root / "sensitivity/training"
    source = folder / f"{stem}-{seed}.json"
    raw = source.with_suffix(".npz")
    if not recreate and not original and source.exists():
        previous = json.loads(source.read_text())
        require(
            previous["archive"] == digest(raw)
            and previous["config"]["mode"] == mode
            and previous["config"]["seed"] == seed
            and previous["config"]["steps"] == steps,
            "incompatible existing stress run",
        )
        return previous["seconds"]
    if original:
        direct = json.loads(source.read_text())
        require(direct["archive"] == digest(raw), "corrupt reference run")
        expected = arrays(raw)
        progress = {z["step"]: z for z in direct["progress"]}
    actor = Agent(seed)
    init = -math.log(n - 1) if prior == "sparse" else 0.0
    with torch.no_grad():
        actor.membership.fill_(init)
    optimizer = torch.optim.Adam(actor.parameters(), lr=LR, foreach=False)
    running = {h: -1.0 if baseline == "fixed" else 0.0 for h in BUDGETS}
    traces, logs = [], []
    batch = 2 * BATCH
    signature = sha256()
    first = None
    start = time.perf_counter()
    cpu = time.process_time()
    for step, event in enumerate(draws(seed, n, pairs), 1):
        ix, cols, truth, gumbel, coins, vnoise, common, private = event
        h = len(gumbel)
        bits = ((cols[:, None, :] >> np.arange(n, dtype=np.uint32)[None, :, None]) & 1).astype(
            float
        )
        episode = interact(
            actor,
            torch.from_numpy(bits),
            torch.from_numpy(truth.astype(np.int64)),
            h,
            group,
            Noise(
                torch.from_numpy(gumbel).double(), torch.from_numpy(coins), torch.from_numpy(vnoise)
            ),
        )
        tests, readings = episode.tests.numpy(), episode.readings.numpy()
        choice = episode.choice.numpy()
        mask = encode(episode.members.numpy())
        reward = independent_reward(cols, truth, tests, readings, mask, choice, n)
        route = np.full((batch, 4), 255, np.uint8)
        route[:, :h] = tests + 128 * readings
        record = dict(
            purchase=route,
            claims=choice.astype(np.uint8),
            masks=mask.astype(np.uint16),
            reward=reward.astype(np.int8),
        )
        if first is None and np.any(reward >= 0):
            first = (step - 1) * batch + int(np.flatnonzero(reward >= 0)[0]) + 1
        traces.append(record)
        for key, slot in record.items():
            if original:
                require(
                    np.array_equal(expected[key][step - 1], slot),
                    f"{stem}: drift at {step} in {key}",
                )
            signature.update(slot.tobytes())
        advantage = torch.from_numpy(reward - running[h])
        optimizer.zero_grad(set_to_none=True)
        loss = -(advantage * episode.log_probability).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        if baseline == "moving":
            running[h] = 0.95 * running[h] + 0.05 * float(reward.mean())
        if step == 1 or step == steps or step % 32 == 0:
            state = dict(
                step=step,
                draws=private,
                base_draws=common,
                trace=signature.hexdigest(),
                parameters=actor.weights(),
            )
            if original:
                for key, value in state.items():
                    require(value == progress[step][key], f"primary refit mismatch {step} at {key}")
            logs.append(state)
        if step == steps:
            break
    seconds = dict(cpu=time.process_time() - cpu, wall=time.perf_counter() - start)
    if original:
        require(
            actor.weights() == direct["weights"] and first == direct["first_valid"],
            "reference refit changed",
        )
        return seconds
    archive(raw, **{k: np.stack([row[k] for row in traces]) for k in traces[0]})
    config = dict(
        mode=mode,
        seed=seed,
        steps=steps,
        prior=prior,
        baseline=baseline,
        group=group,
        lr=LR,
        batch=BATCH,
        n=n,
        input=DIGESTS["matched"],
        design=digest(HERE / "SENSITIVITY.md"),
        parent=PROTOCOL,
    )
    info = dict(
        config=config,
        first_valid=first,
        weights=actor.weights(),
        progress=logs,
        seconds=seconds,
        archive=digest(raw),
    )
    if source.exists():
        previous = json.loads(source.read_text())
        info["seconds"] = previous["seconds"]
        require(previous == info, "inconsistent sensitivity replay")
    else:
        emit(source, json_text(info))
    return seconds


def track(root, seed, *, pilot=False, recreate=False):
    n, pairs = panels("matched")
    summary = []
    for design in DESIGNS:
        for group in GROUPS:
            mode = f"{design}-{group}"
            original = design == DESIGNS[0]
            receipt = root / "sensitivity/refit" / f"{group}-{seed}.json"
            if original and receipt.exists() and not recreate:
                old = json.loads(receipt.read_text())
                stem = root / "training" / f"{group}-{seed}"
                require(
                    old["evidence"] == digest(stem.with_suffix(".npz"))
                    and old["parameters"] == digest(stem.with_suffix(".json")),
                    "changed refit input",
                )
                summary.append(old["seconds"]["cpu"])
                continue
            timing = fit(seed, mode, n, pairs, root, recreate=recreate, steps=8 if pilot else STEPS)
            if original and not receipt.exists():
                stem = root / "training" / f"{group}-{seed}"
                emit(
                    receipt,
                    json_text(
                        dict(
                            evidence=digest(stem.with_suffix(".npz")),
                            parameters=digest(stem.with_suffix(".json")),
                            seconds=timing,
                            seed=seed,
                            mode=group,
                        )
                    ),
                )
            summary.append(timing["cpu"])
            print(
                mode,
                seed,
                "checked",
                "cpu",
                round(timing["cpu"], 2),
                "wall",
                round(timing["wall"], 1),
                flush=True,
            )
    return sum(summary)


def main():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    total = 0.0
    for seed in (107,) if args.pilot else args.seeds:
        total += track(args.folder, seed, pilot=args.pilot, recreate=args.replay)
    print("Secondary training and refit CPU seconds", total)


if __name__ == "__main__":
    main()
