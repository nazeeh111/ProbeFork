"""Fit five controlled treatments on the 16-row all-profile population."""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from experiments.catalog import canonical
from experiments.curriculum import load_bank
from experiments.merge import write_npz
from experiments.partners import checked_run, parameters
from experiments.train import journey, restore, scoring

from .data import (
    BANK,
    HERE,
    MODES,
    SEEDS,
    STREAM,
    arrange,
    digest,
    plan,
    population,
    require,
    schedule,
)


def configuration(seed, mode, steps, data):
    return dict(
        study="strict",
        protocol=plan(),
        seed=seed,
        mode=mode,
        steps=steps,
        stream=STREAM,
        alpha=0.5 if mode in ("paired", "restricted") else 0.0,
        batch=96,
        n=16,
        m=5,
        budget=3,
        lr=0.005,
        cap=1.0,
        entropy=0.005,
        bank=digest(BANK),
        population=sha256(
            b"".join(data[k].tobytes() for k in ("strict", "replaced", "weights", "support"))
        ).hexdigest(),
        sources={
            k: digest(HERE.parent / k)
            for k in ("strict/train.py", "strict/data.py", "train.py", "smol.py", "kernels.cpp")
        },
    )


def run_one(folder, seed, mode, bank, data, draw, refit):
    ids, cols, rows, noise = arrange(data, draw, mode)
    steps = len(ids)
    spec = configuration(seed, mode, steps, data)
    prefix = folder / "weights" / f"{mode}-{seed}"
    log = prefix.with_suffix(".jsonl")
    file = prefix.with_suffix(".npz")
    weights = prefix.with_suffix(".safetensors")
    logged = log.exists()
    if logged:
        expected, history, arrays = checked_run(prefix, spec)
        if not refit:
            print(prefix.name, "checked existing run", flush=True)
            return
    elif refit:
        raise FileNotFoundError(log)
    policy = scoring("smol", seed, bank)
    opt = torch.optim.Adam(policy.parameters(), lr=spec["lr"])
    code = "smol_summary" if mode == "restricted" else "smol"
    baseline = 0.5
    rec = dict(
        ids=ids,
        tests=np.empty((steps, 96, 3), np.int8),
        reward=np.empty((steps, 96), np.uint8),
        multiplier=np.empty((steps, 96), np.float32),
    )
    snapshots = [{"config": spec}]
    start, clock = time.process_time(), time.perf_counter()
    exposure, trace = sha256(), sha256()
    accum = np.zeros(7)
    measurements = count = 0
    for i in range(steps):
        for a in (ids, cols, rows, noise):
            exposure.update(a[i].tobytes())
        r, lp, ent, tests, _ = journey(
            policy, code, 16, cols[i], rows[i], 3, torch.from_numpy(noise[i])
        )
        centered = r - baseline
        partner = centered.reshape(48, 2).flip(1).reshape(96)
        scale = centered - spec["alpha"] * partner
        loss = -(lp * scale + spec["entropy"] * ent).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), spec["cap"], error_if_nonfinite=True
        )
        if not i:
            rec["gradient"] = parameters(policy).numpy().copy()
        opt.step()
        baseline = 0.95 * baseline + 0.05 * r.mean().item()
        rec["tests"][i] = tests
        rec["reward"][i] = r.numpy()
        rec["multiplier"][i] = scale.numpy()
        for field in ("tests", "reward", "multiplier"):
            trace.update(rec[field][i].tobytes())
        measurements += int((tests >= 0).sum())
        accum += [
            r.mean().item(),
            scale.square().mean().item(),
            (centered * partner).mean().item(),
            ent.mean().item(),
            loss.item(),
            gn.item(),
            float(gn > spec["cap"]),
        ]
        count += 1
        step = i + 1
        if step == 1 or step % 32 == 0 or step == steps:
            stats = dict(
                zip(
                    (
                        "reward",
                        "multiplier_ms",
                        "adjacent_product",
                        "entropy",
                        "loss",
                        "norm",
                        "clipped",
                    ),
                    (accum / count).tolist(),
                    strict=True,
                )
            )
            stats.update(
                step=step,
                episodes=96 * step,
                measurements=measurements,
                window=count,
                exposure=exposure.hexdigest(),
                trace=trace.hexdigest(),
            )
            if logged:
                require(
                    all(history[len(snapshots)][k] == v for k, v in stats.items()), "refit diverged"
                )
            stats.update(cpu=time.process_time() - start, wall=time.perf_counter() - clock)
            snapshots.append(stats)
            accum.fill(0)
            count = 0
    if logged:
        require(
            set(arrays) == set(rec) and all(np.array_equal(v, arrays[k]) for k, v in rec.items()),
            "recorded training differs",
        )
        saved = expected
    else:
        write_npz(file, **rec)
        if not weights.exists():
            save_file(policy.state_dict(), str(weights), metadata={"config": canonical(spec)})
        saved, meta = restore(weights)
        require(json.loads(meta["config"]) == spec, "checkpoint configuration differs")
    require(
        all(torch.equal(v, saved.state_dict()[k]) for k, v in policy.state_dict().items()),
        "checkpoint tensors differ",
    )
    if not logged:
        snapshots[-1].update(weights=digest(weights), archive=digest(file))
        with log.open("x") as stream:
            for row in snapshots:
                print(canonical(row), file=stream)
    print(
        prefix.name,
        steps,
        "refit" if logged else "fitted",
        round(snapshots[-1]["cpu"], 3),
        "CPU s",
        round(snapshots[-1]["wall"], 1),
        "wall s",
        flush=True,
    )


def run(folder, *, smoke=False, refit=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = population()
    bank = load_bank(BANK)
    output = folder / "population.npz"
    require(not refit or output.is_file(), "missing population")
    write_npz(output, **data)
    for seed in (907,) if smoke else SEEDS:
        draw = schedule(seed, data["weights"], 8 if smoke else 384)
        archive = folder / "draws" / f"{seed}.npz"
        require(not refit or archive.is_file(), "missing random draws")
        write_npz(archive, **draw)
        for mode in MODES:
            run_one(folder, seed, mode, bank, data, draw, refit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    run(args.folder, smoke=args.smoke, refit=args.refit)
