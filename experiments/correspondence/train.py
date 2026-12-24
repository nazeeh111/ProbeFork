"""Full-row REINFORCE with a controlled permutation of the opposite return."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch

from experiments.catalog import canonical
from experiments.curriculum import digest, load_bank, settings
from experiments.merge import write_npz
from experiments.partners import checked_run, parameters
from experiments.train import journey, read_pairs, restore, scoring
from .data import DATA, MODES, plan, require

STREAM = 74_000_000
BANK = DATA.parent / "models/smol-bank.npz"
SEEDS = tuple(settings()["seeds"])


def credits(rewards, order):
    """All four gradients use the same per-arm episodes. No sampling here.

    Input dimensions are [systems,rows,arms] and [systems,rows]. The caller
    supplies a permutation per system. Both members of a shuffled pair get
    their common product, back in the original deployment order.
    """
    r = rewards.detach()
    left, right = r.unbind(-1)
    actual = left * right
    permuted = left * right.gather(1, order)
    return {
        "own": r,
        "aligned": torch.stack((actual, actual), -1),
        "shuffled": torch.stack((permuted, permuted.gather(1, order.argsort(1))), -1),
        "averaged": r * r.mean(1, keepdim=True).flip(2),
    }


def schedule(seed, systems, steps):
    require(systems.shape == (1536, 2, 7), "training catalog shape")
    g = np.random.default_rng(STREAM + seed)
    rows = np.tile(np.arange(16, dtype=np.uint32).repeat(2), 3)
    for i in range(steps):
        b = 3 + i % 2
        ix = g.integers(len(systems), size=3)
        inputs = np.repeat(systems[ix], 16, axis=0).reshape(96, 7)
        noise = g.gumbel(size=(b, 96, 7)).astype(np.float32)
        order = np.stack([g.permutation(16) for _ in ix])
        yield b, ix, inputs, rows, noise, order


def configuration(seed, method, panels, steps):
    return dict(
        study="correspondence",
        protocol=plan(),
        mode=method,
        seed=seed,
        stream=STREAM,
        steps=steps,
        systems=3,
        batch=96,
        horizons=[3, 4],
        lr=0.005,
        cap=1.0,
        entropy=0.005,
        baseline=0.5,
        bank=digest(BANK),
        population=sha256(panels.tobytes()).hexdigest(),
        sources={
            fn: digest(Path(__file__).parents[1] / fn)
            for fn in ("correspondence/train.py", "smol.py", "train.py", "kernels.cpp")
        },
    )


def fit(folder, seed, method, bank, systems, steps, *, refit=False):
    spec = configuration(seed, method, systems, steps)
    name = folder / "weights" / f"{method}-{seed}"
    log = name.with_suffix(".jsonl")
    archive = name.with_suffix(".npz")
    weights = name.with_suffix(".safetensors")
    logged = log.is_file()
    require(not refit or logged, "refit mode requires a completed run")
    if logged:
        expected, history, arrays = checked_run(name, spec)
        if not refit:
            print(name.name, "checked existing run", flush=True)
            return history[-1]["exposure"]

    policy = scoring("smol", seed, bank)
    opt = torch.optim.Adam(policy.parameters(), lr=spec["lr"])
    baseline = {b: spec["baseline"] for b in spec["horizons"]}
    rec = {
        "indices": np.empty((steps, 3), np.uint16),
        "permutation": np.empty((steps, 3, 16), np.uint8),
        "tests": np.full((steps, 96, 4), -2, np.int8),
        "reward": np.empty((steps, 96), np.uint8),
        "multiplier": np.empty((steps, 96), np.float32),
    }
    snapshots = [{"config": spec}]
    exposure, trace = sha256(), sha256()
    start, clock = time.process_time(), time.perf_counter()
    measurements = 0
    accum = np.zeros(7)
    count = 0
    for i, draw in enumerate(schedule(seed, systems, steps)):
        b, ix, cols, rows, noise, order = draw
        exposure.update(bytes([b]))
        for x in draw[1:]:
            exposure.update(x.tobytes())
        r, lp, ent, tests, _ = journey(policy, "smol", 16, cols, rows, b, torch.from_numpy(noise))
        vectors = credits(r.reshape(3, 16, 2), torch.from_numpy(order))
        y = vectors[method].reshape(-1)
        scale = y - baseline[b]
        loss = -(lp * scale + spec["entropy"] * ent).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), spec["cap"], error_if_nonfinite=True
        )
        if not i:
            rec["gradient"] = parameters(policy).numpy().copy()
        opt.step()
        baseline[b] = 0.95 * baseline[b] + 0.05 * y.mean().item()
        rec["indices"][i] = ix
        rec["permutation"][i] = order
        rec["tests"][i, :, :b] = tests
        rec["reward"][i] = r.numpy()
        rec["multiplier"][i] = scale.numpy()
        trace.update(tests.tobytes() + r.numpy().tobytes() + scale.numpy().tobytes())
        measurements += int((tests >= 0).sum())
        accum += [
            r.mean().item(),
            vectors["aligned"].mean().item(),
            y.mean().item(),
            ent.mean().item(),
            loss.item(),
            gn.item(),
            float(gn > spec["cap"]),
        ]
        count += 1
        j = i + 1
        if j == 1 or j % 32 == 0 or j == steps:
            metrics = dict(
                zip(
                    ("marginal", "joint", "credit", "entropy", "loss", "norm", "clipped"),
                    (accum / count).tolist(),
                    strict=True,
                )
            )
            metrics.update(
                step=j,
                window=count,
                measurements=measurements,
                episodes=96 * j,
                exposure=exposure.hexdigest(),
                trace=trace.hexdigest(),
            )
            if logged:
                require(
                    all(history[len(snapshots)][k] == v for k, v in metrics.items()),
                    "optimization diverged",
                )
            metrics.update(cpu=time.process_time() - start, wall=time.perf_counter() - clock)
            snapshots.append(metrics)
            accum.fill(0)
            count = 0

    if logged:
        require(
            set(arrays) == set(rec) and all(np.array_equal(v, arrays[k]) for k, v in rec.items()),
            "changed trajectory, gradient or draw",
        )
        require(
            all(torch.equal(v, expected.state_dict()[k]) for k, v in policy.state_dict().items()),
            "final weights changed",
        )
    else:
        write_npz(archive, **rec)
        if not weights.exists():
            save_file(policy.state_dict(), str(weights), metadata={"config": canonical(spec)})
        saved, meta = restore(weights)
        require(
            json.loads(meta["config"]) == spec
            and all(torch.equal(v, saved.state_dict()[k]) for k, v in policy.state_dict().items()),
            "checkpoint round trip failed",
        )
        snapshots[-1].update(weights=digest(weights), archive=digest(archive))
        with log.open("x") as file:
            for row in snapshots:
                print(canonical(row), file=file)
    print(
        name.name,
        steps,
        "refit" if logged else "fitted",
        round(snapshots[-1]["cpu"], 3),
        "CPU s",
        round(snapshots[-1]["wall"], 1),
        "wall s",
        flush=True,
    )
    return exposure.hexdigest()


def run(folder, *, smoke=False, refit=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n, systems = read_pairs(DATA / "matched.jsonl.gz")
    require(n == 16 and len(SEEDS) == 12, "wrong study settings")
    bank = load_bank(BANK)
    for seed in (673,) if smoke else SEEDS:
        receipts = [
            fit(folder, seed, method, bank, systems, 8 if smoke else 384, refit=refit)
            for method in MODES
        ]
        require(len(set(receipts)) == 1, "draw schedules differ between conditions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    run(args.folder, smoke=args.smoke, refit=args.refit)
