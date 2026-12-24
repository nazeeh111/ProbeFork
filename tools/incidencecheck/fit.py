"""Regenerate all optimization draws, gradients, traces and fitted parameters."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from . import require
from .core import cpu, initial, logits, moments

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "incidence"
TRAINING = ROOT / "results" / "datasets" / "matched.jsonl.gz"
DESIGN = ROOT / "experiments" / "incidence"
PROTOCOL = "53b10675de0afc7305609fdff2b67eef9e075d63c658564daa6607181577eb84"
POLICY = "ab6ffb381e2a98bd4f8313d355c497e7861b1e957963122e2214c599de987874"
COHORTS = "d40a9bd70f5ef2e26dbb3f11f7e2ae668ecf98885919d97ae51113366bf343f6"
POPULATION = "08e0d6c3f4215b4cff267cfb6b8d020eadfa11b2dbc3ab3e7515dc83a680cebc"
SEEDS = tuple(range(18101, 18117))
MODES = ("paired", "own", "pooled")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    for path, expected in (
        (DESIGN / "PROTOCOL.md", PROTOCOL),
        (DESIGN / "policy.py", POLICY),
        (DESIGN / "cohorts.json", COHORTS),
        (TRAINING, POPULATION),
    ):
        require(digest(path) == expected, str(path))
    with gzip.open(TRAINING, "rt", encoding="utf8") as src:
        pairs = np.array(
            [[r["columns"][a] for a in ("left", "right")] for r in map(json.loads, src)],
            dtype=np.uint32,
        )
    require(pairs.shape == (1536, 2, 7) and pairs.max() < 65536, "training population")
    return pairs


def read(folder, mode, seed):
    require(mode in MODES and seed in (*SEEDS, 408), "unexpected fit")
    base = folder / "weights" / f"{mode}-{seed}"
    log = [json.loads(x) for x in base.with_suffix(".jsonl").read_text().splitlines()]
    n = 8 if seed == 408 else 384
    spec = {
        "seed": seed,
        "mode": mode,
        "steps": n,
        "parameters": 1645,
        "pairs": 48,
        "population": POPULATION,
        "protocol": PROTOCOL,
        "policy": POLICY,
        "budget": [3, 4],
        "alpha": 0 if mode == "own" else 0.5,
        "entropy": 0.005,
        "lr": 0.005,
    }
    require(len(log) == n + 1 and log[0] == {"config": spec}, f"design {mode}-{seed}")
    npz, net = base.with_suffix(".npz"), base.with_suffix(".safetensors")
    require(log[-1]["archive"] == digest(npz), f"trace fingerprint {mode}-{seed}")
    require(log[-1]["weights"] == digest(net), f"checkpoint fingerprint {mode}-{seed}")
    for key in ("cpu", "wall"):
        require(0 < log[-1][key] < math.inf, "invalid duration")
    with safe_open(str(net), framework="pt") as archive:
        require(json.loads(archive.metadata()["config"]) == spec, "parameter metadata")
        names = archive.keys()
        weights = {k: archive.get_tensor(k) for k in names}
    with np.load(npz, allow_pickle=False) as src:
        arrays = {k: src[k] for k in src.files}
    return log[1:], arrays, weights


def rollout(weights, pooled, cols, truth, draws):
    steps, count, _ = draws.shape
    choices = np.full((count, 4), -1, dtype=np.int8)
    state = np.full(count, 65535, dtype=np.uint32)
    row = np.arange(count)
    score = entropy = 0
    # Given this truth, each test keeps one of two bit masks.
    keep = np.where((cols >> truth[:, None]) & 1, cols, 65535 ^ cols)
    for t in range(steps):
        data = moments(cols, state, steps - t, first_only=pooled)
        active = data.mask.any(1)
        pred = logits(weights, data, pooled)
        action = torch.argmax(pred.detach() + torch.from_numpy(draws[t]), 1)
        lp = pred.log_softmax(dim=-1)
        score = score + active * torch.gather(lp, 1, action[:, None])[:, 0]
        entropy = entropy - active * (lp.exp() * lp).sum(1)
        choices[:, t] = np.where(active.numpy(), action.numpy(), -1)
        state &= keep[row, action.numpy()]
    # Equality with the complete response class of the sampled truth.
    reward = (state == np.bitwise_and.reduce(keep, axis=1)).astype(np.uint8)
    return choices, state, reward, score, entropy


def same(actual, saved):
    return (
        actual.shape == saved.shape
        and actual.dtype == saved.dtype
        and actual.tobytes() == saved.tobytes()
    )


def verify_one(folder, pairs, mode, seed):
    records, traces, fitted = read(folder, mode, seed)
    rng = np.random.default_rng(seed + 934503)
    weights = initial(seed)
    require(set(weights) == set(fitted), "parameter names")
    optimizer = torch.optim.Adam(list(weights.values()), lr=0.005)
    centers = {3: 0.5, 4: 0.5}
    exposure, history = sha256(), sha256()
    purchases = 0
    expected_shapes = {
        "ids": (48,),
        "truth": (96,),
        "tests": (96, 4),
        "live": (96,),
        "reward": (96,),
        "multiplier": (96,),
    }
    require(set(traces) == {*expected_shapes, "gradient"}, "trace fields")
    for k, shape in expected_shapes.items():
        require(traces[k].shape == (len(records), *shape), f"shape {k}")
    for i, record in enumerate(records):
        here = f"{mode}-{seed} update {i + 1}"
        budget = 3 + i % 2
        indices = rng.integers(len(pairs), size=48)
        cols = pairs[indices].reshape(96, 7)
        truth = np.repeat(rng.integers(16, size=48, dtype=np.uint32), 2)
        noise = rng.gumbel(size=(budget, 96, 7)).astype(np.float32)
        rng.integers(1, 48)  # Draw used by the earlier shuffled arm.
        for arr in (indices, cols, truth, noise):
            exposure.update(arr.tobytes())
        require(record["exposure"] == exposure.hexdigest(), f"{here} draws")
        choices, state, reward, score, entropy = rollout(
            weights, mode == "pooled", cols, truth, noise
        )
        centered = torch.from_numpy(reward).float() - centers[budget]
        paired = centered.view(48, 2).flip(1).flatten()
        multiplier = centered if mode == "own" else centered - paired * 0.5
        loss = -(score * multiplier + 0.005 * entropy).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0, error_if_nonfinite=True)
        if i == 0:
            grad = np.concatenate([p.grad.numpy().ravel() for p in weights.values()])
            require(same(grad, traces["gradient"]), f"{here} clipped gradient")
        optimizer.step()
        arrays = (indices, truth, choices, state, reward, multiplier.numpy())
        for name, arr in zip(expected_shapes, arrays, strict=True):
            require(same(arr, traces[name][i]), f"{here} {name}")
            history.update(arr.tobytes())
        mean = torch.from_numpy(reward).float().mean().item()
        measured = int((choices >= 0).sum())
        item = {
            "step": i + 1,
            "budget": budget,
            "reward": mean,
            "baseline": centers[budget],
            "entropy": entropy.mean().item(),
            "loss": loss.item(),
            "norm": norm.item(),
            "measured": measured,
            "trace": history.hexdigest(),
            "exposure": exposure.hexdigest(),
        }
        for k, v in item.items():
            require(v == record[k], f"{here} {k}: {v} vs {record[k]}")
        extra = {"cpu", "wall", "archive", "weights"} if i == len(records) - 1 else set()
        require(set(record) == set(item) | extra, f"{here} fields")
        centers[budget] = 0.95 * centers[budget] + 0.05 * mean
        purchases += measured
    for k, p in weights.items():
        require(same(p.detach().numpy(), fitted[k].numpy()), f"{mode}-{seed} {k}")
    return {
        "seed": seed,
        "mode": mode,
        "updates": len(records),
        "purchases": purchases,
        "exposure": exposure.hexdigest(),
        "trace": history.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=RESULTS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    require(not (args.smoke and args.seeds), "pilot has a separate seed")
    cpu()
    pairs = inputs()
    for seed in (408,) if args.smoke else (args.seeds or SEEDS):
        for mode in args.modes:
            start = time.process_time()
            record = verify_one(args.folder, pairs, mode, seed)
            print(json.dumps(record | {"cpu": time.process_time() - start}), flush=True)


if __name__ == "__main__":
    main()
