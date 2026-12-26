"""Fit all 168 policies from the plan and training census, without consulting an archive."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import process_time

import numpy as np
import torch

from tools.bindingfit import PROJECTION, ROOT, digest, require
from tools.bindingfit.net import cpu, create, encode, expected, sample
from tools.bindingfit.optimizer import arrays, manifest
from tools.bindingfit.population import audit, project_counts, training
from tools.bindingfit.streams import lanes, next_ranks, pins
from tools.bindingfit.streams import sample as noise

from . import DESIGN, MODES, PLAN, POOLS, SEEDS, pool
from .actor import scores

SOURCES = {
    "bindingfit": ("__init__", "population", "streams", "net", "optimizer"),
    "poolingfit": ("__init__", "actor", "optimizer"),
}


def prepare():
    """Use the earlier census reader and verify the extra all-splits property here."""
    require(digest(DESIGN / "PROTOCOL.md") == PLAN, "study plan drift")
    weights, words = training()
    tables = project_counts(words)
    geometry = audit(weights, tables)
    available = np.min(tables.two, axis=-1) > 0
    expected_mask = ~np.eye(5, dtype=bool)[None, :, None, :]
    require(np.all(available == expected_mask), "unexpected legal set in training")
    data = encode(tables, "joint")
    require(torch.equal(data.middle, data.opening[..., :4]), "second-head information")
    return weights, words, data, geometry


def schedule(seed, weights):
    """Regenerate the raw random stream under the new seed schedule."""
    require(seed == 233 or seed in SEEDS, "optimization seed")
    n = 8 if seed == 233 else 512
    slots = 32*n
    generator = np.random.PCG64(seed + 8100000)
    ranks = lanes(generator)
    urn = np.repeat(np.arange(len(weights)), weights.astype(np.int64))
    picks = urn[next_ranks(ranks, len(urn), slots)].reshape(n, 32)
    names = next_ranks(ranks, 16, slots).reshape(n, 32)
    draws = noise(generator, 30*slots).reshape(n, 64, 3, 5)
    return picks, names, draws


def optimize(seed, method, words, data, stream):
    """Reconstruct the fit, including independent Monte Carlo action sampling."""
    rows, names, noise_values = stream
    params = create(seed)
    opt = torch.optim.Adam(params.values(), foreach=False, lr=0.005)
    selected = np.repeat(2*rows, 2, axis=1)
    selected[:, 1::2] += 1
    menus = torch.tensor(words, dtype=torch.long)
    targets = torch.from_numpy(names.repeat(2, axis=1))
    perturbations = torch.from_numpy(noise_values)
    rewards, losses, raw_norms, baselines, multipliers, paths = [], [], [], [], [], []
    snapshots = {}
    center = 0.5
    rule = pool(method)
    hist = torch.zeros(5, dtype=torch.int64) if rule == "max" else None
    for i, ids in enumerate(torch.from_numpy(selected)):
        x = data.batch(ids)
        opt.zero_grad(set_to_none=True)
        policy = scores(params, x, rule, hist)
        if method in POOLS:
            reward = expected(policy, x)
            loss = -reward.mean()
        else:
            tests, reward, likelihood = sample(policy, x, menus[ids], targets[i], perturbations[i])
            advantage = reward - center
            if method == "partner":
                advantage = advantage - 0.5*advantage[torch.arange(64) ^ 1]
            loss = -(likelihood*advantage).mean()
            baselines.append(center)
            multipliers.append(advantage.numpy())
            paths.append(tests.numpy().astype(np.int8))
            center = 0.95*center + 0.05*reward.mean().item()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, foreach=False,
                                             error_if_nonfinite=True)
        if i in (0, len(rows)-1):
            snapshots[f"gradient_{i}"] = np.concatenate([v.grad.numpy().ravel()
                                                         for v in params.values()])
        opt.step()
        losses.append(loss.item())
        raw_norms.append(norm.item())
        rewards.append(reward.detach().numpy())
    trace = {"loss": np.array(losses), "norm": np.array(raw_norms),
             "reward": np.stack(rewards), **snapshots}
    if paths:
        trace.update(tests=np.stack(paths), baseline=np.array(baselines),
                     multiplier=np.stack(multipliers))
    if hist is not None:
        require(not hist[0].item() and hist.sum().item() == len(rows)*64*5*2*12,
                "count of coordinate maxima")
    return {"fit": manifest(arrays(params)), "training": manifest(trace),
            "maximum_counts": hist.tolist() if hist is not None else []}


def config(seed, method, stream):
    source = {f"{sub}/{name}.py": digest(ROOT / f"tools/{sub}/{name}.py")
              for sub, names in SOURCES.items() for name in names}
    return {"plan": PLAN, "census": PROJECTION, "method": method, "seed": seed,
            "updates": len(stream[0]), "schedule": pins(stream), "sources": source,
            "torch": str(torch.__version__), "numpy": np.__version__}


def refit(seed, method, words, data, stream, cache=None):
    """Store fingerprints only. Interruptions cannot turn an incomplete fit into a hit."""
    meta = config(seed, method, stream)
    item = None if cache is None else cache / f"{method}-{seed}.json"
    if item is not None and item.exists():
        saved = json.loads(item.read_bytes())
        require(saved["config"] == meta, "cache for different input or code", item)
        return saved
    started = process_time()
    result = {"config": meta, **optimize(seed, method, words, data, stream)}
    require(config(seed, method, stream) == meta, "input changed while fitting")
    if item is not None:
        item.parent.mkdir(exist_ok=True, parents=True)
        part = item.with_suffix(".part")
        with part.open("x", encoding="utf8") as out:
            json.dump(result, out, sort_keys=True)
        require(json.loads(part.read_bytes()) == result, "truncated fingerprint")
        part.rename(item)
    print(f"Reconstructed {method}-{seed} in {process_time()-started:.3f} CPU s",
          file=sys.stderr, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="fresh or previously verified local directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--seeds", type=int, choices=SEEDS, nargs="+")
    opts = parser.parse_args()
    cpu()
    weights, words, data, _ = prepare()
    seeds = [233] if opts.pilot else (opts.seeds or SEEDS)
    for seed in seeds:
        draws = schedule(seed, weights)
        results = {k: refit(seed, k, words, data, draws, opts.cache) for k in MODES}
        for field in ("fit", "training"):
            require(results["mean"][field] == results["eligible"][field],
                    "expected identical training across the two uniform pools", seed, field)


if __name__ == "__main__":
    main()
