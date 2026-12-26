"""Reconstruct all hidden-setting training traces before inspecting any study output."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import torch

from . import EXACT, METHODS, PLAN, SEEDS, TRAIN, digest, require, target
from .actor import bank, cpu, initialize, integrate, play, scores
from .circuits import training
from .geometry import geometry
from .streams import draw_arrays, schedule

MODULES = ("__init__", "actor", "circuits", "geometry", "optimizer", "streams")


def arrays(params):
    return {k: x.detach().numpy().copy() for k, x in params.items()}


def manifest(payload):
    return {k: [list(x.shape), x.dtype.str, sha256(x.tobytes()).hexdigest()]
            for k, x in payload.items()}


def compare(have, expected, label):
    require(have.keys() == expected.keys(), label, "array inventory")
    for k in have:
        require(have[k] == expected[k], label, k, "different tensor")


def prepare(pilot):
    circuits, summary = training()
    table = geometry(circuits[:64] if pilot else circuits)
    regular = bank(table, False)
    masked = bank(table, True)
    for a, b in zip(regular.features, masked.features, strict=True):
        require(torch.equal(a[..., :2], b[..., :2]) and torch.equal(a[..., 4:], b[..., 4:]),
                "changed features outside the alignment ablation")
    for k in ("legal", "masses"):
        for a, b in zip(getattr(regular, k), getattr(masked, k), strict=True):
            require(torch.equal(a, b), "changed environment", k)
    return summary, table, (regular, masked)


def fit(seed, method, data, stream):
    """Direct Stochastic Computation Graph optimization for the selected credit."""
    params = initialize(seed)
    adam = torch.optim.Adam(params.values(), lr=0.005, foreach=False)
    schedule_ids, names, gumbels = map(torch.from_numpy, stream)
    outcomes, objectives, norms = [], [], []
    choices, coefficients, centers = [], [], []
    trace = {}
    center = 0.5
    criterion = target(method)
    for i, ids in enumerate(schedule_ids):
        batch = data.select(ids)
        adam.zero_grad(set_to_none=True)
        logits = scores(params, batch.features)
        if method in EXACT:
            outcome = integrate(logits, batch, criterion)
            loss = -outcome.mean()
        else:
            sequence, outcome, logp = play(logits, batch, criterion, names[i], gumbels[i])
            advantage = outcome-center
            if method == "partner":
                partner = torch.arange(len(outcome)) ^ 1
                advantage = advantage - 0.5*advantage[partner]
            loss = -(logp*advantage).mean()
            choices.append(sequence.numpy().astype(np.int8))
            centers.append(center)
            coefficients.append(advantage.numpy())
            center = center*0.95 + outcome.mean().item()*0.05
        loss.backward()
        magnitude = torch.nn.utils.clip_grad_norm_(params.values(), max_norm=1.0,
                                                   error_if_nonfinite=True, foreach=False)
        if i == 0 or i == len(schedule_ids)-1:
            trace["first" if i == 0 else "last"] = np.concatenate(
                [p.grad.numpy().ravel() for p in params.values()]
            )
        adam.step()
        outcomes.append(outcome.detach().numpy())
        objectives.append(loss.item())
        norms.append(magnitude.item())
    trace.update(rewards=np.stack(outcomes), norm=np.array(norms), loss=np.array(objectives))
    if choices:
        trace.update(actions=np.stack(choices), multiplier=np.stack(coefficients),
                     baseline=np.array(centers))
    return {"fit": manifest(arrays(params)), "training": manifest(trace)}


def config(seed, method, stream):
    return {
        "plan": PLAN, "training": TRAIN, "method": method, "seed": seed,
        "sources": {f: digest(Path(__file__).with_name(f+".py")) for f in MODULES},
        "schedule": manifest(draw_arrays(stream)), "initial": manifest(arrays(initialize(seed))),
        "torch": str(torch.__version__), "numpy": np.__version__,
    }


def refit(seed, method, banks, stream, cache=None):
    meta = config(seed, method, stream)
    path = None if cache is None else cache / f"{method}-{seed}.json"
    if path is not None and path.exists():
        saved = json.loads(path.read_bytes())
        require(saved["config"] == meta, "private refit metadata changed", path)
        return saved
    start = process_time()
    reconstructed = fit(seed, method, banks[int(method == "masked")], stream)
    require(meta == config(seed, method, stream), "changed inputs")
    result = {"config": meta, **reconstructed}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        with temporary.open("x", encoding="utf8") as file:
            json.dump(result, file, sort_keys=True)
        require(json.loads(temporary.read_bytes()) == result, "truncated refit")
        temporary.rename(path)
    print(f"Reconstructed {method}-{seed} in {process_time()-start:.3f} CPU s", file=sys.stderr,
          flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--seeds", type=int, choices=SEEDS, nargs="+")
    args = p.parse_args()
    cpu()
    _, _, banks = prepare(args.pilot)
    seeds = [257] if args.pilot else (args.seeds or SEEDS)
    for seed in seeds:
        inputs = schedule(seed)
        for method in METHODS:
            refit(seed, method, banks, inputs, args.cache)


if __name__ == "__main__":
    main()
