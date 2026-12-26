"""Recreate fits independently before opening the training logs or outcomes."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import torch

from . import MODES, PLAN, PROJECTION, SEEDS, VIEWS, digest, require
from .net import cpu, create, encode, expected, predict, sample
from .population import audit, project_counts, training
from .streams import pins, schedule


def arrays(parameters):
    return {k: x.detach().numpy().copy() for k, x in parameters.items()}


def run(seed, method, data, words, stream):
    """Compute every training metric without reading the producer's tables."""
    ids, names, noise = stream
    n = len(ids)
    weights = create(seed)
    params = list(weights.values())
    opt = torch.optim.Adam(params, lr=0.005, foreach=False)
    trace = {}
    rate, cost, scale, chosen, gradient, log, norms = [], [], [], [], {}, [], []
    first = torch.as_tensor(ids, dtype=torch.long).repeat_interleave(2, 1)*2
    first[:, 1::2] += 1
    menus = torch.from_numpy(words.astype(np.int64))
    rows = torch.from_numpy(names.repeat(2, axis=1))
    g = torch.from_numpy(noise)
    mates = torch.arange(64) ^ 1
    center = 0.5
    for i, select in enumerate(first):
        batch = data.batch(select)
        opt.zero_grad(set_to_none=True)
        scores = predict(weights, batch)
        if method in VIEWS:
            win = expected(scores, batch)
            objective = -win.mean()
        else:
            acts, win, likelihood = sample(scores, batch, menus[select], rows[i], g[i])
            own = win - center
            credit = own if method == "sampled" else own - 0.5*own[mates]
            chosen.append(acts.numpy().astype(np.int8))
            cost.append(center)
            scale.append(credit.numpy())
            objective = -(likelihood * credit).mean()
            center = center*0.95 + win.mean().item()*0.05
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1., error_if_nonfinite=True,
                                             foreach=False)
        if i == 0 or i == n-1:
            gradient[f"gradient_{i}"] = np.concatenate([x.grad.numpy().ravel() for x in params])
        opt.step()
        rate.append(win.detach().numpy())
        log.append(objective.item())
        norms.append(norm.item())
    trace.update(reward=np.array(rate), loss=np.array(log), norm=np.array(norms), **gradient)
    if chosen:
        trace.update(tests=np.stack(chosen), multiplier=np.stack(scale), baseline=np.array(cost))
    return arrays(weights), trace


def fingerprint(arr):
    """Include each array's shape and scalar type in addition to its byte digest."""
    return [list(arr.shape), arr.dtype.str, sha256(arr.tobytes()).hexdigest()]


def manifest(bank):
    return {name: fingerprint(value) for name, value in bank.items()}


def source():
    names = ("__init__", "optimizer", "population", "net", "streams")
    return {stem: digest(Path(__file__).with_name(stem+".py")) for stem in names}


def build(weights, words):
    panels = project_counts(words)
    summary = audit(weights, panels)
    inputs = {view: encode(panels, view) for view in VIEWS}
    total = inputs["total"].opening
    require(torch.equal(total[::2], total[1::2]), "Total differs by instrument")
    return summary, inputs


def compare(actual, expected, label):
    require(set(actual) == set(expected), label, "wrong tensor names")
    for key in actual:
        require(actual[key] == expected[key], label, key, "different array")


def config(seed, method, draws):
    return {
        "protocol": PLAN, "projection": PROJECTION, "seed": seed, "method": method,
        "stream": pins(draws), "updates": len(draws[0]), "checks": source(),
        "numpy": np.__version__, "torch": str(torch.__version__),
    }


def replay(seed, method, words, draws, inputs, cache=None):
    """Recompute one complete fit, or reuse a matching digest from a trusted local run."""
    meta = config(seed, method, draws)
    file = cache / f"{method}-{seed}.json" if cache is not None else None
    if file is not None and file.exists():
        info = json.loads(file.read_bytes())
        require(info.get("config") == meta, file, "stale private refit record")
        return info
    start = process_time()
    state, trace = run(seed, method, inputs[method if method in VIEWS else "joint"], words, draws)
    out = {"config": meta, "fit": manifest(state), "training": manifest(trace)}
    require(meta == config(seed, method, draws), "run inputs changed")
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        with part.open("x", encoding="utf8") as stream:
            json.dump(out, stream, sort_keys=True)
        require(json.loads(part.read_bytes()) == out, "cache truncation")
        part.rename(file)
    print(f"Reconstructed {method}-{seed} in {process_time()-start:.3f} CPU s", file=sys.stderr,
          flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="fresh or matching private digest directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true", help="exercise the eight-update control")
    group.add_argument("--seeds", type=int, choices=SEEDS, nargs="+")
    a = parser.parse_args()
    cpu()
    weights, words = training()
    _, inputs = build(weights, words)
    requested = (233,) if a.pilot else (a.seeds or SEEDS)
    for seed in requested:
        draws = schedule(seed, weights, 8 if a.pilot else 512)
        for method in MODES:
            replay(seed, method, words, draws, inputs, a.cache)


if __name__ == "__main__":
    main()
