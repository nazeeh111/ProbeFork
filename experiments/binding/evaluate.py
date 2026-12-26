"""Exhaust all representative arms and tie priorities with frozen fitted policies."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch

from experiments.merge import load, write_npz

from .data import (HERE, MODES, PAIRS, PROTOCOL, SEEDS, SETS, STEPS, VIEWS, Population, digest,
                   equality, plan, population, project, require)
from .policy import encode, make
from .scoring import BASELINES, Game, build, tied
from .train import save_json, source, validate_fit


def load_all(folder, pilot):
    code = source()
    info = json.loads((folder / "design.json").read_bytes())
    require(info["protocol"] == PROTOCOL and info["scripts"] == code and info["pilot"] == pilot,
            "training protocol, scripts or run type")
    steps = 8 if pilot else STEPS
    models, hashes = {}, {}
    for seed in ((233,) if pilot else SEEDS):
        for mode in ("initial", *MODES):
            if mode != "initial":
                validate_fit(folder, seed, mode, steps)
            key = f"{mode}:{seed}"
            file = folder / f"fit/{mode}-{seed}.npz"
            network = make(seed)
            state = {k: torch.from_numpy(v) for k, v in load(file).items()}
            for name, v in network.state_dict().items():
                w = state[name]
                require(w.shape == v.shape and v.dtype == w.dtype and torch.isfinite(w).all(),
                        "damaged parameter", name)
                if mode == "initial":
                    require(torch.equal(v, w), "wrong initialization", key, name)
            network.load_state_dict(state, strict=True)
            models[key] = network.eval()
            hashes[key] = digest(file)
    require(len(models) == (6 if pilot else 96), "model count")
    return models, hashes


def rounded(x):
    scores = np.rint(1e6*x.numpy())
    require(np.isfinite(scores).all() and np.abs(scores).max() < 2**31, "logit range")
    return np.ascontiguousarray(scores, dtype=np.int32)


def first_score(model, root, chunk=512):
    return rounded(torch.cat([model.root_logits(block) for block in root.split(chunk)]))


@torch.no_grad()
def learned(game, encodings, models):
    """Save quantized logits, and the complete tie sets used at each history."""
    d, m = game.d, game.m
    s = len(models)
    reference = encodings["joint"]
    record = {
        "networks": np.array(list(models)),
        "views": np.array(VIEWS),
        "first": np.empty((s, 3, d, m), np.int32),
        "second": np.empty((s, d, m, 2, m), np.int32),
        "end": np.empty((s, game.n+1, game.n+1), np.int32),
        "fmax": np.empty((s, 3, d), np.uint8),
        "smax": np.empty((s, d, m, 2), np.uint8),
        "emax": np.empty((s, d, m, 2, m, 2), np.uint8),
    }
    sizes = game.counts.sizes
    for idx, model in enumerate(models.values()):
        for j, view in enumerate(VIEWS):
            first = first_score(model, encodings[view].root)
            record["first"][idx, j] = first
            record["fmax"][idx, j] = tied(first, game.legal[0])
        mid = rounded(torch.cat([model.middle(x).squeeze(-1).sum(-1)
                                 for x in reference.second.split(512)]))
        scalar = model.end(reference.basis).squeeze(-1)
        end = rounded(scalar[None, :] + scalar[:, None])
        last = end[sizes[..., 0], sizes[..., 1]]
        record["second"][idx] = mid
        record["end"][idx] = end
        record["smax"][idx] = tied(mid, game.legal[1])
        record["emax"][idx] = tied(last, game.legal[2])
        if idx == 0:
            # Confirm each optimized path is the same network as in training.
            small = reference.take(torch.arange(min(20, d)))
            orig = model(small)
            for full, direct in zip((record["first"][idx, 0], mid, last), orig, strict=True):
                require(np.array_equal(full[:len(direct)], rounded(direct)), "forward mismatch")
    for name in ("first", "fmax"):
        q = record[name][:, VIEWS.index("total")]
        require(np.array_equal(q[:, ::2], q[:, 1::2]), "Total changed an opening")
    return record


def fingerprint(folder, n):
    names = [f"deploy/{n}.npz", f"scores/{n}.npz", f"time/{n}.json"]
    return {name: digest(folder / name) for name in names}


def collect(folder, n, pop, models, native, check):
    start = process_time()
    counts = project(pop.bits)
    same = equality(counts)
    game = Game(pop, counts, native)
    encodings = {v: encode(counts, v) for v in VIEWS}
    ready = process_time()
    game.compare()
    classical = game.classical()
    references = process_time()
    record = learned(game, encodings, models)
    inference = process_time()
    roster = [f"{net}:{v}" for net in models for v in VIEWS] + list(BASELINES)
    trace = np.empty((len(roster), game.d, game.p, 3), dtype=np.uint8)
    for i in range(len(models)):
        for j, view in enumerate(VIEWS):
            action = game.picks[record["fmax"][i, j]]
            if view == "total":
                require(np.array_equal(action[::2], action[1::2]), "priority violation")
            trace[3*i+j] = game.run(action, record["smax"][i], record["emax"][i])
    for i, name in enumerate(BASELINES):
        trace[-len(BASELINES)+i] = classical[name]
    completed = process_time()
    elapsed = dict(projection_and_features=ready-start, exact_and_references=references-ready,
                   network=inference-references, priority_trees=completed-inference)
    destination = folder / f"time/{n}.json"
    if destination.exists() or check:
        baseline = json.loads(destination.read_bytes())
        require(set(baseline) == set(elapsed) and min(baseline.values()) > 0, "timing record")
    else:
        save_json(destination, elapsed)
    score_file = folder / f"scores/{n}.npz"
    path_file = folder / f"deploy/{n}.npz"
    require(not check or (score_file.exists() and path_file.exists()), "missing deployment", n)
    write_npz(score_file, **record)
    write_npz(path_file, ids=pop.ids, weights=pop.weights, bits=pop.bits, names=np.array(roster),
              actions=trace, h=counts.h, n=counts.n, q=game.q, tests=game.cost,
              optional=game.optional, batch=game.batch, same=np.stack([same[v] for v in VIEWS]))
    print("checked" if check else "recorded", n, len(pop.ids), sum(map(int, pop.weights)),
          "representative priority trees", trace.size//3, "CPU", round(completed-start, 3),
          flush=True)
    return fingerprint(folder, n)


def run(folder, *, pilot=False, check=False, sizes=None):
    plan()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    native = build()
    models, weights = load_all(folder, pilot)
    wanted = (16,) if pilot else SETS
    selected = tuple(sizes) if sizes else wanted
    require(set(selected) <= set(wanted) and len(set(selected)) == len(selected), "sizes")
    output = folder / "evaluation.json"
    if check:
        archived = json.loads(output.read_bytes())
    scripts = {k: digest(HERE / k) for k in ("evaluate.py", "play.cpp", "scoring.py")}
    reports = {}
    for n in selected:
        pop = population(n)
        if pilot:
            pop = Population(pop.ids[:12], pop.weights[:12], pop.bits[:24])
        reports[n] = collect(folder, n, pop, models, native, check)
        gc.collect()
    if set(selected) == set(wanted):
        summary = dict(protocol=PROTOCOL, pilot=pilot, steps=8 if pilot else STEPS, pairs=PAIRS,
                       training=source(), evaluation=scripts, weights=weights,
                       results={k: v for items in reports.values() for k, v in items.items()})
        if check:
            require(archived == summary, "deployment or model digest changed")
        else:
            save_json(output, summary)
    elif check:
        for item in reports.values():
            for k, v in item.items():
                require(archived["results"][k] == v, "deployment changed", k)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--sizes", type=int, choices=SETS, nargs="+")
    args = p.parse_args()
    run(args.folder, pilot=args.pilot, check=args.check, sizes=args.sizes)
