"""Recheck optimization with NumPy alone, including Adam.

Use the archived initial parameters. Compute actions, rewards, adjoints, gradient
clipping, moment updates and every later parameter value without PyTorch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import FOLDER, MODES, SEEDS, VIEWS, require
from .backprop import manual
from .literal import objective
from .population import project_counts, training
from .streams import schedule


def features(tables, ids, view):
    n = tables.two[ids].astype(float)
    h = tables.h[ids].astype(float)
    total = h.sum((2, 4), keepdims=True)
    allocation = n * total / tables.n
    s = np.arange(tables.n + 1, dtype=float)
    t = tables.width - 2
    sizes = np.column_stack([s/(1+s), s/(4+s)])
    size = sizes[n.astype(int)]

    def enc(values):
        return np.concatenate((size, (values/(values+1))[..., None],
                               (values/(2*t))[..., None]), -1)

    part = allocation if view == "total" else h
    extra = np.stack(np.broadcast_arrays(part.sum(4, keepdims=True)/(4*t),
                                         part.sum(2, keepdims=True)/(4*t),
                                         total/(8*t)), -1)
    cell = h if view == "joint" else allocation
    return SimpleNamespace(opening=np.concatenate([enc(cell), extra], -1),
                           middle=enc(h), counts=tables.three[ids], final=sizes)


def integrated(scores, sizes):
    """Gradient = prefix probability × local probability × centered success count."""
    two = sizes.sum(-1)[..., 0]
    one = two.sum(-1)[..., 0]
    levels = (one, two, sizes)
    n = int(one[0, 0].sum())
    require((one.sum(-1) == n).all(), "expected a constant menu size")
    m = scores[0].shape[1]
    action = np.arange(m)
    prefix = 1.0
    probs, reach = [], []
    for logits, counts in zip(scores, levels, strict=True):
        mask = counts.min(-1) > 0
        # At a singleton all continuations have the same success count.
        available = mask | ((action == 0) & ~mask.any(-1, keepdims=True))
        x = np.where(available, logits, -np.inf)
        odds = np.exp(x - x.max(-1, keepdims=True))
        p = odds / odds.sum(-1, keepdims=True)
        probs.append(p)
        reach.append(prefix*p)
        prefix = reach[-1][..., None, None]
    scale = len(scores[0]) * n
    gradient = []
    values = (sizes == 1).sum(-1)
    for i in (2, 1, 0):
        mean = (probs[i] * values).sum(-1)
        centered = values - mean[..., None]
        gradient.insert(0, -reach[i] * centered / scale)
        if i:
            values = mean.sum(-1)
    reward = mean / n
    return SimpleNamespace(gradient=gradient, loss=-reward.mean(), wins=reward)


def parameters(initial):
    """Build views of one flattened parameter vector in gradient record order."""
    flat = np.concatenate([x.ravel() for x in initial.values()])
    require(flat.shape == (540,) and flat.dtype == np.float64, "starting parameters")
    values = {}
    offset = 0
    for key, x in initial.items():
        values[key] = flat[offset:offset+x.size].reshape(x.shape)
        offset += x.size
    return flat, values


def replay(method, tables, draws, initial, logged, final):
    indices, names, noise = draws
    n = len(indices)
    view = method if method in VIEWS else "joint"
    theta, weights = parameters(initial)
    first = np.zeros_like(theta)
    second = np.zeros_like(theta)
    center = 0.5
    errors = {}
    clipped = []
    exceeded = {}
    unmatched = 0

    def check(field, computed, target, tol=1.e-8):
        gap = float(np.abs(computed - target).max())
        require(np.isfinite(gap), method, field, "nonfinite difference")
        if gap > tol:
            exceeded.setdefault(field, i)
        errors[field] = max(errors.get(field, 0.0), gap)

    for i in range(n):
        ids = np.repeat(2*indices[i], 2)
        ids[1::2] += 1
        obs = features(tables, ids, view)
        scores, adjoint = manual(weights, obs, lookup=True)
        if method in VIEWS:
            actual = integrated(scores, obs.counts)
        else:
            actual = objective(tables.words[ids], scores, method, names[i].repeat(2), noise[i],
                               center)
        norm, grad = adjoint(actual.gradient).checked(weights)
        check("norm", norm, logged["norm"][i])
        if norm + 1.e-6 > 1:
            clipped.append(i)
        check("loss", actual.loss, logged["loss"][i])
        check("reward", actual.wins, logged["reward"][i])
        if i in (0, n-1):
            check("gradient", grad, logged[f"gradient_{i}"], 2.e-12 if i == 0 else 1.e-8)
        if method not in VIEWS:
            unmatched += int((actual.actions != logged["tests"][i]).any(-1).sum())
            check("actions", actual.actions, logged["tests"][i], 0)
            check("multiplier", actual.multiplier, logged["multiplier"][i], 0)
            check("baseline", center, logged["baseline"][i], 0)
            center = 0.95*center + 0.05*actual.wins.mean()
        first = 0.9*first + 0.1*grad
        second = 0.999*second + 0.001*grad**2
        corrected_first = first / (1-0.9**(i+1))
        corrected_second = second / (1-0.999**(i+1))
        theta -= 0.005 * corrected_first / (np.sqrt(corrected_second) + 1.e-8)
    require(weights.keys() == final.keys(), "checkpoint fields")
    for key, value in weights.items():
        require(value.shape == final[key].shape, "checkpoint shape", key)
        check("parameters", value, final[key])
    return {"max_absolute_errors": errors, "clipped_steps": clipped,
            "first_exceeded_index": exceeded, "different_sampled_histories": unmatched}


def load(folder, key):
    with np.load(folder / (key + ".npz"), allow_pickle=False) as data:
        return dict(data)


def targets(pilot, all_fits):
    if pilot:
        return {233: MODES}
    if all_fits:
        return {seed: MODES for seed in SEEDS}
    # All first-seed conditions plus every fit with an active gradient clip.
    # The additional three are a diagnostic chosen after inspecting logged norms.
    return {SEEDS[0]: MODES, **{s: ("sampled",) for s in (23106, 23112, 23116)}}


def check(folder, pilot, all_fits):
    steps = 8 if pilot else 512
    masses, words = training()
    tables = project_counts(words)
    errors = {}
    sampled = 0
    for seed, methods in targets(pilot, all_fits).items():
        stream = schedule(seed, masses, steps)
        initial = load(folder, f"fit/initial-{seed}")
        for policy in methods:
            key = f"{policy}-{seed}"
            recorded = load(folder, "training/" + key)
            final = load(folder, "fit/" + key)
            errors[key] = replay(policy, tables, stream, initial, recorded, final)
            if policy not in VIEWS:
                sampled += steps * 64
            print(key, "first tolerance violations", errors[key]["first_exceeded_index"],
                  file=sys.stderr, flush=True)
    return {"steps_per_fit": steps, "fits": errors, "sampled_histories_checked": sampled,
            "outside_tolerance": [k for k, v in errors.items() if v["first_exceeded_index"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--all", action="store_true", help="extend the check to every fit")
    parser.add_argument("--strict", action="store_true", help="exit nonzero on tolerance violations")
    args = parser.parse_args()
    report = check(args.folder, args.pilot, args.all)
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.strict and report["outside_tolerance"]:
        raise SystemExit("Some optimization paths exceeded tolerance")
