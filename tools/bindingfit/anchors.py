"""Distinguish local derivative errors from accumulated optimization divergence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import FOLDER, MODES, SEEDS, VIEWS, require
from .backprop import manual
from .literal import objective
from .net import cpu, create, encode, expected, predict, sample
from .numpyfit import features, integrated, load, parameters
from .optimizer import arrays, compare, manifest
from .population import project_counts, training
from .streams import schedule


def check(folder, seed, method):
    """Use the same weights at every gradient check and the same inputs to both Adams."""
    cpu()
    masses, words = training()
    tables = project_counts(words)
    view = method if method in VIEWS else "joint"
    data = encode(tables, view)
    key = f"{method}-{seed}"
    recorded = load(folder, "training/" + key)
    final = load(folder, "fit/" + key)
    params = create(seed)
    opt = torch.optim.Adam(params.values(), lr=0.005, foreach=False)
    theta, _ = parameters(arrays(params))
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    indices, names, noise = schedule(seed, masses)
    center = 0.5
    errors = {}
    clipped = []

    def measure(field, one, other):
        gap = float(np.abs(one-other).max())
        require(gap <= 2.e-12, "disagreement at matched weights or gradients", key, field, gap)
        errors[field] = max(gap, errors.get(field, 0.0))

    for i in range(len(indices)):
        ids = (2*indices[i, :, None] + np.array([0, 1])).ravel()
        batch = data.batch(ids)
        opt.zero_grad(set_to_none=True)
        outputs = predict(params, batch)
        z, adjoint = manual(arrays(params), features(tables, ids, view), lookup=True)

        if method in VIEWS:
            win = expected(outputs, batch)
            loss = -win.mean()
            calc = integrated(z, tables.three[ids])
        else:
            rows = names[i].repeat(2)
            acts, win, likelihood = sample(
                outputs, batch, torch.tensor(words[ids], dtype=torch.long),
                torch.from_numpy(rows), torch.from_numpy(noise[i])
            )
            advantage = win - center
            if method == "partner":
                advantage = advantage - 0.5*advantage[torch.arange(64) ^ 1]
            loss = -(likelihood*advantage).mean()
            calc = objective(words[ids], z, method, rows, noise[i], center)
            require(np.array_equal(acts.numpy(), calc.actions), "actions", i)
            require(np.array_equal(advantage.numpy(), calc.multiplier), "credit", i)
            center = 0.95*center + 0.05*win.mean().item()
        loss.backward()
        grad = adjoint(calc.gradient)
        norm, clipped_grad = grad.checked(params)
        raw = np.concatenate([x.grad.numpy().ravel() for x in params.values()])
        reference_norm = torch.nn.utils.clip_grad_norm_(
            params.values(), 1., error_if_nonfinite=True, foreach=False
        ).item()
        g = np.concatenate([x.grad.numpy().ravel() for x in params.values()])

        require(np.array_equal(recorded["reward"][i], win.detach().numpy()), "reward trace", i)
        require(loss.item() == recorded["loss"][i], "loss trace", i)
        require(reference_norm == recorded["norm"][i], "norm trace", i)
        if reference_norm + 1.e-6 > 1.:
            clipped.append(i)
        measure("reward", calc.wins, win.detach().numpy())
        measure("loss", np.float64(calc.loss), loss.item())
        measure("raw_gradient", grad.vector(params), raw)
        measure("norm", np.float64(norm), reference_norm)
        measure("clipped_gradient", clipped_grad, g)

        # Drive a separate NumPy parameter trajectory with the exact clipped
        # gradients. No resetting between steps. This isolates optimizer error.
        m = 0.9*m + 0.1*g
        v = 0.999*v + 0.001*g*g
        first = m / (1-0.9**(i+1))
        second = v / (1-0.999**(i+1))
        theta -= 0.005 * first / (np.sqrt(second) + 1.e-8)
        opt.step()
        measured, _ = parameters(arrays(params))
        measure("adam_parameters", theta, measured)
    compare(manifest(arrays(params)), manifest(final), key)
    return {"method": method, "seed": seed, "updates": len(indices), "clipped_steps": clipped,
            "max_absolute_errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--method", choices=MODES, default="total")
    args = parser.parse_args()
    print(json.dumps(check(args.folder, args.seed, args.method), indent=2, sort_keys=True))
