"""Differentiate the first frozen minibatch in each variance panel by hand.

The NumPy chain rule covers every trainable scalar. It takes the observed
actions, features, reward and baseline as fixed. Compare with a double-precision
autograd pass on the same paths and the three logged float32 gradient norms.
Only sampling and the comparison use torch. No native library is needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from tools import check_contexts as ref

from .exact import check
from .partner_fit import STUDY, inputs
from .verify_variance import FAMILIES, SEEDS, read_panel


def differentiate(state, features, valid, action):
    """Record a scalar encoder and scorer pass, and return its adjoint."""
    a, b, readout, w, bias, v, output_bias = (
        state[key]
        for key in (
            "lora_a.weight",
            "lora_b.weight",
            "readout.weight",
            "scorer.0.weight",
            "scorer.0.bias",
            "scorer.2.weight",
            "scorer.2.bias",
        )
    )
    low = state["gate"] @ a.T
    residual = state["base"] + low @ b.T
    scale = (np.mean(residual**2, axis=1, keepdims=True) + 1e-5) ** -0.5
    hidden = state["norm"] * scale * residual
    raw = hidden @ readout.T
    centered = raw - raw.mean(0)
    spread = (np.mean(centered**2, axis=0) + 1e-6) ** -0.5
    grid = centered * spread
    position = features.astype(float) * 16
    index = np.minimum(position.astype(int), 15)
    fraction = (position - index)[..., None]
    coded = grid[index] * (1 - fraction) + grid[index + 1] * fraction
    design = coded.reshape(-1, 136)
    affine = design @ w.T + bias
    logistic = 1 / (1 + np.exp(-affine))
    activated = affine * logistic
    z = (activated @ v.T + output_bias).reshape(valid.shape)
    z[~valid] = -1e9
    z -= z.max(1, keepdims=True)
    logs = z - np.log(np.exp(z).sum(1, keepdims=True))
    prob = np.exp(logs)
    entropy = -(prob * logs).sum(1, keepdims=True)
    score_deriv = -prob.copy()
    score_deriv[np.arange(len(action)), action] += 1
    entropy_deriv = -prob * (logs + entropy)

    def backward(weights):
        dlogit = -(weights[:, None] * score_deriv + 0.005 * entropy_deriv) / 96
        dy = dlogit.reshape(-1, 1)
        dt = (dy @ v) * logistic * (1 + affine * (1 - logistic))
        dx = (dt @ w).reshape(coded.shape)
        du = np.zeros_like(grid)
        np.add.at(du, index, dx * (1 - fraction))
        np.add.at(du, index + 1, dx * fraction)
        dc = du * spread - centered * np.mean(du * centered, axis=0) * spread**3
        draw = dc - dc.mean(0)
        dh = (draw @ readout) * state["norm"]
        corr = np.mean(dh * residual, axis=1, keepdims=True)
        dr = dh * scale - residual * corr * scale**3
        return {
            "lora_a.weight": (dr @ b).T @ state["gate"],
            "lora_b.weight": dr.T @ low,
            "readout.weight": draw.T @ hidden,
            "scorer.0.weight": dt.T @ design,
            "scorer.0.bias": dt.sum(0),
            "scorer.2.weight": dy.T @ activated,
            "scorer.2.bias": dy.sum(0),
        }

    return backward


@torch.no_grad()
def sample(actor, pairs, horizon, panel):
    """Reproduce the recorded path in original precision before promoting it."""
    rng = np.random.Generator(np.random.PCG64(67002000 + horizon + 934503))
    ids = rng.choice(1536, size=48)
    cols = pairs[ids].reshape(96, 7)
    row = np.repeat(rng.integers(16, size=48, dtype=np.uint32), 2)
    noise = rng.gumbel(size=(horizon, 96, 7)).astype(np.float32)
    other = np.arange(96) ^ 1
    shifted = np.roll(other, -2 * int(rng.integers(1, 48)))
    moves = np.full((96, horizon), -1, dtype=np.int16)
    live = np.full(96, 65535, dtype=np.uint32)
    inputs, masks, actions = [], [], []
    for k, perturbation in enumerate(noise):
        x, valid = ref.inputs(cols, live, horizon - k)
        active = valid.any(1)
        valid[~active, 0] = True
        pick = (ref.logits(actor, x, valid).numpy() + perturbation).argmax(1)
        moves[active, k] = pick[active]
        select = cols[np.arange(96), pick]
        live &= np.where(select >> row & 1, select, 65535 ^ select)
        inputs.append(x.numpy())
        masks.append(valid)
        actions.append(pick)
    cut = cols & live[:, None]
    reward = np.all((cut == 0) | (cut == live[:, None]), axis=1).astype(np.float32)
    tag = sha256()
    for arr in (ids, row, noise, shifted, moves, reward):
        tag.update(arr.tobytes())
    check(tag.hexdigest() == panel["traces"][0], "first trajectory mismatch")
    y = reward.astype(float) - float(panel["baseline"])
    signal = np.stack((y, y - y[other] / 2, y - y[shifted] / 2))
    return (
        np.concatenate(inputs),
        np.concatenate(masks),
        np.concatenate(actions),
        np.tile(signal, horizon),
    )


def comparison(actor, observations, recorded):
    x, legal, action, signals = observations
    actor.double()
    state = {k: t.numpy() for k, t in actor.state_dict().items()}
    chain = differentiate(state, x, legal, action)
    z = ref.logits(actor, torch.from_numpy(x).double(), legal)
    lp = z.log_softmax(1)
    entropy = -(lp.exp() * lp).sum(1)
    chosen = lp[torch.arange(len(action)), action]
    params = dict(actor.named_parameters())
    check(sum(t.numel() for t in params.values() if t.requires_grad) == 28033, "parameter count")
    absolute, relative, norm_gap = {}, [], []
    for signal, length in zip(signals, recorded, strict=True):
        manual = chain(signal)
        check(manual.keys() == params.keys(), "parameter coverage")
        objective = -(chosen * torch.from_numpy(signal) + 0.005 * entropy).sum() / 96
        automatic = torch.autograd.grad(objective, tuple(params.values()), retain_graph=True)
        for (key, param), grad in zip(params.items(), automatic, strict=True):
            check(tuple(param.shape) == manual[key].shape, "wrong gradient shape")
            error = float(np.max(np.abs(manual[key] - grad.numpy())))
            absolute[key] = max(absolute.get(key, 0.0), error)
        v = np.concatenate([manual[key].ravel() for key in params])
        u = np.concatenate([g.numpy().ravel() for g in automatic])
        relative.append(float(np.linalg.norm(u - v) / np.linalg.norm(u)))
        norm_gap.append(float(abs(np.linalg.norm(v) - length) / length))
    check(max(relative) < 1e-8 and max(absolute.values()) < 1e-8, "manual derivatives disagree")
    check(max(norm_gap) < 1e-3, "logged gradient norm changed materially")
    return absolute, max(relative), max(norm_gap)


def audit(folder, seeds):
    ref.load_numeric(strict=True)
    pairs, bank, ledger = inputs()
    per_block = {}
    largest = drift = 0.0
    for seed in seeds:
        for name in FAMILIES:
            for horizon in (3, 4):
                key = f"{name}-{seed}-{horizon}"
                source = folder / "draws" / f"{key}.npz"
                panel = read_panel(source, name, seed, horizon)
                actor = ref.actor(seed, bank)
                if name != "smol_init":
                    weight = f"weights/{name}-{seed}.safetensors"
                    check(ref.checksum(STUDY / weight) == ledger["inputs"][weight], "wrong weights")
                    actor.load_state_dict(load_file(str(STUDY / weight)), strict=True)
                obs = sample(actor, pairs, horizon, panel)
                block, gap, mismatch = comparison(actor, obs, panel["metrics"][0, 1::2])
                for k, v in block.items():
                    per_block[k] = max(per_block.get(k, 0.0), v)
                largest = max(largest, gap)
                drift = max(drift, mismatch)
        print(f"Checked six first minibatches for seed {seed}", file=sys.stderr)
    return {
        "seeds": seeds,
        "all_panels": tuple(seeds) == SEEDS,
        "first_batches": len(seeds) * 6,
        "gradients": len(seeds) * 18,
        "scalars_per_gradient": 28033,
        "max_component_error": per_block,
        "max_relative_vector_error": largest,
        "max_relative_norm_gap_to_float32": drift,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=STUDY / "variance")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    a = p.parse_args()
    print(json.dumps(audit(a.folder, a.seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
