"""Model-based acquisition with a learned terminal utility.

The policy receives child statistics and valid test masks, never payoffs,
reference actions or the realized setting. Mass weighting keeps the
Bellman objective additive across leaves.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from experiments.unknown.data import require
from experiments.unknown.model import (
    BATCH, MASK, STEPS, Bank, children, encode, make, normalized, split,
)

SEEDS = tuple(range(26001, 26025))
NATURAL = ("plan", "near", "next", "masked", "assisted", "default", "net", "sample")
PAIRED = ("together", "apart", "together_rl", "apart_rl")
MODES = NATURAL+PAIRED
SAMPLED = ("sample", "together_rl", "apart_rl")
INITIAL = ("initial", "initial_default", "initial_net")
PASSES = {"near": 1, "next": 2}


def actors(seed, mode):
    """The scalar and larger models use separate, seed-matched initializations."""
    require(mode in MODES+INITIAL, "unknown treatment", mode)
    if mode in ("net", "initial_net"):
        return make(seed)[0]
    torch.manual_seed(seed)
    layer = nn.Linear(2, 1, dtype=torch.float64)
    if mode not in ("default", "initial_default"):
        with torch.no_grad():
            for p in layer.parameters():
                p.mul_(0.05)
    return layer


def geometry(columns, full=None, masked=False):
    """Compute features by intersecting public predictions at each possible history."""
    if full is None:
        full = encode(columns)
    words = full.bits.numpy() @ (1 << np.arange(7))
    live = MASK[:, words].transpose(1, 0, 2)
    x, y = live[:, :, :16], live[:, :, 16:]
    a, b = x.sum(-1), y.sum(-1)
    size = a+b
    both = a*b/16 if masked else (x & y).sum(-1)
    denom = np.maximum(1, size)
    features = split(np.stack([size, 1/denom, 2*both/denom], axis=2))[1:]
    return full._replace(features=features)


def banks(columns):
    all_stats = encode(columns)
    return {"full": all_stats, "scalar": geometry(columns, all_stats),
            "masked": geometry(columns, all_stats, masked=True)}


def view(mode):
    return {"net": "full", "initial_net": "full", "masked": "masked"}.get(mode, "scalar")


def score(model, features, legal, mode):
    """Evaluate all legal purchases up to the requested lookahead at each depth."""
    if view(mode) == "full":
        leaf = tuple(x[..., 0]*32*model(x).squeeze(-1) for x in features)
    else:
        leaf = tuple(x[..., 0]*3*torch.tanh(4*model(x[..., 1:]).squeeze(-1))
                     for x in features)
    q = [children(u, d) for d, u in enumerate(leaf)]
    for level in range(1, PASSES.get(mode, 3)):
        # Ascending depth reads the previous pass's next state before changing it.
        for d in range(3-level):
            values, active = normalized(q[d+1], legal[d+1])
            best = torch.where(active, values.amax(-1), leaf[d])
            q[d] = children(best, d)
    return tuple(q)


class Schedule(NamedTuple):
    indices: torch.Tensor
    names: torch.Tensor
    gumbel: torch.Tensor


def schedules(seed, steps=STEPS, n=1024):
    """Two arrangements of each design, once each in every drawn two-step block."""
    require(steps > 0 and steps % 2 == 0 and n > 0 and n % 2 == 0, "incomplete block")
    rng = np.random.default_rng(26000000+seed)
    ids = rng.integers(0, n, size=(steps, BATCH))
    names = rng.integers(0, 16, size=(steps, BATCH))
    gumbel = rng.gumbel(size=(steps, BATCH, 2, 3, 7))
    natural = Schedule(*map(torch.from_numpy, (ids, names, gumbel)))
    first = ids[::2]
    separated = np.stack([first, first ^ 1], axis=1).reshape(ids.shape)
    apart = Schedule(torch.from_numpy(separated), natural.names, natural.gumbel)

    def join(x):
        return x.reshape(-1, 2, BATCH, *x.shape[2:]).transpose(1, 2).reshape(x.shape)
    return {"natural": natural, "apart": apart, "together": Schedule(*map(join, apart))}


def training_inputs(mode, standard, conflicts, schedule) -> tuple[Bank, Schedule]:
    key = mode.removesuffix("_rl") if mode in PAIRED else "natural"
    return (conflicts if mode in PAIRED else standard)[view(mode)], schedule[key]
