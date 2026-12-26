"""An equivariant policy on fixed certificate counts and possible readings.

All inputs are functions of one public binary table. Only the appropriate
head acts at the observed history. No target, adaptive max or action values
enter the learned scoring functions.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import Counts, VIEWS, evidence, require

WIDTH = 12
DT = torch.float64


class Input(NamedTuple):
    root: torch.Tensor  # table, proposed j, answer, proposed a, answer, coordinate
    second: torch.Tensor
    size: torch.Tensor  # includes third test, third answer
    basis: torch.Tensor  # two features for a branch of each possible integer size
    legal: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    def take(self, ids):
        return Input(self.root[ids], self.second[ids], self.size[ids], self.basis,
                     tuple(x[ids] for x in self.legal))


def encode(counts: Counts, view="joint"):
    require(view in VIEWS, "unknown information view")
    n, h, first, second, total = evidence(counts)
    m = n.shape[1]
    t = m-2
    pop = int(n[0, 0, :, 0, :].sum())
    require((n.sum((2, 4)) == pop).all(), "mixed population sizes")
    size = np.arange(pop+1, dtype=np.float64)
    basis = np.stack([size/(size+1), size/(size+4)], -1)

    def features(credit):
        return np.concatenate([basis[n], (credit/(1+credit))[..., None],
                               (credit/(2*t))[..., None]], axis=-1)

    # Later decisions see the true grouping under each actual reading in
    # every condition. Only the initial distribution of H is manipulated.
    middle = features(h)
    amount = h if view == "joint" else n*total/pop
    if view == "total":
        first = n.sum(4, keepdims=True)*total/pop
        second = n.sum(2, keepdims=True)*total/pop
    margins = np.stack(np.broadcast_arrays(first/(4*t), second/(4*t), total/(8*t), n)[:3], -1)
    root = np.concatenate((features(amount), margins), -1)
    sizes = counts.sizes
    # Repeating a test is necessarily constant in its own observation cell.
    masks = ((n[:, :, :, 0].sum(-1) > 0).all(-1), (n > 0).all(-1), (sizes > 0).all(-1))
    return Input(torch.from_numpy(root), torch.from_numpy(middle), torch.from_numpy(sizes).long(),
                 torch.from_numpy(basis), tuple(map(torch.from_numpy, masks)))


def linear(in_size, out_size, *, bias=True):
    return nn.Linear(in_size, out_size, bias=bias, dtype=DT)


class BindingPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = linear(7, WIDTH)
        self.follow = linear(WIDTH, WIDTH)
        self.opening = nn.Sequential(linear(WIDTH, WIDTH), nn.SiLU(), linear(WIDTH, 1, bias=False))
        self.middle = nn.Sequential(linear(4, WIDTH), nn.SiLU(), linear(WIDTH, 1, bias=False))
        self.end = nn.Sequential(linear(2, WIDTH), nn.SiLU(), linear(WIDTH, 1, bias=False))

    def root_logits(self, root):
        m = root.shape[1]
        v = F.silu(self.cell(root)).sum(-2)
        w = F.silu(self.follow(v))
        self_pair = torch.eye(m, dtype=torch.bool)[None, :, None, :, None]
        pooled = w.masked_fill(self_pair, 0).sum(3)/(m-1)
        return self.opening(pooled).squeeze(-1).sum(-1)

    def later_logits(self, x):
        # Both final readouts are linear and bias-free. Sum after the
        # readout to allow reusing a single score for each branch size.
        second = self.middle(x.second).squeeze(-1).sum(-1)
        values = self.end(x.basis).squeeze(-1)
        final = values[x.size].sum(-1)
        return second, final

    def forward(self, x):
        return self.root_logits(x.root), *self.later_logits(x)


def make(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return BindingPolicy()


def active(logits, legal):
    """Use dummy action zero only at inactive cells. It has zero gradient."""
    fallback = ~legal.any(-1)
    allowed = legal.clone()
    allowed[..., 0] |= fallback
    return logits.masked_fill(~allowed, -torch.inf)


def integrate(logits, x):
    """Expected terminal payoff, integrated over actions and all hidden names.

    When the live set is already a singleton, the dummy action only
    transports unit mass. No new purchase or observation is required.
    """
    p, q, r = [active(z, mask).softmax(-1) for z, mask in zip(logits, x.legal, strict=True)]
    last = (r*(x.size == 1).sum(-1)).sum(-1)
    middle = (q*last.sum(-1)).sum(-1)
    return (p*middle.sum(-1)).sum(-1)/(len(x.basis)-1)


def interact(logits, x, truth, noise):
    """Roll out actions on the sampled row. The policy never receives truth."""
    batch = torch.arange(len(truth))
    path, logp = [], []
    history = ()
    for t, (scores, available) in enumerate(zip(logits, x.legal, strict=True)):
        loc = (batch, *history)
        legal = available[loc]
        z = active(scores[loc], legal)
        action = (z.detach() + noise[:, t]).argmax(-1)
        bit = truth[batch, action]
        history += action, bit
        path.append(torch.where(legal.any(-1), action, -1))
        logp.append(z.log_softmax(-1)[batch, action])
    count = x.size[(batch, *history)]
    return torch.stack(path, -1), (count == 1).to(DT), torch.stack(logp, -1).sum(-1)
