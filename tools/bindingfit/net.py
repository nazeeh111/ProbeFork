"""Functional float64 reimplementation of the three heads and the training objectives."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from . import VIEWS, require
from .population import Counts

LAYERS = (
    ("cell", 7, 12),
    ("follow", 12, 12),
    ("opening.0", 12, 12),
    ("opening.2", 12, 1),
    ("middle.0", 4, 12),
    ("middle.2", 12, 1),
    ("end.0", 2, 12),
    ("end.2", 12, 1),
)


def cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class Bank(NamedTuple):
    opening: torch.Tensor
    middle: torch.Tensor
    counts: torch.Tensor
    final: torch.Tensor
    valid: tuple[torch.Tensor, ...]

    def batch(self, rows):
        return Bank(self.opening[rows], self.middle[rows], self.counts[rows], self.final,
                    tuple(valid[rows] for valid in self.valid))


def encode(panels: Counts, view):
    """Compute both marginal sums by projecting the four cell counts.

    The axes are menu, first test, first answer, second test, second answer.
    Unrestricted counts remain available in the suffix in each condition.
    """
    require(view in VIEWS, "observation")
    n = panels.two.astype(np.float64)
    h = panels.h.astype(np.float64)
    t = panels.width - 2
    sizes = np.arange(panels.n + 1, dtype=np.float64)
    sizecode = np.column_stack((sizes/(1+sizes), sizes/(4+sizes)))

    def code(values):
        return np.stack([n/(1+n), n/(4+n), values/(1+values), values/(2*t)], axis=-1)

    overall = h.sum((2, 4), keepdims=True)
    surrogate = n * overall / panels.n
    cell = h if view == "joint" else surrogate
    margins = surrogate if view == "total" else h
    cols = np.broadcast_to(margins.sum(2, keepdims=True), h.shape)
    rows = np.broadcast_to(margins.sum(4, keepdims=True), h.shape)
    extra = np.stack([rows/(4*t), cols/(4*t), np.broadcast_to(overall/(8*t), h.shape)], -1)
    opening = np.concatenate([code(cell), extra], axis=-1)
    valid = tuple(
        torch.from_numpy(np.minimum(v[..., 0], v[..., 1]) != 0)
        for v in (panels.one, panels.two, panels.three)
    )
    return Bank(
        torch.from_numpy(opening),
        torch.from_numpy(code(h)),
        torch.from_numpy(panels.three.astype(np.int64)),
        torch.from_numpy(sizecode),
        valid,
    )


def create(seed):
    """Draw tensors from PyTorch's CPU default linear initialization."""
    out = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for prefix, d, width in LAYERS:
            bound = 1/np.sqrt(d)
            w = torch.empty((width, d), dtype=torch.float64)
            torch.nn.init.kaiming_uniform_(w, a=5**0.5)
            out[prefix+".weight"] = w.requires_grad_(True)
            if width > 1:
                b = torch.empty(width, dtype=torch.float64).uniform_(-bound, bound)
                out[prefix+".bias"] = b.requires_grad_(True)
    require(sum(p.numel() for p in out.values()) == 540, "number of trainable entries")
    return out


def predict(weights, data):
    """Apply shared cell encoders and commutative pooling to all possible histories."""
    def affine(name, x):
        w = weights[name+".weight"].T
        mat = x.reshape(-1, w.shape[0])
        if name+".bias" in weights:
            result = torch.addmm(weights[name+".bias"], mat, w)
        else:
            result = torch.mm(mat, w)
        return result.reshape(*x.shape[:-1], -1)

    def head(prefix, x):
        return affine(prefix+".2", F.silu(affine(prefix+".0", x)))[..., 0]

    points = F.silu(affine("cell", data.opening))
    offered = F.silu(affine("follow", points.sum(4)))
    m = data.opening.shape[1]
    off = 1.0 - torch.eye(m, dtype=torch.float64)
    summary = (off[None, :, None, :, None] * offered).sum(3)/(m-1)
    l1 = head("opening", summary).sum(2)
    l2 = head("middle", data.middle).sum(4)
    l3 = head("end", data.final)[data.counts].sum(6)
    return l1, l2, l3


def masked(scores, valid):
    """Give a terminal or unreachable history one dummy action with probability one."""
    first = torch.arange(valid.shape[-1]) == 0
    keep = valid | (first & ~valid.any(-1, keepdim=True))
    return torch.where(keep, scores, -torch.inf)


def expected(scores, data):
    """Propagate singleton counts from the leaves. No maximization over adaptive actions."""
    value = torch.count_nonzero(data.counts == 1, dim=-1)
    for i in (2, 1, 0):
        prob = torch.softmax(masked(scores[i], data.valid[i]), dim=-1)
        value = (prob * value).sum(-1)
        if i:
            value = value.sum(-1)
    return value / (len(data.final)-1)


def sample(scores, data, words, rows, noise):
    """Select on the reached node, then reconstruct certificates from purchased coordinates."""
    batch = torch.arange(len(words))
    truth = words[batch, rows]
    choices = []
    recorded = []
    history = (batch,)
    purchased = torch.zeros_like(truth)
    for d in range(3):
        legal = data.valid[d][history]
        z = masked(scores[d][history], legal)
        pick = (z.detach()+noise[:, d]).argmax(-1)
        answer = (truth >> pick) & 1
        active = legal.any(-1)
        purchased |= (1 << pick) * active
        choices.append(pick.masked_fill(~active, -1))
        recorded.append(torch.log_softmax(z, dim=-1).gather(1, pick[:, None])[:, 0])
        history += (pick, answer)
    live = ((words ^ truth[:, None]) & purchased[:, None]) == 0
    win = (live.sum(-1) == 1).to(torch.float64)
    return torch.column_stack(choices), win, torch.column_stack(recorded).sum(-1)
