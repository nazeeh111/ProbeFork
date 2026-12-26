"""Differentiable finite-horizon acquisition with or without a disclosed reader.

All decision states are derived from public predictions. Terminal payoffs
are separate tensors. The actor is never given an execution label.
"""

from __future__ import annotations

from itertools import combinations
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from .data import require

MODES = ("specimen", "assisted", "joint", "masked", "own", "informed", "partner")
SAMPLED = MODES[4:]
OUTCOME = dict(specimen=0, assisted=1, joint=2, masked=0, own=0, informed=1, partner=0)
STEPS, BATCH = 384, 32
SEEDS = tuple(range(25101, 25125))
WIDTH, NAMES = 7, 16
# A state is represented by a pair of masks (measured, positive).
LEVELS = tuple(tuple((sum(1 << i for i in axes),
                      sum(((x >> p) & 1) << j for p, j in enumerate(axes)))
                     for axes in combinations(range(WIDTH), d) for x in range(1 << d))
               for d in range(4))
ALL = sum(LEVELS, ())
MASK = np.array([[v & q == a for v in range(128)] for q, a in ALL], dtype=bool)
ENDS = (1, 15, 99)


def transitions(level):
    lookup = {state: i for i, state in enumerate(LEVELS[level+1])}
    child, unused = [], []
    for q, a in LEVELS[level]:
        free = [not (q >> j) & 1 for j in range(WIDTH)]
        unused.append(free)
        child.append([[lookup[q | (1 << j), a | (b << j)] if free[j] else 0
                       for b in (0, 1)] for j in range(WIDTH)])
    return torch.tensor(child, dtype=torch.long), torch.tensor(unused, dtype=torch.bool)


EDGES = tuple(transitions(d) for d in range(3))

class Bank(NamedTuple):
    bits: torch.Tensor                 # systems, 32 worlds, 7 tests
    features: tuple[torch.Tensor, ...] # one 13-vector per child
    legal: tuple[torch.Tensor, ...]    # public, includes no automatic stopping signal
    credits: tuple[torch.Tensor, ...]  # total count, for each objective
    earned: tuple[torch.Tensor, ...]   # actual score per true setting

    def take(self, ids):
        return Bank(self.bits.index_select(0, ids), *(
            tuple(x.index_select(0, ids) for x in entry) for entry in self[1:]
        ))


def split(x):
    return tuple(torch.from_numpy(np.ascontiguousarray(v)) for v in np.split(x, ENDS, axis=1))


def encode(columns, *, masked=False):
    """Paired public columns, shape (systems, 2, 7), low bit is candidate 0."""
    c = np.asarray(columns)
    require(c.shape == (len(c), 2, WIDTH) and c.dtype.kind in "iu" and len(c)
            and c.min() >= 0 and c.max() < 1 << NAMES, "paired binary columns")
    v = c.astype(np.int64)[:, :, None, :]
    bits = ((v >> np.arange(16)[:, None]) & 1).astype(np.int8).reshape(-1, 32, 7)
    words = (bits @ (1 << np.arange(7))).astype(np.uint8)
    present = MASK[:, words].transpose(1, 0, 2)
    left = present[:, :, :16]
    right = present[:, :, 16:]
    a, b = left.sum(2), right.sum(2)
    size = a+b
    names = (left | right).sum(2)
    same = words[:, None, :] == words[:, :, None]
    first = ~np.tril(same, k=-1).any(2)
    classes = (present & first[:, None, :]).sum(2)
    ones = present.astype(np.int8) @ bits
    minority = np.minimum(ones, size[:, :, None]-ones)
    ratio = 2*minority/np.maximum(1, size[:, :, None])
    num = a+b-a*b/16 if masked else names
    feats = []
    for z in (size, num, classes, np.minimum(a, b), np.maximum(a, b)):
        feats += [z/32, 1/(1+z)]
    feats += [(minority > 0).mean(2), ratio.mean(2), ratio.max(2)]
    legal = split(minority > 0)[:3]
    earned = np.stack([np.stack([names == 1, count == 1, classes == 1], axis=-1)
                       for count in (a, b)], axis=-2)
    credits = (earned*np.stack((a, b), axis=-1)[:, :, :, None]).sum(2)
    require(all(not (legal[d] & ~EDGES[d][1]).any() for d in range(3)), "repeated test")
    return Bank(torch.from_numpy(bits), split(np.stack(feats, axis=2))[1:],
                legal, split(credits.astype(np.float64)), split(earned.astype(np.float64)))


def make(seed):
    torch.manual_seed(seed)
    def head():
        return nn.Sequential(nn.Linear(13, 16, dtype=torch.float64), nn.Tanh(),
                             nn.Linear(16, 1, bias=False, dtype=torch.float64))
    return nn.ModuleList(head() for _ in range(3))


def children(x, d):
    edges = EDGES[d][0]
    y = x.index_select(1, edges.flatten()).reshape(len(x), len(edges), WIDTH, 2)
    return y.sum(-1)


def scores(model, batch):
    return tuple(children(head(x).squeeze(-1), d)
                 for d, (head, x) in enumerate(zip(model, batch.features, strict=True)))


def normalized(y, ok):
    """Inactive states use a dummy distribution, excluded from all gradients."""
    active = ok.any(-1)
    logits = y.masked_fill(~ok, -torch.inf)
    return torch.where(active.unsqueeze(-1), logits, torch.zeros_like(logits)), active


def expectation(logits, batch, target):
    value = batch.credits[-1][:, :, target]
    for d in (2, 1, 0):
        y, active = normalized(logits[d], batch.legal[d])
        q = children(value, d)
        v = (q*y.softmax(-1)).sum(-1)
        value = torch.where(active, v, batch.credits[d][:, :, target])
    return value[:, 0]/32

def interact(logits, batch, target, names, noise):
    """The same name on both settings, independent random actions, no early feedback."""
    count = len(names)*2
    seq = torch.arange(count)
    settings, systems = seq % 2, seq // 2
    truth = batch.bits[systems, settings*16+names[systems]]
    paid = torch.zeros(count, dtype=torch.float64)
    logp = torch.zeros_like(paid)
    live = torch.ones(count, dtype=torch.bool)
    node = torch.zeros(count, dtype=torch.long)
    actions = []
    for d in range(3):
        y, active = normalized(logits[d][systems, node], batch.legal[d][systems, node])
        action = (y+noise[:, :, d, :].reshape(count, WIDTH)).argmax(-1)
        prob = y.log_softmax(-1)[seq, action]
        buy = live & active
        stop = live & ~active
        paid = paid + stop*batch.earned[d][systems, node, settings, target]
        logp = logp + buy*prob
        actions.append(torch.where(buy, action, -1))
        branch = truth[seq, action].long()
        node = EDGES[d][0][node, action, branch]
        live = buy
    paid = paid + live*batch.earned[3][systems, node, settings, target]
    return torch.stack(actions, dim=-1), paid, logp


def draws(seed, steps=STEPS, size=1024):
    rng = np.random.default_rng(20000000+seed)
    indices = rng.integers(0, size, (steps, BATCH))
    names = rng.integers(0, 16, (steps, BATCH))
    noise = rng.gumbel(size=(steps, BATCH, 2, 3, WIDTH))
    return tuple(torch.from_numpy(x) for x in (indices, names, noise))

