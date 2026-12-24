"""An equivariant selector on the binary candidate response table.

The inputs are packed test columns, a surviving-row mask and the budget.
No candidate labels, block partition, simulation tree or action values enter
the network. The count tensors cache an algebraically equivalent calculation
of the first two moments of learned messages over rows.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

N = 16
C = N + 1
WIDTH = 12


class Inputs(NamedTuple):
    sizes: torch.Tensor
    mean: torch.Tensor
    moment: torch.Tensor
    legal: torch.Tensor


def statistics(cols, live, budget):
    """Calculate moments conditional on each possible test outcome.

    H[u,r,c] counts literals v containing row r with intersection size c
    with literal u. Only r in u contribute. All sums before normalization
    are small exact integers, independent of row and test order.
    """
    if (
        not isinstance(cols, np.ndarray)
        or not isinstance(live, np.ndarray)
        or cols.ndim != 2
        or not 1 <= cols.shape[1] <= 32
        or not len(cols)
        or live.shape != (len(cols),)
        or cols.dtype != np.uint32
        or live.dtype != np.uint32
        or (live == 0).any()
        or max(cols.max(), live.max()) >= 1 << N
        or type(budget) is not int
        or not 1 <= budget <= 4
    ):
        raise ValueError("expected 16-row binary menus, nonempty masks and budget 1 to 4")
    batch, m = cols.shape
    positive = cols & live[:, None]
    literals = np.concatenate([positive, positive ^ live[:, None]], axis=1)
    bits = np.arange(N, dtype=np.uint32)
    a = ((literals[:, :, None] >> bits) & 1).astype(np.float32)
    joint = (a @ a.swapaxes(1, 2)).astype(np.int32)
    basis = np.eye(C, dtype=np.float32)[joint]
    hist = (basis.transpose(0, 1, 3, 2) @ a[:, None]).swapaxes(2, 3)
    hist *= a[..., None]
    sums = hist.sum(2)
    squares = hist.swapaxes(2, 3) @ hist
    count = a.sum(-1, keepdims=True)
    denom = count.clip(min=1)
    mean = sums / (m * denom)
    moment = squares / ((m * m) * denom[..., None])
    sizes = np.empty((batch, 2 * m, 3), dtype=np.float32)
    sizes[..., 0] = count[..., 0] / N
    sizes[..., 1] = (count[:, :1, 0] + count[:, m : m + 1, 0]) / N
    sizes[..., 2] = budget / 4
    legal = (positive != 0) & (positive != live[:, None])
    return Inputs(*map(torch.from_numpy, (sizes, mean, moment, legal)))


class Incidence(nn.Module):
    """Learn messages on intersections, then pool over candidates and outcomes."""

    def __init__(self, *, pooled=False):
        super().__init__()
        if type(pooled) is not bool:
            raise ValueError("pooled must be boolean")
        self.pooled = pooled
        self.embedding = nn.Parameter(torch.randn(C, WIDTH))
        self.outcome = nn.Sequential(nn.Linear(2 * WIDTH + 3, 32), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, inputs: Inputs):
        sizes, mean, raw, legal = inputs
        w = self.embedding
        # For the control, pool rows before squaring. Both variants
        # compute both tensors and select one.
        pooled = mean.unsqueeze(-1) * mean.unsqueeze(-2)
        moment = torch.where(raw.new_tensor(self.pooled, dtype=torch.bool), pooled, raw)
        first = mean @ w
        second = ((moment @ w) * w).sum(-2)
        features = torch.cat([first, second, sizes], dim=-1)
        yes, no = self.outcome(features).chunk(2, dim=1)
        return self.readout(yes + no).squeeze(-1).masked_fill(~legal, -1e9)


def make(seed, pooled=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Incidence(pooled=pooled)
