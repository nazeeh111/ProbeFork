"""Change how the initial network pools possible next tests, holding the inputs fixed."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from experiments.binding.policy import BindingPolicy

POOLS = ("mean", "eligible", "next", "opposite", "max")
MODES = (*POOLS, "sampled", "partner")
SWAPS = (("next", "eligible"), ("next", "opposite"), ("mean", "next"), ("max", "mean"))


def native(mode):
    if mode not in MODES:
        raise ValueError("unknown training condition")
    return mode if mode in POOLS else "next"


class PooledPolicy(BindingPolicy):
    def __init__(self, pool):
        super().__init__()
        if pool not in POOLS:
            raise ValueError("unknown pooling rule")
        self.pool = pool

    def combine(self, root, middle, pool):
        """root axes are menu, test, response, next test, response, feature."""
        m = root.shape[1]
        cell = F.silu(self.cell(root))
        messages = F.silu(self.follow(cell.sum(-2)))
        exclude = torch.eye(m, dtype=torch.bool)[None, :, None, :]
        if pool == "mean":
            return messages.masked_fill(exclude[..., None], 0).sum(3)/(m-1)
        if pool == "max":
            return messages.masked_fill(exclude[..., None], -torch.inf).amax(3)
        # The first coordinate n/(n+1) is zero exactly on an empty cell.
        legal = (root[..., 0] > 0).all(-1) & ~exclude
        available = legal.any(-1, keepdim=True)
        allowed = torch.where(available, legal, ~exclude)
        if pool == "eligible":
            priority = torch.zeros_like(middle)
        elif pool == "next":
            priority = middle
        elif pool == "opposite":
            priority = middle.flip(2)
        else:
            raise ValueError("unknown pooling rule")
        priority = torch.where(available, priority, 0).masked_fill(~allowed, -torch.inf)
        weight = priority.softmax(-1)
        return (messages * weight[..., None]).sum(3)

    def root_logits(self, root, middle=None, pool=None):
        if middle is None:
            middle = self.middle(root[..., :4]).squeeze(-1).sum(-1)
        pooled = self.combine(root, middle, self.pool if pool is None else pool)
        return self.opening(pooled).squeeze(-1).sum(-1)

    def forward(self, x):
        middle, final = self.later_logits(x)
        return self.root_logits(x.root, middle), middle, final


def make(seed, pool):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return PooledPolicy(pool)
