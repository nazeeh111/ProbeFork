"""Four trainable scalars with a sufficient condition for all noiseless menus."""
from __future__ import annotations

from fractions import Fraction
from math import ceil

import torch
from torch import nn


class WitnessReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(4)*.025)

    def forward(self, x):
        a,b,c,d = self.weights
        u = 6*(a-(8*b)*x[...,0])
        w = 6*(a-(8*b)*x[...,1])
        v = 6*((8*c)*x[...,2]-d)
        pair = torch.minimum(u,w).masked_fill(x[...,3].bool(),-1e6)
        multiple = pair.amax((1,2))
        disagree = torch.minimum(pair,v).amax((1,2))
        logits = torch.stack((-multiple,torch.minimum(multiple,-disagree),disagree),-1)
        return u[:,:,0], logits

    def certificate(self):
        weights = self.weights.detach().tolist()
        return dict(weights=weights, width=certified_width(weights))


def certified_width(weights):
    """Return zero if no positive width passes. Evaluate strict inequalities exactly."""
    a,b,c,d = map(Fraction,weights)
    if min(a,b,c,d) <= 0:
        return 0
    return max(0, ceil(min(8*b/a, 8*c/d))-1)
