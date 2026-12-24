"""Count intersections independently and replay the incidence map on CPU."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import require

N = 16
C = 17
W = 12


class Data(NamedTuple):
    sizes: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    mask: torch.Tensor

    def double(self):
        return Data(*(v.double() for v in self[:3]), self.mask)


def moments(cols, live, budget, *, first_only=False):
    """Count pair and triple intersections as integers, then round once.

    For outcome u of size n and any other literals v and w, store the
    contribution |u & v & w| to entry (|u & v|, |u & w|). Repeated test
    indices and the tested literal itself belong in these sums.
    """
    batch, m = cols.shape
    one = cols & live[:, None]
    legal = (one != 0) & (one != live[:, None])
    lit = np.hstack((one, live[:, None] ^ one)).astype(np.uint16)
    pair = lit[:, :, None] & lit[:, None, :]
    count = np.bitwise_count(lit)
    size = np.bitwise_count(pair).astype(np.int32)
    offset = np.arange(batch * 2 * m, dtype=np.int32).reshape(batch, 2 * m, 1)
    bin1 = offset * C + size
    first = np.bincount(bin1.ravel(), weights=size.ravel(), minlength=offset.size * C)
    divisor = count.clip(min=1).astype(np.float32) * m
    first = first.reshape(batch, 2 * m, C).astype(np.float32)
    first /= divisor[..., None]
    if first_only:
        # In the pooled replay the second moment is constructed from first
        # alone. No third-order input is allowed even as an unused argument.
        second = np.empty(0, dtype=np.float32)
    else:
        bin2 = bin1[..., None] * C + size[:, :, None, :]
        triples = np.bitwise_count(pair[..., None] & lit[:, None, None, :])
        second = np.bincount(bin2.ravel(), weights=triples.ravel(), minlength=offset.size * C * C)
        second = second.reshape(batch, 2 * m, C, C).astype(np.float32)
        second /= (divisor * m)[..., None, None]
    sizes = np.empty((batch, 2 * m, 3), dtype=np.float32)
    sizes[..., 0] = count / N
    sizes[..., 1] = np.bitwise_count(live[:, None]) / N
    sizes[..., 2] = budget / 4
    return Data(*map(torch.from_numpy, (sizes, first, second, legal)))


def initial(seed):
    """Draw parameters in the specified order, outside the study implementation."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        weights = {"embedding": nn.Parameter(torch.randn(C, W))}
        for name, d, out in (("outcome.0", 27, 32), ("readout.0", 32, 16), ("readout.2", 16, 1)):
            layer = nn.Linear(d, out)
            weights[name + ".weight"] = layer.weight
            weights[name + ".bias"] = layer.bias
    require(sum(v.numel() for v in weights.values()) == 1645, "parameter count")
    return weights


def head(weights, first, second, sizes, mask):
    def linear(name, x):
        return F.linear(x, weights[name + ".weight"], weights[name + ".bias"])

    hidden = F.silu(linear("outcome.0", torch.cat((first, second, sizes), dim=2)))
    up, down = hidden.chunk(2, dim=1)
    scores = linear("readout.2", F.silu(linear("readout.0", up + down)))
    return scores[..., 0].masked_fill(~mask, -1e9)


def logits(weights, data: Data, pooled):
    """Keep the order of the float32 contractions used during optimization."""
    w = weights["embedding"]
    sizes, mean, gram, mask = data
    if pooled:
        gram = mean[..., None] * mean.unsqueeze(-2)
    first = torch.matmul(mean, w)
    second = torch.sum(torch.matmul(gram, w) * w, dim=2)
    return head(weights, first, second, sizes, mask)


def cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
