"""Functional implementation from indexed test splits, including score-dependent routing."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tools.bindingfit import require

from . import POOLS


def combine(messages, scores, valid, rule, ties=None):
    """Summarize possible second decisions for every test and observed first answer.

    valid comes from count-vector intersections, independent of the real-valued
    network features. Only Opposite's score source changes. The legal actions
    always belong to the same branch as the message.
    """
    require(rule in POOLS, "aggregation")
    indices = torch.arange(scores.shape[-1])
    keep = (indices[:, None] != indices)[None, :, None, :]
    if rule == "mean":
        return (messages * keep[..., None]).sum(3)/(len(indices)-1)
    if rule == "max":
        allowed = torch.where(keep[..., None], messages, -torch.inf)
        peak = torch.amax(allowed, dim=3)
        if ties is not None:
            with torch.no_grad():
                k = (allowed == peak.unsqueeze(3)).sum(3)
                ties.add_(torch.bincount(k.ravel(), minlength=len(indices)))
        return peak
    available = valid & keep
    empty = ~available.any(-1, keepdim=True)
    allowed = available | (empty & keep)
    if rule == "eligible":
        logits = torch.zeros_like(scores)
    else:
        routed = scores.flip(2) if rule == "opposite" else scores
        logits = routed.masked_fill(empty, 0.0)
    mixture = torch.where(allowed, logits, -torch.inf).softmax(-1)
    return (messages * mixture[..., None]).sum(3)


def scores(params, batch, rule, ties=None):
    """Apply affine heads directly to the shared public predictions."""
    def affine(key, x):
        w = params[key + ".weight"]
        flat = x.flatten(0, -2)
        if key + ".bias" in params:
            value = torch.addmm(params[key + ".bias"], flat, w.T)
        else:
            value = torch.mm(flat, w.T)
        return value.reshape(*x.shape[:-1], w.shape[0])

    def head(key, x):
        return affine(key + ".2", F.silu(affine(key + ".0", x)))[..., 0]

    middle = head("middle", batch.middle).sum(4)
    final = head("end", batch.final)[batch.counts].sum(6)
    cells = F.silu(affine("cell", batch.opening))
    messages = F.silu(affine("follow", cells.sum(4)))
    combined = combine(messages, middle, batch.valid[1], rule, ties)
    initial = head("opening", combined).sum(2)
    return initial, middle, final
