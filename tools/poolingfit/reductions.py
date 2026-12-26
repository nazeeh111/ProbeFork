"""Standalone tests for the reduction maps, including zero, one and tied options."""

from __future__ import annotations

from itertools import product
from math import exp, fsum

import numpy as np
import torch

from tools.bindingfit import require

from . import POOLS
from .actor import combine
from .adjoint import reduce_messages


def close(actual, expected, what, tol=2.e-12):
    require(np.allclose(actual, expected, atol=tol, rtol=0), what)


def by_branch(values, logits, legal, rule):
    """Literal calculation at one (menu, opening, first answer) at a time."""
    n, m, _, _, k = values.shape
    summary = np.empty((n, m, 2, k))
    for i, j, b in product(range(n), range(m), (0, 1)):
        other = [a for a in range(m) if a != j]
        eligible = [a for a in other if legal[i, j, b, a]]
        rows = values[i, j, b]
        if rule == "max":
            summary[i, j, b] = [max(rows[a, h] for a in other) for h in range(k)]
            continue
        source = b if rule == "next" else 1-b
        if not eligible or rule == "mean":
            weights = {a: 1 for a in other}
        elif rule == "eligible":
            weights = {a: 1 for a in eligible}
        else:
            s = logits[i, j, source]
            high = max(s[a] for a in eligible)
            weights = {a: exp(s[a] - high) for a in eligible}
        norm = fsum(weights.values())
        summary[i, j, b] = sum(w*rows[a] for a, w in weights.items()) / norm
    return summary


def route_controls():
    rng = np.random.default_rng(1441)
    z = rng.normal(size=(2, 4, 2, 4))
    message = rng.normal(size=(*z.shape, 12))
    signal = rng.normal(size=(2, 4, 2, 12))
    valid = rng.random(z.shape) > 0.3
    valid[:, 0, 0] = False
    valid[:, 1, 0] = [True, False, False, False]
    valid[:, 2, 0] = [True, True, False, False]
    valid[:, 2, 1] = [True, False, False, True]
    valid[:, 3] = True  # self must still be excluded
    directions = 0
    misses_if_detached = []
    for rule in POOLS:
        answer, back = reduce_messages(message, z, valid, rule)
        close(answer, by_branch(message, z, valid, rule), "literal reduction")
        dv, ds = back(signal)
        close(ds.sum(-1), 0., "softmax common shift")
        v = torch.tensor(message, requires_grad=True)
        y = torch.tensor(z, requires_grad=True)
        out = combine(v, y, torch.tensor(valid), rule)
        close(answer, out.detach().numpy(), "route value")
        loss = (out*torch.as_tensor(signal)).sum()
        dvalue, dscore = torch.autograd.grad(loss, (v, y), allow_unused=True)
        close(dv, dvalue.numpy(), "message derivative")
        close(ds, 0 if dscore is None else dscore.numpy(), "score derivative")
        if rule in ("next", "opposite"):
            require(np.abs(ds).max() > 1.e-3, "undetectable stop-gradient")
            misses_if_detached.append(rule)
            aligned = ds[:, :, ::-1] if rule == "opposite" else ds
            close(aligned[:, 0, 0], 0., "empty choice gradient")
            close(aligned[:, 1, 0], 0., "forced choice gradient")
            close(aligned[:, 2, 0, 2:], 0., "illegal route")
            require(np.any(aligned[:, 2, 0, 1] != 0), "misapplied opposite mask")
        for _ in range(5):
            dx, dz = rng.normal(size=message.shape), rng.normal(size=z.shape)
            slope = float((dv*dx).sum() + (ds*dz).sum())
            eps = 1.e-5
            f = [float((signal * by_branch(message+t*dx, z+t*dz, valid, rule)).sum())
                 for t in (-eps, eps)]
            require(abs((f[1]-f[0])/(2*eps) - slope) < 1.e-8, "route central difference")
            directions += 1
    gate = by_branch(message, z, valid, "opposite")
    wrong = by_branch(message, z, valid[:, :, ::-1], "opposite")
    require(np.max(np.abs(gate - wrong)) > 0.1, "opposite eligibility negative control")
    return {"central_differences": directions, "detects_detachment": misses_if_detached}


def max_controls():
    """At ties compare a valid subgradient and use a tie-preserving perturbation."""
    m = 4
    z = np.zeros((1, m, 2, m))
    legal = np.zeros_like(z, dtype=bool)
    x = np.full((*z.shape, 3), 7.)
    expected = np.zeros_like(x)
    histogram = [0]*m
    for j in range(m):
        other = [a for a in range(m) if a != j]
        x[0, j, :, j] = 1000.
        for h in range(3):
            winners = other[:h+1]
            for a in other:
                x[0, j, :, a, h] = 7. if a in winners else 0.
                expected[0, j, :, a, h] = float(a in winners) / (h+1)
            histogram[h+1] += 2
    value, vjp = reduce_messages(x, z, legal, "max")
    close(value, 7., "self exclusion")
    dx, ds = vjp(np.ones_like(value))
    close(dx, expected, "equal share")
    close(ds, 0., "no score dependence")
    hist = torch.zeros(m, dtype=torch.long)
    tensor = torch.tensor(x, requires_grad=True)
    result = combine(tensor, torch.tensor(z), torch.tensor(legal), "max", hist)
    result.sum().backward()
    close(tensor.grad.numpy(), expected, "coordinate tie derivative")
    require(hist.tolist() == histogram, "multiplicity tally")
    # Taking just the first winner gives the right scalar and a different adjoint.
    first = torch.tensor(x, requires_grad=True)
    diagonal = torch.eye(m, dtype=torch.bool)[None, :, None, :, None]
    biased = first.masked_fill(diagonal, -torch.inf).max(3).values
    close(biased.detach().numpy(), value, "first winner score")
    biased.sum().backward()
    require(not np.allclose(first.grad.numpy(), expected), "first winner undetected")
    perturb = np.where(expected > 0, np.arange(1., 4.), 0)
    next_value = by_branch(x + perturb, z, legal, "max")
    close((next_value-value).sum(), (dx*perturb).sum(), "tie-preserving direction")
    return {"maximizer_counts": histogram, "detects_first_winner": True}
