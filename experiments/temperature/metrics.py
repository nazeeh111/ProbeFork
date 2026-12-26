"""Verdict probabilities and per-instrument calibration objectives."""

import numpy as np

from .data import require


GRID = np.geomspace(.25, 4., 81)


def check(logits, truth):
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(truth)
    require(z.shape == (*y.shape, 3) and y.ndim >= 2 and y.size
            and y.dtype.kind in "iu" and 0 <= y.min() <= y.max() <= 2
            and np.isfinite(z).all(), "invalid verdict data")
    return z, y


def evaluate(logits, truth, scale):
    """One scalar scale, or one per leading index. Use raw logits for the class."""
    z, y = check(logits, truth)
    t = np.asarray(scale, dtype=np.float64)
    require(t.shape in ((), (len(y),)) and np.isfinite(t).all() and t.min() > 0,
            "invalid temperature")
    a = (z-z.max(-1, keepdims=True))/t.reshape(-1, *(1,)*y.ndim)
    mass = np.exp(a)
    total = mass.sum(axis=-1)
    p = mass/total[..., None]
    brier = 1+(p*p).sum(-1)-2*np.take_along_axis(p, y[..., None], axis=-1)[..., 0]
    nll = np.log(total)-np.take_along_axis(a, y[..., None], axis=-1)[..., 0]
    choice = z.argmax(-1)
    require(np.array_equal(choice, a.argmax(-1)), "temperature changed verdict")
    return brier, nll, p.max(-1), choice


def loss_grid(logits, truth, *, brier=False):
    """Return [instrument,grid] mean risk for one reader and acquisition policy."""
    z, y = check(logits, truth)
    z = z.reshape(len(y), -1, 3)
    delta = z-z.max(-1, keepdims=True)
    correct = np.take_along_axis(delta, y.reshape(len(y), -1, 1), axis=-1)[..., 0]
    out = np.empty((len(y), len(GRID)))
    for i, scale in enumerate(GRID):
        mass = np.exp(delta/scale)
        total = mass.sum(-1)
        if brier:
            losses = 1+(mass*mass).sum(-1)/total**2-2*np.exp(correct/scale)/total
        else:
            losses = np.log(total)-correct/scale
        out[:, i] = losses.mean(1)
    return out


def likelihood(data):
    """Keep each calibration system whole for later refits."""
    return np.stack([[loss_grid(z, y) for z, y in zip(zs, ys, strict=True)]
                     for zs, ys in zip(data["logits"], data["truth"], strict=True)])
