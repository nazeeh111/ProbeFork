"""Manual NumPy derivatives for all five opening reductions and all three learned heads."""

from __future__ import annotations

import numpy as np

from tools.bindingfit import require
from tools.bindingfit.backprop import Gradient, derivative, smooth

from . import POOLS


def reduce_messages(messages, scores, mask, kind):
    """Compute the pooled message and its affine and routing adjoints.

    A branch with no legal split falls back to a uniform mean. Opposite routes
    only the logit derivative to the other branch. Its vector adjoint belongs
    to the original branch. Coordinate maxima split ties uniformly.
    """
    require(kind in POOLS, "reduction")
    m = messages.shape[1]
    require(messages.shape[:-1] == scores.shape == mask.shape, "message axes")
    other = ~np.eye(m, dtype=bool)[None, :, None, :]
    possible = mask & other
    active = np.any(possible, axis=-1, keepdims=True)

    if kind == "max":
        high = np.max(np.where(other[..., None], messages, -np.inf), axis=3)
        peak = other[..., None] & (messages == high[..., None, :])
        fraction = peak / peak.sum(axis=3, keepdims=True)

        def distribute(signal):
            return signal[..., None, :]*fraction, np.zeros_like(scores)

        return high, distribute

    chosen = other if kind == "mean" else np.where(active, possible, other)
    if kind in {"next", "opposite"}:
        from_branch = scores if kind == "next" else scores[:, :, ::-1]
        z = np.where(chosen, np.where(active, from_branch, 0), -np.inf)
        odds = np.exp(z - np.max(z, axis=-1, keepdims=True))
        p = odds / odds.sum(-1, keepdims=True)
    else:
        p = chosen / chosen.sum(-1, keepdims=True)
    result = (p[..., None]*messages).sum(3)

    def distribute(signal):
        value = p[..., None]*signal[..., None, :]
        if kind in {"mean", "eligible"}:
            return value, np.zeros_like(scores)
        # The adjoint to a priority is p_i times the projected advantage.
        centered = messages - result[..., None, :]
        projected = (signal[..., None, :]*centered).sum(-1)
        local = np.where(active, p*projected, 0)
        return value, local if kind == "next" else local[:, :, ::-1]

    return result, distribute


def network(parameters, batch, kind, *, reducer=reduce_messages):
    """Return scores and the derivative with respect to every trainable scalar."""
    activations = {}

    def transform(layer, x, hidden=True):
        y = x @ parameters[layer+".weight"].T
        if hidden:
            y += parameters[layer+".bias"]
        activations[layer] = x, y
        return smooth(y) if hidden else y

    def head(prefix, x):
        y = transform(prefix+".0", x)
        return transform(prefix+".2", y, False)[..., 0]

    root = np.asarray(batch.opening)
    cells = transform("cell", root)
    messages = transform("follow", cells.sum(4))
    second = head("middle", np.asarray(batch.middle)).sum(4)
    counts = np.asarray(batch.counts)
    # Evaluate all final-state occurrences directly for an independent check
    # on the tensor implementation's index gather and scatter.
    final = head("end", np.asarray(batch.final)[counts]).sum(6)
    legal = np.min(root[..., 0], axis=-1) > 0
    pooled, distribute = reducer(messages, second, legal, kind)
    opening = head("opening", pooled).sum(2)

    def backward(gradients):
        def layer(key, delta, store):
            x, y = activations[key]
            if key+".bias" in parameters:
                delta = delta * derivative(y)
                store[key+".bias"] = delta.reshape(-1, delta.shape[-1]).sum(0)
            flat = delta.reshape(-1, delta.shape[-1])
            store[key+".weight"] = flat.T @ x.reshape(-1, x.shape[-1])
            return delta @ parameters[key+".weight"]

        def through_head(prefix, signal, store):
            delta = np.repeat(signal[..., None, None], 2, -2)
            out = layer(prefix+".2", delta, store)
            return layer(prefix+".0", out, store)

        full = {}
        top = through_head("opening", gradients[0], full)
        vectors, routes = distribute(top)
        delta = layer("follow", vectors, full)
        layer("cell", np.repeat(delta[..., None, :], 2, axis=4), full)
        through_head("middle", gradients[1] + routes, full)
        through_head("end", gradients[2], full)
        # Isolate the contribution a detached softmax would omit.
        routed = {}
        through_head("middle", routes, routed)
        via_weights = {k: routed.get(k, np.zeros_like(v)) for k, v in full.items()}
        return Gradient(full), Gradient(via_weights)

    return (opening, second, final), backward
