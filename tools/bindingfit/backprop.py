"""Check the derivatives of all 540 parameters without autodifferentiation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import require
from .literal import objective


@dataclass
class Gradient:
    """Flatten in the specified parameter order to compare with the training trace."""

    raw: dict[str, np.ndarray]

    def vector(self, keys):
        require(set(self.raw) == set(keys), "missing gradient")
        return np.concatenate([self.raw[k].ravel() for k in keys])

    def checked(self, keys):
        vector = self.vector(keys)
        norm = float(np.linalg.norm(vector))
        require(np.isfinite(norm), "invalid gradient")
        # PyTorch divides by the norm plus this guard before truncating at one.
        return norm, vector * min(1.0, 1.0/(norm + 1.e-6))


def smooth(x):
    return x / (1.0 + np.exp(-x))


def derivative(x):
    u = 1.0 / (1.0 + np.exp(-x))
    return u + x*u*(1.0-u)


def manual(params, bank, *, lookup=False):
    """Use explicit dense affine maps and their adjoints, with one scalar per test."""
    saved = {}

    def layer(name, values):
        result = np.matmul(values, params[name+".weight"].T)
        if name+".bias" in params:
            result += params[name+".bias"]
        saved[name] = values, result
        return result

    def head(name, values):
        return layer(name+".2", smooth(layer(name+".0", values)))[..., 0]

    x = np.asarray(bank.opening)
    m = x.shape[1]
    off = (np.arange(m)[:, None] != np.arange(m)).astype(np.float64)
    off = off[None, :, None, :, None] / (m-1)
    cell = smooth(layer("cell", x))
    pair = smooth(layer("follow", cell.sum(axis=4)))
    first = head("opening", (off * pair).sum(axis=3)).sum(axis=2)
    second = head("middle", np.asarray(bank.middle)).sum(axis=4)
    sizes = np.asarray(bank.counts)
    # The default literal check separately scores all occurrences of each size.
    # Long NumPy replays may instead gather and scatter by the size index.
    basis = np.asarray(bank.final)
    if lookup:
        third = head("end", basis)[sizes].sum(axis=6)
    else:
        third = head("end", basis[sizes]).sum(axis=6)

    def reverse(derivatives):
        result = {}

        def backward(name, dy):
            xs, raw = saved[name]
            if name+".bias" in params:
                dy = dy * derivative(raw)
                result[name+".bias"] = dy.reshape(-1, dy.shape[-1]).sum(axis=0)
            dz = dy.reshape(-1, dy.shape[-1])
            inputs = xs.reshape(-1, xs.shape[-1])
            result[name+".weight"] = np.matmul(dz.T, inputs)
            return np.matmul(dy, params[name+".weight"])

        for prefix, score in zip(("opening", "middle", "end"), derivatives, strict=True):
            direction = np.repeat(score[..., None, None], 2, -2)
            if lookup and prefix == "end":
                direction = np.bincount(sizes.ravel(), weights=direction.ravel(),
                                        minlength=len(basis))[:, None]
            u = backward(prefix+".2", direction)
            upstream = backward(prefix+".0", u)
            if prefix == "opening":
                merged = upstream[:, :, :, None, :] * off
                answer = backward("follow", merged)
                backward("cell", np.repeat(answer[..., None, :], 2, axis=4))
        return Gradient(result)
    return (first, second, third), reverse


def verify_first(params, batch, records, method, words, names, noise):
    """Compare the first saved update to literal histories and explicit gradients."""
    scores, reverse = manual(params, batch)
    trace = objective(words, scores, method, names, noise)
    norm, gradient = reverse(trace.gradient).checked(list(params))

    def agree(field, value, atol):
        require(np.allclose(records[field][0], value, atol=atol, rtol=0),
                "literal first update", field, method)

    agree("loss", trace.loss, 2.e-12)
    agree("reward", trace.wins, 2.e-12)
    agree("norm", norm, 2.e-12)
    require(np.allclose(records["gradient_0"], gradient, atol=2.e-12, rtol=0),
            "explicit network derivative", method)
    if trace.actions is not None:
        agree("tests", trace.actions, 0)
        agree("multiplier", trace.multiplier, 0)


def derivative_checks(params, batch, words, random):
    """Test the literal network adjoint on exact and sampled objectives."""
    scores, reverse = manual(params, batch)
    checked = 0
    for mode in ("joint", "sampled", "partner"):
        names = random.integers(len(words[0]), size=len(words)//2).repeat(2)
        noise = random.gumbel(size=(len(words), 3, scores[0].shape[-1]))
        result = objective(words, scores, mode, names, noise)
        grad = reverse(result.gradient)
        for _ in range(4):
            eps = 1.e-5
            directions = {k: random.normal(size=x.shape) for k, x in params.items()}
            analytic = sum((v * directions[k]).sum() for k, v in grad.raw.items())
            trials = []
            for step in (-eps, eps):
                moved = {k: x + step*directions[k] for k, x in params.items()}
                value = objective(words, manual(moved, batch)[0], mode, names, noise)
                require(np.array_equal(value.actions, result.actions), "changed sampled path")
                trials.append(value.loss)
            require(abs((trials[1]-trials[0])/(2*eps)-analytic) < 1.e-8,
                    "network central difference", mode)
            checked += 1
    return checked
