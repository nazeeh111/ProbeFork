"""Expectation of each paired score derivative on a shared hidden row."""

from __future__ import annotations

import numpy as np

from . import require
from .literal import objective


def paths(words, name, scores):
    """All action trajectories conditional on a particular truth, without sampling."""
    m = len(scores[0])
    locations = []
    dim = 0
    for z in scores:
        locations.append(np.arange(z.size).reshape(z.shape) + dim)
        dim += z.size
    answers = ((words[:, None] >> np.arange(m)) & 1).astype(bool)

    def visit(indices, live, chance, grad):
        depth = len(indices)//2
        if depth == 3 or len(live) == 1:
            yield chance, int(len(live) == 1), grad
            return
        untested = np.flatnonzero(answers[live].any(axis=0) & (~answers[live]).any(axis=0))
        z = scores[depth][indices][untested]
        probabilities = np.exp(z-z.max())
        probabilities /= probabilities.sum()
        slots = locations[depth][indices][untested]
        for i, test in enumerate(untested):
            answer = int(answers[name, test])
            kept = live[answers[live, test] == answer]
            nxt = grad.copy()
            nxt[slots] -= probabilities
            nxt[slots[i]] += 1
            yield from visit((*indices, test, answer), kept, chance*probabilities[i], nxt)

    paths = list(visit((), np.arange(len(words)), 1.0, np.zeros(dim)))
    mass, outcome, derivative = map(np.asarray, zip(*paths, strict=True))
    require(abs(mass.sum() - 1) < 1.e-13, "mass conditional on a name")
    require(abs(mass @ derivative).max() < 1.e-13, "nonzero expected score derivative")
    return mass, outcome, derivative


def joint_gradient(words, scores, baseline=0.5):
    """Explicitly sum the product of the two trajectory laws for each possible truth."""
    n = words.shape[1]
    require(words.shape[0] == 2, "single pair expected")
    target = objective(words, scores, "joint")
    count = 0
    for arm in (0, 1):
        wanted = np.concatenate([g[arm].ravel() for g in target.gradient])
        own = np.zeros_like(wanted)
        paired = np.zeros_like(wanted)
        for truth in range(n):
            p, r, d = paths(words[arm], truth, [z[arm] for z in scores])
            q, s, _ = paths(words[1-arm], truth, [z[1-arm] for z in scores])
            delta = r-baseline
            own -= (p*delta) @ d / (2*n)
            credit = delta[:, None] - 0.5*(s-baseline)
            joint = np.outer(p, q)
            paired -= (joint*credit).sum(axis=1) @ d / (2*n)
            if arm == 0:
                count += len(p)*len(q)
        for observed in (own, paired):
            require(np.allclose(observed, wanted, atol=1.e-13, rtol=0), "expected gradient", arm)
    return count
