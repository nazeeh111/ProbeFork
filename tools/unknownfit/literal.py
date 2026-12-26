"""Literal score-function sums over adaptive purchases for small controls."""

from __future__ import annotations

from math import exp, fsum

import numpy as np

from . import require
from .derivative import ORDER, Objective


def trace(values, words, specimen):
    """Enumerate every informative test sequence for a fixed actual world."""
    visits = []
    winning = []
    actual = words[specimen]

    def follow(kept, observations, gradient, probability):
        depth = len(observations)
        valid = [j for j in range(7) if len({(words[i] >> j) & 1 for i in kept}) > 1]
        if not valid or depth == 3:
            assisted = [i for i in kept if i//16 == specimen//16]
            scores = (all(i % 16 == specimen % 16 for i in kept), len(assisted) == 1,
                      all(words[i] == actual for i in kept))
            visits.append((probability, gradient))
            winning.append(scores)
            return
        at = ORDER[depth][tuple(sorted(observations))]
        logits = values[depth][0, at]
        high = max(logits[t] for t in valid)
        mass = {j: exp(logits[j]-high) for j in valid}
        total = fsum(mass.values())
        for j in valid:
            y = (actual >> j) & 1
            live = [i for i in kept if (words[i] >> j) & 1 == y]
            contribution = [(depth, at, k, float(k == j)-mass[k]/total) for k in valid]
            follow(live, [*observations, (j, y)], gradient+contribution, probability*mass[j]/total)

    follow(list(range(32)), [], [], 1.)
    weights = np.array([p for p, _ in visits])
    require(abs(weights.sum()-1.) < 1.e-13, "lost path probability")
    mean = weights @ np.asarray(winning, dtype=np.float64)
    # Last coordinate accumulates the zero-mean score law irrespective of outcome.
    score = [np.zeros((*z.shape, 4)) for z in values]
    for (weight, terms), outcomes in zip(visits, winning, strict=True):
        scale = np.array([*outcomes, 1.])*weight
        for d, node, j, amount in terms:
            score[d][0, node, j] += scale*amount
    for z in score:
        require(np.abs(z[..., 3]).max() < 1.e-13, "nonzero score derivative expectation")
    return len(visits), mean, score


def all_worlds(values, words):
    """Exact, Own, Informed and Partner expected derivatives under shared specimen draws."""
    require(len(words) == 32 and values[0].shape == (1, 1, 7), "one system")
    average = np.zeros(3)
    total = [np.zeros((*x.shape, 3)) for x in values]
    paired = [np.zeros_like(x) for x in values]
    npaths, products = 0, 0
    for name in range(16):
        arms = [trace(values, words, index) for index in (name, name+16)]
        products += arms[0][0]*arms[1][0]
        for arm in (0, 1):
            count, reward, gradient = arms[arm]
            average += reward/32.
            npaths += count
            # Given the name, the other trajectory's conditional law factors
            # from this score derivative. This sums its product exactly.
            mate = arms[1-arm][1][0]
            for d, batch in enumerate(gradient):
                total[d] -= batch[..., :3]/32.
                centered = batch[..., 0] - 0.5*batch[..., 3]
                offset = 0.5*(mate-0.5)*batch[..., 3]
                paired[d] -= (centered-offset)/32.
    for direct, alternate in zip(total, paired, strict=True):
        require(np.allclose(direct[..., 0], alternate, atol=2.e-13, rtol=0), "Partner law")
    outcomes = tuple(Objective(-float(q), np.array([q]), tuple(g[..., k] for g in total))
                     for k, q in enumerate(average))
    return outcomes, npaths, products
