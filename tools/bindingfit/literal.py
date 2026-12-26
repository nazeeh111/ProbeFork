"""Check policy objectives and derivatives by enumerating literal response histories.

This does not call the tensor planner, any learned model, or automatic differentiation.
The scores are indexed by (menu, test, bit, ..., proposed test). Unreachable positions
never contribute. For exact updates, integrate over all actual actions and branches.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum

import numpy as np

from . import MODES, VIEWS, require


@dataclass
class Witness:
    loss: float
    wins: np.ndarray
    spent: np.ndarray
    gradient: tuple[np.ndarray, ...]
    actions: np.ndarray | None
    multiplier: np.ndarray | None


def check_inputs(n, m, scores):
    require(len(scores) == 3, "depth")
    for stage, tensor in enumerate(scores):
        shape = (n,) + (m, 2)*stage + (m,)
        require(tensor.shape == shape, "logit shape")
    return n, m


def objective(words, scores, mode, truth=None, gumbels=None, center=0.5):
    """Each tree leaf contributes its probability times its score-function gradient."""
    require(mode in MODES, "unknown credit")
    exact = mode in VIEWS
    m = scores[0].shape[-1]
    arms, n = words.shape
    require(words.min() >= 0 and words.max() < (1 << m), "word outside table")
    check_inputs(arms, m, scores)
    if not exact:
        require(truth.shape == (arms,) and gumbels.shape == (arms, 3, m), "trajectory shape")
        require(truth.min() >= 0 and truth.max() < n, "sampled name")
        require(arms % 2 == 0, "missing partner")
    gradient = tuple(np.zeros_like(s, dtype=np.float64) for s in scores)
    total = np.zeros(arms)
    wins = np.zeros(arms)
    charges = np.zeros(arms)
    logp = np.zeros(arms)
    actions = None if exact else np.full((arms, 3), -1, dtype=np.int8)
    cached = []

    def add(path, coefficient):
        for slot, choice, policy in path:
            out = gradient[(len(slot)-1)//2][slot]
            for j, p in policy.items():
                out[j] -= coefficient * ((j == choice)-p) / arms

    def branch(live, indices, path, mass):
        i = indices[0]
        depth = len(path)
        if depth == 3 or len(live) == 1:
            p = mass*len(live)/n if exact else 1.0
            total[i] += p
            charges[i] += depth*p
            wins[i] += int(len(live)==1)*p
            if not exact:
                cached.append(path)
            elif len(live) == 1:
                add(path, p)
            return
        legal = {}
        for j in range(m):
            hi = [x for x in live if x & (1 << j)]
            if 0 < len(hi) < len(live):
                legal[j] = [[x for x in live if not (x & (1 << j))], hi]
        require(legal, "nonsingleton with no informative test")
        logits = {j: float(scores[depth][indices][j]) for j in legal}
        top = max(logits.values())
        relative = {j: exp(v-top) for j, v in logits.items()}
        norm = fsum(relative.values())
        policy = {j: v/norm for j, v in relative.items()}
        if exact:
            for j, partition in legal.items():
                for y, child in enumerate(partition):
                    branch(child, (*indices, j, y), [*path, (indices, j, policy)], mass*policy[j])
        else:
            j = max(legal, key=lambda k: logits[k] + gumbels[i, depth, k])
            y = (int(words[i, truth[i]]) >> j) & 1
            actions[i, depth] = j
            logp[i] += logits[j] - top - np.log(norm)
            branch(legal[j][y], (*indices, j, y), [*path, (indices, j, policy)], 1.0)

    for i, w in enumerate(words.tolist()):
        branch(w, (i,), [], 1.0)
    require(np.allclose(total, 1.0, rtol=0, atol=1e-12), "lost probability")
    scale = None
    if exact:
        loss = -float(wins.mean())
    else:
        scale = wins - center
        if mode == "partner":
            scale = np.asarray([x - 0.5*scale[i ^ 1] for i, x in enumerate(scale)])
        for coef, path in zip(scale, cached, strict=True):
            add(path, coef)
        loss = -float((logp*scale).mean())
    return Witness(loss, wins, charges, gradient, actions, scale)


def finite_differences():
    # Empty cells, singleton children needing early stops, ordinary doubletons,
    # constant actions and repeated cuts all occur. Rows stay distinct.
    generator = np.random.default_rng(12345)
    worlds = np.array([[0, 1, 2, 3, 7, 15], [0, 1, 2, 4, 6, 7]], dtype="u1")
    scores = tuple(generator.standard_normal((2,) + (4, 2)*i + (4,)) for i in range(3))
    q = generator.gumbel(size=(2, 3, 4))
    eps = 0.00001
    directions = 0
    for mode in ("joint", "sampled", "partner"):
        names = np.array([5, 4])
        obj = objective(worlds, scores, mode, names, q)
        for _ in range(10):
            d = tuple(generator.standard_normal(t.shape) for t in scores)
            sides = []
            for sign in (-1, 1):
                perturbed = tuple(t + sign*eps*x for t, x in zip(scores, d, strict=True))
                point = objective(worlds, perturbed, mode, names, q)
                if mode != "joint":
                    require(np.array_equal(obj.actions, point.actions), "unstable sampled control")
                sides.append(point.loss)
            exact = sum(float((g*x).sum()) for g, x in zip(obj.gradient, d, strict=True))
            require(abs((sides[1]-sides[0])/(2*eps) - exact) < 1e-9, "objective derivative", mode)
            directions += 1
    return directions


if __name__ == "__main__":
    print(finite_differences(), "central differences passed")
