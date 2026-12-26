"""NumPy calculation of all 720 derivatives using forward reach and backward value."""

from __future__ import annotations

from itertools import combinations, product
from math import exp, fsum
from typing import NamedTuple

import numpy as np

from . import EXACT, require, target


def histories(d):
    out = []
    for tests in combinations(range(7), d):
        for answers in product((0, 1), repeat=d):
            out.append(tuple(zip(tests, reversed(answers), strict=True)))
    return out


STATES = tuple(histories(i) for i in range(4))
ORDER = tuple({s: i for i, s in enumerate(layer)} for layer in STATES)
ALL = [s for layer in STATES for s in layer]
PANEL = np.array([[all(((w >> j) & 1) == y for j, y in s) for w in range(128)] for s in ALL])
BREAKS = np.cumsum(list(map(len, STATES[:-1])))


def edges(d):
    pairs = []
    for s in STATES[d]:
        options = []
        for j in range(7):
            other = []
            for b in (0, 1):
                state = tuple(sorted({*s, (j, b)}))
                other.append(ORDER[d+1].get(state, 0) if j not in dict(s) else 0)
            options.append(other)
        pairs.append(options)
    return np.asarray(pairs)


LINKS = tuple(edges(d) for d in range(3))


class Public(NamedTuple):
    words: np.ndarray
    features: tuple
    valid: tuple
    outcomes: tuple


def evidence(words, masked):
    """Count all literal histories by direct projection of every world."""
    live = PANEL[:, words].transpose(1, 0, 2)
    n = live.sum(-1)
    a = live[:, :, :16].sum(2)
    b = live[:, :, 16:].sum(2)
    specimens = live.reshape(len(words), len(ALL), 2, 16).any(2).sum(-1)
    complete = np.zeros((len(words), 128), dtype=np.uint8)
    complete[np.arange(len(words))[:, None], words] = 1
    groups = complete @ PANEL.T.astype(np.uint8)
    flags = (words[..., None] >> np.arange(7)) & 1
    positives = live.astype(np.uint8) @ flags.astype(np.uint8)
    small = np.minimum(n[..., None]-positives, positives)
    splits = small > 0
    fractions = small/np.maximum(n[..., None], 1)
    aligned = a+b-(a*b)/16 if masked else specimens
    counts = np.stack([n, aligned, groups, np.minimum(a, b), np.maximum(a, b)], axis=2)
    codes = np.stack([counts/32, 1/(1+counts)], axis=3).reshape(*n.shape, 10)
    extra = np.stack([splits.mean(2), 2*fractions.mean(2), 2*fractions.max(2)], -1)
    features = np.concatenate([codes, extra], axis=2)
    fixed = np.where(a == 1, a, 0) + np.where(b == 1, b, 0)
    credited = np.stack([n*(specimens == 1), fixed, n*(groups == 1)], -1)
    require(np.all(splits.any(-1) == (groups > 1)), "literal set split")
    return Public(words, tuple(np.split(features, BREAKS, 1)[1:]),
                  tuple(np.split(splits, BREAKS, 1)[:3]), tuple(np.split(credited, BREAKS, 1)))


class Objective(NamedTuple):
    loss: float
    rewards: np.ndarray
    derivatives: tuple
    actions: np.ndarray | None = None
    multiplier: np.ndarray | None = None


def scatter(edge, mass, n):
    """Accumulate an additive message on every incoming edge of each child."""
    parent = np.broadcast_to(mass[..., None], mass.shape + (2,))
    nrows = len(mass)
    row = np.arange(nrows)[:, None]
    out = np.zeros((nrows, n))
    np.add.at(out, (row, edge.ravel()[None, :]), parent.reshape(nrows, -1))
    return out


def heads(params, data):
    predictions, cache = [], []
    for d, x in enumerate(data.features):
        prefix = f"{d}."
        z = x @ params[prefix+"0.weight"].T + params[prefix+"0.bias"]
        h = np.tanh(z)
        output = (h @ params[prefix+"2.weight"].T)[..., 0]
        predictions.append(output[:, LINKS[d]].sum(-1))
        cache.append((x, h))

    def adjoint(loss_dz):
        gradients = {}
        for d, ds in enumerate(loss_dz):
            prefix = f"{d}."
            x, h = cache[d]
            dy = scatter(LINKS[d], ds, x.shape[1])
            output = params[prefix+"2.weight"]
            dh = (dy[..., None]*output)*(1-h*h)
            gradients[prefix+"0.weight"] = dh.reshape(-1, 16).T @ x.reshape(-1, 13)
            gradients[prefix+"0.bias"] = dh.sum(axis=(0, 1))
            gradients[prefix+"2.weight"] = (dy[..., None]*h).sum(axis=(0, 1))[None, :]
        return gradients

    return tuple(predictions), adjoint


def integrate(values, data, criterion):
    """At a reachable state the action logit derivative is proportional to Q minus V."""
    nrows = len(data.words)
    incoming = np.ones((nrows, 1))
    flows, laws = [], []
    for d, scores in enumerate(values):
        legal = data.valid[d]
        nonempty = legal.any(-1, keepdims=True)
        shifted = np.where(legal, scores, -np.inf)
        centered = shifted - np.where(nonempty, shifted.max(-1, keepdims=True), 0.0)
        weights = np.exp(centered)
        law = weights / np.where(nonempty, weights.sum(-1, keepdims=True), 1.)
        laws.append(law)
        flows.append(incoming[..., None]*law)
        incoming = scatter(LINKS[d], flows[-1], len(STATES[d+1]))

    total = data.outcomes[3][..., criterion]
    adjoints = []
    for d in (2, 1, 0):
        candidates = total[:, LINKS[d]].sum(-1)
        continuation = (laws[d]*candidates).sum(-1)
        total = np.where(data.valid[d].any(-1), continuation, data.outcomes[d][..., criterion])
        direction = -flows[d]*(candidates-total[..., None])/(32*nrows)
        adjoints.insert(0, direction)
    rewards = total[:, 0]/32
    return Objective(-float(rewards.mean()), rewards, tuple(adjoints))


def interact(values, data, method, names, noise, baseline):
    """Evaluate the sampled action history literally for the actual hidden setting."""
    n = len(data.words)*2
    adjoints = tuple(np.zeros_like(v) for v in values)
    wins = np.empty(n)
    paths = np.full((n, 3), -1, dtype=np.int8)
    logp = np.zeros(n)
    traces = []
    for pos in range(n):
        i, hidden = divmod(pos, 2)
        rows = data.words[i].tolist()
        truth = rows[16*hidden+int(names[i])]
        live, events, memory = list(range(32)), [], []
        for d in range(3):
            legal = [test for test in range(7)
                     if len({(rows[w] >> test) & 1 for w in live}) == 2]
            if not legal:
                break
            state = ORDER[d][tuple(sorted(events))]
            logits = values[d][i, state]
            j = max(legal, key=lambda test: logits[test] + noise[i, hidden, d, test])
            y = int((truth >> j) & 1)
            peak = max(logits[test] for test in legal)
            weights = [exp(logits[test]-peak) for test in legal]
            norm = fsum(weights)
            derivative = np.zeros(7)
            derivative[legal] = -np.asarray(weights)/norm
            derivative[j] += 1.
            memory.append((d, i, state, derivative))
            logp[pos] += logits[j]-peak-np.log(norm)
            paths[pos, d] = j
            events.append((j, y))
            live = [w for w in live if ((rows[w] >> j) & 1) == y]
        if method == "informed":
            live = [w for w in live if w//16 == hidden]
        wins[pos] = int(len({w % 16 for w in live}) == 1)
        traces.append(memory)
    mult = wins-baseline
    if method == "partner":
        mult = np.array([adv - 0.5*mult[j ^ 1] for j, adv in enumerate(mult)])
    for scalar, trace in zip(mult, traces, strict=True):
        for d, i, state, vector in trace:
            adjoints[d][i, state] -= scalar*vector/n
    return Objective(-float(np.mean(mult*logp)), wins, adjoints, paths, mult)


def evaluate(values, data, method, names, noise, baseline=0.5):
    if method in EXACT:
        return integrate(values, data, target(method))
    return interact(values, data, method, names, noise, baseline)


def derivative(params, data, method, names, noise):
    logits, pull = heads(params, data)
    point = evaluate(logits, data, method, names, noise)
    gradients = pull(point.derivatives)
    vector = np.concatenate([gradients[k].ravel() for k in params])
    norm = float(np.linalg.norm(vector))
    require(np.isfinite(vector).all(), "nonfinite manual derivative")
    return point, norm, vector*min(1., 1./(norm+1.e-6))


def verify_first(params, data, method, names, noise, trace):
    result, norm, gradient = derivative(params, data, method, names, noise)
    for k, want in (("rewards", result.rewards), ("loss", result.loss), ("norm", norm)):
        require(np.allclose(trace[k][0], want, atol=2.e-12, rtol=0), "first objective", k, method)
    require(np.allclose(trace["first"], gradient, atol=2.e-12, rtol=0), "gradient", "first", method)
    if result.actions is not None:
        require(np.array_equal(trace["actions"][0], result.actions), "first actions")
        require(np.array_equal(trace["multiplier"][0], result.multiplier), "first multiplier")
