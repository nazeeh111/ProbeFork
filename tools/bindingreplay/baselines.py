"""Classical policies and costs on the same instrument pairs."""

from itertools import permutations

import numpy as np

from . import require
from .trees import integer_max


def fixed_choices(engine):
    """Choose one ordered triple, omitting purchases whose results are implied."""
    g = engine.cases
    choices = np.asarray(tuple(permutations(range(g.m), 3)))
    i, j, k = choices.T
    n1, n2 = engine.first[:, i], g.count[:, i, j]
    high = g.ones[:, i, j].transpose(0, 1, 4, 2, 3)[:, np.arange(len(k)), k]
    wins = ((high == 1).astype(np.int16) + ((n2 - high) == 1)).sum(axis=(2, 3))
    require(np.array_equal(wins.max(axis=1), g.fixed), "fixed winners")
    middle = (n1 * (n2.min(axis=-1) > 0)).sum(axis=2)
    final = (n2 * ((high > 0) & (high < n2))).sum(axis=(2, 3))
    paid = g.n + middle + final
    first_wins, first_cost = [], []
    for t in range(g.m):
        usable = wins[:, i == t]
        best = usable.max(axis=1)
        charge = np.where(usable == best[:, None], paid[:, i == t], 1000).min(axis=1)
        first_wins.append(best)
        first_cost.append(charge)
    return np.stack(first_wins, axis=1), np.stack(first_cost, axis=1)


def fixed(engine):
    g = engine.cases
    wins, paid = fixed_choices(engine)
    # Only the tie-broken first choice can affect any reported metric
    # once the best (certificates, -cost) pair is known.
    charge = np.where(wins == g.fixed[:, None], paid, 1000).min(axis=1)
    good = (wins == g.fixed[:, None]) & (paid == charge[:, None])
    tied_first = integer_max(good.astype(np.int8), np.ones_like(good))
    roots = engine.win[tied_first]
    return engine.package(
        roots,
        np.broadcast_to(g.fixed[:, None], roots.shape),
        np.broadcast_to(charge[:, None], roots.shape),
    )


def rollout(engine, greedy_mid):
    """Simulate the greedy continuation under the same priority for every opening."""
    g = engine.cases
    paid = engine.owners
    last = np.maximum(g.count == 1, np.where(engine.third > 0, engine.yield3, 0).max(-1))
    second = last.sum(axis=-1).swapaxes(2, 3)
    scores = np.zeros((g.arms, len(engine.ranks), g.m), np.int16)
    for j in range(g.m):
        for b in range(2):
            a = engine.win[greedy_mid[:, j, b]]
            scores[..., j] += np.where(engine.first[:, j, b, None] == 1, 1, second[paid, j, b, a])
    balance = engine.first.min(axis=-1)[:, None, :]
    return integer_max(100 * scores + balance, balance > 0)


def policies(engine):
    """Construct legal tie sets for the adaptive classical references."""
    g = engine.cases
    entropy3 = integer_max(engine.third, engine.third > 0)
    entropy2 = integer_max(engine.mid_size, engine.mid_size > 0)
    balance = engine.first.min(axis=-1)
    entropy1 = integer_max(balance, balance > 0)
    step = integer_max(100 * engine.yield3 + engine.third, engine.third > 0)
    ticket = g.h.sum(axis=(2, 3, 4))
    ticket2 = g.h.sum(axis=-1).swapaxes(2, 3)
    active = engine.mid_size > 0
    solvable = np.where(g.count <= 2, g.count, g.h > 0).sum(axis=-1).swapaxes(2, 3)
    optimum = g.forced * 1000 - g.cost
    exact1 = integer_max(optimum, balance > 0)
    exact2 = integer_max(1000 * solvable - engine.cost2, active)
    common = optimum.reshape(-1, 2, g.m).sum(axis=1)
    joint = integer_max(common, np.ones_like(common, bool)).repeat(2)
    yield "random", engine.legal
    yield "entropy", (entropy1, entropy2, entropy3)
    yield "entropy_last", (entropy1, entropy2, step)
    yield "witness", (integer_max(ticket, balance > 0), integer_max(ticket2, active), step)
    yield "oracle", (exact1, exact2, step)
    yield "shared", (joint, exact2, step)
    yield (
        "rollout",
        (rollout(engine, entropy2), integer_max(100 * solvable + engine.mid_size, active), step),
    )


def outcomes(engine):
    g = engine.cases
    for key, masks in policies(engine):
        trace = engine.replay(*masks)
        if key == "oracle":
            require((trace[:, :, 1] == g.forced.max(axis=1)[:, None]).all(), "oracle reward")
            cheapest = np.where(g.forced == g.forced.max(axis=1, keepdims=True), g.cost, 1000).min(
                axis=-1
            )
            require((trace[:, :, 2] == cheapest[:, None]).all(), "oracle charges")
        if key == "shared":
            common = g.forced.reshape(-1, 2, g.m).sum(axis=1).max(axis=-1)
            require((trace[::2, :, 0] == trace[1::2, :, 0]).all(), "different common choices")
            require(
                ((trace[::2, :, 1] + trace[1::2, :, 1]) == common[:, None]).all(), "shared reward"
            )
        yield key, trace
    yield "fixed", fixed(engine)
