"""Exact tie integration in six bounded integer steps."""

from fractions import Fraction
from math import lcm, prod

import numpy as np

from . import HORIZON, WIDTH, require

# Every informative purchase removes at least that column from consideration.
# With h purchases left, at most WIDTH-HORIZON+h choices remain. At depth h
# every value is represented with denominator DEN[h].
STEP = (1,) + tuple(lcm(*range(1, WIDTH - HORIZON + h + 1)) for h in range(1, HORIZON + 1))
DEN = tuple(prod(STEP[: h + 1]) for h in range(HORIZON + 1))
MEASURES = ("solved", "purchases", "ties", "first")


def policy_order(direct):
    return [
        "oracle",
        "random",
        "entropy",
        "entropy_two",
        "rollout:entropy",
        *direct,
        *("rollout:" + s for s in direct),
    ]


def _choices(layer, h, logits, values, oracle_cost, balance, starts, group):
    # Columns of these arrays are informative edges, grouped by their parent.
    def maxima(x):
        best = np.maximum.reduceat(x, starts, axis=-1)
        return x == best[..., group]

    n = len(logits)
    take = np.empty_like(values, dtype=bool)
    optimal = maxima(values[0])
    costs = np.where(optimal, oracle_cost, np.iinfo(np.int64).max)
    least = np.minimum.reduceat(costs, starts)
    take[0] = optimal & (values[0] > 0) & (costs == least[group])
    take[1] = True
    take[2] = maxima(balance)
    take[3] = optimal if h <= 2 else take[2]
    take[4] = maxima(values[2])
    take[5 : 5 + n] = maxima(logits[:, layer.feature])
    take[5 + n :] = maxima(values[5 : 5 + n])
    return take


def _children(x, layer):
    return np.take(x, layer.no, axis=-1) + np.take(x, layer.yes, axis=-1)


def _tie_rule(choose, starts, factor, nodes, shape):
    """Apply one uniform tie distribution to any additive child quantity."""

    def counts(values, immediate=0):
        selected = np.where(choose, values, 0)
        average = np.add.reduceat(selected, starts, axis=1) * factor
        out = np.zeros(shape, dtype=np.int64)
        out[:, nodes] = average + immediate
        return out

    return counts


def evaluate(graph, logits):
    """Return all masks plus exact root totals over names, before prefix weighting."""
    n = graph.menu.n
    require(DEN[-1] * n * HORIZON < 2**63, "root sum could overflow")
    count = 5 + 2 * len(logits)
    decisions = []
    for h, layer in enumerate(graph.layers):
        size = layer.sizes
        shape = count, len(size)
        mask = np.zeros(shape, dtype=np.uint16)
        decisions.append(mask)
        if h == 0:
            solved = np.broadcast_to((size == 1).astype(np.int64), shape)
            cost = ties = np.zeros(shape, dtype=np.int64)
            continue

        parent = layer.parent
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(parent))]
        group = np.cumsum(np.r_[True, np.diff(parent) != 0]) - 1
        nodes = parent[starts]
        require(np.array_equal(nodes, np.flatnonzero(size > 1)), "nonterminal coverage")
        arity = np.diff(np.r_[starts, len(parent)])
        require(arity.max() <= WIDTH - HORIZON + h, "split-count denominator")
        child_size = graph.layers[h - 1].sizes
        balance = np.minimum(child_size[layer.no], child_size[layer.yes])
        require(
            np.array_equal(child_size[layer.no] + child_size[layer.yes], size[parent]),
            "child populations",
        )
        q = _children(solved, layer)
        choose = _choices(layer, h, logits, q, _children(cost[0], layer), balance, starts, group)
        m = np.add.reduceat(choose, starts, axis=1, dtype=np.int64)
        require((m[1:] > 0).all(), "unexpected early stop")
        factor = STEP[h] // m.clip(min=1)
        mask[:, nodes] = np.add.reduceat(
            choose * (1 << layer.test), starts, axis=1, dtype=np.uint16
        )
        weight = size[nodes] * DEN[h]

        counts = _tie_rule(choose, starts, factor, nodes, shape)
        solved = counts(q, 0)
        solved[:, size == 1] = DEN[h]
        if h == HORIZON:
            first = counts(q[0])
            require(np.all((solved <= first) & (first <= solved[0])), "forced root")
        cost = counts(_children(cost, layer), weight * (m > 0))
        ties = counts(_children(ties, layer), weight * (m > 1))
        require(np.all(solved <= solved[0]), "oracle ceiling")
        require(
            np.all(solved[4] >= solved[2])
            and np.all(solved[5 + len(logits) :] >= solved[5 : 5 + len(logits)]),
            "rollout improvement",
        )
        require(np.all((ties <= cost) & (cost <= h * DEN[h] * size)), "path counts")

    require(solved[0, 0] == graph.menu.optimum * DEN[-1], f"optimum at {graph.menu.key}")
    values = [solved, cost, ties, first]
    totals = [tuple(Fraction(int(field[i, 0]), DEN[-1]) for field in values) for i in range(count)]
    return np.concatenate(decisions, axis=1), totals
