"""Exact integration over all histories and independent ties in a binary experiment."""

from __future__ import annotations

from math import lcm

import numpy as np

from .graph import BUDGET, WIDTH, require

BITS = np.array([1 << j for j in range(WIDTH)], np.uint16)
METRICS = ("solved", "purchases", "ties", "first")
CLASSICAL = ("oracle", "random", "entropy", "entropy_two")


def denominators(horizon):
    # At depth s at most WIDTH-s tests can still split. A single product
    # therefore clears *every* recursively averaged tie probability.
    scales = [1]
    for h in range(1, horizon + 1):
        scales.append(scales[-1] * lcm(*range(1, WIDTH - horizon + h + 1)))
    require(BUDGET * (1 << WIDTH) * scales[-1] < 1 << 63, "integer bound")
    return np.asarray(scales, np.int64)


def encode(allowed):
    return (allowed * BITS).sum(axis=-1, dtype=np.uint16)


def choice(scores, legal):
    """Return a Boolean array of all maximizers. Strictly informative actions only."""
    values = np.where(legal, scores, np.iinfo(np.int64).min)
    return legal & (values == values.max(axis=-1, keepdims=True))


def ideal(g):
    """Certification and minimum charges. Costs of continued failure are real."""
    h, size, edges = g["h"], g["size"].astype(np.int64), g["children"]
    success = (size == 1).astype(np.int64)
    charges = np.zeros_like(success)
    q = np.zeros(edges.shape[:2], np.int64)
    decisions = np.zeros_like(q, dtype=bool)
    for remaining in range(1, int(h[-1]) + 1):
        ix = np.flatnonzero((h == remaining) & (size > 1))
        if not len(ix):
            continue
        branch = edges[ix]
        legal = branch[:, :, 0] >= 0
        gain = success[branch].sum(axis=-1)
        cost = charges[branch].sum(axis=-1) + size[ix, None]
        best = choice(gain, legal)
        win = np.where(best, gain, 0).max(1)
        act = choice(-cost, best) & (win[:, None] > 0)
        q[ix] = np.where(legal, gain, 0)
        success[ix] = win
        charges[ix] = np.where(act, cost, 0).max(1)
        decisions[ix] = act
    return success, charges, q, decisions


def reference(g, q, optimal):
    legal = g["features"] >= 0
    sizes = g["size"].astype(np.int64)[g["children"]]
    greedy = choice(sizes.min(axis=-1), legal)
    last = np.where((g["h"] <= 2)[:, None], choice(q, legal), greedy)
    return np.stack([encode(x) for x in (optimal, legal, greedy, last)])


def values(g, q, actions, *, roll=False):
    """Evaluate one block of policies and optionally construct its one-step improvement.

    Actions are bit masks. All conditional statistics are sums over rows.
    Equal-likelihood branches add their sums before tie averaging. Terminal
    states are stored explicitly, even when the deadline has time to spare.
    """
    h, n = g["h"], g["size"].astype(np.int64)
    scale = denominators(int(h[-1]))
    solved = np.broadcast_to((n == 1) * scale[h], actions.shape).copy()
    used = np.zeros_like(solved)
    ties = np.zeros_like(solved)
    improved = np.zeros_like(actions) if roll else None
    first = np.zeros(len(actions), dtype=np.int64)
    for remaining in range(1, len(scale)):
        ix = np.flatnonzero((h == remaining) & (n > 1))
        if not len(ix):
            continue
        edges = g["children"][ix]
        legal = edges[..., 0] >= 0
        select = (actions[:, ix, None] & BITS) != 0
        require(not (select & ~legal).any(), "non-informative action")
        count = select.sum(-1)
        unit = scale[remaining] // scale[remaining - 1]
        require((unit % np.maximum(count, 1) == 0).all(), "invalid tie denominator")
        factor = unit // np.maximum(count, 1)
        for stat in (solved, used, ties):
            pair = stat[:, edges[:, :, 0]] + stat[:, edges[:, :, 1]]
            if roll and stat is solved:
                improved[:, ix] = encode(choice(pair, legal))
            summed = np.sum(pair, axis=-1, where=select)
            stat[:, ix] = summed * factor
        charge = n[ix] * scale[remaining]
        used[:, ix] += (count > 0) * charge
        ties[:, ix] += (count > 1) * charge
        if remaining == h[-1]:
            require(len(ix) == 1, "multiple roots")
            first = (
                (select[:, 0] * q[-1]).sum(-1) * factor[:, 0] * scale[remaining - 1]
            )
    require((used >= ties).all() and (used <= n * scale[h] * h).all(), "bad charge total")
    require((solved >= 0).all() and (solved <= n * scale[h]).all(), "bad certification count")
    return np.stack((solved[:, -1], used[:, -1], ties[:, -1], first), 1), improved


def decide(g, logits, names, block=16):
    """Return every statewise maximizing tie set, including every rollout."""
    require(logits.ndim == 2 and len(logits) == len(names), "inconsistent scores")
    require(logits.dtype == np.float32 and np.isfinite(logits).all(), "invalid logits")
    require(np.max(np.abs(logits), initial=0) < 1e10, "unsafe rounded score")
    scores = np.rint(logits.astype(np.float64) * 100000).astype(np.int64)
    labels = [*CLASSICAL, *names]
    h = int(g["h"][-1])
    unit = int(denominators(h)[-1])
    optimal, cost, q, best = ideal(g)
    actions = np.zeros((len(labels), len(g["h"])), np.uint16)
    actions[:4] = reference(g, q, best)
    inputs = g["features"]
    legal = inputs >= 0
    for start in range(0, len(names), block):
        data = scores[start : start + block, inputs]
        actions[4 + start : 4 + start + len(data)] = encode(choice(data, legal))
    active = legal.any(1)
    require(np.all((actions[1:] != 0) == active), "premature stopping")
    require(np.all((actions[0] != 0) == (active & (optimal > 0))), "oracle stopping")
    direct, second, maps = [], [], []
    for start in range(0, len(labels), block):
        raw, better = values(g, q, actions[start : start + block], roll=True)
        rep, _ = values(g, q, better)
        require((rep[:, 0] >= raw[:, 0]).all(), "rollout regressed")
        direct.append(raw)
        second.append(rep)
        maps.append(better)
    ix = [2, *range(4, len(labels))]
    totals = np.vstack([np.concatenate(direct), np.concatenate(second)[ix]])
    chosen = np.vstack([actions, np.concatenate(maps)[ix]])
    require(np.array_equal(totals[0, :2], [optimal[-1] * unit, cost[-1] * unit]), "oracle replay")
    require((totals[:, 0] <= totals[:, 3]).all(), "above opening ceiling")
    require((totals[:, 3] <= optimal[-1] * unit).all(), "above adaptive optimum")
    order = [0, 1, 2, 3, len(labels), *range(4, len(labels)), *range(len(labels) + 1, len(totals))]
    all_names = np.array([*labels, *("rollout:" + labels[j] for j in ix)])
    return dict(
        names=all_names[order],
        actions=chosen[order],
        totals=totals[order],
        unit=np.asarray(unit, np.int64),
        metrics=np.array(METRICS),
        optimal=optimal.astype(np.uint16),
        cost=cost.astype(np.uint16),
    )
