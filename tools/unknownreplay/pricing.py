"""Bottom-up classical values on the 379 public evidence states."""

from itertools import combinations
import numpy as np

from . import CLASSICAL, GOALS, require
from .grid import LAYERS, NEXT, POWER, greedy, ties, trees


def total(x, level):
    return x[:, NEXT[level]].sum(axis=-1, dtype=np.int32)


def general(g, count, now, public=None):
    """Optimize certificates first and, within ties, minimize purchases.

    For the assisted objective also propagate both endpoints of the public
    specimen score on all primary ties and the minimum-expenditure ties.
    Include immediate submission at each node.
    """
    value = now.astype(np.int32)
    cost = np.zeros_like(value)
    win = np.zeros_like(g.legal, dtype=bool)
    ranges = {}
    if public is not None:
        ranges = {k: public.astype(np.int32) for k in ("low", "high", "cheap_low", "cheap_high")}
    for sl in reversed(LAYERS):
        active = (count[:, NEXT[sl]] > 0).all(axis=-1) & (NEXT[sl, :, 0] > 0)
        opt = total(value, sl)
        expense = count[:, sl, None] + total(cost, sl)
        best = np.maximum(now[:, sl], np.where(active, opt, -1).max(axis=2))
        optimal = active & (opt == best[..., None])
        can_end = best == now[:, sl]
        cheap = np.where(can_end, 0, np.where(optimal, expense, 1000).min(axis=2))
        require((cheap <= 96).all(), "oracle cost exceeds horizon")
        value[:, sl] = best
        cost[:, sl] = cheap
        win[:, sl] = optimal & (expense == cheap[..., None])
        for key, table in ranges.items():
            cheap_only = key.startswith("cheap")
            buy = win[:, sl] if cheap_only else optimal
            if key.endswith("low"):
                table[:, sl] = np.minimum(
                    np.where(can_end, public[:, sl], 1000),
                    np.where(buy, total(table, sl), 1000).min(axis=2),
                )
            else:
                table[:, sl] = np.maximum(
                    np.where(can_end, public[:, sl], -1),
                    np.where(buy, total(table, sl), -1).max(axis=2),
                )
    return value[:, 0], cost[:, 0], win @ POWER, {k: t[:, 0] for k, t in ranges.items()}


def fixed(g, order, public):
    # For a fixed triple, each of the eight answer strings has a unique
    # depth-three address. Break ties by the three positions in the given order.
    wins = public[:, 99:].reshape(g.systems, 35, 8).sum(axis=2)
    triples = np.asarray(tuple(combinations(range(7), 3)))
    rank = np.argsort(order, axis=1)[:, triples]
    sequence = np.sort(rank, axis=-1) @ np.array([64, 8, 1])
    selected = np.where(wins == wins.max(axis=1, keepdims=True), sequence, 1000).argmin(axis=1)
    desired = triples[selected]
    keep = (desired[:, :, None] == np.arange(7)).any(axis=1)
    return wins.max(axis=1).astype(np.int32), (keep[:, None, :] & g.legal) @ POWER


def references(g, order):
    now = {
        "specimen": g.w * (g.specimens == 1),
        "joint": g.w * (g.classes == 1),
        "assisted": (g.a == 1).astype(np.int32) + (g.b == 1),
    }
    public = now["specimen"]
    oracle = {}
    masks = {}
    for goal in GOALS:
        best, charge, move, range_info = general(
            g, g.w, now[goal], public if goal == "assisted" else None
        )
        masks[goal] = move
        oracle.update(range_info)
        oracle[goal] = best
        oracle[goal + "_cost"] = charge
    informed = [general(g, x, x == 1) for x in (g.a, g.b)]
    oracle["known"] = sum(v[0] for v in informed)
    oracle["known_cost"] = sum(v[1] for v in informed)
    # With all readings, worlds sharing the full word form one public class.
    single = np.empty(g.systems, np.int32)
    for i, words in enumerate(g.words):
        labels = {}
        for k, w in enumerate(words):
            labels.setdefault(w, set()).add(k % 16)
        single[i] = sum(len(labels[w]) == 1 for w in words)
    oracle["full_specimen"] = single
    oracle["fixed"], masks["fixed"] = fixed(g, order, public)
    require(np.all(oracle["known"] >= oracle["assisted"]), "information advantage")
    sequence = ("assisted", "specimen", "high", "cheap_high", "cheap_low", "low")
    require(
        all(np.all(oracle[a] >= oracle[b]) for a, b in zip(sequence, sequence[1:])),
        "inconsistent assisted optimum range",
    )

    masks["priority"] = g.legal @ POWER
    masks["entropy"] = ties(g.minority[:, :99], g.legal)
    # The only two worlds for the same specimen are in opposite settings.
    w = g.w.astype(np.int32)
    loss = w * (w * (w - 1) // 2 - g.matched)
    masks["edge"] = ties(-loss[:, NEXT].sum(axis=-1), g.legal)
    masks["last"] = masks["entropy"].copy()
    masks["last"][:, 15:] = masks["specimen"][:, 15:]

    ent = greedy(masks["entropy"][None], order)[0]
    forecasts = public.astype(np.int32)
    rollout = np.zeros_like(ent, dtype=np.uint8)
    for sl in reversed(LAYERS):
        moves = total(forecasts, sl)
        rollout[:, sl] = ties(moves, g.legal[:, sl])
        take = ent[:, sl]
        routed = np.take_along_axis(moves, take[..., None].clip(min=0), axis=2)[..., 0]
        forecasts[:, sl] = np.where(take < 0, public[:, sl], routed)
    masks["rollout"] = rollout
    policy = np.stack([masks[k] for k in CLASSICAL])
    return oracle, trees(greedy(policy, order))
