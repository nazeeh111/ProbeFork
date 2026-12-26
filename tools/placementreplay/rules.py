"""Price every first test and reconstruct all classical controls on public cells."""

from fractions import Fraction
from itertools import combinations

import numpy as np

from tools.unknownreplay.grid import LAYERS, NEXT, POWER, greedy, ties, trees
from tools.unknownreplay.pricing import references

from . import require


def optimal(g, stop, allowed):
    """Use one integer rank for wins followed by minimum expenditure."""
    # A complete policy spends at most 3*32, so a win dominates all cost changes.
    value = 128 * stop.astype(np.int32)
    moves = np.empty(g.legal.shape[:2], np.uint8)
    for sl in LAYERS[::-1]:
        q = value[:, NEXT[sl]].sum(3, dtype=np.int32) - g.w[:, sl, None]
        best = np.where(allowed[:, sl], q, -128).max(-1)
        buy = best > value[:, sl]
        moves[:, sl] = ties(q, allowed[:, sl]) * buy
        value[:, sl] = np.maximum(best, value[:, sl])
    forced = (q[:, 0] + 127) // 128
    cost = 128 * forced - q[:, 0]
    return moves, value[:, 0], forced, cost


def replan(g, order, public, allowed):
    """Enumerate 21 fixed follow-up pairs for each of the 14 one-answer cells."""
    end = public[:, NEXT].sum(-1)
    masks = ties(end, allowed)
    left, right = np.array(list(combinations(range(7), 2))).T
    slots = np.arange(1, 15)[:, None]
    after = NEXT[slots, left]
    a = NEXT[after[..., 0], right]
    b = NEXT[after[..., 1], right]
    totals = (public[:, a] + public[:, b]).sum(-1)
    eligible = allowed[:, 1:15, left] & allowed[:, 1:15, right]
    best = np.where(eligible, totals, -1).max(-1)
    rank = np.argsort(order)
    u, v = rank[:, left], rank[:, right]
    priority = np.minimum(u, v) * 7 + np.maximum(u, v)
    winner = np.where(eligible & (totals == best[..., None]), priority[:, None], 100).argmin(2)
    first = np.where(u < v, left, right)
    lead = np.take_along_axis(first, winner, axis=1)
    masks[:, 1:15] = np.where(best >= 0, POWER[lead], masks[:, 1:15])
    # With fewer than two available tests, use the single purchase or stop.
    short = np.where(allowed[:, 1:15], end[:, 1:15], -1).max(-1)
    value = np.maximum.reduce([best, short, public[:, 1:15]])
    masks[:, 0] = ties(value.reshape(-1, 7, 2).sum(2), allowed[:, 0])
    return masks


def potential_move(g, order):
    """Maximize the concentration of names certifiable using all seven tests."""
    result = []
    for words, cols, priority in zip(g.words.tolist(), g.test.tolist(), order.tolist(), strict=True):
        groups = {}
        for i, w in enumerate(words):
            groups.setdefault(w, set()).add(i % 16)
        possible = sum(1 << i for i, w in enumerate(words) if len(groups[w]) == 1)

        def concentration(j, cols=cols, possible=possible):
            x = cols[j]
            u, v = (possible & x).bit_count(), x.bit_count()
            return Fraction(u * u, v) + Fraction((possible.bit_count() - u) ** 2, 32 - v)

        result.append(max(priority, key=concentration))
    return np.asarray(result)


def classical(grid, order, observed):
    values, stems = references(grid, order)
    public = (grid.specimens == 1) * grid.w
    unrestricted, optimum, forced, cost = optimal(grid, public, grid.legal)
    require(
        np.array_equal(optimum, 128 * values["specimen"] - values["specimen_cost"]),
        "second optimizer disagrees",
    )
    require(np.array_equal(observed, forced.reshape(-1, 2, 7)), "forced values")
    allowed = grid.legal & (grid.columns[:, 0] == grid.columns[:, 1])[:, None, :]
    ordinary = optimal(grid, public, allowed)[0]
    guess_now = (grid.w > 0).astype(np.int16) + (grid.matched > 0)
    guessing, answer, _, _ = optimal(grid, guess_now, grid.legal)
    values["guess_count"] = (answer + 127) // 128
    potential = unrestricted.copy()
    potential[:, 0] = POWER[potential_move(grid, order)]
    common = unrestricted.copy()
    pooled = forced.reshape(-1, 2, 7).sum(1)
    chosen = np.take_along_axis(pooled, order[::2], 1).argmax(1)
    common_action = np.repeat(order[::2][np.arange(len(chosen)), chosen], 2)
    common[:, 0] = POWER[common_action]
    values["common_action"] = common_action.astype(np.int32)
    values["common"] = forced[np.arange(len(order)), common_action]
    require(np.all(forced.max(1).reshape(-1, 2).sum(1) > pooled.max(1)), "shared optimum")
    extra = np.stack(
        [
            replan(grid, order, public, grid.legal),
            replan(grid, order, public, allowed),
            ordinary,
            guessing,
            potential,
            common,
        ]
    )
    actions = np.concatenate((stems, trees(greedy(extra, order))))
    return actions, values, cost
