"""Test invariance, threshold applicability, tie bounds and decimal sensitivity."""

from collections import Counter
from functools import cache

import numpy as np

from tools.unknownreplay.evidence import worlds
from tools.unknownreplay.grid import INDEX, NEXT, STATES, Grid, greedy, trees
from tools.unknownreplay.run import same_observations

from . import METHODS, require
from .policy import solve


def shared(g):
    for x in (g.w, g.a, g.b, g.classes, g.legal, g.minority, g.matched[:, :15]):
        require(np.array_equal(x[::2], x[1::2]), "observations differ between arrangements")
    require(
        np.array_equal(np.sort(g.words[::2], axis=1), np.sort(g.words[1::2], axis=1)),
        "reading law changed",
    )
    require(np.all((g.matched[::2, 15:] != g.matched[1::2, 15:]).any(1)), "no later evidence")


def invariance(g, bank, masks):
    """Rebuild observations under public re-encodings, never exposing the true world."""
    shared(g)
    duplicate = same_observations(g, masks)
    for j, name in enumerate(bank):
        mode = name.split("-")[0]
        if mode in ("near", "previous", "masked"):
            h = 99 if mode == "masked" else 1
            require(np.array_equal(masks[j, ::2, :h], masks[j, 1::2, :h]), "aliased state", name)
    # Simultaneously swap settings, permute specimens, reverse test order and negate responses.
    x = g.columns[:4].copy()
    y = (((x << 5) | (x >> 11)) & 65535)[:, ::-1, ::-1] ^ 65535
    transformed, _ = solve(Grid(y), bank, also_fine=False)
    keys = np.array([INDEX[tuple((6 - j, 1 - b) for j, b in s[::-1])] for s in STATES[:99]])
    reverse = np.array([int(f"{i:07b}"[::-1], 2) for i in range(128)], dtype=np.uint8)
    require(np.array_equal(transformed, reverse[masks[:, :4, keys]]), "renaming or polarity")
    # A one-sided relabeling destroys correspondence. Masked policies cannot use it.
    x[:, 1] = ((x[:, 1] << 3) | (x[:, 1] >> 13)) & 65535
    positions = [i for i, label in enumerate(bank) if label.startswith("masked-")]
    subset = {k: v for k, v in bank.items() if k.startswith("masked-")}
    changed, _ = solve(Grid(x), subset, also_fine=False)
    require(np.array_equal(changed, masks[positions, :4]), "masked name leakage")
    # Distinguish potentially reachable splitter histories from the full 99-state array.
    reachable = np.zeros((g.systems, 99), bool)
    reachable[:, 0] = True
    for i, moves in enumerate(NEXT[:15]):
        for j, (x, y) in enumerate(moves):
            arrive = reachable[:, i] & g.legal[:, i, j]
            reachable[:, x] |= arrive
            reachable[:, y] |= arrive
    require(not (reachable & (g.w[:, :99] == 0)).any(), "empty public history")
    return dict(
        repeated_live_sets=duplicate,
        permuted_states=int(transformed.size),
        masked_states=int(changed.size),
        reachable_sets=int(reachable.sum() * len(bank)),
    )


def literal_prices(words, masks, lo, hi):
    """Check all tie policies for one installation by branching on individual names."""
    for i, policy in enumerate(masks):

        @cache
        def visit(history, live, policy=policy):
            if len(history) < 3:
                tests = int(policy[INDEX[history]])
                if tests:
                    prices = []
                    for j in range(7):
                        if not tests >> j & 1:
                            continue
                        children = []
                        for b in range(2):
                            child = tuple(w for w in live if words[w] >> j & 1 == b)
                            require(child, "empty purchase")
                            children.append(visit(tuple(sorted((*history, (j, b)))), child))
                        prices.append(tuple(map(sum, zip(*children, strict=True))))
                    return min(x[0] for x in prices), max(x[1] for x in prices)
                require(len({words[t] for t in live}) == 1, "illegal early stop")
            count = len(live) if len({w % 16 for w in live}) == 1 else 0
            return count, count

        require(visit((), tuple(range(32))) == (lo[i], hi[i]), "free tie range")
        visit.cache_clear()


def signs_on_cells(g, certificates):
    """Check every distinct statistic occurring in a nonempty public cell."""
    types = {(int(s), int(r)) for s, r in zip(g.w.ravel(), g.matched.ravel(), strict=True) if s}
    result = Counter()
    for row in certificates:
        a, b, c = (row[k] for k in "abc")
        misses = sum((a + 2 * b * r + c * s > 0) != (s - r == 1) for s, r in types)
        if row["certified"]:
            require(not misses, "certified predicate failed")
        result["certified"] += int(row["certified"])
        result["misses_observed"] += bool(misses)
        result["uncertified_but_no_observed_miss"] += int(not row["certified"] and not misses)
    return dict(distinct_descriptors=len(types), **result)


def precision(g, masks, fine, order, actions, actual, low, high):
    """One controlled change from six to nine digits with the same test priorities."""
    out = {}
    for k, mode in enumerate(METHODS):
        idx = slice(k, None, len(METHODS))
        revised = trees(greedy(fine[idx], order))
        trace, _, _ = worlds(g, revised)
        moved = masks[idx] != fine[idx]
        diff = trace["specimen"] != actual[idx]
        out[mode] = dict(
            tied=int((np.bitwise_count(masks[idx]) > 1).sum()),
            affected_cells=int(moved.sum()),
            affected_trees=int(np.any(revised != actions[idx], axis=2).sum()),
            affected_openings=int((revised[:, :, 0] != actions[idx, :, 0]).sum()),
            gained=int((diff & trace["specimen"]).sum()),
            lost=int((diff & actual[idx]).sum()),
            sensitive=int((high[idx] > low[idx]).sum()),
            spread=int((high[idx] - low[idx]).sum()),
        )
    return out
