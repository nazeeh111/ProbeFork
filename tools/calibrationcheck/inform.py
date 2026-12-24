"""Separate finite tests of the signed support and the Blackwell comparison."""

from __future__ import annotations

from collections import Counter
from functools import cache
from itertools import combinations

from . import require
from .direct import outcomes


def masks(flags, count):
    return tuple(sum(parts) for parts in combinations(flags, count))


def experiments(a, b, k, budget):
    """Compute the optimal and the fixed-flag channels from actual word projections."""
    n = len(a)
    if budget <= k:
        idle = outcomes([(n, n)])
        return idle, (idle,)
    observed = 1 << (k + 1)
    options = []
    for flag in masks((1, 2, 4), budget - k - 1):
        common = Counter(w >> 3 for w in a & b if w & flag == flag)
        options.append([common[y] for y in range(observed)])
    best = [min(counts) for counts in zip(*options, strict=True)]

    def build(costs):
        channels = [
            (c + int((8 * y + 7) in a), c + int((8 * y + 7) in b)) for y, c in enumerate(costs)
        ]
        rest = n - sum(c[0] for c in channels)
        require(0 <= rest == n - sum(c[1] for c in channels), "not a balanced residual")
        if rest:
            channels.append((rest, rest))
        return outcomes(channels)

    return build(best), tuple(build(costs) for costs in options)


def verify_signal(a, b, k):
    """Check the complete signed measure and every forecast at the threshold."""
    expected = {8 * y + 7 for y in range(1 << (k + 1))}
    require(a ^ b == expected, "wrong set of exclusive response words")
    require(all(((w >> 3).bit_count() % 2 == 0) == (w in a) for w in expected), "alternating sign")
    # A current forecast at depth k uses one more coordinate of actual response.
    count = 0
    for omitted in range(3, k + 4):
        mask = ((1 << (k + 4)) - 8) ^ (1 << omitted)
        left, right = (Counter(w & mask for w in support) for support in (a, b))
        require(left == right and len(left) == 1 << k, "different history law")
        yes, no = (Counter(w & mask for w in support if w & (1 << omitted)) for support in (a, b))
        for cell in left:
            require(abs(yes[cell] - no[cell]) == 1, "forecast fails to reveal arm")
            count += 1
    return count


def witnesses(a, b, k):
    """For each fixed flag choice exhibit a loss on the seed, once for either sign."""
    for arm in (a, b):
        require(
            27 * sum(w & 7 == 0 for w in arm) >= 2 * len(arm),
            "insufficient all-zero mass",
        )
    count = 0
    for j, sites in ((1, (4, 6, 2)), (2, (0, 3, 0))):
        choices = masks((1, 2, 4), j)
        for test, x in zip(choices, sites, strict=True):
            signs = set()
            for e in (0, 1):
                high = (x << 3) | (e << (k + 3))
                common = [f for f in range(7) if high + f in a and high + f in b]
                require((high + 7 in a) != (high + 7 in b), "signal must be exclusive")
                signs.add(high + 7 in a)
                costs = {mask: sum(f & mask == mask for f in common) for mask in choices}
                require(min(costs.values()) == 0 < costs[test], "no strict seed loss")
                count += 1
            require(len(signs) == 2, "missing signal direction")
    return count


def transitions(a, b, k):
    """Check an online garbling after each conceivable next test, without a prior.

    An atom with unequal likelihoods is indexed by the one exclusive word
    it contains. The other outputs are balanced. Work with absolute row
    counts so no division by a zero conditional probability is needed.
    """
    full = (1 << (k + 4)) - 1
    signed = a ^ b
    common = a & b
    support = frozenset(a | b)
    high = full ^ 7

    @cache
    def residual(live, unread, budget):
        events = {}
        missing = (unread & high).bit_count()
        if budget >= missing:
            flags = [bit for bit in (1, 2, 4) if unread & bit]
            sets = masks(flags, budget - missing)
            occupied = {w >> 3: [] for w in signed & live}
            for w in common & live:
                if (w >> 3) in occupied:
                    occupied[w >> 3].append(w)
            for word in signed & live:
                cost = min(sum(w & flag == flag for w in occupied[word >> 3]) for flag in sets)
                events[word] = cost
        rest_a = len(a & live) - sum(c + (w in a) for w, c in events.items())
        rest_b = len(b & live) - sum(c + (w in b) for w, c in events.items())
        require(rest_a == rest_b >= 0, "residual channel not physically feasible")
        return events, rest_a

    visited = set()
    checks = 0
    stack = [(support, full)]
    while stack:
        live, unread = stack.pop()
        if (live, unread) in visited:
            continue
        visited.add((live, unread))
        depth = k + 4 - unread.bit_count()
        if depth <= k:
            require(len(live & a) == len(live & b), "premature information")
        elif len(live & a) != len(live & b):
            require(not (unread & high) and len(live & signed) == 1, "unexpected signal")
        for j in range(k + 4):
            bit = 1 << j
            if not unread & bit:
                continue
            yes = frozenset(w for w in live if w & bit)
            branches = (yes, live - yes)
            rest = unread ^ bit
            stack.extend((child, rest) for child in branches if child)
            for budget in range(1, unread.bit_count() + 1):
                source, pool = residual(live, unread, budget)
                target = {}
                deficit = 0
                for child in branches:
                    events, neutral = residual(child, rest, budget - 1)
                    require(target.keys().isdisjoint(events), "duplicate signal")
                    target.update(events)
                    deficit += neutral
                for word, cost in target.items():
                    require(word in source and cost >= source[word], "signal cannot be simulated")
                    deficit += cost - source[word]
                spare = source.keys() - target.keys()
                for arm in (a, b):
                    require(
                        pool + sum(source[w] + (w in arm) for w in spare) == deficit,
                        "unequal leftover mass",
                    )
                checks += 1
    residual.cache_clear()
    return {"nonempty_cylinders": len(visited), "query_simulations": checks}
