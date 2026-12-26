"""Shortest public certificates and the cost of insisting on each individual case."""

from __future__ import annotations

from collections import Counter
from functools import cache

from .forest import require, word_table


# Bit i of HITS[d] tells whether the ith batch separates two words differing on d.
BATCHES = tuple(sorted(range(128), key=int.bit_count))
HITS = tuple(sum(1 << i for i, m in enumerate(BATCHES) if m & d) for d in range(128))
AFFORDABLE = sum(m.bit_count() <= 3 for m in BATCHES)


def proofs(x, other):
    """Return all identifying batches for each world, preserving the name correspondence."""
    words = word_table(x) + word_table(other)
    for i, word in enumerate(words):
        possible = (1 << 128) - 1
        for j, rival in enumerate(words):
            if i % 16 != j % 16:
                possible &= HITS[word ^ rival]
        yield possible


def opportunity(x, other):
    """Return the unrestricted score, each world's price and the mask of mandatory wins.

    The price is the count sacrificed to identify the world, or None if impossible
    at this budget. Insistence on a world is a planner constraint, never an input to
    a policy running that plan.
    """
    tests = tuple(a | (b << 16) for a, b in zip(x, other, strict=True))
    full = (1 << 32) - 1

    def solved(mask):
        return ((mask & 65535) | (mask >> 16)).bit_count() == 1

    @cache
    def value(mask, h):
        if solved(mask):
            return mask.bit_count()
        if not h:
            return 0
        return max(
            (
                value(yes, h - 1) + value(mask ^ yes, h - 1)
                for test in tests
                if 0 < (yes := mask & test) < mask
            ),
            default=0,
        )

    optimum = value(full, 3)
    outside = {(full, 3): 0}
    best = [-1] * 32
    mandatory = full
    for h in range(3, -1, -1):
        # Outside the current path every sibling branch can be optimized separately.
        for mask, external in [(m, v) for (m, t), v in outside.items() if t == h]:
            if solved(mask):
                price = external + mask.bit_count()
                while mask:
                    bit = mask & -mask
                    i = bit.bit_length() - 1
                    best[i] = max(best[i], price)
                    mask ^= bit
                continue
            if external == optimum:
                mandatory &= ~mask
            if h:
                for test in tests:
                    yes = mask & test
                    if 0 < yes < mask:
                        for child in (yes, mask ^ yes):
                            key = (child, h - 1)
                            outside[key] = max(
                                outside.get(key, 0), external + value(mask ^ child, h - 1)
                            )
    value.cache_clear()
    loss = [None if k < 0 else optimum - k for k in best]
    require(all(k is None or k >= 0 for k in loss), "negative opportunity cost")
    require(mandatory.bit_count() <= optimum <= loss.count(0), "mandatory or achievable count")
    return optimum, loss, mandatory


def individual(sample, prices):
    """Compare individual shortest proofs against joint fixed and adaptive maxima."""
    counts = [0] * 8
    fixed = shared = always = 0
    losses = Counter()
    for row in sample:
        m = row["columns"]
        both = []
        for i, key in enumerate("yz"):
            winners = list(proofs(m["x"], m[key]))
            for bits in winners:
                if bits:
                    batch = BATCHES[(bits & -bits).bit_length() - 1]
                    counts[batch.bit_count()] += 1
            scores = [sum((v >> b) & 1 for v in winners) for b in range(AFFORDABLE)]
            possible = sum(bool(v & ((1 << AFFORDABLE) - 1)) for v in winners)
            require(max(scores) <= max(row["forced"][i]) <= possible, "individual bounds")
            optimum, loss, mandatory = opportunity(m["x"], m[key])
            require(optimum == max(row["forced"][i]), "adaptive optimum")
            require(
                all(
                    (k is not None) == bool(w & ((1 << AFFORDABLE) - 1))
                    for k, w in zip(loss, winners, strict=True)
                ),
                "affordability disagreement",
            )
            always += mandatory.bit_count()
            losses.update(k for k in loss if k is not None)
            fixed += max(scores)
            both.append(scores)
        shared += max(map(sum, zip(*both, strict=True)))
    wins = prices["wins"]
    require(
        sum(counts) == 2 * wins["full"]
        and (fixed, shared) == (wins["fixed"], wins["common_fixed"]),
        "batch proof totals",
    )
    return dict(
        minimum=counts,
        mandatory=always,
        sacrifice={str(k): v for k, v in sorted(losses.items())},
        impossible=64 * len(sample) - sum(counts),
        too_long=sum(counts[4:]),
        incompatible=sum(counts[:4]) - wins["pooled"],
    )
