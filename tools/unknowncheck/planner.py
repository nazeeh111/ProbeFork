"""Independent integer optimization on every partial observation cell."""

from __future__ import annotations

from functools import cache
from itertools import combinations
from typing import NamedTuple

from .inputs import require


class Bounds(NamedTuple):
    specimen: int
    specimen_cost: int
    assisted: int
    assisted_cost: int
    joint: int
    joint_cost: int
    low: int
    high: int
    cheap_low: int
    cheap_high: int


EMPTY = Bounds(*(0,) * 10)


def stop(leaf, name_count):
    """At a stop charge the whole live mass or only the successful settings.

    A leaf contains triples (setting, specimen, full word). This reader
    has no access to a private true setting except via the assisted score.
    """
    n = len(leaf)
    first = sum(world[0] == 0 for world in leaf)
    s = n if len({i for _, i, _ in leaf}) == 1 else 0
    a = int(first == 1) + int(n - first == 1)
    j = n if len({w for _, _, w in leaf}) == 1 else 0
    require(
        0 <= s <= a <= 2 and max(first, n - first) <= name_count, "specimen identity"
    )
    return Bounds(s, 0, a, 0, j, 0, s, s, s, s)


def purchase(n, left, right):
    """Combine independent child policies, adding the cost on all names."""
    a = tuple(x + y for x, y in zip(left, right, strict=True))
    return Bounds(a[0], n + a[1], a[2], n + a[3], a[4], n + a[5], *a[6:])


def optimize(options):
    """Use costs only where specified. Keep both extreme attainable scores."""
    s = max(options, key=lambda x: (x.specimen, -x.specimen_cost))
    j = max(options, key=lambda x: (x.joint, -x.joint_cost))
    a = max(x.assisted for x in options)
    any_cost = [x for x in options if x.assisted == a]
    minimum = min(x.assisted_cost for x in any_cost)
    cheapest = [x for x in any_cost if x.assisted_cost == minimum]
    return Bounds(
        s.specimen,
        s.specimen_cost,
        a,
        minimum,
        j.joint,
        j.joint_cost,
        min(x.low for x in any_cost),
        max(x.high for x in any_cost),
        min(x.cheap_low for x in cheapest),
        max(x.cheap_high for x in cheapest),
    )


def cells(arms, width=7, budget=3):
    """Backward recursion. Index by observed coordinates and values.

    At level d use every restriction to d columns. A table entry is
    a whole cell of the chosen projection, including multiplicities.
    Buying a test adds one observed coordinate. Any empty child contributes
    exactly zero, even to the cost. The recursion permits early stops and
    also considers unused tests whose answer is currently predictable.
    """
    n = len(arms[0])
    require(1 <= len(arms) <= 2 and all(len(arm) == n for arm in arms), "settings")
    require(n and 0 <= budget <= width, "budget or name count")
    worlds = tuple((i, j, word) for i, a in enumerate(arms) for j, word in enumerate(a))
    require(all(0 <= w < 1 << width for _, _, w in worlds), "word out of range")
    digits = [1 << j for j in range(width)]
    next_layer = {}
    for depth in range(budget, -1, -1):
        layer = {}
        for chosen in combinations(digits, depth):
            mask = sum(chosen)
            partition = {}
            for world in worlds:
                partition.setdefault(world[2] & mask, []).append(world)
            for label, here in partition.items():
                reward = stop(here, n)
                if depth == budget:
                    layer[mask, label] = reward
                    continue
                actions = [reward]
                for test in digits:
                    if test & mask:
                        continue
                    updated = mask | test
                    low = next_layer.get((updated, label), EMPTY)
                    high = next_layer.get((updated, label | test), EMPTY)
                    actions.append(purchase(len(here), low, high))
                layer[mask, label] = optimize(actions)
        next_layer = layer
    return next_layer[0, 0]


def omniscient(arm, width, budget):
    """Solve a separate one-setting problem on sets of name indices."""

    @cache
    def search(names, choices, b):
        if len(names) <= 1:
            return len(names), 0
        best = 0, 0
        if b:
            for j in choices:
                ones = frozenset(i for i in names if arm[i] >> j & 1)
                if ones and len(ones) < len(names):
                    sa, ca = search(ones, choices - {j}, b - 1)
                    sb, cb = search(names - ones, choices - {j}, b - 1)
                    best = max(best, (sa + sb, ca + cb - len(names)))
        return best

    s, c = search(frozenset(range(len(arm))), frozenset(range(width)), budget)
    search.cache_clear()
    return s, -c


def full_information(arms):
    """Names per complete response word. The setting remains hidden."""
    class_sizes = {}
    for a in arms:
        for i, w in enumerate(a):
            class_sizes.setdefault(w, set()).add(i)
    return sum(len(class_sizes[w]) == 1 for a in arms for w in a)


def optimal(arms, width=7, budget=3):
    estimate = cells(arms, width, budget)
    known = [omniscient(a, width, budget) for a in arms]
    identities = sum(s for s, _ in known)
    spend = sum(c for _, c in known)
    full = full_information(arms)
    require(
        estimate.low
        <= estimate.cheap_low
        <= estimate.cheap_high
        <= estimate.high
        <= estimate.specimen
        <= estimate.assisted
        <= identities,
        "inconsistent optima",
        estimate,
    )
    require(estimate.specimen <= full, "impossible full experiment")
    return dict(
        estimate._asdict(), known=identities, known_cost=spend, full_specimen=full
    )


def fixed(arms, width=7, budget=3):
    """Exact best fixed count, allowing a set as large as the budget."""
    result = 0
    for tests in combinations(range(width), budget):
        obs = {}
        for x in arms:
            for i, word in enumerate(x):
                key = tuple(word >> t & 1 for t in tests)
                obs.setdefault(key, []).append(i)
        result = max(result, sum(len(v) for v in obs.values() if len(set(v)) == 1))
    return result


def geometry(arms, slot):
    """Closed-form full-menu thresholds, structural losses and joint ambiguities."""
    a, b = arms
    classes = {}
    flip = 1 << slot
    for j, (x, y) in enumerate(zip(a, b, strict=True)):
        require(x ^ y in (0, flip), "multiple sensor changes")
        classes.setdefault(x & ~flip, []).append(j)
    n = len(a)
    out = dict(changed=0, old=0, new=0, assisted=0, structural=0, individual=0)
    for group in classes.values():
        reversed_set = {a[i] != b[i] for i in group}
        require(len(reversed_set) == 1, "unequal refinements by name")
        opposite = reversed_set.pop()
        counts = [sum((a[i] >> slot & 1) == v for i in group) for v in (0, 1)]
        out["changed"] += len(group) if opposite else 0
        out["assisted"] += 2 * counts.count(1)
        if len(group) == 1:
            out["old"] += 2
            if opposite:
                out["individual"] += 2
        elif opposite:
            out["structural"] += 2 * counts.count(1)
        else:
            out["new"] += 2 * counts.count(1)
    out["specimen"] = out["old"] + out["new"]
    out["no_proof"] = 2 * n - out["specimen"]
    out["tie"] = 2 * n - out["individual"]
    require(out["assisted"] - out["specimen"] == out["structural"], "setting identity")
    require(full_information(arms) == out["specimen"], "closed-form price")
    words = tuple(w for t in arms for w in t)
    require(
        sum(words.count(w) == 1 for w in words) == out["individual"],
        "joint singleton mismatch",
    )
    require(
        sum(t.count(w) == 1 for t in arms for w in t) == out["assisted"],
        "assisted singleton mismatch",
    )
    return out
