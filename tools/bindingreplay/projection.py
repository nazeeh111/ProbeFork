"""Sharp one-interface ceilings under signed relabeling, independent of all fits."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import permutations

import numpy as np

from . import require


@cache
def permutations_of(m, designated):
    length = m - int(designated)
    tail = (m - 1,) if designated else ()
    orders = np.asarray([p + tail for p in permutations(range(length))])
    i, j = np.triu_indices(m, 1)
    return orders, i, j


def canonical(count, h, forced, designated):
    """Canonical keys and forced values transported over *all* minimizing maps.

    The first block consists of the smaller branch sizes, sorted except
    for a possible distinguished last test. Both orientations of balanced
    columns survive. Subsequent blocks complete the observed 2x2 grids.
    """
    m = len(forced)
    orders, i, j = permutations_of(m, designated)
    single = count[:, 0].sum(axis=-1)
    low = single.min(axis=1)
    length = m - int(designated)
    leading = low[orders[:, :length]]
    good = orders[(np.diff(leading, axis=1) >= 0).all(axis=1)]
    balanced = np.flatnonzero(single[good[0], 0] == single[good[0], 1])
    copies = 1 << len(balanced)
    action = np.repeat(good, copies, axis=0)
    zero = single.argmin(axis=1)[action]
    flips = np.arange(copies)[:, None] >> np.arange(len(balanced)) & 1
    zero[:, balanced] = np.tile(flips, (len(good), 1))
    a, b = action[:, i], action[:, j]
    x, y = zero[:, i], zero[:, j]
    # Given both one-reading margins and the total, the (0,0) cell
    # determines all other cells in the corresponding two-reading grid.
    stages = (
        ("total", (count[a, b, x, y], h.sum(axis=(2, 3))[a, b])),
        ("marginal", (h.sum(axis=3)[a, b, x], h.sum(axis=2)[a, b, y])),
        ("joint", (h[a, b, x, y],)),
    )
    key = (tuple(low[good[0]]),)
    ties = np.arange(len(action))
    for view, fields in stages:
        values = np.concatenate(fields, axis=1)[ties]
        require(np.all((0 <= values) & (values <= 255)), "projection code overflow")
        values = values.astype(np.uint8)
        least = min(row.tobytes() for row in values)
        ties = ties[(values == np.frombuffer(least, np.uint8)).all(axis=1)]
        key += (least,)
        reward = forced[action[ties]].sum(axis=0)
        yield view, key, tuple(Q(int(v), len(ties)) for v in reward)


def ceiling(count, h, forced, weights, designated):
    """Partition arms by canonical observation, then optimize the pooled successes."""
    classes = defaultdict(dict)
    for i, w in enumerate(weights.repeat(2)):
        for view, key, payoff in canonical(count[i], h[i], forced[i], designated):
            values = classes[view].setdefault(key, [Q(0)] * len(payoff))
            for j, r in enumerate(payoff):
                values[j] += int(w) * r
    return {
        view: {"classes": len(keys), "wins": str(sum(max(x) for x in keys.values()))}
        for view, keys in classes.items()
    }


def signatures(group, view):
    """Sorted action descriptors built only from the observed channel.

    Use integer numerators over N for imputed entries. All orderings here
    are arbitrary names for equal tuples, with no action or row IDs.
    """
    count = group.count.astype(np.int64)
    h = group.h.astype(np.int64)
    total = h.sum(axis=(3, 4), keepdims=True)
    cell = h * group.n if view == "joint" else count * total
    if view == "total":
        first = count.sum(axis=4, keepdims=True) * total
        second = count.sum(axis=3, keepdims=True) * total
    else:
        first = h.sum(axis=4, keepdims=True) * group.n
        second = h.sum(axis=3, keepdims=True) * group.n
    data = np.stack(np.broadcast_arrays(count, total, first, second, cell), axis=-1)
    lookup = {}
    descriptions = []
    for side in data:
        actions = []
        for j, opening in enumerate(side.tolist()):
            branches = []
            for b in range(2):
                follows = [
                    tuple(sorted(map(tuple, follow[b])))
                    for k, follow in enumerate(opening)
                    if k != j
                ]
                branches.append(tuple(sorted(follows)))
            code = tuple(sorted(branches))
            actions.append(lookup.setdefault(code, len(lookup)))
        descriptions.append(tuple(actions))
    return descriptions


def polarity(group, j, view):
    """Find a sign vector identifying both observations with no test permutation."""
    count, h = group.count[j : j + 2], group.h[j : j + 2]

    def matches(n, y):
        if not np.array_equal(n, count[0]):
            return False
        if view == "total":
            return np.array_equal(y.sum(axis=(2, 3)), h[0].sum(axis=(2, 3)))
        if view == "marginal":
            return all(np.array_equal(y.sum(axis=d), h[0].sum(axis=d)) for d in (2, 3))
        return np.array_equal(y, h[0])

    if matches(count[1], h[1]):
        return 0
    a, b, x, y = np.indices(count.shape[1:])
    for mask in range(1, 1 << group.m):
        p = a, b, x ^ (mask >> a & 1), y ^ (mask >> b & 1)
        if matches(count[1][p], h[1][p]):
            return mask
    raise ValueError("no matching sign vector", group.n, j, view)


def witness(group, view):
    """Construct a set-valued selector on signatures of entire single menus.

    For pairs matching coordinate by coordinate, require an opening that
    maximizes pooled success. On all other pairs require individual optima.
    If several indices have the same signature they must *all* qualify.
    """
    labels = signatures(group, view)
    intersection = {}
    allowed = []
    flipped = {}
    winners = loss = reps = mass = 0
    for i, weight in enumerate(map(int, group.weights)):
        j = 2 * i
        a, b = group.forced[j : j + 2]
        best = int(a.max() + b.max())
        if labels[j] == labels[j + 1]:
            mask = polarity(group, j, view)
            if mask:
                flipped[str(group.ids[i])] = mask
            targets = (a + b, a + b)
            value = int((a + b).max())
            reps += 1
            mass += weight
        else:
            targets = (a, b)
            value = best
        winners += value * weight
        loss += (best - value) * weight
        for row, target in zip(labels[j : j + 2], targets, strict=True):
            key = tuple(sorted(row))
            keep = target == target.max()
            allowed.append(keep)
            rejected = {k for k, ok in zip(row, keep, strict=True) if not ok}
            intersection.setdefault(key, set(key)).difference_update(rejected)
    for row, keep in zip(labels, allowed, strict=True):
        good = intersection[tuple(sorted(row))]
        require(bool(good), "empty optimal intersection", group.n, view)
        require(
            all(ok or k not in good for k, ok in zip(row, keep, strict=True)),
            "invalid choice class",
        )
    return {
        "classes": len(intersection),
        "equal_records": reps,
        "equal_weight": mass,
        "flipped": flipped,
        "loss": loss,
        "wins": winners,
    }


def assess(group):
    """Check signed canonicalization with a second explicit optimality witness."""
    args = group.count, group.h, group.forced, group.weights
    ordinary = ceiling(*args, True)
    unrestricted = ceiling(*args, False)
    bounds = group.bounds()
    selector = {}
    for view in ordinary:
        lower = witness(group, view)
        require(ordinary[view]["wins"] == unrestricted[view]["wins"], "label dependence", view)
        require(Q(ordinary[view]["wins"]) == lower["wins"], "unattainable ceiling", view)
        require(lower["wins"] + lower["loss"] == bounds["free"], "loss check", view)
        require(lower["classes"] == unrestricted[view]["classes"], "signature count", view)
        lower["rate"] = str(Q(lower["wins"], bounds["denominator"]))
        selector[view] = lower
    require(Q(ordinary["joint"]["wins"]) == bounds["free"], "joint ceiling")
    require(Q(ordinary["total"]["wins"]) == bounds["shared"], "total ceiling")
    return {
        "last_designated": ordinary,
        "all_axes": unrestricted,
        "observed": group.agreement(),
        "selector": selector,
        "population": int(group.weights.sum()),
        "denominator": bounds["denominator"],
    }


def report():
    from . import pin
    from .geometry import batches_by_size
    from .population import load, orbit_check

    pin()
    result = {}
    for m in (6, 7, 5):
        if m < 7:
            orbit_check(load(m))
        for group in batches_by_size(m, prior=False):
            result[group.n] = assess(group)

    def pooled(sizes):
        subset = [result[s] for s in sizes]
        mass = sum(p["population"] for p in subset)
        return {
            kind: str(sum(Q(p["selector"][kind]["rate"]) * p["population"] for p in subset) / mass)
            for kind in ("joint", "marginal", "total")
        }

    return {
        "by_size": {str(k): v for k, v in result.items()},
        "named": pooled((26, 28, 30, 32, 34)),
        "heldout": pooled((12, 14, 18, 20)),
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", dest="emit")
    options = parser.parse_args()
    output = (json.dumps(report(), sort_keys=True, indent=2) + "\n").encode()
    if options.emit:
        print(output.decode(), end="")
    else:
        require(Path(__file__).with_name("ceilings.json").read_bytes() == output, "ceiling receipt")
        print("All three observation ceilings verified at every size.")
