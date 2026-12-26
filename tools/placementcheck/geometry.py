"""Prove where public-name counts change and check every partial word."""

from __future__ import annotations


from .forest import require, verify_swap


def signature(x, y, m, n):
    """Exact integer representation of the thirteen child features.

    The first five counts are encoded twice by injective transforms.
    The last three are normalized with denominators shared at fixed mass.
    """
    words = [x[i] for i in m] + [y[i] for i in n]
    w = len(words)
    sides = [sum((word >> j) & 1 for word in words) for j in range(7)]
    small = [min(c, w - c) for c in sides]
    return (
        w,
        len(m | n),
        len(set(words)),
        min(len(m), len(n)),
        max(len(m), len(n)),
        sum(k > 0 for k in small),
        sum(small),
        max(small),
    )


def provable(x, y):
    """Count live worlds for which the full word is a public name certificate."""
    by_word = {}
    for table in (x, y):
        for i, w in enumerate(table):
            by_word.setdefault(w, set()).add(i)
    return {w for w, ids in by_word.items() if len(ids) == 1}


def check(arms, e, layers):
    pairs = verify_swap(arms, e)
    x, y, z = arms
    bits = tuple(x[pair[0]] & ~(1 << e) for pair in pairs)
    split = bits[0] ^ bits[1]
    require(split != 0, "ordinary cells indistinguishable")
    possible = provable(x, y), provable(x, z)
    changes = []
    for depth, level in enumerate(layers):
        changed = 0
        for (mask, label), node in level.items():
            m, n, k = node.rows
            here = [int((word ^ label) & mask & ~(1 << e) == 0) for word in bits]
            sign = here[0] - here[1]
            require(
                node.names[1] - node.names[0] == (sign if mask & (1 << e) else 0),
                "incorrect distinct-name contrast",
            )
            if node.names[0] != node.names[1]:
                changed += 1
            # Check the precise child inputs, including masked statistics.
            a = signature(x, y, m, n)
            b = signature(x, z, m, k)
            require(
                a[:1] + a[2:] == b[:1] + b[2:] and (depth > 1 or a == b), "feature alias failed"
            )
            if depth <= 1:
                now = []
                for table, idx, solved in ((y, n, possible[0]), (z, k, possible[1])):
                    now.append(
                        sum(x[i] in solved for i in m) + sum(table[i] in solved for i in idx)
                    )
                require(now[0] - now[1] == 4 * sign, "full-menu contrast")
                if depth == 0:
                    full = now[0]
                else:
                    require(
                        node.distinct == bool(mask & (split | (1 << e))),
                        "unexpected step-two signal",
                    )
        changes.append(changed)
    require(changes[:3] == [0, 0, 4 * split.bit_count()], "two-purchase signature")
    return dict(separators=split.bit_count(), full=full, distinct_cells=changes)


def exposure(layers, e):
    """Smallest and largest number of worlds charged for E at each optimum."""
    for level in reversed(layers):
        for node in level.values():
            intervals = []
            for s, goal in enumerate(node.values):
                wins = []
                if node.wins[s] == goal.wins:
                    wins.append((0, 0, 0, 0, 0))
                for j, (a, b) in node.branches.items():
                    if a.values[s].wins + b.values[s].wins != goal.wins:
                        continue
                    price = a.values[s].spend + b.values[s].spend + node.mass
                    if j == e:
                        wins.append((price, *(node.mass,) * 4))
                    else:
                        lo, hi, cl, ch = (
                            u + v for u, v in zip(a.intervals[s], b.intervals[s], strict=True)
                        )
                        wins.append((price, lo, hi, cl, ch))
                cheap = [item for item in wins if item[0] == goal.spend]
                vals = (
                    min(w[1] for w in wins),
                    max(w[2] for w in wins),
                    min(w[3] for w in cheap),
                    max(w[4] for w in cheap),
                )
                require(0 <= vals[0] <= vals[2] <= vals[3] <= vals[1] <= node.mass, "E exposure")
                intervals.append(vals)
            node.intervals = tuple(intervals)
    return layers[0][0, 0].intervals


def mandatory(layers, e, stage):
    """Force a purchase of E on every path exactly at this one-based stage.

    Predictable answers consume a purchase too. Before this stage, stopping
    is forbidden. Afterward the unrestricted suffix is optimal.
    """
    bit = 1 << e
    for depth in range(stage - 1, -1, -1):
        for (mask, label), node in layers[depth].items():
            if bit & mask:
                continue
            actions = (
                [bit]
                if depth + 1 == stage
                else [1 << j for j in range(7) if j != e and not (1 << j) & mask]
            )
            options = [[], []]
            for test in actions:
                children = [layers[depth + 1].get((mask | test, label | b)) for b in (0, test)]
                for s in (0, 1):
                    value, cost = 0, node.mass
                    for c in children:
                        if c is None:
                            continue
                        if test == bit:
                            m, k = c.values[s][:2]
                        else:
                            m, k = c.fixed_stage[s]
                        value += m
                        cost += k
                    options[s].append((value, cost))
            node.fixed_stage = tuple(max(c, key=lambda z: (z[0], -z[1])) for c in options)
    return layers[0][0, 0].fixed_stage


def restrictions(layers, prices, forced, e):
    limits = exposure(layers, e)
    required = [mandatory(layers, e, t) for t in (1, 2, 3)]
    for s, side in enumerate(forced):
        goal = prices[-1][s].wins
        first = side[e].wins
        require(
            required[0][s] == side[e][:2] and first >= required[1][s][0] >= required[2][s][0],
            "scheduled E",
        )
        require((limits[s][1] == 32) == (first == goal), "frontloading E")
        require((limits[s][0] == 0) == (prices[0][s].wins == goal), "unnecessary E")
        require(prices[1][s].wins == max(first, prices[0][s].wins), "optional first")
    return limits, required
