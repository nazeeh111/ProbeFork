"""Exact policy statistics for a shared prediction table and two alternatives.

Each input is a sequence of complete response words in specimen order.
The solver groups by partial words and never evaluates a learned controller.
"""

from __future__ import annotations

from collections import Counter
from functools import cache
from itertools import combinations, product
from typing import NamedTuple


def require(condition, *what):
    if not condition:
        raise ValueError(*what)


def word_table(columns, n=16):
    require(all(type(c) is int and 0 <= c < 1 << n for c in columns), "bad column")
    return tuple(sum(((c >> i) & 1) << j for j, c in enumerate(columns)) for i in range(n))


def classes(words):
    blocks = {}
    for i, w in enumerate(words):
        blocks.setdefault(w, []).append(i)
    return tuple(tuple(ids) for ids in blocks.values())


def verify_swap(arms, e):
    """Return the two changed ordinary cells, first the one aligned on A."""
    require(type(e) is int and 0 <= e < 7, "invalid changed test")
    require(len(arms) == 3 and all(len(r) == 16 for r in arms), "table shape")
    require(all(type(w) is int and 0 <= w < 128 for a in arms for w in a), "word out of range")
    x, y, z = arms
    ordinary = tuple(w & ~(1 << e) for w in x)
    require(
        all(tuple(w & ~(1 << e) for w in a) == ordinary for a in (y, z)), "ordinary reading changed"
    )
    require(Counter(y) == Counter(z), "conditional response distribution")
    require(classes(x) == classes(y) == classes(z), "setting partitions")
    pairs = {}
    for cell in classes(ordinary):
        if not any(y[i] != z[i] for i in cell):
            continue
        require(len(cell) == 2 and all(y[i] != z[i] for i in cell), "changed cell size")
        a, b = cell
        require(all(t[a] != t[b] for t in arms), "unsplit pair")
        key = int(y[a] != x[a])
        require(key not in pairs, "two changes in the same direction")
        pairs[key] = cell
    require(set(pairs) == {0, 1}, "missing opposite pair")
    for a in (y, z):
        require(
            4 <= sum(u != v for u, v in zip(x, a, strict=True)) <= 12,
            "distance from shared setting",
        )
    return pairs[0], pairs[1]


class Price(NamedTuple):
    wins: int
    spend: int
    ties: int = 1
    cheap: int = 1


def best(options):
    wins = max(t.wins for t in options)
    winners = [t for t in options if t.wins == wins]
    spend = min(t.spend for t in winners)
    return Price(
        wins, spend, sum(t.ties for t in winners), sum(t.cheap for t in winners if t.spend == spend)
    )


def combine(a, b, purchased):
    return Price(a.wins + b.wins, a.spend + b.spend + purchased, a.ties * b.ties, a.cheap * b.cheap)


class Node:
    """A decision cell conditional on an unordered set of purchased coordinates."""

    def __init__(self, arms, rows, pairs):
        self.rows = rows
        x, y, z = rows
        self.mass = m = len(x) + len(y)
        self.names = len(x | y), len(x | z)
        self.wins = tuple(m if n == 1 else 0 for n in self.names)
        self.assisted = int(len(x) == 1) + int(len(y) == 1)
        self.joint = (
            m
            if len({t[i] for t, ids in zip(arms[:2], rows[:2], strict=True) for i in ids}) == 1
            else 0
        )
        self.branches = {}
        # An affected terminal cell must hold just one x world and one
        # alternative world for the same isolated ordinary pair.
        u, v = self.wins
        if u != v:
            affected = pairs[int(v > u)]
            require(
                m == 2 and len(x) == len(y) == len(z) == 1 and x | y | z == set(affected),
                "unexplained utility change",
            )
        if self.names[0] != self.names[1]:
            require(abs(self.names[0] - self.names[1]) == 1, "unexpected name contrast")


def build(arms, e):
    """All cells of all projections through depth three, including stopping."""
    pairs = verify_swap(arms, e)
    layers = []
    for d in range(4):
        layer = {}
        for chosen in combinations(range(7), d):
            mask = sum(1 << j for j in chosen)
            bins = []
            for arm in arms:
                groups = {}
                for i, w in enumerate(arm):
                    groups.setdefault(w & mask, set()).add(i)
                bins.append(groups)
            for label in bins[0].keys() | bins[1].keys():
                rows = tuple(g.get(label, set()) for g in bins)
                layer[mask, label] = Node(arms, rows, pairs)
        layers.append(layer)
    for level, child in zip(layers[:-1], layers[1:], strict=True):
        for (mask, label), node in level.items():
            for j in range(7):
                bit = 1 << j
                if bit & mask:
                    continue
                sub = tuple(child.get((mask | bit, label | outcome)) for outcome in (0, bit))
                if all(sub):
                    require(sum(t.mass for t in sub) == node.mass, "branch mass")
                    node.branches[j] = sub
    zero = layers[0][0, 0]
    require(len(zero.branches) == 7, "constant opening")
    return layers


def schedule(layers, e, stage):
    """Public score when E is permitted only at the indicated one-based stage.

    Stage zero withholds E. Stage four permits E whenever useful.
    """
    for depth in range(3, -1, -1):
        for node in layers[depth].values():
            costs = []
            for side, count in enumerate(node.wins):
                options = [Price(count, 0)]
                choices = {}
                for j, (a, b) in node.branches.items():
                    if j == e and stage not in (depth + 1, 4):
                        continue
                    item = combine(a.values[side], b.values[side], node.mass)
                    choices[j] = item
                    options.append(item)
                costs.append(best(options))
                if not depth:
                    if not side:
                        forced = []
                    forced.append(choices)
            node.values = tuple(costs)
    root = layers[0][0, 0]
    return root.values, forced


def coupled(layers):
    """Optimize a single tree, partial initial commitments and objectives.

    The independent scores must already have been computed by schedule(...,4).
    A restricted observation can be supplemented with knowledge of the pair.
    """
    for depth in range(3, -1, -1):
        for cell in layers[depth].values():
            cell.separate = combine(*cell.values, 0)
            cell.distinct = any(
                c.names[0] != c.names[1] for sub in cell.branches.values() for c in sub
            )
            options = {
                "common": [Price(sum(cell.wins), 0)],
                "assisted": [Price(cell.assisted, 0)],
                "joint": [Price(cell.joint, 0)],
                "reveal": [Price(abs(cell.wins[0] - cell.wins[1]), 0)],
                "first": [Price(sum(cell.wins), 0)],
                "second": [Price(sum(cell.wins), 0)],
                "features": [Price(sum(cell.wins), 0)],
            }
            cell.total = 1
            cell.forced = {}
            for j, (a, b) in cell.branches.items():
                cell.total += a.total * b.total
                for task in options:
                    price = cell.mass if task in ("assisted", "joint", "reveal") else 2 * cell.mass
                    result = combine(a.opts[task], b.opts[task], price)
                    options[task].append(result)
                    if depth == 0:
                        cell.forced.setdefault(task, {})[j] = result
            cell.opts = {k: best(items) for k, items in options.items()}
            for key, limit in (("first", 1), ("second", 2)):
                if depth >= limit:
                    cell.opts[key] = cell.separate
            if cell.distinct:
                cell.opts["features"] = cell.separate
    return layers[0][0, 0]


def certificates(arms, e):
    """Compute opening prices, observation ceilings and sensor availability."""
    layers = build(arms, e)
    prices = []
    for t in range(5):
        optimum, forced = schedule(layers, e, t)
        prices.append(optimum)
    root = coupled(layers)
    left, right = (tuple(d[j] for j in range(7)) for d in forced)
    require(not root.distinct, "root observation differs")
    require(prices[0][0] == prices[0][1], "no-E optima differ")
    a, b = prices[-1]
    require(a == best(left) and b == best(right), "opening optimum")
    c = root.opts
    require(
        c["common"].wins
        <= c["second"].wins
        <= c["features"].wins
        <= c["first"].wins
        <= root.separate.wins,
        "information hierarchy",
    )
    require(
        c["first"] == best([combine(u, v, 0) for u, v in zip(left, right, strict=True)]),
        "forced-opening accounting",
    )
    require(root.separate.wins - c["common"].wins <= 4, "common policy loss exceeds four")
    require(c["reveal"].wins in (0, 2, 4, 6, 8), "invalid disagreement mass")
    for i, baseline in enumerate((a, b)):
        require(
            all(prices[0][i].wins <= p[i].wins <= baseline.wins for p in prices[1:4]),
            "sensor restriction monotonicity",
        )
    return layers, tuple(prices), (left, right)


def fixed(arms):
    """Fixed public counts for a common set of up to three tests."""
    scores = []
    for chosen in combinations(range(7), 3):
        mask = sum(1 << j for j in chosen)
        pair = []
        for other in arms[1:]:
            groups = {}
            for arm in (arms[0], other):
                for i, w in enumerate(arm):
                    groups.setdefault(w & mask, []).append(i)
            pair.append(sum(len(g) for g in groups.values() if len(set(g)) == 1))
        scores.append(pair)
    return max(x for x, _ in scores), max(y for _, y in scores), max(sum(pair) for pair in scores)


def known(arms):
    """Optimum counts and pooled purchases when planning knows the setting."""

    @cache
    def visit(words, remaining):
        if len(words) == 1:
            return 1, 0
        candidates = [(0, 0)]
        if remaining:
            for j in range(7):
                parts = [tuple(w for w in words if (w >> j & 1) == bit) for bit in (0, 1)]
                if all(parts):
                    a, b = (visit(part, remaining - 1) for part in parts)
                    candidates.append((a[0] + b[0], a[1] + b[1] - len(words)))
        return max(candidates)

    x, y, z = (visit(tuple(sorted(t)), 3) for t in arms)
    require(y == z, "known arm mismatch")
    visit.cache_clear()
    return x[0] + y[0], -x[1] - y[1]


def census(layers):
    """Count all useful choices, stops and their terminal outcome distribution.

    The key (a,b,d) records two specimen counts and the mass of terminal
    transcripts at which a public specimen verdict would tell the pair apart.
    """
    for level in reversed(layers):
        for cell in level.values():
            u, v = cell.wins
            tab = Counter({(u, v, abs(u - v)): 1})
            for a, b in cell.branches.values():
                for ((p, q, d), na), ((r, s, f), nb) in product(a.tab.items(), b.tab.items()):
                    tab[p + r, q + s, d + f] += na * nb
            cell.tab = tab
    u = layers[0][0, 0]
    result = u.tab
    require(result.total() == u.total, "program inventory")
    for key, freq in result.items():
        a, b, d = key
        require(
            0 < freq
            and d % 2 == 0
            and abs(a - b) <= d
            and d + abs(a - b) <= 8
            and (d + a - b) % 4 == 0,
            "two-pair decomposition",
        )
    for target, fn in [
        (u.values[0], lambda a, b, d: a),
        (u.values[1], lambda a, b, d: b),
        (u.opts["common"], lambda a, b, d: a + b),
        (u.opts["reveal"], lambda a, b, d: d),
    ]:
        wins = max(fn(*key) for key in result)
        ways = sum(count for key, count in result.items() if fn(*key) == wins)
        require((wins, ways) == (target.wins, target.ties), "counted optima")
    return result
