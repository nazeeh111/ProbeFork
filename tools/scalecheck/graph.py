"""Construct reachable states and features without the training or selector code."""

from dataclasses import dataclass
from struct import Struct

import numpy as np

from . import HORIZON, WIDTH, require
from .tables import Menu, menus

FEATURE = Struct("<34f")


@dataclass
class Layer:
    live: tuple[int, ...]
    sizes: np.ndarray
    parent: np.ndarray
    test: np.ndarray
    no: np.ndarray
    yes: np.ndarray
    feature: np.ndarray


@dataclass
class Graph:
    menu: Menu
    layers: list[Layer]

    def packed(self):
        width = (self.menu.n + 7) // 8

        def pack(words):
            raw = b"".join(w.to_bytes(width, "little") for w in words)
            return np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)

        live = pack(w for layer in self.layers for w in layer.live)
        h = np.repeat(
            np.arange(HORIZON + 1, dtype=np.uint8), [len(layer.live) for layer in self.layers]
        )
        return {"columns": pack(self.menu.columns), "live": live, "h": h}

    def details(self):
        # A separate scalar Bellman recurrence checks the optimal value and
        # minimum cost at every state, including states the oracle never visits.
        size = np.concatenate([x.sizes for x in self.layers]).astype(np.uint16)
        children = np.full((len(size), WIDTH, 2), -1, np.int32)
        features = np.full((len(size), WIDTH), -1, np.int32)
        solved = [int(n == 1) for n in size]
        cost = [0] * len(size)
        offset = previous = 0
        for layer in self.layers:
            parent = offset + layer.parent
            low, high = previous + layer.no, previous + layer.yes
            children[parent, layer.test, 0] = low
            children[parent, layer.test, 1] = high
            features[parent, layer.test] = layer.feature
            for p, a, b in zip(parent.tolist(), low.tolist(), high.tolist(), strict=True):
                prize = solved[a] + solved[b]
                spent = cost[a] + cost[b] + int(size[p])
                if prize > solved[p] or (prize == solved[p] and spent < cost[p]):
                    solved[p], cost[p] = prize, spent
            previous, offset = offset, offset + len(layer.live)
        return {
            "size": size,
            "children": children,
            "features": features,
            "optimal": np.asarray(solved, dtype=np.uint16),
            "cost": np.asarray(cost, dtype=np.uint16),
        }


def _indices(bits):
    while bits:
        lowest = bits & -bits
        yield lowest.bit_length() - 1
        bits ^= lowest


def _summaries(menu, columns):
    # Each full response is distinct here. Thus every full-equivalence block
    # has size one and class counts coincide with row counts.
    neighbors = []
    for w in menu.words:
        shells = [0] * (WIDTH + 1)
        for j, u in enumerate(menu.words):
            shells[(w ^ u).bit_count()] |= 1 << j
        neighbors.append(shells)
    known = {}

    def summary(s, h):
        if s not in known:
            n = s.bit_count()
            balance, distinct, cover = [], set(), {}
            for col in columns:
                a, b = s & col, s & ~col
                if not a or not b:
                    continue
                distinct.add(min(a, b))
                balance.append(min(a.bit_count(), b.bit_count()))
                for side in (a, b):
                    size = side.bit_count()
                    cover[size] = cover.get(size, 0) | side
            peak = 2 * max(balance, default=0) / n
            mean = 2 * sum(balance) / (WIDTH * n)
            head = (1 / n, 1.0, peak, peak, mean, mean, len(balance) / WIDTH, len(distinct) / WIDTH)
            if n == 1:
                tail = (0.0,) * 5
            else:
                # The smallest side-size cutoff covering every row equals
                # the maximum, over rows, of their minimum containing side.
                covered = 0
                for hard in sorted(cover):
                    covered |= cover[hard]
                    if covered == s:
                        break
                require(covered == s, "unseparated live set")
                isolated = cover.get(1, 0).bit_count()
                one = two = nearest = 0
                for j in _indices(s):
                    shell = neighbors[j]
                    one += (shell[1] & s).bit_count()
                    two += (shell[2] & s).bit_count()
                    nearest += next(d for d in range(1, WIDTH + 1) if shell[d] & s)
                pairs = n * (n - 1)
                tail = (one / pairs, two / pairs, nearest / (n * WIDTH), isolated / n, hard / n)
            known[s] = n, head + tail
        n, rest = known[s]
        return (n / menu.n, n / menu.n, n / (n + (1 << (h - 1)))) + rest

    return summary


def build(menu, bank):
    columns = menu.columns
    levels = [set() for _ in range(HORIZON + 1)]
    levels[-1].add((1 << menu.n) - 1)
    for h in range(HORIZON, 0, -1):
        for s in levels[h]:
            for col in columns:
                part = s & col
                if part and part != s:
                    levels[h - 1].update((part, s ^ part))

    layers = []
    summary = _summaries(menu, columns)
    prior = {}
    for h, cells in enumerate(levels):
        live = tuple(sorted(cells))
        actions = []
        for p, s in enumerate(live):
            if not h or s.bit_count() == 1:
                continue
            for j, col in enumerate(columns):
                a, b = s & ~col, s & col
                if a and b:
                    u, v = sorted((summary(a, h), summary(b, h)))
                    paired = [x for pair in zip(u, v, strict=True) for x in pair]
                    key = FEATURE.pack(*paired, h / 8, WIDTH / 25)
                    idx = bank.setdefault(key, len(bank))
                    actions.append((p, j, prior[a], prior[b], idx))
        edges = np.asarray(actions, dtype=np.int32).reshape(-1, 5).T.copy()
        layers.append(
            Layer(live, np.asarray([x.bit_count() for x in live], dtype=np.int64), *edges)
        )
        prior = {s: i for i, s in enumerate(live)}
    return Graph(menu, layers)


def corpus():
    bank = {}
    graphs = [build(menu, bank) for menu in menus()]
    x = np.frombuffer(b"".join(bank), dtype="<f4").reshape(-1, 34).copy()
    require(np.all((x >= 0) & (x <= 1)), "feature range")
    return graphs, x
