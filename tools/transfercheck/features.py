"""Rebuild all public histories, independent of the deployed graph and node order."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from struct import Struct

import numpy as np

from . import require
from .inputs import bits, cuts

SIDE = Struct("<16f")
FEATURE = Struct("<34f")


@lru_cache(maxsize=16384)
def branch(s, n, m, h):
    """Summaries in the distinct-complete-response case.

    Every class is one row. Distances are Hamming distances between complete
    response words, including coordinates already observed. The hardest row
    is determined by the smallest side containing it over all single tests.
    """
    if not s:
        return (0.0,) * 16
    words = tuple(bits(s))
    k = len(words)
    ones = [(s & c).bit_count() for c in cuts(m)]
    sizes = [min(x, k - x) for x in ones]
    distinct = {min(s & c, s & ~c) for c in cuts(m)} - {0}
    top = 2 * max(sizes) / k
    mean = 2 * sum(sizes) / (m * k)
    head = (
        k / n,
        k / n,
        k / (k + 2 ** (h - 1)),
        1 / k,
        1,
        top,
        top,
        mean,
        mean,
        sum(x > 0 for x in sizes) / m,
        len(distinct) / m,
    )
    tail = (0,) * 5
    if k > 1:
        close = {w: m for w in words}
        at_one = at_two = 0
        for a, b in combinations(words, 2):
            d = (a ^ b).bit_count()
            at_one += d == 1
            at_two += d == 2
            close[a] = min(d, close[a])
            close[b] = min(d, close[b])
        smallest = [min(v if (w >> j) & 1 else k - v for j, v in enumerate(ones)) for w in words]
        pairs = k * (k - 1) // 2
        tail = (
            at_one / pairs,
            at_two / pairs,
            sum(close.values()) / (m * k),
            smallest.count(1) / k,
            max(smallest) / k,
        )
    # Round before the ordering comparison, as in the native float32 encoder.
    return SIDE.unpack(SIDE.pack(*head, *tail))


def code(s, col, n, m, h):
    x, y = sorted((branch(s & col, n, m, h), branch(s & ~col, n, m, h)))
    return FEATURE.pack(*(z for pair in zip(x, y, strict=True) for z in pair), h / 8, m / 25)


def restricted(raw):
    return raw[:80] + bytes(48) + raw[128:]


@dataclass
class Graph:
    n: int
    m: int
    pairs: list
    index: dict
    h: np.ndarray
    size: np.ndarray
    stop: np.ndarray
    balance: np.ndarray
    to: np.ndarray
    ids: np.ndarray

    @property
    def roots(self):
        return 2 * len(self.pairs)

    def check(self, data):
        """Associate archived nodes with reachable (arm, survivors, budget) triples."""
        s, m = len(data["h"]), self.m
        specs = {
            "owner": ((s,), "i4"),
            "h": ((s,), "i1"),
            "live": ((s,), "u8"),
            "nodes": ((s, 1 + 3 * m), "i4"),
            "features": ((2, s, m), "i4"),
            "q": ((self.roots, m), "i2"),
            "fixed": ((self.roots,), "i2"),
            "columns": ((self.roots, m), "u8"),
            "last": ((s, m), "i2"),
            "optimum_cost": ((self.roots,), "i2"),
            "weights": ((len(self.pairs),), "i8"),
        }
        for label, (shape, dtype) in specs.items():
            a = data[label]
            require(a.shape == shape and a.dtype == np.dtype(dtype), f"bad {label} array")
        require(np.array_equal(data["weights"], [p.weight for p in self.pairs]), "weights")
        require(
            np.array_equal(data["columns"], [c for p in self.pairs for c in p.menus]), "columns"
        )
        require(np.array_equal(data["q"], [q for p in self.pairs for q in p.q]), "opening values")
        require(np.array_equal(data["fixed"], np.repeat([p.fixed for p in self.pairs], 2)), "fixed")
        require(
            np.array_equal(data["optimum_cost"], [v for p in self.pairs for v in p.cost]),
            "cost of optimal policy",
        )

        source = zip(data["owner"].tolist(), data["live"].tolist(), data["h"].tolist(), strict=True)
        loc = np.array([self.index[key] for key in source], dtype="i4")
        require(np.array_equal(loc[: self.roots], np.arange(self.roots)), "wrong root order")
        require(np.count_nonzero(np.bincount(loc)) == len(self.index), "missing histories")
        node = data["nodes"]
        require(np.array_equal(node[:, 0], self.stop[loc]), "stopping or terminal reward")
        require(np.array_equal(node[:, 1::3], self.balance[loc]), "wrong balance")
        final = (self.balance == 1) & (self.h[:, None] == 1)
        require(
            np.array_equal(data["last"], (final * (1 + (self.size[:, None] == 2)))[loc]),
            "incorrect last-purchase count",
        )
        require(np.array_equal(data["features"], self.ids[:, loc]), "wrong feature vectors")
        edges = node[:, 1:].reshape(s, m, 3)[:, :, 1:]
        valid = self.balance[loc] > 0
        require((edges[~valid] == 0).all(), "invalid edge at a stopped or constant test")
        links = edges[valid]
        require((links >= self.roots).all() and (links < s).all(), "out-of-bounds pointer")
        require(np.array_equal(loc[links], self.to[loc][valid]), "observation update")
        # Every edge has already been checked to decrease h. All non-roots
        # must have incoming edges, even if histories have been duplicated.
        require(
            np.bincount(links.ravel(), minlength=s)[self.roots :].all(),
            "unreachable archived node",
        )
        return loc


def histories(pairs, bank):
    """BFS on *named rows*, computing features separately on physical word sets."""
    n, m = pairs[0].n, len(pairs[0].q[0])
    menus = [c for p in pairs for c in p.menus]
    words = [w for p in pairs for w in p.words]
    states = [(i, (1 << n) - 1, 3) for i in range(len(menus))]
    index = {s: i for i, s in enumerate(states)}
    sizes, stops, features, sides, links = [], [], [], [], []
    for owner, rows, h in states:
        k = rows.bit_count()
        stop = int(k == 1) if h == 0 or k == 1 else -1
        sizes.append(k)
        stops.append(stop)
        order = [0] * m
        to = [(0, 0)] * m
        ids = [(-1, -1)] * m
        if stop < 0:
            s = sum(1 << words[owner][i] for i in bits(rows))
            for j, c in enumerate(menus[owner]):
                yes, no = rows & c, rows & ~c
                if not yes or not no:
                    continue
                order[j] = min(yes.bit_count(), no.bit_count())
                dest = []
                for child in (no, yes):
                    key = (owner, child, h - 1)
                    if key not in index:
                        index[key] = len(states)
                        states.append(key)
                    dest.append(index[key])
                to[j] = tuple(dest)
                raw = code(s, cuts(m)[j], n, m, h)
                ids[j] = tuple(bank.setdefault(key, len(bank)) for key in (raw, restricted(raw)))
            require(any(order), "no informative action on distinct words")
        features.append(ids)
        sides.append(order)
        links.append(to)

    return Graph(
        n,
        m,
        pairs,
        index,
        np.array([s[2] for s in states], dtype="i1"),
        np.array(sizes, dtype="i2"),
        np.array(stops, dtype="i1"),
        np.array(sides, dtype="i2"),
        np.array(links, dtype="i4"),
        np.array(features, dtype="i4").transpose(2, 0, 1),
    )


def rebuild(population):
    """One sorted bank per test width across all sizes of that width."""
    codes = {}
    graphs = {n: histories(pairs, codes) for n, pairs in population.items()}
    ordered = sorted(codes)
    # The last entry catches -1 sentinels for unavailable tests.
    remap = np.full(len(ordered) + 1, -1, dtype="i4")
    remap[[codes[k] for k in ordered]] = np.arange(len(ordered))
    for graph in graphs.values():
        graph.ids = remap[graph.ids]
    bank = np.frombuffer(b"".join(ordered), "<f4").reshape(-1, 34).copy()
    return graphs, bank
