"""Enumerate every informative residual history, merging equal live sets and horizons."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from pathlib import Path

import numpy as np

from probefork import Mixture, Selector, Table
from tools.mixture import example, expanded

ROOT = Path(__file__).resolve().parents[2]
ORDER, THRESHOLD, PREFIX, BUDGET, WIDTH = 34, 16, 29, 6, 9
PLAN = Path(__file__).with_name("PROTOCOL.md")


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Case:
    boundary: str
    threshold: int
    arm: str

    @property
    def name(self):
        tag = "minus" if self.threshold == -1 else str(self.threshold)
        return f"{self.boundary}-{tag}-{self.arm}"

    @property
    def q(self):
        return tuple(
            q for q in range(PREFIX + 1)
            if max(-1, min(4, THRESHOLD - q)) == self.threshold
        )

    @property
    def multiplicity(self):
        return sum(comb(PREFIX, q) for q in self.q)

    def menu(self):
        compact = self.boundary == "union"
        seeds = example(compact=compact)
        if self.threshold == -1:
            seeds = (seeds[2],) * 3
        elif self.threshold == 4:
            seeds = (seeds[0],) * 3
        left, right = expanded(seeds, 5, 3, min(3, max(0, self.threshold)))
        table = left if self.arm == "left" else right
        require(table.m == WIDTH and len(table.blocks) == table.n, "not a distinct-word menu")

        # Validate the conditional experiment for every possible prefix *weight*.
        # Each of its permutations has the same predictions on remaining positions.
        full = Mixture(ORDER, self.arm, THRESHOLD, compact)
        for q in self.q:
            mask = (1 << q) - 1
            history = tuple((5 + j, mask >> j & 1) for j in range(PREFIX))
            require(full.count(history) == table.n, "wrong residual population")
            for x, bits in zip(left.rows(), table.rows(), strict=True):
                raw = sum(v << j for j, v in enumerate(x))
                name = (raw & 31) | (mask << 5) | ((raw >> 5) << (5 + PREFIX))
                name ^= (q & 1) << full.e
                word = full.word(name) ^ ((q & 1) << full.e)
                local = (word & 31) | (word >> (5 + PREFIX)) << 5
                require(local == sum(v << j for j, v in enumerate(bits)), "wrong local polarity")
        return table


CASES = tuple(
    Case(guard, level, arm)
    for guard in ("distance", "union")
    for level in range(-1, 5)
    for arm in ("left", "right")
)


def packed(items, n):
    width = (n + 7) // 8
    return np.frombuffer(
        b"".join(x.to_bytes(width, "little") for x in items), dtype=np.uint8
    ).reshape(-1, width)


def graph(table: Table, bank: dict, horizon=BUDGET):
    """Return the full acyclic graph and append its distinct score inputs to bank."""
    require(table.m == WIDTH and len(table.blocks) == table.n, "distinct nine-bit rows required")
    require(1 <= horizon <= BUDGET, "unexpected budget")
    sets = [set() for _ in range(horizon + 1)]
    sets[horizon].add(table.full)
    for h in range(horizon, 0, -1):
        for live in sets[h]:
            for j in table.splitters(live):
                a = table.columns[j] & live
                sets[h - 1].update((a, live ^ a))
    nodes = [(h, live) for h, layer in enumerate(sets) for live in sorted(layer)]
    idx = {node: i for i, node in enumerate(nodes)}
    m = len(nodes)
    edges = np.full((m, WIDTH, 2), -1, np.int32)
    features = np.full((m, WIDTH), -1, np.int32)
    selector = Selector(table)
    for i, (h, live) in enumerate(nodes):
        if not h:
            continue
        for j in table.splitters(live):
            a = table.columns[j] & live
            edges[i, j] = [idx[h - 1, live ^ a], idx[h - 1, a]]
            key = np.asarray(selector.features(live, h, j), dtype=np.float32).tobytes()
            features[i, j] = bank.setdefault(key, len(bank))
    size = np.array([s.bit_count() for _, s in nodes], np.uint16)
    remaining = np.array([h for h, _ in nodes], np.uint8)
    legal = features >= 0
    require(np.all(legal.sum(1) <= WIDTH - horizon + remaining), "too many informative tests")
    require(np.array_equal(legal.any(1), (size > 1) & (remaining > 0)), "invalid terminal")
    require(
        np.all(size[edges[legal]].sum(1) == np.broadcast_to(size[:, None], legal.shape)[legal]),
        "inconsistent partition",
    )
    return dict(
        columns=packed(table.columns, table.n),
        live=packed((s for _, s in nodes), table.n),
        size=size,
        h=remaining,
        children=edges,
        features=features,
    )


def enumerate_graphs():
    bank = {}
    graphs = {}
    population = {}
    for case in CASES:
        table = case.menu()
        graphs[case.name] = g = graph(table, bank)
        key = case.boundary, case.arm
        population[key] = population.get(key, 0) + table.n * case.multiplicity
        print(case.name, table.n, "names", len(g["h"]), "states", len(bank), "inputs", flush=True)
    for (boundary, arm), n in population.items():
        require(n == Mixture(ORDER, arm, THRESHOLD, boundary == "union").n, "population")
    codes = np.frombuffer(b"".join(bank), dtype=np.float32).reshape(-1, 34).copy()
    require(np.all((0 <= codes) & (codes <= 1)), "out-of-range features")
    return graphs, codes
