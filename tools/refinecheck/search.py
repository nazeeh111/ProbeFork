"""Enumerate nonempty belief sets and propagate all frozen heads over split edges."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from math import lcm, tanh
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = ROOT/"experiments/refinement/PROTOCOL.md"
PLAN_HASH = "425849aff9df3e133b0177376dff93e11ed5592995e5c20d6ecf8f992c47b621"
FIT = ROOT/"results/placement/fit"


def require(ok, *detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checksum(matrix):
    return sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()


@dataclass(frozen=True)
class Head:
    label: str
    weights: tuple[float, float, float]
    scaled: tuple[int, int, int]

    @classmethod
    def make(cls, label, weights):
        ratios = [z.as_integer_ratio() for z in weights]
        den = lcm(*(d for n, d in ratios))
        return cls(label, weights, tuple(n*(den//d) for n, d in ratios))

    def signed(self, worlds, names):
        a, b, c = self.scaled
        return a + 2*b*(worlds-names) + c*worlds > 0

    def certified(self, settings):
        # Over all possible multiplicities, a single surviving name must always
        # pass. The two largest per-name contributions must already fail.
        a, b, c = self.scaled
        per = [2*b*(j-1)+j*c for j in range(1, settings+1)]
        return a+min(per) > 0 and max(per) < 0 and a+2*max(per) <= 0

    def terminal(self, worlds, names):
        a, b, c = self.weights
        test = a*(1/worlds) + b*((2*(worlds-names))/worlds) + c
        return worlds*(3*tanh(4*test))


def roster(depth=False):
    require(digest(PLAN) == PLAN_HASH, "plan drift")
    heads, inputs = [], {}
    for method in (("plan", "sample", "next") if depth else ("plan", "sample")):
        for seed in range(26001, 26025):
            label = f"{method}-{seed}"
            file = FIT/(label+".npz")
            inputs[label] = digest(file)
            with np.load(file, allow_pickle=False) as data:
                w, b = data["weight"], data["bias"]
                require(w.shape == (1, 2) and b.shape == (1,), label, "shape")
                require(w.dtype == b.dtype == np.dtype("float64"), label, "dtype")
                heads.append(Head.make(label, (*w[0].tolist(), b.item())))
    heads.append(Head.make("hand", (3., 1., -2.)))
    return tuple(heads), inputs


@dataclass
class Layer:
    states: tuple[int, ...]
    sizes: np.ndarray
    names: np.ndarray
    links: tuple[dict[int, tuple[int, int]], ...]
    parent: np.ndarray
    bits: np.ndarray
    zero: np.ndarray
    one: np.ndarray
    start: np.ndarray
    active: np.ndarray

    @classmethod
    def build(cls, states, n, columns):
        size, names, connections, edges = [], [], [], []
        index = {}
        for i, s in enumerate(states):
            size.append(s.bit_count())
            names.append(((s & ((1 << n)-1)) | (s >> n)).bit_count())
            links = {}
            for j, col in enumerate(columns):
                yes = col & s
                if 0 < yes < s:
                    a = index.setdefault(s ^ yes, len(index))
                    b = index.setdefault(yes, len(index))
                    edges.append((i, 1 << j, a, b))
                    links[j] = a, b
            connections.append(links)
        parent, bits, left, right = np.asarray(edges, dtype=np.int32).reshape(-1, 4).T
        active, start = np.unique(parent, return_index=True)
        result = cls(states, np.array(size), np.array(names), tuple(connections),
                     parent, bits, left, right, start, active)
        return result, tuple(index)


class Search:
    """State equivalence is exact because every purchased column is constant."""

    def __init__(self, names, columns, horizon):
        self.names = names
        self.width = len(columns)
        self.height = horizon
        self.levels = []
        states = ((1 << (2*names))-1,)
        for d in range(horizon+1):
            level, states = Layer.build(states, names, columns if d < horizon else ())
            self.levels.append(level)
        self.code = 1+2*names*horizon
        self.openings, self.best = self.optimum()

    def decode(self, score):
        value = int(score)
        wins = -(-value//self.code)
        return wins, wins*self.code-value

    def optimum(self):
        # One scalar order encodes maximize wins, then minimize expense.
        future = None
        for d in range(self.height, -1, -1):
            cur = self.levels[d]
            stop = (cur.names == 1)*cur.sizes*self.code
            if len(cur.parent):
                prices = future[cur.zero]+future[cur.one]-cur.sizes[cur.parent]
                selected = np.maximum.reduceat(prices, cur.start)
                stop[cur.active] = np.maximum(stop[cur.active], selected)
            future = stop
        require(len(prices) == self.width, "constant root action")
        return tuple(map(self.decode, prices)), self.decode(stop[0])

    def choices(self, models, copies=(1,), *, full_only=False):
        """Return every maximizing action mask by current and simulated depth."""
        @cache
        def utilities(size, names):
            return [p.terminal(int(size)*d, int(names)) for d in copies for p in models]

        masks = {}
        following = {}
        count = len(copies)*len(models)
        for stage in range(self.height, -1, -1):
            cur = self.levels[stage]
            current = {}
            h = self.height-stage
            leaf = np.array([utilities(s, n) for s, n in zip(cur.sizes, cur.names, strict=True)],
                            dtype=np.float64).reshape(-1, count)
            if not full_only or not h:
                current[0] = leaf
            for depth in (range(1, h+1) if not full_only else ([h] if h else [])):
                out = leaf.copy()
                winners = np.zeros(out.shape, dtype=np.uint16)
                if len(cur.parent):
                    after = following[depth-1]
                    score = after[cur.zero]+after[cur.one]
                    out[cur.active] = np.maximum.reduceat(score, cur.start, axis=0)
                    # For all subsequent lookaheads retain the unrounded value.
                    top = np.rint(1e6*out)
                    rounded = np.rint(1e6*score)
                    ties = (rounded == top[cur.parent])*cur.bits[:, None]
                    winners[cur.active] = np.add.reduceat(ties, cur.start, axis=0)
                    require(winners[cur.active].all(), "no greedy purchase", stage, depth)
                masks[stage, depth] = winners
                current[depth] = out
            following = current
        return masks
