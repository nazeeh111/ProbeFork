"""Score every possible projected cell, then read off the value at each handoff."""

from functools import cache
from itertools import product
from typing import NamedTuple

import numpy as np


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Layer(NamedTuple):
    # The first three arrays produce the live rows by intersecting a parent
    # cell with a response. The other arrays index tests and assignments.
    parent: np.ndarray | None
    axis: np.ndarray | None
    negative: np.ndarray | None
    children: np.ndarray | None
    index: np.ndarray
    batches: np.ndarray


@cache
def layers(m, b):
    """Ternary digits mean unobserved, observed zero, observed one, respectively."""
    digits = 3 ** np.arange(m, dtype=np.int32)
    codes, masks, levels, available = [], [], [], []
    for t in range(b + 1):
        groups, states, free = [], [], []
        for mask in range(1 << m):
            if mask.bit_count() != t:
                continue
            active = [j for j in range(m) if (mask >> j) & 1]
            groups.append(mask)
            for outcomes in product((1, 2), repeat=t):
                states.append(
                    sum(int(digits[j]) * v for j, v in zip(active, outcomes, strict=True))
                )
                free.append([j for j in range(m) if not (mask >> j) & 1])
        ix = np.full(3**m, -1, dtype=np.int32)
        code = np.array(states, dtype=np.int32)
        ix[code] = np.arange(len(states))
        codes.append(code)
        levels.append(ix)
        available.append(np.array(free, dtype=np.int32))
        masks.append(np.array(groups))
    result = []
    for t, code in enumerate(codes):
        if t:
            # Remove the most significant observed ternary digit.
            axis = np.searchsorted(digits, code, side="right") - 1
            parent = levels[t - 1][code % digits[axis]]
            negative = code < 2 * digits[axis]
            require(np.all(parent >= 0), "missing projection parent")
        else:
            parent = axis = negative = None
        if t < b:
            offset = digits[available[t]]
            next0 = code[:, None] + offset
            children = levels[t + 1][np.stack((next0, next0 + offset), axis=-1)]
            require(np.all(children >= 0), "missing projection child")
        else:
            children = None
        result.append(Layer(parent, axis, negative, children, levels[t], masks[t]))
    return digits, result


def classes(columns, n):
    """Recover the complete-response class mask of every row by all-pairs equality."""
    bits = np.arange(n, dtype=np.uint32)
    answers = (columns[:, :, None] >> bits) & 1
    tests = np.arange(columns.shape[1], dtype=np.uint32)[None, :, None]
    words = (answers << tests).sum(axis=1, dtype=np.uint32)
    equal = words[:, :, None] == words[:, None, :]
    return (equal.astype(np.uint32) << bits).sum(axis=-1, dtype=np.uint32)


def representative(masks):
    # Count trailing zeros. The empty mask may use a dummy index because
    # its score is always zero, even in a menu with one response class.
    return np.bitwise_count((masks & -masks) - np.uint32(1)) % 32


class Projected:
    """Compute the optimization table over every batch and answer, including empty cells."""

    def __init__(self, columns, n, b):
        systems, m = columns.shape
        require(0 < b <= m <= 10 and 0 < n <= 22, "unsupported menu")
        self.full = (1 << n) - 1
        require(columns.dtype == np.uint32 and np.all(columns <= self.full), "column range")
        self.n = n
        self.b = b
        self.columns = columns
        self.classes = classes(columns, n)
        self.digits, self.layout = layers(m, b)
        self.live = [np.full((systems, 1), self.full, dtype=np.uint32)]
        for layer in self.layout[1:]:
            column = columns[:, layer.axis]
            side = np.where(layer.negative, ~column, column)
            self.live.append(self.live[-1][:, layer.parent] & side)

        # A terminal cell certifies its whole mass precisely if it equals
        # the full-response class of one of its members. Repeated words count.
        final = self.live[-1]
        winner = np.take_along_axis(self.classes, representative(final), axis=1) == final
        self.values = [None] * b + [winner * np.bitwise_count(final)]
        self.fixed = self.values[b].reshape(systems, -1, 1 << b).sum(axis=2)
        for t in range(b - 1, -1, -1):
            child = self.values[t + 1][:, self.layout[t].children]
            options = child[..., 0] + child[..., 1]
            self.values[t] = options.max(axis=-1)
        self.roots = options[:, 0]

    def check_baselines(self, data):
        require(np.array_equal(data["cell"], self.classes), "full response class")
        expected = np.concatenate((self.values[0], self.roots), axis=1)
        require(np.array_equal(data["q"], expected), "optimal value or forced opening")
        require(np.array_equal(data["fixed"], self.fixed.max(axis=1)), "best fixed score")
        batches = self.layout[-1].batches
        index = np.searchsorted(batches, data["subset"])
        require(
            np.all(index < len(batches)) and np.array_equal(batches[index], data["subset"]),
            "fixed subset",
        )
        achieved = self.fixed[np.arange(len(index)), index]
        require(np.array_equal(achieved, data["fixed"]), "fixed witness score")

    def handoff(self, traces, terminal):
        """Represent each reached cell once by its lowest surviving row index."""
        policies, systems, n, b = traces.shape
        require((systems, n, b) == (len(self.columns), self.n, self.b), "trajectory shape")
        require(np.all((traces >= -1) & (traces < self.columns.shape[1])), "action outside menu")
        full_shape = traces.shape[:3]
        live = np.full(full_shape, self.full, dtype=np.uint32)
        stopped = np.zeros(full_shape, dtype=bool)
        code = np.zeros(full_shape, dtype=np.int32)
        ids = np.arange(n, dtype=np.uint32)
        system = np.arange(systems)[None, :, None]
        h = np.empty((policies, systems, b + 1), dtype=np.uint8)
        h[:, :, 0] = self.values[0][:, 0]
        for t in range(1, b + 1):
            action = traces[..., t - 1]
            chosen = np.take_along_axis(action, representative(live), axis=2)
            require(np.array_equal(action, chosen), "inconsistent action at shared history")
            active = action >= 0
            require(not np.any(active & stopped), "action after stop")
            stopped = ~active
            test = np.maximum(action, 0)
            cuts = self.columns[system, test]
            answer = ((cuts >> ids) & 1).astype(np.int32)
            child = live & np.where(answer, cuts, ~cuts)
            require(not np.any(active & (child == live)), "nonsplitting action")
            live = np.where(active, child, live)
            code += np.where(active, self.digits[test] * (1 + answer), 0)
            index = np.where(active, self.layout[t].index[code], 0)
            require(not np.any(index < 0), "invalid batch assignment")
            require(
                not np.any(active & (self.live[t][system, index] != live)), "projection mismatch"
            )
            credit = self.values[t][system, index]
            leaders = representative(live) == ids
            # Stops before the switch bind, so give only the already
            # resolved rows. Each other cell contributes one optimal count.
            value = np.where(stopped, live == self.classes[None], leaders * credit).sum(axis=2)
            require(np.all(value <= h[:, :, t - 1]), "a longer prefix improved the optimum")
            h[:, :, t] = value
        require(np.array_equal(live, terminal), "terminal survivors")
        require(
            np.array_equal(h[:, :, -1], (terminal == self.classes).sum(axis=2)), "terminal credit"
        )
        return h


def recompute(data):
    """Use a slab of systems to bound the workspace for wide panels."""
    traces = data["traces"]
    p, s, n, b = traces.shape
    h = np.empty((p, s, b + 1), dtype=np.uint8)
    for lo in range(0, s, 64):
        take = slice(lo, lo + 64)
        grid = Projected(data["columns"][take], n, b)
        grid.check_baselines({k: data[k][take] for k in ("cell", "q", "fixed", "subset")})
        h[:, take] = grid.handoff(traces[:, take], data["live"][:, take])
    return h
