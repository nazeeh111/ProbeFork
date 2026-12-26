"""Exact classical baselines and deployment over all tie priorities."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from itertools import permutations
import os
import subprocess
import sys

import numpy as np

from probefork import Oracle, Table

from .data import HERE, ROOT, digest, require

SOURCE = HERE / "play.cpp"
BASELINES = ("random", "entropy", "last", "rollout", "witness", "fixed", "analytic", "shared")
UNIT = 256  # Larger than the total purchases for any one forced tree here.


def build():
    lib = ROOT / "work/native" / ("binding-" + digest(SOURCE)[:12] + ".so")
    lib.parent.mkdir(exist_ok=True, parents=True)
    temp = lib.with_suffix(f".{os.getpid()}.so")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-O3", "-dynamiclib" if sys.platform == "darwin" else "-shared",
                    "-fPIC", str(SOURCE), "-o", str(temp)], check=True)
    temp.replace(lib)
    function = ct.CDLL(str(lib)).paths
    function.argtypes = [ct.c_int]*4 + [ct.c_void_p]*7
    function.restype = ct.c_int
    return function


@cache
def priorities(m):
    order = np.array(list(permutations(range(m))), np.uint8)
    rank = np.argsort(order, axis=1).astype(np.int16)
    masks = np.arange(1 << m)[:, None, None]
    active = (masks >> np.arange(m)) & 1
    picks = np.where(active, rank[None], m).argmin(-1).astype(np.uint8)
    return picks, rank


def tied(logits, legal):
    """Bit mask of every maximizer, or zero at an inactive branch."""
    require(logits.shape == legal.shape and np.isfinite(logits).all(), "invalid scores")
    best = np.where(legal, logits, -np.inf).max(-1, keepdims=True)
    mask = np.sum((legal & (logits == best)) << np.arange(legal.shape[-1]),
                  axis=-1, dtype=np.uint8)
    return np.ascontiguousarray(mask)


def fixed(n, counts):
    """Best ordered triple for each opening. Skip constant readings."""
    d, m = counts.n.shape[:2]
    first = counts.n[:, :, :, 0].sum(-1)
    size = counts.n
    third = counts.sizes
    forced = np.full((d, m), -10**6, np.int64)
    for j, a, z in permutations(range(m), 3):
        second = size[:, j, :, a]
        cells = third[:, j, :, a, :, z]
        wins = (cells == 1).sum((1, 2, 3))
        tests = n + (first[:, j]*(second.min(-1) > 0)).sum(1)
        tests += (second*(cells.min(-1) > 0)).sum((1, 2))
        forced[:, j] = np.maximum(forced[:, j], UNIT*wins-tests)
    return forced


def code_to_outcome(encoded):
    spent = (-encoded) % UNIT
    win = (encoded + spent) // UNIT
    return win, spent


class Game:
    """Reusable common-priority tables for a group of menus of the same shape."""

    def __init__(self, pop, counts, native):
        self.bits = pop.bits
        self.d, self.n, self.m = self.bits.shape
        self.counts = counts
        self.play = native
        self.picks, self.rank = priorities(self.m)
        self.p = len(self.rank)
        self.size = np.ascontiguousarray(counts.n, dtype=np.uint8)
        self.hits = np.ascontiguousarray((counts.sizes == 1).sum(-1, dtype=np.uint8))
        self.balance = (counts.n[:, :, :, 0].sum(-1).min(-1),
                        counts.n.min(-1), counts.sizes.min(-1))
        self.legal = tuple(v > 0 for v in self.balance)
        require(2 <= self.n <= 38 and 3 <= self.m <= 7 and self.legal[0].all(),
                "unexpected support")
        self._solve()

    def _solve(self):
        # After two answers each occupied cell of at most two names can be
        # resolved. In a larger cell at most one name can be isolated.
        n = self.counts.n.astype(np.int32)
        h = self.counts.h
        g = np.where(n <= 2, n, (h > 0).astype(np.int32))
        self.final_value = g.sum(-1)
        cost = np.where(n > 1, n, 0).sum(-1) + n.sum(-1)
        self.penultimate = UNIT*self.final_value - cost
        scores = np.where(self.legal[1], self.penultimate, -10**6).max(-1)
        branches = n[:, :, :, 0, :].sum(-1)
        scores = np.where(branches <= 1, UNIT*branches, scores)
        self.forced = scores.sum(-1) - self.n
        self.q, self.cost = code_to_outcome(self.forced)
        self.batch = fixed(self.n, self.counts)
        # The generic reference may stop even if a cell contains several
        # distinct names, saving a purchase on a hopeless branch. Compute
        # that additional cost benchmark separately from the three-test task.
        variable = np.where((g > 0) & (n > 1), n, 0).sum(-1) + n.sum(-1)
        stop = np.where(self.legal[1], UNIT*self.final_value-variable, -10**6).max(-1)
        best = np.maximum(stop, UNIT*(branches == 1))
        self.optional = best.sum(-1) - self.n
        w, cost = code_to_outcome(self.optional)
        require(np.array_equal(self.q, w) and np.all(self.cost >= cost), "stopping order")

    def compare(self):
        """Check the formula on every menu using the generic recursion."""
        for i, bits in enumerate(self.bits):
            columns = tuple(map(int, (1 << np.arange(self.n, dtype=np.int64)) @ bits))
            oracle = Oracle(Table(self.n, columns))
            expected = np.array([t.solved*UNIT+t.neg_cost for t in oracle.q(3)])
            require(np.array_equal(expected, self.optional[i]), "forced formula mismatch", i)
            require(oracle.fixed(3)[0] == code_to_outcome(self.batch[i].max())[0],
                    "fixed oracle", i)

    def run(self, first, second, last):
        """Record the actual root, wins and measurement charges for every priority."""
        arrays = [first, second, last]
        shapes = [(self.d, self.p), (self.d, self.m, 2), (self.d, self.m, 2, self.m, 2)]
        for array, shape in zip(arrays, shapes, strict=True):
            require(array.shape == shape and array.dtype == np.uint8 and array.flags.c_contiguous,
                    "replay layout", shape)
        out = np.empty((self.d, self.p, 3), np.uint8)
        args = [self.picks, *arrays, self.size, self.hits, out]
        rc = self.play(self.d, self.n, self.m, self.p, *(a.ctypes.data for a in args))
        require(rc == 0, "illegal tree", rc)
        upper = self.q[np.arange(self.d)[:, None], out[:, :, 0]]
        require((out[:, :, 1] <= upper).all(), "better than the optimal continuation")
        return out

    def common_and_known(self):
        """Opening choices with lexicographically optimal continuations."""
        shared = self.forced[::2] + self.forced[1::2]
        result = []
        for rank in (self.forced, np.repeat(shared, 2, 0)):
            j = self.picks[tied(rank, self.legal[0])]
            outcome = self.run(j, tied(self.penultimate, self.legal[1]),
                               tied(self.hits, self.legal[2]))
            x, y = self.q[np.arange(self.d)[:, None], j], self.cost[np.arange(self.d)[:, None], j]
            require(np.array_equal(outcome[..., 1], x) and np.array_equal(outcome[..., 2], y),
                    "exact or shared closure")
            result.append(outcome)
        return result

    def rollout(self, second, last):
        """Simulate entropy with an optimal last step, then replan at every node."""
        # A final purchase chosen optimally gives exactly g for each second
        # answer. The middle decision during simulation follows entropy,
        # with its ties resolved by the same priority as the actual rollout.
        chosen = self.picks[second]
        y = np.take_along_axis(self.final_value, chosen, axis=-1).sum(2)
        scores = 64*y + self.balance[0][..., None]
        roots = np.argmax(scores.transpose(0, 2, 1)*(self.m+1)-self.rank, axis=-1)
        replan = tied(64*self.final_value+self.balance[1], self.legal[1])
        return self.run(roots.astype(np.uint8), replan, last)

    def classical(self):
        random = [tied(np.zeros_like(k), k) for k in self.legal]
        result = {"random": self.run(self.picks[random[0]], *random[1:])}
        first, second, third = [tied(z, legal)
                                for z, legal in zip(self.balance, self.legal, strict=True)]
        root = self.picks[first]
        result["entropy"] = self.run(root, second, third)
        last = tied(64*self.hits + self.balance[2], self.legal[2])
        result["last"] = self.run(root, second, last)
        result["rollout"] = self.rollout(second, last)
        require((result["rollout"][..., 1] >= result["last"][..., 1]).all(), "rollout loss")
        h = self.counts.h
        by_pair = h.sum(-1)
        chosen = self.picks[tied(by_pair.sum((2, 3)), self.legal[0])]
        result["witness"] = self.run(chosen, tied(by_pair, self.legal[1]), last)
        j = self.picks[tied(self.batch, self.legal[0])]
        fixed_value = self.batch[np.arange(self.d)[:, None], j]
        result["fixed"] = np.stack((j, *code_to_outcome(fixed_value)), axis=-1).astype(np.uint8)
        result["analytic"], result["shared"] = self.common_and_known()
        require(tuple(result) == BASELINES, "baseline order")
        return result
