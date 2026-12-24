"""Exact deterministic design under a uniform or integer-weighted prior.

All dynamic programs return integer counts or costs. One bit mask denotes
a set of live rows. Repeating a deterministic test cannot split such a set,
so no used-action set is needed for optimal continuation.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations

from .core import Table, indices, partition
from .encoding import encode, node


@dataclass(frozen=True, order=True)
class Value:
    """Maximize certified mass, then minimize the weighted number of tests."""

    solved: int
    neg_cost: int

    def __add__(self, other):
        return Value(self.solved + other.solved, self.neg_cost + other.neg_cost)


class Oracle:
    """Budgeted certification of a fixed target partition.

    The default target is the finest resolution supported by the menu.
    Supplying an external partition separates the effect of an instrument
    from the effect of changing what the investigator must establish.
    Optional positive integer row weights represent an exact rational prior.
    Value and cost totals are unnormalized. A weight never changes evidence.
    """

    def __init__(
        self,
        table: Table,
        target: tuple[int, ...] | None = None,
        *,
        weights: tuple[int, ...] | None = None,
    ):
        self.table = table
        self.weights = None if weights is None else tuple(weights)
        if self.weights is not None and (
            len(self.weights) != table.n or any(type(x) is not int or x < 1 for x in self.weights)
        ):
            raise ValueError("supply one positive integer weight per hypothesis")
        self._mass = int.bit_count if self.weights is None else cache(self._weighted)
        self.target = table.blocks if target is None else tuple(target)
        self._block = [0] * table.n
        rem = table.full
        for block in self.target:
            if type(block) is not int or block <= 0 or rem & block != block:
                raise ValueError("invalid target partition")
            for i in indices(block):
                self._block[i] = block
            rem ^= block
        if rem:
            raise ValueError("incomplete target partition")
        # Per-instance memoization avoids keeping old planners alive.
        self._best = cache(self._solve)
        self._minimum = cache(self._min_depth)

    def _weighted(self, live):
        return sum(self.weights[i] for i in indices(live))

    def certified(self, live: int) -> bool:
        return live & ~self._block[(live & -live).bit_length() - 1] == 0

    def _solve(self, live: int, b: int) -> Value:
        if self.certified(live):
            return Value(self._mass(live), 0)
        best = Value(0, 0)
        if b:
            size = self._mass(live)
            for col in self.table.columns:
                a = col & live
                if not a or a == live:
                    continue
                x, y = self._best(a, b - 1), self._best(live ^ a, b - 1)
                solved = x.solved + y.solved
                if solved >= best.solved:
                    best = max(best, Value(solved, x.neg_cost + y.neg_cost - size))
        return best

    def _min_depth(self, live: int) -> int | None:
        if self.certified(live):
            return 0
        best = None
        for a in self.table.columns:
            a &= live
            if 0 < a < live:
                x, y = self._minimum(a), self._minimum(live ^ a)
                if x is not None and y is not None:
                    depth = 1 + max(x, y)
                    best = depth if best is None else min(depth, best)
        return best

    def _state(self, live: int | None) -> int:
        s = self.table.full if live is None else live
        if type(s) is not int or not 0 < s <= self.table.full:
            raise ValueError("invalid live set")
        return s

    def minimum_depth(self, live: int | None = None) -> int | None:
        """Smallest worst-case budget for guaranteed success, or None."""
        return self._minimum(self._state(live))

    def value(self, budget: int, live: int | None = None) -> Value:
        if type(budget) is not int or budget < 0:
            raise ValueError("bad budget")
        return self._best(self._state(live), budget)

    def q(self, budget: int, live: int | None = None) -> tuple[Value, ...]:
        """Value if forced to start with j, even if j gives a constant bit."""
        if type(budget) is not int or budget < 1:
            raise ValueError("one measurement required")
        s = self._state(live)
        values = []
        for col in self.table.columns:
            a = s & col
            v = Value(0, -self._mass(s))
            for x in (a, s ^ a):
                if x:
                    v += self._best(x, budget - 1)
            values.append(v)
        return tuple(values)

    def choose(self, budget: int, live: int | None = None) -> int | None:
        """Smallest optimal action after cost tiebreak, or stop."""
        x = self.value(budget, live)
        if x.neg_cost == 0:
            return None
        return self.q(budget, live).index(x)

    def fixed(self, budget: int) -> tuple[int, tuple[int, ...]]:
        """Exhaustively optimize the success of a nonadaptive test subset."""
        if type(budget) is not int or budget < 0:
            raise ValueError("bad budget")
        best = -1
        # All subsets of smaller size admit a superset which does no worse.
        for js in combinations(range(self.table.m), min(budget, self.table.m)):
            blocks = partition(self.table.n, tuple(self.table.columns[j] for j in js))
            score = sum(self._mass(s) for s in blocks if self.certified(s))
            if score > best:
                best, answer = score, js
                if best == self._mass(self.table.full):
                    break
        return best, answer

    def best_guesses(self, budget: int) -> int:
        """Maximum correctly guessed row mass if lucky guesses were rewarded."""

        @cache
        def leaves(s, b):
            leaf = 1 if self.weights is None else max(self.weights[i] for i in indices(s))
            if not b:
                return leaf
            return max(
                (
                    leaves(a, b - 1) + leaves(s ^ a, b - 1)
                    for c in self.table.columns
                    if 0 < (a := c & s) < s
                ),
                default=leaf,
            )

        if type(budget) is not int or budget < 0:
            raise ValueError("bad budget")
        return leaves(self.table.full, budget)

    def proof(self, budget: int) -> dict:
        """Export a Bellman DAG. Cover every splitting action at every node."""
        nodes = {}

        def walk(s, b):
            key = node(s, b)
            if key in nodes:
                return
            v = self.value(b, s)
            nodes[key] = [encode(v.solved), encode(-v.neg_cost)]
            if b and not self.certified(s):
                for c in self.table.columns:
                    a = s & c
                    if 0 < a < s:
                        walk(a, b - 1)
                        walk(s ^ a, b - 1)

        if type(budget) is not int or budget < 0:
            raise ValueError("bad budget")
        walk(self.table.full, budget)
        return {
            "n": self.table.n,
            "columns": [encode(x) for x in self.table.columns],
            "target": [encode(x) for x in self.target],
            "budget": encode(budget),
            **({} if self.weights is None else {"weights": [encode(x) for x in self.weights]}),
            "nodes": nodes,
        }


def upgrade(table: Table, slot: int, budget: int) -> dict[str, int]:
    """Decompose native value into increased ambition, immediate use and timing.

    Counts are in units of candidate rows. F and U force the probe at the
    start or ban it, respectively, keeping the new target in both cases.
    """
    if type(slot) is not int or not 0 <= slot < table.m:
        raise ValueError("unknown upgrade")
    old = Table(table.n, table.columns[:slot] + table.columns[slot + 1 :])
    before = Oracle(old).value(budget).solved
    planner = Oracle(table)
    after = planner.value(budget).solved
    never = Oracle(old, table.blocks).value(budget).solved
    first = planner.q(budget)[slot].solved
    split = sum(b.bit_count() for b in old.blocks if 0 < b & table.columns[slot] < b)
    return {
        "old": before,
        "new": after,
        "first": first,
        "never": never,
        "split": split,
        "burden": before - never,
        "immediate": max(first - never, 0),
        "timing": after - max(first, never),
    }


def joint_histogram(table: Table) -> tuple[int, ...]:
    """Upper triangle of the binary Gram matrix, including marginals."""
    return tuple(
        (x & y).bit_count() for j, x in enumerate(table.columns) for y in table.columns[j:]
    )


def blind_regret(left: Table, right: Table, budget: int) -> Fraction:
    """Minimum mean root regret among policies sharing one action distribution."""
    if (left.n, left.m) != (right.n, right.m) or not left.m:
        raise ValueError("incompatible action spaces")
    qa, qb = ([q.solved for q in Oracle(t).q(budget)] for t in (left, right))
    gap = max(qa) + max(qb) - max(a + b for a, b in zip(qa, qb))
    return Fraction(gap, 2 * left.n)
