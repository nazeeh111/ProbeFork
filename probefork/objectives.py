"""Auditable fixed and adaptive objectives for uniform row identification.

The score of a leaf is a function of its row count. Certification of a
non-singleton response class uses probefork.Oracle instead. The entropy
case compares integers, avoiding numerical decisions on tied trees.
"""

from __future__ import annotations

from functools import cache
from itertools import combinations
from math import log2, prod

from .core import Table, partition


class LeafOracle:
    """Minimize an additive cost on nonempty leaves, or exact posterior entropy.

    Pass an integer-valued function with cost(0)=0, or one of 'entropy',
    'size' or 'miss'. In the last case specify list_size for allowed guesses.
    Entropy uses a product of s**s. Call .per_row to decode the cost.
    """

    def __init__(self, table: Table, cost="entropy", *, list_size=1):
        self.table = table
        if type(list_size) is not int or list_size < 1:
            raise ValueError("list size must be positive")
        self.entropy = cost == "entropy"
        if self.entropy:
            self._leaf = lambda s: s**s
        elif cost == "size":
            self._leaf = lambda s: s * s
        elif cost == "miss":
            self._leaf = lambda s: max(s - list_size, 0)
        elif callable(cost) and cost(0) == 0:
            self._leaf = cost
        else:
            raise ValueError("expected entropy, size, miss or an additive leaf cost")
        self._best = cache(self._solve)
        self._join = prod if self.entropy else sum

    def _solve(self, live, b):
        best = self._leaf(live.bit_count())
        choice = None
        if b:
            for j, col in enumerate(self.table.columns):
                yes = live & col
                if 0 < yes < live:
                    candidate = self._join(
                        (self._best(yes, b - 1)[0], self._best(live ^ yes, b - 1)[0])
                    )
                    if candidate < best:
                        best, choice = candidate, j
        return best, choice

    def solve(self, budget: int, live: int | None = None):
        if type(budget) is not int or budget < 0:
            raise ValueError("bad budget")
        s = self.table.full if live is None else live
        if type(s) is not int or not 0 < s <= self.table.full:
            raise ValueError("bad survivors")
        return self._best(s, budget)

    def fixed(self, budget: int):
        """Return the optimum and a shortest subset achieving it."""
        if type(budget) is not int or budget < 0:
            raise ValueError("bad budget")
        best = self._leaf(self.table.n)
        choice = ()
        for width in range(1, min(self.table.m, budget) + 1):
            for probes in combinations(range(self.table.m), width):
                cells = partition(self.table.n, tuple(self.table.columns[j] for j in probes))
                value = self._join(self._leaf(cell.bit_count()) for cell in cells)
                if value < best:
                    best, choice = value, probes
        return best, choice

    def per_row(self, value):
        return (log2(value) if self.entropy else value) / self.table.n
