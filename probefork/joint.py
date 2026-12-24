"""Choose one local experimental policy per instrument, protecting the same cases.

The comparator sees both public tables and their correspondence at design
time. Each designed policy uses only its own measurements during execution.
No transcript or extra measurement passes between the two experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product

from .core import Observation, Table, indices, prove


def _maximal(values):
    """Order by decreasing cardinality, then mask. Remove strict subsets."""
    kept = []
    for x in sorted(set(values), key=lambda v: (-v.bit_count(), v)):
        if all(x & y != x for y in kept):
            kept.append(x)
    return tuple(kept)


class SuccessSets:
    """All inclusion-maximal sets certifiable by one adaptive experiment.

    Intended for small exact studies. The size of the frontier can be
    exponential. Optional stopping is allowed and the reader is exact.
    """

    def __init__(self, table: Table):
        self.table = table
        self._sets = cache(self._build)

    def _build(self, live, budget):
        actions = self.table.splitters(live)
        if not actions:
            return (live,)
        if not budget:
            return (0,)
        candidates = set()
        for j in actions:
            yes = self.table.columns[j] & live
            left = self._sets(live ^ yes, budget - 1)
            right = self._sets(yes, budget - 1)
            candidates.update(a | b for a in left for b in right)
            if live in candidates:
                return (live,)
        return _maximal(candidates)

    def frontier(self, budget: int, live: int | None = None) -> tuple[int, ...]:
        """Bit masks, largest first. Zero means the empty success set."""
        s = self.table.full if live is None else live
        if (
            type(budget) is not int
            or budget < 0
            or type(s) is not int
            or not 0 < s <= self.table.full
        ):
            raise ValueError("invalid budget or set")
        return self._sets(s, budget)

    def policy(self, budget: int, mask: int):
        """Materialize a policy that achieves the requested frontier point."""
        if type(mask) is not int or mask not in self.frontier(budget):
            raise ValueError("request an attainable maximal success mask")
        return _Policy(self, budget, mask)


class _Policy:
    def __init__(self, sets, budget, mask):
        self._sets = sets
        self._budget = budget
        self._mask = mask

    def choose(self, live: int, remaining: int) -> int | None:
        if type(remaining) is not int or remaining > self._budget:
            raise ValueError("invalid horizon")
        wins = self._mask & live
        table = self._sets.table
        if wins not in self._sets.frontier(remaining, live):
            raise ValueError("state outside the selected policy")
        if not remaining:
            return None
        for j in table.splitters(live):
            yes = live & table.columns[j]
            if all((s & wins) in self._sets.frontier(remaining - 1, s) for s in (yes, live ^ yes)):
                return j
        return None

    def __call__(self, obs: Observation):
        if obs.table != self._sets.table or len(obs.history) + obs.remaining != self._budget:
            raise ValueError("bound to a different panel or budget")
        j = self.choose(obs.live, obs.remaining)
        return prove(obs.table, obs.history) if j is None else j


@dataclass(frozen=True)
class JointValue:
    """The two selected success masks in externally supplied row order."""

    left: int
    right: int

    @property
    def both(self) -> int:
        return (self.left & self.right).bit_count()

    @property
    def total(self) -> int:
        return self.left.bit_count() + self.right.bit_count()

    @property
    def common(self) -> tuple[int, ...]:
        return indices(self.left & self.right)


class JointOracle:
    """Optimize a pair of trees for the same hidden case, with separate budgets."""

    def __init__(self, left: Table, right: Table):
        if left.n != right.n:
            raise ValueError("the instruments must share a row index")
        self.left, self.right = SuccessSets(left), SuccessSets(right)

    def value(self, budget: int, *, first: str = "both") -> JointValue:
        """Maximize the joint count then total, or reverse these priorities."""
        if first not in ("both", "total"):
            raise ValueError("expected first='both' or first='total'")
        a = self.left.frontier(budget)
        b = self.right.frontier(budget)
        if first == "total":
            a = [x for x in a if x.bit_count() == a[0].bit_count()]
            b = [y for y in b if y.bit_count() == b[0].bit_count()]

        # The first maximizer is reproducible because both frontiers are sorted.
        def key(pair):
            x, y = pair
            return ((x & y).bit_count(), x.bit_count() + y.bit_count())

        return JointValue(*max(product(a, b), key=key))

    def policies(self, budget: int, *, first: str = "both"):
        """Give each controller its own local rule before any readings are known."""
        best = self.value(budget, first=first)
        return self.left.policy(budget, best.left), self.right.policy(budget, best.right)
