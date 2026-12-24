"""Balance the opening, delegate interior decisions and optimize a short suffix."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from .core import Observation, Table, prove


class Handoff:
    """Choose a balanced first test, an optional middle policy and an exact finish.

    The middle callback takes (live, remaining) and returns a splitting index.
    With no callback all pre-suffix decisions maximize balance. The suffix
    maximizes certified *mass*, including repeated response words. Its
    count, balance, lowest-index ordering deliberately ignores expected cost.
    At small budgets the exact suffix takes precedence over the opening.
    """

    def __init__(
        self,
        table: Table,
        budget: int,
        middle: Callable[[int, int], int] | None = None,
        *,
        suffix: int = 1,
    ):
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid budget")
        if type(suffix) is not int or suffix not in (1, 2):
            raise ValueError("exact suffix must be one or two")
        if middle is not None and not callable(middle):
            raise ValueError("expected a middle decision function")
        self.table, self.budget = table, budget
        self.middle, self.suffix = middle, suffix
        self._cells = frozenset(table.blocks)
        self._one = lru_cache(maxsize=4096)(self._one_test)

    def _resolved(self, mask):
        return mask.bit_count() if mask in self._cells else 0

    def _one_test(self, mask):
        if mask in self._cells:
            return mask.bit_count()
        return max(
            self._resolved(mask & col) + self._resolved(mask & ~col) for col in self.table.columns
        )

    def choose(self, live: int, remaining: int) -> int | None:
        if type(remaining) is not int or not 0 <= remaining <= self.budget:
            raise ValueError("invalid remaining budget")
        if (
            type(live) is not int
            or not 0 < live <= self.table.full
            or any(live & c and live & c != c for c in self._cells)
        ):
            raise ValueError("expected a nonempty union of response classes")
        actions = self.table.splitters(live)
        if not actions or remaining == 0:
            return None
        if self.suffix < remaining < self.budget and self.middle is not None:
            j = self.middle(live, remaining)
            if type(j) is not int or j not in actions:
                raise ValueError("middle policy must split the surviving set")
            return j

        def rank(j):
            left = live & self.table.columns[j]
            right = live ^ left
            balance = min(left.bit_count(), right.bit_count())
            if remaining > self.suffix:
                return 0, balance, -j
            value = self._one if remaining == 2 else self._resolved
            return value(left) + value(right), balance, -j

        return max(actions, key=rank)

    def __call__(self, obs: Observation):
        if obs.table != self.table or len(obs.history) + obs.remaining != self.budget:
            raise ValueError("policy bound to a different menu or budget")
        j = self.choose(obs.live, obs.remaining)
        return prove(self.table, obs.history) if j is None else j
