"""One-step policy improvement on public predictions, with optional portfolios."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

from .core import Observation, Table, prove

Selector = Callable[[int, int], int | None]


class Rollout:
    """Plan with deterministic base selectors of the form choose(live, budget).

    The caller binds each selector to the same public table. On a prospective
    branch, each base follows its own decisions all the way to the horizon.
    Only actual observations trigger another policy-improvement step.
    """

    def __init__(self, table: Table, *bases: Selector):
        if not bases:
            raise ValueError("supply at least one deterministic base policy")
        self.table = table
        self.bases = bases
        self.value = cache(self._value)

    def _value(self, index: int, live: int, b: int) -> int:
        if not self.table.splitters(live):
            return live.bit_count()
        if not b:
            return 0
        choice = self.bases[index](live, b)
        if choice is None:
            return 0
        if type(choice) is not int or choice not in self.table.splitters(live):
            raise ValueError("a base policy must choose a splitting probe or stop")
        child = live & self.table.columns[choice]
        return self.value(index, child, b - 1) + self.value(index, live ^ child, b - 1)

    def _best(self, live: int, b: int) -> int:
        return max(self.value(i, live, b) for i in range(len(self.bases)))

    def estimates(self, live: int, remaining: int) -> dict[int, int]:
        """A lower bound on the count certified after each splitting first test."""
        if remaining < 1:
            return {}
        result = {}
        for j in self.table.splitters(live):
            child = live & self.table.columns[j]
            result[j] = self._best(child, remaining - 1) + self._best(live ^ child, remaining - 1)
        return result

    def choose(self, live: int, remaining: int) -> int | None:
        scores = self.estimates(live, remaining)

        def rank(j):
            yes = (live & self.table.columns[j]).bit_count()
            return scores[j], min(yes, live.bit_count() - yes), -j

        return max(scores, key=rank, default=None)

    def __call__(self, obs: Observation):
        if obs.table != self.table:
            raise ValueError("policy bound to another menu")
        action = self.choose(obs.live, obs.remaining)
        return action if action is not None else prove(obs.table, obs.history)
