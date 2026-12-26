"""Portable inference for the three-parameter measurement policy."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.resources import files
import json
from math import isfinite, tanh

from .leaf import LeafRule
from .unknown import UnknownObservation


@dataclass(frozen=True)
class Utility:
    """Continuous score used in learning, with a separate sign certificate."""

    a: float
    b: float
    c: float

    def __post_init__(self):
        if any(type(x) not in (float, int) or not isfinite(x) for x in (self.a, self.b, self.c)):
            raise ValueError("expected three finite numbers")

    @classmethod
    def shipped(cls):
        """The first prespecified Plan seed, trained on circuit systems only."""
        record = json.loads(files("probefork").joinpath("data", "utility.json").read_text())
        if record["seed"] != 26001 or record["policy"] != "plan" or record["version"] != 1:
            raise ValueError("invalid packaged utility")
        return cls(*record["weights"])

    @property
    def sign(self):
        return LeafRule.from_weights(self.a, self.b, self.c)

    def __call__(self, worlds, repeats):
        if type(worlds) is not int or type(repeats) is not int or not 0 <= repeats < worlds:
            raise ValueError("need a nonempty cell with a valid repeat count")
        return 3*tanh(4*(self.a*(1/worlds)+self.b*(2*repeats/worlds)+self.c))

    def planner(self, observation: UnknownObservation, *, priority=None):
        """Apply the same smooth utility at terminal cells of a full lookahead.

        The training regime had two settings. For more settings repeats
        count all occurrences of a specimen beyond its first.
        """
        return UtilityPlanner(observation, self, priority)


class UtilityPlanner:
    """Evaluate candidate measurement trees without access to the true world."""

    def __init__(self, observation: UnknownObservation, utility: Utility, priority=None):
        if type(observation) is not UnknownObservation or not observation.settings:
            raise ValueError("provide a public observation")
        self.table, self.utility = observation.table, utility
        self.names = observation.names
        if self.names*len(observation.settings) != self.table.n:
            raise ValueError("unequal setting sizes")
        order = tuple(range(self.table.m))
        self.priority = order if priority is None else tuple(priority)
        if (any(type(j) is not int for j in self.priority)
                or sorted(self.priority) != list(order)):
            raise ValueError("priority must be a permutation of the tests")
        self._value = cache(self._best)

    def _terminal(self, live):
        worlds = live.bit_count()
        mask = (1 << self.names)-1
        seen = repeats = 0
        while live:
            side = live & mask
            repeats += (side & seen).bit_count()
            seen |= side
            live >>= self.names
        return worlds*self.utility(worlds, repeats)

    def _branches(self, live, left):
        if left:
            for j in self.priority:
                yes = self.table.columns[j] & live
                if 0 < yes < live:
                    yield j, self._value(live ^ yes, left-1)+self._value(yes, left-1)

    def _best(self, live, left):
        values = [v for _, v in self._branches(live, left)]
        return max(values) if values else self._terminal(live)

    def choose(self, budget: int, live: int | None = None):
        if type(budget) is not int or budget < 0:
            raise ValueError("bad budget")
        s = self.table.full if live is None else live
        if type(s) is not int or not 0 < s <= self.table.full:
            raise ValueError("invalid public live set")
        choices = self._branches(s, budget)
        return max(choices, key=lambda item: round(1e6*item[1]), default=(None, 0))[0]
