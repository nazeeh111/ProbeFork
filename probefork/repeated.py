"""Remove uniform replication of setting labels before scoring a public experiment."""

from __future__ import annotations

from collections import defaultdict
from math import gcd

from .acquisition import Utility
from .core import Table
from .unknown import UnknownObservation


class CanonicalPlanner:
    """Normalize frequencies of identical public setting tables for planning.

    The known prior is uniform over labels. A setting occurring six times
    and one occurring three times reduce to counts two and one, not one
    each. The order of unique tables is the order of their first occurrence.
    Planning never rewrites the environment's original world certificate.

    With verified=True the actor uses the head's thresholded rule after
    checking the reduced setting count. The smooth version uses the same
    greedy scoring as Utility.planner. A first-occurrence priority is only
    needed for test ties, and is configurable for the smooth version.
    """

    def __init__(self, observation: UnknownObservation, utility: Utility | None = None,
                 *, verified=False, priority=None):
        if type(observation) is not UnknownObservation or observation.target != "specimen":
            raise ValueError("canonical planning requires the public specimen task")
        if type(verified) is not bool or (verified and priority is not None):
            raise ValueError("priority is only available for the smooth policy")
        if utility is None:
            utility = Utility.shipped()
        if not isinstance(utility, Utility):
            raise ValueError("provide a Utility")
        if not observation.settings:
            raise ValueError("no possible settings")
        self._full = observation.table.full
        self._n = n = observation.names
        if not n or n*len(observation.settings) != observation.table.n:
            raise ValueError("unaligned settings")
        self._mask = (1 << n)-1
        groups = defaultdict(list)
        for z in range(len(observation.settings)):
            key = tuple((c >> (n*z)) & self._mask for c in observation.table.columns)
            groups[key].append(z)
        self.factor = gcd(*(len(g) for g in groups.values()))
        self._groups = tuple(tuple(g) for g in groups.values())
        tables = [t for t, g in groups.items() for _ in range(len(g)//self.factor)]
        self.setting_count = len(tables)
        stacked = tuple(sum(t[j] << (n*z) for z, t in enumerate(tables))
                        for j in range(observation.table.m))
        reduced = UnknownObservation(Table(n*len(tables), stacked), tuple(range(len(tables))),
                                     observation.target, observation.history, observation.remaining)
        self.sign_valid = utility.sign.counterexample(len(tables)) is None
        self._planner = (utility.sign.planner(reduced) if verified
                         else utility.planner(reduced, priority=priority))

    def _project(self, live):
        if type(live) is not int or not 0 < live <= self._full:
            raise ValueError("invalid original survivor set")
        reduced = offset = 0
        for group in self._groups:
            first = (live >> (group[0]*self._n)) & self._mask
            if any((live >> (z*self._n)) & self._mask != first for z in group[1:]):
                raise ValueError("copies of an identical setting must agree on survivors")
            for _ in range(len(group)//self.factor):
                reduced |= first << offset
                offset += self._n
        return reduced

    def choose(self, budget, live=None):
        """Choose with the caller's original bit mask, never a relabeled mask."""
        return self._planner.choose(budget, self._project(self._full if live is None else live))
