"""Reference design policies, with deterministic lowest-index tie breaking."""

from __future__ import annotations

from functools import cache
from random import Random

from .core import Table, Observation, prove
from .handoff import Handoff
from .oracle import Oracle
from .rollout import Rollout
from .selector import Selector
from .retention import PreservingRollout


class Planner:
    """Reusable selector for a single known experiment menu.

    Designated oracle methods use the exact model. Other methods see the
    same table without any optimal policy or labels.
    """

    methods = (
        "entropy",
        "classes",
        "ec2",
        "rollout",
        "fixed",
        "oracle",
        "random",
        "learned",
        "lookahead",
        "preserve",
        "hybrid",
        "hybrid-two",
        "entropy-last",
        "entropy-two",
    )

    def __init__(self, table: Table, method: str, budget: int, seed: int = 0):
        if method not in self.methods:
            raise ValueError(f"unknown policy {method}")
        self.table, self.method, self.budget = table, method, budget
        self.blocks = table.blocks
        self.rng = Random(seed)
        self.oracle = Oracle(table) if method in {"fixed", "oracle"} else None
        if method in {"learned", "lookahead", "preserve"}:
            actor = Selector(table)
            if method == "learned":
                self.agent = actor
            elif method == "preserve":
                self.agent = PreservingRollout(table, actor.choose)
            else:
                self.agent = Rollout(table, actor.choose)
        if method in {"hybrid", "hybrid-two", "entropy-last", "entropy-two"}:
            middle = Selector(table).choose if method.startswith("hybrid") else None
            suffix = 2 if method.endswith("two") else 1
            self.agent = Handoff(table, budget, middle, suffix=suffix)
        if method == "fixed":
            self.sequence = self.oracle.fixed(budget)[1]
        self._greedy_return = cache(self._rollout)

    def _balance(self, s: int, j: int) -> int:
        yes = s & self.table.columns[j]
        if self.method == "classes":
            count = sum(1 for r in self.blocks if r & yes)
            return min(count, sum(1 for r in self.blocks if r & (s ^ yes)))
        return min(yes.bit_count(), (s ^ yes).bit_count())

    def _ec2(self, s: int, j: int) -> int:
        # Minimize expected uncut mass. Child probabilities scale the
        # original edge weights, which are NOT renormalized per branch.
        yes = s & self.table.columns[j]

        def edges(x):
            w = x.bit_count()
            return w * (w * w - sum((x & r).bit_count() ** 2 for r in self.blocks))

        return -edges(yes) - edges(s ^ yes)

    def _rollout(self, s: int, b: int) -> int:
        if not self.table.splitters(s):
            return s.bit_count()
        if not b:
            return 0
        j = max(self.table.splitters(s), key=lambda a: self._balance(s, a))
        return self._after(s, j, b)

    def _after(self, s: int, j: int, b: int) -> int:
        a = s & self.table.columns[j]
        return self._greedy_return(a, b - 1) + self._greedy_return(s ^ a, b - 1)

    def choose(self, live: int, remaining: int) -> int | None:
        actions = self.table.splitters(live)
        if not actions or remaining <= 0:
            return None
        if self.method in {
            "learned",
            "lookahead",
            "preserve",
            "hybrid",
            "hybrid-two",
            "entropy-last",
            "entropy-two",
        }:
            return self.agent.choose(live, remaining)
        if self.method == "oracle":
            return self.oracle.choose(remaining, live)
        if self.method == "fixed":
            return next((j for j in self.sequence if j in actions), None)
        if self.method == "rollout":
            return max(
                actions, key=lambda a: (self._after(live, a, remaining), self._balance(live, a))
            )
        if self.method == "ec2":
            return max(actions, key=lambda a: self._ec2(live, a))
        if self.method == "random":
            return self.rng.choice(actions)
        return max(actions, key=lambda a: self._balance(live, a))

    def __call__(self, obs: Observation):
        if obs.table != self.table:
            raise ValueError("planner bound to a different menu")
        j = self.choose(obs.live, obs.remaining)
        return prove(self.table, obs.history) if j is None else j
