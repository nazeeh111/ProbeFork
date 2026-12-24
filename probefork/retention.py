"""Replace a measurement policy while protecting cases it already resolves.

All guarantees concern a fixed noiseless menu with an exact reader.
A success on a non-singleton signature counts its entire class.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache

from .certificates import check_optimum
from .core import Observation, Table, indices, prove
from .encoding import node, number
from .oracle import Oracle

Base = Callable[[int, int], int | None]


def _state(table, live, remaining):
    if type(live) is not int or not 0 < live <= table.full:
        raise ValueError("invalid survivor set")
    if type(remaining) is not int or remaining < 0:
        raise ValueError("invalid remaining budget")


def _protected(table, cases):
    rows = tuple(cases)
    if any(type(i) is not int or not 0 <= i < table.n for i in rows) or len(set(rows)) != len(rows):
        raise ValueError("expected distinct candidate indices")
    return sum(1 << i for i in rows)


class PreservingRollout:
    """Replan without losing any successful diagnosis of a deterministic base.

    Bind the base to this public table. It may choose a splitting probe or
    stop. The same (survivors, remaining) must give the same action every
    time. The guarantee concerns resolution, not per-row expenditure.
    """

    def __init__(self, table: Table, base: Base):
        if not callable(base):
            raise TypeError("a deterministic measurement rule is required")
        self.table = table
        self.base = base
        self._wins = cache(self._simulate)

    def _simulate(self, live, h):
        js = self.table.splitters(live)
        if not js:
            return live
        if not h:
            return 0
        j = self.base(live, h)
        if j is None:
            return 0
        if type(j) is not int or j not in js:
            raise ValueError("the incumbent must choose a splitting probe or stop")
        part = live & self.table.columns[j]
        return self._wins(part, h - 1) | self._wins(live ^ part, h - 1)

    def incumbent(self, budget: int, live: int | None = None) -> tuple[int, ...]:
        """Indices certified by the original policy from a given public state."""
        live = self.table.full if live is None else live
        _state(self.table, live, budget)
        return indices(self._wins(live, budget))

    def proposals(self, live: int, remaining: int) -> dict[int, tuple[int, ...]]:
        """Feasible actions and the cases their simulated continuations certify."""
        _state(self.table, live, remaining)
        if remaining == 0:
            return {}
        must = self._wins(live, remaining)
        out = {}
        for j in self.table.splitters(live):
            part = live & self.table.columns[j]
            can = self._wins(part, remaining - 1) | self._wins(live ^ part, remaining - 1)
            if not must & ~can:
                out[j] = indices(can)
        return out

    def choose(self, live: int, remaining: int) -> int | None:
        choices = self.proposals(live, remaining)

        def score(j):
            yes = (live & self.table.columns[j]).bit_count()
            return len(choices[j]), min(yes, live.bit_count() - yes), -j

        return max(choices, key=score, default=None)

    def __call__(self, obs: Observation):
        if obs.table != self.table:
            raise ValueError("bound to another menu")
        j = self.choose(obs.live, obs.remaining)
        return j if j is not None else prove(obs.table, obs.history)


@dataclass(frozen=True)
class Retained:
    solved: int
    kept: int


class Retention:
    """Exact two-objective planner for a list of protected row indices.

    'keep' maximizes the kept count first, then total certificates.
    'total' maximizes total certificates first, then the kept count.
    The final tiebreak minimizes expenditure under the encoded weights.
    A protected set can be infeasible. Compare kept with its size.
    """

    def __init__(self, table: Table, cases: Iterable[int], *, first: str = "keep"):
        self.table = table
        self.protected = _protected(table, cases)
        if first not in ("keep", "total"):
            raise ValueError("expected first='keep' or first='total'")
        self.first = first
        # Radix N+1 means the secondary count never carries into the
        # primary count. Keep one bit per candidate, even for large weights.
        n = table.n
        weights = []
        for i in range(n):
            hit = self.protected >> i & 1
            weights.append(1 + (n + 1) * hit if first == "keep" else (n + 1) + hit)
        self._oracle = Oracle(table, weights=tuple(weights))

    def value(self, budget: int, live: int | None = None) -> Retained:
        live = self.table.full if live is None else live
        _state(self.table, live, budget)
        x = self._oracle.value(budget, live).solved
        hi, lo = divmod(x, self.table.n + 1)
        return Retained(lo, hi) if self.first == "keep" else Retained(hi, lo)

    def choose(self, live: int, remaining: int) -> int | None:
        _state(self.table, live, remaining)
        return self._oracle.choose(remaining, live)

    def __call__(self, obs: Observation):
        if obs.table != self.table:
            raise ValueError("bound to another menu")
        j = self.choose(obs.live, obs.remaining)
        return j if j is not None else prove(obs.table, obs.history)

    def proof(self, budget: int) -> dict:
        value = self.value(budget)
        return dict(
            cases=list(indices(self.protected)),
            first=self.first,
            solved=value.solved,
            kept=value.kept,
            certificate=self._oracle.proof(budget),
        )


def check_retention(
    table: Table, budget: int, cases: Iterable[int], proof: dict, *, first: str = "keep"
) -> bool:
    """Verify both priorities for the selected order, including optimality.

    Cases and order are externally specified. No planner call is made.
    """
    if type(proof) is not dict or first not in ("keep", "total"):
        return False
    try:
        if (
            set(proof) != {"cases", "first", "solved", "kept", "certificate"}
            or proof["first"] != first
        ):
            return False
        protected = _protected(table, cases)
        names = proof["cases"]
        if (
            type(names) is not list
            or tuple(names) != indices(protected)
            or any(type(x) is not int for x in names)
        ):
            return False
        n = table.n
        counts = proof["solved"], proof["kept"]
        if any(type(x) is not int or not 0 <= x <= n for x in counts) or counts[1] > min(
            counts[0], len(names)
        ):
            return False
        # Reconstruct the prior from the submitted cases independently.
        weights = tuple(
            (n + 2 if i in names else 1) if first == "keep" else (n + 1 + int(i in names))
            for i in range(n)
        )
        cert = proof["certificate"]
        if not check_optimum(table, budget, cert, weights=weights):
            return False
        maximum = number(cert["nodes"][node(table.full, budget)][0])
        hi, lo = divmod(maximum, n + 1)
        return counts == ((lo, hi) if first == "keep" else (hi, lo))
    except (KeyError, TypeError, ValueError, OverflowError, IndexError, AttributeError):
        return False
