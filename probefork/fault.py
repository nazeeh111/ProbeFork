"""Interactive diagnosis when a single chosen measurement can be wrong.

The target is a clean signature. Reports include every row within one
disagreement. An unresolved report gives a coordinate where two possible
*clean* words differ. Such a coordinate may already have been measured.
"""

from __future__ import annotations

from dataclasses import dataclass

from .core import Episode, History, Observation, Panel, Report, Result, Table, indices
from .robust import ErrorOracle, support


@dataclass(frozen=True)
class FaultObservation(Observation):
    @property
    def live(self) -> int:
        return support(self.table, self.history).possible


def prove_one(table: Table, history: History) -> Report:
    """Most specific one-error report justified by the given history."""
    live = support(table, history).possible
    candidates = indices(live)
    if len(candidates) == 1:
        return Report("identified", candidates)
    cuts = table.splitters(live)
    if cuts:
        return Report("unresolved", candidates, cuts[0])
    return Report("ambiguous", candidates)


def verify_one(table: Table, history: History, report: Report, *, budget: int) -> bool:
    """Check one-error membership directly from the clean row predictions."""
    if (
        type(budget) is not int
        or budget < 0
        or type(history) not in (list, tuple)
        or len(history) > budget
        or type(report) is not Report
        or type(report.verdict) is not str
        or type(report.candidates) is not tuple
        or not 1 <= len(report.candidates) <= table.n
        or any(type(i) is not int or not 0 <= i < table.n for i in report.candidates)
    ):
        return False
    seen = set()
    for entry in history:
        if type(entry) not in (tuple, list) or len(entry) != 2:
            return False
        j, bit = entry
        if (
            type(j) is not int
            or not 0 <= j < table.m
            or j in seen
            or type(bit) is not int
            or bit not in (0, 1)
        ):
            return False
        seen.add(j)
    words = table.rows()
    expected = tuple(
        i for i, row in enumerate(words) if sum(row[j] != bit for j, bit in history) <= 1
    )
    if tuple(sorted(report.candidates)) != expected:
        return False
    if report.verdict == "unresolved":
        j = report.separator
        return type(j) is int and 0 <= j < table.m and len({words[i][j] for i in expected}) > 1
    if report.separator is not None:
        return False
    if report.verdict == "identified":
        return len(expected) == 1
    return (
        report.verdict == "ambiguous"
        and len(expected) > 1
        and len({words[i] for i in expected}) == 1
    )


class FaultEpisode(Episode):
    """The hidden error position is fixed before action selection, or absent."""

    def __init__(self, panel: Panel, row: int, budget: int, *, flip: int | None = None):
        super().__init__(panel, row, budget)
        if flip is not None and (type(flip) is not int or not 0 <= flip < self._table.m):
            raise ValueError("invalid error position")
        self._flip = flip

    def observe(self) -> FaultObservation:
        obs = super().observe()
        return FaultObservation(obs.table, obs.history, obs.remaining)

    def measure(self, probe: int) -> FaultObservation:
        # The physical mechanism is evaluated and cross-checked before corruption.
        obs = super().measure(probe)
        if probe == self._flip:
            self._history = self._history[:-1] + ((probe, 1 - obs.history[-1][1]),)
            return self.observe()
        return obs

    def submit(self, report: Report) -> Result:
        if self._done:
            raise RuntimeError("episode already submitted")
        self._done = True
        valid = verify_one(self._table, self._history, report, budget=self._budget)
        positive = (
            type(report) is Report
            and type(report.verdict) is str
            and report.verdict in ("identified", "ambiguous")
        )
        return Result(
            valid, int(positive) if valid else -1, len(self._history), positive and not valid
        )


class FaultPlanner:
    """Optimal clean-class certification under the default 90% clean prior."""

    def __init__(self, table: Table):
        self.solver = ErrorOracle(table)

    def __call__(self, obs: FaultObservation) -> int | Report:
        if not isinstance(obs, FaultObservation) or self.solver.table != obs.table:
            raise ValueError("expected a matching one-error observation")
        _, action = self.solver.solve(obs.remaining, obs.history)
        return action if action is not None else prove_one(obs.table, obs.history)
