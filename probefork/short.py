"""Optimal final two purchases on distinct complete signatures, using public features."""

from __future__ import annotations

from .core import Observation, Table, prove
from .selector import Selector


def short_rank(remaining: int, smaller: float, isolated_low: float, isolated_high: float):
    """An ordering, not a predicted probability. Use coordinates 4, 28 and 29.

    The encoder sorts prospective branches by size. At horizon two, 'smaller'
    is s/(s+2) for the smaller branch size s. The isolated coordinates
    give the proportions individually identifiable with another reading.
    Valid only for uniform, pairwise distinct clean response words.
    """
    if type(remaining) is not int or remaining not in (1, 2):
        raise ValueError("requires one or two remaining measurements")
    if remaining == 1:
        # Smaller than two is the only useful size at the final purchase.
        return int(smaller == 0.5)
    if smaller <= 0.5:
        left = 1 if smaller < 0.5 else 2
    else:
        left = int(isolated_low > 0)
    return left + int(isolated_high > 0)


class TwoStep:
    """A count-optimal rule for one or two remaining purchases on distinct words.

    Scores every current split separately. No future observations or
    optimization labels are needed. The public feature calculation uses the
    model. Rollout(table, policy.choose) extends the count guarantee to three
    purchases by simulating the two possible responses to the first test.
    """

    def __init__(self, table: Table):
        if len(table.blocks) != table.n:
            raise ValueError("TwoStep requires distinct complete response words")
        self.table = table
        self._encoder = Selector(table)

    def choose(self, live: int, remaining: int) -> int | None:
        if type(remaining) is not int or not 0 <= remaining <= 2:
            raise ValueError("TwoStep supports at most two remaining measurements")
        if type(live) is not int or not 0 < live <= self.table.full:
            raise ValueError("invalid surviving set")
        if not remaining:
            return None

        def priority(j):
            x = self._encoder.features(live, remaining, j)
            return short_rank(remaining, x[4], x[28], x[29])

        return max(self.table.splitters(live), key=priority, default=None)

    def __call__(self, obs: Observation):
        if obs.table != self.table:
            raise ValueError("policy bound to another menu")
        j = self.choose(obs.live, obs.remaining)
        return prove(self.table, obs.history) if j is None else j
