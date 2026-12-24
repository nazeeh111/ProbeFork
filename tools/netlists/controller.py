"""Wrap an existing selector with a last-purchase check for a named alternative."""

from __future__ import annotations

from dataclasses import dataclass

from probefork import Table

from .devices import require


@dataclass(frozen=True)
class LastCheck:
    """Public controller model. Test index m denotes the one added detector.

    The detector yields nominal_bit on all declared rows and its complement
    on the rival. Use only if the apparatus really provides this measurement.
    """

    nominal: Table
    rival: tuple[int, ...]
    nominal_bit: int

    def __post_init__(self):
        object.__setattr__(self, "rival", tuple(self.rival))
        require(len(self.rival) == self.nominal.m, "missing rival prediction")
        require(
            all(type(v) is int and v in (0, 1) for v in (*self.rival, self.nominal_bit)),
            "expected binary predictions",
        )

    @property
    def augmented(self):
        t = self.nominal
        extra = 1 << t.n
        words = tuple(c | (r * extra) for c, r in zip(t.columns, self.rival, strict=True))
        return Table(t.n + 1, (*words, t.full if self.nominal_bit else extra))

    def choose(self, history, budget, proposal):
        """Return the next action. Budget counts the whole episode, including history.

        Call with the original selector's proposed splitting test, or None to
        stop. A compatible history can trigger the detector in either case.
        """
        if type(budget) is not int or budget < 1 or len(history) >= budget:
            raise ValueError("expected a remaining purchase")
        live = self.nominal.survivors(history)
        if proposal is not None and (
            type(proposal) is not int or proposal not in self.nominal.splitters(live)
        ):
            raise ValueError("expected a splitting test or stop")
        compatible = all(self.rival[j] == answer for j, answer in history)
        if compatible and (proposal is None or len(history) == budget - 1):
            return self.nominal.m
        return proposal
