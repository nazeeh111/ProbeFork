"""Exact sign certificates for a scalar terminal utility.

Let s count surviving worlds. Let r count extra occurrences of the same
specimen beyond its first. For two settings r is the intersection size.
The logit a/s + 2*b*r/s + c has four decisive test cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm

from .oracle import Oracle
from .unknown import UnknownObservation


@dataclass(frozen=True)
class LeafRule:
    """Integer coefficients, with zero classified as insufficient evidence."""

    a: int
    b: int
    c: int

    def __post_init__(self):
        if any(type(x) is not int for x in (self.a, self.b, self.c)):
            raise ValueError("use integer coefficients or from_weights")

    @classmethod
    def from_weights(cls, a, b, c):
        """Preserve each supplied float as its exact represented rational."""
        if any(type(x) not in (int, float, Fraction) for x in (a, b, c)):
            raise ValueError("use finite numbers")
        try:
            values = [Fraction(v) for v in (a, b, c)]
        except (ValueError, OverflowError) as exc:
            raise ValueError("use finite numbers") from exc
        scale = lcm(*(x.denominator for x in values))
        weights = [int(scale*x) for x in values]
        positive = gcd(*weights) or 1
        return cls(*(w//positive for w in weights))

    def predicts(self, worlds: int, repeats: int) -> bool:
        if type(worlds) is not int or type(repeats) is not int or not 0 <= repeats < worlds:
            raise ValueError("need a nonempty cell with a valid repeat count")
        return self.a + 2*self.b*repeats + self.c*worlds > 0

    def counterexample(self, settings: int) -> tuple[int, int] | None:
        """Return (worlds, repeats) for a failure, or certify all cells with this cap."""
        if type(settings) is not int or settings < 1:
            raise ValueError("positive setting count required")
        for s, r in ((1, 0), (settings, settings-1), (2, 0), (2*settings, 2*settings-2)):
            if self.predicts(s, r) != (s-r == 1):
                return s, r
        return None

    def limit(self) -> int | None:
        """Largest supported number of settings, zero if none, None if unbounded."""
        if self.counterexample(1) is not None:
            return 0
        slope = self.c+2*self.b
        if slope > 0:
            return (4*self.b-self.a)//(2*slope)
        if slope < 0:
            return (self.a-2*self.b-1)//(-slope)
        return None

    def planner(self, obs: UnknownObservation) -> Oracle:
        """Optimize public identity with the verified, thresholded rule.

        The certificate concerns the sign of the learned leaf score. The
        stochastic policy and the magnitudes of its logits are not certified.
        """
        if type(obs) is not UnknownObservation or obs.target != "specimen":
            raise ValueError("this rule requires the public specimen task")
        failing = self.counterexample(len(obs.settings))
        if failing is not None:
            raise ValueError(f"unverified rule, failing (worlds, repeats) cell {failing}")
        return _VerifiedPlanner(self, obs)


class _VerifiedPlanner(Oracle):
    def __init__(self, rule, obs):
        self.rule = rule
        self.names = obs.names
        self.settings = len(obs.settings)
        if not self.names or self.names*self.settings != obs.table.n:
            raise ValueError("unaligned public rows")
        copies = sum(1 << (i*self.names) for i in range(self.settings))
        super().__init__(obs.table, target=tuple(copies << i for i in range(self.names)))

    def certified(self, live):
        s = live.bit_count()
        mask = (1 << self.names)-1
        union = 0
        for i in range(self.settings):
            union |= (live >> (i*self.names)) & mask
        return self.rule.predicts(s, s-union.bit_count())
