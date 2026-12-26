"""Falsify the four-cell test on a grid and compare exact planners."""

from fractions import Fraction
from itertools import product
from random import Random

import pytest

from probefork import LeafRule, Table, UnknownEpisode, UnknownOracle


def test_minimal_witness_and_limit():
    for a, b, c in product(range(-5, 7), repeat=3):
        policy = LeafRule(a, b, c)
        for k in range(1, 8):
            witness = policy.counterexample(k)
            # Enumerate all possible counts through six distinct names, including
            # interior points and settings where not every name survives.
            bad = {(s, s-n) for n in range(1, 7) for s in range(n, n*k+1)
                   if (a+2*b*(s-n)+c*s > 0) != (n == 1)}
            assert (witness in bad) if bad else (witness is None)
            last = policy.limit()
            assert (last is None or k <= last) == (witness is None)
        if last is not None:
            assert policy.counterexample(last+1) is not None
            assert last == 0 or policy.counterexample(last) is None
    assert LeafRule(3, 1, -2).limit() is None


def test_boundary_and_rounding():
    assert LeafRule.from_weights(1.5, 0.5, -1.0) == LeafRule(3, 1, -2)
    assert LeafRule.from_weights(Fraction(1, 3), Fraction(1, 9),
                                 Fraction(-2, 9)) == LeafRule(3, 1, -2)
    assert LeafRule.from_weights(0, 0, 0).counterexample(2) == (1, 0)
    rule = LeafRule.from_weights(1, 0.25, -0.5)
    assert rule.limit() is None
    assert not rule.predicts(2, 0)
    assert LeafRule.from_weights(1, 0.25000000000000006, -0.5).limit() == 1
    for x in (True, "0", None, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            LeafRule.from_weights(x, 0, 0)
    for x in (-1, False, 0, 1.0):
        with pytest.raises(ValueError):
            rule.counterexample(x)
    for args in ((0, 0), (2, 2), (2, -1), (True, 0)):
        with pytest.raises(ValueError):
            rule.predicts(*args)


def test_generalized_planner_prices():
    rng = Random(122)
    for n, m, k in ((3, 4, 1), (7, 4, 3), (11, 5, 4), (13, 6, 5)):
        tables = tuple(Table(n, tuple(rng.randrange(1 << n) for _ in range(m)))
                       for _ in range(k))
        state = UnknownEpisode(tables, k-1, n-1, 4, target="specimen").observe()
        reference = UnknownOracle(tables, target="specimen")
        plan = LeafRule(3, 1, -2).planner(state)
        for budget in range(1, 5):
            assert plan.value(budget) == reference.value(budget)
            assert plan.q(budget) == reference.q(budget)
        with pytest.raises(ValueError, match="failing"):
            LeafRule(0, 0, 0).planner(state)
        with pytest.raises(ValueError, match="specimen"):
            LeafRule(3, 1, -2).planner(UnknownEpisode(tables, 0, 0, 1).observe())
