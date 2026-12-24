"""Regression controls for supplied histories and one-shot iterators."""

from fractions import Fraction

import pytest

from probefork import Report, Table, prove, prove_one, verify, verify_one
from probefork.robust import Collision, ErrorOracle, check_collision, collision, support


@pytest.mark.parametrize(
    "entry", [{0: 42, 1: 999}, {0, 1}, bytes([0, 1]), range(2), (0,), (0, 1, 0)]
)
def test_only_pairs_are_measurements(entry):
    table = Table(2, (1, 1, 1))
    history = (entry,)
    assert not verify(table, history, Report("identified", (0,)), budget=1)
    assert not verify_one(table, history, Report("unresolved", (0, 1), 0), budget=1)
    proof = Collision(0, 1, (1, 0))
    short = Table(2, (1, 1))
    assert check_collision(short, ((0, 1),), proof)
    assert not check_collision(short, history, proof)
    for fn in (support, prove, prove_one, collision):
        with pytest.raises(ValueError):
            fn(table, history)


def test_probability_and_completion_consume_a_history_only_once():
    t = Table(2, (1, 1, 1))
    oracle = ErrorOracle(t)
    h = ((0, 1), (1, 1))
    for history in (h, list(h), [list(pair) for pair in h], iter(h)):
        assert oracle.probability(0, history) == Fraction(1)
    assert oracle.probability(0) == 0
    # Row 0 already needs an error at the first position. A completion must
    # preserve the observed zero there, even though the clean bit is one.
    t = Table(2, (1, 1))
    h = ((0, 0),)
    candidate = collision(t, iter(h))
    assert candidate is not None and candidate == collision(t, h)
    assert candidate.word[0] == 0 and check_collision(t, h, candidate)
    with pytest.raises(ValueError, match="budget"):
        oracle.probability(False, h)
    with pytest.raises(ValueError, match="repeated"):
        oracle.probability(1, iter(((0, 1), (0, 1))))
