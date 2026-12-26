"""Direct mixed-world counts for the linear-width reset instrument."""

from collections import Counter
from fractions import Fraction
from itertools import combinations

import pytest

from tools.compactreset.linear import optimize, rows, verify, walk


def test_every_fixed_subset_and_the_branching_rule():
    data = tuple(rows(4))
    verify(4, data)
    # A switch leaves one-sided targets and two-sided blockers.
    a = [r for r in data if r[-3] != r[-2]]
    b = [r for r in data if r[-3] != r[-1]]
    assert len(a) == 32 and len(b) == 96

    def successes(subset):
        blocked = {tuple(row[j] for j in subset) for row in a}
        return sum(tuple(row[j] for j in subset) not in blocked for row in b)

    for k in range(4):
        assert all(successes(path) == 0 for path in combinations(range(7), k))
    assert Counter(map(successes, combinations(range(7), 4))) == {0: 27, 8: 8}
    assert sum(r[walk(r[:-4])[-1]] for r in a) == 0
    assert sum(r[walk(r[:-4])[-1]] for r in b) == 64
    assert optimize(4, data) == (Fraction(4, 25), Fraction(1, 50), Fraction(81, 100))


def test_missing_blocker_is_detected_even_when_frozen_laws_agree():
    data = list(rows(4))
    i = next(i for i, r in enumerate(data) if r[-3] != r[-2])
    data[i] = data[-1]
    with pytest.raises(ValueError, match="missing blocker"):
        verify(4, data)
