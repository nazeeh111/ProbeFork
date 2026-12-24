"""Cost of an actual first decision, including when k is larger than two."""

from fractions import Fraction

import pytest

from probefork import Oracle, blind_regret
from probefork.openings import regret, scores, tables
from probefork.realize import construction, realize
from tools.check_convex import profiles


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7])
def test_unique_opposite_roots(k):
    a, b = tables(k)
    profiles(a, b, k)
    n, loss, drop = scores(k)
    assert a.n == b.n == n
    assert a.columns[1:] == b.columns[1:]
    for t, j in [(a, 1), (b, 0)]:
        values = [v.solved for v in Oracle(t).q(k + 1)]
        assert max(values) == n - loss and values.count(max(values)) == 1
        assert values.index(max(values)) == j
    assert blind_regret(a, b, k + 1) == regret(k) == Fraction(drop, 2 * n)
    if k < 5:
        lab = realize(construction("opening", k), "aperture")
        for panel, t in [(lab.left, a), (lab.right, b)]:
            assert panel.compile().columns == (*t.columns[1:], t.columns[0])


def test_analytical_bounds_do_not_require_expansion():
    for k in range(2, 513):
        assert Fraction(1, 44 * k) <= regret(k) <= Fraction(2, k + 3)
    for k in [1, True, 2.5]:
        with pytest.raises(ValueError):
            scores(k)
