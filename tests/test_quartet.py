"""Exact reward laws and physical checks on the matched control example."""

from fractions import Fraction
from itertools import combinations

import pytest

from probefork import Oracle, Table
from probefork.quartet import action, distribution, family, instrument, payoff, tables
from tools import check_quartet


def test_all_six_pairs_share_the_apparatus():
    examples = tables()
    for device in ("grating", "circuit"):
        basis = None
        for i, j in combinations(range(4), 2):
            f = family(i, j, device=device)
            assert f.left.compile() == examples[i]
            assert f.right.compile() == examples[j]
            if basis is None:
                basis = f.base
            assert basis == f.base
        if device == "grating":
            defs = instrument(device).as_dict()["probes"][-5:-1]
            assert len({(p["u"], p["v"], p["cut"]) for p in defs}) == 1
            assert len({sum(x * x for x in p["ref"]) for p in defs}) == 1
            assert len({tuple(p["ref"]) for p in defs}) == 4


def test_single_gradient_law_and_variance_reversal():
    report = check_quartet.verify()
    assert len(report["paired"]) == 9
    assert len({tuple(row["counts"]) for row in report["joint"]}) == 1
    assert Fraction(report["conventional"]["variance"]) == Fraction(268, 65536)
    assert [
        Fraction(row["variance"]) * 65536
        for row in report["paired"]
        if tuple(row["partners"]) in ((2, 3, 0, 1), (3, 2, 1, 0))
    ] == [183, 311]


def test_optimal_continuation_variant():
    check_quartet.verify(optimal=True)
    for i, t in enumerate(tables()):
        q = Oracle(t).q(3)
        for c in (0, 1):
            count = payoff(t, i, c, optimal=True).bit_count()
            assert q[c].solved == count == 3 + c


def test_lifted_histories_and_replay():
    report = check_quartet.measurement_check(3, False)
    assert report["subsets"] == 64
    assert report["roots"][0] == [6, 8, 10, 8, 10, 10]


@pytest.mark.parametrize("js", [(1, 1, 3, 2), (0, 2, 3, 1), (True, 0, 3, 2), (1, 0)])
def test_reject_broken_assignments(js):
    with pytest.raises(ValueError):
        distribution(js)


def test_invalid_episodes():
    with pytest.raises(ValueError):
        family(1, 1)
    with pytest.raises(ValueError):
        action(0, 1, ((1, 1),))
    with pytest.raises(ValueError):
        action(True, 0, ())
    with pytest.raises(ValueError):
        payoff(Table(1, (1, 0)), 0, 1)
    with pytest.raises(ValueError):
        distribution((1, 0, 3, 2), 0.5)
