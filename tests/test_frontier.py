"""Exact width boundaries, matched profiles and actual device realizations."""

from itertools import product
import pytest

from probefork import LeafOracle, Table
from probefork.realize import construction, minimum_width, packed_seed, realize
from tools.check_frontier import check, suffixes


def test_all_small_cube_boundaries():
    for d in (1, 2, 3):
        L = 1 << (d - 1)
        assert suffixes(d)["variable_hinges"] == list(range(2, L - 1))
    assert [minimum_width(2, i) for i in range(2, 9)] == [5, 6, 6, 6, 6, 7, 7]
    for k, r in product((2, 3), range(2, 8)):
        outcome = check(k, r)
        assert outcome["rows"] == r * (1 << (k + 1))
    for r in range(2, 7):
        check(2, r, 7)


def test_physical_minimal_width():
    for r in (3, 4, 5, 6):
        joint = construction("frontier", 2, cell_size=r)
        tables = packed_seed(r)
        for device in ("aperture", "grating", "circuit"):
            f = realize(joint, device)
            assert tuple(p.compile() for p in (f.left, f.right)) == tables


def test_callable_convex_cost_and_bounds():
    for r in range(2, 11):
        a, b = packed_seed(r)

        def convex(n):
            return n * n + 2 * max(0, n - r)

        for t, u in [(a, 0), (b, 8)]:
            z = LeafOracle(t, convex)
            assert z.solve(3)[0] == 8 * r * r + u and z.fixed(3)[0] == 8 * r * r + 8
    for r in (1, 0, 1.1, True):
        with pytest.raises(ValueError):
            packed_seed(r)
    with pytest.raises(ValueError):
        packed_seed(7, 1)
    with pytest.raises(ValueError):
        LeafOracle(Table(1, (0,)), lambda n: 1)
    with pytest.raises(ValueError):
        LeafOracle(Table(1, (0,)), "miss", list_size=False)
