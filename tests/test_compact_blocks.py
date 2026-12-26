"""Small adversarial and analytic controls for the sensor menu construction."""

from fractions import Fraction
from itertools import product

import pytest

from tools.compactreset.__main__ import mixed_optima, population, traverse
from tools.compactreset.blocks import fill, Menu, subset_family
from tools.compactreset.resources import packable, capacity, size, slope


def test_mixed_population_without_path_metadata():
    menu = Menu(4, 1, 1, {(0,): (0,), (1,): (1,)})
    rows, paths = population(menu)
    assert len(rows) == 824 and len(paths) == 12 and menu.width == 17
    values = mixed_optima(rows, menu.width+3, menu.depth)
    assert values == dict(adaptive=[0, 0, 0, 128, 512], batch=[0, 0, 0, 32, 64],
                          a="18/103", f="2/103", ratio="9")


def test_clauses_force_nonzero_and_prevent_recovery():
    chosen = (0, 1, 2)
    wrong = [(0, 3, 4), (1, 3, 5), (2, 4, 5)]
    for bits in product(range(2), repeat=3):
        filled = fill(chosen, wrong, bits)
        assert tuple(filled[x] for x in chosen) == bits
        assert all(tuple(filled.get(x, 0) for x in order) != bits for order in wrong)
        if bits == (0, 0, 0):
            assert any(filled.values())
    with pytest.raises(ValueError, match="strict first-moment"):
        fill(chosen, [chosen], (0, 0, 0))


def test_subsets_cannot_merge_after_one_flip():
    with pytest.raises(ValueError, match="separation"):
        Menu(9, 1, 2, {(i, j): (0, 1+i*2+j) for i, j in product(range(2), repeat=2)})
    m = Menu(26, 1, 5, subset_family(5, 7))
    assert m.separation == 4 and m.prefix == 15
    for d in (25, 26):
        for pattern in (0, 1, 9, 13, 21, 31):
            address = tuple(pattern >> (i % 5) & 1 for i in range(d-1))+(1,)
            word = traverse(m, address)
            assert (word.bits.bit_count() > 0 and len(word.path) == d)
            with pytest.raises(ValueError, match="invalid address"):
                m.target(address[:-1]+(0,))


def test_tail_remembers_recent_answers():
    m = Menu(9, 1, 2, subset_family(2, 4))
    x = m.target((0,)*7+(1,))
    for i in range(7):
        y = m.target((0,)*i+(1,)+(0,)*(6-i)+(1,))
        assert (len(set(x.path+y.path)) <= 9) == (i == 6)


def test_combinatorial_bounds():
    lo, hi = map(float, slope())
    assert 1.29 < lo < hi < 1.30
    k = 64
    p = capacity(k, k**3)
    assert packable(p, k, 18) and not packable(p-1, k, 18)
    coarse, finer = size(32), size(128)
    assert Fraction(finer["ratio_lower"]) >= Fraction(coarse["ratio_lower"]) > 1
    with pytest.raises(ValueError, match="too short"):
        capacity(2, 9)
