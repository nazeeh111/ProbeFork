"""Cross-check the compressed discrepancy model by explicitly expanding worlds."""

from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest

from probefork import Oracle, Table
from probefork.hierarchy import lift
from probefork.robust import ErrorOracle, advance, check_collision, collision, support
from probefork.certificates import check_optimum


def test_contrasts_and_completion_witnesses():
    t = Table(4, (6, 6, 6, 8))
    proof = collision(t)
    assert check_collision(t, (), proof)
    assert not check_collision(t, (), replace(proof, a=proof.b))
    assert not check_collision(t, (), replace(proof, word=(0, 0)))
    assert not check_collision(t, ((0, 1 - proof.word[0]),), proof)
    assert collision(t, ((1, 1), (2, 1))) is None
    assert support(t, ((1, 1), (2, 1))).possible == 6
    with pytest.raises(ValueError):
        support(t, ((1, 1), (1, 1)))
    with pytest.raises(ValueError):
        support(Table(2, (0, 0)), ((0, 1), (1, 1)))


def test_full_recovery_and_necessity_of_redundancy():
    t = Table(2, (1, 1, 1))
    assert collision(t) is None
    solver = ErrorOracle(t)
    assert solver.probability(1) == 0
    assert solver.probability(2) == Fraction(28, 30)
    assert solver.probability(3) == 1
    assert solver.solve(1, ((0, 0), (1, 1)))[1] == 2
    assert solver.probability(0, ((0, 0), (1, 0))) == 1
    # Constant readings in the entire prior may reveal whether an error was used.
    t = Table(2, (0, 1))
    assert ErrorOracle(t, clean=1).probability(2) == Fraction(1, 3)


def test_all_three_bit_libraries_and_every_partial_history():
    for bits in range(1, 256):
        rows = [i for i in range(8) if bits >> i & 1]
        cols = tuple(sum(((r >> j) & 1) << i for i, r in enumerate(rows)) for j in range(3))
        t = Table(len(rows), cols)
        solver = ErrorOracle(t, clean=1)
        expanded, target = solver.expanded()
        literal = Oracle(expanded, target)
        for b in range(4):
            assert solver.solve(b)[0] == literal.value(b)
        assert (solver.probability(3) == 1) == (collision(t) is None)
        for h in product((-1, 0, 1), repeat=3):
            hist = tuple((j, bit) for j, bit in enumerate(h) if bit != -1)
            compatible = [w for w in range(8) if all((w >> j) & 1 == bit for j, bit in hist)]
            sizes = [sum((r ^ w).bit_count() <= 1 for r in rows) for w in compatible]
            if max(sizes) == 0:
                with pytest.raises(ValueError):
                    support(t, hist)
                continue
            proof = collision(t, hist)
            assert (proof is not None) == (max(sizes) > 1)
            if proof:
                assert check_collision(t, hist, proof)
            s = support(t, hist)
            for j in range(3):
                if s.unasked >> j & 1:
                    assert solver.mass(s) == sum(
                        solver.mass(advance(s, col, j))
                        for col in (
                            cols[j],
                            t.full ^ cols[j],
                        )
                    )


def test_collision_can_be_resolved_on_some_paths():
    t = Table(2, (1, 1))
    assert collision(t) is not None
    assert ErrorOracle(t).probability(2) < 1
    assert ErrorOracle(t).probability(0, ((0, 1), (1, 1))) == 1


def test_compiled_finite_examples_against_weighted_worlds():
    for t in lift(2, 16):
        solver = ErrorOracle(t)
        expanded, target = solver.expanded()
        literal = Oracle(expanded, target)
        for b in range(5):
            assert solver.solve(b)[0] == literal.value(b)
        assert check_optimum(expanded, 3, literal.proof(3), target)
