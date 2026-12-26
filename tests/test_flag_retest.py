"""Check the new capability against independently executable instruments."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import pytest

from probefork import FlagChallenge, RetestEpisode, RetestReport, RetestValue, RetestView
from probefork.completions import EnumerationLimit


def predict(k, row):
    """Ordinary word and three sensor settings, built from the stated design."""
    a, kind = divmod(row, 4)
    addr = tuple(map(int, f"{a:0{k}b}"[::-1]))
    extra = (int(kind == 3),)
    flag = tuple(int(j == a and kind > 1) for j in range(1 << k))
    if kind < 2:
        x = kind
        y = (x + sum(addr)) % 2
        return addr+extra+flag, (x, y, 1-y)
    x = (kind + sum(addr)) % 2
    return addr+extra+flag, (x, 1-x, 1-x)


@pytest.mark.parametrize("device", ["circuit", "grating"])
def test_flag_devices(device):
    problem = FlagChallenge(2)
    for side, case in enumerate(problem.families(device)):
        case.check()
        for i in range(problem.names):
            ordinary, e = predict(2, i)
            for s, panel in enumerate((case.left, case.right)):
                row = tuple(panel.read(i, j) for j in range(problem.width))
                assert row == (*ordinary, e[(side+1)*s])
    with pytest.raises(EnumerationLimit):
        FlagChallenge(30).families(device)


@pytest.mark.parametrize("fresh", [False, True])
def test_frozen_and_reset_counts_for_every_subset(fresh):
    problem = FlagChallenge(2)
    e = problem.width-1
    names = [predict(2, i) for i in range(problem.names)]
    for subset in range(1 << e):
        tests = [j for j in range(e) if (1 << j) & subset]
        for t in range(3):
            draws = t if fresh else min(1, t)
            totals = {}
            for settings in product((0, 1), repeat=draws):
                for word, values in names:
                    for arr in (0, 1):
                        h = tuple((j, word[j]) for j in tests) + tuple(
                            (e, values[(arr+1)*settings[s if fresh else 0]]) for s in range(t))
                        totals.setdefault(h, [0, 0])[arr] += 1
            for h, weights in totals.items():
                state = RetestView(2, len(h), fresh, h, "flags")
                proof = state.prove()
                assert proof.counts == tuple(weights)
                assert proof.denominator == problem.names << draws
                if state.equivalent:
                    assert weights[0] == weights[1]
                if state.no_proof:
                    assert all(weights)


def test_not_equal_but_no_proof():
    # A switch at address zero favors B but both arrangements have mixed distractors.
    state = RetestView(2, 4, history=((7, 0), (7, 1), (0, 0), (1, 0)), design="flags")
    assert state.prove() == RetestReport("no-proof", (2, 4), 64)
    assert not state.verify(replace(state.prove(), verdict="equivalent"))
    assert state.optima()[0].identified == 0 and state.optima()[0].guessing == F(5, 8)
    later = replace(state, budget=5)
    assert later.prove().verdict == "unresolved"
    assert later.choose() == 3
    assert replace(later, history=later.history+((3, 0),)).prove().verdict == "B"
    ep = RetestEpisode(2, 4, "B", 0, (0, 1, 0, 0), design="flags")
    assert ep.submit(ep.observe().prove()).reward == 1


@pytest.mark.parametrize("k", (2, 3, 4, 6, 80))
def test_exact_frontier_and_symbolic_access(k):
    h = k+3
    state = RetestView(k, h, design="flags")
    if k == 80:
        with pytest.raises(EnumerationLimit):
            _ = state.available
        assert state.permits(state.e)
    best, frontier = state.optima()
    assert best == RetestValue(F(1, 8), F(3, 8))
    assert best.guessing == F(11, 16)
    assert len(frontier) == 2
    assert frontier[0][0] == RetestValue(F(0), F(3, 8))
    assert frontier[1][0] == RetestValue(F(1, 8 << k), F(1, 4))
    for row in (0, 4, 8, (4 << k)-4):
        parity = (row//4).bit_count() % 2
        arrangement = ("B", "A")[parity]
        stream = (0, 1)+(0,)*(h-2)
        ep = RetestEpisode(k, h, arrangement, row, stream, design="flags")
        v = ep.observe()
        while (j := v.choose()) is not None:
            v = ep.measure(j)
        assert v.history[-1] == (k+1+row//4, 0)
        assert v.prove().verdict == arrangement
        assert ep.submit(v.prove()).reward == 1


def test_arbitrary_budget_values_against_integer_optimizers():
    from tools.resetcheck.solver import adaptive, batches

    for k in (2, 3):
        p = FlagChallenge(k)
        records = [predict(k, i) for i in range(p.names)]
        rows = [(sum(v << j for j, v in enumerate(word)), *sensor) for word, sensor in records]
        horizon = k+6
        trees = adaptive(rows, p.width-1, horizon)
        all_fixed = batches(rows, p.width-1, horizon)
        for b in range(horizon+1):
            optimal, fixed = RetestView(k, b, design="flags").optima()
            assert trees[b] == (optimal.identified, optimal.guessing, optimal.guessing)
            assert all_fixed[b] == [(v.identified, v.guessing) for v, _ in reversed(fixed)]
