"""Check shared-budget simulations against explicitly enumerated product tables."""

import random
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb

import pytest

from probefork import (
    Completion,
    DepthLaw,
    Oracle,
    PooledEpisode,
    PooledObservation,
    PooledOracle,
    Report,
    Table,
)
from probefork.realize import POOLED, construction, realize, seed


def expand(table, copies):
    tuples = list(product(range(table.n), repeat=copies))
    return Table(
        len(tuples),
        tuple(
            sum(table.read(rows[i], j) << r for r, rows in enumerate(tuples))
            for i in range(copies)
            for j in range(table.m)
        ),
    )


def enumerate_tree(table, solver):
    histogram = Counter()
    for row in range(table.n):
        live = table.full
        for h in range(table.m + 1):
            action = solver.choose(live)
            if action is None:
                assert live in table.blocks
                histogram[h] += 1
                break
            col = table.columns[action]
            live &= col if table.read(row, action) else ~col
    return tuple(histogram[h] for h in range(1 + max(histogram)))


def test_deadlines_and_discount_bound_including_ties():
    rng = random.Random(951)
    for n in range(2, 9):
        t = Table(n, tuple(rng.randrange(1 << n) for _ in range(4)))
        outer = PooledOracle(t)
        for k in (1, 2, 3 if n <= 4 else 1):
            ref = Oracle(expand(t, k))
            scores = [Fraction(ref.value(b).solved, n**k) for b in range(4 * k + 1)]
            assert scores == [outer.value(k, b) for b in range(4 * k + 1)]
            for z in [1, Fraction(9, 10), Fraction(2, 3), Fraction(3, 2)]:
                solver = Completion(t, z)
                assert enumerate_tree(t, solver) == solver.law.counts
                for b, value in enumerate(scores):
                    lb, ub = solver.bounds(k, b)
                    assert lb <= value <= ub


@pytest.mark.parametrize("counts", [(1,), (0, 3), (1, 0, 2, 1), (0, 0, 1, 4, 0, 1), (1, 5, 4, 2)])
def test_coefficient_recurrence(counts):
    law = DepthLaw(counts)
    xs = [i for i, c in enumerate(counts) for _ in range(c)]
    for k in (1, 2, 4):
        explicit = Counter(sum(path) for path in product(xs, repeat=k))
        for b in range(max(explicit) + 3):
            assert law.through(k, b) == Fraction(
                sum(n for x, n in explicit.items() if x <= b), len(xs) ** k
            )


def test_lift_and_forced_actions():
    for d in range(3):
        joint = construction("pooled", 2 + d)
        a, b = [Table(joint.n, (*joint.columns[:-3], c)) for c in joint.columns[-3:-1]]
        assert a.n == b.n == 24 * (1 << d)
        x, y = Oracle(a), Oracle(b)
        for budget in range(1, a.m + 1):
            assert [z.solved for z in x.q(budget)] == [z.solved for z in y.q(budget)]
        for t, scale, cost in [(a, 0, Fraction(113, 24)), (b, 1, Fraction(19, 4))]:
            lo, hi = [Completion(t, variance=v).law for v in ("low", "high")]
            assert lo.mean == hi.mean == cost + d
            assert lo.variance == [Fraction(215, 576), Fraction(7, 16)][scale]
            assert hi.variance == [Fraction(215, 576), Fraction(25, 48)][scale]
            assert Oracle(t).value(t.m).neg_cost == -t.n * lo.mean


def test_all_fixed_profiles_and_named_cases():
    for name in POOLED:
        a, b = seed(name)
        assert a.n == b.n
        assert a.columns[:-1] == b.columns[:-1]
        for mask in range(1 << a.m):
            panels = [
                Table(t.n, tuple(c for j, c in enumerate(t.columns) if (mask >> j) & 1))
                for t in [a, b]
            ]
            left, right = [Counter(t.rows()) for t in panels]
            assert sorted(left.values()) == sorted(right.values())
            if mask.bit_count() <= 2:
                assert left == right
            assert [m for m in panels[0].blocks if m.bit_count() == 1] == [
                m for m in panels[1].blocks if m.bit_count() == 1
            ]


def test_large_gap_has_integer_bounds():
    a, b = seed("pooled-perfect")
    assert Completion(a).law.through(1000, 4000) == 1
    solver = Completion(b, Fraction(3, 4))
    lower, upper = solver.bounds(1000, 4000)
    assert upper == Fraction(95, 96) ** 1000
    assert 0 < lower < upper < Fraction(1, 30000)


def test_pooled_episode_all_hidden_rows():
    family = realize(construction("pooled-perfect"), "circuit")
    panel = family.base
    t = panel.compile()
    oracle = PooledOracle(t)
    budget = 5
    solved = 0
    for rows in product(range(t.n), repeat=2):
        ep = PooledEpisode(panel, rows, budget)
        obs = ep.observe()
        while (action := oracle.choose(obs)) is not None:
            obs = ep.measure(*action)
        reports = obs.reports()
        score = ep.submit(reports)
        assert score.valid and score.spent <= budget
        assert all(i in r.candidates for i, r in zip(rows, reports, strict=True))
        solved += score.reward
    assert solved == oracle.value(2, budget) * t.n**2


def test_one_bad_component_breaks_the_claim():
    panel = realize(construction("pooled-perfect"), "grating").left
    ep = PooledEpisode(panel, (0, 1), 5)
    obs = ep.observe()
    ctrl = Completion(obs.table)
    while (test := ctrl.choose(obs.live[0])) is not None:
        obs = ep.measure(0, test)
    reports = obs.reports()
    assert reports[0].verdict == "identified" and reports[1].verdict == "unresolved"
    # Even naming the correct row may not be justified.
    result = ep.submit((reports[0], Report("identified", (1,))))
    assert result.reward == -1 and result.unjustified
    with pytest.raises(RuntimeError):
        ep.submit(reports)
    with pytest.raises(RuntimeError):
        ep.measure(1, 0)
    ep = PooledEpisode(panel, (0, 1), 2)
    obs = ep.measure(0, 0)
    for args in ((0, 0), (False, 2), (1, True), (0, -1), (2, 1)):
        with pytest.raises(ValueError):
            ep.measure(*args)
    obs = ep.measure(1, 0)
    with pytest.raises(ValueError):
        ep.measure(1, 1)
    assert ep.submit(obs.reports()).reward == 0
    assert PooledEpisode(panel, (0, 1), 0).submit(reports[:1]).reward == -1


def test_invalid_inputs_and_pure_states():
    t = Table(3, (0, 7))
    assert PooledOracle(t).value(7, 0) == 1
    assert Completion(t).law == DepthLaw((3,))
    for z in [True, 0.1, -1, 0]:
        with pytest.raises(ValueError):
            Completion(t, z)
    for counts in [(), (0,), [2], (True,), (-1, 2), (1, 0)]:
        with pytest.raises(ValueError):
            DepthLaw(counts)
    with pytest.raises(ValueError):
        Completion(t, variance="unknown")
    with pytest.raises(ValueError):
        Completion(t).choose(0)
    with pytest.raises(ValueError):
        PooledOracle(t).choose(PooledObservation(Table(3, (4,)), ((),), 1))
    for nb, b in [(0, 2), (True, 5), (2, -1), (1, True)]:
        with pytest.raises(ValueError):
            PooledOracle(t).value(nb, b)
        with pytest.raises(ValueError):
            DepthLaw((1,)).through(nb, b)


def test_large_deadlines_and_invariant_cost_law():
    # A guaranteed 1,000-device job formerly hit a recursion limit.
    binary = Table(2, (2, 1, 0))
    solver = PooledOracle(binary)
    assert solver.budget_limits(1000) == (1000, 1000)
    assert solver.value(1000, 999) == 0
    assert solver.value(1000, 1000) == 1
    assert solver.choose(PooledObservation(binary, ((),) * 1000, 1000)) == (0, 0)
    assert solver.choose(PooledObservation(binary, ((),) * 1000, 999)) is None
    assert solver.choose(PooledObservation(binary, (((0, 0),),) * 1000, 0)) is None

    # A singleton or a tied signature, each device resolves after one or two
    # readings. Either legal root gives the same depth law (0,1,3).
    tied = Table(4, (1, 2))
    solver = PooledOracle(tied)
    assert solver.budget_limits(1200) == (1200, 2400)
    expected = DepthLaw((0, 1, 3)).through(1200, 2100)
    assert solver.value(1200, 2100) == expected
    # Exactly k of the 1,200 devices require a second reading.
    direct = sum(comb(1200, k) * 3**k for k in range(901))
    assert expected == Fraction(direct, 4**1200)
    assert solver.choose(PooledObservation(tied, ((),) * 1200, 2100)) in [(0, 0), (0, 1)]
    partial = (((0, 0),),) + ((),) * 1199
    assert solver.choose(PooledObservation(tied, partial, 2099)) == (0, 1)
    partial = (((1, 0),),) * 700 + (((0, 1),),) * 150 + ((),) * 350
    assert solver.choose(PooledObservation(tied, partial, 1050)) == (0, 0)
    assert solver.choose(PooledObservation(tied, partial, 1049)) is None
    assert not solver._memo  # no product expansion for these choices
    with pytest.raises(ValueError):
        solver.budget_limits(True)


def test_canonical_moves_preserve_names_and_terminal_multiplicities():
    # Conditioning distinguishes local games that have the same legal
    # actions but differently sized ambiguity classes.
    for t in [Table(7, (17, 60, 3)), Table(8, (204, 170, 63, 3)), Table(6, (54, 7, 18))]:
        product_table = expand(t, 2)
        ref = Oracle(product_table)
        solver = PooledOracle(t)
        first, last = solver.budget_limits(2)
        wins = [ref.value(b).solved for b in range(2 * t.m + 1)]
        assert first == next(b for b, x in enumerate(wins) if x)
        assert last == wins.index(t.n**2)
        for b, count in enumerate(wins):
            assert solver.value(2, b) == Fraction(count, t.n**2)
            total = 0
            for pair in product(range(t.n), repeat=2):
                obs = PooledObservation(t, ((), ()), b)
                while (move := solver.choose(obs)) is not None:
                    d, j = move
                    assert obs.remaining > 0 and j in t.splitters(obs.live[d])
                    histories = list(obs.histories)
                    histories[d] += ((j, t.read(pair[d], j)),)
                    obs = PooledObservation(t, tuple(histories), obs.remaining - 1)
                total += all(r.verdict != "unresolved" for r in obs.reports())
            assert total == count


def test_serial_oracle_action_prices_and_deadline_curve():
    from tools.poolcheck.finite import laws, words
    from tools.poolcheck.schedule import at, serial

    for t in seed("pooled"):
        planner = PooledOracle(t, serial=True)
        hist, _ = laws(words(t.n, t.columns), t.m)
        for k, curve in enumerate(serial(hist, 5)):
            if k:
                for h in range(t.m * k + 1):
                    assert planner.value(k, h) == Fraction(at(curve, h), t.n**k)
        assert planner.budget_limits(2) == (4, 12)
        assert planner.value(2, 9) < PooledOracle(t).value(2, 9)
    with pytest.raises(ValueError):
        PooledOracle(t, serial=1)


def test_ordered_search_with_duplicate_signatures_and_mixed_devices():
    t = Table(7, (17, 60, 3))
    oracle = PooledOracle(t, serial=True)
    for k in (2, 3):
        for budget in range(k, 3 * k + 1):
            wins = 0
            for rows in product(range(t.n), repeat=k):
                obs = PooledObservation(t, ((),) * k, budget)
                while (action := oracle.choose(obs)) is not None:
                    d, j = action
                    assert all(not t.splitters(v) for v in obs.live[:d])
                    assert j in t.splitters(obs.live[d])
                    h = list(obs.histories)
                    h[d] += ((j, t.read(rows[d], j)),)
                    obs = PooledObservation(t, tuple(h), obs.remaining - 1)
                wins += all(not t.splitters(v) for v in obs.live)
            assert oracle.value(k, budget) == Fraction(wins, t.n**k)
    env = PooledObservation(t, ((), ((0, 1),), ()), 9)
    assert oracle.choose(env)[0] == 0
