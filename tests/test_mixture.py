"""Symbolic threshold instruments against explicit and physical episodes."""

from dataclasses import replace
from itertools import product

import pytest

from probefork import (
    ImplicitEpisode, Mixture, MixturePlanner, Oracle, Table, optimal_start_policy,
)
from tools.mixture import example, expanded


def arms(instrument):
    left, right = expanded(
        example(compact=instrument.compact), 5, instrument.shares, instrument.threshold
    )
    tables = dict(left=left, right=right, base=Table(left.n, left.columns[:-1]))
    return left, tables[instrument.arm]


def words(table):
    return [sum(v << j for j, v in enumerate(row)) for row in table.rows()]


@pytest.mark.parametrize("arm", ("left", "right", "base"))
@pytest.mark.parametrize("compact", (True, False))
def test_every_ternary_history_and_survivor_rank(arm, compact):
    m = Mixture(3, arm, 1, compact)
    left, tab = arms(m)
    names, responses = words(left), words(tab)
    assert m.n == len(names) and m.m == tab.m
    assert [m.word(name) for name in names] == responses
    assert sorted(names) == [x for x in range(1 << (m.e + 1)) if m.contains(x)]
    for status in product([-1, 0, 1], repeat=m.m):
        hist = tuple((j, v) for j, v in enumerate(status) if v != -1)
        mask = sum(1 << j for j, _ in hist)
        answer = sum(b << j for j, b in hist)
        want = [
            x for x, y in zip(names, responses, strict=True)
            if y & mask == answer
        ]
        assert m.count(hist) == len(want)
        if not want:
            with pytest.raises(ValueError):
                m.prove(hist)
            continue
        want.sort(key=lambda name: (name & ((1 << m.e) - 1), name >> m.e))
        assert [m.unrank(i, hist) for i in range(len(want))] == want
        assert m.verify(hist, m.prove(hist), budget=len(hist))
        for j, pair in m.branches(hist).items():
            yes = sum(m.read(x, j) for x in want)
            assert pair == (len(want) - yes, yes)


@pytest.mark.parametrize("arm", ("left", "right", "base"))
@pytest.mark.parametrize("compact", (True, False))
def test_value_cost_forced_and_conditional_episodes(arm, compact):
    m = Mixture(4, arm, 1, compact)
    _, table = arms(m)
    planner, oracle = MixturePlanner(m), Oracle(table)
    for budget in range(m.m + 1):
        assert planner.value(budget) == oracle.value(budget)
        if budget:
            assert tuple(planner.q(budget).values()) == oracle.q(budget)
    # Query a tag out of order, then the optional test or an ordinary bit.
    prefix = ((6, m.read(m.unrank(10), 6)), (m.m - 1 if arm != "base" else 3, 0))
    if not m.count(prefix):
        prefix = (*prefix[:1], (prefix[1][0], 1))
    survivors = table.survivors(prefix)
    assert planner.value(3, prefix) == oracle.value(3, survivors)
    q = oracle.q(3, survivors)
    assert planner.q(3, prefix) == {j: q[j] for j in range(m.m) if j not in dict(prefix)}
    solved = spent = 0
    for i in range(m.n):
        game = ImplicitEpisode(m, m.unrank(i), m.order + 1)
        state = game.observe()
        while type(move := planner.act(state)) is int:
            state = game.measure(move)
        value = game.submit(move)
        assert value.valid
        solved += value.reward
        spent += value.spent
    target = planner.value(m.order + 1)
    assert (solved, spent) == (target.solved, -target.neg_cost)


def test_large_physical_tie_hidden_name_and_hostile_claims():
    base = Mixture(34, "base")
    left = Mixture(34)
    right = Mixture(34, "right")
    assert base.n == left.n == right.n == 85724536788
    assert base.sample(17) == left.sample(17) == right.sample(17)
    names = (2, 2 | (1 << 37))
    history = tuple((j, base.read(2, j)) for j in range(base.m))
    assert base.count(history) == 2
    tie = base.prove(history)
    assert tie.verdict == "ambiguous" and tie.witnesses == names
    assert base.verify(history, tie, budget=37)
    for invalid in [
        replace(tie, verdict="identified", size=1, witnesses=(2,)),
        replace(tie, witnesses=(2, 2)),
        replace(tie, witnesses=(2, True)),
        replace(tie, verdict="unresolved", separator=0),
        replace(tie, mask=tie.mask ^ 1),
        replace(tie, size=2.0),
    ]:
        assert not base.verify(history, invalid, budget=37)
    assert not base.verify(history, tie, budget=36)
    for device in [left, right]:
        assert not device.verify(history, tie, budget=37)
        report = device.prove(history)
        assert report.verdict == "unresolved" and report.separator == 37
        game = ImplicitEpisode(device, 2, budget=38, grating=True)
        # Use the external field calculation for every reading.
        for j in range(device.m):
            obs = game.measure(j)
            assert obs.history[-1] == (j, device.read(2, j))
        proof = device.prove(obs.history)
        assert proof.verdict == "identified" and game.submit(proof).reward == 1
        with pytest.raises(RuntimeError):
            game.submit(proof)


def test_invalid_configuration_and_cross_arm_policy():
    for options in [
        dict(order=2), dict(order=False), dict(order=4, threshold=5),
        dict(threshold=-1), dict(threshold=False), dict(compact=1), dict(arm="L"),
    ]:
        with pytest.raises(ValueError):
            Mixture(**options)
    m = Mixture(5)
    game = ImplicitEpisode(m, m.unrank(0))
    obs = game.observe()
    with pytest.raises(ValueError):
        optimal_start_policy(obs)
    with pytest.raises(ValueError):
        MixturePlanner(Mixture(5, "right")).act(obs)
    with pytest.raises(ValueError):
        MixturePlanner(m).value(-1)
    with pytest.raises(ValueError):
        MixturePlanner(m).q(2, ((0, 1), (0, 1)))
    with pytest.raises(ValueError):
        m.unrank(m.n)
    assert not any(m.contains(x) for x in [-1, 1 << (m.e + 1), True])
    # The observation must own a fresh copy of the public model.
    object.__setattr__(obs.instrument, "threshold", 0)
    assert game.observe().instrument == m


@pytest.mark.parametrize("arm", ("base", "left", "right"))
@pytest.mark.parametrize("compact", [True, False])
def test_front_loading_and_partial_histories(arm, compact):
    for boundary in (0, 1, 4):
        inst = Mixture(6, arm, boundary, compact)
        planner = MixturePlanner(inst)
        query = [5, inst.m - 1, 1]
        prefix = []
        name = inst.sample(209)
        for i in range(4):
            for budget in (0, 1, 5, 7, 9, 10):
                exact = planner.value(budget, tuple(prefix)).solved
                assert planner.maximum(budget, tuple(prefix)) == exact
            if i < len(query):
                prefix.append((query[i], inst.read(name, query[i])))
    device = Mixture(5, arm, 1, compact)
    planner = MixturePlanner(device)
    solved = 0
    for i in range(device.n):
        game = ImplicitEpisode(device, device.unrank(i))
        obs = game.observe()
        while type(action := planner.prefix_action(obs)) is int:
            obs = game.measure(action)
        solved += game.submit(action).reward
    assert solved == planner.maximum(6) == planner.value(6).solved


def test_large_counts_and_population_above_machine_words():
    from math import comb

    a = MixturePlanner(Mixture(34))
    b = MixturePlanner(Mixture(34, "right"))
    assert a.maximum(35) == 17664611434 and b.maximum(35) == 16544781356
    # The exact identity uses the smaller boundary only.
    for k, cut in ((6, 0), (7, 2), (9, 7), (34, 16), (75, 32)):
        x, y = [Mixture(k, label, cut, compact=True) for label in ("left", "right")]
        diff = MixturePlanner(x).maximum(k + 1) - MixturePlanner(y).maximum(k + 1)
        assert diff == sum(comb(k - 2, i) for i in range(cut))
        name = x.unrank(x.n - 1)
        assert name == y.unrank(y.n - 1)
        assert x.count() == y.count()
    assert x.n > 2**64
    assert a.maximum(35) - b.maximum(35) != sum(comb(32, i) for i in range(16))
