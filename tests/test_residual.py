"""Run the circuit-trained selector after conditioning a very large instrument."""

from dataclasses import replace

import pytest

from probefork import ImplicitEpisode, Mixture, MixtureSelector, Oracle, Selector


@pytest.mark.parametrize("arm", ("left", "right", "base"))
@pytest.mark.parametrize("compact", (False, True))
def test_reduced_matches_global_predictions(arm, compact):
    m = Mixture(34, arm, compact=compact)
    with pytest.raises(ValueError, match="too many"):
        m.residual()
    hist = tuple((j, int(j < 18)) for j in range(5, 34))
    reduced = m.residual(iter(hist))
    assert reduced.tests == (0, 1, 2, 3, 4, 34, 35, 36) + (() if arm == "base" else (37,))
    assert reduced.table.n == (232 if compact else 242)
    assert sum(reduced.flips) == int(arm != "base")
    assert reduced.live() == reduced.table.full
    for i, name in enumerate(reduced.names):
        assert all(m.read(name, j) == v for j, v in hist)
        for k, j in enumerate(reduced.tests):
            assert reduced.table.read(i, k) == m.read(name, j) ^ reduced.flips[k]
    name = reduced.names[-1]
    follow = tuple((j, m.read(name, j)) for j in reversed(reduced.tests))
    for stop in range(len(follow) + 1):
        tail = follow[:stop]
        assert reduced.live(tail).bit_count() == m.count(hist + tail)
    if arm != "base":
        assert reduced.live(follow).bit_count() == 1
        targets = (18, 11) if compact else (20, 18)
        assert Oracle(reduced.table).value(6).solved == targets[int(arm == "right")]
    for bad in [((0, 1), (0, 1)), ((5, 0),), ((0, False),), {0: 1}, "0", bytes(4)]:
        with pytest.raises(ValueError):
            reduced.live(bad)


def test_expansion_contract_and_nonprefix_readings():
    m = Mixture(7, "right")
    for limit in (-1, 0, True, 1.0):
        with pytest.raises(ValueError):
            m.residual(limit=limit)
    name = m.sample(114)
    hist = tuple((j, m.read(name, j)) for j in [10, 6, 3])
    small = m.residual(hist)
    assert small.table.n == m.count(hist) and not any(small.flips)
    assert small.table.read(small.names.index(name), 0) == m.read(name, 0)
    with pytest.raises(ValueError):
        m.residual(hist, limit=small.table.n - 1)
    with pytest.raises(ValueError):
        m.residual(tuple((j, 0) for j in range(m.m)))


@pytest.mark.parametrize("k,arm", [(3, "base"), (5, "right"), (34, "left"), (83, "right")])
def test_optical_handoff_and_policy_origin(k, arm):
    m = Mixture(k, arm)
    name = m.sample(17)
    episode = ImplicitEpisode(m, name, grating=True)
    policy = MixtureSelector(m)
    obs = episode.observe()
    with pytest.raises(ValueError, match="requires"):
        policy(replace(obs, remaining=obs.remaining + 1))
    with pytest.raises(ValueError, match="different"):
        policy(replace(obs, instrument=Mixture(k + 1)))
    if policy.prefix:
        with pytest.raises(ValueError, match="prefix"):
            policy(replace(obs, history=((0, 0),), remaining=k))
    for j in policy.prefix:
        assert policy(obs) == j
        obs = episode.measure(j)
    reduced = m.residual(obs.history)
    independent = Selector(reduced.table)
    steps = len(obs.history)
    while type(choice := policy(obs)) is int:
        live = reduced.live(obs.history[steps:])
        want = independent.choose(live, obs.remaining)
        assert reduced.tests[want] == choice
        obs = episode.measure(choice)
    assert m.verify(obs.history, choice, budget=k + 1)
    assert episode.submit(choice).valid
