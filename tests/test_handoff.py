"""Control schedules, suffix optimality and evidence checks on the public API."""

from random import Random

import pytest

from probefork import Episode, Handoff, Oracle, Table, generate
from probefork.policies import Planner
from experiments.handoff.rules import BASE, CROSS, SEEDED, SEEDS, policies, schedule


def test_schedules():
    assert len(SEEDS) == 12 and len(CROSS) == 12
    assert len(set(policies())) == len(policies()) == 176
    assert set(BASE).isdisjoint(SEEDED)
    assert schedule("ELX", 4) == "ELLX"
    assert schedule("EEX", 4) == "EEEX"
    assert schedule("EED", 4) == "EEDX"
    assert schedule("ELD", 4) == "ELDX"
    assert schedule("ELD", 3) == schedule("EED", 3) == "EDX"
    for bad in (2, True, 4.0, 5):
        with pytest.raises(ValueError):
            schedule("ELX", bad)
    with pytest.raises(ValueError):
        schedule("ALX", 4)


def test_optimal_suffix_includes_nonuniform_class_masses():
    rng = Random(7443)
    for n in (3, 6, 11, 16, 19):
        for _ in range(10):
            table = Table(n, tuple(rng.randrange(1 << n) for _ in range(4)))
            actor = Handoff(table, 4, suffix=2)
            ref = Oracle(table)
            for live in {table.full, *table.columns, *table.blocks} - {0}:
                for h in (1, 2):
                    j = actor.choose(live, h)
                    if live in table.blocks:
                        assert j is None
                    else:
                        assert ref.q(h, live)[j].solved == ref.value(h, live).solved
    # Three classes. Last test 0 isolates a small class, test 1 isolates the large one.
    assert Handoff(Table(7, (1, 60)), 1).choose(127, 1) == 1


def test_middle_receives_only_designated_steps():
    table = Table(16, (0xAAAA, 0xCCCC, 0xF0F0, 0xFF00))
    called = []

    def middle(live, remaining):
        called.append((live, remaining))
        return table.splitters(live)[-1]

    for suffix in (1, 2):
        called.clear()
        actor = Handoff(table, 4, middle, suffix=suffix)
        live = table.full
        for h in reversed(range(1, 5)):
            j = actor.choose(live, h)
            assert j in table.splitters(live)
            live &= table.columns[j]
        assert [h for _, h in called] == list(range(3, suffix, -1))
        assert live.bit_count() == 1
    with pytest.raises(ValueError):
        Handoff(table, 4, lambda live, h: True).choose(255, 2)
    with pytest.raises(ValueError):
        Handoff(Table(4, (3,)), 2).choose(1, 1)
    with pytest.raises(ValueError):
        Handoff(table, 3, suffix=3)
    with pytest.raises(ValueError):
        Handoff(table, False)


def test_portable_rollout_from_observations():
    panel = generate(211, domain="optics", n=16, m=6).left
    table = panel.compile()
    with pytest.raises(ValueError):
        Handoff(table, 4)(Episode(panel, 0, 3).observe())
    for row in range(table.n):
        actor = Handoff(table, 3, suffix=2)
        episode = Episode(panel, row, 3)
        ref = Planner(table, "hybrid-two", 3)
        while True:
            obs = episode.observe()
            move = actor(obs)
            assert ref(obs) == move
            if type(move) is not int:
                assert episode.submit(move).valid
                break
            episode.measure(move)
