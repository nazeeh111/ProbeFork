"""Cross-check three-coordinate terminal decisions on concrete public menus."""

from itertools import combinations
from random import Random

import pytest

from probefork import (
    Episode,
    Oracle,
    Rollout,
    Table,
    TwoStep,
    named_pair,
    short_rank,
)
from tools.twoleft.__main__ import CASES, api, certificate


def table(words, width):
    return Table(
        len(words),
        tuple(sum(((w >> k) & 1) << j for j, w in enumerate(words)) for k in range(width)),
    )


def test_upper_bound_all_nonempty_three_bit_supports():
    for count in range(1, 9):
        for words in combinations(range(8), count):
            t = table(words, 3)
            oracle = Oracle(t)
            actor = TwoStep(t)
            for h in (1, 2):
                j = actor.choose(t.full, h)
                if count == 1:
                    assert j is None
                else:
                    assert oracle.q(h)[j].solved == oracle.value(h).solved
            assert actor.choose(t.full, 0) is None


def test_terminal_guarantee_after_measurement_and_exact_simulation():
    rng = Random(249)
    for d in (5, 7, 11):
        for n in (7, 13, 21):
            for _ in range(3):
                t = table(rng.sample(range(1 << d), n), d)
                oracle = Oracle(t)
                actor = TwoStep(t)
                for c in t.columns:
                    for mask in (c, t.full ^ c):
                        if mask.bit_count() > 1:
                            j = actor.choose(mask, 2)
                            assert oracle.q(2, mask)[j].solved == oracle.value(2, mask).solved
                expected = oracle.q(3)
                estimates = Rollout(t, actor.choose).estimates(t.full, 3)
                assert estimates == {j: expected[j].solved for j in t.splitters(t.full)}


def test_separate_observation_set_necessary():
    samples = [certificate(*case) for case in CASES]
    api(samples)
    assert len(samples) == 3
    assert all(set(a["distinct"]).isdisjoint(b["distinct"]) for a, b in combinations(samples, 2))


def test_run_physical_and_certificate():
    panel = named_pair(17, n=30, domain="optics").left
    t = panel.compile()
    policy = TwoStep(t)
    planner = Rollout(t, policy.choose)
    assert max(planner.estimates(t.full, 3).values()) == Oracle(t).value(3).solved
    episode = Episode(panel, row=15, budget=2)
    obs = episode.observe()
    while type(move := policy(obs)) is int:
        obs = episode.measure(move)
    assert episode.submit(move).valid


def test_preconditions():
    with pytest.raises(ValueError, match="distinct"):
        TwoStep(Table(3, (3,)))
    t = table([0, 1, 2, 3], 2)
    rule = TwoStep(t)
    for bad in (-1, 3, 1.0, True):
        with pytest.raises(ValueError):
            rule.choose(t.full, bad)
        with pytest.raises(ValueError):
            short_rank(bad, 0.5, 1, 1)
    for live in (0, True, 16, -1):
        with pytest.raises(ValueError):
            rule.choose(live, 2)
