"""Implicit live sets, replayable reports, and two common optimal strategies."""

from dataclasses import replace
from itertools import product
from random import Random

import pytest

from probefork import (
    Implicit,
    ImplicitEpisode,
    ImplicitObservation,
    ImplicitReport,
    Oracle,
    Table,
    optimal_start_policy,
    shared_start,
    start_counts,
)
from probefork.implicit import explicit_starts
from probefork.realize import construction, realize
from tools.highstarts.construction import rows
from tools.optical_replay import replay


def assignments(m):
    for states in product((-1, 0, 1), repeat=m):
        yield tuple((j, t) for j, t in enumerate(states) if t >= 0)


def play(k, arm, name, opening, physical=False):
    model = Implicit(k, arm)
    episode = ImplicitEpisode(model, name, grating=physical)
    obs = episode.observe()
    while (j := shared_start(k, obs.history, opening=opening)) is not None:
        assert j in obs.available
        obs = episode.measure(j)
        assert obs.history[-1] == (j, model.read(name, j))
    report = model.prove(obs.history)
    score = episode.submit(report)
    assert score.valid and not score.unjustified
    return score.reward, obs.history


@pytest.mark.parametrize("arm", ["left", "right", "base"])
def test_all_seed_transcripts_and_opposite_names(arm):
    device = Implicit(3, arm)
    table = list(rows(3))
    matrix = {a: a if arm == "left" else b if arm == "right" else a & 63 for a, b in table}
    assert list(matrix) == [device.unrank(i) for i in range(54)]
    for h in assignments(device.m):
        live = [i for i, row in matrix.items() if all(row >> j & 1 == bit for j, bit in h)]
        assert device.count(iter(h)) == len(live)
        if not live:
            with pytest.raises(ValueError):
                device.prove(h)
            continue
        if len(h) <= 1 or len(live) <= 2:
            assert [device.unrank(i, h) for i in range(len(live))] == live
            r = device.prove(iter(h))
            assert r.size == len(live) and device.verify(iter(h), r, budget=len(h))
            assert set(r.witnesses) <= set(live)
            assert not device.verify(h, replace(r, size=r.size + 1), budget=len(h))


@pytest.mark.parametrize("k", [3, 4, 5, 6, 9, 18, 25, 40])
def test_sample_and_projection(k):
    a, b, c = (Implicit(k, arm) for arm in ("left", "right", "base"))
    n = start_counts(k)["rows"]
    assert n == a.count() == b.count() == c.count()
    assert a.branches() == b.branches()
    assert a.sample(737) == b.sample(737) == c.sample(737)
    for rank in (0, n // 2, n - 1, Random(k).randrange(n)):
        name = a.unrank(rank)
        assert b.unrank(rank) == c.unrank(rank) == name
        assert a.contains(name) and b.contains(name) and c.contains(name)
        for dev in (a, b, c):
            perm = Random(k).sample(range(dev.m), dev.m)
            h = tuple((j, dev.read(name, j)) for j in perm)
            assert name in dev.prove(h).witnesses
            assert dev.count(h) in ((1, 2) if dev == c else (1,))
            d = dev.count(h[:k])
            for cut in dev.branches(h[:k]).values():
                assert d == sum(cut)
            if dev != c:
                assert a.count(h[:k]) == b.count(h[:k])


def test_base_certificate_and_forged_names():
    base = Implicit(18, "base")
    history = tuple((j, base.read(65, j)) for j in range(base.m))
    r = base.prove(history)
    assert r == ImplicitReport("ambiguous", (1 << 21) - 1, 65, 2, (65, 65 + (1 << 21)))
    assert base.verify(history, r, budget=base.m)
    forged = [
        replace(r, witnesses=(65, 65)),
        replace(r, witnesses=(65,)),
        replace(r, bits=0),
        replace(r, mask=0),
        replace(r, separator=0),
        replace(r, size=True),
        replace(r, witnesses=(False, 65)),
        replace(r, verdict="identified", witnesses=(65,), size=1),
        object(),
    ]
    assert all(not base.verify(history, f, budget=base.m) for f in forged)
    assert not base.verify(history, r, budget=base.m - 1)
    assert not Implicit(18).verify(history, r, budget=base.m)
    un = base.prove()
    assert un.verdict == "unresolved" and base.verify((), un, budget=0)
    for bad in (-1, False, base.m, None):
        assert not base.verify((), replace(un, separator=bad), budget=1)
    assert not base.verify((), replace(un, witnesses=r.witnesses), budget=2)


def test_no_lucky_reward_and_one_submission():
    model = Implicit(18)
    ep = ImplicitEpisode(model, 65)
    obs = ep.observe()
    object.__setattr__(obs.instrument, "arm", "right")
    assert ep.observe().instrument == model
    with pytest.raises(ValueError):
        ep.measure(True)
    ep.measure(3)
    with pytest.raises(ValueError):
        ep.measure(3)
    result = ep.submit(ImplicitReport("identified", 8, 0, 1, (65,)))
    assert result.unjustified and result.reward == -1 and result.spent == 1
    with pytest.raises(RuntimeError):
        ep.measure(0)
    with pytest.raises(RuntimeError):
        ep.submit(model.prove(()))


@pytest.mark.parametrize("k", [3, 4, 5])
def test_at_most_one_joint_loss(k):
    t = construction("high-starts", order=k)
    assert t == explicit_starts(k)
    cfg = start_counts(k)
    for arm, slot in [("left", -3), ("right", -2)]:
        device = Implicit(k, arm)
        test = Table(t.n, (*t.columns[:-3], t.columns[slot]))
        q = Oracle(test)
        assert q.fixed(k + 1)[0] == 2 and q.value(k + 1).solved == cfg[arm]
        for opening in ("left", "right"):
            total = sum(play(k, arm, device.unrank(i), opening)[0] for i in range(t.n))
            assert total == cfg[arm] - (arm != opening)


def test_large_order_real_optical_readings():
    for side in ("left", "right"):
        device = Implicit(18, side)
        bits = tuple(replay(device.specimen(65).as_dict())[0])
        assert bits == tuple(device.read(65, j) for j in range(device.m))
        good = play(18, side, 65, side, True)
        assert good[0] == 1 and len(good[1]) == 19
        assert good == play(18, side, 65, side)
    for device in ("circuit", "aperture", "grating"):
        family = realize(construction("high-starts"), device)
        assert family.left.compile().n == 54
        assert family.right.compile().n == 54


def test_invalid_state_and_malformed_histories():
    device = Implicit(3)
    for k in (2, 3.0, True):
        with pytest.raises(ValueError):
            Implicit(k)
    with pytest.raises(ValueError):
        Implicit(3, "up")
    for bad in (True, -1, 54):
        with pytest.raises(ValueError):
            device.unrank(bad)
    with pytest.raises(ValueError):
        ImplicitEpisode(device, 0)
    for h in [((0, False),), ((0, 0), (0, 1)), ((7, 1),), {0: 1}, (b"01",), ({0: 1, 1: 1},)]:
        with pytest.raises(ValueError):
            device.count(h)
        assert not device.verify(h, device.prove(), budget=4)
    for h in [((6, 1),), ()]:
        assert not device.verify(h, device.prove(), budget=False)
    with pytest.raises(ValueError):
        optimal_start_policy(ImplicitObservation(Implicit(4, "base"), (), 5))
    with pytest.raises(ValueError):
        optimal_start_policy(ImplicitObservation(device, (), 2))
    with pytest.raises(ValueError):
        shared_start(3, ((0, 0),), opening="left")
    with pytest.raises(ValueError):
        shared_start(3, opening="base")
    with pytest.raises(ValueError):
        explicit_starts(16)
