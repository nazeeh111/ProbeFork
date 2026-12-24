"""There are two different ways an RL mask can interact with diagnosis."""

from dataclasses import replace
from itertools import product

import pytest

from probefork import (
    FeedbackEpisode, FeedbackOracle, ForecastInstrument,
    Table, feedback_action, feedback_value,
)
from probefork.feedback import VIEWS


def run(device, name, view, *, optical=False):
    trial = FeedbackEpisode(device, name, view=view, grating=optical)
    while True:
        state = trial.observe()
        assert state.family == device.family
        assert (state.arm is None) == (view != "known")
        assert (state.counts == ()) == (view != "counts")
        assert set(state.available) == set(range(device.m)) - dict(state.history).keys()
        if view == "mask":
            assert state.informative == tuple(
                j for j, (a,b) in device.branches(state.history).items() if a and b
            )
        else:
            assert not state.informative
        result = trial.step(feedback_action(state))
        if result is not None:
            proof, grade = result
            assert grade.valid and device.verify(trial.observe().history, proof, budget=device.order+1)
            assert not trial.observe().informative
            return grade.reward, grade.spent


@pytest.mark.parametrize("guarded", [True, False])
def test_every_prefix_and_every_final_reading(guarded):
    a, b = [ForecastInstrument(3, arm, guarded, "balance") for arm in ("left", "right")]
    pair = (a, b)
    tables = [m.explicit() for m in pair]
    assert a.n == b.n == 32 + 8*guarded
    for state in product((-1,0,1), repeat=a.m):
        path = tuple((j, bit) for j,bit in enumerate(state) if bit >= 0)
        counts = []
        for m, t in zip(pair, tables, strict=True):
            live = t.full
            for j, bit in path:
                live &= t.columns[j] if bit else ~t.columns[j]
            n = m.count(path)
            assert live.bit_count() == n
            counts.append(n)
            if n:
                assert m.verify(path, m.prove(path), budget=a.m)
        if len(path) <= a.order:
            assert counts[0] == counts[1]
            if counts[0]:
                masks = [
                    [j for j,p in m.branches(path).items() if min(p)] for m in pair
                ]
                assert masks[0] == masks[1]
    for view in VIEWS:
        outcomes = [run(m, m.unrank(i), view) for m in pair for i in range(m.n)]
        v = feedback_value(3, view, family="balance", guarded=guarded)
        assert (v.solved, -v.neg_cost) == tuple(map(sum, zip(*outcomes, strict=True)))
        assert v.solved == ((16 if guarded else 8) if view in ("raw", "mask")
                            else (18 if guarded else 16))


@pytest.mark.parametrize("guarded", [True, False])
def test_high_order_residual_counts_and_physics(guarded):
    k = 34
    L = 1 << (k-1)
    for view in VIEWS:
        v = feedback_value(k, view, guarded=guarded, family="balance")
        assert v.solved == (2*L+16*guarded if view in ("raw", "mask") else 4*L+2*guarded)
        for arm in ("left", "right"):
            device = ForecastInstrument(k, arm, guarded, "balance")
            samples = [device.sample(1825)]
            if guarded:
                samples.append(8 * L)
            for name in samples:
                run(device, name, view, optical=True)


def test_informative_mask_changes_without_a_change_to_legal_actions():
    for family in ("routing", "balance"):
        a, b = (ForecastInstrument(4, t, False, family) for t in ("left", "right"))
        # Same context and e=0 on both arms, opposite routing bits.
        x = FeedbackEpisode(a, a.unrank(0), view="mask")
        name = next(b.unrank(i) for i in range(b.n)
                    if not (b.word(b.unrank(i)) & (7 | (1 << b.e))))
        y = FeedbackEpisode(b, name, view="mask")
        if family == "balance":
            x = FeedbackEpisode(a, 8, view="mask")
        for j in (0, 1, 2, a.e):
            assert x.observe() == y.observe()
            assert x.step(j) is y.step(j) is None
        ox, oy = x.observe(), y.observe()
        assert ox.history == oy.history and ox.available == oy.available
        assert (ox.informative == oy.informative) == (family == "balance")
        assert not ox.counts and not oy.counts
        with pytest.raises(ValueError):
            feedback_action(replace(ox, view="raw"))


def test_repeated_signature_requires_explicit_class_objective():
    left, right = Table(6, (3, 12, 10)), Table(6, (3, 12, 5))
    with pytest.raises(ValueError):
        FeedbackOracle(left, right)
    oracle = FeedbackOracle(left, right, classes=True)
    for view in VIEWS:
        assert oracle.value(3, view).solved == 12
        assert oracle.value(0, view).solved == 0
    one = Table(6, (0, 63))
    all_tied = FeedbackOracle(one, one, classes=True)
    assert all_tied.value(0).solved == 12
    with pytest.raises(ValueError):
        FeedbackOracle(one, one, classes=1)
