"""Forecast disclosure versus adaptive raw measurements."""

from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

from probefork import (
    FeedbackEpisode, FeedbackOracle, ForecastInstrument, Oracle, Table, feedback_action,
    feedback_value,
)
from probefork.feedback import VIEWS


@pytest.mark.parametrize("guarded", (True, False))
def test_all_partial_responses_and_counterfactuals(guarded):
    pair = [ForecastInstrument(3, a, guarded) for a in ("left", "right")]
    for device in pair + [ForecastInstrument(3, "base", guarded)]:
        names = sorted(
            (x for x in range(2 << device.e) if device.contains(x)),
            key=lambda x: (x & ((1 << device.e) - 1), x >> device.e),
        )
        assert names == [device.unrank(i) for i in range(device.n)]
        words = [device.word(x) for x in names]
        assert len(set(words)) == device.n if device.arm != "base" else len(set(words)) < device.n
        for vec in product([-1, 0, 1], repeat=device.m):
            hist = tuple((j, v) for j, v in enumerate(vec) if v != -1)
            mask = sum(1 << j for j, _ in hist)
            bits = sum(x << j for j, x in hist)
            rows = [n for n, w in zip(names, words, strict=True) if w & mask == bits]
            assert device.count(hist) == len(rows)
            if rows:
                assert device.unrank(len(rows) - 1, hist) == rows[-1]
                assert device.verify(hist, device.prove(hist), budget=device.m)
        if device.arm == "base":
            continue
        assert device.explicit().n == device.n

    a, b = pair
    for mask in range(1 << a.m):
        vals = [[m.word(m.unrank(i)) & mask for i in range(m.n)] for m in pair]
        hist = [Counter(z) for z in vals]
        if mask.bit_count() <= a.order:
            assert hist[0] == hist[1]
        assert sorted(hist[0].values()) == sorted(hist[1].values())
        assert all((hist[0][x] == 1) == (hist[1][y] == 1)
                   for x, y in zip(*vals, strict=True))


@pytest.mark.parametrize("guarded", (True, False))
def test_exact_finite_policies_on_every_truth(guarded):
    for k in (3, 4):
        a, b = [ForecastInstrument(k, s, guarded) for s in ("left", "right")]
        n = a.n
        ref = FeedbackOracle(a.explicit(), b.explicit())
        both = Oracle(a.explicit()).value(k + 1) + Oracle(b.explicit()).value(k + 1)
        assert both == ref.value(k + 1, "known")
        for view in VIEWS:
            success = spent = 0
            for m in (a, b):
                for i in range(n):
                    episode = FeedbackEpisode(m, m.unrank(i), view=view)
                    while True:
                        obs = episode.observe()
                        assert (obs.arm is None) == (view != "known")
                        assert bool(obs.counts) == (view == "counts")
                        outcome = episode.step(feedback_action(obs))
                        if outcome is not None:
                            break
                    proof, grade = outcome
                    assert grade.valid and m.verify(episode.observe().history, proof, budget=k + 1)
                    success += grade.reward
                    spent += grade.spent
                    with pytest.raises(RuntimeError):
                        episode.step(None)
            v = feedback_value(k, view, guarded=guarded)
            assert v == ref.value(k + 1, view)
            assert (success, spent) == (v.solved, -v.neg_cost)
            if not guarded:
                assert success == (n if view == "raw" else 2*n)


def test_before_the_last_choice_neither_resolution_nor_counts_disclose_more():
    # The same measured e can stand for opposite p values.
    a, b = ForecastInstrument(4, guarded=False), ForecastInstrument(4, "right", False)
    episodes = [FeedbackEpisode(x, name, view="counts", grating=True)
                for x, name in ((a, 0), (b, 1 << a.e))]
    for j in (0, 1, 2, a.e):
        assert episodes[0].observe() == episodes[1].observe()
        assert [e.step(j) for e in episodes] == [None, None]
    left, right = (ep.observe() for ep in episodes)
    assert left.history == right.history and left.counts != right.counts
    assert left.counts == ((3, 1, 1), (4, 2, 0))
    assert right.counts == ((3, 2, 0), (4, 1, 1))
    assert [ep.step(feedback_action(ep.observe()))[1].reward for ep in episodes] == [1, 1]
    # A singleton cannot feed an early-stop signal into a raw controller.
    ep = FeedbackEpisode(a, 1 << 3)
    for j in (3, 0, 1, 2):
        assert ep.step(j) is None
    assert a.count(ep.observe().history) == 1
    assert ep.step(None)[1].reward == 1


def test_information_does_not_erase_measurement_cost_or_illegal_inputs():
    # Same dimensions, but the two hidden arms can already be distinguished
    # by the initial counts. The full observation must be consumed first.
    a, b = Table(4, (3, 5, 0)), Table(4, (3, 0, 5))
    plan = FeedbackOracle(a, b)
    assert plan.value(2, "known") == plan.value(2, "counts")
    assert plan.value(2, "counts").solved == 8 > plan.value(2).solved
    with pytest.raises(ValueError):
        plan.choose(2, view="counts")
    assert plan.choose(2, view="counts", arms=(False, True)) in (0, 2)
    with pytest.raises(ValueError):
        plan.choose(1, history=((2, 1),), arms=(True, False))
    with pytest.raises(ValueError):
        FeedbackOracle(a, Table(4, (0, 1, 2)))
    with pytest.raises(ValueError):
        ForecastInstrument(34).explicit()
    with pytest.raises(ValueError):
        ForecastInstrument(4, guarded=1)
    episode = FeedbackEpisode(ForecastInstrument(4), 0)
    with pytest.raises(ValueError):
        feedback_action(replace(episode.observe(), arm="left"))


def test_closed_counts_and_high_order_optical_replay():
    k = 34
    size = (1 << (k + 1)) + 8
    for view in VIEWS:
        instrument = ForecastInstrument(k, "right")
        assert instrument.n == size
        assert feedback_value(k, view).solved == (size + 8 if view == "raw" else 2 * size - 22)
        ep = FeedbackEpisode(instrument, instrument.sample(117), view=view, grating=True)
        while (out := ep.step(feedback_action(ep.observe()))) is None:
            pass
        assert out[1].valid and out[1].spent <= k + 1
        assert instrument.verify(ep.observe().history, out[0], budget=k + 1)
