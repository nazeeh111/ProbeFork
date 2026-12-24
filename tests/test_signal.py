"""Exercise final-bit channels, exact rational changes of policy and endpoint costs."""

from fractions import Fraction
from dataclasses import replace

import pytest

from probefork import (
    ForecastInstrument, Signal, SignalEpisode, SignalOracle, SignalValue, Table,
    feedback_value, signal_action, signal_curve, signal_value,
)
from probefork.realize import seed
from probefork.signal import envelope

F = Fraction


def test_exact_envelopes_even_across_a_point_tie():
    seq = envelope([(2, 1), (1, 1), (0, 5), (1, 3)])
    assert [(r.start, r.stop, r.raw, r.gain) for r in seq] == [
        (0, F(1, 2), 2, 1), (F(1, 2), 1, 0, 5),
    ]
    for k in (3, 4, 5, 6, 7, 35, 93):
        n = (1 << (k + 1)) + 8
        curve = signal_curve(k)
        if k >= 5:
            assert [(s.raw, s.gain) for s in curve] == [
                (n+8, n-56), (n+6, n-44), (n+2, n-28), (n, n-22)
            ]
            assert [s.start for s in curve] == [0, F(1, 6), F(1, 4), F(1, 3)]
        assert curve[0].raw == feedback_value(k).solved
        assert curve[-1].raw + curve[-1].gain == feedback_value(k, "counts").solved
        pure = signal_curve(k, guarded=False)
        assert len(pure) == 1 and pure[0].raw == pure[0].gain == n - 8


@pytest.mark.parametrize("k", (3, 4, 5))
def test_signal_price_and_eligibility(k):
    curve = signal_curve(k)
    vals = {s.start for s in curve} | {1, F(1, 2)}
    for strength in vals:
        flip, erasure = (signal_value(k, Signal(strength, ch)) for ch in ("flip", "erase"))
        assert flip.solved == erasure.solved == max(s.raw + strength*s.gain for s in curve)
        assert erasure.purchases <= flip.purchases
        if strength in (0, 1):
            ref = feedback_value(k, "counts" if strength else "raw")
            assert flip == erasure == SignalValue(ref.solved, -ref.neg_cost)


@pytest.mark.parametrize("label", ("ratio", "different-starts"))
def test_channels_of_equal_total_variation_have_different_minimum_charges(label):
    oracle = SignalOracle(*seed(label), 3)
    optimum = 3 if label == "ratio" else 6
    before, after, slope = ((112, 105, 7) if label == "ratio" else (228, 188, 17))
    for q in (0, F(1, 4), F(1, 2), F(999, 1000), 1):
        assert oracle.value(Signal(q, "flip")) == SignalValue(optimum, after if q==1 else before)
        assert oracle.value(Signal(q, "erase")) == SignalValue(
            optimum, after if q==1 else before - slope*q,
        )


def test_unmatched_laws_and_bad_observations():
    with pytest.raises(ValueError):
        SignalOracle(Table(3, (1, 2)), Table(3, (1, 5)), 2)
    for args in ((1, "difference"), (0.5,), (True,), (F(-1, 2),), (2,)):
        with pytest.raises(ValueError):
            Signal(*args)
    meter = ForecastInstrument(3, "right", guarded=False)
    # The public name uses the left bit. On this right-arm specimen
    # the detector reads zero, so the public question concerns test x.
    ep = SignalEpisode(meter, 1 << meter.e, signal=Signal(1), grating=True)
    for j in (0, 1, meter.e):
        assert ep.step(j) is None
    obs = ep.observe()
    assert obs.history[-1] == (meter.e, 0)
    assert obs == ep.observe() and obs.question == 2 and obs.answer == 0
    assert signal_action(obs) == 3
    lost = replace(obs, signal=Signal(0, "erase"), answer=None)
    assert signal_action(lost) in (2, 3)
    for received in (0, 1):
        with pytest.raises(ValueError, match="always erases"):
            signal_action(replace(lost, answer=received))
    with pytest.raises(ValueError):
        signal_action(replace(obs, question=0))
    with pytest.raises(ValueError):
        signal_action(replace(obs, answer=None))
    proof, result = ep.step(3)
    assert result.reward == 1 and meter.verify(ep.observe().history, proof, budget=4)
    with pytest.raises(RuntimeError):
        ep.step(None)


def test_identical_question_does_not_disclose_the_arm_on_a_fixed_path():
    for seed_value in (2, 4, 7):
        answers = []
        for arm, high in (("left", 0), ("right", 1)):
            model = ForecastInstrument(3, arm, False)
            spec = Signal(F(2, 3), "erase")
            ep = SignalEpisode(model, high << model.e, signal=spec, seed=seed_value)
            for j in (0, 1, model.e):
                assert ep.observe().answer is None
                ep.step(j)
            exposed = ep.observe()
            assert exposed.question == 2
            assert exposed.history == ((0, 0), (1, 0), (4, 0))
            assert exposed == ep.observe()  # no re-query
            answers.append(exposed.answer)
        assert answers in ([None, None], [1, 0])


def test_high_order_conditional_measurements_are_real():
    meter = ForecastInstrument(17, "right")
    for ch in ("erase", "flip"):
        ep = SignalEpisode(meter, meter.sample(4), signal=Signal(F(3, 8), ch),
                           seed=7, grating=True)
        asked = False
        while True:
            obs = ep.observe()
            if obs.question is not None:
                assert obs.remaining == 1
                asked = True
            done = ep.step(signal_action(obs))
            if done:
                break
        proof, grade = done
        assert asked and grade.valid
        assert meter.verify(ep.observe().history, proof, budget=18)


def test_no_signal_before_final_purchase_even_during_long_prefix():
    ep = SignalEpisode(ForecastInstrument(7), 0, signal=Signal(), seed=92)
    start = ep.observe()
    assert signal_action(start) == 5
    for q, ans in ((None, 1), (0, None), (0, 0), (False, False)):
        with pytest.raises(ValueError, match="only at the final"):
            signal_action(replace(start, question=q, answer=ans))
    with pytest.raises(ValueError):
        SignalEpisode(ForecastInstrument(3, family="balance"), 0)
