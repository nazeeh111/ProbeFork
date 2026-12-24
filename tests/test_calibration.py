"""Calibration information boundaries and independent small-instrument checks."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, product

import pytest

from probefork import (
    CalibrationEpisode,
    Implicit,
    calibration_channel,
    calibration_guess,
    calibration_tests,
    calibration_value,
    optimal_calibration_policy,
    start_counts,
)


def test_exact_arm_error_and_translation():
    for k in (3, 4, 5, 7, 9, 18):
        cfg = start_counts(k)
        n = cfg["rows"]
        for b in range(k - 1, k + 5):
            expected = Fraction(n - (1 << k if b > k else 0), 2 * n)
            assert calibration_value(k, b, 1).error == expected
            assert calibration_value(k, b, 1, mode="batch").error == expected
            value = calibration_value(k, b, 2)
            assert value.error == value.regret * n
            assert value.success + value.regret == Fraction(cfg["left"] + cfg["right"], 2 * n)
            gap = calibration_value(k, b, 2, mode="batch").error - value.error
            assert (gap > 0) == (b in (k + 2, k + 3))
            if k >= 7 and gap:
                assert gap * n**2 == (6 * 2**k - 29 if b == k + 2 else 4 * 2**k - 28)
            assert calibration_value(k, b, 2, mode="forecast").error == (
                0 if b >= k else Fraction(1, 2)
            )
        assert calibration_value(k, k + 4, 3).error == Fraction(n - 2**k, n) ** 3 / 2
        assert calibration_value(k, k - 1, 0, prior=(7, 2)).error == Fraction(2, 9)
        assert calibration_value(k, k + 2, 2, prior=(1, 0)).success == Fraction(cfg["left"], n)


def test_seed_two_specimen_errors():
    assert calibration_value(3, 5, 2).error == Fraction(361, 972)
    assert calibration_value(3, 5, 2, mode="batch").error == Fraction(551, 1458)
    assert calibration_value(3, 5, 2, mode="precommitted").error == Fraction(1105, 2916)
    assert calibration_value(3, 6, 2).error == calibration_value(3, 7, 2).error


def test_calibration_forecast_is_a_separate_observation():
    for k in (3, 4, 5):
        a, b = Implicit(k, "left"), Implicit(k, "right")
        for js in combinations(range(a.m), k - 1):
            for bits in product((0, 1), repeat=len(js)):
                history = tuple(zip(js, bits))
                if a.count(history):
                    assert a.branches(history) == b.branches(history)
        for bits in product((0, 1), repeat=k):
            history = tuple(enumerate(bits, 3))
            assert a.count(history) == b.count(history) > 0
            assert a.branches(history)[a.e] != b.branches(history)[a.e]


def test_raw_experiment_on_all_names_and_paired_draws():
    k, b = 3, 5
    frequencies = []
    for arm in ("left", "right"):
        dev = Implicit(k, arm)
        transcript = Counter()
        for i in range(dev.n):
            episode = CalibrationEpisode(dev, (dev.unrank(i), dev.unrank(0)), b)
            while not (obs := episode.observe()).target:
                assert episode.step(optimal_calibration_policy(obs)) is None
            transcript[obs.histories[0]] += 1
        frequencies.append(transcript)
    a, d = frequencies
    # Each ordered pair of calibration transcripts is one possible observation.
    histories = set(a) | set(d)
    missed = 0
    for x, y in product(histories, repeat=2):
        left, right = a[x] * a[y], d[x] * d[y]
        if left + right:
            guess = calibration_guess(k, (x, y))
            assert guess == ("left" if left >= right else "right")
            missed += min(left, right)
    assert Fraction(missed, 2 * dev.n**2) == calibration_value(k, b, 2).error
    simplified = calibration_channel(k, b)
    assert sum(min(x * z, y * w) for (x, y), (z, w) in product(simplified, repeat=2)) == missed


def test_reference_run_and_defensive_inputs():
    left = Implicit(3, "left")
    for budget in (0, 3, 6):
        episode = CalibrationEpisode(left, (left.unrank(1), left.unrank(8)), budget, grating=True)
        while (result := episode.step(optimal_calibration_policy(episode.observe()))) is None:
            pass
        report, score = result
        obs = episode.observe()
        assert len(obs.histories[0]) == budget
        assert score.valid and left.verify(obs.histories[-1], report, budget=4)
        with pytest.raises(RuntimeError):
            episode.step(None)
    with pytest.raises(ValueError):
        CalibrationEpisode(Implicit(3, "base"), (0,), 1)
    with pytest.raises(ValueError):
        calibration_channel(3, 5, flags=(0, 1))
    with pytest.raises(ValueError):
        calibration_tests(3, 5, ((0, 1),))
    with pytest.raises(ValueError):
        calibration_tests(3, 1, ((3, 0), (4, 1)))
    with pytest.raises(ValueError):
        calibration_value(3, True, 3)
    with pytest.raises(ValueError):
        calibration_value(3, 0, -1)
    with pytest.raises(ValueError):
        calibration_value(3, 5, 1, prior=(0, 0))
    with pytest.raises(ValueError):
        calibration_value(3, 5, 1, mode="unknown")
    with pytest.raises(ValueError):
        calibration_guess(
            3, (tuple(enumerate([1, 1, 1, 0, 0, 0, 0])), tuple(enumerate([1, 1, 1, 0, 0, 0, 1])))
        )
