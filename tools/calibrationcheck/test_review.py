"""Small distinguishing cases for the independent audit and the observation contract."""

from fractions import Fraction
from unittest import TestCase

from probefork import CalibrationEpisode, Implicit
from tools.highstarts.construction import rows

from .direct import adaptive, candidates, feedback, fixed_batches, precommit
from .formula import binary_error, channels, encode, one_gain
from .inform import experiments, verify_signal, witnesses


class ReviewTests(TestCase):
    def test_three_control_classes(self):
        a, b = candidates(3)
        raw = adaptive(a, b, 7, 5)
        plans = fixed_batches(a, b, 7, 5)
        batch = feedback(plans, 54)
        prior = (1, 1)
        self.assertEqual(raw(1, prior), batch(1, prior))
        self.assertEqual(raw(1, prior), Fraction(23, 54))
        self.assertEqual(raw(2, prior) * 54**2, 1083)
        self.assertEqual(batch(2, prior) * 54**2, 1102)
        self.assertEqual(precommit(plans, 54, prior) * 54**2, 1105)
        self.assertEqual(raw(1, (2, 3)), Fraction(97, 270))
        self.assertEqual(batch(1, (2, 3)), Fraction(10, 27))
        self.assertEqual(batch(2, (2, 3)), batch(2, (4, 6)))

    def test_damaged_signal(self):
        a, b = candidates(3)
        self.assertEqual(verify_signal(a, b, 3), 32)
        self.assertEqual(witnesses(a, b, 3), 12)
        x, y = min(a - b), min(b - a)
        # Swapping the ownership of two exclusive words preserves total variation.
        with self.assertRaisesRegex(ValueError, "alternating sign"):
            verify_signal(a ^ {x, y}, b ^ {x, y}, 3)

    def test_threshold_for_fixed_flag(self):
        a, b = candidates(7)
        best, fixed = experiments(a, b, 7, 9)
        for weights, optimal in (((7, 5), {0}), ((9, 5), {0, 1}), ((10, 5), {1})):
            errors = [feedback((z,), len(a))(1, weights) for z in fixed]
            self.assertEqual({i for i, x in enumerate(errors) if x == min(errors)}, optimal)
            raw = feedback((best,), len(a))(1, weights)
            self.assertEqual(min(errors) - raw, one_gain(7, 1, weights))

    def test_two_flags(self):
        for k in (7, 18):
            best, fixed = channels(k, 2)
            for tail in (best, *fixed):
                channel = encode(k, tail)
                n = sum(x * c for (x, _), c in channel)
                self.assertEqual(
                    feedback((channel,), n)(5, (13, 3)), binary_error(k, 5, tail[0], (13, 3))
                )

    def test_same_readings_despite_unequal_resolution(self):
        data = dict(rows(3))
        inverse = {w: name for name, w in data.items()}
        instruments = [Implicit(3, side) for side in ("left", "right")]
        different = 0
        for word in data.keys() & inverse.keys():
            sessions = [
                CalibrationEpisode(d, (name, name), 7)
                for d, name in zip(instruments, (word, inverse[word]), strict=True)
            ]
            for j in (3, 4, 5, 6, 0, 1, 2):
                for run in sessions:
                    self.assertIsNone(run.step(j))
                left, right = [run.observe() for run in sessions]
                self.assertEqual(left, right)
                self.assertEqual(left.target, j == 2)
                if j == 6:
                    h = left.histories[0]
                    singleton = [d.count(h) == 1 for d in instruments]
                    different += singleton[0] != singleton[1]
        self.assertGreater(different, 0)
