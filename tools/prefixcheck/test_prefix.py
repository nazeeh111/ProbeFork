"""Small positive and negative controls for the independent transcript checker."""

import unittest
from fractions import Fraction

import numpy as np

from .projections import Projected, recompute
from .reports import endpoints, stages


class PrefixTests(unittest.TestCase):
    def setUp(self):
        # Candidate words 00, 00, 01, 10. The first two form one inseparable
        # class. Resolving that class certifies both of its rows.
        self.data = {
            "columns": np.array([[4, 8]], dtype=np.uint32),
            "cell": np.array([[3, 3, 4, 8]], dtype=np.uint32),
            "q": np.array([[4, 4, 4]]),
            "fixed": np.array([4]),
            "subset": np.array([3]),
            "traces": np.array(
                [
                    [[[-1, -1], [-1, -1], [-1, -1], [-1, -1]]],
                    [[[0, -1], [0, -1], [0, -1], [0, -1]]],
                    [[[0, 1], [0, 1], [0, -1], [0, 1]]],
                ],
                dtype=np.int8,
            ),
            "live": np.array(
                [[[15, 15, 15, 15]], [[11, 11, 4, 11]], [[3, 3, 4, 8]]], dtype=np.uint32
            ),
        }

    def test_handoff_before_and_after_stop(self):
        self.assertEqual(recompute(self.data)[:, 0].tolist(), [[4, 0, 0], [4, 4, 1], [4, 4, 4]])

    def test_already_resolved(self):
        grid = Projected(np.zeros((1, 2), dtype=np.uint32), 4, 2)
        h = grid.handoff(self.data["traces"][:1], self.data["live"][:1])
        self.assertEqual(h.tolist(), [[[4, 4, 4]]])

    def test_change_on_unobserved_truth(self):
        self.data["traces"][2, 0, 1, 1] = -1
        with self.assertRaisesRegex(ValueError, "shared history"):
            recompute(self.data)

    def test_after_stop(self):
        self.data["traces"][0, 0, :, 1] = 1
        with self.assertRaisesRegex(ValueError, "after stop"):
            recompute(self.data)

    def test_repeated_test(self):
        self.data["traces"][2, 0, [0, 1, 3], 1] = 0
        with self.assertRaisesRegex(ValueError, "nonsplitting"):
            recompute(self.data)

    def test_different_terminal_set(self):
        self.data["live"][1, 0, 0] = 3
        with self.assertRaisesRegex(ValueError, "terminal survivors"):
            recompute(self.data)

    def test_class_corruption(self):
        self.data["cell"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "response class"):
            recompute(self.data)

    def test_inferior_fixed_score(self):
        self.data["fixed"][0] = 3
        with self.assertRaisesRegex(ValueError, "fixed score"):
            recompute(self.data)

    def test_invalid_prescribed_opening(self):
        self.data["q"][0, 2] = 3
        with self.assertRaisesRegex(ValueError, "forced opening"):
            recompute(self.data)

    def test_different_paths_have_different_middle_stages(self):
        three = np.array([[[12, 10, 7, 6]]], dtype=np.uint8)
        four = np.array([[[12, 10, 9, 7, 6]]], dtype=np.uint8)
        self.assertEqual(stages(three).tolist(), [[[2, 3, 1, 6, 12]]])
        self.assertTrue(np.array_equal(stages(three), stages(four)))

    def test_exact_percentile_interpolation(self):
        empirical = np.arange(10_000)
        lo, hi = endpoints(empirical, 10_000)
        self.assertEqual(lo, Fraction(9999, 400000))
        self.assertEqual(hi, Fraction(9999 * 39, 400000))
