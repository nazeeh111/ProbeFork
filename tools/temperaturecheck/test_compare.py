"""Guards for comparing numerical, discrete and paired bootstrap evidence."""

import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .compare import TOL, Audit, compare_table, direction, keyed, limits, metric_values
from .records import reconstruct
from .scores import evaluate
from .test_replay import fixture


class ComparisonTests(unittest.TestCase):
    def test_comparison(self):
        a = Audit()
        a.compare("score", 0.0, TOL, TOL, group="scores")
        a.compare("mass", [0.0, 10.0], [0.0, 10.0 + 3 * TOL], TOL * np.array([1, 10]), group="bins")
        for changed in (np.nan, np.inf, 2 * TOL, [0.0]):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                a.compare("score", 0.0, changed, TOL, group="scores")
        with self.assertRaises(ValueError):
            a.compare("refits", [52, 53], [53, 52])
        with self.assertRaises(ValueError):
            keyed([{"seed": 1}, {"seed": 1}], "seed")

    def test_rank_limits(self):
        values = np.arange(20000)
        np.testing.assert_allclose(limits(values, 40), [499.975, 19499.025], rtol=0, atol=TOL)
        np.testing.assert_allclose(
            limits(np.column_stack([values, -values]), 160),
            [[124.99375, 19874.00625], [-19874.00625, -124.99375]],
            rtol=0,
            atol=TOL,
        )
        self.assertEqual(direction(0.0, 1e-14), "inconclusive")
        self.assertEqual(direction(-1e-14, 0.0), "inconclusive")

    def test_semantics(self):
        records = reconstruct(fixture(), 2)
        row = next(evaluate("q", records, [101, 113], {"unit": [1.0, 1.0]}))
        values = metric_values(row)
        self.assertEqual(values["unsupported"], 2)
        self.assertEqual(values["invalid_positive"], 3)
        self.assertEqual(values["confident_unsupported"], 2)
        self.assertEqual(values["confident_invalid"], 5)
        self.assertEqual(values["confident_missed"], 1)
        self.assertEqual(values["confident_refusals"], 16)

    def test_table_alignment_and_corruption(self):
        baseline = "seed,brier,trials\n113,0.4,99\n101,0.2,99\n"
        rows = [
            {"seed": "101", "trials": 99, "brier": 0.2},
            {"seed": "113", "trials": 99, "brier": 0.4},
        ]

        def verify(text):
            with patch.object(Path, "open", return_value=io.StringIO(text)):
                return compare_table(Audit(), "metrics", rows, "seed")

        self.assertEqual(verify(baseline), 2)
        for old, new in (("113", "101"), ("0.4", "nan"), ("99", "98"), ("brier", "loss")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                verify(baseline.replace(old, new, 1))
