"""Regression probes on the released data, alternative partners and decision thresholds."""

from __future__ import annotations

import unittest
from fractions import Fraction

import numpy as np

from tools.strictcheck import population
from tools.strictcheck.tables import interval

from . import deploy, fit, report, streams


class AssignmentTests(unittest.TestCase):
    def test_all_offsets(self):
        rows = streams.rotations(np.arange(1, 48))
        for d, row in enumerate(rows, 1):
            for i in range(48):
                a, b = 2 * i, 2 * ((i + d) % 48) + 1
                self.assertEqual(row[a], b)
                self.assertEqual(row[b], a)
        for bad in (-1, 0, 48):
            with self.assertRaises(ValueError):
                streams.rotations(np.asarray([bad]))

    def test_wrong_partner_never_accepted(self):
        seed = streams.SEEDS[0]
        build, data, words, bank = fit.inputs()
        folder = streams.FOLDER
        path = folder / "draws" / f"{seed}.npz"
        draws, shift = streams.regenerate(path, seed, data["weights"], 384)
        arrays, public, hashes = streams.exposure(data, words, draws)
        key = folder / "weights" / f"rotated-{seed}"
        obs, logs, _, _ = fit.read(key, seed, "rotated", 384, build, bank)
        fit.evidence("rotated", obs, logs, public, arrays, hashes, shift)
        with self.assertRaisesRegex(ValueError, "wrong rotated credit"):
            fit.evidence("rotated", obs, logs, public, arrays, hashes, 48 - shift)
        with self.assertRaisesRegex(ValueError, "wrong paired credit"):
            fit.evidence("paired", obs, logs, public, arrays, hashes, shift)


class DeploymentTests(unittest.TestCase):
    def test_wrong_ties_and_outcomes(self):
        folder = streams.FOLDER
        n = 12
        graph, events, ties = deploy.read(folder, n, population.inputs())
        with np.load(folder / "deploy/logits.npz", allow_pickle=False) as src:
            keys = {r.tobytes(): i for i, r in enumerate(src["bank"])}
            logits = src["logits"]
        levels = deploy.geometry(n, graph, keys, {})

        def selected():
            return list(deploy.evaluate(levels, graph, events, ties, logits, 2, 5))

        self.assertEqual(len(selected()), 3)
        ties[3, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "wrong top set"):
            selected()
        ties[3, 0] ^= 1
        events[4, 0, 0, 3] ^= 1
        with self.assertRaisesRegex(ValueError, "decision differs"):
            selected()


class Decisions(unittest.TestCase):
    def test_gate_boundaries(self):
        for lower, second, outcome, both in (
            (0.00, 0.01, False, False),
            (0.01, 0.00, True, False),
            (0.01, -0.01, True, False),
            (0.01, 0.01, True, True),
        ):
            rows = [{"b": "together", "lo": lower}, {"b": "rotated", "lo": second}]
            result = report.verdict(rows)
            self.assertIs(result["positive_vs_conventional"], outcome)
            self.assertIs(result["positive_vs_both_controls"], both)

    def test_paired_quantiles(self):
        n = len(streams.SEEDS)
        freq = report.multiplicities(n)
        values = [Fraction(i - 32, 1000) for i in range(n)]
        draws = np.random.default_rng(147523).integers(n, size=(50000, n))
        samples = np.asarray(values, dtype=float)[draws].mean(axis=1)
        self.assertTrue(
            np.allclose(
                np.asarray(interval(freq, values, report.TAIL), dtype=float),
                np.quantile(samples, [0.0125, 0.9875]),
                atol=1e-14,
                rtol=0,
            )
        )


if __name__ == "__main__":
    unittest.main()
