"""Direct expansion of the secondary design on small, deliberately imbalanced panels."""

import unittest

import numpy as np

from .crossed import multiplicities
from .frequencies import class_weights, score
from .records import Reports
from .scores import GRID


def batch(rng, n):
    shape = (4, 2, n, 64)
    logits = rng.normal(size=shape + (3,))
    truth = (logits + rng.normal(size=logits.shape)).argmax(axis=-1)
    # Omitting system 0 removes support for unresolved on the first stratum under Smol.
    truth[0, :, 0, :16] = np.arange(16) % 3
    truth[0, :, 1:, :16] = np.arange(16) % 2
    truth[3, ...] = 2  # A fourth policy in the target mix would destroy common support.
    return Reports(
        logits,
        truth,
        np.ones(shape, np.int8),
        np.ones(shape, bool),
        truth == logits.argmax(axis=-1),
    )


def brute(source, target, s, fit, test):
    y = source.truth[:3, s][:, fit].reshape(3, -1, 4, 16)
    z = source.logits[:3, s][:, fit].reshape(3, -1, 4, 16, 3)
    p = np.exp(z[..., None] / GRID)
    p /= p.sum(axis=-2, keepdims=True)
    losses = -np.log((p * np.eye(3)[y][..., None]).sum(axis=-2))
    plain = losses.mean(axis=(1, 2, 3))
    standardized = np.zeros_like(plain)
    for k in range(4):
        labels = y[:, :, k, :]
        freq = np.array([np.bincount(t.ravel(), minlength=3) / t.size for t in labels])
        weight = freq.mean(axis=0)
        weight[(freq == 0).any(axis=0)] = 0
        weight /= weight.sum()
        for v in np.flatnonzero(weight):
            for policy in range(3):
                sample = losses[policy, :, k, :][labels[policy] == v]
                standardized[policy] += weight[v] * sample.mean(axis=0) / 4
    chosen = np.column_stack([plain.argmin(axis=1), standardized.argmin(axis=1)])
    z = target.logits[0, s, test]
    y = target.truth[0, s, test]
    prob = np.exp(z[..., None, None] / GRID[chosen])
    prob /= prob.sum(axis=2, keepdims=True)
    brier = ((prob - np.eye(3)[y][..., None, None]) ** 2).sum(axis=2).mean(axis=(0, 1))
    return chosen, brier


class FrequencyTests(unittest.TestCase):
    def test_unequal_support(self):
        counts = np.array([[[9, 3, 4], [8, 8, 0], [3, 5, 8]]])[:, :, None]
        common, factors, dropped = class_weights(counts)
        np.testing.assert_allclose(common[0, 0], [5 / 9, 4 / 9, 0])
        np.testing.assert_array_equal(dropped[0, 0], [False, False, True])
        np.testing.assert_allclose(factors[0, 0, 0], [5 / 324, 1 / 27, 0])
        with self.assertRaisesRegex(ValueError, "no common support"):
            class_weights(np.eye(3)[None, :, None, :])

    def test_repeated_samples(self):
        rng = np.random.default_rng(741)
        source, target = batch(rng, 3), batch(rng, 4)
        target.logits[0, 0, 0, :3] = 32 * np.eye(3)
        target.truth[0, 0, 0, :3] = [2, 1, 0]
        target.accepted[0, 0, 0, :3] = [False, True, False]
        seed = np.array([[0, 0], [1, 0], [1, 1]])
        fit = np.array([[2, 2, 1], [2, 0, 0], [1, 0, 1]])
        test = np.array([[3, 2, 0, 1], [0, 0, 0, 3], [2, 2, 0, 0]])
        # Repeat the triplet across a 1,024-row block boundary.
        axes = [multiplicities(np.tile(matrix, (342, 1))) for matrix in (seed, fit, fit, test)]
        summary, output = score(source, target, [101, 113], axes)
        for field in ("choices", "brier", "change", "dropped"):
            np.testing.assert_allclose(output[field][:3], output[field][-3:], atol=2e-14, rtol=0)
        self.assertTrue(output["dropped"][0, :, 0, 2].all())
        self.assertFalse(output["dropped"][1:3, :, 0, 2].any())
        for i, readers in enumerate(seed):
            risks = []
            for s in readers:
                guessed, brier = brute(source, target, s, fit[i], test[i])
                np.testing.assert_array_equal(guessed, output["choices"][i, s])
                risks.append(brier)
            expected = np.mean(risks, axis=0)
            np.testing.assert_allclose(expected, output["brier"][i], atol=2e-14, rtol=0)
            delta = expected[1, 1] - expected[2, 1] - expected[1, 0] + expected[2, 0]
            self.assertAlmostEqual(delta, output["change"][i])
        self.assertGreater(np.abs(output["change"]).max(), 1e-5)
        fixed = summary["metrics"]["fixed_2"][-1]
        prob = np.exp(target.logits[0] / 2)
        prob /= prob.sum(axis=-1, keepdims=True)
        expected = ((prob - np.eye(3)[target.truth[0]]) ** 2).sum(axis=-1).mean()
        self.assertAlmostEqual(fixed["brier"], expected)
        self.assertEqual(fixed["counts"]["confident"], int((prob.max(axis=-1) >= 0.95).sum()))
        self.assertEqual(fixed["counts"]["confident_errors"], 2)
        self.assertEqual(fixed["counts"]["confident_unsupported_verdict"], 1)
        self.assertEqual(fixed["counts"]["confident_missed_positive"], 1)
