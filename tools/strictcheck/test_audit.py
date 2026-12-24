"""Focused regression checks using the released schedules and smallest graph."""

from __future__ import annotations

import unittest
from fractions import Fraction
from functools import cache

import numpy as np

from tools import check_census as census
from tools import check_contexts as checks

from . import deploy, population, records, tables
from .population import FOLDER, SEEDS


class TrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checks.load_numeric()
        data, words = population.training_population(FOLDER)
        mode = "paired"
        rng = records.schedule(FOLDER, data["weights"], SEEDS[0], 384)
        cls.draws, cls.states = records.stream(data, words, rng, mode)
        cls.obs, cls.log, *_ = records.read(FOLDER, SEEDS[0], mode, 384, data, records.bank())
        records.evidence(mode, cls.draws, cls.states, cls.obs, cls.log)

    def test_reject_corrupted_episode(self):
        for key, message in (
            ("ids", "wrong exogenous episodes"),
            ("reward", "wrong evidence reward"),
            ("multiplier", "credit assignment"),
            ("tests", "early stop or extra test"),
        ):
            with self.subTest(field=key):
                bad = self.obs[key].copy()
                if key == "tests":
                    bad[0, 0, 0] = -1
                elif key == "multiplier":
                    bad[0, 0] += 0.125
                else:
                    bad[0, 0] ^= 1
                with self.assertRaisesRegex(ValueError, message):
                    records.evidence(
                        "paired", self.draws, self.states, {**self.obs, key: bad}, self.log
                    )


def literal_entropy(words, order, step):
    """Return explicitly identified words and the sum of their path lengths."""

    @cache
    def play(live, depth, plan):
        if depth == 0 or len(live) == 1:
            return (live if len(live) == 1 else ()), 0
        choices = []
        for j in order:
            parts = tuple(tuple(w for w in live if (w >> j) & 1 == bit) for bit in (0, 1))
            balance = min(map(len, parts))
            if balance:
                count = sum(len(play(p, depth - 1, False)[0]) for p in parts) if plan else 0
                choices.append(((count, balance), parts))
        # max returns the first tied item in this one global permutation.
        _, parts = max(choices, key=lambda item: item[0])
        (a, x), (b, y) = [play(p, depth - 1, plan) for p in parts]
        return a + b, len(live) + x + y

    hits, cost = play(words, 3, step)
    return len(hits), cost


class DeploymentChecks(unittest.TestCase):
    def test_common_priorities(self):
        data = deploy.graph(FOLDER, 12, population.inputs())
        keys, logits = deploy.score_bank(FOLDER, weights=False)
        levels = census.inspect_graph(12, data, keys, logits, {})
        costs = deploy.replay(levels, data)
        roots = data["support"].ravel()
        ent = data["ties"][0, : len(roots)]
        i = np.flatnonzero(np.bitwise_count(ent) > 1)[0]
        words = tuple(census.bits(int(roots[i])))
        for j, order in enumerate(census.ORDERS):
            for step in (0, 1):
                self.assertEqual(
                    literal_entropy(words, order, step),
                    (data["events"][0, i, j, 1 + 2 * step], costs[0, i, j, step]),
                )
        # A different legal tied choice can have a plausible score, yet
        # violate the recorded priority. The opening itself must be checked.
        event = data["events"][0, i, 0]
        event[0] = max(census.bits(int(ent[i])))
        with self.assertRaisesRegex(ValueError, "policy traversal differs in entropy"):
            deploy.replay(levels, data)


class BootstrapChecks(unittest.TestCase):
    def test_interpolation(self):
        effects = (Fraction(-1, 4), Fraction(1, 2))
        freq = np.array([[2, 0], [1, 1], [0, 2], [1, 1], [1, 1]])
        self.assertEqual(
            tables.interval(freq, effects, Fraction(1, 8)), (Fraction(-1, 16), Fraction(5, 16))
        )


if __name__ == "__main__":
    unittest.main()
