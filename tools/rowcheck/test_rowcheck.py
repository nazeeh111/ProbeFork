"""Small discriminating checks. Run with python -m unittest tools.rowcheck.test_rowcheck."""

from __future__ import annotations

import unittest
from collections import Counter
from random import Random

from . import decision, geometry, lift, minimum
from .__main__ import same
from .verify import CASES, Independent, audit, flags, ids, inspect, pack


class NamedRows(unittest.TestCase):
    def test_headline(self):
        n, b, columns = CASES["same-rows"]
        result = audit(n, b, columns)
        self.assertEqual(result["changed_next"], [[0, 1, 5]])
        self.assertEqual(result["fixed_sets"], [[2, 3, 5]])
        self.assertEqual(result["left"]["optimal_masks"], [266276])
        self.assertEqual(len(result["right"]["optimal_masks"]), 16)
        self.assertEqual(result["possible"], [0, 2, 3, 5, 12, 13, 18, 20, 21])
        # One common adaptive tree is optimal in both arms of the value witness.
        tree = (5, (2, None, (3, None, None)), (1, (0, None, None), (4, None, None)))

        def run(policy, tests, live):
            if policy is None:
                return live if live.bit_count() == 1 else 0
            j, no, yes = policy
            return run(no, tests, live & ~tests[j]) | run(yes, tests, live & tests[j])

        for end, wanted in zip(columns[-3:-1], ([2, 5, 12, 18], [3, 13, 18]), strict=True):
            tests = (*columns[:-3], end)
            self.assertEqual(list(ids(run(tree, tests, (1 << n) - 1))), wanted)
            self.assertEqual(list(ids(flags(pack(n, tests), 44))), [12, 13, 18])

    def test_budget_only_check_would_pass(self):
        n, b, c = CASES["same-rows"]
        bad = geometry.control()["replacement"]
        with self.assertRaisesRegex(ValueError, "mixed cell|row flags"):
            inspect(n, (*c[:-2], bad, c[-1]), 2, b)

    def test_an_optimum_with_five_successes_in_one_auxiliary_branch(self):
        n, _, c = CASES["same-rows"]
        columns = lift.lift(n, (*c[:-3], c[-2]), 1)
        tree = (
            0,
            (1, (6, (5, None, None), (3, None, None)), (6, (4, None, None), (2, None, None))),
            (1, None, (4, (5, None, None), None)),
        )

        def replay(node, live):
            if node is None:
                return live if live.bit_count() == 1 else 0
            j, no, yes = node
            return replay(no, live & ~columns[j]) | replay(yes, live & columns[j])

        witness = list(ids(replay(tree, (1 << (2 * n)) - 1)))
        self.assertEqual(witness, [0, 2, 3, 5, 20, 25])
        counts = lift.first_lift()
        self.assertEqual(counts["additional_set"], witness)
        self.assertEqual(counts["auxiliary_first"], 256)
        self.assertEqual(counts["optimal_sets"], 468)

    def test_price_two_and_early_stop(self):
        for d in range(3):
            table = Independent(2 << d, lift.lift(2, (2,), d))
            self.assertEqual(lift.prices(table, 1 + d), (2 << d, [(0, 2)] * (2 << d)))
        table = Independent(3, (3,))
        self.assertEqual(table.masks(7, 1), {0, 7})
        self.assertEqual(table.report(1)["rows"][0]["miss_loss"], 3)
        self.assertEqual(table.report(0, 3)["rows"][0]["miss_loss"], None)

    def test_projection_filter(self):
        # Vary doubleton locations, including infeasible alignments. Histograms
        # only depend on locations, so any within-doubleton ordering will do.
        rng = Random(6763)
        pairs = 0
        for f in minimum.changes():
            for g in minimum.unchanged(f):
                pairs += 1
                checks = tuple(minimum.profile_tests(f, g))
                free = sum(1 << x for x in range(32) if x not in f and x not in g)
                for d in (0, free, *(free & rng.getrandbits(32) for _ in range(8))):
                    a, b = minimum.arms(f, g, d, 0)
                    expected = all(
                        sorted(Counter(x & mask for x in a).values())
                        == sorted(Counter(x & mask for x in b).values())
                        for mask in range(64)
                    )
                    self.assertEqual(minimum.matched(checks, d), expected)
        self.assertEqual(pairs, 21)

    def test_disjoint_openings(self):
        result = decision.witness()
        self.assertEqual(result["left"]["forced"], [3, 4, 2, 3, 2, 3])
        self.assertEqual(result["right"]["forced"], [4, 3, 2, 3, 2, 3])
        self.assertEqual(result["left"]["optimal_sets"], [[2, 10, 15, 25]])
        self.assertEqual(result["right"]["optimal_sets"], [[2, 10, 16, 24]])
        for label, col in zip(("left", "right"), decision.COLUMNS[-3:-1], strict=True):
            rows = pack(26, (*decision.COLUMNS[:-3], col))
            support = sum(1 << x for x in rows)
            self.assertEqual(tuple(result[label]["forced"]), decision.forced(support))

    def test_counts_have_types(self):
        with self.assertRaises(ValueError):
            same({"optimum": 1.0}, {"optimum": 1}, "score")
        with self.assertRaises(ValueError):
            same({"witness": [False]}, {"witness": [0]}, "test")


if __name__ == "__main__":
    unittest.main()
