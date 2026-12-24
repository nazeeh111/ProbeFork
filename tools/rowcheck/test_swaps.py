"""Quick independent checks for the within-class exchange examples."""

from __future__ import annotations

import unittest

from .lift import prices
from .swaps import CASES, columns, direct, swappable, witness
from .verify import Independent, flags, pack


class Swaps(unittest.TestCase):
    def test_minimal_word_obstruction(self):
        # The single word 01 lies below the only nonzero doubleton 11.
        state = (3, 1, 0, 3)
        self.assertFalse(swappable(state))
        self.assertFalse(direct(state))
        c = columns(state)
        rows = pack(5, c)
        changed = pack(5, (*c[:-1], c[-1] ^ 3))
        self.assertEqual(sorted(rows), sorted(changed))
        self.assertEqual(flags(rows, 6) ^ flags(changed, 6), 3)
        self.assertTrue(swappable((3, 3, 0, 1)))

    def test_prices_by_reweighting(self):
        for key, case in CASES.items():
            output = witness(*case)
            for arm in ("A", "B"):
                t = Independent(output["n"], output[arm]["columns"])
                top, costs = prices(t, output["budget"])
                self.assertEqual(top, max(output["forced"]), key)
                expected = [(row["solve_loss"], row["miss_loss"]) for row in output[arm]["targets"]]
                self.assertEqual(costs[:2], expected, key)

    def test_smallest_status_change(self):
        result = witness(*CASES["status"])
        self.assertEqual(result["A"]["optimal_sets"], [[0, 1, 2], [0, 1, 4], [0, 2, 4]])
        self.assertEqual([r["miss_loss"] for r in result["A"]["targets"]], [2, 0])
        self.assertEqual([r["miss_loss"] for r in result["B"]["targets"]], [0, 2])

    def test_smallest_inclusion_change(self):
        result = witness(*CASES["inclusion"])
        self.assertEqual(result["A"]["optimal_sets"], [[1, 3, 5, 6, 7, 8]])
        self.assertEqual(result["B"]["optimal_sets"], [[0, 3, 5, 6, 7, 8]])
        self.assertEqual(result["forced"], [5, 5, 4, 3, 6])
        self.assertEqual([r["solve_loss"] for r in result["A"]["targets"]], [1, 0])

    def test_optional_and_costly(self):
        result = witness(*CASES["optional"])
        self.assertEqual(result["forced"], [6, 7, 5, 4, 7])
        self.assertEqual(
            result["A"]["optimal_sets"],
            [[1, 3, 5, 7, 8, 9, 10], [4, 5, 6, 7, 8, 9, 10]],
        )
        self.assertEqual([r["status"] for r in result["A"]["targets"]], ["costly", "optional"])


if __name__ == "__main__":
    unittest.main()
