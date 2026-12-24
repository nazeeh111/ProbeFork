"""Independent checks of both constructions and deliberate failures."""

from __future__ import annotations

import unittest
from fractions import Fraction
from itertools import combinations, product
from math import comb

from .audit import local, trace
from .bank import BankPair, bound
from .named import Parameters, reduced_rows, verify_decoding


class SingleTest(unittest.TestCase):
    def test_invalid_dimensions(self):
        for args in ((0, 1), (2, 0), (2, 4), (True, 5), (1, 2.5)):
            with self.assertRaises(ValueError):
                BankPair(*args)
        with self.assertRaises(ValueError):
            BankPair(1, 3).table("B")
        for args in ((1, 61), (1, 65), (True, 67)):
            with self.assertRaises(ValueError):
                Parameters(*args)

    def test_direct_execution(self):
        for n, r in ((1, 1), (2, 5), (8, 3)):
            obj = BankPair(n, r)
            for row in (0, 11, 57, (1 << obj.budget) - 1):
                with self.subTest(blocks=n, length=r, row=row):
                    a, b = trace(obj, row)
                    self.assertIn(a ^ b, (0, 1 << (obj.width - 1)))
            for args in ((-1, "A", 0), (0, "A", obj.width), (0, "X", 0)):
                with self.assertRaises(ValueError):
                    obj.read(*args)

    def test_local_signs(self):
        self.assertEqual(local(1), {"length": 1, "addresses": 16, "tested_masks": 32})

    def test_unguarded_limit(self):
        self.assertLess(bound(BankPair(256, (10**10 + 1) ** 2)), Fraction(500001, 10**6))

    def test_named_limit(self):
        # Evaluate the binomial expectation term directly for a finite choice.
        obj = Parameters(128, 8209)
        x = sum(comb(128, k) * 7 ** (128 - k) * Fraction(3**4, 3**k) for k in range(129)) / 8**128
        c = Fraction(1, 8209**4)
        exceptional = (1 + 16 * 128 + 2 * (128 + 32 + 8209**2)) * c + Fraction(128 * 33, 1 << 32)
        hit = Fraction(130, 1 << 32)
        upper = (
            exceptional
            + Fraction(1, 4)
            + (1 + 2 * c) ** 259 * (hit + (1 + x) / 2)
            + Fraction(256, 1 << 32)
        ) / (1 - c)
        self.assertEqual(obj.guarantee()[1], upper)
        a, b = Parameters(1024, 65537).guarantee()
        self.assertGreater(a - b, Fraction(49999999, 100000000))

    def test_private_bits(self):
        obj = Parameters(1, 67)
        points = tuple(j * 67 for j in range(5))
        self.assertTrue(all(a != 0 for a, _ in obj.private_positions(points)))
        with self.assertRaises(ValueError):
            obj.private_positions((1, 1))
        with self.assertRaises(ValueError):
            obj.private_positions(tuple(range(6)))

    def test_fallback_likelihood(self):
        # Three data bits and three independent fallback majorities.
        # The binary transform below is invertible. Some answers share
        # underlying data with the very majority generating another answer.
        worlds = []
        for words in product(range(8), repeat=3):
            x, y, z = (int(word.bit_count() > 1) for word in words)
            data = tuple((word >> k) & 1 for word in words for k in range(3))
            worlds.append((*data, x ^ y, y ^ z, z))
        # Distinct purchases allow repeated physical positions across labels.
        # Holding one actual path fixed reduces its probability to an indexed count.
        for indices in combinations(range(12), 3):
            counts = [0] * 8
            costs = [0] * 3
            for j in indices:
                if j < 9:
                    costs[j // 3] += 1
            for world in worlds:
                key = sum(world[j] << i for i, j in enumerate(indices))
                counts[key] += 1
            factor = Fraction(1)
            for t in costs:
                if t:
                    # Exact likelihood ratio for t specified bits given a three-bit majority.
                    factor *= Fraction(3, 2) if t == 1 else 2
            self.assertLessEqual(Fraction(8 * max(counts), len(worlds)), factor)

    def test_guards_change_the_problem(self):
        rows = reduced_rows()
        a, b = zip(*(row.responses() for row in rows))
        self.assertEqual(len(rows), 576)
        self.assertEqual(len(set(a)), 576)
        self.assertEqual(len(set(b)), 576)
        self.assertEqual(verify_decoding(rows, a), 192)
        # Freeze all addresses and both banks, then add e.
        # Deleting the rare guards in the theorem can break the named match.
        mask = 15 + (15 << 9) + (1 << 17)
        for selector, expected in ((False, (0, 0)), (True, (0, 96))):
            successes = []
            for words in (a, b):
                views = [
                    w & mask
                    for w, row in zip(words, rows, strict=True)
                    if (not selector or row.payload) and row.address < 8
                ]
                successes.append(sum(views.count(t) == 1 for t in views))
            self.assertEqual(tuple(successes), expected)


if __name__ == "__main__":
    unittest.main()
