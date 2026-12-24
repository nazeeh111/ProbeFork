"""Small adversarial examples for the first-action certificate."""

from itertools import permutations
from unittest import TestCase

from .__main__ import ceilings, constrain, witness


class PointwiseTests(TestCase):
    def test_unchanged_contenders(self):
        menus = ((10, 11, 12), (10, 11, 13))
        counts = ((3, 2, 0), (2, 3, 0))
        self.assertEqual(ceilings(menus, counts), (6, 5, 5))
        witness(menus, counts, {10: 1, 11: 1}, permutations(range(3)), 5)
        with self.assertRaisesRegex(ValueError, "scalar witness"):
            witness(menus, counts, {12: 2, 10: 1}, permutations(range(3)), 5)

    def test_reordering_can_preserve_the_winner(self):
        menus = ((2, 1, 3), (1, 2, 3))
        counts = ((4, 2, 1), (1, 4, 2))
        self.assertEqual(ceilings(menus, counts), (8, 8, 6))
        table = {}
        constrain(table, menus, counts)
        self.assertEqual(table, {(1, 2, 3): {2}})
        witness(menus, counts, {2: 1}, permutations(range(3)), 8)

    def test_copies_must_each_attain_the_target(self):
        with self.assertRaisesRegex(ValueError, "whole-menu"):
            constrain({}, ((1, 1, 3), (2, 4, 5)), ((4, 3, 2), (2, 4, 3)))
