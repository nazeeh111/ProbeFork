"""Focused controls for the finite checker and the large-order face argument."""

import unittest
from unittest.mock import patch

from .check import inspect
from .construction import faces, rows
from .structure import layout


class ConstructionTests(unittest.TestCase):
    def test_seed_columns(self):
        # Hand off the seed to the direct checker as ordinary binary columns.
        cols = (
            9445083246906904,
            16307900782903198,
            17460777489527776,
            17997355844140032,
            18013848787189760,
            18014398475927552,
            15011815539566933,
            3618880980817613,
        )
        pairs = [
            tuple(
                sum((c >> i & 1) << j for j, c in enumerate((*cols[:6], last))) for last in cols[6:]
            )
            for i in range(54)
        ]
        self.assertEqual(pairs, list(rows(3)))
        result = inspect(3, pairs)
        self.assertEqual(result["A"], [5, 5, 3, 5, 5, 5, 6])
        self.assertEqual(result["B"], [5, 5, 3, 5, 5, 5, 4])
        self.assertEqual(result["fixed"], 2)

    def test_support_preserving_swap(self):
        pairs = list(rows(3))
        # Swap only B within the doubleton at ordinary site 2. This preserves
        # *all* word counts, but now violates the fixed diagnosis requirement.
        (a, b), (c, d) = pairs[1:3]
        pairs[1:3] = [(a, d), (c, b)]
        with self.assertRaisesRegex(ValueError, "names"):
            inspect(3, pairs)

    def test_one_extra_bit(self):
        # The first extra bit has its own finite construction. Applying
        # the large-order rule to it would miss a successful seed leaf.
        data = list(rows(4))
        mask = 255 ^ ((1 << 1) | (1 << 2) | (1 << 6))
        selected = [a for a, _ in data if a & mask == 24]
        self.assertEqual(selected, [26])
        result = inspect(4, data)
        self.assertEqual(result["A"][-2:], [6, 8])
        self.assertEqual(result["B"][-2:], [5, 6])

    def test_marker_collision(self):
        assigned = list(faces(15))
        assigned[1] = assigned[1]._replace(anchor=assigned[0].anchor)
        with (
            patch("tools.highstarts.structure.faces", return_value=assigned),
            self.assertRaisesRegex(ValueError, "marker has two faces"),
        ):
            layout(15)

    def test_fixed_batch_collision(self):
        assigned = list(faces(15))
        assigned[1] = assigned[1]._replace(free=assigned[0].free)
        with (
            patch("tools.highstarts.structure.faces", return_value=assigned),
            self.assertRaisesRegex(ValueError, "two pairs"),
        ):
            layout(15)

    def test_even_marker(self):
        assigned = list(faces(15))
        assigned[0] = assigned[0]._replace(anchor=assigned[0].anchor ^ (1 << 7))
        with (
            patch("tools.highstarts.structure.faces", return_value=assigned),
            self.assertRaisesRegex(ValueError, "marker parity"),
        ):
            layout(15)
