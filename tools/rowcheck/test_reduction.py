"""Check the signed reduction by direct moment matching and parity characters."""

from __future__ import annotations

import unittest
from collections import defaultdict
from itertools import permutations, product

from . import decision, minimum
from .verify import pack

POINTS = tuple(w for w in range(32) if w.bit_count() >= 3)


def halves(words):
    for signs in product((-1, 0, 1), repeat=len(words)):
        ones = [sum(s for x, s in zip(words, signs, strict=True) if x & (1 << j)) for j in range(5)]
        yield (sum(signs), *ones), signs


def character_sum(v, b):
    return sum(s * (-1) ** (x & b).bit_count() for x, s in v.items())


class SignedReduction(unittest.TestCase):
    def test_all_ternary_assignments(self):
        # Match opposite six-vectors across disjoint halves of the 16 sites.
        # This covers 3^16 assignments without solving for any forced signs.
        index = defaultdict(list)
        for moments, signs in halves(POINTS[:8]):
            index[moments].append(signs)
        feasible = set()
        for moments, signs in halves(POINTS[8:]):
            for first in index[tuple(-x for x in moments)]:
                if any(first + signs):
                    feasible.add(first + signs)
        self.assertEqual(len(feasible), 5132)

        maps = [
            [sum(((x >> j) & 1) << p[j] for j in range(5)) for x in POINTS]
            for p in permutations(range(5))
        ]
        forms = pairs = 0
        for f in minimum.changes():
            forms += 1
            orbit = {tuple(s * f.get(w, 0) for w in m) for s in (-1, 1) for m in maps}
            self.assertTrue(orbit.issubset(feasible))
            feasible.difference_update(orbit)

            available = [x for x in range(1, 32) if min((x ^ w).bit_count() for w in f) >= 3]
            support = [b for b in range(32) if character_sum(f, b)]
            accepted = []
            for signs in product((-1, 0, 1), repeat=len(available)):
                g = {0: 1, **{x: s for x, s in zip(available, signs, strict=True) if s}}
                if all(character_sum(g, b) == 0 for b in support):
                    accepted.append(g)
            self.assertCountEqual(accepted, list(minimum.unchanged(f)))
            pairs += len(accepted)
        self.assertFalse(feasible)
        self.assertEqual((forms, pairs), (37, 21))

    def test_prescribed_opening(self):
        c = decision.PRESCRIBED
        report = decision.prescribed()
        for key, end in zip(("left", "right"), c[-3:-1], strict=True):
            rows = pack(18, (*c[:-3], end))
            self.assertEqual(decision.forced(sum(1 << x for x in rows)), tuple(report[key]))


if __name__ == "__main__":
    unittest.main()
