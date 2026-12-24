"""Negative controls and an independent walk of all ordered support pairs."""

import unittest
from collections import Counter

from .catalog import RECORDS, TABLE, baseline, inputs, records_text, support
from .verify import (
    GROUP,
    anchors,
    audit,
    normalized_targets,
    parse_population,
    parse_records,
    unpack,
    verify_rows,
)


class PopulationControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coverage, _ = baseline()
        cls.targets = normalized_targets(cls.coverage)
        cls.row = parse_population(TABLE.read_text())[0]
        cls.a, cls.b = unpack(cls.row)
        cls.hits = anchors(cls.a, cls.b, cls.targets)
        raw = parse_records(RECORDS.read_text())
        cls.subset = [r for r in raw if r[:2] in cls.hits]
        cls.bins = Counter({verify_rows(cls.a, cls.b): len(cls.subset)})

    def verify(self, *entries):
        audit(self.subset, entries, self.coverage, self.bins)

    def test_coverage(self):
        self.verify(self.row)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.verify(self.row, self.row)
        with self.assertRaisesRegex(ValueError, "incomplete support"):
            self.verify()

    def test_weight_and_scores(self):
        with self.assertRaisesRegex(ValueError, "orbit mass"):
            self.verify(self.row._replace(weight=self.row.weight // 2))
        with self.assertRaisesRegex(ValueError, "forced counts"):
            self.verify(self.row._replace(qa=self.row.qb))

    def test_old_bit_exchange_complement_and_arm_exchange(self):
        def relabel(w):
            # Exchange old bits 0 and 4, then invert old bit 1 and the replacement.
            return ((w & 46) | ((w & 1) << 4) | ((w & 16) >> 4)) ^ 34

        a, b = ([relabel(w) for w in rows] for rows in (self.b, self.a))
        self.assertEqual(anchors(a, b, self.targets), self.hits)
        self.assertEqual(verify_rows(a, b), verify_rows(self.a, self.b))
        for multiplicity in self.hits.values():
            self.assertEqual(multiplicity * self.row.weight, GROUP)

    def test_alignment_is_not_an_extra_record(self):
        i, doubles, swaps = self.subset[0]
        altered = swaps ^ (doubles & -doubles)
        with self.assertRaisesRegex(ValueError, "alignment counted twice"):
            parse_records(records_text([self.subset[0], (i, doubles, altered)]))

    def test_support_preserving_corruption(self):
        # Flip one doubleton's B orientation. Neither support nor any cell
        # profile changes, but at least one such flip loses the named match.
        for i in range(1, self.row.n):
            if self.a[i - 1] ^ self.a[i] != 32:
                continue
            b = self.b.copy()
            b[i - 1], b[i] = b[i], b[i - 1]
            try:
                verify_rows(self.a, b)
            except ValueError as exc:
                self.assertIn("named mismatch", str(exc))
                return
        self.fail("no constrained doubleton found")


class OrderedSupportWalk(unittest.TestCase):
    def test_all_images(self):
        # Pack x above y. Each bit position has one extra coordinate, the
        # arm label. Numeric order is lexicographic order on (x, y).
        # Swap adjacent old coordinates and invert old bit 0, the last
        # reading, or the arm label. These seven moves generate the group.
        moves = [(1 << j, sum(1 << w for w in range(128) if not (w >> j & 1))) for j in (0, 5, 6)]
        moves.extend((1 << j, sum(1 << w for w in range(128) if w >> j & 3 == 1)) for j in range(4))
        records = parse_records(RECORDS.read_text())
        source = {(support(a) << 64) | support(b) for a, b in inputs(records, baseline()[0])}
        self.assertEqual(len(source), len(records))
        covered = set()
        for row in parse_population(TABLE.read_text()):
            start = (row.x << 64) | row.y
            seen = {start}
            stack = [start]
            while stack:
                state = stack.pop()
                for step, lower in moves:
                    # Exchange the bits at every indicated pair of positions
                    # simultaneously. Only positions with unequal bits change.
                    diff = (state ^ (state >> step)) & lower
                    image = state ^ diff ^ (diff << step)
                    if image not in seen:
                        seen.add(image)
                        stack.append(image)
            self.assertEqual(min(seen), start)
            self.assertEqual(len(seen), row.weight)
            hits = source & seen
            self.assertTrue(hits and hits.isdisjoint(covered))
            covered.update(hits)
        self.assertEqual(covered, source)
