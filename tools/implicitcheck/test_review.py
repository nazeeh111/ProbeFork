"""Independent model sanity checks and deliberately incorrect witnesses."""

from __future__ import annotations

from random import Random
from unittest import TestCase
from unittest.mock import patch

from probefork.implicit import Implicit
from tools.highstarts.construction import rows

from . import ARMS, history, report_fields
from .large import Reference
from .optics import readings
from .small import policy


class ReviewTests(TestCase):
    def test_reference_against_rows(self):
        for k in (3, 4, 5, 6, 9):
            explicit = list(rows(k))
            model = Reference(k)
            rng = Random(k)
            for arm in ARMS:
                device = Implicit(k, arm)
                library = [(a, (b if arm == "right" else a) % (1 << device.m)) for a, b in explicit]
                self.assertEqual([(x, model.word(x, arm)) for x, _ in library], library)
                for _ in range(12):
                    mask = rng.randrange(1 << device.m)
                    answer = mask & rng.choice(library)[1]
                    h = history(mask, answer)
                    live = [name for name, w in library if w & mask == answer]
                    self.assertEqual(model.count(arm, h), len(live))
                    for rank in {0, len(live) // 2, len(live) - 1}:
                        self.assertEqual(model.rank(arm, h, live[rank]), rank)
            model.clear()

    def test_mutated_specimen(self):
        raw = Implicit(3).specimen(3).as_dict()
        self.assertEqual(readings(raw), (1, 1, 0, 0, 0, 0, 0))
        slots = raw["hypotheses"][0]["sites"]
        slots[1] = slots[0]
        with self.assertRaisesRegex(ValueError, "duplicated stripe"):
            readings(raw)

    def test_wrong_arm_witness(self):
        d = Implicit(3, "left")
        h = history(127, 3)
        report = d.prove(h)
        word = dict(rows(3))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            report_fields(report, h, 1, word.__getitem__)

    def test_inferior_opening(self):
        d = Implicit(3, "left")
        library = {a: a for a, _ in rows(3)}
        with (
            patch("tools.implicitcheck.small.optimal_start_policy", return_value=0),
            self.assertRaisesRegex(ValueError, "sacrifices"),
        ):
            policy(d, library)
