"""Predeployment checks use earlier released systems and synthetic outcomes."""

import io
import unittest

import numpy as np

from tools.placementcheck.data import DEFAULT, read
from tools.refinecheck.search import Head, roster
from tools.structurecheck import ROOT, SEEDS, equal, fingerprint
from tools.structurecheck.inference import TOLERANCE

from . import GROUPS, freeze
from .compare import archive, check_limits, tables
from .decisions import play, signs, summary
from .heads import arrange, drift, fixed_discrepancy, project
from .inference import differences, flags, infer


def fixture():
    groups = [g for g in GROUPS[:-2] if "extended" not in g and g != "projected"]
    source = [Head.make(f"{g}-{s}", (3.0, 0.0, -1.0)) for g in groups for s in SEEDS]
    return arrange(
        source + [Head.make("hand", (3.0, 1.0, -2.0)), Head.make("flat", (3.0, 0.0, -1.0))]
    )


class Fixed(unittest.TestCase):
    def test_real_identity_and_rounded_sum(self):
        freeze()
        before = Head.make("flat", (3.0, 0.0, -1.0))
        after = project(before, "hand")
        self.assertEqual(after.weights, (3.0, 1.0, -2.0))
        self.assertLessEqual(fixed_discrepancy(before, after), 1e-14)
        with self.assertRaises(ValueError):
            fixed_discrepancy(before, before)
        # A rounded b+c need not equal the exact rational sum.
        unusual = Head.make("tiny", (0.25, 1e-22, -0.125))
        extended = project(unusual, "projected")
        self.assertEqual(extended.weights, (0.25, 0.125, -0.25))
        fixed_discrepancy(unusual, extended)
        _, ok = signs([before, after, extended])
        equal(ok, [False, True, False])
        # At n=2, a+4*eta exactly zero must classify as a negative.
        edge = project(Head.make("edge", (4.0, 0.0, -1.0)), "projected")
        self.assertTrue(signs([edge])[1][0])

    def test_drift(self):
        a = Head.make("before", (0.0, 0.5, 0.25))
        b = Head.make("start", (0.0, 0.125, 0.0))
        gradients = {"first": np.array([0.0, 0.5, 0.5]), "last": np.array([0.0, 0.25, 0.5])}
        result = drift(a, b, gradients)
        self.assertEqual(result["first"], 0)
        self.assertEqual(result["last"], 0.25)
        self.assertEqual(result["difference"], 0.125)


class Replay(unittest.TestCase):
    def test_old_optics(self):
        rows = read(DEFAULT / "data/aperture.jsonl.gz")[:4]
        columns = np.array([[r["columns"]["x"], r["columns"][k]] for r in rows for k in "yz"])
        models, _ = roster()
        run, _, _ = play(rows, columns, models, seed=260091)
        with np.load(ROOT / "results/refinement/labels-1.npz", allow_pickle=False) as old:
            order = [old["roster"].tolist().index(label) for label in run["roster"]]
            equal(run["roster"], old["roster"][order])
            for key in ("live", "actions", "spent", "positive"):
                equal(run[key], old[key][:8, order], key)
            equal(run["specimen"].reshape(4, 2, 49, 32).sum(axis=(1, 3)), old["wins"][:4, order])
        # Decode all histories independently from the selected trees and measured bits.
        for j, block in enumerate(columns):
            for h, tree in enumerate(run["actions"][j]):
                for w in range(32):
                    node, code = 0, 0
                    for depth in range(3):
                        action = int(tree[node])
                        if action < 0:
                            break
                        bit = (int(block[w // 16, action]) >> (w % 16)) & 1
                        node = 2 * node + 1 + bit
                        code |= (action + 1) << (3 * depth)
                    self.assertEqual(run["record"][j, h, w], code)

    def test_altered_field(self):
        left, right = io.BytesIO(), io.BytesIO()
        left.name = "test.npz"
        expected = {"spent": np.array([3, 2, 1])}
        np.savez(right, **expected)
        np.savez(left, spent=np.array([3, 1, 2]))
        left.seek(0)
        right.seek(0)
        with self.assertRaises(ValueError):
            archive(left, right, fingerprint(expected))


class Inference(unittest.TestCase):
    def test_alignment(self):
        labels = [h.label for h in fixture()]
        run = {"roster": np.array(labels), "specimen": np.zeros((4, len(labels), 32), dtype=bool)}
        outcomes = run["specimen"]
        outcomes[3, labels.index("projected-27107"), 18] = True
        outcomes[3, labels.index("sample-extended-27107"), 18] = True
        outcomes[2, labels.index("plan-fixed-27102"), 14] = True
        change = differences(run)
        equal(change[0, :, 6, 1, 50], [0, 0, -1])
        equal(change[1, :, 6, 1, 50], [1, 1, 0])
        equal(change[0, :, 1, 1, 14], [-1, 0, 0])
        self.assertEqual(np.count_nonzero(change), 4)

    def test_crossed_draws_tables_and_boundaries(self):
        models = fixture()
        labels = [h.label for h in models]
        rng = np.random.default_rng(13)
        shape = (640, len(labels), 32)
        wins = rng.random(shape) < 0.2
        prices = np.zeros((320, 2, 7), dtype=np.int16)
        prices[:, 0, 0], prices[:, 1, 1] = 16, 16
        run = {
            "specimen": wins,
            "roster": np.array(labels),
            "actions": np.zeros((640, len(labels), 7), dtype=np.int8),
            "positive": wins,
            "spent": np.full(shape, 3, dtype=np.uint8),
            "forced": prices,
            "continuation": np.full(shape[:2], 16),
        }
        arrays, bootstrap = infer(run)
        checked = np.quantile(arrays["draws"], [1 / 240, 239 / 240], axis=0, method="linear")
        check_limits(checked, arrays["endpoints"])
        # Independently gather full Cartesian products in three replicates.
        random = np.random.default_rng(261422)
        seeds = random.integers(24, size=(20000, 24))
        pairs = random.integers(320, size=(20000, 320))
        equal(arrays["seeds"], seeds)
        equal(arrays["pairs"], pairs)
        for row in (0, 6173, 19999):
            block = arrays["effects"][:, :, seeds[row]][:, :, :, pairs[row]]
            equal(block.mean(axis=(2, 3)), arrays["draws"][row])
        deployment = summary(run, signs(models)[1])
        fixed = {
            k: dict.fromkeys(("first", "last", "difference", "score"), 0.0)
            for k in labels
            if "-fixed-" in k
        }
        rendered = tables(
            {"deployment": deployment, "bootstrap": bootstrap, "invariance": {"fixed": fixed}}
        )
        self.assertEqual(len(rendered["invariance"]), 48)
        self.assertEqual(len(rendered["summary"]), 10)
        self.assertEqual(len(rendered["per_seed"]), 194)
        self.assertEqual(len(rendered["effects"]), 144)
        self.assertEqual(len(rendered["gains"]), 6)
        self.assertEqual(len(rendered["contrasts"]), 6)
        self.assertIsNone(flags(0, 0, "fixed")["inside_tolerance"])
        self.assertFalse(flags(0, TOLERANCE, "circuit")["inside_tolerance"])
        self.assertTrue(flags(0, 0, "circuit")["inside_tolerance"])
        zero = np.zeros_like(checked)
        with self.assertRaises(ValueError):
            check_limits(zero + 1e-16, zero)


if __name__ == "__main__":
    unittest.main()
