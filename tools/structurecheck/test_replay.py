"""Development on prior cohorts and synthetic arrays only."""

import io
import unittest

import numpy as np

from tools.placementcheck.data import DEFAULT, read
from tools.placementreplay.inputs import scalar
from tools.refinecheck.search import Head, roster

from . import COPIES, ROOT, equal, fingerprint, pin
from .__main__ import compare_archive, verify_array
from .decisions import fixed_scores, rollout
from .inference import decisions, differences, endpoints, sample
from .systems import circuit_stream, controls, placement_stream


class Devices(unittest.TestCase):
    def test_circuits_and_rejection(self):
        pin()
        old = read(ROOT / "results/unknown/data/train.jsonl.gz")[:4]
        first = old[0]
        later = [dict(v, id=f"train-{j:05d}") for j, v in enumerate(old[1:])]
        tables, skipped = circuit_stream(later, {first["system"]}, set(), first["seed"])
        self.assertEqual(skipped, {"unmatched": [], "collision": [first["seed"]]})
        equal(tables, [[r["columns"][q] for q in ("left", "right")] for r in later])

    def test_inputs(self):
        rng = np.random.default_rng(245)
        source = rng.integers(65536, size=(12, 2, 7), dtype=np.int64)
        pools = controls(source)
        rng = np.random.default_rng(261410)
        for i in range(12):
            for j in range(7):
                order = rng.permutation(16)
                for k in range(2):
                    c = int(source[i, k, j])
                    expected = sum(((c >> int(old)) & 1) << new for new, old in enumerate(order))
                    self.assertEqual(pools["shuffle"][i, k, j], expected)
        equal(pools["fixed"][:, 1], source[:, 0])
        equal(pools["fixed"][:, 0], source[:, 0])
        self.assertEqual(fixed_scores()[0], "1/2")
        stream = np.random.default_rng(261411)
        left = stream.integers(65536, size=(12, 7))
        right = left.copy()
        replacement_indices = stream.integers(7, size=12)
        right[np.arange(12), replacement_indices] = stream.integers(65536, size=12)
        equal(pools["iid"], np.stack([left, right], axis=1))

    def test_earlier_optical_trials(self):
        data = read(DEFAULT / "data/aperture.jsonl.gz")[:3]
        old = read(DEFAULT / "ledger/aperture.jsonl.gz")
        log = [[s, g, t or "no-qualifying-pair"] for s, g, t in old if s <= data[-1]["seed"]]
        tables, collisions = placement_stream(data, log, set(), set(), log[0][0])
        self.assertFalse(collisions)
        equal(tables, [[r["columns"]["x"], r["columns"][k]] for r in data for k in "yz"])
        with self.assertRaises(ValueError):
            placement_stream(data, [[log[0][0], [1000], log[0][2]]], set(), set(), log[0][0])


class Deployment(unittest.TestCase):
    def test_previous_archive(self):
        rows = read(DEFAULT / "data/aperture.jsonl.gz")[:8]
        columns = np.array([[r["columns"]["x"], r["columns"][k]] for r in rows for k in "yz"])
        trained = list(roster()[0])
        initial = [
            Head.make(f"initial-{s}", tuple(scalar(s, 0.05).tolist())) for s in range(26001, 26025)
        ]
        runs, _, _ = rollout(rows, columns, trained + initial, seed=260091)
        for d, run in zip(COPIES, runs, strict=True):
            with np.load(ROOT / f"results/refinement/labels-{d}.npz") as old:
                pick = [old["roster"].tolist().index(m.label) for m in trained]
                for key in ("actions", "live", "spent", "positive"):
                    equal(run[key][:, : len(trained)], old[key][: len(columns), pick], key, d)
                wins = run["specimen"][:, : len(trained)].reshape(len(rows), 2, len(trained), 32)
                equal(wins.sum(axis=(1, 3)), old["wins"][: len(rows), pick])
        with np.load(DEFAULT / "deployment/aperture.npz") as old:
            pick = [old["roster"].tolist().index(m.label) for m in trained + initial]
            for key in ("actions", "live", "spent", "specimen"):
                equal(runs[0][key], old[key][pick, : len(columns)].transpose(1, 0, 2), key)
            for key in ("priority", "columns", "forced", "ids"):
                equal(runs[0][key], old[key][: len(runs[0][key])], key)

    def test_altered_archive(self):
        good = {"live": np.array([1, 128, 120], dtype=np.uint32)}
        original = io.BytesIO()
        np.savez(original, **good)
        for delta in (0, 1):
            claimed = io.BytesIO()
            np.savez(claimed, live=good["live"] + delta)
            original.seek(0)
            claimed.seek(0)
            if delta:
                with self.assertRaises(ValueError):
                    compare_archive(claimed, original, fingerprint(good))
            else:
                compare_archive(claimed, original, fingerprint(good))


class Inference(unittest.TestCase):
    def test_contrast_order(self):
        runs = [{"specimen": np.zeros((6, 218, 32), dtype=bool)} for _ in range(2)]
        runs[0]["specimen"][3, 96 + 5, 7] = True
        runs[1]["specimen"][3, 96 + 48 + 5, 7] = True
        runs[0]["specimen"][2, 72 + 4, 14] = True
        delta = differences(runs)
        equal(delta[1, :, 5, 1, 39], [-1, -1, -1, 2])
        equal(delta[0, :, 4, 1, 14], [0, 0, 1, 0])
        self.assertEqual(np.count_nonzero(delta), 5)

    def test_cartesian_products(self):
        rng = np.random.default_rng(21)
        units = rng.integers(-128, 129, size=(2, 4, 5, 9))
        seeds = rng.integers(5, size=(301, 5))
        pairs = rng.integers(9, size=(301, 9))
        expected = np.stack(
            [
                units[:, :, s][:, :, :, p].sum(axis=(2, 3)) / (64 * 5 * 9)
                for s, p in zip(seeds, pairs, strict=True)
            ]
        )
        equal(sample(units, seeds, pairs, batch=17), expected)

    def test_limits_and_flags(self):
        draws = np.random.default_rng(347).normal(size=(20000, 2, 4)) / 200
        reference = np.quantile(draws, [0.003125, 0.996875], axis=0, method="linear")
        verify_array("endpoints", reference, endpoints(draws))
        self.assertEqual(
            decisions(1e-6, 2e-6, False), {"excludes_zero": True, "inside_tolerance": True}
        )
        self.assertIsNone(decisions(-1, 1, True)["inside_tolerance"])
        self.assertFalse(decisions(-1, 1, False)["inside_tolerance"])
        tied = np.zeros_like(reference)
        with self.assertRaises(ValueError):
            verify_array("endpoints", tied + 1e-16, tied)


if __name__ == "__main__":
    unittest.main()
