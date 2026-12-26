"""Small adversarial checks and a brute-force counterpart to the weighted bootstrap."""

import gzip
import io
import json
import unittest
from unittest.mock import Mock

import numpy as np

from .__main__ import replay
from .crossed import AXES, crossed, intervals, weights
from .records import BASE, POLICIES, Inputs, Reports, reconstruct
from .scores import GRID, Scores, confidence_bins, evaluate, fit_table, point_fits, pool, summarize


def fixture():
    """One full four-bit menu and one with only three informative bits."""
    columns = np.array(
        [[[0xAAAA, 0xCCCC, 0xF0F0, bit, 0, 0, 0] for bit in (0xFF00, 0)]],
        dtype=np.uint32,
    )
    names = np.left_shift(np.uint32(1), np.arange(16, dtype=np.uint32))
    pairs = np.tile(names[:8] | names[8:], 2)
    shape = (4, 2, 1, 2, 2, 16)
    live = np.broadcast_to(pairs, shape).copy()
    live[..., 1, 0, :] = names
    traces = np.full((*shape, 4), -1, dtype=np.int8)
    traces[..., :3] = [0, 1, 2]
    traces[..., 1, 0, :, 3] = 3
    truth = np.ones(shape, dtype=np.int8)
    truth[..., 0, 0, :] = 2
    truth[..., 1, 0, :] = 0
    separator = np.where(truth == 2, 3, -1).astype(np.int8)
    proposal, verdict = live.copy(), truth.copy()
    accepted = np.ones(shape, dtype=bool)
    proposal[0, 0, 0, 1, 0, 0] = 0
    verdict[0, 0, 0, 1, 0, 1] = 2
    verdict[0, 0, 0, 0, 0, 0] = 0
    separator[0, 0, 0, 0, 0, :2] = -1
    verdict[0, 0, 0, 1, 1, 0] = 0
    accepted[0, 0, 0, :, 0, :2] = False
    accepted[0, 0, 0, 1, 1, 0] = False
    return {
        "ids": ["test"],
        "seeds": [101, 113],
        "policies": POLICIES,
        "columns": columns,
        "cell": np.array([[names, pairs]]),
        "live": live,
        "proposal": proposal,
        "truth": truth,
        "traces": traces,
        "spent": (traces != -1).sum(axis=-1).astype(np.int8),
        "separator": separator,
        "accepted": accepted,
        "logits": 8 * np.eye(3, dtype=np.float32)[verdict],
    }


def indices(widths, n):
    rng = np.random.default_rng(261303)
    return {
        k: rng.integers(w, size=(n, w), dtype=np.int64) for k, w in zip(AXES, widths, strict=True)
    }


def random_reports(rng, n):
    shape = (4, 3, n, 7)
    logits = rng.normal(scale=1.6, size=shape + (3,))
    truth = (logits + rng.normal(size=logits.shape)).argmax(axis=-1)
    return Reports(
        logits,
        truth,
        np.ones(shape, np.int8),
        np.ones(shape, bool),
        truth == logits.argmax(axis=-1),
    )


def direct(reports, policy, seed, systems, temperatures):
    """Expand repeated sampled systems literally. Ordinary softmax is safe on this fixture."""
    z = reports.logits[policy, seed, systems]
    y = reports.truth[policy, seed, systems]
    ex = np.exp(z[None] / temperatures[:, None, None, None])
    prob = ex / ex.sum(axis=-1, keepdims=True)
    one = np.eye(3)[y]
    brier = ((prob - one) ** 2).sum(axis=-1).mean(axis=(1, 2))
    log_loss = -(one * np.log(prob)).sum(axis=-1).mean(axis=(1, 2))
    return brier, log_loss


class ReplayTests(unittest.TestCase):
    def test_proofs_and_error_types(self):
        reports = reconstruct(fixture(), 2)
        row = next(evaluate("q", reports, [1, 2], {"unit": [1.0, 1.0]}))
        c = row["counts"]
        self.assertEqual(row["n"], 64)
        self.assertEqual(c["correct"], 61)
        self.assertEqual(c["accepted"], 59)
        self.assertEqual(c["witness_only_failure"], 1)
        self.assertEqual(c["confident_unsupported_verdict"], 2)
        self.assertEqual(c["confident_invalid_positive"], 3)
        self.assertEqual(c["confident_missed_positive"], 1)
        self.assertEqual(c["confident_refusal"], 16)
        self.assertEqual(c["wrong_set"], 1)
        self.assertEqual(c["wrong_positive_type"], 1)
        self.assertEqual(c["charge"], 208)

    def test_corruption(self):
        for key in ("truth", "accepted", "live", "cell", "spent", "traces"):
            data = fixture()
            data[key].flat[0] ^= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                reconstruct(data, 2)
        data = fixture()
        data["separator"][0, 0, 0, 0, 0, 9] = 0
        with self.assertRaisesRegex(ValueError, "report validity"):
            reconstruct(data, 2)

    def test_instrument_and_arm_order(self):
        data = fixture()
        for key, array in data.items():
            if key in ("ids", "seeds", "policies"):
                continue
            system, arm = (0, 1) if key in ("columns", "cell") else (2, 4)
            data[key] = np.concatenate([array, np.flip(array, axis=arm)], axis=system)
        reports = reconstruct(data, 2)
        v = reports.truth.reshape(4, 2, 2, 2, 2, 16)
        np.testing.assert_array_equal(v[:, :, 0], np.flip(v[:, :, 1], axis=-2))
        data["columns"][1, 0, 3] = 0xFF00
        with self.assertRaisesRegex(ValueError, "full word class"):
            reconstruct(data, 2)

    def test_endpoints_and_pooling(self):
        x = np.array([0.3, 0.6, 0.7, 0.95, 1.0])
        self.assertEqual(confidence_bins(x, x > 0)["n"], [0, 0, 0, 1, 0, 0, 1, 1, 0, 2])
        rows = []
        for correct in (0, 1):
            rows.append(
                {
                    "n": 1,
                    "counts": {"correct": correct, "charge": 1},
                    "bins": confidence_bins(np.array([0.5]), np.array([bool(correct)])),
                    "brier": 0.5,
                    "nll": 1.0,
                    "ece": 0.5,
                }
            )
        self.assertEqual(pool(rows)["ece"], 0)
        scores = Scores(np.array([[0.0, -2000, 0.0], [0.0, -2000, -2000]]), np.array([2, 2]))
        brier, nll, conf = scores.losses(0.25)
        np.testing.assert_allclose(brier, [0.5, 2])
        np.testing.assert_allclose(nll, [np.log(2), 8000])
        np.testing.assert_allclose(conf, [0.5, 1])
        self.assertEqual(scores.pred.tolist(), [0, 0])
        flat = np.ones((2, 4, 2, 5, 81))
        winners, _, fits = point_fits(flat, [1, 2], [1.0, 1.0])
        self.assertTrue(np.all(winners == 0))
        self.assertEqual(fits[0]["tied"], 81)

    def test_cutoff_is_inclusive(self):
        scores = Mock(x=np.ones(3), y=np.ones(3))
        conf = np.array([np.nextafter(0.95, 0), 0.95, np.nextafter(0.95, 1)])
        scores.losses.return_value = np.ones(3), np.ones(3), conf
        row = summarize(scores, {"correct": np.array([True, False, True])}, np.ones(3), 1)
        self.assertEqual(row["counts"]["confident"], 2)
        self.assertEqual(row["counts"]["confident_correct"], 1)

    def test_bootstrap_by_expansion(self):
        rng = np.random.default_rng(4)
        circuit, optical, target = (random_reports(rng, n) for n in (4, 4, 5))
        tables = np.stack([fit_table(circuit), fit_table(optical)])
        point = tables.mean(axis=-2).argmin(axis=-1)
        sizes, n = [3, 4, 4, 5], 19
        raw = indices(sizes, n)
        _, draws, frozen, fitted, _ = crossed(target, tables, point, weights(raw, sizes, n))
        self.assertGreater(np.max(np.abs(draws - frozen)), 0.001)
        expected = []
        for d in range(n):
            by_seed = []
            for s in raw["seeds"][d]:
                fits = [
                    direct(source, p, s, raw[key][d], GRID)[1].argmin()
                    for source, p, key in (
                        (circuit, 0, "fit_circuit"),
                        (circuit, 1, "fit_circuit"),
                        (optical, 1, "fit_optics"),
                    )
                ]
                np.testing.assert_array_equal(fits, fitted[d, s])
                scale = np.r_[1.0, GRID[fits]]
                u, a, b, c = direct(target, 0, s, raw["optics"][d], scale)[0]
                _, e, f, _ = direct(target, 1, s, raw["optics"][d], scale)[0]
                by_seed.append([u - a, b - a, c - a, (b + e) - (a + f)])
            expected.append(np.mean(by_seed, axis=0))
        np.testing.assert_allclose(draws, expected, atol=2e-14, rtol=0)
        raw["fit_optics"][0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "fit_optics"):
            list(weights(raw, sizes, n))

    def test_interval_interpolation(self):
        x = np.arange(20000)
        stats = intervals(np.column_stack([x, -x, x - 10000, x * 0]))
        self.assertAlmostEqual(stats[0]["low"], 124.99375)
        self.assertAlmostEqual(stats[0]["high"], 19874.00625)
        self.assertEqual(
            [x["direction"] for x in stats],
            ["positive", "negative", "inconclusive", "inconclusive"],
        )

    def test_archive_replay(self):
        def archive(data):
            out = io.BytesIO()
            np.savez(out, **data)
            return out.getvalue()

        # Use actual pinned metadata with synthetic records only.
        inputs = Inputs()
        inputs.seeds = inputs.seeds[:2]
        inputs.original = inputs.original[:2]
        data = fixture()
        files = {f"{BASE}/bootstrap.npz": archive(indices([2, 1, 1, 1], 20000))}
        for key, spec in inputs.cohorts.items():
            spec["count"] = 1
            instrument = {
                "id": "test",
                "seed": spec["start"],
                "mode": spec["mode"],
                "domain": spec["domain"],
                "kind": "paired",
                "n": 16,
                "m": 6,
                "budget": 3,
                "columns": dict(zip(("left", "right"), data["columns"][0].tolist(), strict=True)),
            }
            files[f"{BASE}/data/{key}.jsonl.gz"] = gzip.compress(json.dumps(instrument).encode())
            files[f"{BASE}/records/{key}.npz"] = archive(data)
        inputs.read = files.__getitem__
        outputs = replay(inputs)
        receipt = json.loads(outputs["replay.json"])
        self.assertEqual(receipt["metric_rows"], 4 * 4 * 11 * 3)
        self.assertEqual(len(receipt["fits"]), 16)
        with np.load(io.BytesIO(outputs["samples.npz"])) as samples:
            self.assertEqual(samples["refitted"].shape, (20000, 4))
            self.assertEqual(samples["choices"].shape, (20000, 2, 3))
