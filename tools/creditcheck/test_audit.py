"""Mutations, exact finite identities and finite-difference checks of the reviewer."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
import unittest

from .paired import pair, measure
from .population import validate_pair
from .utility import adversarial, meter, claims, columns, lexicographic, checkpoint_101

try:
    import numpy as np
except ImportError:
    np = None


class Bounds(unittest.TestCase):
    def test_small_extremes(self):
        for n in range(2, 13):
            meter(adversarial(n), 2 * n - 3)
        with self.assertRaises(ValueError):
            meter(adversarial(7), 10)

    def test_small_construction(self):
        for b, n in product((2, 3, 4), (0, 1, 5)):
            data, m = claims(b, "small", n)
            self.assertEqual(len(data), (2 << b) + n)
            outputs = lexicographic(data, m, b)
            self.assertEqual(max(outputs), (1 << b, -(1 << b)))
            self.assertIn(((1 << b) - 1, (1 << b) - 1), outputs)

    def test_minimum_witnesses(self):
        from .minimum import solve, SCHEDULES

        for b, (spare, groups) in SCHEDULES.items():
            answer = solve(b, spare, groups)
            self.assertEqual(answer["n"], 2 ** (b + 1) - 1)
            self.assertEqual(answer["threshold"], answer["n"])
            # Cross-check using the alternative DP on distinct words.
            rows = [(x << b) | y for y, x in enumerate(spare, 1)] + [
                x << b for x in groups for _ in range(2)
            ]
            self.assertEqual(
                lexicographic(rows, 2 * b, b),
                [(c, 2 * p - c) for c, p in answer["forced_conclusive_and_verified"]],
            )
        with self.assertRaises(ValueError):
            solve(3, [0, 1, 2, 1, 3, 1, 0], [3, 4, 5, 6])

    def test_profiled_pair(self):
        from .profiled import check, lift, law

        seed = check(0)
        self.assertEqual(seed["matches"]["projections"], 32)
        for arm in seed["arms"]:
            self.assertEqual(arm["free"]["trees"], 21126)
            self.assertEqual(arm["complete"]["trees"], 6480)
        wide = check(0, True)
        self.assertEqual(wide["matches"]["projections"], 128)
        for arm, price in zip(wide["arms"], ("11", "7")):
            self.assertEqual(arm["free"]["critical"], price)
            self.assertEqual(arm["free"]["trees"], 329624)
            self.assertEqual(arm["complete"]["trees"], 157500)
        a, b, m, c = lift()
        b[0] ^= 1
        with self.assertRaises(ValueError):
            law(a, b, m, 3, c)

    def test_baseline_reversal(self):
        from fractions import Fraction
        from .baseline import run, case

        self.assertEqual(run()["optimal_multiplier"], "103/224")
        self.assertEqual(case(Fraction(2, 17))["joint_change"], "0")
        self.assertEqual(case(Fraction(6, 11))["marginal_change"], "0")

    def test_api_small(self):
        from .api import run

        result = run(2)
        self.assertEqual(result["panels"], 6)
        self.assertGreater(result["invalid"], 0)
        self.assertGreater(result["overspent"], 0)
        self.assertGreater(result["repeated"], 0)
        self.assertGreater(result["impossible"], 0)

    def test_standard_pair(self):
        a, z, width, c = pair(3, True)
        left, right = columns(a, width), columns(z, width)
        cols = dict(left=left, right=right, base=left[:-1], control=[*left[:-1], c])
        self.assertEqual(validate_pair(cols, width - 1), 2)
        self.assertEqual([p["critical"] for p in measure(3, True)["arms"]], [15, 7])
        bad = deepcopy(cols)
        bad["left"][-1] ^= 1
        with self.assertRaises(ValueError):
            validate_pair(bad, width - 1)
        with self.assertRaises(ValueError):
            validate_pair({**cols, "left": right}, width - 1)

    def test_explicit_price(self):
        # Complete frontier. At the threshold a better public report can tie.
        f = {0: 0, 1: 1, 2: 2, 3: 3, 4: -4}
        meter(f, 7)
        self.assertEqual(4 * 7 + f[4], 3 * 7 + f[3])
        with self.assertRaises(ValueError):
            meter({**f, 3: 1}, 7)


def log_probabilities(state, aligned, rows, gumbel, chosen):
    """Probability of one fixed sampled transcript, treating all actions as fixed."""
    with np.errstate(over="raise", divide="raise"):
        batch = len(rows)
        ids = np.arange(batch)
        d = np.zeros((batch, 16), int)
        used = np.zeros((batch, 7), bool)
        total = np.zeros(batch, float)

        def ll(logit, select):
            return logit[ids, select] - np.logaddexp.reduce(logit, axis=1)

        for i in range(len(gumbel)):
            t = len(gumbel) - i
            x = np.zeros((batch, 7), float)
            for j in (0, 1):
                p = np.exp(d * state[j])
                p /= p.sum(1, keepdims=True)
                q = (p[:, :, None] * rows).sum(1)
                x += state[2 * t + j] * q * (1 - q) * 4
            x[used] = -np.inf
            packed = chosen["purchase"][:, i]
            action = packed & 127
            total += ll(x, action)
            used[ids, action] = True
            d += rows[ids, :, action] != (packed >> 7)[:, None]
        selected = (chosen["masks"][:, None] >> np.arange(16)) & 1
        for k in range(5):
            mask = d == k
            taken = selected[ids, mask.argmax(1)]
            total -= mask.any(1) * np.logaddexp(0.0, state[10 + k] * (1 - 2 * taken))
        mass = selected.sum(1)
        count = (rows * selected[:, :, None]).sum(1)
        z = np.minimum(count, mass[:, None] - count)
        u = 1 / np.maximum(1, mass)
        # Use the deployed basis on the fixed observations. This is different
        # arithmetic from the derivatives, which transform input features.
        a, b, c, e, f, g, h = state[15:]
        if aligned:
            a, b, c, e, f, g, h = (
                a - 3 * b,
                4 * b,
                c - 3 * e,
                4 * e,
                f - 3 * g - 4 * h,
                4 * g,
                8 * h,
            )
        scores = np.column_stack([a + b * u, c + e * u, (f + g * u)[:, None] + h * z])
        total += ll(scores, chosen["claims"])
        return total


@unittest.skipUnless(np, "NumPy required for the trajectory arithmetic")
class Estimator(unittest.TestCase):
    def test_terminal_moments(self):
        from math import exp
        from .moments import terminal

        words = pair(3, True)[0]
        model = np.linspace(-1.7, 0.8, 22)
        table = np.asarray([[(w >> j) & 1 for j in range(7)] for w in words], float)
        a, b, c, e, f, g, t = model[15:]
        for tests in ((2, 3, 4), (0, 6, 1), (0, 6, 1, 2)):
            chosen = sum(1 << j for j in tests)
            counts = np.asarray([[((x ^ w) & chosen).bit_count() for x in words] for w in words])
            observed = terminal(model, table, counts)
            for truth, d in enumerate(counts):
                live = {k for k, m in enumerate(d) if m == 0}
                ready = all(words[k] == words[truth] for k in live)
                totals = np.zeros(3)
                groups = sorted(set(d))
                for flags in product((0, 1), repeat=len(groups)):
                    mask = {m for m, v in zip(groups, flags) if v}
                    submitted = {k for k, m in enumerate(d) if m in mask}
                    probability = 1.0
                    for k in groups:
                        probability /= 1 + exp((1 - 2 * int(k in mask)) * model[10 + k])
                    size = len(submitted)
                    first = max(1, size)
                    splits = []
                    for j in range(7):
                        high = sum(words[k] >> j & 1 for k in submitted)
                        splits.append(min(high, size - high))
                    votes = [exp(a + b / first), exp(c + e / first)]
                    votes.extend(exp(f + g / first + t * k) for k in splits)
                    for j, v in enumerate(votes):
                        accurate = (
                            j == int(len(live) > 1) if ready else j >= 2 and splits[j - 2] > 0
                        )
                        ok = submitted == live and accurate
                        reward = int(ready) if ok else -1
                        price = int(ready) + (reward + 1) / 32
                        totals += probability * v / sum(votes) * np.array([ok, price, price**2])
                self.assertEqual(bool(observed[0][truth]), ready)
                np.testing.assert_allclose(
                    totals, [q[truth] for q in observed[1:]], atol=1e-12, rtol=0.0
                )

    def test_paired_history_changes(self):
        from .transitions import changes, classify

        tapes = np.array([[0, 0, 32, 32], [0, 1, 2, 2]], dtype=np.uint64)
        words = np.array([4, 6, 8, 8])
        grades = np.array([[1, 1, 0, 0], [2, 2, 2, 2]], dtype=np.uint64)
        status = classify(tapes | (grades << 52), words)
        np.testing.assert_array_equal(status, [[1, 1, 4, 4], [3, 3, 5, 5]])
        counts = np.zeros((6, 6), np.int64)
        np.add.at(counts, (status[0], status[1]), 1)
        tested = changes(counts)
        self.assertEqual(tested["net_conclusive"], 2)
        self.assertEqual(tested["net_certified"], 4)
        self.assertEqual(tested["net_certificates_on_common_evidence"], 2)
        with self.assertRaises(ValueError):
            classify(tapes | np.uint64(2 << 52), words)
        counts[4, 3] = 1
        with self.assertRaises(ValueError):
            changes(counts)

    def test_crossed_resampling(self):
        from .contrasts import bootstrap, DRAWS

        seeds = np.arange(12) - 5
        systems = np.arange(5) - 2
        values = np.zeros((12, 5, 10, 8), dtype=np.int16)
        values[:, :, 0, 0] = seeds[:, None] * systems[None, :]
        values[:, :, 2, 1] = seeds[:, None] + systems[None, :]
        values[:, :, 5, 6] = 64
        outcomes = bootstrap(values)
        rng = np.random.default_rng(81281)
        left = seeds[rng.integers(12, size=(DRAWS, 12))].sum(1)
        right = systems[rng.integers(5, size=(DRAWS, 5))].sum(1)
        np.testing.assert_array_equal(outcomes[:, 0, 0], left * right / (12 * 5 * 64))
        np.testing.assert_array_equal(outcomes[:, 2, 1], (5 * left + 12 * right) / (12 * 5 * 64))
        self.assertTrue(np.all(outcomes[:, 5, 6] == 1))
        self.assertTrue(np.all(outcomes[:, 9, 7] == 0))

    def test_first_bad_integer(self):
        from .deployment import certify_reader

        weights = {"membership": [1, -1, -1, -1, -1], "verdict": [-2, 3, 0, 0, -1, 1, 1 - 2**-20]}
        self.assertEqual(certify_reader(weights)[:2], ("split", 2**20))
        weights["verdict"][-1] = 1
        self.assertEqual(certify_reader(weights)[:2], ("none", 0))

    def test_joint_influence(self):
        from .contrasts import sensitivity
        from .deployment import METHODS, METRICS
        from .common import BASES

        rng = np.random.default_rng(308)
        raw = rng.integers(0, 65, size=(5, 12, 11, 13), dtype=np.int16)
        summary = sensitivity(raw)
        for key, answer in summary.items():

            def pair(op):
                names = [METHODS.index(f"{b}-{op}") for b in BASES]
                return raw[:, :, names, METRICS.index(key)].mean(2) / 64

            d = pair("priority") - pair("signed")
            self.assertAlmostEqual(answer["mean"], d.mean())
            a = [np.delete(d, i, axis=0).mean() for i in range(len(d))]
            c = [
                np.delete(np.delete(d, i, axis=0), j, axis=1).mean()
                for i, j in product(range(5), range(12))
            ]
            self.assertEqual(answer["drop_one_seed"], [min(a), max(a)])
            self.assertEqual(answer["drop_one_seed_and_system"], [min(c), max(c)])

    def test_directional_scores(self):
        from .updates import batch, pool, sequences

        sample = sequences(101, pool())
        for aligned in (True, False):
            source = next(sample)
            _, packed, truth, noise, _, coins, final = source
            rows = (packed[:, None, :] >> np.arange(16)[:, None]) & 1
            state = np.linspace(-0.5, 0.6, 22)
            result, gradient = batch(state, aligned, packed, truth, noise, coins, final)
            for j in range(22):
                dw = np.zeros(22, float)
                dw[j] = 1e-5
                left, right = (
                    log_probabilities(state + s * dw, aligned, rows, noise, result) for s in (-1, 1)
                )
                difference = (right - left) / (2e-5)
                np.testing.assert_allclose(difference, gradient[:, j], atol=2e-7, rtol=1e-7)

    def test_noisy_peer(self):
        from .updates import weights_for

        a = np.tile(np.array([0, 1, 0, 0, 1, 1], dtype=np.int8), 16)
        r = np.tile(np.array([0, -1, -1, 0, 1, 1], dtype=np.int8), 16)
        own, report = weights_for("priority", r, a)
        paired, _ = weights_for("paired", r, a)
        control, _ = weights_for("peer", r, a)
        self.assertTrue(np.array_equal(report, r + 1))
        self.assertTrue(np.array_equal(own, a + (r + 1) / 32))
        self.assertTrue(
            np.array_equal(control, (r + 1) / 32 + np.roll(a.reshape(-1, 2), 1, axis=1).ravel())
        )
        self.assertTrue(np.array_equal(paired, own - control + (r + 1) / 32))

    def test_earned_validity(self):
        from .deployment import certify_reader

        weights = checkpoint_101()
        self.assertEqual(certify_reader(weights)[:2], ("same", 2))
        model = {"membership": [0, -1, -1, -1, -1], "verdict": [-3, 4, 0, 0, -1, 0, 2]}
        self.assertEqual(certify_reader(model)[:2], ("none", 0))
        model["membership"][4] = 0
        self.assertEqual(certify_reader(model)[:2], ("set", 4))

    def test_exact_tie_rule(self):
        from .deployment import Policy

        weights = checkpoint_101()
        weights["scales"] = [[0.0, 0.0]] * 4
        actor = Policy(
            dict(
                params=weights,
                heads=[[float(np.exp(v * d)) for d in range(5)] for v in weights["temperatures"]],
            )
        )
        self.assertEqual(actor.choose([16], [(1, [16]), (3, [0]), (6, [2])], 4), 1)

    def test_replay_mutations(self):
        from .deployment import Policy, rollout

        w = {
            "temperatures": [0.0, 0.0],
            "scales": [[0.0, 0.0]] * 4,
            "membership": [0.0] * 5,
            "verdict": [0.0] * 7,
        }
        actor = Policy(dict(params=w, heads=[[1.0] * 5] * 2))
        three = 0 | (1 << 8) | (2 << 16) | (255 << 24) | (65535 << 32)
        four = 0 | (1 << 8) | (2 << 16) | (3 << 24) | (65535 << 32)
        record = [[[three] * 16, [four] * 16]]
        scores, queries, leaves = rollout([0] * 7, [actor], record)
        self.assertEqual((queries, leaves), (7, 2))
        self.assertEqual(scores[0][0], 0)
        for bit in (0, 7, 13, 28, 33, 48, 52):
            changed = deepcopy(record)
            changed[0][0][-1] ^= 1 << bit
            with self.assertRaises(ValueError):
                rollout([0] * 7, [actor], changed)


if __name__ == "__main__":
    unittest.main()
