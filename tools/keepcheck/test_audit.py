"""Negative controls for the independent preservation replay."""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .conflicts import blocker
from .joint import bits, follow, example, exact
from .replay import (
    K,
    N,
    NEW,
    OLD,
    REGIONS,
    check_chunk,
    compile_search,
    independent_wins,
    run_search,
)
from .scores import graph
from .swapped import check_pair, sparse, symmetric
from .tables import check_effect, quantities, resample


def compare_support(columns, h):
    # Use lists of words and an explicit path tree.
    words = [tuple(c >> i & 1 for c in columns) for i in range(N)]

    def reach(rows, k):
        if len({words[i] for i in rows}) == 1:
            return {sum(1 << i for i in rows)}
        result = {0}
        if k:
            for j in range(len(columns)):
                one = [r for r in rows if words[r][j]]
                zero = [r for r in rows if not words[r][j]]
                if zero and one:
                    a, b = reach(zero, k - 1), reach(one, k - 1)
                    result.update(x | y for x in a for y in b)
        return result

    return reach(list(range(N)), h)


def sample(exe):
    from probefork.realize import seed

    dense, paired = seed("information")
    columns = [list(t.columns[:-1]) for t in (dense, paired)]
    columns[1][-1] = dense.columns[-1]
    states = np.concatenate(list(graph(columns, 3)))
    acts = []
    for owner, _, s in states:
        options = [j for j, c in enumerate(columns[owner]) if 0 < s & c < s]
        acts.append([options[i % len(options)] for i in range(60)])
    result, sets = run_search(exe, columns, [0, 1], 3, states, np.array(acts, dtype=np.int8))
    return columns, result, sets


def echoed(result):
    # Minimal archive-shaped data for deliberate mutations.
    data = {
        "look": {k: result[k].copy() for k in ("q", "cost", "cell", "never", "upper", "lower")},
        "ret": {"base_wins": result["wins"][:K].astype(np.uint32)},
    }
    data["look"].update(
        traces=result["traces"][:OLD].astype(np.int8), live=result["live"][:OLD].copy()
    )
    for name in NEW:
        data["ret"][name] = result["traces"][REGIONS[name]].astype(np.int8)
    return data


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = TemporaryDirectory(ignore_cleanup_errors=True)
        cls.binary = Path(cls.scratch.name) / "keeper"
        compile_search(cls.binary)
        cls.cols, cls.trial, cls.masks = sample(cls.binary)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def test_all_masks(self):
        for c, m in zip(self.cols, self.masks, strict=True):
            self.assertEqual(set(map(int, m)), compare_support(c, 3))

    def test_package_agreement(self):
        from probefork import Table, Retention, check_retention, PreservingRollout

        for ix, c in enumerate(self.cols):
            t = Table(N, tuple(c))
            masks = self.masks[ix].tolist()

            # The first artificial model picks the first splitting test.
            def choose(live, h, board=t):
                return board.splitters(live)[0]

            upgrade = PreservingRollout(t, choose)
            protected = upgrade.incumbent(3)
            self.assertEqual(protected, tuple(bits(int(self.trial["wins"][4, ix]))))
            for direction in ("keep", "total"):
                solver = Retention(t, protected, first=direction)
                val = solver.value(3)
                target = sum(1 << j for j in protected)
                index = REGIONS[direction].start + 4
                won = int(self.trial["wins"][index, ix])
                self.assertIn(won, masks)
                self.assertEqual(
                    (val.solved, val.kept), (won.bit_count(), (won & target).bit_count())
                )
                proof = solver.proof(3)
                self.assertTrue(check_retention(t, 3, protected, proof, first=direction))
                proof["kept"] ^= 1
                self.assertFalse(check_retention(t, 3, protected, proof, first=direction))
            for row in range(N):
                live = t.full
                for step in range(3):
                    act = upgrade.choose(live, 3 - step)
                    self.assertEqual(
                        -1 if act is None else act,
                        self.trial["traces"][REGIONS["safe"].start + 4, ix, row, step],
                    )
                    if act is None:
                        break
                    live &= c[act] if t.read(row, act) else ~c[act]

    def test_legal_order_forgery(self):
        data = echoed(self.trial)
        check_chunk(data, self.trial, 0, "original")
        old = data["look"]["traces"][:K]
        updated = data["ret"]["safe"]
        where = np.argwhere((updated != old).any(axis=(2, 3)))
        self.assertGreater(len(where), 0)
        i, m = where[0]
        updated[i, m] = old[i, m]
        wins, _ = independent_wins(self.cols, {"safe": updated})
        self.assertEqual(wins["safe"][i, m], data["ret"]["base_wins"][i, m])
        # Legality and protection still hold. The chosen strategy changed.
        with self.assertRaisesRegex(ValueError, "safe paths"):
            check_chunk(data, self.trial, 0, "stale")

    def test_wrong_root_set(self):
        data = echoed(self.trial)
        data["ret"]["base_wins"][0, 1] ^= 16
        with self.assertRaisesRegex(ValueError, "incumbent masks"):
            check_chunk(data, self.trial, 0, "altered")

    def test_bad_order(self):
        for key in ("keep", "total"):
            data = echoed(self.trial)
            data["ret"][key][0, 0, 0, 0] = -1
            with self.assertRaisesRegex(ValueError, key + " paths"):
                check_chunk(data, self.trial, 0, "wrong order")

    def test_wrong_prefix(self):
        def reject(test):
            with self.assertRaises(ValueError):
                independent_wins(self.cols, {"safe": test})

        paths = self.trial["traces"][REGIONS["safe"]].astype(np.int8)
        independent_wins(self.cols, {"safe": paths})
        for a in (-2, 99, -1):
            bad = paths.copy()
            bad[0, 0, :, 0] = a
            reject(bad)
        bad = paths.copy()
        bad[0, 0, 0, 0] = (bad[0, 0, 0, 0] + 1) % 4
        reject(bad)
        bad = paths.copy()
        bad[0, 0, :, 1] = bad[0, 0, :, 0]
        reject(bad)


class Math(unittest.TestCase):
    def test_small_blockers(self):
        for req in range(1 << 5):
            for successes in ((7, 9, 26, 20), (15, 23, 27, 29, 30), (31,), (2, 3, 9, 0)):
                got = blocker(req, list(successes))
                correct = []
                for r in range(1, 6):
                    for group in combinations(bits(req), r):
                        z = sum(1 << i for i in group)
                        if all(z & ~mask for mask in successes):
                            correct.append(z)
                self.assertEqual(got, correct[0] if correct else 0)

    def test_observed_blocking_groups(self):
        from probefork import Retention, Table, check_retention

        data = json.loads(Path(__file__).with_name("conflicts.json").read_text())
        for key, row in data["examples"].items():
            with self.subTest(key=key):
                h = row["budget"]
                table = Table(N, tuple(row["columns"]))
                support = compare_support(row["columns"], h)
                self.assertEqual(len(support), row["attainable_sets"])
                maximum = max(x.bit_count() for x in support)
                best = [set(bits(x)) for x in support if x.bit_count() == maximum]
                self.assertCountEqual([sorted(x) for x in best], row["optimal_sets"])
                required = row["incumbent"]
                group = set(row["blocking_cases"])
                self.assertIn(sum(1 << i for i in required), support)
                self.assertTrue(group.issubset(required))
                self.assertTrue(all(not group.issubset(x) for x in best))
                # Every list of one fewer names is free, including lists
                # drawn from outside the particular reported group.
                for subset in combinations(required, len(group) - 1):
                    self.assertTrue(any(set(subset).issubset(x) for x in best))
                # Check the public integer-weight certificate in both orders.
                for first in ("keep", "total"):
                    result = Retention(table, required, first=first).proof(h)
                    self.assertTrue(check_retention(table, h, required, result, first=first))
                    cost = row["joint_cost"] if first == "keep" else 0
                    lost = row["forced_drops"] if first == "total" else 0
                    self.assertEqual(result["solved"], maximum - cost)
                    self.assertEqual(result["kept"], len(required) - lost)

    def test_direct_counterexample(self):
        result = example(5, 2)
        self.assertEqual(result["incumbent"], [0, 15])
        self.assertEqual(result["maximum"], 30)
        self.assertEqual(result["best_preserving"], 19)

    def test_paired_projection_controls(self):
        for pair, flips in [(symmetric(6, 2), 4), (sparse(6), 2)]:
            checked = check_pair(pair)
            self.assertEqual(len(checked["changed"]), flips)
            for j in (0, 1):
                func = pair.incumbent(j)
                expected = sum(1 << i for i in pair.protected)
                self.assertEqual(
                    follow(pair.n, pair.side(j), pair.b + 1, func, reject_waste=True), expected
                )

    def test_sparse_changed_names_can_both_win(self):
        # In the finite examples only the exchanged names could possibly
        # change inclusion price. The optimal set containing both proves
        # they are free in either arrangement.
        for b in (6, 7):
            device = sparse(b)
            changed = device.probes[0] ^ device.probes[1]
            values, _ = exact(device.n, device.side(0), b + 1, changed)
            self.assertEqual(values[0], device.n - 3)
            self.assertEqual(values[1], 2)

    def test_full_suffix_code(self):
        from .swapped import centers

        for b in range(6, 13):
            k = 1 << (b - 2 - (b - 1).bit_length())
            code = [x >> 1 for pair in centers(b, k) for x in pair]
            self.assertEqual(len(set(code)), 2 * k)
            self.assertTrue(all((x ^ y).bit_count() >= 3 for x, y in combinations(code, 2)))

    def test_inconsistent_forced_loss(self):
        def row(m):
            return np.array([m], dtype=np.uint32)

        counts = {k: row(3) for k in REGIONS}
        turns = {k: row(4) for k in REGIONS}
        quantities(counts, turns)
        counts["total"] = row(5)
        with self.assertRaisesRegex(ValueError, "inconsistent forced losses"):
            quantities(counts, turns)

    def test_paired_resampling(self):
        rng = np.random.default_rng(5)
        a = rng.integers(16, size=(3, 7, 4, 2))
        arms = (1, 3)
        result = resample(a, arms, draws=93, seed=41)
        rng = np.random.default_rng(41)
        seeds = rng.integers(3, size=(93, 3))
        systems = rng.integers(7, size=(93, 7))
        check = np.stack(
            [
                a[x][:, y][:, :, arms].mean((0, 1, 2)) / 16
                for x, y in zip(seeds, systems, strict=True)
            ]
        )
        np.testing.assert_allclose(
            [result["lo"], result["hi"]],
            np.quantile(check, [0.025, 0.975], axis=0),
            rtol=0,
            atol=1e-14,
        )

    def test_wrong_interval_or_seed_order(self):
        row = dict(value=1.0, lo=0.5, hi=1.3, by_seed=list(range(12)))
        example = dict(row, by_seed=" ".join(map(str, range(12))))
        self.assertEqual(check_effect(example, row, "same"), 0)
        for case in [
            dict(example, hi=1.2),
            dict(example, lo="nan"),
            dict(example, by_seed=" ".join(map(str, range(11, -1, -1)))),
        ]:
            with self.assertRaises(ValueError):
                check_effect(case, row, "mutated")


if __name__ == "__main__":
    unittest.main()
