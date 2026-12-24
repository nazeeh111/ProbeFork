"""Discriminating checks for the independent verifier. No fitted weights needed."""

from fractions import Fraction
from itertools import permutations
from unittest import TestCase

import numpy as np

from .estimates import information, interval
from .features import rebuild
from .inputs import Pair, fixed, seven, solve
from .replay import choices, decisions


def scalar(words, order, h, policy, replan):
    """Direct traversal on row tuples for greedy rules and an all-tied policy."""
    if h == 0 or len(words) == 1:
        return -1, int(len(words) == 1), 0
    candidates = []
    for j in order:
        yes = tuple(w for w in words if w & (1 << j))
        no = tuple(w for w in words if not w & (1 << j))
        side = min(len(yes), len(no))
        if not side:
            continue
        if replan:
            success = sum(scalar(s, order, h - 1, policy, False)[1] for s in (yes, no))
            key = success, side
        elif policy == "last" and h == 1:
            key = (len(yes) == 1) + (len(no) == 1), side
        else:
            key = 0, side if policy != "tied" else 0
        candidates.append((key, j, yes, no))
    _, choice, a, b = max(candidates, key=lambda item: item[0])
    first, second = (scalar(s, order, h - 1, policy, replan) for s in (a, b))
    return choice, first[1] + second[1], len(words) + first[2] + second[2]


class TransferTests(TestCase):
    @classmethod
    def setUpClass(cls):
        graphs, cls.bank = rebuild(seven())
        cls.g = graphs[38]

    def test_control_values(self):
        controls = information([self.g])
        self.assertEqual(controls["oracle"], Fraction(7, 76))
        self.assertEqual(controls["fixed"], Fraction(1, 38))
        self.assertEqual(controls["full"], Fraction(7, 76))
        self.assertEqual(controls["shared"], Fraction(3, 38))
        self.assertEqual(controls["restricted"], Fraction(3, 38))
        self.assertEqual(controls["full_unordered"], 0)
        self.assertEqual(controls["restricted_unordered"], 1)
        self.assertTrue((self.g.ids[1, 0] == self.g.ids[1, 1]).all())
        self.assertTrue(np.array_equal(self.g.ids[0, 0, :-1], self.g.ids[0, 1, :-1]))
        self.assertNotEqual(self.g.ids[0, 0, -1], self.g.ids[0, 1, -1])

    def test_decisions_from_literal_trees(self):
        labels = ("entropy", "last", "tied")
        ties = choices(self.g, np.zeros((1, len(self.bank)), dtype="f4"), labels)
        orders = list(permutations(range(7)))
        for policy, result in zip(labels, decisions(self.g, ties), strict=True):
            for i in (0, 72, 271, 1485, 2214, 4271, 5039):
                for arm, words in enumerate(self.g.pairs[0].words):
                    expected = tuple(
                        x
                        for replan in (False, True)
                        for x in scalar(words, orders[i], 3, policy, replan)
                    )
                    self.assertEqual(tuple(map(int, result[arm, i])), expected)

    def test_stop_costs_and_ties_on_every_order(self):
        # This small control has singleton branches before the third purchase.
        words = (0, 1, 3, 5, 7, 9)
        cols = tuple(sum(1 << i for i, w in enumerate(words) if (w >> j) & 1) for j in range(4))
        q, cost = solve(sum(1 << w for w in words), 4)
        both = (words, words)
        sample = Pair(6, 1, (cols, cols), both, (q, q), (cost, cost), fixed(both, 4))
        graphs, x = rebuild({6: [sample]})
        g = graphs[6]
        labels = ("entropy", "last", "tied")
        ties = choices(g, np.zeros((1, len(x)), dtype="f4"), labels)
        for policy, result in zip(labels, decisions(g, ties), strict=True):
            for i, order in enumerate(permutations(range(4))):
                expected = tuple(
                    item for plan in (False, True) for item in scalar(words, order, 3, policy, plan)
                )
                self.assertEqual(tuple(map(int, result[0, i])), expected)
            self.assertLess(result[..., 2].min(), 18)

    def test_reject_swapped_edges_and_wrong_feature_mask(self):
        g = self.g
        size = len(g.h)
        nodes = np.column_stack((g.stop, np.dstack((g.balance, g.to)).reshape(size, -1))).astype(
            "i4"
        )
        owner, live, _ = zip(*g.index, strict=True)
        arrays = {
            "owner": np.array(owner, dtype="i4"),
            "live": np.array(live, dtype="u8"),
            "h": g.h,
            "nodes": nodes,
            "q": np.array(g.pairs[0].q, dtype="i2"),
            "features": g.ids.copy(),
            "columns": np.array(g.pairs[0].menus, dtype="u8"),
            "optimum_cost": np.array(g.pairs[0].cost, dtype="i2"),
            "last": ((g.h[:, None] == 1) & (g.balance == 1)).astype("i2"),
            "fixed": np.ones(2, dtype="i2"),
            "weights": np.ones(1, dtype="i8"),
        }
        g.check(arrays)
        nodes[0, [2, 3]] = nodes[0, [3, 2]]
        with self.assertRaisesRegex(ValueError, "observation update"):
            g.check(arrays)
        nodes[0, [2, 3]] = nodes[0, [3, 2]]
        arrays["features"][1, 0] = g.ids[0, 0]
        with self.assertRaisesRegex(ValueError, "feature"):
            g.check(arrays)

    def test_optimizer_resampling_uses_two_stream_segments(self):
        values = [Fraction(i * i, 1009) for i in range(12)]
        first = interval(values, False)
        second = interval(values, True)
        self.assertEqual(first["estimate"], second["estimate"])
        self.assertNotEqual((first["lo"], first["hi"]), (second["lo"], second["hi"]))
        self.assertEqual(first, interval(values, False))
