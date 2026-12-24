"""Exhaustive small supports, independent row enumeration and malformed inputs."""

from __future__ import annotations

import copy
import unittest
from collections import Counter
from functools import cache
from itertools import combinations_with_replacement, product
from pathlib import Path
from random import Random
from unittest.mock import patch

from .check import _bound, check, load, score_deployment, verdict
from .search import generate


def from_words(left, right, m, b):
    def cols(words):
        return [sum((w >> j & 1) << i for i, w in enumerate(words)) for j in range(m)]

    return {"n": len(left), "budget": b, "columns": [cols(left), cols(right)]}


@cache
def trees(tests, height):
    # Every complete tree, including sequences containing deterministic tests.
    if height == 0:
        return (None,)
    trees_here = []
    for j in tests:
        rest = tuple(x for x in tests if x != j)
        for a, b in product(trees(rest, height - 1), repeat=2):
            trees_here.append((j, a, b))
    return tuple(trees_here)


def brute(words, m, b):
    signatures = Counter(words)
    forced = [0] * m
    for root in trees(tuple(range(m)), b):
        leaves = {}
        for word, weight in signatures.items():
            node = root
            name = 1
            while node is not None:
                j, zero, one = node
                bit = word >> j & 1
                node = one if bit else zero
                name = name * 2 + bit
            leaves[name] = 0 if name in leaves else weight
        forced[root[0]] = max(forced[root[0]], sum(leaves.values()))
    return forced


class Common(unittest.TestCase):
    def compare(self, left, right, m, b):
        problem = from_words(left, right, m, b)
        exact = list(map(sum, zip(brute(left, m, b), brute(right, m, b), strict=True)))
        for packed in (False, True):
            proof, info = generate(problem, packing=packed)
            audit = check(problem, proof)
            self.assertEqual(max(exact), info["lower"])
            self.assertEqual(max(exact), info["upper"])
            self.assertEqual(max(exact), audit["lower"])
            self.assertEqual(max(exact), audit["upper"])
            for j, opt in enumerate(exact):
                self.assertGreaterEqual(audit["by_action"][j], opt)
            root = check(problem, {**proof, "expand": []})
            self.assertEqual(root["upper"], info["initial"])
            for j, opt in enumerate(exact):
                self.assertGreaterEqual(root["by_action"][j], opt)

    def test_all_three_bit_supports(self):
        for mask in range(1, 256):
            left = [w for w in range(8) if mask >> w & 1]
            right = [(w & 3) | ((w & 1) << 2) for w in left]
            for b in (1, 2, 3):
                self.compare(left, right, 3, b)

    def test_local_on_all_small_multisets(self):
        for n in range(1, 7):
            for support in combinations_with_replacement(range(8), n):
                for h in (1, 2):
                    exact = max(brute(support, 3, h))
                    packed = _bound(Counter(support), h, True)
                    self.assertLessEqual(exact, packed)
                    self.assertLessEqual(packed, _bound(Counter(support), h, False))

    def test_weighted_random_nonpaired_menus(self):
        rng = Random(5507)
        for _ in range(48):
            n = rng.randrange(2, 17)
            arms = [[rng.randrange(16) for _ in range(n)] for _ in range(2)]
            self.compare(*arms, 4, 3)

    def test_anytime_limits(self):
        rng = Random(903605)
        for _ in range(16):
            arms = [[rng.randrange(32) for _ in range(15)] for _ in range(2)]
            task = from_words(*arms, 5, 3)
            for mode in (False, True):
                cert, info = generate(task, packing=mode)
                true = check(task, cert)["upper"]
                for budget in (0, 1, 3, 9):
                    partial, detail = generate(task, packing=mode, limit=budget)
                    interval = check(task, partial)
                    self.assertLessEqual(detail["generated"], budget)
                    self.assertLessEqual(interval["lower"], true)
                    self.assertGreaterEqual(interval["upper"], true)
                    self.assertLessEqual(len(partial["expand"]), budget)
                for goal in {0, 30, true, true - 1, min(true + 1, 30)}:
                    partial, detail = generate(task, packing=mode, target=goal)
                    interval = check(task, partial)
                    if goal <= true:
                        self.assertGreaterEqual(interval["lower"], goal)
                    else:
                        self.assertLess(interval["upper"], goal)
                    self.assertLessEqual(detail["generated"], info["generated"])


class NegativeControls(unittest.TestCase):
    def setUp(self):
        self.task = from_words([0, 1, 2, 4, 7], [0, 0, 2, 4, 7], 3, 2)
        self.cert = generate(self.task)[0]
        self.stop = [[[-1, -1] for _ in range(5)] for _ in range(2)]

    def test_recorded_example(self):
        folder = Path(__file__).resolve().parent
        task, paths, proof = [load(folder / f"{k}.json") for k in ("problem", "paths", "proof")]
        checked = verdict(task, paths, proof)
        self.assertEqual(checked["scores"], [6, 6])
        self.assertEqual(checked["gain_interval"], [1, 1])
        self.assertEqual(checked["verdict"], "strict_win")
        self.assertEqual(verdict(task, paths, {**proof, "expand": []})["verdict"], "unknown")
        altered = copy.deepcopy(paths)
        altered[1][0][0] = altered[0][0][0]
        with self.assertRaisesRegex(ValueError, "hidden information"):
            score_deployment(task, altered)

    def test_bad_proof(self):
        for extras in (
            {"lower": 0},
            {"q": []},
            {"trees": []},
            {"packing": 1},
            {"expand": [[True, 1, 5]]},
            {"expand": [[0, 1, 31]]},
            {"expand": [[0, 1, 9], [0, 1, 9]]},
            {"expand": [[-1, 1, 9]]},
            {"expand": [[0, 2, 4]]},
            {"expand": [[0, 1, -1]]},
        ):
            with self.assertRaises(ValueError):
                check(self.task, {**self.cert, **extras})
        for tree in (
            [3, None, None],
            [False, None, None],
            None,
            [0, [0, None, None], None],
            [0, None, [1, [2, None, None], None]],
        ):
            with self.assertRaises(ValueError):
                check(self.task, {**self.cert, "trees": [tree, tree]})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            check(self.task, {**self.cert, "trees": [[0, None, None], [1, None, None]]})
        with (
            self.assertRaisesRegex(ValueError, "duplicate JSON"),
            patch.object(Path, "read_text", return_value='{"a":4,"a":7}'),
        ):
            load("duplicate.json")

    def test_paths(self):
        self.assertEqual(score_deployment(self.task, self.stop), [0, 0])
        self.assertEqual(verdict(self.task, self.stop, self.cert)["verdict"], "no_win")
        for move in (True, 0.0, -2, 3):
            change = copy.deepcopy(self.stop)
            change[0][0][0] = move
            with self.assertRaises(ValueError):
                score_deployment(self.task, change)
        for action in ([0, 0], [-1, 0], [1]):
            change = copy.deepcopy(self.stop)
            change[0][0] = action
            with self.assertRaises(ValueError):
                score_deployment(self.task, change)
        for altered in ([0, -1], [1, -1]):
            change = copy.deepcopy(self.stop)
            change[1][1] = altered
            with self.assertRaisesRegex(ValueError, "hidden information"):
                score_deployment(self.task, change)
        invalid = copy.deepcopy(self.stop)
        invalid[0] = [[0, -1] for _ in range(5)]
        invalid[0][2][1] = 1
        with self.assertRaisesRegex(ValueError, "hidden information"):
            score_deployment(self.task, invalid)

    def test_input(self):
        for change in (
            {"n": False},
            {"n": 0},
            {"budget": True},
            {"budget": 0},
            {"columns": [[3], [4]]},
            {"columns": [[1, 2], [4, False]]},
            {"columns": [[1, 2], [4, 32]]},
            {"columns": [[], [0]]},
        ):
            with self.assertRaises(ValueError):
                generate({**self.task, **change})
        for limit in (True, -1, 1.0):
            with self.assertRaises(ValueError):
                generate(self.task, limit=limit)
        # An intrinsically ambiguous class counts as a complete resolution.
        flat = from_words([0, 0], [1, 1], 2, 2)
        self.assertEqual(score_deployment(flat, [[[-1, -1], [-1, -1]]] * 2), [2, 2])
        self.assertEqual(check(flat, generate(flat)[0])["lower"], 4)


if __name__ == "__main__":
    unittest.main()
