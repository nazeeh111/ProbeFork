"""Exercise the independent reference using uncompressed rows and tiny trees."""

import gzip
import hashlib
import importlib.util
import itertools
import json
import random
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("replica", ROOT / "tools" / "replicate.py")
replica = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replica)
PILOT = ROOT / "results" / "development" / "pilot.jsonl.gz"
PILOT_SHA256 = "ff47712dfad15c3d52a68cc8ce1199323db2bbabca44585c10da1f42b0d8f7db"


def tree(rows, budget, available, force=None):
    """Exhaustive recursion on candidate lists. Retain duplicate rows."""
    if not rows:
        return 0, 0
    if force is None and len(set(rows)) == 1:
        return len(rows), 0
    if budget == 0:
        return 0, 0
    options = [(0, 0)] if force is None else []
    for j in available if force is None else [force]:
        children = [tree([r for r in rows if r[j] == b], budget - 1, available - {j})
                    for b in "01"]
        options.append((sum(x for x, _ in children), len(rows) + sum(y for _, y in children)))
    return min(options, key=lambda x: (-x[0], x[1]))


def fixed(rows, budget):
    """Replay each ordered design per truth, checking all remaining transcripts."""
    depths = [None] * len(rows)
    trials = []
    for k in range(min(budget, len(rows[0])) + 1):
        for js in itertools.permutations(range(len(rows[0])), k):
            def agree(i, h, probes):
                return all(rows[i][j] == rows[h][j] for j in probes)

            indices = range(len(rows))
            solved = [i for i in indices if all(rows[i] == rows[h] or not agree(i, h, js)
                                                 for h in indices)]
            for i in solved:
                if depths[i] is None:
                    depths[i] = k
            cost = 0
            for i in indices:
                for completed in range(k):
                    possible = [h for h in indices if agree(i, h, js[:completed])]
                    if len({rows[h] for h in possible}) == 1:
                        break
                    if not any(h in solved for h in possible):
                        break
                    cost += 1
            trials.append((len(solved), cost))
    return min(trials, key=lambda x: (-x[0], x[1])), depths


class PlannerTests(unittest.TestCase):
    def test_exhaustive_small_panels(self):
        rng = random.Random(274)
        cases = [["", ""], ["01", "01"], ["01", "11", "11"],
                 ["000", "001", "010", "011", "100", "100"]]
        for _ in range(15):
            m = rng.randint(1, 4)
            cases.append([format(rng.randrange(1 << m), f"0{m}b") for _ in range(rng.randint(2, 8))])
        for rows in cases:
            actions = set(range(len(rows[0])))
            for budget in range(4):
                with self.subTest(rows=rows, budget=budget):
                    out = replica.Planner(rows).solve(budget, 0 if actions else None)
                    self.assertEqual((out["count"], out["cost"]), tree(rows, budget, actions))
                    self.assertEqual(((out["fixed_count"], out["fixed_cost"]), out["min_depth"]),
                                     fixed(rows, budget))
                    if actions:
                        expected = tree(rows, budget, actions - {0})
                        self.assertEqual((out["never"]["count"], out["never"]["cost"]), expected)
                    if budget and actions:
                        roots = [tree(rows, budget, actions, j) for j in sorted(actions)]
                        self.assertEqual(list(zip(out["root_scores"], out["root_costs"])), roots)
                        self.assertEqual(out["first"], dict(count=roots[0][0], cost=roots[0][1]))

    def test_fixed_cost_corresponds_to_the_reported_subset(self):
        for arm in ("plus","minus"):
            p=ROOT/"examples"/"optics"/f"switch-{arm}.json"
            rows=replica.simulate(json.loads(p.read_text()))
            out=replica.Planner(rows).solve(3, 4)
            self.assertEqual(out["fixed_subset"],sorted(out["fixed_order"]))
            self.assertEqual((out["fixed_count"],out["fixed_cost"]),(3,28))
            self.assertEqual(out["shortest_subset"],[0,1,4])
            order=out["fixed_order"]
            words=[tuple(row[j] for j in order) for row in rows]
            solved={i for i,w in enumerate(words) if words.count(w)==1}
            paid=0
            for i in range(16):
                for h in range(len(order)):
                    surviving={j for j,w in enumerate(words) if w[:h]==words[i][:h]}
                    if len(surviving)==1 or not surviving&solved:
                        break
                    paid+=1
            self.assertEqual((len(solved),paid),(3,28))

    def test_distinguish_failing_early_and_forced_cost(self):
        rows = ["000", "001", "010", "011", "100", "101", "110", "111"]
        result = replica.Planner(rows).solve(2, 0)
        self.assertEqual((result["count"], result["cost"], result["paths"]), (0, 0, [[]] * 8))
        self.assertEqual(result["root_costs"], [8, 8, 8])
        self.assertEqual(result["best_roots"], [0, 1, 2])
        self.assertIsNone(result["chosen_root"])

    def test_never_preserves_augmented_target(self):
        result = replica.Planner(["00", "01", "10", "10"]).solve(2, 1)
        self.assertEqual((result["count"], result["cost"]), (4, 6))
        self.assertEqual(result["never"], {"count": 2, "cost": 4})
        self.assertEqual(replica.Planner(["0", "0", "1", "1"]).solve(2)["count"], 4)

    def test_cost_breaks_success_tie_on_a_hopeless_branch(self):
        rows = [f"0{i:03b}" for i in range(8)] + ["1000"] * 4
        out = replica.Planner(rows).solve(2)
        self.assertEqual(out["root_scores"], [4] * 4)
        self.assertEqual(out["root_costs"], [12, 20, 20, 20])
        self.assertEqual((out["chosen_root"], out["count"], out["cost"]), (0, 4, 12))
        self.assertEqual(out["paths"], [[0]] * 12)
        self.assertEqual(out["certified"], [8, 9, 10, 11])


class SimulatorTests(unittest.TestCase):
    def test_gate_fanout_both_pins_and_polarity(self):
        panel = {
            "domain": "circuit",
            "apparatus": {"inputs": 2, "out": 4,
                          "gates": [["xor", 0, 1], ["and", 2, 1], ["or", 0, 3]]},
            "hypotheses": [{"site": 2, "stuck": 0}, {"site": 2, "stuck": 1},
                           {"site": 2, "pin": 0, "source": 1},
                           {"site": 3, "pin": 1, "source": 0}],
            "probes": [{"vector": v, "wire": j} for v in range(4) for j in (2, 3, 4)],
            "invert": [1, 0, 1] * 4,
        }
        expected = ["", "", "", ""]
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            expected[0] += f"10{1-a}"
            expected[1] += f"0{b}{1-(a|b)}"
            expected[2] += f"10{1-a}"
            expected[3] += f"{1-(a^b)}{(a^b)&a}{1-a}"
        self.assertEqual(replica.simulate(panel), expected)
        packed = [sum(int(row[j]) << i for i, row in enumerate(expected)) for j in range(12)]
        example = dict(panel=panel, id="test", budget=2, columns={"random": packed})
        self.assertEqual(replica.solve_record(example)["arms"]["random"]["rows"], expected)
        panel["invert"][3] = 0
        with self.assertRaisesRegex(ValueError, "random, row 0, probe 3"):
            replica.solve_record(example)

    def test_signed_apertures_and_threshold(self):
        panel = {
            "domain": "optics", "apparatus": {"radius": 2, "period": 4},
            "hypotheses": [{"sites": [[1, 0, 1]]}, {"sites": [[-1, 0, 1], [0, 0, -1]]}],
            "probes": [{"u": 1, "v": 0, "ref": [0, 2], "cut": c} for c in (1, 9, 10)],
            "invert": [0, 0, 1],
        }
        self.assertEqual(replica.simulate(panel), ["001", "111"])

    def test_named_optical_pairs(self):
        for name, counts, roots, gap in (
            ("fork", (16, 16, 16), ([1], [6]), 2),
            ("crossing", (14, 11, 15), ([8], [1, 10]), 1),
        ):
            data = replica.optical_pair(name, ROOT / "examples" / "optics")
            out = replica.solve_record(data, archived=False)
            arms = out["arms"]
            self.assertEqual(tuple(arms[a]["count"] for a in ("base", "left", "right")), counts)
            self.assertEqual(tuple(arms[a]["best_roots"] for a in ("left", "right")), roots)
            self.assertEqual(out["gap"], gap)

    def test_pinned_pilot(self):
        expected = {
            "pilot-00000": [(10, 48, 6), (6, 48, 5), (6, 48, 5), (10, 48, 7)],
            "pilot-00008": [(9, 48, 5), (8, 48, 5), (8, 48, 5), (9, 48, 6)],
            "pilot-00028": [(8, 40, 7), (7, 42, 6), (8, 48, 6), (8, 40, 7)],
        }
        if PILOT.exists():
            with PILOT.open("rb") as f:
                self.assertEqual(hashlib.file_digest(f, "sha256").hexdigest(), PILOT_SHA256)
            with gzip.open(PILOT) as f:
                source = {r["id"]: r for r in map(json.loads, f) if r["id"] in expected}
            for excerpt in PILOT_EXCERPTS:
                self.assertEqual(excerpt, {k: source[excerpt["id"]][k] for k in excerpt})
        for entry in PILOT_EXCERPTS:
            result = replica.solve_record(entry)["arms"]
            self.assertEqual([(result[k]["count"], result[k]["cost"], result[k]["fixed_count"])
                              for k in ("base", "left", "right", "control")],
                             expected.pop(entry["id"]))
        self.assertFalse(expected)

    def test_multiplicity_matters_even_after_collapsing(self):
        # For x=0 the changed bit's signed differences by multiplicity are
        # +1, -2, +1. Both unweighted and size-weighted sums vanish.
        base, left, right = [], [], []
        for x in (0, 1):
            for j, weight in enumerate([1, 2, 2, 3]):
                key = f"0{x}{j:02b}"
                y = x ^ (j in (1, 2))
                base.extend([key] * weight)
                left.extend([key + str(y)] * weight)
                right.extend([key + str(1 - y)] * weight)
        base.extend(["1000", "1000"])
        for mat in (left, right):
            mat.extend(["10000", "10001"])
        matrices = dict(base=base, left=left, right=right)
        with self.assertRaisesRegex(ValueError, "size_1"):
            replica.matching(matrices, 4)


# Exact JSON fields from three pilot records. Keep these checks runnable
# when the original development archive is absent from the distribution.
PILOT_EXCERPTS = (
    {
        "id": "pilot-00000",
        "budget": 3,
        "family": {
            "arms": {
                "control": [{"vector": 14, "wire": 42}, 1],
                "left": [{"vector": 72, "wire": 42}, 1],
                "right": [{"vector": 107, "wire": 42}, 1],
            },
            "base": {
                "apparatus": {
                    "gates": [
                        ["xor", 0, 6], ["or", 1, 4], ["or", 5, 2], ["xor", 6, 4], ["xor", 11, 3],
                        ["and", 8, 0], ["xor", 13, 6], ["and", 13, 1], ["and", 15, 8],
                        ["and", 11, 1], ["or", 17, 0], ["or", 9, 4], ["xor", 19, 7],
                        ["xor", 10, 8], ["and", 21, 2], ["xor", 9, 4], ["and", 23, 13],
                        ["and", 7, 9], ["or", 25, 10], ["and", 9, 4], ["or", 27, 12],
                        ["xor", 14, 13], ["or", 29, 4], ["or", 1, 6], ["and", 31, 1],
                        ["or", 12, 6], ["or", 33, 8], ["xor", 26, 24], ["xor", 28, 34],
                        ["xor", 22, 30], ["xor", 36, 16], ["xor", 38, 32], ["xor", 20, 39],
                        ["xor", 35, 18], ["xor", 41, 40], ["xor", 37, 42],
                    ],
                    "inputs": 8,
                    "out": 43,
                },
                "domain": "circuit",
                "hypotheses": [
                    {"site": 24, "stuck": 1}, {"site": 8, "stuck": 1}, {"site": 32, "stuck": 1},
                    {"site": 39, "stuck": 0}, {"site": 30, "stuck": 1}, {"site": 42, "stuck": 1},
                    {"site": 38, "stuck": 0}, {"site": 23, "stuck": 1}, {"site": 8, "stuck": 0},
                    {"site": 20, "stuck": 0}, {"site": 31, "stuck": 0}, {"site": 15, "stuck": 1},
                    {"site": 22, "stuck": 1}, {"site": 14, "stuck": 0}, {"site": 35, "stuck": 0},
                    {"site": 16, "stuck": 0},
                ],
                "invert": [1, 0, 0, 1, 0, 0],
                "probes": [
                    {"vector": 224, "wire": 43}, {"vector": 213, "wire": 43},
                    {"vector": 169, "wire": 43}, {"vector": 69, "wire": 43},
                    {"vector": 89, "wire": 43}, {"vector": 226, "wire": 43},
                ],
            },
            "slot": 3,
        },
        "columns": {
            "base": [31269, 16423, 34154, 40920, 60890, 31753],
            "control": [31269, 16423, 34154, 17929, 40920, 60890, 31753],
            "left": [31269, 16423, 34154, 2125, 40920, 60890, 31753],
            "right": [31269, 16423, 34154, 17985, 40920, 60890, 31753],
        },
    },
    {
        "id": "pilot-00008",
        "budget": 3,
        "family": {
            "arms": {
                "control": [{"vector": 71, "wire": 42}, 0],
                "left": [{"vector": 77, "wire": 42}, 0],
                "right": [{"vector": 192, "wire": 42}, 1],
            },
            "base": {
                "apparatus": {
                    "gates": [
                        ["or", 6, 5], ["xor", 3, 7], ["xor", 5, 4], ["xor", 6, 10], ["xor", 0, 9],
                        ["or", 1, 10], ["or", 5, 3], ["xor", 3, 5], ["xor", 15, 1], ["and", 3, 7],
                        ["or", 17, 11], ["and", 5, 0], ["xor", 19, 11], ["or", 1, 8],
                        ["and", 21, 7], ["or", 1, 10], ["xor", 23, 10], ["xor", 3, 11],
                        ["and", 25, 6], ["and", 7, 12], ["and", 27, 4], ["xor", 4, 5],
                        ["and", 29, 6], ["xor", 7, 8], ["xor", 31, 13], ["or", 4, 13],
                        ["xor", 33, 8], ["xor", 16, 24], ["xor", 20, 30], ["xor", 36, 18],
                        ["xor", 32, 26], ["xor", 38, 28], ["xor", 35, 37], ["xor", 34, 40],
                        ["xor", 39, 41], ["xor", 22, 42],
                    ],
                    "inputs": 8,
                    "out": 43,
                },
                "domain": "circuit",
                "hypotheses": [
                    {"site": 29, "stuck": 1}, {"site": 9, "stuck": 0}, {"site": 19, "stuck": 0},
                    {"site": 41, "stuck": 1}, {"site": 25, "stuck": 1}, {"site": 20, "stuck": 0},
                    {"site": 32, "stuck": 0}, {"site": 40, "stuck": 1}, {"site": 21, "stuck": 0},
                    {"site": 41, "stuck": 0}, {"site": 25, "stuck": 0}, {"site": 8, "stuck": 1},
                    {"site": 36, "stuck": 0}, {"site": 37, "stuck": 0}, {"site": 30, "stuck": 1},
                    {"site": 11, "stuck": 0},
                ],
                "invert": [1, 1, 0, 1, 0, 0],
                "probes": [
                    {"vector": 123, "wire": 43}, {"vector": 47, "wire": 43},
                    {"vector": 62, "wire": 43}, {"vector": 170, "wire": 43},
                    {"vector": 113, "wire": 43}, {"vector": 186, "wire": 43},
                ],
            },
            "slot": 2,
        },
        "columns": {
            "base": [57877, 40819, 16520, 54112, 58573, 40127],
            "control": [57877, 40819, 11094, 16520, 54112, 58573, 40127],
            "left": [57877, 40819, 12166, 16520, 54112, 58573, 40127],
            "right": [57877, 40819, 10590, 16520, 54112, 58573, 40127],
        },
    },
    {
        "id": "pilot-00028",
        "budget": 3,
        "family": {
            "arms": {
                "control": [{"vector": 202, "wire": 41}, 0],
                "left": [{"vector": 187, "wire": 42}, 0],
                "right": [{"vector": 149, "wire": 42}, 0],
            },
            "base": {
                "apparatus": {
                    "gates": [
                        ["and", 6, 1], ["xor", 8, 4], ["and", 9, 4], ["and", 9, 7], ["or", 5, 11],
                        ["xor", 12, 8], ["and", 0, 9], ["or", 5, 12], ["and", 15, 8],
                        ["xor", 11, 6], ["or", 17, 1], ["xor", 0, 13], ["xor", 19, 8],
                        ["xor", 4, 8], ["and", 21, 5], ["or", 14, 11], ["or", 23, 14],
                        ["or", 7, 1], ["and", 25, 10], ["or", 9, 3], ["and", 27, 2],
                        ["and", 13, 14], ["or", 29, 11], ["or", 11, 1], ["or", 31, 13],
                        ["or", 0, 3], ["and", 33, 4], ["xor", 28, 18], ["xor", 34, 24],
                        ["xor", 35, 30], ["xor", 32, 16], ["xor", 36, 22], ["xor", 37, 38],
                        ["xor", 20, 39], ["xor", 41, 40], ["xor", 42, 26],
                    ],
                    "inputs": 8,
                    "out": 43,
                },
                "domain": "circuit",
                "hypotheses": [
                    {"site": 10, "stuck": 1}, {"site": 30, "stuck": 1}, {"site": 20, "stuck": 1},
                    {"site": 22, "stuck": 1}, {"site": 31, "stuck": 1}, {"site": 12, "stuck": 1},
                    {"site": 34, "stuck": 1}, {"site": 26, "stuck": 0}, {"site": 18, "stuck": 1},
                    {"site": 39, "stuck": 0}, {"site": 8, "stuck": 0}, {"site": 37, "stuck": 0},
                    {"site": 40, "stuck": 0}, {"site": 15, "stuck": 0}, {"site": 20, "stuck": 0},
                    {"site": 34, "stuck": 0},
                ],
                "invert": [1, 1, 1, 1, 0, 1],
                "probes": [
                    {"vector": 247, "wire": 43}, {"vector": 239, "wire": 43},
                    {"vector": 231, "wire": 43}, {"vector": 108, "wire": 43},
                    {"vector": 107, "wire": 43}, {"vector": 50, "wire": 43},
                ],
            },
            "slot": 1,
        },
        "columns": {
            "base": [17904, 14405, 15429, 44981, 50104, 19138],
            "control": [17904, 16968, 14405, 15429, 44981, 50104, 19138],
            "left": [17904, 37380, 14405, 15429, 44981, 50104, 19138],
            "right": [17904, 34828, 14405, 15429, 44981, 50104, 19138],
        },
    },
)


if __name__ == "__main__":
    unittest.main()
