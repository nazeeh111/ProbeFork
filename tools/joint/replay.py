"""Independently recalculate the actions, report fields and proof rewards.

This checker uses no policy, solver, simulator, or training implementation.
It represents a panel as integer words. The measurement ranking uses the
squared *signed* response, an equivalent form of the soft split balance.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

EXPECTED = {
    "matched": (1536, 16, 7),
    "optics": (320, 16, 7),
    "wide": (96, 22, 10),
    "circuit": (160, 16, 7),
    "rewire": (128, 16, 7),
}
METHODS = ("count", "pattern", "row", "frozen", "blind", "initial")
RUNS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)


def demand(ok, msg):
    if not ok:
        raise ValueError(msg)


def normalize(values):
    rational = list(map(Fraction, values))
    multiplier = math.lcm(*(x.denominator for x in rational))
    return tuple(int(x * multiplier) for x in rational)


class CrossCheck:
    def __init__(self, saved, *, blind):
        params = saved["params"]
        self.blind = blind
        for t, row in zip(params["temperatures"], saved["heads"], strict=True):
            demand(
                all(
                    math.isclose(math.exp(t * i), u, rel_tol=2e-15, abs_tol=0.0)
                    for i, u in enumerate(row)
                ),
                "inconsistent normalization cache",
            )
        self.w, self.v = map(normalize, saved["heads"])
        self.gains = list(map(normalize, params["scales"]))
        self.include = [v >= 0 for v in params["membership"]]
        self.label = normalize(params["verdict"])

    def decide(self, words, observed, purchased, ntests, ahead):
        d = [0 if self.blind else ((w ^ observed) & purchased).bit_count() for w in words]
        a = [self.w[i] for i in d]
        b = [self.v[i] for i in d]
        left, right = sum(a), sum(b)
        g, h = self.gains[ahead - 1]
        ga, gb = g * right * right, h * left * left
        least = math.inf
        choose = None
        for i, test in enumerate(ntests):
            if purchased & (1 << i):
                continue
            dl = dr = 0
            for j in test:
                dl += a[j]
                dr += b[j]
            imbalance = ga * (left - 2 * dl) ** 2 + gb * (right - 2 * dr) ** 2
            if imbalance < least:
                least, choose = imbalance, i
        return choose

    def claim(self, words, observed, purchased, width):
        distances = [((w ^ observed) & purchased).bit_count() for w in words]
        mask = sum(1 << i for i, d in enumerate(distances) if self.include[d])
        members = [w for w, d in zip(words, distances, strict=True) if self.include[d]]
        total = max(1, len(members))
        a, b, c, d, e, f, g = self.label
        scores = [a * total + b, c * total + d]
        minority = []
        for j in range(width):
            diff = sum(1 - 2 * ((w >> j) & 1) for w in members)
            split = (len(members) - abs(diff)) // 2
            minority.append(split)
            scores.append(e * total + f + g * total * split)
        code = scores.index(max(scores))
        if [i for i, d in enumerate(distances) if d == 0] != [
            i for i in range(len(words)) if mask & 1 << i
        ]:
            score = -1
        elif code == 0:
            score = 1 if len(members) == 1 else -1
        elif code == 1:
            score = 1 if len(members) > 1 and len(set(members)) == 1 else -1
        else:
            score = 0 if minority[code - 2] > 0 else -1
        return mask, code, score


def traces(weights, support, h, paths, claims):
    words, ntests = support
    width = len(ntests)
    # A single measurement key is shared by all rows taking that action.
    visited = {}
    leaves = {}
    for word, history, announced in zip(words, paths, claims, strict=True):
        purchased = observed = 0
        for step in range(h):
            key = (purchased, observed)
            if key not in visited:
                visited[key] = weights.decide(words, observed, purchased, ntests, h - step)
            byte = int(history[step])
            j = byte & 127
            demand(
                j == visited[key] and ((word >> j) & 1) == (byte >> 7),
                "non-reproducible measurement",
            )
            purchased |= 1 << j
            observed |= (byte >> 7) << j
        demand(all(t == 255 for t in history[h:]), "extra measurement")
        key = purchased, observed
        if key not in leaves:
            leaves[key] = weights.claim(words, observed, purchased, width)
        demand(tuple(announced) == leaves[key], "report or reward differs from exact replay")
    return len(visited), len(leaves)


def library(name):
    import gzip

    n_systems, n, width = EXPECTED[name]
    f = Path(__file__).resolve().parents[2] / "results/datasets" / f"{name}.jsonl.gz"
    with gzip.open(f, "rt") as stream:
        rows = [json.loads(x) for x in stream]
    demand(len(rows) == n_systems, "missing system")

    def pack(columns):
        demand(len(columns) == width and max(columns) < 2**n, "wrong public dimensions")
        words = tuple(
            sum((1 << j) if c & (1 << i) else 0 for j, c in enumerate(columns)) for i in range(n)
        )
        ntests = tuple(tuple(i for i, w in enumerate(words) if w & (1 << j)) for j in range(width))
        return words, ntests

    return [tuple(pack(row["columns"][a]) for a in ("left", "right")) for row in rows]


def audit(root, seed, name, design, *, methods=METHODS):
    weight_path = root / "deploy" / f"{seed}.json"
    weight = json.loads(weight_path.read_text())
    demand(tuple(sorted(weight)) == tuple(sorted(methods)), "wrong deployment roster")
    records = root / "evaluation" / f"{name}-{seed}.npz"
    with np.load(records, allow_pickle=False) as stream:
        d = {k: stream[k] for k in stream.files}
    demand(tuple(d["names"]) == methods and d["seed"] == seed, "archive identity")
    n = EXPECTED[name][1]
    shape = (len(methods), len(design), 2, 2, n)
    for k, t in (
        ("purchase", np.uint8),
        ("masks", np.uint32),
        ("claims", np.uint8),
        ("reward", np.int8),
    ):
        demand(
            d[k].dtype == t and d[k].shape == (shape + (4,) if k == "purchase" else shape),
            "invalid trace array",
        )
    queries = claims = 0
    for i, method in enumerate(methods):
        actor = CrossCheck(weight[method], blind=(method == "blind"))
        label = "count" if method in ("initial", "blind") else method
        check = json.loads((root / "training" / f"{label}-{seed}.json").read_text())
        demand(
            check["config"]["mode"] == label and check["config"]["seed"] == seed, "wrong checkpoint"
        )
        key = "initial" if method == "initial" else "weights"
        demand(weight[method]["params"] == check[key], "unrelated checkpoint")
        for j, pair in enumerate(design):
            for k, support in enumerate(pair):
                for b, h in enumerate((3, 4)):
                    index = (i, j, k, b)
                    final = zip(
                        *(d[x][index].tolist() for x in ("masks", "claims", "reward")), strict=True
                    )
                    q, r = traces(actor, support, h, d["purchase"][index].tolist(), final)
                    queries += q
                    claims += r
    return dict(
        seed=seed,
        cohort=name,
        decisions=queries,
        claims=claims,
        trials=int(d["reward"].size),
        sha256=sha256(records.read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=RUNS, default=RUNS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    panels = {
        k: library(k)
        for k in (["matched"] if args.pilot else ["optics", "circuit", "rewire", "wide"])
    }
    if args.pilot:
        panels["matched"] = panels["matched"][:8]
    for seed in (107,) if args.pilot else args.seeds:
        for name, design in panels.items():
            report = audit(args.folder, seed, name, design)
            print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
