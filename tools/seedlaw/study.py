"""Load the two fixed sets of paired optimization-seed contrasts."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import lcm
from pathlib import Path

from .law import Law, require, sparse

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Study:
    folder: str
    population: str
    seeds: tuple[int, ...]
    comparisons: tuple[tuple[str, str], ...]
    protocol: str


BINDING = Study(
    "binding",
    "named",
    tuple(range(23101, 23117)),
    (("joint", "shared"), ("joint", "marginal"), ("joint", "total"), ("joint", "initial")),
    "6dbd636f1e6ffa1382eedfb269940a5e051174aab33dca5d9e598d4916ed2eb6",
)
POOLING = Study(
    "pooling",
    "paired",
    tuple(range(24201, 24225)),
    (
        ("next", "shared"),
        ("next", "mean"),
        ("next", "eligible"),
        ("next", "opposite"),
        ("max", "shared"),
        ("max", "mean"),
    ),
    "4a1e79549099a7d2ad83119491a127f89e8447c53011e3abd48c14df5efc1d09",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf8", newline="") as source:
        return list(csv.DictReader(source))


def score(study, records, mode):
    field = "view" if study == BINDING else "pool"
    view = {"shared": "", "initial": "joint"}.get(mode, mode)
    selected = [
        row
        for row in records
        if row["population"] == study.population
        and row["mode"] == mode
        and row["native"] == "True"
        and row[field] == view
    ]
    expected = ("",) if mode == "shared" else tuple(map(str, study.seeds))
    require(sorted(row["seed"] for row in selected) == list(expected), "seed roster")
    values = {}
    for row in selected:
        rate = Fraction(row["success_exact"])
        require(0 <= rate <= 1 and float(rate) == float(row["success"]), "certification rate")
        values[row["seed"]] = rate
    return [values["" if mode == "shared" else str(seed)] for seed in study.seeds]


def load(study):
    plan = ROOT / "experiments" / study.folder / "PROTOCOL.md"
    folder = ROOT / "results" / study.folder / "tables"
    paths = [folder / name for name in ("per_seed.csv", "contrasts.csv", "decision.json")]
    records = read_csv(paths[0])
    rows = [row for row in read_csv(paths[1]) if row["primary"] == "True"]
    decisions = json.loads(paths[2].read_bytes())
    require(digest(plan) == decisions["protocol"] == study.protocol, "protocol drift")
    require(decisions["population"] == study.population, "incorrect population")
    require(tuple((r["a"], r["b"]) for r in rows) == study.comparisons, "wrong family")
    laws = {}
    for row in rows:
        a, b = row["a"], row["b"]
        label = f"{a}-{b}"
        require(row.get("population", study.population) == study.population, "wrong contrast")
        diff = [
            x - y for x, y in zip(score(study, records, a), score(study, records, b), strict=True)
        ]
        require(diff == list(map(Fraction, row["by_seed"].split())), "different seed rates")
        mean = sum(diff) / len(diff)
        require(Fraction(row["exact"]) == mean and float(row["mean"]) == float(mean), "mean")
        edge = 40 * len(study.comparisons)
        require(float(row["level"]) == 1 - 2 / edge, "wrong nominal coverage")
        passed = decisions["positive"][b] if study == BINDING else decisions["decisions"][label]
        require(str(passed) == row["passed"] and passed == (float(row["lo"]) > 0), "decision")
        scale = lcm(*(value.denominator for value in diff))
        scores = tuple(int(value * scale) for value in diff)
        require(all(Fraction(k, scale) == v for k, v in zip(scores, diff, strict=True)), "units")
        laws[label] = (Law(scores, scale, edge), passed)
    return {path.name: digest(path) for path in [plan, *paths]}, laws


def report(study, exe=None):
    hashes, laws = load(study)
    rows = {}
    for label, (law, passed) in laws.items():
        cases = [law] + [
            Law(law.scores[:i] + law.scores[i + 1 :], law.scale, law.edge) for i in range(law.n)
        ]
        estimates = sparse(cases, exe) if study == BINDING else [case.packed() for case in cases]
        full, omitted = estimates[0], estimates[1:]
        require((full.lower > 0) == passed, "complete empirical bootstrap changed the decision")
        rows[label] = {
            "scale": law.scale,
            "counts": list(law.scores),
            "passed": passed,
            "full": [str(full.lower), str(full.upper), full.nonpositive],
            "positive_omissions": sum(low > 0 for low, _, _ in omitted),
            "omissions": {
                str(seed): [str(low), str(high), count]
                for seed, (low, high, count) in zip(study.seeds, omitted, strict=True)
            },
        }
    n = len(study.seeds)
    return {
        "inputs": hashes,
        "tail": str(Fraction(1, 40 * len(study.comparisons))),
        "ordered_resamples": n**n,
        "ordered_after_omission": (n - 1) ** (n - 1),
        "contrasts": rows,
    }
