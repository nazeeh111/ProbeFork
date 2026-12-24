"""Optional differential comparison after checking the independent certificates."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .check import load, require
from .study import HERE, ROOT, STRESS, fields, inputs


def intervals(scores):
    """Resample rows and seeds directly, in bounded chunks, keeping every cross."""
    # scores contains integer excess certificates by training seed and system.
    seed_count, system_count = scores.shape
    rng = np.random.default_rng(81281)
    seeds = rng.integers(seed_count, size=(10000, seed_count))
    systems = rng.integers(system_count, size=(10000, system_count))
    totals = np.empty(10000, dtype=np.int64)
    for first in range(0, len(totals), 125):
        block = slice(first, first + 125)
        summed = scores[seeds[block]].sum(axis=1)
        totals[block] = np.take_along_axis(summed, systems[block], axis=1).sum(axis=1)
    return np.percentile(totals, [2.5, 97.5]) / (32 * scores.size)


def compare(folder, evidence):
    with gzip.open(evidence / "certificates.jsonl.gz") as f:
        records = [json.loads(line) for line in f]
    summary = json.loads((evidence / "summary.json").read_text(encoding="utf8"))
    selected, task, paths = next(inputs(folder, "stress-circuit"))
    require(selected == records[0]["id"] == "stress-circuit-00000", "example binding")
    require(task == load(HERE / "problem.json"), "example predictions")
    require(paths[fields().index("step_hybrid:101")] == load(HERE / "paths.json"), "example paths")
    require(load(HERE / "proof.json") == records[0]["methods"]["packing"]["proof"], "example proof")
    baseline = folder / "lookahead"
    with (baseline / "tables/realized.csv").open(encoding="utf8", newline="") as f:
        tables = list(csv.DictReader(f))
    for name, (budget, count, width) in STRESS.items():
        rows = [r for r in records if r["id"].startswith(name + "-")]
        require(len(rows) == count, "system count")
        expected = np.asarray([r["benchmark"]["full"]["by_action"] for r in rows], dtype=int)
        forced = np.zeros((count, width), dtype=int)
        direct = np.asarray([r["scores"] for r in rows], dtype=int)
        attainable = np.zeros(count, dtype=int)
        chosen = np.zeros(direct.shape[:2], dtype=int)
        for index, arm in enumerate(("left", "right")):
            path = baseline / "paths" / f"{name}-{budget}-{arm}.npz"
            with np.load(path, allow_pickle=False) as archive:
                require(archive["ids"].tolist() == [r["id"] for r in rows], "system identities")
                require(archive["names"].tolist() == summary["names"], "policy identities")
                values = archive["q"][:, 1:]
                forced += values
                attainable += values.max(axis=1)
                first = archive["traces"][:, :, 0, 0].T
                require(first.min() >= 0, "missing first purchases")
                chosen += np.take_along_axis(values, first, axis=1)
                scores = (archive["live"] == archive["cell"]).sum(axis=-1)
                require(np.array_equal(scores.T, direct[:, :, index]), "arm scores")
        require(np.array_equal(forced, expected), "common first-action values")
        common = [r["common"] for r in rows]
        require(np.array_equal(expected.max(axis=1), common), "DP versus proof")
        methods = summary[name]["deployments"]
        published = [r for r in tables if r["cohort"] == name and r["budget"] == str(budget)]
        require(
            len(published) == len(methods) and {r["policy"] for r in published} == methods.keys(),
            "published policy groups",
        )
        for r in published:
            p = methods[r["policy"]]
            idx = [
                i for i, label in enumerate(summary["names"]) if label.split(":")[0] == r["policy"]
            ]
            solved = direct[:, idx].sum(axis=-1)
            tail = chosen[:, idx] - solved
            require(tail.min() >= 0, "negative continuation loss")
            lo, hi = intervals(solved.T - np.asarray(common))
            for field, x in [
                ("level", 0.95),
                ("tail_loss", float(tail.mean()) / 32),
                ("optimal", float(attainable.mean()) / 32),
                ("lo", lo),
                ("hi", hi),
                ("shared", p["common"] / (32 * p["pairs"])),
                ("gain", p["gain"]),
                ("wins", p["strict"] / p["pairs"]),
            ]:
                require(abs(x - float(r[field])) < 1e-12, "published estimate")
        print(
            name,
            forced.size,
            "forced sums,",
            direct.size,
            "arm scores,",
            len(methods),
            "policy groups including intervals agree.",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--evidence", type=Path, default=HERE)
    args = parser.parse_args()
    compare(args.results, args.evidence)
