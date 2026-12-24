"""Independently aggregate the exact policy replay, including all crossed intervals."""

from __future__ import annotations

import csv
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np

from .common import BASES, COHORTS, SEEDS, SOURCE, digest, object_hash, require
from .deployment import METHODS, METRICS, policy_records

EFFECTS = (
    "available",
    "certified",
    "unsupported",
    "reward",
    "valid",
    "identified",
    "ambiguous",
    "exact_set",
)
PAIRS = (
    ("priority", "signed"),
    ("priority", "peer"),
    ("paired", "priority"),
    ("priority", "evidence"),
)
PRIMARY = ("available", "certified")
DRAWS = 10_000
TOLERANCE = 2e-13


def rows(folder, table, n):
    with (folder / "tables" / f"{table}.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate field")
        items = list(reader)
    require(
        len(items) == n and all(None not in r and None not in r.values() for r in items),
        f"incomplete {table}",
    )
    return items


def lookup(items, *keys):
    table = {tuple(r[k] for k in keys): r for r in items}
    require(len(table) == len(items), f"duplicate cells {keys}")
    return table


def bootstrap(arr):
    """Resample whole systems independently of model seeds.

    Apply common seed multiplicities to all 80 cells at once, then use a
    literal list of system indices with replacement. No floating point
    fractions are formed until all observations of a draw have been summed.
    """
    n, p = arr.shape[:2]
    require(n == 12 and arr.shape[2:] == (10, 8), "invalid crossed design")
    rng = np.random.default_rng(81281)
    row = rng.integers(0, n, size=(DRAWS, n))
    col = rng.integers(0, p, size=(DRAWS, p))
    counts = np.zeros((DRAWS, n))
    np.add.at(counts, (np.arange(DRAWS)[:, None], row), 1)
    batch = 80
    result = np.empty((DRAWS, 10, 8))
    cells = arr.reshape(n, -1).astype(float)
    for ix in range(0, DRAWS, batch):
        region = slice(ix, ix + batch)
        totals = (counts[region] @ cells).reshape(-1, p, 80)
        sampled = np.take_along_axis(totals, col[region, :, None], axis=1)
        result[region] = sampled.sum(1).reshape(-1, 10, 8)
    for k in (0, 1, 49, 78, 80, DRAWS - 1):
        direct = arr[np.ix_(row[k], col[k])].sum((0, 1))
        require(np.array_equal(result[k], direct), "resample axes drifted")
    return result / (n * p * 64)


def effects(cohort, counts, archive):
    raw = counts[:, :, :10, :][:, :, :, list(map(METRICS.index, EFFECTS))]
    per_seed = raw.mean(1) / 64
    draws = bootstrap(raw)
    focal = []
    largest = 0.0
    for scope, pair, metric in product(("average", *BASES), PAIRS, EFFECTS):
        x, y = pair
        match = archive[(cohort, scope, x, y, metric)]
        ids = [METHODS.index(f"{base}-{x}") for base in BASES if scope in (base, "average")]
        alt = [METHODS.index(f"{base}-{y}") for base in BASES if scope in (base, "average")]
        k = EFFECTS.index(metric)
        tx = per_seed[:, ids, k].mean(1)
        ref = per_seed[:, alt, k].mean(1)
        samples = draws[:, ids, k].mean(1) - draws[:, alt, k].mean(1)
        planned = (
            cohort == "fresh"
            and scope == "average"
            and x == "priority"
            and y == "signed"
            and metric in PRIMARY
        )
        level = 0.975 if planned else 0.95
        lo, hi = np.percentile(samples, [1.25, 98.75] if planned else [2.5, 97.5])
        goals = dict(
            primary=int(planned),
            level=level,
            x_rate=tx.mean(),
            y_rate=ref.mean(),
            diff=(tx - ref).mean(),
            lo=lo,
            hi=hi,
        )
        require(
            set(match) == set(goals) | {"cohort", "reader", "x", "y", "metric", "seed_differences"},
            "changed analysis fields",
        )
        ours = [*goals.values(), *(tx - ref)]
        theirs = [
            *(float(match[key]) for key in goals),
            *map(float, match["seed_differences"].split()),
        ]
        err = np.max(np.abs(np.asarray(ours) - np.asarray(theirs)))
        require(err < TOLERANCE, f"effect disagreement {cohort, scope, pair, metric} {err}")
        largest = max(largest, float(err))
        if planned:
            focal.append(dict(metric=metric, **goals))
            print(metric, tx.mean(), ref.mean(), (tx - ref).mean(), lo, hi, flush=True)
    return focal, largest


def identities(matrix):
    """A valid certificate is always paid, an invalid claim is never paid."""
    by = {k: matrix[:, :, :, j] for j, k in enumerate(METRICS)}
    v, r, c = by["valid"], by["reward"], by["certified"]
    require(np.array_equal(v, c + by["unresolved"]), "validity partition")
    require(np.array_equal(c, by["identified"] + by["ambiguous"]), "certificate partition")
    require(np.array_equal(c + by["missed"], by["available"]), "evidence partition")
    require(np.array_equal(c + v - 64, r), "signed grade")
    require(np.all(v + by["unsupported"] + by["invalid_refusal"] == 64), "rejection partition")
    require(np.all(v <= by["exact_set"]), "set consistency")


def sensitivity(matrix):
    """Post-design influence of dropping a seed, or one seed and one system.

    These extrema describe the analyzed sample. They are not intervals for a
    population mean and they play no part in the planned uncertainty estimates.
    """
    n, p = matrix.shape[:2]
    priority = [METHODS.index(f"{b}-priority") for b in BASES]
    signed = [METHODS.index(f"{b}-signed") for b in BASES]
    summary = {}
    for k in (*PRIMARY, "missed"):
        col = METRICS.index(k)
        cell = (matrix[:, :, priority, col] - matrix[:, :, signed, col]).sum(2)
        total = cell.sum()
        by_seed = cell.sum(1)
        by_system = cell.sum(0)
        remainder = total - by_seed[:, None] - by_system[None, :] + cell
        per = 64 * len(BASES)
        a = (total - by_seed) / (per * (n - 1) * p)
        b = remainder / (per * (n - 1) * (p - 1))
        summary[k] = dict(
            mean=float(total / (n * p * per)),
            positive_seeds=int((by_seed > 0).sum()),
            tied_seeds=int((by_seed == 0).sum()),
            negative_seeds=int((by_seed < 0).sum()),
            drop_one_seed=[float(a.min()), float(a.max())],
            drop_one_seed_and_system=[float(b.min()), float(b.max())],
        )
    return summary


def verify(folder=SOURCE, work=None):
    from .deployment import audit
    from .transitions import compare

    universal = lookup(rows(folder, "readers", 12 * 11), "seed", "mode")
    passed = {m: 0 for m in METHODS}
    for seed in SEEDS:
        _, checks = policy_records(folder, seed)
        for name, (failure, value, margin) in checks.items():
            row = universal[str(seed), name]
            require(
                row["failure"] == failure
                and int(row["universal"]) == int(failure == "none")
                and int(row["size_or_mismatch"]) == value,
                "reader label",
            )
            require(all(Fraction(row[k]) == v for k, v in margin.items()), "exact affine margins")
            passed[name] += failure == "none"
    estimates = lookup(rows(folder, "contrasts", 192), "cohort", "reader", "x", "y", "metric")
    seeds = lookup(rows(folder, "seedwise", 264), "cohort", "mode", "seed")
    rates = lookup(rows(folder, "rates", 22), "cohort", "mode")
    baselines = lookup(rows(folder, "reference", 2), "cohort")
    peaks = []
    primary = []
    summaries = []
    influence = {}
    paired = {}
    for name, (_, p) in COHORTS.items():
        with (folder / "reference" / f"{name}.csv").open(newline="") as f:
            ref = list(csv.DictReader(f))
        tested = baselines[(name,)]
        require(int(tested["trials"]) == 64 * p, "reference denominator")
        for k in ("exact", "fixed", "entropy"):
            target = sum(int(r[k]) for r in ref) / (64 * p)
            require(abs(target - float(tested[k])) < TOLERANCE, f"reference rate {name}/{k}")
        values = []
        for seed in SEEDS:
            if work is None:
                block, summary = audit(folder, seed, name)
            else:
                report = json.loads((work / f"{name}-{seed}.json").read_text())
                summary = report["summary"]
                block = np.asarray(report["cells"])
                require(
                    block.shape == (p, 11, 13) and object_hash(block.tolist()) == summary["counts"],
                    "stale cached counts",
                )
                require(
                    summary["sha256"] == digest(folder / "evaluation" / f"{name}-{seed}.npz"),
                    "archive changed since policy replay",
                )
            require(
                np.all(
                    block[:, :, METRICS.index("available")]
                    <= np.asarray([int(r["exact"]) for r in ref]).reshape(p, 4).sum(1)[:, None]
                ),
                "above exact",
            )
            values.append(block)
            summaries.append(summary)
            for i, method in enumerate(METHODS):
                row = seeds[name, method, str(seed)]
                require(
                    set(row) == {"cohort", "seed", "mode", "trials", *METRICS}
                    and int(row["trials"]) == p * 64
                    and [int(row[k]) for k in METRICS] == block[:, i].sum(0).tolist(),
                    f"per-seed disagreement {name} {method} {seed}",
                )
        matrix = np.stack(values)
        identities(matrix)
        influence[name] = sensitivity(matrix)
        paired[name] = compare(folder, name, matrix)
        total = paired[name]["both"]
        for metric, field in (("available", "net_conclusive"), ("certified", "net_certified")):
            require(
                total[field] / total["total"] == influence[name][metric]["mean"], "effect identity"
            )
        for i, method in enumerate(METHODS):
            row = rates[name, method]
            require(int(row["trials"]) == p * 64 * 12, "rate denominator")
            err = abs(
                matrix[:, :, i].mean((0, 1)) / 64 - np.asarray([float(row[k]) for k in METRICS])
            )
            require(err.max() < TOLERANCE, f"pooled disagreement {method}")
            peaks.append(float(err.max()))
        focus, peak = effects(name, matrix, estimates)
        primary.extend(focus)
        peaks.append(peak)
    require(len(primary) == 2, "planned contrast roster")
    return dict(
        primary=primary,
        sensitivity=influence,
        transitions=paired,
        models_with_universal_reports=passed,
        contrasts=192,
        trials=sum(r["episodes"] for r in summaries),
        tolerance=TOLERANCE,
        peak=max(peaks),
        archives=summaries,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=SOURCE)
    parser.add_argument("--work", type=Path, help="internal cached counts from the policy replay")
    parser.add_argument("--write", type=Path)
    a = parser.parse_args()
    summary = verify(a.folder, a.work)
    print(summary["trials"], "trials, largest discrepancy", summary["peak"])
    if a.write:
        with a.write.open("x") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write("\n")
