"""Recompute all three retention tables from recorded decisions.

This inexpensive mode needs just NumPy 2. It checks closure, validity,
within-system trajectory consistency, claimed count identities and
bootstrap summaries. It does not validate policy optimality or the
origin of an action. Use the complete solver audit for those checks.

    python -B -m tools.keepcheck.tables
"""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import math

import numpy as np

from .scores import COHORTS, POLICIES, RESULTS, SEEDS, catalog, require
from .replay import N, REGIONS, archived, equal, independent_wins, record_paths, validate_header

DIR = RESULTS / "retention/tables"
METRICS = (
    "step_gain",
    "safe_gain",
    "step_loss",
    "zero_loss_gain",
    "cost",
    "forced_loss",
    "avoidable_loss",
)
FIELDS = ("outcomes", "seedwise", "effects")
BUDGETS = {"3": (0, 1), "4": (2, 3), "both": (0, 1, 2, 3)}


def quantities(wins, turns):
    start = wins["base"]
    results = {}

    def size(mask):
        return np.bitwise_count(mask).astype(np.int64)

    for k in REGIONS:
        retained = start & wins[k]
        results[k] = size(wins[k])
        results[k + "_added"] = size(wins[k]) - size(retained)
        results[k + "_lost"] = size(start) - size(retained)
        results[k + "_any_loss"] = (retained != start).astype(np.int64)
        if k in ("base", "step", "safe"):
            results[k + "_tests"] = turns[k]
        require(
            np.array_equal(results[k] - size(start), results[k + "_added"] - results[k + "_lost"]),
            "bad set difference",
        )
    results.update(
        step_gain=results["step_added"] - results["step_lost"],
        safe_gain=results["safe_added"],
        step_loss=results["step_lost"],
        zero_loss_gain=results["keep_added"],
        cost=results["total"] - results["keep"],
        forced_loss=results["total_lost"],
        avoidable_loss=results["keep"] - results["safe"],
    )
    require(all((r >= 0).all() for r in results.values()), "negative cost or count")
    for k in ("base", "safe", "keep"):
        require(not results[k + "_lost"].any(), f"lost a case with {k}")
    require((results["total"] >= results["step"]).all(), "exceeded optimum")
    require(
        np.array_equal(results["forced_loss"] == 0, results["cost"] == 0),
        "inconsistent forced losses",
    )
    require(
        (
            results["forced_loss"]
            <= results["step_lost"] + N * (results["step"] < results["total"])
        ).all(),
        "ordinary rollout is strictly better than minimum loss optimum",
    )
    return results


def read_rows(path, keys):
    result = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        require(
            len(reader.fieldnames) == len(set(reader.fieldnames)), f"duplicate field {path.name}"
        )
        for row in reader:
            require(None not in row and not any(v is None for v in row.values()), "wrong row width")
            key = tuple(row.pop(k) for k in keys)
            require(key not in result, f"duplicate row {path.name} {key}")
            result[key] = row
    return result


def check_effect(actual, expected, where):
    require(
        set(actual) == set(expected) == {"lo", "value", "hi", "by_seed"}, f"wrong fields {where}"
    )
    discrepancy = 0.0
    for key in expected:
        a, b = actual[key], expected[key]
        if key == "by_seed":
            a = list(map(float, a.split()))
            require(len(a) == len(b) == len(SEEDS), "wrong seed roster")
        else:
            a, b = [float(a)], [b]
        for got, want in zip(a, b, strict=True):
            err = abs(got - want)
            require(math.isfinite(err) and err <= 2e-14, f"{where} {key} {got} vs {want}")
            discrepancy = max(discrepancy, err)
    return float(discrepancy)


def resample(values, arms, draws=10000, seed=721013):
    """Reconstruct each bootstrap mean by summing observations selected by indices.

    values: seed x apparatus x [3L,3R,4L,4R] x metric. Keep each seed-system
    intersection intact and average both budgets inside the resampled units.
    """
    r, n = values.shape[:2]
    rng = np.random.default_rng(seed)
    run = rng.integers(r, size=(draws, r))
    sample = rng.integers(n, size=(draws, n))
    # Collapse the selected repeated measurements to integer totals first.
    cell = values[:, :, arms, :].sum(axis=2, dtype=np.int32)
    total = np.empty((draws, cell.shape[2]), dtype=np.int64)
    for i in range(0, draws, 64):
        sl = slice(i, i + 64)
        total[sl] = cell[run[sl, :, None], sample[sl, None, :]].sum(axis=(1, 2))
    denom = r * n * N * len(arms)
    ranked = np.sort(total, axis=0)

    def quantile(p):
        # Linear interpolation at (draws - 1) p, with p in fortieths.
        k, remainder = divmod((draws - 1) * p, 40)
        return ((40 - remainder) * ranked[k] + remainder * ranked[k + 1]) / (40 * denom)

    return {
        "lo": quantile(1),
        "hi": quantile(39),
        "value": cell.sum(axis=(0, 1)) / denom,
        "by_seed": cell.sum(axis=1).T * r / denom,
    }


def summarize(cohort, parts, tables):
    effects, outcomes, individuals = tables["effects"], tables["outcomes"], tables["seedwise"]
    idx = defaultdict(list)
    for i, p in enumerate(POLICIES):
        idx[p.partition(":")[0]].append(i)
    all_values = {k: np.stack([z[k] for z in parts], axis=2) for k in parts[0]}
    for name, positions in idx.items():
        if len(positions) > 1:
            require(
                tuple(int(POLICIES[i].split(":")[1]) for i in positions) == SEEDS,
                f"wrong seed order {name}",
            )
        if name == "smol":
            xs = np.stack([all_values[k][positions] for k in METRICS], axis=-1)
        for b, groups in BUDGETS.items():
            key = cohort, b, name
            if name == "smol":
                interval = resample(xs, groups)
                for j, measurement in enumerate(METRICS):
                    effects[(*key, measurement)] = {k: v[j] for k, v in interval.items()}
            rows = []
            for pos in positions:
                menus = COHORTS[cohort][0] * len(groups)
                totals = {f: int(v[pos][:, groups].sum()) for f, v in all_values.items()}
                row = {"menus": menus, "episodes": menus * N, **totals}
                rows.append(row)
                individuals[(*key, POLICIES[pos])] = row
            outcomes[key] = {"runs": len(rows), **{k: sum(t[k] for t in rows) for k in rows[0]}}


def compare(tables):
    result = {}
    largest = 0.0
    for name, expected in tables.items():
        keys = ["cohort", "budget", "policy"]
        if name != "outcomes":
            keys.append("model" if name == "seedwise" else "metric")
        got = read_rows(DIR / f"{name}.csv", keys)
        require(set(got) == set(expected), f"missing or extra {name} rows")
        for key, row in expected.items():
            if name == "effects":
                largest = max(largest, check_effect(got[key], row, str(key)))
            else:
                require({k: str(v) for k, v in row.items()} == got[key], f"{name} totals {key}")
        result[name] = len(got)
    return {
        "verified_rows": result,
        "draws_per_effect": 10000,
        "largest_absolute_error": largest,
        "maximum_permitted_error": 2e-14,
    }


def audit():
    tables = {k: {} for k in FIELDS}
    for cohort in COHORTS:
        entries = catalog(cohort)
        measurements = []
        for b in (3, 4):
            for arm in ("left", "right"):
                data = archived(cohort, b, arm)
                cols, _ = validate_header(data, cohort, b, arm, entries)
                paths = record_paths(data)
                wins, turns = independent_wins(cols, paths)
                equal(wins["base"], data["ret"]["base_wins"], "incumbent")
                observed = quantities(wins, turns)
                equal(
                    observed["total"],
                    np.broadcast_to(data["look"]["q"][:, 0], observed["total"].shape),
                    "unrestricted optimum",
                )
                measurements.append(observed)
        summarize(cohort, measurements, tables)
    return compare(tables)


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
