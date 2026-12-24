"""Rebuild treatment contrasts from archived actions using NumPy only."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np

from .. import stats
from ..merge import load, write_npz
from ..provenance import arrays_digest
from .rules import (
    ARMS,
    BUDGETS,
    COHORTS,
    CONTRASTS,
    DRAWS,
    HERE,
    N,
    RNG,
    SEEDS,
    digest,
    path_names,
    policies,
    require,
    save_text,
    stages_for,
)

# Secondary comparisons are descriptive and have no inferential intervals.
OTHER = (
    ("ELX", "EIX"),
    ("ELX", "ECX"),
    ("ELX", "EOX"),
    ("ELX", "EEE"),
    ("ELX", "rollout"),
    ("ELX", "EED"),
    ("ELX", "ELD"),
    ("LLL", "EEE"),
    ("ELL", "LLL"),
    ("LLX", "LLL"),
    ("EEX", "EEE"),
    ("ELD", "rollout"),
)


def read_panel(folder, record, cohort, b, arm):
    file = f"{cohort}-{b}-{arm}.npz"
    data = load(folder / "paths" / file)
    require(record["panels"][file]["paths"] == arrays_digest(data, sorted(data)), f"paths {file}")
    count = COHORTS[cohort]["count"]
    require(list(data["ids"]) == [f"{cohort}-{i:05d}" for i in range(count)], "incorrect order")
    require(tuple(data["names"]) == policies(), "wrong policies")
    require(np.array_equal(data["stages"], stages_for(policies(), b)), "wrong stages")
    require(data["traces"].shape == (len(policies()), count, N, b), "trace dimensions")
    require(data["live"].shape == (len(policies()), count, N), "survivor dimensions")
    return data


def joint(folder, record, cohort):
    """Average within system first. Never treat a budget, arm or truth as a new system."""
    metrics = {}
    for b in BUDGETS:
        arms = [read_panel(folder, record, cohort, b, arm) for arm in ARMS]
        require(np.array_equal(arms[0]["slot"], arms[1]["slot"]), "different positions")
        same = arms[0]["columns"] == arms[1]["columns"]
        require(np.array_equal(~same, np.arange(7) == arms[0]["slot"][:, None]), "unmatched arms")
        metrics[b] = stats.avg(*(stats.outcomes(a) for a in arms))
    metrics["avg"] = stats.avg(*metrics.values())
    for value in metrics.values():
        require(
            np.array_equal(value["success"], value["identified"] + value["ambiguous"]),
            "certificate partition",
        )
        require(np.all(value["regret"] >= 0), "exceeded adaptive optimum")
    return metrics


def compare(delta, planned, *, deterministic=False):
    require(not (deterministic and planned), "all planned contrasts include trained policies")
    count = 1 if deterministic else len(SEEDS)
    require(
        delta.ndim == 2 and delta.shape[0] == count and np.isfinite(delta).all(),
        "expected a complete seed by system contrast",
    )
    by_seed = delta.mean(1)
    row = dict(
        replicates=count,
        difference=float(delta.mean()),
        positive=int((by_seed > 0).sum()),
        ties=int((by_seed == 0).sum()),
        negative=int((by_seed < 0).sum()),
        seed_min=float(by_seed.min()),
        seed_max=float(by_seed.max()),
        level="",
        low="",
        high="",
    )
    if planned:
        require(delta.shape[1] == COHORTS["aperture"]["count"], "wrong primary cohort size")
        tail = 0.05 / (2 * len(CONTRASTS))
        samples = stats.bootstrap(delta, draws=DRAWS, seed=RNG)
        low, high = np.quantile(samples, [tail, 1 - tail])
        row.update(level=1 - 2 * tail, low=float(low), high=float(high))
    return row, by_seed


def summarize(cohort, metrics, tables):
    names = policies()
    groups = stats.groups(names)
    pairs = tuple((a, b) for a, b, _ in CONTRASTS) + OTHER
    for budget, data in metrics.items():
        base = dict(cohort=cohort, budget=budget)
        for code, ix in groups.items():
            row = dict(**base, policy=code, models=len(ix))
            row.update((k, float(v[ix].mean())) for k, v in data.items())
            tables["policies"].append(row)
            for i in ix:
                s = names[i].partition(":")[2]
                item = dict(**base, policy=code, seed=s)
                item.update((k, float(v[i].mean())) for k, v in data.items())
                tables["seedwise"].append(item)
        for method, control in pairs:
            spec = method, control, budget
            planned = cohort == "aperture" and spec in CONTRASTS
            delta = data["success"][groups[method]] - data["success"][groups[control]]
            deterministic = len(groups[method]) == len(groups[control]) == 1
            row, by_seed = compare(delta, planned, deterministic=deterministic)
            item = dict(**base, method=method, control=control, planned=int(planned))
            tables["contrasts"].append(dict(**item, **row))
            for seed, d in zip(("",) if deterministic else SEEDS, by_seed, strict=True):
                tables["differences"].append(dict(**item, seed=seed, difference=float(d)))
            if planned:
                print("planned", spec, row, flush=True)


def run(folder, check=False):
    record = json.loads((folder / "evaluation.json").read_text())
    require(
        record["protocol"] == digest(HERE / "PROTOCOL.md")
        and record["cohorts"] == digest(HERE / "cohorts.json"),
        "protocol drift",
    )
    require(
        tuple(record["seeds"]) == SEEDS and set(record["panels"]) == set(path_names()),
        "wrong seeds or panels",
    )
    tables = {k: [] for k in ("policies", "seedwise", "contrasts", "differences")}
    outputs = folder / "tables"
    for cohort in COHORTS:
        metrics = joint(folder, record, cohort)
        summarize(cohort, metrics, tables)
        dest = outputs / f"{cohort}.npz"
        if check:
            require(dest.is_file(), f"missing joint arrays {cohort}")
        write_npz(
            dest,
            policies=np.array(policies()),
            budgets=np.array(BUDGETS),
            ids=np.array([f"{cohort}-{i:05d}" for i in range(COHORTS[cohort]["count"])]),
            **{key: np.stack([metrics[b][key] for b in BUDGETS]) for key in metrics["avg"]},
        )
    require(sum(r["planned"] for r in tables["contrasts"]) == len(CONTRASTS), "wrong family")
    for key, items in tables.items():
        stream = StringIO()
        writer = csv.DictWriter(stream, list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
        save_text(outputs / f"{key}.csv", stream.getvalue(), check)
        print(key, len(items))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)


if __name__ == "__main__":
    main()
