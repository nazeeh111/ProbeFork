"""Summarize the incidence experiment using fits and systems as sampling units."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .. import stats
from ..census import write_table
from ..merge import load, write_npz
from .policy import N
from .rules import (
    ARMS, BUDGETS, CLASSICAL, COHORTS, CONTROLS, DRAWS, GENERATOR, LEVEL, MODES,
    PROTOCOL, SEEDS, TRIAL, design, digest, require,
)


def validate_names(data, seeds):
    expected = [
        f"{mode}:{s}" for s in seeds for mode in ("initial", *MODES)
    ] + list(CLASSICAL)
    require(data["names"].tolist() == expected, "policy roster")
    require(tuple(data["arms"].tolist()) == ARMS, "arm roster")
    require(
        np.array_equal(
            np.take_along_axis(data["original"], data["perm"][:, None], axis=2), data["columns"]
        ),
        "test labels",
    )
    require(
        np.array_equal(np.sort(data["perm"], axis=1), np.tile(np.arange(7), (len(data["ids"]), 1))),
        "invalid test priorities",
    )
    return expected


def metrics(data, budget, seeds, systems):
    names = validate_names(data, seeds)
    m = len(names)
    live, tests, cell = data["live"], data["tests"], data["cell"]
    require(tests.shape == (2, m, systems, N, budget), "trajectory array")
    require(live.shape == (2, m, systems, N) and cell.shape == (2, systems, N), "terminal shape")
    require(
        (cell > 0).all() and ((live & cell[:, None]) == cell[:, None]).all(),
        "incompatible terminal claims",
    )
    require((tests >= -1).all() and (tests < 7).all(), "action domain")
    require(np.array_equal((tests >= 0).sum(-1), data["spent"]), "charge count")
    won = live == cell[:, None]
    singleton = (cell & (cell - 1)) == 0
    first = tests[..., 0, 0]
    require((tests[..., 0] == first[..., None]).all(), "anticipatory opening")
    q = data["q"]
    require(
        q.shape == (2, systems, 8) and np.array_equal(q[:, :, 1:].max(-1), q[:, :, 0]),
        "forced-action array",
    )
    openings = np.empty(first.shape, dtype=np.int32)
    for i in (0, 1):
        forced = q[i, np.arange(systems)[None], first[i] + 1]
        openings[i] = np.where(first[i] == -1, N * (cell[i, :, 0] == (1 << N) - 1), forced)
    require((won.sum(-1) <= openings).all(), "opening bound")
    require(np.array_equal(won[:, -1].sum(-1), q[:, :, 0]), "oracle mismatch")
    require(np.array_equal(won[:, -2].sum(-1), data["fixed"]), "fixed mismatch")
    result = dict(
        success=won.mean((0, 3)),
        identified=(won & singleton[:, None]).mean((0, 3)),
        ambiguous=(won & ~singleton[:, None]).mean((0, 3)),
        tests=data["spent"].mean((0, 3)),
        opening=openings.mean(0) / N,
        switch=(first[0] != first[1]).astype(float),
    )
    require(
        np.array_equal(result["identified"] + result["ambiguous"], result["success"]),
        "inconsistent certificates",
    )
    gap = q.sum(0)[:, 0] - q.sum(0)[:, 1:].max(-1)
    require((gap >= 0).all(), "negative forced loss")
    for j, name in enumerate(names):
        if name.startswith("pooled:"):
            require(not result["switch"][j].any(), "pooled switching")
    summary = dict(
        systems=systems, different_second_moments=int(data["distinct"].sum()),
        conflicting=int((gap > 0).sum()),
        shared_penalty=float(gap.mean() / (2 * N)),
        unavoidable_with_same_moments=float(gap[~data["distinct"]].sum() / (2 * N * systems)),
    )
    return result, summary


def contrast(control, cases, seeds, smoke=False):
    require(control in CONTROLS, "unknown contrast")
    require(
        cases.shape == (len(seeds), 8 if smoke else COHORTS["aperture"]["count"]),
        "expected seed by system contributions",
    )
    delta = cases.mean(1)
    a = dict(
        a="paired", b=control, difference=float(delta.mean()), median=float(np.median(delta)),
        positive=int((delta > 0).sum()), equal=int((delta == 0).sum()),
        negative=int((delta < 0).sum()), by_seed=" ".join(map(str, delta.tolist())),
    )
    if not smoke:
        require(tuple(seeds) == SEEDS, "incorrect uncertainty units")
        resamples = stats.bootstrap(cases, draws=DRAWS, seed=GENERATOR)
        q = (1 - LEVEL) / 2
        lo, hi = np.quantile(resamples, [q, 1 - q], method="linear")
        a.update(level=LEVEL, lo=float(lo), hi=float(hi))
    return a


def read_deployment(folder, record, cohort, b):
    name = f"{cohort}-{b}.npz"
    path = folder / "deploy" / name
    require(record["results"][name] == digest(path), "changed deployment file")
    return load(path)


def report(folder, cohort, count, record, tables, seeds, smoke, check):
    panels = [read_deployment(folder, record, cohort, b) for b in BUDGETS]
    for key in ("names", "arms", "ids", "perm", "original", "slot", "columns", "distinct"):
        require(np.array_equal(panels[0][key], panels[1][key]), "cross-budget change " + key)
    names, ids = panels[0]["names"], panels[0]["ids"]
    groups = stats.groups(names)
    scores = {}
    for b, panel in zip(BUDGETS, panels, strict=True):
        data, info = metrics(panel, b, seeds, count)
        scores[str(b)] = data
        tables["information"].append(dict(cohort=cohort, budget=b, **info))
    scores["avg"] = {k: (scores["3"][k] + scores["4"][k]) / 2 for k in scores["3"]}
    file = folder / "contributions" / (cohort + ".npz")
    require(not check or file.is_file(), "missing system contributions")
    write_npz(file, names=names, ids=ids, **scores["avg"])
    for budget, measures in scores.items():
        base = dict(cohort=cohort, budget=budget)
        for mode, which in groups.items():
            item = dict(**base, policy=mode, models=len(which), systems=count)
            item.update({k: float(v[which].mean()) for k, v in measures.items()})
            tables["policies"].append(item)
            for i in which:
                seed = str(names[i]).partition(":")[2]
                item = dict(**base, policy=mode, seed=seed)
                item.update({k: float(v[i].mean()) for k, v in measures.items()})
                tables["seedwise"].append(item)
    if cohort in ("training", "aperture"):
        x = scores["avg"]["success"]
        for other in CONTROLS:
            delta = x[groups["paired"]] - x[groups[other]]
            tables["contrasts"].append(contrast(other, delta, seeds, smoke))


def run(folder, *, smoke=False, check=False):
    design()
    seeds = TRIAL if smoke else SEEDS
    record = json.loads((folder / "evaluation.json").read_text())
    require(record["protocol"] == PROTOCOL and tuple(record["seeds"]) == seeds, "protocol")
    require(record["training"] == digest(folder / "tables/training.csv"), "training ledger")
    counts = {"training": 8} if smoke else {k: v["count"] for k, v in COHORTS.items()}
    require(
        {f"{k}-{b}.npz" for b in BUDGETS for k in counts} == set(record["results"]),
        "deployment coverage",
    )
    tables = defaultdict(list)
    for cohort, count in counts.items():
        if not smoke:
            path = folder / "data" / f"{cohort}.jsonl.gz"
            require(record["data"][cohort] == digest(path), "changed cohort")
        report(folder, cohort, count, record, tables, seeds, smoke, check)
    for key, rows in tables.items():
        p = folder / "tables" / f"{key}.csv"
        require(not check or p.is_file(), "missing table " + key)
        write_table(rows, p)
        print(key, len(rows), flush=True)
    if not smoke:
        decisions = dict(
            draws=DRAWS, rng=GENERATOR, level=LEVEL, protocol=PROTOCOL,
            positive={r["b"]: r["lo"] > 0 for r in tables["contrasts"]},
        )
        text = json.dumps(decisions, indent=2, sort_keys=True) + "\n"
        p = folder / "tables/decision.json"
        if check or p.exists():
            require(text == p.read_text(), "different decisions")
        else:
            with p.open("x", encoding="utf8") as f:
                f.write(text)
        print(decisions["positive"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, smoke=args.smoke, check=args.check)
