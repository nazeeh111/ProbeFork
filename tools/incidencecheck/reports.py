"""Verify all per-system contributions, estimates and planned decisions."""

from __future__ import annotations

import csv
import json

import numpy as np

from . import require
from .deployment import BASELINES, BUDGETS, archive, same
from .fit import PROTOCOL, SEEDS
from .inference import BASES, contrasts


def table(folder, stem, rows):
    path = folder / "tables" / (stem + ".csv")
    with path.open(encoding="utf8", newline="") as f:
        actual = list(csv.DictReader(f))
    require(len(actual) == len(rows), stem + " row count")
    for i, (record, expected) in enumerate(zip(actual, rows, strict=True)):
        require(set(record) == set(expected), stem + " fields")
        for k, target in expected.items():
            if k == "by_seed":
                ok = np.array_equal(np.array([float(z) for z in record[k].split()]), target)
            elif isinstance(target, float):
                ok = abs(float(record[k]) - target) <= 1e-13
            else:
                ok = record[k] == str(target)
            require(ok, f"{stem} row {i + 1} field {k}")


def outcomes(parts):
    x, y = parts

    def pooled(k):
        return (x[k] + y[k]) / 2

    return {
        "success": pooled("success"),
        "identified": pooled("identified"),
        "ambiguous": pooled("success") - pooled("identified"),
        "tests": pooled("tests"),
        "opening": pooled("forced"),
        "switch": (x["opening"] != y["opening"]).astype(float),
    }


def information(file):
    # The dynamic program and moment calculation have already checked these
    # arrays at both budgets and arms in the deployment replay.
    with np.load(file, allow_pickle=False) as source:
        a, b = source["q"]
        different = source["distinct"]
        ids = source["ids"]
    best_separate = a[:, 0] + b[:, 0]
    best_shared = (a[:, 1:] + b[:, 1:]).max(1)
    gap = best_separate - best_shared
    require((gap >= 0).all(), "negative common-opening loss")
    return ids, {
        "systems": len(ids),
        "different_second_moments": int(different.sum()),
        "conflicting": int(np.count_nonzero(gap)),
        "shared_penalty": float(gap.sum() / (32 * len(ids))),
        "unavoidable_with_same_moments": float(gap[~different].sum() / (32 * len(ids))),
    }


def verify(folder, panels, *, smoke=False):
    seeds = (408,) if smoke else SEEDS
    names = [f"{mode}:{s}" for s in seeds for mode in ("initial", "paired", "own", "pooled")]
    names.extend(BASELINES)
    groups = {}
    for i, p in enumerate(names):
        groups.setdefault(p.partition(":")[0], []).append(i)
    tabs = {name: [] for name in ("information", "policies", "seedwise", "contrasts")}
    primary = {}
    for cohort, by_budget in panels.items():
        scores = {}
        ids = None
        for b in BUDGETS:
            current, info = information(folder / "deploy" / f"{cohort}-{b}.npz")
            if ids is not None:
                same(ids, current, "system order")
            ids = current
            tabs["information"].append({"cohort": cohort, "budget": b, **info})
            scores[b] = outcomes(by_budget[b])
        scores["avg"] = {k: (scores[3][k] + scores[4][k]) / 2 for k in scores[3]}
        expected = {"ids": ids, "names": names, **scores["avg"]}
        source = archive(folder / "contributions" / (cohort + ".npz"))
        require(set(source) == set(expected), "contribution fields")
        for k, x in expected.items():
            same(source[k], x, f"{cohort} {k} contributions")
        for b, data in scores.items():
            for label, indices in groups.items():
                shared = {"cohort": cohort, "budget": b, "policy": label}
                tabs["policies"].append(
                    {
                        **shared,
                        "systems": len(ids),
                        "models": len(indices),
                        **{k: float(v[indices].mean()) for k, v in data.items()},
                    }
                )
                for i in indices:
                    tabs["seedwise"].append(
                        {
                            **shared,
                            "seed": names[i].partition(":")[2],
                            **{k: float(v[i].mean()) for k, v in data.items()},
                        }
                    )
        if cohort in ("training", "aperture"):
            if not smoke:
                primary = contrasts(by_budget)
            success = scores["avg"]["success"]
            for control in BASES:
                ds = (success[groups["paired"]] - success[groups[control]]).mean(1)
                line = {
                    "a": "paired",
                    "b": control,
                    "difference": float(ds.mean()),
                    "median": float(np.median(ds)),
                    "positive": int((ds > 0).sum()),
                    "negative": int((ds < 0).sum()),
                    "equal": int((ds == 0).sum()),
                    "by_seed": ds,
                }
                if not smoke:
                    same(ds, primary[control]["seedwise"], "integer seedwise effects")
                    lo, hi = primary[control]["interval"]
                    line.update(level=59 / 60, lo=lo, hi=hi)
                tabs["contrasts"].append(line)
    for k, rows in tabs.items():
        table(folder, k, rows)
    if not smoke:
        expected = {
            "draws": 30000,
            "rng": 973151,
            "level": 59 / 60,
            "protocol": PROTOCOL,
            "positive": {k: v["interval"][0] > 0 for k, v in primary.items()},
        }
        actual = json.loads((folder / "tables/decision.json").read_bytes())
        require(actual == expected, "planned decision")
    return {"row_counts": {k: len(rows) for k, rows in tabs.items()}, "contrasts": primary}
