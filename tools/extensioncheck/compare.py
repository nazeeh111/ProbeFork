"""Compare saved independent answers to every deployment, draw and human-readable row."""

import csv
from math import isclose

import numpy as np

from tools.structurecheck import METHODS, ROOT, SEEDS, digest, equal, fingerprint, require
from tools.structurecheck.inference import TOLERANCE

from . import DESIGN, GROUPS, read_json
from .inference import COMPARATORS, TOTAL, flags


def check_limits(actual, expected):
    require(actual.shape == expected.shape == (2, 2, 3), "interval dimensions")
    require(np.allclose(actual, expected, rtol=0, atol=2e-15), "interval values")
    for m, c in np.ndindex(2, 3):
        label = COMPARATORS[c]
        require(
            flags(*actual[:, m, c], label) == flags(*expected[:, m, c], label),
            "interval changed conclusion",
            m,
            label,
        )


def archive(source, independent, fields):
    with (
        np.load(source, allow_pickle=False) as actual,
        np.load(independent, allow_pickle=False) as expected,
    ):
        require(sorted(actual.files) == sorted(expected.files) == sorted(fields), "fields", source)
        for key, stamp in fields.items():
            a, b = actual[key], expected[key]
            require(fingerprint({key: b})[key] == stamp, "independent array changed", key)
            if b.dtype.kind in "iu" and key not in ("seeds", "pairs"):
                require(a.dtype.kind in "iu", "noninteger", key)
            else:
                require(a.dtype == b.dtype, "dtype", key)
            if key == "endpoints":
                check_limits(a, b)
            else:
                equal(a, b, source.name, key)


def table(path, rows):
    with path.open(newline="", encoding="utf8") as fp:
        reader = csv.DictReader(fp)
        require(sorted(reader.fieldnames) == sorted(rows[0]), "table fields", path)
        for index, (row, expected) in enumerate(zip(reader, rows, strict=True)):
            for key, value in expected.items():
                if key in ("difference", "low", "high"):
                    ok = isclose(float(row[key]), value, rel_tol=0, abs_tol=2e-15)
                else:
                    ok = row[key] == str(value)
                require(ok, path.name, index, key, row[key], value)
            if "low" in row:
                observed = flags(float(row["low"]), float(row["high"]), row["control"])
                require(
                    observed == flags(expected["low"], expected["high"], row["control"]),
                    "table interval decision",
                    index,
                )


def tables(report):
    checks = {
        "invariance": [],
        "per_seed": [],
        "summary": [],
        "effects": [],
        "gains": [],
        "contrasts": [],
    }
    deployment = report["deployment"]
    by_head = deployment["by_head"]
    i = 0
    for group in GROUPS:
        method, _, pool = group.partition("-")
        label = {"copies": 1, "method": method, "pool": pool}
        seeds = ("",) if group in ("hand", "flat") else SEEDS

        def counts(raw, runs):
            return {
                "worlds": 20480 * runs,
                "systems": 320 * runs,
                "wins": raw["success"],
                "purchases": raw["purchases"],
                "switches": raw["switch"],
                "both_best": raw["both_best"],
                "both_optimal": raw["both_optimal"],
                "continuation": raw["continuation"],
                "signed": raw["certified"],
                "false_positive": raw["false_positive"],
                "false_negative": raw["false_negative"],
                "rate": raw["success"] / (20480 * runs),
            }

        group_totals = deployment["groups"][group]
        aggregate = counts(group_totals, len(seeds))
        checks["summary"].append(
            dict(
                **label,
                **aggregate,
                runs=len(seeds),
                mean_cost=group_totals["mean_purchases"],
                switch_rate=aggregate["switches"] / aggregate["systems"],
                best_rate=aggregate["both_best"] / aggregate["systems"],
            )
        )
        for seed in seeds:
            stats = counts({k: v[i] for k, v in by_head.items()}, 1)
            checks["per_seed"].append(
                dict(**label, **stats, seed=seed, cost=stats["purchases"] / stats["worlds"])
            )
            if pool == "extended":
                row = report["invariance"]["fixed"][f"{method}-fixed-{seed}"]
                checks["invariance"].append(
                    {
                        "method": method,
                        "seed": seed,
                        "first": row["first"],
                        "last": row["last"],
                        "drift": row["difference"],
                        "max_error": row["score"],
                        "certified": bool(stats["signed"]),
                    }
                )
            i += 1
    for method in METHODS:
        for control in COMPARATORS:
            row = report["bootstrap"]["contrasts"][method][control]
            label = {"method": method, "control": control}
            checks["effects"].extend(
                dict(**label, seed=seed, difference=change / 20480)
                for seed, change in zip(SEEDS, row["per_seed"], strict=True)
            )
            checks["gains"].append(
                dict(
                    **label,
                    copies=1,
                    worlds=TOTAL,
                    gained=row["gained"],
                    lost=row["lost"],
                    gain_units=row["gained"],
                    loss_units=row["lost"],
                    pair_seeds=TOTAL // 64,
                    better=sum(row["pairs_gained"]),
                    worse=sum(row["pairs_lost"]),
                    pairs=320,
                    net_better=row["net_better"],
                    net_worse=row["net_worse"],
                )
            )
            checks["contrasts"].append(
                dict(
                    **label,
                    difference=row["effect"],
                    low=row["lower"],
                    high=row["upper"],
                    positive=row["positive_seeds"],
                    negative=row["negative_seeds"],
                    inside_tolerance=row["inside_tolerance"] if control == "circuit" else "",
                )
            )
    return checks


def compare(study, out, report):
    for key in ("deployment", "bootstrap"):
        name = key + ".npz"
        archive(study / name, out / name, report[key]["arrays"])
    files = {"bootstrap.npz": digest(study / "bootstrap.npz")}
    for key, rows in tables(report).items():
        name = f"tables/{key}.csv"
        table(study / name, rows)
        if key != "invariance":
            files[name] = digest(study / name)
    evaluation = read_json(study / "evaluation.json")
    programs = (
        "experiments/extension/evaluate.py",
        "experiments/extension/data.py",
        "experiments/extension/PROTOCOL.md",
        "experiments/structure/evaluate.py",
        "experiments/refinement/tree.py",
        "experiments/refinement/copies.py",
        "probefork/acquisition.py",
    )
    require(
        evaluation["protocol"] == DESIGN
        and evaluation["programs"] == {name: digest(ROOT / name) for name in programs}
        and evaluation["tie_seed"] == 261421
        and evaluation["archive"] == digest(study / "deployment.npz")
        and evaluation["catalog"] == digest(study / "data/receipt.json")
        and evaluation["invariance"] == digest(study / "tables/invariance.csv")
        and evaluation["fits"] == report["invariance"]["source"],
        "evaluation receipt",
    )
    analysis = read_json(study / "analysis.json")
    expected = {
        "protocol": DESIGN,
        "code": digest(ROOT / "experiments/extension/analyze.py"),
        "files": files,
        "trials": 20480,
        "evaluation": digest(study / "evaluation.json"),
        "seed": 261422,
        "draws": 20000,
        "endpoints": [1 / 240, 239 / 240],
        "margin": TOLERANCE,
        "shared": report["deployment"]["common"],
        "optimal": report["deployment"]["optimum"],
    }
    require(analysis == expected, "analysis receipt")
